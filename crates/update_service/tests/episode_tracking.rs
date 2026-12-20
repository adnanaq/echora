//! Full cross-service end-to-end tests against real `postgres_service`, PostgreSQL, NATS
//! JetStream, Temporal, and `update_service` workers.
//!
//! Marked `#[ignore]` so offline `cargo test --workspace` does not fail when the live dev stack
//! is not running. Run against the rebuilt dev stack with:
//!
//! ```text
//! cargo test -p update_service --test episode_tracking -- --ignored --nocapture --test-threads=1
//! ```

#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "end-to-end tests unwrap setup fixtures and exercise multi-step cross-service flows"
)]

mod support;

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use anyhow::{Context as _, ensure};
use chrono::{DateTime, SubsecRound as _, TimeDelta, Utc};
use echora_domain::Provider;
use echora_protos::enrichment_service_proto::v1::enrichment_service_server::{
    EnrichmentService, EnrichmentServiceServer,
};
use echora_protos::enrichment_service_proto::v1::{
    FetchPageRequest, FetchPageResponse, GetSeedCleaningStatusRequest,
    GetSeedCleaningStatusResponse, HealthRequest, HealthResponse, MergeAnimeRequest,
    MergeAnimeResponse, MergeCharacterRequest, MergeCharacterResponse, MergeEpisodeRequest,
    MergeEpisodeResponse, RunPipelineRequest, RunPipelineResponse, StartSeedCleaningRequest,
    StartSeedCleaningResponse,
};
use echora_protos::events_proto::v1::EpisodeAiredNotification;
use echora_protos::postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
use echora_protos::postgres_service_proto::v1::{
    CreateAnimeRequest, DeleteAnimeRequest, GetAnimeRequest, GetEpisodeAiringRequest,
    ListDueEntitiesRequest, ListEpisodesRequest, ListUpcomingEpisodesRequest, LoadAnimeRequest,
    LoadEpisodeRequest, MarkEpisodeAiredRequest, NewAnime, RecordRefreshRequest,
    RefreshOutcome as ProtoRefreshOutcome, SaveAnimeRequest, SaveEpisodeRequest, StorePageRequest,
};
use echora_protos::shared_proto::v1::{
    Anime, AnimeHiatus, AnimeStatus, AnimeType, Broadcast, EntityType as ProtoEntity, Episode,
    EpisodeListEntry, EpisodeReference, PageKey, PageResponse, PageSource, StoredPage,
};
use event_bus::{EPISODE_AIRED_SUBJECT, EventBus, EventStream, StreamReplicas, ensure_streams};
use futures::StreamExt as _;
use prost::Message as _;
use prost_types::Timestamp;
use temporal_workflows::testing::start_time_skipping_environment;
use temporal_workflows::{
    BulkRefreshSettings, DEFAULT_ANIDB_DAILY_BUDGET, EPISODE_TRACKING_TASK_QUEUE,
    EpisodeTrackingSettings, REFRESH_TRIGGER_SEARCH_ATTRIBUTE, RefreshAnimeOutcome,
    RefreshAnimeWorkflow, RefreshEntityInput, RefreshOutcome, RefreshSettings, RefreshTrigger,
    TRACK_EPISODES_SCHEDULE_ID, TrackEpisodeInput, TrackEpisodeOutcome, TrackEpisodeWorkflow,
    TrackEpisodesOutcome, TrackEpisodesWorkflow, UPDATE_SERVICE_TASK_QUEUE, UpdateServicePorts,
    UpdateServiceWorkerConfig, WorkerQueueSpec, build_refresh_anime_workflow_id,
    build_track_episode_workflow_id, build_update_service_worker_options, encode_workflow_input,
};
use temporalio_client::schedules::ScheduleDescriptionAction;
use temporalio_client::{
    Client, ClientOptions, Connection, ConnectionOptions, NamespacedClient as _, RpcOptions,
    WorkflowGetResultOptions, WorkflowIdConflictPolicy, WorkflowStartOptions,
};
use temporalio_common::protos::temporal::api::enums::v1::IndexedValueType;
use temporalio_common::protos::temporal::api::operatorservice::v1::AddSearchAttributesRequest;
use temporalio_common::worker::WorkerDeploymentVersion;
use temporalio_sdk::Worker;
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tonic::transport::{Channel, Server};
use tonic::{Request, Response, Status};
use update_service::{
    GrpcCatalogueAdapter, TemporalWorkflowStarter, build_enrichment_client, build_postgres_client,
};
use url::Url;
use uuid::Uuid;

const DEFAULT_DEV_POSTGRES_SERVICE: &str = "http://127.0.0.1:8004";
const DEFAULT_DEV_TEMPORAL: &str = "http://127.0.0.1:7233";
const DEFAULT_DEV_NAMESPACE: &str = "echora-dev";
const DEFAULT_DEV_NATS: &str = "nats://127.0.0.1:4222";
const NATS_WAIT: Duration = Duration::from_secs(15);

fn read_env_or(key: &str, default: &str) -> String {
    std::env::var(key)
        .ok()
        .map(|val| val.trim().to_owned())
        .filter(|val| !val.is_empty())
        .unwrap_or_else(|| default.to_owned())
}

fn dt_to_proto(dt: DateTime<Utc>) -> Timestamp {
    Timestamp {
        seconds: dt.timestamp(),
        nanos: i32::try_from(dt.timestamp_subsec_nanos()).expect("subsec nanos fit i32"),
    }
}

fn dt_to_system(dt: DateTime<Utc>) -> SystemTime {
    SystemTime::from(dt)
}

fn mal_page_key(entity_type: ProtoEntity, address: &str) -> PageKey {
    PageKey {
        provider: "mal".to_owned(),
        entity_type: entity_type as i32,
        address: address.to_owned(),
    }
}

fn make_stored_page(
    entity_type: ProtoEntity,
    address: &str,
    fetched_at: DateTime<Utc>,
    body: &[u8],
) -> StoredPage {
    StoredPage {
        page_key: Some(mal_page_key(entity_type, address)),
        fetched_at: Some(dt_to_proto(fetched_at)),
        is_dead: false,
        responses: vec![PageResponse {
            request_name: "main".to_owned(),
            content_type: "application/json".to_owned(),
            body: body.to_vec(),
        }],
        is_not_found: false,
    }
}

fn make_anime_proto(
    anime_id: Uuid,
    title: &str,
    status: AnimeStatus,
    year: Option<i32>,
    broadcast: Option<Broadcast>,
    hiatus: Option<AnimeHiatus>,
) -> Anime {
    Anime {
        id: anime_id.to_string(),
        entity_type: ProtoEntity::Anime as i32,
        title: title.to_owned(),
        status: status as i32,
        r#type: AnimeType::Tv as i32,
        year,
        broadcast,
        hiatus,
        ..Anime::default()
    }
}

fn make_episode_proto(
    anime_id: Uuid,
    episode_id: Uuid,
    episode_number: i32,
    title: &str,
    aired_at: Option<DateTime<Utc>>,
) -> Episode {
    Episode {
        id: Some(episode_id.to_string()),
        anime_id: Some(anime_id.to_string()),
        entity_type: ProtoEntity::Episode as i32,
        episode_number,
        title: title.to_owned(),
        aired_at: aired_at.map(dt_to_proto),
        ..Episode::default()
    }
}

fn make_episode_page_source(addr: &str, title: &str) -> PageSource {
    let url_path = addr.replace(':', "/episode/");
    PageSource {
        page_key: Some(mal_page_key(ProtoEntity::Episode, addr)),
        source: format!("https://myanimelist.net/anime/{url_path}"),
        title: title.to_owned(),
    }
}

async fn connect_dev_postgres() -> anyhow::Result<PostgresServiceClient<Channel>> {
    let endpoint = read_env_or("POSTGRES_SERVICE_ADDRESS", DEFAULT_DEV_POSTGRES_SERVICE);
    let channel = Channel::from_shared(endpoint.clone())
        .with_context(|| format!("invalid POSTGRES_SERVICE_ADDRESS {endpoint:?}"))?
        .connect()
        .await
        .with_context(|| format!("connect to real postgres_service at {endpoint}"))?;
    Ok(build_postgres_client(channel))
}

async fn connect_dev_nats_bus() -> anyhow::Result<EventBus> {
    let nats_url = read_env_or("NATS_URL", DEFAULT_DEV_NATS);
    let bus = EventBus::connect(&nats_url, "episode-tracking-e2e")
        .await
        .with_context(|| format!("connect to real NATS at {nats_url}"))?;
    ensure_streams(bus.jetstream(), StreamReplicas::SINGLE_SERVER)
        .await
        .context("ensure JetStream streams on real NATS")?;
    Ok(bus)
}

async fn subscribe_aired_notifications(
    bus: &EventBus,
) -> anyhow::Result<async_nats::jetstream::consumer::pull::Stream> {
    let stream = bus
        .jetstream()
        .get_stream(EventStream::NotificationEvents.to_string())
        .await
        .context("open NOTIFICATION_EVENTS JetStream stream")?;
    let consumer = stream
        .create_consumer(async_nats::jetstream::consumer::pull::Config {
            deliver_policy: async_nats::jetstream::consumer::DeliverPolicy::New,
            filter_subject: EPISODE_AIRED_SUBJECT.to_owned(),
            ..Default::default()
        })
        .await
        .context("create ephemeral NOTIFICATION_EVENTS consumer")?;
    Ok(consumer.messages().await?)
}

async fn wait_for_aired_notification(
    messages: &mut async_nats::jetstream::consumer::pull::Stream,
    expected_episode_id: Uuid,
) -> anyhow::Result<EpisodeAiredNotification> {
    let target = expected_episode_id.to_string();
    tokio::time::timeout(NATS_WAIT, async {
        while let Some(next_msg) = messages.next().await {
            let msg = next_msg.context("read JetStream message")?;
            let decoded = EpisodeAiredNotification::decode(msg.payload.as_ref())
                .context("decode EpisodeAiredNotification protobuf")?;
            msg.ack().await.map_err(|err| anyhow::anyhow!("{err}"))?;
            if decoded.episode_id == target {
                return Ok(decoded);
            }
        }
        anyhow::bail!("NATS stream closed before receiving notification for {target}")
    })
    .await
    .with_context(|| format!("timed out waiting for NATS notification for episode {target}"))?
}

async fn assert_no_aired_notification_for(
    messages: &mut async_nats::jetstream::consumer::pull::Stream,
    forbidden_episode_ids: &HashSet<String>,
) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            return Ok(());
        }
        match tokio::time::timeout(remaining, messages.next()).await {
            Ok(Some(Ok(msg))) => {
                let decoded = EpisodeAiredNotification::decode(msg.payload.as_ref())?;
                msg.ack().await.map_err(|err| anyhow::anyhow!("{err}"))?;
                ensure!(
                    !forbidden_episode_ids.contains(&decoded.episode_id),
                    "unexpected NATS EpisodeAiredNotification for episode {} (anime {})",
                    decoded.episode_id,
                    decoded.anime_id
                );
            }
            Ok(Some(Err(err))) => return Err(anyhow::anyhow!("{err}")),
            Err(_) | Ok(None) => return Ok(()),
        }
    }
}

async fn cleanup_anime(pg: &mut PostgresServiceClient<Channel>, anime_ids: &[Uuid]) {
    for &anime_id in anime_ids {
        if let Ok(loaded) = pg
            .load_anime(LoadAnimeRequest {
                anime_id: anime_id.to_string(),
            })
            .await
        {
            let version = loaded.into_inner().version;
            let _ = pg
                .delete_anime(DeleteAnimeRequest {
                    anime_id: anime_id.to_string(),
                    expected_version: version,
                    merged_into_anime_id: None,
                })
                .await;
        }
    }
}

/// Seeds a work with one MAL page (with configurable `fetched_at`) and saves its initial record.
#[expect(
    clippy::too_many_arguments,
    reason = "test fixture builder accepts explicit anime fields"
)]
async fn seed_work_via_grpc(
    pg: &mut PostgresServiceClient<Channel>,
    mal_address: &str,
    fetched_at: DateTime<Utc>,
    title: &str,
    status: AnimeStatus,
    year: Option<i32>,
    broadcast: Option<Broadcast>,
    episodes: Vec<EpisodeReference>,
) -> anyhow::Result<Uuid> {
    let anime_id = Uuid::now_v7();
    let created = pg
        .create_anime(CreateAnimeRequest {
            new_works: vec![NewAnime {
                anime_id: anime_id.to_string(),
                source_pages: vec![mal_page_key(ProtoEntity::Anime, mal_address)],
                partial_source_pages: Vec::new(),
            }],
        })
        .await
        .context("CreateAnime")?
        .into_inner();
    ensure!(
        created.created_anime_ids == vec![anime_id.to_string()],
        "CreateAnime should create {anime_id}"
    );
    pg.store_page(StorePageRequest {
        page: Some(make_stored_page(
            ProtoEntity::Anime,
            mal_address,
            fetched_at,
            format!(r#"{{"seed":"{title}"}}"#).as_bytes(),
        )),
    })
    .await
    .context("StorePage anime")?;
    let loaded = pg
        .load_anime(LoadAnimeRequest {
            anime_id: anime_id.to_string(),
        })
        .await?
        .into_inner();
    pg.save_anime(SaveAnimeRequest {
        anime_id: anime_id.to_string(),
        expected_version: loaded.version,
        anime: Some(make_anime_proto(
            anime_id, title, status, year, broadcast, None,
        )),
        episodes,
        merge_version: 1,
        ..SaveAnimeRequest::default()
    })
    .await
    .context("SaveAnime")?;
    Ok(anime_id)
}

#[expect(
    clippy::too_many_arguments,
    reason = "test fixture builder accepts explicit episode fields"
)]
async fn save_episode_via_grpc(
    pg: &mut PostgresServiceClient<Channel>,
    anime_id: Uuid,
    episode_id: Uuid,
    episode_number: i32,
    title: &str,
    aired_at: Option<DateTime<Utc>>,
    ep_mal_address: Option<&str>,
    fetched_at: DateTime<Utc>,
) -> anyhow::Result<()> {
    if let Some(addr) = ep_mal_address {
        pg.store_page(StorePageRequest {
            page: Some(make_stored_page(
                ProtoEntity::Episode,
                addr,
                fetched_at,
                format!(r#"{{"episode":{episode_number}}}"#).as_bytes(),
            )),
        })
        .await
        .context("StorePage episode")?;
    }
    let loaded = pg
        .load_episode(LoadEpisodeRequest {
            episode_id: episode_id.to_string(),
        })
        .await
        .context("LoadEpisode")?
        .into_inner();
    pg.save_episode(SaveEpisodeRequest {
        episode_id: episode_id.to_string(),
        expected_version: loaded.version,
        episode: Some(make_episode_proto(
            anime_id,
            episode_id,
            episode_number,
            title,
            aired_at,
        )),
        merge_version: 1,
        ..SaveEpisodeRequest::default()
    })
    .await
    .context("SaveEpisode")?;
    Ok(())
}

// =============================================================================
// Test 1: Live Rebuilt Dev Stack Verification
// =============================================================================

#[tokio::test]
#[ignore = "requires live rebuilt dev stack (postgres_service, postgres, nats, temporal, update_service)"]
async fn e2e_dev_stack_live_schedule_seed_slice_and_quiet_trackers() -> anyhow::Result<()> {
    let mut pg = connect_dev_postgres().await?;
    let bus = connect_dev_nats_bus().await?;
    let mut nats_msgs = subscribe_aired_notifications(&bus).await?;

    let temporal_addr = read_env_or("TEMPORAL_ADDRESS", DEFAULT_DEV_TEMPORAL);
    let temporal_ns = read_env_or("TEMPORAL_NAMESPACE", DEFAULT_DEV_NAMESPACE);
    let temporal_url = Url::parse(&temporal_addr)?;
    let connection = Connection::connect(ConnectionOptions::new(temporal_url).build()).await?;
    let client = Client::new(connection, ClientOptions::new(temporal_ns).build())?;

    // 1. Verify the live dev update-service created the daily track-episodes schedule on episode-tracking.
    let schedule_desc = client
        .get_schedule_handle(TRACK_EPISODES_SCHEDULE_ID)
        .describe(RpcOptions::default())
        .await
        .context("live dev Temporal must have track-episodes schedule")?;
    match schedule_desc.action() {
        ScheduleDescriptionAction::StartWorkflow(start) => {
            ensure!(start.workflow_type() == "TrackEpisodesWorkflow");
            ensure!(start.task_queue() == EPISODE_TRACKING_TASK_QUEUE);
        }
        other => anyhow::bail!("unexpected schedule action: {other:?}"),
    }

    // 2. Read real seed titles from data/seed_cleaning_copy/cleaned_seed.jsonl so real seed data
    //    shapes are exercised without polluting real MAL addresses.
    let seed_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/seed_cleaning_copy/cleaned_seed.jsonl");
    let seed_text = std::fs::read_to_string(&seed_path)
        .with_context(|| format!("read {}", seed_path.display()))?;
    let seed_titles: Vec<String> = seed_text
        .lines()
        .take(5)
        .map(|line| {
            let val: serde_json::Value = serde_json::from_str(line).expect("valid seed jsonl");
            val["title"].as_str().unwrap_or("Seed Work").to_owned()
        })
        .collect();
    ensure!(seed_titles.len() == 5, "expected at least 5 seed rows");

    let run_tag = (Utc::now().timestamp_millis() % 100_000_000) + 700_000_000;
    let now = Utc::now();
    let old_fetch = now - TimeDelta::minutes(10);
    let mut created_anime = Vec::new();

    // 3. ONGOING 1969 due, FINISHED 1969 skipped by 30-year cutoff.
    let ongoing_old_id = seed_work_via_grpc(
        &mut pg,
        &format!("{}", run_tag + 1),
        old_fetch,
        &format!("{} (E2E Ongoing 1969)", seed_titles[0]),
        AnimeStatus::Ongoing,
        Some(1969),
        None,
        Vec::new(),
    )
    .await?;
    created_anime.push(ongoing_old_id);

    let finished_old_id = seed_work_via_grpc(
        &mut pg,
        &format!("{}", run_tag + 2),
        old_fetch,
        &format!("{} (E2E Finished 1969)", seed_titles[1]),
        AnimeStatus::Finished,
        Some(1969),
        None,
        Vec::new(),
    )
    .await?;
    created_anime.push(finished_old_id);

    let due_anime = pg
        .list_due_entities(ListDueEntitiesRequest {
            entity_type: ProtoEntity::Anime as i32,
            due_before: Some(dt_to_proto(now + TimeDelta::days(30))),
            merge_version: 1,
            on_demand_refresh_age_years: 30,
            page_size: 500,
            previous_page_cursor: None,
        })
        .await?
        .into_inner();
    let due_ids: HashSet<String> = due_anime
        .entities
        .into_iter()
        .map(|e| e.entity_id)
        .collect();
    ensure!(
        due_ids.contains(&ongoing_old_id.to_string()),
        "ONGOING 1969 work must remain due"
    );
    ensure!(
        !due_ids.contains(&finished_old_id.to_string()),
        "FINISHED 1969 work must be excluded by 30-year cutoff"
    );

    // 4. Bulk-diff SaveAnime: 5 episodes saved, re-save changing only episode 3 -> episodes 1,2,4,5
    //    keep exact same version!
    let bulk_ep_ids: Vec<Uuid> = (0..5).map(|_| Uuid::now_v7()).collect();
    let initial_refs: Vec<EpisodeReference> = bulk_ep_ids
        .iter()
        .enumerate()
        .map(|(i, &ep_id)| EpisodeReference {
            episode_id: ep_id.to_string(),
            episode_number: i32::try_from(i + 1).expect("small index"),
            title: format!("Ep {}", i + 1),
            page_sources: vec![make_episode_page_source(
                &format!("{}:{}", run_tag + 3, i + 1),
                &format!("Ep {}", i + 1),
            )],
            list_entries: vec![EpisodeListEntry {
                provider: "mal".to_owned(),
                title: Some(format!("Ep {}", i + 1)),
                aired_at: None,
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        })
        .collect();
    let bulk_work_id = seed_work_via_grpc(
        &mut pg,
        &format!("{}", run_tag + 3),
        old_fetch,
        &format!("{} (E2E Bulk Diff)", seed_titles[2]),
        AnimeStatus::Ongoing,
        Some(2026),
        None,
        initial_refs.clone(),
    )
    .await?;
    created_anime.push(bulk_work_id);

    let mut versions_before = Vec::new();
    for &ep_id in &bulk_ep_ids {
        let loaded = pg
            .load_episode(LoadEpisodeRequest {
                episode_id: ep_id.to_string(),
            })
            .await?
            .into_inner();
        versions_before.push(loaded.version);
    }

    let mut updated_refs = initial_refs;
    updated_refs[2].list_entries[0].duration_seconds = Some(1500);
    let loaded_bulk = pg
        .load_anime(LoadAnimeRequest {
            anime_id: bulk_work_id.to_string(),
        })
        .await?
        .into_inner();
    let save_out = pg
        .save_anime(SaveAnimeRequest {
            anime_id: bulk_work_id.to_string(),
            expected_version: loaded_bulk.version,
            anime: Some(make_anime_proto(
                bulk_work_id,
                &format!("{} (E2E Bulk Diff v2)", seed_titles[2]),
                AnimeStatus::Ongoing,
                Some(2026),
                None,
                None,
            )),
            episodes: updated_refs,
            merge_version: 1,
            ..SaveAnimeRequest::default()
        })
        .await?
        .into_inner();
    ensure!(save_out.created_episode_ids.is_empty());
    ensure!(save_out.updated_episode_ids == vec![bulk_ep_ids[2].to_string()]);
    for (idx, &ep_id) in bulk_ep_ids.iter().enumerate() {
        let loaded = pg
            .load_episode(LoadEpisodeRequest {
                episode_id: ep_id.to_string(),
            })
            .await?
            .into_inner();
        if idx == 2 {
            ensure!(loaded.version == versions_before[idx] + 1);
        } else {
            ensure!(
                loaded.version == versions_before[idx],
                "bulk-diff must not bump unchanged episode {} version",
                idx + 1
            );
        }
    }

    // 5. MarkEpisodeAired -> real NATS JetStream NOTIFICATION_EVENTS + future episode excluded
    //    from ListDueEntities.
    let ep_notified = bulk_ep_ids[0];
    save_episode_via_grpc(
        &mut pg,
        bulk_work_id,
        ep_notified,
        1,
        "Aired Ep 1",
        Some(now - TimeDelta::seconds(30)),
        None,
        now,
    )
    .await?;
    let ep_future = bulk_ep_ids[1];
    save_episode_via_grpc(
        &mut pg,
        bulk_work_id,
        ep_future,
        2,
        "Future Ep 2",
        Some(now + TimeDelta::days(10)),
        None,
        now,
    )
    .await?;
    let due_eps = pg
        .list_due_entities(ListDueEntitiesRequest {
            entity_type: ProtoEntity::Episode as i32,
            due_before: Some(dt_to_proto(now)),
            merge_version: 1,
            on_demand_refresh_age_years: 30,
            page_size: 500,
            previous_page_cursor: None,
        })
        .await?
        .into_inner();
    let due_ep_ids: HashSet<String> = due_eps.entities.into_iter().map(|e| e.entity_id).collect();
    ensure!(
        !due_ep_ids.contains(&ep_future.to_string()),
        "future episode must be excluded from normal-cadence sweep"
    );

    let mark_resp = pg
        .mark_episode_aired(MarkEpisodeAiredRequest {
            episode_id: ep_notified.to_string(),
        })
        .await?
        .into_inner();
    ensure!(mark_resp.has_notified);
    let nats_event = wait_for_aired_notification(&mut nats_msgs, ep_notified).await?;
    ensure!(nats_event.anime_id == bulk_work_id.to_string());
    ensure!(nats_event.episode_number == 1);

    // 6. Real TrackEpisodesWorkflow executed by LIVE echora-dev-update-service container:
    //    - Work B moves beyond window right after tracker starts -> live worker exits MovedBeyondWindow
    //    - Work C is soft-deleted right after tracker starts -> live worker exits WorkGone
    let ep_move_id = Uuid::now_v7();
    let move_work_id = seed_work_via_grpc(
        &mut pg,
        &format!("{}", run_tag + 4),
        old_fetch,
        &format!("{} (E2E Move Beyond)", seed_titles[3]),
        AnimeStatus::Ongoing,
        Some(2026),
        None,
        vec![EpisodeReference {
            episode_id: ep_move_id.to_string(),
            episode_number: 1,
            title: "Move Ep 1".to_owned(),
            page_sources: Vec::new(),
            list_entries: Vec::new(),
        }],
    )
    .await?;
    created_anime.push(move_work_id);
    let wake_soon = Utc::now() + TimeDelta::seconds(3);
    save_episode_via_grpc(
        &mut pg,
        move_work_id,
        ep_move_id,
        1,
        "Move Ep 1",
        Some(wake_soon),
        None,
        now,
    )
    .await?;

    let ep_gone_id = Uuid::now_v7();
    let gone_work_id = seed_work_via_grpc(
        &mut pg,
        &format!("{}", run_tag + 5),
        old_fetch,
        &format!("{} (E2E Work Gone)", seed_titles[4]),
        AnimeStatus::Ongoing,
        Some(2026),
        None,
        vec![EpisodeReference {
            episode_id: ep_gone_id.to_string(),
            episode_number: 1,
            title: "Gone Ep 1".to_owned(),
            page_sources: Vec::new(),
            list_entries: Vec::new(),
        }],
    )
    .await?;
    created_anime.push(gone_work_id);
    save_episode_via_grpc(
        &mut pg,
        gone_work_id,
        ep_gone_id,
        1,
        "Gone Ep 1",
        Some(wake_soon),
        None,
        now,
    )
    .await?;

    // Run TrackEpisodesWorkflow on the live echora-dev-update-service container!
    let sweep_id = format!("e2e-track-episodes-{}", Uuid::now_v7());
    let sweep_outcome: TrackEpisodesOutcome = client
        .start_workflow(
            TrackEpisodesWorkflow::run,
            (),
            WorkflowStartOptions::new(EPISODE_TRACKING_TASK_QUEUE, sweep_id).build(),
        )
        .await?
        .get_result(WorkflowGetResultOptions::default())
        .await?;
    ensure!(
        sweep_outcome.trackers_started >= 2,
        "live TrackEpisodesWorkflow should start trackers for both upcoming episodes, got {}",
        sweep_outcome.trackers_started
    );

    // Move work B 30 days out and delete work C before their 3-second timers fire.
    save_episode_via_grpc(
        &mut pg,
        move_work_id,
        ep_move_id,
        1,
        "Move Ep 1",
        Some(Utc::now() + TimeDelta::days(30)),
        None,
        Utc::now(),
    )
    .await?;
    cleanup_anime(&mut pg, &[gone_work_id]).await;

    let move_outcome: TrackEpisodeOutcome = client
        .get_workflow_handle::<TrackEpisodeWorkflow>(build_track_episode_workflow_id(
            move_work_id,
            1,
        ))
        .get_result(WorkflowGetResultOptions::default())
        .await?;
    ensure!(move_outcome == TrackEpisodeOutcome::MovedBeyondWindow);

    let gone_outcome: TrackEpisodeOutcome = client
        .get_workflow_handle::<TrackEpisodeWorkflow>(build_track_episode_workflow_id(
            gone_work_id,
            1,
        ))
        .get_result(WorkflowGetResultOptions::default())
        .await?;
    ensure!(gone_outcome == TrackEpisodeOutcome::AnimeNotFound);

    cleanup_anime(&mut pg, &created_anime).await;
    Ok(())
}

// =============================================================================
// Test 2: Full Multi-Day Lifecycle + Catch-Up Against Real PostgresService + NATS
// =============================================================================

#[derive(Clone)]
struct CatchUpEpisodeSpec {
    episode_id: Uuid,
    episode_number: i32,
    page_addr: String,
    aired_at: DateTime<Utc>,
}

/// Lists an episode the way a provider's episode list names it, with its page and air time.
fn make_listed_episode(spec: &CatchUpEpisodeSpec) -> EpisodeReference {
    let title = format!("Episode {}", spec.episode_number);
    EpisodeReference {
        episode_id: spec.episode_id.to_string(),
        episode_number: spec.episode_number,
        title: title.clone(),
        page_sources: vec![make_episode_page_source(&spec.page_addr, &title)],
        list_entries: vec![EpisodeListEntry {
            provider: "mal".to_owned(),
            title: Some(title),
            aired_at: Some(dt_to_proto(spec.aired_at)),
            duration_seconds: Some(1440),
            is_filler: Some(false),
            is_recap: Some(false),
        }],
    }
}

#[derive(Clone)]
enum ScenarioBehavior {
    NormalAiring {
        title: String,
        episode_id: Uuid,
        episode_number: i32,
        aired_at: DateTime<Utc>,
    },
    BroadcastOnlyNewEpisode {
        title: String,
        new_episode_id: Uuid,
        episode_number: i32,
        page_addr: String,
        aired_at: DateTime<Utc>,
    },
    /// Anime 3 episodes behind: keeps existing episodes untouched, adds new episodes 3..=5,
    /// advances broadcast to episode 6.
    CatchUpBehindEpisodes {
        title: String,
        existing_episodes: Vec<EpisodeReference>,
        new_episodes: Vec<CatchUpEpisodeSpec>,
        next_broadcast_number: i32,
        next_broadcast_at: DateTime<Utc>,
    },
    /// The provider marks the work finished and names no next episode.
    FinishedRun {
        title: String,
        episodes: Vec<CatchUpEpisodeSpec>,
    },
    SiblingSkipThenConfirm {
        title: String,
        episode_id: Uuid,
        episode_number: i32,
        aired_at: DateTime<Utc>,
    },
    EntersHiatus {
        title: String,
        hiatus_from: String,
        hiatus_until: String,
    },
    ClearsAirTime {
        title: String,
        episode_number: i32,
    },
    FailingFetch,
}

#[derive(Default)]
struct ControlledEnrichmentState {
    by_anime_address: HashMap<String, ScenarioBehavior>,
    by_anime_id: HashMap<Uuid, ScenarioBehavior>,
    by_episode_id: HashMap<Uuid, ScenarioBehavior>,
    anime_fetch_counts: HashMap<String, usize>,
    anime_merge_counts: HashMap<Uuid, usize>,
    episode_fetch_counts: HashMap<String, usize>,
    episode_merge_counts: HashMap<Uuid, usize>,
}

#[derive(Clone, Default)]
struct ControlledEnrichmentServer {
    state: Arc<Mutex<ControlledEnrichmentState>>,
}

#[tonic::async_trait]
impl EnrichmentService for ControlledEnrichmentServer {
    async fn run_pipeline(
        &self,
        _request: Request<RunPipelineRequest>,
    ) -> Result<Response<RunPipelineResponse>, Status> {
        Err(Status::unimplemented("unused in e2e"))
    }

    async fn health(
        &self,
        _request: Request<HealthRequest>,
    ) -> Result<Response<HealthResponse>, Status> {
        Ok(Response::new(HealthResponse {
            healthy: true,
            service: "e2e".to_owned(),
            ..HealthResponse::default()
        }))
    }

    async fn start_seed_cleaning(
        &self,
        _request: Request<StartSeedCleaningRequest>,
    ) -> Result<Response<StartSeedCleaningResponse>, Status> {
        Err(Status::unimplemented("unused in e2e"))
    }

    async fn get_seed_cleaning_status(
        &self,
        _request: Request<GetSeedCleaningStatusRequest>,
    ) -> Result<Response<GetSeedCleaningStatusResponse>, Status> {
        Err(Status::unimplemented("unused in e2e"))
    }

    async fn fetch_page(
        &self,
        request: Request<FetchPageRequest>,
    ) -> Result<Response<FetchPageResponse>, Status> {
        let page_key = request
            .into_inner()
            .page_key
            .ok_or_else(|| Status::invalid_argument("missing page_key"))?;
        let mut guard = self.state.lock().expect("lock");
        if page_key.entity_type == ProtoEntity::Anime as i32 {
            *guard
                .anime_fetch_counts
                .entry(page_key.address.clone())
                .or_insert(0) += 1;
            if matches!(
                guard.by_anime_address.get(&page_key.address),
                Some(ScenarioBehavior::FailingFetch)
            ) {
                return Err(Status::unavailable("simulated upstream provider outage"));
            }
            let fetched_at = Utc::now();
            return Ok(Response::new(FetchPageResponse {
                page: Some(make_stored_page(
                    ProtoEntity::Anime,
                    &page_key.address,
                    fetched_at,
                    format!(r#"{{"refreshed_at":"{fetched_at}"}}"#).as_bytes(),
                )),
            }));
        }
        *guard
            .episode_fetch_counts
            .entry(page_key.address.clone())
            .or_insert(0) += 1;
        let fetched_at = Utc::now();
        Ok(Response::new(FetchPageResponse {
            page: Some(make_stored_page(
                ProtoEntity::Episode,
                &page_key.address,
                fetched_at,
                format!(r#"{{"ep_refreshed_at":"{fetched_at}"}}"#).as_bytes(),
            )),
        }))
    }

    async fn merge_anime(
        &self,
        request: Request<MergeAnimeRequest>,
    ) -> Result<Response<MergeAnimeResponse>, Status> {
        let req = request.into_inner();
        let anime_id = Uuid::parse_str(&req.anime_id)
            .map_err(|err| Status::invalid_argument(err.to_string()))?;
        let mut guard = self.state.lock().expect("lock");
        let call_num = {
            let entry = guard.anime_merge_counts.entry(anime_id).or_insert(0);
            *entry += 1;
            *entry
        };
        let behavior = guard
            .by_anime_id
            .get(&anime_id)
            .cloned()
            .ok_or_else(|| Status::not_found(format!("no scenario for anime {anime_id}")))?;
        drop(guard);

        match behavior {
            ScenarioBehavior::NormalAiring {
                title,
                episode_id,
                episode_number,
                ..
            } => Ok(Response::new(MergeAnimeResponse {
                anime: Some(make_anime_proto(
                    anime_id,
                    &format!("{title} (merge #{call_num})"),
                    AnimeStatus::Ongoing,
                    Some(2026),
                    None,
                    None,
                )),
                episodes: vec![EpisodeReference {
                    episode_id: episode_id.to_string(),
                    episode_number,
                    title: format!("Episode {episode_number}"),
                    page_sources: req
                        .known_episodes
                        .first()
                        .map(|ep| ep.page_sources.clone())
                        .unwrap_or_default(),
                    list_entries: Vec::new(),
                }],
                ..MergeAnimeResponse::default()
            })),
            ScenarioBehavior::BroadcastOnlyNewEpisode {
                title,
                new_episode_id,
                episode_number,
                page_addr,
                ..
            } => Ok(Response::new(MergeAnimeResponse {
                anime: Some(make_anime_proto(
                    anime_id,
                    &format!("{title} (merge #{call_num})"),
                    AnimeStatus::Ongoing,
                    Some(2026),
                    Some(Broadcast {
                        next_episode_number: Some(episode_number + 1),
                        next_episode_at: Some(dt_to_proto(Utc::now() + TimeDelta::days(7))),
                        ..Broadcast::default()
                    }),
                    None,
                )),
                episodes: vec![EpisodeReference {
                    episode_id: new_episode_id.to_string(),
                    episode_number,
                    title: format!("Episode {episode_number}"),
                    page_sources: vec![make_episode_page_source(
                        &page_addr,
                        &format!("Episode {episode_number}"),
                    )],
                    list_entries: Vec::new(),
                }],
                ..MergeAnimeResponse::default()
            })),
            ScenarioBehavior::CatchUpBehindEpisodes {
                title,
                existing_episodes,
                new_episodes,
                next_broadcast_number,
                next_broadcast_at,
            } => {
                let mut episodes = existing_episodes;
                episodes.extend(new_episodes.iter().map(make_listed_episode));
                Ok(Response::new(MergeAnimeResponse {
                    anime: Some(make_anime_proto(
                        anime_id,
                        &format!("{title} (catchup #{call_num})"),
                        AnimeStatus::Ongoing,
                        Some(2026),
                        Some(Broadcast {
                            next_episode_number: Some(next_broadcast_number),
                            next_episode_at: Some(dt_to_proto(next_broadcast_at)),
                            ..Broadcast::default()
                        }),
                        None,
                    )),
                    episodes,
                    ..MergeAnimeResponse::default()
                }))
            }
            ScenarioBehavior::FinishedRun { title, episodes } => {
                Ok(Response::new(MergeAnimeResponse {
                    anime: Some(make_anime_proto(
                        anime_id,
                        &format!("{title} (finished #{call_num})"),
                        AnimeStatus::Finished,
                        Some(2026),
                        None,
                        None,
                    )),
                    episodes: episodes.iter().map(make_listed_episode).collect(),
                    ..MergeAnimeResponse::default()
                }))
            }
            ScenarioBehavior::SiblingSkipThenConfirm {
                title,
                episode_id,
                episode_number,
                aired_at,
            } => Ok(Response::new(MergeAnimeResponse {
                anime: Some(make_anime_proto(
                    anime_id,
                    &format!("{title} (merge #{call_num})"),
                    AnimeStatus::Ongoing,
                    Some(2026),
                    Some(Broadcast {
                        next_episode_number: Some(episode_number),
                        next_episode_at: Some(dt_to_proto(aired_at)),
                        ..Broadcast::default()
                    }),
                    None,
                )),
                episodes: vec![EpisodeReference {
                    episode_id: episode_id.to_string(),
                    episode_number,
                    title: format!("Episode {episode_number}"),
                    page_sources: req
                        .known_episodes
                        .first()
                        .map(|ep| ep.page_sources.clone())
                        .unwrap_or_default(),
                    list_entries: Vec::new(),
                }],
                ..MergeAnimeResponse::default()
            })),
            ScenarioBehavior::EntersHiatus {
                title,
                hiatus_from,
                hiatus_until,
            } => Ok(Response::new(MergeAnimeResponse {
                anime: Some(make_anime_proto(
                    anime_id,
                    &format!("{title} (hiatus merge #{call_num})"),
                    AnimeStatus::Ongoing,
                    Some(2026),
                    None,
                    Some(AnimeHiatus {
                        reason: Some("Broadcast break".to_owned()),
                        hiatus_from: Some(hiatus_from),
                        hiatus_until: Some(hiatus_until),
                    }),
                )),
                ..MergeAnimeResponse::default()
            })),
            ScenarioBehavior::ClearsAirTime {
                title,
                episode_number,
            } => Ok(Response::new(MergeAnimeResponse {
                anime: Some(make_anime_proto(
                    anime_id,
                    &format!("{title} (cleared merge #{call_num})"),
                    AnimeStatus::Ongoing,
                    Some(2026),
                    Some(Broadcast {
                        next_episode_number: Some(episode_number),
                        next_episode_at: None,
                        ..Broadcast::default()
                    }),
                    None,
                )),
                ..MergeAnimeResponse::default()
            })),
            ScenarioBehavior::FailingFetch => {
                Err(Status::failed_precondition("FailingFetch should not merge"))
            }
        }
    }

    async fn merge_episode(
        &self,
        request: Request<MergeEpisodeRequest>,
    ) -> Result<Response<MergeEpisodeResponse>, Status> {
        let req = request.into_inner();
        let episode_id = Uuid::parse_str(&req.episode_id)
            .map_err(|err| Status::invalid_argument(err.to_string()))?;
        let anime_id = Uuid::parse_str(&req.anime_id)
            .map_err(|err| Status::invalid_argument(err.to_string()))?;
        let mut guard = self.state.lock().expect("lock");
        let call_num = {
            let entry = guard.episode_merge_counts.entry(episode_id).or_insert(0);
            *entry += 1;
            *entry
        };
        let behavior = guard
            .by_episode_id
            .get(&episode_id)
            .cloned()
            .ok_or_else(|| Status::not_found(format!("no scenario for episode {episode_id}")))?;
        drop(guard);

        let (episode_number, aired_at) = match behavior {
            ScenarioBehavior::NormalAiring {
                episode_number,
                aired_at,
                ..
            }
            | ScenarioBehavior::BroadcastOnlyNewEpisode {
                episode_number,
                aired_at,
                ..
            } => (episode_number, Some(aired_at)),
            ScenarioBehavior::CatchUpBehindEpisodes {
                new_episodes: listed_episodes,
                ..
            }
            | ScenarioBehavior::FinishedRun {
                episodes: listed_episodes,
                ..
            } => {
                let spec = listed_episodes
                    .into_iter()
                    .find(|ep| ep.episode_id == episode_id)
                    .ok_or_else(|| Status::not_found(format!("missing spec for {episode_id}")))?;
                (spec.episode_number, Some(spec.aired_at))
            }
            ScenarioBehavior::SiblingSkipThenConfirm {
                episode_number,
                aired_at,
                ..
            } => {
                if call_num == 1 {
                    (episode_number, None)
                } else {
                    (episode_number, Some(aired_at))
                }
            }
            ScenarioBehavior::EntersHiatus { .. }
            | ScenarioBehavior::ClearsAirTime { .. }
            | ScenarioBehavior::FailingFetch => {
                return Err(Status::failed_precondition("unexpected episode merge"));
            }
        };

        Ok(Response::new(MergeEpisodeResponse {
            episode: Some(make_episode_proto(
                anime_id,
                episode_id,
                episode_number,
                &format!("Episode {episode_number} (rev {call_num})"),
                aired_at,
            )),
            ..MergeEpisodeResponse::default()
        }))
    }

    async fn merge_character(
        &self,
        _request: Request<MergeCharacterRequest>,
    ) -> Result<Response<MergeCharacterResponse>, Status> {
        Err(Status::unimplemented("unused in e2e"))
    }
}

/// Runs the daily tracking workflow, then waits until the episode's tracker confirms it aired.
async fn track_listed_episode_until_aired(
    client: &Client,
    anime_id: Uuid,
    episode_number: u32,
) -> anyhow::Result<()> {
    client
        .start_workflow(
            TrackEpisodesWorkflow::run,
            (),
            WorkflowStartOptions::new(
                EPISODE_TRACKING_TASK_QUEUE,
                format!("e2e-daily-run-{}", Uuid::now_v7()),
            )
            .build(),
        )
        .await?
        .get_result(WorkflowGetResultOptions::default())
        .await?;
    let outcome: TrackEpisodeOutcome = client
        .get_workflow_handle::<TrackEpisodeWorkflow>(build_track_episode_workflow_id(
            anime_id,
            episode_number,
        ))
        .get_result(WorkflowGetResultOptions::default())
        .await?;
    ensure!(
        outcome == TrackEpisodeOutcome::Aired,
        "episode {episode_number} tracker ended with {outcome:?}, expected Aired"
    );
    Ok(())
}

async fn read_anime(
    pg: &mut PostgresServiceClient<Channel>,
    anime_id: Uuid,
) -> anyhow::Result<Anime> {
    pg.get_anime(GetAnimeRequest {
        anime_id: anime_id.to_string(),
    })
    .await?
    .into_inner()
    .visible_anime
    .and_then(|visible| visible.anime)
    .context("GetAnime returned no anime")
}

/// Lists the episode numbers of one work the next daily run would track.
async fn list_tracked_numbers(
    pg: &mut PostgresServiceClient<Channel>,
    anime_id: Uuid,
) -> anyhow::Result<Vec<i32>> {
    let upcoming = pg
        .list_upcoming_episodes(ListUpcomingEpisodesRequest {
            window_days: 7,
            retry_days: 3,
        })
        .await?
        .into_inner();
    Ok(upcoming
        .episodes
        .into_iter()
        .filter(|episode| episode.anime_id == anime_id.to_string())
        .map(|episode| episode.episode_number)
        .collect())
}

async fn start_controlled_enrichment_server(
    state: Arc<Mutex<ControlledEnrichmentState>>,
) -> anyhow::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr: SocketAddr = listener.local_addr()?;
    let incoming = futures::stream::unfold(listener, |listener| async move {
        let accepted = listener.accept().await.map(|(stream, _addr)| stream);
        Some((accepted, listener))
    });
    let server = ControlledEnrichmentServer { state };
    tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(
                EnrichmentServiceServer::new(server)
                    .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
                    .send_compressed(tonic::codec::CompressionEncoding::Gzip),
            )
            .serve_with_incoming(incoming)
            .await;
    });
    Ok(format!("http://{addr}"))
}

#[tokio::test]
#[ignore = "requires live postgres_service and NATS JetStream"]
async fn e2e_full_lifecycle_all_scenarios_against_real_postgres_service_and_nats()
-> anyhow::Result<()> {
    let mut pg = connect_dev_postgres().await?;
    let bus = connect_dev_nats_bus().await?;
    let mut nats_msgs = subscribe_aired_notifications(&bus).await?;

    let enrich_state = Arc::new(Mutex::new(ControlledEnrichmentState::default()));
    let enrich_endpoint = start_controlled_enrichment_server(enrich_state.clone()).await?;
    let enrich_channel = Channel::from_shared(enrich_endpoint)?.connect().await?;
    let pg_endpoint = read_env_or("POSTGRES_SERVICE_ADDRESS", DEFAULT_DEV_POSTGRES_SERVICE);
    let pg_channel = Channel::from_shared(pg_endpoint)?.connect().await?;

    let env = start_time_skipping_environment()
        .await
        .map_err(|err| anyhow::anyhow!(err))?;
    let client = env.client().clone();
    client
        .connection()
        .operator_service()
        .add_search_attributes(Request::new(AddSearchAttributesRequest {
            search_attributes: HashMap::from([(
                REFRESH_TRIGGER_SEARCH_ATTRIBUTE.to_owned(),
                i32::from(IndexedValueType::Keyword),
            )]),
            namespace: "default".to_owned(),
        }))
        .await
        .context("register RefreshTrigger keyword search attribute on temporal-test-server")?;
    let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;

    let tracking_settings = EpisodeTrackingSettings::new()
        .try_with_window_days(7)?
        .try_with_retry_days(3)?
        .try_with_follow_up_days(vec![1, 3, 7])?
        .with_daily_retries(2)
        .try_with_retry_wait_hours(2)?;
    let refresh_settings = RefreshSettings::new()
        .with_merge_first_wait_seconds(1)
        .with_merge_coalesce_wait_seconds(1);

    let catalogue = GrpcCatalogueAdapter::new(
        build_postgres_client(pg_channel),
        build_enrichment_client(enrich_channel),
    );
    let starter = TemporalWorkflowStarter::new(client.clone());
    let worker_config = UpdateServiceWorkerConfig {
        deployment_version: WorkerDeploymentVersion::builder()
            .deployment_name("update-service".to_owned())
            .build_id("e2e-real-pg".to_owned())
            .build(),
        versioning_behavior: None,
        graceful_shutdown_period: Some(Duration::from_secs(2)),
        ports: UpdateServicePorts::new(catalogue, starter),
        refresh_settings,
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: tracking_settings,
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };

    let update_worker = Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(WorkerQueueSpec::UpdateService, &worker_config)?,
    )?;
    let tracking_worker = Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(WorkerQueueSpec::EpisodeTracking, &worker_config)?,
    )?;
    let mal_worker = Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(
            WorkerQueueSpec::Provider(Provider::Mal),
            &worker_config,
        )?,
    )?;

    let (stop_tx, stop_rx) = watch::channel(false);
    let mut s1 = stop_rx.clone();
    let mut s2 = stop_rx.clone();
    let mut s3 = stop_rx;
    let run_update = update_worker.run_until(async move {
        let _ = s1.wait_for(|done| *done).await;
    });
    let run_tracking = tracking_worker.run_until(async move {
        let _ = s2.wait_for(|done| *done).await;
    });
    let run_mal = mal_worker.run_until(async move {
        let _ = s3.wait_for(|done| *done).await;
    });

    let mut created_anime = Vec::new();
    let test_body = async {
        env.unlock_time_skipping()
            .await
            .map_err(|err| anyhow::anyhow!(err))?;

        let run_tag = (Utc::now().timestamp_millis() % 100_000_000) + 800_000_000;
        let now = Utc::now();
        let old_fetch = now - TimeDelta::minutes(15);
        let mut forbidden_ep_ids = HashSet::new();

        // ------------------------------------------------------------------
        // S1: Happy path
        // ------------------------------------------------------------------
        let ep1_id = Uuid::now_v7();
        let ep1_air = now - TimeDelta::seconds(30);
        let addr1 = format!("{}", run_tag + 1);
        let ep1_addr = format!("{addr1}:5");
        let anime1_id = seed_work_via_grpc(
            &mut pg,
            &addr1,
            old_fetch,
            "E2E Happy Path Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            None,
            vec![EpisodeReference {
                episode_id: ep1_id.to_string(),
                episode_number: 5,
                title: "Ep 5".to_owned(),
                page_sources: vec![make_episode_page_source(&ep1_addr, "Ep 5")],
                list_entries: Vec::new(),
            }],
        )
        .await?;
        created_anime.push(anime1_id);
        save_episode_via_grpc(
            &mut pg,
            anime1_id,
            ep1_id,
            5,
            "Ep 5",
            Some(ep1_air),
            Some(&ep1_addr),
            old_fetch,
        )
        .await?;
        {
            let behavior = ScenarioBehavior::NormalAiring {
                title: "E2E Happy Path Anime".to_owned(),
                episode_id: ep1_id,
                episode_number: 5,
                aired_at: ep1_air,
            };
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr1.clone(), behavior.clone());
            guard.by_anime_id.insert(anime1_id, behavior.clone());
            guard.by_episode_id.insert(ep1_id, behavior);
        }

        let sweep_out: TrackEpisodesOutcome = client
            .start_workflow(
                TrackEpisodesWorkflow::run,
                (),
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    format!("e2e-sweep-s1-{}", Uuid::now_v7()),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(sweep_out.trackers_started >= 1);

        let s1_outcome: TrackEpisodeOutcome = client
            .get_workflow_handle::<TrackEpisodeWorkflow>(build_track_episode_workflow_id(
                anime1_id, 5,
            ))
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(s1_outcome == TrackEpisodeOutcome::Aired);
        let nats1 = wait_for_aired_notification(&mut nats_msgs, ep1_id).await?;
        ensure!(nats1.anime_id == anime1_id.to_string() && nats1.episode_number == 5);
        // The tracker ends once it has asked for the last follow-up, so that merge may still run.
        let merge_deadline = tokio::time::Instant::now() + Duration::from_secs(30);
        let ep1_merges = loop {
            let merge_count = enrich_state
                .lock()
                .expect("lock")
                .episode_merge_counts
                .get(&ep1_id)
                .copied()
                .unwrap_or_default();
            if merge_count >= 4 || tokio::time::Instant::now() >= merge_deadline {
                break merge_count;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        };
        ensure!(
            ep1_merges == 4,
            "S1 expected 1 initial + 3 follow-up episode merges, got {ep1_merges}"
        );

        // S10: Already notified excluded from ListUpcomingEpisodes & exits AlreadyNotified.
        let upcoming_after_s1 = pg
            .list_upcoming_episodes(ListUpcomingEpisodesRequest {
                window_days: 7,
                retry_days: 3,
            })
            .await?
            .into_inner();
        ensure!(
            !upcoming_after_s1
                .episodes
                .iter()
                .any(|e| e.anime_id == anime1_id.to_string() && e.episode_number == 5),
            "already-notified episode still listed"
        );
        let dup_outcome: TrackEpisodeOutcome = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime1_id,
                    episode_number: 5,
                    expected_air_at: dt_to_system(ep1_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    format!("e2e-already-notified-{}", Uuid::now_v7()),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(dup_outcome == TrackEpisodeOutcome::AlreadyNotified);

        // ------------------------------------------------------------------
        // Two-episode run: the first airing announces the next episode, the last finishes the work
        // ------------------------------------------------------------------
        let run_address = format!("{}", run_tag + 9);
        let first_episode = CatchUpEpisodeSpec {
            episode_id: Uuid::now_v7(),
            episode_number: 1,
            page_addr: format!("{run_address}:1"),
            aired_at: Utc::now() - TimeDelta::seconds(30),
        };
        // PostgreSQL runs on the real clock, so the last episode airs a few real seconds from now.
        let last_episode = CatchUpEpisodeSpec {
            episode_id: Uuid::now_v7(),
            episode_number: 2,
            page_addr: format!("{run_address}:2"),
            aired_at: (Utc::now() + TimeDelta::seconds(10)).trunc_subsecs(0),
        };
        let run_title = "E2E Two-Episode Anime".to_owned();
        let run_anime_id = seed_work_via_grpc(
            &mut pg,
            &run_address,
            old_fetch,
            &run_title,
            AnimeStatus::Ongoing,
            Some(2026),
            Some(Broadcast {
                next_episode_number: Some(1),
                next_episode_at: Some(dt_to_proto(first_episode.aired_at)),
                ..Broadcast::default()
            }),
            Vec::new(),
        )
        .await?;
        created_anime.push(run_anime_id);
        let run_episodes = vec![first_episode.clone(), last_episode.clone()];
        let script_run = |behavior: ScenarioBehavior| {
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(run_address.clone(), behavior.clone());
            guard.by_anime_id.insert(run_anime_id, behavior.clone());
            for episode in &run_episodes {
                guard
                    .by_episode_id
                    .insert(episode.episode_id, behavior.clone());
            }
        };

        script_run(ScenarioBehavior::CatchUpBehindEpisodes {
            title: run_title.clone(),
            existing_episodes: Vec::new(),
            new_episodes: run_episodes.clone(),
            next_broadcast_number: last_episode.episode_number,
            next_broadcast_at: last_episode.aired_at,
        });
        track_listed_episode_until_aired(&client, run_anime_id, 1).await?;
        wait_for_aired_notification(&mut nats_msgs, first_episode.episode_id).await?;
        let airing_anime = read_anime(&mut pg, run_anime_id).await?;
        ensure!(airing_anime.status() == AnimeStatus::Ongoing);
        let next_broadcast = airing_anime
            .broadcast
            .context("an airing work keeps its broadcast")?;
        ensure!(next_broadcast.next_episode_number == Some(last_episode.episode_number));
        ensure!(next_broadcast.next_episode_at == Some(dt_to_proto(last_episode.aired_at)));
        ensure!(list_tracked_numbers(&mut pg, run_anime_id).await? == vec![2]);

        script_run(ScenarioBehavior::FinishedRun {
            title: run_title,
            episodes: run_episodes.clone(),
        });
        let until_last_aired = last_episode.aired_at + TimeDelta::seconds(1) - Utc::now();
        tokio::time::sleep(until_last_aired.to_std().unwrap_or_default()).await;
        track_listed_episode_until_aired(&client, run_anime_id, 2).await?;
        wait_for_aired_notification(&mut nats_msgs, last_episode.episode_id).await?;
        let finished_anime = read_anime(&mut pg, run_anime_id).await?;
        ensure!(finished_anime.status() == AnimeStatus::Finished);
        ensure!(
            finished_anime
                .broadcast
                .is_none_or(|broadcast| broadcast.next_episode_number.is_none()
                    && broadcast.next_episode_at.is_none()),
            "a finished work still names a next episode"
        );
        ensure!(
            list_tracked_numbers(&mut pg, run_anime_id)
                .await?
                .is_empty()
        );

        // ------------------------------------------------------------------
        // S2: Broadcast-only new episode
        // ------------------------------------------------------------------
        let ep2_id = Uuid::now_v7();
        let ep2_air = Utc::now() - TimeDelta::seconds(30);
        let addr2 = format!("{}", run_tag + 2);
        let ep2_addr = format!("{addr2}:1120");
        let anime2_id = seed_work_via_grpc(
            &mut pg,
            &addr2,
            old_fetch,
            "E2E Broadcast-Only Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            Some(Broadcast {
                next_episode_number: Some(1120),
                next_episode_at: Some(dt_to_proto(ep2_air)),
                ..Broadcast::default()
            }),
            Vec::new(),
        )
        .await?;
        created_anime.push(anime2_id);
        {
            let behavior = ScenarioBehavior::BroadcastOnlyNewEpisode {
                title: "E2E Broadcast-Only Anime".to_owned(),
                new_episode_id: ep2_id,
                episode_number: 1120,
                page_addr: ep2_addr,
                aired_at: ep2_air,
            };
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr2.clone(), behavior.clone());
            guard.by_anime_id.insert(anime2_id, behavior.clone());
            guard.by_episode_id.insert(ep2_id, behavior);
        }
        let s2_outcome: TrackEpisodeOutcome = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime2_id,
                    episode_number: 1120,
                    expected_air_at: dt_to_system(ep2_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime2_id, 1120),
                )
                .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(s2_outcome == TrackEpisodeOutcome::Aired);
        let nats2 = wait_for_aired_notification(&mut nats_msgs, ep2_id).await?;
        ensure!(nats2.anime_id == anime2_id.to_string() && nats2.episode_number == 1120);
        let ep2_list = pg
            .list_episodes(ListEpisodesRequest {
                anime_id: anime2_id.to_string(),
            })
            .await?
            .into_inner();
        ensure!(ep2_list.episodes.iter().any(|item| {
            item.episode.as_ref().is_some_and(|ep| {
                ep.episode_number == 1120 && ep.id.as_deref() == Some(ep2_id.to_string().as_str())
            })
        }));

        // ------------------------------------------------------------------
        // S8: Anime 3 episodes behind — multi-episode catch-up!
        //     Starts with episodes 1 & 2 stored (notified); RefreshAnimeWorkflow discovers
        //     episodes 3 (-14d), 4 (-7d), 5 (-30s) + broadcast ep 6 (+5d).
        //     Verifies:
        //       - bulk-diff SaveAnime leaves ep 1 & 2 versions untouched
        //       - RefreshAnimeWorkflow fans out RefreshEpisodeWorkflow for ep 3, 4, 5
        //       - PostgreSQL catches up to all 5 merged episodes
        //       - ListUpcomingEpisodes picks up recent ep 5 + upcoming broadcast ep 6,
        //         skipping historical ep 3 & ep 4 (no old notification spam!)
        //       - TrackEpisodeWorkflow confirms ep 5 aired and emits NATS notification!
        // ------------------------------------------------------------------
        let addr8 = format!("{}", run_tag + 8);
        let catchup_ep1 = Uuid::now_v7();
        let catchup_ep2 = Uuid::now_v7();
        let catchup_ep3 = Uuid::now_v7();
        let catchup_ep4 = Uuid::now_v7();
        let catchup_ep5 = Uuid::now_v7();
        forbidden_ep_ids.insert(catchup_ep3.to_string());
        forbidden_ep_ids.insert(catchup_ep4.to_string());

        let existing_catchup_refs = vec![
            EpisodeReference {
                episode_id: catchup_ep1.to_string(),
                episode_number: 1,
                title: "Episode 1".to_owned(),
                page_sources: vec![make_episode_page_source(&format!("{addr8}:1"), "Episode 1")],
                list_entries: vec![EpisodeListEntry {
                    provider: "mal".to_owned(),
                    title: Some("Episode 1".to_owned()),
                    aired_at: None,
                    duration_seconds: Some(1440),
                    is_filler: Some(false),
                    is_recap: Some(false),
                }],
            },
            EpisodeReference {
                episode_id: catchup_ep2.to_string(),
                episode_number: 2,
                title: "Episode 2".to_owned(),
                page_sources: vec![make_episode_page_source(&format!("{addr8}:2"), "Episode 2")],
                list_entries: vec![EpisodeListEntry {
                    provider: "mal".to_owned(),
                    title: Some("Episode 2".to_owned()),
                    aired_at: None,
                    duration_seconds: Some(1440),
                    is_filler: Some(false),
                    is_recap: Some(false),
                }],
            },
        ];
        let anime8_id = seed_work_via_grpc(
            &mut pg,
            &addr8,
            old_fetch,
            "E2E Catch-Up Behind Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            None,
            existing_catchup_refs.clone(),
        )
        .await?;
        created_anime.push(anime8_id);
        for (ep_id, num, days_ago) in [(catchup_ep1, 1, 28), (catchup_ep2, 2, 21)] {
            save_episode_via_grpc(
                &mut pg,
                anime8_id,
                ep_id,
                num,
                &format!("Episode {num}"),
                Some(Utc::now() - TimeDelta::days(days_ago)),
                Some(&format!("{addr8}:{num}")),
                old_fetch,
            )
            .await?;
            pg.mark_episode_aired(MarkEpisodeAiredRequest {
                episode_id: ep_id.to_string(),
            })
            .await?;
            let _ = wait_for_aired_notification(&mut nats_msgs, ep_id).await?;
        }
        let ep1_ver_before = pg
            .load_episode(LoadEpisodeRequest {
                episode_id: catchup_ep1.to_string(),
            })
            .await?
            .into_inner()
            .version;
        let ep2_ver_before = pg
            .load_episode(LoadEpisodeRequest {
                episode_id: catchup_ep2.to_string(),
            })
            .await?
            .into_inner()
            .version;

        let ep5_air = Utc::now() - TimeDelta::seconds(30);
        let ep6_air = Utc::now() + TimeDelta::days(5);
        let new_specs = vec![
            CatchUpEpisodeSpec {
                episode_id: catchup_ep3,
                episode_number: 3,
                page_addr: format!("{addr8}:3"),
                aired_at: Utc::now() - TimeDelta::days(14),
            },
            CatchUpEpisodeSpec {
                episode_id: catchup_ep4,
                episode_number: 4,
                page_addr: format!("{addr8}:4"),
                aired_at: Utc::now() - TimeDelta::days(7),
            },
            CatchUpEpisodeSpec {
                episode_id: catchup_ep5,
                episode_number: 5,
                page_addr: format!("{addr8}:5"),
                aired_at: ep5_air,
            },
        ];
        {
            let behavior = ScenarioBehavior::CatchUpBehindEpisodes {
                title: "E2E Catch-Up Behind Anime".to_owned(),
                existing_episodes: existing_catchup_refs,
                new_episodes: new_specs,
                next_broadcast_number: 6,
                next_broadcast_at: ep6_air,
            };
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr8.clone(), behavior.clone());
            guard.by_anime_id.insert(anime8_id, behavior.clone());
            for ep_id in [catchup_ep3, catchup_ep4, catchup_ep5] {
                guard.by_episode_id.insert(ep_id, behavior.clone());
            }
        }

        // Trigger RefreshAnimeWorkflow (simulating sweep/user refresh catching up a behind anime!).
        let raw_refresh_input = encode_workflow_input(
            client.data_converter().payload_converter(),
            &RefreshEntityInput {
                entity_id: anime8_id,
                trigger: RefreshTrigger::Sweep,
                priority: NonZeroU32::new(3),
                pages_relinked: false,
            },
        )?;
        let refresh_outcome: RefreshAnimeOutcome = client
            .start_workflow(
                RefreshAnimeWorkflow::run,
                raw_refresh_input,
                WorkflowStartOptions::new(
                    UPDATE_SERVICE_TASK_QUEUE,
                    build_refresh_anime_workflow_id(anime8_id),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(refresh_outcome.final_outcome == Some(RefreshOutcome::Succeeded));

        // Wait until all 3 newly discovered episode workflows finish saving into real PostgreSQL!
        let catchup_deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        loop {
            let listed = pg
                .list_episodes(ListEpisodesRequest {
                    anime_id: anime8_id.to_string(),
                })
                .await?
                .into_inner();
            if listed.episodes.len() == 5 {
                let mut numbers: Vec<i32> = listed
                    .episodes
                    .iter()
                    .filter_map(|e| e.episode.as_ref().map(|ep| ep.episode_number))
                    .collect();
                numbers.sort_unstable();
                ensure!(numbers == vec![1, 2, 3, 4, 5]);
                break;
            }
            ensure!(
                tokio::time::Instant::now() < catchup_deadline,
                "timed out waiting for catch-up episodes 3..=5 to merge (currently {})",
                listed.episodes.len()
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        // Verify bulk-diff left episodes 1 & 2 untouched!
        ensure!(
            pg.load_episode(LoadEpisodeRequest {
                episode_id: catchup_ep1.to_string(),
            })
            .await?
            .into_inner()
            .version
                == ep1_ver_before
        );
        ensure!(
            pg.load_episode(LoadEpisodeRequest {
                episode_id: catchup_ep2.to_string(),
            })
            .await?
            .into_inner()
            .version
                == ep2_ver_before
        );

        // Verify ListUpcomingEpisodes picks up recent ep 5 + upcoming broadcast ep 6,
        // and skips historical episodes 1, 2, 3 (-14d), and 4 (-7d)!
        let catchup_upcoming = pg
            .list_upcoming_episodes(ListUpcomingEpisodesRequest {
                window_days: 7,
                retry_days: 3,
            })
            .await?
            .into_inner();
        let anime8_upcoming: Vec<i32> = catchup_upcoming
            .episodes
            .iter()
            .filter(|e| e.anime_id == anime8_id.to_string())
            .map(|e| e.episode_number)
            .collect();
        ensure!(
            anime8_upcoming == vec![5, 6],
            "expected catch-up ListUpcomingEpisodes to return [5, 6] only, got {anime8_upcoming:?}"
        );

        // Track episode 5 -> confirms aired -> real NATS EpisodeAiredNotification!
        let s8_outcome: TrackEpisodeOutcome = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime8_id,
                    episode_number: 5,
                    expected_air_at: dt_to_system(ep5_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime8_id, 5),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(s8_outcome == TrackEpisodeOutcome::Aired);
        let nats8 = wait_for_aired_notification(&mut nats_msgs, catchup_ep5).await?;
        ensure!(nats8.anime_id == anime8_id.to_string() && nats8.episode_number == 5);

        // ------------------------------------------------------------------
        // S3: Late discovery skipping past +1d follow-up
        // ------------------------------------------------------------------
        let ep3_id = Uuid::now_v7();
        let ep3_air = Utc::now() - TimeDelta::days(2);
        let addr3 = format!("{}", run_tag + 3);
        let ep3_addr = format!("{addr3}:8");
        let anime3_id = seed_work_via_grpc(
            &mut pg,
            &addr3,
            Utc::now() - TimeDelta::days(3),
            "E2E Late Discovery Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            None,
            vec![EpisodeReference {
                episode_id: ep3_id.to_string(),
                episode_number: 8,
                title: "Ep 8".to_owned(),
                page_sources: vec![make_episode_page_source(&ep3_addr, "Ep 8")],
                list_entries: Vec::new(),
            }],
        )
        .await?;
        created_anime.push(anime3_id);
        save_episode_via_grpc(
            &mut pg,
            anime3_id,
            ep3_id,
            8,
            "Ep 8",
            Some(ep3_air),
            Some(&ep3_addr),
            Utc::now() - TimeDelta::days(3),
        )
        .await?;
        {
            let behavior = ScenarioBehavior::NormalAiring {
                title: "E2E Late Discovery Anime".to_owned(),
                episode_id: ep3_id,
                episode_number: 8,
                aired_at: ep3_air,
            };
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr3.clone(), behavior.clone());
            guard.by_anime_id.insert(anime3_id, behavior.clone());
            guard.by_episode_id.insert(ep3_id, behavior);
        }
        let s3_outcome: TrackEpisodeOutcome = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime3_id,
                    episode_number: 8,
                    expected_air_at: dt_to_system(ep3_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime3_id, 8),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(s3_outcome == TrackEpisodeOutcome::Aired);
        let _ = wait_for_aired_notification(&mut nats_msgs, ep3_id).await?;
        let ep3_merges = *enrich_state
            .lock()
            .expect("lock")
            .episode_merge_counts
            .get(&ep3_id)
            .unwrap_or(&0);
        ensure!(
            (1..4).contains(&ep3_merges),
            "expected past follow-up(s) to be skipped, got {ep3_merges} episode merges"
        );

        // ------------------------------------------------------------------
        // S4: Sibling batch-drop initial skip
        // ------------------------------------------------------------------
        let ep4_id = Uuid::now_v7();
        let ep4_air = Utc::now() - TimeDelta::seconds(60);
        let addr4 = format!("{}", run_tag + 4);
        let ep4_addr = format!("{addr4}:4");
        let anime4_id = seed_work_via_grpc(
            &mut pg,
            &addr4,
            Utc::now(),
            "E2E Sibling Skip Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            Some(Broadcast {
                next_episode_number: Some(4),
                next_episode_at: Some(dt_to_proto(ep4_air)),
                ..Broadcast::default()
            }),
            vec![EpisodeReference {
                episode_id: ep4_id.to_string(),
                episode_number: 4,
                title: "Ep 4".to_owned(),
                page_sources: vec![make_episode_page_source(&ep4_addr, "Ep 4")],
                list_entries: Vec::new(),
            }],
        )
        .await?;
        created_anime.push(anime4_id);
        // Record a completed work refresh (just as a sibling episode tracker's RefreshAnimeWorkflow
        // would) so anime.refreshed_at > ep4_air and work_refreshed_at triggers the round-0 skip!
        pg.record_refresh(RecordRefreshRequest {
            entity_type: ProtoEntity::Anime as i32,
            entity_id: anime4_id.to_string(),
            outcome: ProtoRefreshOutcome::Succeeded as i32,
            refresh_after: Some(prost_types::Duration {
                seconds: 86_400,
                nanos: 0,
            }),
            loaded_version: None,
            has_nothing_to_merge: false,
        })
        .await
        .context("RecordRefresh for sibling skip setup")?;
        save_episode_via_grpc(
            &mut pg,
            anime4_id,
            ep4_id,
            4,
            "Ep 4",
            None,
            Some(&ep4_addr),
            old_fetch,
        )
        .await?;
        {
            let behavior = ScenarioBehavior::SiblingSkipThenConfirm {
                title: "E2E Sibling Skip Anime".to_owned(),
                episode_id: ep4_id,
                episode_number: 4,
                aired_at: ep4_air,
            };
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr4.clone(), behavior.clone());
            guard.by_anime_id.insert(anime4_id, behavior.clone());
            guard.by_episode_id.insert(ep4_id, behavior);
        }
        let s4_outcome: TrackEpisodeOutcome = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime4_id,
                    episode_number: 4,
                    expected_air_at: dt_to_system(ep4_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime4_id, 4),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(s4_outcome == TrackEpisodeOutcome::Aired);
        let _ = wait_for_aired_notification(&mut nats_msgs, ep4_id).await?;
        let s4_work_fetches = *enrich_state
            .lock()
            .expect("lock")
            .anime_fetch_counts
            .get(&addr4)
            .unwrap_or(&0);
        ensure!(
            s4_work_fetches == 1,
            "expected exactly 1 work fetch (round 0 skipped, round 1 fetched), got {s4_work_fetches}"
        );

        // ------------------------------------------------------------------
        // S5: Hiatus covering today UTC
        // ------------------------------------------------------------------
        let addr5 = format!("{}", run_tag + 5);
        let ep5_hiatus_air = Utc::now() - TimeDelta::seconds(30);
        let anime5_id = seed_work_via_grpc(
            &mut pg,
            &addr5,
            old_fetch,
            "E2E Hiatus Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            Some(Broadcast {
                next_episode_number: Some(6),
                next_episode_at: Some(dt_to_proto(ep5_hiatus_air)),
                ..Broadcast::default()
            }),
            Vec::new(),
        )
        .await?;
        created_anime.push(anime5_id);
        let today = Utc::now().date_naive();
        {
            let behavior = ScenarioBehavior::EntersHiatus {
                title: "E2E Hiatus Anime".to_owned(),
                hiatus_from: (today - TimeDelta::days(1)).format("%Y-%m-%d").to_string(),
                hiatus_until: (today + TimeDelta::days(7)).format("%Y-%m-%d").to_string(),
            };
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr5.clone(), behavior.clone());
            guard.by_anime_id.insert(anime5_id, behavior);
        }
        let s5_outcome: TrackEpisodeOutcome = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime5_id,
                    episode_number: 6,
                    expected_air_at: dt_to_system(ep5_hiatus_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime5_id, 6),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(s5_outcome == TrackEpisodeOutcome::OnHiatus);

        // ------------------------------------------------------------------
        // S6: Cleared air time without broadcast advance
        // ------------------------------------------------------------------
        let addr6 = format!("{}", run_tag + 6);
        let ep6_cleared_air = Utc::now() - TimeDelta::seconds(30);
        let anime6_id = seed_work_via_grpc(
            &mut pg,
            &addr6,
            old_fetch,
            "E2E Cleared Air Time Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            Some(Broadcast {
                next_episode_number: Some(7),
                next_episode_at: Some(dt_to_proto(ep6_cleared_air)),
                ..Broadcast::default()
            }),
            Vec::new(),
        )
        .await?;
        created_anime.push(anime6_id);
        {
            let behavior = ScenarioBehavior::ClearsAirTime {
                title: "E2E Cleared Air Time Anime".to_owned(),
                episode_number: 7,
            };
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr6.clone(), behavior.clone());
            guard.by_anime_id.insert(anime6_id, behavior);
        }
        let s6_outcome: TrackEpisodeOutcome = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime6_id,
                    episode_number: 7,
                    expected_air_at: dt_to_system(ep6_cleared_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime6_id, 7),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(s6_outcome == TrackEpisodeOutcome::NoAirTime);

        // ------------------------------------------------------------------
        // S7: Exhausted retries after provider fetch failure
        // ------------------------------------------------------------------
        let ep7_id = Uuid::now_v7();
        forbidden_ep_ids.insert(ep7_id.to_string());
        let addr7 = format!("{}", run_tag + 7);
        let ep7_air = Utc::now() - TimeDelta::seconds(30);
        let anime7_id = seed_work_via_grpc(
            &mut pg,
            &addr7,
            old_fetch,
            "E2E Exhausted Retries Anime",
            AnimeStatus::Ongoing,
            Some(2026),
            None,
            vec![EpisodeReference {
                episode_id: ep7_id.to_string(),
                episode_number: 9,
                title: "Ep 9".to_owned(),
                page_sources: Vec::new(),
                list_entries: Vec::new(),
            }],
        )
        .await?;
        created_anime.push(anime7_id);
        save_episode_via_grpc(
            &mut pg,
            anime7_id,
            ep7_id,
            9,
            "Ep 9",
            Some(ep7_air),
            None,
            old_fetch,
        )
        .await?;
        {
            let mut guard = enrich_state.lock().expect("lock");
            guard
                .by_anime_address
                .insert(addr7.clone(), ScenarioBehavior::FailingFetch);
            guard
                .by_anime_id
                .insert(anime7_id, ScenarioBehavior::FailingFetch);
        }
        let s7_err = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime7_id,
                    episode_number: 9,
                    expected_air_at: dt_to_system(ep7_air),
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime7_id, 9),
                )
                .build(),
            )
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await
            .expect_err("S7 must fail non-retryably after exhausting retries");
        let s7_err_text = format!("{s7_err:?}");
        ensure!(
            s7_err_text.contains(&anime7_id.to_string()) && s7_err_text.contains("2 daily retries"),
            "S7 failure must name anime ID and retry count: {s7_err_text}"
        );
        let s7_airing = pg
            .get_episode_airing(GetEpisodeAiringRequest {
                anime_id: anime7_id.to_string(),
                episode_number: 9,
            })
            .await?
            .into_inner();
        ensure!(!s7_airing.has_aired_notification);

        // Verify zero spurious NATS events arrived for non-airing or historical catch-up episodes!
        assert_no_aired_notification_for(&mut nats_msgs, &forbidden_ep_ids).await?;
        Ok(())
    };

    let test_result = async {
        let out = test_body.await;
        stop_tx.send_replace(true);
        out
    };
    let (u_res, t_res, m_res, body_res) =
        tokio::join!(run_update, run_tracking, run_mal, test_result);
    cleanup_anime(&mut pg, &created_anime).await;
    let shutdown_res = env.shutdown().await.map_err(|err| anyhow::anyhow!(err));
    u_res?;
    t_res?;
    m_res?;
    shutdown_res?;
    body_res
}
