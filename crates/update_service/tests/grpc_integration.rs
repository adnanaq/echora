//! Integration tests for `GrpcCatalogueAdapter`, `build_*_client`, and `TemporalWorkflowStarter`.

#![expect(
    clippy::too_many_lines,
    reason = "integration test covers full gRPC roundtrip assertions"
)]

mod support;

use std::collections::BTreeSet;
use std::error::Error as _;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use anyhow::Context as _;
use echora_domain::{EntityType, PageKey, Provider};
use echora_protos::postgres_service_proto::v1::{
    AnimeSourcePage, DueEntity as ProtoDueEntity, DuePage, EntityPage, GetEpisodeAiringResponse,
    ListDuePagesRequest, PageOwner, UpcomingEpisode as ProtoUpcomingEpisode,
};
use echora_protos::shared_proto::v1::{EntityType as ProtoEntityType, PageKey as ProtoPageKey};
use futures::future::BoxFuture;
use support::{MockCatalogueState, start_configurable_mock_grpc_server};
use temporal_workflows::testing::start_local_environment;
use temporal_workflows::{
    BudgetedPage, BulkRefreshSettings, CatalogueDataPort, CountedRuns, DEFAULT_ANIDB_DAILY_BUDGET,
    DeleteAnimeAttempt, DueCursor, DueEntitiesRequest, DueEntity, EntityFetchTarget, EpisodeAiring,
    EpisodeTrackingSettings, FetchBudgetedPagesWorkflow, FetchRequestedUpdate, MergeAttemptOutcome,
    MergeEntityOutput, NewAnime, PageMove, PageRename, PortError, RecordRefreshInput,
    RefreshAnimeWorkflow, RefreshCharacterWorkflow, RefreshEpisodeWorkflow, RefreshOutcome,
    RefreshPageOutput, RefreshSettings, RefreshState, RefreshTarget, RefreshTrigger,
    SeedLoadDataPort, StartEntityWorkflowsInput, TrackEpisodeInput, TrackEpisodeWorkflow,
    UpcomingEpisode, UpdateServicePorts, UpdateServiceWorkerConfig, WorkerQueueSpec,
    WorkflowStarterPort, WriteSynopsisWorkflow, build_budgeted_fetch_workflow_id,
    build_refresh_anime_workflow_id, build_refresh_character_workflow_id,
    build_refresh_episode_workflow_id, build_track_episode_workflow_id,
    build_update_service_worker_options, build_write_synopsis_workflow_id,
};
use temporalio_client::errors::{
    WorkflowStartError, WorkflowUpdateError, WorkflowUpdateWithStartError,
};
use temporalio_client::{
    Client, WorkflowDescribeOptions, WorkflowFetchHistoryOptions, WorkflowHandle,
};
use temporalio_common::data_converters::PayloadConversionError;
use temporalio_common::protos::temporal::api::failure::v1::Failure;
use temporalio_common::protos::temporal::api::history::v1::history_event::Attributes;
use temporalio_common::worker::WorkerDeploymentVersion;
use temporalio_sdk::Worker;
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use tokio::sync::Notify;
use tonic::metadata::MetadataValue;
use tonic::transport::Channel;
use tonic::{Code, Status};
use update_service::{
    FETCH_ERROR_METADATA_KEY, FETCH_ERROR_PROVIDER_BLOCKED, FETCH_ERROR_PROVIDER_ERROR_RESPONSE,
    FETCH_ERROR_PROVIDER_UNREACHABLE, GrpcCatalogueAdapter, TemporalWorkflowStarter,
    build_enrichment_client, build_postgres_client, map_grpc_status, map_workflow_start_error,
    map_workflow_update_with_start_error, start_budgeted_fetchers,
};
use uuid::Uuid;

#[test]
fn map_grpc_status_classifies_permanent_blocked_and_transient_codes_and_keeps_source() {
    for code in [
        Code::InvalidArgument,
        Code::NotFound,
        Code::PermissionDenied,
        Code::ResourceExhausted,
        Code::FailedPrecondition,
        Code::Unimplemented,
        Code::DataLoss,
    ] {
        let err = map_grpc_status(Status::new(code, "permanent"));
        assert!(err.is_non_retryable(), "{code:?} must be non-retryable");
        let source = err
            .source()
            .and_then(|src| src.downcast_ref::<Status>())
            .expect("PortError must retain tonic::Status source");
        assert_eq!(source.code(), code);
    }

    for code in [
        Code::Cancelled,
        Code::Unavailable,
        Code::DeadlineExceeded,
        Code::Internal,
    ] {
        let err = map_grpc_status(Status::new(code, "transient"));
        assert!(err.is_retryable(), "{code:?} must be retryable");
        let source = err
            .source()
            .and_then(|src| src.downcast_ref::<Status>())
            .expect("PortError must retain tonic::Status source");
        assert_eq!(source.code(), code);
    }

    let mut blocked_status = Status::unavailable("HTTP 423");
    blocked_status.metadata_mut().insert(
        FETCH_ERROR_METADATA_KEY,
        MetadataValue::from_static(FETCH_ERROR_PROVIDER_BLOCKED),
    );
    let blocked_err = map_grpc_status(blocked_status);
    assert!(blocked_err.is_provider_blocked());
    assert!(blocked_err.source().is_some());

    let mut unreachable_status = Status::unavailable("anidb did not answer");
    unreachable_status.metadata_mut().insert(
        FETCH_ERROR_METADATA_KEY,
        MetadataValue::from_static(FETCH_ERROR_PROVIDER_UNREACHABLE),
    );
    let unreachable_err = map_grpc_status(unreachable_status);
    assert!(unreachable_err.is_provider_unreachable());
    assert!(unreachable_err.is_retryable());

    let mut unknown_status = Status::unavailable("busy");
    unknown_status.metadata_mut().insert(
        FETCH_ERROR_METADATA_KEY,
        MetadataValue::from_static("something_else"),
    );
    let mut error_response_status = Status::unavailable("anidb answered error 302");
    error_response_status.metadata_mut().insert(
        FETCH_ERROR_METADATA_KEY,
        MetadataValue::from_static(FETCH_ERROR_PROVIDER_ERROR_RESPONSE),
    );
    let error_response_err = map_grpc_status(error_response_status);
    assert!(error_response_err.is_provider_error_response());
    assert!(error_response_err.is_retryable() && !error_response_err.is_provider_unreachable());

    let unknown_err = map_grpc_status(unknown_status);
    assert!(unknown_err.is_retryable() && !unknown_err.is_provider_unreachable());
}

#[tokio::test]
async fn grpc_catalogue_adapter_covers_happy_blocked_transient_aborted_and_page_sources()
-> anyhow::Result<()> {
    let created_ep_id = Uuid::now_v7();
    let updated_ep_id = Uuid::now_v7();
    let state = Arc::new(Mutex::new(MockCatalogueState {
        pages: vec![
            EntityPage {
                page_key: Some(ProtoPageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Anime as i32,
                    address: "1".to_owned(),
                }),
                is_partial_source: false,
                fetched_at: None,
                is_dead: false,
                fetch_failed_at: None,
                fetch_failures: 0,
                missing_last_at: Some(prost_types::Timestamp {
                    seconds: 1_700_000_000,
                    nanos: 0,
                }),
            },
            EntityPage {
                page_key: Some(ProtoPageKey {
                    provider: "kitsu".to_owned(),
                    entity_type: ProtoEntityType::Episode as i32,
                    address: "e1".to_owned(),
                }),
                is_partial_source: false,
                fetched_at: None,
                is_dead: false,
                fetch_failed_at: None,
                fetch_failures: 0,
                missing_last_at: None,
            },
            EntityPage {
                page_key: Some(ProtoPageKey {
                    provider: "anilist".to_owned(),
                    entity_type: ProtoEntityType::Character as i32,
                    address: "3".to_owned(),
                }),
                is_partial_source: true,
                fetched_at: None,
                is_dead: false,
                fetch_failed_at: None,
                fetch_failures: 0,
                missing_last_at: None,
            },
        ],
        merge_version: Some(3),
        created_episode_ids: vec![created_ep_id],
        updated_episode_ids: vec![updated_ep_id],
        ..MockCatalogueState::default()
    }));

    let endpoint = start_configurable_mock_grpc_server(state.clone()).await?;
    let pg_channel = Channel::from_shared(endpoint.clone())?.connect().await?;
    let enr_channel = Channel::from_shared(endpoint)?.connect().await?;

    let adapter = GrpcCatalogueAdapter::new(
        build_postgres_client(pg_channel),
        build_enrichment_client(enr_channel),
    );
    let anime_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    let character_id = Uuid::now_v7();

    state.lock().expect("lock").is_merge_requested = true;
    for (entity_type, entity_id) in [
        (EntityType::Anime, anime_id),
        (EntityType::Episode, episode_id),
        (EntityType::Character, character_id),
    ] {
        let listed = adapter
            .load_refresh_state(entity_type, entity_id)
            .await?
            .context("the mock entity exists")?;
        assert_eq!(listed.pages.len(), 3);
        assert_eq!(listed.merge_version, Some(3));
        assert_eq!(listed.version, 1);
        assert!(listed.is_merge_requested);
        assert_eq!(
            listed
                .pages
                .iter()
                .map(|page| page.missing_last_at_epoch_seconds)
                .collect::<Vec<_>>(),
            [Some(1_700_000_000), None, None]
        );
    }
    assert!(format!("{adapter:?}").contains("GrpcCatalogueAdapter"));
    state.lock().expect("lock").is_merge_requested = false;

    state.lock().expect("lock").invalid_page_provider = true;
    let invalid_err = adapter
        .load_refresh_state(EntityType::Anime, anime_id)
        .await
        .expect_err("unknown provider must fail non-retryably");
    assert!(invalid_err.is_non_retryable());
    state.lock().expect("lock").invalid_page_provider = false;

    state.lock().expect("lock").invalid_page_entity_type = true;
    let bad_entity_err = adapter
        .load_refresh_state(EntityType::Anime, anime_id)
        .await
        .expect_err("unspecified entity_type must fail non-retryably");
    assert!(bad_entity_err.is_non_retryable());
    state.lock().expect("lock").invalid_page_entity_type = false;

    state.lock().expect("lock").missing_page_key = true;
    let missing_key_err = adapter
        .load_refresh_state(EntityType::Anime, anime_id)
        .await
        .expect_err("missing page_key must fail non-retryably");
    assert!(missing_key_err.is_non_retryable());
    state.lock().expect("lock").missing_page_key = false;

    let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "1").expect("valid page key");
    let refreshed = adapter
        .fetch_and_store_page(page_key.clone(), Duration::from_secs(3600))
        .await?;
    assert!(refreshed.has_changed);
    assert!(!refreshed.has_failed);
    assert!(refreshed.has_stored_responses);
    assert!(adapter.max_message_bytes_seen() > 0);

    let clamped_duration_refresh = adapter
        .fetch_and_store_page(page_key.clone(), Duration::MAX)
        .await?;
    assert!(clamped_duration_refresh.has_stored_responses);

    state.lock().expect("lock").fail_fetch_page_transient = true;
    let transient_err = adapter
        .fetch_and_store_page(page_key.clone(), Duration::from_secs(3600))
        .await
        .expect_err("transient error must propagate for Temporal retries");
    assert!(transient_err.is_retryable());
    assert!(!transient_err.is_internal_service_unreachable());
    state.lock().expect("lock").fail_fetch_page_transient = false;

    state.lock().expect("lock").fail_fetch_page_blocked = true;
    let blocked_err = adapter
        .fetch_and_store_page(page_key.clone(), Duration::from_secs(3600))
        .await
        .expect_err("blocked error must surface as provider_blocked");
    assert!(blocked_err.is_provider_blocked());
    state.lock().expect("lock").fail_fetch_page_blocked = false;

    let failed_at = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    for (entity_type, address) in [
        (EntityType::Anime, "1"),
        (EntityType::Episode, "1:1"),
        (EntityType::Character, "1"),
    ] {
        adapter
            .record_page_failure(
                PageKey::new(Provider::Mal, entity_type, address).expect("valid page key"),
                failed_at,
            )
            .await?;
    }
    {
        let guard = state.lock().expect("lock");
        let last_stored = guard.stored_pages.last().expect("recorded failure page");
        assert_eq!(last_stored.responses.len(), 0);
        assert!(!last_stored.is_not_found);
        assert_eq!(
            last_stored.fetched_at.as_ref().map(|ts| ts.seconds),
            Some(1_700_000_000)
        );
    }

    let saved = adapter
        .merge_entity_attempt(EntityType::Anime, anime_id, 2)
        .await?;
    match saved {
        MergeAttemptOutcome::Saved(output) => {
            assert!(output.has_changed);
            assert!(!output.has_changed_synopses);
            assert_eq!(output.created_episode_ids, vec![created_ep_id]);
            assert_eq!(output.updated_episode_ids, vec![updated_ep_id]);
        }
        MergeAttemptOutcome::VersionConflict(msg) => panic!("unexpected conflict: {msg}"),
    }
    let episode_saved = adapter
        .merge_entity_attempt(EntityType::Episode, episode_id, 2)
        .await?;
    assert!(matches!(
        episode_saved,
        MergeAttemptOutcome::Saved(out) if out.has_changed
    ));
    let character_saved = adapter
        .merge_entity_attempt(EntityType::Character, character_id, 2)
        .await?;
    assert!(matches!(
        character_saved,
        MergeAttemptOutcome::Saved(out) if out.has_changed
    ));
    {
        let guard = state.lock().expect("lock");
        assert_eq!(guard.saved_page_sources.len(), 1);
        assert_eq!(guard.saved_episode_page_sources.len(), 1);
        assert_eq!(guard.saved_character_page_sources.len(), 1);
        assert_eq!(guard.merged_episode_numbers, vec![5]);
        assert_eq!(guard.saved_merge_versions, vec![2, 2, 2]);
    }

    state.lock().expect("lock").invalid_created_episode_id = true;
    let bad_episode_uuid = adapter
        .merge_entity_attempt(EntityType::Anime, anime_id, 2)
        .await
        .expect_err("corrupt episode UUID from SaveAnime must fail non-retryably");
    assert!(bad_episode_uuid.is_non_retryable());
    state.lock().expect("lock").invalid_created_episode_id = false;

    state.lock().expect("lock").aborted_save = true;
    for (entity_type, entity_id) in [
        (EntityType::Anime, anime_id),
        (EntityType::Episode, episode_id),
        (EntityType::Character, character_id),
    ] {
        let conflicted = adapter
            .merge_entity_attempt(entity_type, entity_id, 2)
            .await?;
        assert!(matches!(
            conflicted,
            MergeAttemptOutcome::VersionConflict(_)
        ));
    }
    state.lock().expect("lock").aborted_save = false;

    state.lock().expect("lock").fail_save_invalid = true;
    for (entity_type, entity_id) in [
        (EntityType::Anime, anime_id),
        (EntityType::Episode, episode_id),
        (EntityType::Character, character_id),
    ] {
        let invalid_save = adapter
            .merge_entity_attempt(entity_type, entity_id, 0)
            .await
            .expect_err("invalid save must fail non-retryably");
        assert!(invalid_save.is_non_retryable());
    }
    state.lock().expect("lock").fail_save_invalid = false;

    for (entity_type, entity_id, outcome, refresh_after, loaded_version) in [
        (
            EntityType::Anime,
            anime_id,
            RefreshOutcome::Succeeded,
            Duration::from_hours(168),
            Some(5),
        ),
        (
            EntityType::Episode,
            episode_id,
            RefreshOutcome::PagesFailed,
            Duration::from_secs(7_200),
            None,
        ),
        (
            EntityType::Character,
            character_id,
            RefreshOutcome::Failed,
            Duration::ZERO,
            None,
        ),
    ] {
        adapter
            .record_refresh(RecordRefreshInput {
                entity_type,
                entity_id,
                outcome,
                refresh_after,
                loaded_version,
                has_nothing_to_merge: loaded_version.is_some(),
            })
            .await?;
    }
    {
        let guard = state.lock().expect("lock");
        assert_eq!(guard.recorded.len(), 3);
        assert_eq!(
            guard.recorded_refresh_after_seconds,
            vec![604_800, 7_200, 0]
        );
        assert_eq!(
            guard.recorded_refresh_versions,
            vec![(Some(5), true), (None, false), (None, false)]
        );
    }

    let cursor_entity_id = Uuid::now_v7();
    let due_now_id = Uuid::now_v7();
    let due_later_id = Uuid::now_v7();
    let due_later_at = SystemTime::UNIX_EPOCH + Duration::new(1_700_000_100, 387_537_000);
    let cursor_at = SystemTime::UNIX_EPOCH + Duration::new(1_700_000_000, 706_914_000);
    let due_before = SystemTime::UNIX_EPOCH + Duration::new(1_700_000_500, 123_456_000);
    state.lock().expect("lock").due_entities = vec![
        ProtoDueEntity {
            entity_id: due_now_id.to_string(),
            next_refresh_at: None,
        },
        ProtoDueEntity {
            entity_id: due_later_id.to_string(),
            next_refresh_at: Some(prost_types::Timestamp::from(due_later_at)),
        },
    ];
    let due_entities = adapter
        .list_due_entities(DueEntitiesRequest {
            entity_type: EntityType::Episode,
            due_before,
            on_demand_refresh_age_years: 30,
            page_size: 2,
            previous_page_cursor: Some(DueCursor {
                next_refresh_at: Some(cursor_at),
                entity_id: cursor_entity_id,
            }),
            merge_version: 4,
        })
        .await?;
    assert_eq!(
        due_entities,
        vec![
            DueEntity {
                entity_id: due_now_id,
                next_refresh_at: None,
            },
            DueEntity {
                entity_id: due_later_id,
                next_refresh_at: Some(due_later_at),
            },
        ]
    );
    {
        let guard = state.lock().expect("lock");
        let due_request = guard.due_requests.last().expect("due request sent");
        assert_eq!(due_request.entity_type, i32::from(ProtoEntityType::Episode));
        assert_eq!(
            due_request.due_before,
            Some(prost_types::Timestamp::from(due_before))
        );
        assert_eq!(due_request.on_demand_refresh_age_years, 30);
        assert_eq!(due_request.page_size, 2);
        assert_eq!(due_request.merge_version, 4);
        let sent_cursor = due_request
            .previous_page_cursor
            .as_ref()
            .expect("cursor sent");
        assert_eq!(sent_cursor.entity_id, cursor_entity_id.to_string());
        assert_eq!(
            sent_cursor.next_refresh_at,
            Some(prost_types::Timestamp::from(cursor_at))
        );
    }
    let first_page = adapter
        .list_due_entities(DueEntitiesRequest {
            entity_type: EntityType::Anime,
            due_before,
            on_demand_refresh_age_years: 0,
            page_size: 1_000,
            previous_page_cursor: None,
            merge_version: 1,
        })
        .await?;
    assert_eq!(first_page.len(), 2);
    assert!(
        state
            .lock()
            .expect("lock")
            .due_requests
            .last()
            .is_some_and(|due_request| due_request.previous_page_cursor.is_none())
    );
    let oversized_page_err = adapter
        .list_due_entities(DueEntitiesRequest {
            entity_type: EntityType::Anime,
            due_before: SystemTime::UNIX_EPOCH,
            on_demand_refresh_age_years: 0,
            page_size: u32::MAX,
            previous_page_cursor: None,
            merge_version: 1,
        })
        .await
        .expect_err("a page size beyond int32 must be refused before sending");
    assert!(oversized_page_err.is_non_retryable());
    state.lock().expect("lock").due_entities = vec![ProtoDueEntity {
        entity_id: "not-a-uuid".to_owned(),
        next_refresh_at: None,
    }];
    let malformed_due_err = adapter
        .list_due_entities(DueEntitiesRequest {
            entity_type: EntityType::Anime,
            due_before: SystemTime::UNIX_EPOCH,
            on_demand_refresh_age_years: 0,
            page_size: 1,
            previous_page_cursor: None,
            merge_version: 1,
        })
        .await
        .expect_err("a malformed entity ID must fail non-retryably");
    assert!(malformed_due_err.is_non_retryable());
    state.lock().expect("lock").due_entities = vec![ProtoDueEntity {
        entity_id: due_now_id.to_string(),
        next_refresh_at: Some(prost_types::Timestamp {
            seconds: i64::MIN,
            nanos: 0,
        }),
    }];
    let malformed_time_err = adapter
        .list_due_entities(DueEntitiesRequest {
            entity_type: EntityType::Anime,
            due_before: SystemTime::UNIX_EPOCH,
            on_demand_refresh_age_years: 0,
            page_size: 1,
            previous_page_cursor: None,
            merge_version: 1,
        })
        .await
        .expect_err("a time outside the system range must fail non-retryably");
    assert!(malformed_time_err.is_non_retryable());

    let requested_merge_id = Uuid::now_v7();
    state.lock().expect("lock").requested_merge_ids = vec![requested_merge_id.to_string()];
    let requested_merges = adapter
        .list_requested_merges(EntityType::Character, 250)
        .await?;
    assert_eq!(requested_merges, vec![requested_merge_id]);
    {
        let guard = state.lock().expect("lock");
        let merge_request = guard
            .requested_merge_requests
            .last()
            .expect("requested-merge request sent");
        assert_eq!(
            merge_request.entity_type,
            i32::from(ProtoEntityType::Character)
        );
        assert_eq!(merge_request.limit, 250);
    }
    let oversized_limit_err = adapter
        .list_requested_merges(EntityType::Anime, u32::MAX)
        .await
        .expect_err("a limit beyond int32 must be refused before sending");
    assert!(oversized_limit_err.is_non_retryable());
    state.lock().expect("lock").requested_merge_ids = vec!["bad".to_owned()];
    let malformed_merge_err = adapter
        .list_requested_merges(EntityType::Anime, 1)
        .await
        .expect_err("a malformed entity ID must fail non-retryably");
    assert!(malformed_merge_err.is_non_retryable());

    state.lock().expect("lock").empty_fetch_page = true;
    let missing_page_err = adapter
        .fetch_and_store_page(page_key.clone(), Duration::ZERO)
        .await
        .expect_err("missing page must fail non-retryably");
    assert!(missing_page_err.is_non_retryable());
    state.lock().expect("lock").empty_fetch_page = false;

    state.lock().expect("lock").fail_enrichment_invalid = true;
    for (entity_type, entity_id) in [
        (EntityType::Anime, anime_id),
        (EntityType::Episode, episode_id),
        (EntityType::Character, character_id),
    ] {
        let bad_merge_err = adapter
            .merge_entity_attempt(entity_type, entity_id, 1)
            .await
            .expect_err("invalid_argument merge must fail non-retryably");
        assert!(bad_merge_err.is_non_retryable());
    }
    state.lock().expect("lock").fail_enrichment_invalid = false;

    state
        .lock()
        .expect("lock")
        .fail_load_refresh_state_unavailable = true;
    let unavailable_err = adapter
        .load_refresh_state(EntityType::Anime, anime_id)
        .await
        .expect_err("an unavailable service must fail the load");
    assert!(unavailable_err.is_retryable());
    state
        .lock()
        .expect("lock")
        .fail_load_refresh_state_unavailable = false;

    state.lock().expect("lock").fail_postgres_data_loss = true;
    let load_calls_before = state.lock().expect("lock").seed_load.load_anime_calls;
    for corrupt_data_err in [
        adapter
            .load_refresh_state(EntityType::Anime, anime_id)
            .await
            .expect_err("unreadable stored data must fail the refresh state"),
        adapter
            .load_anime_version(anime_id)
            .await
            .expect_err("unreadable stored data must fail the version read"),
        adapter
            .merge_entity_attempt(EntityType::Anime, anime_id, 2)
            .await
            .expect_err("unreadable stored data must fail the merge"),
    ] {
        assert!(corrupt_data_err.is_non_retryable(), "{corrupt_data_err}");
        assert!(
            corrupt_data_err
                .to_string()
                .contains("corrupt stored data: page of anime 1"),
            "{corrupt_data_err}"
        );
    }
    assert_eq!(
        state.lock().expect("lock").seed_load.load_anime_calls,
        load_calls_before + 1,
        "the adapter must not ask again"
    );
    state.lock().expect("lock").fail_postgres_data_loss = false;

    state.lock().expect("lock").fail_postgres_not_found = true;
    assert_eq!(
        adapter
            .load_refresh_state(EntityType::Anime, anime_id)
            .await?,
        None
    );
    assert!(
        adapter
            .record_page_failure(page_key, failed_at)
            .await
            .is_err()
    );
    for (entity_type, entity_id) in [
        (EntityType::Anime, anime_id),
        (EntityType::Episode, episode_id),
        (EntityType::Character, character_id),
    ] {
        assert!(
            adapter
                .merge_entity_attempt(entity_type, entity_id, 1)
                .await
                .is_err()
        );
    }
    assert!(
        adapter
            .record_refresh(RecordRefreshInput {
                entity_type: EntityType::Anime,
                entity_id: anime_id,
                outcome: RefreshOutcome::Succeeded,
                refresh_after: Duration::from_secs(60),
                loaded_version: None,
                has_nothing_to_merge: false,
            })
            .await
            .is_err()
    );
    let refused_due_err = adapter
        .list_due_entities(DueEntitiesRequest {
            entity_type: EntityType::Anime,
            due_before: SystemTime::UNIX_EPOCH,
            on_demand_refresh_age_years: 0,
            page_size: 1,
            previous_page_cursor: None,
            merge_version: 1,
        })
        .await
        .expect_err("INVALID_ARGUMENT from ListDueEntities must fail");
    assert!(refused_due_err.is_non_retryable());
    let refused_merge_err = adapter
        .list_requested_merges(EntityType::Anime, 1)
        .await
        .expect_err("INVALID_ARGUMENT from ListRequestedMerges must fail");
    assert!(refused_merge_err.is_non_retryable());

    Ok(())
}

#[test]
fn map_workflow_start_and_update_errors_classify_permanent_and_transient_variants() {
    let payload_err = map_workflow_start_error(WorkflowStartError::PayloadConversion(
        PayloadConversionError::EncodingError("bad payload".into()),
    ));
    assert!(payload_err.is_non_retryable());
    assert!(payload_err.source().is_some());

    let already_started = map_workflow_start_error(WorkflowStartError::AlreadyStarted {
        run_id: Some("run-1".to_owned()),
        source: Status::already_exists("exists"),
    });
    assert!(already_started.is_non_retryable());

    let permanent_rpc =
        map_workflow_start_error(WorkflowStartError::Rpc(Status::invalid_argument("bad")));
    assert!(permanent_rpc.is_non_retryable());

    let transient_rpc =
        map_workflow_start_error(WorkflowStartError::Rpc(Status::unavailable("down")));
    assert!(transient_rpc.is_retryable());

    let update_start_err =
        map_workflow_update_with_start_error(WorkflowUpdateWithStartError::Start(
            WorkflowStartError::Rpc(Status::failed_precondition("missing search attribute")),
        ));
    assert!(update_start_err.is_non_retryable());

    let update_payload_err =
        map_workflow_update_with_start_error(WorkflowUpdateWithStartError::PayloadConversion(
            PayloadConversionError::EncodingError("bad update".into()),
        ));
    assert!(update_payload_err.is_non_retryable());

    let update_rejected = map_workflow_update_with_start_error(
        WorkflowUpdateWithStartError::Update(WorkflowUpdateError::Failed(Box::new(Failure {
            message: "priority out of range".to_owned(),
            ..Failure::default()
        }))),
    );
    assert!(update_rejected.is_non_retryable());

    let update_not_found =
        map_workflow_update_with_start_error(WorkflowUpdateWithStartError::Update(
            WorkflowUpdateError::NotFound(Status::not_found("missing workflow")),
        ));
    assert!(update_not_found.is_non_retryable());

    let update_transient = map_workflow_update_with_start_error(
        WorkflowUpdateWithStartError::Update(WorkflowUpdateError::Rpc(Status::unavailable("busy"))),
    );
    assert!(update_transient.is_retryable());

    let update_rpc_transient = map_workflow_update_with_start_error(
        WorkflowUpdateWithStartError::Rpc(Status::deadline_exceeded("timeout")),
    );
    assert!(update_rpc_transient.is_retryable());

    let update_inner_payload = map_workflow_update_with_start_error(
        WorkflowUpdateWithStartError::Update(WorkflowUpdateError::PayloadConversion(
            PayloadConversionError::EncodingError("bad".into()),
        )),
    );
    assert!(update_inner_payload.is_non_retryable());

    let update_other = map_workflow_update_with_start_error(WorkflowUpdateWithStartError::Other(
        Box::new(std::io::Error::other("other")),
    ));
    assert!(update_other.is_retryable());

    let update_inner_other =
        map_workflow_update_with_start_error(WorkflowUpdateWithStartError::Update(
            WorkflowUpdateError::Other(Box::new(std::io::Error::other("inner"))),
        ));
    assert!(update_inner_other.is_retryable());
}

/// Minimal `CatalogueDataPort` that pauses `load_refresh_state` until `release` is notified.
struct HoldingCataloguePort {
    release: Arc<Notify>,
}

impl CatalogueDataPort for HoldingCataloguePort {
    fn load_refresh_state(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>> {
        let release = self.release.clone();
        Box::pin(async move {
            release.notified().await;
            Ok(Some(RefreshState {
                pages: Vec::new(),
                merge_version: Some(1),
                version: 1,
                is_merge_requested: false,
            }))
        })
    }

    fn fetch_and_store_page(
        &self,
        page_key: PageKey,
        _max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        Box::pin(async move {
            Ok(RefreshPageOutput {
                page_key,
                has_changed: false,
                has_failed: false,
                has_stored_responses: true,
            })
        })
    }

    fn record_page_failure(
        &self,
        _page_key: PageKey,
        _failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        Box::pin(async { Ok(()) })
    }

    fn merge_entity_attempt(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
        _merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>> {
        Box::pin(async { Ok(MergeAttemptOutcome::Saved(MergeEntityOutput::default())) })
    }

    fn record_refresh(&self, _input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>> {
        Box::pin(async { Ok(()) })
    }

    fn list_due_entities(
        &self,
        _request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn list_requested_merges(
        &self,
        _entity_type: EntityType,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn list_due_pages(
        &self,
        _provider: Provider,
        _refresh_after: Duration,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<BudgetedPage>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn list_upcoming_episodes(
        &self,
        _window_days: u16,
        _retry_days: u16,
    ) -> BoxFuture<'_, Result<Vec<UpcomingEpisode>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn get_episode_airing(
        &self,
        _anime_id: Uuid,
        _episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>> {
        Box::pin(async { Ok(None) })
    }

    fn mark_episode_aired(&self, _episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>> {
        Box::pin(async { Ok(false) })
    }
}

async fn fetch_run_id<W: temporalio_common::HasWorkflowDefinition>(
    handle: &WorkflowHandle<temporalio_client::Client, W>,
) -> anyhow::Result<String> {
    let desc = handle.describe(WorkflowDescribeOptions::default()).await?;
    let run_id = desc
        .raw_description
        .workflow_execution_info
        .and_then(|info| info.execution)
        .map(|exec| exec.run_id)
        .context("described workflow must have run_id")?;
    Ok(run_id)
}

#[tokio::test]
async fn grpc_catalogue_adapter_routes_split_fetch_and_merge_endpoints() -> anyhow::Result<()> {
    let postgres_state = Arc::new(Mutex::new(MockCatalogueState::default()));
    let fetch_state = Arc::new(Mutex::new(MockCatalogueState::default()));
    let merge_state = Arc::new(Mutex::new(MockCatalogueState::default()));

    let postgres_url = start_configurable_mock_grpc_server(postgres_state.clone()).await?;
    let fetch_url = start_configurable_mock_grpc_server(fetch_state.clone()).await?;
    let merge_url = start_configurable_mock_grpc_server(merge_state.clone()).await?;

    let adapter = GrpcCatalogueAdapter::with_split_enrichment(
        build_postgres_client(Channel::from_shared(postgres_url)?.connect().await?),
        build_enrichment_client(Channel::from_shared(fetch_url)?.connect().await?),
        build_enrichment_client(Channel::from_shared(merge_url)?.connect().await?),
    );

    let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "1").expect("valid key");
    let page_output = adapter
        .fetch_and_store_page(page_key, Duration::ZERO)
        .await?;
    assert!(page_output.has_changed);

    for entity_type in [
        EntityType::Anime,
        EntityType::Episode,
        EntityType::Character,
    ] {
        let merge_outcome = adapter
            .merge_entity_attempt(entity_type, Uuid::now_v7(), 1)
            .await?;
        assert!(matches!(merge_outcome, MergeAttemptOutcome::Saved(_)));
    }

    let fetch_guard = fetch_state.lock().expect("lock fetch state");
    assert_eq!(fetch_guard.fetch_page_calls, 1);
    assert_eq!(fetch_guard.merge_calls, 0);
    drop(fetch_guard);

    let merge_guard = merge_state.lock().expect("lock merge state");
    assert_eq!(merge_guard.fetch_page_calls, 0);
    assert_eq!(merge_guard.merge_calls, 3);
    drop(merge_guard);

    Ok(())
}

#[tokio::test]
async fn temporal_workflow_starter_starts_and_deduplicates_downstream_workflows()
-> anyhow::Result<()> {
    let environment = start_local_environment(None).await?;
    let client = environment.client().clone();
    let release = Arc::new(Notify::new());
    let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;
    let ports = UpdateServicePorts::new(
        HoldingCataloguePort {
            release: release.clone(),
        },
        TemporalWorkflowStarter::new(client.clone()),
    );
    let worker_config = UpdateServiceWorkerConfig {
        deployment_version: WorkerDeploymentVersion::builder()
            .deployment_name("update-service".to_owned())
            .build_id("test-starter".to_owned())
            .build(),
        versioning_behavior: None,
        graceful_shutdown_period: None,
        ports,
        refresh_settings: RefreshSettings::default(),
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };
    let mut worker = Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(WorkerQueueSpec::UpdateService, &worker_config)?,
    )?;
    let shutdown = worker.shutdown_handle();
    let starter = TemporalWorkflowStarter::new(client.clone());
    assert!(format!("{starter:?}").contains("TemporalWorkflowStarter"));
    let anime_id = Uuid::now_v7();
    let anime_started = Uuid::now_v7();
    let anime_merged = Uuid::now_v7();
    let ep_created = Uuid::now_v7();
    let ep_overlap = Uuid::now_v7();
    let ep_updated = Uuid::now_v7();
    let ch_created = Uuid::now_v7();
    let ch_fetch = Uuid::now_v7();
    let ch_merged = Uuid::now_v7();

    let (worker_res, test_res): (_, anyhow::Result<()>) = tokio::join!(worker.run(), async {
        let input = StartEntityWorkflowsInput {
            // Intentionally includes duplicate and overlapping IDs to verify deduplication.
            refresh_starts: vec![
                RefreshTarget::new(EntityType::Episode, ep_created),
                RefreshTarget::new(EntityType::Episode, ep_created),
                RefreshTarget::new(EntityType::Episode, ep_overlap),
                RefreshTarget::new(EntityType::Character, ch_created),
                RefreshTarget::new(EntityType::Character, ch_created),
                RefreshTarget::new(EntityType::Character, ch_fetch),
                RefreshTarget::new(EntityType::Anime, anime_started),
                RefreshTarget::new(EntityType::Anime, anime_merged),
            ],
            merge_requests: vec![
                RefreshTarget::new(EntityType::Episode, ep_overlap),
                RefreshTarget::new(EntityType::Episode, ep_updated),
                RefreshTarget::new(EntityType::Anime, anime_merged),
                RefreshTarget::new(EntityType::Character, ch_merged),
            ],
            fetch_requests: vec![
                EntityFetchTarget {
                    target: RefreshTarget::new(EntityType::Character, ch_fetch),
                    fetch: FetchRequestedUpdate {
                        providers: vec![Provider::AniList],
                        max_age: Duration::from_secs(60),
                        priority: NonZeroU32::new(3),
                    },
                },
                EntityFetchTarget {
                    target: RefreshTarget::new(EntityType::Character, ch_fetch),
                    fetch: FetchRequestedUpdate {
                        providers: vec![Provider::Kitsu, Provider::AniList],
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(2),
                    },
                },
                EntityFetchTarget {
                    target: RefreshTarget::new(EntityType::Character, ch_merged),
                    fetch: FetchRequestedUpdate {
                        providers: vec![Provider::Mal],
                        max_age: Duration::ZERO,
                        priority: None,
                    },
                },
            ],
            episode_tracking_starts: Vec::new(),
            page_requests: Vec::new(),
            synopsis_anime_id: Some(anime_id),
            trigger: RefreshTrigger::Fanout,
            priority: None,
        };
        // 3 episodes + 2 characters started or merged (the fetched one is covered by its
        // update) + 1 merged character + 2 works + 2 character fetches + 1 synopsis = 10.
        let started_count = starter.start_entity_workflows(input.clone()).await?;
        assert_eq!(started_count, 10);

        let ep_handle = client.get_workflow_handle::<RefreshEpisodeWorkflow>(
            build_refresh_episode_workflow_id(ep_created),
        );
        let ch_handle = client.get_workflow_handle::<RefreshCharacterWorkflow>(
            build_refresh_character_workflow_id(ch_fetch),
        );
        let anime_handle = client.get_workflow_handle::<RefreshAnimeWorkflow>(
            build_refresh_anime_workflow_id(anime_merged),
        );
        let syn_handle = client.get_workflow_handle::<WriteSynopsisWorkflow>(
            build_write_synopsis_workflow_id(anime_id),
        );
        let ep_run_before = fetch_run_id(&ep_handle).await?;
        let ch_run_before = fetch_run_id(&ch_handle).await?;
        let anime_run_before = fetch_run_id(&anime_handle).await?;
        let syn_run_before = fetch_run_id(&syn_handle).await?;

        let deduplicated_count = starter.start_entity_workflows(input).await?;
        assert_eq!(deduplicated_count, 10);

        assert_eq!(fetch_run_id(&ep_handle).await?, ep_run_before);
        assert_eq!(fetch_run_id(&ch_handle).await?, ch_run_before);
        assert_eq!(fetch_run_id(&anime_handle).await?, anime_run_before);
        assert_eq!(fetch_run_id(&syn_handle).await?, syn_run_before);

        // Eight refresh workflows run under `fanout`; the synopsis workflow carries the same
        // trigger but is not a refresh, so the count leaves it out.
        let fanout_count = wait_for_running_refreshes(&starter, RefreshTrigger::Fanout, 8).await?;
        assert_eq!(fanout_count, 8);
        assert_eq!(
            starter
                .count_open_bulk_runs(RefreshTrigger::Sweep, CountedRuns::Refreshes)
                .await?,
            0
        );
        assert_eq!(
            starter
                .count_open_bulk_runs(RefreshTrigger::Seed, CountedRuns::AgentRuns)
                .await?,
            0
        );

        // Invalid update priority (> 5) must be rejected non-retryably by #[update_validator].
        let rejected_err = starter
            .start_entity_workflows(StartEntityWorkflowsInput {
                fetch_requests: vec![EntityFetchTarget {
                    target: RefreshTarget::new(EntityType::Character, ch_fetch),
                    fetch: FetchRequestedUpdate {
                        providers: Vec::new(),
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(9),
                    },
                }],
                ..StartEntityWorkflowsInput::default()
            })
            .await
            .expect_err("priority > 5 update must be rejected");
        assert!(rejected_err.is_non_retryable());

        let empty_count = starter
            .start_entity_workflows(StartEntityWorkflowsInput::default())
            .await?;
        assert_eq!(empty_count, 0);

        release.notify_waiters();
        shutdown();
        Ok(())
    });
    worker_res?;
    test_res?;
    environment.shutdown().await?;

    let stopped_err = starter
        .start_entity_workflows(StartEntityWorkflowsInput {
            refresh_starts: vec![RefreshTarget::new(EntityType::Episode, Uuid::now_v7())],
            ..StartEntityWorkflowsInput::default()
        })
        .await
        .expect_err("starting workflow after server shutdown must fail retryably");
    assert!(stopped_err.is_retryable());
    assert!(stopped_err.source().is_some());
    let stopped_count_err = starter
        .count_open_bulk_runs(RefreshTrigger::Sweep, CountedRuns::Refreshes)
        .await
        .expect_err("counting after server shutdown must fail retryably");
    assert!(stopped_count_err.is_retryable());
    let stopped_agent_count_err = starter
        .count_open_bulk_runs(RefreshTrigger::Seed, CountedRuns::AgentRuns)
        .await
        .expect_err("counting agent runs after server shutdown must fail retryably");
    assert!(stopped_agent_count_err.is_retryable());
    Ok(())
}

/// Polls `count_open_bulk_runs` until it reaches `expected_count` or the wait runs out.
///
/// Temporal's visibility store is eventually consistent, so a just-started workflow can take
/// a moment to be counted.
/// Lists the addresses of the `page_requested` signals a provider's fetcher received.
async fn read_requested_addresses(
    client: &Client,
    provider: Provider,
) -> anyhow::Result<Vec<String>> {
    let events = client
        .get_workflow_handle::<FetchBudgetedPagesWorkflow>(build_budgeted_fetch_workflow_id(
            provider,
        ))
        .fetch_history(WorkflowFetchHistoryOptions::default())
        .into_events()
        .await?;
    events
        .into_iter()
        .filter_map(|event| match event.attributes {
            Some(Attributes::WorkflowExecutionSignaledEventAttributes(signal)) => signal.input,
            _ => None,
        })
        .map(|input| {
            let payload = input.payloads.first().context("signal without a payload")?;
            let requested_page: BudgetedPage = serde_json::from_slice(&payload.data)?;
            Ok(requested_page.page_key.address().as_str().to_owned())
        })
        .collect()
}

#[tokio::test]
async fn start_budgeted_fetchers_starts_one_per_provider_and_requests_reach_running_fetcher()
-> anyhow::Result<()> {
    let environment = start_local_environment(None).await?;
    let client = environment.client().clone();
    let anidb_handle = client.get_workflow_handle::<FetchBudgetedPagesWorkflow>(
        build_budgeted_fetch_workflow_id(Provider::AniDb),
    );

    let budgeted_providers = BTreeSet::from([Provider::AniDb, Provider::Ann]);
    start_budgeted_fetchers(&client, &budgeted_providers).await?;
    let first_run_id = fetch_run_id(&anidb_handle).await?;
    start_budgeted_fetchers(&client, &budgeted_providers).await?;
    assert_eq!(fetch_run_id(&anidb_handle).await?, first_run_id);
    let ann_handle = client.get_workflow_handle::<FetchBudgetedPagesWorkflow>(
        build_budgeted_fetch_workflow_id(Provider::Ann),
    );
    assert!(fetch_run_id(&ann_handle).await.is_err());

    let starter = TemporalWorkflowStarter::new(client.clone());
    let build_request = |provider, address| -> anyhow::Result<BudgetedPage> {
        Ok(BudgetedPage {
            page_key: PageKey::new(provider, EntityType::Anime, address)?,
            anime_id: Uuid::now_v7(),
        })
    };
    let dispatched_count = starter
        .start_entity_workflows(StartEntityWorkflowsInput {
            page_requests: vec![
                build_request(Provider::AniDb, "23")?,
                build_request(Provider::Kitsu, "1")?,
            ],
            trigger: RefreshTrigger::User,
            ..StartEntityWorkflowsInput::default()
        })
        .await?;
    assert_eq!(dispatched_count, 2);
    assert_eq!(fetch_run_id(&anidb_handle).await?, first_run_id);
    assert_eq!(
        read_requested_addresses(&client, Provider::AniDb).await?,
        ["23"]
    );
    assert_eq!(
        read_requested_addresses(&client, Provider::Kitsu).await?,
        ["1"]
    );

    environment.shutdown().await?;
    let start_error = start_budgeted_fetchers(&client, &budgeted_providers)
        .await
        .expect_err("no server answers after shutdown");
    assert_eq!(
        start_error.to_string(),
        "failed to start the budgeted fetcher of anidb as workflow \"budgeted-fetch-anidb\""
    );
    Ok(())
}

#[tokio::test]
async fn grpc_catalogue_adapter_refused_connection_is_internal_service_unreachable()
-> anyhow::Result<()> {
    // A bound socket that never listens keeps the port closed for the whole test.
    let closed_socket = tokio::net::TcpSocket::new_v4()?;
    closed_socket.bind((std::net::Ipv4Addr::LOCALHOST, 0).into())?;
    let closed_port = closed_socket.local_addr()?.port();
    let channel = Channel::from_shared(format!("http://127.0.0.1:{closed_port}"))?.connect_lazy();
    let adapter = GrpcCatalogueAdapter::new(
        build_postgres_client(channel.clone()),
        build_enrichment_client(channel),
    );
    let page_key = PageKey::new(Provider::AniDb, EntityType::Anime, "23")?;
    let refused = adapter
        .fetch_and_store_page(page_key, Duration::from_secs(60))
        .await
        .expect_err("nothing listens on a closed port");
    assert!(refused.is_internal_service_unreachable(), "{refused}");
    assert!(refused.is_retryable());
    assert!(!refused.is_provider_unreachable());
    Ok(())
}

#[tokio::test]
async fn grpc_catalogue_adapter_list_due_pages_maps_request_answer_and_malformed_pages()
-> anyhow::Result<()> {
    let state = Arc::new(Mutex::new(MockCatalogueState::default()));
    let endpoint = start_configurable_mock_grpc_server(state.clone()).await?;
    let channel = Channel::from_shared(endpoint)?.connect().await?;
    let adapter = GrpcCatalogueAdapter::new(
        build_postgres_client(channel.clone()),
        build_enrichment_client(channel),
    );
    let anime_id = Uuid::now_v7();
    let anidb_page = ProtoPageKey {
        provider: "anidb".to_owned(),
        entity_type: ProtoEntityType::Anime as i32,
        address: "23".to_owned(),
    };
    state.lock().expect("lock").due_pages = vec![DuePage {
        page_key: Some(anidb_page.clone()),
        anime_id: anime_id.to_string(),
    }];

    let seven_days = Duration::from_hours(7 * 24);
    let due_pages = adapter
        .list_due_pages(Provider::AniDb, seven_days, 20)
        .await?;
    assert_eq!(
        due_pages,
        [BudgetedPage {
            page_key: PageKey::new(Provider::AniDb, EntityType::Anime, "23")?,
            anime_id,
        }]
    );
    assert_eq!(
        state.lock().expect("lock").due_page_requests,
        [ListDuePagesRequest {
            provider: "anidb".to_owned(),
            page_size: 20,
            refresh_after: Some(prost_types::Duration {
                seconds: 604_800,
                nanos: 0,
            }),
        }]
    );

    for (malformed_page, expected_message) in [
        (
            DuePage {
                page_key: None,
                anime_id: "work-1".to_owned(),
            },
            "ListDuePages returned an entry of provider anidb and work work-1 without its page_key",
        ),
        (
            DuePage {
                page_key: Some(anidb_page),
                anime_id: "work-1".to_owned(),
            },
            "ListDuePages anime_id",
        ),
    ] {
        state.lock().expect("lock").due_pages = vec![malformed_page];
        let refusal = adapter
            .list_due_pages(Provider::AniDb, seven_days, 20)
            .await
            .expect_err("a malformed page is refused");
        assert!(refusal.is_non_retryable());
        assert!(refusal.to_string().contains(expected_message), "{refusal}");
    }
    Ok(())
}

async fn wait_for_running_refreshes(
    starter: &TemporalWorkflowStarter,
    trigger: RefreshTrigger,
    expected_count: usize,
) -> anyhow::Result<usize> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    loop {
        let running_count = starter
            .count_open_bulk_runs(trigger, CountedRuns::Refreshes)
            .await?;
        if running_count >= expected_count || tokio::time::Instant::now() >= deadline {
            return Ok(running_count);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

fn build_proto_work_page(address: &str) -> ProtoPageKey {
    ProtoPageKey {
        provider: "mal".to_owned(),
        entity_type: ProtoEntityType::Anime as i32,
        address: address.to_owned(),
    }
}

fn build_work_page(address: &str) -> anyhow::Result<PageKey> {
    Ok(PageKey::new(Provider::Mal, EntityType::Anime, address)?)
}

#[tokio::test]
async fn grpc_catalogue_adapter_seed_load_calls_map_requests_answers_and_refusals()
-> anyhow::Result<()> {
    let stored_work_id = Uuid::now_v7();
    let partial_holder_id = Uuid::now_v7();
    let state = Arc::new(Mutex::new(MockCatalogueState::default()));
    {
        let mut guard = state.lock().expect("lock");
        guard.seed_load.page_owners = vec![
            PageOwner {
                page_key: Some(build_proto_work_page("1")),
                entity_id: stored_work_id.to_string(),
                is_partial_source: false,
                version: 3,
            },
            PageOwner {
                page_key: Some(build_proto_work_page("1")),
                entity_id: partial_holder_id.to_string(),
                is_partial_source: true,
                version: 1,
            },
        ];
        guard.seed_load.source_pages = vec![AnimeSourcePage {
            anime_id: stored_work_id.to_string(),
            page_key: Some(build_proto_work_page("2")),
            is_missing_or_dead: true,
        }];
        guard.seed_load.created_anime_ids = vec![stored_work_id.to_string()];
        guard.seed_load.affected_anime_ids = vec![stored_work_id.to_string()];
    }
    let endpoint = start_configurable_mock_grpc_server(state.clone()).await?;
    let channel = Channel::from_shared(endpoint)?.connect().await?;
    let adapter = GrpcCatalogueAdapter::new(
        build_postgres_client(channel.clone()),
        build_enrichment_client(channel),
    );

    let page_owners = adapter
        .find_anime_page_owners(vec![build_work_page("1")?])
        .await?;
    assert_eq!(page_owners.len(), 2);
    assert_eq!(page_owners[0].anime_id, stored_work_id);
    assert!(!page_owners[0].is_partial_source);
    assert!(page_owners[1].is_partial_source);
    assert_eq!(page_owners[1].page_key, build_work_page("1")?);

    let source_pages = adapter
        .list_anime_source_pages(vec![stored_work_id])
        .await?;
    assert_eq!(source_pages.len(), 1);
    assert_eq!(source_pages[0].page_key, build_work_page("2")?);
    assert!(!source_pages[0].is_partial_source);
    assert!(source_pages[0].is_missing_or_dead);

    let created_ids = adapter
        .create_anime(vec![NewAnime {
            anime_id: stored_work_id,
            source_pages: vec![build_work_page("3")?],
            partial_source_pages: vec![build_work_page("4")?],
        }])
        .await?;
    assert_eq!(created_ids, vec![stored_work_id]);

    let split_work_id = Uuid::now_v7();
    let affected_ids = adapter
        .relink_pages(
            vec![
                PageMove {
                    page_key: build_work_page("5")?,
                    from_anime_id: None,
                    to_anime_id: stored_work_id,
                    is_partial_source: true,
                },
                PageMove {
                    page_key: build_work_page("8")?,
                    from_anime_id: Some(partial_holder_id),
                    to_anime_id: stored_work_id,
                    is_partial_source: false,
                },
            ],
            vec![PageRename {
                old_page_key: build_work_page("6")?,
                new_page_key: build_work_page("7")?,
            }],
            vec![split_work_id],
        )
        .await?;
    assert_eq!(affected_ids, vec![stored_work_id]);

    assert_eq!(adapter.load_anime_version(stored_work_id).await?, Some(1));
    assert_eq!(
        adapter
            .delete_anime(stored_work_id, 1, partial_holder_id)
            .await?,
        DeleteAnimeAttempt::Deleted
    );
    {
        let guard = state.lock().expect("lock");
        let seed_load = &guard.seed_load;
        assert_eq!(
            seed_load.load_anime_calls, 0,
            "load_anime_version must use LoadRefreshState instead of loading full anime responses"
        );
        assert_eq!(seed_load.load_refresh_state_requests.len(), 1);
        assert_eq!(
            seed_load.load_refresh_state_requests[0].entity_type,
            ProtoEntityType::Anime as i32
        );
        assert_eq!(
            seed_load.load_refresh_state_requests[0].entity_id,
            stored_work_id.to_string()
        );
        assert_eq!(
            seed_load.find_requests[0].page_keys,
            vec![build_proto_work_page("1")]
        );
        assert_eq!(
            seed_load.list_requests[0].anime_ids,
            vec![stored_work_id.to_string()]
        );
        let new_work = &seed_load.create_requests[0].new_works[0];
        assert_eq!(new_work.anime_id, stored_work_id.to_string());
        assert_eq!(new_work.source_pages, vec![build_proto_work_page("3")]);
        assert_eq!(
            new_work.partial_source_pages,
            vec![build_proto_work_page("4")]
        );
        let relink_request = &seed_load.relink_requests[0];
        assert_eq!(relink_request.page_moves[0].from_anime_id, "");
        assert_eq!(
            relink_request.page_moves[1].from_anime_id,
            partial_holder_id.to_string()
        );
        assert!(relink_request.page_moves[0].is_partial_source);
        assert_eq!(
            relink_request.page_renames[0].new_page_key,
            Some(build_proto_work_page("7"))
        );
        assert_eq!(
            relink_request.create_anime_ids,
            vec![split_work_id.to_string()]
        );
        let delete_request = &seed_load.delete_requests[0];
        assert_eq!(delete_request.expected_version, 1);
        assert_eq!(
            delete_request.merged_into_anime_id,
            Some(partial_holder_id.to_string())
        );
    }

    state.lock().expect("lock").seed_load.delete_failure = Some(Code::Aborted);
    assert_eq!(
        adapter
            .delete_anime(stored_work_id, 1, partial_holder_id)
            .await?,
        DeleteAnimeAttempt::VersionConflict
    );
    state.lock().expect("lock").seed_load.delete_failure = Some(Code::InvalidArgument);
    let refused_delete = adapter
        .delete_anime(stored_work_id, 1, partial_holder_id)
        .await
        .expect_err("invalid delete refused");
    assert!(refused_delete.is_non_retryable());

    state.lock().expect("lock").fail_postgres_not_found = true;
    assert_eq!(adapter.load_anime_version(stored_work_id).await?, None);
    state.lock().expect("lock").fail_postgres_not_found = false;

    {
        let mut guard = state.lock().expect("lock");
        guard.seed_load.page_owners[0].page_key = None;
        guard.seed_load.source_pages[0].page_key = None;
    }
    let missing_owner_key = adapter
        .find_anime_page_owners(vec![build_work_page("1")?])
        .await
        .expect_err("owner without page_key refused");
    assert!(missing_owner_key.is_non_retryable());
    assert!(missing_owner_key.to_string().contains(&format!(
        "returned owner {stored_work_id} without its page_key"
    )));
    let missing_source_key = adapter
        .list_anime_source_pages(vec![stored_work_id])
        .await
        .expect_err("source page without page_key refused");
    assert!(missing_source_key.is_non_retryable());
    assert!(missing_source_key.to_string().contains(&format!(
        "returned a page of work {stored_work_id} without its page_key"
    )));

    {
        let mut guard = state.lock().expect("lock");
        guard.seed_load.created_anime_ids = vec!["not-a-uuid".to_owned()];
        guard.seed_load.affected_anime_ids = vec!["not-a-uuid".to_owned()];
    }
    assert!(
        adapter
            .create_anime(Vec::new())
            .await
            .expect_err("malformed created ID refused")
            .is_non_retryable()
    );
    assert!(
        adapter
            .relink_pages(Vec::new(), Vec::new(), Vec::new())
            .await
            .expect_err("malformed affected ID refused")
            .is_non_retryable()
    );
    Ok(())
}

#[tokio::test]
async fn start_seed_load_with_client_refuses_invalid_inputs_and_concurrent_second_start()
-> anyhow::Result<()> {
    let environment = start_local_environment(None).await?;
    let client = environment.client();

    let empty_key_err = update_service::start_seed_load_with_client(
        client,
        "   ",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )
    .await
    .expect_err("blank seed_key rejected");
    assert!(empty_key_err.to_string().contains("seed_key"));

    let bad_hash_err =
        update_service::start_seed_load_with_client(client, "cleaned_seed.jsonl", " NOT-HEX ")
            .await
            .expect_err("non-hex sha256 rejected");
    assert_eq!(
        bad_hash_err.to_string(),
        "seed_sha256 must be a 64-character hex SHA-256 digest, got \" NOT-HEX \""
    );

    let valid_sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let first_run_id =
        update_service::start_seed_load_with_client(client, "cleaned_seed.jsonl", valid_sha256)
            .await?;
    assert_ne!(first_run_id, "");

    let duplicate_err =
        update_service::start_seed_load_with_client(client, "other.jsonl", valid_sha256)
            .await
            .expect_err("second concurrent seed load must be refused");
    assert_eq!(
        duplicate_err.to_string(),
        format!(
            "seed load workflow \"seed-release\" is already running as run {first_run_id}; \
             wait for it to finish before starting another load"
        )
    );
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn grpc_catalogue_adapter_episode_tracking_rpcs_and_starter_dispatch() -> anyhow::Result<()> {
    let state = Arc::new(Mutex::new(MockCatalogueState::default()));
    let endpoint = start_configurable_mock_grpc_server(state.clone()).await?;
    let channel = Channel::from_shared(endpoint)?.connect().await?;
    let adapter = GrpcCatalogueAdapter::new(
        build_postgres_client(channel.clone()),
        build_enrichment_client(channel),
    );

    let anime_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    let expected_ts = prost_types::Timestamp {
        seconds: 1_800_000_000,
        nanos: 0,
    };
    {
        let mut guard = state.lock().expect("lock");
        guard.upcoming_episodes = vec![ProtoUpcomingEpisode {
            anime_id: anime_id.to_string(),
            episode_id: Some(episode_id.to_string()),
            episode_number: 4,
            expected_air_at: Some(expected_ts),
        }];
        guard.episode_airing_response = Some(GetEpisodeAiringResponse {
            episode_id: Some(episode_id.to_string()),
            aired_at: Some(expected_ts),
            expected_air_at: Some(expected_ts),
            has_aired_notification: false,
            is_on_hiatus: false,
            work_refreshed_at: Some(prost_types::Timestamp {
                seconds: 1_800_003_600,
                nanos: 0,
            }),
            has_broadcast_advanced: true,
            checked_at: Some(prost_types::Timestamp {
                seconds: 1_800_007_200,
                nanos: 0,
            }),
        });
    }

    let upcoming = adapter.list_upcoming_episodes(7, 3).await?;
    assert_eq!(upcoming.len(), 1);
    assert_eq!(upcoming[0].anime_id, anime_id);
    assert_eq!(upcoming[0].episode_id, Some(episode_id));
    assert_eq!(upcoming[0].episode_number, 4);
    {
        let reqs = &state.lock().expect("lock").upcoming_episode_requests;
        assert_eq!(reqs.len(), 1);
        assert_eq!((reqs[0].window_days, reqs[0].retry_days), (7, 3));
    }

    let airing = adapter
        .get_episode_airing(anime_id, 4)
        .await?
        .expect("airing state present");
    assert_eq!(airing.episode_id, Some(episode_id));
    assert!(airing.has_broadcast_advanced);
    assert!(airing.work_refreshed_at.is_some());

    assert!(adapter.mark_episode_aired(episode_id).await?);
    assert_eq!(
        state.lock().expect("lock").marked_episode_ids,
        vec![episode_id.to_string()]
    );

    // NOT_FOUND maps cleanly to Ok(None).
    state.lock().expect("lock").fail_postgres_not_found = true;
    assert_eq!(adapter.get_episode_airing(anime_id, 4).await?, None);
    assert!(!adapter.mark_episode_aired(episode_id).await?);
    state.lock().expect("lock").fail_postgres_not_found = false;

    // A malformed answer is refused at once, naming the field that is wrong.
    let valid_airing = state
        .lock()
        .expect("lock")
        .episode_airing_response
        .clone()
        .expect("airing response is set");
    for (field_name, malformed_airing) in [
        (
            "checked_at",
            GetEpisodeAiringResponse {
                checked_at: None,
                ..valid_airing.clone()
            },
        ),
        (
            "episode_id",
            GetEpisodeAiringResponse {
                episode_id: Some("not-a-uuid".to_owned()),
                ..valid_airing
            },
        ),
    ] {
        state.lock().expect("lock").episode_airing_response = Some(malformed_airing);
        let airing_error = adapter
            .get_episode_airing(anime_id, 4)
            .await
            .expect_err("a malformed airing answer must fail");
        assert!(airing_error.is_non_retryable());
        assert!(airing_error.to_string().contains(field_name));
    }
    let number_error = adapter
        .get_episode_airing(anime_id, u32::MAX)
        .await
        .expect_err("an episode number past int32 must fail");
    assert!(number_error.is_non_retryable());

    let valid_upcoming = state.lock().expect("lock").upcoming_episodes[0].clone();
    for (field_name, malformed_upcoming) in [
        (
            "anime_id",
            ProtoUpcomingEpisode {
                anime_id: "not-a-uuid".to_owned(),
                ..valid_upcoming.clone()
            },
        ),
        (
            "episode_id",
            ProtoUpcomingEpisode {
                episode_id: Some("not-a-uuid".to_owned()),
                ..valid_upcoming.clone()
            },
        ),
        (
            "episode_number",
            ProtoUpcomingEpisode {
                episode_number: -1,
                ..valid_upcoming.clone()
            },
        ),
        (
            "expected_air_at",
            ProtoUpcomingEpisode {
                expected_air_at: None,
                ..valid_upcoming
            },
        ),
    ] {
        state.lock().expect("lock").upcoming_episodes = vec![malformed_upcoming];
        let upcoming_error = adapter
            .list_upcoming_episodes(7, 3)
            .await
            .expect_err("a malformed upcoming episode must fail");
        assert!(upcoming_error.is_non_retryable());
        assert!(upcoming_error.to_string().contains(field_name));
    }

    // The fetch requests start the work's and the episode's refresh when none runs.
    // A tracker that is still running is kept, so its run ID stays the same.
    let environment = start_local_environment(None).await?;
    let client = environment.client().clone();
    let release = Arc::new(Notify::new());
    let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;
    let ports = UpdateServicePorts::new(
        HoldingCataloguePort {
            release: release.clone(),
        },
        TemporalWorkflowStarter::new(client.clone()),
    );
    let worker_config = UpdateServiceWorkerConfig {
        deployment_version: WorkerDeploymentVersion::builder()
            .deployment_name("update-service".to_owned())
            .build_id("test-episode-starter".to_owned())
            .build(),
        versioning_behavior: None,
        graceful_shutdown_period: None,
        ports,
        refresh_settings: RefreshSettings::default(),
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };
    let mut worker = Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(WorkerQueueSpec::UpdateService, &worker_config)?,
    )?;
    let shutdown = worker.shutdown_handle();
    let starter = TemporalWorkflowStarter::new(client.clone());

    let (worker_res, test_res): (_, anyhow::Result<()>) = tokio::join!(worker.run(), async {
        let later = SystemTime::now() + Duration::from_secs(3_600);
        let earlier = SystemTime::now() + Duration::from_mins(30);
        let dispatch_input = StartEntityWorkflowsInput {
            fetch_requests: vec![
                EntityFetchTarget {
                    target: RefreshTarget::new(EntityType::Anime, anime_id),
                    fetch: FetchRequestedUpdate {
                        providers: Vec::new(),
                        max_age: Duration::ZERO,
                        priority: None,
                    },
                },
                EntityFetchTarget {
                    target: RefreshTarget::new(EntityType::Episode, episode_id),
                    fetch: FetchRequestedUpdate {
                        providers: Vec::new(),
                        max_age: Duration::ZERO,
                        priority: None,
                    },
                },
            ],
            episode_tracking_starts: vec![
                TrackEpisodeInput {
                    anime_id,
                    episode_number: 4,
                    expected_air_at: later,
                },
                TrackEpisodeInput {
                    anime_id,
                    episode_number: 4,
                    expected_air_at: earlier,
                },
            ],
            trigger: RefreshTrigger::Episode,
            ..StartEntityWorkflowsInput::default()
        };
        // 1 anime fetch + 1 episode fetch + 1 deduplicated episode tracker = 3.
        assert_eq!(
            starter
                .start_entity_workflows(dispatch_input.clone())
                .await?,
            3
        );

        let tracker_handle = client.get_workflow_handle::<TrackEpisodeWorkflow>(
            build_track_episode_workflow_id(anime_id, 4),
        );
        let first_run_id = fetch_run_id(&tracker_handle).await?;
        assert_eq!(starter.start_entity_workflows(dispatch_input).await?, 3);
        assert_eq!(fetch_run_id(&tracker_handle).await?, first_run_id);

        release.notify_waiters();
        shutdown();
        Ok(())
    });
    worker_res?;
    test_res?;
    environment.shutdown().await?;
    Ok(())
}
