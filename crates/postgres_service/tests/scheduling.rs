//! Integration tests for the methods that schedule refreshes and list what is due.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use chrono::{Duration, Utc};
use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    DueCursor as ProtoDueCursor, GetEpisodeAiringRequest, ListDueEntitiesRequest,
    ListDuePagesRequest, ListEntityVersionsRequest, ListRequestedMergesRequest,
    ListUpcomingEpisodesRequest, LoadRefreshStateRequest, RecordRefreshRequest,
    RefreshOutcome as ProtoRefreshOutcome,
};
use echora_protos::shared_proto::v1::{
    AnimeStatus, EntityType as ProtoEntityType, EpisodeReference,
};
use postgres_service::PostgresGrpcService;
use sqlx::PgPool;
use tonic::{Code, Request};
use uuid::Uuid;

use crate::support::{
    WORK_PAGE_ADDRESS, build_anime_save_request, build_character_save_request,
    build_episode_save_request, build_page_key, build_proto_timestamp, build_service,
    build_store_page_request, create_anime_with_pages, insert_character_with_page,
};

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn entity_type_rpcs_unspecified_entity_type_names_request_field(pool: PgPool) {
    let service = build_service(pool);
    let refused_statuses = [
        service
            .load_refresh_state(Request::new(LoadRefreshStateRequest::default()))
            .await
            .expect_err("load_refresh_state"),
        service
            .record_refresh(Request::new(RecordRefreshRequest::default()))
            .await
            .expect_err("record_refresh"),
        service
            .list_due_entities(Request::new(ListDueEntitiesRequest::default()))
            .await
            .expect_err("list_due_entities"),
        service
            .list_requested_merges(Request::new(ListRequestedMergesRequest::default()))
            .await
            .expect_err("list_requested_merges"),
        service
            .list_entity_versions(Request::new(ListEntityVersionsRequest::default()))
            .await
            .expect_err("list_entity_versions"),
    ];

    for status in refused_statuses {
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(
            status
                .message()
                .starts_with("entity_type must be specified; expected "),
            "{status:?}"
        );
    }
}

/// Saves an ongoing work holding the page `WORK_PAGE_ADDRESS`, one aired episode and a character.
///
/// Returns the IDs of the work, the episode and the character.
async fn save_ongoing_work(service: &PostgresGrpcService, pool: &PgPool) -> (Uuid, Uuid, Uuid) {
    let work_page = build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS);
    service
        .store_page(build_store_page_request(work_page.clone()))
        .await
        .expect("store the work page");
    let anime_id = Uuid::now_v7();
    create_anime_with_pages(service, anime_id, vec![work_page]).await;
    let episode_id = Uuid::now_v7();
    let mut anime_save = build_anime_save_request(anime_id, 1);
    anime_save.anime.as_mut().expect("work is set").status = AnimeStatus::Ongoing as i32;
    anime_save.episodes = vec![EpisodeReference {
        episode_id: episode_id.to_string(),
        episode_number: 1,
        title: "Ep 1".to_owned(),
        page_sources: Vec::new(),
        list_entries: Vec::new(),
    }];
    service
        .save_anime(Request::new(anime_save))
        .await
        .expect("save the work");
    service
        .save_episode(Request::new(build_episode_save_request(
            episode_id,
            1_700_000_000,
        )))
        .await
        .expect("save the episode");
    let character_id = insert_character_with_page(pool, "1").await;
    service
        .save_character(Request::new(build_character_save_request(character_id)))
        .await
        .expect("save the character");
    (anime_id, episode_id, character_id)
}

fn build_refresh_request(
    anime_id: Uuid,
    outcome: ProtoRefreshOutcome,
    loaded_version: Option<i64>,
) -> RecordRefreshRequest {
    RecordRefreshRequest {
        entity_type: ProtoEntityType::Anime as i32,
        entity_id: anime_id.to_string(),
        outcome: outcome as i32,
        refresh_after: Some(prost_types::Duration {
            seconds: 7 * 86_400,
            nanos: 0,
        }),
        loaded_version,
        has_nothing_to_merge: loaded_version.is_some(),
    }
}

/// Records a failed refresh, one with failed pages, and one that succeeded at the saved version.
async fn record_every_refresh_outcome(service: &PostgresGrpcService, anime_id: Uuid) {
    for (outcome, loaded_version) in [
        (ProtoRefreshOutcome::Failed, None),
        (ProtoRefreshOutcome::PagesFailed, None),
        (ProtoRefreshOutcome::Succeeded, Some(2)),
    ] {
        service
            .record_refresh(Request::new(build_refresh_request(
                anime_id,
                outcome,
                loaded_version,
            )))
            .await
            .expect("record_refresh");
    }
}

fn build_due_request(entity_type: ProtoEntityType) -> ListDueEntitiesRequest {
    ListDueEntitiesRequest {
        entity_type: entity_type as i32,
        due_before: Some(build_proto_timestamp(Utc::now() + Duration::hours(1))),
        on_demand_refresh_age_years: 30,
        page_size: 10,
        previous_page_cursor: None,
        merge_version: 2,
    }
}

/// Stores that episode 2 of the work airs in one day.
async fn insert_next_broadcast(pool: &PgPool, anime_id: Uuid) {
    sqlx::query(
        "INSERT INTO anime_broadcast (anime_id, next_episode_at, next_episode_number)
         VALUES ($1, $2, 2)",
    )
    .bind(anime_id)
    .bind(Utc::now() + Duration::days(1))
    .execute(pool)
    .await
    .expect("insert broadcast");
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn load_refresh_state_merged_anime_returns_pages_and_merge_version(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;

    let refresh_state = service
        .load_refresh_state(Request::new(LoadRefreshStateRequest {
            entity_type: ProtoEntityType::Anime as i32,
            entity_id: anime_id.to_string(),
        }))
        .await
        .expect("load_refresh_state")
        .into_inner();

    assert_eq!(refresh_state.version, 2);
    assert_eq!(refresh_state.pages.len(), 1);
    assert_eq!(refresh_state.merge_version, Some(1));
    assert_eq!(refresh_state.pages[0].missing_last_at, None);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn record_refresh_every_outcome_stores_backoff_and_merge_request(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;
    sqlx::query("UPDATE anime SET merge_requested_at = now() WHERE id = $1")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("request a merge");

    for (outcome, loaded_version, expected_state) in [
        (ProtoRefreshOutcome::Failed, None, (1, 2, true)),
        (ProtoRefreshOutcome::PagesFailed, None, (0, 7 * 24, true)),
        (ProtoRefreshOutcome::Succeeded, Some(2), (0, 7 * 24, false)),
    ] {
        service
            .record_refresh(Request::new(build_refresh_request(
                anime_id,
                outcome,
                loaded_version,
            )))
            .await
            .expect("record_refresh");
        let stored_state: (i32, i64, bool) = sqlx::query_as(
            "SELECT refresh_failures,
                    round(extract(epoch FROM next_refresh_at - now()) / 3600)::bigint,
                    merge_requested_at IS NOT NULL
             FROM anime WHERE id = $1",
        )
        .bind(anime_id)
        .fetch_one(&pool)
        .await
        .expect("read the failures, the hours until the next refresh and the merge request");
        assert_eq!(stored_state, expected_state, "{outcome:?}");
    }
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn record_refresh_unspecified_outcome_returns_invalid_argument(pool: PgPool) {
    let service = build_service(pool);

    let status = service
        .record_refresh(Request::new(build_refresh_request(
            Uuid::now_v7(),
            ProtoRefreshOutcome::Unspecified,
            None,
        )))
        .await
        .expect_err("unspecified outcome");

    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "outcome must be SUCCEEDED, PAGES_FAILED, or FAILED"
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn record_refresh_missing_refresh_after_returns_invalid_argument(pool: PgPool) {
    let service = build_service(pool);

    let status = service
        .record_refresh(Request::new(RecordRefreshRequest {
            refresh_after: None,
            ..build_refresh_request(Uuid::now_v7(), ProtoRefreshOutcome::Succeeded, None)
        }))
        .await
        .expect_err("missing refresh_after");

    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(status.message(), "refresh_after must be provided");
}

/// The work was just refreshed, so only its older merge version makes it due.
#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_due_entities_older_merge_version_pages_through_every_entity_type(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, episode_id, character_id) = save_ongoing_work(&service, &pool).await;
    record_every_refresh_outcome(&service, anime_id).await;

    for (entity_type, expected_id) in [
        (ProtoEntityType::Anime, anime_id),
        (ProtoEntityType::Episode, episode_id),
        (ProtoEntityType::Character, character_id),
    ] {
        let mut due_ids = Vec::new();
        let mut previous_page_cursor = None;
        loop {
            let due_page = service
                .list_due_entities(Request::new(ListDueEntitiesRequest {
                    page_size: 1,
                    previous_page_cursor: previous_page_cursor.take(),
                    ..build_due_request(entity_type)
                }))
                .await
                .expect("list_due_entities")
                .into_inner();
            let Some(last_row) = due_page.entities.last() else {
                break;
            };
            previous_page_cursor = Some(ProtoDueCursor {
                next_refresh_at: last_row.next_refresh_at,
                entity_id: last_row.entity_id.clone(),
            });
            due_ids.extend(due_page.entities.into_iter().map(|row| row.entity_id));
        }
        assert_eq!(due_ids, vec![expected_id.to_string()], "{entity_type:?}");
    }
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_due_entities_cursor_after_last_due_work_returns_no_entities(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;
    record_every_refresh_outcome(&service, anime_id).await;

    let due_page = service
        .list_due_entities(Request::new(ListDueEntitiesRequest {
            previous_page_cursor: Some(ProtoDueCursor {
                next_refresh_at: Some(build_proto_timestamp(Utc::now() + Duration::days(365))),
                entity_id: Uuid::nil().to_string(),
            }),
            ..build_due_request(ProtoEntityType::Anime)
        }))
        .await
        .expect("due anime with cursor")
        .into_inner();

    assert_eq!(due_page.entities.len(), 0);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_due_entities_missing_due_before_returns_invalid_argument(pool: PgPool) {
    let service = build_service(pool);

    let status = service
        .list_due_entities(Request::new(ListDueEntitiesRequest {
            due_before: None,
            merge_version: 1,
            ..build_due_request(ProtoEntityType::Anime)
        }))
        .await
        .expect_err("missing due_before");

    assert_eq!(status.code(), Code::InvalidArgument);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_upcoming_episodes_next_broadcast_returns_episode(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;
    insert_next_broadcast(&pool, anime_id).await;

    let upcoming = service
        .list_upcoming_episodes(Request::new(ListUpcomingEpisodesRequest {
            window_days: 7,
            retry_days: 3,
        }))
        .await
        .expect("list_upcoming_episodes")
        .into_inner();

    assert_eq!(upcoming.episodes.len(), 1);
    let upcoming_episode = &upcoming.episodes[0];
    assert_eq!(upcoming_episode.anime_id, anime_id.to_string());
    assert_eq!(upcoming_episode.episode_id, None);
    assert_eq!(upcoming_episode.episode_number, 2);
    assert!(upcoming_episode.expected_air_at.is_some());
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_episode_airing_next_broadcast_returns_expected_air_time(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;
    insert_next_broadcast(&pool, anime_id).await;

    let airing = service
        .get_episode_airing(Request::new(GetEpisodeAiringRequest {
            anime_id: anime_id.to_string(),
            episode_number: 2,
        }))
        .await
        .expect("get_episode_airing")
        .into_inner();

    assert!(airing.episode_id.is_none());
    assert!(airing.expected_air_at.is_some());
    assert!(!airing.has_aired_notification);
    assert!(!airing.is_on_hiatus);
    assert!(!airing.has_broadcast_advanced);
    assert!(airing.checked_at.is_some());
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_episode_airing_saved_episode_returns_episode_and_refresh_time(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, episode_id, _) = save_ongoing_work(&service, &pool).await;
    record_every_refresh_outcome(&service, anime_id).await;

    let airing = service
        .get_episode_airing(Request::new(GetEpisodeAiringRequest {
            anime_id: anime_id.to_string(),
            episode_number: 1,
        }))
        .await
        .expect("get_episode_airing")
        .into_inner();

    assert_eq!(airing.episode_id, Some(episode_id.to_string()));
    assert_eq!(
        airing.aired_at,
        Some(prost_types::Timestamp {
            seconds: 1_700_000_000,
            nanos: 0,
        })
    );
    assert!(airing.work_refreshed_at.is_some());
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_episode_airing_malformed_anime_id_returns_invalid_argument(pool: PgPool) {
    let service = build_service(pool);

    let malformed_id_status = service
        .get_episode_airing(Request::new(GetEpisodeAiringRequest {
            anime_id: "not-a-uuid".to_owned(),
            episode_number: 1,
        }))
        .await
        .expect_err("a malformed work ID is refused");

    assert_eq!(malformed_id_status.code(), Code::InvalidArgument);
    assert!(
        malformed_id_status
            .message()
            .starts_with("invalid anime_id UUID \"not-a-uuid\": "),
        "{malformed_id_status:?}"
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_requested_merges_requested_anime_returns_anime_id(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;
    sqlx::query("UPDATE anime SET version = version + 1, merge_requested_at = $2 WHERE id = $1")
        .bind(anime_id)
        .bind(Utc::now())
        .execute(&pool)
        .await
        .expect("request a merge");

    let merges = service
        .list_requested_merges(Request::new(ListRequestedMergesRequest {
            entity_type: ProtoEntityType::Anime as i32,
            limit: 10,
        }))
        .await
        .expect("list_requested_merges")
        .into_inner();

    assert_eq!(merges.entity_ids, vec![anime_id.to_string()]);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_entity_versions_one_anime_returns_one_version(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;

    let versions = service
        .list_entity_versions(Request::new(ListEntityVersionsRequest {
            entity_type: ProtoEntityType::Anime as i32,
            page_size: 10,
            after_id: None,
        }))
        .await
        .expect("list_entity_versions")
        .into_inner();

    assert_eq!(versions.entities.len(), 1);
    assert_eq!(versions.entities[0].entity_id, anime_id.to_string());
    assert_eq!(versions.entities[0].version, 2);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_due_pages_fetched_page_past_refresh_age_returns_page(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _, _) = save_ongoing_work(&service, &pool).await;

    let due_pages = service
        .list_due_pages(Request::new(ListDuePagesRequest {
            provider: "mal".to_owned(),
            page_size: 10,
            refresh_after: Some(prost_types::Duration::default()),
        }))
        .await
        .expect("list_due_pages")
        .into_inner();

    assert_eq!(due_pages.pages.len(), 1);
    assert_eq!(due_pages.pages[0].anime_id, anime_id.to_string());
    assert_eq!(
        due_pages.pages[0].page_key,
        Some(build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS))
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_due_pages_invalid_request_names_refused_field(pool: PgPool) {
    let service = build_service(pool);

    let unknown_provider = service
        .list_due_pages(Request::new(ListDuePagesRequest {
            provider: "unknown".to_owned(),
            page_size: 10,
            refresh_after: Some(prost_types::Duration::default()),
        }))
        .await
        .expect_err("unknown provider");
    let missing_refresh_after = service
        .list_due_pages(Request::new(ListDuePagesRequest {
            provider: "mal".to_owned(),
            page_size: 10,
            refresh_after: None,
        }))
        .await
        .expect_err("missing refresh_after");

    assert_eq!(unknown_provider.code(), Code::InvalidArgument);
    assert!(
        unknown_provider
            .message()
            .starts_with("provider: unknown provider \"unknown\"; expected mal, "),
        "{unknown_provider}"
    );
    assert_eq!(missing_refresh_after.code(), Code::InvalidArgument);
    assert_eq!(
        missing_refresh_after.message(),
        "refresh_after must be provided"
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_due_entities_page_size_one_returns_sub_second_cursor_times(pool: PgPool) {
    let first_work = Uuid::now_v7();
    let second_work = Uuid::now_v7();
    for (anime_id, next_refresh_at) in [
        (first_work, "2026-01-01 00:00:00.250+00"),
        (second_work, "2026-01-01 00:00:00.750+00"),
    ] {
        sqlx::query(
            "INSERT INTO anime (id, merge_version, next_refresh_at)
             VALUES ($1, 1, $2::timestamptz)",
        )
        .bind(anime_id)
        .bind(next_refresh_at)
        .execute(&pool)
        .await
        .expect("insert due work");
    }
    let service = build_service(pool);
    let mut listed_rows = Vec::new();
    let mut previous_page_cursor = None;
    loop {
        let due_page = service
            .list_due_entities(Request::new(ListDueEntitiesRequest {
                entity_type: ProtoEntityType::Anime as i32,
                due_before: Some(build_proto_timestamp(Utc::now())),
                on_demand_refresh_age_years: 30,
                page_size: 1,
                previous_page_cursor: previous_page_cursor.take(),
                merge_version: 1,
            }))
            .await
            .expect("list_due_entities")
            .into_inner();
        let Some(last_row) = due_page.entities.last() else {
            break;
        };
        previous_page_cursor = Some(ProtoDueCursor {
            next_refresh_at: last_row.next_refresh_at,
            entity_id: last_row.entity_id.clone(),
        });
        listed_rows.extend(due_page.entities.into_iter().map(|row| {
            (
                row.entity_id,
                row.next_refresh_at.map(|timestamp| timestamp.nanos),
            )
        }));
    }
    assert_eq!(
        listed_rows,
        vec![
            (first_work.to_string(), Some(250_000_000)),
            (second_work.to_string(), Some(750_000_000)),
        ]
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn list_due_entities_invalid_request_returns_invalid_argument(pool: PgPool) {
    let service = build_service(pool);
    let valid_request = ListDueEntitiesRequest {
        entity_type: ProtoEntityType::Anime as i32,
        due_before: Some(build_proto_timestamp(Utc::now())),
        on_demand_refresh_age_years: 30,
        page_size: 10,
        previous_page_cursor: None,
        merge_version: 1,
    };
    let valid_cursor = ProtoDueCursor {
        next_refresh_at: None,
        entity_id: Uuid::now_v7().to_string(),
    };
    for invalid_request in [
        ListDueEntitiesRequest {
            entity_type: ProtoEntityType::Unspecified as i32,
            ..valid_request.clone()
        },
        ListDueEntitiesRequest {
            due_before: None,
            ..valid_request.clone()
        },
        ListDueEntitiesRequest {
            previous_page_cursor: Some(ProtoDueCursor {
                next_refresh_at: Some(prost_types::Timestamp {
                    seconds: 0,
                    nanos: -1,
                }),
                ..valid_cursor.clone()
            }),
            ..valid_request.clone()
        },
        ListDueEntitiesRequest {
            previous_page_cursor: Some(ProtoDueCursor {
                entity_id: "not-a-uuid".to_owned(),
                ..valid_cursor.clone()
            }),
            ..valid_request.clone()
        },
        ListDueEntitiesRequest {
            previous_page_cursor: Some(ProtoDueCursor {
                entity_id: String::new(),
                ..valid_cursor
            }),
            ..valid_request.clone()
        },
        ListDueEntitiesRequest {
            page_size: i32::from(echora_domain::MAX_PAGE_SIZE) + 1,
            ..valid_request
        },
    ] {
        let status = service
            .list_due_entities(Request::new(invalid_request))
            .await
            .expect_err("invalid request");
        assert_eq!(status.code(), Code::InvalidArgument, "{}", status.message());
    }
}
