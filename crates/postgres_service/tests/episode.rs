//! Integration tests for the methods that load, save, read and mark an episode.

mod support;

use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    GetEpisodeRequest, ListEpisodesRequest, LoadEpisodeRequest, MarkEpisodeAiredRequest,
};
use echora_protos::shared_proto::v1::EntityType as ProtoEntityType;
use sqlx::PgPool;
use tonic::metadata::MetadataValue;
use tonic::{Code, Request};
use uuid::Uuid;

use crate::support::{
    EPISODE_PAGE_ADDRESS, TRACEPARENT_HEADER, build_episode_save_request, build_listed_episode,
    build_page_key, build_service, build_store_page_request, count_outbox_events,
    create_listed_episode, insert_correction,
};

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn load_episode_returns_pages_list_entries_and_corrections(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, episode_id) = create_listed_episode(&service, &pool).await;
    service
        .store_page(build_store_page_request(build_page_key(
            ProtoEntityType::Episode,
            EPISODE_PAGE_ADDRESS,
        )))
        .await
        .expect("store the episode page");
    insert_correction(&pool, "episode_field_correction", "episode_id", episode_id).await;

    let loaded_episode = service
        .load_episode(Request::new(LoadEpisodeRequest {
            episode_id: episode_id.to_string(),
        }))
        .await
        .expect("load the episode")
        .into_inner();

    assert_eq!(loaded_episode.anime_id, anime_id.to_string());
    assert_eq!(loaded_episode.version, 2);
    assert_eq!(loaded_episode.source_pages.len(), 1);
    assert_eq!(loaded_episode.corrections[0].field_name, "title");
    assert_eq!(
        loaded_episode.list_entries,
        build_listed_episode(episode_id).list_entries
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn load_episode_invalid_or_missing_episode_returns_error_status(pool: PgPool) {
    let service = build_service(pool);

    let invalid_status = service
        .load_episode(Request::new(LoadEpisodeRequest {
            episode_id: "not-a-uuid".to_owned(),
        }))
        .await
        .expect_err("invalid ID must be refused");
    let missing_status = service
        .load_episode(Request::new(LoadEpisodeRequest {
            episode_id: Uuid::now_v7().to_string(),
        }))
        .await
        .expect_err("missing episode must be refused");

    assert_eq!(invalid_status.code(), Code::InvalidArgument);
    assert_eq!(missing_status.code(), Code::NotFound);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn save_episode_first_merge_returns_changed_and_keeps_traceparent(pool: PgPool) {
    let service = build_service(pool.clone());
    let (_, episode_id) = create_listed_episode(&service, &pool).await;
    let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    let mut episode_save = Request::new(build_episode_save_request(episode_id, 1_600_000_000));
    episode_save
        .metadata_mut()
        .insert(TRACEPARENT_HEADER, MetadataValue::from_static(traceparent));

    let save_response = service
        .save_episode(episode_save)
        .await
        .expect("first merge saves")
        .into_inner();

    assert!(save_response.has_changed);
    assert_eq!(save_response.version, 2);
    let mut repeated_request = build_episode_save_request(episode_id, 1_600_000_000);
    repeated_request.expected_version = save_response.version;
    let repeated_save = service
        .save_episode(Request::new(repeated_request))
        .await
        .expect("the same episode saves again")
        .into_inner();
    assert!(!repeated_save.has_changed);
    assert_eq!(repeated_save.version, save_response.version);
    assert_eq!(count_outbox_events(&pool, episode_id).await, 1);
    let stored_traceparent: Option<String> = sqlx::query_scalar(
        "SELECT traceparent FROM outbox WHERE entity_id = $1 AND subject = 'episode.created'",
    )
    .bind(episode_id)
    .fetch_one(&pool)
    .await
    .expect("read the outbox row");
    assert_eq!(stored_traceparent.as_deref(), Some(traceparent));
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn save_episode_invalid_requests_return_error_status(pool: PgPool) {
    let service = build_service(pool.clone());
    let (_, episode_id) = create_listed_episode(&service, &pool).await;
    let mut missing_episode = build_episode_save_request(episode_id, 0);
    missing_episode.episode = None;

    let missing_status = service
        .save_episode(Request::new(missing_episode))
        .await
        .expect_err("missing episode payload must be refused");
    let unknown_status = service
        .save_episode(Request::new(build_episode_save_request(Uuid::now_v7(), 0)))
        .await
        .expect_err("unknown episode must be refused");

    assert_eq!(missing_status.code(), Code::InvalidArgument);
    assert_eq!(unknown_status.code(), Code::NotFound);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn mark_episode_aired_aired_episode_notifies_once(pool: PgPool) {
    let service = build_service(pool.clone());
    let (_, episode_id) = create_listed_episode(&service, &pool).await;
    service
        .save_episode(Request::new(build_episode_save_request(
            episode_id,
            1_600_000_000,
        )))
        .await
        .expect("merge the aired episode");
    let mark_request = || {
        Request::new(MarkEpisodeAiredRequest {
            episode_id: episode_id.to_string(),
        })
    };

    let first_mark = service
        .mark_episode_aired(mark_request())
        .await
        .expect("first mark");
    let repeated_mark = service
        .mark_episode_aired(mark_request())
        .await
        .expect("second mark");

    assert!(first_mark.into_inner().has_notified);
    assert!(!repeated_mark.into_inner().has_notified);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn mark_episode_aired_invalid_or_missing_episode_returns_error_status(pool: PgPool) {
    let service = build_service(pool);

    let invalid_status = service
        .mark_episode_aired(Request::new(MarkEpisodeAiredRequest {
            episode_id: "not-a-uuid".to_owned(),
        }))
        .await
        .expect_err("invalid ID must be refused");
    let missing_status = service
        .mark_episode_aired(Request::new(MarkEpisodeAiredRequest {
            episode_id: Uuid::now_v7().to_string(),
        }))
        .await
        .expect_err("missing episode must be refused");

    assert_eq!(invalid_status.code(), Code::InvalidArgument);
    assert_eq!(missing_status.code(), Code::NotFound);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_episode_and_list_episodes_saved_episode_return_episode(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, episode_id) = create_listed_episode(&service, &pool).await;
    service
        .save_episode(Request::new(build_episode_save_request(
            episode_id,
            1_700_000_000,
        )))
        .await
        .expect("save episode");

    let got_episode = service
        .get_episode(Request::new(GetEpisodeRequest {
            episode_id: episode_id.to_string(),
        }))
        .await
        .expect("get_episode")
        .into_inner();
    let listed_episodes = service
        .list_episodes(Request::new(ListEpisodesRequest {
            anime_id: anime_id.to_string(),
        }))
        .await
        .expect("list_episodes")
        .into_inner();

    assert_eq!(
        got_episode
            .visible_episode
            .and_then(|visible_episode| visible_episode.episode)
            .expect("episode")
            .episode_number,
        1
    );
    assert_eq!(listed_episodes.episodes.len(), 1);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_episode_missing_episode_returns_not_found(pool: PgPool) {
    let service = build_service(pool);

    let status = service
        .get_episode(Request::new(GetEpisodeRequest {
            episode_id: Uuid::now_v7().to_string(),
        }))
        .await
        .expect_err("missing episode");

    assert_eq!(status.code(), Code::NotFound);
}
