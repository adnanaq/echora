//! Integration tests for the outbox events each method stores.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use chrono::Utc;
use echora_protos::events_proto::v1::{
    AnimeStatusChangedNotification, CatalogueEvent, EpisodeAiredNotification,
};
use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    CreateAnimeRequest, DeleteAnimeRequest, MarkEpisodeAiredRequest, NewAnime, PageMove,
    RelinkPagesRequest, SaveAnimeRequest,
};
use echora_protos::shared_proto::v1::{
    AnimeRelationType as ProtoAnimeRelationType, AnimeStatus, EntityType as ProtoEntityType,
    RelationClaim,
};
use prost::Message as _;
use sqlx::PgPool;
use tonic::Request;
use tonic::metadata::MetadataValue;
use uuid::Uuid;

use crate::support::{
    TRACEPARENT_HEADER, WORK_PAGE_ADDRESS, build_anime_save_request, build_character_save_request,
    build_episode_save_request, build_listed_episode, build_page_key, build_service,
    create_listed_episode, insert_character_with_page, insert_unmerged_anime,
};

/// One outbox row as a save stored it.
#[derive(Debug, sqlx::FromRow)]
struct StoredEvent {
    id: Uuid,
    subject: String,
    entity_id: Uuid,
    version: i64,
    payload: Vec<u8>,
    traceparent: Option<String>,
    created_at: chrono::DateTime<Utc>,
}

impl StoredEvent {
    /// Builds the transaction time of the save, which its event repeats as `saved_at`.
    fn build_saved_at(&self) -> prost_types::Timestamp {
        prost_types::Timestamp {
            seconds: self.created_at.timestamp(),
            nanos: i32::try_from(self.created_at.timestamp_subsec_nanos())
                .expect("nanoseconds of one second fit i32"),
        }
    }
}

async fn read_stored_events(pool: &PgPool) -> Vec<StoredEvent> {
    sqlx::query_as(
        "SELECT id, subject, entity_id, version, payload, traceparent, created_at
         FROM outbox ORDER BY id",
    )
    .fetch_all(pool)
    .await
    .expect("read the outbox rows")
}

/// Compares every stored event with its `(subject, entity ID, version, work ID, trace number)`.
async fn assert_catalogue_events(
    pool: &PgPool,
    expected_events: &[(&str, Uuid, i64, Option<Uuid>, u8)],
) {
    let stored_events = read_stored_events(pool).await;
    let stored_subjects: Vec<&str> = stored_events
        .iter()
        .map(|stored_event| stored_event.subject.as_str())
        .collect();
    let expected_subjects: Vec<&str> = expected_events
        .iter()
        .map(|&(subject, ..)| subject)
        .collect();
    assert_eq!(
        stored_subjects, expected_subjects,
        "events keep their order"
    );
    for (stored_event, &(subject, entity_id, version, anime_id, trace_number)) in
        stored_events.iter().zip(expected_events)
    {
        assert_eq!(stored_event.entity_id, entity_id, "{subject}");
        assert_eq!(stored_event.version, version, "{subject}");
        assert_eq!(
            stored_event.traceparent,
            Some(build_traceparent(trace_number)),
            "{subject}"
        );
        assert_eq!(
            CatalogueEvent::decode(stored_event.payload.as_slice()).expect("decode the event"),
            CatalogueEvent {
                event_id: stored_event.id.to_string(),
                saved_at: Some(stored_event.build_saved_at()),
                entity_id: entity_id.to_string(),
                version,
                anime_id: anime_id.map(|id| id.to_string()),
            },
            "{subject}"
        );
    }
}

fn build_traceparent(trace_number: u8) -> String {
    format!("00-0af7651916cd43dd8448eb211c80319c-{trace_number:016x}-01")
}

fn build_traced_request<T>(message: T, trace_number: u8) -> Request<T> {
    let mut request = Request::new(message);
    request.metadata_mut().insert(
        TRACEPARENT_HEADER,
        MetadataValue::try_from(build_traceparent(trace_number)).expect("ASCII header"),
    );
    request
}

/// Builds the first save of a work whose sequel is the work on `WORK_PAGE_ADDRESS`.
fn build_relating_save_request(anime_id: Uuid) -> SaveAnimeRequest {
    let mut relating_save = build_anime_save_request(anime_id, 1);
    relating_save.relation_claims = vec![RelationClaim {
        provider: "mal".to_owned(),
        relation_type: ProtoAnimeRelationType::Sequel as i32,
        target_page: Some(build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS)),
        source: format!("https://myanimelist.net/anime/{WORK_PAGE_ADDRESS}"),
        title: "Placeholder Work".to_owned(),
    }];
    relating_save
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn save_and_delete_rpcs_store_every_catalogue_event_field_in_order(pool: PgPool) {
    let service = build_service(pool.clone());
    let deleted_work_id = Uuid::now_v7();
    let relating_work_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    service
        .create_anime(build_traced_request(
            CreateAnimeRequest {
                new_works: vec![
                    NewAnime {
                        anime_id: deleted_work_id.to_string(),
                        source_pages: vec![build_page_key(
                            ProtoEntityType::Anime,
                            WORK_PAGE_ADDRESS,
                        )],
                        partial_source_pages: Vec::new(),
                    },
                    NewAnime {
                        anime_id: relating_work_id.to_string(),
                        source_pages: Vec::new(),
                        partial_source_pages: Vec::new(),
                    },
                ],
            },
            1,
        ))
        .await
        .expect("create both works");
    assert!(
        read_stored_events(&pool).await.is_empty(),
        "unmerged works get no event"
    );

    let mut first_save = build_anime_save_request(deleted_work_id, 1);
    first_save.episodes = vec![build_listed_episode(episode_id)];
    let mut second_save = build_anime_save_request(deleted_work_id, 2);
    second_save.episodes = vec![build_listed_episode(episode_id)];
    second_save.anime.as_mut().expect("work is set").title = "Renamed Work".to_owned();
    let relating_save = build_relating_save_request(relating_work_id);
    for (anime_save, trace_number) in [(first_save, 2), (second_save, 3), (relating_save, 4)] {
        service
            .save_anime(build_traced_request(anime_save, trace_number))
            .await
            .expect("save the work");
    }

    let mut updated_episode = build_episode_save_request(episode_id, 1_600_000_000);
    updated_episode.expected_version = 2;
    updated_episode
        .episode
        .as_mut()
        .expect("episode is set")
        .title = "Renamed episode".to_owned();
    for (episode_save, trace_number) in [
        (build_episode_save_request(episode_id, 1_600_000_000), 5),
        (updated_episode, 6),
    ] {
        service
            .save_episode(build_traced_request(episode_save, trace_number))
            .await
            .expect("save the episode");
    }
    let character_id = insert_character_with_page(&pool, "40").await;
    service
        .save_character(build_traced_request(
            build_character_save_request(character_id),
            7,
        ))
        .await
        .expect("save the character");
    service
        .delete_anime(build_traced_request(
            DeleteAnimeRequest {
                anime_id: deleted_work_id.to_string(),
                expected_version: 3,
                merged_into_anime_id: None,
            },
            8,
        ))
        .await
        .expect("delete the work");

    let expected_events = [
        ("anime.created", deleted_work_id, 2, None, 2),
        ("anime.updated", deleted_work_id, 3, None, 3),
        ("anime.created", relating_work_id, 2, None, 4),
        ("episode.created", episode_id, 2, Some(deleted_work_id), 5),
        ("episode.updated", episode_id, 3, Some(deleted_work_id), 6),
        ("character.created", character_id, 2, None, 7),
        ("episode.deleted", episode_id, 4, Some(deleted_work_id), 8),
        ("anime.updated", relating_work_id, 3, None, 8),
        ("character.updated", character_id, 3, None, 8),
        ("anime.deleted", deleted_work_id, 4, None, 8),
    ];
    assert_catalogue_events(&pool, &expected_events).await;
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn save_character_create_and_relink_rpcs_store_every_field_of_dependent_events(pool: PgPool) {
    let service = build_service(pool.clone());
    let relating_work_id = insert_unmerged_anime(&pool).await;
    let character_id = insert_character_with_page(&pool, "40").await;
    service
        .save_anime(build_traced_request(
            build_relating_save_request(relating_work_id),
            1,
        ))
        .await
        .expect("save the relating work");
    let mut renamed_character = build_character_save_request(character_id);
    renamed_character.expected_version = 2;
    renamed_character
        .character
        .as_mut()
        .expect("character is set")
        .name = "Renamed Character".to_owned();
    for (character_save, trace_number) in [
        (build_character_save_request(character_id), 2),
        (renamed_character, 3),
    ] {
        service
            .save_character(build_traced_request(character_save, trace_number))
            .await
            .expect("save the character");
    }

    let first_owner_id = Uuid::now_v7();
    let second_owner_id = Uuid::now_v7();
    let work_page = build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS);
    service
        .create_anime(build_traced_request(
            CreateAnimeRequest {
                new_works: vec![NewAnime {
                    anime_id: first_owner_id.to_string(),
                    source_pages: vec![work_page.clone()],
                    partial_source_pages: Vec::new(),
                }],
            },
            4,
        ))
        .await
        .expect("create the work that owns the named page");
    service
        .relink_pages(build_traced_request(
            RelinkPagesRequest {
                page_moves: vec![PageMove {
                    page_key: Some(work_page),
                    from_anime_id: first_owner_id.to_string(),
                    to_anime_id: second_owner_id.to_string(),
                    is_partial_source: false,
                }],
                page_renames: Vec::new(),
                create_anime_ids: vec![second_owner_id.to_string()],
            },
            5,
        ))
        .await
        .expect("move the named page to a new work");

    assert_catalogue_events(
        &pool,
        &[
            ("anime.created", relating_work_id, 2, None, 1),
            ("character.created", character_id, 2, None, 2),
            ("character.updated", character_id, 3, None, 3),
            ("anime.updated", relating_work_id, 3, None, 4),
            ("character.updated", character_id, 4, None, 4),
            ("anime.updated", relating_work_id, 4, None, 5),
            ("character.updated", character_id, 5, None, 5),
        ],
    )
    .await;
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn save_anime_changed_status_stores_every_notification_field_after_catalogue_event(
    pool: PgPool,
) {
    let service = build_service(pool.clone());
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut first_save = build_anime_save_request(anime_id, 1);
    first_save.anime.as_mut().expect("work is set").status = AnimeStatus::Ongoing as i32;
    let mut renamed_save = first_save.clone();
    renamed_save.expected_version = 2;
    renamed_save.anime.as_mut().expect("work is set").title = "Renamed Work".to_owned();
    let mut finished_save = renamed_save.clone();
    finished_save.expected_version = 3;
    finished_save.anime.as_mut().expect("work is set").status = AnimeStatus::Finished as i32;
    for (anime_save, trace_number) in [(first_save, 1), (renamed_save, 2), (finished_save, 3)] {
        service
            .save_anime(build_traced_request(anime_save, trace_number))
            .await
            .expect("save the work");
    }

    let stored_events = read_stored_events(&pool).await;
    let stored_subjects: Vec<&str> = stored_events
        .iter()
        .map(|stored_event| stored_event.subject.as_str())
        .collect();
    assert_eq!(
        stored_subjects,
        [
            "anime.created",
            "anime.updated",
            "anime.updated",
            "notification.anime.status.changed"
        ],
        "only a changed status is notified"
    );
    let statement_count: i64 =
        sqlx::query_scalar("SELECT COUNT(DISTINCT cmin::text) FROM outbox WHERE version = 4")
            .fetch_one(&pool)
            .await
            .expect("count insert statements");
    assert_eq!(statement_count, 1, "one insert writes both events");
    let stored_notification = &stored_events[3];
    assert_eq!(stored_notification.entity_id, anime_id);
    assert_eq!(stored_notification.version, 4);
    assert_eq!(stored_notification.traceparent, Some(build_traceparent(3)));
    assert_eq!(
        AnimeStatusChangedNotification::decode(stored_notification.payload.as_slice())
            .expect("decode the notification"),
        AnimeStatusChangedNotification {
            event_id: stored_notification.id.to_string(),
            saved_at: Some(stored_notification.build_saved_at()),
            anime_id: anime_id.to_string(),
            anime_title: "Renamed Work".to_owned(),
            previous_status: AnimeStatus::Ongoing as i32,
            current_status: AnimeStatus::Finished as i32,
        }
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn mark_episode_aired_stores_every_notification_field(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, episode_id) = create_listed_episode(&service, &pool).await;
    service
        .save_episode(Request::new(build_episode_save_request(
            episode_id,
            1_600_000_000,
        )))
        .await
        .expect("merge the aired episode");

    service
        .mark_episode_aired(build_traced_request(
            MarkEpisodeAiredRequest {
                episode_id: episode_id.to_string(),
            },
            9,
        ))
        .await
        .expect("mark the episode aired");

    let stored_events = read_stored_events(&pool).await;
    let stored_notification = stored_events.last().expect("the notification is stored");
    assert_eq!(stored_notification.subject, "notification.episode.aired");
    assert_eq!(stored_notification.entity_id, episode_id);
    assert_eq!(
        stored_notification.version, 2,
        "an airing raises no version"
    );
    assert_eq!(stored_notification.traceparent, Some(build_traceparent(9)));
    assert_eq!(
        EpisodeAiredNotification::decode(stored_notification.payload.as_slice())
            .expect("decode the notification"),
        EpisodeAiredNotification {
            event_id: stored_notification.id.to_string(),
            saved_at: Some(stored_notification.build_saved_at()),
            anime_id: anime_id.to_string(),
            anime_title: "Placeholder Work".to_owned(),
            episode_id: episode_id.to_string(),
            episode_number: 1,
            aired_at: Some(prost_types::Timestamp {
                seconds: 1_600_000_000,
                nanos: 0,
            }),
        }
    );
}
