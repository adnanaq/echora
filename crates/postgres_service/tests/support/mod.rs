//! Service, request and row builders shared by the integration tests.
//!
//! Each test binary compiles this module on its own and uses only part of it.

#![allow(dead_code, reason = "each test binary uses only some of these helpers")]
#![allow(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

use std::collections::HashSet;

use chrono::{DateTime, Utc};
use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    CreateAnimeRequest, NewAnime, SaveAnimeRequest, SaveCharacterRequest, SaveEpisodeRequest,
    StorePageRequest,
};
use echora_protos::shared_proto::v1::{
    Anime, AnimeStatus, AnimeType, Character, CharacterRole, EntityType as ProtoEntityType,
    Episode, EpisodeListEntry, EpisodeReference, Ography, PageKey as ProtoPageKey,
    PageResponse as ProtoPageResponse, PageSource as ProtoPageSource,
    StoredPage as ProtoStoredPage,
};
use postgres_service::PostgresGrpcService;
use sqlx::PgPool;
use tonic::Request;
use uuid::Uuid;

/// Header that carries a caller's trace, written out so a renamed header fails a test.
pub const TRACEPARENT_HEADER: &str = "traceparent";

pub const WORK_PAGE_ADDRESS: &str = "21";

pub const EPISODE_PAGE_ADDRESS: &str = "21:1";

pub fn build_service(pool: PgPool) -> PostgresGrpcService {
    PostgresGrpcService::new(pool, HashSet::new())
}

pub async fn insert_unmerged_anime(pool: &PgPool) -> Uuid {
    let anime_id = Uuid::now_v7();
    sqlx::query("INSERT INTO anime (id) VALUES ($1)")
        .bind(anime_id)
        .execute(pool)
        .await
        .expect("insert placeholder work");
    anime_id
}

/// Creates the unmerged work `anime_id` holding `source_pages`.
pub async fn create_anime_with_pages(
    service: &PostgresGrpcService,
    anime_id: Uuid,
    source_pages: Vec<ProtoPageKey>,
) {
    let created = service
        .create_anime(Request::new(CreateAnimeRequest {
            new_works: vec![NewAnime {
                anime_id: anime_id.to_string(),
                source_pages,
                partial_source_pages: Vec::new(),
            }],
        }))
        .await
        .expect("create the work")
        .into_inner();
    assert_eq!(created.created_anime_ids, vec![anime_id.to_string()]);
}

pub fn build_page_key(entity_type: ProtoEntityType, address: &str) -> ProtoPageKey {
    ProtoPageKey {
        provider: "mal".to_owned(),
        entity_type: entity_type as i32,
        address: address.to_owned(),
    }
}

pub fn build_store_page_request(page_key: ProtoPageKey) -> Request<StorePageRequest> {
    Request::new(StorePageRequest {
        page: Some(ProtoStoredPage {
            page_key: Some(page_key),
            ..build_stored_page(vec![build_main_response()])
        }),
    })
}

pub fn build_stored_page(responses: Vec<ProtoPageResponse>) -> ProtoStoredPage {
    ProtoStoredPage {
        page_key: Some(ProtoPageKey {
            provider: "mal".to_owned(),
            entity_type: ProtoEntityType::Anime as i32,
            address: "21".to_owned(),
        }),
        fetched_at: Some(prost_types::Timestamp {
            seconds: 1_700_000_000,
            nanos: 0,
        }),
        is_dead: false,
        responses,
        is_not_found: false,
    }
}

pub fn build_main_response() -> ProtoPageResponse {
    ProtoPageResponse {
        request_name: "main".to_owned(),
        content_type: "application/json".to_owned(),
        body: br#"{"id":21}"#.to_vec(),
    }
}

pub fn build_anime_save_request(anime_id: Uuid, expected_version: i64) -> SaveAnimeRequest {
    SaveAnimeRequest {
        anime_id: anime_id.to_string(),
        expected_version,
        anime: Some(Anime {
            title: "Placeholder Work".to_owned(),
            r#type: AnimeType::Tv as i32,
            status: AnimeStatus::Finished as i32,
            ..Anime::default()
        }),
        merge_version: 1,
        relation_claims: Vec::new(),
        episodes: Vec::new(),
        page_sources: Vec::new(),
    }
}

pub fn build_listed_episode(episode_id: Uuid) -> EpisodeReference {
    EpisodeReference {
        episode_id: episode_id.to_string(),
        episode_number: 1,
        title: "Placeholder episode 1".to_owned(),
        page_sources: vec![ProtoPageSource {
            page_key: Some(build_page_key(
                ProtoEntityType::Episode,
                EPISODE_PAGE_ADDRESS,
            )),
            source: String::new(),
            title: String::new(),
        }],
        list_entries: vec![EpisodeListEntry {
            provider: "mal".to_owned(),
            title: Some("Placeholder episode 1".to_owned()),
            aired_at: Some(prost_types::Timestamp {
                seconds: 1_600_000_000,
                nanos: 0,
            }),
            duration_seconds: Some(1440),
            is_filler: Some(false),
            is_recap: Some(false),
        }],
    }
}

pub async fn create_listed_episode(service: &PostgresGrpcService, pool: &PgPool) -> (Uuid, Uuid) {
    let anime_id = insert_unmerged_anime(pool).await;
    let episode_id = Uuid::now_v7();
    let mut anime_save = build_anime_save_request(anime_id, 1);
    anime_save.episodes = vec![build_listed_episode(episode_id)];
    service
        .save_anime(Request::new(anime_save))
        .await
        .expect("work save creates the episode");
    (anime_id, episode_id)
}

pub fn build_episode_save_request(episode_id: Uuid, aired_seconds: i64) -> SaveEpisodeRequest {
    SaveEpisodeRequest {
        episode_id: episode_id.to_string(),
        expected_version: 1,
        episode: Some(Episode {
            episode_number: 1,
            title: "Placeholder episode 1".to_owned(),
            aired_at: Some(prost_types::Timestamp {
                seconds: aired_seconds,
                nanos: 0,
            }),
            ..Episode::default()
        }),
        merge_version: 1,
        page_sources: Vec::new(),
    }
}

pub async fn count_outbox_events(pool: &PgPool, entity_id: Uuid) -> i64 {
    sqlx::query_scalar("SELECT count(*) FROM outbox WHERE entity_id = $1")
        .bind(entity_id)
        .fetch_one(pool)
        .await
        .expect("count the outbox rows")
}

pub async fn insert_correction(pool: &PgPool, table: &str, owner_column: &str, owner_id: Uuid) {
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "INSERT INTO {table} ({owner_column}, field_name, value_message, value, approved_by)
         VALUES ($1, 'title', 'google.protobuf.StringValue', $2, 'reviewer')"
    )))
    .bind(owner_id)
    .bind(b"\x0a\x0bPlaceholder".as_slice())
    .execute(pool)
    .await
    .expect("insert correction");
}

pub async fn insert_character_with_page(pool: &PgPool, address: &str) -> Uuid {
    let character_id = Uuid::now_v7();
    sqlx::query("INSERT INTO character (id, name) VALUES ($1, 'Monkey D. Luffy')")
        .bind(character_id)
        .execute(pool)
        .await
        .expect("insert placeholder character");
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('mal', 'character', $1) ON CONFLICT DO NOTHING",
    )
    .bind(address)
    .execute(pool)
    .await
    .expect("store the character page");
    sqlx::query(
        "INSERT INTO character_source (character_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'character', $2)",
    )
    .bind(character_id)
    .bind(address)
    .execute(pool)
    .await
    .expect("link the character page");
    character_id
}

pub fn build_character_save_request(character_id: Uuid) -> SaveCharacterRequest {
    SaveCharacterRequest {
        character_id: character_id.to_string(),
        expected_version: 1,
        character: Some(Character {
            name: "Monkey D. Luffy".to_owned(),
            animeography: vec![Ography {
                title: "One Piece".to_owned(),
                role: CharacterRole::Main as i32,
                sources: vec![format!("https://myanimelist.net/anime/{WORK_PAGE_ADDRESS}")],
            }],
            ..Character::default()
        }),
        merge_version: 1,
        page_sources: Vec::new(),
    }
}

pub fn to_proto_timestamp(timestamp: DateTime<Utc>) -> prost_types::Timestamp {
    prost_types::Timestamp {
        seconds: timestamp.timestamp(),
        nanos: i32::try_from(timestamp.timestamp_subsec_nanos())
            .expect("nanoseconds of one second fit i32"),
    }
}
