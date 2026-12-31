//! Integration tests for page ownership lookups, work creation, relinking, and soft deletion.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{DateTime, Duration, Utc};
use echora_domain::{
    AnimeRelationType, CharacterRole, CompanyRole, EntityType, PageKey, Provider,
    SourceMaterialRelationType, SourceMaterialType,
};
use echora_protos::events_proto::v1::CatalogueEvent;
use postgres_db::{
    AnimeCompany, AnimeRelationInput, AnimeRelationsAndGraphInput, AnimeSourceMaterial,
    AnimeSourcePageRecord, CharacterAppearanceInput, CompanyXref, DeleteAnimeInput,
    DeleteAnimeOutcome, DueEntitiesQuery, EpisodeListEntry, EpisodeReference, FetchOutcome,
    NewAnimeInput, PageMoveInput, PageObservation, PageOwnerRecord, PageRenameInput, PageResponse,
    PageSource, SaveAnimeInput, SaveCharacterInput, SaveEpisodeInput, SourceMaterialXref,
    create_anime, delete_anime, delete_episode, find_entities_by_pages, link_anime_source_page,
    list_anime_source_pages, list_character_anime, list_due_entities, list_requested_merges,
    load_anime, read_visible_anime, read_visible_episode, record_page_observation, relink_pages,
    save_anime, save_character, save_episode,
};
use prost::Message;
use sqlx::PgPool;
use tokio::sync::Barrier;
use tracing_test::traced_test;
use url::Url;
use uuid::Uuid;

use crate::support::event_encoder::{UncalledEventEncoder, build_proto_timestamp};
use crate::support::{
    TestEventEncoder, build_anime_save, build_episode_save, build_mal_page_source,
    insert_unmerged_anime, insert_unmerged_character, link_character_page,
};

fn build_page_key(provider: Provider, entity_type: EntityType, address: &str) -> PageKey {
    PageKey::new(provider, entity_type, address).expect("valid test page key")
}

fn build_anime_relation(
    relation_type: AnimeRelationType,
    provider: Provider,
    address: &str,
) -> AnimeRelationInput {
    AnimeRelationInput {
        provider,
        relation_type,
        target_page_source: PageSource {
            page_key: build_page_key(provider, EntityType::Anime, address),
            source: Some(
                Url::parse(&format!("https://{provider}.test/anime/{address}")).expect("valid URL"),
            ),
            title: None,
        },
    }
}

fn build_character_save(
    character_id: Uuid,
    expected_version: i64,
    record_hash: &str,
    animeography: Vec<CharacterAppearanceInput>,
) -> SaveCharacterInput {
    SaveCharacterInput {
        character_id,
        expected_version,
        name: "Monkey D. Luffy".to_owned(),
        name_native: None,
        favorites: None,
        name_variations: Vec::new(),
        nicknames: Vec::new(),
        traits: Vec::new(),
        images: Vec::new(),
        attributes: BTreeMap::new(),
        spoiler_attributes: BTreeMap::new(),
        animeography,
        mangaography: Vec::new(),
        merged_record_hash: record_hash.to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
    }
}

fn build_character_appearance(
    provider: Provider,
    address: &str,
    role: CharacterRole,
) -> CharacterAppearanceInput {
    CharacterAppearanceInput {
        anime_page_source: PageSource {
            page_key: build_page_key(provider, EntityType::Anime, address),
            source: Some(
                Url::parse(&format!("https://{provider}.test/anime/{address}")).expect("valid URL"),
            ),
            title: None,
        },
        role,
    }
}

async fn read_anime_version_and_merge_flag(pool: &PgPool, anime_id: Uuid) -> (i64, bool) {
    sqlx::query_as("SELECT version, merge_requested_at IS NOT NULL FROM anime WHERE id = $1")
        .bind(anime_id)
        .fetch_one(pool)
        .await
        .expect("read anime version and merge flag")
}

fn build_listed_episode(episode_number: i32, episode_pages: &[PageKey]) -> EpisodeReference {
    EpisodeReference {
        episode_id: Uuid::now_v7(),
        episode_number,
        title: format!("Episode {episode_number}"),
        page_sources: episode_pages
            .iter()
            .map(|page_key| PageSource {
                page_key: page_key.clone(),
                source: None,
                title: None,
            })
            .collect(),
        list_entries: episode_pages
            .iter()
            .map(|page_key| EpisodeListEntry {
                provider: page_key.provider(),
                title: None,
                aired_at: None,
                duration_seconds: Some(1440),
                is_filler: None,
                is_recap: None,
            })
            .collect(),
    }
}

async fn read_episode_links(pool: &PgPool, episode_id: Uuid) -> (Vec<String>, Vec<String>) {
    let episode_pages = sqlx::query_scalar(
        "SELECT provider || ':' || address FROM episode_source WHERE episode_id = $1 ORDER BY 1",
    )
    .bind(episode_id)
    .fetch_all(pool)
    .await
    .expect("read episode pages");
    let entry_providers = sqlx::query_scalar(
        "SELECT provider FROM episode_list_entry WHERE episode_id = $1 ORDER BY provider",
    )
    .bind(episode_id)
    .fetch_all(pool)
    .await
    .expect("read episode list entries");
    (episode_pages, entry_providers)
}

async fn read_episode_state(pool: &PgPool, episode_id: Uuid) -> (i64, bool, bool) {
    sqlx::query_as(
        "SELECT version, merge_requested_at IS NOT NULL, deleted_at IS NOT NULL
         FROM episode WHERE id = $1",
    )
    .bind(episode_id)
    .fetch_one(pool)
    .await
    .expect("read episode state")
}

async fn save_work_episodes(
    pool: &PgPool,
    anime_id: Uuid,
    merged_record_hash: &str,
    episodes: Vec<EpisodeReference>,
) -> postgres_db::SaveAnimeOutcome {
    let (version, _) = read_anime_version_and_merge_flag(pool, anime_id).await;
    save_anime(
        pool,
        &build_anime_save(anime_id, version, merged_record_hash, episodes),
        &TestEventEncoder,
    )
    .await
    .expect("save the work's episodes")
}

async fn read_character_version(pool: &PgPool, character_id: Uuid) -> i64 {
    sqlx::query_scalar("SELECT version FROM character WHERE id = $1")
        .bind(character_id)
        .fetch_one(pool)
        .await
        .expect("read character version")
}

async fn read_outbox_entries(pool: &PgPool, entity_id: Uuid) -> Vec<(String, i64, Option<String>)> {
    sqlx::query_as(
        "SELECT subject, version, traceparent FROM outbox WHERE entity_id = $1 ORDER BY id",
    )
    .bind(entity_id)
    .fetch_all(pool)
    .await
    .expect("read outbox entries")
}

async fn count_anime_pair_edges(pool: &PgPool, first_id: Uuid, second_id: Uuid) -> i64 {
    sqlx::query_scalar(
        "SELECT COUNT(*) FROM graph_edge
         WHERE (from_id = $1 AND to_id = $2) OR (from_id = $2 AND to_id = $1)",
    )
    .bind(first_id)
    .bind(second_id)
    .fetch_one(pool)
    .await
    .expect("count anime pair graph edges")
}

async fn read_character_edges(pool: &PgPool, character_id: Uuid) -> Vec<(Uuid, Uuid, String)> {
    sqlx::query_as(
        "SELECT from_id, to_id, edge_type FROM graph_edge
         WHERE from_id = $1 OR to_id = $1
         ORDER BY edge_type, from_id, to_id",
    )
    .bind(character_id)
    .fetch_all(pool)
    .await
    .expect("read character edges")
}

#[sqlx::test(migrations = "./migrations")]
async fn find_entities_by_pages_empty_and_unlinked_returns_empty(pool: PgPool) {
    let empty_owners = find_entities_by_pages(&pool, &[])
        .await
        .expect("empty lookup succeeds");
    assert_eq!(empty_owners, Vec::new());

    let unlinked_page = build_page_key(Provider::Mal, EntityType::Anime, "999999");
    let unlinked_owners = find_entities_by_pages(&pool, &[unlinked_page])
        .await
        .expect("unlinked lookup succeeds");
    assert_eq!(unlinked_owners, Vec::new());
}

#[sqlx::test(migrations = "./migrations")]
async fn find_entities_by_pages_returns_anime_episode_and_character_owners_with_versions(
    pool: PgPool,
) {
    let first_work_id = Uuid::now_v7();
    let second_work_id = Uuid::now_v7();
    let deleted_work_id = Uuid::now_v7();
    let shared_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "21");
    let second_anilist_page = build_page_key(Provider::AniList, EntityType::Anime, "21");
    let deleted_work_page = build_page_key(Provider::Kitsu, EntityType::Anime, "deleted-show");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: first_work_id,
                source_pages: vec![shared_mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: second_work_id,
                source_pages: vec![second_anilist_page.clone()],
                partial_source_pages: vec![shared_mal_page.clone()],
            },
            NewAnimeInput {
                anime_id: deleted_work_id,
                source_pages: vec![deleted_work_page.clone()],
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create initial works");

    let active_episode_id = Uuid::now_v7();
    let removed_episode_id = Uuid::now_v7();
    let active_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "21:1");
    let removed_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "21:2");

    let mut first_work_save = build_anime_save(first_work_id, 1, "first-v1", Vec::new());
    first_work_save.episodes = vec![
        postgres_db::EpisodeReference {
            episode_id: active_episode_id,
            episode_number: 1,
            title: "Episode 1".to_owned(),
            page_sources: vec![build_mal_page_source(
                EntityType::Episode,
                "21:1",
                "https://myanimelist.net/anime/21/episode/1",
            )],
            list_entries: Vec::new(),
        },
        postgres_db::EpisodeReference {
            episode_id: removed_episode_id,
            episode_number: 2,
            title: "Episode 2".to_owned(),
            page_sources: vec![build_mal_page_source(
                EntityType::Episode,
                "21:2",
                "https://myanimelist.net/anime/21/episode/2",
            )],
            list_entries: Vec::new(),
        },
    ];
    save_anime(&pool, &first_work_save, &TestEventEncoder)
        .await
        .expect("save first work with episodes");
    delete_episode(&pool, removed_episode_id, 1, None, &TestEventEncoder)
        .await
        .expect("delete second episode");

    let deleted_work_episode_id = Uuid::now_v7();
    let deleted_work_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "99:1");
    let mut deleted_work_save = build_anime_save(deleted_work_id, 1, "del-v1", Vec::new());
    deleted_work_save.episodes = vec![postgres_db::EpisodeReference {
        episode_id: deleted_work_episode_id,
        episode_number: 1,
        title: "Orphan Episode".to_owned(),
        page_sources: vec![build_mal_page_source(
            EntityType::Episode,
            "99:1",
            "https://myanimelist.net/anime/99/episode/1",
        )],
        list_entries: Vec::new(),
    }];
    save_anime(&pool, &deleted_work_save, &TestEventEncoder)
        .await
        .expect("save work to delete");
    delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: deleted_work_id,
            expected_version: 2,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete third work");

    let active_character_id = insert_unmerged_character(&pool, "Luffy").await;
    let deleted_character_id = insert_unmerged_character(&pool, "Removed Character").await;
    let active_character_page = build_page_key(Provider::Mal, EntityType::Character, "40");
    let deleted_character_page = build_page_key(Provider::Mal, EntityType::Character, "41");
    link_character_page(&pool, active_character_id, "mal", "40").await;
    link_character_page(&pool, deleted_character_id, "mal", "41").await;
    sqlx::query("UPDATE character SET deleted_at = now() WHERE id = $1")
        .bind(deleted_character_id)
        .execute(&pool)
        .await
        .expect("soft-delete character");

    let owners = find_entities_by_pages(
        &pool,
        &[
            shared_mal_page.clone(),
            shared_mal_page.clone(),
            second_anilist_page.clone(),
            deleted_work_page,
            active_episode_page.clone(),
            removed_episode_page,
            deleted_work_episode_page,
            active_character_page.clone(),
            deleted_character_page,
        ],
    )
    .await
    .expect("lookup succeeds");

    assert_eq!(
        owners,
        vec![
            PageOwnerRecord {
                page_key: second_anilist_page,
                entity_id: second_work_id,
                is_partial_source: false,
                version: 1,
            },
            PageOwnerRecord {
                page_key: shared_mal_page.clone(),
                entity_id: first_work_id,
                is_partial_source: false,
                version: 2,
            },
            PageOwnerRecord {
                page_key: shared_mal_page,
                entity_id: second_work_id,
                is_partial_source: true,
                version: 1,
            },
            PageOwnerRecord {
                page_key: active_character_page,
                entity_id: active_character_id,
                is_partial_source: false,
                version: 1,
            },
            PageOwnerRecord {
                page_key: active_episode_page,
                entity_id: active_episode_id,
                is_partial_source: false,
                version: 1,
            },
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_anime_source_pages_returns_undeleted_works_source_pages_only(pool: PgPool) {
    let listed_work_id = Uuid::now_v7();
    let deleted_work_id = Uuid::now_v7();
    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: listed_work_id,
                source_pages: vec![
                    build_page_key(Provider::Kitsu, EntityType::Anime, "41"),
                    build_page_key(Provider::Mal, EntityType::Anime, "41"),
                ],
                partial_source_pages: vec![build_page_key(
                    Provider::AniList,
                    EntityType::Anime,
                    "41",
                )],
            },
            NewAnimeInput {
                anime_id: deleted_work_id,
                source_pages: vec![build_page_key(Provider::Mal, EntityType::Anime, "42")],
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");
    delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: deleted_work_id,
            expected_version: 1,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete work");

    sqlx::query(
        "UPDATE provider_page SET missing_since = now()
         WHERE provider = 'kitsu' AND entity_type = 'anime' AND address = '41'",
    )
    .execute(&pool)
    .await
    .expect("mark kitsu page missing");

    assert_eq!(
        list_anime_source_pages(&pool, &[deleted_work_id, listed_work_id, Uuid::now_v7()])
            .await
            .expect("list source pages"),
        vec![
            AnimeSourcePageRecord {
                anime_id: listed_work_id,
                page_key: build_page_key(Provider::Kitsu, EntityType::Anime, "41"),
                is_missing_or_dead: true,
            },
            AnimeSourcePageRecord {
                anime_id: listed_work_id,
                page_key: build_page_key(Provider::Mal, EntityType::Anime, "41"),
                is_missing_or_dead: false,
            },
        ]
    );
    assert_eq!(
        list_anime_source_pages(&pool, &[])
            .await
            .expect("empty request"),
        Vec::new()
    );
    let too_many_error = list_anime_source_pages(&pool, &vec![listed_work_id; 1_001])
        .await
        .expect_err("too many works");
    assert!(too_many_error.is_invalid_argument());
    assert!(too_many_error.to_string().contains(
        "anime_ids names 1001 works, but one request lists the source pages of at most 1000"
    ));
}

#[sqlx::test(migrations = "./migrations")]
async fn create_anime_empty_and_idempotent_retry_skips_existing_works(pool: PgPool) {
    assert_eq!(
        create_anime(&pool, &[], None, &TestEventEncoder)
            .await
            .expect("empty batch"),
        Vec::<Uuid>::new()
    );

    let first_work_id = Uuid::now_v7();
    let second_work_id = Uuid::now_v7();
    let first_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "101");
    let shared_partial_page = build_page_key(Provider::AniDb, EntityType::Anime, "69");
    let second_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "102");

    let first_work = NewAnimeInput {
        anime_id: first_work_id,
        source_pages: vec![first_mal_page.clone()],
        partial_source_pages: vec![shared_partial_page.clone()],
    };
    let created_first = create_anime(
        &pool,
        std::slice::from_ref(&first_work),
        None,
        &TestEventEncoder,
    )
    .await
    .expect("first create succeeds");
    assert_eq!(created_first, vec![first_work_id]);

    assert_eq!(
        read_anime_version_and_merge_flag(&pool, first_work_id).await,
        (1, false)
    );
    assert!(
        list_requested_merges(&pool, EntityType::Anime, 10)
            .await
            .expect("list requested merges")
            .is_empty(),
        "newly created unmerged works must not enter the priority-2 requested-merge queue"
    );
    let due_works = list_due_entities(
        &pool,
        EntityType::Anime,
        &DueEntitiesQuery {
            due_before: Utc::now() + Duration::minutes(1),
            on_demand_refresh_age_years: 30,
            page_size: 10,
            previous_page_cursor: None,
            merge_version: 1,
        },
    )
    .await
    .expect("list due entities");
    assert_eq!(due_works.len(), 1);
    assert_eq!(due_works[0].entity_id, first_work_id);
    assert!(
        read_visible_anime(&pool, first_work_id)
            .await
            .expect_err("unmerged work is hidden from anime_visible")
            .is_not_found()
    );
    let unfetched_timestamp: Option<chrono::DateTime<Utc>> = sqlx::query_scalar(
        "SELECT fetched_at FROM provider_page WHERE provider = 'mal' AND entity_type = 'anime' AND address = '101'",
    )
    .fetch_one(&pool)
    .await
    .expect("provider_page row created for unfetched page");
    assert!(unfetched_timestamp.is_none());

    let second_work = NewAnimeInput {
        anime_id: second_work_id,
        source_pages: vec![second_mal_page],
        partial_source_pages: vec![shared_partial_page],
    };
    let created_retry_with_new = create_anime(
        &pool,
        &[first_work.clone(), second_work.clone()],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("mixed retry skips existing work");
    assert_eq!(created_retry_with_new, vec![second_work_id]);

    let empty_work_id = Uuid::now_v7();
    let created_empty = create_anime(
        &pool,
        &[NewAnimeInput {
            anime_id: empty_work_id,
            source_pages: Vec::new(),
            partial_source_pages: Vec::new(),
        }],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create work without pages");
    assert_eq!(created_empty, vec![empty_work_id]);

    let created_all_existing = create_anime(
        &pool,
        &[first_work, second_work],
        None,
        &UncalledEventEncoder,
    )
    .await
    .expect("full retry skips all works");
    assert_eq!(created_all_existing, Vec::<Uuid>::new());
}

#[sqlx::test(migrations = "./migrations")]
async fn create_anime_links_source_pages_notifies_relating_works_and_characters(pool: PgPool) {
    let merged_relating_id = insert_unmerged_anime(&pool).await;
    let unmerged_relating_id = insert_unmerged_anime(&pool).await;
    let mut merged_relating_save = build_anime_save(merged_relating_id, 1, "rel-v1", Vec::new());
    merged_relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::Sequel,
            Provider::Mal,
            "500",
        )],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &merged_relating_save, &TestEventEncoder)
        .await
        .expect("save merged relating work");
    sqlx::query(
        "INSERT INTO anime_related_anime (from_anime_id, provider, relation_type, to_page_provider, to_page_address)
         VALUES ($1, 'mal', 'PREQUEL', 'mal', '500')",
    )
    .bind(unmerged_relating_id)
    .execute(&pool)
    .await
    .expect("insert relation on unmerged work");

    let merged_character_id = insert_unmerged_character(&pool, "Merged Hero").await;
    let unmerged_character_id = insert_unmerged_character(&pool, "Unmerged Hero").await;
    let character_save = build_character_save(
        merged_character_id,
        1,
        "char-v1",
        vec![
            build_character_appearance(Provider::Mal, "500", CharacterRole::Main),
            build_character_appearance(Provider::AniList, "500", CharacterRole::Supporting),
        ],
    );
    save_character(&pool, &character_save, &TestEventEncoder)
        .await
        .expect("save merged character");
    sqlx::query(
        "INSERT INTO character_animeography (character_id, anime_page_provider, anime_page_address, role)
         VALUES ($1, 'mal', '500', 'MAIN'), ($1, 'anilist', '500', 'SUPPORTING')",
    )
    .bind(unmerged_character_id)
    .execute(&pool)
    .await
    .expect("insert unmerged character animeography");

    let created_work_id = Uuid::now_v7();
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let created_ids = create_anime(
        &pool,
        &[NewAnimeInput {
            anime_id: created_work_id,
            source_pages: vec![
                build_page_key(Provider::Mal, EntityType::Anime, "500"),
                build_page_key(Provider::AniList, EntityType::Anime, "500"),
            ],
            partial_source_pages: Vec::new(),
        }],
        Some(traceparent),
        &TestEventEncoder,
    )
    .await
    .expect("create new work");
    assert_eq!(created_ids, vec![created_work_id]);

    assert_eq!(
        read_anime_version_and_merge_flag(&pool, merged_relating_id).await,
        (3, true)
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, unmerged_relating_id).await,
        (2, true)
    );
    assert_eq!(
        count_anime_pair_edges(&pool, merged_relating_id, created_work_id).await,
        2
    );
    assert_eq!(
        count_anime_pair_edges(&pool, unmerged_relating_id, created_work_id).await,
        2
    );
    assert_eq!(
        read_outbox_entries(&pool, merged_relating_id).await,
        vec![
            ("anime.created".to_owned(), 2, None),
            ("anime.updated".to_owned(), 3, Some(traceparent.to_owned())),
        ]
    );
    assert_eq!(
        read_outbox_entries(&pool, unmerged_relating_id).await,
        Vec::new()
    );

    assert_eq!(read_character_version(&pool, merged_character_id).await, 3);
    assert_eq!(
        read_character_version(&pool, unmerged_character_id).await,
        2
    );
    assert_eq!(
        read_outbox_entries(&pool, merged_character_id).await,
        vec![
            ("character.created".to_owned(), 2, None),
            (
                "character.updated".to_owned(),
                3,
                Some(traceparent.to_owned())
            ),
        ]
    );
    assert_eq!(
        read_outbox_entries(&pool, unmerged_character_id).await,
        Vec::new()
    );
    assert_eq!(
        read_character_edges(&pool, merged_character_id).await,
        vec![
            (
                merged_character_id,
                created_work_id,
                "APPEARS_IN".to_owned()
            ),
            (created_work_id, merged_character_id, "FEATURES".to_owned()),
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn create_anime_existing_source_owner_returns_precondition_failed(pool: PgPool) {
    let existing_work_id = Uuid::now_v7();
    let conflicting_work_id = Uuid::now_v7();
    let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "600");

    create_anime(
        &pool,
        &[NewAnimeInput {
            anime_id: existing_work_id,
            source_pages: vec![mal_page.clone()],
            partial_source_pages: Vec::new(),
        }],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("first create succeeds");

    let conflict_error = create_anime(
        &pool,
        &[NewAnimeInput {
            anime_id: conflicting_work_id,
            source_pages: vec![mal_page],
            partial_source_pages: Vec::new(),
        }],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("duplicate source owner fails");

    assert!(conflict_error.is_precondition_failed());
    assert!(
        conflict_error
            .to_string()
            .contains(&existing_work_id.to_string())
    );
    let inserted_count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM anime WHERE id = $1")
        .bind(conflicting_work_id)
        .fetch_one(&pool)
        .await
        .expect("check rollback");
    assert_eq!(inserted_count, 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_moves_source_page_updates_relations_and_graph_edges(pool: PgPool) {
    let old_owner_id = Uuid::now_v7();
    let new_owner_id = Uuid::now_v7();
    let single_rel_work_id = Uuid::now_v7();
    let multi_rel_work_id = Uuid::now_v7();
    let kept_page = build_page_key(Provider::Mal, EntityType::Anime, "700");
    let moved_page = build_page_key(Provider::AniList, EntityType::Anime, "701");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: old_owner_id,
                source_pages: vec![kept_page, moved_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: new_owner_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: single_rel_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: multi_rel_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    let mut single_rel_save = build_anime_save(single_rel_work_id, 1, "single-v1", Vec::new());
    single_rel_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::Sequel,
            Provider::AniList,
            "701",
        )],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &single_rel_save, &TestEventEncoder)
        .await
        .expect("save single-relation work");

    let mut multi_rel_save = build_anime_save(multi_rel_work_id, 1, "multi-v1", Vec::new());
    multi_rel_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![
            build_anime_relation(AnimeRelationType::Prequel, Provider::Mal, "700"),
            build_anime_relation(AnimeRelationType::Sequel, Provider::AniList, "701"),
        ],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &multi_rel_save, &TestEventEncoder)
        .await
        .expect("save multi-relation work");

    // Self-relation on old_owner (becomes relation to new_owner) and relation on new_owner (becomes self-relation).
    let mut old_owner_save = build_anime_save(old_owner_id, 1, "old-v1", Vec::new());
    old_owner_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::SpinOff,
            Provider::AniList,
            "701",
        )],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &old_owner_save, &TestEventEncoder)
        .await
        .expect("save old owner");
    let mut new_owner_save = build_anime_save(new_owner_id, 1, "new-v1", Vec::new());
    new_owner_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::SideStory,
            Provider::AniList,
            "701",
        )],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &new_owner_save, &TestEventEncoder)
        .await
        .expect("save new owner");

    assert_eq!(
        count_anime_pair_edges(&pool, single_rel_work_id, old_owner_id).await,
        2
    );
    assert_eq!(
        count_anime_pair_edges(&pool, single_rel_work_id, new_owner_id).await,
        0
    );

    let traceparent = "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01";
    let affected = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: moved_page,
            from_anime_id: Some(old_owner_id),
            to_anime_id: new_owner_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        Some(traceparent),
        &TestEventEncoder,
    )
    .await
    .expect("relink page");

    let mut expected_affected = vec![old_owner_id, new_owner_id];
    expected_affected.sort_unstable();
    assert_eq!(affected, expected_affected);

    // Single-relation work now points only at new_owner, with zero edges to old_owner.
    assert_eq!(
        count_anime_pair_edges(&pool, single_rel_work_id, new_owner_id).await,
        2
    );
    assert_eq!(
        count_anime_pair_edges(&pool, single_rel_work_id, old_owner_id).await,
        0
    );
    // Multi-relation work keeps its edge to old_owner (via page 700) and gains edges to new_owner (via 701).
    assert_eq!(
        count_anime_pair_edges(&pool, multi_rel_work_id, old_owner_id).await,
        2
    );
    assert_eq!(
        count_anime_pair_edges(&pool, multi_rel_work_id, new_owner_id).await,
        2
    );
    // Old owner's relation to 701 now resolves to new_owner (SPIN_OFF + PARENT_STORY).
    assert_eq!(
        count_anime_pair_edges(&pool, old_owner_id, new_owner_id).await,
        2
    );

    // Every work gaining/losing the page and every work whose relation target changed got exactly +1 version.
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, old_owner_id).await,
        (3, true)
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, new_owner_id).await,
        (3, true)
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, single_rel_work_id).await,
        (3, true)
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, multi_rel_work_id).await,
        (3, true)
    );
    assert_eq!(
        read_outbox_entries(&pool, single_rel_work_id).await,
        vec![
            ("anime.created".to_owned(), 2, None),
            ("anime.updated".to_owned(), 3, Some(traceparent.to_owned())),
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_moves_source_page_updates_character_edges_version_and_event(pool: PgPool) {
    let old_owner_id = Uuid::now_v7();
    let new_owner_id = Uuid::now_v7();
    let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "801");
    let anilist_page = build_page_key(Provider::AniList, EntityType::Anime, "801");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: old_owner_id,
                source_pages: vec![mal_page.clone(), anilist_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: new_owner_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    let merged_character_id = insert_unmerged_character(&pool, "Zoro").await;
    let unmerged_character_id = insert_unmerged_character(&pool, "Nami").await;
    save_character(
        &pool,
        &build_character_save(
            merged_character_id,
            1,
            "zoro-v1",
            vec![
                build_character_appearance(Provider::Mal, "801", CharacterRole::Main),
                build_character_appearance(Provider::AniList, "801", CharacterRole::Supporting),
            ],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("save merged character");
    sqlx::query(
        "INSERT INTO character_animeography (character_id, anime_page_provider, anime_page_address, role)
         VALUES ($1, 'mal', '801', 'MAIN')",
    )
    .bind(unmerged_character_id)
    .execute(&pool)
    .await
    .expect("insert unmerged character appearance");

    let traceparent = "00-11111111111111111111111111111111-2222222222222222-01";
    relink_pages(
        &pool,
        &[
            PageMoveInput {
                page_key: mal_page,
                from_anime_id: Some(old_owner_id),
                to_anime_id: new_owner_id,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: anilist_page,
                from_anime_id: Some(old_owner_id),
                to_anime_id: new_owner_id,
                is_partial_source: false,
            },
        ],
        &[],
        &[],
        Some(traceparent),
        &TestEventEncoder,
    )
    .await
    .expect("move both pages");

    assert_eq!(
        read_character_edges(&pool, merged_character_id).await,
        vec![
            (merged_character_id, new_owner_id, "APPEARS_IN".to_owned()),
            (new_owner_id, merged_character_id, "FEATURES".to_owned()),
        ]
    );
    assert_eq!(
        list_character_anime(&pool, merged_character_id)
            .await
            .expect("list character anime"),
        vec![postgres_db::CharacterAnime {
            anime_id: new_owner_id,
            role: CharacterRole::Main,
        }]
    );
    assert_eq!(read_character_version(&pool, merged_character_id).await, 3);
    assert_eq!(
        read_character_version(&pool, unmerged_character_id).await,
        2
    );
    assert_eq!(
        read_outbox_entries(&pool, merged_character_id).await,
        vec![
            ("character.created".to_owned(), 2, None),
            (
                "character.updated".to_owned(),
                3,
                Some(traceparent.to_owned())
            ),
        ]
    );
    assert_eq!(
        read_outbox_entries(&pool, unmerged_character_id).await,
        Vec::new()
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_promotes_partial_source_handles_moves_demotion_and_retries(pool: PgPool) {
    assert_eq!(
        relink_pages(&pool, &[], &[], &[], None, &TestEventEncoder)
            .await
            .expect("empty moves"),
        Vec::<Uuid>::new()
    );

    let first_work_id = Uuid::now_v7();
    let second_work_id = Uuid::now_v7();
    let third_work_id = Uuid::now_v7();
    let promoted_page = build_page_key(Provider::Mal, EntityType::Anime, "901");
    let moved_partial_page = build_page_key(Provider::AniList, EntityType::Anime, "902");
    let partial_to_source_page = build_page_key(Provider::Kitsu, EntityType::Anime, "kitsu-903");
    let new_unowned_source = build_page_key(Provider::AniDb, EntityType::Anime, "904");
    let new_unowned_partial = build_page_key(Provider::AniSearch, EntityType::Anime, "905");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: first_work_id,
                source_pages: Vec::new(),
                partial_source_pages: vec![
                    promoted_page.clone(),
                    moved_partial_page.clone(),
                    partial_to_source_page.clone(),
                ],
            },
            NewAnimeInput {
                anime_id: second_work_id,
                source_pages: Vec::new(),
                partial_source_pages: vec![promoted_page.clone()],
            },
            NewAnimeInput {
                anime_id: third_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    // Promote partial->source on first_work, move partial first->second, move partial first->source on third,
    // and link unowned source + partial pages.
    let moves = vec![
        PageMoveInput {
            page_key: promoted_page.clone(),
            from_anime_id: Some(first_work_id),
            to_anime_id: first_work_id,
            is_partial_source: false,
        },
        PageMoveInput {
            page_key: moved_partial_page.clone(),
            from_anime_id: Some(first_work_id),
            to_anime_id: second_work_id,
            is_partial_source: true,
        },
        PageMoveInput {
            page_key: partial_to_source_page.clone(),
            from_anime_id: Some(first_work_id),
            to_anime_id: third_work_id,
            is_partial_source: false,
        },
        PageMoveInput {
            page_key: new_unowned_source.clone(),
            from_anime_id: None,
            to_anime_id: first_work_id,
            is_partial_source: false,
        },
        PageMoveInput {
            page_key: new_unowned_partial.clone(),
            from_anime_id: None,
            to_anime_id: second_work_id,
            is_partial_source: true,
        },
    ];
    let affected = relink_pages(&pool, &moves, &[], &[], None, &TestEventEncoder)
        .await
        .expect("apply moves");
    let mut expected = vec![first_work_id, second_work_id, third_work_id];
    expected.sort_unstable();
    assert_eq!(affected, expected);

    // Repeating the same moves is an idempotent no-op.
    assert_eq!(
        relink_pages(&pool, &moves, &[], &[], None, &TestEventEncoder)
            .await
            .expect("retry moves"),
        Vec::<Uuid>::new()
    );

    // Move source promoted_page from first->second (where second holds it as partial!) and simultaneously
    // keep it as a partial source on first in one batch.
    relink_pages(
        &pool,
        &[
            PageMoveInput {
                page_key: promoted_page.clone(),
                from_anime_id: Some(first_work_id),
                to_anime_id: second_work_id,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: promoted_page.clone(),
                from_anime_id: None,
                to_anime_id: first_work_id,
                is_partial_source: true,
            },
        ],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("swap source and partial roles across two works");

    let owners = find_entities_by_pages(&pool, std::slice::from_ref(&promoted_page))
        .await
        .expect("lookup swapped page");
    assert_eq!(
        owners
            .iter()
            .map(|owner| (owner.entity_id, owner.is_partial_source))
            .collect::<Vec<_>>(),
        vec![(second_work_id, false), (first_work_id, true)]
    );

    // Demote source page on second_work to partial source on second_work.
    let demote_affected = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: promoted_page.clone(),
            from_anime_id: Some(second_work_id),
            to_anime_id: second_work_id,
            is_partial_source: true,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("demote source to partial");
    assert_eq!(demote_affected, vec![second_work_id]);
    let after_demote = find_entities_by_pages(&pool, std::slice::from_ref(&promoted_page))
        .await
        .expect("lookup demoted page");
    assert!(after_demote.iter().all(|owner| owner.is_partial_source));

    // Promote back to second_work, then demote to first_work which already holds it as a partial source.
    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: promoted_page.clone(),
            from_anime_id: Some(second_work_id),
            to_anime_id: second_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("re-promote on second_work");
    let demote_to_existing_partial = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: promoted_page,
            from_anime_id: Some(second_work_id),
            to_anime_id: first_work_id,
            is_partial_source: true,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("demote source to work already holding partial link");
    assert_eq!(demote_to_existing_partial, vec![second_work_id]);

    // Linking a page that a work already relates to itself keeps old_target == new_target (None).
    let self_rel_page = build_page_key(Provider::Mal, EntityType::Anime, "999");
    sqlx::query(
        "INSERT INTO anime_related_anime (from_anime_id, provider, relation_type, to_page_provider, to_page_address)
         VALUES ($1, 'mal', 'SEQUEL', 'mal', '999')",
    )
    .bind(third_work_id)
    .execute(&pool)
    .await
    .expect("insert self-targeting relation");
    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: self_rel_page,
            from_anime_id: None,
            to_anime_id: third_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("link self-targeted page");
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_swaps_same_provider_pages_between_works(pool: PgPool) {
    let first_work_id = Uuid::now_v7();
    let second_work_id = Uuid::now_v7();
    let first_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "1001");
    let second_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "1002");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: first_work_id,
                source_pages: vec![first_mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: second_work_id,
                source_pages: vec![second_mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create both works");
    let first_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "1001:1");
    let second_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "1002:1");
    let first_episode = build_listed_episode(1, std::slice::from_ref(&first_episode_page));
    let second_episode = build_listed_episode(1, std::slice::from_ref(&second_episode_page));
    save_work_episodes(
        &pool,
        first_work_id,
        "first-v1",
        vec![first_episode.clone()],
    )
    .await;
    save_work_episodes(
        &pool,
        second_work_id,
        "second-v1",
        vec![second_episode.clone()],
    )
    .await;

    relink_pages(
        &pool,
        &[
            PageMoveInput {
                page_key: first_mal_page.clone(),
                from_anime_id: Some(first_work_id),
                to_anime_id: second_work_id,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: second_mal_page.clone(),
                from_anime_id: Some(second_work_id),
                to_anime_id: first_work_id,
                is_partial_source: false,
            },
        ],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("two-phase swap avoids unique provider violation");

    let owners = find_entities_by_pages(&pool, &[first_mal_page, second_mal_page])
        .await
        .expect("read swapped owners");
    assert_eq!(
        owners
            .iter()
            .map(|owner| (owner.page_key.address().as_str(), owner.entity_id))
            .collect::<Vec<_>>(),
        vec![("1001", second_work_id), ("1002", first_work_id)]
    );
    for episode in [&first_episode, &second_episode] {
        assert_eq!(
            read_episode_links(&pool, episode.episode_id).await,
            (Vec::new(), Vec::new())
        );
        assert_eq!(
            read_episode_state(&pool, episode.episode_id).await,
            (2, false, false)
        );
    }

    save_work_episodes(
        &pool,
        first_work_id,
        "first-v2",
        vec![EpisodeReference {
            episode_id: first_episode.episode_id,
            ..second_episode.clone()
        }],
    )
    .await;
    save_work_episodes(
        &pool,
        second_work_id,
        "second-v2",
        vec![EpisodeReference {
            episode_id: second_episode.episode_id,
            ..first_episode.clone()
        }],
    )
    .await;

    assert_eq!(
        read_episode_links(&pool, first_episode.episode_id).await,
        (vec!["mal:1002:1".to_owned()], vec!["mal".to_owned()])
    );
    assert_eq!(
        read_episode_links(&pool, second_episode.episode_id).await,
        (vec!["mal:1001:1".to_owned()], vec!["mal".to_owned()])
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_moved_source_page_releases_episodes_and_moving_back_restores_them(
    pool: PgPool,
) {
    let losing_work_id = Uuid::now_v7();
    let gaining_work_id = Uuid::now_v7();
    let kitsu_work_page = build_page_key(Provider::Kitsu, EntityType::Anime, "cowboy-bebop");
    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: losing_work_id,
                source_pages: vec![
                    build_page_key(Provider::Mal, EntityType::Anime, "1"),
                    kitsu_work_page.clone(),
                ],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: gaining_work_id,
                source_pages: vec![build_page_key(Provider::AniList, EntityType::Anime, "6")],
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create both works");
    let mal_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "1:1");
    let kitsu_first_page = build_page_key(Provider::Kitsu, EntityType::Episode, "229115");
    let kitsu_second_page = build_page_key(Provider::Kitsu, EntityType::Episode, "229116");
    let shared_episode =
        build_listed_episode(1, &[mal_episode_page.clone(), kitsu_first_page.clone()]);
    let kitsu_only_episode = build_listed_episode(2, std::slice::from_ref(&kitsu_second_page));
    save_work_episodes(
        &pool,
        losing_work_id,
        "losing-v1",
        vec![shared_episode.clone(), kitsu_only_episode.clone()],
    )
    .await;
    let mut kitsu_only_merge = build_episode_save(kitsu_only_episode.episode_id, 2, "Episode 2");
    kitsu_only_merge.page_sources = kitsu_only_episode.page_sources.clone();
    save_episode(&pool, &kitsu_only_merge, &TestEventEncoder)
        .await
        .expect("merge the Kitsu-only episode");
    let move_to_gaining = PageMoveInput {
        page_key: kitsu_work_page.clone(),
        from_anime_id: Some(losing_work_id),
        to_anime_id: gaining_work_id,
        is_partial_source: false,
    };

    relink_pages(
        &pool,
        std::slice::from_ref(&move_to_gaining),
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("move the Kitsu page");

    assert_eq!(
        read_episode_links(&pool, shared_episode.episode_id).await,
        (vec!["mal:1:1".to_owned()], vec!["mal".to_owned()])
    );
    assert_eq!(
        read_episode_state(&pool, shared_episode.episode_id).await,
        (2, true, false)
    );
    assert_eq!(
        read_episode_links(&pool, kitsu_only_episode.episode_id).await,
        (Vec::new(), Vec::new())
    );
    assert_eq!(
        read_episode_state(&pool, kitsu_only_episode.episode_id).await,
        (3, false, false)
    );

    let retried_ids = relink_pages(&pool, &[move_to_gaining], &[], &[], None, &TestEventEncoder)
        .await
        .expect("retry the move");
    assert_eq!(retried_ids, Vec::<Uuid>::new());
    assert_eq!(
        read_episode_state(&pool, shared_episode.episode_id).await,
        (2, true, false)
    );

    let gaining_episode = build_listed_episode(1, std::slice::from_ref(&kitsu_first_page));
    save_work_episodes(
        &pool,
        gaining_work_id,
        "gaining-v1",
        vec![gaining_episode.clone()],
    )
    .await;
    assert_eq!(
        read_episode_links(&pool, gaining_episode.episode_id).await,
        (vec!["kitsu:229115".to_owned()], vec!["kitsu".to_owned()])
    );

    let mal_only_episode = build_listed_episode(1, std::slice::from_ref(&mal_episode_page));
    save_work_episodes(
        &pool,
        losing_work_id,
        "losing-v2",
        vec![EpisodeReference {
            episode_id: shared_episode.episode_id,
            ..mal_only_episode
        }],
    )
    .await;
    assert_eq!(
        read_episode_state(&pool, kitsu_only_episode.episode_id).await,
        (4, false, true)
    );
    assert_eq!(
        read_episode_state(&pool, shared_episode.episode_id).await,
        (2, true, false)
    );

    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: kitsu_work_page,
            from_anime_id: Some(gaining_work_id),
            to_anime_id: losing_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("move the Kitsu page back");
    assert_eq!(
        read_episode_links(&pool, gaining_episode.episode_id).await,
        (Vec::new(), Vec::new())
    );
    let known_episodes = load_anime(&pool, losing_work_id)
        .await
        .expect("load the losing work")
        .known_episodes;
    assert_eq!(
        known_episodes
            .iter()
            .map(|episode| (episode.episode_id, episode.episode_number))
            .collect::<Vec<_>>(),
        vec![
            (shared_episode.episode_id, 1),
            (kitsu_only_episode.episode_id, 2)
        ]
    );

    let restored_outcome = save_work_episodes(
        &pool,
        losing_work_id,
        "losing-v3",
        vec![shared_episode.clone(), kitsu_only_episode.clone()],
    )
    .await;

    assert_eq!(
        restored_outcome.created_episode_ids,
        vec![kitsu_only_episode.episode_id]
    );
    assert_eq!(
        read_episode_links(&pool, shared_episode.episode_id).await,
        (
            vec!["kitsu:229115".to_owned(), "mal:1:1".to_owned()],
            vec!["kitsu".to_owned(), "mal".to_owned()]
        )
    );
    assert_eq!(
        read_episode_links(&pool, kitsu_only_episode.episode_id).await,
        (vec!["kitsu:229116".to_owned()], vec!["kitsu".to_owned()])
    );
    assert_eq!(
        read_episode_state(&pool, kitsu_only_episode.episode_id).await,
        (5, true, false)
    );
    let (is_merged, merge_version): (bool, Option<i32>) =
        sqlx::query_as("SELECT merged_at IS NOT NULL, merge_version FROM episode WHERE id = $1")
            .bind(kitsu_only_episode.episode_id)
            .fetch_one(&pool)
            .await
            .expect("read the merge state");
    assert!(!is_merged);
    assert_eq!(merge_version, None);
    save_episode(
        &pool,
        &SaveEpisodeInput {
            expected_version: 5,
            ..kitsu_only_merge
        },
        &TestEventEncoder,
    )
    .await
    .expect("merge the brought-back episode");
    assert_eq!(
        read_outbox_entries(&pool, kitsu_only_episode.episode_id)
            .await
            .into_iter()
            .map(|(subject, version, _)| (subject, version))
            .collect::<Vec<_>>(),
        vec![
            ("episode.created".to_owned(), 2),
            ("episode.deleted".to_owned(), 4),
            ("episode.created".to_owned(), 6),
        ]
    );

    save_work_episodes(&pool, gaining_work_id, "gaining-v2", Vec::new()).await;
    assert_eq!(
        read_episode_state(&pool, gaining_episode.episode_id).await,
        (3, false, true)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_partial_move_keeps_episodes_and_demotion_releases_them(pool: PgPool) {
    let work_id = Uuid::now_v7();
    let other_work_id = Uuid::now_v7();
    let kitsu_work_page = build_page_key(Provider::Kitsu, EntityType::Anime, "trigun");
    let anilist_partial_page = build_page_key(Provider::AniList, EntityType::Anime, "6");
    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: work_id,
                source_pages: vec![kitsu_work_page.clone()],
                partial_source_pages: vec![anilist_partial_page.clone()],
            },
            NewAnimeInput {
                anime_id: other_work_id,
                source_pages: vec![build_page_key(Provider::Mal, EntityType::Anime, "6")],
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create both works");
    let kitsu_episode = build_listed_episode(
        1,
        &[build_page_key(Provider::Kitsu, EntityType::Episode, "1001")],
    );
    let corrected_episode = build_listed_episode(
        2,
        &[build_page_key(Provider::Kitsu, EntityType::Episode, "1002")],
    );
    save_work_episodes(
        &pool,
        work_id,
        "work-v1",
        vec![kitsu_episode.clone(), corrected_episode.clone()],
    )
    .await;
    sqlx::query(
        "INSERT INTO episode_field_correction (episode_id, field_name, value_message, value, approved_by)
         VALUES ($1, 'title', 'google.protobuf.StringValue', '\\x00'::bytea, 'operator')",
    )
    .bind(corrected_episode.episode_id)
    .execute(&pool)
    .await
    .expect("insert a correction");

    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: anilist_partial_page,
            from_anime_id: Some(work_id),
            to_anime_id: other_work_id,
            is_partial_source: true,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("move the partial-source page");

    assert_eq!(
        read_episode_state(&pool, kitsu_episode.episode_id).await,
        (1, false, false)
    );
    assert_eq!(
        read_episode_links(&pool, kitsu_episode.episode_id).await,
        (vec!["kitsu:1001".to_owned()], vec!["kitsu".to_owned()])
    );

    let demotion = PageMoveInput {
        page_key: kitsu_work_page,
        from_anime_id: Some(work_id),
        to_anime_id: work_id,
        is_partial_source: true,
    };
    relink_pages(
        &pool,
        std::slice::from_ref(&demotion),
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("demote the Kitsu page to a partial source");
    relink_pages(&pool, &[demotion], &[], &[], None, &TestEventEncoder)
        .await
        .expect("retry the demotion");

    assert_eq!(
        read_episode_links(&pool, kitsu_episode.episode_id).await,
        (Vec::new(), Vec::new())
    );
    assert_eq!(
        read_episode_state(&pool, kitsu_episode.episode_id).await,
        (2, false, false)
    );
    assert_eq!(
        read_episode_state(&pool, corrected_episode.episode_id).await,
        (2, true, false)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_errors_on_missing_deleted_and_ownership_conflicts(pool: PgPool) {
    let first_work_id = Uuid::now_v7();
    let second_work_id = Uuid::now_v7();
    let third_work_id = Uuid::now_v7();
    let deleted_work_id = Uuid::now_v7();
    let owned_page = build_page_key(Provider::Mal, EntityType::Anime, "1101");
    let second_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "1102");
    let unowned_page = build_page_key(Provider::AniList, EntityType::Anime, "1103");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: first_work_id,
                source_pages: vec![owned_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: second_work_id,
                source_pages: vec![second_mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: third_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: deleted_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");
    delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: deleted_work_id,
            expected_version: 1,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete fourth work");

    let missing_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: unowned_page.clone(),
            from_anime_id: None,
            to_anime_id: Uuid::now_v7(),
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("missing work rejected");
    assert!(missing_error.is_not_found());

    let deleted_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: unowned_page.clone(),
            from_anime_id: None,
            to_anime_id: deleted_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("deleted work rejected");
    assert!(deleted_error.is_precondition_failed());

    let wrong_from_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: owned_page.clone(),
            from_anime_id: Some(third_work_id),
            to_anime_id: second_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("wrong source owner rejected");
    assert!(wrong_from_error.is_precondition_failed());

    let unowned_claim_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: owned_page.clone(),
            from_anime_id: None,
            to_anime_id: third_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("claiming owned page without from_anime_id rejected");
    assert!(unowned_claim_error.is_precondition_failed());

    let missing_from_link_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: unowned_page.clone(),
            from_anime_id: Some(first_work_id),
            to_anime_id: second_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("moving unowned page with from_anime_id rejected");
    assert!(missing_from_link_error.is_precondition_failed());

    let missing_partial_from_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: unowned_page,
            from_anime_id: Some(first_work_id),
            to_anime_id: second_work_id,
            is_partial_source: true,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("moving absent partial link rejected");
    assert!(missing_partial_from_error.is_precondition_failed());

    let source_as_partial_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: owned_page.clone(),
            from_anime_id: None,
            to_anime_id: first_work_id,
            is_partial_source: true,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("linking own source as partial rejected");
    assert!(source_as_partial_error.is_precondition_failed());

    let provider_unique_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: owned_page,
            from_anime_id: Some(first_work_id),
            to_anime_id: second_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("two MAL source pages on one work violate unique constraint");
    assert!(provider_unique_error.is_unique_violation());
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_anime_cleans_links_relations_edges_notifies_dependents_and_supports_retry(
    pool: PgPool,
) {
    let removed_work_id = Uuid::now_v7();
    let survivor_work_id = Uuid::now_v7();
    let relating_work_id = Uuid::now_v7();
    let target_work_id = Uuid::now_v7();
    let removed_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "1201");
    let removed_anilist_page = build_page_key(Provider::AniList, EntityType::Anime, "1201");
    let removed_partial_page = build_page_key(Provider::AniDb, EntityType::Anime, "1201");
    let target_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "1202");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: removed_work_id,
                source_pages: vec![removed_mal_page.clone(), removed_anilist_page.clone()],
                partial_source_pages: vec![removed_partial_page],
            },
            NewAnimeInput {
                anime_id: survivor_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: relating_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: target_work_id,
                source_pages: vec![target_mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    let removed_episode = build_listed_episode(
        1,
        &[build_page_key(Provider::Mal, EntityType::Episode, "1201:1")],
    );
    let mut removed_save = build_anime_save(
        removed_work_id,
        1,
        "removed-v1",
        vec![removed_episode.clone()],
    );
    removed_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::Sequel,
            Provider::Mal,
            "1202",
        )],
        source_materials: vec![AnimeSourceMaterial {
            relation_type: SourceMaterialRelationType::Adaptation,
            title: "Manga 1201".to_owned(),
            title_english: None,
            title_japanese: None,
            source_material_type: SourceMaterialType::Manga,
            status: None,
            score: None,
            chapters: None,
            volumes: None,
            images: Vec::new(),
            xrefs: vec![SourceMaterialXref {
                provider: Provider::Mal,
                external_id: "1201".to_owned(),
                url: "https://myanimelist.net/manga/1201".to_owned(),
            }],
        }],
        companies: vec![AnimeCompany {
            name: "Studio 1201".to_owned(),
            description: None,
            roles: vec![CompanyRole::Studio],
            xrefs: vec![CompanyXref {
                provider: Provider::Mal,
                url: "https://myanimelist.net/anime/producer/1201".to_owned(),
            }],
        }],
    };
    save_anime(&pool, &removed_save, &TestEventEncoder)
        .await
        .expect("save removed work with relations, source material, and studio");

    let mut relating_save = build_anime_save(relating_work_id, 1, "rel-v1", Vec::new());
    relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::Prequel,
            Provider::Mal,
            "1201",
        )],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &relating_save, &TestEventEncoder)
        .await
        .expect("save relating work");

    let character_id = insert_unmerged_character(&pool, "Sanji").await;
    save_character(
        &pool,
        &build_character_save(
            character_id,
            1,
            "sanji-v1",
            vec![
                build_character_appearance(Provider::Mal, "1201", CharacterRole::Main),
                build_character_appearance(Provider::AniList, "1201", CharacterRole::Supporting),
            ],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("save character");

    let traceparent = "00-cccccccccccccccccccccccccccccccc-dddddddddddddddd-01";
    let delete_outcome = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: removed_work_id,
            expected_version: 2,
            merged_into_anime_id: Some(survivor_work_id),
        },
        Some(traceparent),
        &TestEventEncoder,
    )
    .await
    .expect("delete anime succeeds");
    assert_eq!(
        delete_outcome,
        DeleteAnimeOutcome {
            has_changed: true,
            version: 3,
        }
    );
    assert_eq!(
        read_episode_state(&pool, removed_episode.episode_id).await,
        (2, false, true)
    );
    assert_eq!(
        read_episode_links(&pool, removed_episode.episode_id)
            .await
            .0,
        Vec::<String>::new()
    );

    // Verify soft-delete fields and hidden visibility.
    let (deleted_present, merged_into, stored_version): (bool, Option<Uuid>, i64) = sqlx::query_as(
        "SELECT deleted_at IS NOT NULL, merged_into_anime_id, version FROM anime WHERE id = $1",
    )
    .bind(removed_work_id)
    .fetch_one(&pool)
    .await
    .expect("read deleted anime");
    assert!(deleted_present);
    assert_eq!(merged_into, Some(survivor_work_id));
    assert_eq!(stored_version, 3);
    assert!(
        read_visible_anime(&pool, removed_work_id)
            .await
            .expect_err("deleted work hidden")
            .is_not_found()
    );

    // Verify links, own relations, and all graph edges from/to removed_work are gone.
    let remaining_links: i64 = sqlx::query_scalar(
        "SELECT (SELECT COUNT(*) FROM anime_source WHERE anime_id = $1)
              + (SELECT COUNT(*) FROM anime_partial_source WHERE anime_id = $1)
              + (SELECT COUNT(*) FROM anime_related_anime WHERE from_anime_id = $1)
              + (SELECT COUNT(*) FROM graph_edge WHERE from_id = $1 OR to_id = $1)",
    )
    .bind(removed_work_id)
    .fetch_one(&pool)
    .await
    .expect("count remaining rows");
    assert_eq!(remaining_links, 0);

    // Other work's relation row stays, version bumped, anime.updated emitted.
    let kept_relating_rows: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM anime_related_anime WHERE from_anime_id = $1")
            .bind(relating_work_id)
            .fetch_one(&pool)
            .await
            .expect("count relating work rows");
    assert_eq!(kept_relating_rows, 1);
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, relating_work_id).await,
        (3, true)
    );
    assert_eq!(
        read_outbox_entries(&pool, relating_work_id).await,
        vec![
            ("anime.created".to_owned(), 2, None),
            ("anime.updated".to_owned(), 3, Some(traceparent.to_owned())),
        ]
    );

    // Character keeps animeography, loses edges, version bumped once, character.updated emitted.
    assert_eq!(read_character_edges(&pool, character_id).await, Vec::new());
    assert_eq!(read_character_version(&pool, character_id).await, 3);
    assert_eq!(
        read_outbox_entries(&pool, character_id).await,
        vec![
            ("character.created".to_owned(), 2, None),
            (
                "character.updated".to_owned(),
                3,
                Some(traceparent.to_owned())
            ),
        ]
    );

    // anime.deleted emitted with traceparent.
    assert_eq!(
        read_outbox_entries(&pool, removed_work_id).await,
        vec![
            ("anime.created".to_owned(), 2, None),
            ("anime.deleted".to_owned(), 3, Some(traceparent.to_owned())),
        ]
    );

    // Exact retry returns has_changed = false without writing a second event.
    let retry_outcome = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: removed_work_id,
            expected_version: 2,
            merged_into_anime_id: Some(survivor_work_id),
        },
        Some(traceparent),
        &UncalledEventEncoder,
    )
    .await
    .expect("idempotent retry succeeds");
    assert_eq!(
        retry_outcome,
        DeleteAnimeOutcome {
            has_changed: false,
            version: 3,
        }
    );
    assert_eq!(read_outbox_entries(&pool, removed_work_id).await.len(), 2);

    // Surviving work can now claim the freed source pages immediately.
    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: removed_mal_page,
            from_anime_id: None,
            to_anime_id: survivor_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("survivor claims freed page");
    assert_eq!(
        count_anime_pair_edges(&pool, relating_work_id, survivor_work_id).await,
        2
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_anime_errors_on_invalid_merge_target_missing_stale_and_conflict(pool: PgPool) {
    let active_work_id = insert_unmerged_anime(&pool).await;
    let first_survivor_id = insert_unmerged_anime(&pool).await;
    let second_survivor_id = insert_unmerged_anime(&pool).await;
    let deleted_survivor_id = insert_unmerged_anime(&pool).await;
    delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: deleted_survivor_id,
            expected_version: 1,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete target work");

    let self_merge = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: active_work_id,
            expected_version: 1,
            merged_into_anime_id: Some(active_work_id),
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("self-merge rejected");
    assert!(self_merge.is_invalid_argument());

    let missing_work = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: Uuid::now_v7(),
            expected_version: 1,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("missing work rejected");
    assert!(missing_work.is_not_found());

    let stale_active = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: active_work_id,
            expected_version: 99,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("stale version rejected");
    assert!(stale_active.is_version_conflict());

    let missing_survivor = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: active_work_id,
            expected_version: 1,
            merged_into_anime_id: Some(Uuid::now_v7()),
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("missing merge target rejected");
    assert!(missing_survivor.is_invalid_argument());

    let deleted_survivor = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: active_work_id,
            expected_version: 1,
            merged_into_anime_id: Some(deleted_survivor_id),
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("deleted merge target rejected");
    assert!(deleted_survivor.is_invalid_argument());

    delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: active_work_id,
            expected_version: 1,
            merged_into_anime_id: Some(first_survivor_id),
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect("valid delete succeeds");

    let different_target = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: active_work_id,
            expected_version: 1,
            merged_into_anime_id: Some(second_survivor_id),
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("different merge target on deleted work rejected");
    assert!(different_target.is_precondition_failed());

    let stale_deleted = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: active_work_id,
            expected_version: 5,
            merged_into_anime_id: Some(first_survivor_id),
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("wrong version on already-deleted work rejected");
    assert!(stale_deleted.is_version_conflict());
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_concurrent_with_saves_and_page_observation_never_deadlocks(pool: PgPool) {
    for attempt in 0..10 {
        let address = format!("{}", 2000 + attempt);
        let first_work_id = Uuid::now_v7();
        let second_work_id = Uuid::now_v7();
        let relating_work_id = Uuid::now_v7();
        let character_id = insert_unmerged_character(&pool, "Concurrent Hero").await;
        let moved_page = build_page_key(Provider::Mal, EntityType::Anime, &address);

        create_anime(
            &pool,
            &[
                NewAnimeInput {
                    anime_id: first_work_id,
                    source_pages: vec![moved_page.clone()],
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: second_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: relating_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
            ],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create concurrent test works");

        let mut relating_save = build_anime_save(relating_work_id, 1, "rel-v1", Vec::new());
        relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Sequel,
                Provider::Mal,
                &address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        save_anime(&pool, &relating_save, &TestEventEncoder)
            .await
            .expect("initial relating save");
        save_character(
            &pool,
            &build_character_save(
                character_id,
                1,
                "char-v1",
                vec![build_character_appearance(
                    Provider::Mal,
                    &address,
                    CharacterRole::Main,
                )],
            ),
            &TestEventEncoder,
        )
        .await
        .expect("initial character save");

        let mut second_relating_save = build_anime_save(relating_work_id, 2, "rel-v2", Vec::new());
        second_relating_save.relations_and_graph = relating_save.relations_and_graph.clone();
        let second_character_save = build_character_save(
            character_id,
            2,
            "char-v2",
            vec![build_character_appearance(
                Provider::Mal,
                &address,
                CharacterRole::Main,
            )],
        );
        let page_observation = PageObservation {
            page_key: moved_page.clone(),
            observed_at: Utc::now() - Duration::seconds(5),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: format!(r#"{{"id":{address}}}"#).into_bytes(),
                }],
            },
        };

        let move_batch = [PageMoveInput {
            page_key: moved_page,
            from_anime_id: Some(first_work_id),
            to_anime_id: second_work_id,
            is_partial_source: false,
        }];
        let (relink_outcome, anime_save_outcome, char_save_outcome, observe_outcome) = tokio::join!(
            relink_pages(&pool, &move_batch, &[], &[], None, &TestEventEncoder),
            save_anime(&pool, &second_relating_save, &TestEventEncoder),
            save_character(&pool, &second_character_save, &TestEventEncoder),
            record_page_observation(&pool, page_observation),
        );

        relink_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: relink failed: {error}"));
        observe_outcome
            .unwrap_or_else(|error| panic!("attempt {attempt}: observe failed: {error}"));
        if let Err(anime_error) = anime_save_outcome {
            assert!(
                anime_error.is_version_conflict(),
                "attempt {attempt}: unexpected anime save error: {anime_error}"
            );
        }
        if let Err(char_error) = char_save_outcome {
            assert!(
                char_error.is_version_conflict(),
                "attempt {attempt}: unexpected character save error: {char_error}"
            );
        }

        assert_eq!(
            count_anime_pair_edges(&pool, relating_work_id, second_work_id).await,
            2
        );
        assert_eq!(
            count_anime_pair_edges(&pool, relating_work_id, first_work_id).await,
            0
        );
        assert_eq!(
            read_character_edges(&pool, character_id).await,
            vec![
                (character_id, second_work_id, "APPEARS_IN".to_owned()),
                (second_work_id, character_id, "FEATURES".to_owned()),
            ]
        );
    }
}

/// Builds a first save of a work that stores a URL for each of its pages.
fn build_save_with_page_urls(anime_id: Uuid, page_keys: &[PageKey]) -> SaveAnimeInput {
    let mut anime_save = build_anime_save(anime_id, 1, "1:with-urls", Vec::new());
    anime_save.page_sources = page_keys
        .iter()
        .map(|page_key| PageSource {
            page_key: page_key.clone(),
            source: Some(
                Url::parse(&format!(
                    "https://{}.test/anime/{}",
                    page_key.provider(),
                    page_key.address()
                ))
                .expect("valid URL"),
            ),
            title: None,
        })
        .collect();
    anime_save
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_concurrent_with_save_of_moved_pages_never_deadlocks(pool: PgPool) {
    for attempt in 1..=20 {
        let address = attempt.to_string();
        let source_anime_id = Uuid::now_v7();
        let target_anime_id = Uuid::now_v7();
        let moved_pages = [Provider::Mal, Provider::Kitsu, Provider::AniList]
            .map(|provider| build_page_key(provider, EntityType::Anime, &address));
        let unowned_page = build_page_key(Provider::AniDb, EntityType::Anime, &address);
        let new_works = [
            (source_anime_id, moved_pages.to_vec()),
            (target_anime_id, Vec::new()),
        ]
        .map(|(anime_id, source_pages)| NewAnimeInput {
            anime_id,
            source_pages,
            partial_source_pages: Vec::new(),
        });
        create_anime(&pool, &new_works, None, &TestEventEncoder)
            .await
            .expect("create the works");
        let mut page_moves: Vec<PageMoveInput> = moved_pages
            .iter()
            .map(|page_key| PageMoveInput {
                page_key: page_key.clone(),
                from_anime_id: Some(source_anime_id),
                to_anime_id: target_anime_id,
                is_partial_source: false,
            })
            .collect();
        page_moves.push(PageMoveInput {
            page_key: unowned_page,
            from_anime_id: None,
            to_anime_id: target_anime_id,
            is_partial_source: false,
        });
        let anime_save = build_save_with_page_urls(source_anime_id, &moved_pages);

        let (save_outcome, move_outcome) = tokio::join!(
            save_anime(&pool, &anime_save, &TestEventEncoder),
            relink_pages(&pool, &page_moves, &[], &[], None, &TestEventEncoder)
        );

        move_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: move failed: {error}"));
        if let Err(save_error) = save_outcome {
            assert!(
                save_error.is_version_conflict(),
                "attempt {attempt}: unexpected save error: {save_error}"
            );
        }
        let pages_per_work: Vec<(Uuid, i64)> = sqlx::query_as(
            "SELECT anime_id, count(*) FROM anime_source WHERE anime_id = ANY($1) GROUP BY 1",
        )
        .bind(vec![source_anime_id, target_anime_id])
        .fetch_all(&pool)
        .await
        .expect("read the page links");
        assert_eq!(pages_per_work, vec![(target_anime_id, 4)]);
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn link_anime_source_page_concurrent_with_save_of_page_never_deadlocks(pool: PgPool) {
    for attempt in 1..=20 {
        let anime_id = Uuid::now_v7();
        let page_key = build_page_key(Provider::Mal, EntityType::Anime, &attempt.to_string());
        create_anime(
            &pool,
            &[NewAnimeInput {
                anime_id,
                source_pages: vec![page_key.clone()],
                partial_source_pages: Vec::new(),
            }],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create the work");
        let anime_save = build_save_with_page_urls(anime_id, std::slice::from_ref(&page_key));

        let (save_outcome, link_outcome) = tokio::join!(
            save_anime(&pool, &anime_save, &TestEventEncoder),
            link_anime_source_page(&pool, anime_id, &page_key, &TestEventEncoder)
        );

        save_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: save failed: {error}"));
        link_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: link failed: {error}"));
    }
}

/// Waits until `waiting_count` connections of this test's database are blocked on a lock.
async fn wait_until_locks_are_awaited(pool: &PgPool, waiting_count: i64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let blocked_count: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM pg_stat_activity
             WHERE datname = current_database() AND wait_event_type = 'Lock'",
        )
        .fetch_one(pool)
        .await
        .expect("count the blocked connections");
        if blocked_count == waiting_count {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "{blocked_count} of {waiting_count} connections are blocked on a lock"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_episode_concurrent_with_relink_of_source_page_never_deadlocks(pool: PgPool) {
    let losing_work_id = Uuid::now_v7();
    let gaining_work_id = Uuid::now_v7();
    let work_page = build_page_key(Provider::Mal, EntityType::Anime, "1");
    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: losing_work_id,
                source_pages: vec![work_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: gaining_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create both works");
    let episode_page = build_page_key(Provider::Mal, EntityType::Episode, "1:1");
    let listed_episode = build_listed_episode(1, &[episode_page]);
    let episode_id = listed_episode.episode_id;
    save_work_episodes(&pool, losing_work_id, "losing-v1", vec![listed_episode]).await;

    // Holding the episode's page link stops the relink after it locked the works, so the
    // delete always starts while the relink is halfway.
    let mut link_tx = pool.begin().await.expect("begin");
    sqlx::query("SELECT 1 FROM episode_source WHERE episode_id = $1 FOR UPDATE")
        .bind(episode_id)
        .execute(&mut *link_tx)
        .await
        .expect("hold the page link");
    let relink_task = tokio::spawn({
        let pool = pool.clone();
        async move {
            let page_move = PageMoveInput {
                page_key: work_page,
                from_anime_id: Some(losing_work_id),
                to_anime_id: gaining_work_id,
                is_partial_source: false,
            };
            relink_pages(&pool, &[page_move], &[], &[], None, &TestEventEncoder).await
        }
    });
    wait_until_locks_are_awaited(&pool, 1).await;
    let delete_task = tokio::spawn({
        let pool = pool.clone();
        async move { delete_episode(&pool, episode_id, 1, None, &TestEventEncoder).await }
    });
    wait_until_locks_are_awaited(&pool, 2).await;
    link_tx.commit().await.expect("release the page link");

    relink_task
        .await
        .expect("join the relink")
        .expect("the relink completes");
    let delete_error = delete_task
        .await
        .expect("join the delete")
        .expect_err("the relink raised the episode's version");
    assert!(delete_error.is_version_conflict(), "{delete_error}");
    assert_eq!(
        read_episode_links(&pool, episode_id).await,
        (Vec::new(), Vec::new())
    );
    delete_episode(&pool, episode_id, 2, None, &TestEventEncoder)
        .await
        .expect("delete the episode at its new version");
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_anime_concurrent_with_saves_never_deadlocks(pool: PgPool) {
    for attempt in 0..10 {
        let address = format!("{}", 2500 + attempt);
        let removed_work_id = Uuid::now_v7();
        let relating_work_id = Uuid::now_v7();
        let character_id = insert_unmerged_character(&pool, "Delete Race Hero").await;
        let owned_page = build_page_key(Provider::Mal, EntityType::Anime, &address);

        create_anime(
            &pool,
            &[
                NewAnimeInput {
                    anime_id: removed_work_id,
                    source_pages: vec![owned_page],
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: relating_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
            ],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create works");

        let mut relating_save = build_anime_save(relating_work_id, 1, "rel-v1", Vec::new());
        relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Sequel,
                Provider::Mal,
                &address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        save_anime(&pool, &relating_save, &TestEventEncoder)
            .await
            .expect("initial relating save");
        save_character(
            &pool,
            &build_character_save(
                character_id,
                1,
                "char-v1",
                vec![build_character_appearance(
                    Provider::Mal,
                    &address,
                    CharacterRole::Main,
                )],
            ),
            &TestEventEncoder,
        )
        .await
        .expect("initial character save");

        let mut second_relating_save = build_anime_save(relating_work_id, 2, "rel-v2", Vec::new());
        second_relating_save.relations_and_graph = relating_save.relations_and_graph.clone();
        let second_character_save = build_character_save(
            character_id,
            2,
            "char-v2",
            vec![build_character_appearance(
                Provider::Mal,
                &address,
                CharacterRole::Main,
            )],
        );

        let delete_input = DeleteAnimeInput {
            anime_id: removed_work_id,
            expected_version: 1,
            merged_into_anime_id: None,
        };
        let (delete_outcome, anime_save_outcome, char_save_outcome) = tokio::join!(
            delete_anime(&pool, &delete_input, None, &TestEventEncoder),
            save_anime(&pool, &second_relating_save, &TestEventEncoder),
            save_character(&pool, &second_character_save, &TestEventEncoder),
        );

        delete_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: delete failed: {error}"));
        if let Err(anime_error) = anime_save_outcome {
            assert!(
                anime_error.is_version_conflict(),
                "attempt {attempt}: unexpected anime save error: {anime_error}"
            );
        }
        if let Err(char_error) = char_save_outcome {
            assert!(
                char_error.is_version_conflict(),
                "attempt {attempt}: unexpected character save error: {char_error}"
            );
        }

        assert_eq!(
            count_anime_pair_edges(&pool, relating_work_id, removed_work_id).await,
            0
        );
        assert_eq!(read_character_edges(&pool, character_id).await, Vec::new());
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn concurrent_delete_anime_on_mutually_related_works_never_deadlocks(pool: PgPool) {
    for iteration in 0..25 {
        let first_work_id = Uuid::now_v7();
        let second_work_id = Uuid::now_v7();
        let first_address = format!("{}", 4100 + iteration * 2);
        let second_address = format!("{}", 4101 + iteration * 2);

        create_anime(
            &pool,
            &[
                NewAnimeInput {
                    anime_id: first_work_id,
                    source_pages: vec![build_page_key(
                        Provider::Mal,
                        EntityType::Anime,
                        &first_address,
                    )],
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: second_work_id,
                    source_pages: vec![build_page_key(
                        Provider::Mal,
                        EntityType::Anime,
                        &second_address,
                    )],
                    partial_source_pages: Vec::new(),
                },
            ],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create mutually related works");

        let mut first_save =
            build_anime_save(first_work_id, 1, &format!("del-a-{iteration}"), Vec::new());
        first_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Sequel,
                Provider::Mal,
                &second_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        let mut second_save =
            build_anime_save(second_work_id, 1, &format!("del-b-{iteration}"), Vec::new());
        second_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Prequel,
                Provider::Mal,
                &first_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        save_anime(&pool, &first_save, &TestEventEncoder)
            .await
            .expect("save first");
        save_anime(&pool, &second_save, &TestEventEncoder)
            .await
            .expect("save second");

        let barrier = Arc::new(Barrier::new(2));
        let first_pool = pool.clone();
        let second_pool = pool.clone();
        let first_barrier = Arc::clone(&barrier);
        let second_barrier = Arc::clone(&barrier);

        let first_task = tokio::spawn(async move {
            first_barrier.wait().await;
            delete_anime(
                &first_pool,
                &DeleteAnimeInput {
                    anime_id: first_work_id,
                    expected_version: 2,
                    merged_into_anime_id: None,
                },
                None,
                &TestEventEncoder,
            )
            .await
        });
        let second_task = tokio::spawn(async move {
            second_barrier.wait().await;
            delete_anime(
                &second_pool,
                &DeleteAnimeInput {
                    anime_id: second_work_id,
                    expected_version: 2,
                    merged_into_anime_id: None,
                },
                None,
                &TestEventEncoder,
            )
            .await
        });

        let (first_outcome, second_outcome) = tokio::join!(first_task, second_task);
        let first_result = first_outcome.expect("join first delete");
        let second_result = second_outcome.expect("join second delete");

        let mut succeeded_count = 0usize;
        for outcome in [first_result, second_result] {
            match outcome {
                Ok(delete_outcome) => {
                    assert!(delete_outcome.has_changed);
                    succeeded_count += 1;
                }
                Err(error) => {
                    assert!(
                        error.is_version_conflict(),
                        "iteration {iteration}: expected version conflict or success, got: {error}"
                    );
                }
            }
        }
        assert!(
            succeeded_count >= 1,
            "iteration {iteration}: at least one delete must succeed"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn concurrent_relink_pages_on_mutually_related_works_never_deadlocks(pool: PgPool) {
    for iteration in 0..25 {
        let first_work_id = Uuid::now_v7();
        let second_work_id = Uuid::now_v7();
        let third_work_id = Uuid::now_v7();
        let fourth_work_id = Uuid::now_v7();
        let first_address = format!("{}", 4300 + iteration * 2);
        let second_address = format!("{}", 4301 + iteration * 2);
        let first_page = build_page_key(Provider::Mal, EntityType::Anime, &first_address);
        let second_page = build_page_key(Provider::Mal, EntityType::Anime, &second_address);

        create_anime(
            &pool,
            &[
                NewAnimeInput {
                    anime_id: first_work_id,
                    source_pages: vec![first_page.clone()],
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: second_work_id,
                    source_pages: vec![second_page.clone()],
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: third_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: fourth_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
            ],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create works");

        let mut first_save =
            build_anime_save(first_work_id, 1, &format!("rel-a-{iteration}"), Vec::new());
        first_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Sequel,
                Provider::Mal,
                &second_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        let mut second_save =
            build_anime_save(second_work_id, 1, &format!("rel-b-{iteration}"), Vec::new());
        second_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Prequel,
                Provider::Mal,
                &first_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        save_anime(&pool, &first_save, &TestEventEncoder)
            .await
            .expect("save first");
        save_anime(&pool, &second_save, &TestEventEncoder)
            .await
            .expect("save second");

        let barrier = Arc::new(Barrier::new(2));
        let first_pool = pool.clone();
        let second_pool = pool.clone();
        let first_barrier = Arc::clone(&barrier);
        let second_barrier = Arc::clone(&barrier);
        let first_page_clone = first_page.clone();
        let second_page_clone = second_page.clone();

        let first_task = tokio::spawn(async move {
            first_barrier.wait().await;
            relink_pages(
                &first_pool,
                &[PageMoveInput {
                    page_key: first_page_clone,
                    from_anime_id: Some(first_work_id),
                    to_anime_id: third_work_id,
                    is_partial_source: false,
                }],
                &[],
                &[],
                None,
                &TestEventEncoder,
            )
            .await
        });
        let second_task = tokio::spawn(async move {
            second_barrier.wait().await;
            relink_pages(
                &second_pool,
                &[PageMoveInput {
                    page_key: second_page_clone,
                    from_anime_id: Some(second_work_id),
                    to_anime_id: fourth_work_id,
                    is_partial_source: false,
                }],
                &[],
                &[],
                None,
                &TestEventEncoder,
            )
            .await
        });

        let (first_outcome, second_outcome) = tokio::join!(first_task, second_task);
        first_outcome
            .expect("join first relink")
            .unwrap_or_else(|error| panic!("iteration {iteration}: first relink failed: {error}"));
        second_outcome
            .expect("join second relink")
            .unwrap_or_else(|error| panic!("iteration {iteration}: second relink failed: {error}"));

        let owners = find_entities_by_pages(&pool, &[first_page, second_page])
            .await
            .expect("verify owners");
        assert_eq!(owners.len(), 2);
        assert!(owners.iter().any(|owner| owner.entity_id == third_work_id));
        assert!(owners.iter().any(|owner| owner.entity_id == fourth_work_id));
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn concurrent_link_anime_source_page_on_mutually_related_works_never_deadlocks(pool: PgPool) {
    for iteration in 0..25 {
        let first_work_id = Uuid::now_v7();
        let second_work_id = Uuid::now_v7();
        let first_address = format!("{}", 4500 + iteration * 2);
        let second_address = format!("{}", 4501 + iteration * 2);
        let first_page = build_page_key(Provider::Mal, EntityType::Anime, &first_address);
        let second_page = build_page_key(Provider::Mal, EntityType::Anime, &second_address);

        create_anime(
            &pool,
            &[
                NewAnimeInput {
                    anime_id: first_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: second_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
            ],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create works");

        let mut first_save =
            build_anime_save(first_work_id, 1, &format!("link-a-{iteration}"), Vec::new());
        first_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Sequel,
                Provider::Mal,
                &second_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        let mut second_save = build_anime_save(
            second_work_id,
            1,
            &format!("link-b-{iteration}"),
            Vec::new(),
        );
        second_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Prequel,
                Provider::Mal,
                &first_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        save_anime(&pool, &first_save, &TestEventEncoder)
            .await
            .expect("save first");
        save_anime(&pool, &second_save, &TestEventEncoder)
            .await
            .expect("save second");

        let barrier = Arc::new(Barrier::new(2));
        let first_pool = pool.clone();
        let second_pool = pool.clone();
        let first_barrier = Arc::clone(&barrier);
        let second_barrier = Arc::clone(&barrier);

        let first_task = tokio::spawn(async move {
            first_barrier.wait().await;
            link_anime_source_page(&first_pool, first_work_id, &first_page, &TestEventEncoder).await
        });
        let second_task = tokio::spawn(async move {
            second_barrier.wait().await;
            link_anime_source_page(
                &second_pool,
                second_work_id,
                &second_page,
                &TestEventEncoder,
            )
            .await
        });

        let (first_outcome, second_outcome) = tokio::join!(first_task, second_task);
        assert_eq!(
            first_outcome
                .expect("join first link")
                .unwrap_or_else(|error| panic!(
                    "iteration {iteration}: first link failed: {error}"
                )),
            1
        );
        assert_eq!(
            second_outcome
                .expect("join second link")
                .unwrap_or_else(|error| panic!(
                    "iteration {iteration}: second link failed: {error}"
                )),
            1
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_anime_soft_deletes_child_episodes_and_allows_survivor_to_reclaim_pages(
    pool: PgPool,
) {
    let removed_work_id = Uuid::now_v7();
    let survivor_work_id = Uuid::now_v7();
    let merged_episode_id = Uuid::now_v7();
    let unmerged_episode_id = Uuid::now_v7();
    let survivor_episode_id = Uuid::now_v7();
    let anime_page = build_page_key(Provider::Mal, EntityType::Anime, "49001");
    let first_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "49001:1");
    let second_episode_page = build_page_key(Provider::Mal, EntityType::Episode, "49001:2");
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: removed_work_id,
                source_pages: vec![anime_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: survivor_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    let save_removed = build_anime_save(
        removed_work_id,
        1,
        "removed-with-episodes",
        vec![
            EpisodeReference {
                episode_id: merged_episode_id,
                episode_number: 1,
                title: "Episode 1".to_owned(),
                page_sources: vec![PageSource {
                    page_key: first_episode_page.clone(),
                    source: Some(
                        Url::parse("https://mal.test/anime/49001/episode/1").expect("valid url"),
                    ),
                    title: None,
                }],
                list_entries: Vec::new(),
            },
            EpisodeReference {
                episode_id: unmerged_episode_id,
                episode_number: 2,
                title: "Episode 2".to_owned(),
                page_sources: vec![PageSource {
                    page_key: second_episode_page.clone(),
                    source: Some(
                        Url::parse("https://mal.test/anime/49001/episode/2").expect("valid url"),
                    ),
                    title: None,
                }],
                list_entries: Vec::new(),
            },
        ],
    );
    save_anime(&pool, &save_removed, &TestEventEncoder)
        .await
        .expect("save removed work");

    save_episode(
        &pool,
        &SaveEpisodeInput {
            episode_id: merged_episode_id,
            expected_version: 1,
            episode_number: 1,
            season_number: Some(1),
            title: "Episode 1 Merged".to_owned(),
            title_japanese: None,
            title_romaji: None,
            aired_at: None,
            duration_seconds: None,
            is_filler: false,
            is_recap: false,
            score: None,
            titles: Vec::new(),
            images: Vec::new(),
            streaming: Vec::new(),
            characters: Vec::new(),
            merged_record_hash: "merged-ep-1".to_owned(),
            merge_version: 1,
            traceparent: None,
            page_sources: Vec::new(),
        },
        &TestEventEncoder,
    )
    .await
    .expect("merge first episode");
    assert!(read_visible_episode(&pool, merged_episode_id).await.is_ok());

    let delete_outcome = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: removed_work_id,
            expected_version: 2,
            merged_into_anime_id: Some(survivor_work_id),
        },
        Some(traceparent),
        &TestEventEncoder,
    )
    .await
    .expect("delete removed work");
    assert_eq!(
        delete_outcome,
        DeleteAnimeOutcome {
            has_changed: true,
            version: 3,
        }
    );

    assert!(
        read_visible_episode(&pool, merged_episode_id)
            .await
            .expect_err("deleted child episode must not be visible")
            .is_not_found()
    );

    let remaining_episode_sources: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM episode_source WHERE episode_id = ANY($1)")
            .bind(vec![merged_episode_id, unmerged_episode_id])
            .fetch_one(&pool)
            .await
            .expect("count remaining episode_source rows");
    assert_eq!(remaining_episode_sources, 0);

    let merged_ep_outbox = read_outbox_entries(&pool, merged_episode_id).await;
    assert!(merged_ep_outbox.contains(&(
        "episode.deleted".to_owned(),
        3,
        Some(traceparent.to_owned()),
    )));
    let unmerged_ep_outbox = read_outbox_entries(&pool, unmerged_episode_id).await;
    assert_eq!(
        unmerged_ep_outbox,
        vec![(
            "episode.deleted".to_owned(),
            2,
            Some(traceparent.to_owned())
        )]
    );

    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: anime_page,
            from_anime_id: None,
            to_anime_id: survivor_work_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("relink anime page to survivor");

    let save_survivor = build_anime_save(
        survivor_work_id,
        2,
        "survivor-reclaiming-episodes",
        vec![EpisodeReference {
            episode_id: survivor_episode_id,
            episode_number: 1,
            title: "Episode 1 Reclaimed".to_owned(),
            page_sources: vec![PageSource {
                page_key: first_episode_page,
                source: Some(
                    Url::parse("https://mal.test/anime/49001/episode/1").expect("valid url"),
                ),
                title: None,
            }],
            list_entries: Vec::new(),
        }],
    );
    let survivor_outcome = save_anime(&pool, &save_survivor, &TestEventEncoder)
        .await
        .expect("survivor work must reclaim freed episode page");
    assert!(survivor_outcome.has_changed);
    assert_eq!(
        survivor_outcome.created_episode_ids,
        vec![survivor_episode_id]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_anime_rechecks_source_pages_under_concurrent_relink(pool: PgPool) {
    for iteration in 0..10 {
        let target_work_id = Uuid::now_v7();
        let relating_work_id = Uuid::now_v7();
        let character_id = insert_unmerged_character(&pool, "Race Character").await;
        let initial_address = format!("{}", 4700 + iteration * 2);
        let added_address = format!("{}", 4701 + iteration * 2);
        let initial_page = build_page_key(Provider::Mal, EntityType::Anime, &initial_address);
        let added_page = build_page_key(Provider::AniList, EntityType::Anime, &added_address);

        create_anime(
            &pool,
            &[
                NewAnimeInput {
                    anime_id: target_work_id,
                    source_pages: vec![initial_page],
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: relating_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
            ],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create works");

        let mut relating_save = build_anime_save(
            relating_work_id,
            1,
            &format!("toctou-rel-{iteration}"),
            Vec::new(),
        );
        relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Sequel,
                Provider::AniList,
                &added_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        save_anime(&pool, &relating_save, &TestEventEncoder)
            .await
            .expect("save relating work");
        save_character(
            &pool,
            &build_character_save(
                character_id,
                1,
                &format!("toctou-char-{iteration}"),
                vec![build_character_appearance(
                    Provider::AniList,
                    &added_address,
                    CharacterRole::Main,
                )],
            ),
            &TestEventEncoder,
        )
        .await
        .expect("save character");

        let barrier = Arc::new(Barrier::new(2));
        let relink_pool = pool.clone();
        let delete_pool = pool.clone();
        let relink_barrier = Arc::clone(&barrier);
        let delete_barrier = Arc::clone(&barrier);
        let added_page_for_relink = added_page.clone();

        let relink_task = tokio::spawn(async move {
            relink_barrier.wait().await;
            relink_pages(
                &relink_pool,
                &[PageMoveInput {
                    page_key: added_page_for_relink,
                    from_anime_id: None,
                    to_anime_id: target_work_id,
                    is_partial_source: false,
                }],
                &[],
                &[],
                None,
                &TestEventEncoder,
            )
            .await
        });
        let delete_task = tokio::spawn(async move {
            delete_barrier.wait().await;
            delete_anime(
                &delete_pool,
                &DeleteAnimeInput {
                    anime_id: target_work_id,
                    expected_version: 2,
                    merged_into_anime_id: None,
                },
                None,
                &TestEventEncoder,
            )
            .await
        });

        let (relink_outcome, delete_outcome) = tokio::join!(relink_task, delete_task);
        relink_outcome
            .expect("join relink")
            .expect("relink linking added page must succeed");
        match delete_outcome.expect("join delete") {
            Ok(outcome) => {
                assert!(outcome.has_changed);
                assert_eq!(outcome.version, 3);
                // When delete ran after relink, both relating work and character must have been
                // notified twice (once on relink gain, once on delete removal) and have zero edges.
                assert_eq!(
                    find_entities_by_pages(&pool, &[added_page])
                        .await
                        .expect("check freed page"),
                    Vec::new()
                );
                assert_eq!(
                    read_anime_version_and_merge_flag(&pool, relating_work_id)
                        .await
                        .0,
                    4
                );
                assert_eq!(read_character_version(&pool, character_id).await, 4);
                assert_eq!(read_character_edges(&pool, character_id).await, Vec::new());
            }
            Err(error) => {
                assert!(
                    error.is_version_conflict(),
                    "iteration {iteration}: expected version conflict when delete ran before relink, got: {error}"
                );
            }
        }
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_enforces_from_ownership_when_from_equals_to_and_rejects_partial_cloning(
    pool: PgPool,
) {
    let work_a = Uuid::now_v7();
    let work_b = Uuid::now_v7();
    let work_c = Uuid::now_v7();
    let page_owned_by_b = build_page_key(Provider::Mal, EntityType::Anime, "48101");
    let page_unowned = build_page_key(Provider::AniList, EntityType::Anime, "48102");
    let partial_page = build_page_key(Provider::AniDb, EntityType::Anime, "48103");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: work_a,
                source_pages: Vec::new(),
                partial_source_pages: vec![partial_page.clone()],
            },
            NewAnimeInput {
                anime_id: work_b,
                source_pages: vec![page_owned_by_b.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: work_c,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    // H1 probe 1: demote with from == to when work_c does not own the page.
    let invalid_demote = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: page_owned_by_b.clone(),
            from_anime_id: Some(work_c),
            to_anime_id: work_c,
            is_partial_source: true,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("from == to demote on unowned page must fail");
    assert!(invalid_demote.is_precondition_failed());

    // H1 probe 2: promote with from == to when work_c has no link to the page.
    let invalid_promote = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: page_unowned.clone(),
            from_anime_id: Some(work_c),
            to_anime_id: work_c,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("from == to promote on unowned page must fail");
    assert!(invalid_promote.is_precondition_failed());

    // Valid in-place promotion (partial -> source) and idempotent retry.
    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: page_unowned.clone(),
            from_anime_id: None,
            to_anime_id: work_c,
            is_partial_source: true,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("link partial to work_c");
    assert_eq!(
        relink_pages(
            &pool,
            &[PageMoveInput {
                page_key: page_unowned.clone(),
                from_anime_id: Some(work_c),
                to_anime_id: work_c,
                is_partial_source: false,
            }],
            &[],
            &[],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("in-place promote"),
        vec![work_c]
    );
    assert_eq!(
        relink_pages(
            &pool,
            &[PageMoveInput {
                page_key: page_unowned.clone(),
                from_anime_id: Some(work_c),
                to_anime_id: work_c,
                is_partial_source: false,
            }],
            &[],
            &[],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("idempotent retry of in-place promote"),
        Vec::<Uuid>::new()
    );

    // Valid in-place demotion (source -> partial) and idempotent retry.
    assert_eq!(
        relink_pages(
            &pool,
            &[PageMoveInput {
                page_key: page_unowned.clone(),
                from_anime_id: Some(work_c),
                to_anime_id: work_c,
                is_partial_source: true,
            }],
            &[],
            &[],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("in-place demote"),
        vec![work_c]
    );
    assert_eq!(
        relink_pages(
            &pool,
            &[PageMoveInput {
                page_key: page_unowned,
                from_anime_id: Some(work_c),
                to_anime_id: work_c,
                is_partial_source: true,
            }],
            &[],
            &[],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("idempotent retry of in-place demote"),
        Vec::<Uuid>::new()
    );

    // H2: moving one partial link to multiple destinations in one batch is rejected.
    let clone_error = relink_pages(
        &pool,
        &[
            PageMoveInput {
                page_key: partial_page.clone(),
                from_anime_id: Some(work_a),
                to_anime_id: work_b,
                is_partial_source: true,
            },
            PageMoveInput {
                page_key: partial_page.clone(),
                from_anime_id: Some(work_a),
                to_anime_id: work_c,
                is_partial_source: true,
            },
        ],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("partial link cloning must be rejected");
    assert!(clone_error.is_invalid_argument());

    let remaining_owners = find_entities_by_pages(&pool, &[partial_page])
        .await
        .expect("check original partial link intact");
    assert_eq!(remaining_owners.len(), 1);
    assert_eq!(remaining_owners[0].entity_id, work_a);
    assert!(remaining_owners[0].is_partial_source);

    // M2: duplicate provider source moves targeting the same work return invalid_argument.
    let dup_provider_error = relink_pages(
        &pool,
        &[
            PageMoveInput {
                page_key: build_page_key(Provider::Mal, EntityType::Anime, "48201"),
                from_anime_id: None,
                to_anime_id: work_a,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: build_page_key(Provider::Mal, EntityType::Anime, "48202"),
                from_anime_id: None,
                to_anime_id: work_a,
                is_partial_source: false,
            },
        ],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("duplicate provider source move rejected up front");
    assert!(dup_provider_error.is_invalid_argument());

    // Ensure work_b still exclusively owns page_owned_by_b.
    let b_owners = find_entities_by_pages(&pool, &[page_owned_by_b])
        .await
        .expect("check page_owned_by_b");
    assert_eq!(b_owners.len(), 1);
    assert_eq!(b_owners[0].entity_id, work_b);
    assert!(!b_owners[0].is_partial_source);
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_anime_handles_i64_max_version_and_inbound_one_way_graph_edges(pool: PgPool) {
    // M1: deleted row at i64::MAX must return version_conflict when called with expected_version = i64::MAX.
    let max_work_id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO anime (id, version, deleted_at, created_at, updated_at)
         VALUES ($1, $2, now(), now(), now())",
    )
    .bind(max_work_id)
    .bind(i64::MAX)
    .execute(&pool)
    .await
    .expect("insert deleted max-version anime");
    let max_retry_error = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: max_work_id,
            expected_version: i64::MAX,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("i64::MAX expected_version must not falsely match i64::MAX stored version");
    assert!(max_retry_error.is_version_conflict());

    // M6: inbound one-way ADAPTATION edge (other -> target, no reverse edge) is cleaned cleanly.
    let target_work_id = Uuid::now_v7();
    let other_work_id = Uuid::now_v7();
    let target_page = build_page_key(Provider::Mal, EntityType::Anime, "48301");
    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: target_work_id,
                source_pages: vec![target_page],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: other_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    let mut other_save = build_anime_save(other_work_id, 1, "one-way-adaptation", Vec::new());
    other_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::Adaptation,
            Provider::Mal,
            "48301",
        )],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &other_save, &TestEventEncoder)
        .await
        .expect("save work with one-way ADAPTATION relation");
    assert_eq!(
        count_anime_pair_edges(&pool, other_work_id, target_work_id).await,
        1
    );

    let outcome = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: target_work_id,
            expected_version: 1,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete target work");
    assert!(outcome.has_changed);
    assert_eq!(
        count_anime_pair_edges(&pool, other_work_id, target_work_id).await,
        0
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, other_work_id)
            .await
            .0,
        3
    );
}

async fn count_rows_naming_anime_page(pool: &PgPool, address: &str) -> [i64; 4] {
    sqlx::query_as(
        "SELECT
             (SELECT count(*) FROM anime_source WHERE provider = 'anime_planet' AND address = $1),
             (SELECT count(*) FROM anime_partial_source WHERE provider = 'anime_planet' AND address = $1),
             (SELECT count(*) FROM anime_related_anime WHERE to_page_provider = 'anime_planet' AND to_page_address = $1),
             (SELECT count(*) FROM character_animeography WHERE anime_page_provider = 'anime_planet' AND anime_page_address = $1)",
    )
    .bind(address)
    .fetch_one(pool)
    .await
    .map(|counts: (i64, i64, i64, i64)| [counts.0, counts.1, counts.2, counts.3])
    .expect("count rows naming page")
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_rename_moves_every_row_to_new_key_and_retry_is_noop(pool: PgPool) {
    let renamed_work_id = Uuid::now_v7();
    let partial_holder_id = Uuid::now_v7();
    let relating_work_id = Uuid::now_v7();
    let doubly_relating_work_id = Uuid::now_v7();
    let old_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "old-slug");
    let new_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "new-slug");

    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: renamed_work_id,
                source_pages: vec![
                    build_page_key(Provider::Mal, EntityType::Anime, "900"),
                    old_page.clone(),
                ],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: partial_holder_id,
                source_pages: Vec::new(),
                partial_source_pages: vec![old_page.clone()],
            },
            NewAnimeInput {
                anime_id: relating_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: doubly_relating_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    let mut relating_save = build_anime_save(relating_work_id, 1, "relating-v1", Vec::new());
    relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_anime_relation(
            AnimeRelationType::Sequel,
            Provider::AnimePlanet,
            "old-slug",
        )],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &relating_save, &TestEventEncoder)
        .await
        .expect("save relating work");
    let mut doubly_relating_save =
        build_anime_save(doubly_relating_work_id, 1, "doubly-v1", Vec::new());
    doubly_relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![
            build_anime_relation(AnimeRelationType::Sequel, Provider::AnimePlanet, "old-slug"),
            build_anime_relation(AnimeRelationType::Sequel, Provider::AnimePlanet, "new-slug"),
            AnimeRelationInput {
                provider: Provider::Kitsu,
                ..build_anime_relation(AnimeRelationType::Sequel, Provider::AnimePlanet, "old-slug")
            },
        ],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &doubly_relating_save, &TestEventEncoder)
        .await
        .expect("save doubly relating work");

    let character_id = insert_unmerged_character(&pool, "Spike").await;
    let doubly_appearing_character_id = insert_unmerged_character(&pool, "Faye").await;
    save_character(
        &pool,
        &build_character_save(
            character_id,
            1,
            "spike-v1",
            vec![build_character_appearance(
                Provider::AnimePlanet,
                "old-slug",
                CharacterRole::Main,
            )],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("save character");
    save_character(
        &pool,
        &build_character_save(
            doubly_appearing_character_id,
            1,
            "faye-v1",
            vec![
                build_character_appearance(Provider::AnimePlanet, "old-slug", CharacterRole::Main),
                build_character_appearance(Provider::AnimePlanet, "new-slug", CharacterRole::Main),
            ],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("save doubly appearing character");

    let relating_edges_before =
        count_anime_pair_edges(&pool, relating_work_id, renamed_work_id).await;
    assert!(relating_edges_before > 0);
    let relating_version_before = read_anime_version_and_merge_flag(&pool, relating_work_id).await;
    let character_version_before = read_character_version(&pool, character_id).await;
    assert_eq!(
        count_rows_naming_anime_page(&pool, "old-slug").await,
        [1, 1, 3, 2]
    );

    let page_rename = PageRenameInput {
        old_page_key: old_page.clone(),
        new_page_key: new_page.clone(),
    };
    let affected = relink_pages(
        &pool,
        &[],
        std::slice::from_ref(&page_rename),
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("rename page");

    let mut expected_affected = vec![renamed_work_id, partial_holder_id];
    expected_affected.sort_unstable();
    assert_eq!(affected, expected_affected);
    assert_eq!(
        count_rows_naming_anime_page(&pool, "old-slug").await,
        [0; 4]
    );
    assert_eq!(
        count_rows_naming_anime_page(&pool, "new-slug").await,
        [1, 1, 3, 2]
    );
    let doubly_relating_providers: Vec<String> = sqlx::query_scalar(
        "SELECT provider FROM anime_related_anime
         WHERE from_anime_id = $1 AND to_page_address = 'new-slug' ORDER BY provider",
    )
    .bind(doubly_relating_work_id)
    .fetch_all(&pool)
    .await
    .expect("read the doubly relating work's relations");
    assert_eq!(
        doubly_relating_providers,
        vec!["anime_planet".to_owned(), "kitsu".to_owned()],
        "Kitsu's statement on the old page moves; Anime-Planet's repeat of its own is kept once"
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, renamed_work_id).await,
        (2, true)
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, partial_holder_id).await,
        (2, true)
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, relating_work_id).await,
        relating_version_before
    );
    assert_eq!(
        read_character_version(&pool, character_id).await,
        character_version_before
    );
    assert_eq!(
        count_anime_pair_edges(&pool, relating_work_id, renamed_work_id).await,
        relating_edges_before
    );
    let old_page_row_count: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM provider_page
         WHERE provider = 'anime_planet' AND entity_type = 'anime' AND address = 'old-slug'",
    )
    .fetch_one(&pool)
    .await
    .expect("count old page rows");
    assert_eq!(old_page_row_count, 1);
    assert_eq!(
        find_entities_by_pages(&pool, std::slice::from_ref(&old_page))
            .await
            .expect("find old page owners"),
        Vec::<PageOwnerRecord>::new()
    );

    let retried_affected = relink_pages(&pool, &[], &[page_rename], &[], None, &TestEventEncoder)
        .await
        .expect("retry rename");
    assert_eq!(retried_affected, Vec::<Uuid>::new());
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, renamed_work_id).await,
        (2, true)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_rename_onto_partial_source_of_same_work_keeps_one_source_link(pool: PgPool) {
    let renamed_work_id = Uuid::now_v7();
    let old_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "old-slug");
    let new_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "new-slug");
    create_anime(
        &pool,
        &[NewAnimeInput {
            anime_id: renamed_work_id,
            source_pages: vec![old_page.clone()],
            partial_source_pages: vec![new_page.clone()],
        }],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create work");

    relink_pages(
        &pool,
        &[],
        &[PageRenameInput {
            old_page_key: old_page,
            new_page_key: new_page.clone(),
        }],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("rename page");

    assert_eq!(
        count_rows_naming_anime_page(&pool, "new-slug").await,
        [1, 0, 0, 0]
    );
    assert_eq!(
        find_entities_by_pages(&pool, &[new_page])
            .await
            .expect("find new page owners"),
        vec![PageOwnerRecord {
            page_key: build_page_key(Provider::AnimePlanet, EntityType::Anime, "new-slug"),
            entity_id: renamed_work_id,
            is_partial_source: false,
            version: 2,
        }]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_rename_refused_requests_return_meaningful_errors(pool: PgPool) {
    let first_work_id = Uuid::now_v7();
    let second_work_id = Uuid::now_v7();
    let first_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "first-slug");
    let second_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "second-slug");
    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: first_work_id,
                source_pages: vec![first_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: second_work_id,
                source_pages: vec![second_page.clone()],
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");
    let rename = |old_page_key: &PageKey, new_page_key: &PageKey| PageRenameInput {
        old_page_key: old_page_key.clone(),
        new_page_key: new_page_key.clone(),
    };
    let third_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "third-slug");

    let both_sources_error = relink_pages(
        &pool,
        &[],
        &[rename(&first_page, &second_page)],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("both pages are sources");
    assert!(both_sources_error.is_precondition_failed());
    assert_eq!(
        both_sources_error.to_string(),
        format!(
            "precondition failed: page anime_planet:anime:first-slug of work {first_work_id} cannot be renamed to \
             anime_planet:anime:second-slug, since anime_planet:anime:second-slug is already \
             the source page of work {second_work_id}; move one of the pages first"
        )
    );

    let provider_change_error = relink_pages(
        &pool,
        &[],
        &[rename(
            &first_page,
            &build_page_key(Provider::Kitsu, EntityType::Anime, "1"),
        )],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("provider change");
    assert!(provider_change_error.is_invalid_argument());
    assert!(
        provider_change_error
            .to_string()
            .contains("changes provider from anime_planet to kitsu")
    );

    let same_page_error = relink_pages(
        &pool,
        &[],
        &[rename(&first_page, &first_page)],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("same page");
    assert!(same_page_error.is_invalid_argument());
    assert!(
        same_page_error
            .to_string()
            .contains("names the same page twice")
    );

    let character_page_error = relink_pages(
        &pool,
        &[],
        &[rename(
            &build_page_key(Provider::AnimePlanet, EntityType::Character, "spike"),
            &build_page_key(
                Provider::AnimePlanet,
                EntityType::Character,
                "spike-spiegel",
            ),
        )],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("character page");
    assert!(character_page_error.is_invalid_argument());
    assert!(
        character_page_error
            .to_string()
            .contains("renames take only work pages")
    );

    let chained_error = relink_pages(
        &pool,
        &[],
        &[
            rename(&first_page, &third_page),
            rename(&third_page, &second_page),
        ],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("chained renames");
    assert!(chained_error.is_invalid_argument());
    assert!(
        chained_error
            .to_string()
            .contains("page anime_planet:anime:third-slug is named by page rename")
    );

    let moved_and_renamed_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: first_page.clone(),
            from_anime_id: Some(first_work_id),
            to_anime_id: second_work_id,
            is_partial_source: true,
        }],
        &[rename(&first_page, &third_page)],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("moved and renamed page");
    assert!(moved_and_renamed_error.is_invalid_argument());

    let unowned_rename_error = relink_pages(
        &pool,
        &[],
        &[rename(
            &build_page_key(Provider::AnimePlanet, EntityType::Anime, "unowned-old"),
            &build_page_key(Provider::AnimePlanet, EntityType::Anime, "unowned-new"),
        )],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("unowned rename refused");
    assert!(unowned_rename_error.is_precondition_failed());
    assert!(
        unowned_rename_error
            .to_string()
            .contains("since neither page belongs to any work")
    );

    assert_eq!(
        read_anime_version_and_merge_flag(&pool, first_work_id).await,
        (1, false)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_rename_of_partial_only_page_renames_holders_and_runs_with_moves(
    pool: PgPool,
) {
    let first_holder_id = Uuid::now_v7();
    let second_holder_id = Uuid::now_v7();
    let moving_work_id = Uuid::now_v7();
    let old_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "partial-old");
    let new_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, "partial-new");
    let moved_page = build_page_key(Provider::Mal, EntityType::Anime, "4501");
    create_anime(
        &pool,
        &[
            NewAnimeInput {
                anime_id: first_holder_id,
                source_pages: vec![moved_page.clone()],
                partial_source_pages: vec![old_page.clone()],
            },
            NewAnimeInput {
                anime_id: second_holder_id,
                source_pages: Vec::new(),
                partial_source_pages: vec![old_page.clone()],
            },
            NewAnimeInput {
                anime_id: moving_work_id,
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            },
        ],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create works");

    let affected = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: moved_page,
            from_anime_id: Some(first_holder_id),
            to_anime_id: moving_work_id,
            is_partial_source: false,
        }],
        &[PageRenameInput {
            old_page_key: old_page,
            new_page_key: new_page.clone(),
        }],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("rename partial page and move a source page");

    let mut expected_affected = vec![first_holder_id, second_holder_id, moving_work_id];
    expected_affected.sort_unstable();
    assert_eq!(affected, expected_affected);
    assert_eq!(
        count_rows_naming_anime_page(&pool, "partial-new").await,
        [0, 2, 0, 0]
    );
    assert_eq!(
        count_rows_naming_anime_page(&pool, "partial-old").await,
        [0; 4]
    );
    let new_page_owners = find_entities_by_pages(&pool, &[new_page])
        .await
        .expect("find new page owners");
    assert!(
        new_page_owners
            .iter()
            .all(|page_owner| page_owner.is_partial_source)
    );

    // Retrying a partial-only rename after it was already applied is an idempotent no-op.
    let retry_partial_rename = relink_pages(
        &pool,
        &[],
        &[PageRenameInput {
            old_page_key: build_page_key(Provider::AnimePlanet, EntityType::Anime, "partial-old"),
            new_page_key: build_page_key(Provider::AnimePlanet, EntityType::Anime, "partial-new"),
        }],
        &[],
        None,
        &UncalledEventEncoder,
    )
    .await
    .expect("retry partial-only rename");
    assert_eq!(retry_partial_rename, Vec::<Uuid>::new());
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_create_anime_ids_creates_split_work_atomically_and_rolls_back_on_conflict(
    pool: PgPool,
) {
    let original_work_id = Uuid::now_v7();
    let split_work_id = Uuid::now_v7();
    let kept_page = build_page_key(Provider::Mal, EntityType::Anime, "7001");
    let moved_page = build_page_key(Provider::Kitsu, EntityType::Anime, "7001");
    let partial_page = build_page_key(Provider::AniList, EntityType::Anime, "7001");
    create_anime(
        &pool,
        &[NewAnimeInput {
            anime_id: original_work_id,
            source_pages: vec![kept_page, moved_page.clone()],
            partial_source_pages: Vec::new(),
        }],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("create original work");

    let moves = [
        PageMoveInput {
            page_key: moved_page.clone(),
            from_anime_id: Some(original_work_id),
            to_anime_id: split_work_id,
            is_partial_source: false,
        },
        PageMoveInput {
            page_key: partial_page.clone(),
            from_anime_id: None,
            to_anime_id: split_work_id,
            is_partial_source: true,
        },
    ];
    let affected = relink_pages(
        &pool,
        &moves,
        &[],
        &[split_work_id],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("atomic split relink succeeds");
    let mut expected_affected = vec![original_work_id, split_work_id];
    expected_affected.sort_unstable();
    assert_eq!(affected, expected_affected);
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, split_work_id).await,
        (1, false)
    );
    assert_eq!(
        read_anime_version_and_merge_flag(&pool, original_work_id).await,
        (2, true)
    );

    let retried = relink_pages(
        &pool,
        &moves,
        &[],
        &[split_work_id],
        None,
        &UncalledEventEncoder,
    )
    .await
    .expect("retrying atomic split relink is a no-op");
    assert_eq!(retried, Vec::<Uuid>::new());
    let requested_merges = list_requested_merges(&pool, EntityType::Anime, 10)
        .await
        .expect("list requested merges after split");
    assert!(!requested_merges.contains(&split_work_id));
    assert!(requested_merges.contains(&original_work_id));

    // A conflicting move rolls back creation so no empty work is left behind.
    let failed_split_id = Uuid::now_v7();
    let conflict_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: moved_page.clone(),
            from_anime_id: Some(original_work_id),
            to_anime_id: failed_split_id,
            is_partial_source: false,
        }],
        &[],
        &[failed_split_id],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("wrong owner rolls back split creation");
    assert!(conflict_error.is_precondition_failed());
    assert!(
        load_anime(&pool, failed_split_id)
            .await
            .expect_err("rolled-back split work does not exist")
            .is_not_found()
    );

    // Invalid create_anime_ids entries are rejected with INVALID_ARGUMENT.
    let no_source_move_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: partial_page,
            from_anime_id: None,
            to_anime_id: failed_split_id,
            is_partial_source: true,
        }],
        &[],
        &[failed_split_id],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("split work without a source move rejected");
    assert!(no_source_move_error.is_invalid_argument());

    let duplicate_create_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: moved_page.clone(),
            from_anime_id: Some(split_work_id),
            to_anime_id: failed_split_id,
            is_partial_source: false,
        }],
        &[],
        &[failed_split_id, failed_split_id],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("duplicate create_anime_ids rejected");
    assert!(duplicate_create_error.is_invalid_argument());

    let non_v7_id = Uuid::nil();
    let non_v7_error = relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: moved_page.clone(),
            from_anime_id: Some(split_work_id),
            to_anime_id: non_v7_id,
            is_partial_source: false,
        }],
        &[],
        &[non_v7_id],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("non-UUIDv7 create_anime_ids rejected");
    assert!(non_v7_error.is_invalid_argument());

    let from_created_error = relink_pages(
        &pool,
        &[
            PageMoveInput {
                page_key: moved_page,
                from_anime_id: Some(split_work_id),
                to_anime_id: failed_split_id,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: build_page_key(Provider::Kitsu, EntityType::Anime, "7002"),
                from_anime_id: Some(failed_split_id),
                to_anime_id: original_work_id,
                is_partial_source: false,
            },
        ],
        &[],
        &[failed_split_id],
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("create_anime_ids used as from_anime_id rejected");
    assert!(from_created_error.is_invalid_argument());
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_rename_concurrent_with_saves_naming_old_page_never_deadlocks(pool: PgPool) {
    for attempt in 0..10 {
        let old_address = format!("concurrent-old-{attempt}");
        let new_address = format!("concurrent-new-{attempt}");
        let renamed_work_id = Uuid::now_v7();
        let relating_work_id = Uuid::now_v7();
        let character_id = insert_unmerged_character(&pool, "Concurrent Rename").await;
        let old_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, &old_address);
        let new_page = build_page_key(Provider::AnimePlanet, EntityType::Anime, &new_address);
        create_anime(
            &pool,
            &[
                NewAnimeInput {
                    anime_id: renamed_work_id,
                    source_pages: vec![old_page.clone()],
                    partial_source_pages: Vec::new(),
                },
                NewAnimeInput {
                    anime_id: relating_work_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                },
            ],
            None,
            &TestEventEncoder,
        )
        .await
        .expect("create works");
        let mut relating_save = build_anime_save(relating_work_id, 1, "rel-v1", Vec::new());
        relating_save.relations_and_graph = AnimeRelationsAndGraphInput {
            relations: vec![build_anime_relation(
                AnimeRelationType::Sequel,
                Provider::AnimePlanet,
                &old_address,
            )],
            ..AnimeRelationsAndGraphInput::default()
        };
        save_anime(&pool, &relating_save, &TestEventEncoder)
            .await
            .expect("initial relating save");
        let mut second_relating_save = build_anime_save(relating_work_id, 2, "rel-v2", Vec::new());
        second_relating_save.relations_and_graph = relating_save.relations_and_graph.clone();
        let character_save = build_character_save(
            character_id,
            1,
            "char-v1",
            vec![build_character_appearance(
                Provider::AnimePlanet,
                &old_address,
                CharacterRole::Main,
            )],
        );

        let page_renames = [PageRenameInput {
            old_page_key: old_page,
            new_page_key: new_page.clone(),
        }];
        let (rename_outcome, anime_save_outcome, char_save_outcome) = tokio::join!(
            relink_pages(&pool, &[], &page_renames, &[], None, &TestEventEncoder),
            save_anime(&pool, &second_relating_save, &TestEventEncoder),
            save_character(&pool, &character_save, &TestEventEncoder),
        );

        rename_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: rename failed: {error}"));
        if let Err(anime_error) = anime_save_outcome {
            assert!(
                anime_error.is_version_conflict(),
                "attempt {attempt}: unexpected anime save error: {anime_error}"
            );
        }
        if let Err(char_error) = char_save_outcome {
            assert!(
                char_error.is_version_conflict(),
                "attempt {attempt}: unexpected character save error: {char_error}"
            );
        }
        assert_eq!(
            find_entities_by_pages(&pool, &[new_page])
                .await
                .expect("find renamed page owner")
                .first()
                .map(|page_owner| page_owner.entity_id),
            Some(renamed_work_id),
            "attempt {attempt}: the work holds the new page"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn delete_anime_several_dependents_of_each_kind_writes_events_in_id_order(pool: PgPool) {
    let removed_work_id = insert_unmerged_anime(&pool).await;
    let removed_page = build_page_key(Provider::Mal, EntityType::Anime, "1201");
    link_anime_source_page(&pool, removed_work_id, &removed_page, &TestEventEncoder)
        .await
        .expect("link the removed work's page");

    // An UPDATE returns rows in stored order, which inserts and saves both set, so every
    // dependent is inserted and saved last ID first.
    let episodes: Vec<EpisodeReference> = (1..=3)
        .rev()
        .map(|episode_number| build_listed_episode(episode_number, &[]))
        .collect();
    save_work_episodes(&pool, removed_work_id, "removed-v1", episodes.clone()).await;

    let relating_work_ids: Vec<Uuid> = (0..3).map(|_| Uuid::now_v7()).collect();
    let character_ids: Vec<Uuid> = (0..3).map(|_| Uuid::now_v7()).collect();
    for relating_work_id in relating_work_ids.iter().rev() {
        sqlx::query("INSERT INTO anime (id) VALUES ($1)")
            .bind(relating_work_id)
            .execute(&pool)
            .await
            .expect("insert relating work");
    }
    for character_id in character_ids.iter().rev() {
        sqlx::query("INSERT INTO character (id, name) VALUES ($1, 'Sanji')")
            .bind(character_id)
            .execute(&pool)
            .await
            .expect("insert character");
    }

    for episode in episodes.iter().rev() {
        save_episode(
            &pool,
            &build_episode_save(episode.episode_id, episode.episode_number, &episode.title),
            &TestEventEncoder,
        )
        .await
        .expect("save episode");
    }
    for relating_work_id in relating_work_ids.iter().rev() {
        let mut relating_save = build_anime_save(*relating_work_id, 1, "relating-v1", Vec::new());
        relating_save.relations_and_graph.relations = vec![build_anime_relation(
            AnimeRelationType::Prequel,
            Provider::Mal,
            "1201",
        )];
        save_anime(&pool, &relating_save, &TestEventEncoder)
            .await
            .expect("save relating work");
    }
    for character_id in character_ids.iter().rev() {
        save_character(
            &pool,
            &build_character_save(
                *character_id,
                1,
                "sanji-v1",
                vec![build_character_appearance(
                    Provider::Mal,
                    "1201",
                    CharacterRole::Main,
                )],
            ),
            &TestEventEncoder,
        )
        .await
        .expect("save character");
    }

    // Without statistics PostgreSQL reads these small tables through an index, in ID order.
    sqlx::query("ANALYZE anime, episode, character")
        .execute(&pool)
        .await
        .expect("gather table statistics");

    let (removed_work_version, _) = read_anime_version_and_merge_flag(&pool, removed_work_id).await;
    let traceparent = "00-cccccccccccccccccccccccccccccccc-dddddddddddddddd-01";
    delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: removed_work_id,
            expected_version: removed_work_version,
            merged_into_anime_id: None,
        },
        Some(traceparent),
        &TestEventEncoder,
    )
    .await
    .expect("delete the work");

    let episode_ids = episodes
        .iter()
        .map(|episode| episode.episode_id)
        .collect::<Vec<Uuid>>();
    for (subject, expected_ids) in [
        ("episode.deleted", episode_ids),
        ("anime.updated", relating_work_ids),
        ("character.updated", character_ids),
    ] {
        let notified_ids: Vec<Uuid> = sqlx::query_scalar(
            "SELECT entity_id FROM outbox WHERE subject = $1 AND traceparent = $2 ORDER BY id",
        )
        .bind(subject)
        .bind(traceparent)
        .fetch_all(&pool)
        .await
        .expect("read notified entities");
        assert_eq!(notified_ids, expected_ids, "{subject}");

        // Rows written by one statement of a transaction share its command ID, `cmin`.
        let statement_count: i64 = sqlx::query_scalar(
            "SELECT COUNT(DISTINCT cmin::text) FROM outbox
             WHERE subject = $1 AND traceparent = $2",
        )
        .bind(subject)
        .bind(traceparent)
        .fetch_one(&pool)
        .await
        .expect("count insert statements");
        assert_eq!(statement_count, 1, "{subject}");
    }

    let total_statement_count: i64 =
        sqlx::query_scalar("SELECT COUNT(DISTINCT cmin::text) FROM outbox WHERE traceparent = $1")
            .bind(traceparent)
            .fetch_one(&pool)
            .await
            .expect("count all insert statements");
    assert_eq!(
        total_statement_count, 4,
        "one insert each for episodes, related works, characters and the deleted work"
    );
}

#[traced_test]
#[sqlx::test(migrations = "./migrations")]
async fn source_page_change_naming_character_reads_transaction_time_once(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Sanji").await;
    save_character(
        &pool,
        &build_character_save(
            character_id,
            1,
            "sanji-v1",
            vec![build_character_appearance(
                Provider::Mal,
                "1301",
                CharacterRole::Main,
            )],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("save character");
    let work_id = insert_unmerged_anime(&pool).await;
    let assert_time_reads = |change: &str, expected_reads: usize| {
        logs_assert(|log_lines: &[&str]| {
            let time_reads = log_lines
                .iter()
                .filter(|log_line| {
                    log_line.contains("sqlx::query:")
                        && log_line.contains("summary=\"SELECT now() AS")
                })
                .count();
            if time_reads == expected_reads {
                Ok(())
            } else {
                Err(format!(
                    "{change}: expected {expected_reads} time reads so far, found {time_reads}"
                ))
            }
        });
    };
    assert_time_reads("save", 1);

    link_anime_source_page(
        &pool,
        work_id,
        &build_page_key(Provider::Mal, EntityType::Anime, "1301"),
        &TestEventEncoder,
    )
    .await
    .expect("link the page the character names");
    assert_time_reads("link", 2);

    let (work_version, _) = read_anime_version_and_merge_flag(&pool, work_id).await;
    delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id: work_id,
            expected_version: work_version,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete the work");
    assert_time_reads("delete", 3);

    let character_events: Vec<(Vec<u8>, DateTime<Utc>)> = sqlx::query_as(
        "SELECT payload, created_at FROM outbox
         WHERE entity_id = $1 AND subject = 'character.updated'
         ORDER BY id",
    )
    .bind(character_id)
    .fetch_all(&pool)
    .await
    .expect("read character events");
    assert_eq!(character_events.len(), 2, "one event per change");
    for (payload, transaction_time) in character_events {
        let catalogue_event =
            CatalogueEvent::decode(payload.as_slice()).expect("decode the character event");
        assert_eq!(
            catalogue_event.saved_at,
            Some(build_proto_timestamp(transaction_time))
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_rename_moves_statistics_history_and_keeps_new_page_rows(pool: PgPool) {
    let first_work_id = insert_unmerged_anime(&pool).await;
    let second_work_id = insert_unmerged_anime(&pool).await;
    for statement in [
        "INSERT INTO provider_page (provider, entity_type, address) VALUES
             ('anime_planet', 'anime', 'old-slug'), ('anime_planet', 'anime', 'other-old')",
        "INSERT INTO provider_page_statistics_history
             (provider, entity_type, address, fetched_at, score, scored_by, members, favorites,
              rank, popularity)
         VALUES
             ('anime_planet', 'anime', 'old-slug', '2026-01-01', 8.11, 1, 2, 3, 4, 5),
             ('anime_planet', 'anime', 'old-slug', '2026-01-02', 8.12, 1, 2, 3, 4, 5),
             ('anime_planet', 'anime', 'new-slug', '2026-01-02', 8.99, 9, 9, 9, 9, 9),
             ('anime_planet', 'anime', 'other-old', '2026-01-03', NULL, NULL, 7, NULL, NULL, NULL),
             ('anime_planet', 'character', 'old-slug', '2026-01-04', 1, 1, 1, 1, 1, 1),
             ('kitsu', 'anime', 'old-slug', '2026-01-05', 2, 2, 2, 2, 2, 2)",
    ] {
        sqlx::raw_sql(statement)
            .execute(&pool)
            .await
            .expect("store the pages and their history");
    }
    for (anime_id, address) in [(first_work_id, "old-slug"), (second_work_id, "other-old")] {
        sqlx::query(
            "INSERT INTO anime_source (anime_id, provider, address)
             VALUES ($1, 'anime_planet', $2)",
        )
        .bind(anime_id)
        .bind(address)
        .execute(&pool)
        .await
        .expect("link the page");
    }
    let page_renames =
        [("old-slug", "new-slug"), ("other-old", "other-new")].map(|(old_address, new_address)| {
            PageRenameInput {
                old_page_key: build_page_key(Provider::AnimePlanet, EntityType::Anime, old_address),
                new_page_key: build_page_key(Provider::AnimePlanet, EntityType::Anime, new_address),
            }
        });

    for attempt in ["rename", "retry"] {
        relink_pages(&pool, &[], &page_renames, &[], None, &TestEventEncoder)
            .await
            .expect(attempt);
        let stored_history: Vec<String> = sqlx::query_scalar(
            "SELECT concat_ws(' ', provider, entity_type, address, to_char(fetched_at, 'DD'),
                              score, scored_by, members, favorites, rank, popularity)
             FROM provider_page_statistics_history
             ORDER BY fetched_at",
        )
        .fetch_all(&pool)
        .await
        .expect("read the history");
        assert_eq!(
            stored_history,
            [
                "anime_planet anime new-slug 01 8.11 1 2 3 4 5",
                "anime_planet anime new-slug 02 8.99 9 9 9 9 9",
                "anime_planet anime other-new 03 7",
                "anime_planet character old-slug 04 1.00 1 1 1 1 1",
                "kitsu anime old-slug 05 2.00 2 2 2 2 2",
            ],
            "{attempt}"
        );
    }
}
