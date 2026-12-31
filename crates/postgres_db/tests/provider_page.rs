//! Integration tests for provider page observations against PostgreSQL.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use std::sync::Arc;

use chrono::{Duration, Utc};
use echora_domain::{
    AnimeRelationType, CharacterRole, EntityType, PageKey, Provider, SourceMaterialRelationType,
    SourceMaterialType,
};
use postgres_db::{
    AnimeSourceMaterial, CharacterAppearanceInput, CharacterMangaographyInput,
    EpisodeCharacterInput, EpisodeReference, FetchOutcome, LoadedSourcePage, MAX_PAGE_BODY_BYTES,
    MangaographyPage, PageObservation, PageResponse, PageSource, SaveAnimeInput,
    SourceMaterialXref, load_anime, load_character, load_episode, record_page_observation,
    save_anime, save_character, save_episode,
};
use sqlx::{PgPool, Postgres, Transaction};
use tokio::sync::Barrier;
use tokio::task::JoinSet;
use tracing_test::traced_test;
use url::Url;
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, build_character_save, build_episode_save,
    build_mal_page_key, build_mal_page_source, build_mal_relation, build_relations,
    insert_entities_with_mal_pages, insert_episode_with_mal_page, insert_unmerged_anime,
    insert_unmerged_character, link_character_page, link_mal_anime_pages, store_page_body,
    wait_until_save_awaits_page_lock,
};

fn build_success(body: &[u8]) -> FetchOutcome {
    FetchOutcome::Success {
        responses: vec![PageResponse {
            request_name: "main".to_owned(),
            content_type: "application/json".to_owned(),
            body: body.to_vec(),
        }],
    }
}

async fn read_page_state(pool: &PgPool, page_key: &PageKey) -> (bool, i64) {
    let is_dead: bool = sqlx::query_scalar(
        "SELECT is_dead FROM provider_page WHERE provider = $1 AND entity_type = $2 AND address = $3",
    )
    .bind(page_key.provider().as_str())
    .bind(page_key.entity_type().as_str())
    .bind(page_key.address().as_str())
    .fetch_one(pool)
    .await
    .unwrap_or(false);
    let response_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM provider_page_response
         WHERE provider = $1 AND entity_type = $2 AND address = $3",
    )
    .bind(page_key.provider().as_str())
    .bind(page_key.entity_type().as_str())
    .bind(page_key.address().as_str())
    .fetch_one(pool)
    .await
    .unwrap_or(-1);
    (is_dead, response_count)
}

#[sqlx::test(migrations = "./migrations")]
async fn record_page_observation_not_found_keeps_responses_and_page_alive(pool: PgPool) {
    let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "21").expect("valid page key");
    let first_fetch_at = Utc::now() - Duration::days(7);
    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: first_fetch_at,
            outcome: build_success(br#"{"id":21}"#),
        },
    )
    .await
    .expect("store the live page");

    for answer_offset in [Duration::minutes(5), Duration::days(2)] {
        record_page_observation(
            &pool,
            PageObservation {
                page_key: page_key.clone(),
                observed_at: first_fetch_at + answer_offset,
                outcome: FetchOutcome::NotFound {
                    require_review: true,
                },
            },
        )
        .await
        .expect("record the not-found answer");
    }

    assert_eq!(read_page_state(&pool, &page_key).await, (false, 1));
}

#[sqlx::test(migrations = "./migrations")]
async fn record_page_observation_changed_episode_page_queues_episode_merge(pool: PgPool) {
    let page_key =
        PageKey::new(Provider::Mal, EntityType::Episode, "21:7").expect("valid page key");
    let (anime_id, episode_id) = insert_episode_with_mal_page(&pool, 7, "21:7").await;

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now(),
            outcome: build_success(br#"{"episode":7}"#),
        },
    )
    .await
    .expect("store the episode page");

    let (episode_version, is_merge_requested): (i64, bool) =
        sqlx::query_as("SELECT version, merge_requested_at IS NOT NULL FROM episode WHERE id = $1")
            .bind(episode_id)
            .fetch_one(&pool)
            .await
            .expect("read the episode");
    assert_eq!((episode_version, is_merge_requested), (2, true));
    let anime_version: i64 = sqlx::query_scalar("SELECT version FROM anime WHERE id = $1")
        .bind(anime_id)
        .fetch_one(&pool)
        .await
        .expect("read the work");
    assert_eq!(anime_version, 1);
}

#[sqlx::test(migrations = "./migrations")]
#[traced_test]
async fn record_page_observation_logs_recorded_event_with_page_key(pool: PgPool) {
    let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "23").expect("valid page key");

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now(),
            outcome: build_success(br#"{"id":23}"#),
        },
    )
    .await
    .expect("record the page");

    logs_assert(|log_lines: &[&str]| {
        log_lines
            .iter()
            .find(|log_line| {
                log_line.contains("recorded provider page")
                    && log_line.contains("page.has_changed=true")
                    && log_line.contains("page.provider=mal")
                    && log_line.contains("page.address=23")
            })
            .map(|_| ())
            .ok_or_else(|| "no recorded-page line for mal page 23".to_owned())
    });
}

#[sqlx::test(migrations = "./migrations")]
async fn record_page_observation_fetch_time_ahead_of_database_clock_returns_invalid_argument(
    pool: PgPool,
) {
    let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "24").expect("valid page key");

    let future_error = record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now() + Duration::minutes(30),
            outcome: build_success(br#"{"id":24}"#),
        },
    )
    .await
    .expect_err("a fetch time half an hour ahead must be refused");
    assert!(future_error.is_invalid_argument());
    let stored_pages: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM provider_page WHERE address = '24'")
            .fetch_one(&pool)
            .await
            .expect("count the stored pages");
    assert_eq!(stored_pages, 0);

    let slightly_ahead = record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now() + Duration::minutes(1),
            outcome: build_success(br#"{"id":24}"#),
        },
    )
    .await
    .expect("a fetch time within the clock allowance is stored");
    assert!(slightly_ahead.has_changed);
}

#[sqlx::test(migrations = "./migrations")]
async fn record_page_observation_changed_page_requests_merge_of_source_anime_only(pool: PgPool) {
    let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "25").expect("valid page key");
    let source_anime_id = insert_unmerged_anime(&pool).await;
    let partial_anime_id = insert_unmerged_anime(&pool).await;
    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now() - Duration::days(1),
            outcome: build_success(br#"{"id":25}"#),
        },
    )
    .await
    .expect("store the first fetch");
    for (anime_id, link_table) in [
        (source_anime_id, "anime_source"),
        (partial_anime_id, "anime_partial_source"),
    ] {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {link_table} (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', '25')"
        )))
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("link the page");
    }

    let changed_page = record_page_observation(
        &pool,
        PageObservation {
            page_key,
            observed_at: Utc::now(),
            outcome: build_success(br#"{"id":25,"title":"changed"}"#),
        },
    )
    .await
    .expect("store the changed fetch");

    assert!(changed_page.has_changed);
    let anime_states: Vec<(i64, bool)> = sqlx::query_as(
        "SELECT version, merge_requested_at IS NOT NULL FROM anime WHERE id = ANY($1)
         ORDER BY array_position($1, id)",
    )
    .bind(vec![source_anime_id, partial_anime_id])
    .fetch_all(&pool)
    .await
    .expect("read the works");
    assert_eq!(anime_states, vec![(2, true), (1, false)]);
}

#[sqlx::test(migrations = "./migrations")]
async fn record_page_observation_changed_or_first_fetched_character_page_requests_merge_of_owning_character(
    pool: PgPool,
) {
    let page_key =
        PageKey::new(Provider::Mal, EntityType::Character, "40").expect("valid page key");
    let owning_character_id = insert_unmerged_character(&pool, "Monkey D. Luffy").await;
    let other_character_id = insert_unmerged_character(&pool, "Roronoa Zoro").await;
    let unfetched_page_owner_id = insert_unmerged_character(&pool, "Nami").await;
    link_character_page(&pool, unfetched_page_owner_id, "mal", "723").await;
    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now() - Duration::days(1),
            outcome: build_success(br#"{"id":40}"#),
        },
    )
    .await
    .expect("store the first fetch");
    link_character_page(&pool, owning_character_id, "mal", "40").await;
    link_character_page(&pool, other_character_id, "mal", "62").await;

    let unchanged_page = record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now() - Duration::hours(1),
            outcome: build_success(br#"{"id":40}"#),
        },
    )
    .await
    .expect("store the same fetch again");
    let changed_page = record_page_observation(
        &pool,
        PageObservation {
            page_key,
            observed_at: Utc::now(),
            outcome: build_success(br#"{"id":40,"name":"changed"}"#),
        },
    )
    .await
    .expect("store the changed fetch");

    let first_fetched_page = record_page_observation(
        &pool,
        PageObservation {
            page_key: PageKey::new(Provider::Mal, EntityType::Character, "723")
                .expect("valid page key"),
            observed_at: Utc::now(),
            outcome: build_success(br#"{"id":723}"#),
        },
    )
    .await
    .expect("store the first fetch of the linked page");

    assert!(!unchanged_page.has_changed);
    assert!(changed_page.has_changed);
    assert!(first_fetched_page.has_changed);
    let character_states: Vec<(i64, bool)> = sqlx::query_as(
        "SELECT version, merge_requested_at IS NOT NULL FROM character WHERE id = ANY($1)
         ORDER BY array_position($1, id)",
    )
    .bind(vec![
        owning_character_id,
        other_character_id,
        unfetched_page_owner_id,
    ])
    .fetch_all(&pool)
    .await
    .expect("read the characters");
    assert_eq!(character_states, vec![(2, true), (1, false), (2, true)]);
}

async fn read_page_source(pool: &PgPool, address: &str) -> Option<String> {
    sqlx::query_scalar(
        "SELECT source FROM provider_page
         WHERE provider = 'mal' AND entity_type = 'anime' AND address = $1",
    )
    .bind(address)
    .fetch_one(pool)
    .await
    .expect("read page source")
}

async fn read_page_title(pool: &PgPool, address: &str) -> Option<String> {
    sqlx::query_scalar(
        "SELECT title FROM provider_page
         WHERE provider = 'mal' AND entity_type = 'anime' AND address = $1",
    )
    .bind(address)
    .fetch_one(pool)
    .await
    .expect("read page title")
}

async fn has_page_row(pool: &PgPool, address: &str) -> bool {
    sqlx::query_scalar(
        "SELECT EXISTS (
             SELECT 1 FROM provider_page
             WHERE provider = 'mal' AND entity_type = 'anime' AND address = $1
         )",
    )
    .bind(address)
    .fetch_one(pool)
    .await
    .expect("check page row")
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_page_sources_refuse_duplicate_and_other_entity_pages(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;
    let refused_page_sources = [
        vec![
            build_mal_page_source(EntityType::Anime, "1", "https://myanimelist.net/anime/1"),
            build_mal_page_source(
                EntityType::Anime,
                "1",
                "https://myanimelist.net/anime/1/Slug",
            ),
        ],
        vec![build_mal_page_source(
            EntityType::Episode,
            "1:1",
            "https://myanimelist.net/anime/1/episode/1",
        )],
    ];
    for page_sources in refused_page_sources {
        let mut save_input = build_anime_save(anime_id, 1, "v1", Vec::new());
        save_input.page_sources = page_sources;
        let error = save_anime(&pool, &save_input, &TestEventEncoder)
            .await
            .expect_err("invalid page sources must be refused");
        assert!(error.is_invalid_argument(), "{error}");
    }
    assert_eq!(read_page_source(&pool, "1").await, None);
    let anime_version: i64 = sqlx::query_scalar("SELECT version FROM anime WHERE id = $1")
        .bind(anime_id)
        .fetch_one(&pool)
        .await
        .expect("read version");
    assert_eq!(anime_version, 1);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_page_sources_write_owned_pages_on_unchanged_hash(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let other_anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;
    link_mal_anime_pages(&pool, other_anime_id, &["2"]).await;

    let first_save = build_anime_save(anime_id, 1, "same-hash", Vec::new());
    let first_outcome = save_anime(&pool, &first_save, &TestEventEncoder)
        .await
        .expect("first save");
    assert_eq!(read_page_source(&pool, "1").await, None);

    let mut repeated_save =
        build_anime_save(anime_id, first_outcome.version, "same-hash", Vec::new());
    repeated_save.page_sources = vec![
        build_mal_page_source(
            EntityType::Anime,
            "1",
            "https://myanimelist.net/anime/1/Slug",
        ),
        build_mal_page_source(EntityType::Anime, "2", "https://example.org/not-owned"),
        build_mal_page_source(EntityType::Anime, "3", "https://example.org/no-page"),
    ];
    let repeated_outcome = save_anime(&pool, &repeated_save, &TestEventEncoder)
        .await
        .expect("repeated save");
    assert!(!repeated_outcome.has_changed);
    assert_eq!(repeated_outcome.version, first_outcome.version);
    assert_eq!(
        read_page_source(&pool, "1").await.as_deref(),
        Some("https://myanimelist.net/anime/1/Slug")
    );
    assert_eq!(read_page_source(&pool, "2").await, None);

    let mut renamed_save =
        build_anime_save(anime_id, repeated_outcome.version, "same-hash", Vec::new());
    renamed_save.page_sources = vec![build_mal_page_source(
        EntityType::Anime,
        "1",
        "https://myanimelist.net/anime/1/New_Slug",
    )];
    save_anime(&pool, &renamed_save, &TestEventEncoder)
        .await
        .expect("renamed save");
    assert_eq!(
        read_page_source(&pool, "1").await.as_deref(),
        Some("https://myanimelist.net/anime/1/New_Slug")
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn provider_and_entity_type_decode_from_text_and_refuse_unknown_values(pool: PgPool) {
    let (provider, entity_type): (Provider, EntityType) =
        sqlx::query_as("SELECT 'anime_planet'::text, 'character'::text")
            .fetch_one(&pool)
            .await
            .expect("decode known values");
    assert_eq!(
        (provider, entity_type),
        (Provider::AnimePlanet, EntityType::Character)
    );

    let unknown_provider = sqlx::query_scalar::<_, Provider>("SELECT 'myanimelist'::text")
        .fetch_one(&pool)
        .await
        .expect_err("unknown provider slug");
    assert!(
        matches!(unknown_provider, sqlx::Error::ColumnDecode { .. }),
        "{unknown_provider}"
    );
    let unknown_entity_type = sqlx::query_scalar::<_, EntityType>("SELECT 'manga'::text")
        .fetch_one(&pool)
        .await
        .expect_err("unknown entity type");
    assert!(
        matches!(unknown_entity_type, sqlx::Error::ColumnDecode { .. }),
        "{unknown_entity_type}"
    );
    let mismatched_column = sqlx::query_scalar::<_, Provider>("SELECT 1::int4")
        .fetch_one(&pool)
        .await
        .expect_err("integer column");
    assert!(
        matches!(mismatched_column, sqlx::Error::ColumnDecode { .. }),
        "{mismatched_column}"
    );
    let mismatched_entity_column = sqlx::query_scalar::<_, EntityType>("SELECT 1::int4")
        .fetch_one(&pool)
        .await
        .expect_err("integer column");
    assert!(
        matches!(mismatched_entity_column, sqlx::Error::ColumnDecode { .. }),
        "{mismatched_entity_column}"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_relation_url_fills_unheld_page_with_longest_url(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;
    let mut save_input = build_anime_save(anime_id, 1, "v1", Vec::new());
    save_input.relations_and_graph = build_relations(vec![
        build_mal_relation(
            AnimeRelationType::Sequel,
            "2",
            Some("https://myanimelist.net/anime/2"),
            Some("Sequel"),
        ),
        build_mal_relation(
            AnimeRelationType::SideStory,
            "2",
            Some("https://myanimelist.net/anime/2/Sequel"),
            Some("Sequel (side story list)"),
        ),
        build_mal_relation(AnimeRelationType::Prequel, "3", None, None),
    ]);

    save_anime(&pool, &save_input, &TestEventEncoder)
        .await
        .expect("save work");

    assert_eq!(
        read_page_source(&pool, "2").await.as_deref(),
        Some("https://myanimelist.net/anime/2/Sequel")
    );
    assert_eq!(read_page_title(&pool, "2").await.as_deref(), Some("Sequel"));
    assert!(!has_page_row(&pool, "3").await);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_relation_url_yields_to_holder_url(pool: PgPool) {
    let naming_anime_id = insert_unmerged_anime(&pool).await;
    let holding_anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, naming_anime_id, &["1"]).await;
    link_mal_anime_pages(&pool, holding_anime_id, &["2"]).await;

    let mut naming_save = build_anime_save(naming_anime_id, 1, "naming-v1", Vec::new());
    naming_save.relations_and_graph = build_relations(vec![build_mal_relation(
        AnimeRelationType::Sequel,
        "2",
        Some("https://myanimelist.net/anime/2"),
        Some("Named Sequel"),
    )]);
    let naming_outcome = save_anime(&pool, &naming_save, &TestEventEncoder)
        .await
        .expect("naming save");
    assert_eq!(
        read_page_source(&pool, "2").await.as_deref(),
        Some("https://myanimelist.net/anime/2")
    );
    assert_eq!(
        read_page_title(&pool, "2").await.as_deref(),
        Some("Named Sequel")
    );

    let mut holding_save = build_anime_save(holding_anime_id, 1, "holding-v1", Vec::new());
    holding_save.page_sources = vec![build_mal_page_source(
        EntityType::Anime,
        "2",
        "https://myanimelist.net/anime/2/Sequel",
    )];
    holding_save.page_sources[0].title = Some("Held Sequel".to_owned());
    let holding_outcome = save_anime(&pool, &holding_save, &TestEventEncoder)
        .await
        .expect("holding save");
    assert_eq!(
        read_page_source(&pool, "2").await.as_deref(),
        Some("https://myanimelist.net/anime/2/Sequel")
    );
    assert_eq!(
        read_page_title(&pool, "2").await.as_deref(),
        Some("Held Sequel")
    );

    let mut renaming_save = build_anime_save(
        naming_anime_id,
        naming_outcome.version,
        "naming-v2",
        Vec::new(),
    );
    renaming_save.relations_and_graph = build_relations(vec![build_mal_relation(
        AnimeRelationType::Sequel,
        "2",
        Some("https://myanimelist.net/anime/2/Longer_Other_Slug"),
        Some("Renamed Sequel"),
    )]);
    save_anime(&pool, &renaming_save, &TestEventEncoder)
        .await
        .expect("renaming save");
    assert_eq!(
        read_page_source(&pool, "2").await.as_deref(),
        Some("https://myanimelist.net/anime/2/Sequel")
    );
    assert_eq!(
        read_page_title(&pool, "2").await.as_deref(),
        Some("Held Sequel")
    );

    let mut retitling_save = build_anime_save(
        holding_anime_id,
        holding_outcome.version,
        "holding-v2",
        Vec::new(),
    );
    retitling_save.page_sources = vec![PageSource {
        page_key: PageKey::new(Provider::Mal, EntityType::Anime, "2").expect("valid page key"),
        source: None,
        title: Some("Sequel Retitled".to_owned()),
    }];
    save_anime(&pool, &retitling_save, &TestEventEncoder)
        .await
        .expect("retitling save without URL");
    assert_eq!(
        read_page_source(&pool, "2").await.as_deref(),
        Some("https://myanimelist.net/anime/2/Sequel")
    );
    assert_eq!(
        read_page_title(&pool, "2").await.as_deref(),
        Some("Sequel Retitled")
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_relation_url_skips_page_row_locked_by_other_transaction(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', '2')",
    )
    .execute(&pool)
    .await
    .expect("insert unheld page");
    let mut locking_tx = pool.begin().await.expect("begin locking transaction");
    sqlx::query(
        "SELECT 1 FROM provider_page
         WHERE provider = 'mal' AND entity_type = 'anime' AND address = '2'
         FOR NO KEY UPDATE",
    )
    .execute(&mut *locking_tx)
    .await
    .expect("lock page row");
    let mut save_input = build_anime_save(anime_id, 1, "v1", Vec::new());
    save_input.relations_and_graph = build_relations(vec![build_mal_relation(
        AnimeRelationType::Sequel,
        "2",
        Some("https://myanimelist.net/anime/2"),
        Some("Sequel"),
    )]);

    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        save_anime(&pool, &save_input, &TestEventEncoder),
    )
    .await
    .expect("save does not wait for the locked page row")
    .expect("save work");

    assert_eq!(read_page_source(&pool, "2").await, None);
    assert_eq!(read_page_title(&pool, "2").await, None);
    locking_tx.rollback().await.expect("release lock");
}

/// Builds the first save of a work that holds the MAL page `address` and relates to the works
/// holding `related_addresses`.
async fn build_related_anime_save(
    pool: &PgPool,
    address: &str,
    related_addresses: &[String],
) -> SaveAnimeInput {
    let anime_id = insert_unmerged_anime(pool).await;
    link_mal_anime_pages(pool, anime_id, &[address]).await;
    let mut anime_save = build_anime_save(anime_id, 1, "v1", Vec::new());
    anime_save.page_sources = vec![build_mal_page_source(
        EntityType::Anime,
        address,
        &format!("https://myanimelist.net/anime/{address}/Work"),
    )];
    anime_save.relations_and_graph = build_relations(
        related_addresses
            .iter()
            .map(|related_address| {
                build_mal_relation(
                    AnimeRelationType::SameFranchise,
                    related_address,
                    Some(&format!("https://myanimelist.net/anime/{related_address}")),
                    Some(&format!("Work {related_address}")),
                )
            })
            .collect(),
    );
    anime_save
}

async fn save_anime_together(pool: &PgPool, anime_saves: Vec<SaveAnimeInput>) {
    let barrier = Arc::new(Barrier::new(anime_saves.len()));
    let mut running_saves = JoinSet::new();
    for anime_save in anime_saves {
        let (pool, barrier) = (pool.clone(), Arc::clone(&barrier));
        running_saves.spawn(async move {
            barrier.wait().await;
            save_anime(&pool, &anime_save, &TestEventEncoder).await
        });
    }
    for save_outcome in running_saves.join_all().await {
        assert!(
            save_outcome.expect("a save together succeeds").has_changed,
            "the first save of a work changes it"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_naming_page_changed_by_other_transaction_does_not_wait(pool: PgPool) {
    let owner_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, owner_id, &["2"]).await;
    let named_character_id = insert_unmerged_character(&pool, "Named Character").await;
    link_character_page(&pool, named_character_id, "mal", "3").await;
    let anime_save = build_related_anime_save(&pool, "1", &["2".to_owned()]).await;
    let character_id = insert_unmerged_character(&pool, "Spike").await;
    let mut character_save = build_character_save(character_id, "Spike");
    character_save.animeography = vec![CharacterAppearanceInput {
        anime_page_source: build_mal_page_source(
            EntityType::Anime,
            "2",
            "https://myanimelist.net/anime/2",
        ),
        role: CharacterRole::Main,
    }];
    character_save.mangaography = vec![CharacterMangaographyInput {
        role: CharacterRole::Main,
        pages: vec![MangaographyPage {
            xref: SourceMaterialXref {
                provider: Provider::Mal,
                external_id: "4".to_owned(),
                url: "https://myanimelist.net/manga/4".to_owned(),
            },
            title: Some("Cowboy Bebop".to_owned()),
        }],
    }];
    sqlx::query(
        "INSERT INTO source_material_xref (provider, external_id, source)
         VALUES ('mal', '4', 'https://myanimelist.net/manga/4')",
    )
    .execute(&pool)
    .await
    .expect("insert named manga page");
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "1:1").await;
    let mut episode_save = build_episode_save(episode_id, 1, "Asteroid Blues");
    episode_save.characters = vec![EpisodeCharacterInput {
        character_page_source: build_mal_page_source(
            EntityType::Character,
            "3",
            "https://myanimelist.net/character/3",
        ),
        role: CharacterRole::Main,
    }];

    let mut changing_tx = pool.begin().await.expect("begin changing transaction");
    let changed_pages = sqlx::query(
        "UPDATE provider_page SET title = 'Changed'
         WHERE (entity_type, address) IN (('anime', '2'), ('character', '3'))",
    )
    .execute(&mut *changing_tx)
    .await
    .expect("change the named pages");
    assert_eq!(changed_pages.rows_affected(), 2);
    let changed_manga_pages = sqlx::query(
        "UPDATE source_material_xref SET source = 'https://myanimelist.net/manga/4/Changed'
         WHERE external_id = '4'",
    )
    .execute(&mut *changing_tx)
    .await
    .expect("change the named manga page");
    assert_eq!(changed_manga_pages.rows_affected(), 1);

    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        save_anime(&pool, &anime_save, &TestEventEncoder)
            .await
            .expect("save work");
        save_character(&pool, &character_save, &TestEventEncoder)
            .await
            .expect("save character");
        save_episode(&pool, &episode_save, &TestEventEncoder)
            .await
            .expect("save episode");
    })
    .await
    .expect("no save waits for a page it only names");
    changing_tx.commit().await.expect("commit the change");
    assert_eq!(
        read_page_title(&pool, "2").await.as_deref(),
        Some("Changed")
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_related_works_saved_together_never_deadlock(pool: PgPool) {
    for attempt in 0..5 {
        let addresses: Vec<String> = (1..=4)
            .map(|work_number| format!("{work_number}00{attempt}"))
            .collect();
        let mut anime_saves = Vec::new();
        for address in &addresses {
            let related_addresses: Vec<String> = addresses
                .iter()
                .filter(|related_address| *related_address != address)
                .cloned()
                .collect();
            anime_saves.push(build_related_anime_save(&pool, address, &related_addresses).await);
        }
        let anime_ids: Vec<_> = anime_saves
            .iter()
            .map(|anime_save| anime_save.anime_id)
            .collect();

        save_anime_together(&pool, anime_saves).await;

        let edge_count: i64 = sqlx::query_scalar(
            "SELECT count(*) FROM graph_edge WHERE from_id = ANY($1) AND to_id = ANY($1)",
        )
        .bind(&anime_ids)
        .fetch_one(&pool)
        .await
        .expect("count graph edges");
        assert_eq!(edge_count, 12, "each work has one edge to each other work");
        for address in &addresses {
            assert_eq!(
                read_page_source(&pool, address).await,
                Some(format!("https://myanimelist.net/anime/{address}/Work")),
                "a page keeps the URL of the work that holds it"
            );
        }
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_same_missing_pages_named_by_concurrent_saves_stores_each_page(pool: PgPool) {
    for attempt in 0..10 {
        let missing_addresses: Vec<String> = (0..20)
            .map(|page_number| format!("9{attempt}{page_number:02}"))
            .collect();
        let (first_address, second_address) = (format!("1{attempt}"), format!("2{attempt}"));
        let first_save = build_related_anime_save(&pool, &first_address, &missing_addresses).await;
        let second_save =
            build_related_anime_save(&pool, &second_address, &missing_addresses).await;

        save_anime_together(&pool, vec![first_save, second_save]).await;

        for address in &missing_addresses {
            assert_eq!(
                read_page_source(&pool, address).await,
                Some(format!("https://myanimelist.net/anime/{address}"))
            );
            assert_eq!(
                read_page_title(&pool, address).await,
                Some(format!("Work {address}"))
            );
        }
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_moving_episode_page_changed_by_other_transaction_does_not_wait(pool: PgPool) {
    for (address, source) in [
        (
            "1:1",
            Some("https://myanimelist.net/anime/1/Work/episode/1"),
        ),
        ("2:1", None),
    ] {
        let (anime_id, _) = insert_episode_with_mal_page(&pool, 1, address).await;
        let new_episode_id = Uuid::now_v7();
        let page_key =
            PageKey::new(Provider::Mal, EntityType::Episode, address).expect("valid page key");
        let anime_save = build_anime_save(
            anime_id,
            1,
            "v1",
            vec![EpisodeReference {
                episode_id: new_episode_id,
                episode_number: 2,
                title: "Asteroid Blues".to_owned(),
                page_sources: vec![PageSource {
                    page_key,
                    source: source.map(|url| Url::parse(url).expect("valid URL")),
                    title: None,
                }],
                list_entries: Vec::new(),
            }],
        );
        let mut changing_tx = pool.begin().await.expect("begin changing transaction");
        let changed_pages = sqlx::query(
            "UPDATE provider_page SET title = 'Changed'
             WHERE entity_type = 'episode' AND address = $1",
        )
        .bind(address)
        .execute(&mut *changing_tx)
        .await
        .expect("change the episode page");
        assert_eq!(changed_pages.rows_affected(), 1);

        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            save_anime(&pool, &anime_save, &TestEventEncoder),
        )
        .await
        .expect("the save holds episode rows, so it must not wait for the page")
        .expect("save work");

        changing_tx.commit().await.expect("commit the change");
        let holder_id: Uuid =
            sqlx::query_scalar("SELECT episode_id FROM episode_source WHERE address = $1")
                .bind(address)
                .fetch_one(&pool)
                .await
                .expect("read the page's episode");
        assert_eq!(holder_id, new_episode_id);
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_moving_episode_page_waits_for_page_lock_holding_neither_page_nor_episode(
    pool: PgPool,
) {
    let (anime_id, episode_id) = insert_episode_with_mal_page(&pool, 1, "1:1").await;
    let new_episode_id = Uuid::now_v7();
    let anime_save = build_anime_save(
        anime_id,
        1,
        "v1",
        vec![EpisodeReference {
            episode_id: new_episode_id,
            episode_number: 2,
            title: "Asteroid Blues".to_owned(),
            page_sources: vec![build_mal_page_source(
                EntityType::Episode,
                "1:1",
                "https://myanimelist.net/anime/1/Work/episode/1",
            )],
            list_entries: Vec::new(),
        }],
    );
    let mut fetch_tx = pool.begin().await.expect("begin fetch transaction");
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended('mal:episode:1:1', 0))")
        .execute(&mut *fetch_tx)
        .await
        .expect("lock the page as a fetch does");

    let save_pool = pool.clone();
    let running_save =
        tokio::spawn(async move { save_anime(&save_pool, &anime_save, &TestEventEncoder).await });
    wait_until_save_awaits_page_lock(&pool, &running_save).await;
    sqlx::query(
        "SELECT 1 FROM provider_page
         WHERE entity_type = 'episode' AND address = '1:1' FOR UPDATE NOWAIT",
    )
    .execute(&mut *fetch_tx)
    .await
    .expect("the waiting save holds no page row the fetch updates next");
    sqlx::query("SELECT 1 FROM episode WHERE id = $1 FOR UPDATE NOWAIT")
        .bind(episode_id)
        .execute(&mut *fetch_tx)
        .await
        .expect("the waiting save holds no episode the fetch updates next");
    fetch_tx.commit().await.expect("finish the fetch");

    running_save
        .await
        .expect("join the save")
        .expect("save work after the fetch");
    let holder_id: Uuid =
        sqlx::query_scalar("SELECT episode_id FROM episode_source WHERE address = '1:1'")
            .fetch_one(&pool)
            .await
            .expect("read the page's episode");
    assert_eq!(holder_id, new_episode_id);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_listed_episode_page_url_is_stored_on_changed_and_unchanged_hash(pool: PgPool) {
    let (anime_id, episode_id) = insert_episode_with_mal_page(&pool, 1, "1:1").await;
    let list_episode_page = |source: Option<&str>| {
        vec![EpisodeReference {
            episode_id,
            episode_number: 1,
            title: "Asteroid Blues".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:1")
                    .expect("valid page key"),
                source: source.map(|url| Url::parse(url).expect("valid URL")),
                title: None,
            }],
            list_entries: Vec::new(),
        }]
    };
    let read_episode_page_source = async || -> Option<String> {
        sqlx::query_scalar(
            "SELECT source FROM provider_page WHERE entity_type = 'episode' AND address = '1:1'",
        )
        .fetch_one(&pool)
        .await
        .expect("read episode page source")
    };

    let first_save = build_anime_save(anime_id, 1, "v1", list_episode_page(None));
    let saved_version = save_anime(&pool, &first_save, &TestEventEncoder)
        .await
        .expect("save without a page URL")
        .version;
    assert_eq!(read_episode_page_source().await, None);

    let episode_url = "https://myanimelist.net/anime/1/Work/episode/1";
    let unchanged_save = build_anime_save(
        anime_id,
        saved_version,
        "v1",
        list_episode_page(Some(episode_url)),
    );
    let unchanged_outcome = save_anime(&pool, &unchanged_save, &TestEventEncoder)
        .await
        .expect("save the page URL on an unchanged hash");
    assert!(!unchanged_outcome.has_changed);
    assert_eq!(
        read_episode_page_source().await.as_deref(),
        Some(episode_url)
    );

    sqlx::query("UPDATE provider_page SET source = NULL WHERE entity_type = 'episode'")
        .execute(&pool)
        .await
        .expect("clear the page URL");
    let changed_save = build_anime_save(
        anime_id,
        saved_version,
        "v2",
        list_episode_page(Some(episode_url)),
    );
    assert!(
        save_anime(&pool, &changed_save, &TestEventEncoder)
            .await
            .expect("save the page URL on a changed hash")
            .has_changed
    );
    assert_eq!(
        read_episode_page_source().await.as_deref(),
        Some(episode_url)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_waits_for_manga_page_lock_holding_no_manga_row(pool: PgPool) {
    let build_page = |external_id: &str| MangaographyPage {
        xref: SourceMaterialXref {
            provider: Provider::Mal,
            external_id: external_id.to_owned(),
            url: format!("https://myanimelist.net/manga/{external_id}"),
        },
        title: Some(format!("Manga {external_id}")),
    };
    sqlx::query(
        "INSERT INTO source_material_xref (provider, external_id, source)
         VALUES ('mal', '1', 'https://myanimelist.net/manga/1')",
    )
    .execute(&pool)
    .await
    .expect("insert untitled manga page");
    let character_id = insert_unmerged_character(&pool, "Spike").await;
    let mut character_save = build_character_save(character_id, "Spike");
    character_save.mangaography = vec![CharacterMangaographyInput {
        role: CharacterRole::Main,
        pages: vec![build_page("1"), build_page("2")],
    }];
    let mut work_tx = pool.begin().await.expect("begin work transaction");
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended('source_material_xref:mal:2', 0))")
        .execute(&mut *work_tx)
        .await
        .expect("lock the manga page as a work's save does");

    let save_pool = pool.clone();
    let running_save = tokio::spawn(async move {
        save_character(&save_pool, &character_save, &TestEventEncoder).await
    });
    wait_until_save_awaits_page_lock(&pool, &running_save).await;
    sqlx::query("SELECT 1 FROM source_material_xref WHERE external_id = '1' FOR UPDATE NOWAIT")
        .execute(&mut *work_tx)
        .await
        .expect("the waiting save holds no manga row the work updates next");
    work_tx.commit().await.expect("finish the work's save");

    running_save
        .await
        .expect("join the save")
        .expect("save character after the work");
    let manga_titles: Vec<Option<String>> =
        sqlx::query_scalar("SELECT title FROM source_material_xref ORDER BY external_id")
            .fetch_all(&pool)
            .await
            .expect("read manga titles");
    assert_eq!(
        manga_titles,
        [Some("Manga 1".to_owned()), Some("Manga 2".to_owned())]
    );
}

/// Holds the lock of MAL manga page 1 as a character's save does, until the transaction ends.
async fn hold_manga_page_lock_shared(pool: &PgPool) -> Transaction<'static, Postgres> {
    let mut character_tx = pool.begin().await.expect("begin character transaction");
    sqlx::query(
        "SELECT pg_advisory_xact_lock_shared(
             hashtextextended('source_material_xref:mal:1', 0)
         )",
    )
    .execute(&mut *character_tx)
    .await
    .expect("lock the manga page as a character's save does");
    character_tx
}

fn build_manga_xref() -> SourceMaterialXref {
    SourceMaterialXref {
        provider: Provider::Mal,
        external_id: "1".to_owned(),
        url: "https://myanimelist.net/manga/1".to_owned(),
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_waits_for_manga_page_locked_by_other_save(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "v1", Vec::new());
    anime_save.relations_and_graph.source_materials = vec![AnimeSourceMaterial {
        relation_type: SourceMaterialRelationType::Adaptation,
        title: "Monster".to_owned(),
        title_english: None,
        title_japanese: None,
        source_material_type: SourceMaterialType::Manga,
        status: None,
        score: None,
        chapters: None,
        volumes: None,
        images: Vec::new(),
        xrefs: vec![build_manga_xref()],
    }];
    let character_tx = hold_manga_page_lock_shared(&pool).await;

    let save_pool = pool.clone();
    let running_save =
        tokio::spawn(async move { save_anime(&save_pool, &anime_save, &TestEventEncoder).await });
    wait_until_save_awaits_page_lock(&pool, &running_save).await;
    character_tx.commit().await.expect("release the manga page");

    running_save
        .await
        .expect("join the save")
        .expect("save work after the page is released");
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_does_not_wait_for_other_character_naming_same_manga_page(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Johan").await;
    let mut character_save = build_character_save(character_id, "Johan");
    character_save.mangaography = vec![CharacterMangaographyInput {
        role: CharacterRole::Main,
        pages: vec![MangaographyPage {
            xref: build_manga_xref(),
            title: Some("Monster".to_owned()),
        }],
    }];
    let other_character_tx = hold_manga_page_lock_shared(&pool).await;

    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        save_character(&pool, &character_save, &TestEventEncoder),
    )
    .await
    .expect("characters naming one manga page do not wait for each other")
    .expect("save character");
    other_character_tx
        .commit()
        .await
        .expect("release the manga page");
}

/// Stores three responses for a page, given out of name order, whose bodies name the page.
async fn store_named_responses(pool: &PgPool, page_key: &PageKey) {
    let responses = ["main", "episodes", "characters"]
        .map(|request_name| PageResponse {
            request_name: request_name.to_owned(),
            content_type: format!("text/{request_name}"),
            body: format!("{page_key} {request_name}").into_bytes(),
        })
        .to_vec();
    record_page_observation(
        pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Success { responses },
        },
    )
    .await
    .expect("store the page");
}

fn assert_named_responses(source_pages: &[LoadedSourcePage], expected_keys: &[&str]) {
    let loaded_keys: Vec<String> = source_pages
        .iter()
        .map(|page| page.page_key.to_string())
        .collect();
    assert_eq!(loaded_keys, expected_keys);
    for page in source_pages {
        let expected_responses =
            ["characters", "episodes", "main"].map(|request_name| PageResponse {
                request_name: request_name.to_owned(),
                content_type: format!("text/{request_name}"),
                body: format!("{} {request_name}", page.page_key).into_bytes(),
            });
        assert_eq!(page.responses, expected_responses, "{}", page.page_key);
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn record_page_observation_body_size_limit_stores_loadable_body_and_refuses_larger_one(
    pool: PgPool,
) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let mut body = vec![0; MAX_PAGE_BODY_BYTES];
    store_page_body(&pool, &page_key, body.clone()).await;

    body.push(0);
    let size_error = record_page_observation(
        &pool,
        PageObservation {
            page_key,
            observed_at: Utc::now(),
            outcome: build_success(&body),
        },
    )
    .await
    .expect_err("the body is one byte too large");
    assert!(size_error.is_invalid_argument(), "{size_error}");
    assert!(
        size_error.to_string().contains(
            "body of page response \"main\" has 67108865 bytes, expected at most 67108864"
        ),
        "{size_error}"
    );

    body.pop();
    let loaded_work = load_anime(&pool, anime_id).await.expect("load the work");
    let loaded_body = &loaded_work.source_pages[0].responses[0].body;
    assert!(
        *loaded_body == body,
        "the body came back changed, with {} bytes",
        loaded_body.len()
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_entity_several_pages_returns_own_responses_of_each_page_in_order(pool: PgPool) {
    let (anime_id, episode_id, character_id) = insert_entities_with_mal_pages(&pool).await;
    link_character_page(&pool, character_id, "anilist", "40").await;
    for (entity_type, entity_id, address) in
        [("anime", anime_id, "22"), ("episode", episode_id, "221")]
    {
        sqlx::query(
            "INSERT INTO provider_page (provider, entity_type, address)
             VALUES ('anilist', $1, $2)",
        )
        .bind(entity_type)
        .bind(address)
        .execute(&pool)
        .await
        .expect("insert the page");
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {entity_type}_source ({entity_type}_id, provider, entity_type, address)
             VALUES ($1, 'anilist', $2, $3)"
        )))
        .bind(entity_id)
        .bind(entity_type)
        .bind(address)
        .execute(&pool)
        .await
        .expect("link the page");
    }
    for page_text in [
        "mal:anime:21",
        "anilist:anime:22",
        "mal:episode:21:1",
        "anilist:episode:221",
        "mal:character:40",
        "anilist:character:40",
    ] {
        store_named_responses(&pool, &page_text.parse().expect("valid page key")).await;
    }

    let anime_outcome = load_anime(&pool, anime_id).await.expect("load the work");
    assert_named_responses(
        &anime_outcome.source_pages,
        &["anilist:anime:22", "mal:anime:21"],
    );
    let episode_outcome = load_episode(&pool, episode_id)
        .await
        .expect("load the episode");
    assert_named_responses(
        &episode_outcome.source_pages,
        &["anilist:episode:221", "mal:episode:21:1"],
    );
    let character_outcome = load_character(&pool, character_id)
        .await
        .expect("load the character");
    assert_named_responses(
        &character_outcome.source_pages,
        &["anilist:character:40", "mal:character:40"],
    );
}
