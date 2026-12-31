//! Integration tests for how each read reports a stored value it cannot read.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use std::io::Write as _;

use chrono::Utc;
use echora_domain::{
    AnimeRelationType, AnimeSeason, CharacterRole, EntityType, PageKey, Provider,
    SourceMaterialType,
};
use flate2::Compression;
use flate2::write::GzEncoder;
use postgres_db::{
    AnimeRelationsAndGraphInput, ApprovalDecision, CharacterAnime, CharacterAppearanceInput,
    CharacterMangaographyInput, DecideApprovalInput, DeleteAnimeInput, EpisodeCharacterInput,
    EpisodeReference, Error, FetchOutcome, MAX_PAGE_BODY_BYTES, MangaographyPage, PageMoveInput,
    PageObservation, PageResponse, PageSource, decide_approval, delete_anime,
    find_entities_by_pages, list_anime_source_pages, list_character_anime, list_visible_episodes,
    load_anime, load_character, load_episode, load_refresh_state, read_visible_anime,
    read_visible_character, read_visible_episode, record_page_observation, relink_pages,
    save_anime, save_character, save_episode,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, build_character_save, build_episode_save,
    build_full_anime_details, build_full_company, build_full_schedule_and_stats,
    build_full_source_material, build_mal_relation, build_relations, insert_episode_with_mal_page,
    insert_unmerged_anime, insert_unmerged_character, link_character_page, link_mal_anime_pages,
};

fn build_mal_page_key(entity_type: EntityType, address: &str) -> PageKey {
    PageKey::new(Provider::Mal, entity_type, address).expect("valid page key")
}

fn assert_corrupt_data(read_error: &Error, expected_texts: &[&str]) {
    assert!(read_error.is_corrupt_data(), "{read_error}");
    for expected_text in expected_texts {
        assert!(
            read_error.to_string().contains(expected_text),
            "expected {expected_text:?} in {read_error}"
        );
    }
}

/// Compresses zeros that decompress to one byte more than a load accepts.
fn compress_oversized_body() -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(&vec![0; MAX_PAGE_BODY_BYTES + 1])
        .expect("compress the body");
    encoder.finish().expect("finish the body")
}

async fn store_page_body(pool: &PgPool, page_key: &PageKey) {
    record_page_observation(
        pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: b"{}".to_vec(),
                }],
            },
        },
    )
    .await
    .expect("store the page");
}

/// Links a page of a provider the lookup table lists and the code does not know.
async fn link_unknown_provider_page(pool: &PgPool, anime_id: Uuid) {
    for statement in [
        "INSERT INTO provider VALUES ('crunchyroll')",
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('crunchyroll', 'anime', '21')",
    ] {
        sqlx::query(statement)
            .execute(pool)
            .await
            .expect("add the unknown provider's page");
    }
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'crunchyroll', 'anime', '21')",
    )
    .bind(anime_id)
    .execute(pool)
    .await
    .expect("link the unknown provider's page");
}

#[sqlx::test(migrations = "./migrations")]
async fn load_entity_unreadable_body_returns_corrupt_data_naming_page(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "21:1").await;
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    link_character_page(&pool, character_id, "mal", "40").await;
    for (entity_type, address) in [
        (EntityType::Anime, "21"),
        (EntityType::Episode, "21:1"),
        (EntityType::Character, "40"),
    ] {
        store_page_body(&pool, &build_mal_page_key(entity_type, address)).await;
    }
    let oversized_body = compress_oversized_body();
    assert!(
        oversized_body.len() < MAX_PAGE_BODY_BYTES / 900,
        "the stored body is small, got {} bytes",
        oversized_body.len()
    );

    for (unreadable_body, expected_reason) in [
        (b"not gzip".to_vec(), "unexpected end of file"),
        (oversized_body, "decompresses to more than 67108864 bytes"),
    ] {
        sqlx::query("UPDATE provider_page_response SET body = $1")
            .bind(unreadable_body)
            .execute(&pool)
            .await
            .expect("damage the stored bodies");

        let anime_error = load_anime(&pool, anime_id).await.expect_err("bad body");
        assert_corrupt_data(&anime_error, &["\"main\"", "mal:anime:21", expected_reason]);
        let episode_error = load_episode(&pool, episode_id).await.expect_err("bad body");
        assert_corrupt_data(
            &episode_error,
            &["\"main\"", "mal:episode:21:1", expected_reason],
        );
        let character_error = load_character(&pool, character_id)
            .await
            .expect_err("bad body");
        assert_corrupt_data(
            &character_error,
            &["\"main\"", "mal:character:40", expected_reason],
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn read_source_page_invalid_address_returns_corrupt_data_naming_entity(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["bad"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "bad").await;
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    link_character_page(&pool, character_id, "mal", "bad").await;
    sqlx::query("UPDATE provider_page SET fetched_at = now(), responses_hash = 'hash'")
        .execute(&pool)
        .await
        .expect("mark the pages fetched");

    let anime_error = load_anime(&pool, anime_id).await.expect_err("bad address");
    assert_corrupt_data(&anime_error, &[&format!("source page of anime {anime_id}")]);
    let listed_error = list_anime_source_pages(&pool, &[anime_id])
        .await
        .expect_err("bad address");
    assert_corrupt_data(
        &listed_error,
        &[&format!("source page of anime {anime_id}")],
    );
    let episode_error = load_episode(&pool, episode_id)
        .await
        .expect_err("bad address");
    assert_corrupt_data(
        &episode_error,
        &[&format!("source page of episode {episode_id}")],
    );
    let character_error = load_character(&pool, character_id)
        .await
        .expect_err("bad address");
    assert_corrupt_data(
        &character_error,
        &[&format!("source page of character {character_id}")],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_entity_unknown_page_provider_returns_corrupt_data_naming_entity(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let partial_anime_id = insert_unmerged_anime(&pool).await;
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "21:1").await;
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    for (statement, entity_id) in [
        (
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'crunchyroll', 'anime', '7')",
            anime_id,
        ),
        (
            "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'crunchyroll', 'anime', '7')",
            partial_anime_id,
        ),
        (
            "INSERT INTO episode_source (episode_id, provider, entity_type, address)
             VALUES ($1, 'crunchyroll', 'episode', '7')",
            episode_id,
        ),
        (
            "INSERT INTO character_source (character_id, provider, entity_type, address)
             VALUES ($1, 'crunchyroll', 'character', '7')",
            character_id,
        ),
    ] {
        sqlx::query("INSERT INTO provider VALUES ('crunchyroll') ON CONFLICT DO NOTHING")
            .execute(&pool)
            .await
            .expect("add a provider the code does not know");
        sqlx::query(
            "INSERT INTO provider_page (provider, entity_type, address)
             SELECT 'crunchyroll', value, '7' FROM entity_type ON CONFLICT DO NOTHING",
        )
        .execute(&pool)
        .await
        .expect("store its pages");
        sqlx::query(statement)
            .bind(entity_id)
            .execute(&pool)
            .await
            .expect("link its page");
    }

    for (load_error, expected_row) in [
        (
            load_anime(&pool, anime_id).await.err(),
            format!("source page of anime {anime_id}"),
        ),
        (
            load_anime(&pool, partial_anime_id).await.err(),
            format!("partial-source page of anime {partial_anime_id}"),
        ),
        (
            load_episode(&pool, episode_id).await.err(),
            format!("source page of episode {episode_id}"),
        ),
        (
            load_character(&pool, character_id).await.err(),
            format!("source page of character {character_id}"),
        ),
    ] {
        assert_corrupt_data(
            &load_error.expect("an unknown provider"),
            &[&format!(
                "corrupt stored data: {expected_row}: unknown provider \"crunchyroll\"; expected mal, "
            )],
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_invalid_partial_page_address_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', 'bad')",
    )
    .execute(&pool)
    .await
    .expect("insert the page");
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', 'bad')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link the page");

    let load_error = load_anime(&pool, anime_id).await.expect_err("bad address");

    assert_corrupt_data(
        &load_error,
        &[&format!("partial-source page of anime {anime_id}")],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_list_entries_unknown_provider_returns_corrupt_data_naming_episode(pool: PgPool) {
    let (anime_id, episode_id) = insert_episode_with_mal_page(&pool, 1, "21:1").await;
    sqlx::query("INSERT INTO provider VALUES ('crunchyroll')")
        .execute(&pool)
        .await
        .expect("add a provider the code does not know");
    sqlx::query("INSERT INTO episode_list_entry (episode_id, provider) VALUES ($1, 'crunchyroll')")
        .bind(episode_id)
        .execute(&pool)
        .await
        .expect("insert the list entry");
    let expected_field = format!("provider of a list entry of episode {episode_id}");

    let anime_error = load_anime(&pool, anime_id).await.expect_err("bad provider");
    assert_corrupt_data(&anime_error, &[&expected_field, "\"crunchyroll\""]);
    let episode_error = load_episode(&pool, episode_id)
        .await
        .expect_err("bad provider");
    assert_corrupt_data(&episode_error, &[&expected_field, "\"crunchyroll\""]);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_linked_pages_unknown_provider_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_unknown_provider_page(&pool, anime_id).await;

    let refresh_error = load_refresh_state(&pool, EntityType::Anime, anime_id)
        .await
        .expect_err("bad provider");
    assert_corrupt_data(
        &refresh_error,
        &[&format!("page of anime {anime_id}"), "crunchyroll"],
    );
    let readable_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, readable_id, &["21"]).await;
    let listed_error = list_anime_source_pages(&pool, &[readable_id, anime_id])
        .await
        .expect_err("bad provider");
    assert_corrupt_data(
        &listed_error,
        &[&format!("source page of anime {anime_id}"), "crunchyroll"],
    );
    let delete_error = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id,
            expected_version: 1,
            merged_into_anime_id: None,
        },
        None,
        &TestEventEncoder,
    )
    .await
    .expect_err("bad provider");
    assert_corrupt_data(
        &delete_error,
        &[&format!("source page of anime {anime_id}"), "crunchyroll"],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_refresh_state_unexpected_null_returns_database_error(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    for statement in [
        "ALTER TABLE provider_page ALTER COLUMN fetch_failures DROP NOT NULL",
        "UPDATE provider_page SET fetch_failures = NULL",
    ] {
        sqlx::query(statement)
            .execute(&pool)
            .await
            .expect("break the column the query expects");
    }

    let refresh_error = load_refresh_state(&pool, EntityType::Anime, anime_id)
        .await
        .expect_err("unexpected null");

    assert!(refresh_error.is_database(), "{refresh_error}");
    assert!(!refresh_error.is_corrupt_data());
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_unknown_song_kind_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("save the work");
    sqlx::query("INSERT INTO theme_song_kind VALUES ('insert_song')")
        .execute(&pool)
        .await
        .expect("add a song kind the code does not know");
    sqlx::query(
        "INSERT INTO anime_theme_song (anime_id, song_kind, title)
         VALUES ($1, 'insert_song', 'Binks no Sake')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("insert the song");

    let read_error = read_visible_anime(&pool, anime_id)
        .await
        .expect_err("bad song kind");

    assert_corrupt_data(
        &read_error,
        &[
            &format!("song kind \"insert_song\" of anime {anime_id}"),
            "expected opening or ending",
        ],
    );
}

/// One stored lookup value to damage, and how the read must name the row it belongs to.
struct LookupDamage {
    lookup_table: &'static str,
    table: &'static str,
    column: &'static str,
    row_filter: String,
    expected_row: String,
    expected_choices: &'static str,
}

impl LookupDamage {
    /// Stores a value the code does not know in one row, returning the value it replaces.
    async fn apply(&self, pool: &PgPool) -> String {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {} (value) VALUES ('BOGUS') ON CONFLICT DO NOTHING",
            self.lookup_table
        )))
        .execute(pool)
        .await
        .expect("add a lookup value the code does not know");
        let Self {
            table,
            column,
            row_filter,
            ..
        } = self;
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "UPDATE {table} SET {column} = 'BOGUS'
             WHERE ctid = (SELECT ctid FROM {table}
                           WHERE {column} IS NOT NULL AND {row_filter} LIMIT 1)
             RETURNING old.{column}"
        )))
        .fetch_one(pool)
        .await
        .expect("damage one row")
    }

    /// Puts `original_value` back into the damaged row.
    async fn repair(&self, pool: &PgPool, original_value: &str) {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "UPDATE {} SET {column} = $1 WHERE {column} = 'BOGUS'",
            self.table,
            column = self.column
        )))
        .bind(original_value)
        .execute(pool)
        .await
        .expect("repair the row");
    }

    /// Checks that `read_error` names the row, the refused value and the accepted ones.
    fn assert_named_by(&self, read_error: &Error) {
        assert_corrupt_data(
            read_error,
            &[
                &format!("corrupt stored data: {}: ", self.expected_row),
                &format!("unknown {} \"BOGUS\"; expected ", self.lookup_table),
                self.expected_choices,
            ],
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_unknown_lookup_value_returns_corrupt_data_naming_choices(pool: PgPool) {
    let sequel_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, sequel_id, &["22"]).await;
    save_anime(
        &pool,
        &build_anime_save(sequel_id, 1, "sequel-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("save the sequel");
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    anime_save.season = Some(AnimeSeason::Spring);
    anime_save.source_material = Some(SourceMaterialType::Manga);
    anime_save.details = build_full_anime_details();
    anime_save.schedule_and_stats = build_full_schedule_and_stats();
    anime_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![build_mal_relation(
            AnimeRelationType::Sequel,
            "22",
            None,
            None,
        )],
        source_materials: vec![build_full_source_material()],
        companies: vec![build_full_company()],
    };
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("save the work");

    let build_damage = |lookup_table, table, column, row_label: &str, expected_choices| {
        let row_filter = if table == "anime" {
            format!("id = '{anime_id}'")
        } else {
            "true".to_owned()
        };
        LookupDamage {
            lookup_table,
            table,
            column,
            row_filter,
            expected_row: format!("{row_label}anime {anime_id}"),
            expected_choices,
        }
    };
    let build_sequel_damage = |lookup_table, column, expected_choices| LookupDamage {
        lookup_table,
        table: "anime",
        column,
        row_filter: format!("id = '{sequel_id}'"),
        expected_row: format!("anime {sequel_id}"),
        expected_choices,
    };
    let material_row = "related source material of ";
    let damages = [
        build_damage("anime_type", "anime", "type", "", "MOVIE, ONA, OVA"),
        build_damage("anime_status", "anime", "status", "", "FINISHED, UPCOMING"),
        build_damage("anime_rating", "anime", "rating", "", "G - All Ages, "),
        build_damage(
            "anime_season",
            "anime",
            "season",
            "",
            "SPRING, SUMMER, FALL or WINTER",
        ),
        build_damage(
            "source_material_type",
            "anime",
            "source_material",
            "",
            "ORIGINAL, MANGA",
        ),
        build_damage(
            "anime_image_type",
            "anime_image",
            "image_type",
            "image of ",
            "cover, poster or banner",
        ),
        build_damage(
            "anime_season",
            "anime_statistics_contextual_rank",
            "season",
            "contextual rank of ",
            "SPRING, SUMMER, FALL or WINTER",
        ),
        build_damage(
            "anime_relation_type",
            "anime_related_anime",
            "relation_type",
            "relation of ",
            "ADAPTATION, ALTERNATIVE_VERSION",
        ),
        build_damage(
            "provider",
            "anime_related_anime",
            "to_page_provider",
            "relation of ",
            "mal, ",
        ),
        build_sequel_damage("anime_type", "type", "MOVIE, ONA, OVA"),
        build_sequel_damage("anime_status", "status", "FINISHED, UPCOMING"),
        build_damage(
            "source_material_relation_type",
            "anime_related_source_material",
            "relation_type",
            material_row,
            "ADAPTATION, SOURCE",
        ),
        build_damage(
            "source_material_type",
            "source_material",
            "type",
            material_row,
            "ORIGINAL, MANGA",
        ),
        build_damage(
            "anime_status",
            "source_material",
            "status",
            material_row,
            "FINISHED, UPCOMING",
        ),
        build_damage(
            "provider",
            "source_material_xref",
            "provider",
            material_row,
            "mal, ",
        ),
        build_damage(
            "company_role",
            "anime_company",
            "role",
            "company of ",
            "STUDIO, PRODUCER, LICENSOR or UNKNOWN",
        ),
        build_damage(
            "provider",
            "company_xref",
            "provider",
            "company of ",
            "mal, ",
        ),
    ];
    for damage in damages {
        let original_value = damage.apply(&pool).await;
        let read_error = read_visible_anime(&pool, anime_id)
            .await
            .expect_err(damage.column);
        damage.assert_named_by(&read_error);
        damage.repair(&pool, &original_value).await;
    }

    // A provider's ranks belong to its statistics row, so it is renamed without them.
    sqlx::query("DELETE FROM anime_statistics_contextual_rank")
        .execute(&pool)
        .await
        .expect("delete the ranks");
    let statistics_damage = build_damage(
        "provider",
        "anime_statistics",
        "provider",
        "statistics of ",
        "mal, ",
    );
    let original_provider = statistics_damage.apply(&pool).await;
    let statistics_error = read_visible_anime(&pool, anime_id)
        .await
        .expect_err("unknown provider");
    statistics_damage.assert_named_by(&statistics_error);
    statistics_damage.repair(&pool, &original_provider).await;

    let repaired_work = read_visible_anime(&pool, anime_id)
        .await
        .expect("a repaired work reads again");
    assert_eq!(repaired_work.season, Some(AnimeSeason::Spring));
    assert_eq!(repaired_work.companies, [build_full_company()]);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_character_role_unknown_value_returns_corrupt_data_naming_entity(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("save the work");
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut character_save = build_character_save(character_id, "Luffy");
    character_save.animeography = vec![CharacterAppearanceInput {
        anime_page_source: PageSource {
            page_key: build_mal_page_key(EntityType::Anime, "21"),
            source: None,
            title: None,
        },
        role: CharacterRole::Main,
    }];
    character_save.mangaography = vec![CharacterMangaographyInput {
        role: CharacterRole::Main,
        pages: build_full_source_material()
            .xrefs
            .into_iter()
            .map(|xref| MangaographyPage { xref, title: None })
            .collect(),
    }];
    save_character(&pool, &character_save, &TestEventEncoder)
        .await
        .expect("save the character");
    sqlx::query("INSERT INTO character_role (value, rank) VALUES ('HERO', 99)")
        .execute(&pool)
        .await
        .expect("add a role the code does not know");
    let expected_texts = [
        format!("character role of character {character_id}: "),
        "unknown character_role \"HERO\"; expected MAIN, SUPPORTING, BACKGROUND or UNKNOWN"
            .to_owned(),
    ];
    let expected_texts = expected_texts.each_ref().map(String::as_str);

    sqlx::query("UPDATE character_mangaography SET role = 'HERO'")
        .execute(&pool)
        .await
        .expect("damage the manga roles");
    let mangaography_error = read_visible_character(&pool, character_id)
        .await
        .expect_err("bad manga role");
    assert_corrupt_data(&mangaography_error, &expected_texts);
    let readable_anime = list_character_anime(&pool, character_id)
        .await
        .expect("the anime roles are readable");
    assert_eq!(
        readable_anime,
        [CharacterAnime {
            anime_id,
            role: CharacterRole::Main,
        }]
    );

    sqlx::query("UPDATE character_animeography SET role = 'HERO'")
        .execute(&pool)
        .await
        .expect("damage the anime roles");
    let listed_error = list_character_anime(&pool, character_id)
        .await
        .expect_err("bad anime role");
    assert_corrupt_data(&listed_error, &expected_texts);
    let read_error = read_visible_character(&pool, character_id)
        .await
        .expect_err("bad anime role");
    assert_corrupt_data(&read_error, &expected_texts);

    // Without the work, the page's role is read only for the animeography.
    sqlx::query("DELETE FROM anime_source")
        .execute(&pool)
        .await
        .expect("unlink the work's page");
    sqlx::query("UPDATE character_mangaography SET role = 'MAIN'")
        .execute(&pool)
        .await
        .expect("repair the manga roles");
    let animeography_error = read_visible_character(&pool, character_id)
        .await
        .expect_err("bad animeography role");
    assert_corrupt_data(&animeography_error, &expected_texts);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_episode_character_role_unknown_value_returns_corrupt_data_naming_episode(
    pool: PgPool,
) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let episode_id = Uuid::now_v7();
    let listed_episode = EpisodeReference {
        episode_id,
        episode_number: 1,
        title: String::new(),
        page_sources: Vec::new(),
        list_entries: Vec::new(),
    };
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", vec![listed_episode]),
        &TestEventEncoder,
    )
    .await
    .expect("save the work");
    let mut episode_save = build_episode_save(episode_id, 1, "Romance Dawn");
    episode_save.characters = vec![EpisodeCharacterInput {
        character_page_source: PageSource {
            page_key: build_mal_page_key(EntityType::Character, "40"),
            source: None,
            title: None,
        },
        role: CharacterRole::Main,
    }];
    save_episode(&pool, &episode_save, &TestEventEncoder)
        .await
        .expect("save the episode");
    for damage in [
        "INSERT INTO character_role (value, rank) VALUES ('HERO', 99)",
        "UPDATE episode_character SET role = 'HERO'",
    ] {
        sqlx::query(damage)
            .execute(&pool)
            .await
            .expect("damage the role");
    }

    let read_error = read_visible_episode(&pool, episode_id)
        .await
        .expect_err("bad role");
    let list_error = list_visible_episodes(&pool, anime_id)
        .await
        .expect_err("bad role");

    let expected_message = format!(
        "character role of episode {episode_id}: unknown character_role \"HERO\"; \
         expected MAIN, SUPPORTING, BACKGROUND or UNKNOWN"
    );
    assert_corrupt_data(&read_error, &[&expected_message]);
    assert_corrupt_data(&list_error, &[&expected_message]);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_unknown_relation_provider_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    anime_save.relations_and_graph = build_relations(vec![build_mal_relation(
        AnimeRelationType::Sequel,
        "22",
        None,
        None,
    )]);
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("save the work");
    sqlx::query("INSERT INTO provider VALUES ('crunchyroll')")
        .execute(&pool)
        .await
        .expect("add a provider the code does not know");
    sqlx::query("UPDATE anime_related_anime SET provider = 'crunchyroll'")
        .execute(&pool)
        .await
        .expect("damage the relation");

    let read_error = read_visible_anime(&pool, anime_id)
        .await
        .expect_err("bad provider");

    assert_corrupt_data(
        &read_error,
        &[&format!("relation of anime {anime_id}"), "crunchyroll"],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_unreadable_relation_returns_corrupt_data(pool: PgPool) {
    let earlier_target_id = insert_unmerged_anime(&pool).await;
    let relating_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(relating_id, 1, "work-v1", Vec::new());
    anime_save.relations_and_graph = build_relations(vec![build_mal_relation(
        AnimeRelationType::Sequel,
        "22",
        None,
        None,
    )]);
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("save the work");
    let later_target_id = insert_unmerged_anime(&pool).await;

    for (lookup_insert, damage, expected_text) in [
        (
            "INSERT INTO anime_relation_type VALUES ('REMAKE')",
            "UPDATE anime_related_anime SET relation_type = 'REMAKE'",
            "unknown anime_relation_type \"REMAKE\"",
        ),
        (
            "INSERT INTO provider VALUES ('crunchyroll')",
            "UPDATE anime_related_anime SET provider = 'crunchyroll'",
            "unknown provider \"crunchyroll\"",
        ),
    ] {
        for statement in [lookup_insert, damage] {
            sqlx::query(statement)
                .execute(&pool)
                .await
                .expect("damage the relation");
        }
        for target_id in [earlier_target_id, later_target_id] {
            let page_move = PageMoveInput {
                page_key: build_mal_page_key(EntityType::Anime, "22"),
                from_anime_id: None,
                to_anime_id: target_id,
                is_partial_source: false,
            };
            let relink_error = relink_pages(&pool, &[page_move], &[], &[], None, &TestEventEncoder)
                .await
                .expect_err("unreadable relation");
            assert_corrupt_data(
                &relink_error,
                &[
                    expected_text,
                    &relating_id.to_string(),
                    &target_id.to_string(),
                ],
            );
        }
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_unknown_stored_status_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("first merge");
    let unknown_statuses = ["UNSPECIFIED", "finished", "BOGUS", ""];
    for unknown_status in unknown_statuses {
        sqlx::query("INSERT INTO anime_status VALUES ($1)")
            .bind(unknown_status)
            .execute(&pool)
            .await
            .expect("add a status the code does not know");
    }

    for unknown_status in unknown_statuses {
        sqlx::query("UPDATE anime SET status = $1")
            .bind(unknown_status)
            .execute(&pool)
            .await
            .expect("damage the stored status");
        let stored_error = save_anime(
            &pool,
            &build_anime_save(anime_id, 2, "work-v2", Vec::new()),
            &TestEventEncoder,
        )
        .await
        .expect_err(unknown_status);
        assert_corrupt_data(
            &stored_error,
            &[&format!(
                "status of anime {anime_id}: unknown anime_status {unknown_status:?}; expected "
            )],
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_unknown_kind_returns_corrupt_data_naming_request(pool: PgPool) {
    sqlx::query("INSERT INTO approval_kind VALUES ('page_split')")
        .execute(&pool)
        .await
        .expect("add a kind the code does not know");
    let approval_request_id: i64 = sqlx::query_scalar(
        "INSERT INTO approval_request (kind, proposal_message, proposal, created_by)
         VALUES ('page_split', 'shared_proto.v1.PageKey', '', 'test') RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .expect("insert the request");

    let decision_error = decide_approval(
        &pool,
        &DecideApprovalInput {
            approval_request_id,
            decision: ApprovalDecision::Approved,
            decided_by: "reviewer".to_owned(),
            decision_message: None,
        },
    )
    .await
    .expect_err("bad kind");

    assert_corrupt_data(
        &decision_error,
        &[
            &format!("kind of approval request {approval_request_id}"),
            "page_split",
        ],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_refresh_state_every_page_malformed_returns_no_pages(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["bad"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "bad").await;
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    link_character_page(&pool, character_id, "mal", "bad").await;

    for (entity_type, entity_id) in [
        (EntityType::Anime, anime_id),
        (EntityType::Episode, episode_id),
        (EntityType::Character, character_id),
    ] {
        let refresh_state = load_refresh_state(&pool, entity_type, entity_id)
            .await
            .expect("a malformed page does not fail the refresh");
        assert_eq!(refresh_state.pages, Vec::new(), "{entity_type}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn find_entities_by_pages_unrelated_corrupt_page_is_not_read(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let corrupt_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, corrupt_id, &["bad"]).await;

    let page_owners = find_entities_by_pages(&pool, &[build_mal_page_key(EntityType::Anime, "21")])
        .await
        .expect("only the asked page is read");

    assert_eq!(page_owners.len(), 1);
    assert_eq!(page_owners[0].entity_id, anime_id);
}

#[sqlx::test(migrations = "./migrations")]
async fn find_entities_by_pages_returns_each_owner_under_requested_page(pool: PgPool) {
    let first_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, first_id, &["21"]).await;
    let second_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, second_id, &["23"]).await;
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', '21')",
    )
    .bind(second_id)
    .execute(&pool)
    .await
    .expect("link the partial source");
    let [first_page, unowned_page, second_page] =
        ["21", "22", "23"].map(|address| build_mal_page_key(EntityType::Anime, address));

    let page_owners = find_entities_by_pages(
        &pool,
        &[
            second_page.clone(),
            unowned_page,
            first_page.clone(),
            second_page.clone(),
        ],
    )
    .await
    .expect("find the owners");

    assert_eq!(
        page_owners
            .into_iter()
            .map(|owner| (owner.page_key, owner.entity_id, owner.is_partial_source))
            .collect::<Vec<_>>(),
        [
            (first_page.clone(), first_id, false),
            (first_page, second_id, true),
            (second_page, second_id, false),
        ]
    );
}
