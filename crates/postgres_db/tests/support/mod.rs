//! Builders shared by the integration tests.
//!
//! Each test binary compiles this module on its own and uses only part of it.

#![allow(dead_code, reason = "each test binary uses only some of these helpers")]
#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

pub mod event_encoder;

use std::collections::{BTreeMap, BTreeSet};

use chrono::{NaiveDate, NaiveTime, Utc};
use echora_domain::{
    AnimeImageType, AnimeRating, AnimeRelationType, AnimeSeason, AnimeStatus, AnimeType,
    CompanyRole, EntityType, PageKey, Provider, SourceMaterialRelationType, SourceMaterialType,
};
use postgres_db::{
    AnimeBroadcast, AnimeCompany, AnimeContextualRank, AnimeDetailsInput, AnimeExternalSource,
    AnimeHiatus, AnimeImage, AnimeRelationInput, AnimeRelationsAndGraphInput,
    AnimeScheduleAndStatsInput, AnimeSourceMaterial, AnimeStatistics, AnimeStreamingSource,
    AnimeTheme, AnimeThemeSong, AnimeTitle, AnimeTrailer, CompanyXref, DefinedTerm, EpisodeRange,
    EpisodeReference, FetchOutcome, PageObservation, PageResponse, PageSource, SaveAnimeInput,
    SaveCharacterInput, SaveEpisodeInput, SourceMaterialXref, record_page_observation,
};
use sqlx::PgPool;
use tokio::task::JoinHandle;
use url::Url;
use uuid::Uuid;

#[allow(unused_imports, reason = "some test binaries save nothing")]
pub use event_encoder::TestEventEncoder;

/// Inserts a work that exists only as an ID, as the seed load creates it.
pub async fn insert_unmerged_anime(pool: &PgPool) -> Uuid {
    let anime_id = Uuid::now_v7();
    sqlx::query("INSERT INTO anime (id) VALUES ($1)")
        .bind(anime_id)
        .execute(pool)
        .await
        .expect("insert placeholder work");
    anime_id
}

/// Inserts a character that exists only as an ID and a name, as the character load creates it.
pub async fn insert_unmerged_character(pool: &PgPool, name: &str) -> Uuid {
    let character_id = Uuid::now_v7();
    sqlx::query("INSERT INTO character (id, name) VALUES ($1, $2)")
        .bind(character_id)
        .bind(name)
        .execute(pool)
        .await
        .expect("insert placeholder character");
    character_id
}

/// Links a character page to a character, storing the page first when it is new.
pub async fn link_character_page(pool: &PgPool, character_id: Uuid, provider: &str, address: &str) {
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ($1, 'character', $2)
         ON CONFLICT DO NOTHING",
    )
    .bind(provider)
    .bind(address)
    .execute(pool)
    .await
    .expect("store the character page");
    sqlx::query(
        "INSERT INTO character_source (character_id, provider, entity_type, address)
         VALUES ($1, $2, 'character', $3)",
    )
    .bind(character_id)
    .bind(provider)
    .bind(address)
    .execute(pool)
    .await
    .expect("link the character page");
}

/// Inserts an unmerged work with one unmerged episode, and links a MAL episode page to it.
///
/// Returns the work's and the episode's IDs.
pub async fn insert_episode_with_mal_page(
    pool: &PgPool,
    episode_number: i32,
    address: &str,
) -> (Uuid, Uuid) {
    let anime_id = insert_unmerged_anime(pool).await;
    let episode_id = Uuid::now_v7();
    sqlx::query("INSERT INTO episode (id, anime_id, episode_number) VALUES ($1, $2, $3)")
        .bind(episode_id)
        .bind(anime_id)
        .bind(episode_number)
        .execute(pool)
        .await
        .expect("insert placeholder episode");
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('mal', 'episode', $1) ON CONFLICT DO NOTHING",
    )
    .bind(address)
    .execute(pool)
    .await
    .expect("insert placeholder page");
    sqlx::query(
        "INSERT INTO episode_source (episode_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'episode', $2)",
    )
    .bind(episode_id)
    .bind(address)
    .execute(pool)
    .await
    .expect("link the page");
    (anime_id, episode_id)
}

/// Links MAL work pages, created when missing, to a work as its source pages.
pub async fn link_mal_anime_pages(pool: &PgPool, anime_id: Uuid, source_addresses: &[&str]) {
    for address in source_addresses {
        sqlx::query(
            "INSERT INTO provider_page (provider, entity_type, address)
             VALUES ('mal', 'anime', $1) ON CONFLICT DO NOTHING",
        )
        .bind(address)
        .execute(pool)
        .await
        .expect("insert page");
        sqlx::query(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', $2)",
        )
        .bind(anime_id)
        .bind(address)
        .execute(pool)
        .await
        .expect("link source page");
    }
}

/// Inserts an unmerged work, episode and character, each linked to its page of
/// [`build_linked_page_keys`], which is never fetched.
///
/// Returns the work's, the episode's and the character's IDs.
pub async fn insert_entities_with_mal_pages(pool: &PgPool) -> (Uuid, Uuid, Uuid) {
    let anime_id = insert_unmerged_anime(pool).await;
    link_mal_anime_pages(pool, anime_id, &["21"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(pool, 1, "21:1").await;
    let character_id = insert_unmerged_character(pool, "Luffy").await;
    link_character_page(pool, character_id, "mal", "40").await;
    (anime_id, episode_id, character_id)
}

pub fn build_linked_page_keys() -> [PageKey; 3] {
    [
        build_mal_page_key(EntityType::Anime, "21"),
        build_mal_page_key(EntityType::Episode, "21:1"),
        build_mal_page_key(EntityType::Character, "40"),
    ]
}

pub fn build_mal_page_key(entity_type: EntityType, address: &str) -> PageKey {
    PageKey::new(Provider::Mal, entity_type, address).expect("valid page key")
}

/// Stores a successful fetch of `page_key` with `body` as its only response, `main`.
pub async fn store_page_body(pool: &PgPool, page_key: &PageKey, body: Vec<u8>) {
    record_page_observation(
        pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body,
                }],
            },
        },
    )
    .await
    .expect("store the page");
}

/// Builds MAL's claim that a work relates as `relation_type` to the work page at `address`,
/// with the URL and title MAL gave for the page, if any.
pub fn build_mal_relation(
    relation_type: AnimeRelationType,
    address: &str,
    source: Option<&str>,
    title: Option<&str>,
) -> AnimeRelationInput {
    AnimeRelationInput {
        provider: Provider::Mal,
        relation_type,
        target_page_source: PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Anime, address)
                .expect("valid page key"),
            source: source.map(|url| Url::parse(url).expect("valid URL")),
            title: title.map(str::to_owned),
        },
    }
}

/// Builds a work's relations from `relations` alone, with no source material or company.
pub fn build_relations(relations: Vec<AnimeRelationInput>) -> AnimeRelationsAndGraphInput {
    AnimeRelationsAndGraphInput {
        relations,
        ..AnimeRelationsAndGraphInput::default()
    }
}

/// Builds the URL a merge chose for one MAL page.
pub fn build_mal_page_source(entity_type: EntityType, address: &str, source: &str) -> PageSource {
    PageSource {
        page_key: PageKey::new(Provider::Mal, entity_type, address).expect("valid page key"),
        source: Some(Url::parse(source).expect("valid URL")),
        title: None,
    }
}

/// Builds a valid episode save with no detail rows, for tests to fill in what they check.
pub fn build_episode_save(episode_id: Uuid, episode_number: i32, title: &str) -> SaveEpisodeInput {
    SaveEpisodeInput {
        episode_id,
        expected_version: 1,
        episode_number,
        season_number: None,
        title: title.to_owned(),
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
        merged_record_hash: format!("1:{title}-v1"),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
    }
}

/// Builds a valid character save with no detail rows, for tests to fill in what they check.
pub fn build_character_save(character_id: Uuid, name: &str) -> SaveCharacterInput {
    SaveCharacterInput {
        character_id,
        expected_version: 1,
        name: name.to_owned(),
        name_native: None,
        favorites: None,
        name_variations: Vec::new(),
        nicknames: Vec::new(),
        traits: Vec::new(),
        images: Vec::new(),
        attributes: BTreeMap::new(),
        spoiler_attributes: BTreeMap::new(),
        animeography: Vec::new(),
        mangaography: Vec::new(),
        merged_record_hash: format!("1:{name}-v1"),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
    }
}

/// Builds a valid work save with no detail rows, for tests to fill in what they check.
pub fn build_anime_save(
    anime_id: Uuid,
    expected_version: i64,
    merged_record_hash: &str,
    episodes: Vec<EpisodeReference>,
) -> SaveAnimeInput {
    SaveAnimeInput {
        anime_id,
        expected_version,
        title: "Placeholder Work".to_owned(),
        title_english: None,
        title_japanese: None,
        anime_type: AnimeType::Tv,
        status: AnimeStatus::Finished,
        rating: AnimeRating::Pg13,
        season: None,
        source_material: None,
        year: Some(2020),
        month: Some(1),
        episode_count: 12,
        duration_seconds: Some(1440),
        is_nsfw: Some(false),
        country_of_origin: Some("JP".to_owned()),
        aired_from: None,
        aired_to: None,
        score_weighted: None,
        score_mean: None,
        score_median: None,
        merged_record_hash: merged_record_hash.to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput::default(),
        schedule_and_stats: AnimeScheduleAndStatsInput::default(),
        relations_and_graph: AnimeRelationsAndGraphInput::default(),
        episodes,
    }
}

/// Reads each row of every table in `tables` as its physical location and last writer.
///
/// An update, or a delete and re-insert, gives a row a new `xmin` and usually a new `ctid`, so
/// two reads around a save show which rows the save wrote and which it left untouched.
pub async fn read_row_versions<'table>(
    pool: &PgPool,
    tables: &[&'table str],
) -> BTreeMap<&'table str, BTreeSet<String>> {
    let mut versions_by_table = BTreeMap::new();
    for table in tables {
        let row_versions: Vec<String> = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT ctid::text || '@' || xmin::text FROM {table}"
        )))
        .fetch_all(pool)
        .await
        .expect("read the row versions");
        versions_by_table.insert(*table, row_versions.into_iter().collect());
    }
    versions_by_table
}

/// Reads how many rows full scans and index scans have read from `table` so far.
pub async fn read_scan_counts(pool: &PgPool, table: &str) -> (i64, i64) {
    sqlx::query("SELECT pg_stat_force_next_flush()")
        .execute(pool)
        .await
        .expect("flush this session's statistics");
    sqlx::query_as(
        "SELECT seq_tup_read, COALESCE(idx_tup_fetch, 0)
         FROM pg_stat_user_tables WHERE relname = $1",
    )
    .bind(table)
    .fetch_one(pool)
    .await
    .expect("read scan counts")
}

/// Builds a genre, tag, demographic, content warning or trait as the merge sends it.
pub fn build_defined_term(key: &str, name: &str, provider_rank: i16) -> DefinedTerm {
    DefinedTerm {
        key: key.to_owned(),
        name: name.to_owned(),
        provider_rank,
    }
}

/// Builds work details with a value in every detail table.
pub fn build_full_anime_details() -> AnimeDetailsInput {
    AnimeDetailsInput {
        titles: vec![AnimeTitle {
            language: "en".to_owned(),
            title: "Cowboy Bebop".to_owned(),
        }],
        synonyms: vec!["Bebop".to_owned()],
        genres: vec![build_defined_term("action", "Action", 1)],
        tags: vec![build_defined_term("space", "Space", 2)],
        demographics: vec![build_defined_term("shounen", "Shounen", 1)],
        content_warnings: vec![build_defined_term("violence", "Violence", 2)],
        themes: vec![AnimeTheme {
            defined_term: build_defined_term("space", "Space", 1),
            description: Some("Outer space setting".to_owned()),
        }],
        images: vec![
            AnimeImage {
                image_type: AnimeImageType::Banner,
                url: "https://cdn.example/banner.jpg".to_owned(),
            },
            AnimeImage {
                image_type: AnimeImageType::Cover,
                url: "https://cdn.example/cover.jpg".to_owned(),
            },
        ],
    }
}

/// Builds a manga the work adapts, named by two providers, with an image.
pub fn build_full_source_material() -> AnimeSourceMaterial {
    AnimeSourceMaterial {
        relation_type: SourceMaterialRelationType::Adaptation,
        source_material_type: SourceMaterialType::Koma4,
        title: "Cowboy Bebop Manga".to_owned(),
        title_english: Some("Cowboy Bebop (Manga)".to_owned()),
        title_japanese: None,
        status: Some(AnimeStatus::Finished),
        score: Some(7.5),
        chapters: Some(20),
        volumes: Some(3),
        images: vec!["https://cdn.example/manga.jpg".to_owned()],
        xrefs: vec![
            SourceMaterialXref {
                provider: Provider::AniList,
                external_id: "30100".to_owned(),
                url: "https://anilist.co/manga/30100".to_owned(),
            },
            SourceMaterialXref {
                provider: Provider::Mal,
                external_id: "100".to_owned(),
                url: "https://myanimelist.net/manga/100".to_owned(),
            },
        ],
    }
}

/// Builds a studio that is also a producer of the work.
pub fn build_full_company() -> AnimeCompany {
    AnimeCompany {
        name: "Sunrise".to_owned(),
        description: Some("Studio".to_owned()),
        roles: vec![CompanyRole::Producer, CompanyRole::Studio],
        xrefs: vec![CompanyXref {
            provider: Provider::Mal,
            url: "https://myanimelist.net/anime/producer/14".to_owned(),
        }],
    }
}

/// Builds two openings, one with two episode ranges and one with none, out of the merge's order.
pub fn build_opening_themes() -> Vec<AnimeThemeSong> {
    vec![
        AnimeThemeSong {
            title: "Tank! (TV edit)".to_owned(),
            artist: None,
            episode_ranges: Vec::new(),
        },
        AnimeThemeSong {
            title: "Tank!".to_owned(),
            artist: Some("The Seatbelts".to_owned()),
            episode_ranges: vec![
                EpisodeRange {
                    range_start: 1,
                    range_end: Some(12),
                },
                EpisodeRange {
                    range_start: 14,
                    range_end: Some(26),
                },
            ],
        },
    ]
}

/// Builds songs, three trailers, three links, two streaming sources, statistics with three
/// rankings, a broadcast slot and a hiatus, with every list but the endings out of the merge's
/// order.
#[expect(
    clippy::too_many_lines,
    reason = "one value in every schedule and statistics table, listed in full"
)]
pub fn build_full_schedule_and_stats() -> AnimeScheduleAndStatsInput {
    AnimeScheduleAndStatsInput {
        opening_themes: build_opening_themes(),
        ending_themes: vec![AnimeThemeSong {
            title: "The Real Folk Blues".to_owned(),
            artist: None,
            episode_ranges: vec![EpisodeRange {
                range_start: 1,
                range_end: None,
            }],
        }],
        trailers: vec![
            AnimeTrailer {
                source: "https://youtube.com/watch?v=1".to_owned(),
                title: Some("PV".to_owned()),
                thumbnail_source: None,
            },
            AnimeTrailer {
                source: "https://youtube.com/watch?v=b2".to_owned(),
                title: None,
                thumbnail_source: None,
            },
            AnimeTrailer {
                source: "https://youtube.com/watch?v=Z9".to_owned(),
                title: None,
                thumbnail_source: None,
            },
        ],
        external_sources: vec![
            AnimeExternalSource {
                source: "https://cowboy-bebop.net".to_owned(),
                platform: "Official".to_owned(),
                label: Some("Official Site".to_owned()),
                language: Some("ja".to_owned()),
            },
            AnimeExternalSource {
                source: "https://web.archive.org/cowboy-bebop.net".to_owned(),
                platform: "archive".to_owned(),
                label: None,
                language: None,
            },
            AnimeExternalSource {
                source: "https://animenewsnetwork.com/cowboy-bebop".to_owned(),
                platform: "ANN".to_owned(),
                label: None,
                language: Some("en".to_owned()),
            },
        ],
        streaming_sources: vec![
            AnimeStreamingSource {
                platform: "Netflix".to_owned(),
                source: "https://netflix.com/cb".to_owned(),
                region: None,
                is_free: None,
                is_premium_required: None,
                has_dub: None,
                subtitle_languages: Vec::new(),
            },
            AnimeStreamingSource {
                platform: "Crunchyroll".to_owned(),
                source: "https://crunchyroll.com/cb".to_owned(),
                region: Some("US".to_owned()),
                is_free: Some(false),
                is_premium_required: Some(true),
                has_dub: Some(true),
                subtitle_languages: vec!["de".to_owned(), "en".to_owned()],
            },
        ],
        statistics: vec![AnimeStatistics {
            provider: Provider::Mal,
            score: Some(8.75),
            scored_by: Some(1000),
            members: Some(5000),
            favorites: Some(500),
            rank: Some(40),
            popularity: Some(45),
            contextual_ranks: vec![
                AnimeContextualRank {
                    context: "highest rated".to_owned(),
                    rank: 4,
                    is_all_time: Some(false),
                    format: Some("TV".to_owned()),
                    season: None,
                    year: Some(1998),
                },
                AnimeContextualRank {
                    context: "highest rated".to_owned(),
                    rank: 1,
                    is_all_time: Some(false),
                    format: Some("TV".to_owned()),
                    season: Some(AnimeSeason::Spring),
                    year: Some(1998),
                },
                AnimeContextualRank {
                    context: "highest rated".to_owned(),
                    rank: 4,
                    is_all_time: Some(false),
                    format: None,
                    season: None,
                    year: Some(1998),
                },
            ],
        }],
        broadcast: Some(AnimeBroadcast {
            weekday: Some(5),
            timezone: Some("Asia/Tokyo".to_owned()),
            jp_time: NaiveTime::from_hms_opt(1, 0, 0),
            sub_time: None,
            dub_time: None,
            sub_delay_days: None,
            dub_delay_days: None,
            premiere_jp: None,
            premiere_sub: None,
            premiere_dub: None,
            next_episode_at: None,
            next_episode_number: None,
        }),
        hiatus: Some(AnimeHiatus {
            reason: Some("Recap week".to_owned()),
            hiatus_from: NaiveDate::from_ymd_opt(1998, 6, 1),
            hiatus_until: NaiveDate::from_ymd_opt(1998, 6, 8),
        }),
    }
}

/// Makes every transaction that updates a row of `entity_table` fail when it commits.
///
/// The check waits for the commit, so all statements of the transaction, its outbox event
/// included, have run by the time it fails.
pub async fn refuse_commits_after_update(pool: &PgPool, entity_table: &str) {
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "CREATE FUNCTION refuse_commit() RETURNS trigger LANGUAGE plpgsql
         AS $$ BEGIN RAISE EXCEPTION 'refused at commit'; END $$;
         CREATE CONSTRAINT TRIGGER refuse_commit AFTER UPDATE ON {entity_table}
         DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION refuse_commit();"
    )))
    .execute(pool)
    .await
    .expect("make commits fail");
}

/// Counts the outbox events of one work, episode or character.
pub async fn count_outbox_events(pool: &PgPool, entity_id: Uuid) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM outbox WHERE entity_id = $1")
        .bind(entity_id)
        .fetch_one(pool)
        .await
        .expect("count outbox events")
}

/// Waits until `running_save` is blocked on an advisory lock in this test's database.
///
/// Fails at once when the save ends without waiting.
pub async fn wait_until_save_awaits_page_lock<SaveOutcome>(
    pool: &PgPool,
    running_save: &JoinHandle<SaveOutcome>,
) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let is_save_waiting: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                     SELECT 1 FROM pg_locks page_lock
                     JOIN pg_database database ON database.oid = page_lock.database
                     WHERE database.datname = current_database()
                       AND page_lock.locktype = 'advisory'
                       AND NOT page_lock.granted
                 )",
            )
            .fetch_one(pool)
            .await
            .expect("read waiting locks");
            if is_save_waiting {
                break;
            }
            assert!(
                !running_save.is_finished(),
                "the save ended without waiting for the page lock"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("a save waits for the page lock");
}
