//! Integration tests for episode loads, saves and aired notifications against PostgreSQL.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use chrono::{DateTime, Duration, Utc};
use echora_domain::{AnimeStatus, CharacterRole, EntityType, PageKey, Provider};
use postgres_db::{
    AnimeTitleInput, EpisodeCharacterInput, EpisodeListEntry, EpisodeReference,
    EpisodeStreamingInput, EpisodeTitleInput, PageSource, SaveEpisodeInput, delete_episode,
    list_upcoming_episodes, load_anime, load_episode, mark_episode_aired, save_anime, save_episode,
};
use sqlx::PgPool;
use tracing_test::traced_test;
use url::Url;
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, count_outbox_events, insert_episode_with_mal_page,
    insert_unmerged_anime, read_row_versions, refuse_commits_after_update,
};

fn build_episode_reference(episode_id: Uuid, episode_number: i32) -> EpisodeReference {
    EpisodeReference {
        episode_id,
        episode_number,
        title: format!("Placeholder episode {episode_number}"),
        page_sources: Vec::new(),
        list_entries: Vec::new(),
    }
}

fn build_episode_save(
    episode_id: Uuid,
    expected_version: i64,
    merged_record_hash: &str,
) -> SaveEpisodeInput {
    SaveEpisodeInput {
        episode_id,
        expected_version,
        episode_number: 1,
        season_number: None,
        title: "Placeholder episode 1".to_owned(),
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
        merged_record_hash: merged_record_hash.to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
    }
}

async fn create_listed_episode(
    pool: &PgPool,
    episode_reference: EpisodeReference,
) -> Result<Uuid, postgres_db::Error> {
    let anime_id = insert_unmerged_anime(pool).await;
    let episode_id = episode_reference.episode_id;
    save_anime(
        pool,
        &build_anime_save(anime_id, 1, "work-v1", vec![episode_reference]),
        &TestEventEncoder,
    )
    .await?;
    Ok(episode_id)
}

async fn count_episode_rows(pool: &PgPool, table: &str, episode_id: Uuid) -> i64 {
    sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
        "SELECT COUNT(*) FROM {table} WHERE episode_id = $1"
    )))
    .bind(episode_id)
    .fetch_one(pool)
    .await
    .unwrap_or(-1)
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_new_episode_id_for_listed_number_returns_unique_violation(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let first_episode_id = Uuid::now_v7();
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            1,
            "work-v1",
            vec![build_episode_reference(first_episode_id, 5)],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("first save creates episode 5");

    let renamed_episode_save = build_anime_save(
        anime_id,
        2,
        "work-v2",
        vec![build_episode_reference(Uuid::now_v7(), 5)],
    );
    let save_error = save_anime(&pool, &renamed_episode_save, &TestEventEncoder)
        .await
        .expect_err("second episode 5 must be refused");

    assert!(save_error.is_unique_violation());
    let stored_version: i64 = sqlx::query_scalar("SELECT version FROM anime WHERE id = $1")
        .bind(anime_id)
        .fetch_one(&pool)
        .await
        .expect("read work version");
    assert_eq!(stored_version, 2);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_score_rounding_to_one_thousand_returns_invalid_argument(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("work save creates the episode");
    let mut episode_save = build_episode_save(episode_id, 1, "episode-v1");
    episode_save.score = Some(999.996);

    let save_error = save_episode(&pool, &episode_save, &TestEventEncoder)
        .await
        .expect_err("score that rounds to 1000.00 must be refused");

    assert!(save_error.is_invalid_argument());
}

#[sqlx::test(migrations = "./migrations")]
async fn load_episode_never_fetched_page_returns_no_pages(pool: PgPool) {
    let mut episode_reference = build_episode_reference(Uuid::now_v7(), 1);
    episode_reference.page_sources = vec![PageSource {
        page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:1").expect("valid page key"),
        source: None,
        title: None,
    }];
    let episode_id = create_listed_episode(&pool, episode_reference)
        .await
        .expect("work save creates the episode");

    let loaded_episode = load_episode(&pool, episode_id)
        .await
        .expect("load the new episode");

    assert_eq!(loaded_episode.source_pages, Vec::new());
    assert_eq!(
        count_episode_rows(&pool, "episode_source", episode_id).await,
        1
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_episode_pages_from_two_providers_links_both(pool: PgPool) {
    let mut episode_reference = build_episode_reference(Uuid::now_v7(), 1);
    episode_reference.page_sources = vec![
        PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:1")
                .expect("valid page key"),
            source: None,
            title: None,
        },
        PageSource {
            page_key: PageKey::new(Provider::AniDb, EntityType::Episode, "1")
                .expect("valid page key"),
            source: None,
            title: None,
        },
    ];

    let episode_id = create_listed_episode(&pool, episode_reference)
        .await
        .expect("work save creates the episode");

    let linked_providers: Vec<String> = sqlx::query_scalar(
        "SELECT provider FROM episode_source WHERE episode_id = $1 ORDER BY provider",
    )
    .bind(episode_id)
    .fetch_all(&pool)
    .await
    .expect("read linked pages");
    assert_eq!(linked_providers, vec!["anidb".to_owned(), "mal".to_owned()]);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_title_language_not_in_canonical_form_is_refused_and_writes_nothing(
    pool: PgPool,
) {
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "21:1").await;
    let mut episode_save = build_episode_save(episode_id, 1, "episode-v1");
    episode_save.titles = vec![EpisodeTitleInput {
        language: "ja_JP".to_owned(),
        title: "アステロイド・ブルース".to_owned(),
    }];

    let error = save_episode(&pool, &episode_save, &TestEventEncoder)
        .await
        .expect_err("a non-canonical episode title language must be refused");

    assert!(error.is_invalid_argument(), "{error}");
    assert!(error.to_string().contains("language_code"), "{error}");
    let stored_titles: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM episode_title")
        .fetch_one(&pool)
        .await
        .expect("count episode titles");
    assert_eq!(stored_titles, 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_empty_lists_removes_previous_rows(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("work save creates the episode");
    let mut filled_save = build_episode_save(episode_id, 1, "episode-v1");
    filled_save.titles = vec![EpisodeTitleInput {
        language: "en".to_owned(),
        title: "Placeholder".to_owned(),
    }];
    filled_save.images = vec!["https://example.com/placeholder.jpg".to_owned()];
    filled_save.streaming = vec![EpisodeStreamingInput {
        platform: "crunchyroll".to_owned(),
        source: "https://example.com/watch/1".to_owned(),
    }];
    filled_save.characters = vec![EpisodeCharacterInput {
        character_page_source: PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Character, "1")
                .expect("valid page key"),
            source: Some(Url::parse("https://myanimelist.net/character/1").expect("valid URL")),
            title: None,
        },
        role: CharacterRole::Main,
    }];
    save_episode(&pool, &filled_save, &TestEventEncoder)
        .await
        .expect("first merge stores the lists");
    let stored_platform: String = sqlx::query_scalar(
        "SELECT platform FROM external_source WHERE source = 'https://example.com/watch/1'",
    )
    .fetch_one(&pool)
    .await
    .expect("the streaming URL is stored once with its platform");
    assert_eq!(stored_platform, "crunchyroll");
    let stored_languages: Vec<String> =
        sqlx::query_scalar("SELECT language FROM episode_title WHERE episode_id = $1")
            .bind(episode_id)
            .fetch_all(&pool)
            .await
            .expect("read the language codes");
    assert_eq!(stored_languages, vec!["en".to_owned()]);
    sqlx::query("UPDATE episode SET synopsis = $1, spoilers = $2 WHERE id = $3")
        .bind("Luffy meets Coby aboard Alvida's ship.")
        .bind("Alvida is launched over the horizon.")
        .bind(episode_id)
        .execute(&pool)
        .await
        .expect("set episode AI-only fields");

    save_episode(
        &pool,
        &build_episode_save(episode_id, 2, "episode-v2"),
        &TestEventEncoder,
    )
    .await
    .expect("second merge clears the lists");

    for table in [
        "episode_title",
        "episode_image",
        "episode_streaming",
        "episode_character",
    ] {
        assert_eq!(
            count_episode_rows(&pool, table, episode_id).await,
            0,
            "{table}"
        );
    }
    let visible_episode = postgres_db::read_visible_episode(&pool, episode_id)
        .await
        .expect("read visible episode after second save");
    assert_eq!(
        visible_episode.synopsis.as_deref(),
        Some("Luffy meets Coby aboard Alvida's ship.")
    );
    assert_eq!(
        visible_episode.spoilers.as_deref(),
        Some("Alvida is launched over the horizon.")
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn mark_episode_aired_missing_episode_returns_not_found(pool: PgPool) {
    let mark_error = mark_episode_aired(&pool, Uuid::now_v7(), None, &TestEventEncoder)
        .await
        .expect_err("missing episode must be refused");

    assert!(mark_error.is_not_found());
}

#[sqlx::test(migrations = "./migrations")]
async fn mark_episode_aired_deleted_anime_returns_not_found(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("work save creates the episode");
    sqlx::query(
        "UPDATE anime SET deleted_at = now()
         WHERE id = (SELECT anime_id FROM episode WHERE id = $1)",
    )
    .bind(episode_id)
    .execute(&pool)
    .await
    .expect("delete the work");

    let mark_error = mark_episode_aired(&pool, episode_id, None, &TestEventEncoder)
        .await
        .expect_err("episode of a deleted work must be refused");

    assert!(mark_error.is_not_found());
}

#[sqlx::test(migrations = "./migrations")]
#[traced_test]
async fn save_episode_first_merge_logs_saved_event(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("work save creates the episode");

    save_episode(
        &pool,
        &build_episode_save(episode_id, 1, "episode-v1"),
        &TestEventEncoder,
    )
    .await
    .expect("first merge saves the episode");

    let episode_marker = format!("episode.id={episode_id}");
    logs_assert(|log_lines: &[&str]| {
        log_lines
            .iter()
            .find(|log_line| {
                log_line.contains(&episode_marker)
                    && log_line.contains("saved episode")
                    && log_line.contains("episode.version=2")
                    && log_line.contains("outbox.subject=\"episode.created\"")
            })
            .map(|_| ())
            .ok_or_else(|| format!("no saved-episode line for {episode_marker}"))
    });
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_missing_title_stores_none_until_merge_finds_one(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("work save creates the episode");
    let mut untitled_save = build_episode_save(episode_id, 1, "episode-v1");
    untitled_save.title = "  ".to_owned();

    save_episode(&pool, &untitled_save, &TestEventEncoder)
        .await
        .expect("an untitled episode saves");
    let untitled_title: Option<String> =
        sqlx::query_scalar("SELECT title FROM episode WHERE id = $1")
            .bind(episode_id)
            .fetch_one(&pool)
            .await
            .expect("read the title");
    save_episode(
        &pool,
        &build_episode_save(episode_id, 2, "episode-v2"),
        &TestEventEncoder,
    )
    .await
    .expect("a later merge adds the title");
    let later_title: Option<String> = sqlx::query_scalar("SELECT title FROM episode WHERE id = $1")
        .bind(episode_id)
        .fetch_one(&pool)
        .await
        .expect("read the title");

    assert_eq!(untitled_title, None);
    assert_eq!(later_title.as_deref(), Some("Placeholder episode 1"));
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_timestamps_share_transaction_time(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("the work creates the episode");
    save_episode(
        &pool,
        &build_episode_save(episode_id, 1, "episode-v1"),
        &TestEventEncoder,
    )
    .await
    .expect("the episode saves");

    let (episode_updated_at, episode_merged_at, event_created_at): (
        chrono::DateTime<chrono::Utc>,
        Option<chrono::DateTime<chrono::Utc>>,
        chrono::DateTime<chrono::Utc>,
    ) = sqlx::query_as(
        "SELECT e.updated_at, e.merged_at, o.created_at
         FROM episode e
         JOIN outbox o ON o.entity_id = e.id AND o.subject = 'episode.created'
         WHERE e.id = $1",
    )
    .bind(episode_id)
    .fetch_one(&pool)
    .await
    .expect("read the save's timestamps");

    assert_eq!(episode_merged_at, Some(episode_updated_at));
    assert_eq!(event_created_at, episode_updated_at);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_unchanged_hash_from_newer_merge_records_merge_version(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("the work creates the episode");
    save_episode(
        &pool,
        &build_episode_save(episode_id, 1, "episode-v1"),
        &TestEventEncoder,
    )
    .await
    .expect("the first merge saves");
    let mut newer_merge_save = build_episode_save(episode_id, 2, "episode-v1");
    newer_merge_save.merge_version = 2;

    let save_outcome = save_episode(&pool, &newer_merge_save, &TestEventEncoder)
        .await
        .expect("the unchanged save succeeds");
    let (stored_version, stored_merge_version, event_count): (i64, Option<i32>, i64) =
        sqlx::query_as(
            "SELECT e.version, e.merge_version,
                    (SELECT COUNT(*) FROM outbox o WHERE o.entity_id = e.id)
             FROM episode e WHERE e.id = $1",
        )
        .bind(episode_id)
        .fetch_one(&pool)
        .await
        .expect("read the episode");

    assert!(!save_outcome.has_changed);
    assert_eq!(stored_version, 2);
    assert_eq!(stored_merge_version, Some(2));
    assert_eq!(event_count, 1);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_number_other_than_listed_number_returns_invalid_argument(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let first_episode_id = Uuid::now_v7();
    let second_episode_id = Uuid::now_v7();
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            1,
            "work-v1",
            vec![
                build_episode_reference(first_episode_id, 1),
                build_episode_reference(second_episode_id, 2),
            ],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("the work creates both episodes");

    for other_number in [1, 0, 3] {
        let mut renumbered_save = build_episode_save(second_episode_id, 1, "episode-v1");
        renumbered_save.episode_number = other_number;

        let save_error = save_episode(&pool, &renumbered_save, &TestEventEncoder)
            .await
            .expect_err("the work's list owns the number");

        assert!(save_error.is_invalid_argument(), "number {other_number}");
    }
    let stored_number: i32 = sqlx::query_scalar("SELECT episode_number FROM episode WHERE id = $1")
        .bind(second_episode_id)
        .fetch_one(&pool)
        .await
        .expect("read the episode number");
    assert_eq!(stored_number, 2);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_deleted_episode_returns_not_found(pool: PgPool) {
    let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
        .await
        .expect("the work creates the episode");
    delete_episode(&pool, episode_id, 1, None, &TestEventEncoder)
        .await
        .expect("delete the episode");

    let save_error = save_episode(
        &pool,
        &build_episode_save(episode_id, 2, "episode-v1"),
        &TestEventEncoder,
    )
    .await
    .expect_err("a deleted episode cannot be saved");

    assert!(save_error.is_not_found());
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_and_save_episode_sharing_new_language_at_once_both_succeed(pool: PgPool) {
    for attempt in 0..20 {
        let new_language = format!("x-shared{attempt}");
        let anime_id = insert_unmerged_anime(&pool).await;
        let episode_id = Uuid::now_v7();
        save_anime(
            &pool,
            &build_anime_save(
                anime_id,
                1,
                "work-v1",
                vec![build_episode_reference(episode_id, 1)],
            ),
            &TestEventEncoder,
        )
        .await
        .unwrap_or_else(|error| panic!("attempt {attempt}: first work save: {error}"));

        let mut changed_reference = build_episode_reference(episode_id, 1);
        changed_reference.list_entries = vec![EpisodeListEntry {
            provider: Provider::Mal,
            title: Some(format!("Listed title {attempt}")),
            aired_at: None,
            duration_seconds: None,
            is_filler: None,
            is_recap: None,
        }];
        let mut anime_save = build_anime_save(anime_id, 2, "work-v2", vec![changed_reference]);
        anime_save.details.titles = vec![AnimeTitleInput {
            language: new_language.clone(),
            title: "Work title".to_owned(),
        }];
        let mut episode_save = build_episode_save(episode_id, 1, "episode-v1");
        episode_save.titles = vec![EpisodeTitleInput {
            language: new_language,
            title: "Episode title".to_owned(),
        }];

        let (anime_outcome, episode_outcome) = tokio::join!(
            save_anime(&pool, &anime_save, &TestEventEncoder),
            save_episode(&pool, &episode_save, &TestEventEncoder)
        );

        anime_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: work save: {error}"));
        if let Err(episode_error) = episode_outcome {
            assert!(
                episode_error.is_version_conflict(),
                "attempt {attempt}: episode save failed with {episode_error}"
            );
        }
    }
}

async fn read_episode_page_source(pool: &PgPool, address: &str) -> Option<String> {
    sqlx::query_scalar(
        "SELECT source FROM provider_page
         WHERE provider = 'mal' AND entity_type = 'episode' AND address = $1",
    )
    .bind(address)
    .fetch_one(pool)
    .await
    .expect("read the episode page URL")
}

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_stored_episode_page_url_not_url_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut episode_reference = build_episode_reference(Uuid::now_v7(), 1);
    episode_reference.page_sources = vec![PageSource {
        page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:1").expect("valid page key"),
        source: Some(
            Url::parse("https://myanimelist.net/anime/21/One_Piece/episode/1").expect("valid URL"),
        ),
        title: None,
    }];
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", vec![episode_reference]),
        &TestEventEncoder,
    )
    .await
    .expect("the work lists the episode");
    sqlx::query(
        "UPDATE provider_page SET source = 'not a url'
         WHERE provider = 'mal' AND entity_type = 'episode' AND address = '21:1'",
    )
    .execute(&pool)
    .await
    .expect("corrupt the stored episode page URL");

    let load_error = load_anime(&pool, anime_id)
        .await
        .expect_err("a stored URL that is not a URL fails the load");

    assert!(load_error.is_corrupt_data());
    assert!(
        load_error
            .to_string()
            .contains("URL \"not a url\" of page mal:episode:21:1")
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_listed_episode_page_url_waits_for_episode_url(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let episode_id = Uuid::now_v7();
    let listed_page = |source: &str| PageSource {
        page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:1").expect("valid page key"),
        source: Some(Url::parse(source).expect("valid URL")),
        title: None,
    };
    let mut episode_reference = build_episode_reference(episode_id, 1);
    episode_reference.page_sources = vec![listed_page(
        "https://myanimelist.net/anime/21/One_Piece/episode/1",
    )];
    let first_work_save = save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", vec![episode_reference.clone()]),
        &TestEventEncoder,
    )
    .await
    .expect("the work lists the episode");

    assert_eq!(
        read_episode_page_source(&pool, "21:1").await.as_deref(),
        Some("https://myanimelist.net/anime/21/One_Piece/episode/1")
    );
    let known_episodes = load_anime(&pool, anime_id)
        .await
        .expect("load the work")
        .known_episodes;
    assert_eq!(
        known_episodes[0].page_sources,
        episode_reference.page_sources
    );

    let mut episode_save = build_episode_save(episode_id, 1, "episode-v1");
    episode_save.page_sources = vec![listed_page(
        "https://myanimelist.net/anime/21/One_Piece_Renamed/episode/1",
    )];
    save_episode(&pool, &episode_save, &TestEventEncoder)
        .await
        .expect("the episode's merge chooses its URL");
    episode_reference.page_sources = vec![listed_page(
        "https://myanimelist.net/anime/21/Old_List_Slug/episode/1",
    )];
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            first_work_save.version,
            "work-v2",
            vec![episode_reference],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("the work lists the episode again");

    assert_eq!(
        read_episode_page_source(&pool, "21:1").await.as_deref(),
        Some("https://myanimelist.net/anime/21/One_Piece_Renamed/episode/1")
    );
}

/// One stored episode as its ID, its number and its pages in provider order.
type StoredEpisode = (Uuid, i32, Vec<String>);

/// Builds a reference that lists `pages`, each a provider and an address.
fn build_paged_reference(
    episode_id: Uuid,
    episode_number: i32,
    pages: &[(Provider, &str)],
) -> EpisodeReference {
    let mut episode_reference = build_episode_reference(episode_id, episode_number);
    episode_reference.page_sources = pages
        .iter()
        .map(|&(provider, address)| PageSource {
            page_key: PageKey::new(provider, EntityType::Episode, address).expect("valid page key"),
            source: None,
            title: None,
        })
        .collect();
    episode_reference
}

async fn read_undeleted_episodes(pool: &PgPool, anime_id: Uuid) -> Vec<StoredEpisode> {
    sqlx::query_as(
        "SELECT e.id, e.episode_number,
                COALESCE(array_agg(s.provider || ' ' || s.address ORDER BY s.provider)
                         FILTER (WHERE s.address IS NOT NULL), '{}')
         FROM episode e
         LEFT JOIN episode_source s ON s.episode_id = e.id
         WHERE e.anime_id = $1 AND e.deleted_at IS NULL
         GROUP BY e.id
         ORDER BY e.episode_number",
    )
    .bind(anime_id)
    .fetch_all(pool)
    .await
    .expect("read the work's episodes")
}

/// Saves a work's first list, then its next one, and returns the second save's answer.
async fn save_two_episode_lists(
    pool: &PgPool,
    anime_id: Uuid,
    first_list: Vec<EpisodeReference>,
    next_list: Vec<EpisodeReference>,
) -> Result<postgres_db::SaveAnimeOutcome, postgres_db::Error> {
    save_anime(
        pool,
        &build_anime_save(anime_id, 1, "1:work-v1", first_list),
        &TestEventEncoder,
    )
    .await?;
    save_anime(
        pool,
        &build_anime_save(anime_id, 2, "1:work-v2", next_list),
        &TestEventEncoder,
    )
    .await
}

/// Providers that key an episode page by their own ID, which stays when the number shifts.
const OWN_ID_PROVIDERS: [Provider; 2] = [Provider::AniDb, Provider::Kitsu];

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_episode_added_at_front_shifts_pages_between_matched_episodes(pool: PgPool) {
    for (mal_anime_id, provider) in (21..).zip(OWN_ID_PROVIDERS) {
        let anime_id = insert_unmerged_anime(&pool).await;
        let [first, second, added] = [(); 3].map(|()| Uuid::now_v7());
        let mal = |number: i32| format!("{mal_anime_id}:{number}");
        let pages = [101, 102, 100].map(|page_id| format!("{page_id}"));

        save_two_episode_lists(
            &pool,
            anime_id,
            vec![
                build_paged_reference(first, 1, &[(provider, &pages[0]), (Provider::Mal, &mal(1))]),
                build_paged_reference(
                    second,
                    2,
                    &[(provider, &pages[1]), (Provider::Mal, &mal(2))],
                ),
            ],
            vec![
                build_paged_reference(first, 1, &[(provider, &pages[2]), (Provider::Mal, &mal(1))]),
                build_paged_reference(
                    second,
                    2,
                    &[(provider, &pages[0]), (Provider::Mal, &mal(2))],
                ),
                build_paged_reference(added, 3, &[(provider, &pages[1])]),
            ],
        )
        .await
        .expect("shifted pages are saved");

        assert_eq!(
            read_undeleted_episodes(&pool, anime_id).await,
            vec![
                (
                    first,
                    1,
                    vec![format!("{provider} 100"), format!("mal {mal_anime_id}:1")]
                ),
                (
                    second,
                    2,
                    vec![format!("{provider} 101"), format!("mal {mal_anime_id}:2")]
                ),
                (added, 3, vec![format!("{provider} 102")]),
            ]
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_episode_added_at_front_renumbers_episodes_behind_it(pool: PgPool) {
    for provider in OWN_ID_PROVIDERS {
        let anime_id = insert_unmerged_anime(&pool).await;
        let [first, second, added] = [(); 3].map(|()| Uuid::now_v7());

        let save_outcome = save_two_episode_lists(
            &pool,
            anime_id,
            vec![
                build_paged_reference(first, 1, &[(provider, "101")]),
                build_paged_reference(second, 2, &[(provider, "102")]),
            ],
            vec![
                build_paged_reference(added, 1, &[(provider, "100")]),
                build_paged_reference(first, 2, &[(provider, "101")]),
                build_paged_reference(second, 3, &[(provider, "102")]),
            ],
        )
        .await
        .expect("renumbered episodes are saved");

        assert_eq!(
            read_undeleted_episodes(&pool, anime_id).await,
            vec![
                (added, 1, vec![format!("{provider} 100")]),
                (first, 2, vec![format!("{provider} 101")]),
                (second, 3, vec![format!("{provider} 102")]),
            ]
        );
        assert_eq!(save_outcome.created_episode_ids, vec![added]);
        assert_eq!(save_outcome.updated_episode_ids, vec![first, second]);
        let first_version: i64 = sqlx::query_scalar("SELECT version FROM episode WHERE id = $1")
            .bind(first)
            .fetch_one(&pool)
            .await
            .expect("read the renumbered episode");
        assert_eq!(first_version, 2);
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_first_episode_dropped_moves_numbers_and_every_page(pool: PgPool) {
    for (mal_anime_id, provider) in (21..).zip(OWN_ID_PROVIDERS) {
        let anime_id = insert_unmerged_anime(&pool).await;
        let [first, second, added] = [(); 3].map(|()| Uuid::now_v7());
        let mal = |number: i32| format!("{mal_anime_id}:{number}");

        save_two_episode_lists(
            &pool,
            anime_id,
            vec![
                build_paged_reference(first, 1, &[(provider, "101"), (Provider::Mal, &mal(1))]),
                build_paged_reference(second, 2, &[(provider, "102"), (Provider::Mal, &mal(2))]),
            ],
            vec![
                build_paged_reference(second, 1, &[(provider, "102"), (Provider::Mal, &mal(1))]),
                build_paged_reference(added, 2, &[(Provider::Mal, &mal(2))]),
            ],
        )
        .await
        .expect("a dropped first episode is saved");

        assert_eq!(
            read_undeleted_episodes(&pool, anime_id).await,
            vec![
                (
                    second,
                    1,
                    vec![format!("{provider} 102"), format!("mal {mal_anime_id}:1")]
                ),
                (added, 2, vec![format!("mal {mal_anime_id}:2")]),
            ]
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_episode_whose_number_is_taken_returns_with_its_correction(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let [first, second] = [(); 2].map(|()| Uuid::now_v7());
    let first_list = vec![
        build_paged_reference(first, 1, &[(Provider::Kitsu, "101")]),
        build_paged_reference(second, 2, &[(Provider::Kitsu, "102")]),
    ];
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "1:work-v1", first_list.clone()),
        &TestEventEncoder,
    )
    .await
    .expect("save the first list");
    sqlx::query(
        "INSERT INTO episode_field_correction
             (episode_id, field_name, value_message, value, approved_by)
         VALUES ($1, 'title', 'google.protobuf.StringValue', '\\x00', 'reviewer')",
    )
    .bind(first)
    .execute(&pool)
    .await
    .expect("store a correction");

    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            2,
            "1:work-v2",
            vec![build_paged_reference(
                second,
                1,
                &[(Provider::Kitsu, "102")],
            )],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("save the list without its first episode");
    assert_eq!(
        read_undeleted_episodes(&pool, anime_id).await,
        vec![(second, 1, vec!["kitsu 102".to_owned()])]
    );
    assert_eq!(
        count_episode_rows(&pool, "episode_field_correction", first).await,
        1
    );

    save_anime(
        &pool,
        &build_anime_save(anime_id, 3, "1:work-v3", first_list),
        &TestEventEncoder,
    )
    .await
    .expect("save the first list again");
    assert_eq!(
        read_undeleted_episodes(&pool, anime_id).await,
        vec![
            (first, 1, vec!["kitsu 101".to_owned()]),
            (second, 2, vec!["kitsu 102".to_owned()]),
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_unlisted_episode_keeps_number_nobody_takes(pool: PgPool) {
    for (provider, first_address, second_address) in [
        (Provider::AniDb, "201", "202"),
        (Provider::Kitsu, "201", "202"),
        (Provider::Mal, "201:1", "201:2"),
    ] {
        let anime_id = insert_unmerged_anime(&pool).await;
        let [first, second] = [(); 2].map(|()| Uuid::now_v7());
        let first_reference = build_paged_reference(first, 1, &[(provider, first_address)]);

        save_two_episode_lists(
            &pool,
            anime_id,
            vec![
                first_reference.clone(),
                build_paged_reference(second, 2, &[(provider, second_address)]),
            ],
            vec![first_reference],
        )
        .await
        .expect("save a list with one episode fewer");

        assert_eq!(
            read_undeleted_episodes(&pool, anime_id).await,
            vec![
                (first, 1, vec![format!("{provider} {first_address}")]),
                (second, 2, vec![format!("{provider} {second_address}")]),
            ]
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_unlisted_anisearch_episode_without_page_keeps_number(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let [first, second] = [(); 2].map(|()| Uuid::now_v7());
    let [first_reference, second_reference] = [(first, 1), (second, 2)].map(|(id, number)| {
        let mut episode_reference = build_episode_reference(id, number);
        episode_reference.list_entries = vec![EpisodeListEntry {
            provider: Provider::AniSearch,
            title: None,
            aired_at: None,
            duration_seconds: Some(1440),
            is_filler: None,
            is_recap: None,
        }];
        episode_reference
    });

    save_two_episode_lists(
        &pool,
        anime_id,
        vec![first_reference.clone(), second_reference],
        vec![first_reference],
    )
    .await
    .expect("save a list with one episode fewer");

    assert_eq!(
        read_undeleted_episodes(&pool, anime_id).await,
        vec![(first, 1, Vec::new()), (second, 2, Vec::new())]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_anisearch_episode_added_at_front_moves_list_entries(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let [first, second] = [(); 2].map(|()| Uuid::now_v7());
    let build_listed = |episode_id, episode_number, title: &str| {
        let mut episode_reference = build_episode_reference(episode_id, episode_number);
        episode_reference.list_entries = vec![EpisodeListEntry {
            provider: Provider::AniSearch,
            title: Some(title.to_owned()),
            aired_at: None,
            duration_seconds: Some(1440),
            is_filler: Some(false),
            is_recap: Some(false),
        }];
        episode_reference
    };

    let save_outcome = save_two_episode_lists(
        &pool,
        anime_id,
        vec![build_listed(first, 1, "Departure")],
        vec![
            build_listed(first, 1, "Prologue"),
            build_listed(second, 2, "Departure"),
        ],
    )
    .await
    .expect("save the list with a new first episode");

    assert_eq!(save_outcome.created_episode_ids, vec![second]);
    assert_eq!(save_outcome.updated_episode_ids, vec![first]);
    let stored_titles: Vec<(i32, String)> = sqlx::query_as(
        "SELECT e.episode_number, entry.title
         FROM episode e JOIN episode_list_entry entry ON entry.episode_id = e.id
         WHERE e.anime_id = $1 ORDER BY e.episode_number",
    )
    .bind(anime_id)
    .fetch_all(&pool)
    .await
    .expect("read the stored list entries");
    assert_eq!(
        stored_titles,
        vec![(1, "Prologue".to_owned()), (2, "Departure".to_owned())]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_page_moved_off_unchanged_episode_requests_its_merge(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let [first, second] = [(); 2].map(|()| Uuid::now_v7());

    save_two_episode_lists(
        &pool,
        anime_id,
        vec![
            build_paged_reference(
                first,
                1,
                &[(Provider::Kitsu, "101"), (Provider::Mal, "21:1")],
            ),
            build_paged_reference(second, 2, &[(Provider::Mal, "21:2")]),
        ],
        vec![
            build_paged_reference(first, 1, &[(Provider::Mal, "21:1")]),
            build_paged_reference(
                second,
                2,
                &[(Provider::Kitsu, "101"), (Provider::Mal, "21:2")],
            ),
        ],
    )
    .await
    .expect("a page moves between two episodes");

    assert_eq!(
        read_undeleted_episodes(&pool, anime_id).await,
        vec![
            (first, 1, vec!["mal 21:1".to_owned()]),
            (
                second,
                2,
                vec!["kitsu 101".to_owned(), "mal 21:2".to_owned()]
            ),
        ]
    );
    let first_state: (i64, bool) =
        sqlx::query_as("SELECT version, merge_requested_at IS NOT NULL FROM episode WHERE id = $1")
            .bind(first)
            .fetch_one(&pool)
            .await
            .expect("read the episode that lost its page");
    assert_eq!(first_state, (2, true));
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_page_of_another_work_stays_refused(pool: PgPool) {
    let owning_anime_id = insert_unmerged_anime(&pool).await;
    let owner = Uuid::now_v7();
    save_anime(
        &pool,
        &build_anime_save(
            owning_anime_id,
            1,
            "1:owner",
            vec![build_paged_reference(owner, 1, &[(Provider::Kitsu, "101")])],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("save the owning work");

    let claiming_anime_id = insert_unmerged_anime(&pool).await;
    let save_error = save_anime(
        &pool,
        &build_anime_save(
            claiming_anime_id,
            1,
            "1:claimer",
            vec![build_paged_reference(
                Uuid::now_v7(),
                1,
                &[(Provider::Kitsu, "101")],
            )],
        ),
        &TestEventEncoder,
    )
    .await
    .expect_err("another work's page must be refused");

    assert!(save_error.is_invalid_argument());
    assert_eq!(
        read_undeleted_episodes(&pool, owning_anime_id).await,
        vec![(owner, 1, vec!["kitsu 101".to_owned()])]
    );
}

/// Saves an episode that aired an hour ago and was notified, then saves it with `next_aired_at`.
///
/// Returns whether the episode still has its aired notification.
async fn change_air_time_after_notification(
    pool: &PgPool,
    episode_id: Uuid,
    next_aired_at: Option<DateTime<Utc>>,
) -> bool {
    let mut first_save = build_episode_save(episode_id, 1, "1:aired");
    first_save.aired_at = Some(Utc::now() - Duration::hours(1));
    save_episode(pool, &first_save, &TestEventEncoder)
        .await
        .expect("save the aired episode");
    let mark_outcome = mark_episode_aired(pool, episode_id, None, &TestEventEncoder)
        .await
        .expect("notify the aired episode");
    assert!(mark_outcome.has_notified);

    let mut moved_save = build_episode_save(episode_id, 2, "1:moved");
    moved_save.aired_at = next_aired_at;
    save_episode(pool, &moved_save, &TestEventEncoder)
        .await
        .expect("save the moved episode");
    sqlx::query_scalar("SELECT aired_notified_at IS NOT NULL FROM episode WHERE id = $1")
        .bind(episode_id)
        .fetch_one(pool)
        .await
        .expect("read the notified mark")
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_air_time_moved_days_past_notification_clears_notified_mark(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let episode_id = Uuid::now_v7();
    let mut work_save = build_anime_save(
        anime_id,
        1,
        "1:work-v1",
        vec![build_episode_reference(episode_id, 1)],
    );
    work_save.status = AnimeStatus::Ongoing;
    save_anime(&pool, &work_save, &TestEventEncoder)
        .await
        .expect("save an ongoing work");

    let has_aired_notification =
        change_air_time_after_notification(&pool, episode_id, Some(Utc::now() + Duration::days(6)))
            .await;

    assert!(!has_aired_notification);
    let upcoming_episodes = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list upcoming episodes");
    assert_eq!(upcoming_episodes.len(), 1);
    assert_eq!(upcoming_episodes[0].episode_id, Some(episode_id));

    let mut aired_save = build_episode_save(episode_id, 3, "1:aired-again");
    aired_save.aired_at = Some(Utc::now() - Duration::minutes(1));
    save_episode(&pool, &aired_save, &TestEventEncoder)
        .await
        .expect("save the episode once it aired");
    let second_mark = mark_episode_aired(&pool, episode_id, None, &TestEventEncoder)
        .await
        .expect("notify at the new air time");
    assert!(second_mark.has_notified);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_air_time_corrected_within_day_or_earlier_keeps_notified_mark(pool: PgPool) {
    for next_aired_at in [
        Some(Utc::now() + Duration::hours(23)),
        Some(Utc::now() - Duration::days(7)),
        None,
    ] {
        let episode_id = create_listed_episode(&pool, build_episode_reference(Uuid::now_v7(), 1))
            .await
            .expect("work save creates the episode");

        assert!(
            change_air_time_after_notification(&pool, episode_id, next_aired_at).await,
            "{next_aired_at:?} cleared the mark"
        );
    }
}

/// Every table an episode's save writes, including the shared streaming URLs.
const EPISODE_SAVE_TABLES: [&str; 5] = [
    "episode_title",
    "episode_image",
    "episode_streaming",
    "episode_character",
    "external_source",
];

fn build_character_appearance(address: &str, role: CharacterRole) -> EpisodeCharacterInput {
    EpisodeCharacterInput {
        character_page_source: PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Character, address)
                .expect("valid page key"),
            source: None,
            title: None,
        },
        role,
    }
}

async fn save_episode_with_every_detail(pool: &PgPool) -> SaveEpisodeInput {
    let (_, episode_id) = insert_episode_with_mal_page(pool, 1, "21:1").await;
    let mut episode_save = build_episode_save(episode_id, 1, "1:asteroid-blues-v1");
    episode_save.titles = vec![
        EpisodeTitleInput {
            language: "en".to_owned(),
            title: "Asteroid Blues".to_owned(),
        },
        EpisodeTitleInput {
            language: "ja".to_owned(),
            title: "アステロイド・ブルース".to_owned(),
        },
    ];
    episode_save.images = vec![
        "https://cdn.example/episode-1-a.jpg".to_owned(),
        "https://cdn.example/episode-1-b.jpg".to_owned(),
    ];
    episode_save.streaming = vec![
        EpisodeStreamingInput {
            platform: "crunchyroll".to_owned(),
            source: "https://example.com/watch/1".to_owned(),
        },
        EpisodeStreamingInput {
            platform: "netflix".to_owned(),
            source: "https://example.com/netflix/1".to_owned(),
        },
    ];
    episode_save.characters = vec![
        build_character_appearance("1", CharacterRole::Main),
        build_character_appearance("2", CharacterRole::Supporting),
    ];
    save_episode(pool, &episode_save, &TestEventEncoder)
        .await
        .expect("the episode saves");
    episode_save.expected_version += 1;
    "1:asteroid-blues-v2".clone_into(&mut episode_save.merged_record_hash);
    episode_save
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_changed_title_and_role_rewrite_only_their_rows(pool: PgPool) {
    let mut episode_save = save_episode_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &EPISODE_SAVE_TABLES).await;

    episode_save.titles[0].title = "Asteroid Blues (Remastered)".to_owned();
    episode_save.characters[1].role = CharacterRole::Main;
    save_episode(&pool, &episode_save, &TestEventEncoder)
        .await
        .expect("the changed episode saves");

    let after = read_row_versions(&pool, &EPISODE_SAVE_TABLES).await;
    for table in EPISODE_SAVE_TABLES {
        let rewritten_rows = before[table].difference(&after[table]).count();
        let expected_rewrites = usize::from(matches!(table, "episode_title" | "episode_character"));
        assert_eq!(rewritten_rows, expected_rewrites, "{table}");
        assert_eq!(before[table].len(), after[table].len(), "{table}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_removed_entries_delete_only_their_rows(pool: PgPool) {
    let mut episode_save = save_episode_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &EPISODE_SAVE_TABLES).await;

    episode_save.images.pop();
    episode_save.streaming.pop();
    episode_save.characters.pop();
    save_episode(&pool, &episode_save, &TestEventEncoder)
        .await
        .expect("the changed episode saves");

    let after = read_row_versions(&pool, &EPISODE_SAVE_TABLES).await;
    for table in EPISODE_SAVE_TABLES {
        assert!(
            after[table].is_subset(&before[table]),
            "{table} rewrote or added a row"
        );
        let removed_rows = before[table].len() - after[table].len();
        let expected_removals = usize::from(matches!(
            table,
            "episode_image" | "episode_streaming" | "episode_character"
        ));
        assert_eq!(removed_rows, expected_removals, "{table}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_episode_failed_commit_leaves_no_outbox_event(pool: PgPool) {
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "21:1").await;
    refuse_commits_after_update(&pool, "episode").await;

    let save_error = save_episode(
        &pool,
        &build_episode_save(episode_id, 1, "episode-v1"),
        &TestEventEncoder,
    )
    .await
    .expect_err("the commit fails");

    assert!(
        save_error.to_string().contains("refused at commit"),
        "{save_error}"
    );
    assert_eq!(count_outbox_events(&pool, episode_id).await, 0);
}
