//! Integration tests for scheduling, due queries, page listing, and refresh recording.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use chrono::{Duration, Utc};
use echora_domain::{
    EntityType, MAX_ON_DEMAND_REFRESH_AGE_YEARS, MAX_PAGE_SIZE, MAX_WINDOW_DAYS, PageKey, Provider,
};
use postgres_db::{
    DueCursor, DueEntitiesQuery, RefreshOutcome, SaveEpisodeInput, delete_episode,
    list_due_entities, list_due_pages, list_entity_versions, list_requested_merges,
    list_upcoming_episodes, load_refresh_state, mark_episode_aired, read_episode_airing,
    record_refresh, save_anime, save_episode,
};
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use tracing_test::traced_test;
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, build_episode_save, insert_unmerged_anime,
    insert_unmerged_character, link_character_page, read_scan_counts,
};

#[expect(
    clippy::too_many_arguments,
    reason = "test fixture inserts all provider_page columns"
)]
async fn insert_page(
    pool: &PgPool,
    provider: &str,
    entity_type: &str,
    address: &str,
    fetched_at: Option<chrono::DateTime<Utc>>,
    is_dead: bool,
    fetch_failed_at: Option<chrono::DateTime<Utc>>,
    fetch_failures: i32,
) {
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address, fetched_at, responses_hash, is_dead, fetch_failed_at, fetch_failures)
         VALUES ($1, $2, $3, $4, CASE WHEN $4 IS NOT NULL THEN 'hash' ELSE NULL END, $5, $6, $7)
         ON CONFLICT (provider, entity_type, address) DO UPDATE
         SET fetched_at = EXCLUDED.fetched_at,
             responses_hash = EXCLUDED.responses_hash,
             is_dead = EXCLUDED.is_dead,
             fetch_failed_at = EXCLUDED.fetch_failed_at,
             fetch_failures = EXCLUDED.fetch_failures",
    )
    .bind(provider)
    .bind(entity_type)
    .bind(address)
    .bind(fetched_at)
    .bind(is_dead)
    .bind(fetch_failed_at)
    .bind(fetch_failures)
    .execute(pool)
    .await
    .expect("insert provider_page");
}

#[sqlx::test(migrations = "./migrations")]
async fn load_refresh_state_and_record_refresh_cover_all_entities_and_outcomes(pool: PgPool) {
    let now = Utc::now();
    let anime_id = insert_unmerged_anime(&pool).await;
    insert_page(
        &pool,
        "mal",
        "anime",
        "100",
        Some(now - Duration::days(2)),
        false,
        None,
        0,
    )
    .await;
    insert_page(
        &pool,
        "anidb",
        "anime",
        "200",
        None,
        false,
        Some(now - Duration::minutes(10)),
        2,
    )
    .await;
    insert_page(
        &pool,
        "anilist",
        "anime",
        "300",
        None,
        true,
        Some(now - Duration::days(3)),
        3,
    )
    .await;
    insert_page(
        &pool,
        "kitsu",
        "anime",
        "400",
        None,
        false,
        Some(now - Duration::days(1)),
        1,
    )
    .await;

    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', '100'), ($1, 'anidb', 'anime', '200'), ($1, 'anilist', 'anime', '300')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link anime sources");
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'kitsu', 'anime', '400')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link anime partial source");

    let missing_last_at = now - Duration::days(2);
    sqlx::query(
        "UPDATE provider_page SET missing_since = $1, missing_last_at = $1, missing_answers = 1
         WHERE provider = 'anilist' AND address = '300'",
    )
    .bind(missing_last_at)
    .execute(&pool)
    .await
    .expect("mark 300 answered as not found");
    let anime_pages = load_refresh_state(&pool, EntityType::Anime, anime_id)
        .await
        .expect("list anime pages");
    let missing_page = anime_pages
        .pages
        .iter()
        .find(|page| page.page_key.address().as_str() == "300")
        .expect("page 300 is listed");
    assert_eq!(
        missing_page.missing_last_at.map(|at| at.timestamp_micros()),
        Some(missing_last_at.timestamp_micros())
    );
    assert!(
        anime_pages
            .pages
            .iter()
            .filter(|page| page.page_key.address().as_str() != "300")
            .all(|page| page.missing_last_at.is_none())
    );
    assert_eq!(anime_pages.merge_version, None);
    assert!(!anime_pages.is_merge_requested);
    assert_eq!(anime_pages.pages.len(), 4);
    assert_eq!(
        anime_pages
            .pages
            .iter()
            .filter(|page| !page.is_partial_source)
            .count(),
        3
    );
    assert_eq!(
        anime_pages
            .pages
            .iter()
            .filter(|page| page.is_partial_source)
            .count(),
        1
    );

    // Episode pages
    let episode_id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO episode (id, anime_id, episode_number, merge_version) VALUES ($1, $2, 1, 3)",
    )
    .bind(episode_id)
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("insert episode");
    insert_page(&pool, "mal", "episode", "21:101", None, false, None, 0).await;
    sqlx::query("INSERT INTO episode_source (episode_id, provider, entity_type, address) VALUES ($1, 'mal', 'episode', '21:101')")
        .bind(episode_id)
        .execute(&pool)
        .await
        .expect("link episode page");
    let episode_pages = load_refresh_state(&pool, EntityType::Episode, episode_id)
        .await
        .expect("list episode pages");
    assert_eq!(episode_pages.pages.len(), 1);
    assert_eq!(episode_pages.merge_version, Some(3));
    assert!(!episode_pages.is_merge_requested);

    // Character pages
    let character_id = insert_unmerged_character(&pool, "Spike").await;
    link_character_page(&pool, character_id, "mal", "102").await;
    let character_pages = load_refresh_state(&pool, EntityType::Character, character_id)
        .await
        .expect("list character pages");
    assert_eq!(character_pages.pages.len(), 1);
    assert_eq!(character_pages.merge_version, None);
    assert!(!character_pages.is_merge_requested);

    // Missing entity -> NotFound
    assert!(
        load_refresh_state(&pool, EntityType::Anime, Uuid::now_v7())
            .await
            .expect_err("missing entity")
            .is_not_found()
    );

    insert_page(
        &pool,
        "anilist",
        "anime",
        "not-a-number",
        None,
        false,
        None,
        0,
    )
    .await;
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address) \
         VALUES ($1, 'anilist', 'anime', 'not-a-number')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link malformed page");
    let filtered_pages = load_refresh_state(&pool, EntityType::Anime, anime_id)
        .await
        .expect("malformed page key must be skipped rather than failing the work");
    assert_eq!(filtered_pages.pages.len(), 4);
    sqlx::query(
        "DELETE FROM anime_partial_source WHERE anime_id = $1 AND provider = 'anilist' AND address = 'not-a-number'",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("unlink malformed page");

    // RecordRefresh: PagesFailed sets the workflow's refresh_after, whatever failed pages store
    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::PagesFailed,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record pages failed");
    let next_after_pages_failed: chrono::DateTime<Utc> =
        sqlx::query_scalar("SELECT next_refresh_at FROM anime WHERE id = $1")
            .bind(anime_id)
            .fetch_one(&pool)
            .await
            .expect("read next_refresh_at");
    assert!(next_after_pages_failed > now + Duration::days(6));
    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::PagesFailed,
        Duration::hours(1),
        None,
        false,
    )
    .await
    .expect("record pages failed with short refresh_after");
    let capped_next_refresh_at: chrono::DateTime<Utc> =
        sqlx::query_scalar("SELECT next_refresh_at FROM anime WHERE id = $1")
            .bind(anime_id)
            .fetch_one(&pool)
            .await
            .expect("read capped next_refresh_at");
    assert!(capped_next_refresh_at > now + Duration::minutes(50));
    assert!(capped_next_refresh_at <= Utc::now() + Duration::hours(1));

    // RecordRefresh: Succeeded sets +refresh_after and resets failures
    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::Succeeded,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record succeeded");
    let next_after_success: chrono::DateTime<Utc> =
        sqlx::query_scalar("SELECT next_refresh_at FROM anime WHERE id = $1")
            .bind(anime_id)
            .fetch_one(&pool)
            .await
            .expect("read next_refresh_at");
    assert!(next_after_success > now + Duration::days(6));

    // RecordRefresh: Failed increments refresh_failures and sets 2^failures backoff
    record_refresh(
        &pool,
        EntityType::Episode,
        episode_id,
        RefreshOutcome::Failed,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record failed");
    let (failures, next_after_fail): (i32, chrono::DateTime<Utc>) =
        sqlx::query_as("SELECT refresh_failures, next_refresh_at FROM episode WHERE id = $1")
            .bind(episode_id)
            .fetch_one(&pool)
            .await
            .expect("read episode failures");
    assert_eq!(failures, 1);
    assert!(next_after_fail > now + Duration::hours(1));
    record_refresh(
        &pool,
        EntityType::Episode,
        episode_id,
        RefreshOutcome::PagesFailed,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record episode pages failed");
    record_refresh(
        &pool,
        EntityType::Character,
        character_id,
        RefreshOutcome::PagesFailed,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record character pages failed");
    assert!("invalid".parse::<EntityType>().is_err());

    // Negative duration -> InvalidArgument; missing entity -> NotFound
    assert!(
        record_refresh(
            &pool,
            EntityType::Anime,
            anime_id,
            RefreshOutcome::Succeeded,
            Duration::seconds(-1),
            None,
            false,
        )
        .await
        .expect_err("negative duration")
        .is_invalid_argument()
    );
    assert!(
        record_refresh(
            &pool,
            EntityType::Character,
            Uuid::now_v7(),
            RefreshOutcome::Succeeded,
            Duration::days(7),
            None,
            false,
        )
        .await
        .expect_err("missing entity")
        .is_not_found()
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_due_entities_covers_paging_age_status_and_merge_version(pool: PgPool) {
    let now = Utc::now();
    let ongoing_recent = insert_unmerged_anime(&pool).await;
    let old_but_stale_merge = insert_unmerged_anime(&pool).await;
    let old_current_merge = insert_unmerged_anime(&pool).await;
    let finished_recent = insert_unmerged_anime(&pool).await;

    sqlx::query("UPDATE anime SET status = 'ONGOING', year = 2025, merge_version = 2, next_refresh_at = NULL WHERE id = $1")
        .bind(ongoing_recent)
        .execute(&pool)
        .await
        .expect("update ongoing_recent");
    sqlx::query("UPDATE anime SET status = 'FINISHED', year = 1980, merge_version = 1, next_refresh_at = $2 WHERE id = $1")
        .bind(old_but_stale_merge)
        .bind(now + Duration::days(30))
        .execute(&pool)
        .await
        .expect("update old_but_stale_merge");
    sqlx::query("UPDATE anime SET status = 'FINISHED', year = 1980, merge_version = 2, next_refresh_at = $2 WHERE id = $1")
        .bind(old_current_merge)
        .bind(now - Duration::days(1))
        .execute(&pool)
        .await
        .expect("update old_current_merge");
    sqlx::query("UPDATE anime SET status = 'FINISHED', year = 2025, merge_version = 2, next_refresh_at = $2 WHERE id = $1")
        .bind(finished_recent)
        .bind(now - Duration::hours(1))
        .execute(&pool)
        .await
        .expect("update finished_recent");

    // Page 1 (size 2)
    let page1 = list_due_entities(
        &pool,
        EntityType::Anime,
        &DueEntitiesQuery {
            due_before: now,
            on_demand_refresh_age_years: 30,
            page_size: 2,
            previous_page_cursor: None,
            merge_version: 2,
        },
    )
    .await
    .expect("list_due_anime page 1");
    assert_eq!(page1.len(), 2);
    assert_eq!(page1[0].entity_id, ongoing_recent);
    assert_eq!(page1[1].entity_id, finished_recent);

    // Page 2 using keyset cursor
    let page2 = list_due_entities(
        &pool,
        EntityType::Anime,
        &DueEntitiesQuery {
            due_before: now,
            on_demand_refresh_age_years: 30,
            page_size: 2,
            previous_page_cursor: Some(DueCursor {
                next_refresh_at: page1[1].next_refresh_at,
                entity_id: page1[1].entity_id,
            }),
            merge_version: 2,
        },
    )
    .await
    .expect("list_due_anime page 2");
    assert_eq!(page2.len(), 1);
    assert_eq!(page2[0].entity_id, old_but_stale_merge);

    // Episodes: only ongoing/upcoming works
    let ep_ongoing = Uuid::now_v7();
    let ep_finished = Uuid::now_v7();
    sqlx::query("INSERT INTO episode (id, anime_id, episode_number, merge_version) VALUES ($1, $2, 1, 2), ($3, $4, 1, 2)")
        .bind(ep_ongoing)
        .bind(ongoing_recent)
        .bind(ep_finished)
        .bind(finished_recent)
        .execute(&pool)
        .await
        .expect("insert episodes");
    let due_eps = list_due_entities(
        &pool,
        EntityType::Episode,
        &DueEntitiesQuery {
            due_before: now,
            on_demand_refresh_age_years: 30,
            page_size: 10,
            previous_page_cursor: None,
            merge_version: 2,
        },
    )
    .await
    .expect("list_due_episodes");
    assert_eq!(due_eps.len(), 1);
    assert_eq!(due_eps[0].entity_id, ep_ongoing);

    let old_ongoing = insert_unmerged_anime(&pool).await;
    sqlx::query(
        "UPDATE anime SET status = 'ONGOING', year = 1969, merge_version = 2 WHERE id = $1",
    )
    .bind(old_ongoing)
    .execute(&pool)
    .await
    .expect("update old_ongoing");
    let char_ongoing = insert_unmerged_character(&pool, "Ongoing Hero").await;
    let char_finished_only = insert_unmerged_character(&pool, "Finished Hero").await;
    let char_old_ongoing_and_finished_recent =
        insert_unmerged_character(&pool, "Long Running Hero").await;
    insert_page(&pool, "mal", "anime", "ongoing_a", None, false, None, 0).await;
    insert_page(&pool, "mal", "anime", "finished_a", None, false, None, 0).await;
    insert_page(&pool, "mal", "anime", "old_ongoing_a", None, false, None, 0).await;
    sqlx::query("INSERT INTO anime_source (anime_id, provider, entity_type, address) VALUES ($1, 'mal', 'anime', 'ongoing_a'), ($2, 'mal', 'anime', 'finished_a'), ($3, 'mal', 'anime', 'old_ongoing_a')")
        .bind(ongoing_recent)
        .bind(finished_recent)
        .bind(old_ongoing)
        .execute(&pool)
        .await
        .expect("link anime sources");
    sqlx::query("INSERT INTO character_animeography (character_id, anime_page_provider, anime_page_address, role) VALUES ($1, 'mal', 'ongoing_a', 'MAIN'), ($2, 'mal', 'finished_a', 'MAIN'), ($3, 'mal', 'old_ongoing_a', 'MAIN'), ($3, 'mal', 'finished_a', 'SUPPORTING')")
        .bind(char_ongoing)
        .bind(char_finished_only)
        .bind(char_old_ongoing_and_finished_recent)
        .execute(&pool)
        .await
        .expect("link animeography");
    sqlx::query("UPDATE character SET merge_version = 2 WHERE id = ANY($1)")
        .bind(vec![
            char_ongoing,
            char_finished_only,
            char_old_ongoing_and_finished_recent,
        ])
        .execute(&pool)
        .await
        .expect("set current character merge version");
    let due_chars = list_due_entities(
        &pool,
        EntityType::Character,
        &DueEntitiesQuery {
            due_before: now,
            on_demand_refresh_age_years: 30,
            page_size: 10,
            previous_page_cursor: None,
            merge_version: 2,
        },
    )
    .await
    .expect("list_due_characters");
    let mut due_char_ids: Vec<Uuid> = due_chars.iter().map(|c| c.entity_id).collect();
    due_char_ids.sort();
    let mut expected_ongoing_chars = vec![char_ongoing, char_old_ongoing_and_finished_recent];
    expected_ongoing_chars.sort();
    assert_eq!(due_char_ids, expected_ongoing_chars);
    sqlx::query("UPDATE character SET merge_version = 1 WHERE id = $1")
        .bind(char_finished_only)
        .execute(&pool)
        .await
        .expect("set older character merge version");
    let due_with_older_merge = list_due_entities(
        &pool,
        EntityType::Character,
        &DueEntitiesQuery {
            due_before: now,
            on_demand_refresh_age_years: 30,
            page_size: 10,
            previous_page_cursor: None,
            merge_version: 2,
        },
    )
    .await
    .expect("list_due_characters with older merge version");
    let mut due_character_ids: Vec<Uuid> = due_with_older_merge
        .iter()
        .map(|due_character| due_character.entity_id)
        .collect();
    due_character_ids.sort();
    let mut expected_character_ids = vec![
        char_ongoing,
        char_finished_only,
        char_old_ongoing_and_finished_recent,
    ];
    expected_character_ids.sort();
    assert_eq!(due_character_ids, expected_character_ids);

    // Invalid parameters
    assert!(
        list_due_entities(
            &pool,
            EntityType::Anime,
            &DueEntitiesQuery {
                due_before: now,
                on_demand_refresh_age_years: 30,
                page_size: 0,
                previous_page_cursor: None,
                merge_version: 1,
            },
        )
        .await
        .expect_err("zero page_size")
        .is_invalid_argument()
    );
    assert!(
        list_due_entities(
            &pool,
            EntityType::Anime,
            &DueEntitiesQuery {
                due_before: now,
                on_demand_refresh_age_years: -1,
                page_size: 10,
                previous_page_cursor: None,
                merge_version: 1,
            },
        )
        .await
        .expect_err("negative on_demand_refresh_age_years")
        .is_invalid_argument()
    );
    for on_demand_refresh_age_years in [i32::from(MAX_ON_DEMAND_REFRESH_AGE_YEARS) + 1, i32::MAX] {
        assert!(
            list_due_entities(
                &pool,
                EntityType::Character,
                &DueEntitiesQuery {
                    due_before: now,
                    on_demand_refresh_age_years,
                    page_size: 10,
                    previous_page_cursor: None,
                    merge_version: 1,
                },
            )
            .await
            .expect_err("on_demand_refresh_age_years above bound")
            .is_invalid_argument()
        );
    }
    for window_days in [i32::from(MAX_WINDOW_DAYS) + 1, i32::MAX] {
        assert!(
            list_upcoming_episodes(&pool, window_days, 3)
                .await
                .expect_err("window_days above bound")
                .is_invalid_argument()
        );
        assert!(
            list_upcoming_episodes(&pool, 7, window_days)
                .await
                .expect_err("retry_days above bound")
                .is_invalid_argument()
        );
    }
    assert!(
        list_upcoming_episodes(
            &pool,
            i32::from(MAX_WINDOW_DAYS),
            i32::from(MAX_WINDOW_DAYS),
        )
        .await
        .is_ok()
    );
    for entity_type in EntityType::ALL {
        assert!(
            list_due_entities(
                &pool,
                entity_type,
                &DueEntitiesQuery {
                    due_before: now,
                    on_demand_refresh_age_years: 30,
                    page_size: i32::from(MAX_PAGE_SIZE) + 1,
                    previous_page_cursor: None,
                    merge_version: 1,
                },
            )
            .await
            .expect_err("page_size above bound")
            .is_invalid_argument()
        );
        assert!(
            list_due_entities(
                &pool,
                entity_type,
                &DueEntitiesQuery {
                    due_before: now,
                    on_demand_refresh_age_years: 30,
                    page_size: i32::from(MAX_PAGE_SIZE),
                    previous_page_cursor: None,
                    merge_version: 1,
                },
            )
            .await
            .is_ok()
        );
        assert!(
            list_entity_versions(&pool, entity_type, i32::from(MAX_PAGE_SIZE) + 1, None)
                .await
                .expect_err("versions page_size above bound")
                .is_invalid_argument()
        );
        assert!(
            list_requested_merges(&pool, entity_type, i32::from(MAX_PAGE_SIZE) + 1)
                .await
                .expect_err("limit above bound")
                .is_invalid_argument()
        );
    }
    assert!(
        list_due_pages(
            &pool,
            Provider::AniDb,
            Duration::days(7),
            i32::from(MAX_PAGE_SIZE) + 1
        )
        .await
        .expect_err("due pages page_size above bound")
        .is_invalid_argument()
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_due_entities_paging_through_tied_refresh_times_returns_each_work_once(pool: PgPool) {
    let now = Utc::now();
    let tied_refresh_at = now - Duration::hours(2);
    let mut never_refreshed = Vec::new();
    let mut refreshed_at_same_time = Vec::new();
    for _ in 0..3 {
        never_refreshed.push(insert_unmerged_anime(&pool).await);
        refreshed_at_same_time.push(insert_unmerged_anime(&pool).await);
    }
    sqlx::query("UPDATE anime SET status = 'ONGOING', year = 2025, merge_version = 2, next_refresh_at = NULL WHERE id = ANY($1)")
        .bind(&never_refreshed)
        .execute(&pool)
        .await
        .expect("update never_refreshed");
    sqlx::query("UPDATE anime SET status = 'ONGOING', year = 2025, merge_version = 2, next_refresh_at = $2 WHERE id = ANY($1)")
        .bind(&refreshed_at_same_time)
        .bind(tied_refresh_at)
        .execute(&pool)
        .await
        .expect("update refreshed_at_same_time");

    let mut paged_ids = Vec::new();
    let mut query = DueEntitiesQuery {
        due_before: now,
        on_demand_refresh_age_years: 30,
        page_size: 1,
        previous_page_cursor: None,
        merge_version: 2,
    };
    for _ in 0..10 {
        let due_page = list_due_entities(&pool, EntityType::Anime, &query)
            .await
            .expect("list_due_anime page");
        let Some(last_row) = due_page.last() else {
            break;
        };
        query.previous_page_cursor = Some(DueCursor {
            next_refresh_at: last_row.next_refresh_at,
            entity_id: last_row.entity_id,
        });
        paged_ids.extend(due_page.iter().map(|row| row.entity_id));
    }

    never_refreshed.sort();
    refreshed_at_same_time.sort();
    let expected_ids: Vec<Uuid> = never_refreshed
        .into_iter()
        .chain(refreshed_at_same_time)
        .collect();
    assert_eq!(paged_ids, expected_ids);
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_requested_versions_and_due_pages_cover_all_rules(pool: PgPool) {
    let now = Utc::now();
    let ongoing_id = insert_unmerged_anime(&pool).await;
    let finished_recent_id = insert_unmerged_anime(&pool).await;
    let finished_old_id = insert_unmerged_anime(&pool).await;

    sqlx::query("UPDATE anime SET status = 'ONGOING', title = 'Ongoing', type = 'TV', merged_at = $2, merge_requested_at = $2 WHERE id = $1")
        .bind(ongoing_id)
        .bind(now)
        .execute(&pool)
        .await
        .expect("update ongoing");
    sqlx::query("UPDATE anime SET status = 'FINISHED', title = 'Recent', type = 'TV', aired_to = $2, merged_at = $3 WHERE id = $1")
        .bind(finished_recent_id)
        .bind(now - Duration::days(10))
        .bind(now)
        .execute(&pool)
        .await
        .expect("update finished_recent");
    sqlx::query("UPDATE anime SET status = 'FINISHED', title = 'Old', type = 'TV', aired_to = $2 WHERE id = $1")
        .bind(finished_old_id)
        .bind(now - Duration::days(120))
        .execute(&pool)
        .await
        .expect("update finished_old");

    // Upcoming episodes: one existing row in 24h lookback, one notified (excluded), one broadcast-only next episode
    let ep1 = Uuid::now_v7();
    let ep_notified = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO episode (id, anime_id, episode_number, aired_at, aired_notified_at, merged_at)
         VALUES ($1, $2, 1, $3, NULL, $3), ($4, $2, 3, $3, $3, $3)",
    )
    .bind(ep1)
    .bind(ongoing_id)
    .bind(now - Duration::hours(2))
    .bind(ep_notified)
    .execute(&pool)
    .await
    .expect("insert ep1 and notified ep3");
    sqlx::query("INSERT INTO anime_broadcast (anime_id, next_episode_at, next_episode_number) VALUES ($1, $2, 2)")
        .bind(ongoing_id)
        .bind(now + Duration::days(2))
        .execute(&pool)
        .await
        .expect("insert broadcast");
    let upcoming = list_upcoming_episodes(&pool, 7, 1)
        .await
        .expect("list_upcoming_episodes");
    assert_eq!(upcoming.len(), 2);
    assert_eq!(upcoming[0].episode_id, Some(ep1));
    assert_eq!(upcoming[1].episode_id, None);
    assert_eq!(upcoming[1].episode_number, 2);

    // Requested merges
    let requested = list_requested_merges(&pool, EntityType::Anime, 10)
        .await
        .expect("list_requested_merges");
    assert_eq!(requested, vec![ongoing_id]);

    // Entity versions (visible only -> ongoing_id and finished_recent_id, NOT finished_old_id)
    let versions = list_entity_versions(&pool, EntityType::Anime, 10, None)
        .await
        .expect("list_entity_versions");
    assert_eq!(versions.len(), 2);
    assert_eq!(
        list_entity_versions(&pool, EntityType::Episode, 10, None)
            .await
            .expect("list episode versions")
            .len(),
        2
    );
    assert_eq!(
        list_entity_versions(&pool, EntityType::Character, 10, None)
            .await
            .expect("list character versions")
            .len(),
        0
    );

    // Due pages for budgeted provider (anidb): null-fetched first, expired backoff included, skips dead and active backoff
    insert_page(&pool, "anidb", "anime", "901", None, false, None, 0).await;
    insert_page(
        &pool,
        "anidb",
        "anime",
        "902",
        Some(now - Duration::days(10)),
        false,
        Some(now - Duration::hours(5)),
        1,
    )
    .await;
    insert_page(&pool, "anidb", "anime", "903", None, true, None, 0).await;
    insert_page(
        &pool,
        "anidb",
        "anime",
        "904",
        Some(now - Duration::days(10)),
        false,
        Some(now - Duration::minutes(5)),
        1,
    )
    .await;
    insert_page(
        &pool,
        "anidb",
        "anime",
        "905",
        Some(now - Duration::days(6)),
        false,
        None,
        0,
    )
    .await;
    sqlx::query("INSERT INTO anime_source (anime_id, provider, entity_type, address) VALUES ($1, 'anidb', 'anime', '901'), ($2, 'anidb', 'anime', '902'), ($3, 'anidb', 'anime', '905')")
        .bind(ongoing_id)
        .bind(finished_recent_id)
        .bind(finished_old_id)
        .execute(&pool)
        .await
        .expect("link due pages");
    let malformed_page_id = insert_unmerged_anime(&pool).await;
    insert_page(&pool, "anidb", "anime", "bad", None, false, None, 0).await;
    sqlx::query("INSERT INTO anime_source (anime_id, provider, entity_type, address) VALUES ($1, 'anidb', 'anime', 'bad')")
        .bind(malformed_page_id)
        .execute(&pool)
        .await
        .expect("link malformed page");
    let due_pages = list_due_pages(&pool, Provider::AniDb, Duration::days(7), 10)
        .await
        .expect("a malformed page key must not hide the other due pages");
    assert!(
        due_pages
            .iter()
            .all(|due_page| due_page.anime_id != malformed_page_id)
    );
    assert_eq!(due_pages.len(), 2);
    assert_eq!(
        due_pages[0].page_key,
        PageKey::new(Provider::AniDb, EntityType::Anime, "901").expect("key")
    );
    assert_eq!(
        due_pages[1].page_key,
        PageKey::new(Provider::AniDb, EntityType::Anime, "902").expect("key")
    );
    for address in ["bad-1", "bad-2"] {
        let malformed_page_id = insert_unmerged_anime(&pool).await;
        insert_page(&pool, "anidb", "anime", address, None, false, None, 0).await;
        sqlx::query("INSERT INTO anime_source (anime_id, provider, entity_type, address) VALUES ($1, 'anidb', 'anime', $2)")
            .bind(malformed_page_id)
            .bind(address)
            .execute(&pool)
            .await
            .expect("link another malformed page");
    }
    for (page_size, expected_addresses) in [
        (1, ["901"].as_slice()),
        (2, &["901", "902"]),
        (3, &["901", "902"]),
    ] {
        let filled_pages = list_due_pages(&pool, Provider::AniDb, Duration::days(7), page_size)
            .await
            .expect("malformed pages must not take the place of due pages");
        assert_eq!(
            filled_pages
                .iter()
                .map(|due_page| due_page.page_key.address().as_str())
                .collect::<Vec<_>>(),
            expected_addresses,
            "page_size {page_size}"
        );
    }

    let missing_yesterday_id = insert_unmerged_anime(&pool).await;
    let missing_last_week_id = insert_unmerged_anime(&pool).await;
    insert_page(&pool, "anidb", "anime", "906", None, false, None, 0).await;
    insert_page(&pool, "anidb", "anime", "907", None, false, None, 0).await;
    sqlx::query(
        "UPDATE provider_page SET missing_since = $1, missing_last_at = $1, missing_answers = 1
         WHERE provider = 'anidb' AND address = '906'",
    )
    .bind(now - Duration::days(1))
    .execute(&pool)
    .await
    .expect("mark 906 answered as not found yesterday");
    sqlx::query(
        "UPDATE provider_page SET missing_since = $1, missing_last_at = $1, missing_answers = 1
         WHERE provider = 'anidb' AND address = '907'",
    )
    .bind(now - Duration::days(8))
    .execute(&pool)
    .await
    .expect("mark 907 answered as not found eight days ago");
    sqlx::query("INSERT INTO anime_source (anime_id, provider, entity_type, address) VALUES ($1, 'anidb', 'anime', '906'), ($2, 'anidb', 'anime', '907')")
        .bind(missing_yesterday_id)
        .bind(missing_last_week_id)
        .execute(&pool)
        .await
        .expect("link missing pages");
    let pages_after_not_found = list_due_pages(&pool, Provider::AniDb, Duration::days(7), 10)
        .await
        .expect("list_due_pages after not-found answers");
    assert_eq!(
        pages_after_not_found
            .iter()
            .map(|due_page| due_page.page_key.address().as_str())
            .collect::<Vec<_>>(),
        ["901", "907", "902"]
    );
    sqlx::query("DELETE FROM anime_source WHERE address IN ('906', '907')")
        .execute(&pool)
        .await
        .expect("unlink missing pages");

    let six_day_pages = list_due_pages(&pool, Provider::AniDb, Duration::days(6), 10)
        .await
        .expect("list_due_pages after six days");
    assert_eq!(
        six_day_pages
            .iter()
            .map(|due_page| due_page.page_key.address().as_str())
            .collect::<Vec<_>>(),
        ["901", "902", "905"]
    );
    let negative_age = list_due_pages(&pool, Provider::AniDb, Duration::seconds(-1), 10)
        .await
        .expect_err("negative refresh_after");
    assert!(negative_age.is_invalid_argument());
    assert!(
        negative_age
            .to_string()
            .contains("refresh_after must not be negative, got -PT1S"),
        "{negative_age}"
    );

    // Validation checks
    assert!(
        list_upcoming_episodes(&pool, -1, 3)
            .await
            .expect_err("neg window")
            .is_invalid_argument()
    );
    assert!(
        list_upcoming_episodes(&pool, 7, -1)
            .await
            .expect_err("neg retry_days")
            .is_invalid_argument()
    );
    assert!(
        list_requested_merges(&pool, EntityType::Anime, 0)
            .await
            .expect_err("zero limit")
            .is_invalid_argument()
    );
    assert!(
        list_entity_versions(&pool, EntityType::Anime, 0, None)
            .await
            .expect_err("zero page_size")
            .is_invalid_argument()
    );
    assert!(
        list_due_pages(&pool, Provider::AniDb, Duration::days(7), 0)
            .await
            .expect_err("zero page_size")
            .is_invalid_argument()
    );

    // Ensure SaveAnime keeps compile-checked support helper happy
    let saved = save_anime(
        &pool,
        &build_anime_save(finished_old_id, 1, "h1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("save anime");
    assert!(saved.has_changed);
}

async fn merge_test_anime(pool: &PgPool, anime_id: Uuid, status: &str) {
    sqlx::query(
        "UPDATE anime SET title = 'Work', type = 'TV', status = $2, merged_at = now()
         WHERE id = $1",
    )
    .bind(anime_id)
    .bind(status)
    .execute(pool)
    .await
    .expect("merge work");
}

async fn insert_test_episode(
    pool: &PgPool,
    anime_id: Uuid,
    episode_number: i32,
    aired_at: Option<chrono::DateTime<Utc>>,
    is_merged: bool,
) -> Uuid {
    let episode_id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO episode (id, anime_id, episode_number, aired_at, merged_at)
         VALUES ($1, $2, $3, $4, CASE WHEN $5 THEN now() END)",
    )
    .bind(episode_id)
    .bind(anime_id)
    .bind(episode_number)
    .bind(aired_at)
    .bind(is_merged)
    .execute(pool)
    .await
    .expect("insert episode");
    episode_id
}

async fn insert_test_broadcast(
    pool: &PgPool,
    anime_id: Uuid,
    next_episode_number: i32,
    next_episode_at: chrono::DateTime<Utc>,
) {
    sqlx::query(
        "INSERT INTO anime_broadcast (anime_id, next_episode_at, next_episode_number)
         VALUES ($1, $2, $3)",
    )
    .bind(anime_id)
    .bind(next_episode_at)
    .bind(next_episode_number)
    .execute(pool)
    .await
    .expect("insert broadcast");
}

async fn read_anime_refresh_state(pool: &PgPool, anime_id: Uuid) -> (chrono::DateTime<Utc>, i32) {
    sqlx::query_as("SELECT next_refresh_at, refresh_failures FROM anime WHERE id = $1")
        .bind(anime_id)
        .fetch_one(pool)
        .await
        .expect("read refresh state")
}

async fn read_transaction_now(pool: &PgPool) -> chrono::DateTime<Utc> {
    sqlx::query_scalar("SELECT now()")
        .fetch_one(pool)
        .await
        .expect("read now")
}

fn assert_close(actual: chrono::DateTime<Utc>, expected: chrono::DateTime<Utc>) {
    assert!(
        (actual - expected).num_seconds().abs() <= 5,
        "{actual} is not within five seconds of {expected}"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn record_refresh_pages_failed_without_failed_page_uses_refresh_interval(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let now = read_transaction_now(&pool).await;
    insert_page(&pool, "mal", "anime", "1", Some(now), false, None, 0).await;
    insert_page(&pool, "kitsu", "anime", "2", None, false, Some(now), 1).await;
    insert_page(&pool, "anilist", "anime", "3", None, true, Some(now), 1).await;
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', '1'), ($1, 'anilist', 'anime', '3')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link sources");
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'kitsu', 'anime', '2')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link partial source");

    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::PagesFailed,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record pages failed");
    let (next_refresh_at, refresh_failures) = read_anime_refresh_state(&pool, anime_id).await;
    assert_close(next_refresh_at, now + Duration::days(7));
    assert_eq!(refresh_failures, 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn record_refresh_pages_failed_ignores_stored_page_failures(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let now = read_transaction_now(&pool).await;
    insert_page(
        &pool,
        "anidb",
        "anime",
        "1",
        None,
        false,
        Some(now - Duration::days(1)),
        30,
    )
    .await;
    insert_page(
        &pool,
        "kitsu",
        "anime",
        "2",
        None,
        false,
        Some(now - Duration::hours(1)),
        2,
    )
    .await;
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'anidb', 'anime', '1'), ($1, 'kitsu', 'anime', '2')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link sources");

    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::PagesFailed,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record pages failed");
    let (next_refresh_at, refresh_failures) = read_anime_refresh_state(&pool, anime_id).await;
    assert_close(next_refresh_at, now + Duration::days(7));
    assert_eq!(refresh_failures, 0);

    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::PagesFailed,
        Duration::hours(3),
        None,
        false,
    )
    .await
    .expect("record pages failed with the workflow's retry time");
    let (retry_refresh_at, _) = read_anime_refresh_state(&pool, anime_id).await;
    assert_close(retry_refresh_at, now + Duration::hours(3));
}

#[sqlx::test(migrations = "./migrations")]
async fn record_refresh_failed_doubles_backoff_up_to_week_and_success_resets(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut expected_backoff_hours = Vec::new();
    let mut recorded_backoff_hours = Vec::new();
    for refresh_failures in 1..=9 {
        record_refresh(
            &pool,
            EntityType::Anime,
            anime_id,
            RefreshOutcome::Failed,
            Duration::days(7),
            None,
            false,
        )
        .await
        .expect("record failed");
        let now = read_transaction_now(&pool).await;
        let (next_refresh_at, stored_failures) = read_anime_refresh_state(&pool, anime_id).await;
        assert_eq!(stored_failures, refresh_failures);
        expected_backoff_hours.push((1_i64 << refresh_failures).min(168));
        recorded_backoff_hours.push((next_refresh_at - now + Duration::minutes(1)).num_hours());
    }
    assert_eq!(recorded_backoff_hours, expected_backoff_hours);

    sqlx::query("UPDATE anime SET refresh_failures = 2147483646 WHERE id = $1")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("set huge failure count");
    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::Failed,
        Duration::days(7),
        None,
        false,
    )
    .await
    .expect("record failed at huge count");
    let now = read_transaction_now(&pool).await;
    let (capped_refresh_at, _) = read_anime_refresh_state(&pool, anime_id).await;
    assert_close(capped_refresh_at, now + Duration::hours(168));

    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::Succeeded,
        Duration::days(3),
        None,
        false,
    )
    .await
    .expect("record succeeded");
    let now = read_transaction_now(&pool).await;
    let (next_refresh_at, refresh_failures) = read_anime_refresh_state(&pool, anime_id).await;
    assert_close(next_refresh_at, now + Duration::days(3));
    assert_eq!(refresh_failures, 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn record_refresh_interval_postgresql_cannot_hold_returns_invalid_argument(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    for refresh_after in [Duration::nanoseconds(1), Duration::MAX] {
        let error = record_refresh(
            &pool,
            EntityType::Anime,
            anime_id,
            RefreshOutcome::Succeeded,
            refresh_after,
            None,
            false,
        )
        .await
        .expect_err("unrepresentable interval");
        assert!(error.is_invalid_argument(), "{error}");
    }
    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::Succeeded,
        Duration::zero(),
        None,
        false,
    )
    .await
    .expect("zero interval is due now");
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_broadcast_branch_follows_merged_air_dates(pool: PgPool) {
    let now = read_transaction_now(&pool).await;
    let in_two_days = now + Duration::days(2);
    let pending_work = insert_unmerged_anime(&pool).await;
    let dated_work = insert_unmerged_anime(&pool).await;
    let deleted_episode_work = insert_unmerged_anime(&pool).await;
    let unmerged_work = insert_unmerged_anime(&pool).await;
    let finished_work = insert_unmerged_anime(&pool).await;
    let late_work = insert_unmerged_anime(&pool).await;
    for (anime_id, status) in [
        (pending_work, "ONGOING"),
        (dated_work, "UPCOMING"),
        (deleted_episode_work, "ONGOING"),
        (finished_work, "FINISHED"),
        (late_work, "ONGOING"),
    ] {
        merge_test_anime(&pool, anime_id, status).await;
    }
    sqlx::query("UPDATE anime SET status = 'ONGOING' WHERE id = $1")
        .bind(unmerged_work)
        .execute(&pool)
        .await
        .expect("set unmerged status");

    let pending_episode = insert_test_episode(&pool, pending_work, 5, None, false).await;
    let dated_episode =
        insert_test_episode(&pool, dated_work, 2, Some(now + Duration::days(1)), true).await;
    let deleted_episode = insert_test_episode(&pool, deleted_episode_work, 7, None, true).await;
    sqlx::query("UPDATE episode SET deleted_at = now() WHERE id = $1")
        .bind(deleted_episode)
        .execute(&pool)
        .await
        .expect("delete episode");
    // The finished and the unmerged work are left out. The announced episode
    // without a row has no ID. The dated episode is listed once, at its own time.
    insert_test_episode(&pool, unmerged_work, 1, Some(now + Duration::days(1)), true).await;
    insert_test_episode(&pool, finished_work, 1, Some(now + Duration::days(1)), true).await;
    insert_test_episode(&pool, late_work, 1, Some(now + Duration::days(30)), true).await;
    insert_test_episode(&pool, late_work, 2, Some(now - Duration::hours(30)), true).await;

    insert_test_broadcast(&pool, pending_work, 5, in_two_days).await;
    insert_test_broadcast(&pool, dated_work, 2, in_two_days).await;
    insert_test_broadcast(&pool, deleted_episode_work, 7, in_two_days).await;
    insert_test_broadcast(&pool, unmerged_work, 2, in_two_days).await;
    insert_test_broadcast(&pool, finished_work, 2, in_two_days).await;
    insert_test_broadcast(&pool, late_work, 3, now + Duration::days(9)).await;

    let upcoming: Vec<(Uuid, Option<Uuid>, i32)> = list_upcoming_episodes(&pool, 7, 1)
        .await
        .expect("list upcoming episodes")
        .into_iter()
        .map(|upcoming_episode| {
            (
                upcoming_episode.anime_id,
                upcoming_episode.episode_id,
                upcoming_episode.episode_number,
            )
        })
        .collect();
    let mut expected_two_day_rows = vec![
        (pending_work, Some(pending_episode), 5),
        (deleted_episode_work, None, 7),
    ];
    expected_two_day_rows.sort();
    let mut expected = vec![(dated_work, Some(dated_episode), 2)];
    expected.extend(expected_two_day_rows);
    assert_eq!(upcoming, expected);
}

#[sqlx::test(migrations = "./migrations")]
async fn list_due_entities_older_merge_version_returns_episode_of_finished_work(pool: PgPool) {
    let finished_work = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, finished_work, "FINISHED").await;
    sqlx::query("UPDATE anime SET year = 1990 WHERE id = $1")
        .bind(finished_work)
        .execute(&pool)
        .await
        .expect("set old year");
    let current_episode = insert_test_episode(&pool, finished_work, 1, None, true).await;
    let stale_episode = insert_test_episode(&pool, finished_work, 2, None, true).await;
    sqlx::query(
        "UPDATE episode SET merge_version = CASE WHEN id = $1 THEN 1 ELSE 2 END,
                            next_refresh_at = now() + interval '30 days'
         WHERE anime_id = $2",
    )
    .bind(stale_episode)
    .bind(finished_work)
    .execute(&pool)
    .await
    .expect("set merge versions");

    let due_episodes = list_due_entities(
        &pool,
        EntityType::Episode,
        &DueEntitiesQuery {
            due_before: Utc::now(),
            on_demand_refresh_age_years: 10,
            page_size: 10,
            previous_page_cursor: None,
            merge_version: 2,
        },
    )
    .await
    .expect("list due episodes");
    let due_episode_ids: Vec<Uuid> = due_episodes
        .iter()
        .map(|due_episode| due_episode.entity_id)
        .collect();
    assert_eq!(due_episode_ids, vec![stale_episode]);
    assert!(!due_episode_ids.contains(&current_episode));
}

#[sqlx::test(migrations = "./migrations")]
async fn record_refresh_every_outcome_updates_each_entity_type(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let episode_id = insert_test_episode(&pool, anime_id, 1, None, false).await;
    let character_id = insert_unmerged_character(&pool, "Spike").await;
    for (entity_type, entity_id, table) in [
        (EntityType::Anime, anime_id, "anime"),
        (EntityType::Episode, episode_id, "episode"),
        (EntityType::Character, character_id, "character"),
    ] {
        let mut recorded_states = Vec::new();
        for outcome in [
            RefreshOutcome::Failed,
            RefreshOutcome::PagesFailed,
            RefreshOutcome::Failed,
            RefreshOutcome::Succeeded,
        ] {
            record_refresh(
                &pool,
                entity_type,
                entity_id,
                outcome,
                Duration::days(7),
                None,
                false,
            )
            .await
            .expect("record refresh");
            let refresh_state: (i32, bool) = sqlx::query_as(sqlx::AssertSqlSafe(format!(
                "SELECT refresh_failures, refreshed_at IS NOT NULL
                 FROM {table} WHERE id = $1"
            )))
            .bind(entity_id)
            .fetch_one(&pool)
            .await
            .expect("read refresh state");
            recorded_states.push(refresh_state);
        }
        assert_eq!(
            recorded_states,
            vec![(1, true), (0, true), (1, true), (0, true)],
            "{table}"
        );
        for outcome in [
            RefreshOutcome::Succeeded,
            RefreshOutcome::PagesFailed,
            RefreshOutcome::Failed,
        ] {
            let error = record_refresh(
                &pool,
                entity_type,
                Uuid::now_v7(),
                outcome,
                Duration::days(7),
                None,
                false,
            )
            .await
            .expect_err("missing entity");
            assert!(error.is_not_found(), "{table}: {error}");
        }
    }
}

async fn link_anime_page(
    pool: &PgPool,
    anime_id: Uuid,
    address: &str,
    is_fetched: bool,
    is_dead: bool,
) {
    insert_page(
        pool,
        "mal",
        "anime",
        address,
        is_fetched.then(Utc::now),
        is_dead,
        None,
        0,
    )
    .await;
    sqlx::query("INSERT INTO anime_source (anime_id, provider, address) VALUES ($1, 'mal', $2)")
        .bind(anime_id)
        .bind(address)
        .execute(pool)
        .await
        .expect("link the work page");
}

/// `merge_version`, `refreshed_at` and `refresh_failures` of one entity.
type RefreshHistory = (Option<i32>, Option<chrono::DateTime<Utc>>, i32);

async fn set_refresh_history(
    pool: &PgPool,
    table: &str,
    entity_id: Uuid,
    refresh_history: RefreshHistory,
    next_refresh_at: chrono::DateTime<Utc>,
) {
    let (merge_version, refreshed_at, refresh_failures) = refresh_history;
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "UPDATE {table}
         SET merge_version = $2, refreshed_at = $3,
             refresh_failures = $4, next_refresh_at = $5
         WHERE id = $1"
    )))
    .bind(entity_id)
    .bind(merge_version)
    .bind(refreshed_at)
    .bind(refresh_failures)
    .bind(next_refresh_at)
    .execute(pool)
    .await
    .expect("set refresh history");
}

async fn list_all_due_ids(
    pool: &PgPool,
    entity_type: EntityType,
    due_before: chrono::DateTime<Utc>,
) -> Vec<Uuid> {
    list_due_entities(
        pool,
        entity_type,
        &DueEntitiesQuery {
            due_before,
            on_demand_refresh_age_years: 30,
            page_size: i32::from(MAX_PAGE_SIZE),
            previous_page_cursor: None,
            merge_version: 2,
        },
    )
    .await
    .expect("list due entities")
    .into_iter()
    .map(|due_entity| due_entity.entity_id)
    .collect()
}

#[sqlx::test(migrations = "./migrations")]
async fn list_due_entities_old_merge_version_due_once_per_sweep_with_something_to_merge(
    pool: PgPool,
) {
    let cutoff = Utc::now();
    let next_week = cutoff + Duration::days(7);
    let yesterday = Some(cutoff - Duration::days(1));
    let after_cutoff = Some(cutoff + Duration::seconds(1));

    let mut works = Vec::new();
    for _ in 0..7 {
        let anime_id = insert_unmerged_anime(&pool).await;
        sqlx::query("UPDATE anime SET status = 'FINISHED', year = 1980 WHERE id = $1")
            .bind(anime_id)
            .execute(&pool)
            .await
            .expect("make the work old");
        works.push(anime_id);
    }
    let [
        never_refreshed,
        refreshed_without_stored_page,
        refreshed_with_page,
        refreshed_with_dead_page,
        refreshed_this_sweep,
        in_failure_backoff,
        past_failure_backoff,
    ] = works[..]
    else {
        unreachable!("seven works inserted");
    };
    link_anime_page(&pool, refreshed_with_page, "1", true, false).await;
    link_anime_page(&pool, refreshed_with_dead_page, "2", true, true).await;
    link_anime_page(&pool, refreshed_this_sweep, "3", true, false).await;
    link_anime_page(&pool, in_failure_backoff, "4", true, false).await;
    link_anime_page(&pool, past_failure_backoff, "5", true, false).await;
    link_anime_page(&pool, refreshed_without_stored_page, "6", false, false).await;
    for (anime_id, refresh_history, next_refresh_at) in [
        (never_refreshed, (None, None, 0), next_week),
        (
            refreshed_without_stored_page,
            (None, yesterday, 0),
            next_week,
        ),
        (refreshed_with_page, (Some(1), yesterday, 0), next_week),
        (refreshed_with_dead_page, (Some(1), yesterday, 0), next_week),
        (refreshed_this_sweep, (Some(1), after_cutoff, 1), next_week),
        (in_failure_backoff, (Some(1), yesterday, 2), next_week),
        (
            past_failure_backoff,
            (Some(1), yesterday, 2),
            cutoff - Duration::hours(1),
        ),
    ] {
        set_refresh_history(&pool, "anime", anime_id, refresh_history, next_refresh_at).await;
    }

    let mut later_works = vec![never_refreshed, refreshed_with_page];
    later_works.sort();
    let mut expected_works = vec![past_failure_backoff];
    expected_works.extend(later_works);
    assert_eq!(
        list_all_due_ids(&pool, EntityType::Anime, cutoff).await,
        expected_works
    );

    let refreshed_episode = insert_test_episode(&pool, never_refreshed, 1, None, false).await;
    let refreshed_this_sweep_episode =
        insert_test_episode(&pool, never_refreshed, 2, None, false).await;
    set_refresh_history(
        &pool,
        "episode",
        refreshed_episode,
        (Some(1), yesterday, 0),
        next_week,
    )
    .await;
    set_refresh_history(
        &pool,
        "episode",
        refreshed_this_sweep_episode,
        (Some(1), after_cutoff, 0),
        next_week,
    )
    .await;
    assert_eq!(
        list_all_due_ids(&pool, EntityType::Episode, cutoff).await,
        vec![refreshed_episode]
    );

    let character_without_page = insert_unmerged_character(&pool, "Spike").await;
    let character_with_page = insert_unmerged_character(&pool, "Jet").await;
    link_character_page(&pool, character_with_page, "mal", "1").await;
    sqlx::query("UPDATE provider_page SET fetched_at = now(), responses_hash = 'hash' WHERE entity_type = 'character'")
        .execute(&pool)
        .await
        .expect("store the character page");
    for character_id in [character_without_page, character_with_page] {
        set_refresh_history(
            &pool,
            "character",
            character_id,
            (Some(1), yesterday, 0),
            next_week,
        )
        .await;
    }
    assert_eq!(
        list_all_due_ids(&pool, EntityType::Character, cutoff).await,
        vec![character_with_page]
    );
}

async fn read_merge_request_state(pool: &PgPool, anime_id: Uuid) -> (bool, i64, Option<i64>) {
    sqlx::query_as(
        "SELECT merge_requested_at IS NOT NULL, version, refreshed_version FROM anime WHERE id = $1",
    )
    .bind(anime_id)
    .fetch_one(pool)
    .await
    .expect("read merge request state")
}

async fn request_merge(pool: &PgPool, anime_id: Uuid) {
    sqlx::query(
        "UPDATE anime
         SET version = version + 1, merge_requested_at = COALESCE(merge_requested_at, now())
         WHERE id = $1",
    )
    .bind(anime_id)
    .execute(pool)
    .await
    .expect("request a merge");
}

async fn read_loaded_version(pool: &PgPool, anime_id: Uuid) -> i64 {
    let refresh_state = load_refresh_state(pool, EntityType::Anime, anime_id)
        .await
        .expect("load refresh state");
    assert!(refresh_state.is_merge_requested);
    refresh_state.version
}

#[sqlx::test(migrations = "./migrations")]
async fn record_refresh_stores_loaded_version_and_clears_request_only_with_nothing_to_merge(
    pool: PgPool,
) {
    let anime_id = insert_unmerged_anime(&pool).await;
    request_merge(&pool, anime_id).await;

    let outdated_version = read_loaded_version(&pool, anime_id).await;
    request_merge(&pool, anime_id).await;
    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::Succeeded,
        Duration::days(7),
        Some(outdated_version),
        true,
    )
    .await
    .expect("record with an outdated version");
    assert_eq!(
        read_merge_request_state(&pool, anime_id).await,
        (true, outdated_version + 1, Some(outdated_version))
    );

    let current_version = read_loaded_version(&pool, anime_id).await;
    for (outcome, loaded_version, has_nothing_to_merge) in [
        (RefreshOutcome::Failed, Some(current_version), true),
        (RefreshOutcome::Succeeded, Some(current_version), false),
        (RefreshOutcome::Failed, None, false),
    ] {
        sqlx::query("UPDATE anime SET refreshed_version = NULL WHERE id = $1")
            .bind(anime_id)
            .execute(&pool)
            .await
            .expect("forget the last refresh");
        record_refresh(
            &pool,
            EntityType::Anime,
            anime_id,
            outcome,
            Duration::days(7),
            loaded_version,
            has_nothing_to_merge,
        )
        .await
        .expect("record without clearing");
        assert_eq!(
            read_merge_request_state(&pool, anime_id).await,
            (true, current_version, Some(current_version))
        );
    }

    record_refresh(
        &pool,
        EntityType::Anime,
        anime_id,
        RefreshOutcome::PagesFailed,
        Duration::days(7),
        Some(current_version),
        true,
    )
    .await
    .expect("record at the loaded version");
    assert_eq!(
        read_merge_request_state(&pool, anime_id).await,
        (false, current_version, Some(current_version))
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_requested_merges_waits_only_when_last_refresh_saw_every_open_request(pool: PgPool) {
    let mut works = Vec::new();
    for _ in 0..6 {
        let anime_id = insert_unmerged_anime(&pool).await;
        request_merge(&pool, anime_id).await;
        works.push(anime_id);
    }
    let [
        never_refreshed,
        requested_during_refresh,
        failed_waiting,
        failed_before_load,
        requested_after_failure,
        retry_due,
    ] = works[..]
    else {
        unreachable!("six works inserted");
    };

    let loaded_version = read_loaded_version(&pool, requested_during_refresh).await;
    request_merge(&pool, requested_during_refresh).await;
    record_refresh(
        &pool,
        EntityType::Anime,
        requested_during_refresh,
        RefreshOutcome::Succeeded,
        Duration::days(7),
        Some(loaded_version),
        true,
    )
    .await
    .expect("record a refresh that saw only the first request");

    for (anime_id, loaded_version) in [
        (
            failed_waiting,
            Some(read_loaded_version(&pool, failed_waiting).await),
        ),
        (failed_before_load, None),
        (
            requested_after_failure,
            Some(read_loaded_version(&pool, requested_after_failure).await),
        ),
        (retry_due, Some(read_loaded_version(&pool, retry_due).await)),
    ] {
        record_refresh(
            &pool,
            EntityType::Anime,
            anime_id,
            RefreshOutcome::Failed,
            Duration::zero(),
            loaded_version,
            false,
        )
        .await
        .expect("record a failed refresh");
    }
    request_merge(&pool, requested_after_failure).await;
    sqlx::query("UPDATE anime SET next_refresh_at = now() - interval '1 minute' WHERE id = $1")
        .bind(retry_due)
        .execute(&pool)
        .await
        .expect("end the backoff");

    let mut expected_works = vec![
        never_refreshed,
        requested_during_refresh,
        requested_after_failure,
        retry_due,
    ];
    expected_works.sort();
    let mut listed_works = list_requested_merges(&pool, EntityType::Anime, 10)
        .await
        .expect("list requested merges");
    listed_works.sort();
    assert_eq!(listed_works, expected_works);
    assert_eq!(
        list_requested_merges(&pool, EntityType::Anime, 1)
            .await
            .expect("list one requested merge"),
        vec![never_refreshed]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_honors_retry_days_and_skips_notified_broadcast(pool: PgPool) {
    let now = read_transaction_now(&pool).await;
    let ongoing_old_work = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, ongoing_old_work, "ONGOING").await;
    sqlx::query("UPDATE anime SET year = 1990 WHERE id = $1")
        .bind(ongoing_old_work)
        .execute(&pool)
        .await
        .expect("set multi-decade premiere year");

    let two_days_ago_ep = insert_test_episode(
        &pool,
        ongoing_old_work,
        1,
        Some(now - Duration::days(2)),
        true,
    )
    .await;
    insert_test_episode(
        &pool,
        ongoing_old_work,
        2,
        Some(now - Duration::days(4)),
        true,
    )
    .await;
    let future_ep = insert_test_episode(
        &pool,
        ongoing_old_work,
        3,
        Some(now + Duration::days(2)),
        true,
    )
    .await;

    // A merged episode with aired_at IS NULL but aired_notified_at IS NOT NULL must suppress
    // the broadcast fallback for that episode number.
    let notified_undated_work = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, notified_undated_work, "ONGOING").await;
    let notified_ep = insert_test_episode(&pool, notified_undated_work, 5, None, true).await;
    sqlx::query("UPDATE episode SET aired_notified_at = now() WHERE id = $1")
        .bind(notified_ep)
        .execute(&pool)
        .await
        .expect("mark notified");
    insert_test_broadcast(&pool, notified_undated_work, 5, now + Duration::hours(12)).await;

    let with_three_retry_days: Vec<(Uuid, Option<Uuid>, i32)> = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list upcoming with retry_days=3")
        .into_iter()
        .map(|ep| (ep.anime_id, ep.episode_id, ep.episode_number))
        .collect();
    assert_eq!(
        with_three_retry_days,
        vec![
            (ongoing_old_work, Some(two_days_ago_ep), 1),
            (ongoing_old_work, Some(future_ep), 3),
        ]
    );

    let with_one_retry_day: Vec<(Uuid, Option<Uuid>, i32)> = list_upcoming_episodes(&pool, 7, 1)
        .await
        .expect("list upcoming with retry_days=1")
        .into_iter()
        .map(|ep| (ep.anime_id, ep.episode_id, ep.episode_number))
        .collect();
    assert_eq!(
        with_one_retry_day,
        vec![(ongoing_old_work, Some(future_ep), 3)]
    );

    let with_zero_retry_days: Vec<(Uuid, Option<Uuid>, i32)> = list_upcoming_episodes(&pool, 7, 0)
        .await
        .expect("list upcoming with retry_days=0")
        .into_iter()
        .map(|ep| (ep.anime_id, ep.episode_id, ep.episode_number))
        .collect();
    assert_eq!(
        with_zero_retry_days,
        vec![(ongoing_old_work, Some(future_ep), 3)]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_finished_work_returns_only_unconfirmed_past_episodes(pool: PgPool) {
    let now = read_transaction_now(&pool).await;
    let finished_work = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, finished_work, "FINISHED").await;
    let last_episode = insert_test_episode(
        &pool,
        finished_work,
        12,
        Some(now - Duration::hours(3)),
        true,
    )
    .await;
    for (episode_number, aired_at) in [(11, now - Duration::days(4)), (13, now + Duration::days(1))]
    {
        insert_test_episode(&pool, finished_work, episode_number, Some(aired_at), true).await;
    }
    let announced_work = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, announced_work, "FINISHED").await;
    insert_test_broadcast(&pool, announced_work, 24, now - Duration::hours(2)).await;

    let listed_episodes: Vec<(Uuid, Option<Uuid>, i32)> = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list upcoming episodes")
        .into_iter()
        .map(|episode| (episode.anime_id, episode.episode_id, episode.episode_number))
        .collect();

    assert_eq!(
        listed_episodes,
        vec![
            (finished_work, Some(last_episode), 12),
            (announced_work, None, 24),
        ]
    );

    sqlx::query("UPDATE episode SET aired_notified_at = now() WHERE id = $1")
        .bind(last_episode)
        .execute(&pool)
        .await
        .expect("notify the last episode");
    let remaining_episodes = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list upcoming episodes again");
    assert_eq!(remaining_episodes.len(), 1);
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_episode_number_zero_is_listed_and_read(pool: PgPool) {
    let now = read_transaction_now(&pool).await;
    let anime_id = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, anime_id, "ONGOING").await;
    let prologue =
        insert_test_episode(&pool, anime_id, 0, Some(now + Duration::days(1)), true).await;

    let listed_episodes = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list upcoming episodes");
    let airing = read_episode_airing(&pool, anime_id, 0)
        .await
        .expect("read episode 0");

    assert_eq!(listed_episodes.len(), 1);
    assert_eq!(listed_episodes[0].episode_number, 0);
    assert_eq!(airing.episode_id, Some(prologue));
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_undated_episode_is_listed_once_dated(pool: PgPool) {
    let now = read_transaction_now(&pool).await;
    let anime_id = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, anime_id, "ONGOING").await;
    let episode_id = insert_test_episode(&pool, anime_id, 1, None, true).await;
    let undated_listing = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list with an undated episode");
    assert_eq!(undated_listing, Vec::new());

    // A time known only to the day is stored at midnight and read as midnight.
    let midnight = (now + Duration::days(2))
        .date_naive()
        .and_time(chrono::NaiveTime::MIN)
        .and_utc();
    sqlx::query("UPDATE episode SET aired_at = $2 WHERE id = $1")
        .bind(episode_id)
        .bind(midnight)
        .execute(&pool)
        .await
        .expect("date the episode");
    let dated_listing = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list with the dated episode");
    assert_eq!(dated_listing.len(), 1);
    assert_eq!(dated_listing[0].expected_air_at, midnight);
    let airing = read_episode_airing(&pool, anime_id, 1)
        .await
        .expect("read the dated episode");
    assert_eq!(airing.expected_air_at, Some(midnight));
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_work_on_hiatus_is_listed_once_time_is_near(pool: PgPool) {
    let now = read_transaction_now(&pool).await;
    let anime_id = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, anime_id, "ONGOING").await;
    sqlx::query(
        "INSERT INTO anime_hiatus (anime_id, reason, hiatus_from)
         VALUES ($1, 'delay', (now() AT TIME ZONE 'UTC')::date - 20)",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("start an open-ended hiatus");
    insert_test_broadcast(&pool, anime_id, 9, now + Duration::days(60)).await;
    assert_eq!(
        list_upcoming_episodes(&pool, 7, 3)
            .await
            .expect("list during the hiatus"),
        Vec::new()
    );

    let new_slot = now + Duration::days(3) + Duration::hours(5);
    sqlx::query("UPDATE anime_broadcast SET next_episode_at = $2 WHERE anime_id = $1")
        .bind(anime_id)
        .bind(new_slot)
        .execute(&pool)
        .await
        .expect("announce the return in another slot");
    let return_listing = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list after the announcement");
    assert_eq!(return_listing.len(), 1);
    assert_eq!(return_listing[0].expected_air_at, new_slot);
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_reads_no_notified_unmerged_or_deleted_episode(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    // One connection, since PostgreSQL reports a session's own scans only once it flushes them.
    let pool = pool_options
        .max_connections(1)
        .connect_with(connect_options)
        .await
        .expect("connect one session");
    let now = read_transaction_now(&pool).await;
    let anime_id = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, anime_id, "ONGOING").await;
    let upcoming_episode =
        insert_test_episode(&pool, anime_id, 1, Some(now + Duration::days(1)), true).await;
    for fill_statement in [
        "INSERT INTO anime (id, title, type, status, merged_at)
         SELECT uuidv7(), 'Filler', 'TV', 'ONGOING', now() FROM generate_series(1, 2000)",
        // Every episode airs in the window, and each has one reason not to be listed.
        "INSERT INTO episode (id, anime_id, episode_number, aired_at,
                              aired_notified_at, merged_at, deleted_at)
         SELECT uuidv7(), work.id, number, now() + interval '1 day',
                CASE WHEN number % 3 = 0 THEN now() END,
                CASE WHEN number % 3 <> 1 THEN now() END,
                CASE WHEN number % 3 = 2 THEN now() END
         FROM anime work, generate_series(2, 10) AS number",
        "ANALYZE",
    ] {
        sqlx::query(fill_statement)
            .execute(&pool)
            .await
            .expect("fill the catalogue");
    }
    let (full_scan_before, index_before) = read_scan_counts(&pool, "episode").await;

    let listed_episodes = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list upcoming episodes");

    let (full_scan_after, index_after) = read_scan_counts(&pool, "episode").await;
    assert_eq!(
        listed_episodes
            .iter()
            .map(|episode| episode.episode_id)
            .collect::<Vec<_>>(),
        vec![Some(upcoming_episode)]
    );
    assert_eq!(full_scan_after, full_scan_before, "episode was scanned");
    // The query reads one row, and the planner may probe a few more.
    assert!(
        index_after - index_before <= 10,
        "episode read {} rows",
        index_after - index_before
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_follows_episode_through_merge_airing_postponement_and_delete(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    // PostgreSQL reads a table this small in full, which would leave the index untested.
    let pool = pool_options
        .connect_with(connect_options.options([("enable_seqscan", "off")]))
        .await
        .expect("connect with full scans turned off");
    let now = read_transaction_now(&pool).await;
    let anime_id = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, anime_id, "ONGOING").await;
    let aired_at = now - Duration::hours(1);
    let episode_id = insert_test_episode(&pool, anime_id, 1, Some(aired_at), false).await;
    assert!(list_upcoming_air_times(&pool).await.is_empty(), "unmerged");

    let first_save = SaveEpisodeInput {
        aired_at: Some(aired_at),
        ..build_episode_save(episode_id, 1, "Episode 1")
    };
    let first_outcome = save_episode(&pool, &first_save, &TestEventEncoder)
        .await
        .expect("first merge of the episode");
    assert_eq!(
        list_upcoming_air_times(&pool).await,
        vec![aired_at],
        "merged"
    );

    mark_episode_aired(&pool, episode_id, None, &TestEventEncoder)
        .await
        .expect("announce the episode");
    assert!(list_upcoming_air_times(&pool).await.is_empty(), "announced");

    let postponed_to = now + Duration::days(3);
    let postponed_save = SaveEpisodeInput {
        expected_version: first_outcome.version,
        aired_at: Some(postponed_to),
        merged_record_hash: "1:postponed".to_owned(),
        ..first_save
    };
    let postponed_outcome = save_episode(&pool, &postponed_save, &TestEventEncoder)
        .await
        .expect("postpone the episode");
    assert_eq!(
        list_upcoming_air_times(&pool).await,
        vec![postponed_to],
        "postponed"
    );

    delete_episode(
        &pool,
        episode_id,
        postponed_outcome.version,
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete the episode");
    assert!(list_upcoming_air_times(&pool).await.is_empty(), "deleted");
}

async fn list_upcoming_air_times(pool: &PgPool) -> Vec<chrono::DateTime<Utc>> {
    list_upcoming_episodes(pool, 7, 3)
        .await
        .expect("list upcoming episodes")
        .into_iter()
        .map(|episode| episode.expected_air_at)
        .collect()
}

#[sqlx::test(migrations = "./migrations")]
async fn list_upcoming_episodes_rerun_of_aired_episode_is_not_listed(pool: PgPool) {
    let now = read_transaction_now(&pool).await;
    let anime_id = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, anime_id, "ONGOING").await;
    let first_episode =
        insert_test_episode(&pool, anime_id, 1, Some(now - Duration::days(90)), true).await;
    sqlx::query("UPDATE episode SET aired_notified_at = aired_at WHERE id = $1")
        .bind(first_episode)
        .execute(&pool)
        .await
        .expect("notify episode 1 at its first airing");
    insert_test_broadcast(&pool, anime_id, 1, now + Duration::days(2)).await;
    assert_eq!(
        list_upcoming_episodes(&pool, 7, 3)
            .await
            .expect("list during the rerun"),
        Vec::new()
    );

    sqlx::query("UPDATE anime_broadcast SET next_episode_number = 13 WHERE anime_id = $1")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("announce the next new episode");
    let resumed_listing = list_upcoming_episodes(&pool, 7, 3)
        .await
        .expect("list after the rerun");
    assert_eq!(resumed_listing.len(), 1);
    assert_eq!(resumed_listing[0].episode_number, 13);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_episode_airing_reports_hiatus_rollover_and_verified_refresh(pool: PgPool) {
    let now = read_transaction_now(&pool).await;

    assert!(
        read_episode_airing(&pool, Uuid::now_v7(), -1)
            .await
            .expect_err("negative episode number")
            .is_invalid_argument()
    );

    // An unmerged or deleted work is not found.
    let unmerged_work = insert_unmerged_anime(&pool).await;
    assert!(
        read_episode_airing(&pool, unmerged_work, 1)
            .await
            .expect_err("unmerged work")
            .is_not_found()
    );

    let deleted_work = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, deleted_work, "ONGOING").await;
    sqlx::query("UPDATE anime SET deleted_at = now() WHERE id = $1")
        .bind(deleted_work)
        .execute(&pool)
        .await
        .expect("delete work");
    assert!(
        read_episode_airing(&pool, deleted_work, 1)
            .await
            .expect_err("deleted work")
            .is_not_found()
    );

    let work = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, work, "ONGOING").await;

    // Broadcast announces episode 4 while no episode row exists yet; no live source fetched.
    let broadcast_time = now + Duration::hours(6);
    insert_test_broadcast(&pool, work, 4, broadcast_time).await;
    sqlx::query("UPDATE anime SET refreshed_at = $2, refresh_failures = 0 WHERE id = $1")
        .bind(work)
        .bind(now)
        .execute(&pool)
        .await
        .expect("set work refreshed_at without live page");
    let before_page_fetch = read_episode_airing(&pool, work, 4)
        .await
        .expect("read_episode_airing before live fetch");
    assert_eq!(before_page_fetch.episode_id, None);
    assert_eq!(before_page_fetch.aired_at, None);
    assert_eq!(before_page_fetch.expected_air_at, Some(broadcast_time));
    assert!(!before_page_fetch.has_aired_notification);
    assert!(!before_page_fetch.is_on_hiatus);
    assert_eq!(before_page_fetch.work_refreshed_at, None);
    assert!(!before_page_fetch.has_broadcast_advanced);
    assert!(before_page_fetch.checked_at >= now);

    // Episode 3 has no row and the broadcast is already on 4, so it has no time and
    // has_broadcast_advanced is true.
    let rolled_over = read_episode_airing(&pool, work, 3)
        .await
        .expect("read_episode_airing for rolled-over episode");
    assert_eq!(rolled_over.expected_air_at, None);
    assert!(rolled_over.has_broadcast_advanced);

    // Link a live source page fetched 10 minutes before refreshed_at -> LEAST returns fetched_at.
    let fetched_at = now - Duration::minutes(10);
    insert_page(
        &pool,
        "mal",
        "anime",
        "42",
        Some(fetched_at),
        false,
        None,
        0,
    )
    .await;
    sqlx::query("INSERT INTO anime_source (anime_id, provider, address) VALUES ($1, 'mal', '42')")
        .bind(work)
        .execute(&pool)
        .await
        .expect("link live source");
    let with_live_page = read_episode_airing(&pool, work, 4)
        .await
        .expect("read_episode_airing with live fetch");
    assert_eq!(with_live_page.work_refreshed_at, Some(fetched_at));

    // A failed refresh (refresh_failures > 0) clears work_refreshed_at even with a live source.
    sqlx::query("UPDATE anime SET refresh_failures = 1 WHERE id = $1")
        .bind(work)
        .execute(&pool)
        .await
        .expect("set refresh_failures");
    let failed_refresh = read_episode_airing(&pool, work, 4)
        .await
        .expect("read_episode_airing after failed refresh");
    assert_eq!(failed_refresh.work_refreshed_at, None);
    sqlx::query("UPDATE anime SET refresh_failures = 0 WHERE id = $1")
        .bind(work)
        .execute(&pool)
        .await
        .expect("clear refresh_failures");

    // Only the current hiatus counts, and only while its dates cover today.
    sqlx::query(
        "INSERT INTO anime_hiatus (anime_id, reason, hiatus_from, ended_at)
         VALUES ($1, 'removed', (now() AT TIME ZONE 'UTC')::date - 20, now())",
    )
    .bind(work)
    .execute(&pool)
    .await
    .expect("insert ended hiatus");
    assert!(
        !read_episode_airing(&pool, work, 4)
            .await
            .expect("ended open hiatus")
            .is_on_hiatus
    );
    sqlx::query("INSERT INTO anime_hiatus (anime_id, reason) VALUES ($1, 'current')")
        .bind(work)
        .execute(&pool)
        .await
        .expect("insert current hiatus");
    for (days_to_start, days_to_end, expected_on_hiatus) in [
        (Some(-1), None, true),
        (Some(0), Some(0), true),
        (Some(-9), Some(-1), false),
        (Some(5), None, false),
        (None, None, false),
    ] {
        sqlx::query(
            "UPDATE anime_hiatus
             SET hiatus_from = (now() AT TIME ZONE 'UTC')::date + $2::int,
                 hiatus_until = (now() AT TIME ZONE 'UTC')::date + $3::int
             WHERE anime_id = $1 AND ended_at IS NULL",
        )
        .bind(work)
        .bind(days_to_start)
        .bind(days_to_end)
        .execute(&pool)
        .await
        .expect("move current hiatus");
        assert_eq!(
            read_episode_airing(&pool, work, 4)
                .await
                .expect("current hiatus")
                .is_on_hiatus,
            expected_on_hiatus,
            "start {days_to_start:?}, end {days_to_end:?}"
        );
    }

    // A merged episode's own time wins over the broadcast time, and its written
    // notification is reported.
    let ep_aired = now - Duration::hours(1);
    let ep4_id = insert_test_episode(&pool, work, 4, Some(ep_aired), true).await;
    sqlx::query("UPDATE episode SET aired_notified_at = now() WHERE id = $1")
        .bind(ep4_id)
        .execute(&pool)
        .await
        .expect("mark ep4 notified");
    let merged_airing = read_episode_airing(&pool, work, 4)
        .await
        .expect("merged episode airing");
    assert_eq!(merged_airing.episode_id, Some(ep4_id));
    assert_eq!(merged_airing.aired_at, Some(ep_aired));
    assert_eq!(merged_airing.expected_air_at, Some(ep_aired));
    assert!(merged_airing.has_aired_notification);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_episode_airing_reads_only_rows_of_its_episode_and_work(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    // One connection, since PostgreSQL reports a session's own scans only once it flushes them.
    let pool = pool_options
        .max_connections(1)
        .connect_with(connect_options)
        .await
        .expect("connect one session");
    let anime_id = insert_unmerged_anime(&pool).await;
    merge_test_anime(&pool, anime_id, "ONGOING").await;
    for fill_statement in [
        "INSERT INTO anime (id, title, type, status, merged_at)
         SELECT uuidv7(), 'Filler', 'TV', 'ONGOING', now() FROM generate_series(1, 2000)",
        "INSERT INTO episode (id, anime_id, episode_number, aired_at, merged_at)
         SELECT uuidv7(), work.id, number, now(), now()
         FROM anime work, generate_series(1, 10) AS number",
        "INSERT INTO anime_broadcast (anime_id, next_episode_number, next_episode_at)
         SELECT id, 11, now() FROM anime",
        "INSERT INTO anime_hiatus (anime_id, hiatus_from) SELECT id, current_date FROM anime",
        "INSERT INTO anime_hiatus (anime_id, hiatus_from, ended_at)
         SELECT id, current_date - days, now() FROM anime, generate_series(1, 20) AS days",
        "INSERT INTO provider_page (provider, entity_type, address)
         SELECT 'mal', 'anime', number::text FROM generate_series(1, 2001) AS number",
        "INSERT INTO anime_source (anime_id, provider, address)
         SELECT id, 'mal', (row_number() OVER ())::text FROM anime",
        "ANALYZE",
    ] {
        sqlx::query(fill_statement)
            .execute(&pool)
            .await
            .expect("fill the catalogue");
    }
    let tables = [
        "anime",
        "episode",
        "anime_broadcast",
        "anime_hiatus",
        "anime_source",
        "provider_page",
    ];
    let mut counts_before = Vec::new();
    for table in tables {
        counts_before.push(read_scan_counts(&pool, table).await);
    }

    read_episode_airing(&pool, anime_id, 5)
        .await
        .expect("read one episode's airing state");

    for (table, (full_scan_before, index_before)) in tables.into_iter().zip(counts_before) {
        let (full_scan_after, index_after) = read_scan_counts(&pool, table).await;
        assert_eq!(full_scan_after, full_scan_before, "{table} was scanned");
        // The query reads one or two rows per table, and the planner may probe a few more.
        assert!(
            index_after - index_before <= 10,
            "{table} read {} rows",
            index_after - index_before
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn list_due_entities_exempts_ongoing_works_from_age_and_skips_future_episodes(pool: PgPool) {
    let cutoff = read_transaction_now(&pool).await;
    let old_ongoing = insert_unmerged_anime(&pool).await;
    let old_upcoming = insert_unmerged_anime(&pool).await;
    let old_finished = insert_unmerged_anime(&pool).await;
    for (anime_id, status) in [
        (old_ongoing, "ONGOING"),
        (old_upcoming, "UPCOMING"),
        (old_finished, "FINISHED"),
    ] {
        merge_test_anime(&pool, anime_id, status).await;
        sqlx::query(
            "UPDATE anime SET year = 1990, merge_version = 2, next_refresh_at = $2 WHERE id = $1",
        )
        .bind(anime_id)
        .bind(cutoff - Duration::hours(1))
        .execute(&pool)
        .await
        .expect("configure old work");
    }

    // Works still airing stay on the weekly sweep whatever their age.
    let due_anime = list_all_due_ids(&pool, EntityType::Anime, cutoff).await;
    let mut expected_anime = vec![old_ongoing, old_upcoming];
    expected_anime.sort();
    assert_eq!(due_anime, expected_anime);

    let aired_ep = insert_test_episode(
        &pool,
        old_ongoing,
        1,
        Some(cutoff - Duration::hours(2)),
        true,
    )
    .await;
    let undated_ep = insert_test_episode(&pool, old_ongoing, 2, None, true).await;
    let future_ep = insert_test_episode(
        &pool,
        old_ongoing,
        3,
        Some(cutoff + Duration::days(3)),
        true,
    )
    .await;
    let stale_future_ep = insert_test_episode(
        &pool,
        old_ongoing,
        4,
        Some(cutoff + Duration::days(4)),
        true,
    )
    .await;
    for (ep_id, merge_version) in [
        (aired_ep, 2),
        (undated_ep, 2),
        (future_ep, 2),
        (stale_future_ep, 1),
    ] {
        sqlx::query("UPDATE episode SET merge_version = $2, next_refresh_at = $3 WHERE id = $1")
            .bind(ep_id)
            .bind(merge_version)
            .bind(cutoff - Duration::hours(1))
            .execute(&pool)
            .await
            .expect("configure episode");
    }

    let due_episodes = list_all_due_ids(&pool, EntityType::Episode, cutoff).await;
    let mut expected_episodes = vec![aired_ep, undated_ep, stale_future_ep];
    expected_episodes.sort();
    assert_eq!(due_episodes, expected_episodes);

    // Character appearing in 1990 ONGOING work stays due; character in 1990 FINISHED work does not.
    link_anime_page(&pool, old_ongoing, "1001", true, false).await;
    link_anime_page(&pool, old_finished, "1002", true, false).await;
    let ongoing_char = insert_unmerged_character(&pool, "Conan").await;
    let finished_char = insert_unmerged_character(&pool, "Spike").await;
    for (char_id, work_address) in [(ongoing_char, "1001"), (finished_char, "1002")] {
        sqlx::query("UPDATE character SET merge_version = 2, next_refresh_at = $2 WHERE id = $1")
            .bind(char_id)
            .bind(cutoff - Duration::hours(1))
            .execute(&pool)
            .await
            .expect("configure character");
        sqlx::query(
            "INSERT INTO character_animeography (character_id, anime_page_provider, anime_page_address, role)
             VALUES ($1, 'mal', $2, 'MAIN')",
        )
        .bind(char_id)
        .bind(work_address)
        .execute(&pool)
        .await
        .expect("link animeography");
    }
    assert_eq!(
        list_all_due_ids(&pool, EntityType::Character, cutoff).await,
        vec![ongoing_char]
    );
}

#[traced_test]
#[sqlx::test(migrations = "./migrations")]
async fn list_due_pages_reads_again_only_when_malformed_page_filled_batch(pool: PgPool) {
    let month_ago = Utc::now() - Duration::days(30);
    for (address, fetched_at) in [
        ("bad", None),
        ("901", Some(month_ago)),
        ("902", Some(month_ago)),
    ] {
        let anime_id = insert_unmerged_anime(&pool).await;
        insert_page(&pool, "anidb", "anime", address, fetched_at, false, None, 0).await;
        sqlx::query("INSERT INTO anime_source (anime_id, provider, entity_type, address) VALUES ($1, 'anidb', 'anime', $2)")
            .bind(anime_id)
            .bind(address)
            .execute(&pool)
            .await
            .expect("link the page");
    }

    for (page_size, expected_addresses, total_queries, total_warnings) in [
        (1, ["901"].as_slice(), 2, 1),
        (3, &["901", "902"], 4, 2),
        (4, &["901", "902"], 5, 3),
    ] {
        let due_pages = list_due_pages(&pool, Provider::AniDb, Duration::days(7), page_size)
            .await
            .expect("list the due pages");
        assert_eq!(
            due_pages
                .iter()
                .map(|due_page| due_page.page_key.address().as_str())
                .collect::<Vec<_>>(),
            expected_addresses,
            "page_size {page_size}"
        );

        logs_assert(|log_lines: &[&str]| {
            let count_lines =
                |text: &str| log_lines.iter().filter(|line| line.contains(text)).count();
            let logged_counts = (
                count_lines("sqlx::query: summary=\"SELECT page.provider"),
                count_lines("skipping malformed page key"),
            );
            if logged_counts == (total_queries, total_warnings) {
                Ok(())
            } else {
                Err(format!(
                    "page_size {page_size}: expected {total_queries} queries and \
                     {total_warnings} warnings so far, found {logged_counts:?}"
                ))
            }
        });
    }
}
