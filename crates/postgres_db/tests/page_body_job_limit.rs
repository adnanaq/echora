//! Integration tests for what a load does while every page body job is taken.
//!
//! The job permits belong to the whole process, so these tests have a binary of their own.

mod support;

use std::pin::pin;
use std::time::Duration;

use postgres_db::{hold_page_body_jobs, load_anime, load_character, load_episode};
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use tokio::time::timeout;

use crate::support::{build_linked_page_keys, insert_entities_with_mal_pages, store_page_body};

/// Long enough for a load to reach its wait for a permit.
const BLOCKED_WAIT: Duration = Duration::from_secs(1);

/// Far longer than a call that is not blocked ever takes.
const UNBLOCKED_LIMIT: Duration = Duration::from_secs(30);

#[sqlx::test(migrations = "./migrations")]
async fn load_entity_waiting_to_decompress_holds_no_connection(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let pool = pool_options
        .max_connections(1)
        .connect_with(connect_options)
        .await
        .expect("connect a pool of one connection");
    let (anime_id, episode_id, character_id) = insert_entities_with_mal_pages(&pool).await;
    for page_key in build_linked_page_keys() {
        store_page_body(&pool, &page_key, page_key.to_string().into_bytes()).await;
    }

    let held_jobs = hold_page_body_jobs().await;
    let mut anime_load = pin!(load_anime(&pool, anime_id));
    let mut episode_load = pin!(load_episode(&pool, episode_id));
    let mut character_load = pin!(load_character(&pool, character_id));
    let (anime_wait, episode_wait, character_wait) = tokio::join!(
        timeout(BLOCKED_WAIT, &mut anime_load),
        timeout(BLOCKED_WAIT, &mut episode_load),
        timeout(BLOCKED_WAIT, &mut character_load),
    );
    anime_wait.expect_err("the work's load waits for a job");
    episode_wait.expect_err("the episode's load waits for a job");
    character_wait.expect_err("the character's load waits for a job");
    let answer: i32 = timeout(
        UNBLOCKED_LIMIT,
        sqlx::query_scalar("SELECT 1").fetch_one(&pool),
    )
    .await
    .expect("the only connection is free")
    .expect("query while the loads wait");
    assert_eq!(answer, 1);

    drop(held_jobs);
    let (anime_outcome, episode_outcome, character_outcome) =
        tokio::join!(anime_load, episode_load, character_load);
    let source_pages = [
        anime_outcome.expect("load the work").source_pages,
        episode_outcome.expect("load the episode").source_pages,
        character_outcome.expect("load the character").source_pages,
    ]
    .concat();
    assert_eq!(source_pages.len(), 3);
    for page in source_pages {
        assert_eq!(page.responses[0].body, page.page_key.to_string().as_bytes());
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn load_entity_without_stored_body_waits_for_no_job(pool: PgPool) {
    let (anime_id, episode_id, character_id) = insert_entities_with_mal_pages(&pool).await;

    let _held_jobs = hold_page_body_jobs().await;
    let (anime_outcome, episode_outcome, character_outcome) = timeout(UNBLOCKED_LIMIT, async {
        tokio::join!(
            load_anime(&pool, anime_id),
            load_episode(&pool, episode_id),
            load_character(&pool, character_id),
        )
    })
    .await
    .expect("a load with nothing to decompress needs no job");

    assert_eq!(anime_outcome.expect("load the work").source_pages, []);
    assert_eq!(episode_outcome.expect("load the episode").source_pages, []);
    assert_eq!(
        character_outcome.expect("load the character").source_pages,
        []
    );
}
