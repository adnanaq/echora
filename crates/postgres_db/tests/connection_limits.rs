//! Integration tests for the time limits `connect_pool` sets and `run_migrations` turns off.
//!
//! `#[sqlx::test]` builds its own pool without any limit, so every test here opens the pool it
//! checks with `connect_pool`.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

use std::time::{Duration, Instant};

use postgres_db::{
    ACQUIRE_TIMEOUT, LOCK_TIMEOUT, OutboxListener, STATEMENT_TIMEOUT, connect_pool,
    insert_test_outbox_row, run_migrations,
};
use sqlx::error::DatabaseError;
use sqlx::migrate::Migrate as _;
use sqlx::{ConnectOptions as _, PgPool};
use tokio::time::timeout;

/// Longest a wait may run past its limit before the test counts the limit as missed.
const LIMIT_TOLERANCE: Duration = Duration::from_secs(3);

const LOCK_NOT_AVAILABLE: &str = "55P03";
const QUERY_CANCELED: &str = "57014";

async fn connect_limited_pool(test_pool: &PgPool) -> PgPool {
    let database_url = test_pool.connect_options().to_url_lossy();
    connect_pool(database_url.as_str(), 1)
        .await
        .expect("connect the limited pool")
}

/// Runs `statement` on `pool` and returns its SQLSTATE code with the time it took to fail.
async fn measure_failure(pool: &PgPool, statement: &'static str) -> (String, Duration) {
    let started_at = Instant::now();
    let statement_error = sqlx::raw_sql(statement)
        .execute(pool)
        .await
        .expect_err("the statement ends at a limit");
    let elapsed = started_at.elapsed();
    let sqlstate = statement_error
        .as_database_error()
        .and_then(DatabaseError::code)
        .expect("PostgreSQL ended the statement")
        .into_owned();
    (sqlstate, elapsed)
}

fn assert_ended_at_limit(elapsed: Duration, limit: Duration) {
    assert!(
        (limit..limit + LIMIT_TOLERANCE).contains(&elapsed),
        "expected an end at {limit:?}, took {elapsed:?}"
    );
}

async fn assert_pool_usable(pool: &PgPool) {
    let answer: i32 = sqlx::query_scalar("SELECT 1")
        .fetch_one(pool)
        .await
        .expect("the pool's only connection is free again");
    assert_eq!(answer, 1);
}

#[sqlx::test(migrations = false)]
async fn connect_pool_blocked_row_lock_ends_at_lock_timeout(pool: PgPool) {
    sqlx::raw_sql("CREATE TABLE locked_row (id int); INSERT INTO locked_row VALUES (1)")
        .execute(&pool)
        .await
        .expect("create the row");
    let limited_pool = connect_limited_pool(&pool).await;
    let mut lock_holder = pool.begin().await.expect("begin");
    sqlx::query("UPDATE locked_row SET id = 1")
        .execute(&mut *lock_holder)
        .await
        .expect("lock the row");

    let (sqlstate, elapsed) = measure_failure(&limited_pool, "UPDATE locked_row SET id = 2").await;

    assert_eq!(sqlstate, LOCK_NOT_AVAILABLE);
    assert_ended_at_limit(elapsed, LOCK_TIMEOUT);
    assert_pool_usable(&limited_pool).await;
}

#[sqlx::test(migrations = false)]
async fn connect_pool_blocked_advisory_lock_ends_at_lock_timeout(pool: PgPool) {
    let limited_pool = connect_limited_pool(&pool).await;
    let mut lock_holder = pool.begin().await.expect("begin");
    sqlx::query("SELECT pg_advisory_xact_lock(1)")
        .execute(&mut *lock_holder)
        .await
        .expect("take the lock");

    let (sqlstate, elapsed) =
        measure_failure(&limited_pool, "SELECT pg_advisory_xact_lock_shared(1)").await;

    assert_eq!(sqlstate, LOCK_NOT_AVAILABLE);
    assert_ended_at_limit(elapsed, LOCK_TIMEOUT);
    assert_pool_usable(&limited_pool).await;
}

#[sqlx::test(migrations = false)]
async fn connect_pool_slow_statement_ends_at_statement_timeout(pool: PgPool) {
    let limited_pool = connect_limited_pool(&pool).await;

    let (sqlstate, elapsed) = measure_failure(&limited_pool, "SELECT pg_sleep(60)").await;

    assert_eq!(sqlstate, QUERY_CANCELED);
    assert_ended_at_limit(elapsed, STATEMENT_TIMEOUT);
    assert_pool_usable(&limited_pool).await;
}

async fn read_listener_session(pool: &PgPool) -> i32 {
    sqlx::query_scalar(
        "SELECT pid FROM pg_stat_activity
         WHERE datname = current_database() AND query LIKE 'LISTEN %'",
    )
    .fetch_one(pool)
    .await
    .expect("read the listener's session")
}

#[sqlx::test(migrations = "./migrations")]
async fn connect_pool_idle_listener_outlives_statement_timeout(pool: PgPool) {
    let limited_pool = connect_limited_pool(&pool).await;
    let mut listener = OutboxListener::connect(&limited_pool)
        .await
        .expect("listen");
    let first_session = read_listener_session(&pool).await;

    let idle_wait = timeout(
        STATEMENT_TIMEOUT + Duration::from_secs(1),
        listener.wait_for_rows(),
    )
    .await;
    insert_test_outbox_row(&pool, "anime.updated", b"notice", None)
        .await
        .expect("insert outbox row");
    timeout(LIMIT_TOLERANCE, listener.wait_for_rows())
        .await
        .expect("the notification arrives")
        .expect("the listener still works");

    assert!(idle_wait.is_err(), "nothing ends an idle listener's wait");
    assert_eq!(
        read_listener_session(&pool).await,
        first_session,
        "the listener kept its connection"
    );
}

#[sqlx::test(migrations = false)]
async fn connect_pool_no_free_connection_fails_at_acquire_timeout(pool: PgPool) {
    let limited_pool = connect_limited_pool(&pool).await;
    let only_connection = limited_pool.acquire().await.expect("take the connection");
    let started_at = Instant::now();

    let acquire_error = limited_pool
        .acquire()
        .await
        .expect_err("the pool has no free connection");

    assert_ended_at_limit(started_at.elapsed(), ACQUIRE_TIMEOUT);
    assert!(matches!(acquire_error, sqlx::Error::PoolTimedOut));
    drop(only_connection);
    assert_pool_usable(&limited_pool).await;
}

/// An expired request drops its handler at any `await`, a slow `BEGIN` included. A transaction
/// left open by that would swallow the next save, which reports success and is never committed.
#[sqlx::test(migrations = false)]
async fn connect_pool_transaction_dropped_while_beginning_keeps_next_write(pool: PgPool) {
    sqlx::raw_sql("CREATE TABLE written_row (id int)")
        .execute(&pool)
        .await
        .expect("create the table");
    let limited_pool = connect_limited_pool(&pool).await;

    timeout(
        Duration::from_millis(200),
        limited_pool.begin_with("BEGIN; SELECT pg_sleep(0.5)"),
    )
    .await
    .expect_err("the wait is dropped while the transaction begins");
    sqlx::query("INSERT INTO written_row VALUES (1)")
        .execute(&limited_pool)
        .await
        .expect("write a row");

    let committed_rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM written_row")
        .fetch_one(&pool)
        .await
        .expect("count the rows another connection sees");
    assert_eq!(committed_rows, 1);
}

#[sqlx::test(migrations = false)]
async fn run_migrations_waiting_past_every_limit_still_applies_schema(pool: PgPool) {
    sqlx::raw_sql(
        "DO $$ BEGIN
             EXECUTE format('ALTER DATABASE %I SET lock_timeout = 1000', current_database());
             EXECUTE format('ALTER DATABASE %I SET statement_timeout = 1000', current_database());
         END $$",
    )
    .execute(&pool)
    .await
    .expect("set the database's own limits");
    let database_url = pool.connect_options().to_url_lossy();
    let mut other_service = pool.acquire().await.expect("connect");
    other_service.lock().await.expect("take the migration lock");
    let past_every_limit = STATEMENT_TIMEOUT + Duration::from_secs(1);

    let mut migration_run = Box::pin(run_migrations(database_url.as_str()));
    timeout(past_every_limit, &mut migration_run)
        .await
        .expect_err("the migrations wait for the lock without failing");
    other_service.unlock().await.expect("release the lock");
    migration_run
        .await
        .expect("migrations run once the lock is free");

    let has_schema: bool = sqlx::query_scalar("SELECT to_regclass('outbox') IS NOT NULL")
        .fetch_one(&pool)
        .await
        .expect("look up a migrated table");
    assert!(has_schema);
}
