//! Integration tests for the outbox relay's claim, mark, failure and release statements.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

use std::collections::HashSet;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use chrono::{DateTime, Utc};
use postgres_db::{
    OutboxListener, OutboxRowState, claim_outbox_rows, insert_test_outbox_row,
    mark_outbox_rows_published, read_outbox_row_state, record_outbox_publish_failures,
    release_outbox_claims,
};
use sqlx::PgPool;
use sqlx::postgres::PgPoolOptions;
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinSet;
use uuid::Uuid;

const CLAIM: Duration = Duration::from_secs(30);

async fn insert_outbox_rows(pool: &PgPool, row_count: usize) -> Vec<Uuid> {
    let mut outbox_ids = Vec::with_capacity(row_count);
    for _ in 0..row_count {
        let outbox_id =
            insert_test_outbox_row(pool, "anime.updated", &[0x0a, 0x01], Some("00-trace-01"))
                .await
                .expect("insert outbox row");
        outbox_ids.push(outbox_id);
    }
    outbox_ids
}

async fn expire_claims(pool: &PgPool, outbox_ids: &[Uuid]) {
    sqlx::query("UPDATE outbox SET claimed_until = now() - interval '1 second' WHERE id = ANY($1)")
        .bind(outbox_ids)
        .execute(pool)
        .await
        .expect("expire claims");
}

#[sqlx::test(migrations = "./migrations")]
async fn claim_outbox_rows_returns_due_rows_in_id_order_up_to_limit(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 5).await;

    let claimed_rows = claim_outbox_rows(&pool, 3, CLAIM).await.expect("claim");

    let claimed_ids: Vec<Uuid> = claimed_rows.iter().map(|row| row.outbox_id).collect();
    assert_eq!(claimed_ids, outbox_ids[..3]);
    assert_eq!(claimed_rows[0].subject, "anime.updated");
    assert_eq!(claimed_rows[0].payload, [0x0a, 0x01]);
    assert_eq!(claimed_rows[0].traceparent.as_deref(), Some("00-trace-01"));
    assert_eq!(claimed_rows[0].claimed_until, claimed_rows[2].claimed_until);
    assert!(
        read_outbox_row_state(&pool, outbox_ids[0])
            .await
            .expect("read outbox row")
            .is_claimed
    );
    assert!(
        !read_outbox_row_state(&pool, outbox_ids[4])
            .await
            .expect("read outbox row")
            .is_claimed
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn claim_outbox_rows_zero_limit_returns_empty_without_claiming(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 1).await;

    let claimed_rows = claim_outbox_rows(&pool, 0, CLAIM).await.expect("claim");

    assert_eq!(claimed_rows, []);
    assert!(
        !read_outbox_row_state(&pool, outbox_ids[0])
            .await
            .expect("read outbox row")
            .is_claimed
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn claim_outbox_rows_invalid_duration_returns_invalid_argument(pool: PgPool) {
    let cases = [
        (Duration::ZERO, "must be greater than zero"),
        (Duration::from_nanos(1), "sub-microsecond precision"),
        (Duration::MAX, "exceeds PostgreSQL INTERVAL"),
    ];
    for (invalid_duration, expected_fragment) in cases {
        let claim_error = claim_outbox_rows(&pool, 10, invalid_duration)
            .await
            .expect_err("invalid claim duration");
        assert!(
            claim_error.is_invalid_argument(),
            "{invalid_duration:?}: {claim_error}"
        );
        assert!(
            claim_error.to_string().contains(expected_fragment),
            "{invalid_duration:?}: {claim_error}"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn claim_outbox_rows_skips_claimed_rows_until_claim_runs_out(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("first claim");

    let claimed_again = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("second claim");
    expire_claims(&pool, &outbox_ids[..1]).await;
    let claimed_after_expiry = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("third claim");

    assert_eq!(claimed_again, []);
    let expired_ids: Vec<Uuid> = claimed_after_expiry
        .iter()
        .map(|row| row.outbox_id)
        .collect();
    assert_eq!(expired_ids, outbox_ids[..1]);
}

#[sqlx::test(migrations = "./migrations")]
async fn claim_outbox_rows_concurrent_relays_never_claim_same_row(pool: PgPool) {
    insert_outbox_rows(&pool, 300).await;

    let mut relay_tasks = JoinSet::new();
    for _ in 0..6 {
        let pool = pool.clone();
        relay_tasks.spawn(async move {
            let mut claimed_ids = Vec::new();
            loop {
                let claimed_rows = claim_outbox_rows(&pool, 25, CLAIM).await.expect("claim");
                if claimed_rows.is_empty() {
                    return claimed_ids;
                }
                claimed_ids.extend(claimed_rows.into_iter().map(|row| row.outbox_id));
            }
        });
    }
    let mut every_claimed_id = Vec::new();
    while let Some(relay_claim) = relay_tasks.join_next().await {
        every_claimed_id.extend(relay_claim.expect("relay task"));
    }

    let distinct_ids: HashSet<Uuid> = every_claimed_id.iter().copied().collect();
    assert_eq!(every_claimed_id.len(), 300);
    assert_eq!(distinct_ids.len(), 300);
}

#[sqlx::test(migrations = "./migrations")]
async fn mark_outbox_rows_published_takes_rows_out_of_queue_and_preserves_first_timestamp(
    pool: PgPool,
) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");

    mark_outbox_rows_published(&pool, &outbox_ids[..1])
        .await
        .expect("mark");
    mark_outbox_rows_published(&pool, &[])
        .await
        .expect("mark nothing");
    let first_published_at: DateTime<Utc> =
        sqlx::query_scalar("SELECT published_at FROM outbox WHERE id = $1")
            .bind(outbox_ids[0])
            .fetch_one(&pool)
            .await
            .expect("read published_at");
    mark_outbox_rows_published(&pool, &outbox_ids[..1])
        .await
        .expect("repeat mark");
    let second_published_at: DateTime<Utc> =
        sqlx::query_scalar("SELECT published_at FROM outbox WHERE id = $1")
            .bind(outbox_ids[0])
            .fetch_one(&pool)
            .await
            .expect("read published_at again");
    let published_state = read_outbox_row_state(&pool, outbox_ids[0])
        .await
        .expect("read outbox row");
    expire_claims(&pool, &outbox_ids).await;
    let claimed_rows = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("claim again");

    assert_eq!(first_published_at, second_published_at);
    assert_eq!(
        published_state,
        OutboxRowState {
            is_claimed: false,
            is_published: true,
            is_parked: false,
            publish_failures: 0,
        }
    );
    let claimed_ids: Vec<Uuid> = claimed_rows.iter().map(|row| row.outbox_id).collect();
    assert_eq!(claimed_ids, outbox_ids[1..]);
}

#[sqlx::test(migrations = "./migrations")]
async fn record_outbox_publish_failures_counts_parks_and_clears_claim_at_limit(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    sqlx::query("UPDATE outbox SET publish_failures = 2 WHERE id = $1")
        .bind(outbox_ids[0])
        .execute(&pool)
        .await
        .expect("set earlier failures");
    let claimed_rows = claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");
    let claimed_until = claimed_rows[0].claimed_until;

    let parked_rows = record_outbox_publish_failures(&pool, &outbox_ids, claimed_until, 3)
        .await
        .expect("record failures");
    let no_parked_rows = record_outbox_publish_failures(&pool, &[], claimed_until, 3)
        .await
        .expect("record nothing");
    let parked_state = read_outbox_row_state(&pool, outbox_ids[0])
        .await
        .expect("read outbox row");
    let retrying_state = read_outbox_row_state(&pool, outbox_ids[1])
        .await
        .expect("read outbox row");
    expire_claims(&pool, &outbox_ids[1..]).await;
    let claimed_again = claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");

    assert_eq!(parked_rows.len(), 1);
    assert_eq!(parked_rows[0].outbox_id, outbox_ids[0]);
    assert_eq!(parked_rows[0].subject, "anime.updated");
    assert_eq!(parked_rows[0].publish_failures, 3);
    assert_eq!(no_parked_rows, []);
    assert_eq!(
        parked_state,
        OutboxRowState {
            is_claimed: false,
            is_published: false,
            is_parked: true,
            publish_failures: 3,
        }
    );
    assert_eq!(
        retrying_state,
        OutboxRowState {
            is_claimed: true,
            is_published: false,
            is_parked: false,
            publish_failures: 1,
        }
    );
    let claimed_ids: Vec<Uuid> = claimed_again.iter().map(|row| row.outbox_id).collect();
    assert_eq!(
        claimed_ids,
        outbox_ids[1..],
        "a parked row is never claimed"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn record_outbox_publish_failures_non_positive_limit_returns_invalid_argument(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 1).await;
    let claimed_rows = claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");
    let claimed_until = claimed_rows[0].claimed_until;

    for invalid_limit in [0, -1] {
        let failure_error =
            record_outbox_publish_failures(&pool, &outbox_ids, claimed_until, invalid_limit)
                .await
                .expect_err("non-positive max_failures");
        assert!(
            failure_error.is_invalid_argument(),
            "{invalid_limit}: {failure_error}"
        );
        assert!(
            failure_error
                .to_string()
                .contains(&format!("must be at least 1, got {invalid_limit}")),
            "{invalid_limit}: {failure_error}"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn record_outbox_publish_failures_ignores_published_parked_and_stale_claim_rows(
    pool: PgPool,
) {
    let outbox_ids = insert_outbox_rows(&pool, 3).await;
    let first_claim = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("first claim");
    let stale_claimed_until = first_claim[0].claimed_until;

    // Row 0 is published by another relay.
    mark_outbox_rows_published(&pool, &outbox_ids[..1])
        .await
        .expect("publish row 0");
    // Row 1 is parked at limit 1.
    let initial_parked =
        record_outbox_publish_failures(&pool, &outbox_ids[1..2], stale_claimed_until, 1)
            .await
            .expect("park row 1");
    assert_eq!(initial_parked.len(), 1);
    // Row 2 expires and is re-claimed by another relay with a newer lease.
    expire_claims(&pool, &outbox_ids[2..3]).await;
    let second_claim = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("second claim");
    assert_eq!(second_claim.len(), 1);
    assert_ne!(second_claim[0].claimed_until, stale_claimed_until);

    let duplicate_parked =
        record_outbox_publish_failures(&pool, &outbox_ids, stale_claimed_until, 1)
            .await
            .expect("stale failure record");
    let unpark_attempt =
        record_outbox_publish_failures(&pool, &outbox_ids[1..2], stale_claimed_until, 10)
            .await
            .expect("higher limit on parked row");

    assert_eq!(duplicate_parked, []);
    assert_eq!(unpark_attempt, []);
    assert_eq!(
        read_outbox_row_state(&pool, outbox_ids[0])
            .await
            .expect("read outbox row"),
        OutboxRowState {
            is_claimed: false,
            is_published: true,
            is_parked: false,
            publish_failures: 0,
        }
    );
    assert_eq!(
        read_outbox_row_state(&pool, outbox_ids[1])
            .await
            .expect("read outbox row"),
        OutboxRowState {
            is_claimed: false,
            is_published: false,
            is_parked: true,
            publish_failures: 1,
        }
    );
    assert_eq!(
        read_outbox_row_state(&pool, outbox_ids[2])
            .await
            .expect("read outbox row"),
        OutboxRowState {
            is_claimed: true,
            is_published: false,
            is_parked: false,
            publish_failures: 0,
        }
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn release_outbox_claims_makes_rows_claimable_at_once_without_failure(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    let claimed_rows = claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");
    let claimed_until = claimed_rows[0].claimed_until;
    mark_outbox_rows_published(&pool, &outbox_ids[1..])
        .await
        .expect("mark");

    release_outbox_claims(&pool, &outbox_ids, claimed_until)
        .await
        .expect("release");
    release_outbox_claims(&pool, &[], claimed_until)
        .await
        .expect("release nothing");
    let claimed_again = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("claim again");

    let claimed_ids: Vec<Uuid> = claimed_again.iter().map(|row| row.outbox_id).collect();
    assert_eq!(claimed_ids, outbox_ids[..1]);
    assert_eq!(
        read_outbox_row_state(&pool, outbox_ids[0])
            .await
            .expect("read outbox row")
            .publish_failures,
        0
    );
    assert!(
        read_outbox_row_state(&pool, outbox_ids[1])
            .await
            .expect("read outbox row")
            .is_published
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn release_outbox_claims_ignores_stale_claim_and_parked_rows(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    let first_claim = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("first claim");
    let stale_claimed_until = first_claim[0].claimed_until;

    // Row 0 expires and is re-claimed by another relay.
    expire_claims(&pool, &outbox_ids[..1]).await;
    let second_claim = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("second claim");
    assert_eq!(second_claim.len(), 1);
    // Row 1 is parked.
    record_outbox_publish_failures(&pool, &outbox_ids[1..], stale_claimed_until, 1)
        .await
        .expect("park row 1");

    release_outbox_claims(&pool, &outbox_ids, stale_claimed_until)
        .await
        .expect("stale release");

    assert_eq!(
        read_outbox_row_state(&pool, outbox_ids[0])
            .await
            .expect("read outbox row"),
        OutboxRowState {
            is_claimed: true,
            is_published: false,
            is_parked: false,
            publish_failures: 0,
        }
    );
    assert_eq!(
        read_outbox_row_state(&pool, outbox_ids[1])
            .await
            .expect("read outbox row"),
        OutboxRowState {
            is_claimed: false,
            is_published: false,
            is_parked: true,
            publish_failures: 1,
        }
    );
    assert_eq!(
        claim_outbox_rows(&pool, 10, CLAIM).await.expect("reclaim"),
        []
    );
}

/// Longest a listener takes to report rows it was notified of.
const WAKE_LIMIT: Duration = Duration::from_secs(3);

async fn cut_listener_session(pool: &PgPool) {
    sqlx::query(
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity
         WHERE datname = current_database() AND query LIKE 'LISTEN %'",
    )
    .execute(pool)
    .await
    .expect("cut the listener's connection");
}

async fn wait_for_report(listener: &mut OutboxListener) {
    tokio::time::timeout(WAKE_LIMIT, listener.wait_for_rows())
        .await
        .expect("the listener reports rows")
        .expect("the listener keeps working");
}

#[sqlx::test(migrations = "./migrations")]
async fn wait_for_rows_connection_lost_after_notification_reports_both(pool: PgPool) {
    let mut listener = OutboxListener::connect(&pool).await.expect("listen");
    insert_outbox_rows(&pool, 1).await;
    cut_listener_session(&pool).await;
    // Lets both the notification and the end of the connection arrive before the first wait.
    tokio::time::sleep(Duration::from_millis(500)).await;

    wait_for_report(&mut listener).await;
    wait_for_report(&mut listener).await;

    insert_outbox_rows(&pool, 1).await;
    wait_for_report(&mut listener).await;
}

#[sqlx::test(migrations = "./migrations")]
async fn connect_full_pool_still_listens(pool: PgPool) {
    let full_pool = PgPoolOptions::new()
        .max_connections(1)
        .connect_with((*pool.connect_options()).clone())
        .await
        .expect("connect the full pool");
    let only_connection = full_pool.acquire().await.expect("take the connection");

    let mut listener = OutboxListener::connect(&full_pool).await.expect("listen");
    insert_outbox_rows(&pool, 1).await;

    wait_for_report(&mut listener).await;
    drop(only_connection);
}

#[sqlx::test(migrations = "./migrations")]
async fn wait_for_rows_proxy_without_server_fails_instead_of_retrying_forever(pool: PgPool) {
    let server_options = pool.connect_options();
    let server_address = (
        server_options.get_host().to_owned(),
        server_options.get_port(),
    );
    let proxy = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("open the proxy");
    let proxy_port = proxy.local_addr().expect("read the proxy's port").port();
    let is_server_gone = Arc::new(AtomicBool::new(false));
    let drops_clients = Arc::clone(&is_server_gone);
    let proxy_task = tokio::spawn(async move {
        let mut open_streams = JoinSet::new();
        loop {
            let (mut client, _) = proxy.accept().await.expect("accept a client");
            // A proxy that lost its server still accepts a client, then hangs up.
            if drops_clients.load(Ordering::SeqCst) {
                continue;
            }
            let mut server = TcpStream::connect(&server_address)
                .await
                .expect("reach PostgreSQL");
            open_streams.spawn(async move {
                tokio::io::copy_bidirectional(&mut client, &mut server).await
            });
        }
    });
    let proxied_pool = PgPoolOptions::new()
        .max_connections(1)
        .connect_with(
            server_options
                .as_ref()
                .clone()
                .host("127.0.0.1")
                .port(proxy_port),
        )
        .await
        .expect("connect through the proxy");
    let mut listener = OutboxListener::connect(&proxied_pool)
        .await
        .expect("listen");

    is_server_gone.store(true, Ordering::SeqCst);
    cut_listener_session(&pool).await;

    tokio::time::timeout(WAKE_LIMIT, listener.wait_for_rows())
        .await
        .expect("the listener gives up")
        .expect_err("no connection can be opened");
    proxy_task.abort();
}
