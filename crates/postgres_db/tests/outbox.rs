//! Integration tests for the outbox relay's claim, mark, failure and release statements.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

use std::collections::HashSet;
use std::time::Duration;

use postgres_db::{
    OutboxRowState, claim_outbox_rows, insert_test_outbox_row, mark_outbox_rows_published,
    read_outbox_row_state, record_outbox_publish_failures, release_outbox_claims,
};
use sqlx::PgPool;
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

async fn read_row_state(pool: &PgPool, outbox_id: Uuid) -> OutboxRowState {
    read_outbox_row_state(pool, outbox_id)
        .await
        .expect("read outbox row")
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
    assert!(read_row_state(&pool, outbox_ids[0]).await.is_claimed);
    assert!(!read_row_state(&pool, outbox_ids[4]).await.is_claimed);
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

    let relay_claims = (0..6).map(|_| {
        let pool = pool.clone();
        tokio::spawn(async move {
            let mut claimed_ids = Vec::new();
            loop {
                let claimed_rows = claim_outbox_rows(&pool, 25, CLAIM).await.expect("claim");
                if claimed_rows.is_empty() {
                    return claimed_ids;
                }
                claimed_ids.extend(claimed_rows.into_iter().map(|row| row.outbox_id));
            }
        })
    });
    let mut every_claimed_id = Vec::new();
    for relay_claim in relay_claims {
        every_claimed_id.extend(relay_claim.await.expect("relay task"));
    }

    let distinct_ids: HashSet<Uuid> = every_claimed_id.iter().copied().collect();
    assert_eq!(every_claimed_id.len(), 300);
    assert_eq!(distinct_ids.len(), 300);
}

#[sqlx::test(migrations = "./migrations")]
async fn mark_outbox_rows_published_takes_rows_out_of_queue(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");

    mark_outbox_rows_published(&pool, &outbox_ids[..1])
        .await
        .expect("mark");
    mark_outbox_rows_published(&pool, &[])
        .await
        .expect("mark nothing");
    let published_state = read_row_state(&pool, outbox_ids[0]).await;
    expire_claims(&pool, &outbox_ids).await;
    let claimed_rows = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("claim again");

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
async fn record_outbox_publish_failures_counts_and_parks_at_limit(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    sqlx::query("UPDATE outbox SET publish_failures = 2 WHERE id = $1")
        .bind(outbox_ids[0])
        .execute(&pool)
        .await
        .expect("set earlier failures");

    let parked_rows = record_outbox_publish_failures(&pool, &outbox_ids, 3)
        .await
        .expect("record failures");
    let no_parked_rows = record_outbox_publish_failures(&pool, &[], 3)
        .await
        .expect("record nothing");
    expire_claims(&pool, &outbox_ids).await;
    let claimed_rows = claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");

    assert_eq!(parked_rows.len(), 1);
    assert_eq!(parked_rows[0].outbox_id, outbox_ids[0]);
    assert_eq!(parked_rows[0].subject, "anime.updated");
    assert_eq!(parked_rows[0].publish_failures, 3);
    assert_eq!(no_parked_rows, []);
    assert_eq!(
        read_row_state(&pool, outbox_ids[1]).await.publish_failures,
        1
    );
    let claimed_ids: Vec<Uuid> = claimed_rows.iter().map(|row| row.outbox_id).collect();
    assert_eq!(
        claimed_ids,
        outbox_ids[1..],
        "a parked row is never claimed"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn release_outbox_claims_makes_rows_claimable_at_once_without_failure(pool: PgPool) {
    let outbox_ids = insert_outbox_rows(&pool, 2).await;
    claim_outbox_rows(&pool, 10, CLAIM).await.expect("claim");
    mark_outbox_rows_published(&pool, &outbox_ids[1..])
        .await
        .expect("mark");

    release_outbox_claims(&pool, &outbox_ids)
        .await
        .expect("release");
    release_outbox_claims(&pool, &[])
        .await
        .expect("release nothing");
    let claimed_rows = claim_outbox_rows(&pool, 10, CLAIM)
        .await
        .expect("claim again");

    let claimed_ids: Vec<Uuid> = claimed_rows.iter().map(|row| row.outbox_id).collect();
    assert_eq!(claimed_ids, outbox_ids[..1]);
    assert_eq!(
        read_row_state(&pool, outbox_ids[0]).await.publish_failures,
        0
    );
    assert!(read_row_state(&pool, outbox_ids[1]).await.is_published);
}
