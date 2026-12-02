//! The transactional outbox: writing event rows, and the statements the relay runs.
//!
//! A save writes its events here in the same transaction as the change they report. The
//! PostgreSQL Service's relay then publishes them to NATS in three short statements, none
//! of which holds a transaction open while NATS answers:
//!
//! - [`claim_outbox_rows`] marks a batch of unpublished rows as claimed for a while;
//! - [`mark_outbox_rows_published`] records the rows NATS confirmed;
//! - [`record_outbox_publish_failures`] counts refused rows and parks those that reached the
//!   limit, and [`release_outbox_claims`] hands back rows NATS could not be reached for.

use std::time::Duration;

use chrono::{DateTime, Utc};
use echora_protos::events_proto::v1::CatalogueEvent;
use prost::Message as _;
use sqlx::{PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::{Error, to_proto_timestamp};

/// An unpublished outbox row a relay claimed, with what it needs to publish it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimedOutboxRow {
    /// Row ID (`UUIDv7`), also used as `Nats-Msg-Id`.
    pub outbox_id: Uuid,
    /// The NATS subject, such as `anime.updated`.
    pub subject: String,
    /// The serialized protobuf event.
    pub payload: Vec<u8>,
    /// The W3C `traceparent` of the save that wrote the row, when it had one.
    pub traceparent: Option<String>,
    /// Lease timestamp set by the claim, passed back to fence failure and release updates.
    pub claimed_until: DateTime<Utc>,
}

/// An outbox row parked after too many refused sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParkedOutboxRow {
    /// The row's ID.
    pub outbox_id: Uuid,
    /// The NATS subject the row could not be published to.
    pub subject: String,
    /// How many sends JetStream refused, the last one included.
    pub publish_failures: i32,
}

/// Validates that `claim_duration` is positive and fits PostgreSQL's microsecond `INTERVAL`.
fn validate_claim_duration(claim_duration: Duration) -> Result<(), Error> {
    if claim_duration.is_zero() {
        return Err(Error::invalid_argument(
            "claim_duration must be greater than zero, got 0s",
        ));
    }
    if i64::try_from(claim_duration.as_micros()).is_err() {
        return Err(Error::invalid_argument(format!(
            "claim_duration {claim_duration:?} exceeds PostgreSQL INTERVAL microsecond range (max {} us)",
            i64::MAX
        )));
    }
    if !claim_duration.subsec_nanos().is_multiple_of(1_000) {
        return Err(Error::invalid_argument(format!(
            "claim_duration {claim_duration:?} has sub-microsecond precision, which PostgreSQL INTERVAL does not support"
        )));
    }
    Ok(())
}

/// Claims up to `row_limit` unpublished rows for `claim_duration` and returns them in ID order.
///
/// A row is due when it is neither published nor parked and no claim on it is running.
/// `FOR UPDATE SKIP LOCKED` lets several relays claim at once without taking the same row.
/// Every row claimed in one call receives the same `claimed_until` lease timestamp, which
/// the caller passes back to [`record_outbox_publish_failures`] and [`release_outbox_claims`]
/// so a stalled relay cannot overwrite a newer claim.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// use std::time::Duration;
///
/// let claimed_rows = postgres_db::claim_outbox_rows(pool, 100, Duration::from_secs(30)).await?;
/// assert!(claimed_rows.len() <= 100);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `claim_duration` is zero, has sub-microsecond
/// precision, or exceeds PostgreSQL's `INTERVAL` microsecond range. Returns a database error
/// when the statement fails.
pub async fn claim_outbox_rows(
    pool: &PgPool,
    row_limit: u32,
    claim_duration: Duration,
) -> Result<Vec<ClaimedOutboxRow>, Error> {
    validate_claim_duration(claim_duration)?;
    if row_limit == 0 {
        return Ok(Vec::new());
    }
    let claimed_rows = sqlx::query_as!(
        ClaimedOutboxRow,
        r#"
        WITH claimed AS (
            UPDATE outbox SET claimed_until = now() + $2
            WHERE id IN (
                SELECT id FROM outbox
                WHERE published_at IS NULL AND parked_at IS NULL
                  AND (claimed_until IS NULL OR claimed_until < now())
                ORDER BY id
                LIMIT $1
                FOR UPDATE SKIP LOCKED
            )
            RETURNING id, subject, payload, traceparent, claimed_until
        )
        SELECT id AS outbox_id, subject, payload, traceparent, claimed_until AS "claimed_until!"
        FROM claimed ORDER BY id
        "#,
        i64::from(row_limit),
        claim_duration as _,
    )
    .fetch_all(pool)
    .await?;
    Ok(claimed_rows)
}

/// Records that NATS confirmed each unpublished row of `outbox_ids`.
///
/// Rows that were already marked published keep their original `published_at` timestamp.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool, outbox_id: uuid::Uuid) -> Result<(), postgres_db::Error> {
/// postgres_db::mark_outbox_rows_published(pool, &[outbox_id]).await?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a database error when the statement fails.
pub async fn mark_outbox_rows_published(pool: &PgPool, outbox_ids: &[Uuid]) -> Result<(), Error> {
    if outbox_ids.is_empty() {
        return Ok(());
    }
    sqlx::query!(
        "UPDATE outbox
         SET published_at = now(), claimed_until = NULL, parked_at = NULL
         WHERE id = ANY($1) AND published_at IS NULL",
        outbox_ids,
    )
    .execute(pool)
    .await?;
    Ok(())
}

/// Counts one refused send per claimed row, and parks rows that reach `max_failures`.
///
/// Only unpublished, unparked rows still holding `claimed_until` are updated, so a stalled
/// relay cannot park an already-published row, double-park a row, or corrupt a newer claim.
/// A refused row below `max_failures` keeps its claim until expiry; a parked row clears
/// `claimed_until` so clearing `parked_at` and `publish_failures` makes it claimable at once.
///
/// # Examples
///
/// ```no_run
/// # async fn example(
/// #     pool: &sqlx::PgPool,
/// #     outbox_id: uuid::Uuid,
/// #     claimed_until: chrono::DateTime<chrono::Utc>,
/// # ) -> Result<(), postgres_db::Error> {
/// let parked_rows =
///     postgres_db::record_outbox_publish_failures(pool, &[outbox_id], claimed_until, 10).await?;
/// for parked_row in parked_rows {
///     assert!(parked_row.publish_failures >= 10);
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `max_failures` is less than 1, or a database error
/// when the statement fails.
pub async fn record_outbox_publish_failures(
    pool: &PgPool,
    outbox_ids: &[Uuid],
    claimed_until: DateTime<Utc>,
    max_failures: i32,
) -> Result<Vec<ParkedOutboxRow>, Error> {
    if max_failures < 1 {
        return Err(Error::invalid_argument(format!(
            "max_failures must be at least 1, got {max_failures}"
        )));
    }
    if outbox_ids.is_empty() {
        return Ok(Vec::new());
    }
    let parked_rows = sqlx::query_as!(
        ParkedOutboxRow,
        r#"
        WITH failed AS (
            UPDATE outbox
            SET publish_failures = publish_failures + 1,
                parked_at = CASE WHEN publish_failures + 1 >= $2 THEN now() END,
                claimed_until = CASE WHEN publish_failures + 1 >= $2 THEN NULL ELSE claimed_until END
            WHERE id = ANY($1)
              AND published_at IS NULL
              AND parked_at IS NULL
              AND claimed_until = $3
            RETURNING id, subject, publish_failures, parked_at
        )
        SELECT id AS outbox_id, subject, publish_failures FROM failed
        WHERE parked_at IS NOT NULL
        ORDER BY id
        "#,
        outbox_ids,
        max_failures,
        claimed_until,
    )
    .fetch_all(pool)
    .await?;
    Ok(parked_rows)
}

/// Ends the claim `claimed_until` on each row of `outbox_ids`, so the next claim takes it at once.
///
/// For rows that NATS could not be reached for. Only unpublished, unparked rows still holding
/// `claimed_until` are cleared, so a stalled relay cannot wipe another relay's active lease.
///
/// # Examples
///
/// ```no_run
/// # async fn example(
/// #     pool: &sqlx::PgPool,
/// #     outbox_id: uuid::Uuid,
/// #     claimed_until: chrono::DateTime<chrono::Utc>,
/// # ) -> Result<(), postgres_db::Error> {
/// postgres_db::release_outbox_claims(pool, &[outbox_id], claimed_until).await?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a database error when the statement fails.
pub async fn release_outbox_claims(
    pool: &PgPool,
    outbox_ids: &[Uuid],
    claimed_until: DateTime<Utc>,
) -> Result<(), Error> {
    if outbox_ids.is_empty() {
        return Ok(());
    }
    sqlx::query!(
        "UPDATE outbox SET claimed_until = NULL
         WHERE id = ANY($1)
           AND published_at IS NULL
           AND parked_at IS NULL
           AND claimed_until = $2",
        outbox_ids,
        claimed_until,
    )
    .execute(pool)
    .await?;
    Ok(())
}

/// Where one outbox row stands in the relay's queue, for tests.
#[cfg(feature = "test-util")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutboxRowState {
    /// A relay's claim on the row is still running.
    pub is_claimed: bool,
    /// NATS confirmed the row.
    pub is_published: bool,
    /// The row was parked after too many refused sends.
    pub is_parked: bool,
    /// How many sends JetStream refused.
    pub publish_failures: i32,
}

/// Writes one outbox row on `subject`, as a save would, and returns its ID.
///
/// For tests of the relay in this and other crates. The row reports a new entity at
/// version 1, and goes through the same insert the saves use.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// let outbox_id =
///     postgres_db::insert_test_outbox_row(pool, "anime.updated", b"notice", None).await?;
/// let row_state = postgres_db::read_outbox_row_state(pool, outbox_id).await?;
/// assert!(!row_state.is_published);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a database error when the insert fails.
#[cfg(feature = "test-util")]
pub async fn insert_test_outbox_row(
    pool: &PgPool,
    subject: &str,
    payload: &[u8],
    traceparent: Option<&str>,
) -> Result<Uuid, Error> {
    let outbox_id = Uuid::now_v7();
    let mut transaction = pool.begin().await?;
    insert_outbox_row(
        &mut transaction,
        outbox_id,
        subject,
        Uuid::now_v7(),
        1,
        payload,
        traceparent,
    )
    .await?;
    transaction.commit().await?;
    Ok(outbox_id)
}

/// Reads where the outbox row `outbox_id` stands in the relay's queue.
///
/// For tests of the relay in this and other crates.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool, outbox_id: uuid::Uuid) -> Result<(), postgres_db::Error> {
/// let row_state = postgres_db::read_outbox_row_state(pool, outbox_id).await?;
/// assert!(row_state.publish_failures >= 0);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a not-found error when no row has `outbox_id`, or a database error when the
/// query fails.
#[cfg(feature = "test-util")]
pub async fn read_outbox_row_state(
    pool: &PgPool,
    outbox_id: Uuid,
) -> Result<OutboxRowState, Error> {
    let row_state = sqlx::query_as!(
        OutboxRowState,
        r#"
        SELECT coalesce(claimed_until > now(), false) AS "is_claimed!",
               published_at IS NOT NULL AS "is_published!",
               parked_at IS NOT NULL AS "is_parked!",
               publish_failures
        FROM outbox
        WHERE id = $1
        "#,
        outbox_id,
    )
    .fetch_one(pool)
    .await?;
    Ok(row_state)
}

/// Inserts one outbox row with its payload and trace context.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn insert_outbox_row(
    tx: &mut Transaction<'_, Postgres>,
    event_id: Uuid,
    subject: &str,
    entity_id: Uuid,
    version: i64,
    payload: &[u8],
    traceparent: Option<&str>,
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        INSERT INTO outbox (id, subject, entity_id, version, payload, traceparent)
        VALUES ($1, $2, $3, $4, $5, $6)
        "#,
        event_id,
        subject,
        entity_id,
        version,
        payload,
        traceparent,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Writes a `CatalogueEvent` outbox row for a work, an episode or a character.
///
/// Episode events carry their work's ID in `anime_id`.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn insert_catalogue_outbox_event(
    tx: &mut Transaction<'_, Postgres>,
    subject: &str,
    entity_id: Uuid,
    version: i64,
    anime_id: Option<Uuid>,
    saved_at: DateTime<Utc>,
    traceparent: Option<&str>,
) -> Result<(), Error> {
    let event_id = Uuid::now_v7();
    let payload = CatalogueEvent {
        event_id: event_id.to_string(),
        saved_at: Some(to_proto_timestamp(saved_at)),
        entity_id: entity_id.to_string(),
        version,
        anime_id: anime_id.map(|id| id.to_string()),
    }
    .encode_to_vec();
    insert_outbox_row(
        tx,
        event_id,
        subject,
        entity_id,
        version,
        &payload,
        traceparent,
    )
    .await
}
