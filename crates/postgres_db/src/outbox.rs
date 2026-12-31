//! The transactional outbox: writing event rows, and the statements the relay runs.
//!
//! A save writes its events here in the same transaction as the change they report. It
//! describes each one as an [`OutboxEvent`], and the caller's [`EventEncoder`] picks the
//! subject and the bytes to store, so this crate knows neither the wire format nor NATS. The
//! PostgreSQL Service's relay then publishes them to NATS in three short statements, none
//! of which holds a transaction open while NATS answers:
//!
//! - [`claim_outbox_rows`] marks a batch of unpublished rows as claimed for a while;
//! - [`mark_outbox_rows_published`] records the rows NATS confirmed;
//! - [`record_outbox_publish_failures`] counts refused rows and parks those that reached the
//!   limit, and [`release_outbox_claims`] hands back rows NATS could not be reached for.
//!
//! Each insert also notifies every [`OutboxListener`], so a relay learns of new rows when their
//! transaction commits.

use std::time::Duration;

use chrono::{DateTime, Utc};
use echora_domain::{AnimeStatus, CatalogueChange, EntityType};
use sqlx::postgres::PgListener;
use sqlx::{PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::Error;
use crate::error::ErrorKind;

/// PostgreSQL notification channel that reports new outbox rows.
const OUTBOX_CHANNEL: &str = "outbox";

/// An event a write reports, before an [`EventEncoder`] turns it into a stored message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutboxEvent<'a> {
    /// A work, an episode or a character was created, updated or deleted.
    EntityChanged {
        /// Kind of entity that changed.
        entity_type: EntityType,
        /// What happened to the entity.
        catalogue_change: CatalogueChange,
        /// The changed entity.
        entity_id: Uuid,
        /// The entity's version after the change.
        version: i64,
        /// The episode's work. Works and characters have none.
        anime_id: Option<Uuid>,
    },
    /// A merged work's airing status changed.
    AnimeStatusChanged {
        /// The work whose status changed.
        anime_id: Uuid,
        /// The work's version after the change.
        version: i64,
        /// The work's title after the change.
        anime_title: &'a str,
        /// Status before the change.
        previous_status: AnimeStatus,
        /// Status after the change.
        current_status: AnimeStatus,
    },
    /// An episode's air time passed.
    EpisodeAired {
        /// The episode that aired.
        episode_id: Uuid,
        /// The episode's version, which an airing does not raise.
        version: i64,
        /// The episode's work.
        anime_id: Uuid,
        /// The work's title, empty while the work has none.
        anime_title: &'a str,
        /// The episode's number within its work.
        episode_number: i32,
        /// When the episode aired.
        aired_at: DateTime<Utc>,
    },
}

impl OutboxEvent<'_> {
    /// Returns the ID and version of the entity the event is about.
    const fn get_entity_version(&self) -> (Uuid, i64) {
        match *self {
            Self::EntityChanged {
                entity_id, version, ..
            }
            | Self::AnimeStatusChanged {
                anime_id: entity_id,
                version,
                ..
            }
            | Self::EpisodeAired {
                episode_id: entity_id,
                version,
                ..
            } => (entity_id, version),
        }
    }
}

/// The subject and bytes an [`EventEncoder`] built for one event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedEvent {
    /// The NATS subject the relay publishes the event to, such as `anime.updated`.
    pub subject: &'static str,
    /// The serialized event.
    pub payload: Vec<u8>,
}

/// Turns the events of a write into the messages the outbox stores.
///
/// Every function that writes events takes one. It calls the encoder inside its transaction,
/// after the change it reports, so the message holds the version and time that commit with it.
///
/// # Examples
///
/// ```
/// use chrono::{DateTime, Utc};
/// use postgres_db::{EncodedEvent, EventEncoder, OutboxEvent};
/// use uuid::Uuid;
///
/// /// Stores each event's ID as its message.
/// struct EventIdEncoder;
///
/// impl EventEncoder for EventIdEncoder {
///     fn encode_event(
///         &self,
///         event_id: Uuid,
///         _saved_at: DateTime<Utc>,
///         _event: &OutboxEvent<'_>,
///     ) -> EncodedEvent {
///         EncodedEvent { subject: "example.event", payload: event_id.into_bytes().to_vec() }
///     }
/// }
/// ```
pub trait EventEncoder: Sync {
    /// Builds the subject and message of `event`.
    ///
    /// `event_id` is the ID of the outbox row, which the relay also sends as `Nats-Msg-Id`.
    /// `saved_at` is the transaction time of the write.
    fn encode_event(
        &self,
        event_id: Uuid,
        saved_at: DateTime<Utc>,
        event: &OutboxEvent<'_>,
    ) -> EncodedEvent;
}

/// An unpublished outbox row a relay claimed, with what it needs to publish it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaimedOutboxRow {
    /// Row ID (`UUIDv7`), also used as `Nats-Msg-Id`.
    pub outbox_id: Uuid,
    /// The NATS subject, such as `anime.updated`.
    pub subject: String,
    /// The event's bytes, as the [`EventEncoder`] built them.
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
        return Err(Error::new(ErrorKind::InvalidArgument(
            "claim_duration must be greater than zero, got 0s".to_owned(),
        )));
    }
    if i64::try_from(claim_duration.as_micros()).is_err() {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "claim_duration {claim_duration:?} exceeds PostgreSQL INTERVAL microsecond range (max {} us)",
            i64::MAX
        ))));
    }
    if !claim_duration.subsec_nanos().is_multiple_of(1_000) {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "claim_duration {claim_duration:?} has sub-microsecond precision, which PostgreSQL INTERVAL does not support"
        ))));
    }
    Ok(())
}

/// Reports when transactions that wrote outbox rows commit.
///
/// The listener opens one connection of its own, with the settings of the pool it was created
/// from, so it never takes a connection that pool's statements need. That pool must connect to
/// PostgreSQL directly or through a pooler in session mode, since `PgBouncer`'s transaction mode
/// does not support `LISTEN`.
///
/// Call [`wait_for_rows`](Self::wait_for_rows) again as soon as it returns, however busy the
/// caller is. PostgreSQL keeps every notification a listener has not read, and once its queue is
/// full every commit that wrote outbox rows fails.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// let mut listener = postgres_db::OutboxListener::connect(pool).await?;
/// // Rows committed before the listener was connected are not reported.
/// let waiting_rows =
///     postgres_db::claim_outbox_rows(pool, 100, std::time::Duration::from_secs(30)).await?;
/// listener.wait_for_rows().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct OutboxListener {
    pool: PgPool,
    listener: PgListener,
}

impl OutboxListener {
    /// Connects a listener with the settings of `pool` and starts listening.
    ///
    /// # Errors
    ///
    /// Returns a database error when `pool` is closed, when no connection opens within its
    /// acquire timeout, or when the `LISTEN` statement fails.
    pub async fn connect(pool: &PgPool) -> Result<Self, Error> {
        let listener = pool
            .close_event()
            .do_until(async {
                let listener_pool = pool
                    .options()
                    .clone()
                    .max_connections(1)
                    .connect_lazy_with(pool.connect_options().as_ref().clone());
                let mut listener = PgListener::connect_with(&listener_pool).await?;
                // An eager reconnect retries some network errors without a pause.
                listener.eager_reconnect(false);
                listener.listen(OUTBOX_CHANNEL).await?;
                Ok::<_, sqlx::Error>(listener)
            })
            .await??;
        Ok(Self {
            pool: pool.clone(),
            listener,
        })
    }

    /// Waits until outbox rows may be waiting.
    ///
    /// That is when a transaction that wrote rows commits, which is reported once however many
    /// rows it wrote. It is also when a lost connection was replaced, since rows may have been
    /// committed in between.
    ///
    /// A canceled wait can lose the report of a replaced connection, so run it to its end.
    ///
    /// # Errors
    ///
    /// Returns a database error when the pool the listener was created from is closed, or when a
    /// lost connection cannot be replaced. Drop the listener then, and connect a new one.
    pub async fn wait_for_rows(&mut self) -> Result<(), Error> {
        let notification = self
            .pool
            .close_event()
            .do_until(self.listener.try_recv())
            .await??;
        if notification.is_none() {
            *self = Self::connect(&self.pool).await?;
        }
        Ok(())
    }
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
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "max_failures must be at least 1, got {max_failures}"
        ))));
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
    let outbox_row = OutboxRow {
        event_id: outbox_id,
        subject,
        entity_id: Uuid::now_v7(),
        version: 1,
        payload: payload.to_vec(),
    };
    let mut transaction = pool.begin().await?;
    insert_outbox_rows(&mut transaction, &[outbox_row], traceparent).await?;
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

/// One row to write to the outbox.
#[derive(Debug)]
struct OutboxRow<'a> {
    /// Row ID (`UUIDv7`), which the message repeats as its `event_id`.
    event_id: Uuid,
    /// The NATS subject the relay publishes the row to.
    subject: &'a str,
    /// The work, episode or character the event is about.
    entity_id: Uuid,
    /// The entity's version after the change.
    version: i64,
    /// The serialized event.
    payload: Vec<u8>,
}

/// Encodes `event` under a new row ID.
fn build_outbox_row(
    event: &OutboxEvent<'_>,
    saved_at: DateTime<Utc>,
    event_encoder: &impl EventEncoder,
) -> OutboxRow<'static> {
    let event_id = Uuid::now_v7();
    let (entity_id, version) = event.get_entity_version();
    let EncodedEvent { subject, payload } = event_encoder.encode_event(event_id, saved_at, event);
    OutboxRow {
        event_id,
        subject,
        entity_id,
        version,
        payload,
    }
}

/// Inserts `outbox_rows` and notifies the relays, in one statement.
///
/// The relay publishes rows by ID, so the caller creates each `event_id` in the order the
/// events are meant to go out. PostgreSQL sends the notification when the transaction commits,
/// and only once if the transaction inserts rows several times. Nothing runs when `outbox_rows`
/// is empty.
///
/// # Errors
///
/// Returns a database error when the insert fails.
async fn insert_outbox_rows(
    tx: &mut Transaction<'_, Postgres>,
    outbox_rows: &[OutboxRow<'_>],
    traceparent: Option<&str>,
) -> Result<(), Error> {
    if outbox_rows.is_empty() {
        return Ok(());
    }
    let event_ids: Vec<Uuid> = outbox_rows.iter().map(|row| row.event_id).collect();
    let subjects: Vec<&str> = outbox_rows.iter().map(|row| row.subject).collect();
    let entity_ids: Vec<Uuid> = outbox_rows.iter().map(|row| row.entity_id).collect();
    let versions: Vec<i64> = outbox_rows.iter().map(|row| row.version).collect();
    let payloads: Vec<&[u8]> = outbox_rows
        .iter()
        .map(|row| row.payload.as_slice())
        .collect();
    sqlx::query!(
        r#"
        WITH inserted AS (
            INSERT INTO outbox (id, subject, entity_id, version, payload, traceparent)
            SELECT event.id, event.subject, event.entity_id, event.version, event.payload, $1
            FROM UNNEST($2::uuid[], $3::text[], $4::uuid[], $5::int8[], $6::bytea[])
              AS event(id, subject, entity_id, version, payload)
        )
        SELECT pg_notify($7, '')
        "#,
        traceparent,
        &event_ids,
        &subjects as &[&str],
        &entity_ids,
        &versions,
        &payloads as &[&[u8]],
        OUTBOX_CHANNEL,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Encodes and stores `events` in one statement, to be published in their given order.
///
/// Nothing runs when `events` is empty.
///
/// # Errors
///
/// Returns a database error when the insert fails.
pub(crate) async fn insert_outbox_events(
    tx: &mut Transaction<'_, Postgres>,
    events: &[OutboxEvent<'_>],
    saved_at: DateTime<Utc>,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<(), Error> {
    let outbox_rows: Vec<OutboxRow<'_>> = events
        .iter()
        .map(|event| build_outbox_row(event, saved_at, event_encoder))
        .collect();
    insert_outbox_rows(tx, &outbox_rows, traceparent).await
}

/// Encodes and stores one event, and returns the subject the encoder gave it.
///
/// # Errors
///
/// Returns a database error when the insert fails.
pub(crate) async fn insert_outbox_event(
    tx: &mut Transaction<'_, Postgres>,
    event: OutboxEvent<'_>,
    saved_at: DateTime<Utc>,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<&'static str, Error> {
    let outbox_row = build_outbox_row(&event, saved_at, event_encoder);
    let subject = outbox_row.subject;
    insert_outbox_rows(tx, &[outbox_row], traceparent).await?;
    Ok(subject)
}

#[cfg(test)]
mod tests {
    use echora_protos::events_proto::v1::CatalogueEvent;
    use prost::Message as _;

    use super::*;
    use crate::test_event_encoder::{TestEventEncoder, build_proto_timestamp};

    /// The columns a save writes to one outbox row.
    #[derive(sqlx::FromRow)]
    struct StoredOutboxRow {
        id: Uuid,
        entity_id: Uuid,
        version: i64,
        payload: Vec<u8>,
        traceparent: Option<String>,
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn insert_outbox_events_several_entities_writes_one_statement_in_given_order(
        pool: PgPool,
    ) {
        let saved_at = DateTime::from_timestamp(1_700_000_000, 123_456_000).expect("valid time");
        let work_id = Uuid::now_v7();
        let traceparent = "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01";
        // Descending IDs, so neither the insert nor the read can restore the order by entity ID.
        let mut entity_versions: Vec<(Uuid, i64)> =
            (1..=50).map(|version| (Uuid::now_v7(), version)).collect();
        entity_versions.reverse();

        for (subject, entity_type, catalogue_change, anime_id, row_traceparent) in [
            (
                "episode.deleted",
                EntityType::Episode,
                CatalogueChange::Deleted,
                Some(work_id),
                Some(traceparent),
            ),
            (
                "character.updated",
                EntityType::Character,
                CatalogueChange::Updated,
                None,
                None,
            ),
        ] {
            let events: Vec<OutboxEvent<'_>> = entity_versions
                .iter()
                .map(|&(entity_id, version)| OutboxEvent::EntityChanged {
                    entity_type,
                    catalogue_change,
                    entity_id,
                    version,
                    anime_id,
                })
                .collect();
            let mut transaction = pool.begin().await.expect("begin transaction");
            insert_outbox_events(
                &mut transaction,
                &events,
                saved_at,
                row_traceparent,
                &TestEventEncoder,
            )
            .await
            .expect("insert events");
            transaction.commit().await.expect("commit events");

            // Rows written by one statement of a transaction share its command ID, `cmin`.
            let statement_count: i64 = sqlx::query_scalar(
                "SELECT COUNT(DISTINCT cmin::text) FROM outbox WHERE subject = $1",
            )
            .bind(subject)
            .fetch_one(&pool)
            .await
            .expect("count insert statements");
            assert_eq!(statement_count, 1, "{subject}");

            let stored_rows: Vec<StoredOutboxRow> = sqlx::query_as(
                "SELECT id, entity_id, version, payload, traceparent
                 FROM outbox WHERE subject = $1 ORDER BY id",
            )
            .bind(subject)
            .fetch_all(&pool)
            .await
            .expect("read stored rows");
            let stored_versions: Vec<(Uuid, i64)> = stored_rows
                .iter()
                .map(|row| (row.entity_id, row.version))
                .collect();
            assert_eq!(stored_versions, entity_versions, "{subject}");
            for row in stored_rows {
                assert_eq!(
                    CatalogueEvent::decode(row.payload.as_slice()).expect("decode stored event"),
                    CatalogueEvent {
                        event_id: row.id.to_string(),
                        saved_at: Some(build_proto_timestamp(saved_at)),
                        entity_id: row.entity_id.to_string(),
                        version: row.version,
                        anime_id: anime_id.map(|id| id.to_string()),
                    },
                    "{subject}"
                );
                assert_eq!(row.traceparent.as_deref(), row_traceparent, "{subject}");
            }
        }
    }

    /// Stores its arguments as the message, under subjects no other code knows.
    struct ArgumentEncoder;

    impl ArgumentEncoder {
        fn format_arguments(
            event_id: Uuid,
            saved_at: DateTime<Utc>,
            event: &OutboxEvent<'_>,
        ) -> String {
            format!("{event_id} {saved_at:?} {event:?}")
        }
    }

    impl EventEncoder for ArgumentEncoder {
        fn encode_event(
            &self,
            event_id: Uuid,
            saved_at: DateTime<Utc>,
            event: &OutboxEvent<'_>,
        ) -> EncodedEvent {
            EncodedEvent {
                subject: match event {
                    OutboxEvent::EntityChanged { .. } => "test.changed",
                    OutboxEvent::AnimeStatusChanged { .. } => "test.status",
                    OutboxEvent::EpisodeAired { .. } => "test.aired",
                },
                payload: Self::format_arguments(event_id, saved_at, event).into_bytes(),
            }
        }
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn insert_outbox_events_mixed_events_stores_what_encoder_returns_in_one_statement(
        pool: PgPool,
    ) {
        let saved_at = DateTime::from_timestamp(1_700_000_000, 123_456_000).expect("valid time");
        let anime_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();
        let events = [
            OutboxEvent::EntityChanged {
                entity_type: EntityType::Anime,
                catalogue_change: CatalogueChange::Updated,
                entity_id: anime_id,
                version: 4,
                anime_id: None,
            },
            OutboxEvent::AnimeStatusChanged {
                anime_id,
                version: 4,
                anime_title: "Monster",
                previous_status: AnimeStatus::Ongoing,
                current_status: AnimeStatus::Finished,
            },
            OutboxEvent::EpisodeAired {
                episode_id,
                version: 7,
                anime_id,
                anime_title: "Monster",
                episode_number: 74,
                aired_at: DateTime::UNIX_EPOCH,
            },
        ];
        let mut transaction = pool.begin().await.expect("begin transaction");
        insert_outbox_events(&mut transaction, &events, saved_at, None, &ArgumentEncoder)
            .await
            .expect("insert events");
        transaction.commit().await.expect("commit events");

        let stored_rows: Vec<(Uuid, String, Uuid, i64, Vec<u8>)> = sqlx::query_as(
            "SELECT id, subject, entity_id, version, payload FROM outbox ORDER BY id",
        )
        .fetch_all(&pool)
        .await
        .expect("read stored rows");
        assert_eq!(stored_rows.len(), events.len());
        for ((event_id, subject, entity_id, version, payload), (event, expected_columns)) in
            stored_rows.into_iter().zip(events.iter().zip([
                ("test.changed", anime_id, 4),
                ("test.status", anime_id, 4),
                ("test.aired", episode_id, 7),
            ]))
        {
            assert_eq!((subject.as_str(), entity_id, version), expected_columns);
            assert_eq!(
                String::from_utf8(payload).expect("the message is text"),
                ArgumentEncoder::format_arguments(event_id, saved_at, event)
            );
        }
        let statement_count: i64 =
            sqlx::query_scalar("SELECT COUNT(DISTINCT cmin::text) FROM outbox")
                .fetch_one(&pool)
                .await
                .expect("count insert statements");
        assert_eq!(statement_count, 1);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn insert_outbox_events_notifies_once_per_commit_and_never_on_rollback(pool: PgPool) {
        let mut listener = PgListener::connect_with(&pool).await.expect("connect");
        listener.listen(OUTBOX_CHANNEL).await.expect("listen");
        let event = OutboxEvent::EntityChanged {
            entity_type: EntityType::Anime,
            catalogue_change: CatalogueChange::Updated,
            entity_id: Uuid::now_v7(),
            version: 1,
            anime_id: None,
        };
        for is_committed in [false, true] {
            let mut transaction = pool.begin().await.expect("begin transaction");
            for _ in 0..3 {
                insert_outbox_events(
                    &mut transaction,
                    &[event, event],
                    DateTime::UNIX_EPOCH,
                    None,
                    &TestEventEncoder,
                )
                .await
                .expect("insert events");
            }
            if is_committed {
                transaction.commit().await.expect("commit events");
            } else {
                transaction.rollback().await.expect("roll back events");
            }
        }
        // Notifications arrive in commit order, so this one ends the list.
        sqlx::query("SELECT pg_notify($1, 'last')")
            .bind(OUTBOX_CHANNEL)
            .execute(&pool)
            .await
            .expect("send the last notification");

        let mut payloads = Vec::new();
        while payloads.last().is_none_or(|payload| payload != "last") {
            let notification = listener.recv().await.expect("receive a notification");
            payloads.push(notification.payload().to_owned());
        }

        assert_eq!(payloads, ["", "last"]);
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn insert_outbox_events_no_events_runs_no_statement(pool: PgPool) {
        let mut transaction = pool.begin().await.expect("begin transaction");
        // PostgreSQL refuses every statement after a failed one, so only a call that runs
        // none succeeds here.
        sqlx::query("SELECT 1 / 0")
            .execute(&mut *transaction)
            .await
            .expect_err("the division fails");

        insert_outbox_events(
            &mut transaction,
            &[],
            DateTime::UNIX_EPOCH,
            None,
            &TestEventEncoder,
        )
        .await
        .expect("no events need no statement");

        let event = OutboxEvent::EntityChanged {
            entity_type: EntityType::Anime,
            catalogue_change: CatalogueChange::Updated,
            entity_id: Uuid::now_v7(),
            version: 1,
            anime_id: None,
        };
        insert_outbox_events(
            &mut transaction,
            &[event],
            DateTime::UNIX_EPOCH,
            None,
            &TestEventEncoder,
        )
        .await
        .expect_err("an event needs a statement");
    }
}
