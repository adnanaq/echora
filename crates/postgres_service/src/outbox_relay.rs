//! The outbox relay: publishes the outbox rows saves wrote to NATS JetStream.
//!
//! Before claiming rows, the relay checks that the NATS connection is ready so an outage does
//! not churn PostgreSQL or fill the client's bounded send channel. When connected, it claims a
//! batch of rows, publishes them outside any transaction, waits for JetStream to answer each
//! one, and records what happened with lease-fenced updates. Each row NATS did not confirm is
//! sorted by why:
//!
//! - **NATS unavailable**, such as a timeout, lost connection, missing stream during recovery,
//!   or transient JetStream server/cluster/rate-limit error (`5xx`, `429`, `408`). Nothing is
//!   wrong with the row, so its claim is released and it is sent again after the batch's pause.
//! - **Row refused** by JetStream with a permanent `4xx` contract rejection, oversized payload,
//!   or on a subject no stream holds. The refusal is counted, and a row refused
//!   `RELAY_MAX_FAILURES` times is parked and alerted on.
//!
//! An idle relay wakes when a transaction that wrote rows commits. It also looks for rows every
//! `RELAY_POLL_INTERVAL`, which finds expired claims and rows whose notification was lost.
//!
//! The service runs [`OutboxRelay::run`] under [`supervise_outbox_relay`], which spawns each
//! relay run in a [`tokio::task::JoinSet`] so panics restart after `RELAY_FAILURE_WAIT` and
//! cancelling the supervisor aborts the child task cleanly.

use std::convert::Infallible;
use std::error::Error as _;
use std::fmt;
use std::future::Future;
use std::time::Duration;

use anyhow::Context as _;
use async_nats::connection::State as ConnectionState;
use async_nats::header::HeaderName;
use async_nats::jetstream::context::{PublishError, PublishErrorKind};
use async_nats::jetstream::message::PublishMessage;
use async_nats::jetstream::{self, ErrorCode};
use async_nats::subject::Subject;
use chrono::{DateTime, Utc};
use event_bus::EventStream;
use futures::future::join_all;
use opentelemetry::metrics::{Counter, Meter};
use postgres_db::{
    ClaimedOutboxRow, OutboxListener, ParkedOutboxRow, claim_outbox_rows,
    mark_outbox_rows_published, record_outbox_publish_failures, release_outbox_claims,
};
use sqlx::PgPool;
use tokio::sync::Notify;
use tokio::task::JoinSet;
use tracing::Level;
use uuid::Uuid;

use crate::TRACEPARENT_HEADER;

/// Rows claimed per batch, few enough to publish well within one claim.
const RELAY_BATCH_SIZE: u32 = 100;

/// How long a claim lasts.
///
/// Longer than one batch takes to publish, even when NATS drops mid-batch: the relay skips
/// claiming while disconnected and aborts remaining sends on the first timeout or broken pipe,
/// so every batch finishes within about 5 seconds. A relay that stops mid-batch leaves its
/// rows to be claimed again once this runs out, and JetStream drops the copies by
/// `Nats-Msg-Id`, so each stream's duplicate window must outlast it.
const RELAY_CLAIM: Duration = Duration::from_secs(30);

/// Longest an idle relay waits for a notification before it looks for rows itself.
///
/// A row whose notification was lost, or whose claim ran out, waits up to this long. A longer
/// interval delays those rows more, and a shorter one runs more queries that find nothing.
const RELAY_POLL_INTERVAL: Duration = Duration::from_secs(10);

/// Wait after a failed batch or a relay restart, so an outage is not retried in a tight loop.
const RELAY_FAILURE_WAIT: Duration = Duration::from_secs(5);

/// Refused sends after which a row is parked: taken out of the queue and alerted on.
///
/// A row that can never be sent, such as one whose subject no stream holds, then cannot
/// block the rows behind it. An outage does not count toward it.
const RELAY_MAX_FAILURES: i32 = 10;

/// Name of the counter of parked rows, which Prometheus reads as `outbox_relay_rows_parked_total`.
const ROWS_PARKED_METRIC: &str = "outbox.relay.rows_parked";

/// Pre-validated NATS header name for W3C `traceparent` propagation.
const TRACEPARENT_NATS_HEADER: HeaderName = HeaderName::from_static(TRACEPARENT_HEADER);

/// Why NATS did not confirm an outbox row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PublishFailure {
    /// NATS could not be reached or answered with a transient server error, so retry unchanged.
    Unavailable,
    /// JetStream refused the row permanently, or the row cannot be sent as it is.
    Refused,
}

/// Returns whether a JetStream server error represents a transient server, cluster, or throttling outage.
fn is_transient_jetstream_error(jetstream_error: &jetstream::Error) -> bool {
    let status_code = jetstream_error.code();
    if status_code >= 500 || matches!(status_code, 408 | 429) {
        return true;
    }
    matches!(
        jetstream_error.error_code(),
        ErrorCode::STREAM_NOT_FOUND
            | ErrorCode::STREAM_OFFLINE
            | ErrorCode::STREAM_OFFLINE_REASON
            | ErrorCode::STREAM_TOO_MANY_REQUESTS
            | ErrorCode::STREAM_STORE_FAILED
            | ErrorCode::CLUSTER_NOT_AVAILABLE
            | ErrorCode::CLUSTER_NOT_LEADER
            | ErrorCode::CLUSTER_NO_PEERS
            | ErrorCode::CLUSTER_INCOMPLETE
            | ErrorCode::RAFT_GENERAL
            | ErrorCode::INSUFFICIENT_RESOURCES
            | ErrorCode::STORAGE_RESOURCES_EXCEEDED
            | ErrorCode::MEMORY_RESOURCES_EXCEEDED
            | ErrorCode::ACCOUNT_RESOURCES_EXCEEDED
    )
}

impl From<&PublishError> for PublishFailure {
    fn from(publish_error: &PublishError) -> Self {
        match publish_error.kind() {
            PublishErrorKind::StreamNotFound
            | PublishErrorKind::TimedOut
            | PublishErrorKind::BrokenPipe
            | PublishErrorKind::MaxAckPending => Self::Unavailable,
            PublishErrorKind::WrongLastMessageId
            | PublishErrorKind::WrongLastSequence
            | PublishErrorKind::MaxPayloadExceeded => Self::Refused,
            PublishErrorKind::Other => {
                match publish_error
                    .source()
                    .and_then(<dyn std::error::Error>::downcast_ref::<jetstream::Error>)
                {
                    Some(jetstream_error) if !is_transient_jetstream_error(jetstream_error) => {
                        Self::Refused
                    }
                    Some(_) | None => Self::Unavailable,
                }
            }
        }
    }
}

/// Returns whether a send-stage error indicates a stalled or broken client transport.
///
/// Continuing to call `send_publish` for the remaining rows in the batch after one of these
/// would multiply the 5-second send timeout across up to [`RELAY_BATCH_SIZE`] rows and exceed
/// [`RELAY_CLAIM`].
fn should_abort_batch_sends(publish_error: &PublishError) -> bool {
    matches!(
        publish_error.kind(),
        PublishErrorKind::TimedOut | PublishErrorKind::BrokenPipe
    )
}

/// What happened to each row of one batch.
#[derive(Debug, Default)]
struct BatchOutcome {
    /// Rows JetStream confirmed.
    published_ids: Vec<Uuid>,
    /// Rows JetStream refused permanently or that cannot be sent as they are.
    refused_ids: Vec<Uuid>,
    /// Rows NATS could not be reached for or answered transiently for.
    unavailable_ids: Vec<Uuid>,
    /// The first error that made a row unavailable, kept to explain the failed batch.
    first_unavailable_error: Option<String>,
}

impl BatchOutcome {
    /// Records a publish error for `outbox_id`, logging a refusal with the row's details.
    fn record_publish_error(
        &mut self,
        outbox_id: Uuid,
        subject: &str,
        publish_error: &PublishError,
    ) {
        match PublishFailure::from(publish_error) {
            PublishFailure::Unavailable => {
                self.unavailable_ids.push(outbox_id);
                self.first_unavailable_error.get_or_insert_with(|| {
                    format!("row {outbox_id} on {subject}: {publish_error}")
                });
            }
            PublishFailure::Refused => {
                log_refused_row(outbox_id, subject, publish_error);
                self.refused_ids.push(outbox_id);
            }
        }
    }

    /// Marks unsent rows as unavailable after a send-stage timeout or broken pipe aborts the loop.
    fn record_skipped_unavailable_rows(
        &mut self,
        remaining_rows: impl IntoIterator<Item = ClaimedOutboxRow>,
    ) {
        for remaining_row in remaining_rows {
            self.unavailable_ids.push(remaining_row.outbox_id);
        }
    }

    /// Returns the claimed row count, or an error when NATS was unavailable for any row.
    fn into_result(self, claimed_count: usize) -> anyhow::Result<usize> {
        match self.first_unavailable_error {
            None => Ok(claimed_count),
            Some(first_error) => Err(anyhow::anyhow!(
                "NATS did not answer for {} of {claimed_count} outbox rows, whose claims were \
                 released so they are sent again after the pause; first failure: {first_error}",
                self.unavailable_ids.len(),
            )),
        }
    }
}

/// Publishes outbox rows to NATS JetStream, one batch at a time.
#[derive(Debug, Clone)]
pub struct OutboxRelay {
    pool: PgPool,
    jetstream: jetstream::Context,
    parked_rows: Counter<u64>,
}

impl OutboxRelay {
    /// Creates a relay that reads `pool`, publishes through `jetstream` and counts parked rows in `meter`.
    ///
    /// A running relay uses one connection of `pool` for its statements, and opens one more with
    /// the same settings to listen for new rows.
    ///
    /// The parked-rows counter is recorded as 0 at once, so its series exists before any row
    /// is parked.
    #[must_use]
    pub fn new(pool: PgPool, jetstream: jetstream::Context, meter: &Meter) -> Self {
        let parked_rows = meter
            .u64_counter(ROWS_PARKED_METRIC)
            .with_description("Outbox rows parked after too many refused sends")
            .build();
        // Prometheus cannot see an increase in a series whose first value it reads is already
        // 1, so the OutboxRowParked alert would miss the first row parked after a restart.
        parked_rows.add(0, &[]);
        Self {
            pool,
            jetstream,
            parked_rows,
        }
    }

    /// Publishes batches until the task is stopped, pausing when idle and after a failure.
    ///
    /// The relay listens for new rows the whole time, also while it publishes and while NATS is
    /// down, so its notifications never pile up in PostgreSQL. While it cannot listen, it finds
    /// rows by polling.
    pub async fn run(self) -> Infallible {
        let committed_rows = Notify::new();
        tokio::select! {
            never = self.publish_batches(&committed_rows) => never,
            never = self.listen_for_rows(&committed_rows) => never,
        }
    }

    /// Publishes batch after batch, waiting for `committed_rows` or the next poll when idle.
    ///
    /// A failed batch is logged as `outbox.relay.failed` and tried again after
    /// `RELAY_FAILURE_WAIT`, so one PostgreSQL or NATS outage never stops the relay.
    async fn publish_batches(&self, committed_rows: &Notify) -> Infallible {
        loop {
            match self.relay_batch().await {
                Ok(0) => wait_for_outbox_rows(committed_rows).await,
                Ok(_) => {}
                Err(batch_error) => {
                    tracing::event!(
                        name: "outbox.relay.failed",
                        Level::WARN,
                        error.message = format_args!("{batch_error:#}"),
                        retry.wait_seconds = RELAY_FAILURE_WAIT.as_secs_f64(),
                        "outbox batch failed, retrying in {{retry.wait_seconds}} s: {{error.message}}",
                    );
                    tokio::time::sleep(RELAY_FAILURE_WAIT).await;
                }
            }
        }
    }

    /// Signals `committed_rows` whenever rows may be waiting, listening again after a failure.
    ///
    /// A failure is logged as `outbox.listener.failed` and listening starts again after
    /// `RELAY_FAILURE_WAIT`.
    async fn listen_for_rows(&self, committed_rows: &Notify) -> Infallible {
        loop {
            let Err(listen_error) = self.signal_committed_rows(committed_rows).await;
            log_listener_failure(&listen_error);
            tokio::time::sleep(RELAY_FAILURE_WAIT).await;
        }
    }

    /// Signals `committed_rows` once listening has started and at every report after that.
    ///
    /// The first signal covers rows committed before the listener was connected. [`Notify`]
    /// keeps one signal however many arrive during a batch, and one claim covers them all.
    async fn signal_committed_rows(
        &self,
        committed_rows: &Notify,
    ) -> Result<Infallible, postgres_db::Error> {
        let mut listener = OutboxListener::connect(&self.pool).await?;
        loop {
            committed_rows.notify_one();
            listener.wait_for_rows().await?;
        }
    }

    /// Claims, publishes and marks one batch of outbox rows, returning how many were claimed.
    ///
    /// Skips claiming while NATS is disconnected so outages do not queue stale requests into
    /// the client's bounded send channel. Rows confirmed in a batch are always marked even
    /// when other rows fail.
    ///
    /// # Errors
    ///
    /// Returns an error when NATS is disconnected, when a database statement fails (naming the
    /// step), or when NATS was unavailable for any row in the batch after releasing its claim.
    pub(crate) async fn relay_batch(&self) -> anyhow::Result<usize> {
        let connection_state = self.jetstream.client().connection_state();
        if connection_state != ConnectionState::Connected {
            anyhow::bail!(
                "NATS connection is not ready (state: {connection_state:?}); skipping outbox \
                 batch until reconnect so rows stay unclaimed"
            );
        }

        let claimed_rows = claim_outbox_rows(&self.pool, RELAY_BATCH_SIZE, RELAY_CLAIM)
            .await
            .context("cannot claim outbox rows to publish")?;
        let Some(first_row) = claimed_rows.first() else {
            return Ok(0);
        };
        let claimed_until = first_row.claimed_until;
        let claimed_count = claimed_rows.len();

        let batch_outcome = self.publish_claimed_rows(claimed_rows).await;
        self.record_batch_outcome(&batch_outcome, claimed_until)
            .await?;
        batch_outcome.into_result(claimed_count)
    }

    /// Publishes every row of `claimed_rows` asynchronously and awaits all JetStream confirmations.
    ///
    /// Aborts remaining `send_publish` calls on the first send-stage timeout or broken pipe so
    /// a stalled client channel cannot multiply timeouts across the batch.
    async fn publish_claimed_rows(&self, claimed_rows: Vec<ClaimedOutboxRow>) -> BatchOutcome {
        let claimed_count = claimed_rows.len();
        let mut batch_outcome = BatchOutcome {
            published_ids: Vec::with_capacity(claimed_count),
            ..BatchOutcome::default()
        };
        let mut confirmations = Vec::with_capacity(claimed_count);
        let mut pending_rows = claimed_rows.into_iter();
        while let Some(claimed_row) = pending_rows.next() {
            let ClaimedOutboxRow {
                outbox_id,
                subject,
                payload,
                traceparent,
                claimed_until: _,
            } = claimed_row;
            let Some(event_stream) = EventStream::for_subject(&subject) else {
                log_refused_row(
                    outbox_id,
                    &subject,
                    "no JetStream stream holds this subject, so only a subject event_bus defines can be published",
                );
                batch_outcome.refused_ids.push(outbox_id);
                continue;
            };
            let nats_subject = Subject::from(subject);
            let message = build_outbox_message(outbox_id, payload, traceparent, event_stream);
            match self
                .jetstream
                .send_publish(nats_subject.clone(), message)
                .await
            {
                Ok(confirmation) => confirmations.push((outbox_id, nats_subject, confirmation)),
                Err(publish_error) => {
                    let should_abort = should_abort_batch_sends(&publish_error);
                    batch_outcome.record_publish_error(
                        outbox_id,
                        nats_subject.as_str(),
                        &publish_error,
                    );
                    if should_abort {
                        batch_outcome.record_skipped_unavailable_rows(pending_rows);
                        break;
                    }
                }
            }
        }

        let answers = join_all(confirmations.into_iter().map(
            |(outbox_id, nats_subject, confirmation)| async move {
                (outbox_id, nats_subject, confirmation.await)
            },
        ))
        .await;
        for (outbox_id, nats_subject, answer) in answers {
            match answer {
                Ok(_) => batch_outcome.published_ids.push(outbox_id),
                Err(publish_error) => {
                    batch_outcome.record_publish_error(
                        outbox_id,
                        nats_subject.as_str(),
                        &publish_error,
                    );
                }
            }
        }

        batch_outcome
    }

    /// Marks the confirmed rows, counts the refused ones and releases the unavailable ones.
    ///
    /// # Errors
    ///
    /// Returns an error naming the statement that failed.
    async fn record_batch_outcome(
        &self,
        batch_outcome: &BatchOutcome,
        claimed_until: DateTime<Utc>,
    ) -> anyhow::Result<()> {
        let published_ids = &batch_outcome.published_ids;
        let refused_ids = &batch_outcome.refused_ids;
        let unavailable_ids = &batch_outcome.unavailable_ids;
        mark_outbox_rows_published(&self.pool, published_ids)
            .await
            .with_context(|| {
                format!(
                    "cannot mark {} confirmed outbox rows as published",
                    published_ids.len()
                )
            })?;
        let parked_rows = record_outbox_publish_failures(
            &self.pool,
            refused_ids,
            claimed_until,
            RELAY_MAX_FAILURES,
        )
        .await
        .with_context(|| {
            format!(
                "cannot record refused sends for {} outbox rows",
                refused_ids.len()
            )
        })?;
        self.report_parked_rows(&parked_rows);
        release_outbox_claims(&self.pool, unavailable_ids, claimed_until)
            .await
            .with_context(|| {
                format!(
                    "cannot release claims on {} outbox rows NATS did not answer for",
                    unavailable_ids.len()
                )
            })?;
        Ok(())
    }

    /// Logs each parked row as an error and adds it to the parked-rows counter.
    fn report_parked_rows(&self, parked_rows: &[ParkedOutboxRow]) {
        for parked_row in parked_rows {
            tracing::event!(
                name: "outbox.row.parked",
                Level::ERROR,
                outbox.id = %parked_row.outbox_id,
                outbox.subject = %parked_row.subject,
                outbox.publish_failures = parked_row.publish_failures,
                "outbox row {{outbox.id}} on {{outbox.subject}} was parked after {{outbox.publish_failures}} refused sends; fix the cause, then clear parked_at and publish_failures to send it again",
            );
        }
        self.parked_rows.add(parked_rows.len() as u64, &[]);
    }
}

/// Waits until `committed_rows` is signaled or `RELAY_POLL_INTERVAL` has passed.
async fn wait_for_outbox_rows(committed_rows: &Notify) {
    // Both outcomes mean the same, that it is time to look for rows.
    let _ = tokio::time::timeout(RELAY_POLL_INTERVAL, committed_rows.notified()).await;
}

/// Runs the relay task `start_relay` returns, and starts a new one whenever it exits.
///
/// Each relay task runs inside a [`JoinSet`], so a panic inside `start_relay` or the task it
/// returns ends only that task and is logged here as the error `outbox.relay.restarted`, and
/// dropping the supervisor aborts the running child task cleanly. A new task starts after
/// `RELAY_FAILURE_WAIT`, so a relay that fails at once is not restarted in a tight loop.
pub async fn supervise_outbox_relay<StartRelay, RelayTask>(start_relay: StartRelay) -> Infallible
where
    StartRelay: Fn() -> RelayTask + Clone + Send + 'static,
    RelayTask: Future<Output = Infallible> + Send + 'static,
{
    let mut relay_tasks = JoinSet::new();
    loop {
        let start = start_relay.clone();
        relay_tasks.spawn(async move { start().await });
        while let Some(task_outcome) = relay_tasks.join_next().await {
            let join_error = match task_outcome {
                Ok(never) => match never {},
                Err(join_error) => join_error,
            };
            tracing::event!(
                name: "outbox.relay.restarted",
                Level::ERROR,
                error.message = %join_error,
                task.panicked = join_error.is_panic(),
                retry.wait_seconds = RELAY_FAILURE_WAIT.as_secs_f64(),
                "outbox relay stopped (panicked: {{task.panicked}}) and restarts in {{retry.wait_seconds}} s: {{error.message}}",
            );
            tokio::time::sleep(RELAY_FAILURE_WAIT).await;
        }
    }
}

/// Builds the JetStream message for one claimed row.
///
/// - `Nats-Msg-Id` is the row ID, so JetStream drops a row published twice.
/// - `Nats-Expected-Stream` is `event_stream`, so JetStream refuses a subject bound elsewhere.
/// - `Nats-TTL` is set when `event_stream` allows a per-message TTL.
/// - `traceparent` is set when the save that wrote the row had one.
fn build_outbox_message(
    outbox_id: Uuid,
    payload: Vec<u8>,
    traceparent: Option<String>,
    event_stream: EventStream,
) -> PublishMessage {
    let mut message = PublishMessage::build()
        .payload(payload.into())
        .message_id(outbox_id.to_string())
        .expected_stream(event_stream.name());
    if let Some(message_ttl) = event_stream.message_ttl() {
        message = message.ttl(message_ttl);
    }
    if let Some(traceparent) = traceparent {
        message = message.header(TRACEPARENT_NATS_HEADER, traceparent);
    }
    message
}

/// Logs that the relay cannot listen for new rows and finds them by polling until it can.
fn log_listener_failure(listen_error: &postgres_db::Error) {
    tracing::event!(
        name: "outbox.listener.failed",
        Level::WARN,
        error.message = %listen_error,
        poll.interval_seconds = RELAY_POLL_INTERVAL.as_secs_f64(),
        "outbox relay cannot listen for new rows and looks for them every {{poll.interval_seconds}} s until it can: {{error.message}}",
    );
}

/// Logs one outbox row that was refused or cannot be sent as it is.
fn log_refused_row(outbox_id: Uuid, subject: &str, reason: impl fmt::Display) {
    tracing::event!(
        name: "outbox.publish.failed",
        Level::WARN,
        outbox.id = %outbox_id,
        outbox.subject = subject,
        error.message = %reason,
        "outbox row {{outbox.id}} on {{outbox.subject}} was not published: {{error.message}}",
    );
}

#[cfg(test)]
#[path = "outbox_relay_tests.rs"]
mod tests;
