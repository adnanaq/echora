//! The outbox relay: publishes the outbox rows saves wrote to NATS JetStream.
//!
//! The relay claims a batch of rows, publishes them outside any transaction, waits for
//! JetStream to answer each one, and records what happened. Each row NATS did not confirm is
//! sorted by why:
//!
//! - **NATS unavailable**, such as a timeout or a lost connection. Nothing is wrong with the
//!   row, so its claim is released and it is sent again after the batch's pause.
//! - **Row refused** by JetStream, too large, or on a subject no stream holds. The refusal is
//!   counted, and a row refused [`RELAY_MAX_FAILURES`] times is parked and alerted on.
//!
//! The service runs [`OutboxRelay::run`] under [`supervise_outbox_relay`], which starts the
//! relay again if it ever exits, panic included.

use std::convert::Infallible;
use std::error::Error as _;
use std::future::Future;
use std::time::Duration;

use anyhow::Context as _;
use async_nats::jetstream;
use async_nats::jetstream::context::{PublishError, PublishErrorKind};
use async_nats::jetstream::message::PublishMessage;
use event_bus::EventStream;
use futures::future::join_all;
use opentelemetry::metrics::{Counter, Meter};
use postgres_db::{
    ClaimedOutboxRow, ParkedOutboxRow, claim_outbox_rows, mark_outbox_rows_published,
    record_outbox_publish_failures, release_outbox_claims,
};
use sqlx::PgPool;
use tracing::Level;
use uuid::Uuid;

use crate::TRACEPARENT_HEADER;

/// Rows claimed per batch, few enough to publish well within one claim.
const RELAY_BATCH_SIZE: u32 = 100;

/// How long a claim lasts.
///
/// Longer than one batch takes to publish, even while NATS is down, when every publish in the
/// batch times out together after about 5 seconds. A relay that stops mid-batch leaves its
/// rows to be claimed again once this runs out, and JetStream drops the copies by
/// `Nats-Msg-Id`, so each stream's duplicate window must outlast it.
const RELAY_CLAIM: Duration = Duration::from_secs(30);

/// Wait when no row is due, so an idle relay does not query PostgreSQL in a tight loop.
const RELAY_IDLE_WAIT: Duration = Duration::from_secs(1);

/// Wait after a failed batch or a relay restart, so an outage is not retried in a tight loop.
const RELAY_FAILURE_WAIT: Duration = Duration::from_secs(5);

/// Refused sends after which a row is parked: taken out of the queue and alerted on.
///
/// A row that can never be sent, such as one whose subject no stream holds, then cannot
/// block the rows behind it. An outage does not count toward it.
const RELAY_MAX_FAILURES: i32 = 10;

/// Name of the counter of parked rows, which Prometheus reads as `outbox_relay_rows_parked_total`.
const ROWS_PARKED_METRIC: &str = "outbox.relay.rows_parked";

/// Why NATS did not confirm an outbox row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PublishFailure {
    /// NATS could not be reached or did not answer in time, so the row is sent again.
    Unavailable,
    /// JetStream refused the row, or the row cannot be sent as it is, so the refusal counts.
    Refused,
}

impl PublishFailure {
    /// Sorts a publish error by whether a later attempt can succeed unchanged.
    ///
    /// `StreamNotFound` means no stream answered for a subject that `EventStream` places in
    /// one, which happens while the streams are set up again after a NATS restart. An error
    /// without a JetStream answer as its source came from the client itself, so it is not the
    /// row's fault either.
    fn from_publish_error(publish_error: &PublishError) -> Self {
        match publish_error.kind() {
            PublishErrorKind::StreamNotFound
            | PublishErrorKind::TimedOut
            | PublishErrorKind::BrokenPipe
            | PublishErrorKind::MaxAckPending => Self::Unavailable,
            PublishErrorKind::WrongLastMessageId
            | PublishErrorKind::WrongLastSequence
            | PublishErrorKind::MaxPayloadExceeded => Self::Refused,
            PublishErrorKind::Other => {
                let is_jetstream_answer = publish_error
                    .source()
                    .is_some_and(<dyn std::error::Error>::is::<jetstream::Error>);
                if is_jetstream_answer {
                    Self::Refused
                } else {
                    Self::Unavailable
                }
            }
        }
    }
}

/// What happened to each row of one batch.
#[derive(Debug, Default)]
struct BatchOutcome {
    /// Rows JetStream confirmed.
    published_ids: Vec<Uuid>,
    /// Rows JetStream refused or that cannot be sent as they are.
    refused_ids: Vec<Uuid>,
    /// Rows NATS could not be reached for.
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
        match PublishFailure::from_publish_error(publish_error) {
            PublishFailure::Unavailable => {
                self.unavailable_ids.push(outbox_id);
                self.first_unavailable_error.get_or_insert_with(|| {
                    format!("row {outbox_id} on {subject}: {publish_error}")
                });
            }
            PublishFailure::Refused => {
                log_refused_row(outbox_id, subject, &publish_error.to_string());
                self.refused_ids.push(outbox_id);
            }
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
pub(crate) struct OutboxRelay {
    pool: PgPool,
    jetstream: jetstream::Context,
    parked_rows: Counter<u64>,
}

impl OutboxRelay {
    /// Creates a relay that reads `pool`, publishes through `jetstream` and counts parked rows in `meter`.
    ///
    /// The parked-rows counter is recorded as 0 at once, so its series exists before any row
    /// is parked.
    pub(crate) fn new(pool: PgPool, jetstream: jetstream::Context, meter: &Meter) -> Self {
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
    /// A failed batch is logged as `outbox.relay.failed` and tried again after
    /// [`RELAY_FAILURE_WAIT`], so one PostgreSQL or NATS outage never stops the relay.
    pub(crate) async fn run(self) -> Infallible {
        loop {
            match self.relay_batch().await {
                Ok(0) => tokio::time::sleep(RELAY_IDLE_WAIT).await,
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

    /// Claims, publishes and marks one batch of outbox rows, returning how many were claimed.
    ///
    /// Rows confirmed in the batch are marked even when others failed.
    ///
    /// # Errors
    ///
    /// Returns an error naming the step when a database statement fails, or naming how many
    /// rows NATS was unavailable for, after their claims were released.
    async fn relay_batch(&self) -> anyhow::Result<usize> {
        let claimed_rows = claim_outbox_rows(&self.pool, RELAY_BATCH_SIZE, RELAY_CLAIM)
            .await
            .context("cannot claim outbox rows to publish")?;
        let claimed_count = claimed_rows.len();

        let mut batch_outcome = BatchOutcome {
            published_ids: Vec::with_capacity(claimed_count),
            ..BatchOutcome::default()
        };
        let mut confirmations = Vec::with_capacity(claimed_count);
        for claimed_row in claimed_rows {
            let Some(event_stream) = EventStream::for_subject(&claimed_row.subject) else {
                log_refused_row(
                    claimed_row.outbox_id,
                    &claimed_row.subject,
                    "no JetStream stream holds this subject, so only a subject event_bus defines can be published",
                );
                batch_outcome.refused_ids.push(claimed_row.outbox_id);
                continue;
            };
            let outbox_id = claimed_row.outbox_id;
            let subject = claimed_row.subject.clone();
            let message = build_outbox_message(claimed_row, event_stream);
            match self.jetstream.send_publish(subject.clone(), message).await {
                Ok(confirmation) => confirmations.push((outbox_id, subject, confirmation)),
                Err(publish_error) => {
                    batch_outcome.record_publish_error(outbox_id, &subject, &publish_error);
                }
            }
        }

        let answers =
            join_all(confirmations.into_iter().map(
                |(outbox_id, subject, confirmation)| async move {
                    (outbox_id, subject, confirmation.await)
                },
            ))
            .await;
        for (outbox_id, subject, answer) in answers {
            match answer {
                Ok(_) => batch_outcome.published_ids.push(outbox_id),
                Err(publish_error) => {
                    batch_outcome.record_publish_error(outbox_id, &subject, &publish_error);
                }
            }
        }

        self.record_batch_outcome(&batch_outcome).await?;
        batch_outcome.into_result(claimed_count)
    }

    /// Marks the confirmed rows, counts the refused ones and releases the unavailable ones.
    ///
    /// # Errors
    ///
    /// Returns an error naming the statement that failed.
    async fn record_batch_outcome(&self, batch_outcome: &BatchOutcome) -> anyhow::Result<()> {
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
        let parked_rows =
            record_outbox_publish_failures(&self.pool, refused_ids, RELAY_MAX_FAILURES)
                .await
                .with_context(|| {
                    format!(
                        "cannot record refused sends for {} outbox rows",
                        refused_ids.len()
                    )
                })?;
        self.report_parked_rows(&parked_rows);
        release_outbox_claims(&self.pool, unavailable_ids)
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

/// Runs the relay task `start_relay` returns, and starts a new one whenever it exits.
///
/// Each relay task runs on its own Tokio task, so a panic ends only that task and is logged
/// here as the error `outbox.relay.restarted`, not carried into the caller. A new task starts
/// after [`RELAY_FAILURE_WAIT`], so a relay that fails at once is not restarted in a tight loop.
/// This never returns, so the service spawns it.
pub(crate) async fn supervise_outbox_relay<StartRelay, RelayTask>(
    start_relay: StartRelay,
) -> Infallible
where
    StartRelay: Fn() -> RelayTask,
    RelayTask: Future<Output = Infallible> + Send + 'static,
{
    loop {
        let join_error = match tokio::spawn(start_relay()).await {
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

/// Builds the JetStream message for one claimed row.
///
/// - `Nats-Msg-Id` is the row ID, so JetStream drops a row published twice.
/// - `Nats-Expected-Stream` is `event_stream`, so JetStream refuses a subject bound elsewhere.
/// - `Nats-TTL` is set when `event_stream` allows a per-message TTL.
/// - `traceparent` is set when the save that wrote the row had one.
fn build_outbox_message(
    claimed_row: ClaimedOutboxRow,
    event_stream: EventStream,
) -> PublishMessage {
    let mut message = PublishMessage::build()
        .payload(claimed_row.payload.into())
        .message_id(claimed_row.outbox_id.to_string())
        .expected_stream(event_stream.name());
    if let Some(message_ttl) = event_stream.message_ttl() {
        message = message.ttl(message_ttl);
    }
    if let Some(traceparent) = claimed_row.traceparent {
        message = message.header(TRACEPARENT_HEADER, traceparent.as_str());
    }
    message
}

/// Logs one outbox row that was refused or cannot be sent as it is.
fn log_refused_row(outbox_id: Uuid, subject: &str, reason: &str) {
    tracing::event!(
        name: "outbox.publish.failed",
        Level::WARN,
        outbox.id = %outbox_id,
        outbox.subject = subject,
        error.message = reason,
        "outbox row {{outbox.id}} on {{outbox.subject}} was not published: {{error.message}}",
    );
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_nats::jetstream::message::OutboundMessage;
    use event_bus::{EventBus, StreamReplicas, ensure_streams, read_nats_test_url};
    use futures::FutureExt as _;
    use opentelemetry::metrics::MeterProvider as _;
    use opentelemetry_sdk::metrics::data::{
        AggregatedMetrics, MetricData, ResourceMetrics, ScopeMetrics, SumDataPoint,
    };
    use opentelemetry_sdk::metrics::{InMemoryMetricExporter, PeriodicReader, SdkMeterProvider};
    use postgres_db::{OutboxRowState, insert_test_outbox_row, read_outbox_row_state};
    use tracing_test::traced_test;

    use super::*;

    struct ParkedRowsMetric {
        meter_provider: SdkMeterProvider,
        exporter: InMemoryMetricExporter,
    }

    impl ParkedRowsMetric {
        fn new() -> Self {
            let exporter = InMemoryMetricExporter::default();
            let meter_provider = SdkMeterProvider::builder()
                .with_reader(PeriodicReader::builder(exporter.clone()).build())
                .build();
            Self {
                meter_provider,
                exporter,
            }
        }

        fn meter(&self) -> Meter {
            self.meter_provider.meter(crate::SERVICE_NAME)
        }

        fn read_total(&self) -> Option<u64> {
            self.meter_provider.force_flush().expect("flush metrics");
            let resource_metrics = self.exporter.get_finished_metrics().expect("read metrics");
            let parked_rows_metric = resource_metrics
                .iter()
                .flat_map(ResourceMetrics::scope_metrics)
                .flat_map(ScopeMetrics::metrics)
                .find(|metric| metric.name() == ROWS_PARKED_METRIC)?;
            #[rustfmt::skip]
            let AggregatedMetrics::U64(MetricData::Sum(sum)) = parked_rows_metric.data() else { panic!("not a sum") };
            Some(sum.data_points().map(SumDataPoint::value).sum())
        }
    }

    async fn connect_test_jetstream() -> jetstream::Context {
        let event_bus = EventBus::connect(&read_nats_test_url(), "outbox-relay-tests")
            .await
            .expect("connect to the test NATS");
        ensure_streams(event_bus.jetstream(), StreamReplicas::SINGLE_SERVER)
            .await
            .expect("set up the streams");
        event_bus.jetstream().clone()
    }

    async fn connect_unreachable_jetstream() -> jetstream::Context {
        let event_bus = EventBus::connect("nats://127.0.0.1:1", "outbox-relay-tests")
            .await
            .expect("a well-formed URL is accepted while the server is down");
        event_bus.jetstream().clone()
    }

    async fn insert_outbox_row(
        pool: &PgPool,
        subject: &str,
        payload: &[u8],
        traceparent: Option<&str>,
    ) -> Uuid {
        insert_test_outbox_row(pool, subject, payload, traceparent)
            .await
            .expect("insert outbox row")
    }

    async fn read_row_state(pool: &PgPool, outbox_id: Uuid) -> OutboxRowState {
        read_outbox_row_state(pool, outbox_id)
            .await
            .expect("read outbox row")
    }

    const fn build_row_state(
        is_claimed: bool,
        is_published: bool,
        is_parked: bool,
        publish_failures: i32,
    ) -> OutboxRowState {
        OutboxRowState {
            is_claimed,
            is_published,
            is_parked,
            publish_failures,
        }
    }

    async fn read_stored_message(
        jetstream: &jetstream::Context,
        event_stream: EventStream,
        subject: &str,
    ) -> async_nats::jetstream::message::StreamMessage {
        jetstream
            .get_stream(event_stream.name())
            .await
            .expect("stream exists")
            .get_last_raw_message_by_subject(subject)
            .await
            .expect("message stored")
    }

    fn read_header<'message>(
        outbound_message: &'message OutboundMessage,
        name: &str,
    ) -> Option<&'message str> {
        outbound_message
            .headers
            .as_ref()
            .and_then(|headers| headers.get(name))
            .map(async_nats::HeaderValue::as_str)
    }

    fn build_claimed_row(subject: &str, traceparent: Option<&str>) -> ClaimedOutboxRow {
        ClaimedOutboxRow {
            outbox_id: Uuid::now_v7(),
            subject: subject.to_owned(),
            payload: vec![0x0a, 0x01],
            traceparent: traceparent.map(str::to_owned),
        }
    }

    #[test]
    fn relay_claim_shorter_than_every_duplicate_window() {
        for event_stream in EventStream::ALL {
            if let Some(duplicate_window) = event_stream.duplicate_window() {
                assert!(duplicate_window > RELAY_CLAIM, "{event_stream}");
            }
        }
    }

    #[test]
    fn build_outbox_message_notification_row_sets_ttl_and_traceparent() {
        let claimed_row = build_claimed_row(event_bus::EPISODE_AIRED_SUBJECT, Some("00-trace-01"));
        let outbox_id = claimed_row.outbox_id.to_string();

        let outbound_message = build_outbox_message(claimed_row, EventStream::NotificationEvents)
            .outbound_message(event_bus::EPISODE_AIRED_SUBJECT);

        assert_eq!(
            read_header(&outbound_message, "Nats-Msg-Id"),
            Some(outbox_id.as_str())
        );
        assert_eq!(
            read_header(&outbound_message, "Nats-Expected-Stream"),
            Some("NOTIFICATION_EVENTS")
        );
        assert_eq!(read_header(&outbound_message, "Nats-TTL"), Some("86400"));
        assert_eq!(
            read_header(&outbound_message, TRACEPARENT_HEADER),
            Some("00-trace-01")
        );
        assert_eq!(outbound_message.payload.as_ref(), [0x0a, 0x01]);
    }

    #[test]
    fn build_outbox_message_catalogue_row_without_trace_sets_no_ttl_or_traceparent() {
        let claimed_row = build_claimed_row("anime.updated", None);

        let outbound_message = build_outbox_message(claimed_row, EventStream::AnimeEvents)
            .outbound_message("anime.updated");

        assert_eq!(
            read_header(&outbound_message, "Nats-Expected-Stream"),
            Some("ANIME_EVENTS")
        );
        assert_eq!(read_header(&outbound_message, "Nats-TTL"), None);
        assert_eq!(read_header(&outbound_message, TRACEPARENT_HEADER), None);
    }

    #[test]
    fn from_publish_error_sorts_every_kind_without_source() {
        let cases = [
            (
                PublishErrorKind::StreamNotFound,
                PublishFailure::Unavailable,
            ),
            (PublishErrorKind::TimedOut, PublishFailure::Unavailable),
            (PublishErrorKind::BrokenPipe, PublishFailure::Unavailable),
            (PublishErrorKind::MaxAckPending, PublishFailure::Unavailable),
            (PublishErrorKind::Other, PublishFailure::Unavailable),
            (
                PublishErrorKind::WrongLastMessageId,
                PublishFailure::Refused,
            ),
            (PublishErrorKind::WrongLastSequence, PublishFailure::Refused),
            (
                PublishErrorKind::MaxPayloadExceeded,
                PublishFailure::Refused,
            ),
        ];

        for (publish_error_kind, publish_failure) in cases {
            let publish_error = PublishError::new(publish_error_kind);
            assert_eq!(
                PublishFailure::from_publish_error(&publish_error),
                publish_failure,
                "{publish_error_kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn from_publish_error_jetstream_refusal_is_refused() {
        let jetstream = connect_test_jetstream().await;
        let wrong_stream_message = PublishMessage::build()
            .payload("notice".into())
            .expected_stream(EventStream::NotificationEvents.name());

        let publish_error = jetstream
            .send_publish("episode.updated", wrong_stream_message)
            .await
            .expect("send the message")
            .await
            .expect_err("ANIME_EVENTS holds episode.updated, not NOTIFICATION_EVENTS");

        assert_eq!(publish_error.kind(), PublishErrorKind::Other);
        assert_eq!(
            PublishFailure::from_publish_error(&publish_error),
            PublishFailure::Refused
        );
    }

    #[test]
    fn into_result_unavailable_rows_name_count_and_first_failure() {
        let mut batch_outcome = BatchOutcome::default();
        let first_id = Uuid::now_v7();
        batch_outcome.record_publish_error(
            first_id,
            "anime.updated",
            &PublishError::new(PublishErrorKind::TimedOut),
        );
        batch_outcome.record_publish_error(
            Uuid::now_v7(),
            "anime.created",
            &PublishError::new(PublishErrorKind::BrokenPipe),
        );

        let batch_error = batch_outcome
            .into_result(5)
            .expect_err("two rows were unavailable");

        let batch_text = batch_error.to_string();
        assert!(
            batch_text.starts_with("NATS did not answer for 2 of 5 outbox rows"),
            "{batch_text}"
        );
        assert!(
            batch_text.contains(&format!(
                "first failure: row {first_id} on anime.updated: timed out"
            )),
            "{batch_text}"
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn relay_batch_publishes_rows_with_headers_and_marks_them(pool: PgPool) {
        let jetstream = connect_test_jetstream().await;
        let metric = ParkedRowsMetric::new();
        let relay = OutboxRelay::new(pool.clone(), jetstream.clone(), &metric.meter());
        let catalogue_id = insert_outbox_row(
            &pool,
            "character.created",
            b"catalogue",
            Some("00-trace-01"),
        )
        .await;
        let notification_id = insert_outbox_row(
            &pool,
            event_bus::ANIME_STATUS_CHANGED_SUBJECT,
            b"notification",
            None,
        )
        .await;

        let claimed_count = relay.relay_batch().await.expect("publish the batch");
        let idle_count = relay.relay_batch().await.expect("nothing left to publish");

        assert_eq!((claimed_count, idle_count), (2, 0));
        assert_eq!(
            read_row_state(&pool, catalogue_id).await,
            build_row_state(false, true, false, 0)
        );
        assert_eq!(
            read_row_state(&pool, notification_id).await,
            build_row_state(false, true, false, 0)
        );
        let catalogue_message =
            read_stored_message(&jetstream, EventStream::AnimeEvents, "character.created").await;
        assert_eq!(catalogue_message.payload.as_ref(), b"catalogue");
        assert_eq!(
            catalogue_message
                .headers
                .get("Nats-Msg-Id")
                .map(async_nats::HeaderValue::as_str),
            Some(catalogue_id.to_string().as_str())
        );
        assert_eq!(
            catalogue_message
                .headers
                .get(TRACEPARENT_HEADER)
                .map(async_nats::HeaderValue::as_str),
            Some("00-trace-01")
        );
        let notification_message = read_stored_message(
            &jetstream,
            EventStream::NotificationEvents,
            event_bus::ANIME_STATUS_CHANGED_SUBJECT,
        )
        .await;
        assert_eq!(
            notification_message
                .headers
                .get("Nats-TTL")
                .map(async_nats::HeaderValue::as_str),
            Some("86400")
        );
        assert_eq!(metric.read_total(), Some(0));
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    #[traced_test]
    async fn relay_batch_unknown_subject_parks_row_at_limit_and_counts_it(pool: PgPool) {
        let metric = ParkedRowsMetric::new();
        let relay = OutboxRelay::new(
            pool.clone(),
            connect_test_jetstream().await,
            &metric.meter(),
        );
        let outbox_id = insert_outbox_row(&pool, "anime.renamed", b"notice", None).await;
        sqlx::query("UPDATE outbox SET publish_failures = $2 - 1 WHERE id = $1")
            .bind(outbox_id)
            .bind(RELAY_MAX_FAILURES)
            .execute(&pool)
            .await
            .expect("set earlier failures");

        let claimed_count = relay
            .relay_batch()
            .await
            .expect("a refused row does not fail the batch");

        assert_eq!(claimed_count, 1);
        assert_eq!(
            read_row_state(&pool, outbox_id).await,
            build_row_state(true, false, true, RELAY_MAX_FAILURES)
        );
        assert_eq!(metric.read_total(), Some(1));
        assert!(logs_contain("no JetStream stream holds this subject"));
        assert!(logs_contain("was parked after"));
        assert!(logs_contain(&format!("outbox.id={outbox_id}")));
        assert!(logs_contain("outbox.publish_failures=10"));
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    #[traced_test]
    async fn relay_batch_oversized_payload_counts_refusal_without_parking(pool: PgPool) {
        let relay = OutboxRelay::new(
            pool.clone(),
            connect_test_jetstream().await,
            &ParkedRowsMetric::new().meter(),
        );
        let oversized_payload = vec![0_u8; 2 * 1024 * 1024];
        let outbox_id = insert_outbox_row(&pool, "anime.deleted", &oversized_payload, None).await;

        let claimed_count = relay
            .relay_batch()
            .await
            .expect("a refused row does not fail the batch");

        assert_eq!(claimed_count, 1);
        assert_eq!(
            read_row_state(&pool, outbox_id).await,
            build_row_state(true, false, false, 1)
        );
        assert!(logs_contain("max payload size exceeded"));
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn relay_batch_unreachable_nats_releases_rows_without_counting(pool: PgPool) {
        let relay = OutboxRelay::new(
            pool.clone(),
            connect_unreachable_jetstream().await,
            &ParkedRowsMetric::new().meter(),
        );
        let outbox_id = insert_outbox_row(&pool, "anime.updated", b"notice", None).await;

        let batch_error = relay.relay_batch().await.expect_err("NATS is down");

        let batch_text = format!("{batch_error:#}");
        assert!(
            batch_text.starts_with("NATS did not answer for 1 of 1 outbox rows"),
            "{batch_text}"
        );
        assert!(batch_text.contains("timed out"), "{batch_text}");
        assert_eq!(
            read_row_state(&pool, outbox_id).await,
            build_row_state(false, false, false, 0)
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn relay_batch_closed_pool_names_claim_step(pool: PgPool) {
        let relay = OutboxRelay::new(
            pool.clone(),
            connect_unreachable_jetstream().await,
            &ParkedRowsMetric::new().meter(),
        );
        pool.close().await;

        let batch_error = relay.relay_batch().await.expect_err("the pool is closed");

        let batch_text = format!("{batch_error:#}");
        assert!(
            batch_text.starts_with("cannot claim outbox rows to publish: database error: "),
            "{batch_text}"
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn record_batch_outcome_closed_pool_names_failed_statement(pool: PgPool) {
        let relay = OutboxRelay::new(
            pool.clone(),
            connect_unreachable_jetstream().await,
            &ParkedRowsMetric::new().meter(),
        );
        pool.close().await;
        let cases = [
            (
                BatchOutcome {
                    published_ids: vec![Uuid::now_v7()],
                    ..BatchOutcome::default()
                },
                "cannot mark 1 confirmed outbox rows as published",
            ),
            (
                BatchOutcome {
                    refused_ids: vec![Uuid::now_v7()],
                    ..BatchOutcome::default()
                },
                "cannot record refused sends for 1 outbox rows",
            ),
            (
                BatchOutcome {
                    unavailable_ids: vec![Uuid::now_v7()],
                    ..BatchOutcome::default()
                },
                "cannot release claims on 1 outbox rows NATS did not answer for",
            ),
        ];

        for (batch_outcome, expected_context) in cases {
            let record_error = relay
                .record_batch_outcome(&batch_outcome)
                .await
                .expect_err("the pool is closed");
            assert_eq!(record_error.to_string(), expected_context);
        }
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn run_publishes_rows_then_waits_while_idle(pool: PgPool) {
        let jetstream = connect_test_jetstream().await;
        let relay = OutboxRelay::new(
            pool.clone(),
            jetstream.clone(),
            &ParkedRowsMetric::new().meter(),
        );
        let outbox_id = insert_outbox_row(&pool, "episode.deleted", b"run", None).await;

        let run_outcome = tokio::time::timeout(Duration::from_secs(3), relay.run()).await;

        assert!(run_outcome.is_err(), "the relay runs until it is stopped");
        assert_eq!(
            read_row_state(&pool, outbox_id).await,
            build_row_state(false, true, false, 0)
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    #[traced_test]
    async fn run_failed_batch_logs_and_keeps_running(pool: PgPool) {
        let relay = OutboxRelay::new(
            pool.clone(),
            connect_unreachable_jetstream().await,
            &ParkedRowsMetric::new().meter(),
        );
        pool.close().await;

        let run_outcome = tokio::time::timeout(Duration::from_secs(1), relay.run()).await;

        assert!(run_outcome.is_err(), "a failed batch never stops the relay");
        assert!(logs_contain("outbox batch failed"));
        assert!(logs_contain(
            "error.message=cannot claim outbox rows to publish: database error: "
        ));
    }

    #[tokio::test(start_paused = true)]
    #[traced_test]
    async fn supervise_outbox_relay_panicked_task_restarts_after_wait() {
        let start_count = Arc::new(AtomicUsize::new(0));
        let task_starts = Arc::clone(&start_count);
        let start_relay = move || {
            let start_number = task_starts.fetch_add(1, Ordering::SeqCst);
            futures::future::lazy(move |_| assert!(start_number > 0, "the first relay task fails"))
                .then(|()| std::future::pending::<Infallible>())
        };

        let restart_outcome =
            tokio::time::timeout(RELAY_FAILURE_WAIT * 3, supervise_outbox_relay(start_relay)).await;

        assert!(
            restart_outcome.is_err(),
            "the supervisor runs until it is stopped"
        );
        assert_eq!(start_count.load(Ordering::SeqCst), 2);
        assert!(logs_contain(
            "outbox relay stopped (panicked: {task.panicked}) and restarts"
        ));
        assert!(logs_contain(
            "panicked with message \"the first relay task fails\""
        ));
        assert!(logs_contain("retry.wait_seconds=5.0"));
        assert!(logs_contain("task.panicked=true"));
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn supervise_outbox_relay_runs_relay_which_records_zero_parked_rows(pool: PgPool) {
        let metric = ParkedRowsMetric::new();
        let relay = OutboxRelay::new(
            pool.clone(),
            connect_test_jetstream().await,
            &metric.meter(),
        );
        let outbox_id = insert_outbox_row(&pool, "character.deleted", b"supervised", None).await;

        let supervise_outcome = tokio::time::timeout(
            Duration::from_secs(3),
            supervise_outbox_relay(move || relay.clone().run()),
        )
        .await;

        assert!(
            supervise_outcome.is_err(),
            "the supervisor runs until it is stopped"
        );
        assert_eq!(metric.read_total(), Some(0));
        assert_eq!(
            read_row_state(&pool, outbox_id).await,
            build_row_state(false, true, false, 0)
        );
    }
}
