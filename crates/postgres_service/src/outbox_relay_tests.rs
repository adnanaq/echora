use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_nats::header::{
    HeaderMap, HeaderName, NATS_EXPECTED_STREAM, NATS_MESSAGE_ID, NATS_MESSAGE_TTL,
};
use chrono::Utc;
use event_bus::{EventBus, StreamReplicas, ensure_streams, read_nats_test_url};
use futures::StreamExt as _;
use opentelemetry::metrics::MeterProvider as _;
use opentelemetry_sdk::metrics::data::{
    AggregatedMetrics, MetricData, ResourceMetrics, ScopeMetrics, SumDataPoint,
};
use opentelemetry_sdk::metrics::{InMemoryMetricExporter, PeriodicReader, SdkMeterProvider};
use postgres_db::{OutboxRowState, insert_test_outbox_row, read_outbox_row_state};
use sqlx::ConnectOptions as _;
use sqlx::postgres::PgPoolOptions;
use tokio::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tracing::Instrument as _;
use tracing_test::traced_test;

use super::*;

/// Far below `RELAY_POLL_INTERVAL`, so a row published within it was not found by a poll.
const WAKE_LIMIT: Duration = Duration::from_secs(3);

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

struct DropSignal(Arc<Notify>);

impl Drop for DropSignal {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

async fn connect_test_jetstream() -> (jetstream::Context, RwLockReadGuard<'static, ()>) {
    crate::test_nats::connect_test_jetstream("outbox-relay-tests").await
}

async fn connect_empty_test_jetstream() -> (jetstream::Context, RwLockWriteGuard<'static, ()>) {
    crate::test_nats::connect_empty_test_jetstream("outbox-relay-tests").await
}

async fn connect_unreachable_jetstream() -> jetstream::Context {
    let event_bus = EventBus::connect("nats://127.0.0.1:1", "outbox-relay-tests")
        .await
        .expect("a well-formed URL is accepted while the server is down");
    event_bus.jetstream().clone()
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
    start_sequence: u64,
    subject: &str,
    outbox_id: Uuid,
) -> jetstream::Message {
    let expected_message_id = outbox_id.to_string();
    crate::test_nats::fetch_stream_messages_since(
        jetstream,
        event_stream,
        start_sequence,
        Some(subject),
    )
    .await
    .into_iter()
    .find(|message| {
        read_optional_header(message.headers.as_ref(), NATS_MESSAGE_ID)
            == Some(expected_message_id.as_str())
    })
    .unwrap_or_else(|| {
        panic!(
            "message {expected_message_id} on {subject} not found in {} from sequence {start_sequence}",
            event_stream.name()
        )
    })
}

fn read_header(headers: &HeaderMap, name: HeaderName) -> Option<&str> {
    headers.get(name).map(async_nats::HeaderValue::as_str)
}

fn read_optional_header(headers: Option<&HeaderMap>, name: HeaderName) -> Option<&str> {
    headers.and_then(|map| read_header(map, name))
}

fn build_claimed_row(subject: &str, traceparent: Option<&str>) -> ClaimedOutboxRow {
    ClaimedOutboxRow {
        outbox_id: Uuid::now_v7(),
        subject: subject.to_owned(),
        payload: vec![0x0a, 0x01],
        traceparent: traceparent.map(str::to_owned),
        claimed_until: Utc::now() + chrono::Duration::seconds(30),
    }
}

fn build_jetstream_publish_error(code: usize, err_code: ErrorCode) -> PublishError {
    let jetstream_error: jetstream::Error = serde_json::from_value(serde_json::json!({
        "code": code,
        "err_code": err_code.0,
        "description": "simulated jetstream error",
    }))
    .expect("deserialize jetstream error");
    PublishError::with_source(PublishErrorKind::Other, jetstream_error)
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
    let outbox_id = Uuid::now_v7();
    let expected_id = outbox_id.to_string();

    let outbound_message = build_outbox_message(
        outbox_id,
        vec![0x0a, 0x01],
        Some("00-trace-01".to_owned()),
        EventStream::NotificationEvents,
    )
    .outbound_message(event_bus::EPISODE_AIRED_SUBJECT);
    let headers = outbound_message
        .headers
        .as_ref()
        .expect("notification headers");

    assert_eq!(
        read_header(headers, NATS_MESSAGE_ID),
        Some(expected_id.as_str())
    );
    assert_eq!(
        read_header(headers, NATS_EXPECTED_STREAM),
        Some(EventStream::NotificationEvents.name())
    );
    assert_eq!(read_header(headers, NATS_MESSAGE_TTL), Some("86400"));
    assert_eq!(
        read_header(headers, TRACEPARENT_NATS_HEADER),
        Some("00-trace-01")
    );
    assert_eq!(outbound_message.payload.as_ref(), [0x0a, 0x01]);
}

#[test]
fn build_outbox_message_catalogue_row_without_trace_sets_no_ttl_or_traceparent() {
    let outbound_message = build_outbox_message(
        Uuid::now_v7(),
        vec![0x0a, 0x01],
        None,
        EventStream::AnimeEvents,
    )
    .outbound_message("anime.updated");
    let headers = outbound_message
        .headers
        .as_ref()
        .expect("catalogue headers");

    assert_eq!(
        read_header(headers, NATS_EXPECTED_STREAM),
        Some(EventStream::AnimeEvents.name())
    );
    assert_eq!(read_header(headers, NATS_MESSAGE_TTL), None);
    assert_eq!(read_header(headers, TRACEPARENT_NATS_HEADER), None);
}

#[test]
fn publish_failure_from_sorts_every_kind_without_source() {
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
            PublishFailure::from(&publish_error),
            publish_failure,
            "{publish_error_kind:?}"
        );
    }
}

#[test]
fn publish_failure_from_sorts_transient_and_permanent_jetstream_errors() {
    let transient_cases = [
        (503, ErrorCode::CLUSTER_NOT_AVAILABLE),
        (503, ErrorCode::CLUSTER_NOT_LEADER),
        (503, ErrorCode::CLUSTER_NO_PEERS),
        (503, ErrorCode::CLUSTER_INCOMPLETE),
        (503, ErrorCode::RAFT_GENERAL),
        (503, ErrorCode::STREAM_OFFLINE),
        (503, ErrorCode::STREAM_OFFLINE_REASON),
        (500, ErrorCode::STREAM_STORE_FAILED),
        (500, ErrorCode::INSUFFICIENT_RESOURCES),
        (500, ErrorCode::STORAGE_RESOURCES_EXCEEDED),
        (500, ErrorCode::MEMORY_RESOURCES_EXCEEDED),
        (500, ErrorCode::ACCOUNT_RESOURCES_EXCEEDED),
        (429, ErrorCode::STREAM_TOO_MANY_REQUESTS),
        (408, ErrorCode::BAD_REQUEST),
        (404, ErrorCode::STREAM_NOT_FOUND),
        (400, ErrorCode::CLUSTER_NOT_AVAILABLE),
    ];
    for (code, err_code) in transient_cases {
        let publish_error = build_jetstream_publish_error(code, err_code);
        assert_eq!(
            PublishFailure::from(&publish_error),
            PublishFailure::Unavailable,
            "code={code}, err_code={err_code:?}"
        );
    }

    let permanent_cases = [
        (400, ErrorCode::STREAM_NOT_MATCH),
        (400, ErrorCode::MESSAGE_TTL_DISABLED),
        (400, ErrorCode::MESSAGE_TTL_INVALID),
        (400, ErrorCode::STREAM_MESSAGE_EXCEEDS_MAXIMUM),
        (400, ErrorCode::STREAM_HEADER_EXCEEDS_MAXIMUM),
        (400, ErrorCode::BAD_REQUEST),
    ];
    for (code, err_code) in permanent_cases {
        let publish_error = build_jetstream_publish_error(code, err_code);
        assert_eq!(
            PublishFailure::from(&publish_error),
            PublishFailure::Refused,
            "code={code}, err_code={err_code:?}"
        );
    }
}

#[tokio::test]
async fn publish_failure_from_live_jetstream_wrong_stream_is_refused() {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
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
        PublishFailure::from(&publish_error),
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
async fn publish_claimed_rows_aborts_remaining_sends_when_channel_times_out(pool: PgPool) {
    let client = async_nats::ConnectOptions::new()
        .retry_on_initial_connect()
        .client_capacity(1)
        .connect("nats://127.0.0.1:1")
        .await
        .expect("connect in background with 1-slot channel");
    let mut jetstream = jetstream::new(client);
    jetstream.set_timeout(Duration::from_millis(20));
    let relay = OutboxRelay::new(pool, jetstream, &ParkedRowsMetric::new().meter());
    let rows = vec![
        build_claimed_row("anime.updated", None),
        build_claimed_row("anime.created", None),
        build_claimed_row("anime.deleted", None),
    ];
    let expected_ids: Vec<Uuid> = rows.iter().map(|row| row.outbox_id).collect();

    let batch_outcome = relay.publish_claimed_rows(rows).await;

    assert_eq!(batch_outcome.published_ids, Vec::<Uuid>::new());
    assert_eq!(batch_outcome.refused_ids, Vec::<Uuid>::new());
    assert_eq!(batch_outcome.unavailable_ids.len(), 3);
    for expected_id in expected_ids {
        assert!(batch_outcome.unavailable_ids.contains(&expected_id));
    }
    let batch_error = batch_outcome
        .into_result(3)
        .expect_err("all rows unavailable");
    assert!(
        batch_error
            .to_string()
            .starts_with("NATS did not answer for 3 of 3 outbox rows"),
        "{batch_error}"
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn relay_batch_publishes_rows_with_headers_and_marks_them(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let metric = ParkedRowsMetric::new();
    let relay = OutboxRelay::new(pool.clone(), jetstream.clone(), &metric.meter());
    let catalogue_id = insert_test_outbox_row(
        &pool,
        "character.created",
        b"catalogue",
        Some("00-trace-01"),
    )
    .await
    .expect("insert catalogue outbox row");
    let notification_id = insert_test_outbox_row(
        &pool,
        event_bus::ANIME_STATUS_CHANGED_SUBJECT,
        b"notification",
        None,
    )
    .await
    .expect("insert notification outbox row");

    let anime_start_sequence =
        crate::test_nats::read_next_stream_sequence(&jetstream, EventStream::AnimeEvents).await;
    let notification_start_sequence =
        crate::test_nats::read_next_stream_sequence(&jetstream, EventStream::NotificationEvents)
            .await;

    let claimed_count = relay.relay_batch().await.expect("publish the batch");
    let idle_count = relay.relay_batch().await.expect("nothing left to publish");

    assert_eq!((claimed_count, idle_count), (2, 0));
    assert_eq!(
        read_outbox_row_state(&pool, catalogue_id)
            .await
            .expect("read catalogue row"),
        build_row_state(false, true, false, 0)
    );
    assert_eq!(
        read_outbox_row_state(&pool, notification_id)
            .await
            .expect("read notification row"),
        build_row_state(false, true, false, 0)
    );
    let catalogue_message = read_stored_message(
        &jetstream,
        EventStream::AnimeEvents,
        anime_start_sequence,
        "character.created",
        catalogue_id,
    )
    .await;
    assert_eq!(catalogue_message.payload.as_ref(), b"catalogue");
    assert_eq!(
        read_optional_header(catalogue_message.headers.as_ref(), NATS_MESSAGE_ID),
        Some(catalogue_id.to_string().as_str())
    );
    assert_eq!(
        read_optional_header(catalogue_message.headers.as_ref(), TRACEPARENT_NATS_HEADER),
        Some("00-trace-01")
    );
    let notification_message = read_stored_message(
        &jetstream,
        EventStream::NotificationEvents,
        notification_start_sequence,
        event_bus::ANIME_STATUS_CHANGED_SUBJECT,
        notification_id,
    )
    .await;
    assert_eq!(
        read_optional_header(notification_message.headers.as_ref(), NATS_MESSAGE_TTL),
        Some("86400")
    );
    assert_eq!(metric.read_total(), Some(0));
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
#[traced_test]
async fn relay_batch_unknown_subject_parks_row_at_limit_and_counts_it(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let metric = ParkedRowsMetric::new();
    let relay = OutboxRelay::new(pool.clone(), jetstream, &metric.meter());
    let outbox_id = insert_test_outbox_row(&pool, "anime.renamed", b"notice", None)
        .await
        .expect("insert outbox row");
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
        read_outbox_row_state(&pool, outbox_id)
            .await
            .expect("read outbox row"),
        build_row_state(false, false, true, RELAY_MAX_FAILURES)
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
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay = OutboxRelay::new(pool.clone(), jetstream, &ParkedRowsMetric::new().meter());
    let oversized_payload = vec![0_u8; 2 * 1024 * 1024];
    let outbox_id = insert_test_outbox_row(&pool, "anime.deleted", &oversized_payload, None)
        .await
        .expect("insert outbox row");

    let claimed_count = relay
        .relay_batch()
        .await
        .expect("a refused row does not fail the batch");

    assert_eq!(claimed_count, 1);
    assert_eq!(
        read_outbox_row_state(&pool, outbox_id)
            .await
            .expect("read outbox row"),
        build_row_state(true, false, false, 1)
    );
    assert!(logs_contain("max payload size exceeded"));
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn relay_batch_disconnected_nats_skips_claiming_rows(pool: PgPool) {
    let relay = OutboxRelay::new(
        pool.clone(),
        connect_unreachable_jetstream().await,
        &ParkedRowsMetric::new().meter(),
    );
    let outbox_id = insert_test_outbox_row(&pool, "anime.updated", b"notice", None)
        .await
        .expect("insert outbox row");

    let batch_error = relay.relay_batch().await.expect_err("NATS is down");

    let batch_text = format!("{batch_error:#}");
    assert!(
        batch_text.starts_with("NATS connection is not ready"),
        "{batch_text}"
    );
    assert_eq!(
        read_outbox_row_state(&pool, outbox_id)
            .await
            .expect("read outbox row"),
        build_row_state(false, false, false, 0)
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn relay_batch_missing_stream_on_connected_nats_releases_rows_without_counting(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_empty_test_jetstream().await;
    let relay = OutboxRelay::new(
        pool.clone(),
        jetstream.clone(),
        &ParkedRowsMetric::new().meter(),
    );
    let outbox_id = insert_test_outbox_row(&pool, "anime.updated", b"notice", None)
        .await
        .expect("insert outbox row");

    let batch_outcome = relay.relay_batch().await;
    ensure_streams(&jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("restore streams for other tests");

    let batch_error = batch_outcome.expect_err("stream is missing");
    let batch_text = format!("{batch_error:#}");
    assert!(
        batch_text.starts_with("NATS did not answer for 1 of 1 outbox rows"),
        "{batch_text}"
    );
    assert_eq!(
        read_outbox_row_state(&pool, outbox_id)
            .await
            .expect("read outbox row"),
        build_row_state(false, false, false, 0)
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn relay_batch_closed_pool_names_claim_step(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay = OutboxRelay::new(pool.clone(), jetstream, &ParkedRowsMetric::new().meter());
    pool.close().await;

    let batch_error = relay.relay_batch().await.expect_err("the pool is closed");

    let batch_text = format!("{batch_error:#}");
    assert!(
        batch_text
            .starts_with("cannot claim outbox rows to publish: database connections are closed"),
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
    let claimed_until = Utc::now();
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
            .record_batch_outcome(&batch_outcome, claimed_until)
            .await
            .expect_err("the pool is closed");
        assert_eq!(record_error.to_string(), expected_context);
    }
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_publishes_rows_then_waits_while_idle(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay = OutboxRelay::new(
        pool.clone(),
        jetstream.clone(),
        &ParkedRowsMetric::new().meter(),
    );
    let outbox_id = insert_test_outbox_row(&pool, "episode.deleted", b"run", None)
        .await
        .expect("insert outbox row");

    let run_outcome = tokio::time::timeout(Duration::from_secs(3), relay.run()).await;

    assert!(run_outcome.is_err(), "the relay runs until it is stopped");
    assert_eq!(
        read_outbox_row_state(&pool, outbox_id)
            .await
            .expect("read outbox row"),
        build_row_state(false, true, false, 0)
    );
}

async fn wait_until_published(pool: &PgPool, outbox_ids: &[Uuid], limit: Duration) {
    tokio::time::timeout(limit, async {
        for &outbox_id in outbox_ids {
            while !read_outbox_row_state(pool, outbox_id)
                .await
                .expect("read outbox row")
                .is_published
            {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    })
    .await
    .expect("the relay publishes every row within the limit");
}

/// Waits until a session of this database other than `ended_session` listens, and returns its ID.
async fn wait_for_listener_session(pool: &PgPool, ended_session: Option<i32>) -> i32 {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let listener_session: Option<i32> = sqlx::query_scalar(
                "SELECT pid FROM pg_stat_activity
                 WHERE datname = current_database() AND state = 'idle'
                   AND query LIKE 'LISTEN %' AND pid IS DISTINCT FROM $1",
            )
            .bind(ended_session)
            .fetch_optional(pool)
            .await
            .expect("read the database sessions");
            if let Some(session_id) = listener_session {
                return session_id;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the relay listens")
}

/// Connects a pool like the service's own relay pool, apart from the limits `#[sqlx::test]` shares.
async fn connect_relay_pool(pool: &PgPool, pool_options: PgPoolOptions) -> PgPool {
    pool_options
        .max_connections(1)
        .connect_with((*pool.connect_options()).clone())
        .await
        .expect("connect the relay's pool")
}

/// Runs a relay on `relay_pool` until it is idle, and returns its task and listener session.
async fn start_idle_relay(
    pool: &PgPool,
    relay_pool: PgPool,
    jetstream: jetstream::Context,
) -> (JoinHandle<Infallible>, i32) {
    let relay = OutboxRelay::new(relay_pool, jetstream, &ParkedRowsMetric::new().meter());
    let relay_task = tokio::spawn(relay.run());
    let listener_session = wait_for_listener_session(pool, None).await;
    let first_id = insert_test_outbox_row(pool, "anime.updated", b"first", None)
        .await
        .expect("insert outbox row");
    wait_until_published(pool, &[first_id], WAKE_LIMIT).await;
    // The relay still looks once more for rows after the batch that published this one.
    tokio::time::sleep(Duration::from_millis(500)).await;
    (relay_task, listener_session)
}

async fn insert_row_without_notification(pool: &PgPool) -> Uuid {
    sqlx::query_scalar(
        "INSERT INTO outbox (subject, entity_id, version, payload)
         VALUES ('anime.updated', uuidv7(), 1, 'silent') RETURNING id",
    )
    .fetch_one(pool)
    .await
    .expect("insert a row without a notification")
}

async fn wait_until_nothing_listens(pool: &PgPool) {
    tokio::time::timeout(WAKE_LIMIT, async {
        while sqlx::query_scalar::<_, i64>(
            "SELECT count(*) FROM pg_stat_activity
             WHERE datname = current_database() AND (query LIKE 'LISTEN %' OR query LIKE 'UNLISTEN %')",
        )
        .fetch_one(pool)
        .await
        .expect("read the database sessions")
            > 0
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the listener's session ends");
}

fn count_listener_failures(log_lines: &[&str]) -> usize {
    log_lines
        .iter()
        .filter(|log_line| log_line.contains("outbox relay cannot listen for new rows"))
        .count()
}

async fn cut_session(pool: &PgPool, session_id: i32) {
    sqlx::query("SELECT pg_terminate_backend($1)")
        .bind(session_id)
        .execute(pool)
        .await
        .expect("cut the session");
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_idle_relay_publishes_burst_of_saves_before_next_poll(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay_pool = connect_relay_pool(&pool, PgPoolOptions::new()).await;
    let (relay_task, _) = start_idle_relay(&pool, relay_pool, jetstream).await;

    let mut burst_ids = Vec::new();
    for _ in 0..RELAY_BATCH_SIZE + 50 {
        let outbox_id = insert_test_outbox_row(&pool, "anime.updated", b"burst", None)
            .await
            .expect("insert outbox row");
        burst_ids.push(outbox_id);
    }

    wait_until_published(&pool, &burst_ids, WAKE_LIMIT).await;
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_row_without_notification_is_published_by_poll(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay_pool = connect_relay_pool(&pool, PgPoolOptions::new()).await;
    let (relay_task, _) = start_idle_relay(&pool, relay_pool, jetstream).await;

    let silent_id = insert_row_without_notification(&pool).await;
    let inserted_at = Instant::now();

    wait_until_published(&pool, &[silent_id], RELAY_POLL_INTERVAL + WAKE_LIMIT).await;
    relay_task.abort();
    let waited = inserted_at.elapsed();
    assert!(waited > WAKE_LIMIT, "a poll did not find it: {waited:?}");
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_cut_listener_connection_publishes_waiting_row_before_next_poll(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay_pool = connect_relay_pool(&pool, PgPoolOptions::new()).await;
    let (relay_task, listener_session) = start_idle_relay(&pool, relay_pool, jetstream).await;
    let silent_id = insert_row_without_notification(&pool).await;

    cut_session(&pool, listener_session).await;

    wait_until_published(&pool, &[silent_id], WAKE_LIMIT).await;
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_reconnect_longer_than_poll_still_publishes_row_saved_meanwhile(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let connect_gate = Arc::new(RwLock::new(()));
    let relay_gate = Arc::clone(&connect_gate);
    let gated_options = PgPoolOptions::new()
        .acquire_timeout(RELAY_POLL_INTERVAL * 3)
        .after_connect(move |_, _| {
            let relay_gate = Arc::clone(&relay_gate);
            Box::pin(async move {
                drop(relay_gate.read().await);
                Ok(())
            })
        });
    let relay_pool = connect_relay_pool(&pool, gated_options).await;
    let (relay_task, listener_session) = start_idle_relay(&pool, relay_pool, jetstream).await;

    let closed_gate = connect_gate.write().await;
    cut_session(&pool, listener_session).await;
    tokio::time::sleep(RELAY_POLL_INTERVAL + Duration::from_secs(1)).await;
    let silent_id = insert_row_without_notification(&pool).await;
    drop(closed_gate);

    wait_until_published(&pool, &[silent_id], WAKE_LIMIT).await;
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_pool_of_one_connection_publishes_before_next_poll(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay_pool = connect_relay_pool(&pool, PgPoolOptions::new()).await;
    let (relay_task, _) = start_idle_relay(&pool, relay_pool, jetstream).await;

    let outbox_id = insert_test_outbox_row(&pool, "anime.updated", b"saved", None)
        .await
        .expect("insert outbox row");

    wait_until_published(&pool, &[outbox_id], WAKE_LIMIT).await;
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
#[traced_test]
async fn run_refused_second_connection_never_delays_waiting_batches(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let opened_connections = AtomicUsize::new(0);
    let refusing_options = PgPoolOptions::new()
        .acquire_timeout(Duration::from_secs(1))
        .after_connect(move |_, _| {
            let is_first = opened_connections.fetch_add(1, Ordering::SeqCst) == 0;
            Box::pin(async move {
                if is_first {
                    Ok(())
                } else {
                    Err(sqlx::Error::Protocol("too many connections".to_owned()))
                }
            })
        });
    let relay_pool = connect_relay_pool(&pool, refusing_options).await;
    let mut outbox_ids = Vec::new();
    for _ in 0..RELAY_BATCH_SIZE * 5 {
        outbox_ids.push(insert_row_without_notification(&pool).await);
    }

    let relay = OutboxRelay::new(relay_pool, jetstream, &ParkedRowsMetric::new().meter());
    let relay_task = tokio::spawn(relay.run().in_current_span());

    wait_until_published(&pool, &outbox_ids, WAKE_LIMIT).await;
    tokio::time::sleep(WAKE_LIMIT).await;
    relay_task.abort();
    logs_assert(|log_lines| match count_listener_failures(log_lines) {
        1 => Ok(()),
        failure_count => Err(format!("listening was tried {failure_count} times")),
    });
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_unreachable_nats_still_reads_notifications(pool: PgPool) {
    let relay = OutboxRelay::new(
        pool.clone(),
        connect_unreachable_jetstream().await,
        &ParkedRowsMetric::new().meter(),
    );
    let relay_task = tokio::spawn(relay.run());
    let listener_session = wait_for_listener_session(&pool, None).await;

    // Far more than the socket between PostgreSQL and the relay can hold unread.
    sqlx::query(
        "SELECT pg_notify('outbox', repeat('x', 7900) || number)
         FROM generate_series(1, 2000) AS number",
    )
    .execute(&pool)
    .await
    .expect("send the notifications");

    // PostgreSQL has started sending by now, and waits in ClientWrite while nothing reads.
    tokio::time::sleep(Duration::from_millis(500)).await;
    tokio::time::timeout(Duration::from_secs(20), async {
        while sqlx::query_scalar::<_, Option<String>>(
            "SELECT wait_event FROM pg_stat_activity WHERE pid = $1",
        )
        .bind(listener_session)
        .fetch_one(&pool)
        .await
        .expect("read the listener's session")
        .is_none_or(|wait_event| wait_event != "ClientRead")
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the relay reads every notification");
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_unreachable_nats_never_blocks_pool_close(pool: PgPool) {
    let relay_pool = connect_relay_pool(&pool, PgPoolOptions::new()).await;
    let relay = OutboxRelay::new(
        relay_pool.clone(),
        connect_unreachable_jetstream().await,
        &ParkedRowsMetric::new().meter(),
    );
    let relay_task = tokio::spawn(relay.run());
    wait_for_listener_session(&pool, None).await;

    tokio::time::timeout(WAKE_LIMIT, relay_pool.close())
        .await
        .expect("the pool closes");

    wait_until_nothing_listens(&pool).await;
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_cut_listener_connection_listens_again_and_publishes_missed_row(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay = OutboxRelay::new(pool.clone(), jetstream, &ParkedRowsMetric::new().meter());
    let relay_task = tokio::spawn(relay.run());
    let cut_session = wait_for_listener_session(&pool, None).await;

    // Ending the session in the transaction that saves the row loses the row's notification.
    let mut transaction = pool.begin().await.expect("begin transaction");
    let missed_id: Uuid = sqlx::query_scalar(
        "INSERT INTO outbox (subject, entity_id, version, payload)
         VALUES ('anime.updated', uuidv7(), 1, 'missed') RETURNING id",
    )
    .fetch_one(&mut *transaction)
    .await
    .expect("insert the missed row");
    sqlx::query("SELECT pg_terminate_backend($1)")
        .bind(cut_session)
        .execute(&mut *transaction)
        .await
        .expect("cut the listener's connection");
    transaction.commit().await.expect("commit the missed row");

    wait_until_published(&pool, &[missed_id], RELAY_POLL_INTERVAL + WAKE_LIMIT).await;
    wait_for_listener_session(&pool, Some(cut_session)).await;
    let later_id = insert_test_outbox_row(&pool, "anime.updated", b"later", None)
        .await
        .expect("insert outbox row");
    wait_until_published(&pool, &[later_id], WAKE_LIMIT).await;
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
#[traced_test]
async fn run_refused_listener_connection_recovers_once_database_accepts_connections(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let relay_pool = PgPoolOptions::new()
        .max_connections(2)
        .acquire_timeout(Duration::from_secs(2))
        .connect_with((*pool.connect_options()).clone())
        .await
        .expect("connect the relay's pool");
    let relay = OutboxRelay::new(relay_pool, jetstream, &ParkedRowsMetric::new().meter());
    let relay_task = tokio::spawn(relay.run().in_current_span());
    let cut_session = wait_for_listener_session(&pool, None).await;
    let database_name: String = sqlx::query_scalar("SELECT current_database()")
        .fetch_one(&pool)
        .await
        .expect("read the database name");
    // PostgreSQL refuses this setting for the database a session is connected to.
    let mut admin_connection = (*pool.connect_options())
        .clone()
        .database("postgres")
        .connect()
        .await
        .expect("connect to the maintenance database");

    sqlx::query(sqlx::AssertSqlSafe(format!(
        "ALTER DATABASE \"{database_name}\" ALLOW_CONNECTIONS false"
    )))
    .execute(&mut admin_connection)
    .await
    .expect("refuse new connections");
    sqlx::query(
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity
         WHERE datname = $1",
    )
    .bind(&database_name)
    .execute(&mut admin_connection)
    .await
    .expect("cut the relay's connections");
    tokio::time::timeout(Duration::from_secs(10), async {
        while !logs_contain("outbox relay cannot listen for new rows") {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the relay reports that it cannot listen");
    sqlx::query(sqlx::AssertSqlSafe(format!(
        "ALTER DATABASE \"{database_name}\" ALLOW_CONNECTIONS true"
    )))
    .execute(&mut admin_connection)
    .await
    .expect("accept connections again");

    wait_for_listener_session(&pool, Some(cut_session)).await;
    let later_id = insert_test_outbox_row(&pool, "anime.updated", b"later", None)
        .await
        .expect("insert outbox row");
    wait_until_published(&pool, &[later_id], WAKE_LIMIT).await;
    relay_task.abort();
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn run_two_woken_relays_send_each_row_once(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    // A plain subscription also sees the repeats that JetStream drops.
    let nats_client = async_nats::connect(read_nats_test_url())
        .await
        .expect("connect to the test NATS");
    let mut sent_messages = nats_client
        .subscribe("anime.updated")
        .await
        .expect("subscribe to the events");
    nats_client
        .flush()
        .await
        .expect("register the subscription");
    let relay_pools = [
        connect_relay_pool(&pool, PgPoolOptions::new()).await,
        connect_relay_pool(&pool, PgPoolOptions::new()).await,
    ];
    let relay_tasks = relay_pools.map(|relay_pool| {
        let relay = OutboxRelay::new(
            relay_pool,
            jetstream.clone(),
            &ParkedRowsMetric::new().meter(),
        );
        tokio::spawn(relay.run())
    });
    let first_listener = wait_for_listener_session(&pool, None).await;
    wait_for_listener_session(&pool, Some(first_listener)).await;

    let mut outbox_ids = Vec::new();
    for _ in 0..RELAY_BATCH_SIZE + 50 {
        let outbox_id = insert_test_outbox_row(&pool, "anime.updated", b"shared", None)
            .await
            .expect("insert outbox row");
        outbox_ids.push(outbox_id);
    }
    wait_until_published(&pool, &outbox_ids, WAKE_LIMIT).await;
    for relay_task in relay_tasks {
        relay_task.abort();
    }

    // Other tests publish to the same subject, so only this test's messages count.
    let mut sent_ids = Vec::new();
    while let Ok(Some(message)) =
        tokio::time::timeout(Duration::from_millis(500), sent_messages.next()).await
    {
        let message_id = message
            .headers
            .as_ref()
            .and_then(|headers| headers.get(NATS_MESSAGE_ID))
            .and_then(|message_id| message_id.as_str().parse::<Uuid>().ok());
        sent_ids.extend(message_id.filter(|message_id| outbox_ids.contains(message_id)));
    }
    sent_ids.sort_unstable();
    outbox_ids.sort_unstable();
    assert_eq!(sent_ids, outbox_ids);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn wait_for_outbox_rows_many_notifications_end_one_wait(pool: PgPool) {
    let relay = OutboxRelay::new(
        pool.clone(),
        connect_unreachable_jetstream().await,
        &ParkedRowsMetric::new().meter(),
    );
    let committed_rows = Notify::new();
    let check_waits = async {
        tokio::time::timeout(WAKE_LIMIT, wait_for_outbox_rows(&committed_rows))
            .await
            .expect("the start of listening ends a wait");
        let listener_session = wait_for_listener_session(&pool, None).await;
        for _ in 0..20 {
            insert_test_outbox_row(&pool, "anime.updated", b"notice", None)
                .await
                .expect("insert outbox row");
        }
        // Lets the listener read every notification before the first wait.
        tokio::time::sleep(Duration::from_millis(500)).await;

        tokio::time::timeout(WAKE_LIMIT, wait_for_outbox_rows(&committed_rows))
            .await
            .expect("a notification ends the wait");
        let second_wait =
            tokio::time::timeout(WAKE_LIMIT, wait_for_outbox_rows(&committed_rows)).await;

        assert!(
            second_wait.is_err(),
            "the first wait covered every notification"
        );
        assert_eq!(
            wait_for_listener_session(&pool, None).await,
            listener_session
        );
    };

    tokio::select! {
        never = relay.listen_for_rows(&committed_rows) => match never {},
        () = check_waits => {}
    }
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
#[traced_test]
async fn listen_for_rows_closed_pool_logs_and_drops_listener(pool: PgPool) {
    let relay_pool = connect_relay_pool(&pool, PgPoolOptions::new()).await;
    let relay = OutboxRelay::new(
        relay_pool.clone(),
        connect_unreachable_jetstream().await,
        &ParkedRowsMetric::new().meter(),
    );
    let committed_rows = Notify::new();
    let failure_count = Cell::new(0);
    let close_pool = async {
        committed_rows.notified().await;
        let started_at = Instant::now();
        relay_pool.close().await;
        wait_until_nothing_listens(&pool).await;
        assert!(logs_contain("outbox relay cannot listen for new rows"));
        assert!(logs_contain("database connections are closed"));
        while failure_count.get() < 2 {
            tokio::time::sleep(Duration::from_millis(20)).await;
            logs_assert(|log_lines| {
                failure_count.set(count_listener_failures(log_lines));
                Ok(())
            });
        }
        started_at.elapsed()
    };

    let waited = tokio::time::timeout(RELAY_FAILURE_WAIT + WAKE_LIMIT, async {
        tokio::select! {
            never = relay.listen_for_rows(&committed_rows) => match never {},
            waited = close_pool => waited,
        }
    })
    .await
    .expect("the pool closes");

    assert!(waited >= RELAY_FAILURE_WAIT, "waited only {waited:?}");
}

#[tokio::test(start_paused = true)]
#[traced_test]
async fn wait_for_outbox_rows_without_listener_waits_for_next_poll() {
    let closed_pool = PgPoolOptions::new()
        .connect_lazy("postgres://127.0.0.1:1/unused")
        .expect("a well-formed URL needs no server");
    closed_pool.close().await;
    let relay = OutboxRelay::new(
        closed_pool,
        connect_unreachable_jetstream().await,
        &ParkedRowsMetric::new().meter(),
    );
    let committed_rows = Notify::new();
    let started_at = Instant::now();

    tokio::select! {
        never = relay.listen_for_rows(&committed_rows) => match never {},
        () = wait_for_outbox_rows(&committed_rows) => {}
    }

    assert_eq!(started_at.elapsed(), RELAY_POLL_INTERVAL);
    assert!(logs_contain("outbox relay cannot listen for new rows"));
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
#[traced_test]
async fn run_failed_batch_logs_and_keeps_running(pool: PgPool) {
    let relay = OutboxRelay::new(
        pool.clone(),
        connect_unreachable_jetstream().await,
        &ParkedRowsMetric::new().meter(),
    );

    let run_outcome = tokio::time::timeout(Duration::from_secs(1), relay.run()).await;

    assert!(run_outcome.is_err(), "a failed batch never stops the relay");
    assert!(logs_contain("outbox batch failed"));
    assert!(logs_contain("NATS connection is not ready"));
}

#[tokio::test(start_paused = true)]
#[traced_test]
async fn supervise_outbox_relay_panicked_task_restarts_after_wait() {
    let start_count = Arc::new(AtomicUsize::new(0));
    let task_starts = Arc::clone(&start_count);
    let start_relay = move || {
        let start_number = task_starts.fetch_add(1, Ordering::SeqCst);
        async move {
            assert!(start_number > 0, "the first relay task fails");
            std::future::pending::<Infallible>().await
        }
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

#[tokio::test]
async fn supervise_outbox_relay_dropping_supervisor_aborts_child_task() {
    let child_dropped = Arc::new(Notify::new());
    let child_started = Arc::new(Notify::new());
    let dropped_signal = Arc::clone(&child_dropped);
    let started_notify = Arc::clone(&child_started);

    let supervisor = tokio::spawn(supervise_outbox_relay(move || {
        let drop_guard = DropSignal(Arc::clone(&dropped_signal));
        let notify = Arc::clone(&started_notify);
        async move {
            let _guard = drop_guard;
            notify.notify_one();
            std::future::pending::<Infallible>().await
        }
    }));

    child_started.notified().await;
    supervisor.abort();
    let _ = supervisor.await;

    tokio::time::timeout(Duration::from_secs(1), child_dropped.notified())
        .await
        .expect("dropping the supervisor must abort its child task");
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn supervise_outbox_relay_runs_relay_which_records_zero_parked_rows(pool: PgPool) {
    let (jetstream, _stream_guard) = connect_test_jetstream().await;
    let metric = ParkedRowsMetric::new();
    let relay = OutboxRelay::new(pool.clone(), jetstream, &metric.meter());
    let outbox_id = insert_test_outbox_row(&pool, "character.deleted", b"supervised", None)
        .await
        .expect("insert outbox row");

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
        read_outbox_row_state(&pool, outbox_id)
            .await
            .expect("read outbox row"),
        build_row_state(false, true, false, 0)
    );
}
