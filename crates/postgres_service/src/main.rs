//! Entry point for the Echora PostgreSQL gRPC service.

use std::env::VarError;
use std::time::Duration;

use anyhow::Context as _;
use common::{CommonSettings, init_telemetry};
use echora_protos::postgres_service_proto::v1::postgres_service_server::{
    PostgresServiceServer, SERVICE_NAME as GRPC_SERVICE_NAME,
};
use event_bus::{EventBus, StreamReplicas};
use mimalloc::MiMalloc;
use postgres_db::{ACQUIRE_TIMEOUT, STATEMENT_TIMEOUT, connect_pool, run_migrations};
use postgres_service::{
    MAX_PAGE_MESSAGE_BYTES, OutboxRelay, PostgresGrpcService, SERVICE_NAME, build_request_span,
    read_providers_without_review, supervise_outbox_relay,
};
use tokio::signal::unix::{Signal, SignalKind, signal};
use tonic::codec::CompressionEncoding;
use tonic::transport::Server;
use tonic_health::ServingStatus;
use tonic_health::server::HealthReporter;
use tracing::Level;

/// Uses mimalloc, which serves the service's many small allocations faster than the system allocator.
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Name the service's NATS connection reports, shown by `nats server report connections`.
const NATS_CLIENT_NAME: &str = SERVICE_NAME;

/// Wait between attempts to set up the JetStream streams while NATS is unreachable.
///
/// Short enough that the streams exist soon after NATS starts, long enough that an outage
/// logs one warning every few seconds rather than a flood.
const STREAM_SETUP_RETRY_WAIT: Duration = Duration::from_secs(5);

/// Most connections the gRPC handlers use at once.
///
/// Each replica opens this many plus the relay's two, and all replicas together must stay below
/// PostgreSQL's `max_connections`, 100 by default.
const REQUEST_CONNECTIONS: u32 = 10;

/// Connections kept for the outbox relay's statements, which run one at a time.
///
/// They are apart from [`REQUEST_CONNECTIONS`], so blocked requests never stop saved events
/// from being published. The relay opens one more connection to listen for new rows.
const RELAY_CONNECTIONS: u32 = 1;

/// Longest a request may take, from its headers to its answer.
///
/// An expired request is dropped, which rolls its transaction back, and its caller gets
/// `CANCELLED`. The Update Service gives up on its shortest calls after 30 seconds, so ending
/// here first tells it the outcome and leaves no work running that nobody waits for.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);

const _: () = assert!(
    ACQUIRE_TIMEOUT.as_millis() + STATEMENT_TIMEOUT.as_millis() < REQUEST_TIMEOUT.as_millis(),
    "REQUEST_TIMEOUT must leave room for a connection wait and a full statement, or it hides the database's own error"
);

/// Starts the PostgreSQL Service's gRPC server and runs until `SIGINT` or `SIGTERM`.
///
/// The JetStream streams are set up in the background after every connect to NATS, retried
/// until JetStream accepts them, and the outbox relay publishes saved events in the background.
///
/// # Errors
///
/// Returns an error when settings, telemetry, the signal handlers, the database or the
/// server fail to start, when `NATS_URL` is not a NATS server address, or when
/// `NATS_STREAM_REPLICAS` is outside 1 to 5.
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let settings = CommonSettings::from_env()?;
    let stream_replicas = StreamReplicas::new(settings.nats_stream_replicas)
        .context("invalid environment variable NATS_STREAM_REPLICAS")?;
    let _telemetry_guard = init_telemetry(SERVICE_NAME, &settings)?;
    let listen_addr = settings.postgres_service_addr()?;
    let database_url =
        std::env::var("DATABASE_URL").context("DATABASE_URL must be set for postgres_service")?;
    // Migrations hold a session lock and the relay listens, and neither works through PgBouncer
    // in transaction mode.
    let (direct_url_variable, direct_database_url) = match std::env::var("DATABASE_DIRECT_URL") {
        Err(VarError::NotPresent) => ("DATABASE_URL", database_url.clone()),
        configured_url => (
            "DATABASE_DIRECT_URL",
            configured_url.context("invalid environment variable DATABASE_DIRECT_URL")?,
        ),
    };
    let describe_direct_failure =
        || format!("cannot use the database address in {direct_url_variable}");
    let interrupt_signal = signal(SignalKind::interrupt())?;
    let terminate_signal = signal(SignalKind::terminate())?;

    run_migrations(&direct_database_url)
        .await
        .with_context(describe_direct_failure)?;
    let request_pool = connect_pool(&database_url, REQUEST_CONNECTIONS)
        .await
        .context("cannot use the database address in DATABASE_URL")?;
    let relay_pool = connect_pool(&direct_database_url, RELAY_CONNECTIONS)
        .await
        .with_context(describe_direct_failure)?;

    // Reads and saves never wait for NATS, since saved rows wait in the outbox until it answers.
    // The connection lives as long as `event_bus`, and the streams are set up after every connect.
    let event_bus = EventBus::connect(&settings.nats_url, NATS_CLIENT_NAME).await?;
    tokio::spawn(
        event_bus
            .clone()
            .keep_streams_ready(stream_replicas, STREAM_SETUP_RETRY_WAIT),
    );
    // The relay publishes the rows saves wrote, and is started again if it ever exits.
    let outbox_relay = OutboxRelay::new(
        relay_pool,
        event_bus.jetstream().clone(),
        &opentelemetry::global::meter(SERVICE_NAME),
    );
    tokio::spawn(supervise_outbox_relay(move || outbox_relay.clone().run()));

    let (health_reporter, health_service) = tonic_health::server::health_reporter();
    health_reporter
        .set_serving::<PostgresServiceServer<PostgresGrpcService>>()
        .await;

    let providers_without_review =
        read_providers_without_review(|setting_name| std::env::var(setting_name).ok());
    let grpc_service = PostgresServiceServer::new(PostgresGrpcService::new(
        request_pool,
        providers_without_review,
    ))
    .max_decoding_message_size(MAX_PAGE_MESSAGE_BYTES)
    .max_encoding_message_size(MAX_PAGE_MESSAGE_BYTES)
    .accept_compressed(CompressionEncoding::Gzip)
    .send_compressed(CompressionEncoding::Gzip);

    tracing::event!(
        name: "postgres_service.server.starting",
        Level::INFO,
        server.address = %listen_addr,
        "starting postgres_service gRPC server on {{server.address}}",
    );

    Server::builder()
        .trace_fn(build_request_span)
        .timeout(REQUEST_TIMEOUT)
        .add_service(health_service)
        .add_service(grpc_service)
        .serve_with_shutdown(listen_addr, async move {
            wait_for_shutdown(interrupt_signal, terminate_signal).await;
            report_not_serving(health_reporter).await;
        })
        .await?;

    Ok(())
}

/// Waits until the process receives `SIGINT` or `SIGTERM`.
async fn wait_for_shutdown(mut interrupt_signal: Signal, mut terminate_signal: Signal) {
    tokio::select! {
        _ = interrupt_signal.recv() => {},
        _ = terminate_signal.recv() => {},
    }
    tracing::event!(
        name: "postgres_service.server.stopping",
        Level::INFO,
        "received shutdown signal, stopping postgres_service",
    );
}

/// Reports `NOT_SERVING` to every client watching the server's health, then ends their streams.
///
/// The server stops only after every open stream has ended, and a health watch never ends by
/// itself. Clearing a status ends its watches, which still deliver `NOT_SERVING` first.
async fn report_not_serving(mut health_reporter: HealthReporter) {
    // The empty name stands for the whole server in the gRPC health checking protocol.
    for service_name in ["", GRPC_SERVICE_NAME] {
        health_reporter
            .set_service_status(service_name, ServingStatus::NotServing)
            .await;
        health_reporter.clear_service_status(service_name).await;
    }
}
