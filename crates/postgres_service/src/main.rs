//! Entry point for the Echora PostgreSQL gRPC service.

mod anime_links_mapping;
mod anime_mapping;
mod anime_relations_mapping;
mod anime_schedule_and_stats_mapping;
mod character_mapping;
mod episode_mapping;
mod lookup_text;
mod outbox_relay;
mod read_mapping;
mod service;
#[cfg(test)]
mod test_nats;

use std::time::Duration;

use anyhow::Context as _;
use common::{CommonSettings, init_telemetry};
use event_bus::{EventBus, StreamReplicas};
use mimalloc::MiMalloc;
use postgres_db::{connect_pool, run_migrations};
use tokio::signal::unix::{Signal, SignalKind, signal};
use tonic::codec::CompressionEncoding;
use tonic::transport::Server;
use tracing::Level;

use outbox_relay::{OutboxRelay, supervise_outbox_relay};
use service::postgres_service_proto::v1::postgres_service_server::PostgresServiceServer;
use service::{MAX_PAGE_MESSAGE_BYTES, PostgresGrpcService, read_providers_without_review};

/// Uses mimalloc, which serves the service's many small allocations faster than the system allocator.
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Name the service reports in its telemetry and names its OpenTelemetry meter after.
pub(crate) const SERVICE_NAME: &str = "echora-postgres-service";

/// Header that carries a caller's W3C trace context, in gRPC metadata and in NATS messages alike.
pub(crate) const TRACEPARENT_HEADER: &str = "traceparent";

/// Name the service's NATS connection reports, shown by `nats server report connections`.
const NATS_CLIENT_NAME: &str = SERVICE_NAME;

/// Wait between attempts to set up the JetStream streams while NATS is unreachable.
///
/// Short enough that the streams exist soon after NATS starts, long enough that an outage
/// logs one warning every few seconds rather than a flood.
const STREAM_SETUP_RETRY_WAIT: Duration = Duration::from_secs(5);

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
    let interrupt_signal = signal(SignalKind::interrupt())?;
    let terminate_signal = signal(SignalKind::terminate())?;

    let pool = connect_pool(&database_url, 10).await?;
    run_migrations(&pool).await?;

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
        pool.clone(),
        event_bus.jetstream().clone(),
        &opentelemetry::global::meter(SERVICE_NAME),
    );
    tokio::spawn(supervise_outbox_relay(move || outbox_relay.clone().run()));

    let (health_reporter, health_service) = tonic_health::server::health_reporter();
    health_reporter
        .set_serving::<tonic_health::pb::health_server::HealthServer<tonic_health::server::HealthReporter>>()
        .await;

    let providers_without_review =
        read_providers_without_review(|setting_name| std::env::var(setting_name).ok());
    let grpc_service =
        PostgresServiceServer::new(PostgresGrpcService::new(pool, providers_without_review))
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
        .add_service(health_service)
        .add_service(grpc_service)
        .serve_with_shutdown(
            listen_addr,
            wait_for_shutdown(interrupt_signal, terminate_signal),
        )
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
