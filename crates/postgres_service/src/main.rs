//! Entry point for the Echora PostgreSQL gRPC service.

mod anime_links_mapping;
mod anime_mapping;
mod anime_relations_mapping;
mod anime_schedule_and_stats_mapping;
mod character_mapping;
mod episode_mapping;
mod event_encoder;
mod outbox_relay;
mod read_mapping;
mod record_hash;
mod service;
#[cfg(test)]
mod test_lookup;
#[cfg(test)]
mod test_nats;

use std::time::Duration;

use anyhow::Context as _;
use common::{CommonSettings, init_telemetry};
use event_bus::{EventBus, StreamReplicas};
use mimalloc::MiMalloc;
use opentelemetry_http::HeaderExtractor;
use postgres_db::{ACQUIRE_TIMEOUT, STATEMENT_TIMEOUT, connect_pool, run_migrations};
use tokio::signal::unix::{Signal, SignalKind, signal};
use tonic::codec::CompressionEncoding;
use tonic::codegen::http;
use tonic::transport::Server;
use tonic_health::ServingStatus;
use tonic_health::server::HealthReporter;
use tracing::{Level, Span};
use tracing_opentelemetry::OpenTelemetrySpanExt as _;

use outbox_relay::{OutboxRelay, supervise_outbox_relay};
use service::postgres_service_proto::v1::postgres_service_server::{
    PostgresServiceServer, SERVICE_NAME as GRPC_SERVICE_NAME,
};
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

/// Most connections the gRPC handlers use at once.
///
/// Each replica opens this many plus [`RELAY_CONNECTIONS`], and all replicas together must stay
/// below PostgreSQL's `max_connections`, 100 by default.
const REQUEST_CONNECTIONS: u32 = 10;

/// Connections kept for the outbox relay, which runs one statement at a time.
///
/// They are apart from [`REQUEST_CONNECTIONS`], so blocked requests never stop saved events
/// from being published.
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
    let interrupt_signal = signal(SignalKind::interrupt())?;
    let terminate_signal = signal(SignalKind::terminate())?;

    run_migrations(&database_url).await?;
    let request_pool = connect_pool(&database_url, REQUEST_CONNECTIONS).await?;
    let relay_pool = connect_pool(&database_url, RELAY_CONNECTIONS).await?;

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

/// Builds the span that covers one call of the PostgreSQL Service.
///
/// The span continues the caller's trace when the request carries a `traceparent` header, and
/// starts a new trace otherwise. Other services on the same port get no span, since the health
/// check is called every few seconds and would fill the traces with noise.
///
/// The span's name and fields follow the [OpenTelemetry conventions for gRPC][conventions].
///
/// [conventions]: https://opentelemetry.io/docs/specs/semconv/rpc/grpc/
fn build_request_span(request: &http::Request<()>) -> Span {
    let Some(method_name) = request.uri().path().strip_prefix('/').filter(|grpc_path| {
        grpc_path
            .split_once('/')
            .is_some_and(|(service_name, _)| service_name == GRPC_SERVICE_NAME)
    }) else {
        return Span::none();
    };
    // `LOG_LEVEL` drops spans below it, and a logged error needs its span at every level. The
    // span's level does not mark the call as failed.
    let request_span = tracing::error_span!(
        "rpc.server",
        otel.name = method_name,
        otel.kind = "server",
        rpc.system.name = "grpc",
        rpc.method = method_name,
    );
    let caller_context = opentelemetry::global::get_text_map_propagator(|propagator| {
        propagator.extract(&HeaderExtractor(request.headers()))
    });
    // Fails only while traces are not exported, when there is no trace to join.
    let _ = request_span.set_parent(caller_context);
    request_span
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

#[cfg(test)]
mod tests {
    use opentelemetry::trace::{SpanId, SpanKind, Status, TraceId, TracerProvider as _};
    use opentelemetry_sdk::propagation::TraceContextPropagator;
    use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider, SpanData};
    use tracing_subscriber::EnvFilter;
    use tracing_subscriber::layer::SubscriberExt as _;

    use super::*;

    /// Runs `inside_span` in the span of a request, then returns the spans it exported.
    fn export_request_spans(
        log_level: &str,
        request: &http::Request<()>,
        inside_span: impl FnOnce(),
    ) -> Vec<SpanData> {
        opentelemetry::global::set_text_map_propagator(TraceContextPropagator::new());
        let span_exporter = InMemorySpanExporter::default();
        let tracer_provider = SdkTracerProvider::builder()
            .with_simple_exporter(span_exporter.clone())
            .build();
        let subscriber = tracing_subscriber::registry()
            .with(EnvFilter::new(log_level))
            .with(tracing_opentelemetry::layer().with_tracer(tracer_provider.tracer("test")));
        tracing::subscriber::with_default(subscriber, || {
            build_request_span(request).in_scope(inside_span);
        });
        span_exporter
            .get_finished_spans()
            .expect("read the exported spans")
    }

    #[test]
    fn build_request_span_traceparent_joins_caller_trace() {
        let request = http::Request::builder()
            .uri("http://localhost/postgres_service.v1.PostgresService/LoadAnime")
            .header(
                TRACEPARENT_HEADER,
                "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
            )
            .body(())
            .expect("build request");

        let request_spans = export_request_spans("error", &request, || {
            let database_failure = postgres_db::Error::from(sqlx::Error::PoolTimedOut);
            let _ = service::map_db_error(&database_failure);
        });

        let [request_span] = request_spans.as_slice() else {
            panic!("expected one span, found {request_spans:?}");
        };
        assert_eq!(
            request_span.name,
            "postgres_service.v1.PostgresService/LoadAnime"
        );
        assert_eq!(request_span.span_kind, SpanKind::Server);
        assert_eq!(
            request_span.span_context.trace_id(),
            TraceId::from_hex("0af7651916cd43dd8448eb211c80319c").expect("parse trace ID")
        );
        assert_eq!(
            request_span.parent_span_id,
            SpanId::from_hex("b7ad6b7169203331").expect("parse span ID")
        );
        assert!(matches!(request_span.status, Status::Error { .. }));
        let [error_event] = request_span.events.events.as_slice() else {
            panic!("expected one event, found {:?}", request_span.events);
        };
        assert!(error_event.attributes.iter().any(|attribute| {
            attribute.key.as_str() == "error.message"
                && attribute
                    .value
                    .as_str()
                    .contains(&sqlx::Error::PoolTimedOut.to_string())
        }));
    }

    #[test]
    fn build_request_span_missing_traceparent_starts_new_trace() {
        let request = http::Request::builder()
            .uri("http://localhost/postgres_service.v1.PostgresService/GetAnime")
            .body(())
            .expect("build request");

        let request_spans = export_request_spans("info", &request, || ());

        let [request_span] = request_spans.as_slice() else {
            panic!("expected one span, found {request_spans:?}");
        };
        assert_eq!(
            request_span.name,
            "postgres_service.v1.PostgresService/GetAnime"
        );
        assert_eq!(request_span.parent_span_id, SpanId::INVALID);
        assert_ne!(request_span.span_context.trace_id(), TraceId::INVALID);
        assert_eq!(request_span.status, Status::Unset);
    }

    #[test]
    fn build_request_span_every_log_level_keeps_successful_call_unfailed() {
        let request = http::Request::builder()
            .uri("http://localhost/postgres_service.v1.PostgresService/GetAnime")
            .body(())
            .expect("build request");

        for log_level in ["debug", "info", "warn", "error"] {
            let request_spans = export_request_spans(log_level, &request, || ());

            let [request_span] = request_spans.as_slice() else {
                panic!("expected one span at {log_level}, found {request_spans:?}");
            };
            assert_eq!(request_span.status, Status::Unset, "{log_level}");
        }
    }

    #[test]
    fn build_request_span_other_paths_return_no_span() {
        for other_path in ["/grpc.health.v1.Health/Check", "/", "*"] {
            let request = http::Request::builder()
                .uri(other_path)
                .body(())
                .expect("build request");

            assert!(
                export_request_spans("info", &request, || ()).is_empty(),
                "{other_path} must not start a trace"
            );
        }
    }
}
