//! The span that covers one call of the PostgreSQL Service.

use echora_protos::postgres_service_proto::v1::postgres_service_server::SERVICE_NAME as GRPC_SERVICE_NAME;
use opentelemetry_http::HeaderExtractor;
use tonic::codegen::http;
use tracing::Span;
use tracing_opentelemetry::OpenTelemetrySpanExt as _;

/// Builds the span that covers one call of the PostgreSQL Service.
///
/// The span continues the caller's trace when the request carries a `traceparent` header, and
/// starts a new trace otherwise. Other services on the same port get no span, since the health
/// check is called every few seconds and would fill the traces with noise.
///
/// The span's name and fields follow the [OpenTelemetry conventions for gRPC][conventions].
///
/// [conventions]: https://opentelemetry.io/docs/specs/semconv/rpc/grpc/
pub fn build_request_span(request: &http::Request<()>) -> Span {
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

#[cfg(test)]
mod tests {
    use opentelemetry::trace::{SpanId, SpanKind, Status, TraceId, TracerProvider as _};
    use opentelemetry_sdk::propagation::TraceContextPropagator;
    use opentelemetry_sdk::trace::{InMemorySpanExporter, SdkTracerProvider, SpanData};
    use tracing_subscriber::EnvFilter;
    use tracing_subscriber::layer::SubscriberExt as _;

    use super::*;
    use crate::TRACEPARENT_HEADER;
    use crate::service;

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
