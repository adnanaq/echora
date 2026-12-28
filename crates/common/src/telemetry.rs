//! Structured logging and OpenTelemetry bootstrap for Echora Rust services.

use std::collections::HashMap;

use opentelemetry::KeyValue;
use opentelemetry::global;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::WithExportConfig as _;
use opentelemetry_resource_detectors::ServiceInstanceIdResourceDetector;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::metrics::SdkMeterProvider;
use opentelemetry_sdk::propagation::TraceContextPropagator;
use opentelemetry_sdk::resource::ResourceBuilder;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing::Level;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;

use crate::{CommonSettings, Error};

/// Builds the resource a service reports with its traces and metrics.
///
/// The instance ID is new each time the process starts. Without it, a counter that starts again
/// after a restart continues the old series, and an alert on its increase misses the first count.
fn build_service_resource(
    resource_builder: ResourceBuilder,
    service_name: &str,
    environment: &str,
) -> Resource {
    resource_builder
        .with_detector(Box::new(ServiceInstanceIdResourceDetector))
        .with_service_name(service_name.to_owned())
        .with_attribute(KeyValue::new(
            "deployment.environment.name",
            environment.to_owned(),
        ))
        .build()
}

/// Builds the attributes [`init_telemetry`] reports, for an exporter that is set up on its own.
///
/// Holds the service's name, its deployment environment, and an instance ID that every call in
/// one process shares and every start of the process changes.
///
/// # Examples
///
/// ```
/// use common::build_service_attributes;
///
/// let attributes = build_service_attributes("example-service", "production");
/// assert_eq!(attributes["service.name"], "example-service");
/// assert_eq!(attributes["deployment.environment.name"], "production");
/// assert!(attributes.contains_key("service.instance.id"));
/// ```
#[must_use]
pub fn build_service_attributes(service_name: &str, environment: &str) -> HashMap<String, String> {
    build_service_resource(Resource::builder_empty(), service_name, environment)
        .iter()
        .map(|(attribute_name, value)| (attribute_name.to_string(), value.to_string()))
        .collect()
}

/// Flushes pending OpenTelemetry spans and metrics when dropped.
#[derive(Debug)]
pub struct TelemetryGuard {
    tracer_provider: Option<SdkTracerProvider>,
    meter_provider: Option<SdkMeterProvider>,
}

impl Drop for TelemetryGuard {
    fn drop(&mut self) {
        if let Some(provider) = self.tracer_provider.take()
            && let Err(err) = provider.shutdown()
        {
            tracing::event!(
                name: "telemetry.shutdown.failed",
                Level::WARN,
                error.message = %err,
                "failed to shut down OpenTelemetry tracer provider: {{error.message}}",
            );
        }
        if let Some(provider) = self.meter_provider.take()
            && let Err(err) = provider.shutdown()
        {
            tracing::event!(
                name: "telemetry.metrics_shutdown.failed",
                Level::WARN,
                error.message = %err,
                "failed to shut down OpenTelemetry meter provider: {{error.message}}",
            );
        }
    }
}

/// Initializes structured `tracing` logs and optional OpenTelemetry OTLP export.
///
/// Reads log level, structured logging toggle, and OTLP collector settings from
/// `settings` and installs the global `tracing` subscriber. When traces are exported, it also
/// installs the W3C Trace Context propagator, which reads and writes `traceparent` headers.
///
/// # Errors
///
/// Returns an error when an OTLP exporter cannot be built or a global
/// subscriber is already installed.
///
/// # Examples
///
/// ```
/// use common::{CommonSettings, ObservabilitySettings, init_telemetry};
///
/// let settings = CommonSettings {
///     observability: ObservabilitySettings {
///         otel_enabled: false,
///         ..ObservabilitySettings::default()
///     },
///     ..CommonSettings::default()
/// };
/// let _telemetry_guard = init_telemetry("example-service", &settings)?;
///
/// // A process has one global subscriber, so a second install is refused.
/// let second_install = init_telemetry("example-service", &settings);
/// assert!(second_install.is_err_and(|error| error.is_telemetry_init()));
/// # Ok::<(), common::Error>(())
/// ```
pub fn init_telemetry(
    service_name: &str,
    settings: &CommonSettings,
) -> Result<TelemetryGuard, Error> {
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| build_env_filter(map_log_level(&settings.log_level)));

    let resource = build_service_resource(Resource::builder(), service_name, &settings.environment);

    let (tracer_provider, otel_layer) =
        if settings.observability.otel_enabled && settings.observability.otel_enable_tracing {
            let exporter = opentelemetry_otlp::SpanExporter::builder()
                .with_tonic()
                .with_endpoint(settings.observability.otel_exporter_otlp_endpoint.clone())
                .build()
                .map_err(|err| Error::telemetry_init(err.to_string()))?;

            let provider = SdkTracerProvider::builder()
                .with_batch_exporter(exporter)
                .with_resource(resource.clone())
                .build();

            global::set_text_map_propagator(TraceContextPropagator::new());

            let tracer = provider.tracer(service_name.to_owned());
            let layer = tracing_opentelemetry::layer().with_tracer(tracer);
            (Some(provider), Some(layer))
        } else {
            (None, None)
        };

    let meter_provider =
        if settings.observability.otel_enabled && settings.observability.otel_enable_metrics {
            let exporter = opentelemetry_otlp::MetricExporter::builder()
                .with_tonic()
                .with_endpoint(settings.observability.otel_exporter_otlp_endpoint.clone())
                .build()
                .map_err(|err| Error::telemetry_init(err.to_string()))?;

            let provider = SdkMeterProvider::builder()
                .with_periodic_exporter(exporter)
                .with_resource(resource)
                .build();
            global::set_meter_provider(provider.clone());
            Some(provider)
        } else {
            None
        };

    let fmt_layer = settings
        .observability
        .otel_enable_logging
        .then(|| tracing_subscriber::fmt::layer().json());

    tracing_subscriber::registry()
        .with(env_filter)
        .with(fmt_layer)
        .with(otel_layer)
        .try_init()
        .map_err(|err| Error::telemetry_init(err.to_string()))?;

    tracing::event!(
        name: "telemetry.initialized",
        Level::INFO,
        service.name = service_name,
        deployment.environment = %settings.environment,
        otel.enabled = settings.observability.otel_enabled,
        "telemetry initialized for {{service.name}}",
    );

    Ok(TelemetryGuard {
        tracer_provider,
        meter_provider,
    })
}

/// Target of the `async-nats` client's own log lines.
///
/// The client writes every connection change as a plain `INFO` line, whatever else is set up.
/// `event_bus` logs the same changes as named, structured events at their real level, so the
/// client's own lines are kept only from `WARN` up. The client's `ERROR` lines stay, because
/// they hold the detail of a failed connect attempt, such as an authorization violation, while
/// the event `event_bus` receives names only the kind of failure.
const ASYNC_NATS_TARGET: &str = "async_nats";

/// Builds the log filter for `level`, keeping the `async-nats` client at `WARN` or quieter.
fn build_env_filter(level: &str) -> EnvFilter {
    let async_nats_level = if level == "error" { "error" } else { "warn" };
    EnvFilter::new(format!("{level},{ASYNC_NATS_TARGET}={async_nats_level}"))
}

fn map_log_level(python_level: &str) -> &'static str {
    match python_level {
        "DEBUG" => "debug",
        "WARNING" => "warn",
        "ERROR" | "CRITICAL" => "error",
        _ => "info",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_env_filter_keeps_async_nats_at_warn_or_quieter() {
        assert_eq!(build_env_filter("info").to_string(), "async_nats=warn,info");
        assert_eq!(
            build_env_filter("debug").to_string(),
            "async_nats=warn,debug"
        );
        assert_eq!(
            build_env_filter("error").to_string(),
            "async_nats=error,error"
        );
    }

    #[test]
    fn build_service_attributes_calls_in_one_process_share_instance_id() {
        let first_attributes = build_service_attributes("first", "development");
        let second_attributes = build_service_attributes("second", "production");

        assert_eq!(
            first_attributes["service.instance.id"],
            second_attributes["service.instance.id"]
        );
        assert_eq!(second_attributes["service.name"], "second");
        assert_eq!(second_attributes.len(), 3);
    }

    #[test]
    fn map_log_level_translates_python_names() {
        assert_eq!(map_log_level("DEBUG"), "debug");
        assert_eq!(map_log_level("INFO"), "info");
        assert_eq!(map_log_level("WARNING"), "warn");
        assert_eq!(map_log_level("ERROR"), "error");
        assert_eq!(map_log_level("CRITICAL"), "error");
    }
}
