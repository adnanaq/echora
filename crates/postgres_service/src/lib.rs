//! gRPC handlers and outbox relay of the Echora PostgreSQL Service.
//!
//! The `postgres_service` binary reads the settings, connects to PostgreSQL and NATS, and runs
//! what this crate exports:
//!
//! - [`PostgresGrpcService`] answers every method of the gRPC service over a database pool.
//! - [`OutboxRelay`], run under [`supervise_outbox_relay`], publishes saved events to NATS.
//! - [`build_request_span`] gives each call a span that joins its caller's trace.
//! - [`read_providers_without_review`] reads the dead-page review settings.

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
mod request_span;
mod service;
#[cfg(test)]
mod test_lookup;
#[cfg(test)]
mod test_nats;

#[doc(inline)]
pub use outbox_relay::{OutboxRelay, supervise_outbox_relay};
#[doc(inline)]
pub use request_span::build_request_span;
#[doc(inline)]
pub use service::{MAX_PAGE_MESSAGE_BYTES, PostgresGrpcService, read_providers_without_review};

/// Name the service reports in its telemetry and names its OpenTelemetry meter after.
pub const SERVICE_NAME: &str = "echora-postgres-service";

/// Header that carries a caller's W3C trace context, in gRPC metadata and in NATS messages alike.
pub(crate) const TRACEPARENT_HEADER: &str = "traceparent";
