//! NATS JetStream access shared by the Echora services.
//!
//! The PostgreSQL Service's outbox publishes catalogue and notification events, and other
//! services consume them. This crate holds what they share:
//!
//! - the subject of every event, built by [`catalogue_subject`] or named by a constant;
//! - the streams that hold the events, [`EventStream`], with their retention and settings, and
//!   the number of copies JetStream keeps of each, [`StreamReplicas`];
//! - [`EventBus`], the connection a service keeps open, which sets the streams up again after
//!   every reconnect, and [`ensure_streams`], which makes the streams match their definitions.
//!
//! The event messages themselves are generated from `protos/events/v1/events.proto` in
//! `echora_protos::events_proto`.
//!
//! The API hands out and takes `async_nats::jetstream::Context` rather than wrapping it,
//! because the services publish and consume through that context directly. Wrapping it
//! would only repeat the `async-nats` API.

mod connection;
mod error;
mod replicas;
mod streams;
mod subjects;

#[doc(inline)]
pub use connection::EventBus;
#[doc(inline)]
pub use error::{ConnectError, InvalidStreamReplicasError, StreamSetupError};
#[doc(inline)]
pub use replicas::StreamReplicas;
#[doc(inline)]
pub use streams::{EventStream, ensure_streams, ensure_streams_until_ready};
#[cfg(feature = "test-util")]
#[doc(inline)]
pub use streams::{delete_streams, read_nats_test_url};
#[doc(inline)]
pub use subjects::{
    ANIME_STATUS_CHANGED_SUBJECT, CatalogueChange, EPISODE_AIRED_SUBJECT, NOTIFICATION_SUBJECTS,
    catalogue_subject, catalogue_subjects,
};
