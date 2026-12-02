//! The JetStream streams that hold catalogue events, their dead letters and notifications.
//!
//! The PostgreSQL Service creates them at startup and updates them when their stored
//! settings differ, through JetStream's own create-or-update request. The definitions here
//! are the only source of the streams' settings: a setting changed by hand on the server is
//! put back at the next setup, so the replica count is passed in from the service's settings.

use std::fmt;
use std::time::Duration;

use async_nats::jetstream::{self, stream};
use echora_domain::EntityType;
use tracing::Level;

use crate::subjects::NOTIFICATION_SUBJECT_ROOT;
use crate::{NOTIFICATION_SUBJECTS, StreamReplicas, StreamSetupError, catalogue_subjects};

/// Hours in one day, for retention periods written in days.
const HOURS_PER_DAY: u64 = 24;

/// How long `ANIME_EVENTS` keeps a notice.
///
/// Long enough to ride out a consumer outage of several days. A missed notice is never lost
/// data, since the vector service's comparison job repairs Qdrant from PostgreSQL, and its
/// tombstones are purged only after this period has passed.
const ANIME_EVENTS_MAX_AGE: Duration = Duration::from_hours(7 * HOURS_PER_DAY);

/// How long `ANIME_EVENTS` remembers a `Nats-Msg-Id` to drop a repeated publish.
///
/// The outbox relay publishes a row again only after its 30-second claim runs out, so ten
/// minutes covers a relay restart with room to spare. JetStream keeps every ID of the window
/// in memory, about 140 bytes each, so a window of a day would hold over 100 MB during a
/// seed load. A copy that arrives later is harmless, because consumers skip a version they
/// already indexed.
const ANIME_EVENTS_DUPLICATE_WINDOW: Duration = Duration::from_mins(10);

/// How long `ANIME_DLQ` keeps a dead-letter advisory.
///
/// Longer than `ANIME_EVENTS` keeps the failed notice, so the advisory that names the
/// notice's sequence outlives the notice itself.
const ANIME_DLQ_MAX_AGE: Duration = Duration::from_hours(30 * HOURS_PER_DAY);

/// How long `NOTIFICATION_EVENTS` keeps a notification.
///
/// A notification is only worth sending soon after its event, and the publisher also sets a
/// shorter `Nats-TTL` on each message, which this stream allows.
const NOTIFICATION_EVENTS_MAX_AGE: Duration = Duration::from_hours(3 * HOURS_PER_DAY);

/// How long `NOTIFICATION_EVENTS` remembers a `Nats-Msg-Id` to drop a repeated publish.
///
/// Notifications are far fewer than catalogue events, so a longer window costs little memory
/// and keeps a user from getting the same notification twice after a long relay outage.
const NOTIFICATION_EVENTS_DUPLICATE_WINDOW: Duration = Duration::from_hours(1);

/// How long a notification stays deliverable, sent as each notification's `Nats-TTL`.
///
/// A notification such as an aired episode is only worth sending within a day of its event,
/// so one the notification service could not deliver by then expires rather than arriving
/// late. It is shorter than `NOTIFICATION_EVENTS` keeps messages, so the TTL decides when a
/// notification goes, not the stream's retention.
const NOTIFICATION_MESSAGE_TTL: Duration = Duration::from_hours(HOURS_PER_DAY);

/// Advisory JetStream sends when a consumer gives up on a message after `max_deliver` tries.
const MAX_DELIVERIES_ADVISORY_PREFIX: &str = "$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES";

/// Advisory JetStream sends when a consumer terminates a message it can never handle.
const MSG_TERMINATED_ADVISORY_PREFIX: &str = "$JS.EVENT.ADVISORY.CONSUMER.MSG_TERMINATED";

/// One of the JetStream streams the services exchange events through.
///
/// It displays as its JetStream name.
///
/// # Examples
///
/// ```
/// use event_bus::EventStream;
///
/// assert_eq!(EventStream::AnimeEvents.to_string(), "ANIME_EVENTS");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventStream {
    /// Catalogue events for works, episodes and characters, read by the vector service.
    AnimeEvents,
    /// Advisories for the catalogue events a consumer gave up on or terminated.
    AnimeDeadLetters,
    /// Notifications, such as an aired episode, read by the notification service.
    NotificationEvents,
}

impl EventStream {
    /// Every stream, in the order they are set up.
    pub const ALL: [Self; 3] = [
        Self::AnimeEvents,
        Self::AnimeDeadLetters,
        Self::NotificationEvents,
    ];

    /// Returns the stream's name in JetStream.
    ///
    /// # Examples
    ///
    /// ```
    /// use event_bus::EventStream;
    ///
    /// assert_eq!(EventStream::AnimeDeadLetters.name(), "ANIME_DLQ");
    /// ```
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AnimeEvents => "ANIME_EVENTS",
            Self::AnimeDeadLetters => "ANIME_DLQ",
            Self::NotificationEvents => "NOTIFICATION_EVENTS",
        }
    }

    /// Returns the subjects the stream captures, wildcards included.
    ///
    /// # Examples
    ///
    /// ```
    /// use event_bus::EventStream;
    ///
    /// assert_eq!(EventStream::NotificationEvents.subjects(), ["notification.>"]);
    /// ```
    #[must_use]
    pub fn subjects(self) -> Vec<String> {
        match self {
            Self::AnimeEvents => EntityType::ALL
                .iter()
                .map(|entity_type| format!("{entity_type}.>"))
                .collect(),
            Self::AnimeDeadLetters => {
                let anime_events = Self::AnimeEvents.name();
                vec![
                    format!("{MAX_DELIVERIES_ADVISORY_PREFIX}.{anime_events}.*"),
                    format!("{MSG_TERMINATED_ADVISORY_PREFIX}.{anime_events}.*"),
                ]
            }
            Self::NotificationEvents => vec![format!("{NOTIFICATION_SUBJECT_ROOT}.>")],
        }
    }

    /// Returns the stream that holds `subject`, or `None` when no stream holds it.
    ///
    /// Only the subjects this crate defines are placed, so a misspelled subject is found
    /// before it is published. Dead-letter advisories are published by JetStream itself and
    /// never by a service, so no subject places a message in `ANIME_DLQ`.
    ///
    /// # Examples
    ///
    /// ```
    /// use event_bus::EventStream;
    ///
    /// assert_eq!(EventStream::for_subject("anime.updated"), Some(EventStream::AnimeEvents));
    /// assert_eq!(
    ///     EventStream::for_subject(event_bus::EPISODE_AIRED_SUBJECT),
    ///     Some(EventStream::NotificationEvents)
    /// );
    /// assert_eq!(EventStream::for_subject("anime.renamed"), None);
    /// ```
    #[must_use]
    pub fn for_subject(subject: impl AsRef<str>) -> Option<Self> {
        let subject = subject.as_ref();
        if catalogue_subjects().any(|catalogue| catalogue == subject) {
            Some(Self::AnimeEvents)
        } else if NOTIFICATION_SUBJECTS.contains(&subject) {
            Some(Self::NotificationEvents)
        } else {
            None
        }
    }

    /// Returns how long the stream remembers a `Nats-Msg-Id` to drop a repeated publish.
    ///
    /// `ANIME_DLQ` has no window of its own, since only JetStream writes to it.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use event_bus::EventStream;
    ///
    /// assert_eq!(EventStream::AnimeEvents.duplicate_window(), Some(Duration::from_mins(10)));
    /// assert_eq!(EventStream::AnimeDeadLetters.duplicate_window(), None);
    /// ```
    #[must_use]
    pub const fn duplicate_window(self) -> Option<Duration> {
        match self {
            Self::AnimeEvents => Some(ANIME_EVENTS_DUPLICATE_WINDOW),
            Self::AnimeDeadLetters => None,
            Self::NotificationEvents => Some(NOTIFICATION_EVENTS_DUPLICATE_WINDOW),
        }
    }

    /// Returns the `Nats-TTL` a publisher sets on each message, for a stream that allows one.
    ///
    /// Only `NOTIFICATION_EVENTS` allows a per-message TTL, and JetStream refuses a message
    /// carrying one on any other stream.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::Duration;
    ///
    /// use event_bus::EventStream;
    ///
    /// assert_eq!(EventStream::NotificationEvents.message_ttl(), Some(Duration::from_hours(24)));
    /// assert_eq!(EventStream::AnimeEvents.message_ttl(), None);
    /// ```
    #[must_use]
    pub const fn message_ttl(self) -> Option<Duration> {
        match self {
            Self::AnimeEvents | Self::AnimeDeadLetters => None,
            Self::NotificationEvents => Some(NOTIFICATION_MESSAGE_TTL),
        }
    }

    /// Returns how long the stream keeps a message.
    const fn max_age(self) -> Duration {
        match self {
            Self::AnimeEvents => ANIME_EVENTS_MAX_AGE,
            Self::AnimeDeadLetters => ANIME_DLQ_MAX_AGE,
            Self::NotificationEvents => NOTIFICATION_EVENTS_MAX_AGE,
        }
    }

    /// Builds the full JetStream configuration of the stream with `replicas` copies.
    ///
    /// Every stream is stored on file. Settings not named here keep JetStream's defaults, and
    /// a stream without a duplicate window of its own keeps JetStream's.
    pub(crate) fn config(self, replicas: StreamReplicas) -> stream::Config {
        stream::Config {
            name: self.name().to_owned(),
            subjects: self.subjects(),
            storage: stream::StorageType::File,
            num_replicas: replicas.get(),
            max_age: self.max_age(),
            duplicate_window: self.duplicate_window().unwrap_or_default(),
            allow_message_ttl: self.message_ttl().is_some(),
            ..stream::Config::default()
        }
    }
}

impl fmt::Display for EventStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Creates every stream that is missing and updates every stream whose settings differ.
///
/// Each stream keeps `replicas` copies, and a single server accepts only one. Running it
/// again changes nothing, since JetStream accepts an update that matches the stored settings.
///
/// # Errors
///
/// Returns a stream setup error naming the first stream JetStream did not set up. That
/// happens while NATS is unreachable, and when JetStream refuses the settings, such as a
/// stored stream with another storage type.
///
/// # Examples
///
/// ```no_run
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let event_bus = event_bus::EventBus::connect("nats://localhost:4222", "docs").await?;
/// let replicas = event_bus::StreamReplicas::SINGLE_SERVER;
/// event_bus::ensure_streams(event_bus.jetstream(), replicas).await?;
/// # Ok(())
/// # }
/// ```
pub async fn ensure_streams(
    jetstream: &jetstream::Context,
    replicas: StreamReplicas,
) -> Result<(), StreamSetupError> {
    for event_stream in EventStream::ALL {
        jetstream
            .create_or_update_stream(event_stream.config(replicas))
            .await
            .map_err(|source| StreamSetupError::new(event_stream, source))?;
        tracing::event!(
            name: "event_bus.stream_setup.succeeded",
            Level::INFO,
            stream.name = %event_stream,
            "JetStream stream {{stream.name}} matches its definition",
        );
    }
    Ok(())
}

/// Calls [`ensure_streams`] until it succeeds, waiting `retry_wait` after each failure.
///
/// A service runs it in the background, so it starts and serves requests while NATS is
/// still unreachable. A failure that can pass on its own, such as a timeout, is logged as a
/// warning. A refusal by JetStream is logged as an error, since it lasts until someone
/// changes the stream on the server.
///
/// # Examples
///
/// ```no_run
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), event_bus::ConnectError> {
/// use std::time::Duration;
///
/// let event_bus = event_bus::EventBus::connect("nats://localhost:4222", "docs").await?;
/// let replicas = event_bus::StreamReplicas::SINGLE_SERVER;
/// let retry_wait = Duration::from_secs(5);
/// event_bus::ensure_streams_until_ready(event_bus.jetstream(), replicas, retry_wait).await;
/// # Ok(())
/// # }
/// ```
pub async fn ensure_streams_until_ready(
    jetstream: &jetstream::Context,
    replicas: StreamReplicas,
    retry_wait: Duration,
) {
    while let Err(setup_error) = ensure_streams(jetstream, replicas).await {
        log_stream_setup_failure(&setup_error, retry_wait);
        tokio::time::sleep(retry_wait).await;
    }
}

/// Logs a failed stream setup, as an error when JetStream refused it and a warning otherwise.
fn log_stream_setup_failure(setup_error: &StreamSetupError, retry_wait: Duration) {
    if setup_error.is_refused() {
        tracing::event!(
            name: "event_bus.stream_setup.refused",
            Level::ERROR,
            stream.name = %setup_error.stream(),
            error.message = %setup_error,
            retry.wait_seconds = retry_wait.as_secs_f64(),
            "JetStream refused stream {{stream.name}}, retrying in {{retry.wait_seconds}} s: {{error.message}}",
        );
    } else {
        tracing::event!(
            name: "event_bus.stream_setup.failed",
            Level::WARN,
            stream.name = %setup_error.stream(),
            error.message = %setup_error,
            retry.wait_seconds = retry_wait.as_secs_f64(),
            "JetStream stream setup failed, retrying in {{retry.wait_seconds}} s: {{error.message}}",
        );
    }
}

/// Returns the address of the NATS server the tests use, from `NATS_TEST_URL`.
///
/// The tests delete and create the streams, so this server must not be the dev NATS.
///
/// # Panics
///
/// Panics when `NATS_TEST_URL` is not set, since a test that needs NATS cannot run without it.
///
/// # Examples
///
/// ```no_run
/// let nats_test_url = event_bus::read_nats_test_url();
/// assert!(nats_test_url.starts_with("nats://"));
/// ```
#[cfg(feature = "test-util")]
#[must_use]
#[expect(
    clippy::expect_used,
    reason = "a test without its NATS server cannot run, so the setting is required"
)]
pub fn read_nats_test_url() -> String {
    std::env::var("NATS_TEST_URL")
        .expect("NATS_TEST_URL is set to a NATS server with JetStream for the tests, apart from the dev NATS")
}

/// Deletes every stream [`EventStream`] defines, skipping the ones that do not exist.
///
/// For tests that need a server without the streams.
///
/// # Errors
///
/// Returns the first failure other than a missing stream.
///
/// # Examples
///
/// ```no_run
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let event_bus = event_bus::EventBus::connect("nats://127.0.0.1:4223", "tests").await?;
/// event_bus::delete_streams(event_bus.jetstream()).await?;
/// # Ok(())
/// # }
/// ```
#[cfg(feature = "test-util")]
pub async fn delete_streams(
    jetstream: &jetstream::Context,
) -> Result<(), jetstream::context::DeleteStreamError> {
    use async_nats::jetstream::ErrorCode;
    use async_nats::jetstream::context::DeleteStreamErrorKind;

    for event_stream in EventStream::ALL {
        match jetstream.delete_stream(event_stream.name()).await {
            Ok(_) => {}
            Err(delete_error) => match delete_error.kind() {
                DeleteStreamErrorKind::JetStream(jetstream_error)
                    if jetstream_error.error_code() == ErrorCode::STREAM_NOT_FOUND => {}
                DeleteStreamErrorKind::JetStream(_)
                | DeleteStreamErrorKind::EmptyName
                | DeleteStreamErrorKind::Request
                | DeleteStreamErrorKind::InvalidStreamName => return Err(delete_error),
            },
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use async_nats::jetstream::context::{CreateStreamError, CreateStreamErrorKind};
    use tracing_test::traced_test;

    use super::*;

    #[test]
    #[traced_test]
    fn log_stream_setup_failure_timeout_logs_warning_naming_stream() {
        let setup_error = StreamSetupError::new(
            EventStream::AnimeEvents,
            CreateStreamError::new(CreateStreamErrorKind::TimedOut),
        );

        log_stream_setup_failure(&setup_error, Duration::from_secs(5));

        let has_warning = logs_contain("WARN")
            && logs_contain("JetStream stream setup failed")
            && logs_contain("stream.name=ANIME_EVENTS")
            && logs_contain("retry.wait_seconds=5");
        assert!(has_warning);
        assert!(!logs_contain("ERROR"));
    }

    fn is_captured_by_root(subject: &str, stream_subject: &str) -> bool {
        let root = stream_subject.strip_suffix(".>").expect("a root wildcard");
        subject
            .strip_prefix(root)
            .is_some_and(|rest| rest.starts_with('.'))
    }

    #[test]
    fn subjects_place_every_published_subject_in_one_stream() {
        let anime_events = EventStream::AnimeEvents.subjects();
        let notification_events = EventStream::NotificationEvents.subjects();
        for subject in catalogue_subjects() {
            let catalogue_matches = anime_events
                .iter()
                .filter(|stream_subject| is_captured_by_root(subject, stream_subject))
                .count();
            assert_eq!(catalogue_matches, 1, "{subject}");
            assert!(
                !notification_events
                    .iter()
                    .any(|stream_subject| is_captured_by_root(subject, stream_subject))
            );
        }
        for subject in NOTIFICATION_SUBJECTS {
            assert!(
                notification_events
                    .iter()
                    .any(|stream_subject| is_captured_by_root(subject, stream_subject))
            );
            assert!(
                !anime_events
                    .iter()
                    .any(|stream_subject| is_captured_by_root(subject, stream_subject))
            );
        }
    }

    #[test]
    fn config_dead_letters_outlive_anime_events_and_only_notifications_allow_ttl() {
        let anime_events = EventStream::AnimeEvents.config(StreamReplicas::SINGLE_SERVER);
        let dead_letters = EventStream::AnimeDeadLetters.config(StreamReplicas::SINGLE_SERVER);
        let notifications = EventStream::NotificationEvents.config(StreamReplicas::SINGLE_SERVER);

        assert!(dead_letters.max_age > anime_events.max_age);
        assert!(dead_letters.subjects.iter().all(|subject| {
            subject.ends_with(&format!(".{}.*", EventStream::AnimeEvents.name()))
        }));
        assert!(notifications.allow_message_ttl);
        assert!(!anime_events.allow_message_ttl);
        assert!(!dead_letters.allow_message_ttl);
    }

    #[test]
    fn config_every_stream_keeps_requested_replicas() {
        for event_stream in EventStream::ALL {
            let replicas = StreamReplicas::new(3).expect("three copies are allowed");
            assert_eq!(
                event_stream.config(replicas).num_replicas,
                3,
                "{event_stream}"
            );
        }
    }

    #[test]
    fn config_duplicate_window_and_message_ttl_fit_retention() {
        for event_stream in EventStream::ALL {
            let stream_config = event_stream.config(StreamReplicas::SINGLE_SERVER);
            assert!(
                stream_config.duplicate_window < stream_config.max_age,
                "{event_stream}"
            );
            if let Some(message_ttl) = event_stream.message_ttl() {
                assert!(message_ttl < stream_config.max_age, "{event_stream}");
            }
        }
    }

    #[test]
    fn for_subject_places_every_published_subject_in_stream_capturing_it() {
        let published_subjects = catalogue_subjects().chain(NOTIFICATION_SUBJECTS);
        for subject in published_subjects {
            let event_stream = EventStream::for_subject(subject).expect("a stream holds it");
            assert!(
                event_stream
                    .subjects()
                    .iter()
                    .any(|stream_subject| is_captured_by_root(subject, stream_subject)),
                "{subject} is not captured by {event_stream}"
            );
        }
        for unknown_subject in ["anime", "anime.renamed", "notification.unknown", ""] {
            assert_eq!(EventStream::for_subject(unknown_subject), None);
        }
    }
}
