//! The JetStream streams that hold catalogue events, their dead letters and notifications.
//!
//! The PostgreSQL Service creates them at startup and updates them when their stored
//! settings differ, through JetStream's own create-or-update request.

use std::fmt;
use std::time::Duration;

use async_nats::jetstream::{self, stream};
use echora_domain::EntityType;
use tracing::Level;

use crate::Error;
use crate::subjects::NOTIFICATION_SUBJECT_ROOT;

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

    /// Builds the full JetStream configuration of the stream.
    ///
    /// Every stream is stored on file. Settings not named here keep JetStream's defaults,
    /// such as one replica, which production raises.
    pub(crate) fn config(self) -> stream::Config {
        let base_config = stream::Config {
            name: self.name().to_owned(),
            subjects: self.subjects(),
            storage: stream::StorageType::File,
            ..stream::Config::default()
        };
        match self {
            Self::AnimeEvents => stream::Config {
                max_age: ANIME_EVENTS_MAX_AGE,
                duplicate_window: ANIME_EVENTS_DUPLICATE_WINDOW,
                ..base_config
            },
            Self::AnimeDeadLetters => stream::Config {
                max_age: ANIME_DLQ_MAX_AGE,
                ..base_config
            },
            Self::NotificationEvents => stream::Config {
                max_age: NOTIFICATION_EVENTS_MAX_AGE,
                duplicate_window: NOTIFICATION_EVENTS_DUPLICATE_WINDOW,
                allow_message_ttl: true,
                ..base_config
            },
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
/// Running it again changes nothing, since JetStream accepts an update that matches the
/// stored settings.
///
/// # Errors
///
/// Returns a stream setup error naming the first stream JetStream refused. That happens
/// while NATS is unreachable, and when a stored stream differs in a setting JetStream cannot
/// change, such as its storage type.
///
/// # Examples
///
/// ```no_run
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), event_bus::Error> {
/// let jetstream = event_bus::connect_jetstream("nats://localhost:4222", "docs").await?;
/// event_bus::ensure_streams(&jetstream).await?;
/// # Ok(())
/// # }
/// ```
pub async fn ensure_streams(jetstream: &jetstream::Context) -> Result<(), Error> {
    for event_stream in EventStream::ALL {
        jetstream
            .create_or_update_stream(event_stream.config())
            .await
            .map_err(|source| Error::stream_setup(event_stream.name(), source))?;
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
/// still unreachable. Each failure is logged as `event_bus.stream_setup.failed`.
///
/// # Examples
///
/// ```no_run
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), event_bus::Error> {
/// use std::time::Duration;
///
/// let jetstream = event_bus::connect_jetstream("nats://localhost:4222", "docs").await?;
/// tokio::spawn(async move {
///     event_bus::ensure_streams_until_ready(&jetstream, Duration::from_secs(5)).await;
/// });
/// # Ok(())
/// # }
/// ```
pub async fn ensure_streams_until_ready(jetstream: &jetstream::Context, retry_wait: Duration) {
    while let Err(setup_error) = ensure_streams(jetstream).await {
        tracing::event!(
            name: "event_bus.stream_setup.failed",
            Level::WARN,
            error.message = %setup_error,
            retry.wait_seconds = retry_wait.as_secs_f64(),
            "JetStream stream setup failed, retrying in {{retry.wait_seconds}} s: {{error.message}}",
        );
        tokio::time::sleep(retry_wait).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NOTIFICATION_SUBJECTS, catalogue_subjects};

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
        let anime_events = EventStream::AnimeEvents.config();
        let dead_letters = EventStream::AnimeDeadLetters.config();
        let notifications = EventStream::NotificationEvents.config();

        assert!(dead_letters.max_age > anime_events.max_age);
        assert!(dead_letters.subjects.iter().all(|subject| {
            subject.ends_with(&format!(".{}.*", EventStream::AnimeEvents.name()))
        }));
        assert!(notifications.allow_message_ttl);
        assert!(!anime_events.allow_message_ttl);
        assert!(!dead_letters.allow_message_ttl);
    }

    #[test]
    fn config_duplicate_window_outlasts_relay_claim_and_fits_retention() {
        let relay_claim = Duration::from_secs(30);
        for event_stream in [EventStream::AnimeEvents, EventStream::NotificationEvents] {
            let stream_config = event_stream.config();
            assert!(
                stream_config.duplicate_window > relay_claim,
                "{event_stream:?}"
            );
            assert!(
                stream_config.duplicate_window < stream_config.max_age,
                "{event_stream:?}"
            );
        }
    }
}
