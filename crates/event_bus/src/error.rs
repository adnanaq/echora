//! Errors from connecting to NATS and from setting up the JetStream streams.
//!
//! Connecting and stream setup never fail the same way, so each has its own error type.

use std::backtrace::{Backtrace, BacktraceStatus};
use std::fmt;

use async_nats::jetstream::context::{CreateStreamError, CreateStreamErrorKind};

use crate::EventStream;
use crate::replicas::ALLOWED_STREAM_REPLICAS;

/// Failure to accept a NATS server URL.
#[derive(Debug)]
pub struct ConnectError {
    server_url: String,
    source: async_nats::ConnectError,
    backtrace: Backtrace,
}

impl ConnectError {
    /// Creates an error for a NATS server URL the client refused.
    pub(crate) fn new(server_url: &str, source: async_nats::ConnectError) -> Self {
        Self {
            server_url: server_url.to_owned(),
            source,
            backtrace: Backtrace::capture(),
        }
    }

    /// Returns the server URL the client refused.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() {
    /// let connect_error = event_bus::EventBus::connect("nats://bad host:4222", "docs")
    ///     .await
    ///     .expect_err("a host with a space is not a URL");
    /// assert_eq!(connect_error.server_url(), "nats://bad host:4222");
    /// # }
    /// ```
    #[must_use]
    pub fn server_url(&self) -> &str {
        &self.server_url
    }
}

impl fmt::Display for ConnectError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "cannot connect to NATS at {:?}: {}; check NATS_URL",
            self.server_url, self.source
        )
        .and_then(|()| write_captured_backtrace(formatter, &self.backtrace))
    }
}

impl std::error::Error for ConnectError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Failure to create or update one JetStream stream.
#[derive(Debug)]
pub struct StreamSetupError {
    stream: EventStream,
    source: CreateStreamError,
    backtrace: Backtrace,
}

impl StreamSetupError {
    /// Creates an error for a stream JetStream would not create or update.
    pub(crate) fn new(stream: EventStream, source: CreateStreamError) -> Self {
        Self {
            stream,
            source,
            backtrace: Backtrace::capture(),
        }
    }

    /// Returns the stream that could not be set up.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), event_bus::ConnectError> {
    /// let event_bus = event_bus::EventBus::connect("nats://localhost:4222", "docs").await?;
    /// let replicas = event_bus::StreamReplicas::SINGLE_SERVER;
    /// if let Err(setup_error) = event_bus::ensure_streams(event_bus.jetstream(), replicas).await {
    ///     eprintln!("{} is not set up", setup_error.stream());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn stream(&self) -> EventStream {
        self.stream
    }

    /// Returns `true` when JetStream answered and refused the stream's settings.
    ///
    /// A refusal does not pass on its own, as when a stored stream has another storage type.
    /// Any other failure, such as a timeout while NATS is unreachable, can pass once NATS
    /// answers.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let event_bus = event_bus::EventBus::connect("nats://localhost:4222", "docs").await?;
    /// let replicas = event_bus::StreamReplicas::new(3)?;
    /// if let Err(setup_error) = event_bus::ensure_streams(event_bus.jetstream(), replicas).await {
    ///     // A single server refuses three copies, so this does not pass on its own.
    ///     assert!(setup_error.is_refused());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn is_refused(&self) -> bool {
        matches!(self.source.kind(), CreateStreamErrorKind::JetStream(_))
    }
}

impl fmt::Display for StreamSetupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "cannot create or update JetStream stream {}: {}",
            self.stream, self.source
        )
        .and_then(|()| write_captured_backtrace(formatter, &self.backtrace))
    }
}

impl std::error::Error for StreamSetupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Replica count JetStream does not accept for a stream.
#[derive(Debug)]
pub struct InvalidStreamReplicasError {
    count: usize,
    backtrace: Backtrace,
}

impl InvalidStreamReplicasError {
    /// Creates an error for a replica count outside the range JetStream accepts.
    pub(crate) fn new(count: usize) -> Self {
        Self {
            count,
            backtrace: Backtrace::capture(),
        }
    }

    /// Returns the replica count that was refused.
    ///
    /// # Examples
    ///
    /// ```
    /// let invalid_replicas = event_bus::StreamReplicas::new(0).expect_err("zero is below one");
    /// assert_eq!(invalid_replicas.count(), 0);
    /// ```
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }
}

impl fmt::Display for InvalidStreamReplicasError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a JetStream stream keeps {} to {} copies, got {}",
            ALLOWED_STREAM_REPLICAS.start(),
            ALLOWED_STREAM_REPLICAS.end(),
            self.count
        )
        .and_then(|()| write_captured_backtrace(formatter, &self.backtrace))
    }
}

impl std::error::Error for InvalidStreamReplicasError {}

/// Writes `backtrace` after an error's summary when `RUST_BACKTRACE` asked for one.
fn write_captured_backtrace(
    formatter: &mut fmt::Formatter<'_>,
    backtrace: &Backtrace,
) -> fmt::Result {
    if backtrace.status() == BacktraceStatus::Captured {
        write!(formatter, "\n\nbacktrace:\n{backtrace}")
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use async_nats::ConnectErrorKind;

    use super::*;

    #[test]
    fn connect_error_names_url_and_keeps_source() {
        let connect_error = ConnectError::new(
            "nats://nowhere:4222",
            async_nats::ConnectError::new(ConnectErrorKind::ServerParse),
        );

        assert_eq!(connect_error.server_url(), "nats://nowhere:4222");
        assert!(connect_error.source().is_some());
        let connect_text = connect_error.to_string();
        assert!(connect_text.starts_with("cannot connect to NATS at \"nats://nowhere:4222\": "));
        assert!(connect_text.contains("check NATS_URL"));
    }

    #[test]
    fn stream_setup_error_timeout_is_not_refused() {
        let setup_error = StreamSetupError::new(
            EventStream::AnimeEvents,
            CreateStreamError::new(CreateStreamErrorKind::TimedOut),
        );

        assert_eq!(setup_error.stream(), EventStream::AnimeEvents);
        assert!(!setup_error.is_refused());
        assert!(setup_error.source().is_some());
        assert!(
            setup_error
                .to_string()
                .starts_with("cannot create or update JetStream stream ANIME_EVENTS: ")
        );
    }

    #[test]
    fn display_captured_backtrace_follows_summary() {
        let traced_error = StreamSetupError {
            stream: EventStream::AnimeDeadLetters,
            source: CreateStreamError::new(CreateStreamErrorKind::TimedOut),
            backtrace: Backtrace::force_capture(),
        };

        assert!(traced_error.to_string().contains("\n\nbacktrace:\n"));
    }
}
