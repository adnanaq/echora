//! Errors from connecting to NATS and setting up the JetStream streams.

use std::backtrace::{Backtrace, BacktraceStatus};
use std::fmt;

use async_nats::ConnectError;
use async_nats::jetstream::context::CreateStreamError;

/// Failure to reach NATS or to make a stream match its definition.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
    backtrace: Backtrace,
}

#[derive(Debug)]
enum ErrorKind {
    Connect {
        server_url: String,
        source: ConnectError,
    },
    StreamSetup {
        stream_name: &'static str,
        source: CreateStreamError,
    },
}

impl Error {
    /// Creates an error of `kind`, capturing a backtrace when `RUST_BACKTRACE` asks for one.
    fn from_kind(kind: ErrorKind) -> Self {
        Self {
            kind,
            backtrace: Backtrace::capture(),
        }
    }

    /// Creates an error for a NATS server URL the client refused.
    pub(crate) fn connect(server_url: &str, source: ConnectError) -> Self {
        Self::from_kind(ErrorKind::Connect {
            server_url: server_url.to_owned(),
            source,
        })
    }

    /// Creates an error for a stream JetStream would not create or update.
    pub(crate) fn stream_setup(stream_name: &'static str, source: CreateStreamError) -> Self {
        Self::from_kind(ErrorKind::StreamSetup {
            stream_name,
            source,
        })
    }

    /// Returns `true` when the NATS client refused the server URL.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() {
    /// let error = event_bus::connect_jetstream("nats://bad host:4222", "docs")
    ///     .await
    ///     .expect_err("a host with a space is not a URL");
    /// assert!(error.is_connect());
    /// assert!(!error.is_stream_setup());
    /// # }
    /// ```
    #[must_use]
    pub fn is_connect(&self) -> bool {
        matches!(self.kind, ErrorKind::Connect { .. })
    }

    /// Returns `true` when JetStream refused to create or update a stream.
    ///
    /// This happens while NATS is unreachable, and when a stored stream differs in a
    /// setting JetStream cannot change, such as its storage type.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), event_bus::Error> {
    /// let jetstream = event_bus::connect_jetstream("nats://localhost:4222", "docs").await?;
    /// if let Err(setup_error) = event_bus::ensure_streams(&jetstream).await {
    ///     assert!(setup_error.is_stream_setup());
    ///     assert!(setup_error.stream_name().is_some());
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn is_stream_setup(&self) -> bool {
        matches!(self.kind, ErrorKind::StreamSetup { .. })
    }

    /// Returns the stream JetStream refused to set up, for a stream setup error.
    ///
    /// A connect error names no stream, so it returns `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() {
    /// let connect_error = event_bus::connect_jetstream("nats://bad host:4222", "docs")
    ///     .await
    ///     .expect_err("a host with a space is not a URL");
    /// assert_eq!(connect_error.stream_name(), None);
    /// # }
    /// ```
    #[must_use]
    pub fn stream_name(&self) -> Option<&'static str> {
        match self.kind {
            ErrorKind::StreamSetup { stream_name, .. } => Some(stream_name),
            ErrorKind::Connect { .. } => None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ErrorKind::Connect { server_url, source } => write!(
                formatter,
                "cannot connect to NATS at {server_url:?}: {source}; check NATS_URL"
            ),
            ErrorKind::StreamSetup {
                stream_name,
                source,
            } => write!(
                formatter,
                "cannot create or update JetStream stream {stream_name}: {source}"
            ),
        }
        .and_then(|()| {
            if self.backtrace.status() == BacktraceStatus::Captured {
                write!(formatter, "\n\nbacktrace:\n{}", self.backtrace)
            } else {
                Ok(())
            }
        })
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            ErrorKind::Connect { source, .. } => Some(source),
            ErrorKind::StreamSetup { source, .. } => Some(source),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use async_nats::ConnectErrorKind;
    use async_nats::jetstream::context::CreateStreamErrorKind;

    use super::*;

    #[test]
    fn error_names_url_or_stream_and_keeps_source() {
        let connect_error = Error::connect(
            "nats://nowhere:4222",
            ConnectError::new(ConnectErrorKind::ServerParse),
        );
        assert!(connect_error.is_connect());
        assert!(!connect_error.is_stream_setup());
        assert_eq!(connect_error.stream_name(), None);
        assert!(connect_error.source().is_some());
        let connect_text = connect_error.to_string();
        assert!(connect_text.starts_with("cannot connect to NATS at \"nats://nowhere:4222\": "));
        assert!(connect_text.contains("check NATS_URL"));

        let setup_error = Error::stream_setup(
            "ANIME_EVENTS",
            CreateStreamError::new(CreateStreamErrorKind::TimedOut),
        );
        assert!(setup_error.is_stream_setup());
        assert!(!setup_error.is_connect());
        assert_eq!(setup_error.stream_name(), Some("ANIME_EVENTS"));
        assert!(setup_error.source().is_some());
        assert!(
            setup_error
                .to_string()
                .starts_with("cannot create or update JetStream stream ANIME_EVENTS: ")
        );
    }

    #[test]
    fn display_captured_backtrace_follows_summary() {
        let traced_error = Error {
            kind: ErrorKind::StreamSetup {
                stream_name: "ANIME_DLQ",
                source: CreateStreamError::new(CreateStreamErrorKind::TimedOut),
            },
            backtrace: Backtrace::force_capture(),
        };

        assert!(traced_error.to_string().contains("\n\nbacktrace:\n"));
    }
}
