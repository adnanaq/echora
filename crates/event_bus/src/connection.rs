//! The NATS connection a service keeps open for JetStream.

use std::sync::Arc;
use std::time::Duration;

use async_nats::Event;
use async_nats::connection::State;
use async_nats::jetstream;
use tokio::sync::Notify;
use tracing::Level;

use crate::streams::ensure_streams_until_ready;
use crate::{ConnectError, StreamReplicas};

/// A service's NATS connection and its JetStream context.
///
/// The connection is made in the background and kept up by reconnecting for as long as any
/// clone of this value lives. Each change of the connection is logged as a structured event,
/// and each successful connect, the first one included, is reported to
/// [`EventBus::keep_streams_ready`], so streams lost with a NATS restart come back.
///
/// # Examples
///
/// ```no_run
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use std::time::Duration;
///
/// let event_bus = event_bus::EventBus::connect("nats://localhost:4222", "docs").await?;
/// let replicas = event_bus::StreamReplicas::SINGLE_SERVER;
/// tokio::spawn(event_bus.clone().keep_streams_ready(replicas, Duration::from_secs(5)));
/// event_bus.jetstream().publish("anime.updated", "notice".into()).await?.await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct EventBus {
    jetstream: jetstream::Context,
    connect_signal: Arc<Notify>,
}

impl EventBus {
    /// Connects to the NATS server at `server_url` in the background.
    ///
    /// This returns at once even while NATS is down, and JetStream requests fail until the
    /// server answers. The client reports `client_name` to the server, which shows it in
    /// `nats server report connections`.
    ///
    /// # Errors
    ///
    /// Returns a connect error when `server_url` is not a NATS server address.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), event_bus::ConnectError> {
    /// let event_bus =
    ///     event_bus::EventBus::connect("nats://localhost:4222", "postgres-service").await?;
    /// let stream_names = event_bus.jetstream().stream_names();
    /// # Ok(())
    /// # }
    /// ```
    pub async fn connect(server_url: &str, client_name: &str) -> Result<Self, ConnectError> {
        let connect_signal = Arc::new(Notify::new());
        let callback_signal = Arc::clone(&connect_signal);
        let client = async_nats::ConnectOptions::new()
            .name(client_name)
            .retry_on_initial_connect()
            .event_callback(move |event| {
                let connect_signal = Arc::clone(&callback_signal);
                async move {
                    log_connection_event(&event);
                    if event == Event::Connected {
                        connect_signal.notify_one();
                    }
                }
            })
            .connect(server_url)
            .await
            .map_err(|source| ConnectError::new(server_url, source))?;
        Ok(Self {
            jetstream: jetstream::new(client),
            connect_signal,
        })
    }

    /// Returns the JetStream context services publish and consume through.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let event_bus = event_bus::EventBus::connect("nats://localhost:4222", "docs").await?;
    /// let anime_events = event_bus.jetstream().get_stream("ANIME_EVENTS").await?;
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn jetstream(&self) -> &jetstream::Context {
        &self.jetstream
    }

    /// Returns whether the underlying NATS connection is currently connected.
    ///
    /// Publishers can check this before claiming work so an outage does not queue stale
    /// requests inside the client's bounded send channel.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # #[tokio::main(flavor = "current_thread")]
    /// # async fn main() -> Result<(), event_bus::ConnectError> {
    /// let event_bus = event_bus::EventBus::connect("nats://localhost:4222", "docs").await?;
    /// let _connected = event_bus.is_connected();
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn is_connected(&self) -> bool {
        self.jetstream.client().connection_state() == State::Connected
    }

    /// Sets up the streams after every successful connect, for the service's lifetime.
    ///
    /// Each setup retries every `retry_wait` until JetStream accepts every stream with
    /// `replicas` copies, as [`ensure_streams_until_ready`] does. A NATS restart that lost
    /// the streams, such as one with a wiped volume, therefore gets them back. This never
    /// returns, so a service spawns it on a clone of its `EventBus`.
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
    /// tokio::spawn(event_bus.clone().keep_streams_ready(replicas, Duration::from_secs(5)));
    /// # Ok(())
    /// # }
    /// ```
    pub async fn keep_streams_ready(self, replicas: StreamReplicas, retry_wait: Duration) {
        loop {
            self.connect_signal.notified().await;
            ensure_streams_until_ready(&self.jetstream, replicas, retry_wait).await;
        }
    }
}

/// Logs one change of the NATS connection as a named, structured event.
///
/// Losing or refusing the connection is a warning, a server's error report is an error, and
/// the rest is information.
fn log_connection_event(event: &Event) {
    match event {
        Event::Connected => tracing::event!(
            name: "event_bus.connection.connected",
            Level::INFO,
            "connected to NATS"
        ),
        Event::Disconnected => tracing::event!(
            name: "event_bus.connection.disconnected",
            Level::WARN,
            "lost the NATS connection, reconnecting"
        ),
        Event::LameDuckMode => tracing::event!(
            name: "event_bus.connection.lame_duck",
            Level::WARN,
            "the NATS server is shutting down, the client will reconnect elsewhere"
        ),
        Event::Draining => tracing::event!(
            name: "event_bus.connection.draining",
            Level::INFO,
            "draining the NATS connection"
        ),
        Event::Closed => tracing::event!(
            name: "event_bus.connection.closed",
            Level::INFO,
            "closed the NATS connection"
        ),
        Event::SlowConsumer(subscription_id) => tracing::event!(
            name: "event_bus.connection.slow_consumer",
            Level::WARN,
            subscription.id = subscription_id,
            "NATS subscription {{subscription.id}} is not keeping up and drops messages"
        ),
        Event::ServerError(server_error) => tracing::event!(
            name: "event_bus.connection.server_error",
            Level::ERROR,
            error.message = %server_error,
            "the NATS server reported an error: {{error.message}}"
        ),
        Event::ClientError(client_error) => tracing::event!(
            name: "event_bus.connection.client_error",
            Level::WARN,
            error.message = %client_error,
            "the NATS client failed: {{error.message}}"
        ),
    }
}

#[cfg(test)]
mod tests {
    use async_nats::{ClientError, ServerError};
    use tracing_test::traced_test;

    use super::*;

    #[test]
    #[traced_test]
    fn log_connection_event_logs_every_event_at_its_level() {
        let cases = [
            (Event::Connected, "INFO", "connected to NATS"),
            (Event::Disconnected, "WARN", "lost the NATS connection"),
            (Event::LameDuckMode, "WARN", "is shutting down"),
            (Event::Draining, "INFO", "draining the NATS connection"),
            (Event::Closed, "INFO", "closed the NATS connection"),
            (Event::SlowConsumer(7), "WARN", "subscription.id=7"),
            (
                Event::ServerError(ServerError::AuthorizationViolation),
                "ERROR",
                "the NATS server reported an error",
            ),
            (
                Event::ClientError(ClientError::MaxReconnects),
                "WARN",
                "the NATS client failed",
            ),
        ];

        for (event, level, text) in &cases {
            log_connection_event(event);
            logs_assert(|log_lines: &[&str]| {
                let has_line = log_lines
                    .iter()
                    .any(|log_line| log_line.contains(level) && log_line.contains(text));
                has_line
                    .then_some(())
                    .ok_or(format!("no {level} line containing {text:?}"))
            });
        }
    }

    #[tokio::test]
    async fn is_connected_unreachable_server_returns_false() {
        let connect_outcome = EventBus::connect("nats://127.0.0.1:1", "event-bus-unit-tests").await;

        assert!(connect_outcome.is_ok_and(|event_bus| !event_bus.is_connected()));
    }
}
