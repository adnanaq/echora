//! The NATS connection every service opens for JetStream.

use async_nats::jetstream;

use crate::Error;

/// Connects to the NATS server at `server_url` and returns its JetStream context.
///
/// The connection is made in the background and kept up by reconnecting, so this returns at
/// once even while NATS is down. JetStream requests fail until the server answers. The client
/// reports `client_name` to the server, which shows it in `nats server report connections`.
///
/// # Errors
///
/// Returns a connect error when `server_url` is not a NATS server address.
///
/// # Examples
///
/// ```no_run
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), event_bus::Error> {
/// let jetstream = event_bus::connect_jetstream("nats://localhost:4222", "postgres-service").await?;
/// event_bus::ensure_streams(&jetstream).await?;
/// # Ok(())
/// # }
/// ```
pub async fn connect_jetstream(
    server_url: &str,
    client_name: &str,
) -> Result<jetstream::Context, Error> {
    let client = async_nats::ConnectOptions::new()
        .name(client_name)
        .retry_on_initial_connect()
        .connect(server_url)
        .await
        .map_err(|source| Error::connect(server_url, source))?;
    Ok(jetstream::new(client))
}
