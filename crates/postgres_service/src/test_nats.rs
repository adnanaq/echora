//! Shared test-only NATS JetStream helpers for `postgres_service` unit tests.

use async_nats::jetstream;
use event_bus::{EventBus, StreamReplicas, delete_streams, ensure_streams, read_nats_test_url};
use tokio::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Coordinates tests that share the test NATS server's fixed stream names.
static STREAM_LOCK: RwLock<()> = RwLock::const_new(());

/// Connects to the test NATS server with streams ensured and holds a shared stream lock.
pub(crate) async fn connect_test_jetstream(
    client_name: &str,
) -> (jetstream::Context, RwLockReadGuard<'static, ()>) {
    let stream_guard = STREAM_LOCK.read().await;
    let event_bus = EventBus::connect(&read_nats_test_url(), client_name)
        .await
        .expect("connect to the test NATS");
    ensure_streams(event_bus.jetstream(), StreamReplicas::SINGLE_SERVER)
        .await
        .expect("set up the streams");
    (event_bus.jetstream().clone(), stream_guard)
}

/// Connects to the test NATS server with all streams deleted and holds an exclusive stream lock.
pub(crate) async fn connect_empty_test_jetstream(
    client_name: &str,
) -> (jetstream::Context, RwLockWriteGuard<'static, ()>) {
    let stream_guard = STREAM_LOCK.write().await;
    let event_bus = EventBus::connect(&read_nats_test_url(), client_name)
        .await
        .expect("connect to the test NATS");
    delete_streams(event_bus.jetstream())
        .await
        .expect("delete streams to simulate post-restart recovery");
    (event_bus.jetstream().clone(), stream_guard)
}
