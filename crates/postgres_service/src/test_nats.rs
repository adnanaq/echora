//! Shared test-only NATS JetStream helpers for the relay tests and `tests/anime_links.rs`.

use std::time::Duration;

use async_nats::jetstream;
use event_bus::{
    EventBus, EventStream, StreamReplicas, delete_streams, ensure_streams, read_nats_test_url,
};
use futures::StreamExt as _;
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

/// Reads the next sequence number that will be assigned to a new message on `event_stream`.
pub(crate) async fn read_next_stream_sequence(
    jetstream: &jetstream::Context,
    event_stream: EventStream,
) -> u64 {
    let mut stream = jetstream
        .get_stream(event_stream.name())
        .await
        .expect("read JetStream stream");
    stream
        .info()
        .await
        .expect("read JetStream stream info")
        .state
        .last_sequence
        + 1
}

const FETCH_BATCH_SIZE: usize = 500;

/// Fetches currently stored messages on `event_stream` starting at `start_sequence`.
pub(crate) async fn fetch_stream_messages_since(
    jetstream: &jetstream::Context,
    event_stream: EventStream,
    start_sequence: u64,
    filter_subject: Option<&str>,
) -> Vec<jetstream::Message> {
    let stream = jetstream
        .get_stream(event_stream.name())
        .await
        .expect("read JetStream stream");
    let consumer = stream
        .create_consumer(jetstream::consumer::pull::Config {
            ack_policy: jetstream::consumer::AckPolicy::None,
            deliver_policy: jetstream::consumer::DeliverPolicy::ByStartSequence { start_sequence },
            filter_subject: filter_subject.unwrap_or_default().to_owned(),
            ..Default::default()
        })
        .await
        .expect("create ephemeral pull consumer");
    let mut messages = Vec::new();
    let mut fetched = FETCH_BATCH_SIZE;
    while fetched == FETCH_BATCH_SIZE {
        let mut batch = consumer
            .fetch()
            .max_messages(FETCH_BATCH_SIZE)
            .expires(Duration::from_secs(2))
            .messages()
            .await
            .expect("fetch stream messages");
        let before_batch = messages.len();
        while let Some(message_result) = batch.next().await {
            messages.push(message_result.expect("read fetched stream message"));
        }
        fetched = messages.len() - before_batch;
    }
    messages
}
