//! Integration tests that set up the streams on a real NATS server.
//!
//! The tests read `NATS_TEST_URL` and delete the three streams before each test, so they
//! must never point at a NATS server whose events matter.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

use std::time::Duration;

use async_nats::jetstream::consumer::pull;
use async_nats::jetstream::message::PublishMessage;
use async_nats::jetstream::{self, AckKind, stream};
use event_bus::{
    EventBus, EventStream, NOTIFICATION_SUBJECTS, StreamReplicas, catalogue_subjects,
    delete_streams, ensure_streams, ensure_streams_until_ready, read_nats_test_url,
};
use futures::StreamExt as _;
use tokio::sync::{Mutex, MutexGuard};
use tracing_test::traced_test;

/// Streams have fixed names, so tests that change them run one at a time.
static STREAM_LOCK: Mutex<()> = Mutex::const_new(());

/// Longest wait for something NATS does in the background, such as sending an advisory.
const BACKGROUND_WAIT: Duration = Duration::from_secs(15);

/// Pause between checks while waiting on NATS.
const POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Returns a connection to the test server with none of the three streams in it.
async fn connect_to_empty_server() -> (EventBus, MutexGuard<'static, ()>) {
    let stream_guard = STREAM_LOCK.lock().await;
    let event_bus = EventBus::connect(&read_nats_test_url(), "event-bus-tests")
        .await
        .expect("connect to the test NATS server");
    delete_streams(event_bus.jetstream())
        .await
        .expect("delete the streams left by an earlier test");
    assert!(event_bus.is_connected());
    (event_bus, stream_guard)
}

async fn read_stream_info(
    jetstream: &jetstream::Context,
    event_stream: EventStream,
) -> stream::Info {
    jetstream
        .get_stream(event_stream.name())
        .await
        .expect("stream exists")
        .get_info()
        .await
        .expect("read stream info")
}

async fn publish_with(
    jetstream: &jetstream::Context,
    subject: &str,
    publish_message: PublishMessage,
) -> Result<jetstream::publish::PublishAck, String> {
    let ack_future = jetstream
        .send_publish(subject.to_owned(), publish_message.payload("notice".into()))
        .await
        .map_err(|error| error.to_string())?;
    ack_future.await.map_err(|error| error.to_string())
}

async fn wait_for_message_count(
    jetstream: &jetstream::Context,
    event_stream: EventStream,
    expected_count: u64,
) {
    let deadline = tokio::time::Instant::now() + BACKGROUND_WAIT;
    loop {
        let message_count = read_stream_info(jetstream, event_stream)
            .await
            .state
            .messages;
        if message_count == expected_count {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "{} holds {message_count} messages, expected {expected_count}",
            event_stream.name()
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

#[tokio::test]
#[traced_test]
async fn ensure_streams_empty_server_creates_streams_with_documented_settings() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();

    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("set up streams");

    logs_assert(|log_lines: &[&str]| {
        EventStream::ALL
            .iter()
            .find(|event_stream| {
                !log_lines.iter().any(|log_line| {
                    log_line.contains("matches its definition")
                        && log_line.contains(&format!("stream.name={event_stream}"))
                })
            })
            .map_or(Ok(()), |event_stream| {
                Err(format!("no ready line for {event_stream}"))
            })
    });
    let anime_events = read_stream_info(jetstream, EventStream::AnimeEvents)
        .await
        .config;
    assert_eq!(
        anime_events.subjects,
        ["anime.>", "character.>", "episode.>"]
    );
    assert_eq!(anime_events.storage, stream::StorageType::File);
    assert_eq!(anime_events.max_age, Duration::from_hours(7 * 24));
    assert_eq!(anime_events.duplicate_window, Duration::from_mins(10));
    assert!(!anime_events.allow_message_ttl);

    let dead_letters = read_stream_info(jetstream, EventStream::AnimeDeadLetters)
        .await
        .config;
    assert_eq!(
        dead_letters.subjects,
        [
            "$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES.ANIME_EVENTS.*",
            "$JS.EVENT.ADVISORY.CONSUMER.MSG_TERMINATED.ANIME_EVENTS.*",
        ]
    );
    assert_eq!(dead_letters.storage, stream::StorageType::File);
    assert_eq!(dead_letters.max_age, Duration::from_hours(30 * 24));

    let notifications = read_stream_info(jetstream, EventStream::NotificationEvents)
        .await
        .config;
    assert_eq!(notifications.subjects, ["notification.>"]);
    assert_eq!(notifications.storage, stream::StorageType::File);
    assert_eq!(notifications.max_age, Duration::from_hours(3 * 24));
    assert_eq!(notifications.duplicate_window, Duration::from_hours(1));
    assert!(notifications.allow_message_ttl);
}

#[tokio::test]
async fn ensure_streams_second_run_keeps_stored_messages() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("first setup");
    publish_with(jetstream, "anime.updated", PublishMessage::build())
        .await
        .expect("publish one notice");

    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("second setup");

    assert_eq!(
        read_stream_info(jetstream, EventStream::AnimeEvents)
            .await
            .state
            .messages,
        1
    );
}

#[tokio::test]
async fn ensure_streams_changed_settings_updates_stream() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    jetstream
        .create_stream(stream::Config {
            name: "ANIME_EVENTS".to_owned(),
            subjects: vec!["anime.>".to_owned()],
            max_age: Duration::from_hours(1),
            ..stream::Config::default()
        })
        .await
        .expect("create an outdated ANIME_EVENTS");

    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("update the outdated stream");

    let anime_events = read_stream_info(jetstream, EventStream::AnimeEvents)
        .await
        .config;
    assert_eq!(
        anime_events.subjects,
        ["anime.>", "character.>", "episode.>"]
    );
    assert_eq!(anime_events.max_age, Duration::from_hours(7 * 24));
    assert_eq!(anime_events.duplicate_window, Duration::from_mins(10));
}

#[tokio::test]
async fn ensure_streams_unchangeable_storage_returns_error_naming_stream() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    jetstream
        .create_stream(stream::Config {
            name: "ANIME_DLQ".to_owned(),
            subjects: vec!["$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES.ANIME_EVENTS.*".to_owned()],
            storage: stream::StorageType::Memory,
            ..stream::Config::default()
        })
        .await
        .expect("create ANIME_DLQ in memory");

    let setup_error = ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect_err("JetStream cannot move a stream from memory to file");

    assert_eq!(setup_error.stream(), EventStream::AnimeDeadLetters);
    assert!(setup_error.is_refused());
    assert!(
        setup_error
            .to_string()
            .starts_with("cannot create or update JetStream stream ANIME_DLQ: ")
    );
}

#[tokio::test]
#[traced_test]
async fn ensure_streams_until_ready_retries_until_conflict_is_removed() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    jetstream
        .create_stream(stream::Config {
            name: "NOTIFICATION_EVENTS".to_owned(),
            subjects: vec!["notification.>".to_owned()],
            storage: stream::StorageType::Memory,
            ..stream::Config::default()
        })
        .await
        .expect("create NOTIFICATION_EVENTS in memory");
    let setup_task = tokio::spawn({
        let jetstream = jetstream.clone();
        async move {
            ensure_streams_until_ready(&jetstream, StreamReplicas::SINGLE_SERVER, POLL_INTERVAL)
                .await;
        }
    });
    tokio::time::sleep(POLL_INTERVAL * 4).await;
    assert!(
        !setup_task.is_finished(),
        "setup keeps retrying while the conflict stands"
    );
    logs_assert(|log_lines: &[&str]| {
        log_lines
            .iter()
            .find(|log_line| {
                log_line.contains("ERROR")
                    && log_line.contains("JetStream refused stream")
                    && log_line.contains("stream.name=NOTIFICATION_EVENTS")
                    && log_line.contains("retry.wait_seconds=0.05")
            })
            .map(|_| ())
            .ok_or_else(|| "no refused line naming NOTIFICATION_EVENTS".to_owned())
    });

    jetstream
        .delete_stream("NOTIFICATION_EVENTS")
        .await
        .expect("remove the conflicting stream");

    tokio::time::timeout(BACKGROUND_WAIT, setup_task)
        .await
        .expect("setup finishes once the conflict is gone")
        .expect("setup task does not panic");
    let notifications = read_stream_info(jetstream, EventStream::NotificationEvents)
        .await
        .config;
    assert_eq!(notifications.storage, stream::StorageType::File);
}

#[tokio::test]
async fn publish_every_event_subject_lands_in_its_stream() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("set up streams");

    for subject in catalogue_subjects() {
        let publish_ack = publish_with(
            jetstream,
            subject,
            PublishMessage::build().expected_stream(EventStream::AnimeEvents.name()),
        )
        .await
        .expect("catalogue subject is held by ANIME_EVENTS");
        assert_eq!(
            publish_ack.stream,
            EventStream::AnimeEvents.name(),
            "{subject}"
        );
    }
    for subject in NOTIFICATION_SUBJECTS {
        let publish_ack = publish_with(
            jetstream,
            subject,
            PublishMessage::build().expected_stream(EventStream::NotificationEvents.name()),
        )
        .await
        .expect("notification subject is held by NOTIFICATION_EVENTS");
        assert_eq!(
            publish_ack.stream,
            EventStream::NotificationEvents.name(),
            "{subject}"
        );
    }

    let wrong_stream = publish_with(
        jetstream,
        "anime.created",
        PublishMessage::build().expected_stream(EventStream::NotificationEvents.name()),
    )
    .await;
    assert!(
        wrong_stream.is_err(),
        "a notice is refused by the wrong stream"
    );
    let unheld_subject =
        publish_with(jetstream, "unrelated.subject", PublishMessage::build()).await;
    assert!(
        unheld_subject.is_err(),
        "no stream holds an unrelated subject"
    );
}

#[tokio::test]
async fn publish_repeated_message_id_is_dropped_as_duplicate() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("set up streams");

    for subject in ["anime.created", "notification.episode.aired"] {
        let first_ack = publish_with(
            jetstream,
            subject,
            PublishMessage::build().message_id("0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"),
        )
        .await
        .expect("first publish");
        let repeated_ack = publish_with(
            jetstream,
            subject,
            PublishMessage::build().message_id("0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b"),
        )
        .await
        .expect("repeated publish is acknowledged");

        assert!(!first_ack.duplicate, "{subject}");
        assert!(repeated_ack.duplicate, "{subject}");
        assert_eq!(repeated_ack.sequence, first_ack.sequence, "{subject}");
    }
}

#[tokio::test]
async fn publish_message_ttl_is_accepted_only_by_notification_events() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("set up streams");

    let notification_ack = publish_with(
        jetstream,
        "notification.anime.status.changed",
        PublishMessage::build().ttl(Duration::from_hours(1)),
    )
    .await;
    let catalogue_ack = publish_with(
        jetstream,
        "anime.updated",
        PublishMessage::build().ttl(Duration::from_hours(1)),
    )
    .await;

    assert!(notification_ack.is_ok(), "{notification_ack:?}");
    assert!(
        catalogue_ack.is_err(),
        "ANIME_EVENTS does not allow message TTL"
    );
}

#[tokio::test]
async fn dead_letters_capture_max_deliveries_and_terminated_advisories() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;
    let jetstream = event_bus.jetstream();
    ensure_streams(jetstream, StreamReplicas::SINGLE_SERVER)
        .await
        .expect("set up streams");
    let anime_events = jetstream
        .get_stream("ANIME_EVENTS")
        .await
        .expect("ANIME_EVENTS exists");
    let consumer = anime_events
        .create_consumer(pull::Config {
            durable_name: Some("dead-letter-test".to_owned()),
            max_deliver: 1,
            ack_wait: Duration::from_secs(1),
            ..pull::Config::default()
        })
        .await
        .expect("create a consumer that delivers once");
    for subject in ["anime.created", "episode.updated"] {
        publish_with(jetstream, subject, PublishMessage::build())
            .await
            .expect("publish a notice");
    }

    let mut delivered_messages = consumer
        .fetch()
        .max_messages(2)
        .messages()
        .await
        .expect("fetch both notices");
    let ignored_message = delivered_messages
        .next()
        .await
        .expect("first notice")
        .expect("first notice is readable");
    let terminated_message = delivered_messages
        .next()
        .await
        .expect("second notice")
        .expect("second notice is readable");
    terminated_message
        .ack_with(AckKind::Term)
        .await
        .expect("terminate the second notice");
    drop(ignored_message);

    wait_for_message_count(jetstream, EventStream::AnimeDeadLetters, 2).await;
    let dead_letters = read_stream_info(jetstream, EventStream::AnimeDeadLetters).await;
    assert_eq!(dead_letters.state.subjects_count, 2);
}

#[tokio::test]
async fn ensure_streams_replicas_above_single_server_are_refused() {
    let (event_bus, _stream_guard) = connect_to_empty_server().await;

    let three_replicas = StreamReplicas::new(3).expect("three copies are allowed");
    let setup_error = ensure_streams(event_bus.jetstream(), three_replicas)
        .await
        .expect_err("a single server cannot keep three copies");

    assert_eq!(setup_error.stream(), EventStream::AnimeEvents);
    assert!(setup_error.is_refused());
    assert!(setup_error.to_string().contains("10074"), "{setup_error}");
}

#[tokio::test]
async fn delete_streams_unreachable_server_returns_error() {
    let client = async_nats::ConnectOptions::new()
        .retry_on_initial_connect()
        .connect("nats://127.0.0.1:1")
        .await
        .expect("connect returns while the server is down");
    let jetstream = jetstream::ContextBuilder::new()
        .timeout(Duration::from_millis(200))
        .build(client);

    let delete_result = delete_streams(&jetstream).await;

    assert!(delete_result.is_err(), "{delete_result:?}");
}

#[tokio::test]
async fn keep_streams_ready_first_connect_creates_streams_with_replicas() {
    let (_cleared_event_bus, _stream_guard) = connect_to_empty_server().await;
    let event_bus = EventBus::connect(&read_nats_test_url(), "event-bus-tests")
        .await
        .expect("connect a second client");
    let setup_task = tokio::spawn(
        event_bus
            .clone()
            .keep_streams_ready(StreamReplicas::SINGLE_SERVER, POLL_INTERVAL),
    );

    let deadline = tokio::time::Instant::now() + BACKGROUND_WAIT;
    for event_stream in EventStream::ALL {
        while event_bus
            .jetstream()
            .get_stream(event_stream.name())
            .await
            .is_err()
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "{event_stream} was not created after the first connect"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
        let stream_config = read_stream_info(event_bus.jetstream(), event_stream)
            .await
            .config;
        assert_eq!(
            stream_config.num_replicas,
            StreamReplicas::SINGLE_SERVER.get()
        );
    }
    assert!(
        !setup_task.is_finished(),
        "setup keeps waiting for reconnects"
    );
    setup_task.abort();
}

#[tokio::test]
async fn connect_unreachable_server_returns_without_waiting() {
    let connect_result = tokio::time::timeout(
        Duration::from_secs(2),
        EventBus::connect("nats://127.0.0.1:1", "event-bus-tests"),
    )
    .await
    .expect("connect returns while the server is down");

    assert!(connect_result.is_ok());
}

#[tokio::test]
async fn connect_malformed_url_returns_connect_error() {
    let connect_error = EventBus::connect("nats://bad host:4222", "event-bus-tests")
        .await
        .expect_err("a host with a space is not a URL");

    assert_eq!(connect_error.server_url(), "nats://bad host:4222");
    assert!(
        connect_error
            .to_string()
            .starts_with("cannot connect to NATS at \"nats://bad host:4222\": ")
    );
}
