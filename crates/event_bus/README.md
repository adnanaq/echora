# `event_bus`

NATS JetStream access shared by the Echora services. The PostgreSQL Service's outbox publishes catalogue and notification events, and other services consume them. This crate holds what both sides share, so a subject or a stream setting is defined once.

## Subjects

Every catalogue subject names the entity and the change. `catalogue_subject` builds it from the `EntityType` and `CatalogueChange` of [`echora_domain`](../echora_domain/README.md), so no caller writes the text by hand.

| Subject | Message | Stream |
| --- | --- | --- |
| `anime.created`, `anime.updated`, `anime.deleted` | `CatalogueEvent` | `ANIME_EVENTS` |
| `episode.created`, `episode.updated`, `episode.deleted` | `CatalogueEvent` | `ANIME_EVENTS` |
| `character.created`, `character.updated`, `character.deleted` | `CatalogueEvent` | `ANIME_EVENTS` |
| `notification.anime.status.changed` (`ANIME_STATUS_CHANGED_SUBJECT`) | `AnimeStatusChangedNotification` | `NOTIFICATION_EVENTS` |
| `notification.episode.aired` (`EPISODE_AIRED_SUBJECT`) | `EpisodeAiredNotification` | `NOTIFICATION_EVENTS` |

The messages are generated from `protos/events/v1/events.proto` in `echora_protos::events_proto`.

## Streams

`EventStream` lists the streams, and `ensure_streams` creates each missing one and updates each one whose settings differ. It uses JetStream's own create-or-update request, so running it again changes nothing.

| Stream | Subjects | Storage | Kept for | Other settings |
| --- | --- | --- | --- | --- |
| `ANIME_EVENTS` | `anime.>`, `character.>`, `episode.>` | File | 7 days | Duplicate window 10 minutes |
| `ANIME_DLQ` | The max-delivery and terminated advisories of `ANIME_EVENTS` consumers | File | 30 days | |
| `NOTIFICATION_EVENTS` | `notification.>` | File | 3 days | Duplicate window 1 hour, per-message TTL allowed |

- **The code is the only source of the settings.** Every setup sends each stream's full definition, so a setting changed by hand on the server is put back at the next setup. The replica count is part of the definition and comes from the service's `NATS_STREAM_REPLICAS` setting: 1 for a single server, 3 for the production cluster. The stream functions take it as a `StreamReplicas`, which can only hold a count JetStream allows (1 to 5), so a caller that skips the setting cannot send JetStream a count out of range.
- **Duplicate window.** The outbox relay sends a row again only after its 30-second claim runs out, so 10 minutes covers a relay restart. JetStream keeps every message ID of the window in memory, so a longer window costs memory during a seed load for no gain. The relay's tests check that every window outlasts its claim.
- **Publishing.** `EventStream::for_subject` names the stream that holds a subject, and `None` for a subject this crate does not define, so a publisher can set `Nats-Expected-Stream` and catch a misspelled subject before sending it. `EventStream::duplicate_window` and `EventStream::message_ttl` give the stream's settings, and only `NOTIFICATION_EVENTS` has a message TTL, 24 hours, which JetStream refuses on the other streams.
- **Dead letters.** JetStream has no dead-letter queue of its own. It sends an advisory when a consumer gives up on a message or terminates it, and `ANIME_DLQ` keeps those advisories longer than `ANIME_EVENTS` keeps the messages they name.
- **Settings JetStream refuses.** A stored stream with another storage type cannot be updated. `StreamSetupError::is_refused` tells this apart from a timeout, the failure is logged as an error naming the stream, and the stream must be deleted by hand. The `NatsEventStreamMissing` alert fires while a stream stays missing.

## Connecting

`EventBus::connect` connects in the background and reconnects on its own, so a service starts while NATS is down. The connection lives as long as any clone of the `EventBus`, and `EventBus::jetstream` gives the context to publish and consume through. A malformed URL is refused at once with a `ConnectError` naming it.

`EventBus::keep_streams_ready` sets the streams up after every successful connect, the first one included, using `async-nats`'s connection events. A NATS restart that lost the streams, such as one with a wiped volume, therefore gets them back without restarting the service. A stream deleted while the connection stays up comes back at the next reconnect.

Each setup retries until JetStream accepts every stream. A failure that can pass on its own, such as a timeout while NATS is down, is logged as a warning with the message `JetStream stream setup failed`. A refusal is logged as an error with the message `JetStream refused stream`. Every log line names the stream in `stream.name`.

Each change of the connection is logged as a structured event at its own level, such as a warning `lost the NATS connection, reconnecting`. The `async-nats` client also logs every change as a plain `INFO` line, so `common`'s log filter keeps the `async_nats` target at `WARN` or quieter. The client's `ERROR` lines stay. They give the detail of each failed connect attempt, such as `expected INFO, got nothing` while NATS restarts or an authorization violation, and `event_bus`'s own warning names only the kind of failure. An ordinary NATS restart therefore logs a few `ERROR` lines from `async_nats::connector`.

## Errors

Connecting, stream setup and the replica count fail in different ways, so each has its own error type. `ConnectError` names the refused URL. `InvalidStreamReplicasError` names a replica count outside 1 to 5. `StreamSetupError` names the `EventStream` that was not set up, and `is_refused` says whether JetStream answered and refused it.

## Tests

The integration tests need a NATS server with JetStream in `NATS_TEST_URL`. They delete and recreate the three streams, so they must not use the dev NATS. They use `delete_streams` and `read_nats_test_url`, which the `test-util` feature provides to this and other crates' tests:

```bash
docker run -d --rm --name echora-nats-test -p 127.0.0.1:4223:4222 nats:2.15.3-alpine -js
NATS_TEST_URL=nats://127.0.0.1:4223 cargo test -p event_bus --features test-util
```

They check each stream's stored settings and replica count, an update of outdated settings, the error for a setting JetStream refuses, the retry and its error log until a conflict is gone, the setup after the first connect, that every subject lands in its stream, duplicate message IDs, per-message TTL, and that both advisories reach `ANIME_DLQ`.
