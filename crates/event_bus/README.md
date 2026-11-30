# `event_bus`

NATS JetStream access shared by the Echora services. The PostgreSQL Service's outbox publishes catalogue and notification events, and other services consume them. This crate holds what both sides share, so a subject or a stream setting is defined once.

## Subjects

Every catalogue subject names the entity and the change. `catalogue_subject(EntityType, CatalogueChange)` builds it, so no caller writes the text by hand.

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

- **Duplicate window.** The outbox relay sends a row again only after its 30-second claim runs out, so 10 minutes covers a relay restart. JetStream keeps every message ID of the window in memory, so a longer window costs memory during a seed load for no gain.
- **Dead letters.** JetStream has no dead-letter queue of its own. It sends an advisory when a consumer gives up on a message or terminates it, and `ANIME_DLQ` keeps those advisories longer than `ANIME_EVENTS` keeps the messages they name.
- **Settings JetStream cannot change.** A stored stream with another storage type cannot be updated. `ensure_streams` then returns an error naming the stream, and the stream must be deleted by hand.

## Connecting

`connect_jetstream` connects in the background and reconnects on its own, so a service starts while NATS is down. `ensure_streams_until_ready` retries the setup until NATS answers and logs each failure as `event_bus.stream_setup.failed`. A malformed `NATS_URL` is refused at once with an error naming it.

## Tests

The integration tests need a NATS server with JetStream in `NATS_TEST_URL`. They delete and recreate the three streams, so they must not use the dev NATS:

```bash
docker run -d --rm --name echora-nats-test -p 127.0.0.1:4223:4222 nats:2.15.3-alpine -js
NATS_TEST_URL=nats://127.0.0.1:4223 cargo test -p event_bus
```

They check each stream's stored settings, an update of outdated settings, the error for a setting JetStream cannot change, the retry until a conflict is gone, that every subject lands in its stream, duplicate message IDs, per-message TTL, and that both advisories reach `ANIME_DLQ`.
