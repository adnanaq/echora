---
title: Event-Driven Architecture
date: 2026-11-14
tags:
  - architecture
  - events
  - nats
  - microservices
status: planned
related:
  - "[[update_service]]"
  - "[[event_schema_specification]]"
  - "[[postgres_integration_architecture_decision]]"
---

# Event-Driven Architecture

## Overview

Echora uses two ways for services to work together, each for its own job:

- **Temporal orchestrates every write.** A refresh, a first enrichment and a page moving between works are Temporal workflows, for works, episodes and characters alike. Each step is a gRPC call to the service that owns it, so Temporal keeps the order of the steps, retries them and records their history. See [[update_service|Update Service]].
- **NATS JetStream tells other services that something changed.** After the PostgreSQL Service commits a change, its outbox sends a notice on NATS. The vector service, and later the notification service, react to it.

Only the PostgreSQL Service publishes catalogue events, and only through its outbox. No workflow, pipeline or other service publishes to `ANIME_EVENTS`. An event is never a command. A service that needs another service to do something calls it over gRPC from a Temporal workflow.

> [!important] Why notices and not commands
> A notice states a fact that is already true in PostgreSQL ("work X changed"). Every consumer decides on its own what to do with it, and a new consumer can be added without changing the publisher. A command sent as an event ("please re-index work X") would hide a dependency the publisher relies on, without the retries and history Temporal gives a real call.

## Architecture Diagrams

### Writes

A Temporal workflow calls each service in order. The PostgreSQL Service commits the change and its outbox row together, and the relay publishes the row afterwards. Episodes and characters are saved the same way by their own refresh workflows.

```mermaid
flowchart TD
    Update["Temporal
    refresh workflow"]
    Fetch["Enrichment Service
    1. FetchPage"]
    Write["PostgreSQL Service
    2. StorePage · Load · Save"]
    Merge["Enrichment Service
    3. Merge"]
    PG[("PostgreSQL tables")]
    Outbox[("outbox table")]
    Relay["PostgreSQL Service
    outbox relay"]
    AE["NATS ANIME_EVENTS"]
    NE["NATS NOTIFICATION_EVENTS"]

    Update -->|gRPC| Fetch
    Update -->|gRPC| Write
    Update -->|gRPC| Merge
    Write -->|one transaction| PG
    Write -->|one transaction| Outbox
    Outbox --> Relay
    Relay -->|"anime.* · episode.* · character.*"| AE
    Relay -->|"notification.*"| NE

    classDef temporal fill:#e1f5ff,stroke:#90caf9,color:#1f1f1f
    classDef enrichment fill:#e8eaf6,stroke:#9fa8da,color:#1f1f1f
    classDef postgres fill:#f3e5f5,stroke:#ce93d8,color:#1f1f1f
    classDef nats fill:#fff4e1,stroke:#ffb74d,color:#1f1f1f
    class Update temporal
    class Fetch,Merge enrichment
    class Write,PG,Outbox,Relay postgres
    class AE,NE nats
```

### Reads after an event

Each consumer pulls a notice, reads the current state back from the PostgreSQL Service and writes that. A delete is applied only when the read-back confirms the entity is gone. A notice that fails five times becomes a dead-letter advisory.

```mermaid
flowchart TD
    AE["NATS ANIME_EVENTS"]
    NE["NATS NOTIFICATION_EVENTS"]
    VA["Vector Service
    vector-anime · vector-episode ·
    vector-character consumers"]
    DLQ["NATS ANIME_DLQ"]
    Read["PostgreSQL Service
    GetAnime · GetEpisode · GetCharacter"]
    QD[("Qdrant")]
    Notify["Notification Service
    planned"]
    Alert["dlq-alert-consumer"]

    AE -->|"anime.* · episode.* · character.*"| VA
    AE -.->|max deliveries| DLQ
    NE --> Notify
    VA -->|read back| Read
    VA -->|"upsert · delete"| QD
    DLQ --> Alert

    classDef nats fill:#fff4e1,stroke:#ffb74d,color:#1f1f1f
    classDef vector fill:#e8f5e9,stroke:#a5d6a7,color:#1f1f1f
    classDef postgres fill:#f3e5f5,stroke:#ce93d8,color:#1f1f1f
    classDef failure fill:#ffeaea,stroke:#ef9a9a,color:#1f1f1f
    class AE,NE nats
    class VA,QD vector
    class Read postgres
    class DLQ,Alert failure
```

## Event Bus: NATS JetStream

NATS JetStream carries the catalogue events. The reasons:

- **One small server.** NATS is a single binary with JetStream built in, so development and production run the same thing without a separate coordination cluster.
- **Durable, at-least-once delivery.** JetStream keeps messages on disk, tracks each durable consumer's position and redelivers unacknowledged messages.
- **What the design needs is built in.** Broker-side deduplication (`Nats-Msg-Id`), per-message expiry (`Nats-TTL`) and max-delivery advisories for the dead-letter stream need no extra code.
- ~~**Official clients for both languages.** `async-nats` for the Rust services, through the `event_bus` crate, and `nats-py` for the Python services. (ECHO-90)~~

Catalogue events are small notices kept for days, so the long retention and replay of a log such as Kafka buy nothing here. Kafka is worth adding only if a long-kept, replayable stream of every user action is wanted later, for recommendations or analytics, and then beside NATS, not instead of it.

~~The server is pinned to the [2.15](https://docs.nats.io/release-notes/upgrade-to-2.15) line, the latest, as the `nats:2.15.3-alpine` image. The Alpine variant is the one NATS's own Helm chart uses, and it has the `wget` a compose health check needs. NATS ships a minor release about every six months and patches only the latest line and the one before it ([supported versions](https://docs.nats.io/release-notes/)), so the pin moves when 2.16 ships. Before that move, any permissions on `$JS.ACK.>` or `$JS.FC.>` subjects must change to the new format that 2.16 turns on by default. (ECHO-90)~~

What newer releases offer, and what the design takes from them:

- ~~**Publishing one notice at a time, asynchronously.** NATS's [publishing guide](https://docs.nats.io/learn/jetstream/advanced-publishing) recommends one-at-a-time or async publishing unless messages must land together or throughput demands more. The relay publishes a batch asynchronously and waits for every confirmation. Atomic batches (2.12) are for messages that only make sense together, and each notice stands alone. Fast batch publishing (2.14) is for throughput far above ours. NATS's guide also notes that Rust reaches atomic batches through the Synadia Orbit libraries, not `async-nats` itself. (ECHO-106)~~
- **Message schedules (2.12, recurring from 2.14)** are not used. Temporal already runs episode tracking and the sweep, with retries and history.
- **Consumer reset (2.14)** moves a consumer back to an earlier sequence without recreating it (`reset_consumer` in `nats-py` 2.16). It can replay up to the 7 days the stream keeps. A full re-index reads PostgreSQL instead. (ECHO-121)
- ~~**Strict JetStream API (2.12)** rejects requests with unknown fields, so the clients stay on current releases, `async-nats` 0.53 and `nats-py` 2.17. (ECHO-90)~~
- **A default limit of 1,000 consumers per stream (2.15)** is far above the few consumers each stream has.

## Thin Events

Every catalogue event is a thin notice: one `CatalogueEvent` message holding the ID of what changed and its version, never the changed data. The subject says which entity and which change. See [[event_schema_specification#Catalogue Events|Event Schema Specification]].

A consumer reads the current state back from the PostgreSQL Service over gRPC and writes that. This keeps every consumer correct under the delivery JetStream gives:

- **Repeated deliveries are harmless.** Reading and writing the current state twice gives the same result.
- **Order does not matter.** A late notice for version 4 still reads version 6, the current one.
- **Stale writes are refused.** The vector service stores the version it indexed in each Qdrant point, and every write is conditional on the stored version being older, so a late or slow notice cannot overwrite a newer one. (ECHO-114)
- **Events stay small.** An entity's merged record never travels through NATS, and the event schema does not repeat the data model.

An anime event also carries one flag, `derived_flags_changed`. It says that something episodes and characters take from the work may have changed, and still holds none of the changed data. See [[#Adult flags of episodes and characters]]. (ECHO-246)

The `version` is a counter on each entity that its save increases in the transaction that changes it:

- ~~on each work (ECHO-98),~~
- ~~on each episode (ECHO-103),~~
- ~~on each character (ECHO-104).~~

### Created, updated and deleted

~~Events describe works, episodes and characters, never provider pages. Storing a page sends nothing. (ECHO-97)~~

~~Only a save sends an event, after a merge. (ECHO-98)~~

- **`created`** means the entity's first merge was saved. A new anime listed by five providers never seen before is fetched page by page, merged once and saved once, so it sends one `anime.created`, then one `episode.created` and one `character.created` for each episode and character it lists.
  - ~~A work the seed load created has a row before its first merge, with `merged_at` empty, and sends nothing until then. Its first save sends `anime.created`. (ECHO-98)~~
  - ~~An episode's first save sends `episode.created`. (ECHO-103)~~
  - ~~A character's first save sends `character.created`. (ECHO-104)~~
- **`updated`** means an existing entity was saved with changes, such as a refreshed page changing a field or a new provider page joining it.
  - ~~A work's save sends `anime.updated`. (ECHO-98)~~
  - ~~An episode's save sends `episode.updated`. (ECHO-103)~~
  - ~~A character's save sends `character.updated`. (ECHO-104)~~
  - ~~Linking a work page sends `character.updated` for each merged character whose appearances name that page, since its `anime_ids` change. (ECHO-104)~~
  - ~~Moving or removing a work page sends `character.updated` for those characters the same way. (ECHO-107)~~
- **`deleted`** means the entity was removed. The row stays with `deleted_at` set, and the version increases once more.
  - ~~A work merged into another is removed by `DeleteAnime`. (ECHO-107)~~
  - A character merged into another is removed by the character merge. (P-ECHO-23)
  - A character no work links to any more is removed by the cleanup job. (ECHO-116)
- ~~A save that changes nothing sends no event. (ECHO-98)~~

A page moving between works sends one event per affected work:

- ~~**A page split off into its own new work** sends `anime.created` for the new work and `anime.updated` for the work it left. (ECHO-107)~~
- ~~**Two works merged into one** send `anime.updated` for the work that stays and `anime.deleted` for the one removed. (ECHO-107)~~
- ~~**A page moving between two existing works** sends `anime.updated` for both. (ECHO-107)~~

Undoing a merge makes the removed work visible again, and both works get a notice. The notice of the returning work carries a higher version than its tombstone in Qdrant, so its point is indexed again. Which subject tells the users service that a merge was undone is still open. (ECHO-243)

Consumers that only index the current state, such as the vector service, handle `created` and `updated` the same way. Consumers that care about new entities, such as a "recently added" list, read `created` alone. Because every consumer reads the current state back, an `updated` that arrives before its `created` is still handled correctly, and the late `created` is skipped by its version. (ECHO-114)

## Event Flow

### 1. A workflow saves an entity

Each save stores the merged entity in its tables (see [[Database Schema]]) and writes its outbox rows, all in one transaction:

- ~~`SaveAnime` for a work (ECHO-98)~~,
- ~~`SaveEpisode` for an episode (ECHO-103)~~,
- ~~`SaveCharacter` for a character (ECHO-104).~~

- **Version check.** The save writes only if the entity's version still equals `expected_version` from its load. Otherwise it returns `ABORTED`. Every save checks it, as listed under [[event_schema_specification#PostgresService|Event Schema Specification]].
  - The merge activity then loads, merges and saves again. (~~ECHO-111~~)
- ~~**Change check.** The entity's `merged_record_hash` tells whether anything changed. When nothing did, the save writes nothing and sends nothing. (ECHO-98)~~
  - The refresh's last call, `RecordRefresh`, records that it finished either way. (ECHO-108)

```rust
// crates/postgres_db: save_anime (ECHO-98)

/// Format prefix of `merged_record_hash` (e.g. `"1:<hash>"`). Raising it makes every entity's next save count as a change.
const HASH_FORMAT_PREFIX: &str = "1:";

let mut transaction = pool.begin().await?;
// Version-prefixed hash of the named fields of everything the save writes: the work and its episode list
let record_hash = format!("{HASH_FORMAT_PREFIX}{}", hash_merged_record(&merged_anime, &episodes));

let stored_work = sqlx::query!(
    "SELECT version, merged_record_hash, merged_at FROM anime WHERE id = $1 FOR UPDATE",
    anime_id,
)
.fetch_one(&mut *transaction)
.await?;

if stored_work.version != expected_version {
    return Err(SaveError::version_conflict(anime_id, stored_work.version));
}

if stored_work.merged_record_hash.as_deref() != Some(record_hash.as_str()) {
    let version = expected_version + 1;
    let catalogue_change = if stored_work.merged_at.is_none() {
        CatalogueChange::Created
    } else {
        CatalogueChange::Updated
    };
    write_anime_tables(&mut transaction, anime_id, &merged_anime).await?;
    sqlx::query!(
        "UPDATE anime SET version = $2, merged_record_hash = $3,
                          merged_at = coalesce(merged_at, now()) WHERE id = $1",
        anime_id, version, record_hash,
    )
    .execute(&mut *transaction)
    .await?;
    let event_id = Uuid::now_v7();
    let event = OutboxEvent::EntityChanged {
        entity_type: EntityType::Anime,
        catalogue_change,
        entity_id: anime_id,
        version,
        anime_id: None,
    };
    // `postgres_service` passes the encoder, which picks the subject and builds the message (ECHO-202)
    let EncodedEvent { subject, payload } = event_encoder.encode_event(event_id, transaction_time, &event);
    sqlx::query!(
        "INSERT INTO outbox (id, subject, entity_id, version, payload, traceparent)
         VALUES ($1, $2, $3, $4, $5, $6)",
        event_id, subject, anime_id, version, payload, traceparent,
    )
    .execute(&mut *transaction)
    .await?;
}

transaction.commit().await?;
```

~~`save_anime` returns a `postgres_db::Error`, an error struct whose kind stays private. `From<sqlx::Error>` lets `?` convert database errors, and a missing row becomes a not-found error. Callers ask `is_version_conflict()` or `is_not_found()`. (ECHO-93)~~

~~The gRPC handler in `postgres_service` maps it to a status in one function, since Rust's orphan rule forbids `impl From<postgres_db::Error> for Status` in a crate that owns neither type. (ECHO-97)~~

```rust
// crates/postgres_service: the one place library errors become gRPC statuses (ECHO-97)
fn map_db_error(error: &postgres_db::Error) -> Status {
    let code = if error.is_version_conflict() {
        Code::Aborted
    } else if error.is_not_found() {
        Code::NotFound
    } else if error.is_invalid_argument() || error.is_foreign_key_violation() {
        Code::InvalidArgument
    } else if error.is_unique_violation() || error.is_precondition_failed() {
        Code::FailedPrecondition
    } else if error.is_corrupt_data() {
        Code::DataLoss // Logged, and the message names the entity and field
    } else if error.is_unavailable() {
        Code::Unavailable // Logged, and the message names the cause (ECHO-198)
    } else if error.is_statement_timeout() {
        Code::DeadlineExceeded // Logged (ECHO-198)
    } else {
        // Logs the full error here, then hides it from the caller (ECHO-196)
        return Status::internal(INTERNAL_ERROR_MESSAGE);
    };
    Status::new(code, error.format_without_backtrace())
}
```

The `INTERNAL` branch logs the full error inside the request's trace and sends the caller a fixed message. (~~ECHO-196~~)

**Where the event is built.** ~~`postgres_db` decides which events a save reports, and `postgres_service` hands the save an `EventEncoder` that returns each event's subject and encoded payload, which `postgres_db` stores. The encoder runs inside the save's transaction, since the event holds values read under lock (version, database time). (ECHO-202)~~ ~~A change that notifies several works, characters or episodes writes the events of each kind in one statement and keeps their order, since the relay publishes in that order. (ECHO-205)~~ See [[postgres_integration_architecture_decision#Where Each Rule Lives|PostgreSQL Service]].

`write_anime_tables` writes everything the save stores, in one transaction:

- ~~the work's columns, `updated_at`, and on a work's first merge `merged_at`, which makes its outbox row `anime.created` (ECHO-98);~~
- ~~its names, classification and images (ECHO-100);~~
- ~~its songs, streaming, links, statistics, broadcast and hiatus (ECHO-101);~~
- ~~its relations, source material, companies and `graph_edge` rows, resolving pending relations (ECHO-102);~~
- ~~the episodes the merge gave new IDs (ECHO-103);~~
- ~~a status notification row when the work's status changed (ECHO-98).~~

~~It sorts its keys and writes the shared tables (`genre`, `tag`, `company`, `character`, `graph_edge` and the others) in a fixed order, so two refreshes saving at once take their locks in the same order and cannot deadlock. (ECHO-98)~~

~~The episode-aired notification is not written by a save. `MarkEpisodeAired` writes it, once, when episode tracking confirms the episode aired. (ECHO-103)~~ It is written again only when the episode's air time later moves to more than a day after the notification. (~~ECHO-118~~)

### 2. The outbox relay publishes

~~A background task in the PostgreSQL Service publishes unpublished rows. It never holds a database transaction open while talking to NATS:~~

1. ~~**Claim.** When NATS is connected (`State::Connected`), a short statement marks up to 100 unpublished rows as claimed for 30 seconds and returns them along with their `claimed_until` lease timestamp. `FOR UPDATE SKIP LOCKED` lets more than one relay run without claiming the same row; when NATS is disconnected, claiming is skipped so outages neither churn PostgreSQL nor fill the client's send channel. (ECHO-106)~~
2. ~~**Publish.** Outside any transaction, the relay publishes every claimed row asynchronously (aborting remaining sends on the first send-stage timeout or broken pipe) and waits for NATS to answer each one. (ECHO-106)~~
3. ~~**Mark.** One short statement sets `published_at` on every row NATS confirmed (`WHERE published_at IS NULL`). Failed rows are handled by why they failed using lease-fenced updates (`claimed_until`, unpublished and unparked), as described below. (ECHO-106)~~

~~The SQL of each step lives in `postgres_db` (`src/outbox.rs`), next to the statements that write the rows. The loop, its constants and its restarts live in `postgres_service` (`src/outbox_relay.rs`), which owns the NATS connection. (ECHO-106)~~

```rust
// crates/postgres_service/src/outbox_relay.rs ~~(ECHO-106)~~

/// Rows claimed per batch, few enough to publish well within one claim.
const RELAY_BATCH_SIZE: u32 = 100;

/// How long a claim lasts.
///
/// Longer than one batch takes to publish, even when NATS drops mid-batch: the relay skips
/// claiming while disconnected and aborts remaining sends on the first timeout or broken pipe,
/// so every batch finishes within about 5 seconds. A relay that stops mid-batch leaves its
/// rows to be claimed again once this runs out, and JetStream drops the copies by
/// `Nats-Msg-Id`, so each stream's duplicate window must outlast it.
const RELAY_CLAIM: Duration = Duration::from_secs(30);

/// Longest an idle relay waits for a notification before it looks for rows itself. ~~(ECHO-215)~~
///
/// A row whose notification was lost, or whose claim ran out, waits up to this long. A longer
/// interval delays those rows more, and a shorter one runs more queries that find nothing.
const RELAY_POLL_INTERVAL: Duration = Duration::from_secs(10);

/// Wait after a failed batch or a relay restart, so an outage is not retried in a tight loop.
const RELAY_FAILURE_WAIT: Duration = Duration::from_secs(5);

/// Refused sends after which a row is parked: taken out of the queue and alerted on.
///
/// A row that can never be sent, such as one whose subject no stream holds, then cannot
/// block the rows behind it. An outage does not count toward it.
const RELAY_MAX_FAILURES: i32 = 10;

/// Claims, publishes and marks one batch of outbox rows, returning how many were claimed.
///
/// Skips claiming while NATS is disconnected so outages do not queue stale requests into
/// the client's bounded send channel. Rows confirmed in a batch are always marked even
/// when other rows fail.
async fn relay_batch(&self) -> anyhow::Result<usize> {
    let connection_state = self.jetstream.client().connection_state();
    if connection_state != ConnectionState::Connected {
        anyhow::bail!(
            "NATS connection is not ready (state: {connection_state:?}); skipping outbox \
             batch until reconnect so rows stay unclaimed"
        );
    }

    let claimed_rows = claim_outbox_rows(&self.pool, RELAY_BATCH_SIZE, RELAY_CLAIM)
        .await
        .context("cannot claim outbox rows to publish")?;
    let Some(first_row) = claimed_rows.first() else {
        return Ok(0);
    };
    let claimed_until = first_row.claimed_until;
    let claimed_count = claimed_rows.len();

    let batch_outcome = self.publish_claimed_rows(claimed_rows).await;
    self.record_batch_outcome(&batch_outcome, claimed_until)
        .await?;
    batch_outcome.into_result(claimed_count)
}
```

~~`build_outbox_message` uses `async-nats`'s own `PublishMessage` builder, so no header name but `traceparent` is written by hand:~~

- ~~**`Nats-Msg-Id`** is the outbox row ID. If the relay stops after publishing but before marking a row, the row is published again once its claim runs out, and JetStream drops the copy within the duplicate window. The ID is a UUIDv7, never a sequence number, so a database restored to an earlier moment cannot reuse an ID that JetStream would drop as a duplicate. (ECHO-106)~~
- ~~**`Nats-Expected-Stream`** is the stream `EventStream::for_subject` names for the row's subject. JetStream refuses a publish whose subject is bound to another stream, instead of storing it in the wrong place. (ECHO-106)~~
- ~~**`Nats-TTL`** is set only for a stream that allows per-message expiry, which is `NOTIFICATION_EVENTS`. `EventStream::message_ttl` gives the value, 24 hours, so a notification the notification service could not deliver within a day expires. JetStream refuses a TTL on `ANIME_EVENTS`, so catalogue rows never carry one. (ECHO-106)~~
- ~~**`traceparent`** is the save's trace context, stored on the row, so one trace runs from the save to the vector service's write. It is sent only when the row has one. (ECHO-106)~~

~~Each row NATS did not confirm is sorted by why:~~

- ~~**NATS unavailable.** A publish that timed out, lost its connection, waited on too many unconfirmed publishes, found no stream for a subject that `EventStream` places in one (the streams are being set up again after a NATS restart), received a transient JetStream server/cluster/storage/rate-limit error (`5xx`, `429`, `408`, or `STREAM_NOT_FOUND`), or failed in the client without any answer from JetStream. Nothing is wrong with the row, so it does not count toward parking. While NATS is disconnected the relay skips claiming rows so `async-nats`'s bounded send channel cannot fill; if a send times out or breaks mid-batch, remaining rows are aborted and marked unavailable at once. Claims are released with lease fencing (`claimed_until`), so a stalled relay cannot wipe another relay's active claim. The batch is logged as `outbox.relay.failed`. A timed-out publish can still reach JetStream once the connection comes back, and its retry is then dropped as a duplicate. (ECHO-106)~~
- ~~**Row refused.** JetStream answered with a permanent `4xx` contract or size rejection, the message is larger than the server accepts, or the row's subject belongs to no stream. The row's `publish_failures` goes up (fenced on `claimed_until`, unpublished and unparked) and it stays claimed until its claim runs out. After `RELAY_MAX_FAILURES` it is parked (`parked_at`) and its `claimed_until` is cleared, so it never blocks the rows behind it and becomes immediately claimable once unparked. Each refused row is logged as `outbox.publish.failed`. (ECHO-106)~~

~~Rows already confirmed in the same batch are always marked, whatever happened to the others. (ECHO-106)~~

- ~~**Parked rows are alerted on.** Each parked row is logged as the error `outbox.row.parked` with its ID, subject and failure count. The relay also counts parked rows in the metric `outbox.relay.rows_parked`, which Prometheus reads as `outbox_relay_rows_parked_total`, and the `OutboxRowParked` alert fires on any increase (grouped by `exported_job` and `deployment_environment`). The counter is recorded as 0 when the relay is created, because Prometheus cannot see an increase in a series whose first value it reads is already 1 (a standing SQL gauge in ECHO-122 closes the brief startup/scrape window and multi-replica gap). A parked row is sent again by hand, once its cause is fixed, by clearing `parked_at` and `publish_failures`. (ECHO-106)~~
- ~~**The relay restarts.** The PostgreSQL Service runs the relay under `supervise_outbox_relay`, which runs each relay task inside a Tokio `JoinSet` (so cancellation aborts the child cleanly) and starts a new one after `RELAY_FAILURE_WAIT` if it ever exits, panic included. Each restart is logged as the error `outbox.relay.restarted`, so publishing never stops silently. (ECHO-106)~~
- ~~**Shutdown needs no step of its own.** When the service stops, the relay stops wherever it is. A row published but not yet marked is claimed again after its claim runs out and dropped by JetStream as a duplicate, and a row not yet published is simply sent later. (ECHO-106)~~
- ~~**Order.** Rows are published in `id` order within a batch, but a retried row can arrive after newer ones. Consumers do not rely on order, since every event carries a version. (ECHO-106)~~
- Published rows older than the stream's retention are deleted by a daily job. (ECHO-116)
  - 300,000 published rows with 1.9 KB payloads take 344 MB.
  - Adding `claimed_until` to the index of unpublished rows does not make claiming faster, 14.2 against 14.3 ms behind 90,000 claimed rows.
- ~~**Waking the relay on commit.** The insert of the outbox rows calls `pg_notify`, which PostgreSQL delivers once per transaction and only if it commits. An idle relay waits for it through `PgListener` and then publishes everything that is waiting. It reads notifications the whole time, even while NATS is down, because PostgreSQL keeps unread ones and refuses commits that notify once its notification queue is full. It also looks for rows every `RELAY_POLL_INTERVAL`, since notifications are lost while its connection is down and an expired claim sends none. (ECHO-215)~~
- ~~**Notifying commits wait for each other.** PostgreSQL commits transactions that notify one at a time, so their rate is limited by how fast the disk confirms a commit. (ECHO-215)~~
- ~~**The relay connects to PostgreSQL directly.** PgBouncer's transaction mode does not support `LISTEN`, so the relay uses `DATABASE_DIRECT_URL`, as the migrations do. (ECHO-215)~~

### 3. The vector service reacts

The vector service runs one pull consumer per entity kind and reads the current state back for each notice. (ECHO-114)

```python
# Vector Service (Python) (ECHO-114)
async def consume_anime_events(jetstream: JetStreamContext, postgres: PostgresServiceStub) -> None:
    """Index works in Qdrant from anime.created, anime.updated and anime.deleted notices."""
    subscription = await jetstream.pull_subscribe_bind(
        durable="vector-anime-consumer", stream="ANIME_EVENTS"
    )
    while True:
        try:
            messages = await subscription.fetch(batch=EMBED_MAX_CONCURRENCY, timeout=5)
        except nats.errors.TimeoutError:
            continue
        await asyncio.gather(*(process_anime_notice(message, postgres) for message in messages))


async def process_anime_notice(message: Msg, postgres: PostgresServiceStub) -> None:
    """Index one notice, keeping its delivery alive while the embeddings run."""
    heartbeat = asyncio.create_task(report_progress(message, every_seconds=30))
    try:
        await handle_anime_notice(message, postgres)
        await message.ack()
    except DecodeError as error:
        logger.error(f"[{message.subject}] Unreadable notice, terminating: {error}")
        await message.term()
    except Exception as error:
        logger.error(f"[{message.subject}] Failed to index notice: {error}")
        await message.nak(delay=retry_delay_seconds(message.metadata.num_delivered))
    finally:
        heartbeat.cancel()
```

`handle_anime_notice` reads the subject first:

- `anime.created` and `anime.updated` read the work with `GetAnime`, which returns the work with its version, and write its point. (ECHO-114)
- `anime.deleted` reads the work back too, and turns the point into a tombstone only when `GetAnime` answers `NOT_FOUND`, which it does for a deleted or never-merged work. A forged or mistaken delete notice therefore changes nothing. Any notice whose read-back answers `NOT_FOUND` makes the tombstone the same way, with the notice's version. (ECHO-114)

The episode and character consumers work the same way with `GetEpisode` and `GetCharacter`. (ECHO-114)

- **Progress.** Embedding a work's text and images can take longer than a delivery's deadline. `report_progress` calls `message.in_progress()` every 30 seconds, which tells JetStream the work is still running and restarts the deadline. (ECHO-114)
- **Binding, not creating.** `pull_subscribe_bind` attaches to the consumer the service created at startup and fails if it is missing. `pull_subscribe` would quietly create one with default settings, without the backoff. (ECHO-114)
- **Failures.** A failed notice is nak'd with a growing delay. A bare `nak()` would redeliver it at once and use up `max_deliver` in seconds. (ECHO-114)
- **Notices that can never succeed** are terminated, not retried. A payload that is not a `CatalogueEvent` will fail on every delivery, so `term()` stops its delivery at once and JetStream sends a terminated advisory, which `ANIME_DLQ` keeps beside the max-delivery ones. NATS [recommends](https://docs.nats.io/learn/jetstream/acknowledgment) `term()` only when no later attempt can succeed, and a delayed nak otherwise. (ECHO-114)
- **Batch size.** A fetch takes as many notices as the service embeds at once (`EMBED_MAX_CONCURRENCY`), so no fetched notice waits in memory while its deadline runs. (ECHO-114)
- **Indexing apart from search.** The vector service runs as two roles of one image: search replicas, which run no consumers, and indexing replicas, which run the consumers and the comparison job. A seed load's flood of notices then never competes with searches for the models. (ECHO-114)
- **Version in Qdrant.** Each point's payload stores the version it was indexed from. The payload has no version today, so it is added with the consumers. (ECHO-114)
- **Conditional writes.** Every write uses Qdrant's [conditional update](https://qdrant.tech/documentation/manage-data/points/) (`update_filter`, from Qdrant 1.16; this repository runs 1.19.1): it applies only when the stored point's version is older than the one being written. Two replicas handling one entity in any order, or a slow embed finishing after a newer one, therefore end at the newest version. (ECHO-114)
- **Tombstones.** A delete does not remove the point. It removes the point's vectors, so search can no longer find it, and keeps a payload with `deleted` and the version. A slow update that read the entity before it was deleted then finds the tombstone's newer version and is refused, where it would otherwise insert the point again. Tombstones older than 8 days, longer than the stream keeps any notice, are purged by the comparison job. That Qdrant keeps a point with no vectors is confirmed when the consumers are built. (ECHO-114)
- **Reads skip tombstones.** Vector search cannot return a point without vectors, but `scroll` and `retrieve` in `libs/qdrant_db` read payloads and would. Every read therefore adds `must_not: deleted = true`, and `deleted` gets a payload index. (ECHO-114)
- **The three write paths are tested separately.** A conditional write on a missing point inserts it, which is what `created` needs. On an existing point with an older version, it updates. On a tombstone with a newer version, it is refused. (ECHO-114)
- **Embedding only what changed.** Most saves change only statistics, such as member counts, which the embedded text does not contain. Each point stores two hashes, each prefixed with the version of the model and of the text or image extraction that produced it: `text_embed_hash` over the embedded text, and `image_embed_hash` over the images. The consumer runs BGE-M3 only when the text hash differs, reads the images and runs OpenCLIP only when the image hash differs, and otherwise updates the payload alone. A model or extraction upgrade changes the prefix, so every point is re-embedded on its next write without a separate migration. (ECHO-114)
- **Images come from Echora's own storage.** The vector service reads the mirrored copies in `echora-media` with a read-only key and never downloads from a provider. `image_embed_hash` is computed over the SHA-256 keys of those copies, so an image is embedded again only when the picture itself changes, not when a provider changes its URL. (ECHO-257)
- **The comparison job.** A scheduled job in the vector service pages through `ListEntityVersions` and Qdrant side by side. It indexes every entity whose point is missing or holds a different version, older or newer, and tombstones every point whose entity is gone. It is how a missed delete, a dead-lettered notice or a database restore is repaired, and the same job rebuilds Qdrant from scratch. (ECHO-121)
  - Equal versions are not enough to skip a point. A tombstone of a visible entity is indexed again, and a live point of an entity that is no longer visible becomes a tombstone. (ECHO-121)
  - It also repairs a wrong adult flag, as described below. (ECHO-257)

#### Adult flags of episodes and characters

An episode is adult when its work is. A character is adult only when every visible work it appears in is adult, so a character from both kinds of work stays visible on safe pages. Both flags are worked out from the works, so a change to a work can change them while the versions of its episodes and characters stay the same.

- **One event per change.** The PostgreSQL Service sets `derived_flags_changed` on the anime event, in the transaction that makes the change. It is set when the work's adult flag changes, and always when a work is merged, deleted or restored. Episodes and characters get no events of their own for this. (ECHO-246)
- **What the vector service does with it.** Both steps run without the version check, since the versions did not change. They use the current state, so a repeated delivery gives the same result. (ECHO-257)
  1. It updates all episode points of the work with one filtered `set_payload` call.
  2. It asks the PostgreSQL Service for the current flag of each linked character and updates those points.
  - **Open point:** time this for a work with about 1,600 characters. Two grouped Qdrant calls, one for each flag value, may be enough. (ECHO-257)
- **Repair.** Each point stores a `derived_payload_hash`, whose recipe only the vector service knows. `ListEntityVersions` returns `is_nsfw` beside the version, so the comparison job finds and corrects a wrong flag even when the versions match. (ECHO-246, ECHO-257)

## Subjects

```
# ── ANIME_EVENTS (anime.> + episode.> + character.>) ─────────────────  (ECHO-90)
# Published by the PostgreSQL Service outbox relay only. All use CatalogueEvent.

anime.created        anime.updated        anime.deleted
episode.created      episode.updated      episode.deleted
character.created    character.updated    character.deleted

# ── NOTIFICATION_EVENTS (notification.>) ─────────────────────────────  (ECHO-90)
# Published by the PostgreSQL Service outbox relay only.

notification.episode.aired          # Episode tracking confirmed an episode aired
notification.anime.status.changed   # A work changed airing status
```

Each consumer filters on one entity's subjects, such as `anime.*`. Every subject under it carries the same `CatalogueEvent`, so a wildcard never mixes message types. (ECHO-114)

> [!note] Upcoming-episode reminders
> Reminders before an episode airs are not catalogue changes, so they do not go through the outbox. Who sends them is decided with the notification service. (P-ECHO-18)

## Consumer Configuration

### Pull consumers

Every consumer pulls. The service fetches a batch when it is ready, which gives it control over its own pace when a sweep saves thousands of entities at once. NATS remembers each durable consumer's position across restarts. (ECHO-114)

### Delivery deadline and backoff

> **Linear:** ECHO-114

A consumer's `BackOff` list **replaces** its `AckWait`. The first entry is the deadline of the first delivery, and each later entry is the deadline of the next one ([NATS consumer docs](https://github.com/nats-io/nats.docs/blob/master/nats-concepts/jetstream/consumers.md), [acknowledgements](https://docs.nats.io/learn/jetstream/acknowledgment)). A list starting at one second would redeliver a notice after one second, while it is still being embedded. So:

- **`BackOff[0]` is longer than the slowest normal processing**, and `in_progress()` keeps longer work alive.
- **A known failure is nak'd with a delay** that grows with the delivery count, since a nak ignores `BackOff`.

| Setting | Value |
|---|---|
| Consumer type | Pull, durable |
| Ack policy | Explicit |
| Batch size | `EMBED_MAX_CONCURRENCY` |
| Backoff | 2 min, 5 min, 15 min, 30 min (4 deadlines for 5 deliveries) |
| Progress | `in_progress()` every 30 s during indexing |
| Max deliver | 5 |
| Dead letters | Broker advisory into `ANIME_DLQ`, alert on every one |

### Streams and consumers

```
Stream: ANIME_EVENTS                    # (ECHO-90)
  Subjects:      anime.>, episode.>, character.>
  Storage:       File
  Retention:     7 days
  Dupe window:   10m   # longer than a claim, so a relay retry is dropped; see below

Consumer: vector-anime-consumer         # (ECHO-114)
  Filter:        anime.*
  Max deliver:   5
  Backoff:       [2m, 5m, 15m, 30m]

Consumer: vector-episode-consumer       # (ECHO-114)
  Filter:        episode.*
  Max deliver:   5
  Backoff:       [2m, 5m, 15m, 30m]

Consumer: vector-character-consumer     # (ECHO-114)
  Filter:        character.*
  Max deliver:   5
  Backoff:       [2m, 5m, 15m, 30m]

Stream: ANIME_DLQ                       # (ECHO-90)
  Subjects:      $JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES.ANIME_EVENTS.*
                 $JS.EVENT.ADVISORY.CONSUMER.MSG_TERMINATED.ANIME_EVENTS.*
  Storage:       File
  Retention:     30 days

Stream: NOTIFICATION_EVENTS             # (ECHO-90)
  Subjects:      notification.>
  Storage:       File
  Retention:     3 days
  Dupe window:   1h
  Allow msg TTL: true   # publishers set Nats-TTL so a late notification expires

Consumer of the users worker            # planned, notices of undone merges (ECHO-247)
  Filter:        open until the subject is defined (ECHO-243)

Consumer: notification-consumer         # planned, Notification Service (P-ECHO-18)
  Filter:        notification.>
  Max deliver:   3
  Backoff:       [30s, 2m, 5m]
```

~~**Dupe window.** JetStream keeps every `Nats-Msg-Id` of the window in memory, at about 140 bytes each, and [does not reliably return that memory](https://www.synadia.com/insights/checks/nats-large-deduplication-window.md). A seed load can send close to a million notices in a day, so a 24-hour window would hold over 100 MB for nothing. The window only needs to outlast the relay's own retry: a row is published again no sooner than its 30-second claim runs out, so 10 minutes covers a relay restart with room to spare. A copy that arrives after a longer outage is harmless, since consumers skip a notice whose version they already indexed. (ECHO-90)~~

Neither service waits for NATS to start, and both retry stream and consumer setup in the background until NATS answers.

- ~~The PostgreSQL Service creates the streams at startup and after every reconnect, and updates their settings when they differ, through `event_bus::ensure_streams`, which uses JetStream's own create-or-update request. The code is the only source of the settings, so the replica count comes from `NATS_STREAM_REPLICAS`. A malformed or blank `NATS_URL` stops the service at startup. (ECHO-90)~~
  - ~~The service keeps one NATS connection for its whole run. A NATS restart that lost the streams, such as one with a wiped volume, gets them back after the reconnect, without a service restart. A stream deleted while the connection stays up comes back only at the next reconnect, and `NatsEventStreamMissing` reports it meanwhile. (ECHO-90)~~
  - ~~Stream setup retries every 5 seconds until JetStream accepts every stream. A failure that can pass on its own, such as a timeout while NATS is unreachable, is logged as a warning. A refusal by JetStream, such as a stored stream with another storage type or more replicas than the servers can hold, is logged as an error (`JetStream refused stream …`), since it lasts until someone changes the stream on the server. (ECHO-90)~~
  - ~~`NATS_STREAM_REPLICAS` must be 1 to 5, the counts the NATS API allows, or the service stops at startup with an error naming the setting. A single server accepts only 1. (ECHO-90)~~
  - ~~Each connection change is logged as a structured event: a lost connection and each failed reconnect attempt as warnings, the reconnect as information. While NATS restarts, the NATS client also logs a few `expected INFO, got nothing` lines at error level; these carry the detail of each failed attempt and are kept on purpose. (ECHO-90)~~
- ~~The PostgreSQL Service serves reads and saves without NATS, since rows wait in the outbox. (ECHO-106)~~
- The vector service serves search without NATS, and creates its own durable consumers at startup with `nats-py`'s `add_consumer`. JetStream accepts a create whose settings match the existing consumer, so this is safe on every start. (ECHO-114)

## Error Handling

### Retries

```python
# Vector Service (Python), at startup (ECHO-114)
from nats.js.api import ConsumerConfig

await jetstream.add_consumer(
    "ANIME_EVENTS",
    ConsumerConfig(
        durable_name="vector-anime-consumer",
        filter_subject="anime.*",
        max_deliver=5,  # must be greater than the number of backoff entries
        # Replaces ack_wait: each entry, in seconds, is the deadline of one delivery
        backoff=[120, 300, 900, 1800],
    ),
)
```

Together the deliveries span about an hour, enough to ride out a restart of Qdrant or the PostgreSQL Service. (ECHO-114)

### Dead letters

> **Linear:** ECHO-121

After `max_deliver` attempts, the NATS server publishes an advisory to `$JS.EVENT.ADVISORY.CONSUMER.MAX_DELIVERIES.ANIME_EVENTS.<consumer>`. A notice a consumer terminates gets one on `$JS.EVENT.ADVISORY.CONSUMER.MSG_TERMINATED.ANIME_EVENTS.<consumer>`. JetStream has [no built-in dead-letter queue](https://docs.nats.io/learn/monitoring/advisories-and-events), and an advisory nobody is subscribed to is lost, so the `ANIME_DLQ` stream captures both. No application code copies the failed message anywhere.

- The original message stays in `ANIME_EVENTS` at its sequence number, which the advisory names in `stream_seq`.
- `ANIME_DLQ` keeps advisories 30 days, longer than the 7 days of `ANIME_EVENTS`, so the advisory outlives the message. Inspect a failure within 7 days, or rely on the next notice for the same entity.
- A missed notice is never lost data. The entity is current in PostgreSQL, and the next notice or the comparison job brings Qdrant up to date.

```bash
# Read the failed message named by an advisory
docker exec echora-dev-nats-box nats stream get ANIME_EVENTS 12345
```

The `dlq-alert-consumer` pulls from `ANIME_DLQ` and sends an alert with the consumer name, `stream_seq` and delivery count for every advisory. Start by alerting on every one, and batch the alerts only if they become noise.

## Monitoring

> **Linear:** ECHO-122

~~NATS serves its numbers as JSON on the monitoring port, which Prometheus cannot read. [`prometheus-nats-exporter`](https://docs.nats.io/learn/monitoring/prometheus-and-dashboards) 0.20.3 runs beside the server, reads port 8222 and serves Prometheus metrics on port 7777, such as `nats_consumer_num_pending` for consumer lag and `nats_consumer_num_redelivered`. Prometheus scrapes it as the `nats` job, and Grafana charts it with the "NATS JetStream" and "NATS Servers" dashboards NATS publishes with the exporter. In dev it starts with `docker-compose.obs-link.yml`. (ECHO-90)~~

```bash
prometheus-nats-exporter -varz -connz -jsz=all -healthz_js_enabled_only -prefix nats -port 7777 http://localhost:8222

curl http://localhost:8222/jsz                                # JetStream, as JSON
docker exec echora-dev-nats-box nats stream info ANIME_EVENTS     # stream
docker exec echora-dev-nats-box nats consumer report ANIME_EVENTS # consumer lag
```

| Metric | Alert when |
|--------|-----------|
| Failed workflow runs (Temporal metrics) | Any refresh, tracker or sweep that fails |
| Wait in a provider queue | Tasks waiting longer than a day, a sign of a ban or a rate set too low |
| A provider marked blocked | Any |
| ~~Parked outbox rows~~ | ~~Any, as `OutboxRowParked` (ECHO-106)~~ |
| Age of the oldest pending notice | Over an hour. A count of pending messages rises on every sweep and says nothing; age shows a consumer falling behind |
| Unpublished outbox rows | Oldest row older than 5 minutes |
| ~~Dead-letter advisories~~ | ~~Any, as `AnimeEventDeadLettered` (ECHO-90)~~ |
| ~~Event streams~~ | ~~Any of the three missing for 5 minutes while JetStream is healthy, as `NatsEventStreamMissing` (ECHO-90)~~ |
| ~~JetStream health~~ | ~~`/healthz?js-enabled-only=true` not answering `ok` for 2 minutes, as `NatsJetStreamUnhealthy` (ECHO-90)~~ |
| Ack time | Over 5 s |

## Local Development

~~The dev compose runs NATS and `nats-box`, and `postgres-service` gets `NATS_URL=nats://nats:4222`. The production compose runs the same single NATS node. (ECHO-90)~~

```yaml
# docker/docker-compose.dev.yml (ECHO-90)
nats:
  image: nats:2.15.3-alpine
  container_name: echora-dev-nats
  command: ["-js", "-m", "8222", "-sd", "/data"]
  ports:
    - "4222:4222"   # clients
    - "8222:8222"   # monitoring
  volumes:
    - nats-data:/data
  healthcheck:
    test: ["CMD", "wget", "-q", "--spider", "http://localhost:8222/healthz?js-enabled-only=true"]

nats-box:
  image: natsio/nats-box:0.20.2
  container_name: echora-dev-nats-box
  command: ["tail", "-f", "/dev/null"]
  environment:
    - NATS_URL=nats://nats:4222
  depends_on:
    nats:
      condition: service_healthy
```

```bash
docker compose -f docker/docker-compose.dev.yml up -d nats nats-box
curl "http://localhost:8222/healthz?js-enabled-only=true"   # also checks JetStream
docker exec -it echora-dev-nats-box nats stream ls
docker exec -it echora-dev-nats-box nats sub "anime.>"   # watch notices as they are sent
```

## Production

> **Linear:** P-ECHO-21

**NATS starts as one server** with a persistent volume and `NATS_STREAM_REPLICAS=1`. The cluster has two CPU nodes at launch, and three NATS servers on two nodes would lose their majority whenever the node holding two of them fails. If the server is down, new notices wait in the outbox and search results are only updated later. It becomes a cluster of three, with `NATS_STREAM_REPLICAS=3`, once there are at least three CPU nodes. (ECHO-265, ECHO-272)

**Qdrant is copied to object storage every day**, which brings it back in under 15 minutes. The comparison job then catches up on what changed since the copy. Without a copy, the same job rebuilds everything from PostgreSQL in about 2 to 4 hours. See [[platform_infrastructure|Platform Infrastructure]] §12. (ECHO-307, ECHO-121)

> [!warning] Checklist
> - [ ] TLS on NATS connections
> - [ ] One NATS account per service; only the PostgreSQL Service may publish `anime.>`, `episode.>`, `character.>` and `notification.>`. The vector service, and later the users worker, may only read `ANIME_EVENTS`
> - [ ] Mutual TLS between services, with each server's interceptor allowing each caller only its methods (see [[postgres_integration_architecture_decision#Security|PostgreSQL Service]])
> - [ ] One NATS server with a persistent volume, and `NATS_STREAM_REPLICAS=1`
> - [x] `ANIME_EVENTS` dupe window set to 10 minutes
> - [ ] `prometheus-nats-exporter` runs beside every NATS server
> - [ ] With three servers, streams are replicated 3 times (`NATS_STREAM_REPLICAS=3`), and each node's health check also asks `/healthz?js-meta-only=true`, since `js-enabled-only` passes on a node of a cluster that lost quorum ([NATS docs](https://docs.nats.io/learn/monitoring/prometheus-and-dashboards))
> - [ ] `ANIME_DLQ` exists with 30-day retention, and `dlq-alert-consumer` is connected to alerting
> - [x] Every publish sets `Nats-Msg-Id` and `Nats-Expected-Stream`
> - [x] `NOTIFICATION_EVENTS` allows message TTL, and every notification sets `Nats-TTL`
> - [ ] The oldest unpublished outbox row is monitored
> - [ ] Structured logs carry the entity ID and outbox row ID

The cluster of three, for later:

```yaml
# Three-node cluster
services:
  nats-1:
    image: nats:2.15.3-alpine
    command: ["-js", "-sd", "/data", "-cluster_name", "echora", "-cluster", "nats://0.0.0.0:6222",
              "-routes", "nats://nats-2:6222,nats://nats-3:6222"]
  nats-2:
    image: nats:2.15.3-alpine
    command: ["-js", "-sd", "/data", "-cluster_name", "echora", "-cluster", "nats://0.0.0.0:6222",
              "-routes", "nats://nats-1:6222,nats://nats-3:6222"]
  nats-3:
    image: nats:2.15.3-alpine
    command: ["-js", "-sd", "/data", "-cluster_name", "echora", "-cluster", "nats://0.0.0.0:6222",
              "-routes", "nats://nats-1:6222,nats://nats-2:6222"]
```

## Related Documentation

- [[update_service|Update Service]] — The Temporal workflows that save works, episodes and characters
- [[event_schema_specification|Event Schema Specification]] — Event and gRPC message definitions
- [[Database Schema|Database Schema]] — Tables, including the outbox
- [[postgres_integration_architecture_decision|PostgreSQL Architecture]] — The PostgreSQL Service
- [[vector_service|Vector Service]] — Search and the Qdrant payload
- [NATS JetStream](https://docs.nats.io/nats-concepts/jetstream)
- [Transactional outbox](https://microservices.io/patterns/data/transactional-outbox.html)
- [async-nats](https://docs.rs/async-nats/) and [nats-py](https://github.com/nats-io/nats.py)

---

**Status**: Planned | **Last Updated**: 2026-12-29
