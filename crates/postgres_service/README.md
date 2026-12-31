# `postgres_service`

The PostgreSQL Service, the only program that talks to the catalogue database. Other services call it over gRPC. It turns each request's protobuf messages into `postgres_db` inputs, and the outcomes back into responses.

## Methods

The service is defined in `protos/postgres_service/v1/postgres_service.proto`.

| Method | What it does |
| --- | --- |
| `StorePage` | Stores one fetch of a provider page, and reports whether the page changed |
| `LoadAnime` | Returns a work's pages, corrections, known episodes and version, for its merge |
| `SaveAnime` | Saves a merged work, creates the episodes it newly lists, and returns their IDs; a work whose `id` differs from the request's is refused |
| `LoadEpisode` | Returns an episode's source pages, list entries, corrections and version |
| `SaveEpisode` | Saves a merged episode |
| `MarkEpisodeAired` | Writes the episode's aired notification once |
| `LoadCharacter` | Returns a character's source pages, corrections and version |
| `SaveCharacter` | Saves a merged character, with the works its `animeography` names, each by its work page |
| `FindEntitiesByPages` | Batch-looks up undeleted anime, episode and character owners of provider pages with their roles and versions |
| `ListAnimeSourcePages` | Lists every source page of up to 1,000 undeleted works, so the seed load sees the pages a release no longer lists |
| `CreateAnime`, `RelinkPages`, `DeleteAnime` | Creates unmerged works with UUIDv7 IDs and page links, links, moves or renames pages of works, and soft-deletes works (cascading to child episodes) with optimistic version checking and idempotent retries |
| `LoadRefreshState`, `RecordRefresh` | Loads where a refresh starts (an entity's linked pages with their fetch state, its merge version, its version and whether a merge is requested), and records refresh outcomes with the version the refresh loaded, clearing a merge request a refresh with nothing to merge could not serve |
| `ListDueEntities` | Pages through one entity type's due entities: works, episodes and characters of ongoing and upcoming works |
| `ListUpcomingEpisodes`, `GetEpisodeAiring`, `ListRequestedMerges`, `ListDuePages` | Lists upcoming episodes, reads one episode's airing state, lists pending merges, and lists one provider's due source pages for the budgeted fetcher |
| `GetAnime`, `GetEpisode`, `ListEpisodes`, `GetCharacter`, `ListEntityVersions` | Reads visible entities (`VisibleAnime`, `VisibleEpisode`, `VisibleCharacter`: merged and undeleted, with `version` and `next_refresh_at`), and pages entity versions |
| `DecideApproval` | Records a reviewer's decision on an open `dead_page` approval request, applies it, and returns the entities to merge again |

Every paged list takes a `page_size` from 1 to 1,000, and `ListRequestedMerges` a `limit` in the same range. Each save refuses an entity whose `id` is set and differs from the request's.

The server also answers `grpc.health.v1.Health`, for the name `postgres_service.v1.PostgresService` and for the empty name, which stands for the whole server. Both report `SERVING` while the service runs. When it stops, clients watching either name get `NOT_SERVING` and their watch ends, since an open watch would keep the service from stopping.

## Mapping

- Every proto message is taken apart with each field named and no `..`, and every enum value has its own arm with no `_`. A field or value added to the proto fails the build until the mapping handles it.
- An enum number this build does not know is refused with `INVALID_ARGUMENT`.
- `SaveAnime`, `SaveEpisode` and `SaveCharacter` hash the named fields of the merged record, and a save whose hash matches the stored one changes nothing. `record_hash.rs` holds the encoding, through the `udigest` crate, and each mapping module lists which fields of its messages count. Protobuf bytes are never hashed. The AI-only fields are left out, and so are a character's `roles` and `anime_ids`, since they are read through the works its pages name. A change to how a field is written, or to which fields count, needs a higher format number in that module, and every record is then saved once more.
- `SaveAnime` stores each provider's related links from `relation_claims`, with the URL and title the claim carries for the target page. It refuses an `anime.related_anime` that is not empty, since `GetAnime` builds that list from the stored links, grouped by the work holding each page with one type per work.
- The three saves also take `page_sources`, the URL and title the merge chose for each page the entity holds as a source. Each URL is parsed here, and a malformed one is refused with `INVALID_ARGUMENT`; an empty URL or title means it is not known, and the stored one is kept. Each is stored on its page (`provider_page.source` and `title`), only where it changed, on both the changed and the unchanged path, since neither is part of the record hash. `SaveAnime` also records each partial-source page's URL from `Anime.partial_sources`, while the page has none.
- An `animeography` work and an episode character are each turned from their URL into a `PageSource`: the page key the URL names, validated, with the URL and the entry's title or name. A URL that names no valid page is left out. A relation claim gives its target's page key directly. A claim whose target address is not valid is left out of the save and of the record hash, with a warning that starts with `left out a` and names the work and the address. An invalid address among the entity's own pages refuses the save. The database joins the page to `anime_source` or `character_source`, so an entity stored later still reaches it, and the save stores the URL and title on the page while none is stored.
- `SaveCharacter` turns each `mangaography` entry into the source material identifiers its URLs name, each with the entry's title. The database records each identifier's page with its URL and title and no source material, until a work's save relating it attaches it.
- `SaveEpisode` refuses an `episode_number` other than the one the work's episode list assigned, which `LoadEpisode` returns.
- Enum fields are stored as their lookup text (`TV SPECIAL`, `PG-13 - Teens 13 or older`), which differs from the proto value names. The enums of [`echora_domain`](../echora_domain/README.md) hold one text per value, used by both the saves and the reads, so the two directions cannot drift. Their conversions to and from the proto enums are complete `match`es, so a value added to the proto fails the build until its enum lists it. A save refuses an unspecified type, status, season, source material or character role, stores an unspecified rating as `UNKNOWN`, and leaves out an unspecified company role; a read returns `DATA_LOSS` for stored text that no value has. Both errors name the refused value and the accepted ones, and add the request field or the stored entity.
- A page key's address is lowercased, as work matching builds page keys, so a slug written with capitals names the same stored page. Character page URLs are read in the singular (`/character/`) and in the plural (`/characters/`, as Kitsu and Anime-Planet write them).
- `StorePage` refuses a page marked dead. Only an approval through `DecideApproval`, or the provider's two "not found" answers once its review is off, mark a page dead.

## Status Codes

`map_db_error` turns every library error into a status in one place:

| Library error | Status | Retried |
| --- | --- | --- |
| Version conflict | `ABORTED` | Yes, after a fresh load |
| Not found | `NOT_FOUND` | No |
| Invalid argument, foreign-key violation | `INVALID_ARGUMENT` | No |
| Unique or exclusion violation, a delete that other rows refuse, precondition failed | `FAILED_PRECONDITION` | No |
| Corrupt stored data | `DATA_LOSS` | No |
| Database unavailable: no free connection, a lost connection, the connection limit, a connection PgBouncer closed, a shutdown, a lock timeout or a deadlock | `UNAVAILABLE` | Yes |
| Statement timeout | `DEADLINE_EXCEEDED` | Yes |
| Anything else, such as a missing required value | `INTERNAL` | Yes |

A caller's own mistake keeps the error's message, without a backtrace. Corrupt stored data keeps it too, since the message names the entity and field to repair, and the service logs it once, as `postgres_service.stored_data.corrupt`. The request was correct and the same row fails again, so it is neither `INVALID_ARGUMENT` nor retried.

The other failures are the service's own. The caller gets a message without PostgreSQL's text, and the service logs the real error once:

- `UNAVAILABLE` names the cause, such as `no database connection became free in time`. It is logged as `postgres_service.database.unavailable`, so an alert can tell an outage from a bug. Behind PgBouncer, a wrong database password returns `UNAVAILABLE` too after the first failure, since PgBouncer then answers with its own `08P01` for every kind of failed login. The logged text names the real reason.
- `DEADLINE_EXCEEDED` says the query was canceled, and is logged as `postgres_service.statement.canceled`. It is not `UNAVAILABLE`, since a slow query repeated at once is likely to be as slow.
- `INTERNAL` only says `internal database error`, since it is a fault in the service. It is logged as `postgres_service.database.failed`.

## Time Limits

A blocked or slow request ends at a known limit and gives its connection back. Each limit leaves room for the ones above it, and the last ends before the caller gives up.

| Limit | Value | What happens | Why this value |
| --- | --- | --- | --- |
| Lock wait (`lock_timeout`) | 5 s | PostgreSQL cancels the statement, `UNAVAILABLE` | Saves hold their locks for well under a second, so a longer wait means the holder is stuck. It ends before the statement limit, so the logged error names the lock |
| Free connection (`acquire_timeout`) | 5 s | The request fails, `UNAVAILABLE` | A pool that stays full is held by slow or blocked statements, so the caller fails early and tries again later |
| Statement (`statement_timeout`) | 10 s | PostgreSQL cancels the statement, `DEADLINE_EXCEEDED` | Far above any statement of the largest work's save, and low enough to free a connection soon |
| Request (`Server::timeout`) | 20 s | The request is dropped and its transaction rolled back, `CANCELLED` | Leaves room for a connection wait and a full statement. The Update Service gives up on its shortest calls after 30 s |

Neither PostgreSQL nor `sqlx` runs a canceled statement again. The caller does, since a save is one transaction and has to run from its start. The Update Service retries all three statuses. A caller that sends a shorter `grpc-timeout` gets its own limit instead of the 20 seconds. PostgreSQL does not notice that a request was dropped, so a statement still running keeps its connection until it finishes or reaches its own limit.

`postgres_db::connect_pool` sets the first three on every connection, and `src/main.rs` sets the request limit. A build fails when a changed value breaks their order.

Requests share 10 connections, and the outbox relay has two of its own, so blocked requests never stop events from being published. One of the two listens for new events and stays open. `statement_timeout` does not end it, since a session that waits for notifications runs no statement.

Migrations run on a connection that turns both PostgreSQL limits off, whatever the role or database sets, since building an index can take minutes and a second service starting at the same time waits for the first. A migration that changes a table in use sets its own `lock_timeout`, so it does not hold up every other query while it waits.

## Traces

Every call of the PostgreSQL Service gets a span named after its method, such as `postgres_service.v1.PostgresService/LoadAnime`, built by `build_request_span` in `src/request_span.rs`. A request with a `traceparent` header joins the caller's trace, and any other request starts its own. Everything logged during the call is attached to its span, so a failed call shows the real database error in Grafana. Health checks get no span.

The span is kept at every `LOG_LEVEL`. A quieter level only leaves out the quieter events logged inside it.

## Messages

Methods that carry page bodies accept and send messages up to 64 MiB, compressed with gzip. Only a larger message gets `RESOURCE_EXHAUSTED`. A stored body that decompresses to more than 64 MiB counts as corrupt stored data. The largest message seen is recorded as the `postgres_service.grpc.max_message_bytes` metric.

## Outbox Relay

The saves store each event as `ProtoEventEncoder` (`src/event_encoder.rs`) encodes it, in the transaction of the change it reports. `src/outbox_relay.rs` publishes these outbox rows to NATS JetStream, in a background task started at startup. It never holds a database transaction open while NATS answers:

1. **Claim.** Up to 100 unpublished rows are claimed for 30 seconds in one statement (`claim_outbox_rows`). Several relays can run at once without taking the same row.
2. **Publish.** Every claimed row is sent, then the relay waits for JetStream to answer them all together.
3. **Mark.** Confirmed rows are marked published in one statement, whatever happened to the rest of the batch.

An idle relay waits for PostgreSQL to tell it that new rows were committed (`pg_notify` in the insert, `LISTEN` in the relay). It also looks for rows every 10 seconds, because a notification sent while its connection is down is lost, and because a claim that runs out sends none. When the connection is cut, the relay connects again and looks for rows at once. It reads notifications the whole time, even while NATS is down, because PostgreSQL keeps unread ones and refuses saves once its notification queue is full.

Each message carries the row ID as `Nats-Msg-Id`, so JetStream drops a row published twice, and the stream `EventStream::for_subject` names for its subject as `Nats-Expected-Stream`. A notification also carries the 24-hour `Nats-TTL` of `NOTIFICATION_EVENTS`, and a row with a stored `traceparent` sends it as a header.

A row NATS did not confirm is handled by why:

- **NATS unavailable** (a timeout, a lost connection, too many unconfirmed publishes, or no stream yet for a known subject after a NATS restart). The row's claim is released and it is sent again after the 5-second pause. It does not count as a failure, so an outage never parks rows.
- **Row refused** (JetStream refused it, it is larger than the server accepts, or no stream holds its subject). Its `publish_failures` goes up and it is tried again at the first look for rows after its claim runs out. After 10 refusals it is parked.

Parked rows stay in the table until someone fixes the cause and clears `parked_at` and `publish_failures`. Each is logged as an error and counted in `outbox.relay.rows_parked` (`outbox_relay_rows_parked_total` in Prometheus), which the relay records as 0 when it starts so the `OutboxRowParked` alert sees the first park after a restart.

The relay runs under `supervise_outbox_relay`, which starts it again 5 seconds after it exits, panic included. When the service stops, the relay stops wherever it is. A row published but not yet marked is claimed again after its claim and dropped by JetStream as a duplicate.

| Log event | Level | When |
| --- | --- | --- |
| `outbox.publish.failed` | Warning | A row was refused, with the reason JetStream or the relay gave |
| `outbox.relay.failed` | Warning | A batch failed: a database statement, or NATS unavailable for some rows, with how many and the first failure |
| `outbox.listener.failed` | Warning | The relay cannot listen for new rows. It keeps finding them every 10 seconds and tries to listen again |
| `outbox.row.parked` | Error | A row reached 10 refusals and was parked |
| `outbox.relay.restarted` | Error | The relay task exited or panicked, and restarts after 5 seconds |

## Configuration

`DATABASE_URL` is required.

`DATABASE_DIRECT_URL` is the address the migrations and the outbox relay use, and it defaults to `DATABASE_URL`. Set it to PostgreSQL's own address when `DATABASE_URL` points to PgBouncer in transaction mode, which supports neither the session lock migrations hold nor `LISTEN` ([PgBouncer features](https://www.pgbouncer.org/features.html)). Without it, the relay finds events only every 10 seconds, and no error says so. Each replica opens 2 connections to this address.

The service also reads the shared settings described in [`common`](../common/README.md), such as `POSTGRES_SERVICE_HOST`, `POSTGRES_SERVICE_PORT`, `NATS_URL`, `LOG_LEVEL` and the `OTEL_*` switches.

At startup the service connects to NATS through [`event_bus`](../event_bus/README.md) and keeps that connection for its whole run. After every successful connect it sets up the `ANIME_EVENTS`, `ANIME_DLQ` and `NOTIFICATION_EVENTS` streams with `NATS_STREAM_REPLICAS` copies, retrying every 5 seconds until JetStream accepts them, so reads and saves never wait for NATS and a NATS restart gets its streams back. Saved events wait in the outbox until the relay can publish them. A malformed or blank `NATS_URL`, or a replica count outside 1 to 5, stops the service at startup.

`DEAD_PAGE_REVIEW_<PROVIDER>`, such as `DEAD_PAGE_REVIEW_MAL`, turns off the review of missing pages for one provider when set to `0`, `false` or `no`. That provider's pages are then marked dead directly after two "not found" answers a day apart. Review is on for every provider by default.

At startup the service applies any missing migrations, opens its connections, and starts serving. While PostgreSQL refuses connections, it waits up to 30 seconds for it. It stops cleanly on `SIGINT` or `SIGTERM`, finishing the requests in progress.

## Running

```bash
# Locally, against the dev PostgreSQL
set -a; source .env; set +a
cargo run -p postgres_service

# In Docker, with the rest of the dev stack
docker compose -f docker/docker-compose.dev.yml up -d --build postgres-service
docker exec echora-dev-postgres-service grpc_health_probe -addr=localhost:8004
```

## Docker Images

- `Dockerfile.dev` builds the image the dev compose file uses.
- `Dockerfile.prd` builds for the production servers' CPU (`x86-64-v3`).
- Both images are multi-stage, run as a non-root user, and check their health with `grpc_health_probe`. Both build offline from the prepared queries in `.sqlx/`.

Pants builds the production image:

```bash
./pants package crates/postgres_service:postgres-service-image
```

## Layout

- `src/main.rs` starts the server and waits for a stop signal.
- `src/lib.rs` exports what `src/main.rs` and the tests in `tests/` use.
- `src/request_span.rs` builds the span that covers one call.
- `src/service.rs` holds the gRPC handlers, the status mapping and the dead-page review setting.
- `src/anime_links_mapping.rs`, `src/anime_mapping.rs`, `src/anime_relations_mapping.rs`, `src/anime_schedule_and_stats_mapping.rs`, `src/episode_mapping.rs` and `src/character_mapping.rs` turn proto messages into `postgres_db` inputs.
- `src/read_mapping.rs` turns stored entities back into proto messages for the reads.
- `src/record_hash.rs` hashes the named fields of a merged record, which shows whether a save changes anything.
- `src/event_encoder.rs` gives each event a save reports its protobuf message and its NATS subject.
- `src/outbox_relay.rs` publishes the outbox rows to NATS and restarts itself if it exits.
- `tests/anime.rs`, `tests/episode.rs`, `tests/character.rs`, `tests/provider_page.rs`, `tests/anime_links.rs` and `tests/scheduling.rs` call the methods of each area.
- `tests/stored_events.rs` checks the outbox events the methods store.
- `tests/database_failures.rs` checks the answers for unreadable stored data and an unreachable database.
- `tests/support/mod.rs` holds the builders those tests share.
- `tests/server.rs` starts the built binary and checks how it starts, stops, and ends blocked and unfinished requests.

## Tests

The handler tests call each method against a fresh database. A test belongs in `tests/` unless it needs a private item, and then it stays beside the code it checks. The server tests need `DATABASE_URL` too. The relay tests, the server tests and the end-to-end test in `tests/anime_links.rs` also need a NATS server with JetStream in `NATS_TEST_URL`, apart from the dev NATS, since the server tests delete the streams (see [`event_bus`](../event_bus/README.md#tests)).

```bash
NATS_TEST_URL=nats://127.0.0.1:4223 cargo test -p postgres_service
cargo clippy -p postgres_service --all-targets -- -D warnings
```

See [the crates README](../README.md) for the setup and the checks every crate shares.
