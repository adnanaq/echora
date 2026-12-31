---
title: PostgreSQL Service
date: 2026-12-29
tags:
  - architecture
  - postgresql
  - rust
  - decision
status: planned
related:
  - "[[Database Schema]]"
  - "[[event_driven_architecture]]"
  - "[[event_schema_specification]]"
  - "[[update_service]]"
---

# PostgreSQL Service

## Decision

The catalogue database is owned by one service, the **PostgreSQL Service**, written in Rust and kept in this repository. No other service connects to the database. Every read and write goes through its gRPC API, the same way the vector service is the only way into Qdrant.

- **One owner per store.** The schema, migrations and queries live in one place, so no other service mirrors a table and no two services write the same rows.
- **Same repository.** The service sits beside the Python services and the Rust update service, and builds its gRPC code from the same `protos/` folder, so a proto change and both of its sides land in one PR.
- **Rust.** `sqlx` checks every query against the real schema at build time, so a model field without a column fails the build instead of a request.

## What the Service Does

- ~~**Stores every provider page losslessly**, with its responses as received and its fetch time. Nothing mapped is stored. (ECHO-97)~~
- **Stores works, episodes and characters.**
  - ~~A work's source and partial-source pages, its merged record and its approved per-field corrections. (ECHO-98)~~
  - ~~Episodes, with their pages and merged records. (ECHO-103)~~
  - ~~Characters, with their pages and merged records. (ECHO-104)~~
- **Writes events through an outbox.** See [[event_driven_architecture|Event-Driven Architecture]].
  - ~~A change and its outbox row commit in one transaction. (ECHO-98)~~
  - ~~A relay task in the same process publishes the rows to NATS, and parked rows raise an alert. (ECHO-106)~~
- ~~**Answers reads** for the vector service, the backend and the update service's sweep. (ECHO-108)~~

## What the Service Does Not Do

- **It never calls another service.** Temporal workflows call it, and call the enrichment service between its steps. See [[update_service|Update Service]]. (~~ECHO-111~~)
- ~~**It holds no enrichment rules.** Merging pages and applying corrections happen in `EnrichmentService.MergeAnime`. The service stores the result. (ECHO-105)~~
- **It does not decide what is risky.** A change that needs review is sent to the approval queue by the workflow that found it, once "risky" is defined. The service only stores the queue. (P-ECHO-15)
- **It does not hold user accounts or lists.** Those belong to the planned users service and its own database. (P-ECHO-17)

## API

The service exposes gRPC only. The methods are listed in [[event_schema_specification#PostgresService|Event Schema Specification]].

| Caller | Methods | Purpose |
|---|---|---|
| ~~Update Service activities (Temporal)~~ | ~~`StorePage`~~ | ~~Store each fetched page (ECHO-97)~~ |
| ~~Update Service activities (Temporal)~~ | ~~`LoadAnime`, `SaveAnime`~~ | ~~Load, merge and save a work (ECHO-98)~~ |
| ~~Update Service activities (Temporal)~~ | ~~`ListDueEntities`~~ | ~~Find the works, episodes and characters the sweep refreshes (ECHO-108) (ECHO-176)~~ |
| ~~Vector Service~~ | ~~`GetAnime`, `GetEpisode`, `GetCharacter`, `ListEntityVersions`~~ | ~~Read the current state after an event, and compare Qdrant with PostgreSQL (ECHO-108)~~ |
| Backend | The reads under [[#Public Read API, Typeahead, Redirects & Schema Contracts]] | Serve the pages the frontend shows (ECHO-244, ECHO-246, ECHO-284) |
| Backend | Knowledge graph reads (`FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities`) | Franchise pages, related works, a studio's other works (P-ECHO-22) |
| Agent Service | `SavePagePairJudgments`, `ListPagePairJudgments` | Keep and read Jev's answers about page pairs for review answer suggestions, see [[agent_service#Review Answer Suggestions\|Agent Service]] (ECHO-169) |
| Review Page (planned) | Review, approval and correction methods | Let a reviewer decide open requests (P-ECHO-15) |
| Users Service (planned) | `ListAnimeByIds`, `GetAnimeRedirect`, `FindEntitiesByPages`, all read only | Show the works on a list, follow merged works, and match an imported list to works (P-ECHO-17) |
| Agent Service (planned) | The same knowledge graph reads | Answer questions that follow links between works (P-ECHO-22) |

The frontend talks only to the backend (GraphQL), and the backend calls this service over gRPC. (P-ECHO-16)

### Writes are safe to repeat

Temporal retries failed activities, and NATS delivers events at least once, so every write accepts being called twice:

- ~~`StorePage` ignores a fetch older than the stored `fetched_at` of the same page. (ECHO-97)~~
- ~~When `StorePage` changes a stored page (`has_changed`), it bumps `version` and sets `merge_requested_at` on any linked `source` work so stale in-flight merges fail the version check and trigger a re-merge. (ECHO-98)~~
- ~~`SaveAnime` writes nothing, and sends nothing, when the work did not change. (ECHO-98)~~
- Every other write is safe to repeat.
  - ~~Pages are upserted on their page key. (ECHO-97)~~
  - ~~Entities are written by the ID the merge assigned, and detail rows are replaced per entity. (ECHO-98)~~

### Read time limits

A read a visitor waits for gets its own time limit in the database, so a slow query is stopped before the caller gives up. `begin_timed_snapshot_transaction(pool, timeout)` opens the usual read snapshot and sets `statement_timeout` for that transaction only. (ECHO-241)

| Reads | Limit |
|---|---|
| Detail, redirect, lists by ID, a work's episodes and characters, typeahead, company lookup | 200 ms, to be checked in staging |
| Browse, filter facets, airing schedule | 450 ms |
| Knowledge graph | 2 seconds |

- Background callers, such as the comparison job, keep `begin_snapshot_transaction` with the limits every connection has. (ECHO-241)
- A read stopped by its limit answers `DEADLINE_EXCEEDED`, and one that got no connection in time answers `UNAVAILABLE`. (ECHO-241)

**Reads from a replica (later).** At launch every read goes to the primary database. Once a read replica exists, browse, list, typeahead and graph reads may use it. Every `Get*` method, `GetAnimeRedirect` among them, and `ListEntityVersions` always read the primary, so a caller never sees a state older than the event it is handling. (ECHO-273)

### Knowledge graph

> **Linear:** P-ECHO-22

Works, characters, companies and source material, and the typed links between them, form a knowledge graph in `graph_edge`. The service answers graph questions with fixed, parameterized recursive SQL, so callers never send SQL. The graph does not depend on any one caller: the backend reads it for pages, and the Agent Service will read it the same way.

- **Fixed reads.** `neighbors` (one hop), `k_hop` (several hops), `path` (how two nodes connect) and `compare` (what two nodes share), for any node type.
- **One edge vocabulary.** The `graph_edge_shape` list, which also says which node types each edge joins: work relations, `FEATURES` and `APPEARS_IN` for characters, company roles, and `ADAPTED_FROM` for source material. Nothing is derived at query time.
- **Node filters.** Work type, year, status, and genre, tag or theme names narrow the results. Genres, tags and themes are filters, not nodes.
- **Hard limits on the server.** At most 5 hops, 50 results and 50 neighbours per hop, a 2-second statement timeout set with `SET LOCAL` inside each read's own transaction, and PostgreSQL's own cycle handling, a recursive `UNION` or the `CYCLE` clause.
- **Empty is a valid answer.** No path between two nodes is a result, not an error.

Nodes, edges, provenance, franchises and the SQL for each read are in [[Database Schema#Knowledge Graph|Database Schema]].

## Tech Stack

| Concern | Crate |
|---|---|
| ~~Database access and migrations~~ | ~~`sqlx` (Postgres, compile-time checked queries, `sqlx migrate`) (ECHO-93)~~ |
| ~~gRPC server and generated code~~ | ~~`tonic` and `prost` (ECHO-97)~~ |
| ~~Async runtime~~ | ~~`tokio` (ECHO-87)~~ |
| ~~NATS~~ | ~~`async-nats`, through the shared `event_bus` crate (ECHO-90)~~; ~~the relay publishes with it (ECHO-106)~~ |
| ~~Errors in libraries~~ | ~~Error structs with a private kind, `is_…` methods such as `is_version_conflict()`, and `From` conversions so `?` works (ECHO-87)~~ |
| ~~Errors in apps~~ | ~~`anyhow`, and `postgres_service` turns library errors into gRPC statuses in one function (ECHO-97)~~ |
| ~~Logs and traces~~ | ~~`tracing` with named events (`outbox.publish.failed`) and message templates, exported through OpenTelemetry like the other services (ECHO-87)~~ |
| ~~Allocator of the PostgreSQL Service~~ | ~~`mimalloc` (ECHO-97)~~ |
| ~~Allocator of the Update Service~~ | ~~`mimalloc` (ECHO-95)~~ |
| ~~Generated gRPC code~~ | ~~`tonic-prost-build`, once for every crate, in `crates/echora_protos` (ECHO-97)~~ |

~~Rust code follows the Microsoft Pragmatic Rust Guidelines, through the `ms-rust` skill. (ECHO-87)~~

~~`sqlx` is chosen over Diesel because the service is mostly hand-written SQL, including recursive queries, and `sqlx` checks plain SQL without a query DSL. Crate versions are pinned in `Cargo.lock` when the crate is created. (ECHO-93)~~

## Repository Layout

~~The Rust code follows the same layering as the Python code: libraries hold the logic, and each app is a thin entry point over them. The crates sit side by side in `crates/`, apart from the Python `apps/` and `libs/`, so Cargo and Pants each own their own folders. (ECHO-87)~~

```
echora/
├── Cargo.toml                       # workspace of every Rust crate below (ECHO-87)
├── Cargo.lock
├── protos/                          # shared by every service
├── .cargo/config.toml               # target CPU for the production servers (ECHO-87)
└── crates/                          # every Rust crate, side by side
    ├── common/                      # settings from env, then .env, then defaults; tracing and OpenTelemetry setup (ECHO-87)
    ├── echora_domain/               # ~~providers, entity types, page keys and field names every crate shares~~
    ├── echora_protos/               # ~~the only build of the protos, used by every crate that needs their types (ECHO-97)~~
    ├── event_bus/                   # NATS subjects, stream definitions and connecting, shared by every service (ECHO-90)
    ├── postgres_db/                 # all SQL: pages, works, episodes, characters, corrections, approvals (ECHO-93)
    │   ├── migrations/              # sqlx migrations, the only schema source (ECHO-93)
    │   └── src/outbox.rs            # ~~writes outbox rows, and claims, marks and parks them for the relay (ECHO-106)~~
    ├── temporal_workflows/          # ~~workflows and activities, see Update Service (ECHO-95)~~
    ├── postgres_service/            # main.rs, and lib.rs with the gRPC handlers over postgres_db (ECHO-87)
    │   └── src/outbox_relay.rs      # ~~relay task that publishes outbox rows to NATS, restarted if it exits (ECHO-106)~~
    └── update_service/              # ~~main.rs: Temporal worker running temporal_workflows (ECHO-95)~~
```

- ~~**Generated gRPC code.** `crates/echora_protos` generates the Rust types and the gRPC clients and servers from `protos/` in its `build.rs`, and every other crate depends on it. No other crate runs `tonic-prost-build`, so each message is one Rust type everywhere. (ECHO-97)~~
  - It gains `vector_search.proto` (ECHO-250) and `agent_service.proto` (ECHO-258) with their first Rust caller.
- ~~**Settings.** `common` reads the same environment variable names as the Python `EnvSettings`, and each app defines its own settings struct from it. (ECHO-87)~~
- ~~**Ownership.** Only `postgres_service` depends on `postgres_db`, so no other crate reaches the database. (ECHO-87)~~
- ~~**Workspace.** The root `Cargo.toml` lists every crate and declares every dependency version, the crates' own versions and the lints once, in `[workspace.dependencies]` and `[workspace.lints]`. Each crate takes them with `workspace = true`. The edition is 2024, and the minimum Rust version is 1.94, which `sqlx` needs. (ECHO-87)~~
- ~~**Checks.** CI runs `rustfmt`, clippy with the lint set of the Microsoft Rust guidelines (the `ms-rust` skill) plus `wildcard_enum_match_arm`, `cargo-audit` for vulnerable dependencies and `cargo-udeps` for unused ones. See [[echora_contracts#The PostgreSQL Service's mapping|Schema Ownership & Contracts]] for why. (ECHO-87)~~
- ~~**Build.** Cargo builds and tests the Rust crates. Pants has no supported Rust backend, so Pants only wraps the Cargo builds to produce the Docker images, and Python targets stay as they are. (ECHO-87)~~
  - ~~`.sqlx/` holds the prepared query data, so builds without a database still check queries. (ECHO-93)~~

### Pinned versions

Edition 2024, `rust-version = "1.94"`, PostgreSQL 19 in CI.

| Area | Versions from `Cargo.lock` |
| --- | --- |
| Database | `sqlx`, `sqlx-core`, `sqlx-postgres`, `sqlx-macros` 0.9.1 |
| gRPC | `tonic`, `tonic-build`, `tonic-prost`, `tonic-prost-build`, `tonic-health`, `tonic-types` 0.14.9 |
| Protobuf | `prost`, `prost-build`, `prost-types` 0.14.6; `protoc-bin-vendored` 3.3.0 |
| Temporal | `temporalio-sdk`, `-client`, `-common`, `-macros`, `-workflow` 1.3.0; `-sdk-core`, `-protos` 0.12.0 |
| Runtime and types | `tokio` 1.54.1, `chrono` 0.4.45, `uuid` 1.29.3, `bytes` 1.12.2, `sha2` 0.10.9, `udigest` 0.4.0, `flate2` 1.1.11 |
| Messaging | `async-nats` 0.53.0 |

`postgres_db` depends on `echora_protos`, `prost` and `prost-types` only for its tests, and not on `event_bus`. `postgres_service` depends on `sqlx`, only to name `PgPool`. It imports the type from `sqlx` itself, since `postgres_db` accepts and returns it but does not re-export another crate's type. **Neither crate depends on Temporal.** `tonic-types` is in the lockfile but is not a direct dependency of either crate.

## Where Each Rule Lives

> **Linear:** ~~ECHO-202~~, ~~ECHO-207~~, ECHO-208

`postgres_db` does its database job well: locking, versions, writing only what changed, and saving events in the same transaction. Today it also holds business rules. `postgres_service` is mostly a clean gRPC layer. The plan:

- ~~**Protobuf leaves `postgres_db`** (ECHO-202), after the tests and smaller changes it depends on: ECHO-195, ECHO-213, ECHO-200, ECHO-205, ECHO-207, then ECHO-202. The gRPC API, the NATS events and the Temporal workflows stay the same. The cost is separate database types and the code that maps them. ECHO-177 planned the opposite and is canceled.~~
- **Business rules become plain functions without SQL** (ECHO-208), one rule per pull request. A rule goes to `echora_domain` when several services need it or it describes the fields every service shares, and otherwise stays in its own crate as a separate module. Transactions stay in `postgres_db`. [[#How the rules move]] lists where each rule goes.

The order of the work is in [[Architecture Index#PostgreSQL Service, words and member edits|Architecture Index]].

In this section and the ones below, `db/` means `crates/postgres_db/src/`, `svc/` means `crates/postgres_service/src/`, and line numbers refer to commit `ee93fb3e`.

### The principle

- A **Data Mapper** "moves data between objects and a database while keeping them independent of each other" ([Fowler](https://martinfowler.com/eaaCatalog/dataMapper.html)). A **Repository** is where "query construction code is concentrated" ([Fowler](https://martinfowler.com/eaaCatalog/repository.html)). This is the database crate's job.
- A **Service Layer** "encapsulates the application's business logic, controlling transactions and coordinating responses" ([Fowler and Stafford](https://martinfowler.com/eaaCatalog/serviceLayer.html)).
- In the **transactional outbox**, the sending service builds the message, and the database stores it in the same transaction as the change ([microservices.io](https://microservices.io/patterns/data/transactional-outbox.html)).
- `crates/AGENTS.md` describes `postgres_db` as "PostgreSQL schema (`sqlx` migrations) and catalogue queries".

### What `postgres_db` does beyond SQL

ECHO-208 goes through the rules one by one. ~~ECHO-202 moves the events.~~

#### Business rules in Rust

- `anime_relation_type.rs` decides the relation type between two works by type specificity, provider trust and agreement count, with inverses. `RELATION_PROVIDER_PRIORITY` copies the Enrichment Service's provider order, and `scripts/check_postgres_schema.py` keeps the two in step.
- `anime_links.rs` holds the page ownership rules. `plan_source_moves`, `plan_partial_moves`, `check_page_rename_ownership` and the `validate_*` functions decide who owns a page, when a page is promoted or demoted, and when a request was already applied.
- `episode_sync.rs` decides how a work's episode list maps onto stored episodes: new, restored, renumbered, conflicting, and episodes that lost a page. It also keeps one page per provider.
- `anime_relations.rs` decides when two cross-references name the same company or source material. Two cross-references naming different rows are refused, and an unknown one creates a row.
- `provider_page.rs` runs the dead-page lifecycle. Two "not found" answers a day apart mark a page dead or open a review, a success clears the missing state and rejects an open review, and a death without review approves an open one. It also refuses a fetch time more than 5 minutes ahead of the database clock and ignores a fetch no newer than the stored answers.
- `approval.rs` decides what approving or rejecting a dead page does, and that only `dead_page` requests can be decided.
- `save_anime`, `save_episode` and `save_character` decide that an unchanged hash writes nothing and that a first merge counts as created.

#### Business rules inside SQL statements

- `scheduling.rs` holds the refresh policy.
  - Works are due when ongoing, upcoming, or newer than `on_demand_refresh_age_years`.
  - Episodes are due only for ongoing and upcoming works, and not before they air.
  - Characters are due only through an ongoing or upcoming work.
  - An entity merged by older merge code is due once per sweep, after its backoff, and only with a fetched source page.
  - The backoff is `2^failures` hours with a one-week limit, for refreshes and for page fetches.
- `episode_airing.rs` decides which episodes are tracked, when a work counts as refreshed (`refresh_failures = 0` and both times present), and whether a hiatus covers today.
- Episode rules:
  - An air time moved more than a day after the notification clears `aired_notified_at`.
  - An unlisted episode with no pages, no list entries and no corrections is deleted.
  - A restored episode starts over as new.
  - A work that loses a source page frees that provider's episode pages and list entries, and the episodes that keep anything get a merge request.
  - An episode's number must match the one its work's list assigned.
  - A renumbered episode, or one whose list entries changed, is due at once.
- Shared-row rules:
  - A genre, tag or trait is relabeled only by a lower-ranked spelling.
  - A theme description, trailer title or thumbnail, and external source language are kept when a later save leaves them out.
  - A link's platform wins over a streaming entry's for the same URL.
  - The last work saved sets a source material's or company's title, type and status.
  - A cross-reference keeps the first source material it was given.
  - A hiatus with the current one's start date updates its row. Another start date, or no hiatus, ends it.
  - A character or page given twice keeps its strongest role.
  - The entity holding a page sets its URL and title, and a save that only names the page fills them while they are empty. The longest URL and the first title win.
- Read rules:
  - A character's most prominent role, and the title or name fallback to the page's title.
  - A relation to a page no visible work holds takes the type `rank_provider_relation` ranks first, which uses the provider trust order.
  - Dead pages are left out of the sources a read shows.

#### Building events

- The crate decides which events fire, such as `anime.updated` only for merged works, and describes each as an `OutboxEvent`. ~~`ProtoEventEncoder` in `postgres_service` builds `CatalogueEvent`, `AnimeStatusChangedNotification` and `EpisodeAiredNotification` and picks the NATS subjects from `event_bus`. (ECHO-202)~~

#### Wire format and page content

- ~~The crate depends on `echora_protos`, `prost` and `event_bus`, and exports `to_proto_timestamp`.~~ Only its tests use Protobuf. (~~ECHO-202~~)
- ~~Its public API includes `compute_responses_hash`.~~ (~~ECHO-206~~)
- ~~`LookupText` is implemented on proto enums, so storage text is keyed on gRPC types.~~ The stored texts are kept on the enums of `echora_domain`. (~~ECHO-207~~)
- Page bodies are gzip-compressed and SHA-256 hashed here.

#### Input validation

- 26 `validate_*` functions check saves before any write.
- A few guard storage limits and belong in the crate: touching episode ranges in a multirange, the `i32::MAX` range end, `numeric(4,2)` and `numeric(5,2)` overflow, and `INTERVAL` precision.
- Most are domain rules: a non-empty title, year at least 1900, month, weekday 1 to 7, score 0 to 10, the country code shape, image types, UUIDv7 IDs and one platform per URL.

#### What fits the database crate

- The delete-missing-and-upsert statements.
- Lock ordering, advisory lock keys and version checks under `FOR UPDATE`.
- The outbox table and the relay's claim, publish, failure and release statements.
- Read snapshots, child-row assembly, column buffers, migrations and SQL error mapping.

### What `postgres_service` does

#### Transport, which fits

- Request parsing, proto mapping, `map_db_error` and the outbox relay to NATS.

#### Business rules, which fit a service layer

- `compute_save_record_hash`, `compute_save_episode_hash` and `compute_save_character_hash` decide which fields count as a change. AI-only fields and claim URLs are left out.
- `read_providers_without_review` reads which providers need a dead-page review.
- `build_page_observation` refuses a fetch that sets `is_dead` and treats a fetch with no responses as failed.

#### Provider knowledge, which belongs to the Enrichment Service or `echora_domain`

- `find_url_provider` and `parse_provider_target_with_path_segments` turn provider URLs into page keys with their own host table.
- Companies with no role or no cross-reference are dropped, without a log line.
- Source material relation words and season names are normalized.

### How the rules move

Most of these rules run on rows read under lock in the same transaction. Page moves, the episode diff and a pair's relation type all depend on locked state. There are two known ways to move them.

- **The service owns the transaction.** `postgres_db` exposes functions that take a transaction, and the service reads, decides and writes. The service then handles `sqlx` transaction types ([discussion](https://redlib.hbubli.cc/r/rust/comments/1g78uo7/web_service_with_actix_sqlx_how_to_abstract_the/lsply87)), and the lock order is spread over two crates.
- **The rules become plain functions over plain values. This is the choice.** `postgres_db` keeps the transaction and the lock order and calls the rules. They can move one at a time.

Where each rule goes (ECHO-208):

| Rule | Place |
| --- | --- |
| ~~Fields a correction may override~~ | ~~`echora_domain`, beside the AI-only field names~~ |
| Wait before a failed refresh or page fetch is tried again | `echora_domain`, replacing the copies in `postgres_db` and `temporal_workflows`. The SQL keeps its formula and takes the limits as parameters |
| Relation ranking | Stays in `db/anime_relation_type.rs`, which holds no SQL |
| Dead-page limits and page ownership planning | Modules of `postgres_db` that hold no SQL |
| Provider URL parsing | A module of `postgres_service` |

Rules written inside SQL are harder to move. Those that filter rows usually stay in SQL and take their limits as query parameters.

~~Event building does not have to wait for this. The service passes an encoder into the save, which runs inside the save's transaction (ECHO-202).~~

### Rules the two crates follow

| # | Rule | Today |
| --- | --- | --- |
| R1 | Dependencies point inward and have no cycles | Partial (~~H1~~, L15) |
| R2 | SQL and driver types stay in the persistence crate | Pass (~~L1~~), with `PgPool` accepted as the one driver type `postgres_service` names |
| R3 | tonic, prost and Temporal stay out of persistence | Pass (~~H1~~), with prost used only in the tests of `postgres_db` |
| R4 | Errors are translated once per boundary and leak no driver text | Pass (~~H2~~) |
| R5 | One clear transaction owner per use case | Pass |
| R6 | The public surface is minimal | Pass (~~M10~~, ~~M3~~) |
| R7 | Protos have one owner and one codegen site, and convert fallibly at the edge | Pass (~~H1~~) |
| R8 | Wire and stored formats can change independently | Partial (~~M2~~, ~~M8~~). Corrected values are still stored as Protobuf (ECHO-132) |
| R9 | One layer owns retries and idempotency | Pass |
| R10 | Tests exercise contracts, not internals | Mostly pass, see [[#Tests]] |

Sources: [Rust API Guidelines checklist](https://rust-lang.github.io/api-guidelines/checklist.html) (C-CONV-TRAITS, C-GOOD-ERR, C-NEWTYPE, C-CUSTOM-TYPE, C-STRUCT-PRIVATE, C-STABLE), [Protobuf best practices](https://protobuf.dev/best-practices/dos-donts/), [gRPC status codes](https://grpc.io/docs/guides/status-codes/), [Temporal activities](https://docs.temporal.io/activities), and the repository's `AGENTS.md`, `crates/AGENTS.md` and `docs/rust-guidelines.txt`.

**Every change to these crates** passes `cargo fmt`, `cargo clippy` with warnings as errors, and all tests. `.sqlx/` is regenerated when a query changes, and `scripts/check_postgres_schema.py` runs when a schema, lookup value or provider order changes.

### Patterns new crates reuse

`crates/backend` and `crates/users_service` build on what the existing crates already do. (ECHO-233, ECHO-245)

| Pattern | Where it exists | How to reuse it |
| --- | --- | --- |
| Thin binary over a library | `postgres_db` + `postgres_service`, `temporal_workflows` + `update_service` | `backend_core` + `backend`, and `users_db` + `users_workflows` + `users_service` |
| Ports behind a `Clone` struct | `CatalogueDataPort`, `WorkflowStarterPort` and `SeedLoadDataPort` in `UpdateServicePorts`, with `NoopPort` behind `test-util`, and their clients in `update_service/src/grpc_clients.rs` | The same `BoxFuture` traits, struct and fakes for `BackendPorts` and the users ports |
| Types that check their value | `Address` and `PageKey` in `echora_domain`, `StreamReplicas` in `event_bus` | `EntityUuid`, `CanonicalEmail`, `SessionTokenHash`, `OtpPurpose`, `SafeModePolicy`, `ChangeOrigin` |
| Opaque errors, mapped once | `common`, `postgres_db` and `temporal_workflows` errors, mapped in `map_db_error` and `map_grpc_status` | Private kind, `Backtrace` and `is_*()` checks, with one mapper per transport |
| Exhaustive proto mapping | `echora_domain/src/proto.rs` for lookup values and `postgres_service/src/anime_mapping.rs` for messages, with `wildcard_enum_match_arm = "deny"` | The mappers of both services |
| Outbox with a supervised relay | `postgres_db/src/outbox.rs` and `postgres_service/src/outbox_relay.rs`, with one connection for its statements and one that listens | A separate pool or worker for the job that folds watch counters |
| One lock order, version checks | `postgres_db/src/advisory_locks.rs`, `expected_version`, `record_hash` | Any watchlist or merge change that locks several rows |
| Settings from a lookup, telemetry flushed on drop | `from_env`, `from_sources` and `from_lookup` in `common/src/config.rs`, and `TelemetryGuard` | `BackendSettings` and `UsersSettings` |
| Waking a task on an event | `Arc<Notify>` in `event_bus/src/connection.rs`, read by `keep_streams_ready` | The task that probes PostgreSQL while the backend's Core breaker is open |
| One workflow engine for several entities | `run_entity_refresh` in `temporal_workflows`, with input decoded late from `RawValue` | The users workflows |

## Planned Fixes

None of these loses or corrupts data today. The issue that fixes each one is in brackets, or in the last column. Three come first: ~~the missing regression tests (ECHO-195), since most of the refactors wait for them~~, ~~then database errors that reach callers and are not logged (ECHO-196)~~, ~~then time limits (ECHO-197), since a blocked request can hold a connection indefinitely~~. Fixes to corrections, words and character fields have IDs that start with C and are in [[Database Schema#Known gaps|Database Schema]].

### High

~~**H1. `postgres_db` owns Protobuf types and event routing.** (ECHO-202, ECHO-207)~~

- ~~Event messages are built and encoded in persistence: `CatalogueEvent` (`db/outbox.rs:15-16`, `413-424`), `AnimeStatusChangedNotification` (`db/anime.rs:694-731`), `EpisodeAiredNotification` (`db/episode.rs:1012-1031`).~~
- ~~NATS subjects are chosen there too: `db/anime_relations.rs:388`, `db/episode.rs:1148`, `db/anime_links.rs:1023`, `db/character.rs:1128`.~~
- ~~The public API exposes Protobuf: `to_proto_timestamp` (`db/anime.rs:844`) and the `LookupText` trait on proto enums (`db/lookup_text.rs:9-30`).~~
- ~~*Effect:* a wire change forces a persistence change, and the storage crate pulls in `prost` and, through `event_bus`, `async-nats`.~~
- ~~*Fix:* give `insert_outbox_rows` an already encoded subject and payload, produced by an encoder the caller supplies. Key `LookupText` on domain enums in `echora_domain`.~~
- *Constraint:* the outbox row must still be written in the save's transaction. The event contains values read under lock (version, database time), so the encoder has to run inside that transaction. Moving the insert to after the commit would be a regression.

~~**H2. Internal error text goes to callers and is never logged.** (ECHO-196)~~

- ~~`map_db_error` (`svc/service.rs:80-93`) sends `err.to_string()` for every class, including `INTERNAL`. For database errors that is raw driver text (`db/error.rs:326`).~~
- ~~`Display` also appends the backtrace when one was captured (`db/error.rs:328-334`). Capture depends on `RUST_BACKTRACE` or `RUST_LIB_BACKTRACE` ([std::backtrace](https://doc.rust-lang.org/std/backtrace/index.html)). No Dockerfile or Compose file sets them, so this part is latent.~~
- ~~No RPC path logs an internal error, so the server has no record of it.~~
- ~~*Fix:* change `map_db_error`, not `Display`. `docs/rust-guidelines.txt` requires `Display` to print the backtrace. In the `INTERNAL` branch, log the full error and return a fixed message. Client-fault messages can keep the library's summary, without the backtrace.~~
- ECHO-182 sends the Rust logs to Loki, where these errors become searchable.

### Medium

**M1. The service proto has no breaking-change check.** (ECHO-210) `.github/workflows/proto-stubs-check.yml:66-69` checks only `anime.proto`, `merge.proto` and `events.proto`. The step is named "Check wire compatibility of stored protos", so leaving out `postgres_service.proto` and `enrichment_service.proto` is deliberate. It still matters if callers and the server are deployed separately. *Fix:* decide which applies. If deployments can overlap, add both paths.

~~**M2. Open approval requests are matched by encoded Protobuf bytes, with no database guarantee of uniqueness.** (ECHO-200)~~

- ~~`db/provider_page.rs:919-951` runs `SELECT EXISTS` and then `INSERT`; `963-985` closes requests by comparing the same bytes.~~
- ~~The table has only `UNIQUE (id, kind)` and a non-unique partial index on `created_at` (migration `20261118000002`). Only the page's advisory lock prevents duplicates.~~
- ~~*Fix:* store the page as columns in a side table, `dead_page_review`, with a unique index on the open rows. `approval_request.proposal` becomes empty for this kind. AI drafts already use a side table, and suggested edits get one too (ECHO-132). A unique index on the encoded bytes would stop duplicates but still depend on the byte encoding. The tables are in [[Database Schema#Approval, Corrections, AI Values and Outbox|Database Schema]].~~

~~**M3. Temporary database failures look like bugs.** (ECHO-198) The same change puts the four `Error` constructors in R6 behind `test-util`, with `pub(crate)` ones for the crate itself, as `precondition_failed` has.~~

- ~~`db/error.rs:353-385` classifies `40001` but not `40P01` (deadlock). `PoolTimedOut`, `PoolClosed` and `Io` also become `INTERNAL`. `23001` (a delete that `ON DELETE RESTRICT` refuses), `23502` and `23P01` are unclassified.~~
- ~~*Effect today is small:* `update_service` retries `INTERNAL` and `UNAVAILABLE` alike, and `crates/postgres_service/README.md:56` documents "anything else" as `INTERNAL` and retried. The cost is in alerting and for any future caller.~~
- ~~*Fix:* add an `is_unavailable()` class that maps to `UNAVAILABLE`, and update the README table and the tests that pin the old mapping.~~
- ~~A statement timeout (`57014`) has its own class, `is_statement_timeout()`, and returns `DEADLINE_EXCEEDED`. `23001` and `23P01` return `FAILED_PRECONDITION`. `23502` stays `INTERNAL`, since a missing value is a fault in the service. Behind PgBouncer, `53300` and a `FATAL` `08P01` return `UNAVAILABLE`, while an `ERROR` `08P01`, a wrong number of parameters, stays `INTERNAL`. (ECHO-198)~~

~~**M4. Corrupt stored data is reported in three different ways.** (ECHO-199)~~

- ~~As `INVALID_ARGUMENT`, which blames the caller: `db/anime.rs:275-277`, `304-306`, `806-812`, `819-826`; `db/episode.rs:269-271`, `404`; `db/character.rs:216-218`; `db/episode_sync.rs:577-596`; `db/scheduling.rs:952`.~~
- ~~As a decode error, which becomes `INTERNAL`: `db/approval.rs:172-176`, `db/anime_reads.rs:497-524`.~~
- ~~As a skipped row with a warning: `db/scheduling.rs:233-248`.~~
- ~~*Fix:* add one `corrupt_data` kind.~~
- ~~*Trade-off:* `INVALID_ARGUMENT` is non-retryable for `update_service`, while `INTERNAL` and `DATA_LOSS` are retried up to 5 times. Make `DATA_LOSS` non-retryable in the client in the same change. [[#Tests that must be changed on purpose]] lists the tests that pin today's behaviour.~~

~~**M5. Nothing has a time limit.** (ECHO-197)~~

- ~~The server sets no request timeout (`svc/main.rs:113-121`), and `connect_pool` sets only the connection count (`db/lib.rs:128-134`). PostgreSQL's `statement_timeout` and `lock_timeout` default to off.~~
- ~~The caller gives up after 30 seconds on its shortest calls, but a blocked statement can hold one of 10 connections (`svc/main.rs:73`) for longer. The outbox relay shares that pool.~~
- ~~*Fix:* set a lock limit, a statement limit and a request limit, each shorter than the next and all below those 30 seconds. Migrations need their own connection without a statement limit, or a long one is cancelled at startup.~~

~~**M6. Compression and hashing run on async worker threads.** (ECHO-204)~~

- ~~Decompression runs while the read snapshot is open: `db/anime.rs:346`, `db/episode.rs:319`, `db/character.rs:265`.~~
- ~~Compression and SHA-256 run in `db/provider_page.rs:532-540`.~~
- ~~`decompress_body` (`db/anime.rs:819-826`) has no output limit.~~
- ~~A work's pages measured 1.6 MB at the median and 6.6 MB at most, so a stall is short, see [[update_service#How page bodies travel|Update Service]]. *Fix:* fetch the rows, end the transaction, then decompress in `spawn_blocking` with a size limit.~~

**M7. Domain rules are mixed with SQL and transport code.** (ECHO-208)

- In `postgres_db`: relation ranking (`db/anime_relation_type.rs`), page ownership planning (`db/anime_links.rs:1067-1407`, `1971-2181`), dead-page thresholds (`db/provider_page.rs:24-35`), refresh backoff (`db/scheduling.rs:30-38`), and policies written inside SQL (`db/scheduling.rs:642-736`, `db/episode_airing.rs:201-209`, `db/episode.rs:717-719`). [[#What `postgres_db` does beyond SQL]] has the full list.
- In `postgres_service`: provider URL parsing (`svc/anime_relations_mapping.rs:329-464`).
- *Fix:* make each decision a function over plain values, in the place [[#How the rules move]] gives it. Keep locking, reading and writing in `postgres_db`.

~~**M8. Change detection hashes Protobuf bytes.** (ECHO-213)~~

**M9. Saving companies runs one query per cross-reference, three times.** (ECHO-134) Locks (`db/anime_relations.rs:1123-1131`), lookups (`1214-1231`) and upserts (`1280-1291`). Source materials in the same file already take their locks in one statement (`818-829`).

~~**M10. Functions are public only for tests.** (ECHO-206)~~ ~~`link_anime_source_page` (`db/anime_relations.rs:240`), `delete_episode` (`db/episode.rs:1062`), `list_character_anime` (`db/character.rs:1170`) and `compute_responses_hash` (`db/provider_page.rs:461`) have no production caller outside the crate. *Fix:* put them behind the existing `test-util` feature, which `postgres_service` already enables for its tests. Do not simply make `compute_responses_hash` `pub(crate)`: its doctest holds the only fixed value for the page hash, and doctests reach only public items. Move that value to a unit test first.~~

**M11. Eleven files and about 58 functions exceed the project's size limits** (ECHO-211) (500 code lines per file, 50 per function).

| File | Code lines | | Function | Code lines |
| --- | --- | --- | --- | --- |
| `db/anime_links.rs` | 1,854 | | `build_save_anime_input` (`svc/anime_mapping.rs:58`) | 186 |
| `db/anime_relations.rs` | 960 | | `sync_anime_streaming_sources` (`db/anime_schedule_and_stats.rs:830`) | 103 |
| `db/anime_schedule_and_stats.rs` | 939 | | `read_related_anime` (`db/anime_reads.rs:698`) | 101 |
| `db/character.rs` | 867 | | `record_page_sources` (`db/provider_page.rs:70`) | 100 |
| `svc/service.rs` | 827 | | `save_anime_in_tx` (`db/anime.rs:472`) | 98 |
| `db/episode.rs` | 804 | | `load_refresh_state` (`db/scheduling.rs:169`) | 96 |
| `db/anime_reads.rs` | 782 | | `build_visible_anime` (`svc/read_mapping.rs:53`) | 94 |
| `db/provider_page.rs` | 775 | | `plan_partial_moves` (`db/anime_links.rs:2086`) | 92 |
| `db/scheduling.rs` | 621 | | `execute_anime_soft_delete` (`db/anime_links.rs:935`) | 91 |
| `db/anime.rs` | 566 | | | |
| `db/episode_sync_writes.rs` | 560 | | | |

Many long functions are mostly SQL text or field lists. Split where responsibilities differ, not to meet a number. `service.rs` keeps the gRPC trait implementation as a thin dispatcher over handler modules for writes, detail reads, browsing, graph and approvals, since Milestone 1 adds more than ten read RPCs to it.

~~**M12. Closed value sets are passed as strings.** (ECHO-207)~~ ~~`db/anime.rs:109-117`, `db/episode.rs:89`, `db/anime_relations.rs:29-99`, `db/anime_details.rs:91-100`. Providers are read as text and then parsed (`db/anime.rs:275`, `db/episode.rs:269`, `db/character.rs:216`), although other queries already decode straight into `Provider`.~~

#### Review of ECHO-207

Every finding was reproduced on the branch before it was accepted. "Also on main" means the behaviour is older than ECHO-207.

| Finding | Assessment | Result |
| --- | --- | --- |
| B1. `SourceMaterialRelationType` has no proto conversion | Correct, but minor. A value added to this proto enum did not fail the build, while one added to `CompanyRole` did. No message field uses the enum, since related source material is a map with text keys. Also on main | Fixed. All nine lookup enums the proto defines are converted in one place |
| M1. `CharacterRole` is not compared with its table | Correct, but minor. A misspelled role passed both tests named in the issue and failed four others | Fixed. A new test also compares all ten enums with their tables in both directions, so a value that only the database has is found too |
| M2. Errors leave out the request field | Correct. Also on main | Fixed for providers, page keys and `anime.entity_type`. The message names the field, the refused value and the accepted ones |
| M3. An optional enum number is converted twice | Correct, but minor. Only set or unknown values were converted twice | Fixed with one `match` |
| M4. A refused value allocates its list of choices | Correct, but overstated. It cost one allocation and under 50 ns, a valid value cost nothing, and no sender of unspecified values was found | Fixed. Each enum builds its list once and every error shares it |
| M5. Page response loaders report a corrupt provider as a database error | Correct, but not reachable through an RPC today, because an earlier query in the same snapshot fails first. ECHO-207 introduced it | Fixed in the anime, character and episode loaders, with a test for each |
| M5. A relation's target provider is read as text | Correct. A read accepted a provider the code does not know. Also on main | Fixed. The read returns `DATA_LOSS` and names the work |
| M6. A test helper exists twice | Correct. Also on main | Fixed. Both modules use `test_lookup.rs` |
| N1. Repeated `#[doc(inline)]` | Correct | Fixed |
| N2. The M12 row under [[#Tests that must be changed on purpose]] is not struck through | Correct | Fixed |
| N3. `# Errors` sections leave out corrupt data | Correct for both episode reads and `save_anime_in_tx` | Fixed |
| N4. `postgres_db` has no test for a corrupt episode character role | Correct. Only a `postgres_service` test noticed a broken message | Fixed with one test that covers both episode reads |
| N5. `LookupValueError` lacks `is_unknown_*` checks | Optional. No caller needs to tell these cases apart, and `KeyError` also has a check that exists without the `proto` feature | Not changed |
| N6. Error constructors are not named verb first | A judgement call. The written naming rule supports it, although `KeyError` uses the shorter style | Changed to `new_unknown_text`, `new_unknown_number` and `new_unspecified` |
| N7. Error messages repeat the refused value | Correct for a stored status. The two other messages show the caller's original spelling, which the inner error does not have | Fixed for the stored status only |
| N8. The theme song kind error lists no accepted values | Correct. Also on main | Fixed |
| N9. The lookup enums have no `AsRef<str>` | Optional. No caller needs it | Not changed |

~~**M13. Write models double as read models.** (ECHO-209)~~ ~~`*Input` types are returned from reads (`db/anime_reads.rs:15-21`, `60-159`; `db/episode_reads.rs:47-51`; `svc/read_mapping.rs:5-11`). One field is always empty on that path: `title: None` at `db/anime_reads.rs:918`.~~

### Low

| ID | What is wrong | Where | Issue |
| --- | --- | --- | --- |
| ~~L1~~ | ~~The service names `sqlx::PgPool`~~ | ~~`svc/service.rs:22`, `98`, `110`; `svc/outbox_relay.rs:41`, `210`~~ | ~~ECHO-203~~ |
| ~~L2~~ | ~~The crate documentation understates what `postgres_db` does~~ | ~~`db/lib.rs:1`~~ | ~~ECHO-203~~ |
| ~~L3~~ | ~~A shared entity-type mapper always reports a `relation_claim` error, even for other RPCs~~ | ~~`svc/anime_relations_mapping.rs:285-296`; used at `svc/service.rs:483`, `524`, `556`, `636`, `735`~~ | ~~ECHO-203~~ |
| ~~L4~~ | ~~UUID parsing is repeated although `parse_uuid_arg` exists, and `map_key_error` detours through a database error~~ | ~~`svc/service.rs:173`, `250`, `308`, `330`, `606`, `824`, `980-982`~~ | ~~ECHO-203~~ |
| ~~L5~~ | ~~`sort_unique` and `sort_unique_strings` are the same function; near-identical per-entity SQL is repeated (the SQL stays, since sqlx checks each query at build time)~~ | ~~`db/character.rs:1203`, `db/anime_details.rs:198`; `db/provider_page.rs:684-748`; `db/scheduling.rs:386-525`~~ | ~~ECHO-203~~ |
| ~~L6~~ | ~~Hand-written FNV-1a lock key, and one lock query per pair~~ | ~~`db/graph_projection.rs:12-32`, `64-68`~~ | ~~ECHO-203~~ |
| ~~L7~~ | ~~Hand-written hex encoding~~ | ~~`db/provider_page.rs:475-480`~~ | ~~ECHO-203~~ |
| ~~L8~~ | ~~Outbox rows are inserted one at a time in loops~~ | ~~`db/anime_relations.rs:385-396`, `db/character.rs:1124-1137`, `db/episode.rs:1145-1156`~~ | ~~ECHO-205~~ |
| ~~L9~~ | ~~Three near-identical lock statements~~ | ~~`db/anime_relations.rs:596-607`, `633-643`, `818-829`~~ | ~~ECHO-203~~ |
| ~~L10~~ | ~~The proto list is written twice in the build script~~ | ~~`crates/echora_protos/build.rs:4-8`, `17-19`~~ | ~~ECHO-203~~ |
| L11 | Weak wire types: provider, season and IDs as strings; no `reserved` statements | `protos/postgres_service/v1/postgres_service.proto`, `protos/shared_proto/v1/*.proto` | ECHO-210 |
| L12 | Several RPCs return lists with no page limit | `ListEpisodes`, `ListUpcomingEpisodes`; batch size also unbounded in `CreateAnime`, `RelinkPages`, `FindEntitiesByPages` | ECHO-210 |
| L13 | Three rules for `merge_version`: above 0, at least 0, and unchecked | `svc/service.rs:1100-1105`; `db/episode.rs:633`, `db/character.rs:542`; anime save | ECHO-210 |
| ~~L14~~ | ~~The outbox relay polls every second, so an event waits up to a second~~ | ~~`svc/outbox_relay.rs`~~ | ~~ECHO-215~~ |
| L15 | `service.rs` and the mapping modules import each other | `svc/service.rs`, `svc/*_mapping.rs` | ECHO-211 |
| ~~L16~~ | ~~Health is registered under the health service's own name, and is not set to "not serving" on shutdown. The Docker probe checks only the empty name, so it works today~~ | ~~`svc/main.rs:92-95`, `docker/docker-compose.dev.yml:363`~~ | ~~ECHO-201~~ |
| L17 | Page bodies are decompressed for the reply and then gzip-compressed again by tonic | `db/anime.rs:346`, `svc/main.rs:103-104` | ECHO-212 |
| L18 | `CommonSettings` holds PostgreSQL Service and NATS settings, so every service reads them, while `DATABASE_URL` and the providers without review are read straight from the environment. *Fix:* `CommonSettings` keeps the shared fields, `NatsSettings` is opt-in, and `PostgresServiceSettings` holds the rest | `crates/common/src/config.rs`, `svc/main.rs` | ECHO-317 |
| L19 | No shared gRPC transport exists. Each service would write its own TLS loader, headless-DNS channel, `traceparent` interceptor and caller check. *Fix:* put them once in `crates/common` | `crates/update_service/src/grpc_clients.rs` | ECHO-232, ECHO-256 |
| L20 | On shutdown the outbox relay and the stream setup task are cut off instead of finishing. An interrupted batch is published again once its claim runs out, so events arrive late but are not lost. *Fix:* stop both with a `CancellationToken` and wait for them with a `TaskTracker` | `svc/main.rs` | No issue yet |

### Still open

- ~~**Unreadable stored data.** It returns `DATA_LOSS`, which is not retried. `LoadRefreshState` and `ListDuePages` skip a malformed page key with a warning, so the other pages are still fetched. (ECHO-199)~~
- **Contract checks and request limits.** Which of them are wanted before launch. (ECHO-210)
- **Dropped companies.** A company with no role or no link is dropped silently today. It stays dropped, and a warning will name the work and the company. (ECHO-208)

## Built-in Features to Use

Each row was checked against documentation or source for the pinned version.

### Rust `std` and utility crates

| Where | Today | Built-in | Reference |
| --- | --- | --- | --- |
| ~~`db/provider_page.rs:475-480`~~ | ~~Loop writing `{byte:02x}`~~ | ~~`format!("{digest:x}")`, from `LowerHex` on the digest's `GenericArray`. The three hash functions in `svc/` already do this~~ | ~~[`LowerHex`](https://doc.rust-lang.org/std/fmt/trait.LowerHex.html), `generic-array` 0.14~~ |
| ~~`db/anime.rs:819-826`~~ | ~~`read_to_end` with no limit~~ | ~~`std::io::Read::take(limit)`, with an error when the limit is reached~~ | ~~[`Read::take`](https://doc.rust-lang.org/std/io/trait.Read.html#method.take)~~ |
| ~~`db/anime.rs:346`, `db/provider_page.rs:532-540`~~ | ~~CPU work on async workers~~ | ~~`tokio::task::spawn_blocking`, with a semaphore to limit parallel work~~ | ~~[tokio 1.54.1](https://docs.rs/tokio/1.54.1/tokio/task/fn.spawn_blocking.html)~~ |

### SQL and PostgreSQL

| Where | Today | Built-in | Reference |
| --- | --- | --- | --- |
| ~~`db/provider_page.rs:919-951`~~ | ~~`SELECT EXISTS`, then `INSERT`, comparing encoded bytes~~ | ~~A side table with the page's columns and a unique index `WHERE approval_status = 'open'`. A foreign key with `ON UPDATE CASCADE` keeps its status equal to the request's~~ | ~~[Partial indexes](https://www.postgresql.org/docs/19/indexes-partial.html), [foreign keys](https://www.postgresql.org/docs/19/ddl-constraints.html#DDL-CONSTRAINTS-FK)~~ |
| ~~`db/lib.rs:128-134`~~ | ~~No time limits~~ | ~~`PgConnectOptions::options` with `statement_timeout` and `lock_timeout`; `PoolOptions::acquire_timeout` (30 s by default)~~ | ~~[`PgConnectOptions`](https://docs.rs/sqlx/0.9.1/sqlx/postgres/struct.PgConnectOptions.html), [`PoolOptions`](https://docs.rs/sqlx/0.9.1/sqlx/pool/struct.PoolOptions.html), [PostgreSQL timeouts](https://www.postgresql.org/docs/19/runtime-config-client.html)~~ |
| ~~`db/error.rs:353-385`~~ | ~~Two hand-checked codes~~ | ~~`DatabaseError::kind()` covers unique, foreign key, not-null, check and exclusion. `40P01`, `55P03` and `57014` still need `code()`~~ | ~~[`DatabaseError`](https://docs.rs/sqlx/0.9.1/sqlx/error/trait.DatabaseError.html), [error codes](https://www.postgresql.org/docs/19/errcodes-appendix.html)~~ |
| `db/anime_relations.rs:1123-1131`, `1214-1231`, `1280-1291` | Query per cross-reference | One statement over `UNNEST($1::text[], $2::text[])`. The upserts can keep `ON CONFLICT DO SELECT` (new in PostgreSQL 19, already used here) | [`INSERT`](https://www.postgresql.org/docs/19/sql-insert.html), [array functions](https://www.postgresql.org/docs/19/functions-array.html) |
| `db/anime.rs:275`, `db/episode.rs:269`, `db/character.rs:216` | Read text, then `.parse()` | Column override `AS "provider!: Provider"`, using the `Type` and `Decode` already in `echora_domain/src/sql.rs` | [`sqlx::Type`](https://docs.rs/sqlx/0.9.1/sqlx/trait.Type.html) |
| ~~`db/graph_projection.rs:12-32`~~ | ~~Hand-written FNV-1a~~ | ~~`hashtextextended`, already used for the crate's other locks. It changes the lock keys, so old and new servers would not exclude each other during a rolling deployment. That is safe before launch, so it is part of ECHO-203~~ | ~~[Advisory lock functions](https://www.postgresql.org/docs/19/functions-admin.html)~~ |
| ~~`svc/outbox_relay.rs`~~ | ~~Polling every second~~ | ~~`PgListener` with `pg_notify`. Polling stays as a slower fallback, since notifications are lost while disconnected (ECHO-215)~~ | ~~[`PgListener`](https://docs.rs/sqlx/0.9.1/sqlx/postgres/struct.PgListener.html), [`NOTIFY`](https://www.postgresql.org/docs/19/sql-notify.html)~~ |

**Checked and left alone:**

- `pg_advisory_xact_lock` is correct. sqlx's `PgAdvisoryLock` holds only session-level locks, which outlive a rollback ([explicit locking](https://www.postgresql.org/docs/current/explicit-locking.html)).
- The source material cross-reference statement (`db/anime_relations.rs:1034-1057`) updates conditionally, which `DO SELECT` cannot do.

### gRPC and Protobuf

| Where | Today | Built-in | Reference |
| --- | --- | --- | --- |
| ~~`svc/main.rs:113`~~ | ~~No request limit~~ | ~~`Server::timeout`. In 0.14.9 an expired request returns `CANCELLED`, which `update_service` treats as retryable. Set it below the caller's 30 s~~ | ~~[`Server`](https://docs.rs/tonic/0.14.9/tonic/transport/server/struct.Server.html)~~ |
| ~~`svc/main.rs:92-95`~~ | ~~Health registered for the health service~~ | ~~`set_serving::<PostgresServiceServer<PostgresGrpcService>>()`, and `set_service_status` with `NotServing` on shutdown, then `clear_service_status`, since an open health watch keeps the server from stopping~~ | ~~[`HealthReporter`](https://docs.rs/tonic-health/0.14.9/tonic_health/server/struct.HealthReporter.html), [gRPC health checking](https://grpc.io/docs/guides/health-checking/)~~ |
| `svc/service.rs:80-93` | Error details only as text | `tonic_types::StatusExt` for typed details. **Optional:** needs a new direct dependency, and no caller reads details today | [`StatusExt`](https://docs.rs/tonic-types/0.14.9/tonic_types/trait.StatusExt.html) |
| ~~`crates/echora_protos/build.rs:4-8`~~ | ~~Five `rerun-if-changed` lines~~ | ~~One line for the `../../protos` directory, which Cargo scans. It would also rerun for unrelated protos~~ | ~~[Build scripts](https://doc.rust-lang.org/cargo/reference/build-scripts.html)~~ |
| `crates/echora_protos/build.rs:13` | `bytes` fields become `Vec<u8>` | `prost_build::Config::bytes` for `PageResponse.body` | [`Config`](https://docs.rs/prost-build/0.14.6/prost_build/struct.Config.html) |

**Two built-ins that do not do what their names suggest:**

- `emit_rerun_if_changed` in `tonic-prost-build` 0.14.9 is stored but never read, so the manual `rerun-if-changed` output is still needed.
- The `chrono` feature of `prost-types` 0.14.6 converts only `Duration`, not `Timestamp`. `to_proto_timestamp` already uses the best available route, [`Timestamp: From<SystemTime>`](https://docs.rs/prost-types/0.14.6/prost_types/struct.Timestamp.html). `parse_proto_timestamp` (`svc/anime_mapping.rs:480-488`) has no direct replacement that keeps its range checks.

No Temporal built-in is missing, because neither crate uses Temporal and neither should. The contract with the Update Service is in [[update_service#gRPC status codes are the retry contract|Update Service]].

## Performance Options

Rows without a number were not benchmarked. Measure those before doing any of them for speed. The numbers are medians on a laptop with 36,101 works, 452,129 episodes and simulated characters. ECHO-212 decides which are worth making, with the benchmark of ECHO-136 (`docs/postgres_service_benchmark_plan.md`).

| Option | Gain | Trade-off |
| --- | --- | --- |
| Batch the company statements (M9, ECHO-134) | Three round trips instead of three per cross-reference. For 44 company pages the locks and lookups fall from 3.3 to 0.3 ms, and from 25.2 to 1.6 ms with eight saves at once | Must keep the sorted lock order, or saves can deadlock. No test covers two saves sharing a company at once, see [[#Regression risk]] |
| ~~Index `episode(anime_id)` (ECHO-319)~~ | ~~`episode_number_uniq` also starts with the work but leaves out deleted episodes, which loads and saves read, so each of them read the whole table. With the index, a changed `SaveAnime` falls from 44.1 to 13.4 ms and `LoadAnime` from 57.6 to 26.9 ms~~ | ~~4 MB, and about 1 ms more for each 1,000 new episodes. An index that also holds the episode numbers is no faster in practice and takes 29 MB~~ |
| Index for a provider's due pages, on work pages only | `list_due_pages` falls from 47 to 0.10 ms with half the pages due, and from 32 to 9 ms with none due | 9.5 MB, and every page fetch gets slower, since a fetch changes `fetched_at` and no index holds that column today. PostgreSQL uses the index only when the query also says `entity_type = 'anime'`. The query runs about ten times a day, so it is worth adding only if the query becomes slow or frequent |
| ~~Narrower index for upcoming episodes (ECHO-319)~~ | ~~0.20 to 0.12 ms, and the index shrinks from 9.2 MB to 168 kB~~ | ~~Must match the query's condition~~ |
| Two queries in `list_due_entities`, one for due entities and one for a raised `merge_version` (ECHO-212) | With 2.26 million episodes and nothing due, 294 to 0.6 ms | At today's size the slowest case is 387 ms, far below the 10 s limit. One combined query does not help, and takes 1.7 s after a version is raised |
| Recompute related works' edges in one statement (ECHO-212) | 18.0 to 10.1 ms for 70 related works, 132 to 68 ms for 477 | A version written with `OR` was slower on a batch of 500 works, 3,336 against 1,219 ms |
| Joins in place of the company subqueries (ECHO-212) | None, 0.26 ms either way | Harder to read |
| Set the next refresh of finished works to `infinity` (ECHO-212) | The daily sweep may no longer read past them | Every place that reads or sets the next refresh must handle the value |
| Add `id` to the `*_merge_requested_idx` indexes and leave out deleted rows (ECHO-212) | Fewer rows read when listing requested merges | Larger index entries, and the query must match the index's condition |
| Join a character's works once in `read_visible_character`, which joins them twice in a row (ECHO-212) | One join less | None known |
| Look up partial links by page in `read_partial_holders_by_page`, which checks every link for every page | 0.85 ms with today's 157 links, 215 ms with 20,000 | Worth doing only when partial links grow into the thousands |
| ~~Batch outbox inserts (L8, ECHO-205)~~ | ~~One round trip per kind of entity a change notifies~~ | ~~Must keep insertion order, since the relay publishes in that order~~ |
| ~~Decompress after the snapshot ends (M6, ECHO-204)~~ | ~~Shorter transactions, no stalled workers~~ | ~~Holds compressed rows in memory briefly~~ |
| `Bytes` for page bodies (ECHO-212) | No body copy when decoding | Field type changes for every Rust caller |
| Combine reads in `read_visible_anime` (about 17 to 23 queries in sequence, ECHO-212) | Fewer round trips | Larger queries that are harder to read; a snapshot uses one connection, so they cannot run in parallel |
| Replace correlated subqueries (`db/anime_reads.rs:878-886`, `934-939`) with a join (ECHO-212) | Fewer index lookups | Check with `EXPLAIN ANALYZE` first |
| ~~Separate pool for the relay (ECHO-197)~~ | ~~A busy service cannot starve the relay~~ | ~~One more connection per replica~~ |

**Strengths to keep:** one owned transaction per use case with a documented lock order, read-only repeatable-read snapshots, a lease-fenced outbox using `FOR UPDATE SKIP LOCKED`, no open transaction during NATS calls, compile-checked SQL, and writes that touch only changed rows.

### Kept simple on purpose

- **Advisory locks.** `lock_advisory_keys` takes all its locks in one statement and one fixed order, so it needs one round trip and two callers cannot deadlock.
- **Episode sync.** `episode_sync.rs` reads in bulk, compares in memory and writes only the changed rows.
- **Saving lists.** Rows are deleted, inserted and updated in place, and unchanged rows are not written. This avoids the full scans of `MERGE` and needless dead rows.
- **Record hashes.** `record_hash.rs` hashes ordered maps, so the hash never depends on the order of a `HashMap`. Its cost is small beside the database and the network.
- **Relation types of a pair.** `resolve_pair_relation_types` loops over at most 180 relations, and usually 2 to 10.
- **Fixed lists.** `provider.rs`, `entity_type.rs` and `streams.rs` search lists of at most 29 entries, where a loop is as good as a map.

## Tests

> **Linear:** ECHO-195, ECHO-214

The two crates have 399 tests, all against real PostgreSQL and NATS, with no mocks: 223 in `crates/postgres_db/tests`, 60 inline in `postgres_db`, 111 inline in `postgres_service`, and 5 in `crates/postgres_service/tests/server.rs`. A further 55 doctests run with them.

The baseline for the refactors, at commit `ee93fb3e`, against throwaway PostgreSQL 19 and NATS 2.15.3 containers with `SQLX_OFFLINE=true`:

| Check | Result |
| --- | --- |
| `cargo fmt --all --check` | Pass |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | Pass |
| `cargo test -p postgres_db -p postgres_service --locked` | 454 passed, 0 failed, 0 ignored (399 tests and 55 doctests) |

Coverage was not measured for this baseline. CI requires at least 99% line coverage.

### What the suite pins, by area

| Area | Behaviour that must survive |
| --- | --- |
| Anime save | An unchanged hash writes no content, but records `merge_version` and clears the merge request. A refused save writes no child rows. Changed saves touch only changed rows. AI-only fields survive a save |
| Episodes | An episode missing from a save is deleted only when nothing else holds it, and a returning one is restored. Unchanged episodes stay unlocked. Differences below a microsecond are not changes. "Aired" is notified once, never for a future or unset date |
| Characters | A save that names a page waits for a link in progress on it. Graph edges follow page ownership. Unmerged characters get version bumps but no events |
| Page links | Create, relink and delete are safe to retry: a retry reports no change and sends no second event. Swaps work in one request. Refusals name the page and the rule |
| Provider pages | Page rows locked by others are skipped where the page is not owned. Older observations do not overwrite newer ones. Repeated "not found" answers open one review, and a successful fetch closes it |
| Scheduling | Backoff doubles from two hours up to 168 hours and resets on success. Due rules depend on status, age and merge version. A merge request is cleared only when the refresh saw it. Paging uses a cursor with sub-second times |
| Airing | Hiatus, rerun, episode 0, undated, finished, retry window and already-notified cases are each fixed |
| Relay | Nothing is claimed while NATS is down. A missing stream releases rows without counting a failure. A refused row is parked at 10 failures and counted in a metric. The relay restarts after a panic |
| gRPC mapping | An unknown stored value gives `INTERNAL`. A related link with an invalid address is skipped with a warning, but the work's own invalid page is refused. Companies and source materials without a usable link are dropped |
| Reads | Lists sort by code point, not by locale. A work that was never merged, or was deleted, is not found |
| Schema | Migrations can run twice. Every identifier is under 63 bytes, which also applies to any new index |

### Behaviour that must not change

| Contract | Guard tests |
| --- | --- |
| Stored event bytes | The `encode_event_*_reads_and_writes_stored_outbox_bytes` tests in `postgres_service` |
| Event order, version and ID | `save_and_delete_rpcs_store_every_catalogue_event_field_in_order`, `save_anime_changed_status_stores_every_notification_field_after_catalogue_event` and `mark_episode_aired_stores_every_notification_field` in `postgres_service`, `load_and_save_anime_enforce_versions_hashes_visibility_and_outbox`, `load_and_save_anime_full_lifecycle`, `save_episode_handles_create_noop_update_and_version_conflict` |
| Event and save share one transaction time | `save_anime_timestamps_share_transaction_time`, `save_episode_timestamps_share_transaction_time` |
| Events for dependent works and characters | `create_anime_links_source_pages_notifies_relating_works_and_characters`, `delete_anime_cleans_links_relations_edges_notifies_dependents_and_supports_retry` |
| Page key bytes and timestamps | `page_key_proto_keeps_wire_format` in `echora_domain`, `to_proto_timestamp_keeps_seconds_and_nanos_before_and_after_epoch` |
| Enum text matches the lookup tables | `lookup_text_every_proto_enum_value_exists_in_lookup_table`, `lookup_text_every_relation_enum_value_exists_in_lookup_table`, `graph_edge_shape_lists_relations_inverses_company_roles_and_fixed_links_both_ways` |
| Lock order | All `*_never_deadlocks` tests, `save_anime_related_works_saved_together_never_deadlock`, `save_anime_two_anime_sharing_rows_saved_at_once_both_succeed`. **None shares a company or source material** |
| Lock key text | Tests take the same locks with raw SQL, such as `mal:anime:21` and `source_material_xref:mal:N`. `recompute_anime_pair_graph_edges_waits_only_for_locks_of_given_pairs` takes `anime_pair:<lower id>:<higher id>` the same way |
| Only changed rows are written | `save_anime_changed_values_rewrite_only_their_rows_and_read_back`, `save_anime_removed_entries_delete_only_their_rows`, `save_anime_changed_member_count_rewrites_only_its_statistics_row`, `sync_anime_episodes_bulk_diff_skips_locks_on_unchanged_and_handles_restore_and_conflicts` |
| Relay claims | `claim_outbox_rows_concurrent_relays_never_claim_same_row`, and the outbox relay suite |
| Approval lifecycle | `decide_approval_*`, `store_page_tracks_failures_and_dead_page_reviews`, `store_page_closes_open_dead_page_approval_on_recovery`, `dead_page_review_*` |
| Company and source material identity, one save at a time | `save_anime_shared_xrefs_reuse_stored_source_material_and_company`, `save_anime_xrefs_naming_two_stored_rows_returns_invalid_argument`, `save_anime_and_link_page_persist_relations_xrefs_and_graph_edges` |
| Real merge output reads back unchanged | `save_anime_recorded_merge_of_real_pages_reads_back_as_merged`, using a recorded enrichment result |
| What a record hash ignores and tracks | `compute_save_record_hash_*`, `compute_save_character_hash_ignores_order_and_read_fields_and_tracks_content`, the `compute_save_*_each_cleared_field_changes_hash` tests and the `record_hash` unit tests |
| Fixed hash values | `compute_save_*_keeps_fixed_hash`, `compute_responses_hash_keeps_fixed_hash_and_ignores_order` |
| Query plan | `read_episode_airing_reads_only_rows_of_its_episode_and_work`. No other query has one |

### Tests that must be changed on purpose

These pin behaviour that a planned fix changes. A failure here is expected; a failure elsewhere is a regression.

| Fix | Tests |
| --- | --- |
| ~~H1~~ | ~~The two stored-byte tests move with the encoder. Their bytes must not change~~ |
| ~~H2~~ | ~~None. `every_rpc_database_failure_returns_internal` checks only codes. `display_captured_backtrace_follows_summary` must **not** change. `map_db_error_unique_violation_returns_failed_precondition` needs the constraint name in the message, and `map_db_error_maps_precondition_failed_to_failed_precondition` needs the refusal text, so only the `INTERNAL` message can become fixed text~~ |
| ~~M2~~ | ~~The two `store_page_*` approval tests, which compare proposal bytes, and `decide_approval_invalid_request_returns_error`~~ |
| ~~M3~~ | ~~`error_kind_predicates_match_variants` and `map_db_error_maps_error_kinds_to_expected_grpc_codes` (both pin `PoolTimedOut`), `every_rpc_database_failure_returns_internal`, and `relay_batch_closed_pool_names_claim_step` if the error text changes. `from_database_error_classifies_sqlstate` needs new cases, not changed ones~~ |
| ~~M4, reported as `INVALID_ARGUMENT`~~ | ~~`load_anime_stored_invalid_episode_address_returns_invalid_argument`, `load_anime_stored_episode_page_url_not_url_returns_invalid_argument`, `helpers_reject_unknown_values_and_corrupt_gzip`~~ |
| ~~M4, reported as a database or decode error~~ | ~~`decide_approval_invalid_request_returns_error`, `build_episode_range_input_non_canonical_range_returns_decode_error_naming_song`, `approval_kind_decode_rejects_unknown_stored_value`~~ |
| ~~M4, skipped~~ | ~~`load_refresh_state_and_record_refresh_cover_all_entities_and_outcomes`, only if the malformed page key is no longer skipped~~ |
| M7 | Inline tests move with their rule. Many check exact message text, such as `relink_pages_rename_refused_requests_return_meaningful_errors` |
| ~~M8~~ | ~~The empty-character hash, and the character tests that check the `1:` prefix~~ |
| ~~M10~~ | ~~Tests that exercise only a test helper: `link_anime_source_page_*`, `concurrent_link_anime_source_page_on_mutually_related_works_never_deadlocks`, `delete_episode_soft_deletes_cleans_links_and_writes_outbox`~~ |
| ~~M12~~ | ~~`build_visible_*_unknown_*_returns_internal`, `read_enum_number_*`. With typed records these states cannot be built, so the check moves to decoding~~ |
| ~~M13~~ | ~~Read tests that compare results with `*Input` values, such as `read_visible_anime_returns_every_saved_field`~~ |
| ~~L3~~ | ~~`map_entity_type_proto_numbers_return_entity_types`, which pins the `relation_claim` text~~ |
| ~~L4~~ | ~~`build_page_observation_unset_or_unknown_key_value_lists_accepted_values`, which pins the `invalid argument: ` prefix added by the detour~~ |
| ~~L5~~ | ~~`sort_unique_strings_deduplicates_and_sorts` and `sort_unique_returns_sorted_values_once` become one test~~ |

### Regression risk

| Area | Risk | Reason |
| --- | --- | --- |
| Company batching (M9) | High | Sequential behaviour is well covered. Two saves sharing a company or source material at once are not covered at all, and that is where a wrong lock order would show |
| ~~Moving event encoding (H1)~~ | ~~High~~ | ~~Bytes, order and shared transaction time are covered. A failed save leaving no event is not~~ |
| ~~Time limits (M5)~~ | ~~High~~ | ~~No coverage, and most tests cannot give any: `#[sqlx::test]` builds its own pool, so settings made in `connect_pool` reach only the server binary tests~~ |
| ~~Record hash changes (M8)~~ | ~~High~~ | ~~Hashes are compared only with each other, apart from the empty character. A format change that rewrites every record could pass~~ |
| ~~Outbox batching (L8)~~ | ~~Medium~~ | ~~Event order is covered for a single entity, but not across several dependents. `tests/outbox.rs` covers the relay, not saving~~ |
| ~~Error mapping (M3, M4)~~ | ~~Medium~~ | ~~Well covered here; the effect on Temporal retries is in another crate. The deadlock tests accept only success or a version conflict, so do not hide `40P01` behind a retry~~ |
| Character fields as rows (ECHO-217) | Medium | The merge refuses corrections to `attributes.<name>`, since the list of correctable fields leaves out maps. Correcting a character's field needs its own table of values, which comes with the edit features |
| Moving rules to `echora_domain` (M7) | Medium | Broad coverage, but the scheduling rules live in SQL and are tested only through the database |
| Server settings (L17) | Medium | No test covers compression or message limits in `main.rs` |
| ~~Hiding test helpers (M10)~~ | ~~Low~~ | ~~`create_anime`, `relink_pages` and `delete_anime` have their own link and deadlock tests~~ |

### Missing tests

The struck-through ones are built. The others come with the change they protect.

1. ~~An `INTERNAL` status contains no driver text, and the server logs the error. (ECHO-196)~~
2. ~~`40P01`, `23001`, `23502`, `23P01`, `55P03` and `57014` are classified as intended. (ECHO-198)~~
3. ~~A blocked statement ends at the configured limit and its connection returns to the pool. The test must use `connect_pool`, not the pool from `#[sqlx::test]`. (ECHO-197)~~
4. ~~The database refuses a second open review for one page, without relying on the advisory lock. (ECHO-200)~~
5. ~~A fixed hash for a filled-in anime, episode and character. (ECHO-195)~~
6. ~~An oversized gzip body is refused. (ECHO-204)~~
7. ~~Health status by service name, and on shutdown. (ECHO-201)~~
8. ~~A failed save leaves no outbox row. Existing rollback tests check entity rows only. (ECHO-195)~~
9. Two concurrent saves sharing several companies and source materials, listed in opposite orders, both succeed and create each shared row once. (ECHO-134)
10. ~~One save that notifies several dependents writes its events in a fixed order. (ECHO-195)~~
11. ~~`ListAnimeSourcePages` during a database failure. It is the only one of 26 RPCs missing from `every_rpc_database_failure_returns_internal`. (ECHO-195)~~
12. ~~Corrections in the Enrichment Service: a list field, a map key, a single value and `episode_number`. The first and last pin behaviour that ECHO-132 changes on purpose. (ECHO-195)~~

### Problems in the tests themselves

~~ECHO-214 fixes these, apart from the test-only functions, which are ECHO-206.~~

- ~~`svc/service.rs` holds about 2,600 lines of inline tests, some with raw SQL that repeats schema knowledge. Moving them to `crates/postgres_service/tests/` would help navigation, but tests of private functions must stay inline.~~
- ~~`scheduling_and_read_rpcs_cover_success_and_error_paths` calls most of the RPCs in one test, so one early failure hides the rest. Split it before changing scheduling.~~
- ~~Test-only public functions (M10) act as fixtures in most integration files and in `svc/service.rs`. `test-util` is the right home.~~
- ~~`save_character_named_page_being_linked_waits_for_link` relies on a 300 ms sleep. On a slow machine it can pass without proving the wait.~~
- Using real services instead of mocks is a strength and should stay.

## Security

Nothing is authenticated in local development. Before any shared deployment:

- **Mutual TLS between services.** Each service has a certificate, so a server knows which service is calling. This is the standard identity for service-to-service gRPC. (P-ECHO-21)
- **One service, permissions per method.** (ECHO-232) `PostgresService` stays one service. An interceptor checks the caller's identity against a table of the methods each caller may use, keyed by the full method name (`/postgres_service.v1.PostgresService/DeleteAnime`), and denies anything not in the table. A CI test compares the table with the proto, so a new method cannot ship without an entry. The backend, for example, gets reads only, and only the Update Service gets the saves, relinks and deletes. The Agent Service gets the page pair judgment methods (ECHO-169) and the agent methods it calls, from `ListEntityFieldStates` to `ListEntitiesForAgentFill` (and `ClearAiFieldValues` when built), and the feel pass script gets the feel methods, see [[agent_service#PostgreSQL Service methods|Agent Service]]. The review page gets the review, approval and correction methods. The users service gets three reads, `ListAnimeByIds`, `GetAnimeRedirect` and `FindEntitiesByPages`, and no write. Splitting reads and writes into two services would give coarser rules for the same protection, at the cost of a second proto and client. (P-ECHO-21)
- **NATS accounts.** One account per service, and only the PostgreSQL Service may publish catalogue and notification subjects. Consumers confirm a delete by reading back, so a forged delete changes nothing. (P-ECHO-21)
- **`RunPipeline` is removed** from the Enrichment Service first. It accepts any file path from its caller. (ECHO-123)

## Backups and Restore

PostgreSQL holds the only copy of what cannot be fetched again: entity IDs, review answers, approved corrections and AI-written text.

- **PostgreSQL** gets point-in-time recovery: a base backup plus continuous archiving of its write-ahead log, so it can be restored to any moment. OVHcloud's managed PostgreSQL provides it for the last 14 days, and a nightly encrypted dump in Cloudflare R2 covers days 15 to 30. (ECHO-307)
- **Qdrant needs no backup.** The vector service's comparison job rebuilds it from PostgreSQL (see [[event_driven_architecture#3. The vector service reacts|Event-Driven Architecture]]). (ECHO-121)
- **NATS needs no backup.** It holds only notices, and PostgreSQL is current.
- **Temporal's databases** can be lost.
  - ~~The Update Service creates the `RefreshTrigger` search attribute at startup if it is missing. (ECHO-95)~~
  - The Update Service creates its schedules at startup if they are missing. (~~ECHO-117~~, ~~ECHO-118~~)
  - The next sweep picks up refreshes that were in flight. (~~ECHO-117~~)

**Order of a restore.** The backup is restored into a new, empty database while the old one keeps answering reads. Then the services move over in this order. (ECHO-307)

1. Stop the services that write, `update_service` and `review_page`, and wait until their pods are gone. Until then one could still write to the old database.
2. Restore into the new database.
3. Note the names of the running `postgres_service` pods, then move `postgres_service` to the new database with one `helm upgrade --wait`. Its outbox relay stays on.
4. Wait until the old `postgres_service` pods are gone. `helm upgrade --wait` returns as soon as the new pods are ready, which is earlier.
5. Run the vector service's comparison job until it finishes. (ECHO-121)
6. Start `update_service` and `review_page` again.

The writers wait for the comparison job because of version numbers. After a restore to an earlier moment, Qdrant may hold versions newer than PostgreSQL. A save made too early could reach a version number Qdrant already has, with different content, and the comparison job would see equal versions and skip it. The job repairs every point whose version differs, not only older ones. (ECHO-121)

The full steps, with checks and commands, are in [[platform_infrastructure|Platform Infrastructure]], section 12.2.

~~Outbox IDs are UUIDv7, so rows written after a restore never reuse an ID that NATS's deduplication would drop. (ECHO-106)~~

## Database Layout

- ~~In development, one PostgreSQL cluster holds the catalogue database, `echora`. (ECHO-93)~~
- ~~In development, Temporal runs as the CLI dev server with its own file database, so it needs no PostgreSQL. (ECHO-95)~~
- In production, Temporal's databases get a cluster of their own, or at least their own connection budget. Temporal writes and vacuums heavily, and its spikes must not slow the catalogue's queries or trip the 2-second graph timeout. (P-ECHO-21)
- The users service gets its own database when it is built, so catalogue and user data never share an owner. (P-ECHO-17)
- Tables are described in [[Database Schema|Database Schema]].

---

## Public Read API, Typeahead, Redirects & Schema Contracts

> Planned under `P-ECHO-10` (*PostgreSQL Service*) and `P-ECHO-22` (*Knowledge graph*). Sections and decisions numbered 1–6 are in [[backend_service|Backend Service]], except the ones in this section.

### Typeahead, Filter Facets & Merged-Anime Redirect Decisions — ECHO-243, ECHO-244, ECHO-284, ECHO-246

##### Sub-Decision 1.1A — Instant Typeahead / Autocomplete Engine (`[Decided]` → Option 1) — ECHO-284, ECHO-297

> **Decision (`[Decided]`):** Adopt **Option 1** — new PostgreSQL unified `anime_search_name` projection table (see [[Database Schema#Works|Database Schema]], maintained transactionally on save, delete, and first merge) with `is_nsfw boolean NOT NULL` stored directly on the table (partial indexes `WHERE NOT is_nsfw` for the 95%+ safe-mode default), indexed with `lower(name) text_pattern_ops` B-tree (for 1–2 char prefixes) + `gin_trgm_ops` GIN **`WITH (fastupdate = off)`** (for 3+ char infix/typos without pending-list flush spikes; plus `company.name` autocomplete) under a verified UTF-8/ICU locale (`SHOW lc_ctype` checked at OVHcloud provisioning; `#[sqlx::test]` covering `"進撃"`, `"フリーレン"`, `"86"`, `"aot"`), paired with a BFF hot-prefix cache in `crates/backend`. *Documented limit (`F-09`, `SDR-06`):* 2-character CJK queries match title starts only (`similarity('進撃の巨人','進撃') = 0.29 < 0.30` on dev PG 19; `pg_bigm` is confirmed unavailable on OVHcloud Managed PostgreSQL, which does not allow installing unsupported extensions). Rejected Options 2–4 (dedicated search engine adds a 5th datastore for ~40k rows; BGE-M3 wastes ML compute on partial keystrokes; deferring degrades day-one UX). Exact DTOs and GraphQL/gRPC contracts will be specified in Phases 4 and 5.

| Option | Algorithmic & Infra Cost | System-Wide Trade-Offs & Ripple Effects |
|---|---|---|
| **Option 1 *(Selected)*: PostgreSQL unified projection table (`anime_search_name` maintained transactionally inside `SaveAnime`/`DeleteAnime`, matching `graph_edge`) with `lower(...) text_pattern_ops` B-tree + `gin_trgm_ops` GIN + BFF hot-prefix cache** | **1–15 ms** (single index scan; `<1 ms` on BFF cache hit), **zero ML/GPU compute**, zero extra datastore (40k anime fit in a few MB of Postgres `shared_buffers`). | **Pros:** Maximizes efficiency on *any* machine—never wastes a 568M-param BGE-M3 transformer pass on partial keystrokes (`"f"`, `"fr"`, `"fri"`) or 5–10× keystroke bursts; **single unified table avoids the 5-branch `UNION ALL` planner trap** (where Postgres scans `anime`, `anime_title`, `anime_synonym` separately and sorts in memory before `LIMIT`); `text_pattern_ops` handles 1–2 char prefixes & 2-char Kanji (`"86"`, `"進撃"`) while `gin_trgm_ops` handles 3+ char infix & typos; ACID-consistent with `anime_visible`; deterministic ranking (exact → prefix → trigram, tie-broken by popularity/`score_weighted`). **Cons:** Adds `anime_search_name` projection maintenance inside `postgres_db` (same transactional pattern as `graph_edge`), 2 `PostgresService` RPCs, and simpler typo-cost tuning than a dedicated search engine (no 2-char arbitrary Kanji *infix* matching unless `PGroonga` is added later). |
| **Option 2 *(Rejected)*: Dedicated Search Engine (Meilisearch / Typesense)** | **<5 ms** queries, but adds a **5th stateful datastore** + sync pipeline. | **Pros:** Best-in-class typo tolerance, highlighting, and ranking tuning out of the box. **Cons:** Heavy operational tax for ~40k rows—requires a new NATS consumer, drift-reconciliation job, backups, and monitoring, with eventual consistency + split-brain failure modes. |
| **Option 3 *(Rejected)*: Route Typeahead through `VectorService` (BGE-M3)** | Transformer forward pass on every keystroke (**O(model)** vs. **O(log N)**). | **Pros:** Zero new `PostgresService` RPCs/indexes. **Cons:** Algorithmically mismatched on *any* hardware—burns GPU/CPU inference & batching slots on 5–10× partial-prefix bursts, poor partial-word prefix recall (`"Stei"`, `"86"`), and eventual consistency lag with Qdrant. |
| **Option 4 *(Rejected)*: Defer Typeahead in Milestone 1 (Submit-only Traditional Search)** | Zero Milestone 1 SQL/index work. | **Pros:** Smaller initial `PostgresService` scope. **Cons:** Worse UX on day one and pushes simple navigational lookups (*"go to Frieren"*) onto full BGE-M3 semantic searches anyway. |

##### Sub-Decision 1.1B — Filter Facets (`ListFilterFacets`) — `[Decided]` → Option A — ECHO-244, ECHO-297

> **Decision (`[Decided]`):** Adopt **Option A** — Global `PostgresService.ListFilterFacets` for dynamic open tables (`genre`, `tag`, `theme` + description, `demographic`, `content_warning`, approved `atmosphere`/`mood`, plus `min_year`/`max_year`), scoped to `anime_visible` with global visible-work counts. Fixed canonical enums (`anime_type`, `anime_status`, `anime_rating`, `anime_season`, `source_material_type`) come directly from GraphQL/TypeScript codegen. Rejected Option B (per-click cross-filtered counts) and Option C (hardcoded frontend lists). Exact caching layers, TTLs, and invalidation mechanics will be finalized in Phases 2–3.

> `genre`, `tag`, `theme`, `demographic` and `content_warning` hold one row per word: the key every spelling shares, the word's one label and the rank of the spelling it came from. Works link to the key. So a facet groups by key and shows the label, a filter sends keys, and the same word never appears as two facets (`Aliens`/`alien`) (~~ECHO-191~~) (~~ECHO-225~~).

Fixed enums (`anime_type`, `anime_status`, `anime_rating`, `anime_season`, `source_material_type`) are **already compiled into GraphQL enums** via `anime.py` → `anime.proto` → TypeScript codegen—no facet RPC is needed for them. Open data-driven tables (`genre`, `tag`, `theme` + description, `demographic`, `content_warning`, and later approved `atmosphere`/`mood` feel terms + `min_year`/`max_year`) cannot be static enums. All 7 junction tables already have covering indexes (`anime_genre_genre_key_idx`, `anime_tag_tag_key_idx`, `anime_theme_theme_key_idx`, `anime_demographic_demographic_key_idx`, `anime_content_warning_content_warning_key_idx`, `anime_atmosphere_atmosphere_idx`, `anime_mood_mood_idx`) in migration `0004`.

| Option | Freshness & Load | System-Wide Trade-Offs & Ripple Effects |
|---|---|---|
| **Option A *(Selected)*: Global `PostgresService.ListFilterFacets` for dynamic tables only (scoped to values present on `anime_visible`, with global visible-work counts; cached in BFF—details in Phases 2–3)** | **~1 ms** on cache hit; ~1 lightweight DB query per cache window globally (single-flight coalesced). | Always stays in sync when enrichment discovers new tags/themes or the feel pass approves new `mood`/`atmosphere` terms (zero frontend redeploys); hides zero-result dead tags; global counts let the sidebar sort popular tags first and show theme descriptions + exact `min_year`/`max_year` slider bounds. **Explicitly avoids dynamic cross-filtered facet recalculation** (which would force uncacheable multi-table `GROUP BY` queries on every filter click). |
| **Option B *(Rejected)*: Dynamic cross-filtered facet counts (recomputed per active filter combination)** | High DB load (multi-table `GROUP BY` per filter click; combinatorial cache explosion). | Shows exact remaining counts for every tag given active filters, but adds heavy PostgreSQL CPU pressure for marginal gain on a 40k catalogue. |
| **Option C *(Rejected)*: Hardcoded facet JSON lists in Frontend** | Zero backend queries. | Immediately drifts from DB tables, breaks silently on typos/renames, and requires frontend redeploys whenever new feel terms or tags appear. |

#### `Decision 1.2` — Merged-Anime Redirect Contract (`GAP-3`) — `[Decided]` → Option A — ECHO-243, ECHO-246, ECHO-297

> **Decision (`[Decided]`):** Adopt **Option A** — keep `PostgresService.GetAnime` returning `NOT_FOUND` on deleted/merged works (preserving Google AIP uniformity and `VectorService`'s deletion-confirmation contract), and add a dedicated `PostgresService.GetAnimeRedirect(anime_id)` RPC encapsulating the bounded multi-hop `A → B → C` CTE against `anime_visible` and returning `(target_anime_id, is_permanent)` where `is_permanent = bool_and(deleted_at + interval '30 days' <= now())` across every walked hop (`H-03`, `H-05`). `crates/backend` caches redirects (`60 s` while temporary, `24 h` once permanent) and returns the GraphQL union `AnimeLookupResult = Anime | AnimeMoved | EntityNotFound`; the web frontend emits HTTP `307` (`Cache-Control: public, max-age=300`) during the 30-day unmerge window and `301`/`308` (`Cache-Control: public, max-age=86400`) after 30 days, or SPA route redirect. Rejected Option B (`ErrorInfo` metadata on every 404) and Option C (`oneof` / transparent server-side following).

*Verified against:* Google API Improvement Proposals (**AIP-122**, **AIP-136**, **AIP-164**) and existing `GetAnime` callers (`VectorService` confirms deletion via `GetAnime` → `NOT_FOUND` per `docs/architecture/event_driven_architecture.md`).

**Layer Separation for Redirects (No HTTP Leakage into gRPC):**
- **`PostgresService.GetAnime(id)`:** Pure visible-entity lookup (`anime_visible` or `NOT_FOUND`). Knows nothing about redirects or HTTP. (ECHO-246)
- **`PostgresService.GetAnimeRedirect(id)`:** Walks multi-hop `merged_into_anime_id` chains (`A → B → C`) via a bounded recursive CTE with cycle protection, verifying the final target is in `anime_visible`, and returns `optional string target_anime_id` (no HTTP concepts). (ECHO-243, ECHO-246)
- **`crates/backend` (`Query.anime(id)`):** Checks BFF cache (`anime:<id>`, then `redirect:<id>`); on cache miss calls `PostgresService.GetAnimeDetail` over gRPC (never PostgreSQL directly), and only on `NOT_FOUND` calls `PostgresService.GetAnimeRedirect` over gRPC. Returns nullable `AnimeLookupResult` (`Anime | AnimeMoved { targetAnimeId, isPermanent } | EntityNotFound`); **`EntityNotFound` → SSR `404`**, **`AnimeMoved { isPermanent: false }` (`< 30 d`) → SSR `307` (`Cache-Control: public, max-age=300`)**, **`AnimeMoved { isPermanent: true }` (`>= 30 d`) → SSR `301`/`308` (`Cache-Control: public, max-age=86400`)**, and **`null` + non-empty `errors[]` → SSR `5xx` (never `404`)**. (ECHO-239, ECHO-297)
- **Responsive Web Frontend (SSR / Router):** Receives `AnimeMoved { targetAnimeId, isPermanent }` and performs the actual browser redirect (`307` during the 30-day unmerge window, `301`/`308` once permanent during SSR with explicit `Cache-Control`, or client-side router replace in SPA mode). (ECHO-297)

| Option | Round-Trips on Merged ID | Contract & Cross-Service Impact |
|---|---|---|
| **Option A *(Selected)*: Keep `GetAnime` returning `NOT_FOUND` + add `GetAnimeRedirect(anime_id)` RPC (cached in BFF)** | **0 gRPC calls** on `redirect:<id>` cache hit; **2 gRPC calls** (`GetAnime` → `GetAnimeRedirect`) on cold uncached 404/merged hit (<5 ms on internal LAN). | **Standard BFF/Gateway resolver convention (`ResolveResource` / `GetAnimeRedirect`).** Preserves `GetAnime`'s `NOT_FOUND` deletion-confirmation contract for `VectorService` without paying for redirect-chain SQL on every 404. Strongly typed proto message; clean isolation of multi-hop `A → B → C` CTE; **also directly reusable by Milestone 5 `UsersService`** to repair merged watchlist IDs without fetching full `VisibleAnime` payloads. *(Negative caching for unknown 404 UUIDs protects against bot scans in Phase 3.)* |
| **Option B *(Rejected)*: Keep `GetAnime` returning `NOT_FOUND` + carry `merged_into_anime_id` in gRPC Rich Error Model (`google.rpc.ErrorInfo`, via `tonic-types`)** | **1 gRPC call** even on cold miss. | **Also an idiomatic gRPC convention** (Google Rich Error Model: `Code::NotFound` + `ErrorInfo { reason: "ANIME_MERGED", metadata: { "target_anime_id": "..." } }`). Preserves `VectorService`'s `NOT_FOUND` check without altering `GetAnimeResponse`. **Trade-off:** Runs redirect SQL on *every* `GetAnime` 404 (including `VectorService` delete confirmations), relies on `ErrorInfo` decoding instead of a typed RPC, and Milestone 5 `UsersService` still needs a lightweight redirect lookup without loading full `Anime` records. |
| **Option C *(Rejected)*: `oneof` inside `GetAnimeResponse` or transparent server-side following (`GetAnime(A)` returning `OK` with `Anime B`)** | 1 gRPC call | **Rejected:** Both break `VectorService`'s deletion-confirmation rule (`event_driven_architecture.md`: `VectorService` only deletes Qdrant point `A` when `GetAnime(A)` returns `NOT_FOUND`—returning `OK` leaves stale duplicate point `A` in Qdrant forever!). Transparent following without canonical redirects also creates duplicate SEO URLs (`/anime/A` and `/anime/B`). |


### Canonical Popularity, Browse Indexes, Adult-Content SQL Rules & Weekly Stats History

- **Canonical Popularity, NULL-Safe Keyset Indexes & Hidden Gems (`R-14`, `F-09`):** (ECHO-230, ECHO-237, ECHO-244)
  - **Computed in `MergeAnime` (Python, beside `merge_score`):** Computes `popularity_members` as **`MAX(members)`** across providers reporting `members` (MAL, AniList, Kitsu, AnimeSchedule — honestly documented as MAL-led, with `NULL` when no provider reports `members` and **no `scored_by` fallback** so units are never mixed) plus **`total_scored_by`** (`sum(scored_by)`). Both are added to `anime.proto` and stored as columns on `anime` inside `SaveAnime` on each weekly sweep/refresh. (ECHO-230, ECHO-237)
  - **NULL-safe `BrowseAnime` keyset partial indexes (`WHERE merged_at IS NOT NULL AND deleted_at IS NULL`, matching `anime_visible` and `anime_refresh_order_idx`):** (ECHO-244)
    - `POPULARITY_DESC` (default): `(coalesce(popularity_members, -1) DESC, id DESC)` (ECHO-244)
    - `SCORE_DESC` & `HIDDEN_GEMS`: `(coalesce(score_weighted, -1.0) DESC, id DESC)` (ECHO-244)
    - `RELEASE_DATE_DESC` ("Newest Releases" adds `aired_from <= now()`): `(coalesce(aired_from, '-infinity'::timestamptz) DESC, id DESC)` (ECHO-244)
    - `RELEASE_DATE_ASC` ("Upcoming" adds `aired_from > now()`): `(coalesce(aired_from, 'infinity'::timestamptz) ASC, id ASC)` *(same sort direction on both tuple columns so single row-value keyset predicates `(coalesce(col, sentinel), id) > ($1, $2)` match index order cleanly with undated works last)* (ECHO-244)
    - Every sort uses exact index expressions in `ORDER BY` and single row-value keyset predicates. **Split verification (`SDR-11` — supersedes tiny-table `EXPLAIN` assertions):** (1) `#[sqlx::test]` verifies keyset **correctness** per sort × `{unfiltered, common filter, rare filter, rare combination}` (every matching work returned once, in exact order, across `NULL` boundaries); (2) the realistic-data `ECHO-136` benchmark run (`docs/postgres_service_benchmark_plan.md` on a full ~40k catalogue copy, tracked in `X-13`) records `EXPLAIN (ANALYZE, BUFFERS)` per sort × filter class plus deep-cursor checks per sort and `includeNsfw = false | true` on each unfiltered sort, with latency judged strictly on **OVHcloud staging hardware** against the **§2.1 browse budget (`< 25 ms` P50, `< 150 ms` P99 at backend; `450 ms` is the abort ceiling)** as the trigger for escalating to a filter-first query shape (`SDR-11` Option B). (ECHO-244, ECHO-285, ECHO-271)
  - **Hidden Gems (no baked-in column):** Implemented as a tunable filtered query over `(score_weighted, popularity_members, total_scored_by)` on `anime` — `score_weighted >= :min_score AND total_scored_by >= :min_votes AND popularity_members <= :max_members` ordered by `(coalesce(score_weighted, -1.0) DESC, id DESC)` — reusing the `SCORE_DESC` keyset cursor cleanly while keeping thresholds tunable without backfills. (ECHO-244)
- **Schema & merge guarantee:** `Anime.isNsfw` and `AnimeCard.isNsfw` remain **`Boolean!`**, backed by PostgreSQL constraint **`CHECK (merged_at IS NULL OR is_nsfw IS NOT NULL)`** (see [[Database Schema#Works|Database Schema]]). In `libs/enrichment/src/enrichment/pipeline/metadata_rules.py`, **`merge_is_nsfw`** returns `true` if **any** provider sets `is_nsfw = true` (AniList, Kitsu, AniDB) **OR** **any** provider's own `rating` maps to `AnimeRating.RX` (checked across all providers before priority resolution so a higher-ranked provider's non-RX rating never hides a lower-ranked provider's `RX`), defaulting to `false` otherwise; update `merge_is_nsfw`'s docstring to match. (ECHO-230, ECHO-237, ECHO-259)
- **Episode & Character `isNsfw` parity across PostgreSQL, GraphQL, Qdrant & UK Option (a) (`H-04`, `Q-05`):** (ECHO-249, ECHO-257, ECHO-264)
  - **Episodes (`Episode.isNsfw`, `EpisodeCard.isNsfw`):** Computed on read by `PostgresService` directly from the parent `anime.is_nsfw` (`Boolean!`). (ECHO-249)
  - **Characters (`Character.isNsfw`, `CharacterCard.isNsfw`):** Computed on read by `PostgresService` over the exact same `character_animeography` join to `anime_visible` that `Character.appearances` reads: **`COALESCE(bool_and(a.is_nsfw), false)`** — i.e., a character is adult **only when ALL** of their visible linked works are `is_nsfw = true` (`anime_visible` guarantees non-NULL `is_nsfw` via the `CHECK` constraint; `COALESCE(..., false)` handles only zero-linked-works without deciding character visibility). Crossover characters stay visible on safe pages while their adult works stay filtered out of `appearances(includeNsfw = false)`. Under `BACKEND_FORCE_SAFE_MODE = true`, `episode(id)` / `character(id)` checks `isNsfw` directly (returning `null` / `EntityNotFound`), and UK legal Option (a) uses the **exact same** `isNsfw == true` rule. (ECHO-249)
- **Weekly Score & Popularity History (§3.2, `Q-11`):** (~~ECHO-226~~)
  - Recorded from the seed load onwards in plain PostgreSQL table **`provider_page_statistics_history`** keyed by **`(provider, entity_type, address, fetched_at)`** (following pages cleanly across work merges/moves) storing `score`, `scored_by`, `members`, `favorites`, `rank`, and `popularity`. (~~ECHO-226~~)
  - **Zero-extra-lookup `SaveAnime` write path:** Inside `SaveAnime`, read each provider's `fetched_at` from `provider_page` via `anime_source` (never via `MergeAnime`), compare incoming stats against the **existing `anime_statistics` rows before updating `anime_statistics`** (eliminating lookups into the history table!), and insert changed rows with **`ON CONFLICT (provider, entity_type, address, fetched_at) DO NOTHING`** so re-merges reusing the same `fetched_at` are idempotent. *Relink edge case:* when a page moves to another work, the new work has no prior row for that provider and may insert one harmless duplicate point; charts dedupe consecutive identical `(page, values)`. (~~ECHO-226~~)
  - **The work's own score:** `anime_score_history`, keyed by `(anime_id, recorded_at)`, gets a row from each save that changes `score_weighted`, `score_mean` or `score_median`. (~~ECHO-226~~)
  - **Retention & partitioning trigger:** Retain raw weekly snapshots (no premature downsampling; charts deferred past Milestone 1); trigger declarative yearly range partitioning on `fetched_at` once table + index reaches **`~20M` rows** (`~3.6 GB` at the Round 1 measured `178 B/row`: `93 B` data + `85 B` PK index). (~~ECHO-226~~)
  - **Gap contract:** Missing weeks remain explicit gaps and are **never** interpolated (older works refresh only on open, failing pages back off, and AniDB runs on an ~82-day budget). (~~ECHO-226~~)

### `postgres_service.proto` & `anime.proto` Read/Redirect/Graph RPC Delta

#### A. `protos/postgres_service/v1/postgres_service.proto` & `protos/shared_proto/v1/anime.proto` Additions

- **Shared `MirroredImageRef` message (`postgres_service.proto`, `F-07`):** Every public card/detail projection (`AnimeCard`, `AnimeDetail`, `EpisodeCard`, `CharacterCard`, `AnimeSuggestion`, etc.) returns pure mirrored metadata **`MirroredImageRef { string sha256 = 1; string ext = 2; int32 width = 3; int32 height = 4; }`** (zero CDN hostnames, pixel presets, or HMAC keys in `PostgresService`; `crates/backend` signs `imgproxy` URLs). (ECHO-246, ECHO-248)
- **Pre-production `anime.proto` cleanup (`F-01`, `Q-06`):** Change `Episode.title` to **`optional string title = 12`** before production (proto3 wire-compatible) so database `NULL` episode titles survive the wire instead of arriving as `""`. Leave `AnimeImages` in `anime.proto`, `merge.proto`, and `postgres_service.proto` **100% untouched** (`GAP-11`). (ECHO-230)

| Milestone (First Caller) | New RPC | Request → Response Summary | Why Needed / Compatibility Note |
|---|---|---|---|
| **M1** (`/anime/:id`) | `GetAnimeDetail` | `string anime_id` → `AnimeDetail` (`REPEATABLE READ` snapshot: work fields, `version`, `next_refresh_at`, inline companies `(company_id, name, roles)` [omitting `animeCount`], inline source materials `(source_material_id, title, type, relation_type)`, resolved relations `(relation_type, target_anime_id)`, unresolved relations `(relation_type, optional title, sources)`, `partial_sources` `(provider, url, repeated shared_with_anime_ids)`) | **Replaces `GetAnime` for `Query.anime(id)` (`R-04`, `SDR-13`)**; inline company/source-material names keep `/anime/:id` at 1 snapshot read (persisted-documents CI check asserts no M1 document selects `Anime.companies.company.animeCount`); returns `NOT_FOUND` on deleted/merged works so redirects keep working; leaves `GetAnime` untouched for internal callers; BFF hydrates relation & sibling cards via `AnimeCardLoader` refreshed by time-based expiry (ECHO-246) |
| **M1** (`/anime/:id`, `/search`) | `ListAnimeByIds` | `repeated string anime_ids` (max 100) → `repeated AnimeCard items` | Batch hydration for `VectorService`, `AgentService`, `GetAnimeDetail` relations/partial sources, and Graph (omits deleted/invisible IDs) — **the only batch loader required in M1** (ECHO-246) |
| **M1** (`/`, `/anime`) | `BrowseAnime` | `BrowseAnimeFilter` (includes `bool include_nsfw` & `repeated string company_ids`), `AnimeSort`, `int32 page_size`, `optional string page_token` → `repeated AnimeCardEdge edges`, `optional string next_page_token`, `bool has_next_page`, `repeated string resolved_company_ids` | Keyset-paginated catalogue browse (`PostgresService` owns SQL filter/sort/cursor; resolves any merged `company_ids` via a bounded cycle-safe recursive walk to live targets and returns canonical `resolved_company_ids` so the frontend can rewrite `/anime?companyIds=<oldId>` cleanly, `H-02`) (ECHO-244) |
| **M1** (`/anime/:id` Episodes tab) | `ListAnimeEpisodes` | `string anime_id`, `int32 page_size`, `optional string page_token` → `repeated EpisodeCardEdge edges`, `optional string next_page_token`, `bool has_next_page` | **New paginated slim RPC** — leaves existing unpaginated `ListEpisodes(anime_id)` untouched for internal `update_service` / `vector_service` callers (tab cards render without `/episode/:id` links until standalone episode pages ship) (ECHO-246) |
| **M1** (`/anime/:id` Characters tab) | `ListAnimeCharacters` | `string anime_id`, `optional CharacterRole role`, `int32 page_size`, `optional string page_token` → paginated `AnimeCharacterEdge` | `/anime/:id` Characters tab (returns inline character card fields directly; tab cards render without `/character/:id` links until standalone character pages ship) (ECHO-246) |
| **M1** (`/schedule`) | `ListAiringSchedule` | `Timestamp from_utc`, `Timestamp to_utc`, `bool include_nsfw` → `repeated AiringSlot slots` | `/schedule` UTC window query (ECHO-244) |
| **M1** (`/anime/:id`) | `GetAnimeRedirect` | `string anime_id` → `optional string target_anime_id`, `bool is_permanent` *(and later `GetCharacterRedirect` in `P-ECHO-23`)* | Bounded multi-hop `A → B → C` CTE against `anime_visible` returning `is_permanent = bool_and(deleted_at + interval '30 days' <= now())` across all walked hops (`H-03`, `H-05`); keeps `GetAnime` pure `NOT_FOUND` (ECHO-243, ECHO-246) |
| **M1** (`/search`, `M-08`) | `ResolveCompanyIds` | `repeated string company_ids` → `map<string, string> resolved_ids` | Reuses `BrowseAnime`'s bounded cycle-safe recursive walk over `merged_into_company_id`; called by `crates/backend` before `VectorService.Search` when `companyIds` is non-empty and cached in `moka` (`60 s` live / `24 h` permanently merged) (ECHO-244) |
| **M1** (`/anime`, `/search`) | `ListFilterFacets` | `bool include_nsfw` → genres, tags, themes (+ desc), demographics, content warnings, approved atmosphere/mood, `min_year`/`max_year` with visible counts | Populates `/anime` & `/search` dynamic filter sidebars (cached under `facets:safe` / `facets:all`) (ECHO-244) |
| **M1** (Header / Sidebar) | `SuggestAnimeTitles` & `SearchCompanies` | `string query`, `bool include_nsfw`, `int32 limit` → slim `AnimeSuggestion` / `CompanySuggestion` | Instant keystroke autocomplete (`anime_search_name` B-tree + `pg_trgm` GIN; studio chips link to `/anime` filtered by `companyIds` until `/company/:id` ships) (ECHO-284) |
| **M1** (`ECHO-121`, `M-05`) | `ListEntityVersions` *(existing, additive `bool is_nsfw = 3`)* | `EntityVersion { string entity_id = 1; int64 version = 2; bool is_nsfw = 3; }` | Supplies derived `is_nsfw` alongside `version` so `VectorService` remains single owner of `derived_payload_hash` and `ECHO-121` repairs payload drift (ECHO-246, ECHO-257, ECHO-121) |
| **Post-M1** (`/episode/:id`, `M-02`) | `GetEpisode` *(existing, additive `bool is_nsfw`)* | `string episode_id` → `VisibleEpisode` + `bool is_nsfw` (derived from parent `anime.is_nsfw`, `H-04`) | Canonical `/episode/:id` UUID lookup — immune to `renumber_episodes_batch`; `GetEpisodeByNumber` removed (ECHO-249) |
| **Post-M1** (`/character/:id`) | `ListCharacterAnime` | `string character_id`, `bool include_nsfw`, `int32 page_size`, `optional string page_token` → paginated `CharacterAppearanceEdge` | `/character/:id` Appearances tab; contract specified now, additive if characters finish early (ECHO-249) |
| **Post-M1** (`/company/:id`, gated on `ECHO-134`) | `GetCompany` & `ListCompanyAnime` | `company_id` → `Company` (carries `safe_anime_count` + `total_anime_count`); `company_id`, `optional CompanyRole`, `AnimeSort`, `bool include_nsfw`, `page_size`, `page_token` → paginated `AnimeCardEdge` | `/company/:id` Studio detail page; waits for `ECHO-134` company merges/redirects (`Q-08`) (ECHO-249, ECHO-134) |
| **M2** (Knowledge Graph; also M3 character search) | `ListCharactersByIds` | `repeated string character_ids` (max 100) → `repeated CharacterCard items` | Batch hydration for M2 Graph character nodes & M3 character search (ECHO-252) |
| **M2** (Knowledge Graph) | `ListCompaniesByIds` | `repeated string company_ids` (max 100) → `repeated CompanySummary items` (carries `safe_anime_count` + `total_anime_count`) | Batch hydration for M2 Graph studio nodes (and post-M1 `CompanySummary.animeCount` if selected) (ECHO-252) |
| **M2** (Knowledge Graph) | `ListSourceMaterialsByIds` | `repeated string source_material_ids` (max 100) → `repeated SourceMaterialSummary items` | Batch hydration for M2 `source_material` Graph nodes (ECHO-252) |
| **M2** (Knowledge Graph) | `FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities` | Graph traversal & structural comparison over `graph_edge` (`bool include_nsfw`) returning edge types, direction, and provenance counts | Knowledge Graph explorer & compare views (`P-ECHO-22`) (ECHO-252) |
| **M4** (Episode search) | `ListEpisodesByIds` | `repeated string episode_ids` (max 100) → `repeated EpisodeCard items` | Batch hydration for M4 episode search (includes parent `anime_id` + `anime_title`) (ECHO-289) |


#### `Decision 5.3` — Downstream gRPC Proto Delta (`ListAnimeEpisodes` vs. Modifying `ListEpisodes`) — `[Decided]` → Option A — ECHO-246

> **Decision (`[Decided]`):** Adopt **Option A** — lock Section 5.3's **10 anime-first Milestone 1** `postgres_service.proto` additions (`GetAnimeDetail` with inline company & source-material names so `ListAnimeByIds` is the sole M1 batch loader, `GetAnimeRedirect`, `ListAnimeByIds`, `BrowseAnime`, dedicated paginated slim **`ListAnimeEpisodes`** leaving existing internal unpaginated `ListEpisodes` untouched, `ListAnimeCharacters`, `ListAiringSchedule`, `ListFilterFacets`, `SuggestAnimeTitles`, and `SearchCompanies`) while keeping all Post-M1 (`GetEpisode` + `is_nsfw`, `ListCharacterAnime`, `GetCompany` + `ListCompanyAnime`) and M2–M4 contracts fully specified and cleanly pullable as additive RPCs whenever their pipelines finish, and add `vector_search.proto` (M1) + `agent_service.proto` (M3) to `crates/echora_protos/build.rs`. Rejected Option B (modifying `ListEpisodes` mixes internal full-entity reads with UI pagination and over-fetches heavy `VisibleEpisode` payloads).

---

## Related Documentation

- [[Database Schema|Database Schema]] — Tables and queries
- [[event_driven_architecture|Event-Driven Architecture]] — The outbox and NATS events
- [[event_schema_specification|Event Schema Specification]] — Events and gRPC messages
- [[update_service|Update Service]] — The workflows that write through this service
- [[temporal_infrastructure|Temporal Infrastructure]] — Temporal, which shares the cluster

---

**Status**: Planned | **Last Updated**: 2026-12-29
