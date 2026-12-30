---
title: Schema Ownership & Contracts
date: 2026-11-14
tags:
  - contracts
  - protobuf
  - schema
  - model-drift
status: active
related:
  - "[[event_schema_specification]]"
  - "[[postgres_integration_architecture_decision]]"
  - "[[Architecture Index]]"
---

# Schema Ownership & Contracts

## Overview

The hand-written Pydantic models in `libs/common/src/common/models/anime.py` are the **single source of truth** for the catalogue's data shape. `protos/shared_proto/v1/anime.proto` mirrors them by hand, and CI checks that the two match. Every other copy of the shape is generated from the proto or checked against it at build time.

## Who Owns the Schema

**Enrichment owns the schema.** The enrichment code in `libs/enrichment` fetches from every provider (MAL, AniList, Kitsu, AniDB and the others), maps each page to the canonical model and merges the pages of a work. When a provider starts returning a useful field, the field is added to `anime.py` and `anime.proto` in the same PR as the mapper change that fills it. A field that turns out useless is removed the same way.

> [!important] Schema ownership follows data discovery
> The code that discovers what the data looks like defines the schema. Every other service consumes it.

| Service | Language | Schema role |
|---------|----------|-------------|
| Enrichment Service (`libs/enrichment`) | Python | Owner. Defines `anime.py` and mirrors it to the proto |
| PostgreSQL Service | Rust | Consumer. Stores the shape and checks its SQL against it at build time |
| Update Service | Rust | Consumer. Passes the messages between services |
| Vector Service | Python | Consumer |
| Agent Service | Python | Consumer |
| Backend (planned) | Rust | Consumer. Turns the messages into its GraphQL types |
| Users Service (planned) | Rust | Consumer. Stores only IDs of works |

## Proto Files

| Proto | Defines |
|-------|---------|
| `protos/shared_proto/v1/anime.proto` | `Anime`, `Character`, `Episode`, `AnimeRecord` and their enums, mirroring `anime.py` |
| `protos/shared_proto/v1/review_cases.proto` | Review cases and their answers, read by the review page |
| `protos/shared_proto/v1/error.proto` | `ErrorDetails`, still used in the Vector and Enrichment Service responses. Removed by ECHO-250, see [[#Errors]] |
| `protos/vector_service/v1/*.proto` | Vector search and admin services |
| `protos/enrichment_service/v1/enrichment_service.proto` | Enrichment service |
| `protos/shared_proto/v1/merge.proto` | Provider pages, corrections, relation claims and episode references, see [[event_schema_specification]] |
| `protos/events/v1/events.proto` | `CatalogueEvent`, `AnimeStatusChangedNotification` and `EpisodeAiredNotification`, sent on NATS |
| `protos/postgres_service/v1/postgres_service.proto` | PostgreSQL Service. Storing pages, loading and saving entities, refresh scheduling, reviews and internal reads. The reads for the website are planned, see [[#Planned Contract Changes]] |
| `protos/agent_service/v1/agent_service.proto` | Agent Service. `SuggestPageAnswers` and `JudgeOpenCases` exist, and `Discover` is planned (ECHO-258) |
| `protos/update_service/v1/update_service.proto` | Planned. `RequestRefresh`, which the backend calls when a page is opened (ECHO-238) |
| `protos/users_service/v1/users_service.proto` | Planned. Accounts, sessions and watchlists (ECHO-245) |

## Errors

A service reports a failure only through the gRPC status code, with `google.rpc.ErrorInfo { reason, domain }` attached when the caller has to tell causes apart. A reply never carries an error field, so an outage cannot look like an empty result. The status code alone decides whether a caller may retry.

The Vector and Enrichment Services still return `ErrorDetails` inside some replies. ECHO-250 moves them to statuses and deletes `error.proto`.

## How Services Get the Types

### Python services

`scripts/generate-proto.py` generates the Python stubs (`_pb2.py`, `_pb2.pyi`, `_pb2_grpc.py`) and checks them in, so schema changes show in PR diffs:

| Protos | Stubs |
|--------|-------|
| `shared_proto/v1/` | `libs/common/src/shared_proto/` |
| `postgres_service/v1/` | `libs/common/src/postgres_proto/` |
| `events/v1/` | `libs/common/src/events_proto/` (~~ECHO-90~~) |
| `vector_service/v1/` | `libs/common/src/vector_proto/` (~~ECHO-168~~) |
| `enrichment_service/v1/` | `libs/common/src/enrichment_proto/` (~~ECHO-168~~) |
| `agent_service/v1/` | `libs/common/src/agent_proto/` |

```python
from shared_proto.v1 import anime_pb2
```

### Rust crates in this repository

`crates/echora_protos` compiles the protos once for the whole workspace, in its `build.rs` with `tonic-prost-build`, and every other crate imports the types from it. Nothing is checked in or downloaded. Cargo rebuilds the crate when any file under `protos/` changes, and `protoc` comes from `protoc-bin-vendored`, so no system install is needed.

```rust
// crates/echora_protos/build.rs, shortened
prost_config.btree_map(["."]); // maps are read and encoded in key order

tonic_prost_build::configure().compile_with_config(
    prost_config,
    &[
        "../../protos/postgres_service/v1/postgres_service.proto",
        "../../protos/enrichment_service/v1/enrichment_service.proto",
        "../../protos/events/v1/events.proto",
    ],
    &["../../protos"],
)?;
```

A proto that a Rust service needs is added to this list and nowhere else:

- `vector_search.proto`, for the backend's search calls (ECHO-250)
- `update_service.proto`, for `RequestRefresh` (ECHO-238)
- `agent_service.proto`, for `Discover` (ECHO-258)
- `users_service.proto`, for accounts and watchlists (ECHO-245)

### Code outside this repository

A `proto-v*` tag runs `proto-release-assets.yml`, which publishes a GitHub Release with the raw protos, the Python stubs, a compiled descriptor set (`echora_descriptor_set.pb`) and checksums. Code in another repository, such as a frontend or a backend kept elsewhere, builds from a release instead of from `protos/`.

## How Drift Is Caught

```
libs/common/src/common/models/anime.py   source of truth, hand-written
        mirrored by hand to
protos/shared_proto/v1/anime.proto
        generated from by
Python stubs (checked in)  ·  Rust code (echora_protos)  ·  PostgreSQL columns (checked by sqlx)
                                                            PostgreSQL lookup rows (checked in CI)
```

| Layer | Check |
|-------|-------|
| `anime.py` and `anime.proto` fields | `scripts/check_anime_model_proto_contract.py` fails on a field missing from either side |
| Proto style | `buf lint`, configured in `buf.yaml` |
| Proto and checked-in Python stubs | `proto-stubs-check.yml` regenerates the stubs and fails on any `git diff` |
| Proto and Rust code | Generated on every build, so it cannot be stale |
| ~~Proto and the PostgreSQL Service's mapping~~ | ~~The Rust build fails when the proto gains a field or an enum value the save does not handle (see below) (ECHO-98)~~ |
| ~~Proto and PostgreSQL columns~~ | ~~`cargo sqlx prepare` fails when a query does not match the migrated schema (ECHO-93)~~ |
| ~~`anime.py` enums and PostgreSQL lookup tables~~ | ~~A planned check compares every enum's values with the rows its lookup migration inserts, and fails on a value missing from either side. `sqlx` cannot catch this, since a missing lookup row only fails when a save uses it. (ECHO-93)~~ |
| ~~`anime.py` field names and PostgreSQL tables and columns~~ | ~~`scripts/check_postgres_schema.py` applies the naming rule to every stored field of `Anime` and `Episode`, and fails on a field with no matching table or column. It runs in `postgres-schema-check.yml` with the lookup check. (ECHO-133)~~ |

`proto-stubs-check.yml` runs the first three on every PR that touches the protos, the models or the scripts. ~~The lookup check runs on every PR that touches `anime.py` or the migrations. (ECHO-93)~~

### The PostgreSQL Service's mapping

> **Linear:** ECHO-98

The PostgreSQL Service turns each proto message into columns and rows, and back. `echora_protos` regenerates the Rust types from the protos on every build, so the types are never stale, but nothing would notice a mapping that silently skips a new field. The mapping is therefore written so that the compiler notices:

- **Every message is destructured in full.** The save takes each message apart with a pattern that names every field and has no `..`, such as `let Anime { title, status, … } = anime;`. A field added to the proto makes that pattern fail to compile until the save stores the field.
- **Every enum is matched in full.** When saving, a proto enum is turned into the enum of the same name in `echora_domain`, which holds the text of each value. Both the conversion and the texts have one arm per value and no `_` arm. `UNKNOWN` and `OTHER` get their own arms like any other value. A new enum value makes the match fail to compile until it has its text, and the lookup check then requires the migration that inserts it. Clippy's `wildcard_enum_match_arm` lint is turned on so a `_` arm cannot creep in.
- **Loading refuses text it does not know.** When loading, the query turns lookup text back into the domain enum. A match on text needs a `_` arm, since any string is possible, so that arm returns an error, naming the refused text and the accepted ones, and never picks a value. It fires only when a migration added a value the running code does not handle yet.
- **Unknown values are refused.** Prost keeps enum fields as numbers, so a newer sender can send a value this build does not know. `AnimeStatus::try_from` then fails, and the save returns `INVALID_ARGUMENT` instead of storing a guess.

A field change then fails in this order: the contract script, if `anime.proto` was not updated with `anime.py`; the Rust build, if the save does not handle the field or value; `cargo sqlx prepare`, if the save's SQL names a column no migration created; and `scripts/check_postgres_schema.py`, if no migration inserts the new enum value, or the field's table or column is not named after it by the naming rule in [[Database Schema#Naming Rule|Database Schema]].

### Where the Rust crates use Protobuf

> **Linear:** ~~ECHO-202~~, ~~ECHO-207~~, ECHO-210

- `echora_protos` compiles every `.proto` once with prost 0.14 and tonic 0.14. Map fields are `BTreeMap` (`btree_map(["."])`), so a map is always read and encoded in key order. `bytes` fields are the default `Vec<u8>`.
- `echora_domain` converts `PageKey`, `EntityType` and the enums of the lookup tables, such as `AnimeStatus` and `CharacterRole`, to and from their proto types with `From` and `TryFrom`, behind an optional `proto` feature. This is the pattern the rest of the workspace should follow.
- `postgres_service` and `update_service::grpc_clients` are gRPC boundaries, so Protobuf belongs there. `update_service` passes `LoadAnimeResponse` fields straight into `MergeAnimeRequest` and the merged record straight into `SaveAnimeRequest`, with no remapping.
- `temporal_workflows` and `event_bus` use no Protobuf types, apart from `event_bus` naming the event messages in its docs.
- `postgres_db` uses Protobuf only in its tests. (~~ECHO-202~~)
  - ~~`outbox.rs`, `anime.rs` and `episode.rs` build `CatalogueEvent`, `AnimeStatusChangedNotification` and `EpisodeAiredNotification`.~~ `event_encoder.rs` in `postgres_service` builds them.
  - ~~`lookup_text.rs` implements `LookupText` on proto enums, so storage text is keyed on gRPC types. (ECHO-207)~~
  - ~~`anime.rs` exports `to_proto_timestamp`.~~ It is in `anime_mapping.rs` of `postgres_service`.

What works well and stays:

- All Rust bindings come from one crate, `echora_protos`.
- CI runs `buf lint`, regenerates stubs and fails on drift.
- Mapping code destructures messages in full, so a new field fails the build until it is handled.
- Tests pin the stored event bytes and the page key bytes.

What needs attention:

- ~~Protobuf is in the persistence API (H1). Keeping it at the boundaries is the plan (ECHO-202, ECHO-207), and the conversions can follow the `proto` feature of `echora_domain`.~~
- The service contract has no breaking-change check (M1). Which contract checks and request limits are wanted before launch is still open (ECHO-210). How contracts are checked once services live in separate repositories is ECHO-179.
- Validation differs by path (L13), and some enum-like values are strings on the wire (L11).

**Protobuf libraries.** The workspace keeps prost and tonic. The services wait on PostgreSQL, providers and the merge, so a faster codec gains little, and switching to buffa would also replace tonic.

- prost 0.14 with tonic 0.14 is what the workspace uses.
- Google's protobuf v4 crate is built on the upb C library, needs a C compiler and ships no RPC layer ([summary](https://www.prismnews.com/hobbies/rust-programming/anthropic-releases-buffa-a-rust-native-protobuf-with-zero)).
- buffa (published by Anthropic, pre-1.0, version 0.2) generates zero-copy view types and pairs with ConnectRPC rather than tonic ([repository](https://github.com/anthropics/buffa)). Users report decoding 2.9 to 4.9 times faster than prost on byte-heavy data ([StreamingFast](https://www.streamingfast.io/blog/substreams-0-8-0-buffa-faster-backfills)), while its author reports about 4% more throughput for services that wait on a database ([write-up](https://medium.com/@iainmcgin/zero-copy-protobuf-and-connectrpc-for-rust-69bda8ac0f02)). Both figures come from the project and its users.

## Planned Contract Changes

The full request and response shapes are in [[postgres_integration_architecture_decision|PostgreSQL Service]], [[vector_service|Vector Service]] and [[agent_service|Agent Service]].

| Proto | Change | Issue |
|-------|--------|-------|
| `anime.proto` | `Episode.title` becomes `optional string title = 12`, so a missing title stays apart from an empty one. The bytes stay readable, so `buf breaking` passes without a skip | ECHO-230 |
| `anime.proto` | `popularity_members` and `total_scored_by` are added to works | ECHO-230 |
| `postgres_service.proto` | Reads for a work's page: `GetAnimeDetail`, `GetAnimeRedirect`, `ListAnimeByIds`, `ListAnimeEpisodes` and `ListAnimeCharacters`, with `MirroredImageRef` for images | ECHO-246 |
| `postgres_service.proto` | Reads for browsing: `BrowseAnime`, `ListFilterFacets`, `ListAiringSchedule`, and `ResolveCompanyIds`, which swaps the ID of a merged company for its current one | ECHO-244 |
| `postgres_service.proto` | Name suggestions: `SuggestAnimeTitles` and `SearchCompanies` | ECHO-284 |
| `postgres_service.proto` | `UnmergeAnime` undoes a merge within 30 days | ECHO-243 |
| `postgres_service.proto` | `EntityVersion` gains `bool is_nsfw = 3`, so the comparison job also finds a wrong adult flag in Qdrant | ECHO-246 |
| `vector_search.proto` | `SearchResponse.error` is removed | ECHO-250 |
| `vector_search.proto` | `offset` is added for paging | ECHO-290 |
| `agent_service.proto` | `Discover` for searches in plain language | ECHO-258 |

`AnimeImages` stays as it is in every proto. The order of images is stored in PostgreSQL and needs no field.

## Changing a Field

### Messages PostgreSQL stores

> **Linear:** ECHO-98

Protobuf bytes name fields by number, so renumbering a field would make every stored value of that message read into the wrong field, with no error. From the first migration that stores protobuf bytes, the stored messages follow the production rules below, whatever the deployment stage:

- every message in `anime.proto`, since a `FieldCorrection` value can be any of them;
- `FieldCorrection`;
- the approval queue's proposals and decisions;
- `CatalogueEvent`, which the outbox stores before publishing.

`buf breaking` runs on these from that migration on.

A corrected value stops being stored as Protobuf and becomes plain text (ECHO-132). ~~A dead-page review stores its page as columns, not as a proposal. (ECHO-200)~~ The other approval kinds, such as `ai_draft` and `review_case`, keep using `proposal`. Each is a snapshot for one decision, and `postgres_db` never decodes it. Decided requests are kept, so the rule against reusing field numbers still applies to them.

#### Encoded bytes are not an identity

Protobuf's own guidance says [serialization is not canonical](https://protobuf.dev/programming-guides/serialization-not-canonical/) and that hashes of serialized messages are fragile. Nothing is in production, so new stored formats, ~~record hashes (ECHO-213)~~ and ~~lock keys (ECHO-203)~~ are cheap today and expensive after launch, and these changes happen first:

- ~~**Record hashes** (M8). Each hash is computed from the record's named fields, never from encoded messages, so a prost upgrade or a renumbered enum leaves it the same. (ECHO-213)~~
- ~~**Approval proposals** (M2). An open dead-page request is found by its page's columns, never by encoded bytes, so a byte change cannot duplicate a request or leave it open. (ECHO-200)~~
- **Corrections** (C8). Their values are stored Protobuf too, and unlike the others cannot be rebuilt from provider pages. ECHO-132 stores them as text instead.

The M numbers are described in [[postgres_integration_architecture_decision#Planned Fixes|PostgreSQL Service]], and the C numbers in [[Database Schema#Known gaps|Database Schema]].

### Before production

No service exchanges the other messages across versions yet, so they change in place:

1. Change the field in `anime.py` and `anime.proto` in the same PR.
2. When a field is removed, delete it and renumber the message's fields from 1 without gaps. No numbers or names are reserved.
3. Regenerate the stubs with `./pants run scripts/generate-proto.py`, and run `scripts/check_anime_model_proto_contract.py`.
4. Add a migration when the field is stored in its own PostgreSQL column or table, and insert the new value into its lookup table when an enum gains one. Then handle the field or value in the PostgreSQL Service's mapping, which the Rust build requires.
5. Update [[Database Schema#Where Each Model Field Is Stored|Where Each Model Field Is Stored]] in the same PR. No check compares that map with `anime.py`, so the PR that changes the field keeps it current.

### Once in production

Once services run different versions side by side, changes must keep old messages readable:

- **Adding an optional field** is safe. An old message without it reads as the default.
- **Removing a field** reserves its number and name, which are never reused.
- **Renaming a field or changing its type** adds a new field beside the old one, and removes the old one once every consumer has moved.

## Deploy Order

> **Linear:** P-ECHO-21

A change that crosses services is deployed in this order: database migrations, then the PostgreSQL Service, then the Backend, Enrichment Service and workers. Migrations run as a one-off job before the PostgreSQL Service rolls out, and only add (columns, tables, lookup values), so the old and new service both run against the new schema. Removals come in a later release, once nothing reads what is removed.

The order matters because the strict checks fail loudly in one direction only. An Enrichment Service deployed first can send an enum value the old PostgreSQL Service refuses, which fails those refreshes; a field the old service does not know is dropped without an error.

## Versioning

Proto releases are tagged by hand as `proto-v<N>`.

~~`buf breaking` is turned on for the stored messages with the first migration that stores protobuf bytes. (ECHO-98)~~

`buf breaking` is turned on for every other message before the first production release. (P-ECHO-21)

## Related Documentation

- [[event_schema_specification|Event Schema Specification]] — Events and gRPC messages
- [[postgres_integration_architecture_decision|PostgreSQL Service]] — The Rust layout and how it builds
- [[Database Schema|Database Schema]] — Where each field is stored
- [[Architecture Index|Architecture Index]] — Services overview

---

**Status**: Active | **Last Updated**: 2026-12-29
