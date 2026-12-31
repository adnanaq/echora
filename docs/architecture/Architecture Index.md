---
title: Architecture Index
date: 2026-11-14
tags:
  - index
  - architecture
  - navigation
status: active
---

# Architecture Index

The starting point for Echora's architecture documents. Each document describes the current design, and planned parts are marked as planned.

## Visual Overview

📊 **[[Architecture Overview.canvas|Architecture Overview Canvas]]** shows every service, store and data flow on one page.

## How the System Fits Together

- **One owner per store.** The PostgreSQL Service is the only way into PostgreSQL, and the vector service is the only way into Qdrant.
- **Temporal orchestrates every write.** Workflows call each service over gRPC in order, retry failed steps and keep a history of every run. No service writes through another on its own: every write is a workflow step. Reads go directly, such as the vector service reading an entity back after an event, or the backend calling search.
- **NATS carries notices after a commit.** The PostgreSQL Service's outbox is the only publisher of catalogue events. Consumers read the current state back over gRPC.
- **The backend is the frontend's only entry point.** It routes each request to the service that owns the data.
- **Entities are built from provider pages.** Works, episodes and characters each have their own pages, refresh and events. Pages are stored as received, and each entity is mapped and merged from them, with approved corrections applied on top.
- **Every field is a column or a table.** PostgreSQL holds no JSONB. The schema is in third normal form or higher (ECHO-217), and every table and column is named after the model field it stores.
- **IDs are UUIDv7, assigned once when an entity is first created,** and never derived from provider URLs.
- **Echora writes its own synopses.** Provider synopses are never shown. The Agent Service writes each work's synopsis, and until it exists works show none.

---

## Documents

### Schema Ownership & Contracts
📦 **[[echora_contracts|Schema Ownership & Contracts]]**

`anime.py` is the source of truth and `anime.proto` mirrors it. Covers how Python and Rust get the generated types, how drift is caught in CI and at build time, and how fields change before and after production.

### PostgreSQL Service
🗄️ **[[postgres_integration_architecture_decision|PostgreSQL Service]]**

Why one Rust service in this repository owns the database, what it does and does not do, its gRPC callers, its tech stack, and the Rust workspace in `crates/` (`common`, `postgres_db`, `temporal_workflows`, `postgres_service`, `update_service`). Also which crate each rule belongs in, the planned fixes with their issues, and the tests that guard the refactor.

### Database Schema
🗄️ **[[Database Schema]]**

The full DDL, in third normal form or higher with no JSONB, and the design of corrections and member edits: provider pages and their raw responses, the links from works, episodes and characters to their pages, every field of the canonical models, relations, corrections, AI-written text, the approval queue and the outbox. Also maps every model field to its table, and covers deduplication, refresh queries and the knowledge graph: its nodes, its one edge vocabulary, relation provenance, franchises and the graph reads.

### Update Service
🔄 **[[update_service|Update Service]]**

The Temporal workflows, written in Rust, that keep works, episodes and characters current: how a refresh runs, why only references pass through Temporal, one door per entity with version-checked saves, per-provider rate limits with priority and fairness, the daily sweep and the 30-year rule, refresh on open, episode tracking, daily scores (later) and the AI-written synopsis.

### Ingestion Pipeline
🔄 **[[ingestion_pipeline|Ingestion Pipeline]]**

How a seed release becomes works: clean the seed, load the works with `LoadSeedReleaseWorkflow`, then enrich each new work, and its episodes and characters, with the same refresh workflows. Lists what exists today and what is still missing.

### Event-Driven Architecture
📄 **[[event_driven_architecture|Event-Driven Architecture]]**

Why NATS JetStream, thin events, when each entity's `created`, `updated` and `deleted` events are sent, the transactional outbox and its relay, the vector service consumers, delivery deadlines and backoff, dead letters, monitoring and deployment.

### Event Schema Specification
📋 **[[event_schema_specification|Event Schema Specification]]**

The protobuf messages: catalogue and notification events, the shared merge messages, and the planned `EnrichmentService`, `AgentService` and `PostgresService` methods.

### Backend Service
🌐 **[[backend_service|Backend Service]]**

The Rust GraphQL BFF (`crates/backend_core` + `crates/backend`) behind a thin infrastructure edge, and the end-to-end read/discovery system design spine across Product Milestones 1–5: GraphQL schema & companion HTTP upload routes, service ownership matrix, downstream contract gap register, in-process `moka` caching with time-based expiry (no Redis or NATS at launch), refresh on open through the Update Service, canonical error model, Milestone 5 multi-provider sync & hybrid recommendation pipeline, and Rust resilience/testing blueprint.

### Platform Infrastructure
☁️ **[[platform_infrastructure|Platform Infrastructure]]**

Production cloud, edge, zero-trust security, deployment, disaster recovery, observability, launch validation gates, and cost/scale-tier roadmap (Phases 7–13): OVHcloud MKS & OpenTofu IaC, Managed PG HA + PgBouncer, Cloudflare/BunnyCDN/imgproxy, cert-manager PKI & NetworkPolicy, Golden Helm Chart & Envoy Gateways, self-hosted VictoriaMetrics/Loki/Tempo, 99.5% solo-ops SLOs, and Growth/Scale playbooks (`I-6` Infrastructure: `P-ECHO-21`, `P-ECHO-32`).

### Users Service
👤 **[[users_service|Users Service]]**

Rust gRPC user-account domain (`crates/users_service`, `:8008`): `users_db` schema, passwordless email OTP, Google/Apple/Discord OAuth/OIDC, `auth_valkey` sessions, watchlists & global watch counters, multi-provider MAL/AniList/Kitsu two-way sync, Stage 1/2/4 multi-interest recommender pre-computation, and GDPR Article 17 `UserErasureWorkflow` (`P-ECHO-17`).

### Vector Service
🔎 **[[vector_service|Vector Service]]**

`VectorSearchService` search API contract, Qdrant payload index expansion, derived `is_nsfw` / `derived_payload_hash` sync, strict `offset` paging & fixed `prefetch_limit >= 100`, `similar_to_entity_id`, and multi-dimensional Weighted RRF + Movie Tuner 3-axis direction sliders (`P-ECHO-24`, `P-ECHO-13`).

### Temporal Infrastructure
⚙️ **[[temporal_infrastructure|Temporal Infrastructure]]**

The Temporal server and its PostgreSQL databases, local development with the CLI dev server, priority and fairness, queue rate limits, Worker Versioning, the Rust worker and the rules for writing workflows.

---

## Services

| Service | Language | Status | Role | Interface |
|---------|----------|--------|------|-----------|
| `apps/vector_service` | Python | Built, consumers planned | Vector search and Qdrant admin; indexes works, episodes and characters from catalogue events | gRPC |
| `apps/enrichment_service` | Python | Built, methods planned | Fetching pages, and mapping and merging works, episodes and characters | gRPC |
| `apps/review_page` | Python | Built, local | Answering seed-cleaning review cases | HTTP on `127.0.0.1` |
| `crates/postgres_service` | Rust | Built, public read methods planned | The catalogue database's only owner | gRPC |
| `crates/update_service` | Rust | Built, refresh requests from the backend planned (ECHO-238) | Temporal workers for refreshes, episode tracking, sweeps, synopses and seed loads | Temporal worker, gRPC on `:8006` for refresh requests (planned) |
| Backend | Rust | Planned | The frontend's single entry point | GraphQL, with a few HTTP routes such as image search |
| Users Service | Rust | Planned | Accounts, sign-in, anime lists, and list sync with MAL, AniList and Kitsu | gRPC on `:8008` |
| `apps/agent_service` | Python | Review suggestions built, the rest planned | Every AI call: Jev's review answer suggestions for seed cleaning, writing the AI-only text fields as a Temporal worker on vLLM and SearXNG, and later natural-language search | Temporal (`agent-service`), gRPC for review suggestions and search |
| Notification Service | Not decided | Planned | Episode and status notifications | NATS consumer |
| Frontend | Not decided | Planned | The website | Calls the backend |

The planned parts of the Agent Service keep their logic in two libraries under `libs/`, `agent_orchestration` and `agent_workflows`, like the other services.

The review page moves to PostgreSQL once the approval queue is built. It then serves one multi-user queue for review cases, risky changes and edits users suggest, with reviewer roles and an approval history.

## Infrastructure

| Component | Purpose | Notes |
|-----------|---------|-------|
| PostgreSQL 19 | Catalogue and Temporal databases | One cluster with the `echora`, `temporal` and `temporal_visibility` databases; the users service gets its own |
| Qdrant | Vector database | `anime_database` collection, owned by the vector service |
| NATS JetStream 2.15 | Event bus | `ANIME_EVENTS`, `ANIME_DLQ`, `NOTIFICATION_EVENTS` |
| Temporal 1.32+ | Durable workflows | Refreshes, episode timers, sweeps, seed loads |
| Redis | HTTP and result cache | Databases 0-15 for services, 16-31 for tests |

## Event Subjects

All published by the PostgreSQL Service outbox. See [[event_driven_architecture#Subjects|Subjects]].

| Subject | Sent when | Consumers |
|---------|-----------|-----------|
| `anime.created`, `episode.created`, `character.created` | The entity is saved for the first time | Vector Service, later new-anime notifications |
| `anime.updated`, `episode.updated`, `character.updated` | An existing entity is saved with changes | Vector Service |
| `anime.deleted`, `episode.deleted`, `character.deleted` | The entity is removed, such as a work merged into another | Vector Service |
| `notification.episode.aired` | Episode tracking confirmed an episode aired | Notification Service |
| `notification.anime.status.changed` | A work changes airing status | Notification Service |

---

## Data Flows

### Search
```
Frontend → Backend
  → Vector Service (gRPC search)           direct search
  → Agent Service (gRPC)                   natural-language search, when enabled
      → Vector Service + PostgreSQL Service
  → PostgreSQL Service (gRPC reads)        full works for the results
→ Frontend
```

### Opening a page
```
Frontend → Backend
  reads the entity from its in-memory cache, else PostgreSQL Service (GetAnimeDetail, GetEpisode or GetCharacter)
  returns the stored entity at once; the read writes nothing and starts nothing
  cached entities expire by time: refreshed in the background after 45 seconds, never fresh past 60 seconds
  if due (next_refresh_at has passed), the reply carries a signed refreshHintToken
Browser, after the page has loaded and only when it has a token
  → Backend (POST /api/v1/refresh-hint) checks the token and the visitor's limit, and ignores known bots
  → Update Service (RequestRefresh on :8006) applies the cap per minute and starts the refresh workflow (priority 1)
  a later view shows the refreshed data
```

### Refresh
```
RefreshAnimeWorkflow (Temporal), and the same for episodes and characters
  refresh_page per due page: EnrichmentService.FetchPage → PostgresService.StorePage
  merge_anime: PostgresService.LoadAnime → EnrichmentService.MergeAnime → PostgresService.SaveAnime
  SaveAnime checks the version, commits the work and its outbox rows,
  and creates the episodes and characters the work newly lists
→ outbox relay → NATS anime.updated → Vector Service reads back and re-indexes
→ refreshes of the new episodes and characters; WriteSynopsisWorkflow when provider synopses changed
  (in the agent design, RunAgentBranchWorkflow after every refresh cycle except a remerge, see agent_service.md)
```

### Episode tracking
```
Daily: ListUpcomingEpisodes → one track-episode workflow per episode airing this week
At air time: refresh the work's episode pages and the episode; retry every 2 hours, 3 times
Not stored yet: daily runs try again for 3 days, then only the weekly cadence refreshes it
After airing: refresh the episode again at 1, 3 and 7 days
```

### Seed load
```
StartSeedCleaning + review page → cleaned_seed.jsonl
→ LoadSeedReleaseWorkflow: create new works, relink moved pages, at most 500 refreshes pending
→ RefreshAnimeWorkflow per new or changed work, then its episodes and characters
→ NATS anime.created / episode.created / character.created
```

### Approval (planned)
```
Review case, risky change or suggested edit → approval queue in PostgreSQL
→ reviewer decides on the review page
→ approved field values become corrections, applied on every merge
→ the entity is merged and saved again
```

### Franchise link check (planned)
```
CheckFranchiseLinksWorkflow, weekly and after a seed release
→ PostgreSQL Service streams the franchise links into the Enrichment Service's check
→ links worth a look become link_check items in the approval queue
→ reviewer confirms each link, or corrects it, or marks a crossover work
→ the corrections are applied on every merge and kept in a file in the repository
```

---

## Suggested Build Order

Tracked in the Linear initiative "Catalogue platform". Cleanup issues follow the build: ECHO-116 and ECHO-123. The docs themselves are ECHO-86.

1. **PostgreSQL Service** with the page, work, episode, character and outbox tables, and the store, load and save methods. ECHO-87, ECHO-93, ECHO-97, ECHO-98, ECHO-100 to ECHO-103, ECHO-133, ECHO-104, ~~ECHO-107~~, ~~ECHO-108~~
2. **Enrichment methods** `FetchPage`, `MergeAnime`, `MergeEpisode` and `MergeCharacter`, with the merge taking the work's ID instead of deriving it. ~~ECHO-88~~, ~~ECHO-89~~, ~~ECHO-94~~, ~~ECHO-99~~, ~~ECHO-105~~, ~~ECHO-109~~, ~~ECHO-110~~
3. **Update Service** refresh workflows, `SweepCatalogueWorkflow` and episode tracking, with queue rate limits, priority and fairness. ~~ECHO-95~~, ~~ECHO-111~~, ~~ECHO-112~~, ~~ECHO-113~~, ~~ECHO-117~~, ~~ECHO-118~~, ~~ECHO-119~~
4. **Cleaned seed and seed load**: write `cleaned_seed.jsonl`, then `LoadSeedReleaseWorkflow`; then the character list, built from works' character lists, and its load. ~~ECHO-92~~, ~~ECHO-120~~, ECHO-135
5. **Vector Service consumers** for the catalogue events, with the version stored in each point. ~~ECHO-90~~, ~~ECHO-106~~, ECHO-114, ECHO-121, ECHO-122
6. **Backend**, a GraphQL service in Rust. Backend project
7. **Approval queue** in PostgreSQL, and the review page moved onto it. Approval queue project
8. **Knowledge graph** reads and franchises, with the franchise link check sending its candidates to the approval queue. P-ECHO-22
9. **Agent Service** for every AI-only field (P-ECHO-14), then the **Users Service** and **Notification Service**. ~~ECHO-154 (design)~~, ~~ECHO-156 (first spike)~~, ~~ECHO-157 to ECHO-161~~, ECHO-162 to ECHO-165, ~~ECHO-166~~, ~~ECHO-168~~ (schema, merges, PostgreSQL and Enrichment methods, the refresh's run start, alerts, proto stubs), ECHO-167 (approvals), ECHO-171 to ECHO-175 (vLLM/SearXNG infra, `libs/agent_orchestration`, `libs/agent_workflows`, `apps/agent_service` worker, feel pass), ECHO-91, ECHO-96, ECHO-115; Users Service and Notification Service projects
10. **People** (staff and voice actors), last. People project

### PostgreSQL Service, words and member edits

The order of the refactor of `postgres_db` and `postgres_service`, and of the tables that must be ready before real data is loaded. "Waits for" lists issues that must be finished first. In the last column, H, M and L numbers are in [[postgres_integration_architecture_decision#Planned Fixes|PostgreSQL Service]], and C numbers in [[Database Schema#Known gaps|Database Schema]]. What has to be ready now and what can wait is in [[Database Schema#Ready now, built later|Database Schema]].

| # | Issue | What changes | Priority | Waits for | Fixes |
| --- | --- | --- | --- | --- | --- |
| ~~1~~ | ~~ECHO-195~~ | ~~Add the missing regression tests, including corrections~~ | ~~High~~ |  | Missing tests, C1, C2 |
| ~~2~~ | ~~ECHO-196~~ | ~~Fixed message for internal errors, with the real error logged~~ | ~~High~~ |  | H2 |
| ~~3~~ | ~~ECHO-216~~ | ~~Fetch AniList's tag rank and spoiler flags. **Before the full seed load**~~ | ~~High~~ |  | C6 |
| ~~4~~ | ~~ECHO-225~~ | ~~Fix the word key rule, give themes a key and keep the order of images. **Before the full seed load**~~ | ~~High~~ |  | C10, C11 |
| ~~5~~ | ~~ECHO-224~~ | ~~A hiatus ends when the provider removes it, and past ones can be read. **Before launch.** Independent of the rest~~ | ~~Medium~~ |  | C9 |
| ~~6~~ | ~~ECHO-201~~ | ~~Health check knows the service's name and reports shutdown~~ | ~~Low~~ |  | L16 |
| ~~7~~ | ~~ECHO-203~~ | ~~Replace hand-written helpers, duplicated code and the pair lock key~~ | ~~Low~~ |  | L1 to L7, L9, L10 |
| ~~8~~ | ~~ECHO-197~~ | ~~Time limits on requests, statements and lock waits~~ | ~~High~~ |  | M5 |
| ~~9~~ | ~~ECHO-198~~ | ~~Temporary database failures return `UNAVAILABLE`~~ | ~~Medium~~ |  | M3 |
| ~~10~~ | ~~ECHO-199~~ | ~~One error for unreadable stored data~~ | ~~Medium~~ |  | M4 |
| ~~11~~ | ~~ECHO-200~~ | ~~A dead-page review stores its page as columns, and the database allows one open review per page~~ | ~~Medium~~ |  | M2 |
| 12 | ECHO-132 | **Tables only:** text values, correction history, who made each change, and the columns of a suggested edit. **Before the first real correction.** The rest comes later | Not set |  | C3, C5, C8 |
| ~~13~~ | ~~ECHO-204~~ | ~~Limit decompressed size, and move heavy work off the async threads~~ | ~~Medium~~ |  | M6 |
| ~~14~~ | ~~ECHO-213~~ | ~~Record hashes no longer depend on Protobuf bytes~~ | ~~Medium~~ |  | M8 |
| ~~15~~ | ~~ECHO-205~~ | ~~Write a save's events in one statement per kind of entity~~ | ~~Low~~ |  | L8 |
| ~~16~~ | ~~ECHO-215~~ | ~~Wake the outbox relay when a save commits~~ | ~~Low~~ | ~~ECHO-205~~ | L14 |
| ~~17~~ | ~~ECHO-206~~ | ~~Hide functions that only tests use~~ | ~~Low~~ |  | M10 |
| ~~18~~ | ~~ECHO-207~~ | ~~Domain enums instead of strings and proto enums~~ | ~~Medium~~ |  | M12, part of H1 |
| ~~19~~ | ~~ECHO-202~~ | ~~Take Protobuf and event routing out of `postgres_db`~~ | ~~High~~ | ~~ECHO-205~~, ~~ECHO-207~~ | H1 |
| 20 | ECHO-217 | Character fields and sections as rows. **Before characters are loaded (ECHO-135).** Editing them comes with the rest of ECHO-132. No character type or trait groups | Medium |  | Character fields |
| 21 | ECHO-218 | Collect the character data we drop today, and clean up field names | Medium | ECHO-217 | Character fields |
| ~~22~~ | ~~ECHO-214~~ | ~~Clearer tests that depend less on timing~~ | ~~Low~~ |  | Problems in the tests |
| 23 | ECHO-208 | Separate business rules from SQL and transport code, one rule per pull request. ~~The list of correctable fields~~ | Medium |  | M7, C1, ~~C2~~ |
| ~~24~~ | ~~ECHO-209~~ | ~~Reads get their own types~~ | ~~Low~~ | ~~ECHO-207~~ | M13 |
| 25 | ECHO-210 | Research: contract checks and request limits | Low |  | M1, L11, L12, L13 |
| 26 | ECHO-212 | Research: which speed changes are worth making | Low | ECHO-136 | L17, performance options |
| 27 | ECHO-211 | Split the oversized files | Low | ~~ECHO-202~~, ECHO-208 | M11, L15 |
| 28 | ECHO-132 | **Later.** The rest: write corrections, and refuse those the merge cannot apply | Not set | ~~ECHO-208, for the shared field list~~ | C1, C4 |
| 29 | ECHO-219 | **Later.** Approved edits can add and remove an anime's words (tags, genres, themes, demographics) and synonyms | Medium | ECHO-132 | C1 |
| 30 | ECHO-222 | **Later.** Approved edits can add and remove a character's nicknames, name variations and traits. Can start as soon as ECHO-219 is done | Medium | ECHO-219 | C1 |
| 31 | ECHO-221 | **Later.** Sections of text for anime and episodes. Can start as soon as ECHO-217 is done | Medium | ECHO-217 | Sections |
| 32 | ECHO-223 | **Later.** Story arcs for anime, and the arc of each episode | Medium | ECHO-132 | Story arcs |
| 33 | ECHO-220 | Relationships between characters. **Later**, once its open questions are settled | Low |  | Character relationships |

Other issues that touch this work:

| Issue | How it relates |
| --- | --- |
| ECHO-134 | Merges duplicate companies and source material, and all company and source material work stays there. Also covers M9 and the missing test for two saves sharing a company. Waits for ECHO-133 |
| ECHO-114 | Fills search from the database. Word keys must be settled before it |
| ECHO-135 | Loads the characters. ECHO-217 comes before it |
| ECHO-136 | The benchmark that ECHO-212 needs |
| ECHO-162, ECHO-163, ECHO-167 | Add methods, written in the new shape of ~~ECHO-202~~ |
| ECHO-179 | How contracts are checked once services live in separate repositories |
| ECHO-188 | Fills characters from the AniDB data stored with works |
| ECHO-194 | Updates search when a shared word changes. Joining or renaming words can reuse it. Works that use the word are updated in small background batches, never inside one approval |
| ECHO-182 | Sends the Rust logs to Loki, where the errors from ECHO-196 become searchable |

## External Resources

- [NATS JetStream](https://docs.nats.io/nats-concepts/jetstream)
- [Temporal](https://docs.temporal.io/)
- [Protocol Buffers](https://protobuf.dev/)
- [sqlx](https://docs.rs/sqlx/) and [async-nats](https://docs.rs/async-nats/)

---

**Status**: Active | **Last Updated**: 2026-11-14
