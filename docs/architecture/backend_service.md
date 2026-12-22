---
title: Backend Service Design
date: 2026-12-16
tags:
  - architecture
  - backend
  - bff
  - rust
  - design
status: approved
related:
  - "[[Architecture Index]]"
  - "[[frontend_plan]]"
  - "[[postgres_integration_architecture_decision]]"
  - "[[echora_contracts]]"
  - "[[event_driven_architecture]]"
  - "[[event_schema_specification]]"
  - "[[update_service]]"
  - "[[agent_service]]"
---

# Backend Service Design (`crates/backend`)

> **Status Legend:** `[Open]` Actively under discussion / awaiting decision | `[Decided]` Agreed and locked | `[Deferred]` Explicitly postponed to a later milestone
>
> **Terminology Key (to avoid overloading "Phase" / "P1"):**
> - **Design Phase (`Phase 0`–`Phase 13`):** Sequential stages of this end-to-end Staff System Design workflow (`Phase 0`–`Phase 6` = BFF Service, API & Rust Blueprint; `Phase 7`–`Phase 13` = Full Production System Design: Capacity, Edge/CDN/Media, Deep FMEA/Resilience, Security/STRIDE/GDPR, Deployment/Migrations/Rollback, DR/Observability/Runbooks, and Cost/Scale-Tier Roadmap). Decisions are numbered `Decision <phase>.<n>`. **Rule:** Every phase begins with fresh web & official-docs research to evaluate current best practices, concrete numbers, and trade-offs before making decisions.
> - **Product Milestone (`Milestone 1`–`Milestone 5`):** The 5 product rollout stages in `docs/architecture/frontend_plan.md` (`Milestone 1` = MVP Catalogue & Search, `Milestone 2` = Knowledge Graph, `Milestone 3` = AI Search & Characters, `Milestone 4` = Sliders/People/Episodes, `Milestone 5` = Users & Personalization).
> - **Temporal Priority (`Priority 1`–`Priority 5`):** Written out in full (never abbreviated `P1`/`P3`).

## Active Discussion / Resume Checkpoint

- **Current Design Phase:** **Approved — All 14 Design Phases (`Phase 0`–`Phase 13`) `[Decided]`** — ready for Milestone 1 implementation (`crates/backend_core` + `crates/backend`)!
- **Completed Phases:** **Phase 0**–**Phase 13** all `[Decided]` (including calibrated PostgreSQL storage math in Section 7.3C, stateless `UsersService` load balancing in `Decision 8.3`, 4-step sharding ladder in Section 11.2, and full `data/seed_cleaning/` 3-AZ S3 + WORM + R2 durability in Section 12.2).
- **Next Action:** Begin Milestone 1 implementation (downstream `postgres_service.proto` delta + `crates/backend_core` + `crates/backend`), or tackle the deferred Proto/Model Consolidation RFC (`Decision 5.4`).
- **Deferred Follow-Ups (`[Deferred]`):**
  - Milestone 3 progressive `@defer` / SSE streaming benchmark for `aiSearch` (`Decision 3.1B`)
  - Repo-wide Proto/Model single-source-of-truth consolidation RFC via `buf.yaml` + shared Python proto package (`Decision 5.4`)

## Phase Progress

| Design Phase | Topic | Status |
|---|---|---|
| **Phase 0** | Discovery, Context Mapping & Phase Roadmap | `[Decided]` |
| **Phase 1** | Scope, Service Boundaries & Functional Requirements | `[Decided]` |
| **Phase 2** | Non-Functional Requirements (NFRs) & Operational Constraints | `[Decided]` |
| **Phase 3** | High-Level Architecture & Communication Patterns | `[Decided]` |
| **Phase 4** | Entity, Domain & Contract Models | `[Decided]` |
| **Phase 5** | API Surface & Contract Specification | `[Decided]` |
| **Phase 6** | Rust Implementation Blueprint & Resilience Design | `[Decided]` |
| **Phase 7** | Capacity Estimation, Traffic Modeling & Infrastructure Sizing | `[Decided]` |
| **Phase 8** | Edge, DNS, CDN, Media/Image Delivery Pipeline & Load Balancing | `[Decided]` |
| **Phase 9** | Deep Resilience, Consistency (CAP/PACELC), Backpressure & FMEA | `[Decided]` |
| **Phase 10** | Security Architecture, STRIDE Threat Model, Secrets & Privacy/GDPR | `[Decided]` |
| **Phase 11** | Deployment Topology, Autoscaling, Zero-Downtime Rollouts & Rollback | `[Decided]` |
| **Phase 12** | Disaster Recovery (RPO/RTO), Backups, Alerting, Chaos & Runbooks | `[Decided]` |
| **Phase 13** | Cost Model (TCO) & Scale-Tier Evolution Roadmap | `[Decided]` |

---

## Phase 0 — Discovery, Context Mapping & Phase Roadmap

**Status:** `[Decided]`

### Document Role (System-Wide Spine vs. Per-Service Docs)

Echora keeps individual microservice internals in dedicated documents (`postgres_integration_architecture_decision.md`, `update_service.md`, `agent_service.md`). Because `crates/backend` is the sole user-facing entry point where every discovery, search, graph, refresh-on-open, and user-library flow converges, **this document serves as both the end-to-end read/discovery system design spine and the `crates/backend` architectural specification**. Downstream gaps discovered top-down are captured in the **Downstream Contract Gap Register** and feed directly into `event_schema_specification.md` and `protos/`.

### 0.1 Context & System Inventory (Repository Reality vs. Planned Architecture)

Echora enforces **one owner per datastore**, **Temporal-orchestrated writes**, **thin NATS notices after commit**, and **gRPC-only internal services** (`vector_service`, `enrichment_service`, `postgres_service`, `agent_service`). The planned Rust **Backend** is the frontend's sole public entry point.

| Component | Language / Location | Current Repo Status | Integration Role with Backend | Known Gaps Blocking Full Frontend |
|---|---|---|---|---|
| **PostgreSQL Service** | Rust (`crates/postgres_service`, `:8004`) | **Built (core)** — storage, merges, outbox relay, basic reads (`GetAnime`, `GetEpisode`, `ListEpisodes`, `GetCharacter`, `ListEntityVersions`) | Primary read store (read-only mTLS ACL for Backend); returns `version` + `next_refresh_at` | Missing Phase 1 read/batch/browse RPCs (`ListAnimeByIds`, `ListCharactersByIds`, `ListCompaniesByIds`, `BrowseAnime`, `ListAiringSchedule`, `ListAnimeCharacters`, `ListCharacterAnime`, `GetCompany`, `ListCompanyAnime`, paginated `ListEpisodes`, `GetAnimeRedirect`) and Phase 2 Knowledge Graph RPCs (`FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities`) |
| **Vector Service** | Python (`apps/vector_service`, `:8001`) | **Built (search)** — `VectorSearchService.Search` (BGE-M3 dense+sparse, OpenCLIP image, payload filters, `with_payload=false`) | Direct hybrid text & visual search (returns IDs + scores) | NATS catalogue event consumers (`vector-anime`, `vector-episode`, `vector-character`) planned; `similar_to_entity_id` (Phase 2) and multi-dimensional named vectors / weighted RRF (Phase 4) planned; `vector_search.proto` not yet in `crates/echora_protos` |
| **Update Service / Temporal** | Rust (`crates/update_service` + `crates/temporal_workflows`, `:7233`) | **Built (core)** — refresh workflows, sweep, requested merges, episode tracking, seed load | Backend triggers priority-1 `Refresh*Workflow` (`USE_EXISTING`) on page open when `next_refresh_at` is due (non-bot, rate-capped) | Backend-side bot detection, rate cap, and budgeted-provider (`page_requested` signal) interaction must be specified |
| **Agent Service** | Python (`apps/agent_service`, `:8005`) | **Built (Jev review suggestions only)** — `SuggestPageAnswers`, `JudgeOpenCases` | Milestone 3 unified synchronous gRPC natural-language search (`Discover` across Anime/Character/Episode) + Milestone 5 TypeSafe **Jev** calibrated recommendation re-ranking | Temporal AI-field worker (synopsis/plot/setting/feel terms) and `Discover` / Jev recommendation RPCs not built yet; `agent_service.proto` not in `crates/echora_protos` |
| **Enrichment Service** | Python (`apps/enrichment_service`, `:8002`) | **Built** — `FetchPage`, `Merge*`, `StartSeedCleaning` | **No direct Backend call** (called only via Temporal workflows / operator tools) | `RunPipeline` removal tracked separately |
| **Users Service** | Undecided (Planned, Phase 5) | **Not built** | Phase 5 accounts, MAL/AniList OAuth, watchlists, ratings, taste profiles over gRPC | Entire service, proto, and DB are future work |
| **Notification Service** | Undecided (Planned) | **Not built** | **No direct Backend call** (consumes `NOTIFICATION_EVENTS` from NATS) | Future work |
| **Review Page** | Python (`apps/review_page`, `127.0.0.1:8003`) | **Built (local HTTP)** | Separate internal operator UI; **not** routed through public Backend | Moves to PostgreSQL approval queue later |
| **Redis** | `redis:8.10.2` (`:6379`, 32 DBs) | **Running in dev** (DB 0 enrichment, DB 1 vector, DB 2 agent, DB 16–31 tests) | Backend entity/query cache (candidate DB 3, or dedicated instance in prod) | Key schema, serialization, TTL, and stampede protection to be designed |
| **NATS JetStream** | `nats:2.15.3-alpine` (`:4222`) | **Running in dev** (`ANIME_EVENTS`, `ANIME_DLQ`, `NOTIFICATION_EVENTS`) | Backend subscribes to `ANIME_EVENTS` for cache invalidation (subscribe-only NATS account) | Durable vs. ephemeral per-replica consumer semantics to be decided |
| **Frontend** | Undecided (Planned) | **Not built** | Sole external consumer of Backend (Phases 1–5 in `frontend_plan.md`) | Framework (SSR vs. SPA), client types, and launch scope to be confirmed |

### 0.2 Repository, Rust & Observability Guardrails (Inherited)

All design decisions for `crates/backend` must respect existing repository contracts:

- **Rust Toolchain & Workspace (`Cargo.toml`, `crates/AGENTS.md`):** Edition `2024`, MSRV `1.92`, workspace resolver `3`, centralized `[workspace.dependencies]` and `[workspace.lints]` (`unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::all + pedantic` under `-D warnings`, `wildcard_enum_match_arm = "deny"`, `unwrap_used = "warn"`, `expect_used = "warn"`).
- **Crate Layering (`crates/AGENTS.md`):** Thin binary entry point over library crate(s); production binaries use `mimalloc` and compile with `target-cpu=x86-64-v3`. Existing reusable crates: `common`, `echora_domain`, `echora_protos`, `event_bus`, `temporal_workflows`.
- **Coding Style (`docs/CODING_STYLE.md`, `docs/rust-guidelines.txt`, `ms-rust` skill):** Verb-first 2+ word function names (`get_`, `find_`, `resolve_`, `build_`, `read_`/`load_`/`fetch_`, `is_`/`has_`), domain-aligned nouns, no bare adjectives, **500 LOC/file** (models exempt), **50 LOC/function** (tests exempt), zero legacy aliases or shims, M-CANONICAL-DOCS format.
- **Contracts (`docs/architecture/echora_contracts.md`):** `anime.py` → `anime.proto` is the single catalogue schema source of truth; Backend is strictly a schema consumer via `crates/echora_protos` (exhaustive destructuring/matching so proto changes fail at compile time).
- **Security (`docs/architecture/postgres_integration_architecture_decision.md`):** Unauthenticated in local dev; before shared deployment: mTLS between internal gRPC services with per-method ACLs (Backend gets read-only `PostgresService` RPCs) and per-service NATS accounts (subscribe-only).
- **Observability (`docs/observability.md`):** OTLP gRPC (`:4317`) via `common::init_telemetry`, W3C `traceparent` propagation, JSON logs with `trace_id`/`span_id`; launch availability target is **`99.5%`** (graduating to `99.9%` per §12.3 — note `docs/observability.md` §3 needs a follow-up sync from `99.9%`), P99 < 500 ms search / < 2 s other RPCs.

### 0.3 Entry-Point Pattern Decision (`[Decided]`)

**Selected Pattern:** **Experience-Focused GraphQL BFF (`crates/backend`) behind a Thin Infrastructure Edge (Reverse Proxy / Ingress / CDN)**.

| Dimension | Pure API Gateway *(Rejected)* | Pure BFF Direct to Internet *(Rejected)* | Selected: Thin Infra Edge + Rust GraphQL BFF (`crates/backend`) |
|---|---|---|---|
| **Edge L4/L7 Defense (TLS, WAF, DDoS, Static CDN)** | Strong | Weak — mixes infra defense into app binary | Handled cleanly by Reverse Proxy / Ingress / CDN |
| **Multi-Service Read Aggregation & Hydration** | Poor — risks "Bloated Gateway" anti-pattern | Strong | Strong — `crates/backend` owns Vector→Postgres hydration, Graph→Entity hydration, `DataLoader` batching, view shaping |
| **Protocol Translation (GraphQL/HTTP ↔ gRPC/Temporal/NATS)** | Partial (generic transcoding only) | Strong | Strong — typed Tonic clients, Temporal refresh-on-open, Redis + NATS cache invalidation |
| **Domain / Business Logic Isolation** | High | Moderate (requires discipline) | High — explicit ownership matrix keeps merging, ranking, persistence, and auth stores in downstream services |
| **Operational Overhead** | Low (if off-the-shelf) | Low (1 service) | Low — single Rust service (`crates/backend`) behind standard deployment ingress; responsive web only (no mobile BFF split needed) |

*Verification notes:* Grounded in Sam Newman's BFF pattern (avoiding a bloated general-purpose gateway), Microsoft Azure Architecture Center's complementary Edge Gateway + BFF layering, and modern Rust `axum` + `async-graphql` + `DataLoader` + `tower-http` + `tonic` BFF architecture patterns.

### 0.4 Phase Roadmap & Order Rationale (`[Decided]`)

1. **Phase 1 — Scope, Service Boundaries & Functional Requirements:** Lock down the exact ownership matrix, end-to-end top-down flows across Milestones 1–5 of `frontend_plan.md`, read-only vs. side-effecting flows (refresh-on-open), downstream contract gaps, and isolation/stubbing strategy for unfinished services.
2. **Phase 2 — Non-Functional Requirements (NFRs) & Operational Constraints:** Define latency/throughput/payload budgets, availability/degradation goals, caching/CDN expectations, security/auth/rate-limiting posture, and observability targets *before* locking transport/caching details.
3. **Phase 3 — High-Level Architecture & Communication Patterns:** Design GraphQL execution + minimal companion HTTP routes (health, binary image upload if chosen), downstream transports (Tonic mTLS gRPC, Temporal client, NATS cache invalidation, Redis cache), request lifecycle, middleware pipeline, and fan-out/hydration patterns.
4. **Phase 4 — Entity, Domain & Contract Models:** Design anti-corruption View Models / DTOs (`AnimeCard`, `AnimeDetail`, `SearchResult`, `AnimeLookupResult` redirect union), canonical error model (bridging `tonic::Status` and `ErrorDetails`), cursor pagination/filtering conventions, and schema evolution rules.
5. **Phase 5 — API Surface & Contract Specification:** Define the concrete GraphQL SDL & companion HTTP route inventory, status codes, idempotency & cache headers, exact downstream gRPC contract delta (`PostgresService`, `VectorService`, `AgentService`), and frontend TypeScript codegen workflow (framework-agnostic for SSR or SPA).
6. **Phase 6 — Rust Implementation Blueprint & Resilience Design:** Define workspace crate layout (`crates/backend` + library split), exact crate choices (`axum`, `tower`/`tower-http`, `async-graphql`, `tonic`, `echora_protos`, `common`, `event_bus`, `temporal_workflows`, `mimalloc`), resilience mechanics (deadlines, retries, circuit breakers, load shedding, graceful shutdown), and layered test strategy.

### 0.5 Phase 0 Decisions Log (`[Decided]`)

| Decision | Choice | Rationale / Implications |
|---|---|---|
| **Frontend API Protocol** | **GraphQL** (`async-graphql` on `axum`) + minimal HTTP utility routes (e.g., `/health`, readiness; binary image upload mechanism decided in Phase 3) | Eliminates over-fetching across rich discovery screens (`AnimeCard` vs. full detail vs. graph explorer) and enables field-level partial responses when optional downstream services degrade. |
| **Client Topology** | **Responsive Web App only** (no native mobile app; frontend framework TBD) | Single web BFF; design must stay framework-agnostic (compatible with both SSR like Next.js/SvelteKit and client-side SPA, standard GraphQL over HTTP, TypeScript codegen). |
| **Design Approach & Launch Scope** | **Top-down end-to-end design** covering Product Milestones 1–5 of `frontend_plan.md`, prioritizing MVP (`Milestone 1`) while surfacing all downstream gaps early | Prevents premature local optimizations and reveals missing `PostgresService` / `VectorService` / `AgentService` contracts before implementation begins. |
| **Edge Deployment** | Sits behind **Reverse Proxy / Ingress / CDN** | `crates/backend` binds plain HTTP inside the cluster/compose network and focuses on BFF + app-level protections rather than TLS termination or WAF. |
| **Document Scope** | **System-wide read/discovery spine + `crates/backend` spec** in `docs/architecture/backend_service.md` | Keeps end-to-end user flows, service boundaries, and downstream contract gaps in one authoritative document linked from `Architecture Index.md`, without duplicating microservice internals. |

---

## Phase 1 — Scope, Service Boundaries & Functional Requirements

**Status:** `[Decided]`

*Verification notes (Phase 1 research):* Verified GraphQL BFF Anti-Corruption Layer (ACL) and partial-response nullability patterns, Hexagonal Architecture (Ports & Adapters with Rust traits and test fakes/mocks) for isolating unstable/unfinished microservices, and Stale-While-Revalidate (SWR) refresh-on-open hardening (edge bot filtering, distributed coalescing locks, token-bucket rate caps). Cross-checked directly against `crates/temporal_workflows/src/refresh_types.rs` (`RefreshTrigger::User`, priority 1, child fan-out demotion to `RefreshTrigger::Fanout` priority 3, and `DEFAULT_BUDGETED_PROVIDERS`).

### 1.1 End-to-End Functional Flow Inventory (Top-Down Across Product Milestones 1–5)

```mermaid
flowchart LR
    Web["Responsive Web App<br/>(SSR or SPA, TBD)"]
    Edge["Reverse Proxy /<br/>Ingress / CDN<br/>(TLS, WAF, Bot Score)"]
    BFF["crates/backend<br/>(Rust GraphQL BFF)"]
    Redis[("Redis<br/>Entity & Lock Cache")]
    NATS[("NATS JetStream<br/>ANIME_EVENTS")]
    PG["PostgresService<br/>(gRPC :8004, Read-Only ACL)"]
    VS["VectorService<br/>(gRPC :8001)"]
    AS["AgentService<br/>(gRPC :8005, Milestone 3)"]
    US["UsersService<br/>(gRPC, Milestone 5)"]
    TP["Temporal<br/>(:7233, RefreshTrigger::User)"]

    Web <-->|"HTTPS / GraphQL"| Edge
    Edge <-->|"HTTP / GraphQL"| BFF
    BFF <-->|"Entity cache + dedupe lock"| Redis
    NATS -->|"Cache invalidation"| BFF
    BFF -->|"Batch hydration, browse, detail, graph"| PG
    BFF -->|"Hybrid text/image & similarity IDs"| VS
    BFF -.->|"Milestone 3: NL search"| AS
    BFF -.->|"Milestone 5: Auth, watchlist, ratings"| US
    BFF -.->|"Async Priority-1 refresh-on-open (non-bot, capped)"| TP
```

| Product Milestone | User-Facing Flow | Traversal Path | Read / Side Effect |
|---|---|---|---|
| **Milestone 1 (MVP)** | **Catalogue Browse & Structured Filters** (`/anime`) | Web → BFF (`browseAnime`) → `PostgresService.BrowseAnime` (cursor-paged `AnimeCard`) | Pure read |
| **Milestone 1 (MVP)** | **Filter Facets & Studio Lookup** (filter sidebar) | Web → BFF (`animeFilterFacets`, `searchCompanies`) → `PostgresService` (cached in Redis) | Pure read *(gap identified)* |
| **Milestone 1 (MVP)** | **Quick Title Autocomplete** (header search bar) | Web → BFF (`suggestAnimeTitles`) → `PostgresService` prefix/trigram lookup (bypasses BGE-M3 inference) | Pure read *(gap identified)* |
| **Milestone 1 (MVP)** | **Airing Schedule** (`/schedule`) | Web → BFF (`airingSchedule(fromUtc, toUtc)`) → `PostgresService.ListAiringSchedule` | Pure read (UTC window; client groups local weekday) |
| **Milestone 1 (MVP — Anime First)** | **Anime Detail Page** (`/anime/:id`) | Web → BFF → L1 `moka` cache → miss → `PostgresService.GetAnimeDetail` (+ `AnimeCardLoader` for relation/partial-source cards; studios, cast, and episode rows shown inline; standalone Episode/Character/Company pages follow once their pipelines & AI text are ready) | **Pure side-effect-free read.** Refresh-on-open triggers from a separate uncached post-load browser call → `UpdateService.RequestRefresh`. *Known launch limits:* finished works' inline casts refresh only via character discovery passes until standalone character pages ship, and inline episode rows show number/title/air date only (no AI synopses yet). |
| **Milestone 1 (MVP)** | **Merged-Anime Redirect** (`/anime/:oldId`) | Web → BFF (`anime(id)`) → `PostgresService.GetAnimeDetail` (`NOT_FOUND`) → `GetAnimeRedirect` → GraphQL union `AnimeMoved` (SSR `301`/`308`) | Pure read (no refresh triggered on tombstoned work) |
| **Milestone 1 (MVP)** | **Regular Hybrid Text Search** (`/search`) | Web → BFF (`search`) → `VectorService.Search(with_payload=false)` → `DataLoader` → `PostgresService.ListAnimeByIds` | Pure read (preserves Vector rank, drops deleted IDs) |
| **Milestone 1 (MVP)** | **Visual / Image Search** (screenshot/poster) | Web → BFF (validates MIME/magic bytes/size) → `VectorService.Search(image, with_payload=false)` → `PostgresService.ListAnimeByIds` | Pure read |
| **Milestone 2** | **Similar Anime** (Overall / Content / Visual) | Web → BFF (`similarAnime`) → `VectorService.Search(similar_to_entity_id)` → `PostgresService.ListAnimeByIds` | Pure read |
| **Milestone 2** | **Knowledge Graph Explorer & Connection Paths** | Web → BFF (`connections`, `connectionPath`) → `PostgresService.FindNeighbors`/`FindReachable`/`FindPath` (default walk: work→work relation types `SEQUEL`/`PREQUEL`/`SIDE_STORY`/`PARENT_STORY`/`SUMMARY`/`FULL_STORY`/`SAME_FRANCHISE`/`SAME_SETTING`/`ALTERNATIVE_VERSION`/`ALTERNATIVE_SETTING`/`SPIN_OFF`/`CROSSOVER`/`CHARACTER`/`ADAPTATION`/`OTHER` + `STUDIO`; `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, `ADAPTED_FROM`/`WAS_ADAPTED_TO` opt-in on request; surfaces provider-agreement counts) → `DataLoader` batch hydration | Pure read |
| **Milestone 2** | **Structural Compare** (2 anime) | Web → BFF (`compareAnime(firstId, secondId)`) → `PostgresService.CompareEntities` + `ListAnimeByIds` | Pure read |
| **Milestone 2** | **Discovery Dashboard** (`/`) | Web → BFF fans out independent section resolvers (`RecentlyAdded`, `HiddenGems`, `ExploreStudio`, `ConnectedFranchises`) | Pure read (partial-response resilient) |
| **Milestone 3** | **Unified Natural-Language AI Search** (`aiSearch`) | Web → BFF → `AgentService.Discover` (owns 100% of intent parsing; returns ranked mixed Anime/Character/Episode IDs) → parallel `DataLoader`s (`ListAnimeByIds`/`ListCharactersByIds`/`ListEpisodesByIds`); chip tweaks re-run deterministic `search` directly | Pure read |
| **Milestone 3** | **Character Semantic Search** | Web → BFF (`searchCharacters`, `similarCharacters`) → `VectorService` → `PostgresService.ListCharactersByIds` | Pure read |
| **Milestone 4** | **Multi-Dim Weight & Direction Sliders** | Single `similarAnime(animeId, modality, weights?, directions?, first)` → `VectorService` (Weighted RRF + direction vector/boost math over full index) → `ListAnimeByIds` *(client debounces ~150ms on drag — zero duplicated JS scoring math)* | Pure read |
| **Milestone 4** | **People (Staff/VAs) & Episode Search** | Additive GraphQL types/queries over `PostgresService` (`P-ECHO-20`) and `VectorService` (`vector-episode-consumer`) | Pure read |
| **Milestone 5** | **Accounts, OAuth Linking, Unlinked List Import/Sync, Watchlist & Franchise Bulk-Add** | Web (`HttpOnly` cookie) → BFF (`/graphql` + `/api/v1/auth/oauth/*` + `/api/v1/library/import`) → `UsersService` (+ Temporal sync/import job resolving provider IDs via `PostgresService.FindEntitiesByPages`); `franchiseChainPreview` walks `PostgresService` `graph_edge` (`SEQUEL`/`PREQUEL`, type-filtered) → `bulkUpsertWatchlistEntries` | Reads + authenticated mutations delegated to `UsersService` |
| **Milestone 5** | **Multi-Interest + Jev Personalized Recommendations** | Pre-computed asynchronously (Temporal → `UsersService` multi-interest clusters + negative vectors → `VectorService` Qdrant Recommend + `PostgresService` graph → `AgentService` TypeSafe **Jev** calibrated fit/dealbreaker re-ranking); BFF reads cached personalized `discoveryFeed` shelves in `< 30 ms` + `dismissRecommendation` feedback | Pure read on homepage (`< 30 ms`); async recompute on list updates |

#### Closed Product Scope Decisions (Resolving `frontend_plan.md` Open Questions)
- **Public discovery first:** Launch Milestones 1–4 are strictly public discovery; user accounts, watchlists, ratings, and personalization ship in **Milestone 5 (`UsersService`)**.
- **Milestone 1 entity scope (Anime-first):** Launch ships **Anime** (`browseAnime`, `search`, `airingSchedule`, and Anime detail pages with studios, cast, and episodes inline). Standalone Episode, Character, and Company pages follow as their pipelines and AI descriptions complete (when Episode/Character pages ship without AI text, mark them `noindex` — mechanics finalized in Phase 8/Frontend SSR); People/Staff wait for Milestone 4 (`P-ECHO-20`).
- **Search entry points:** Conventional `browseAnime` + deterministic `search` launch in Milestone 1 and coexist alongside `aiSearch` in Milestone 3.
- **Milestone 2 Knowledge Graph defaults:** Default walks follow `graph_edge_shape` work→work relation types plus `STUDIO`, with `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, and `ADAPTED_FROM`/`WAS_ADAPTED_TO` opt-in on request, surfacing provider-agreement counts.

### 1.2 Explicit Ownership Matrix & Anti-Bloat Guardrails

To prevent domain logic, ranking algorithms, or persistence rules from leaking into the BFF:

| Responsibility | Owning Layer | Explicit Non-Owner / Pushback Rule |
|---|---|---|
| **TLS termination, HTTP/2–3, WAF, DDoS, IP throttling, edge bot scoring headers, static/image CDN** | **Infra Edge** (Reverse Proxy / Ingress / CDN) | `crates/backend` never terminates public TLS or serves static media |
| **GraphQL schema, query depth/complexity caps, input bounds, request-scoped `DataLoader` batching, view-model shaping (ACL), partial-failure isolation** | **`crates/backend` (BFF)** | Downstream services never format UI-specific GraphQL view shapes |
| **Cross-service read fan-out & hydration** (Vector IDs → Postgres cards; Graph node IDs → typed entities; Phase 5 `UsersService` library overlay) | **`crates/backend` (BFF)** | `PostgresService` never calls other services; `VectorService` never hydrates full catalogue pages |
| **Entity & facet read caching (Redis) + NATS `ANIME_EVENTS` cache invalidation** | **`crates/backend` (BFF)** | `PostgresService` owns DB + outbox publishing, never BFF response caches |
| **Refresh-on-open trigger gating** (browser post-load call, per-visitor `1 / 5 min` IP cap, `next_refresh_at <= now` due check, stale-on-error skip, fire-and-forget call to `UpdateService.RequestRefresh`) | **`crates/backend` (BFF)** | `crates/backend` **never** connects to Temporal (`:7233`) or imports `temporalio-client` (`R-16`); detail reads have zero side effects |
| **Canonical catalogue persistence, SQL filtering/sorting/cursor pagination, `*_visible` visibility filtering, redirect resolution (`merged_into_anime_id`), Knowledge Graph SQL walks (`graph_edge`)** | **`PostgresService`** | `crates/backend` never connects to PostgreSQL or sorts/filters unpaginated tables in memory |
| **Embeddings (BGE-M3, OpenCLIP), vector/sparse search, RRF/Weighted RRF fusion, Qdrant payload filters, similarity-by-ID** | **`VectorService`** | `crates/backend` never queries Qdrant, runs ML models, or computes vector re-ranking |
| **Provider crawling, rate-limited fetching, multi-provider merging, field corrections, deduplication, budgeted-provider pacing (`FetchBudgetedPagesWorkflow`)** | **`EnrichmentService` + `UpdateService` (Temporal)** | `crates/backend` never calls `EnrichmentService` and never owns provider budgets |
| **NL intent parsing, query expansion, multi-hop AI retrieval planning, grounded match explanations, AI-written text fields, TypeSafe Jev calibrated judgments** | **`AgentService`** | `crates/backend` never calls vLLM/LLMs/Jev or constructs prompts |
| **User accounts, multi-provider OAuth tokens (MAL PKCE, AniList, Kitsu), unlinked XML/JSON list import & deterministic sync, watchlists (`WatchStatus`, `BulkUpsertEntries`), ratings, preferences, multi-interest taste clusters & pre-computed recommendation shelves** | **`UsersService` (Milestone 5)** | `crates/backend` validates/propagates session identity & delegates mutations; never persists user domain state, tokens, or recommendation scoring |
| **Operator seed cleaning, approval queue review, feel-term rating** | **`apps/review_page` + Temporal CLI** | `crates/backend` exposes **zero** admin/operator mutations or backdoors |

### 1.3 Refresh-on-Open Policy, Cap & Temporal Security Boundary (`R-05`, `R-16`, `Q-04`)

Because opening a detail page may trigger an asynchronous background write workflow, refresh-on-open is strictly isolated behind **`UpdateService.RequestRefresh(entity_type, entity_id)`** (internal gRPC on `:8006`, allow-listed strictly to `crates/backend`) so **`crates/backend` has zero Temporal client and zero network path to Temporal `:7233`**:

1. **Zero side effects on detail reads (post-load browser call):** `GetAnimeDetail` reads are 100% pure. Refresh-on-open is triggered by a small uncached browser call sent *after* the page loads (`Cache-Control: no-store`, carrying `CF-Connecting-IP`; exact REST route vs. GraphQL mutation, CSRF, and bot rules finalized in Topic 6 / `R-22`).
2. **BFF pre-gates (before calling `UpdateService.RequestRefresh`):**
   - **Per-visitor cap:** Max **`1` refresh trigger per visitor IP per `5 minutes`** (`CF-Connecting-IP`, per-replica in-memory GCRA) + bot filtering.
   - **Due check (`next_refresh_at <= now`):** Checked against the cached `GetAnimeDetail` entry (`next_refresh_at` + `version` stored in `moka`) so fresh pages emit **zero** gRPC calls to `UpdateService`.
   - **Stale-on-error skip:** **Never** trigger a refresh while serving stale-on-error (PostgreSQL is unreachable, so the refresh would fail anyway).
   - **Non-blocking & fail-open:** Fire-and-forget inside a bounded `Semaphore(32)` with a `500 ms` timeout; errors increment `echora_backend_refresh_triggers_total` and never affect reads.
3. **Centralized admission & Temporal dispatch in `UpdateService` (`R-05` Option A start):**
   - **Global cap (`UPDATE_MAX_USER_REFRESHES_PER_MINUTE = 3`, env-configurable):** Kept strictly below the slowest shared provider queues (`MAL_QUEUE_RPS_LIMIT = 0.08` and `ANISEARCH_QUEUE_RPS_LIMIT = 0.08` = `4.8` pages/min), leaving ~37% headroom for Priority 2 episode tracking and Priority 3 sweeps. Runs on **1 `update_service` pod** at launch.
   - **Per-entity coalescing (`UPDATE_USER_REFRESH_DEDUPE_SECS = 900` = `15 min`):** Bounded in-memory dedupe map in `UpdateService` so re-opening an already queued page never re-spends the `3/min` cap; Temporal's `USE_EXISTING` + `RefreshAnimeWorkflow::user_opened` signal-with-start (`ECHO-119`) remains the durable idempotency backstop across restarts.
   - **Temporal security (`R-16`, refined in Topic 9):** Kubernetes `NetworkPolicy` (enforced via Calico on OVHcloud MKS Free) allow-lists Temporal `:7233` strictly to `update-service`, `agent-service` workers, and optional private `temporal-ui`. Temporal enforces **frontend & internode mTLS (`requireClientAuth: true` + `clientCaFiles`)** trusting a **dedicated `cert-manager` CA (`echora-temporal-ca`)** separate from `echora-internal-ca` (certificates issued strictly to `update-service`, `agent-service`, and private `temporal-ui`, so `crates/backend`'s `echora-internal-ca` cert can never authenticate to Temporal `:7233`), alongside `USE_INTERNAL_FRONTEND=true`. Namespace JWT roles (`ClaimMapper`) are deferred until a token issuer or second trust boundary exists.
   - **Measured escalation & multi-pod gate:**
     - **Before adding a 2nd `update_service` pod:** Run a dev Temporal (1.32.3, `matching.enableFairness=true`) spike validating `--fairness-key-rps-limit-default` + per-key weights on `provider-mal` and `provider-anisearch` (cross-worker enforcement + backlog weight behavior). Once verified, Temporal enforces the slow-queue cap server-side and the in-memory cap becomes a crawler guard only.
     - **Episode-tracking escalation:** Monitor `provider-mal` / `provider-anisearch` `schedule_to_start_latency` and refused refreshes. Episode tracking stays Priority 2 at launch; move to Option B (Priority 1 + separate Temporal Fairness Key) if episode alerts arrive late, or Option D (queue-depth admission inside `UpdateService`) if legitimate visitors are refused while queues are idle.
4. **Budgeted-provider boundary (`AniDB`, `ECHO-119`):**
   - `UpdateService.RequestRefresh` sends `RefreshAnimeWorkflow::user_opened` (`RefreshTrigger::User`, Priority 1, signal-with-start), and `RefreshAnimeWorkflow` calls `request_budgeted_pages` to bump due AniDB pages.
   - **Documented limit:** Because `next_refresh_at` excludes budgeted pages, a work refreshed recently by the sweep whose AniDB page is overdue waits up to **7 days** until the work is next due (`Decision 1.3` Option A). *(Cross-doc follow-up: `update_service.md` cites AniDB's cycle as 110 days on line 146 vs. 82 days on line 267.)*

### 1.4 Downstream Contract Gap Register (Caught Top-Down)

These gaps belong to **downstream services** (not Backend business logic), recorded here so contracts can be specified cleanly before/alongside implementation:

| Gap ID | Downstream Service | Missing Contract / Capability | Needed By | Notes / Proposal |
|---|---|---|---|---|
| **GAP-1** | `PostgresService` | Slim card projections (`AnimeCard`, `CharacterCard`, `EpisodeCard` with parent `anime_id`/`anime_title`, `CompanySummary`, `SourceMaterialSummary`) + batch hydrators (`ListAnimeByIds`, `ListCharactersByIds`, `ListEpisodesByIds`, `ListCompaniesByIds`, **`ListSourceMaterialsByIds`**) | Milestone 1 (Search/Browse), Milestone 2 (Graph), Milestone 4 (Episode Search) | `ListSourceMaterialsByIds` was missing from `frontend_plan.md` (`source_material` is a `graph_edge` node); `ListEpisodesByIds` + `EpisodeCard` hydrate vector/AI episode search hits without N+1 parent anime fetches |
| **GAP-2** | `PostgresService` | **`GetAnimeDetail(anime_id)`** (page-shaped `REPEATABLE READ` snapshot carrying `company_id`, `source_material_id`, resolved `(relation_type, target_anime_id)`, unresolved `(relation_type, title?, sources)`, and `partial_sources` with `shared_with_anime_ids`; returns `NOT_FOUND` on deleted/merged works so redirects keep working while `GetAnime` stays untouched for internal callers), `BrowseAnime`, `ListAiringSchedule`, `ListAnimeEpisodes` (paginated slim; `ListEpisodes` untouched), `ListAnimeCharacters`, `ListCharacterAnime`, `GetCompany`, `ListCompanyAnime`, and post-M1 `GetEpisodeByNumber(anime_id, episode_number)` (unique `(anime_id, episode_number)` covering specials `0`) | Milestone 1 (Detail/Browse/Schedule/Episodes) & Post-M1 (standalone pages) | Resolves `R-04` without polluting Enrichment's `anime.proto` merge model; BFF hydrates relation & sibling cards via `AnimeCardLoader` so every card stays fresh via its own NATS events |
| **GAP-3** | `PostgresService` | Merged-anime redirect lookup (`Decision 1.2` Option A): keep `GetAnime` and `GetAnimeDetail` returning `NOT_FOUND` on deleted/merged works (preserving `VectorService`'s deletion-confirmation contract and Google AIP uniformity), paired with dedicated `GetAnimeRedirect(anime_id)` RPC (multi-hop `A → B → C` CTE against `anime_visible`; cached 24h in BFF & reusable by M5 `UsersService`) | Milestone 1 | Rejected `oneof` inside `GetAnimeResponse` and `ErrorInfo`-only metadata |
| **GAP-4** | `PostgresService` | `ListFilterFacets` (dynamic open tables with visible counts) + `SuggestAnimeTitles` / `SearchCompanies` backed by unified `anime_search_name` projection (`text_pattern_ops` B-tree + `pg_trgm` GIN, 1–15 ms, zero GPU) | Milestone 1 | Locked in `Decision 1.1A` & `1.1B`; protects GPU/BGE-M3 capacity from 5–10× keystroke autocomplete bursts |
| **GAP-5** | `VectorService` & `crates/echora_protos` | **Migrate `VectorSearchService.Search` to real gRPC statuses (`R-03`)** (`INVALID_ARGUMENT`, `UNAVAILABLE`, `INTERNAL` with `google.rpc.ErrorInfo { reason, domain }`) and **delete `SearchResponse.error`** (renumbered without `reserved`, updating `scripts/populate_vector_observability.py`; follow-up PR converts `vector_admin.proto` + `enrichment_service.proto` and deletes `shared_proto/v1/error.proto`); compile `vector_search.proto` into `crates/echora_protos`; add `company_ids` & `themes` to `qdrant_config.py` payload indexes (`Decision 1.4B`), plus `atmosphere`/`mood` in M3–M4; sync stale `docs/qdrant_payload_filters.md` | Milestone 1 | Locked in `Decision 1.4A`, `1.4B`, and `R-03` (prevents Qdrant outages from looking like HTTP 200 "no results" to breakers/metrics) |
| **GAP-6** | `VectorService` | NATS catalogue event consumers (`ECHO-114`) so Qdrant stays in sync with PostgreSQL; `similar_to_entity_id` + modality selection (`overall`/`content`/`visual`); Milestone 4 named vectors, Weighted RRF, and server-side Movie Tuner `direction_axes` scoring inside `Search` | Milestone 1 (sync), Milestone 2, Milestone 4 | Until consumers ship, Backend handles IDs present in Qdrant but missing in Postgres gracefully; all similarity & direction scoring stays strictly inside `VectorService` |
| **GAP-7** | `PostgresService` | Knowledge Graph RPCs (`FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities`) returning provenance/claim counts | Milestone 2 | Specified in `Database Schema.md` (`P-ECHO-22`), not yet in `postgres_service.proto` |
| **GAP-8** | `AgentService` & `crates/echora_protos` | Unified `Discover` RPC (handles intent parsing + mixed Anime/Character/Episode retrieval) + `agent_service.proto` in `crates/echora_protos`; AI-written synopsis/fields | Milestone 3–4 | Intent parsing lives strictly in `AgentService`; returns ranked mixed `(entity_type, id)` hits that BFF hydrates in parallel via `DataLoader`s; degrades cleanly when `synopsis` is `None` |
| **GAP-9** | `UsersService` *(+ `AgentService` Jev / Temporal)* | Native accounts, multi-provider OAuth linking (MAL PKCE, AniList, etc.), unlinked XML/JSON list import & dry-run diff (canonical mapping via `PostgresService.FindEntitiesByPages`), watchlist CRUD + `BulkUpsertEntries`, `ListUserAnimeEntries`, negative feedback, and pre-computed multi-interest + TypeSafe Jev personalized recommendation shelves | Milestone 5 | Isolated behind `UserLibraryPort` + capability toggle; BFF never stores tokens, parses XML, or runs recommendation scoring |
| **GAP-11** | `UpdateService`, `PostgresService`, `Enrichment`, `VectorService` | **Image Mirroring Pipeline & Pre-Launch Anime Backfill (`R-13`, `Q-06`):** Add `provider` + `position` to `AnimeImages` (`anime.proto`) and `anime_image` (replace alphabetical sort in `anime_proto_mapper.py` with `(provider_order, position)` aligned via `check_postgres_schema.py`); add `mirrored_image` + `mirrored_image_status` lookup table + `RecordMirroredImage` RPC (bumping referring works' versions & emitting `anime.updated`); add `mirror_entity_images` Temporal activity in `crates/update_service` on dedicated `image-fetch` queue(s); switch `VectorService` from `ImageDownloader` provider fetches to read-only `echora-media` S3 reads (follow-up: redefine `image_embed_hash` over mirrored keys in `event_driven_architecture.md`); complete pre-launch anime cover/poster/banner backfill (`~80k–120k` masters, zero placeholders at launch) | Milestone 1 (anime first; episodes/characters follow same pipeline post-M1) | Permanent key format `masters/<sha256[0..2]>/<sha256>.<ext>` (extension from magic bytes); masters never deleted at launch |

### 1.5 Isolating `crates/backend` from Unfinished Microservices

To let `crates/backend` build, test, and ship Phase 1 independently while downstream services evolve:

1. **Hexagonal Ports & Adapters (Rust Traits):** GraphQL resolvers depend **only** on narrow async port traits (`CatalogueReadPort`, `VectorSearchPort`, `RefreshTriggerPort`, `EntityCachePort`, and later `AgentDiscoveryPort`, `UserLibraryPort`), never on raw `tonic` client structs or proto messages.
2. **Contract-First Protos + In-Memory Fakes:** Once Phase 1 RPCs are added to `protos/postgres_service/v1/postgres_service.proto`, `crates/echora_protos` generates compile-checked Rust types immediately. Backend can implement and test its entire GraphQL schema, `DataLoader` batching, redirect handling, and caching against synthetic in-memory fakes before `postgres_service` finishes every SQL query.
3. **Explicit Capability Flags (Temporary Rollout Gates):** Runtime config toggles (`ENABLE_REFRESH_ON_OPEN`, `ENABLE_GRAPH_QUERIES`, `ENABLE_AI_SEARCH`, `ENABLE_USER_LIBRARY`) allow cleanly disabling unbuilt downstream features without crashing startup, returning a well-defined `FEATURE_UNAVAILABLE` error or omitting optional sections. Per Echora's Zero Legacy policy, each toggle is deleted once its downstream service ships permanently.
4. **GraphQL Partial-Response Nullability (`R-02`):** Every GraphQL field resolved by its own remote RPC call (including root query fields and separately fetched tabs/loaders like `Anime.episodes`, `Anime.characters`, `ResolvedAnimeRelation.anime`, `PartialSource.sharedWithAnime`, `similarAnime`, `connections`, `viewerEntry`) is **nullable** so any single downstream failure degrades only that section without null-bubbling the parent or sibling homepage shelves. Only fields arriving atomically inside the parent payload (or list items returned together from one batch call, such as `[AnimeCard!]`) stay non-null.
5. **Non-Critical Dependency Fail-Open:** Redis cache errors fall back to `PostgresService` (with metrics/circuit breaker); Temporal refresh errors never fail a read; NATS disconnects fall back to short Redis TTL expiry until NATS reconnects.

### 1.6 Phase 1 Trade-Off Analysis & Decisions (`[Decided]`)

> **Timezone & Airing Schedule Note (Baseline):** Per `docs/timezone_analysis.md`, all stored air times are normalized to **UTC** (after converting JST from MAL/Kitsu). `PostgresService.ListAiringSchedule(from_utc, to_utc)` operates on UTC windows so Backend can cache the active 7-day schedule under a single shared Redis key rather than fragmenting cache keys across ~400 IANA timezones; the responsive web UI groups timestamps into the visitor's local weekday.

#### `Decision 1.1` — Header Autocomplete & Dynamic Filter Facets (`GAP-4`) — `[Decided]`

*Verified against:*
- **Internal schema & docs:** `crates/postgres_db/migrations/20261118000001_create_lookup_and_name_tables.sql` (enum tables vs. dynamic `genre`, `tag`, `demographic`, `content_warning`, `atmosphere`, `mood`), `20261118000003_create_anime_and_outbox_tables.sql` (`anime.title`, `title_english`, `title_japanese`, `anime_visible`), `20261118000004_create_anime_names_classification_images_tables.sql` (`anime_title`, `anime_synonym`, `theme`), `20261118000006_...sql` (`company.name`), and `docs/vector_service_capacity_plan.md` (local baseline benchmarks; note that production VM specs will be higher, so our goal is **hardware-agnostic algorithmic optimization** that carries over to any machine).
- **External docs & 2025–2026 practices:** PostgreSQL 18 `pg_trgm` GIN vs. GiST, `text_pattern_ops` B-tree for 1–2 char prefixes/Kanji, single unified search-name projection table vs. multi-table `UNION ALL` query-planner overhead, and 40k-row PostgreSQL vs. Meilisearch/Typesense architecture trade-offs.

##### How the 3 Search Modes Fit Together (No Overlap)

| User Action | Search Mode | Backing Engine | Purpose |
|---|---|---|---|
| **Typing in search bar / studio picker** *(before Enter)* | **1. Instant Typeahead / Autocomplete** *(Sub-Decision 1.1A)* | `PostgresService` (`SuggestAnimeTitles`, `SearchCompanies`) + BFF cache | Sub-20 ms navigational jump to a known anime/studio (`"frie"`, `"86"`, `"aot"`, `"進撃"`) with zero ML compute |
| **Pressing Enter / browsing catalogue** *(Milestone 1)* | **2. Traditional Search** (`browseAnime` + `search`) | `PostgresService` (structured browse/sort) + `VectorService` (BGE-M3 dense+sparse text & OpenCLIP image) | Deterministic catalogue filtering and fast keyword/semantic/visual retrieval—no LLM in the loop |
| **Conversational / multi-constraint discovery** *(Milestone 3)* | **3. Unified Natural-Language AI Search** (`aiSearch`) | `AgentService` (`Discover`) → `VectorService` + Knowledge Graph | Intent parsing (mixed Anime/Character/Episode), multi-hop graph+vector retrieval, grounded explanations, and tweakable constraint chips |

##### Sub-Decision 1.1A — Instant Typeahead / Autocomplete Engine (`[Decided]` → Option 1)

> **Decision (`[Decided]`):** Adopt **Option 1** — new PostgreSQL unified `anime_search_name` projection table (cross-doc follow-up: design and document this projection beside `graph_edge` in `Database Schema.md`, maintained transactionally on save, delete, and first merge) indexed with `lower(...) text_pattern_ops` B-tree + `gin_trgm_ops` GIN (plus `company.name` autocomplete) behind `PostgresService`, paired with a BFF hot-prefix cache in `crates/backend`. Rejected Options 2–4 (dedicated search engine adds a 5th datastore for ~40k rows; BGE-M3 wastes ML compute on partial keystrokes; deferring degrades day-one UX). Exact DTOs and GraphQL/gRPC contracts will be specified in Phases 4 and 5.

| Option | Algorithmic & Infra Cost | System-Wide Trade-Offs & Ripple Effects |
|---|---|---|
| **Option 1 *(Selected)*: PostgreSQL unified projection table (`anime_search_name` maintained transactionally inside `SaveAnime`/`DeleteAnime`, matching `graph_edge`) with `lower(...) text_pattern_ops` B-tree + `gin_trgm_ops` GIN + BFF hot-prefix cache** | **1–15 ms** (single index scan; `<1 ms` on BFF cache hit), **zero ML/GPU compute**, zero extra datastore (40k anime fit in a few MB of Postgres `shared_buffers`). | **Pros:** Maximizes efficiency on *any* machine—never wastes a 568M-param BGE-M3 transformer pass on partial keystrokes (`"f"`, `"fr"`, `"fri"`) or 5–10× keystroke bursts; **single unified table avoids the 5-branch `UNION ALL` planner trap** (where Postgres scans `anime`, `anime_title`, `anime_synonym` separately and sorts in memory before `LIMIT`); `text_pattern_ops` handles 1–2 char prefixes & 2-char Kanji (`"86"`, `"進撃"`) while `gin_trgm_ops` handles 3+ char infix & typos; ACID-consistent with `anime_visible`; deterministic ranking (exact → prefix → trigram, tie-broken by popularity/`score_weighted`). **Cons:** Adds `anime_search_name` projection maintenance inside `postgres_db` (same transactional pattern as `graph_edge`), 2 `PostgresService` RPCs, and simpler typo-cost tuning than a dedicated search engine (no 2-char arbitrary Kanji *infix* matching unless `PGroonga` is added later). |
| **Option 2 *(Rejected)*: Dedicated Search Engine (Meilisearch / Typesense)** | **<5 ms** queries, but adds a **5th stateful datastore** + sync pipeline. | **Pros:** Best-in-class typo tolerance, highlighting, and ranking tuning out of the box. **Cons:** Heavy operational tax for ~40k rows—requires a new NATS consumer, drift-reconciliation job, backups, and monitoring, with eventual consistency + split-brain failure modes. |
| **Option 3 *(Rejected)*: Route Typeahead through `VectorService` (BGE-M3)** | Transformer forward pass on every keystroke (**O(model)** vs. **O(log N)**). | **Pros:** Zero new `PostgresService` RPCs/indexes. **Cons:** Algorithmically mismatched on *any* hardware—burns GPU/CPU inference & batching slots on 5–10× partial-prefix bursts, poor partial-word prefix recall (`"Stei"`, `"86"`), and eventual consistency lag with Qdrant. |
| **Option 4 *(Rejected)*: Defer Typeahead in Milestone 1 (Submit-only Traditional Search)** | Zero Milestone 1 SQL/index work. | **Pros:** Smaller initial `PostgresService` scope. **Cons:** Worse UX on day one and pushes simple navigational lookups (*"go to Frieren"*) onto full BGE-M3 semantic searches anyway. |

##### Sub-Decision 1.1B — Filter Facets (`ListFilterFacets`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — Global `PostgresService.ListFilterFacets` for dynamic open tables (`genre`, `tag`, `theme` + description, `demographic`, `content_warning`, approved `atmosphere`/`mood`, plus `min_year`/`max_year`), scoped to `anime_visible` with global visible-work counts. Fixed canonical enums (`anime_type`, `anime_status`, `anime_rating`, `anime_season`, `source_material_type`) come directly from GraphQL/TypeScript codegen. Rejected Option B (per-click cross-filtered counts) and Option C (hardcoded frontend lists). Exact caching layers, TTLs, and invalidation mechanics will be finalized in Phases 2–3.

Fixed enums (`anime_type`, `anime_status`, `anime_rating`, `anime_season`, `source_material_type`) are **already compiled into GraphQL enums** via `anime.py` → `anime.proto` → TypeScript codegen—no facet RPC is needed for them. Open data-driven tables (`genre`, `tag`, `theme` + description, `demographic`, `content_warning`, and later approved `atmosphere`/`mood` feel terms + `min_year`/`max_year`) cannot be static enums. All 7 junction tables already have covering indexes (`anime_genre_genre_idx`, `anime_tag_tag_idx`, `anime_theme_theme_idx`, `anime_demographic_demographic_idx`, `anime_content_warning_content_warning_idx`, `anime_atmosphere_atmosphere_idx`, `anime_mood_mood_idx`) in migration `0004`.

| Option | Freshness & Load | System-Wide Trade-Offs & Ripple Effects |
|---|---|---|
| **Option A *(Selected)*: Global `PostgresService.ListFilterFacets` for dynamic tables only (scoped to values present on `anime_visible`, with global visible-work counts; cached in BFF—details in Phases 2–3)** | **~1 ms** on cache hit; ~1 lightweight DB query per cache window globally (single-flight coalesced). | Always stays in sync when enrichment discovers new tags/themes or the feel pass approves new `mood`/`atmosphere` terms (zero frontend redeploys); hides zero-result dead tags; global counts let the sidebar sort popular tags first and show theme descriptions + exact `min_year`/`max_year` slider bounds. **Explicitly avoids dynamic cross-filtered facet recalculation** (which would force uncacheable multi-table `GROUP BY` queries on every filter click). |
| **Option B *(Rejected)*: Dynamic cross-filtered facet counts (recomputed per active filter combination)** | High DB load (multi-table `GROUP BY` per filter click; combinatorial cache explosion). | Shows exact remaining counts for every tag given active filters, but adds heavy PostgreSQL CPU pressure for marginal gain on a 40k catalogue. |
| **Option C *(Rejected)*: Hardcoded facet JSON lists in Frontend** | Zero backend queries. | Immediately drifts from DB tables, breaks silently on typos/renames, and requires frontend redeploys whenever new feel terms or tags appear. |

#### `Decision 1.2` — Merged-Anime Redirect Contract (`GAP-3`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — keep `PostgresService.GetAnime` returning `NOT_FOUND` on deleted/merged works (preserving Google AIP uniformity and `VectorService`'s deletion-confirmation contract), and add a dedicated `PostgresService.GetAnimeRedirect(anime_id)` RPC encapsulating the bounded multi-hop `A → B → C` CTE against `anime_visible`. `crates/backend` caches redirects and returns the GraphQL union `AnimeLookupResult = Anime | AnimeMoved | NotFound`; the web frontend performs the HTTP `301`/`308` or SPA route redirect. Rejected Option B (`ErrorInfo` metadata on every 404) and Option C (`oneof` / transparent server-side following).

*Verified against:* Google API Improvement Proposals (**AIP-122**, **AIP-136**, **AIP-164**) and existing `GetAnime` callers (`VectorService` confirms deletion via `GetAnime` → `NOT_FOUND` per `docs/architecture/event_driven_architecture.md`).

**Layer Separation for Redirects (No HTTP Leakage into gRPC):**
- **`PostgresService.GetAnime(id)`:** Pure visible-entity lookup (`anime_visible` or `NOT_FOUND`). Knows nothing about redirects or HTTP.
- **`PostgresService.GetAnimeRedirect(id)`:** Walks multi-hop `merged_into_anime_id` chains (`A → B → C`) via a bounded recursive CTE with cycle protection, verifying the final target is in `anime_visible`, and returns `optional string target_anime_id` (no HTTP concepts).
- **`crates/backend` (`Query.anime(id)`):** Checks BFF cache (`anime:<id>`, then `redirect:<id>`); on cache miss calls `PostgresService.GetAnimeDetail` over gRPC (never PostgreSQL directly), and only on `NOT_FOUND` calls `PostgresService.GetAnimeRedirect` over gRPC. Returns nullable `AnimeLookupResult` (`Anime | AnimeMoved { targetAnimeId } | EntityNotFound`); **`EntityNotFound` → SSR `404`**, **`AnimeMoved` → SSR `301`/`308` permanent redirect**, and **`null` + non-empty `errors[]` → SSR `5xx` (never `404`)**.
- **Responsive Web Frontend (SSR / Router):** Receives `AnimeMoved { targetAnimeId }` and performs the actual browser redirect (HTTP `301`/`308` during SSR for SEO, or client-side router replace in SPA mode).

| Option | Round-Trips on Merged ID | Contract & Cross-Service Impact |
|---|---|---|
| **Option A *(Selected)*: Keep `GetAnime` returning `NOT_FOUND` + add `GetAnimeRedirect(anime_id)` RPC (cached in BFF)** | **0 gRPC calls** on `redirect:<id>` cache hit; **2 gRPC calls** (`GetAnime` → `GetAnimeRedirect`) on cold uncached 404/merged hit (<5 ms on internal LAN). | **Standard BFF/Gateway resolver convention (`ResolveResource` / `GetAnimeRedirect`).** Preserves `GetAnime`'s `NOT_FOUND` deletion-confirmation contract for `VectorService` without paying for redirect-chain SQL on every 404. Strongly typed proto message; clean isolation of multi-hop `A → B → C` CTE; **also directly reusable by Milestone 5 `UsersService`** to repair merged watchlist IDs without fetching full `VisibleAnime` payloads. *(Negative caching for unknown 404 UUIDs protects against bot scans in Phase 3.)* |
| **Option B *(Rejected)*: Keep `GetAnime` returning `NOT_FOUND` + carry `merged_into_anime_id` in gRPC Rich Error Model (`google.rpc.ErrorInfo`, via `tonic-types`)** | **1 gRPC call** even on cold miss. | **Also an idiomatic gRPC convention** (Google Rich Error Model: `Code::NotFound` + `ErrorInfo { reason: "ANIME_MERGED", metadata: { "target_anime_id": "..." } }`). Preserves `VectorService`'s `NOT_FOUND` check without altering `GetAnimeResponse`. **Trade-off:** Runs redirect SQL on *every* `GetAnime` 404 (including `VectorService` delete confirmations), relies on `ErrorInfo` decoding instead of a typed RPC, and Milestone 5 `UsersService` still needs a lightweight redirect lookup without loading full `Anime` records. |
| **Option C *(Rejected)*: `oneof` inside `GetAnimeResponse` or transparent server-side following (`GetAnime(A)` returning `OK` with `Anime B`)** | 1 gRPC call | **Rejected:** Both break `VectorService`'s deletion-confirmation rule (`event_driven_architecture.md`: `VectorService` only deletes Qdrant point `A` when `GetAnime(A)` returns `NOT_FOUND`—returning `OK` leaves stale duplicate point `A` in Qdrant forever!). Transparent following without canonical redirects also creates duplicate SEO URLs (`/anime/A` and `/anime/B`). |

#### `Decision 1.3` — Budgeted-Provider Refresh-on-Open (`AniDB`, `ECHO-119`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — `crates/backend` calls `UpdateService.RequestRefresh(entity_type, entity_id)` (`:8006`) only when `next_refresh_at <= now` (and never while serving stale-on-error); `UpdateService` dispatches `Refresh*Workflow(RefreshTrigger::User)` with signal-with-start of `user_opened` (`ECHO-119`), and `Refresh*Workflow` signals `FetchBudgetedPagesWorkflow` (`request_budgeted_pages`). Neither `PostgresService` nor `crates/backend` knows about provider budgets or connects to Temporal (`R-16`). Accepted limit: an overdue AniDB page on an otherwise fresh work waits up to 7 days until the work is next due. Rejected Option B (leaking `has_due_budgeted_page` into `GetAnime` and coupling Backend to `FetchBudgetedPagesWorkflow`).

*Verified against:* `crates/temporal_workflows/src/refresh_types.rs` (`DEFAULT_BUDGETED_PROVIDERS`, `RefreshTrigger::User`), `crates/temporal_workflows/src/refresh_workflow.rs` (budgeted pages never move `next_refresh_at`), and `docs/architecture/postgres_integration_architecture_decision.md` (`PostgresService` holds no refresh/enrichment policy).

| Option | Boundary Cleanliness | Freshness & System Impact |
|---|---|---|
| **Option A *(Selected)*: Backend only starts `Refresh*Workflow(RefreshTrigger::User)`; `Refresh*Workflow` signals `FetchBudgetedPagesWorkflow`** | **Strict separation of concerns.** Neither `crates/backend` nor `PostgresService` knows `BUDGETED_PROVIDERS` (policy stays solely in `temporal_workflows`/`update_service`). Zero extra Temporal RPC from Backend. | When an entity's `next_refresh_at` is due and a user opens it, `Refresh*Workflow` runs at Priority 1 and signals `FetchBudgetedPagesWorkflow`. **Trade-off:** Because budgeted pages never advance `next_refresh_at`, if non-AniDB providers are fresh while *only* AniDB is stale, opening the page waits until the entity's regular due time (or background `FetchBudgetedPagesWorkflow` drain) to refresh AniDB. |
| **Option B *(Rejected)*: `GetAnime` returns `has_due_budgeted_page: bool`; Backend signals `FetchBudgetedPagesWorkflow` directly** | **Leaky boundary.** Forces `PostgresService` to know `BUDGETED_PROVIDERS` and join `provider_page` on every `GetAnime` read, expands Redis entity cache payload, and couples Backend to `FetchBudgetedPagesWorkflow`'s signal contract. | Bumps a stale AniDB page immediately on user visits even when all 7 other providers are already fresh (marginal user benefit given AniDB's 200 req/day global cap across ~40k works). |

#### `Decision 1.4` — Search vs. Browse Filter Inputs & Qdrant Parity (`GAP-5`) — `[Decided]`

*Verified against:*
- **Live code (`libs/common/src/common/config/qdrant_config.py` lines 316–361):** Actually indexes `type`, `status`, `rating`, `source_material`, **`is_nsfw`** *(note: `docs/qdrant_payload_filters.md` stalely says `nsfw`)*, `genres`, `tags`, `demographics`, `content_warnings`, `year`, `season`, **`duration_seconds`** *(doc stalely says `duration`)*, `sources`, `score.mean`, `score.weighted`, and per-provider `statistics.*`.
- **PostgreSQL-only today (not yet indexed in Qdrant):** `company_ids` (studios/producers), `themes`, `atmosphere`, `mood`, `episode_count`, `streaming_platforms`, `country_of_origin`.
- **External best practices:** Apollo & The Guild GraphQL schema design guidelines (operation-specific filter input types composing shared scalar/range operator inputs).

##### Sub-Decision 1.4A — GraphQL Filter Input Modeling (`[Decided]` → Option A)

> **Decision (`[Decided]`):** Adopt **Option A** — separate `AnimeBrowseFilterInput` (PostgreSQL `browseAnime`) and `AnimeSearchFilterInput` (Qdrant `search`), composing shared scalar/range operator inputs (`IntRangeInput`, `FloatRangeInput`) and canonical GraphQL enums. Guarantees compile-time schema accuracy with zero silent filter drops. Rejected Option B (single shared filter with runtime rejection).

| Option | Type Safety & DX | System & Evolution Impact |
|---|---|---|
| **Option A *(Selected)*: Separate `AnimeBrowseFilterInput` (PostgreSQL) vs. `AnimeSearchFilterInput` (Qdrant) composing shared scalar/range inputs (`IntRangeInput`, `FloatRangeInput`, enums)** | **Compile-time safe.** GraphQL schema + TypeScript codegen make sending an unsupported filter to Qdrant impossible; zero silent filter drops (*"Factual constraints win"*). | Matches Apollo & The Guild's recommended composition pattern. Adding a new Qdrant payload index later is a clean additive field on `AnimeSearchFilterInput` with zero breaking changes. |
| **Option B *(Rejected)*: Single shared `AnimeFilterInput` with runtime rejection on `search`** | Weak — shifts capability mismatches to runtime `BAD_USER_INPUT` errors. | Frontend can accidentally send Postgres-only filters (`studioId`, `episodeCount`) to `search`, requiring fragile UI-side allowlists that duplicate backend knowledge. |

##### Sub-Decision 1.4B — Expanding Qdrant Payload Indexes (`GAP-5`) — `[Decided]` → Option 1

> **Decision (`[Decided]`):** Adopt **Option 1** — add `company_ids` (canonical `company.id` UUIDv7s) and `themes` as **Qdrant payload keyword indexes** (zero new embeddings; <5 MB RAM across 40k anime points) in `qdrant_config.py` / `VectorService` indexer, and plan `atmosphere`/`mood` payload indexes for Milestones 3–4. Note also the live-code field names `is_nsfw` and `duration_seconds` (`docs/qdrant_payload_filters.md` needs syncing). Rejected Option 2 (keeping studio/theme filtering Browse-only).

| Option | Search UX | Qdrant Indexing & Memory Trade-Off |
|---|---|---|
| **Option 1 *(Selected)*: Add `company_ids` (studios) + `themes` to `qdrant_indexed_payload_fields` (and `atmosphere`/`mood` when Milestones 3–4 land)** | Lets users run studio- and theme-filtered semantic searches (e.g., *"dark thriller by Madhouse"*) with exact Qdrant pre-filtering—never broken Backend post-filtering (which destroys top-K recall). | Adding 2–4 keyword payload indexes on ~40k anime points adds negligible RAM (<5 MB) and ~0 ms query overhead in Qdrant, and keeps `AnimeSearchFilterInput` nearly identical to `AnimeBrowseFilterInput`. |
| **Option 2 *(Rejected)*: Do NOT add `company_ids` / `themes` to Qdrant; keep them Browse-only** | Studio and theme filtering only works on `/anime` Browse, not `/search` Hybrid Search. | Zero change to `qdrant_config.py`, but creates UX asymmetry between `/anime` and `/search` filter bars. |

#### `Decision 1.5` — Ownership Matrix & Flow Boundaries Sign-Off — `[Decided]`

> **Decision (`[Decided]`):** Approved the Section 1.1–1.2 ownership matrix and strict separation of concerns across Infra Edge, `crates/backend` (GraphQL BFF), `PostgresService`, `VectorService`, `EnrichmentService`/`UpdateService`, `AgentService`, `UsersService`, and `apps/review_page`. Phase 1 is complete.

---

## Phase 2 — Non-Functional Requirements (NFRs) & Operational Constraints

**Status:** `[Decided]`

*Verification notes (Phase 2 research):*
- **Internal baselines:** Cross-checked `docs/observability.md` (99.9% availability SLO, P99 < 500 ms search / < 2 s other RPCs, < 1% error ratio, W3C `traceparent`, trace-ID exemplars, `OTEL_RECORD_QUERY_TEXT`), `docs/postgres_service_benchmark_plan.md` (open-model k6 load testing, 2-second graph statement timeout in `Database Schema.md`), `Cargo.toml` (`opentelemetry = 0.32`, `tracing-opentelemetry = 0.33`), and `crates/common/src/telemetry.rs` *(gap spotted: `common::init_telemetry` does not yet register `TraceContextPropagator::new()` globally—needed for HTTP ↔ gRPC W3C propagation)*.
- **External standards & Rust ecosystem:** Verified `async-graphql` v7 built-in schema guards (`limit_depth`, `limit_complexity`, `disable_introspection`, and using the `tracing` feature to bridge into our workspace `tracing-opentelemetry = 0.33` without `opentelemetry` crate version skew or scalar span explosion), `tower_governor` (in-memory GCRA) vs. distributed Redis rate limiting, OWASP GraphQL Security Cheat Sheet + IETF OAuth 2.0 for Browser-Based Applications (BFF-for-Web `HttpOnly` cookie + CSRF defense-in-depth), and `opentelemetry-http` `HeaderExtractor` / Tonic `MetadataMap` propagation.

### 2.1 Performance, Throughput & Payload Budgets

Our goal is **hardware-agnostic efficiency** so optimizations carry over to any deployment tier. These numbers serve as **initial benchmark baselines** (measured as one complete server-side HTTP request → HTTP response cycle at `crates/backend`, excluding client internet RTT), to be validated and tightened with open-model k6 load tests once downstream services are ready:

| Flow Class | Entities Covered | Target P50 | Target P99 (SLO) | BFF Overhead Budget | Primary Bottleneck / Guard |
|---|---|---|---|---|---|
| **Typeahead / Autocomplete** | `suggestAnimeTitles`, `searchCompanies` *(M1)*; `suggestCharacters` *(M3)* | `< 10 ms` (`< 2 ms` cache hit) | `< 50 ms` | `< 3 ms` | Postgres single-index prefix/trigram lookup + BFF hot-prefix cache |
| **Filter Facets** | `animeFilterFacets` *(M1)* | `< 2 ms` (cache hit) | `< 30 ms` | `< 2 ms` | Single global Redis cache entry + single-flight miss coalescing |
| **Detail Page Read (Cached)** | `anime`, `episode`, `character`, `company` *(M1)* | `< 5 ms` | `< 30 ms` | `< 3 ms` | Redis entity cache (evicted in `< 1 s` by NATS `ANIME_EVENTS`) |
| **Detail Page Read (Uncached) & Browse** | `anime`, `episode`, `character`, `company`, `browseAnime`, `airingSchedule` *(M1)* | `< 25 ms` | `< 150 ms` | `< 10 ms` | `PostgresService` indexed read + `DataLoader` batching |
| **Traditional Hybrid Text Search** | `search` anime *(M1)*; `searchCharacters` / `similarCharacters` *(M3)*; `searchEpisodes` *(M4)* | `< 80 ms` | `< 500 ms` *(matches `observability.md`)* | `< 10 ms` | `VectorService` BGE-M3 + Qdrant + batch Postgres hydration |
| **Visual / Image Search** | `search(image)` *(M1)* | `< 200 ms` | `< 1,000 ms` | `< 15 ms` | Multipart validation + OpenCLIP ViT-L-14 + `ListAnimeByIds` |
| **Knowledge Graph Queries** | `connections`, `connectionPath`, `compareAnime` *(M2)* | `< 100 ms` | `< 2,000 ms` *(matches 2s SQL `SET LOCAL` timeout)* | `< 15 ms` | `PostgresService` bounded recursive SQL (max 5 hops, 50 results) + batch hydration |
| **Natural-Language AI Search** | `aiSearch` *(M3)* | `< 1,500 ms` | `< 5,000 ms` | `< 15 ms` | `AgentService` LLM + multi-hop retrieval (separate SLO from deterministic search) |

#### Image Upload Strategy (Verified for OpenCLIP ViT-L-14)

- **Client-Side Optimization (Frontend):** Resize image preserving aspect ratio so the longest edge is **`<= 512–1024 px`** and compress to **WebP (`75–80%` quality) or JPEG (`80–85%` quality)** before upload (shrinks 5–10 MiB screenshots to `~100–250 KiB`). Avoid `< 70%` quality (blocking artifacts distort CLIP embeddings) and avoid rigid square cropping on the client (let OpenCLIP's processor run its canonical `224×224` transform).
- **Transport:** **`multipart/form-data`** binary upload (never Base64 inside JSON, which adds ~33% bloat and doubles RAM via simultaneous string + decoded buffer). Exact route shape (companion HTTP route vs. GraphQL multipart upload) settled in Phase 3.
- **Backend Safety Enforcement (`crates/backend`):** Enforce **`5 MiB`** server-side byte cap (never trust the client), check **magic bytes** (JPEG/PNG/WebP only), read header dimensions (`<= 4096×4096` pixels) to stop **decompression bombs** without decoding huge bitmaps, and forward raw bytes to `VectorService` (no redundant re-encoding in BFF). `VectorService` converts RGBA/CMYK → RGB and runs OpenCLIP.

#### GraphQL & Payload Safety Caps (OWASP Recommended vs. Echora Baselines)

| Guard | OWASP / Industry Range | Echora Baseline (`async-graphql` Built-In) | Rationale |
|---|---|---|---|
| **GraphQL JSON HTTP body cap** | `100 KiB – 1 MiB` | **`128 KiB`** (`DefaultBodyLimit::max(128 * 1024)`) | Blocks giant AST/variable bombs before parsing (images travel via multipart, never JSON) |
| **Max query depth** | `7 – 10` | **`8`** (`limit_depth(8)`) | Covers deepest legitimate UI query (~6–7 levels) while blocking cyclic `anime → relations → anime` DoS |
| **Max recursive depth** | `< 10` | **`8`** (`limit_recursive_depth(8)`) | Tightened from `async-graphql`'s default `32` to block cyclical fragment stack exhaustion |
| **Max query complexity (`R-15`)** | `100 – 500` | **`500`** (`limit_complexity(500)`) with **remote-call / list-level weights** (never naive scalar multiplication that rejects a 20-card browse page) + **CI validation of every document in `persisted-documents.json`** | Acts as a CI guardrail & defense-in-depth behind production Trusted Documents allowlisting (`R-11`) |
| **Max directives per node** | `<= 5 – 10` | **`5`** (`limit_directives(5)`) | Blocks Directive Overload parser/validator DoS |
| **GraphQL query batching** | Disabled or capped | **Disabled** (1 operation per HTTP request) | Prevents batch brute-force/rate-limit bypass; UI fetches multiple dashboard sections via fields in one complexity-budgeted query |
| **Cursor pagination & batch caps** | `<= 50 – 100` | **`first <= 50`** (Relay cursor pagination `first`/`after`), `connections limit <= 50`, `connectionPath maxPaths <= 10`, `compareAnime` `2` works, `bulkUpsertWatchlistEntries <= 100` | Bounds `DataLoader` batch sizes, memory per request, and response size, matching `Database Schema.md` hard caps |
| **Catalogue Freshness & Stale-on-Error TTL (`Q-07`, `R-07`)** | Bounded TTL + stale-on-error | **`<= 60 s` end-to-end fresh TTL** for detail pages, cards, and `airingSchedule` (Cloudflare zone set to *"Respect Existing Headers"*; `30 s` BFF + `s-maxage=30` + `max-age=0` if edge caching is enabled, or `60 s` BFF if edge caching is off); `1 h` hard stale-on-error ceiling only when `PostgresService` fails. *Author-confirmed exceptions:* `animeFilterFacets` (`15 min`), `Company.animeCount` (`5 min`), permanent merge redirects (`24 h`). **Zero NATS consumer in `crates/backend` for Milestone 1** | Removes an entire consumer/reconnect subsystem from M1 while meeting `<= 60 s` public freshness; M5 user data stays uncached & RYOW |

### 2.2 Availability & Graceful Degradation Matrix

**Platform Availability Target:** **`99.5%` monthly at Launch** (`~3.6 h/month` error budget; solo-maintainer operational model per §12.3), graduating to **`99.9%` monthly** (`43.2 min/month`) only when the explicit §12.3 triggers and HA prerequisites are met. *(Note: `docs/observability.md` §3 still lists `99.9%` and is tracked for follow-up sync.)*

| Downstream Dependency | When Degraded / Unavailable | Required `crates/backend` Behavior | User-Visible Impact |
|---|---|---|---|
| **Redis (Cache & Dedupe Locks)** | Timeout / connection error | **Fail-open:** bypass cache directly to `PostgresService` (with circuit breaker / single-flight so DB isn't hammered); skip refresh-on-open dedupe (fall back to local in-memory per-replica dedupe + stricter local cap) | Slightly higher latency; **zero** page failures |
| **NATS JetStream (`ANIME_EVENTS`)** | Disconnected / lag | Not a `crates/backend` dependency in Milestone 1 (only `PostgresService` → `VectorService` sync uses NATS) | Zero impact on `crates/backend` reads |
| **Temporal (`:7233`)** | Timeout / unavailable | **Fail-open:** log structured event + increment `backend_refresh_trigger_errors_total`; **never** delay or fail the read response | Stored entity renders normally; on-demand refresh resumes once Temporal recovers |
| **`VectorService` (`:8001`)** | Timeout / `UNAVAILABLE` | **Partial degradation:** `/anime` Browse, Detail pages, Schedule, Autocomplete, and Graph Explorer keep working 100%; nullable `similarAnime` / dashboard similarity widgets return `null` + GraphQL error entry; `/search` returns typed `SERVICE_UNAVAILABLE` (with retry hint) | Catalogue & detail pages stay up; only vector search/similarity sections degrade |
| **`AgentService` (`:8005`, Milestone 3)** | Timeout / `UNAVAILABLE` | **Partial degradation:** `aiSearch` returns typed `SERVICE_UNAVAILABLE`; UI can offer 1-click fallback to Traditional `search` | Deterministic search and catalogue remain 100% unaffected |
| **`UsersService` (Milestone 5)** | Timeout / `UNAVAILABLE` | **Partial degradation:** public catalogue/search/detail pages keep rendering (nullable `userEntry` degrades cleanly); user watchlist mutations & `/library` return typed `SERVICE_UNAVAILABLE` | Site stays browsable anonymously; personal library actions temporarily unavailable |
| **`PostgresService` (`:8004`)** | Timeout / `UNAVAILABLE` | **Bounded Stale-on-Error (`Decision 2.4` Option A):** public read-only catalogue entries in `moka` (`fresh_until <= 60 s`, hard `1 h` expiry) always attempt `PostgresService` first past `fresh_until` (guarded by a per-key single-flight refresh lock) and serve the stale copy **only** if `PostgresService` returns `UNAVAILABLE`, times out, or has an open breaker; uncached reads & M5 writes/auth fail closed with `SERVICE_UNAVAILABLE` | Hot catalogue pages stay readable during brief DB outages; uncached reads & writes degrade cleanly |

### 2.3 Security Boundaries (OWASP GraphQL + IETF OAuth 2.0 BFF Pattern)

- **Milestones 1–4 (Public Anonymous Discovery):**
  - **No public mutations** and **zero admin/operator endpoints** (all operator tooling stays in `apps/review_page` + Temporal CLI).
  - **GraphQL hardening:** `limit_depth`, `limit_complexity`, `disable_introspection()` in `production` (enabled in `development` for local DX/tooling), batch requests disabled, strict input bounds.
  - **CORS:** Explicit origin allowlist via `tower-http::cors::CorsLayer` (never wildcard `*` with credentials).
  - **Upload & SSRF defense:** Image search validates magic bytes, file size, and decoded dimensions; `crates/backend` **never** fetches user-supplied URLs (zero SSRF surface).
  - **Internal service security:** Unauthenticated in local dev; before any shared deployment, **mTLS** to all gRPC services with `PostgresService`'s per-method caller ACL restricting `crates/backend` to **read-only RPCs**, plus a subscribe-only NATS account.
- **Milestone 5 Readiness (Authenticated Responsive Web App — Framework-Agnostic for SSR or SPA):**
  - **BFF Token Isolation (IETF OAuth 2.0 for Browser-Based Applications):** Browser JavaScript **never** sees OAuth access/refresh tokens (no `localStorage` tokens, protecting against XSS). `UsersService` owns MAL/AniList OAuth tokens; `crates/backend` sets an **`HttpOnly`, `Secure`, `SameSite=Lax`** session cookie (works for both SPA fetch and SSR initial page loads!).
  - **CSRF Defense-in-Depth (for GraphQL Mutations & Refresh Hint):** Require `Content-Type: application/json` + strict `Origin`/`Referer` verification (`https://echora.app` allowlist in `CorsLayer`) + custom non-simple request header **`X-Echora-Client`** (forces CORS preflight and cannot be forged by plain HTML forms; `X-Requested-With` removed).
  - **Per-Resolver Authorization:** Never rely solely on root-level auth; every user-scoped field/mutation enforces verified `UserContext` ownership to prevent IDOR.
  - **Cache-Isolation Invariant:** Any GraphQL response touching authenticated user fields (`viewer`, `userEntry`) **must** set `Cache-Control: private, no-store` and `Vary: Cookie`, and **never** enter shared Redis catalogue cache keys.

### 2.4 Observability Requirements (Aligned with `docs/observability.md`)

- **Telemetry Bootstrap:** Reuse `common::init_telemetry("echora-backend", &settings)` (`tracing` JSON logs with `trace_id`/`span_id` + OTLP gRPC `:4317`).
- **Workspace Gap Identified (`GAP-10`):** `crates/common/src/telemetry.rs` must register `global::set_text_map_propagator(TraceContextPropagator::new())` during `init_telemetry` so W3C `traceparent`/`tracestate` works across all Rust services.
- **End-to-End Trace Propagation:**
  1. Incoming HTTP (`axum` middleware): extract `traceparent` via `opentelemetry-http::HeaderExtractor` and attach to root HTTP span.
  2. GraphQL execution: attach `async-graphql`'s **`tracing` extension** (bridges into workspace `tracing-opentelemetry = 0.33` without `opentelemetry` crate version skew; scalar field tracing disabled to prevent span explosion).
  3. Outgoing gRPC (`tonic` client interceptor): inject current span context into `tonic::metadata::MetadataMap` so `PostgresService`, `VectorService`, and `AgentService` nest cleanly under the BFF span.
  4. Outgoing Temporal refresh start: propagate trace context header (per `docs/observability.md` Phase D).
- **Metrics (extending `docs/observability.md` registry):**
  - `echora_backend_http_requests_total` / `echora_backend_http_duration_seconds` (with `TraceBasedExemplarFilter`)
  - `echora_backend_graphql_operations_total` & `echora_backend_graphql_errors_total` (labeled by `operation_name`, `error_code` — critical because GraphQL errors return HTTP `200`!)
  - `echora_backend_inflight_requests` (UpDownCounter)
  - `echora_backend_cache_lookups_total` (by `cache_tier`, `key_kind`, `outcome`: `hit`/`miss`/`error`)
  - `echora_backend_refresh_triggers_total` (by `entity_type`, `outcome`: `started`/`skipped_bot`/`skipped_fresh`/`skipped_dedupe`/`skipped_rate_cap`/`failed`)
  - `echora_backend_downstream_rpc_duration_seconds` & `echora_backend_downstream_rpc_errors_total` (by `service`, `method`, `grpc_code`)
- **PII Hygiene:** Mirror `OTEL_RECORD_QUERY_TEXT=false` in production (never record raw user search text, cookies, `Authorization` headers, or raw client IPs in traces/logs; log hashed/anonymized rate-limit buckets only if needed).

### 2.5 Phase 2 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 2.1` — Latency SLOs, Payload Caps & GraphQL Safety Budgets — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 2.1 latency baselines (all entities: anime, characters, episodes, companies; to be benchmarked/tuned with k6 once live), client-side image downscale (`<= 512–1024 px`, WebP `75–80%` / JPEG `80–85%`) + `multipart/form-data` + backend `5 MiB` / magic-byte / `4096×4096` safety enforcement, OWASP-aligned `async-graphql` caps (`128 KiB` JSON body, `limit_depth(8)`, `limit_recursive_depth(8)`, `limit_complexity(500)` charged per remote call/list + CI check over every Trusted Document, `limit_directives(5)`, batching disabled, Relay `first <= 50` paired with optional `after`), and `<= 60 s` end-to-end public freshness (`Q-07`, `R-07`, zero NATS consumer in M1 BFF).

*Verified against:* OWASP GraphQL Cheat Sheet, `async-graphql` v7 `SchemaBuilder` guards (`limit_depth`, `limit_recursive_depth`, `limit_complexity`, `limit_directives`), and OpenCLIP ViT-L-14 visual search upload/preprocessing best practices.

#### `Decision 2.2` — Rate Limiting & Bot Protection Layering — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A (Tiered Hybrid — No Redis in `crates/backend` for Milestone 1)** — Infra Edge (coarse IP/WAF) + `tower_governor` in-memory GCRA inside `crates/backend` for reads, GraphQL, and launch visual-search per-IP caps (explicitly divided by replica count at Launch, acceptable at 2 replicas; refresh-on-open cap ownership settled in Refresh/Temporal policy). Distributed Valkey quotas are added only when Milestone 5 `auth_valkey` or `> 4` replicas warrant them. Rejected Option C (edge-only).

*Verified against:* `tower_governor` / `governor` (in-memory atomic GCRA, nanosecond latency, per-replica approximate limits) vs. distributed Redis rate limiting (1–3 ms TCP hop per request, globally exact across replicas, Redis failure-mode coupling).

**Trusted-Proxy & Bot-Signal Rule:** Because `crates/backend` sits behind an Infra Edge reverse proxy/CDN, client IPs and bot-classification flags are read **only** from trusted proxy headers (stripped/overwritten at the edge so clients cannot spoof them), falling back in local dev to peer socket IP + known-crawler User-Agent filtering (`Googlebot`, `Bingbot`, `GPTBot`, CLI clients) for refresh-on-open gating.

| Option | Latency & Complexity | System-Wide Trade-Offs |
|---|---|---|
| **Option A *(Selected)*: 3-Tier Hybrid — (1) Infra Edge (coarse IP/WAF + bot score), (2) `tower_governor` in-memory GCRA in `crates/backend` for cheap reads/GraphQL routes, (3) Distributed Redis quotas ONLY for expensive/global budgets (refresh-on-open global cap + dedupe lock, visual image search, Milestone 3 `aiSearch`, Milestone 5 auth mutations)** | **~0 ms** overhead on normal reads (lock-free atomic GCRA); Redis only hit on expensive GPU/Temporal/auth paths where ~1 ms is negligible. | **Best balance of speed, resilience, and exactness.** Cheap catalogue reads stay blazing fast and survive a Redis outage; expensive GPU/Temporal/auth paths enforce strict global limits across all BFF replicas. If Redis briefly blips, Tier 3 falls back safely (stricter local `governor` cap for GPU routes; pause/tight local cap for background refresh-on-open while reads keep succeeding). Memory-bounded GCRA map prevents random-IP heap bloat. |
| **Option B *(Benchmark Option)*: Distributed Redis rate limiting on every incoming HTTP/GraphQL request** | Adds **1–3 ms** Redis round-trip + Lua script execution to *every* request. | Globally exact even for cheap reads across autoscaled pods, but turns Redis into a hot-path dependency on every request and adds unnecessary latency when Infra Edge already handles coarse IP throttling. Can be benchmarked in k6 via clean rate-limiter middleware seam if ever needed. |
| **Option C *(Rejected)*: Infra Edge rate limiting only (zero rate limiting in `crates/backend`)** | Zero code in `crates/backend`. | Infra Edge only sees `POST /graphql`—cannot enforce operation-specific budgets (`aiSearch` vs. `browseAnime` vs. refresh-on-open) and leaves local/internal environments unprotected. |

#### `Decision 2.3` — Security Posture & Milestone 5 Auth/CSRF Readiness — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 2.3 security posture — disable GraphQL introspection in `production` (enabled in `development`; frontend codegen uses exported `.graphql` SDL), disable GraphQL query batching, enforce explicit CORS allowlist + internal mTLS & read-only `PostgresService` ACL, and standardize Milestone 5 authentication on the IETF BFF-for-Web pattern (`HttpOnly`, `Secure`, `SameSite=Lax` session cookie; MAL/AniList OAuth tokens isolated in `UsersService`; stateless CSRF defense via `application/json` + `Origin` + custom client header; per-resolver authorization; strict public/private cache isolation with `Cache-Control: private, no-store` and `Vary: Cookie` on user-scoped responses).

*Verified against:* OWASP GraphQL Security Cheat Sheet + IETF OAuth 2.0 for Browser-Based Applications (BFF pattern).

| Topic | Proposed Policy | Trade-Off |
|---|---|---|
| **Production Introspection** | Disabled in `production` (`disable_introspection()`), enabled in `development`. Frontend codegen reads the exported `.graphql` SDL artifact in CI/repo. | Harder for casual attackers to enumerate schema; zero impact on DX because frontend uses checked-in/released SDL. |
| **GraphQL Query Batching** | **Disabled** (single operation per HTTP request). | Prevents OWASP batch brute-force/amplification; frontend still fetches multiple widgets in 1 round-trip using standard GraphQL field aliases inside one complexity-capped query. |
| **Milestone 5 Cookie `SameSite` Policy** | `HttpOnly`, `Secure`, **`SameSite=Lax`** (not `Strict`) + CSRF defense-in-depth (`Content-Type: application/json` + `Origin` check + custom header on mutations). | **`SameSite=Lax` vs. `Strict` trade-off:** `Strict` drops the session cookie on top-level cross-site links (e.g., clicking an Echora anime link from Reddit/Discord makes the user appear logged out on first load!), whereas `Lax` preserves login on top-level GET navigations while still blocking cross-site POSTs, paired with explicit CSRF header/Origin checks on mutations. |

#### `Decision 2.4` — Graceful Degradation Matrix & Observability Contract — `[Decided]` → Option A

> **Decision (`[Decided]`):** Approved Section 2.2 Graceful Degradation Matrix with **Option A (Bounded Stale-on-Error for public read-only catalogue data: `fresh_until <= 60 s` end-to-end, hard `moka` TTL `= 1 h`, always trying `PostgresService` first past `fresh_until` behind a per-key single-flight refresh guard and serving stale only on `UNAVAILABLE`/timeout/open breaker; Milestone 5 user auth/mutations stay strictly uncached and fail-closed)**, and approved Section 2.4 Observability Contract including `GAP-10` (registering `TraceContextPropagator` globally in `crates/common/src/telemetry.rs`), `async-graphql` `tracing` feature (avoiding OTel crate version skew), GraphQL operation outcome & error metrics (`R-09`), and PII redaction. Phase 2 is complete.

---

## Phase 3 — High-Level Architecture & Communication Patterns

**Status:** `[Decided]`

*Verification notes (Phase 3 research):*
- Verified GraphQL.org & Apollo guidance on **GraphQL Multipart Request Spec** (`multipart/form-data` is a CORS "simple request" bypassing preflight and widening `/graphql`'s body cap & CSRF surface) vs. a **dedicated companion Axum multipart endpoint**.
- Verified `async-graphql` v7 built-in **`ApolloPersistedQueries`** (`apollo_persisted_queries` feature) enabling **`GET /graphql`** + CDN caching for public anonymous reads, plus `@defer` / SSE streaming support if Milestone 3 `aiSearch` ever requires incremental delivery.
- Verified **NATS JetStream Ephemeral Consumers** (`DeliverPolicy::New`, `InactiveThreshold = 60s`) vs. Core NATS pub/sub vs. shared durable pull consumers for multi-replica **L1 (`moka`) + L2 (Redis)** cache invalidation (including L1 full-flush safety on long reconnects and version guards).
- Verified **Axum / `tower::ServiceBuilder`** onion layer execution order (`TraceLayer` → `CorsLayer` → Rate Limit → `TimeoutLayer` → route `DefaultBodyLimit` → `CompressionLayer` → Handler).

### 3.1 Frontend-Facing Protocol & Companion HTTP Routes

- **Primary API:** **GraphQL over HTTP** on `crates/backend`:
  - `POST /graphql` (`Content-Type: application/json`, `128 KiB` body cap) — all queries (strictly **Trusted Documents** allowlist in production; raw queries allowed in `development`) and Milestone 5 mutations. **No `GET /graphql` or GraphQL CDN caching at Launch (`R-11`).**
- **Minimal Companion HTTP Routes (kept strictly focused):**
  - `GET /health/live` — liveness probe (local process up, zero downstream checks).
  - `GET /health/ready` — **local-only readiness probe (`R-01`)** (returns `200 OK` when started, config valid, and not draining; flips to `503` immediately on `SIGTERM`/`SIGINT` drain; **never** probes `PostgresService`, `VectorService`, or any remote dependency so stale-on-error stays live during DB outages; `startupProbe` is local-only too).
  - `POST /api/v1/refresh-hint` *(`R-22`, Topic 5–6)* — fire-and-forget post-load browser beacon (`{ "entityType": "ANIME", "id": "<uuid>" }` → `204 No Content`, `Cache-Control: no-store`, `Content-Type: application/json` + `X-Echora-Client` forcing CORS preflight allow-listed strictly to `https://echora.app`, `1 / 5 min` per visitor IP on `CF-Connecting-IP`). Keeps Milestone 1 GraphQL strictly read-only.
  - `POST /api/v1/search/visual` *(`Decision 3.1A`, `[Decided]`)* — dedicated `multipart/form-data` endpoint for image-only and multimodal (text + image) search (`5 MiB` body cap, magic-byte + `4096×4096` header check, GPU quota) returning hydrated `AnimeCardConnection` JSON.
  - `POST /api/v1/library/import` & `/api/v1/auth/oauth/*` *(Milestone 5)* — unlinked MAL XML/JSON list import upload and external OAuth linking callbacks delegated to `UsersService`.

### 3.2 Request Lifecycle & Tower Middleware Onion

Layers in `tower::ServiceBuilder` execute **top → bottom** on incoming requests and **bottom → top** on outgoing responses:

```mermaid
flowchart TD
    Req["Incoming HTTP Request (from Infra Edge)"]
    L1["1. TraceLayer + W3C traceparent extractor<br/>(outermost: captures total latency & final HTTP status)"]
    L2["2. CorsLayer (explicit origin allowlist)<br/>(short-circuits OPTIONS preflights immediately)"]
    L3["3. Trusted-Proxy IP / Bot-Flag Extractor +<br/>Tier 2 tower_governor In-Memory GCRA"]
    L4["4. Global TimeoutLayer (safety ceiling, e.g. 15s)"]
    L5["5. Route DefaultBodyLimit<br/>(/graphql: 128 KiB | /api/v1/search/visual: 5 MiB)"]
    L6["6. CompressionLayer (gzip / brotli responses)"]
    H["7. Axum Handler<br/>Builds request-scoped GraphQLContext<br/>(UserContext, BotFlag, fresh DataLoaders)"]
    GQL["8. async-graphql Execution<br/>(depth/complexity/directive checks → Resolvers → DataLoaders)"]
    Res["Outgoing HTTP Response + Cache-Control / Vary"]

    Req --> L1 --> L2 --> L3 --> L4 --> L5 --> L6 --> H --> GQL --> Res
```

**Critical State Invariant:** Global Axum `State` (`Arc<AppState>`) holds **only** thread-safe shared handles (compiled `Schema`, Tonic `Channel`s, `Temporal` client, Redis client, L1 `moka` cache, rate limiters, config). **Request-scoped `DataLoader`s and `UserContext` are created fresh per HTTP request** and injected into `async_graphql::Request::data(...)` so one user's batch cache or identity can never leak into another request.

### 3.3 Cross-Service Fan-Out, `DataLoader` Hydration & Downstream Transports

```mermaid
sequenceDiagram
    participant Web as Web App
    participant BFF as crates/backend (GraphQL + DataLoader)
    participant VS as VectorService (gRPC :8001)
    participant PG as PostgresService (gRPC :8004)
    participant Cache as L1 Moka / L2 Redis
    participant TP as Temporal (:7233)

    Note over Web,PG: Flow A — Traditional Hybrid Search (Fan-Out & Batch Hydration)
    Web->>BFF: POST /graphql { search(text, filters, first: 20) }
    BFF->>VS: Search(query_text, filters, with_payload=false, limit=25)
    VS-->>BFF: [(id_1, 0.92), (id_2, 0.89), ... (id_25, 0.71)]
    BFF->>PG: ListAnimeByIds([id_1..id_25]) via AnimeCardLoader
    PG-->>BFF: Visible AnimeCards (omits any tombstoned/deleted IDs)
    BFF-->>Web: Ordered AnimeCardConnection (top 20 visible hits)

    Note over Web,TP: Flow B — Detail Page Read + Async Refresh-on-Open
    Web->>BFF: POST /graphql { anime(id) { ... } }
    BFF->>Cache: GET anime:<id>
    alt Cache Miss
        BFF->>PG: GetAnime(id)
        PG-->>BFF: VisibleAnime (version, next_refresh_at)
        BFF->>Cache: SET anime:<id> (fresh_until=10m, TTL=1h)
    end
    BFF-->>Web: AnimeLookupResult::Anime (returned immediately)
    opt Not Bot AND next_refresh_at due AND Redis dedupe lock AND under cap
        BFF--)TP: Async StartWorkflow(RefreshAnimeWorkflow, RefreshTrigger::User, Priority 1, USE_EXISTING)
    end
```

#### Downstream Transport Configuration Summary

| Downstream | Protocol & Crate | Connection & Execution Pattern |
|---|---|---|
| **`PostgresService`**, **`VectorService`**, **`AgentService`**, **`UsersService`** | **Tonic gRPC (`tonic 0.14`)** via `crates/echora_protos` | Persistent HTTP/2 multiplexed `Channel`s (`http2_keep_alive_interval`, `tcp_nodelay`, `CompressionEncoding::Gzip`, mTLS `ClientTlsConfig` in shared envs, W3C `traceparent` client interceptor, per-RPC timeouts). Cheap `.clone()` per call. |
| **`UpdateService.RequestRefresh` (`:8006`)** | **Tonic gRPC (`tonic 0.14`)** via `crates/echora_protos` | Internal fire-and-forget gRPC client behind bounded `Semaphore(32)` + `500 ms` timeout (`R-16`). `crates/backend` holds **zero** Temporal SDK/address; `UpdateService` owns the global `3/min` cap, `15 min` dedupe, and Temporal dispatch. |
| **Redis (DB 3)** | Multiplexed async client (`redis::aio::ConnectionManager` or `fred`, chosen in Phase 6) | Non-blocking L2 entity/facet/redirect cache + Tier 3 global quotas + 60s refresh dedupe locks (`SET NX EX`). |
| **NATS JetStream (`ANIME_EVENTS`)** | **`async-nats 0.53`** via `crates/event_bus` | Background task consuming `anime.*`, `episode.*`, `character.*` thin notices to evict stale cache keys in `< 1 s` (updates `backend_nats_connected` health metric). |

### 3.4 Phase 3 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 3.1` — Companion Image Upload Route, Trusted Documents (`R-11`) & `aiSearch` Delivery — `[Decided]`

##### Sub-Decision 3.1A — Visual & Multimodal Search Upload Wire Shape (`Text-Only`, `Image-Only`, `Text + Image`) — `[Decided]` → Option 1

> **Decision (`[Decided]`):** Adopt **Option 1** — keep `/graphql` strictly `application/json` (`128 KiB` cap) for text-only search (`search`), and route image-only and text+image (multimodal) searches to a dedicated companion Axum route `POST /api/v1/search/visual` (`multipart/form-data`: `image` binary + JSON `payload`, `5 MiB` cap, magic-byte/`4096×4096` check, Tier 3 GPU quota) calling the exact same internal `backend_core` search + `ListAnimeByIds` hydration service. Rejected Option 2 (GraphQL Multipart Request Spec widens `/graphql` body limit & CSRF surface) and Option 3 (two-step upload adds extra round-trip & temporary storage for throwaway search images).

`VectorSearchService.Search` (`protos/vector_service/v1/vector_search.proto`) supports all three modalities: **text-only** (`query_text`), **image-only** (`image`), and **multimodal text + image** (`query_text` + `image`).

| Option | Security & Memory Profile | Developer Experience & Round-Trips |
|---|---|---|
| **Option 1 *(Selected)*: Text-only on `POST /graphql`; Image-only & Text+Image on dedicated companion route `POST /api/v1/search/visual` (`multipart/form-data`: `image` binary + `payload` JSON `{ queryText?, filters?, limit? }`) sharing one internal Rust `execute_anime_search(...)` service** | **Strongest isolation:** `/graphql` stays strictly `application/json` with a tight `128 KiB` cap (zero CORS simple-request multipart CSRF exposure or 5 MiB JSON AST bombs on `/graphql`); `/api/v1/search/visual` gets its own `5 MiB` streaming `axum::extract::Multipart` cap, magic-byte/dimension guard, custom header `X-Echora-Client` check, and Tier 3 GPU quota. | **1 HTTP round-trip**, zero temp storage/S3 cleanup, zero duplicated search/hydration logic (both routes call the same `backend_core` use case and return the same `SearchResultConnection` card shape). Minor trade-off: frontend calls one companion route when an image is attached (typed via exported schema) with a fixed card projection rather than arbitrary GraphQL field selection. |
| **Option 2 *(Rejected)*: GraphQL Multipart Request Spec (`async-graphql::Upload` on `/graphql`) for all 3 modalities** | **Weaker isolation / more custom guards:** Forces `/graphql` to accept `multipart/form-data` (a CORS "simple request" skipping preflight, requiring custom anti-CSRF header enforcement on `/graphql`) and requires content-type-aware body limiting so `5 MiB` multipart uploads don't accidentally allow `5 MiB` JSON AST bombs. | Unified single `/graphql` URL (`search(text, image, filters, limit)`) and full GraphQL field selection even when an image is attached. Requires GraphQL multipart client wiring (`operations` + `map`). |
| **Option 3 *(Rejected)*: Two-step upload (`POST /api/v1/uploads` → `uploadId` → GraphQL `search(text, imageUploadId)`)** | Good isolation on `/graphql`, but requires temporary server/Redis/S3 storage and TTL cleanup for ephemeral search screenshots we never persist. | **2 HTTP round-trips** (extra latency & infra state for throwaway query images). *(Better reserved for persistent user avatars in Milestone 5 if needed.)* |

##### Sub-Decision 3.1B — First-Party Trusted Documents Allowlist (`R-11`) & Milestone 3 `aiSearch` Delivery — `[Decided]` → Option A *(Streaming `[Deferred]` for Milestone 3 Benchmark)*

> **Decision (`[Decided]`):** Because `/graphql` serves **only Echora's first-party frontend (`Q-10`)**, replace open APQ and `GET /graphql` CDN caching with a **build-time Trusted Documents allowlist (`R-11` Option A)**: `@graphql-codegen/cli` (`client-preset`, `persistedDocuments: true`) emits `persisted-documents.json` (SHA-256 hash → query), loaded into a read-only `CacheStorage` (`set` is a no-op) behind `async-graphql`'s `ApolloPersistedQueries` extension. **Closing the `async-graphql` bypass:** in `production`, the HTTP handler rejects any request containing a non-empty `query` string with `BAD_USER_INPUT` *before* it reaches the schema (only hash-only requests execute; raw queries stay allowed in `development`; covered by a mandatory unit test sending an unlisted query with its valid SHA-256 hash). Bake the merged manifest (current documents + all hashes first seen in the last 14 days; `linguist-generated=true` if committed) directly into the `crates/backend` image and roll out `crates/backend` before `web`. Leave **both** `/graphql` (`POST` only) and SSR HTML uncached at Cloudflare at Launch (giving BFF `moka` the full `60 s` end-to-end fresh TTL). Start Milestone 3 `aiSearch` with **Option A (standard Request/Response)** while keeping `AiDiscoveryResponse` `@defer`-ready (`[Deferred]` for Milestone 3 benchmark).

| Topic | Proposed Approach | Trade-Off |
|---|---|---|
| **APQ + `GET /graphql` for Public Reads** | **Option A *(Selected)*:** Enable `async-graphql`'s built-in **`ApolloPersistedQueries` + `GET /graphql`** (read-only queries only; mutations strictly `POST`). Public anonymous queries (`animeFilterFacets`, `airingSchedule`, `browseAnime`, `anime(id)`) can emit `Cache-Control: public, max-age=..., s-maxage=...` for CDN edge caching; any personalized Milestone 5 query forces `Cache-Control: private, no-store` + `Vary: Cookie`.<br/>**Option B *(Rejected)*:** `POST /graphql` only (no CDN edge caching for GraphQL; rely purely on BFF Redis/L1 cache). | Option A gives free CDN offloading and smaller request URLs with built-in `async-graphql` support (only requires frontend GraphQL client to enable APQ link); Option B is slightly simpler initially but sacrifices CDN edge caching for public catalogue pages. |
| **Milestone 3 `aiSearch` Delivery** | **Option A *(Selected for initial Milestone 3)*:** Start with standard **synchronous GraphQL request/response** (`< 5 s` P99 with skeleton loading UI) and `@defer`-ready field separation (`interpretedQuery`, `hits`, `explanation`).<br/>**Option B *(`[Deferred]` — planned upgrade & benchmark in Milestone 3)*:** Progressive streaming (`@defer` / SSE + server-streaming `AgentService.Discover`) once vLLM explanations are live and measured. | Avoids premature SSE/proxy-buffering complexity during Milestone 1 while keeping a clean ~1–2 day non-breaking upgrade path to streaming in Milestone 3. |

#### `Decision 3.2` — Launch Caching Topology (In-Process `moka` Only, Time-Based `<= 60 s` Expiry, Zero Redis & Zero NATS in M1) — `[Decided]`

> **Decision (`[Decided]`):** Launch `crates/backend` with **in-process `moka::future::Cache` ONLY** — **zero Redis/Valkey AND zero NATS consumer** in `crates/backend` during Milestone 1 (per Echora's Zero Legacy rule; keep only the `CacheStore` trait in `crates/backend_core` so shared L2 Valkey can plug in at `> 4` replicas or §13.3 PG CPU trigger). Size `moka` by a **byte budget (`~512 MiB` default via `weigher`, pod memory limit `~768 MiB`)**. Because public catalogue pages allow **`<= 60 s` end-to-end staleness (`Q-07`)**, expiry is purely time-based (`fresh_until` `<= 60 s` — `30 s` BFF + `s-maxage=30` + `max-age=0` when edge caching is on, or `60 s` BFF when edge caching is off; Cloudflare zone set to **"Respect Existing Headers"**; `1 h` hard TTL for Bounded Stale-on-Error only when `PostgresService` fails). Because `moka::try_get_with` only coalesces missing keys (not present entries past `fresh_until`), wrap the stale refresh path in an explicit **per-key single-flight in-flight guard** (verified by concurrency unit test). *Supersedes Topic 1's version-checked-fill requirement (version-checked atomic stores become required only if NATS event invalidation is ever re-enabled later); Topic 2's per-ID `AnimeCard` cache stands on reuse + bounded `<= 60 s` freshness; Milestone 5 user data is never cached and stays strictly RYOW.*

##### Cache Lookup Waterfall & Placement Matrix (Exact Routing Rule)

Every read checks layers strictly **fastest-first** and stops on the first valid hit:
`1. Browser Cache (max-age=0 on dynamic pages; Cloudflare "Respect Existing Headers") → 2. Edge/CDN (if enabled in Topic 6) → 3. L1 moka (RAM, fresh_until <= 30–60 s) → 4. Downstream gRPC behind per-key single-flight refresh guard (serves moka stale-on-error up to 1 h ONLY if PostgresService fails)`. Every lookup records `cache.tier` (`l1` / `origin` / `stale_on_error`) in OTel traces and `echora_backend_cache_lookups_total`.

| Data Class | End-to-End Freshness / Headers | L1 `moka` (RAM, per replica) | Notes |
|---|---|---|---|
| **Detail Entities (`GetAnimeDetail`), `AnimeCard`s & `airingSchedule`** | **`<= 60 s` end-to-end** (`60 s` BFF `moka` fresh TTL; Cloudflare uncached at Launch, zone on *"Respect Existing Headers"*; if edge caching turns on later: `30 s` BFF + `s-maxage=30` + `max-age=0`) | **Yes** (`fresh_until = 60 s`, hard `1 h` stale-on-error) | Time-based expiry; single-flight guard coalesces concurrent refreshes past `fresh_until` |
| **Autocomplete Hot Prefixes (`suggest*`, `searchCompanies`)** | `<= 60 s` end-to-end | **Yes** (`60 s`, hard `1 h` stale-on-error) | Time-based expiry |
| **Filter Facets (`animeFilterFacets`) & `Company.animeCount`** | *Author-confirmed exceptions:* `15 min` facets / `5 min` `animeCount` | **Yes** (`15 min` / `5 min`, hard `1 h` stale-on-error) | Time-based expiry |
| **Merged Redirects (`redirect:<old_id>`)** | *Author-confirmed exception:* `24 h` (`s-maxage=86400` / SSR `301`/`308`) | **Yes** (`24 h`) | Safe because merges are permanent |
| **Browse / Hybrid Search / Visual Search / Graph / AI Search** | `no-store` (Visual & AI) / short or off (Topic 6) | **No** *(combinatorial keys waste RAM)* | Hydrates cards via per-ID `AnimeCard` cache |
| **Milestone 5 User Data (`viewer`, `viewerEntry`, mutations)** | **`private, no-store` + `Vary: Cookie`** | **No** | Never cached; strict RYOW against `UsersService` primary |

#### `Decision 3.3` — Request Lifecycle, Middleware Onion & `DataLoader` Hydration Sign-Off — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 3.2 Tower middleware ordering (`TraceLayer` → `CorsLayer` → Trusted-Proxy IP/Bot + Tier 2 `tower_governor` → Global `TimeoutLayer` → Route `DefaultBodyLimit` → `CompressionLayer` → Request-scoped `GraphQLContext` + `DataLoader`s), the fastest-first cache lookup waterfall & placement matrix, persistent HTTP/2 Tonic channels, and the vector-search over-fetch buffer (`min(limit + 5, 100)`) before `ListAnimeByIds` hydration. Phase 3 is complete.

---

## Phase 4 — Entity, Domain & Contract Models

**Status:** `[Decided]`

*Verification notes (Phase 4 research):*
- **Internal proto audit:** Verified every field in `protos/shared_proto/v1/anime.proto` (`Anime`, `Character`, `Episode`, enums, `map<string, T>` fields, AI-only fields `synopsis`/`plot`/`setting`/`spoilers`/`atmosphere`/`mood`, and `Character.spoiler_attributes`), plus `protos/shared_proto/v1/error.proto` (`ErrorDetails`) and `protos/postgres_service/v1/postgres_service.proto` (`VisibleAnime`, `VisibleEpisode`, `VisibleCharacter`).
- **External standards & Rust built-ins:** Verified GraphQL **Errors-as-Data (Union)** vs. **Top-Level `errors` + `extensions`** (`async-graphql::ErrorExtensions`), Relay Cursor Connection built-ins (`async-graphql::connection::{Connection, Edge, PageInfo}`) with opaque Base64URL keyset cursors and `limit + 1` `hasNextPage` calculation (avoiding `SELECT COUNT(*)`), and versionless GraphQL schema evolution (`@deprecated(reason: "...")`, additive changes, CI breaking-change checks).

### 4.1 Anti-Corruption Layer: Internal Protos vs. Public View Models

`crates/backend` **never** exposes raw `prost`/Tonic protobuf structs directly to GraphQL. Pure mapping functions translate downstream messages into tailored View Models (destructured exhaustively so proto additions fail at compile time, matching `echora_contracts.md`):

| Layer | Downstream Internal Model (`protos/`) | Public BFF View Model (GraphQL / JSON) | Anti-Corruption Rule |
|---|---|---|---|
| **Slim Card Projection** | New `PostgresService` `AnimeCard` / `CharacterCard` / `EpisodeCard` / `CompanySummary` / `SourceMaterialSummary` | `AnimeCard`, `CharacterCard`, `EpisodeCard` *(includes parent `animeId` & `animeTitle` so episode search hits render without N+1 lookups)*, `CompanySummary`, `SourceMaterialSummary` | Purpose-built slim projections returned directly by `BrowseAnime` & `List*ByIds` (never fetching full 15-table `VisibleAnime` just to render a browse/search card). |
| **Canonical Detail Models** | `VisibleAnime`, `VisibleEpisode`, `VisibleCharacter` | `Anime`, `Episode`, `Character`, `Company` | **Strips internal operational fields only:** `version`, `next_refresh_at`, and `entity_type` stay internal to `crates/backend` (for caching, refresh-on-open, and GraphQL `__typename`). **`partialSources` stays exposed** on full `Anime` detail as `PartialSource { provider, url, sharedWithAnime: [AnimeCard!]! }` (locked in `Decision 5.1`, enabling direct navigation to Echora's own sibling `/anime/:id` pages alongside external provider URLs). |
| **Proto `map<string, T>` Fields** | `Anime.titles`, `Anime.statistics`, `Character.attributes`, `Character.spoiler_attributes`, `Episode.streaming` | Typed GraphQL lists (`[LocalizedTitle!]!`, `[ProviderStatistics!]!`, `[CharacterAttribute!]!`, `[EpisodeStreamingLink!]!`) | GraphQL has no native `Map` type; explicit key/value objects stay strongly typed and deterministic (sorted by key). |
| **AI-Only & Spoiler Fields** | `Anime.synopsis`/`plot`/`setting`/`spoilers`/`atmosphere`/`mood`; `Episode.synopsis`/`spoilers`; `Character.description`/`spoilers`/`spoiler_attributes` | Nullable scalars (`String`) / empty lists (`[String!]!`), with **spoilers isolated in separate explicit fields** | Never falls back to provider synopses; frontend renders gracefully when null/empty and only fetches/reveals `spoilers` / `spoilerAttributes` behind an explicit user spoiler toggle. |
| **Retrieval & Search Wrappers** | `VectorService.SearchData` + hydrated `AnimeCard` / `CharacterCard` / `EpisodeCard`; `AgentService.Discover` (mixed entity hits) | Milestone 1 `search` → `AnimeCardConnection` directly (no synthetic signals); `searchCharacters` / `searchEpisodes` → `CharacterCardConnection` / `EpisodeCardConnection`; Milestone 2/4 `similarAnime` → `SimilarAnimeResult`; Milestone 3–4 unified `aiSearch` → `AiDiscoveryResponse` wrapping union `AiDiscoveryEntity` (`AnimeCard \| CharacterCard \| EpisodeCard`) + `signals`, `explanation`, and `relationshipEvidence` (reusing `GraphPath`) | Keeps canonical cards (`AnimeCard`, `CharacterCard`, `EpisodeCard`, etc.) pure and reusable everywhere; avoids fake Milestone 1 signals; lets `AgentService` return any single type or mixed combination in one ranked response; keeps `interpretedQuery`, `hits`, and `explanation` cleanly separated for Milestone 3 `@defer` streaming. |
| **Typeahead Suggestions** | `PostgresService.SuggestAnimeTitles` / `SearchCompanies` | `AnimeSuggestion { id, title, titleEnglish, type, year, coverUrl }`, `CompanySuggestion { id, name, animeCount }` | Ultra-slim (~150 bytes/item) for `< 20 ms` dropdown rendering. |
| **Knowledge Graph (Milestone 2)** | `PostgresService` `FindNeighbors`/`FindReachable`/`FindPath`/`CompareEntities` + `DataLoader` hydrators | `GraphNode` (`interface` or `union`: `AnimeCard | CharacterCard | CompanySummary | SourceMaterialSummary`), `GraphEdge { edgeType, direction, providerAgreementCount }`, `GraphPath`, `AnimeComparison` | Preserves edge type, direction, and provenance counts so a *Shared Studio* edge is never conflated with a *Sequel*. |

### 4.2 Canonical Error Model (Two-Tier GraphQL Standard + Transport Layer)

```mermaid
flowchart LR
    Req["Incoming Request"]
    Transport{"Rejected by Axum / Tower<br/>BEFORE GraphQL executes?<br/>(400/413/415/429/504)"}
    HttpErr["HTTP 4xx / 5xx<br/>(Transport / Abuse Protection)"]
    GqlExec["GraphQL Execution<br/>(Always HTTP 200 OK)"]
    Classify{"Expected Domain Outcome<br/>or BFF / Downstream Failure?"}
    Domain["Errors-as-Data (Typed Union)<br/>e.g. AnimeLookupResult =<br/>Anime | AnimeMoved | EntityNotFound"]
    System["Top-Level GraphQL errors[]<br/>extensions: { code, retryable, field?, requestId }<br/>(BFF pre-checks AND mapped downstream failures;<br/>supports partial data + sanitized messages)"]

    Req --> Transport
    Transport -->|"Yes"| HttpErr
    Transport -->|"No"| GqlExec
    GqlExec --> Classify
    Classify -->|"Expected lookup/redirect state"| Domain
    Classify -->|"BFF validation/auth/guard OR<br/>downstream gRPC/cache failure"| System
```

#### HTTP Transport vs. GraphQL Execution Error Boundary

| Layer | HTTP Status | Examples | Response Format |
|---|---|---|---|
| **1. Pre-GraphQL Axum / Tower Middleware** *(rejected before GraphQL parses/runs)* | **`400`**, **`413`**, **`415`**, **`429`** (+ `Retry-After`), **`504`** | Malformed JSON body (`400`), JSON `> 128 KiB` (`413`), wrong `Content-Type` on `/graphql` (`415`), Tier 2 `tower_governor` IP burst limit (`429`), global Tower request timeout (`504`) | Canonical JSON `{ "error": { "code", "message", "retryable", "requestId" } }` |
| **2. GraphQL Execution (`POST`/`GET /graphql`)** *(covers BOTH BFF pre-checks AND downstream gRPC failures)* | **Always HTTP `200 OK`** *(GraphQL convention; enables partial responses where unaffected fields still resolve in `data`)* | **BFF pre-checks (never hit downstream):** invalid bounds (`first: 500`), bad/mismatched cursor, depth/complexity exceeded, missing M5 session cookie, disabled feature flag, Tier 3 Redis quota.<br/>**Downstream failures:** `PostgresService`/`VectorService`/`AgentService` timeout, unavailable, internal error. | `{ "data": ..., "errors": [{ "message", "path", "extensions": { "code", "retryable", "field?", "requestId" } }] }` |
| **3. Companion REST Route (`POST /api/v1/search/visual`)** | Standard HTTP **`400`**, **`413`**, **`415`**, **`429`**, **`503`**, **`504`**, **`500`** | Image `> 5 MiB` (`413`), invalid magic bytes / `> 4096×4096` (`415`/`400`), GPU quota (`429`), `VectorService` unavailable (`503`) / timeout (`504`) | Exact same canonical JSON `{ "error": { "code", "message", "retryable", "field?", "requestId" } }` sharing identical `code` values |

#### Downstream gRPC & BFF Pre-Check → Canonical BFF `ErrorCode` Mapping (Single Mapping Function)

| Source (`tonic::Status` + `google.rpc.ErrorInfo` / BFF Pre-Check) | BFF `extensions.code` | Client `retryable` *(BFF Auto-Retry Policy)* | Safe Client Message Policy |
|---|---|---|---|
| BFF input/cursor/depth/complexity check OR downstream `INVALID_ARGUMENT` | `BAD_USER_INPUT` | `false` *(no BFF retry)* | Safe field-level message + optional `extensions.field` |
| BFF missing/invalid session cookie OR downstream `UNAUTHENTICATED` *(M5)* | `UNAUTHENTICATED` | `false` *(no BFF retry)* | Generic auth-required prompt |
| BFF resolver guard OR downstream `PERMISSION_DENIED` *(M5)* | `FORBIDDEN` | `false` *(no BFF retry)* | Generic access-denied prompt |
| Tier 2/3 rate limit OR downstream `RESOURCE_EXHAUSTED` | `RATE_LIMITED` | `true` *(no BFF retry)* | Includes `suggestedBackoffMs` / HTTP `Retry-After` |
| BFF per-RPC timeout OR downstream `DEADLINE_EXCEEDED` | `UPSTREAM_TIMEOUT` | `true` *(**no BFF auto-retry** — client UI may retry)* | Generic timeout message (triggers client retry or partial fallback) |
| Circuit breaker open OR downstream `UNAVAILABLE` | `SERVICE_UNAVAILABLE` | `true` *(**only code BFF auto-retries**: max 1 retry under 10% budget for idempotent reads)* | Generic temporarily-unavailable message |
| Disabled capability flag OR downstream `UNIMPLEMENTED` | `FEATURE_UNAVAILABLE` | `false` *(no BFF retry)* | Clean *"feature not enabled"* indicator |
| `INTERNAL` / `DATA_LOSS` / `ABORTED` / `UNKNOWN` / unexpected BFF panic/bug | `INTERNAL_ERROR` | `false` *(no BFF retry)* | **Sanitized generic message + `requestId` (trace ID)** — raw error logged internally only |

> **Canonical gRPC Error Rule (`R-03`):** Downstream services communicate failures **exclusively via real gRPC status codes** + standard `google.rpc.ErrorInfo { reason, domain }` (no custom `retryable` flag in proto details; status codes govern retries). `VectorSearchService.Search` deletes `SearchResponse.error` in Milestone 1 (updating `scripts/populate_vector_observability.py`); a follow-up cleanup converts `vector_admin.proto` + `enrichment_service.proto` and deletes `shared_proto/v1/error.proto` so the compiler permanently forbids in-reply error fields.

### 4.3 Cursor Pagination, Sorting & Schema Evolution

- **Forward-Only Relay Connections (`async-graphql::connection::Connection`):**
  - Arguments: `first: Int = 20` (clamped/validated `1..=50`) and `after: String` (optional). No `last`/`before` (backward cursor pagination is unnecessary for web infinite scroll / "Load More" and complicates keyset SQL).
  - **Server-Side Filtering, Sorting & Opaque Keyset Cursor Ownership (`PostgresService`):** All SQL `WHERE` filtering, `ORDER BY` sorting, `LIMIT (first + 1)` fetching, and opaque keyset cursor encoding/validation (Google AIP-158 `page_token` / per-edge cursors encoding `{ "v": 1, "s": "<sort_key>", "k": "<primary_sort_value>", "id": "<uuidv7>" }`) live inside **`PostgresService`** (and Qdrant payload filtering/ranking inside **`VectorService`**). `crates/backend` **never** sorts or filters rows in memory—it only validates input bounds (`1..=50`), forwards the filter/sort/opaque token, maps `INVALID_ARGUMENT` (e.g., sort-key mismatch) to `BAD_USER_INPUT`, and wraps the returned page into a Relay `Connection`.
  - **`limit + 1` `hasNextPage`:** `PostgresService` fetches `page_size + 1` rows; if `page_size + 1` come back, `hasNextPage = true` and the extra row is dropped—zero `SELECT COUNT(*)` overhead!
- **Schema Evolution & Versioning Strategy:**
  - **`/graphql`:** **Versionless continuous evolution** — additive types, fields, and optional inputs only; retiring fields uses `@deprecated(reason: "Use X instead")` monitored via GraphQL operation telemetry until usage hits zero, then removed cleanly (Zero Legacy policy). Automated CI schema diff check prevents accidental breaking changes.
  - **`/api/v1/search/visual`:** Explicit `/api/v1/` path prefix for the companion binary upload endpoint.
  - **Downstream Protos:** Governed by `echora_contracts.md` (`buf breaking` + compile-time exhaustive destructuring/matching in `crates/backend`).

### 4.4 Phase 4 Trade-Off Analysis & Open Decisions (`[Decided]`)

#### `Decision 4.1` — View Model Projections & Anti-Corruption Mapping Rules — `[Decided]`

> **Decision (`[Decided]`):** Approved all five ACL rules:
> - **4.1.1:** Dedicated slim card projections (`AnimeCard`, `CharacterCard`, `EpisodeCard` with parent `animeId`/`animeTitle`, `CompanySummary`, `SourceMaterialSummary`) returned directly from `PostgresService` for browse/search/hover/graph views; full entity models loaded only on detail pages.
> - **4.1.2.1:** Hide strictly operational fields (`version`, `next_refresh_at`, `entity_type`); **keep `partialSources` exposed** on full `Anime` detail (revisit displaying partial vs. canonical provider links in Phase 5 / UI design).
> - **4.1.2.2:** Convert protobuf `map<string, T>` fields (`titles`, `statistics`, `attributes`, `spoiler_attributes`, `streaming`) into sorted typed GraphQL object lists.
> - **4.1.2.3:** Keep AI-only text fields nullable with zero provider fallback (expanded as we progress and measure); isolate `spoilers` and `spoilerAttributes` into explicit separate fields.
> - **4.1.2.4:** Adopt the zero-bloat return-type split (**Option B refined**) across all searchable entity types (anime, characters, episodes): `browseAnime` & Traditional `search` / `searchCharacters` / `searchEpisodes` return `*CardConnection` directly (no redundant wrapper or synthetic Milestone 1 signals); `similarAnime` (M2/M4) uses `SimilarAnimeResult` for per-dimension similarity; Milestone 3–4 unified `aiSearch` uses `AiDiscoveryResponse` wrapping union `AiDiscoveryEntity` (`AnimeCard | CharacterCard | EpisodeCard`) with grounded `signals`, `explanation` (`@defer`-ready), and `relationshipEvidence` (reusing Knowledge Graph `GraphPath`). Rejected premature synthetic signals on Milestone 1 `search`.

#### `Decision 4.2` — Lookup Result Modeling (Unions vs. Nullable) & Canonical Error Extensions — `[Decided]`

##### Sub-Decision 4.2.1 — Lookup Result Unions (`Anime`, `Character`, `Company`, `Episode`) — `[Decided]` → Choice A

> **Decision (`[Decided]`):** Adopt **Choice A (Nullable Lookup Unions per `R-02` & `R-17`)** — use typed GraphQL lookup unions from day one for `anime(id): AnimeLookupResult` (`Anime | AnimeMoved | EntityNotFound`), `character(id): CharacterLookupResult` (`Character | CharacterMoved | EntityNotFound`), and **`company(id): CompanyLookupResult` (`Company | CompanyMoved | EntityNotFound`)** so `P-ECHO-23` character merges and `ECHO-134` `merged_into_company_id` company merges add zero breaking schema changes later (`CharacterMoved` and `CompanyMoved` simply stay unused until those issues ship). When standalone source-material/manga/novel pages are designed later, they will adopt the identical `SourceMaterialLookupResult` (`SourceMaterial | SourceMaterialMoved | EntityNotFound`) pattern for `ECHO-134` `merged_into_source_material_id` merges. **SSR / Client Status Mapping:** `EntityNotFound` (non-null, empty `errors[]`) → HTTP `404`; `*Moved` → HTTP `301`/`308` permanent redirect; `null` + non-empty `errors[]` → HTTP `5xx` / retry (never `404`!). Plain nullable lookups (`episode(id): Episode`, `episodeByNumber`) follow the same rule (`null` without `errors[]` = `404`; `null` with `errors[]` = `5xx`). Rejected Option B (nullable lookups with redirect inside `errors[]`).

##### Sub-Decision 4.2.2 — Canonical Error Extensions, HTTP 200 GraphQL Convention & Pre-GraphQL Rejections — `[Decided]`

> **Decision (`[Decided]`):** Adopt the Section 4.2 three-layer error boundary:
> 1. **Pre-GraphQL Axum/Tower rejections** → real HTTP `400`/`413`/`415`/`429`/`504` before GraphQL parses the query.
> 2. **GraphQL execution** → always HTTP `200 OK` with `{ data, errors: [{ message, path, extensions: { code, retryable, field?, requestId } }] }`, covering **both** BFF pre-checks (validation, cursor, depth/complexity, auth, feature flag, Tier 3 quota) **and** mapped downstream gRPC failures (enabling partial responses).
> 3. **Companion REST (`POST /api/v1/search/visual`)** → standard HTTP status codes carrying the identical `{ error: { code, message, retryable, field?, requestId } }` JSON envelope.
> *(Exact HTTP status/header/payload contract elaborated in Phase 5; Rust `AppError` / `ErrorExtensions` implementation elaborated in Phase 6.)*

#### `Decision 4.3` — Cursor Pagination (`totalCount` Trade-Off) & Schema Evolution Rules — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — forward-only Relay Connections (`first`/`after`, `limit + 1` for `hasNextPage`) **without** `totalCount` on filtered `browseAnime` (keeping stored counts like `Anime.episodeCount`; note `Company.animeCount` is **not** a stored column — it is computed via an indexed `COUNT(*)` on `anime_company` at read time or with a short time-based TTL since companies emit no NATS events). All SQL filtering, sorting, and opaque Base64URL sort-checked keyset cursor construction/validation live in **`PostgresService`** (`VectorService` for Qdrant); `crates/backend` only enforces input bounds and wraps returned pages into Relay `Connection`s. Adopt versionless continuous evolution on `/graphql` (`@deprecated` + CI schema diff) and `/api/v1/` versioning on companion REST routes. Phase 4 is complete.

| Option | Query Cost on `/anime` Browse | UX Trade-Off |
|---|---|---|
| **Option A *(Selected)*: Forward-only Relay Connections (`first`/`after`, `limit + 1` for `hasNextPage`) WITHOUT `totalCount` on filtered `browseAnime` (cheap stored counts like `Anime.episodeCount` stay on entity types)** | **O(1) constant time** via PostgreSQL keyset index scan, regardless of page depth or filter complexity. | Infinite scroll / "Load More" / Next-Page work instantaneously; avoids an expensive `SELECT COUNT(*)` across multi-table genre/tag/studio joins on every filter click. |
| **Option B *(Rejected)*: Include exact `totalCount: Int!` on every `browseAnime` connection** | Requires a second `SELECT COUNT(*)` query across every filtered join on every browse request (often 5–10× slower than the keyset page query). | Lets UI show *"Showing 1–20 of 1,428 results"* at significant DB CPU cost. *(Can still be added later as an opt-in nullable field if ever desired.)* |

---

## Phase 5 — API Surface & Contract Specification

**Status:** `[Decided]`

*Verification notes (Phase 5 research & repo proto audit):*
- **Live repo proto audit:** Inspected `protos/postgres_service/v1/postgres_service.proto` (512 lines — verified `ListEpisodes(anime_id)` already exists returning unpaginated `repeated VisibleEpisode`, and `ListDueEntities` uses Google AIP-158 `page_size` + cursor), `protos/vector_service/v1/vector_search.proto` (75 lines — `Search` already has `query_text`, `image`, `entity_type`, `limit`, `filters`, `with_payload`, plus in-reply `error` removed under `R-03`), `protos/agent_service/v1/agent_service.proto` (49 lines — currently only review-case judging RPCs), and root **`buf.yaml`** (already present and running `buf lint` + `buf breaking` on stored protos in CI).
- **External standards & Rust built-ins:** Verified `async-graphql`'s built-in `Schema::sdl()` build/binary export workflow (`cargo run --bin export_schema` + `git diff --exit-code` in CI), `@graphql-codegen/cli` TypeScript generation with explicit custom scalar maps (`DateTime`/`UUID`/`ID` → `string`), GraphQL-over-HTTP spec (`application/json` + `application/graphql-response+json`, `GET` APQ + `Cache-Control` + `Vary: Accept, Accept-Encoding` + `ETag`/`304`), `graphql-inspector diff` for GraphQL breaking-change CI gates, and `buf breaking` for Protobuf wire/source compatibility checks.

### 5.1 Public HTTP Routes & GraphQL Operation Inventory

#### HTTP Route Surface (`crates/backend`)

| Route | Method | Content-Type / Auth | Purpose |
|---|---|---|---|
| `/graphql` | `POST` | `application/json` (`128 KiB` cap); production accepts hash-only **Trusted Documents** (`R-11`; raw `query` rejected with `BAD_USER_INPUT`); anonymous (M1–M4) / optional cookie + `X-Echora-Client` + `Origin` (M5 mutations) | Primary GraphQL endpoint (all queries & Milestone 5 mutations; no `GET /graphql` at launch) |
| `/api/v1/refresh-hint` | `POST` | `application/json` + `X-Echora-Client` (CORS preflight allow-listed strictly to `https://echora.app`) → `204 No Content`, `no-store` | Post-load browser beacon triggering `UpdateService.RequestRefresh` (`1 / 5 min` per visitor IP via `CF-Connecting-IP`; keeps M1 GraphQL read-only) |
| `/api/v1/search/visual` | `POST` | `multipart/form-data` (`image` <= `5 MiB` + JSON `payload`, `X-Echora-Client` header) | Image-only & multimodal (text + image) search sharing internal search/hydration logic |
| `/api/v1/library/import` *(M5)* | `POST` | `multipart/form-data` (MAL `.xml`/`.xml.gz` or JSON list export) + session cookie + `X-Echora-Client` | Unlinked list import dry-run preview & async Temporal sync delegated to `UsersService` |
| `/api/v1/auth/oauth/*` *(M5)* | `GET`/`POST` | Browser OAuth redirect/callback (MAL PKCE, AniList, etc.) | External provider account linking (multiple providers → one Echora user); tokens stay strictly in `UsersService` |
| `/health/live` | `GET` | Plain JSON `{ "status": "ok" }` (internal/probe network only) | Process liveness probe — local state only |
| `/health/ready` | `GET` | Plain JSON `{ "status": "ready" \| "draining" }` (internal/probe network only) | **Local-only readiness probe (`R-01`)** — `200 OK` when started/valid/not draining, `503` on shutdown drain; **never** fails on downstream outages (`startupProbe` is local-only too) |

#### GraphQL Root Operations (Milestone 1 Core + Additive Milestone 2–5 Seams)

| Product Milestone | Root Operation | Signature | Downstream Owner(s) |
|---|---|---|---|
| **Milestone 1 (MVP)** | **Anime Detail** | `anime(id: ID!): AnimeLookupResult` *(nullable per `R-02`)* | L1 Cache → `PostgresService.GetAnimeDetail` (+ `GetAnimeRedirect` on `NOT_FOUND`) + `AnimeCardLoader` for relation/sibling cards + async Temporal refresh-on-open |
| **Post-M1** | **Episode Detail** | `episode(id: ID!): Episode` · `episodeByNumber(animeId: ID!, episodeNumber: Int!): Episode` | L1 Cache → `PostgresService.GetEpisode` / `GetEpisodeByNumber` + async Temporal refresh-on-open |
| **Post-M1** | **Character Detail** | `character(id: ID!): CharacterLookupResult` *(nullable per `R-02`)* | L1 Cache → `PostgresService.GetCharacter` (+ future `GetCharacterRedirect`) + async Temporal refresh-on-open |
| **Post-M1** | **Company Detail** | `company(id: ID!): CompanyLookupResult` *(nullable union per `R-02` & `R-17`; `CompanyMoved` unused until `ECHO-134`)* | L1 Cache → `PostgresService.GetCompany` (+ future redirect lookup on `ECHO-134`) |
| **Milestone 1 (MVP)** | **Catalogue Browse** | `browseAnime(filter: AnimeBrowseFilterInput, sort: AnimeSort = POPULARITY_DESC, first: Int = 20, after: String): AnimeCardConnection` *(nullable per `R-02`; default sort `POPULARITY_DESC` on `popularity_members DESC NULLS LAST, id DESC`; `HIDDEN_GEMS` is a tunable filtered query over `(score_weighted, popularity_members, total_scored_by)` ordered by `(score_weighted DESC NULLS LAST, id DESC)`)* | `PostgresService.BrowseAnime` |
| **Milestone 1 (MVP)** | **Traditional Hybrid Search** | `search(query: String!, filter: AnimeSearchFilterInput, first: Int = 20, after: String): AnimeCardConnection` *(nullable per `R-02`; "Load More" cursor paging via `VectorSearchService.Search(offset)` capped at `offset + limit <= 100`, cursor hashed on `query + filter + includeNsfw` & advancing by vector hits consumed)* | `VectorService.Search(with_payload=false, offset)` → `AnimeCardLoader` (`ListAnimeByIds`) |
| **Milestone 1 (MVP)** | **Header Title Typeahead** | `suggestAnimeTitles(query: String!, includeNsfw: Boolean = false, limit: Int = 8): [AnimeSuggestion!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.SuggestAnimeTitles` |
| **Milestone 1 (MVP)** | **Sidebar Studio Picker** | `searchCompanies(query: String!, limit: Int = 10): [CompanySuggestion!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.SearchCompanies` |
| **Milestone 1 (MVP)** | **Dynamic Filter Facets** | `animeFilterFacets: AnimeFilterFacets` *(nullable per `R-02`)* | L1 Cache → `PostgresService.ListFilterFacets` |
| **Milestone 1 (MVP)** | **Airing Schedule** | `airingSchedule(fromUtc: DateTime!, toUtc: DateTime!, includeNsfw: Boolean = false): [AiringSlot!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.ListAiringSchedule` |
| **Milestone 2** | **Similar Anime** *(extended additively in M4 with optional `weights` & `directions`)* | `similarAnime(animeId: ID!, modality: SimilarityModality = OVERALL, filter: AnimeSearchFilterInput, weights: SimilarityWeightsInput, directions: SimilarityDirectionsInput, first: Int = 12): [SimilarAnimeResult!]` *(nullable; `filter.includeNsfw` defaults `false`)* | `VectorService.Search(similar_to_entity_id)` → `AnimeCardLoader` |
| **Milestone 2** | **Knowledge Graph** | `connections(entityId: ID!, entityType: GraphEntityType!, maxDepth: Int = 1, edgeTypes: [GraphEdgeType!], includeNsfw: Boolean = false, limit: Int = 50): GraphNeighborhood`<br/>`connectionPath(fromId: ID!, fromType: GraphEntityType!, toId: ID!, toType: GraphEntityType!, maxDepth: Int = 4, maxPaths: Int = 3, includeNsfw: Boolean = false): [GraphPath!]` *(hard caps: `limit <= 50`, `maxPaths <= 10`)* | `PostgresService` (`FindNeighbors`/`FindReachable`/`FindPath`) → multi-entity `DataLoader`s |
| **Milestone 2** | **Structural Compare** | `compareAnime(firstId: ID!, secondId: ID!, includeNsfw: Boolean = false): AnimeComparison` *(2 works matching `CompareEntities`)* | `PostgresService.CompareEntities` + `AnimeCardLoader` |
| **Milestone 2** | **Discovery Home Feed** | `discoveryFeed(includeNsfw: Boolean = false): DiscoveryFeed` *(nullable root; sections nullable independently)* | Fan-out to `PostgresService` (bounded independent resolvers) |
| **Milestone 3** | **Unified AI Natural-Language Search** | `aiSearch(query: String!, scope: SearchScope = ALL, filter: AnimeSearchFilterInput, first: Int = 20): AiDiscoveryResponse` *(returns mixed `AnimeCard \| CharacterCard \| EpisodeCard` union hits; `filter.includeNsfw` defaults `false`)* | `AgentService.Discover` (owns all intent parsing & entity routing) → parallel `AnimeCardLoader` / `CharacterCardLoader` / `EpisodeCardLoader` + `GraphPath` hydrators |
| **Milestone 3** | **Traditional Character Search & Similarity** | `searchCharacters(query: String!, includeNsfw: Boolean = false, first: Int = 20, after: String): CharacterCardConnection`<br/>`similarCharacters(characterId: ID!, includeNsfw: Boolean = false, first: Int = 12): [CharacterCard!]` | `VectorService` → `CharacterCardLoader` |
| **Milestone 4** | **Multi-Dim Similarity Sliders** | Additive optional arguments `weights` & `directions` on existing **`similarAnime`** *(no extra endpoints needed; client debounces ~150ms on drag)* | `VectorService` (Weighted RRF / direction scoring) → `AnimeCardLoader` |
| **Milestone 4** | **Traditional Episode Search & People** | `searchEpisodes(query: String!, animeId: ID, includeNsfw: Boolean = false, first: Int = 20, after: String): EpisodeCardConnection`<br/>`person(id: ID!): Person` / `searchPeople(...)` *(also adds `\| PersonCard` to `AiDiscoveryEntity`)* | `VectorService` → `EpisodeCardLoader` (`ListEpisodesByIds`); `PostgresService` (`P-ECHO-20`) |
| **Milestone 5** | **Accounts, Multi-Provider Sync, Franchise Bulk-Add & Personalized Discovery** | **Queries:** `viewer` *(profile, `linkedAccounts`, `tasteSummary`, preferences, `watchlist`)*; `Anime.viewerEntry` / `AnimeCard.viewerEntry` *(status enum + user score via `UserLibraryLoader`)*; `franchiseChainPreview(animeId, direction, includeTypes, includeEdgeTypes)` *(stateless forward/backward sequel/prequel checklist filtering out Movies/Specials/CMs)*; `importJobStatus(jobId)`; personalized `discoveryFeed.recommendedForYou`<br/>**Mutations (`POST` only):** `upsertWatchlistEntry`, `bulkUpsertWatchlistEntries`, `deleteWatchlistEntry`, `updateViewerPreferences`, `generateTasteSummary`, `updateTasteSummary`, `deleteTasteSummary`, `dismissRecommendation`, `startProviderSync`, `unlinkProviderAccount`, `logout` | `UsersService` (accounts, OAuth tokens, sync/import Temporal workflows, `BulkUpsertEntries`, automatic multi-interest clusters + manually-triggered AI taste summary + **TypeSafe Jev** calibrated recommendation shelves) + `PostgresService` (`graph_edge` chain walk & `FindEntitiesByPages` canonical ID mapping); `Cache-Control: private, no-store` + `Vary: Cookie` |

#### Nested Detail Fields (Nullable When Separately Resolved via `DataLoader` / Bounded RPC per `R-02`)
- `Anime.episodes(first: Int = 25, after: String): EpisodeCardConnection` *(nullable — separate RPC; protects 1,000+ episode works like One Piece)*
- `Anime.characters(role: CharacterRole, first: Int = 20, after: String): AnimeCharacterConnection` *(nullable — separate RPC)*
- `Anime.relations: [AnimeRelation!]!` *(arrives inside `GetAnimeDetail`; each resolved relation's `anime: AnimeCard` is nullable because `AnimeCardLoader` loads it separately)*
- `Character.appearances(includeNsfw: Boolean = false, first: Int = 20, after: String): CharacterAppearanceConnection` *(nullable — separate RPC)*
- `Company.anime(role: CompanyRole, sort: AnimeSort = POPULARITY_DESC, includeNsfw: Boolean = false, first: Int = 20, after: String): AnimeCardConnection` *(nullable — separate RPC)*

#### Detailed End-to-End Flow & Product Architecture Notes (Milestones 1–5)

To preserve full architectural context across milestones (and clarify exact service ownership so domain logic never leaks into `crates/backend`):

##### 5.1.1A Catalogue Definitions: Popularity, Hidden Gems, Adult Content, Search Paging & Weekly Stats History (`R-14`, `R-18`, `R-19`, §3.2)

- **Canonical Popularity & Hidden Gems (`R-14`):**
  - **Computed in `MergeAnime` (Python, beside `merge_score`):** Computes `popularity_members` as **`MAX(members)`** across providers reporting `members` (MAL, AniList, Kitsu, AnimeSchedule — honestly documented as MAL-led, with `NULL` when no provider reports `members` and **no `scored_by` fallback** so units are never mixed) plus **`total_scored_by`** (`sum(scored_by)`). Both are added to `anime.proto` and stored as columns on `anime` inside `SaveAnime` on each weekly sweep/refresh, backed by composite keyset B-tree indexes covering `(popularity_members DESC NULLS LAST, id DESC)`, `(score_weighted DESC NULLS LAST, id DESC)`, and `(aired_from DESC NULLS LAST, id DESC)`.
  - **Default sort:** **`POPULARITY_DESC`** (renamed from `POPULARITY_ASC`).
  - **Hidden Gems (no baked-in column):** Implemented as a tunable filtered query over `(score_weighted, popularity_members, total_scored_by)` on `anime` — `score_weighted >= :min_score AND total_scored_by >= :min_votes AND popularity_members <= :max_members` ordered by `(score_weighted DESC NULLS LAST, id DESC)` — reusing the `(score_weighted, id)` keyset cursor cleanly while keeping thresholds tunable without backfills.
- **Adult Content (`is_nsfw`, `R-19`):**
  - **Schema guarantee:** `Anime.isNsfw` and `AnimeCard.isNsfw` remain **`Boolean!`**, backed by PostgreSQL constraint **`CHECK (merged_at IS NULL OR is_nsfw IS NOT NULL)`** (every row in `anime_visible` is merged and `merge_is_nsfw` always produces a `bool`). *(Merge-owner follow-up: decide whether MAL `Rx` / Hentai genre should also feed `is_nsfw`, and update `merge_is_nsfw`'s docstring to mention AniDB alongside AniList and Kitsu.)*
  - **Discovery vs. Structural lists:** Every discovery query (`browseAnime`, `search`, `suggestAnimeTitles`, `airingSchedule`, `similarAnime`, `connections`, `connectionPath`, `compareAnime`, `Company.anime`, `Character.appearances`, `aiSearch`) accepts **`includeNsfw: Boolean = false`** (anonymous visitors can toggle it on). Structural detail lists (`Anime.relations`, `Anime.partialSources`) always return adult entries so franchise reading order never breaks — the UI blurs their covers in safe mode, direct `/anime/:id` links render with an age gate, and **SSR never puts an adult cover in `og:image`** (persistent toggle cookie + CDN cache-key behavior finalized in Phase 8/Frontend SSR).
  - **Qdrant parity across all entities:** Episode points carry their parent anime's `is_nsfw` flag; character points carry `true` if any linked anime is adult. On rare `anime.updated` flag flips, `VectorService` updates affected points via Qdrant `set_payload` (re-indexing affected characters on `true → false`), allowing one uniform safe-mode filter **`must: is_nsfw = false`** everywhere.
- **Semantic Search "Load More" Paging (`R-18`):**
  - `search`, `searchCharacters`, and `searchEpisodes` accept `first` (`1..=50`, default `20`) and `after: String` (opaque Base64URL cursor hashing `query + filter + includeNsfw` and advancing by **vector hits consumed** so deleted IDs skipped during hydration never repeat or skip items on subsequent pages).
  - `VectorSearchService.SearchRequest` adds **`optional int32 offset`** (`offset + limit <= 100`; BFF asks for `limit = first + 1` to compute honest `hasNextPage`). **`qdrant_db` must size RRF `prefetch` depth from `offset + limit`** (never `limit` alone — guarded by a required unit test in `qdrant_db`). Short pages after deletions are allowed per AIP-158; re-embedding the query per page is an accepted launch cost.
- **Weekly Score & Popularity History (§3.2):**
  - Recorded from the seed load onwards in plain PostgreSQL table **`provider_page_statistics_history`** keyed by **`(provider, entity_type, address, fetched_at)`** (following pages cleanly across work merges/moves) storing `score`, `scored_by`, `members`, `favorites`, `rank`, and `popularity`. Written in the same transaction as `anime_statistics` **only when a value changed** (`IS DISTINCT FROM`), dated by the page's `fetched_at`, with no partitioning at launch and charts deferred past Milestone 1.
  - **Gap contract:** Missing weeks remain explicit gaps and are **never** interpolated (older works refresh only on open, failing pages back off, and AniDB runs on an ~82-day budget).

##### 5.1.1 Milestone 1–2: Landing Page, Paginated Detail Tabs, `PartialSource` Navigation & Knowledge Graph Hub Limits
- **Landing Page (`/`) vs. Catalogue (`/anime`):** In Milestone 1, `browseAnime(filter, sort, first, after)` powers both `/anime` (with optional sidebar filters; `filter = null` renders the full paginated catalogue) and Milestone 1 curated homepage shelves via GraphQL aliases (*Currently Airing*, *Top Rated*, *Recently Added*, and *Hidden Gems* via `AnimeSort.HIDDEN_GEMS`). In Milestone 2, `/` upgrades to `discoveryFeed` adding Knowledge Graph shelves.
- **Paginated Detail Tabs (`Anime.episodes`, `Anime.characters`, `Character.appearances`, `Company.anime`):** Detail pages never fetch unbounded sub-lists up front (protecting 1,100+ episode works like *One Piece* and 800+ work studios like *Toei Animation*). Initial `/anime/:id` queries select only Overview fields (`Anime` + small `relations` list); clicking **Episodes** or **Characters** issues a targeted paginated query (`first: 25, after`) hitting the warm L1/L2 cache for the parent entity and running a single keyset-paginated `PostgresService` RPC for the tab.
- **Canonical + External `PartialSource` Navigation:** Per `Database Schema.md` (`anime_source` + `anime_partial_source`), works that share a provider page (e.g., AniDB bundling Season 3 Part 1 and Part 2 into one page) are partial sources of each other both ways via join. `Anime` exposes two clean fields with zero redundant boolean flags:
  - `sources: [ExternalSource!]!` — canonical 1:1 provider pages (`{ provider, url }`).
  - `partialSources: [PartialSource!]!` — `{ provider, url, sharedWithAnime: [AnimeCard!]! }` (named `sharedWithAnime` to avoid colliding with canonical franchise `Anime.relations`), letting users click straight to Echora's own sibling `/anime/:id` pages as well as the external provider page.
- **Knowledge Graph Explorer (`connections`, `connectionPath`, `compareAnime`):** Loaded on demand only when the user opens the **Connections** tab on `/anime/:id`, `/character/:id`, or `/company/:id` *(no standalone source-material page query yet — when manga/novel/source-material pages are designed later, they will adopt `SourceMaterialLookupResult` for `ECHO-134` merges)*. Uses Echora's bidirectional `graph_edge` types (`SEQUEL`, `PREQUEL`, `SIDE_STORY`, `SPIN_OFF`, `SUMMARY`, `CROSSOVER`, `SAME_FRANCHISE`, `STUDIO`, `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, `ADAPTED_FROM`/`WAS_ADAPTED_TO`) with provider agreement provenance. `connections` enforces **`limit: Int = 50` (hard cap `<= 50`)**, `connectionPath` returns up to **`10` paths (default `3`)**, and `compareAnime` compares **`2` works** — matching `Database Schema.md` hard caps exactly.

##### 5.1.2 Milestone 3: Unified `aiSearch` & Strict Intent Ownership in `AgentService`
- **Intent lives 100% in `AgentService` (single `AgentService.Discover(query, scope)` method):** Neither the frontend nor `crates/backend` parses natural-language intent or forces users to pick an entity tab before typing an AI query (e.g., *"dark anime like Monster, a manipulative villain, and the best confrontation episode"*). *(Cross-doc follow-up: align `agent_service.md` "Natural-Language Search" from per-kind methods to single `Discover` before Milestone 3 `agent_service.proto` work.)*
- **Single Mixed-Entity Retrieval Flow:**
  1. Frontend sends `aiSearch(query, scope = ALL, filter?, first = 20)` to `crates/backend`.
  2. `crates/backend` enforces bounds + Tier 3 AI quota and forwards to **`AgentService.Discover`**.
  3. `AgentService` classifies intent, extracts structured constraints, queries `VectorService` (anime/character/episode indexes) and/or `PostgresService` Knowledge Graph (`graph_edge`), and returns a **single ranked list of mixed `(entity_type, entity_id)` hits** — which may contain only Anime, only Characters, only Episodes, or **any combination of two or all three** — plus `interpretedQuery` (editable filter chips), `signals`, `explanation`, and optional `relationshipEvidence`.
  4. `crates/backend` partitions the IDs by `entity_type`, hydrates them **in parallel** in one batch (`AnimeCardLoader`, `CharacterCardLoader`, `EpisodeCardLoader` + `GraphPath` hydrators), and returns `AiDiscoveryResponse` preserving exact rank order with union `AiDiscoveryEntity = AnimeCard | CharacterCard | EpisodeCard` (additively adding `| PersonCard` in Milestone 4).
- **Why Traditional (Non-AI) Search Stays Split per Tab (`search`, `searchCharacters`, `searchEpisodes`):** Traditional vector search has no LLM intent classifier and each entity has distinct structured filters (`AnimeSearchFilterInput` vs. `animeId` on episodes), so explicit per-tab queries remain simpler and faster.

##### 5.1.3 Milestone 4: Unified `similarAnime` Sliders & Origin of Direction Values
- **Why Weight Sliders and Direction Sliders Share One Server-Side `similarAnime` Endpoint:** Rather than maintaining separate `similarAnimeWeighted`, `directionSliderCandidates`, and `animeCards(ids)` endpoints (and duplicating scoring math in browser JS over a truncated 250-item subset), Milestone 4 adds optional `weights: SimilarityWeightsInput` and `directions: SimilarityDirectionsInput` directly onto Milestone 2's **`similarAnime(animeId, modality, weights?, directions?, first)`** *(cross-doc follow-up: align `frontend_plan.md` "How Each Kind Runs" to server-side `VectorService` sliders before Milestone 4 vector work)*:
  - Client debounces slider drags (~150 ms after pausing) and fires one fast (~30–60 ms) Qdrant point-ID lookup + `AnimeCardLoader` hydration.
  - Prevents chaotic 60 FPS poster-grid flickering while dragging, searches the **entire 40,000-anime Qdrant index** (instead of a truncated 250-item browser subset), and keeps **100% of similarity & Movie Tuner math strictly inside `VectorService`**.
- **Where `−1` to `+1` Direction Slider Values Come From (per `frontend_plan.md`):**
  - **The LLM (`AgentService`) picks curated words — never raw numbers.** When enriching an anime, `AgentService` assigns curated `mood` and `atmosphere` feel terms (e.g., `"bleak"`, `"cozy"`, `"slow-burn"`). Asking an LLM directly for decimals like `0.37 dark` is uncalibrated and non-reproducible.
  - **Curated feel terms (~80–150 words) are rated once** on `−1` to `+1` via Best-Worst Scaling in `apps/review_page`. Each anime's axis score is computed deterministically as the mean of its rated terms and stored in its **Qdrant payload** across 3 axes:
    1. `Lighthearted ⟷ Dark` — mean of rated `mood`/`atmosphere` terms (calibrated vector+genre fallback when blank).
    2. `Grounded ⟷ Fantastical` — learned from `setting_vector` + genres trained on AniList/AniDB tag weights (genre fallback).
    3. `Slow-burn ⟷ Fast-paced` — mean of rated pacing terms in `atmosphere` (calibrated vector+genre fallback when blank).
  - Inside `VectorService`, Movie Tuner rules apply strictly server-side (only candidates lying *beyond* the base anime in the asked direction qualify, with adaptive step scaling per work). `crates/backend` stays completely decoupled—forwarding only `−1.0..=1.0` slider values.

##### 5.1.4 Milestone 5: `UsersService`, Multi-Provider Sync, Franchise Bulk-Add & Multi-Interest + TypeSafe Jev Personalization

```mermaid
flowchart LR
    subgraph Sync["Account Linking & Unlinked List Import (UsersService + Temporal)"]
        OAuth["OAuth Linking<br/>(MAL PKCE, AniList, Kitsu)<br/>Multiple Providers → 1 User"]
        Upload["Unlinked List Import<br/>POST /api/v1/library/import<br/>(MAL XML/gz, JSON, Username)"]
        SyncJob["Temporal Sync Workflow<br/>Dry-Run Diff → Score Normalization<br/>→ Deterministic Merge Policy"]
        PGMap["PostgresService<br/>FindEntitiesByPages +<br/>GetAnimeRedirect"]
        OAuth --> SyncJob
        Upload --> SyncJob
        SyncJob --> PGMap
    end

    subgraph Recs["Async Pre-Computed Personalized Recommender (Temporal)"]
        Hist["User Watchlist, Ratings,<br/>Rewatches, Early Drops &<br/>Dismissals (UsersService)"]
        Clusters["Stage 1: 3–5 Multi-Interest<br/>Taste Clusters + Explicit<br/>Negative Vectors"]
        Ret["Stage 2: Multi-Channel Retrieval<br/>• Per-Cluster Qdrant Recommend (+/-)<br/>• Knowledge Graph (Sequels/Studios)<br/>• Collaborative Co-Occurrence<br/>• Hard-Exclude Seen/Dropped"]
        Jev["Stage 3: TypeSafe Jev Re-Ranker<br/>(AgentService, Atomic Parallel Nouls)<br/>• p_fit (loved patterns)<br/>• p_risk (dealbreaker/drop risk)<br/>• p_fresh (novelty vs clone)<br/>+ Deterministic Code Truth Table"]
        CacheShelves["Stage 4: Pre-Computed Shelves<br/>(UsersService / Redis)<br/>Served by BFF in < 30 ms"]
        Hist --> Clusters --> Ret --> Jev --> CacheShelves
    end
```

1. **Native Accounts & Multi-Provider Linking (`UsersService`):**
   - Users create native Echora accounts and may link **multiple external providers** (MAL via OAuth 2.0 + PKCE, AniList via OAuth 2.0, Kitsu, etc.) to **one single canonical `user_id`** (`user_external_account` table).
   - OAuth access/refresh tokens are encrypted and stored strictly inside `UsersService` (never exposed to browser JS or `crates/backend` caches). Browser auth uses an `HttpOnly; Secure; SameSite=Lax` session cookie validated by `crates/backend`, with CSRF protection (`Origin` + `X-Echora-Client`) and `Cache-Control: private, no-store` + `Vary: Cookie`.
2. **Unlinked List Import & Deterministic Multi-Provider Sync:**
   - Users who do **not** link an OAuth account can still import and sync their lists via companion route `POST /api/v1/library/import` (`multipart/form-data` accepting MAL `.xml`/`.xml.gz` or JSON exports, or syncing by public username) — kept off `/graphql` to preserve `/graphql`'s tight `128 KiB` JSON body cap.
   - **Canonical ID Resolution:** Rather than fragile fuzzy matching, `UsersService` executes a durable Temporal workflow calling **`PostgresService.FindEntitiesByPages(page_keys)`** + **`GetAnimeRedirect`** to map external IDs (`myanimelist:anime:52991`, `anilist:anime:154587`) directly to Echora's canonical `anime_id` (falling back to normalized title + year + type only when provider IDs are absent).
   - **Conflict & Deduplication Rules (`UsersService`):**
     - Supports a **dry-run preview diff** (new / updated / conflicted / unmapped entries) before committing.
     - Normalizes external rating scales (AniList 100-point, 5-star, 3-smiley → Echora's canonical `0.0–10.0`).
     - Resolves multi-provider conflicts deterministically (e.g., `COMPLETED` / higher episode progress wins over `WATCHING`, or user-configured priority provider + `updated_at` tie-breaker).
3. **User Activity Enum (`WatchStatus`) & Per-Entity Score Overlay:**
   - Activity enum: `WATCHING`, `PLAN_TO_WATCH`, `COMPLETED`, `ON_HOLD`, `DROPPED`, `REWATCHING`, paired with personal `score` (`0.0–10.0`), `episodesWatched`, `rewatchCount`, `startedAt`, `completedAt`, and `notes`.
   - `Anime.viewerEntry` and `AnimeCard.viewerEntry` hydrate the user's status & personal score directly onto cards and detail pages in **one batched gRPC call** via request-scoped `UserLibraryLoader` (`UsersService.ListUserAnimeEntries`) — zero N+1.
4. **Franchise Chain Bulk-Add (Forward Sequels / Backward Prequels with Type Exclusions):**
   - Solves the pain of manually opening and adding every sequel one by one (e.g., adding *Frieren Season 1* plus all subsequent seasons while skipping specials, movies, or CMs — or vice versa in reverse!).
   - **Step 1 — Preview Checklist (`franchiseChainPreview`, pure read):**
     - Arguments: `animeId: ID!`, `direction: ChainDirection!` (`FORWARD` | `BACKWARD` | `BOTH`), `includeTypes: [AnimeType!]` (e.g., `[TV]` to exclude `MOVIE`, `OVA`, `SPECIAL`, `CM`), `includeEdgeTypes: [GraphEdgeType!]` (defaults to `[SEQUEL]`/`[PREQUEL]`, opt-in `SIDE_STORY`/`SPIN_OFF`/`SUMMARY`).
     - `crates/backend` walks `PostgresService.FindReachable` over `graph_edge`, hydrates each node's `AnimeCard` and existing `viewerEntry`, and returns an ordered `[FranchiseChainNode!]!` checklist (showing hop depth, edge type, format, and whether the user already has it on their list).
   - **Step 2 — Atomic Bulk Save (`bulkUpsertWatchlistEntries`, single mutation):**
     - User checks/unchecks items in the UI modal; frontend sends the explicit confirmed `animeIds: [ID!]!` (max 100), chosen `WatchStatus`, and `skipExisting: Boolean!` to `crates/backend` → delegated atomically to `UsersService.BulkUpsertEntries`.
5. **4-Stage Hybrid Personalized Recommender (Works Accurately With Zero Opt-In Bio — Dense `BEST_SCORE` + Sparse Affinity + Graph + TypeSafe Jev):**
   - **How this differs from `similarAnime` / Sliders:** `similarAnime` is **item-to-item** (*"like this 1 anime, ignoring who I am"*). Personalized recommendations are **user-to-catalogue** (*"across my entire history — loved shows, early drops, rating lifts per studio/theme/mood/length, and already-seen exclusions — predict what I will love next across my distinct tastes"*).
   - **Why Echora avoids naive collaborative filtering & raw end-to-end LLM prompting:** Single-vector averaging collapses distinct tastes (*Vinland Saga* + *Bocchi the Rock!*); naive collaborative filtering pushes the top 50 mainstream shonen; prompting an LLM directly from scratch causes severe **popularity bias**, **hallucinated/already-watched titles**, and **token explosion**.
   - **Stage 1 — Deterministic Structured User Profile (Automatic for Every User, Zero LLM Cost) + Optional Profile-Triggered AI Summary (`UsersService`):**
     - **Weighted Positive & Negative Sets:** `COMPLETED >= 8.5` / rewatches → strong positive (`1.0`), clustered into **3–5 distinct taste clusters**; early `DROPPED` (Ep 1–4), low scores (`<= 4.5`), and `dismissRecommendation` → **strong negative** examples.
     - **Rating-Lift & Behavioral Stats (pure SQL math):** Computes each user's mean rating delta vs. their personal baseline per genre, tag, theme, mood, atmosphere, studio, era, and episode-length bucket (e.g., `Madhouse: +1.7 lift`, `Harem: 4 early drops / -3.1 penalty`, `12–26 eps: 82% completion`).
     - **Optional On-Demand AI Taste Summary (`generateTasteSummary`):** Manually triggered from Profile (rate-limited via Tier 3 Redis) to synthesize an editable ~200–300 token prose summary (`Viewer.tasteSummary`, deletable via `deleteTasteSummary`). Enhances Stage 3 when present, **never required** for accurate recommendations.
   - **Stage 2 — Hybrid Qdrant (`Dense BEST_SCORE` + `Sparse Affinity`) & Graph Retrieval (~50–100 verified candidates, `< 50 ms`, zero hallucination):**
     - **Branch A — Dense Multi-Interest `RecommendQuery` (`Prefetch` per taste cluster):** Uses Qdrant's built-in `RecommendInput(positive=[cluster_ids], negative=[dropped_low_ids], strategy=BEST_SCORE)` across named dense vectors (`story`, `atmosphere`, `character`, `visual`). `BEST_SCORE` evaluates candidates against *each* loved and *each* dropped work individually rather than blurring into one average, while atomic Qdrant `must_not` filters exclude all seen/dropped/dismissed IDs.
     - **Branch B — Sparse Vector (`text_sparse_vector`) Exact-Affinity `Prefetch`:** Builds a weighted sparse query from the user's **high-lift tags, themes, moods, and niche terms** (e.g., `"iyashikei"`, `"time loop"`, `"unreliable narrator"`) to retain exact-trope precision dense vectors can soften, fused with Branch A via Qdrant **`Fusion.RRF`**.
     - **Branch C — Knowledge Graph (`PostgresService`):** Unwatched sequels/spin-offs of `>= 8` completed works and acclaimed titles by high-lift studios/directors/source authors.
     - *(Cold-start fallback for brand-new users with empty lists: blends trending/hidden gems filtered by onboarding/default preferences until watch history builds up.)*
   - **Stage 3 — TypeSafe Jev Calibrated Reranking & Dealbreaker Gate (`AgentService`, Works Without Any AI Bio!):**
     - Per `typesafe-ai` craft (*"Judgments from Jev, decisions in code"* — structured JSON state works even better than prose!), `AgentService` sends Jev **structured `user_stats`** (`top_loved_anime`, `early_drops_and_low_scores`, `high_lift_traits`, `avoided_or_low_lift_traits`, plus optional `taste_summary` if user generated one) paired with each shortlisted candidate (~20–30 items) in parallel atomic questions:
       - **Noul (`fit`):** Does `candidate` match the user's loved patterns in `user_stats`? → calibrated $p_{\text{fit}} \in [0, 1]$
       - **Noul (`dealbreaker`):** Does `candidate` trigger patterns from `early_drops_and_low_scores` or `avoided_or_low_lift_traits`? → calibrated $p_{\text{risk}} \in [0, 1]$
       - **Noul (`freshness`):** Does `candidate` offer a fresh setting/angle rather than repeating recent watches? → calibrated $p_{\text{fresh}} \in [0, 1]$
       - **Score (`strength`):** Concrete level-described match strength.
     - **Deterministic code truth table:** Filters out dealbreaker traps (e.g., $p_{\text{risk}} > 0.70$, catching fanservice isekai traps that vector similarity misses), blends vector + sparse + graph + calibrated Jev probabilities, and enforces long-tail diversity + max 1 entry per franchise per shelf.
     - *Example structured Jev state (works with zero opt-in prose bio; optional `taste_summary` plugs in when generated):*
       ```json
       {
         "user_stats": {
           "top_loved_anime": [
             { "title": "Frieren", "score": 10.0, "rewatches": 1, "moods": ["melancholic", "contemplative"] },
             { "title": "Monster", "score": 9.5, "rewatches": 0, "moods": ["tense", "bleak"] }
           ],
           "early_drops_and_low_scores": [
             { "title": "Generic Isekai X", "status": "DROPPED_EP_2", "tags": ["Harem", "Overpowered MC"] }
           ],
           "high_lift_traits": ["slow-burn", "philosophical", "Madhouse", "12-26 episodes"],
           "avoided_or_low_lift_traits": ["Harem", "Slapstick", "Ecchi"],
           "taste_summary": null
         },
         "candidate": {
           "title": "Mushishi",
           "genres": ["Adventure", "Mystery", "Slice of Life"],
           "moods": ["contemplative", "melancholic", "quiet"],
           "episode_count": 26,
           "synopsis": "..."
         }
       }
       ```
   - **Stage 4 — Grounded Provenance, Async Pre-Computation & Objective Evaluation:** Recomputed asynchronously via Temporal (on list import/updates + daily schedule) so homepage reads (`discoveryFeed.recommendedForYou`) serve from `UsersService`/Redis in **`< 30 ms`** with grounded provenance (`clusterLabel`, `seedAnimeTitles`, `signals`, plus optional 1-sentence grounded `explanation`). Evaluated offline via **holdout testing on imported lists** (hiding 20% of high-rated `COMPLETED` & `DROPPED` works to track `NDCG@10`, `Recall@20`, **Drop-Avoidance Rate**, and **Average Recommendation Popularity / long-tail coverage**) and online via watchlist adds, completion rate, and `dismissRecommendation` feedback.

#### Complete Milestone 1 GraphQL Data Model (SDL Specification — Plus M5 Seams Preview)

```graphql
scalar DateTime  # RFC 3339 UTC timestamp (ISO-8601)
scalar Date      # Calendar date YYYY-MM-DD (no time/tz)

# --- Canonical Enums (exact parity with protos/shared_proto/v1/anime.proto) ---
enum AnimeType { TV MOVIE OVA ONA SPECIAL TV_SPECIAL TV_SHORT MUSIC PV CM OTHER UNKNOWN }
enum AnimeStatus { ONGOING FINISHED UPCOMING CANCELLED UNKNOWN }
enum AnimeRating { G PG PG13 R RPLUS RX UNKNOWN }
enum AnimeSeason { WINTER SPRING SUMMER FALL }
enum AnimeSort { POPULARITY_DESC SCORE_DESC RELEASE_DATE_DESC RECENTLY_ADDED HIDDEN_GEMS }
enum CharacterRole { MAIN SUPPORTING BACKGROUND UNKNOWN }
enum CompanyRole { STUDIO PRODUCER LICENSOR UNKNOWN }
enum SourceMaterialType {
  ORIGINAL MANGA LIGHT_NOVEL VISUAL_NOVEL GAME WEB_MANGA WEB_NOVEL NOVEL
  ONE_SHOT DOUJINSHI KOMA_4 MIXED_MEDIA MUSIC RADIO BOOK PICTURE_BOOK
  CARD_GAME OTHER UNKNOWN MANHWA MANHUA COMIC LIVE_ACTION ILLUSTRATION
}
enum RelationType {
  ADAPTATION ALTERNATIVE_SETTING ALTERNATIVE_VERSION CHARACTER CROSSOVER
  FULL_STORY OTHER PARENT_STORY PREQUEL SAME_FRANCHISE SAME_SETTING
  SEQUEL SIDE_STORY SPIN_OFF SUMMARY
}

# --- Lookup Unions (Decision 4.2.1, R-17) ---
union AnimeLookupResult = Anime | AnimeMoved | EntityNotFound
union CharacterLookupResult = Character | CharacterMoved | EntityNotFound
union CompanyLookupResult = Company | CompanyMoved | EntityNotFound

type AnimeMoved {
  targetAnimeId: ID!
  reason: String!  # e.g. "MERGED"
}

type CharacterMoved {
  targetCharacterId: ID!
  reason: String!
}

type CompanyMoved {
  canonicalCompanyId: ID!
  reason: String!  # Unused until ECHO-134 (merged_into_company_id)
}

type EntityNotFound {
  entityType: String!
  id: ID!
}

# --- Shared Typed Helper Objects (Proto map<string, T> -> sorted typed lists) ---
type LocalizedTitle {
  language: String!     # BCP 47 tag or title kind ("romaji", "english", "native", "ja", ...)
  value: String!
}

type ProviderStatistics {
  provider: String!
  score: Float
  scoredBy: Int
  rank: Int
  popularityRank: Int
  memberCount: Int
  favoriteCount: Int
}

type ExternalSource {
  provider: String!       # e.g. "MYANIMELIST", "ANILIST", "ANIDB"
  url: String!
}

type PartialSource {
  provider: String!
  url: String!
  # Canonical Echora anime sharing this provider page (IDs from GetAnimeDetail;
  # cards hydrated via AnimeCardLoader -> nullable list per R-02; items non-null because 1 batch call)
  sharedWithAnimeIds: [ID!]!
  sharedWithAnime: [AnimeCard!]
}

type ThemeEntry {
  name: String!
  description: String
}

type CharacterAttribute {
  key: String!
  value: String!
}

type EpisodeStreamingLink {
  provider: String!
  url: String!
}

# --- Slim Card & Summary Projections (Decision 4.1 & Chunk 1 Review) ---
type AnimeCard {
  id: ID!
  title: String!
  titleRomaji: String            # Skip redundant titleEnglish on cards; show Romaji + Japanese
  titleJapanese: String
  type: AnimeType!
  status: AnimeStatus!
  isOnHiatus: Boolean!           # Active hiatus badge for ONGOING works
  nextEpisodeAt: DateTime        # UTC timestamp for airing badge (no nextEpisodeNumber on cards)
  season: AnimeSeason
  year: Int
  episodeCount: Int
  score: Float                   # score_weighted
  coverUrl: String               # Primary cover image
  genres: [String!]!
  isNsfw: Boolean!
  viewerEntry: ViewerAnimeEntry  # M5 additive: null when logged out or not on user's list
  # Note: "Similar" / "Connections" card quick actions pass `card.id` to `similarAnime(animeId)`
  # or `connections(entityId)` on click (no nested query on card -> zero N+1).
}

type EpisodeCard {
  id: ID!
  animeId: ID!
  animeTitle: String!
  episodeNumber: Int!
  seasonNumber: Int
  title: String
  thumbnailUrl: String
  airedAt: DateTime
  durationSeconds: Int
  score: Float
  isFiller: Boolean!
  isRecap: Boolean!
}

type CharacterCard {
  id: ID!
  name: String!
  nameNative: String
  imageUrl: String
  favoritesCount: Int
}

type CompanySummary {
  id: ID!
  name: String!
  animeCount: Int!
}

type SourceMaterialSummary {
  id: ID!
  title: String!
  medium: String!
}

# --- Rich Supporting Detail Types (exact parity with anime.proto) ---
type ScoreSummary {
  weighted: Float
  mean: Float
  median: Float
}

type AnimeImages {
  # Capped to 1-2 curated URLs per category by default to keep detail payloads lean
  covers: [String!]!
  posters: [String!]!
  banners: [String!]!
}

type TrailerEntry {
  source: String
  title: String
  thumbnailSource: String
}

type AiredDates {
  airedFrom: DateTime
  airedTo: DateTime
}

type BroadcastInfo {
  day: Int
  timezone: String
  jpTime: String
  subTime: String
  dubTime: String
  subDelayDays: Int
  dubDelayDays: Int
  premiereJp: DateTime
  premiereSub: DateTime
  premiereDub: DateTime
  nextEpisodeAt: DateTime
  nextEpisodeNumber: Int
}

type AnimeHiatus {
  reason: String
  hiatusFrom: Date
  hiatusUntil: Date
}

type EpisodeRange {
  rangeStart: Int!
  rangeEnd: Int
}

type ThemeSong {
  title: String!
  artist: String
  episodes: [EpisodeRange!]!
}

type StreamingEntry {
  platform: String!
  source: String!
  region: String
  isFree: Boolean
  isPremiumRequired: Boolean
  hasDub: Boolean
  subtitleLanguages: [String!]!
}

type ExternalLink {
  platform: String!
  source: String!
  label: String
  language: String               # BCP 47
}

type AnimeCompanyEntry {
  company: CompanySummary!
  roles: [CompanyRole!]!
}

type SourceMaterialRelation {
  relationType: String!
  sourceMaterial: SourceMaterialSummary!
  status: AnimeStatus
  chapters: Int
  volumes: Int
}

type VoiceActorSummary {
  name: String!
  nativeName: String
  language: String               # BCP 47
  image: String
}

type EpisodeCharacterCredit {
  characterId: ID                # Present when resolved to a canonical Character row
  name: String!
  role: CharacterRole!
  voiceActors: [VoiceActorSummary!]!
}

type EpisodeStaffCredit {
  name: String!
  role: String!
}

# --- Full Detail Models (Operational fields version/next_refresh_at/entity_type stripped) ---
type Anime {
  id: ID!
  title: String!
  titleEnglish: String
  titleJapanese: String
  titles: [LocalizedTitle!]!
  synonyms: [String!]!
  type: AnimeType!
  status: AnimeStatus!
  isOnHiatus: Boolean!
  rating: AnimeRating!
  season: AnimeSeason
  year: Int
  month: Int
  countryOfOrigin: String        # ISO 3166-1 alpha-2
  sourceMaterial: String
  episodeCount: Int
  durationSeconds: Int
  isNsfw: Boolean!
  airedDates: AiredDates
  broadcast: BroadcastInfo
  hiatus: AnimeHiatus
  score: ScoreSummary
  images(limitPerCategory: Int = 2): AnimeImages!
  trailers: [TrailerEntry!]!
  # AI-only text fields (nullable until AgentService populates; zero provider fallback)
  synopsis: String
  plot: String
  setting: String
  atmosphere: [String!]!
  mood: [String!]!
  spoilers: String               # Isolated behind explicit spoiler toggle in UI
  # Structured taxonomy, music & companies
  genres: [String!]!
  tags: [String!]!
  themes: [ThemeEntry!]!
  demographics: [String!]!
  contentWarnings: [String!]!
  openingThemes: [ThemeSong!]!
  endingThemes: [ThemeSong!]!
  companies: [AnimeCompanyEntry!]!
  statistics: [ProviderStatistics!]!
  streamingSources: [StreamingEntry!]!
  externalSources: [ExternalLink!]!
  sources: [ExternalSource!]!
  partialSources: [PartialSource!]!
  # Detail tabs & nested relations (separate RPCs are nullable per R-02)
  relations: [AnimeRelation!]!
  relatedSourceMaterials: [SourceMaterialRelation!]!
  episodes(first: Int = 25, after: String): EpisodeCardConnection
  characters(role: CharacterRole, first: Int = 20, after: String): AnimeCharacterConnection
  viewerEntry: ViewerAnimeEntry  # M5 additive
}

type Episode {
  id: ID!
  animeId: ID!
  animeTitle: String!
  episodeNumber: Int!
  seasonNumber: Int
  title: String
  titleRomaji: String
  titleJapanese: String
  titles: [LocalizedTitle!]!
  airedAt: DateTime
  durationSeconds: Int
  score: Float
  isFiller: Boolean!
  isRecap: Boolean!
  images: [String!]!             # Capped to 1-2 by default
  synopsis: String               # AI-only, nullable
  spoilers: String               # Isolated behind spoiler toggle
  streamingLinks: [EpisodeStreamingLink!]!
  sources: [ExternalSource!]!
  characters: [EpisodeCharacterCredit!]!
  staff: [EpisodeStaffCredit!]!
}

type Character {
  id: ID!
  name: String!
  nameNative: String
  nameVariations: [String!]!
  nicknames: [String!]!
  images: [String!]!             # Capped to 1-2 by default
  favoritesCount: Int
  description: String            # AI-only, nullable
  traits: [String!]!
  attributes: [CharacterAttribute!]!
  spoilers: String               # Isolated behind spoiler toggle
  spoilerAttributes: [CharacterAttribute!]!
  voiceActors: [VoiceActorSummary!]!
  sources: [ExternalSource!]!
  appearances(includeNsfw: Boolean = false, first: Int = 20, after: String): CharacterAppearanceConnection
  mangaography: [SourceAppearance!]!
}

type SourceAppearance {
  title: String!
  role: CharacterRole!
}

type Company {
  id: ID!
  name: String!
  description: String
  sources: [ExternalSource!]!
  animeCount: Int!               # Indexed COUNT(*) on anime_company (short TTL / read-time)
  anime(role: CompanyRole, sort: AnimeSort = POPULARITY_DESC, includeNsfw: Boolean = false, first: Int = 20, after: String): AnimeCardConnection
}

# --- Relations, Tabs, Facets, Typeahead & Schedule ---
# GetAnimeDetail returns resolved IDs + unresolved metadata; AnimeCardLoader hydrates cards
# so target card updates invalidate cleanly via each target's own NATS events (R-04).
type AnimeRelation {
  relationType: RelationType!
  target: AnimeRelationTarget!
}

union AnimeRelationTarget = ResolvedAnimeRelation | UnresolvedAnimeRelation

type ResolvedAnimeRelation {
  animeId: ID!
  anime: AnimeCard               # Loaded via AnimeCardLoader (nullable per R-02)
}

type UnresolvedAnimeRelation {
  title: String
  sources: [ExternalSource!]!
}

# Milestone 2 Discovery Home Feed (each shelf resolved independently & nullable per R-02)
type DiscoveryFeed {
  currentlyAiring: [AnimeCard!]
  topRated: [AnimeCard!]
  recentlyAdded: [AnimeCard!]
  hiddenGems: [AnimeCard!]
  recommendedForYou: [PersonalizedShelf!]  # M5 additive (null when logged out)
}

type AnimeCharacterEntry {
  role: CharacterRole!
  character: CharacterCard!
}

type CharacterAppearance {
  role: CharacterRole!
  anime: AnimeCard!
}

type AnimeSuggestion {
  id: ID!
  title: String!
  titleRomaji: String            # Consistent with AnimeCard
  titleJapanese: String
  type: AnimeType!
  year: Int
  coverUrl: String
}

type CompanySuggestion {
  id: ID!
  name: String!
  animeCount: Int!
}

type FacetCount {
  name: String!
  count: Int!
}

type ThemeFacet {
  name: String!
  description: String
  count: Int!
}

type AnimeFilterFacets {
  genres: [FacetCount!]!
  tags: [FacetCount!]!
  themes: [ThemeFacet!]!
  demographics: [FacetCount!]!
  contentWarnings: [FacetCount!]!
  countries: [FacetCount!]!           # ISO 3166-1 alpha-2 codes present in catalogue
  streamingPlatforms: [FacetCount!]!  # Active platforms present in catalogue
  atmosphere: [FacetCount!]!          # M3/M4 approved feel terms
  mood: [FacetCount!]!                # M3/M4 approved feel terms
  minYear: Int
  maxYear: Int
}

type AiringSlot {
  anime: AnimeCard!
  episodeId: ID
  episodeNumber: Int!
  expectedAirAtUtc: DateTime!         # Window capped at <= 14 days in BFF; frontend groups local weekday
}

# --- Shared Filter Inputs (Decision 1.4A: Separate Browse vs. Search, Shared Scalars) ---
# Matching semantics:
#   - Across different fields: always AND.
#   - Single-value enums / entity selectors (types, statuses, ratings, sourceMaterials, seasons,
#     demographics, companyIds, countryOfOrigin, streamingPlatforms): OR (match any selected).
#   - Multi-value taxonomies (genres, tags, themes): AND (must match all selected).
#   - Exclusions (excludeGenres, excludeTags, excludeContentWarnings): NONE (MUST_NOT).
input IntRangeInput { min: Int max: Int }
input FloatRangeInput { min: Float max: Float }

input AnimeBrowseFilterInput {
  types: [AnimeType!]
  statuses: [AnimeStatus!]
  ratings: [AnimeRating!]
  sourceMaterials: [SourceMaterialType!]
  seasons: [AnimeSeason!]
  year: IntRangeInput
  score: FloatRangeInput
  episodeCount: IntRangeInput
  durationSeconds: IntRangeInput
  genres: [String!]
  excludeGenres: [String!]
  tags: [String!]
  excludeTags: [String!]
  themes: [String!]
  demographics: [String!]
  excludeContentWarnings: [String!]
  companyIds: [ID!]
  countryOfOrigin: [String!]     # ISO 3166-1 alpha-2 (e.g. JP, CN, KR)
  streamingPlatforms: [String!]
  includeNsfw: Boolean = false
}

input AnimeSearchFilterInput {
  # Mirrors Qdrant indexed payload fields exactly (Decision 1.4A & 1.4B — zero silent drops)
  types: [AnimeType!]
  statuses: [AnimeStatus!]
  ratings: [AnimeRating!]
  sourceMaterials: [SourceMaterialType!]
  seasons: [AnimeSeason!]
  year: IntRangeInput
  score: FloatRangeInput
  episodeCount: IntRangeInput    # Add integer payload index in Qdrant alongside company_ids/themes
  durationSeconds: IntRangeInput
  genres: [String!]
  excludeGenres: [String!]
  tags: [String!]
  excludeTags: [String!]
  themes: [String!]              # Added in Qdrant payload index (Decision 1.4B)
  demographics: [String!]
  excludeContentWarnings: [String!]
  companyIds: [ID!]              # Added in Qdrant payload index (Decision 1.4B)
  includeNsfw: Boolean = false
}

# --- Relay Forward-Only Connection Pattern (Decision 4.3) ---
type PageInfo {
  hasNextPage: Boolean!
  endCursor: String
}

type AnimeCardEdge { cursor: String! node: AnimeCard! }
type AnimeCardConnection { edges: [AnimeCardEdge!]! pageInfo: PageInfo! }
type EpisodeCardEdge { cursor: String! node: EpisodeCard! }
type EpisodeCardConnection { edges: [EpisodeCardEdge!]! pageInfo: PageInfo! }
type CharacterCardEdge { cursor: String! node: CharacterCard! }
type CharacterCardConnection { edges: [CharacterCardEdge!]! pageInfo: PageInfo! }
type AnimeCharacterEdge { cursor: String! node: AnimeCharacterEntry! }
type AnimeCharacterConnection { edges: [AnimeCharacterEdge!]! pageInfo: PageInfo! }
type CharacterAppearanceEdge { cursor: String! node: CharacterAppearance! }
type CharacterAppearanceConnection { edges: [CharacterAppearanceEdge!]! pageInfo: PageInfo! }

# --- Milestone 2 & 4 Similarity & Knowledge Graph Models (Chunk 2 Part 3) ---
enum SimilarityModality { OVERALL CONTENT VISUAL }
enum SignalDimension { OVERALL STORY THEMES CHARACTERS ATMOSPHERE SETTING VISUALS }

input SimilarityWeightsInput {
  story: Float
  themes: Float
  characters: Float
  atmosphere: Float
  setting: Float
  visuals: Float
}

input SimilarityDirectionsInput {
  darkness: Float                # Lighthearted (-1.0) <-> Dark (+1.0)
  fantastical: Float             # Grounded (-1.0) <-> Fantastical (+1.0)
  pacing: Float                  # Slow-burn (-1.0) <-> Fast-paced (+1.0)
}

type MatchSignal {
  dimension: SignalDimension!
  label: String!                 # Grounded reason (never uncalibrated raw cosine %)
  strength: Float                # Calibrated 0.0 - 1.0 (nullable until calibrated)
}

type SimilarAnimeResult {
  anime: AnimeCard!
  signals: [MatchSignal!]!
}

enum GraphEntityType {
  ANIME CHARACTER COMPANY SOURCE_MATERIAL
  # PERSON added in M4 when P-ECHO-20 ships
}

# Exact parity with the edge types in PostgreSQL's `graph_edge_shape` table (Database Schema.md)
enum GraphEdgeType {
  ADAPTATION ALTERNATIVE_VERSION ALTERNATIVE_SETTING CHARACTER CROSSOVER
  FULL_STORY OTHER PARENT_STORY PREQUEL SAME_FRANCHISE SAME_SETTING
  SEQUEL SIDE_STORY SPIN_OFF SUMMARY
  STUDIO PRODUCER LICENSOR UNKNOWN
  FEATURES APPEARS_IN ADAPTED_FROM WAS_ADAPTED_TO
}

union GraphNode = AnimeCard | CharacterCard | CompanySummary | SourceMaterialSummary

type GraphEdge {
  fromId: ID!
  fromType: GraphEntityType!
  toId: ID!
  toType: GraphEntityType!
  edgeType: GraphEdgeType!
  providerAgreementCount: Int!
}

type GraphNeighborhood {
  nodes: [GraphNode!]!
  edges: [GraphEdge!]!
  truncated: Boolean!            # true if hub node hit `limit` cap
}

type GraphPathHop {
  fromNode: GraphNode!
  edgeType: GraphEdgeType!
  providerAgreementCount: Int!
  toNode: GraphNode!
}

type GraphPath {
  hops: [GraphPathHop!]!
}

type AnimeComparison {
  anime: [AnimeCard!]!           # 2 to 3 compared works
  sharedGenres: [String!]!
  sharedTags: [String!]!
  sharedThemes: [String!]!
  sharedCompanies: [CompanySummary!]!
  sharedCharacters: [CharacterCard!]!
  shortestPaths: [GraphPath!]!
}

# --- Milestone 3 & 4 Unified AI Search Models (Chunk 2 Part 4) ---
enum SearchScope {
  ALL          # Default: AgentService infers intent (Anime, Character, Episode, or mixed)
  ANIME
  CHARACTER
  EPISODE
  # PERSON added in M4 when P-ECHO-20 ships
}

enum DiscoveryIntent {
  EXACT_LOOKUP
  SEMANTIC_DISCOVERY
  RELATION_QUERY
  COMPARISON
  MIXED
}

# Output mirror of AnimeSearchFilterInput (GraphQL forbids returning `input` types)
type IntRange   { min: Int   max: Int }
type FloatRange { min: Float max: Float }

type ExtractedSearchFilter {
  types: [AnimeType!]!
  statuses: [AnimeStatus!]!
  ratings: [AnimeRating!]!
  sourceMaterials: [SourceMaterialType!]!
  seasons: [AnimeSeason!]!
  year: IntRange
  score: FloatRange
  episodeCount: IntRange
  durationSeconds: IntRange
  genres: [String!]!
  excludeGenres: [String!]!
  tags: [String!]!
  excludeTags: [String!]!
  themes: [String!]!
  demographics: [String!]!
  excludeContentWarnings: [String!]!
  companyIds: [ID!]!
  includeNsfw: Boolean!
}

type InterpretedQuery {
  intent: DiscoveryIntent!
  rewrittenQuery: String
  extractedFilter: ExtractedSearchFilter  # Rendered as editable filter chips in UI
}

union AiDiscoveryEntity = AnimeCard | CharacterCard | EpisodeCard
# `| PersonSummary` added in M4

type AiDiscoveryHit {
  entity: AiDiscoveryEntity!
  signals: [MatchSignal!]!
  explanation: String                     # "Why this matches" (nullable; @defer-ready)
  # Full hydrated GraphPath (nodes + typed edges + provider counts) so UI renders an
  # inline visual node-and-edge mini-graph (never plain text!) whenever graph evidence is used.
  relationshipEvidence: GraphPath
}

type AiDiscoveryResponse {
  interpretedQuery: InterpretedQuery!
  hits: [AiDiscoveryHit!]!
}

# --- Milestone 5 User, Watchlist, Sync & Recommendation Models (Chunk 4, Additive) ---
enum WatchStatus      { WATCHING PLAN_TO_WATCH COMPLETED ON_HOLD DROPPED REWATCHING }
enum ChainDirection   { FORWARD BACKWARD BOTH }
enum ExternalProvider { MYANIMELIST ANILIST KITSU }
enum ConflictPolicy   { HIGHER_PROGRESS OVERWRITE SKIP_EXISTING }
enum ImportJobState   { QUEUED RUNNING SUCCEEDED PARTIAL_SUCCESS FAILED }
enum DismissReason    { NOT_INTERESTED ALREADY_WATCHED DISLIKE_GENRE_OR_TROPE TOO_LONG }

type LinkedAccount {
  provider: ExternalProvider!
  externalUsername: String!
  lastSyncedAt: DateTime
  autoSyncEnabled: Boolean!
}

type ViewerPreferences {
  showNsfw: Boolean!
  preferredTitleLanguage: String!         # "ROMAJI" | "ENGLISH" | "JAPANESE"
  allowAiTasteProfile: Boolean!           # Default false; explicit opt-in consent before AI writes Viewer.tasteSummary
  avoidGenres: [String!]!
  avoidTags: [String!]!
  avoidContentWarnings: [String!]!
}

type Viewer {
  id: ID!
  username: String!
  displayName: String
  avatarUrl: String
  tasteSummary: String                    # Private AI-generated & user-editable summary; null unless allowAiTasteProfile=true (purged on revoke)
  linkedAccounts: [LinkedAccount!]!       # Multiple external providers linked to one Echora user
  preferences: ViewerPreferences!
  # Reuses AnimeCardConnection directly (nullable — separate RPC per R-02)
  watchlist(
    status: WatchStatus
    sort: AnimeSort = RECENTLY_ADDED
    first: Int = 20
    after: String
  ): AnimeCardConnection
}

type ViewerAnimeEntry {
  status: WatchStatus!
  score: Float                            # 0.0 - 10.0 canonical scale (null if unrated)
  episodesWatched: Int!
  rewatchCount: Int!
  startedAt: Date
  completedAt: Date
  notes: String
  updatedAt: DateTime!
}

# Stateless ephemeral checklist node for franchiseChainPreview (never persisted as a setting).
# Reuses AnimeCard directly (anime.viewerEntry already shows whether it's on the user's list!).
type FranchiseChainNode {
  anime: AnimeCard!
  hopDepth: Int!                          # 0 = starting anime, 1 = direct sequel/prequel, ...
  edgeType: RelationType
}

input UpsertWatchlistEntryInput {
  animeId: ID!
  status: WatchStatus!
  score: Float                            # Validated 0.0..=10.0
  episodesWatched: Int
  rewatchCount: Int
  startedAt: Date
  completedAt: Date
  notes: String
}

input BulkUpsertWatchlistInput {
  animeIds: [ID!]!                        # Explicit checked IDs from checklist (cap <= 100)
  status: WatchStatus!
  skipExisting: Boolean! = true
}

type BulkUpsertWatchlistResult {
  addedCount: Int!
  updatedCount: Int!
  skippedCount: Int!
}

type ImportJobStatus {
  jobId: ID!
  state: ImportJobState!
  processedCount: Int!
  addedCount: Int!
  updatedCount: Int!
  unmappedCount: Int!
  errorSummary: String
  finishedAt: DateTime
}

type RecommendationItem {
  anime: AnimeCard!                       # Same single AnimeCard reused everywhere
  clusterLabel: String!                   # e.g. "Matches your Contemplative Journey cluster"
  explanation: String                     # Grounded 1-sentence "Why for you" (constrained to shortlist)
  seedAnimeTitles: [String!]!             # e.g. ["Frieren", "Mushishi"]
  signals: [MatchSignal!]!
}

type PersonalizedShelf {
  id: ID!
  title: String!
  items: [RecommendationItem!]!
}
```

#### Companion REST Payloads & Canonical Error Envelopes (Chunk 3)

- **`POST /api/v1/search/visual` (`M1`, `multipart/form-data`, `X-Echora-Client: web`):**
  - Parts: `image` *(JPEG/PNG/WebP `<= 5 MiB`, magic-byte verified, header `<= 4096×4096`)* + optional `payload` JSON `{ "queryText"?: string, "filter"?: AnimeSearchFilterInput, "first"?: 1..=50 }`.
  - `200 OK` (`Cache-Control: no-store`): `{ "items": [AnimeCard] }` *(reuses the exact `AnimeCard` schema; exported via `utoipa` to `contracts/openapi/visual-search.json`)*.
- **`POST /api/v1/library/import` (`M5`, `multipart/form-data`, session cookie + `X-Echora-Client: web`):**
  - Parts: `file` *(MAL `.xml`/`.xml.gz` or JSON export `<= 5 MiB` compressed / `<= 25 MiB` decompressed gzip-bomb cap)* + `payload` JSON `{ "sourceFormat": "MAL_XML" | "ANILIST_JSON" | "ECHORA_JSON", "mode": "DRY_RUN" | "COMMIT", "conflictPolicy": "HIGHER_PROGRESS" | "OVERWRITE" | "SKIP_EXISTING", "idempotencyKey": "<uuid>" }`.
  - `200 OK` on `DRY_RUN`: `{ "preview": { "toAdd", "toUpdate", "conflicts", "unmapped" } }`; `202 Accepted` on `COMMIT`: `{ "jobId", "status": "QUEUED" }` (polled via GraphQL `importJobStatus(jobId)`).
- **`GET /health/live` & `GET /health/ready` (`Cache-Control: no-store`):**
  - `/health/live`: `200 OK` `{ "status": "ok" }` (local state only).
  - `/health/ready`: `200 OK` `{ "status": "ready" }` or `503` only while draining on shutdown (never checks `PostgresService` or other downstreams per `R-01`; downstream health goes strictly to metrics & alerts).
- **Canonical Error Envelope (`ErrorCode`: `BAD_USER_INPUT`, `UNAUTHENTICATED`, `FORBIDDEN`, `RATE_LIMITED`, `UPSTREAM_TIMEOUT`, `SERVICE_UNAVAILABLE`, `FEATURE_UNAVAILABLE`, `PAYLOAD_TOO_LARGE`, `UNSUPPORTED_MEDIA_TYPE`, `INTERNAL_ERROR`):**
  - GraphQL (`HTTP 200`): `errors[].extensions = { code, retryable, field?, suggestedBackoffMs?, requestId }` (`requestId` = trace ID).
  - Pre-GraphQL middleware & Companion REST (`400`/`413`/`415`/`429` + `Retry-After`/`503`/`504`/`500`): `{ "error": { code, message, retryable, field?, suggestedBackoffMs?, requestId } }`.

### 5.2 HTTP Status Codes, Caching Headers & Idempotency Rules

| Endpoint / Scenario | HTTP Status | `Content-Type` | `Cache-Control` | `Vary` | Notes / Extra Headers |
|---|---|---|---|---|---|
| `POST /graphql` (Trusted Documents in prod; normal queries & mutations, including `errors[]`) | `200 OK` | `application/json` | `no-store` *(or `private, no-store` if authenticated; **strictly `no-store` whenever `errors[]` is non-empty**)* | `Accept, Accept-Encoding, Cookie` *(M5)* | Partial responses allowed (`data` + `errors[]`); `X-Request-Id` = trace ID; no `GET /graphql` edge caching at Launch (`R-11`) |
| `POST /api/v1/refresh-hint` | `204 No Content` / `429` | `application/json` | `no-store` | `Origin` | Cross-origin preflight via `Content-Type: application/json` + `X-Echora-Client`, restricted strictly to `https://echora.app` |
| SSR HTML (`web` on `echora.app`) | `200`, `301`/`308` (`AnimeMoved`), `404` (`EntityNotFound`), `503` (+ `Retry-After`) | `text/html` | `private, no-cache` *(or `no-store` on error pages; uncached at Cloudflare at Launch)* | `Accept-Encoding` | Always rendered in safe mode (never varies by cookie; never puts an adult cover in `og:image`; thin post-M1 Episode/Character pages without AI text emit `<meta name="robots" content="noindex">`) |
| Pre-GraphQL Transport / Guard Rejections | `400`, `413`, `415`, `429`, `504` | `application/json` | `no-store` | `Accept` | `429` includes `Retry-After`; body uses canonical `{ "error": { ... } }` |
| `POST /api/v1/search/visual` | `200`, `400`, `413`, `415`, `429`, `503`, `504`, `500` | `application/json` | `no-store` | `Accept` | Same `{ "error": { "code", "message", "retryable", "field?", "requestId" } }` envelope on errors |
| `GET /health/live` / `/health/ready` | `200 OK` / `503 Service Unavailable` | `application/json` | `no-store` | — | Never cached |

- **Idempotency Rules:**
  - **All Read Queries (`POST`/`GET /graphql` queries, `POST /api/v1/search/visual`):** Strictly idempotent and safe to retry automatically on `retryable: true` (`UPSTREAM_TIMEOUT`, `SERVICE_UNAVAILABLE`). Refresh-on-open side effects are coalesced via Redis `SET NX EX 60s` + Temporal `WORKFLOW_ID_REUSE_POLICY_USE_EXISTING`.
  - **Milestone 5 Mutations (`POST /graphql`):** State mutations are naturally idempotent by composite key (`upsertWatchlistEntry(animeId, status, score, progress)` → upsert by `(user_id, anime_id)`) or require an explicit client-generated `idempotencyKey: UUID!` forwarded to `UsersService` for non-idempotent actions (e.g., triggering a MAL/AniList import job).

### 5.3 Downstream gRPC Contract Delta (`protos/` & `crates/echora_protos`)

#### A. `protos/postgres_service/v1/postgres_service.proto` Additions

| Milestone | New RPC | Request → Response Summary | Why Needed / Compatibility Note |
|---|---|---|---|
| **M1** | `GetAnimeDetail` | `string anime_id` → `AnimeDetail` (`REPEATABLE READ` snapshot: work fields, `version`, `next_refresh_at`, companies with `company_id`+roles, source materials with `source_material_id`+relation type, resolved relations `(relation_type, target_anime_id)`, unresolved relations `(relation_type, optional title, sources)`, `partial_sources` `(provider, url, repeated shared_with_anime_ids)`) | **Replaces `GetAnime` for `Query.anime(id)` (`R-04`)**; returns `NOT_FOUND` on deleted/merged works so redirects keep working; leaves `GetAnime` untouched for internal callers; BFF hydrates cards via `AnimeCardLoader` so every card stays fresh via its own NATS events |
| **M1** | `ListAnimeByIds` | `repeated string anime_ids` (max 100) → `repeated AnimeCard items` | Batch hydration for `VectorService`, `AgentService`, `GetAnimeDetail` relations/partial sources, and Graph (omits deleted/invisible IDs) |
| **M1** | `ListCharactersByIds` | `repeated string character_ids` (max 100) → `repeated CharacterCard items` | Batch hydration for character search & Graph |
| **M1** | `ListEpisodesByIds` | `repeated string episode_ids` (max 100) → `repeated EpisodeCard items` | Batch hydration for episode search (includes parent `anime_id` + `anime_title`) |
| **M1** | `ListCompaniesByIds` | `repeated string company_ids` (max 100) → `repeated CompanySummary items` | Batch hydration for studio cards & Graph |
| **M1** | `ListSourceMaterialsByIds` | `repeated string source_material_ids` (max 100) → `repeated SourceMaterialSummary items` | Batch hydration for `source_material` Graph nodes |
| **M1** | `BrowseAnime` | `BrowseAnimeFilter`, `AnimeSort`, `int32 page_size`, `optional string page_token` → `repeated AnimeCardEdge edges`, `optional string next_page_token`, `bool has_next_page` | Keyset-paginated catalogue browse (`PostgresService` owns SQL filter/sort/cursor) |
| **M1** | `ListAnimeEpisodes` | `string anime_id`, `int32 page_size`, `optional string page_token` → `repeated EpisodeCardEdge edges`, `optional string next_page_token`, `bool has_next_page` | **New paginated slim RPC** — leaves existing unpaginated `ListEpisodes(anime_id)` untouched for internal `update_service` / `vector_service` callers *(cross-doc follow-up: update `frontend_plan.md` Phase 1 from "paginate `ListEpisodes`" to `ListAnimeEpisodes`)* |
| **Post-M1** | `GetEpisodeByNumber` | `string anime_id`, `int32 episode_number` → `EpisodeDetail` (with `character_id` on resolved `EpisodeCharacter`) | Unambiguous via unique `(anime_id, episode_number)` index (including specials numbered `0`); planned for standalone episode pages after M1 |
| **M1** | `ListAnimeCharacters` | `string anime_id`, `optional CharacterRole role`, `int32 page_size`, `optional string page_token` → paginated `AnimeCharacterEdge` | `/anime/:id` Characters tab |
| **M1** | `ListCharacterAnime` | `string character_id`, `int32 page_size`, `optional string page_token` → paginated `CharacterAppearanceEdge` | `/character/:id` Appearances tab |
| **M1** | `GetCompany` & `ListCompanyAnime` | `company_id` → `Company`; `company_id`, `optional CompanyRole`, `AnimeSort`, `page_size`, `page_token` → paginated `AnimeCardEdge` | `/company/:id` Studio detail page |
| **M1** | `ListAiringSchedule` | `Timestamp from_utc`, `Timestamp to_utc` → `repeated AiringSlot slots` | `/schedule` UTC window query |
| **M1** | `GetAnimeRedirect` | `string anime_id` → `optional string target_anime_id` *(and later `GetCharacterRedirect` in `P-ECHO-23`)* | Bounded multi-hop `A → B → C` CTE against `anime_visible`; keeps `GetAnime` pure `NOT_FOUND` |
| **M1** | `ListFilterFacets` | empty → genres, tags, themes (+ desc), demographics, content warnings, approved atmosphere/mood, `min_year`/`max_year` with visible counts | Populates `/anime` & `/search` dynamic filter sidebars |
| **M1** | `SuggestAnimeTitles` & `SearchCompanies` | `string query`, `int32 limit` → slim `AnimeSuggestion` / `CompanySuggestion` | Instant keystroke autocomplete (`anime_search_name` B-tree + `pg_trgm` GIN) |
| **M2** | `FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities` | Graph traversal & structural comparison over `graph_edge` returning edge types, direction, and provenance counts | Knowledge Graph explorer & compare views (`P-ECHO-22`) |

#### B. `protos/vector_service/v1/vector_search.proto` & `protos/agent_service/v1/agent_service.proto`
- **`crates/echora_protos/build.rs`:** Add `vector_search.proto` (Milestone 1) and `agent_service.proto` (Milestone 3) to centralized Tonic codegen (currently missing both).
- **`vector_search.proto` (`R-03`, `R-18`, `R-19`):** Milestone 1 migrates `VectorSearchService.Search` to real gRPC statuses (`INVALID_ARGUMENT`, `UNAVAILABLE`, `INTERNAL`) with `google.rpc.ErrorInfo { reason, domain }` and **deletes `SearchResponse.error`** (renumbered without `reserved` pre-production, updating `scripts/populate_vector_observability.py`; follow-up PR converts `vector_admin.proto` + `enrichment_service.proto` and deletes `shared_proto/v1/error.proto`), adds **`optional int32 offset`** (`offset + limit <= 100`, with RRF `prefetch` depth computed from `offset + limit` + unit test in `qdrant_db`), and adds `company_ids` & `themes` payload indexes in `libs/common/src/common/config/qdrant_config.py` (plus `is_nsfw` indexed on episode & character points when those entity consumers ship, updated via Qdrant `set_payload` on flag flips). Milestone 2/4 add additive fields onto `SearchRequest` (`similar_to_entity_id`, `modality`, `named_vector_weights`, `direction_axes`) — keeping all similarity & Movie Tuner scoring strictly inside `VectorService`.
- **`agent_service.proto`:** Milestone 3 adds a single unified **`Discover`** RPC (returning ranked mixed `(entity_type, entity_id)` hits covering Anime, Character, Episode, and later Person — unary initially; server-streaming variant `[Deferred]` for Milestone 3 `@defer` benchmark).

### 5.4 Schema Export, Frontend TypeScript Codegen & CI Drift/Breaking-Change Gates

```mermaid
flowchart LR
    Rust["crates/backend<br/>(async-graphql + utoipa)"] -->|"cargo run --bin export_schema"| SDL["Committed Contracts<br/>contracts/graphql/schema.graphql<br/>contracts/openapi/visual-search.json"]
    SDL -->|"CI drift check:<br/>git diff --exit-code"| CIDrift["Zero Drift Guarantee"]
    SDL -->|"CI breaking check:<br/>graphql-inspector diff vs main"| CIBreak["Zero Accidental Breaking Changes"]
    SDL -->|"@graphql-codegen/cli +<br/>openapi-typescript"| WebTS["Frontend TypeScript<br/>Typed Hooks / Queries / DTOs"]
    Protos["protos/**/*.proto"] -->|"buf breaking vs main +<br/>echora_protos compile"| Rust
```

- **Code-first Rust as single source of truth:** `async-graphql`'s built-in `Schema::sdl()` exports deterministic SDL without running a live server or enabling production introspection. `utoipa` exports the OpenAPI 3.1 spec for `POST /api/v1/search/visual` (`multipart/form-data` + error schema).
- **Frontend consumption (framework-agnostic):** Whether the frontend lives in this monorepo (`web/`) or a separate repo, `@graphql-codegen/cli` reads `schema.graphql` directly (with explicit scalar mappings `DateTime: string`, `Date: string`, `ID: string`) and `openapi-typescript` reads `visual-search.json`.

### 5.5 Phase 5 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 5.1` — Operation Inventory & `partialSources` Canonical Navigation — `[Decided]`

> **Decision (`[Decided]`):** Locked the Milestone 1–5 HTTP route & GraphQL operation inventory in Section 5.1 (including unified `aiSearch`, unified `similarAnime` with optional M4 `weights`/`directions`, `connections(..., limit)`, `HIDDEN_GEMS` sort, and Milestone 5 multi-provider OAuth/unlinked list sync, `franchiseChainPreview` + `bulkUpsertWatchlistEntries`, and pre-computed multi-interest + TypeSafe Jev recommendations). Full `Anime` exposes `sources: [ExternalSource!]!` and `partialSources: [PartialSource!]!` where each `PartialSource` includes `{ provider, url, sharedWithAnime: [AnimeCard!]! }` (avoiding collision with `Anime.relations`, with zero redundant boolean flag).

#### `Decision 5.2` — HTTP Caching Headers, `ETag` (`304`) & Idempotency Rules — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — lock Section 5.2 HTTP status codes, `Cache-Control` + `Vary` headers, and read/mutation idempotency rules, starting **without** custom BFF `ETag` hashing on `GET /graphql` APQ responses (relying on short CDN/browser TTLs, NATS `< 1 s` L1/L2 invalidation, Brotli/Gzip compression, and optional edge CDN auto-ETags). Rejected Option B (BFF-side JSON hashing adds CPU/buffering overhead for minimal bandwidth gain on compressed GraphQL payloads; remains additive later if profiling ever warrants it).

#### `Decision 5.3` — Downstream gRPC Proto Delta (`ListAnimeEpisodes` vs. Modifying `ListEpisodes`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — lock Section 5.3 Milestone 1 downstream proto additions in `postgres_service.proto` (including dedicated paginated slim **`ListAnimeEpisodes(anime_id, page_size, page_token) → EpisodeCardEdge[]`** so existing internal unpaginated `ListEpisodes` stays untouched, and keeping `GetCharacter` + `ListCharacterAnime` / `GetAnime` + `ListAnimeCharacters` / `GetCompany` + `ListCompanyAnime` as separate reusable, independently cacheable RPCs) and add `vector_search.proto` (M1) + `agent_service.proto` (M3) to `crates/echora_protos/build.rs`. Rejected Option B (modifying `ListEpisodes` mixes internal full-entity reads with UI pagination and over-fetches heavy `VisibleEpisode` payloads).

#### `Decision 5.4` — Committed Schema Artifacts Location & CI Breaking-Change Gates — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — export generated frontend contracts to a top-level **`contracts/`** directory (`contracts/graphql/schema.graphql` via `async-graphql`'s `Schema::sdl()` and `contracts/openapi/visual-search.json` via `utoipa`), marked `linguist-generated=true` in `.gitattributes`. Enforce automated CI gates: `export_schema --check` (zero drift), `graphql-inspector diff` against `main` (zero accidental breaking GraphQL changes), and root `buf.yaml` (`buf lint` + `buf breaking` already active on stored protos today, expanding to every other proto message **before** the first production release per `echora_contracts.md`). Frontend consumes committed contracts offline via `@graphql-codegen/cli` (explicit scalar mappings `DateTime`/`Date`/`ID` → `string`) and `openapi-typescript`. Rejected Option B (placing public contracts inside `crates/backend/`). Phase 5 is complete.
>
> **Cross-Cutting Follow-Up (`[Deferred]` — Post-Phase 6 Contract Consolidation RFC):** Today, `.proto` files live in `protos/`, while generated Python stubs are scattered into per-service folders (`scripts/generate-proto.py`) and Pydantic/Rust/Postgres model parity relies on separate drift scripts (`check_postgres_schema.py`). On the Rust side, `crates/backend` strictly consumes the single compiled `crates/echora_protos` crate. A dedicated follow-up RFC after Phase 6 will evaluate unifying repo-wide Protobuf generation and model single-source-of-truth tooling (e.g., `buf.yaml` + `buf generate` into a single shared Python proto package).

---

## Phase 6 — Rust Implementation Blueprint & Resilience Design

**Status:** `[Decided]`

*Verification notes (Phase 6 research & repo workspace audit):*
- **Workspace audit:** Inspected root `Cargo.toml` (Rust Edition `2024`, MSRV `1.92`, resolver `3`, `unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::all + pedantic` under `-D warnings`, `wildcard_enum_match_arm = "deny"`, `unwrap_used`/`expect_used` warnings; existing pinned versions `tokio 1.45`, `tonic 0.14`, `prost 0.14`, `async-nats 0.53`, `temporalio-client 1.3`, `opentelemetry 0.32`, `tracing-opentelemetry 0.33`, `mimalloc 0.1`, `uuid 1.16`), `crates/AGENTS.md` (thin binary over library crate pattern: `postgres_db` + `postgres_service`, `temporal_workflows` + `update_service`; `target-cpu=x86-64-v3`; 500 LOC/file & 50 LOC/function caps), and `crates/common/src/config.rs` (`CommonSettings` env → `.env` → validated defaults).
- **External Rust ecosystem verification (2025–2026):** Verified `axum 0.8` (`axum::serve(...).with_graceful_shutdown(...)`, `/{id}` path syntax, `http 1.0`), `async-graphql 7` + `async-graphql-axum 7` (`dataloader`, `tracing`, `apollo_persisted_queries`), `tower 0.5` + `tower-http 0.6`, `tower_governor 0.8` (Axum 0.8 / Tower 0.5 compatible GCRA), `moka 0.12` (`future` single-flight), `fred` vs. `redis-rs` (`ConnectionManager`) for Tokio + Cluster + built-in tracing/metrics, `imagesize` (zero-allocation header-only width/height parsing to prevent decompression bombs), `tokio_util::sync::CancellationToken` + `TaskTracker`, and Tonic 0.14 resilience watchouts (including wrapping `.ready().await` inside explicit timeouts and retrying idempotent reads cleanly inside typed gRPC adapters since `http::Request` is not `Clone`).

### 6.1 Cargo Workspace & Module Architecture

Mirroring `postgres_db` + `postgres_service` and `temporal_workflows` + `update_service` (`crates/AGENTS.md`), split Backend into a pure library crate (**`crates/backend_core`**) and a thin executable binary (**`crates/backend`**) so every file stays well under the 500 LOC cap (`docs/CODING_STYLE.md`) and unit/GraphQL tests run without spinning up sockets:

```text
crates/
├── backend_core/                      # Library crate (zero process env reads, 100% testable)
│   ├── src/
│   │   ├── lib.rs
│   │   ├── settings.rs                # BackendSettings structs + pure parse/validate helpers
│   │   ├── error.rs                   # Canonical AppError, ErrorCode, tonic::Status -> ErrorExtensions
│   │   ├── ports/                     # Narrow async traits (Hexagonal Architecture, Section 1.5)
│   │   │   ├── mod.rs
│   │   │   ├── catalogue.rs           # CatalogueReadPort (Get*, Browse*, List*ByIds, Redirect, Facets, Typeahead)
│   │   │   ├── search.rs              # VectorSearchPort (and later AgentDiscoveryPort)
│   │   │   ├── cache.rs               # EntityCachePort (L1 moka + L2 Redis + stale-on-error envelope)
│   │   │   └── refresh.rs             # RefreshTriggerPort (Temporal user-refresh dispatch)
│   │   ├── use_cases/                 # Shared orchestration (reused by GraphQL & companion HTTP routes!)
│   │   │   ├── mod.rs
│   │   │   ├── anime_detail.rs        # Cache waterfall + GetAnime/GetAnimeRedirect + 4-stage refresh gate
│   │   │   ├── anime_search.rs        # Shared text/visual/multimodal Vector -> AnimeCardLoader hydration
│   │   │   ├── visual_validation.rs   # 5 MiB cap + magic bytes + imagesize (<= 4096x4096) check
│   │   │   └── refresh_gate.rs        # Bot skip -> due check -> Redis 60s lock -> per-min cap -> semaphore
│   │   ├── models/                    # Public View Models (exempt from 500 LOC cap per CODING_STYLE.md)
│   │   │   ├── mod.rs                 # Anime, AnimeCard, Episode, EpisodeCard, Character, PartialSource, ...
│   │   │   ├── filters.rs             # AnimeBrowseFilterInput, AnimeSearchFilterInput, IntRangeInput, ...
│   │   │   └── mappers/               # Exhaustive prost -> View Model pure ACL mapping functions
│   │   ├── graphql/                   # async-graphql Schema, QueryRoot, DataLoaders, complexity weights
│   │   │   ├── mod.rs                 # build_graphql_schema(...) + Schema::sdl() helper
│   │   │   ├── context.rs             # Per-request RequestContext (fresh DataLoaders, BotFlag, UserContext)
│   │   │   ├── loaders.rs             # AnimeCardLoader, CharacterCardLoader, EpisodeCardLoader, CompanyLoader, ...
│   │   │   └── resolvers/             # Split by domain: anime.rs, browse.rs, search.rs, schedule.rs, facets.rs
│   │   └── adapters/                  # Concrete infrastructure implementations of ports/
│   │       ├── mod.rs
│   │       ├── grpc/                  # Tonic channels, W3C traceparent interceptor, timeout/retry/circuit breaker
│   │       ├── cache/                 # L1 moka + L2 Redis (DB 3) + NATS ephemeral JetStream invalidator
│   │       └── temporal.rs            # Bounded semaphore background Refresh*Workflow starter
│   └── tests/                         # GraphQL execution + DataLoader batching + fake-port tests
└── backend/                           # Thin binary crate (wiring, Axum router, Tower onion, lifecycle)
    └── src/
        ├── main.rs                    # MiMalloc global allocator, CommonSettings + BackendSettings, OTel, serve
        ├── router.rs                  # Axum Router (/graphql POST+GET, /api/v1/search/visual, /health/*)
        ├── middleware.rs              # Tower onion (Trace -> CORS -> TrustedIP/Bot + Governor -> Timeout -> Limits -> Compress)
        ├── handlers/                  # Thin HTTP handlers (graphql.rs, visual_search.rs, health.rs)
        └── bin/
            └── export_schema.rs       # Deterministic offline exporter -> contracts/graphql/ & contracts/openapi/
```

### 6.2 Crate Selection & Dependency Mapping

Every workspace dependency is pinned in root `[workspace.dependencies]` (`default-features = false` with minimal explicit features, matching `Cargo.toml` style):

| Capability | Crate & Version | Already in Workspace? | Rationale / Features |
|---|---|---|---|
| **Async Runtime & Allocator** | `tokio 1.45`, `mimalloc 0.1`, `tokio-util 0.7` | `tokio`, `mimalloc` Yes (`tokio-util` new) | Matches `postgres_service`/`update_service`; `CancellationToken` + `TaskTracker` for unified shutdown |
| **HTTP Server & Middleware** | `axum 0.8` (`multipart`), `tower 0.5`, `tower-http 0.6` (`trace`, `cors`, `timeout`, `compression-gzip`, `compression-br`, `limit`) | New | Hyper 1 / `http 1.0`, native `axum::serve(...).with_graceful_shutdown(...)`, zero-copy streaming multipart |
| **GraphQL Engine & APQ** | `async-graphql 7` (`chrono`, `uuid`, `dataloader`, `tracing`, `apollo_persisted_queries`), `async-graphql-axum 7` | New | Built-in `DataLoader`, depth/complexity/directive guards, `Schema::sdl()`, APQ `GET`, and `tracing` feature (zero OTel crate skew) |
| **Tier 2 Rate Limiting** | `tower_governor 0.8` | New | Lock-free in-memory GCRA compatible with Axum 0.8 / Tower 0.5; custom trusted-proxy IP key extractor |
| **L1 In-Process Cache** | `moka 0.12` (`future`) | New | Bounded TinyLFU async cache with built-in single-flight (`try_get_with`) preventing stampedes |
| **L2 Shared Valkey Cache (Deferred at Launch)** | **`redis 1.0+` (`redis-rs` + `ConnectionManager`)** *(deferred behind `CacheStore` trait; not in M1 `crates/backend`)* | Deferred | Added only at Growth when replicas pass `~4` or PG CPU hits §13.3 (`backend:` key prefix; refresh deduplication lives in `update_service`, not BFF Redis) |
| **Image Header Validation** | `imagesize 0.13` *(or `infer` + `imagesize`)* | New | Reads magic bytes + width×height from header bytes only (`<= 4096×4096`) in microseconds with **zero** bitmap decompression |
| **Companion OpenAPI Spec** | `utoipa 5` | New | Compile-time OpenAPI 3.1 JSON export for `POST /api/v1/search/visual` (and future M5 `/api/v1/library/import`) |
| **gRPC & OTel (Zero Redis, NATS, or Temporal SDK in M1 BFF)** | `tonic 0.14`, `echora_protos`, `common`, `echora_domain`, `opentelemetry 0.32`, `opentelemetry-http 0.32`, `tracing-opentelemetry 0.33` | All Yes (except `opentelemetry-http 0.32`) | Reuses workspace libraries & pinned OTel/Tonic versions; `crates/backend` talks to `UpdateService` over Tonic gRPC instead of importing `temporalio-client` |

### 6.3 Resilience, Concurrency & Graceful Shutdown Architecture

```mermaid
flowchart LR
    subgraph ClientCall["Typed gRPC Adapter (per downstream service)"]
        CB["Circuit Breaker<br/>(Closed / Open / Half-Open)<br/>Fails fast in < 1 ms when open"]
        Retry["Idempotent Read Retry<br/>(Max 1 retry + 20-50 ms jitter<br/>ONLY on UNAVAILABLE / GOAWAY)"]
        TO["Hard tokio::time::timeout<br/>(Wraps .ready().await + RPC;<br/>prevents Tonic .ready() hang)"]
        Trace["W3C traceparent<br/>Client Interceptor"]
        Chan["Tonic HTTP/2 Channel<br/>(connect_lazy, tcp_nodelay,<br/>keepalive 30s, gzip, mTLS)"]
        CB --> Retry --> TO --> Trace --> Chan
    end
```

#### Per-Downstream Timeout, Retry & Circuit Breaker Budgets

| Downstream Call | Hard Timeout (incl. `.ready()`) | Safe Retry Policy | Circuit Breaker Trigger & Recovery |
|---|---|---|---|
| **`PostgresService` — Detail / Redirect / Typeahead** | `250 ms` | **1 retry** (+ 20–40 ms jitter) on `UNAVAILABLE` / H2 reset only | Open 10 s after 5 consecutive transport failures (or >50% over 20 calls); half-open probes 1 call; cached reads serve L2 stale-on-error |
| **`PostgresService` — Browse / List / Facets** | `500 ms` | **1 retry** (+ 20–50 ms jitter) on `UNAVAILABLE` only | Same channel breaker |
| **`PostgresService` — Knowledge Graph (M2)** | `2,200 ms` *(above Postgres 2 s statement timeout)* | **0 retries** *(avoid doubling expensive graph walks)* | Same channel breaker |
| **`VectorService` — Text / Similarity** | `600 ms` | **1 retry** on `UNAVAILABLE` only (never on `DEADLINE_EXCEEDED`) | Dedicated `VectorService` breaker (open 15 s → fails fast so `/anime/:id` doesn't stall waiting for `similarAnime`) |
| **`VectorService` — Visual / Image** | `1,200 ms` | **0 retries** *(avoid re-sending 5 MiB multipart image)* | Shares `VectorService` breaker |
| **`AgentService` — `aiSearch` (M3)** | `5,000 ms` | **0 retries** *(LLM latency too high)* | Dedicated `AgentService` breaker (open 20 s) |
| **Redis (L2 Cache & Tier 3 Locks/Quotas)** | `50 ms` | **0 retries** *(fail-open immediately!)* | Dedicated Redis breaker (open 10 s → bypasses to Postgres/local caps cleanly) |
| **`UpdateService` — `RequestRefresh` (`:8006`)** | `500 ms` inside **bounded `Semaphore(32)`** background task | **0 retries** *(best-effort SWR)* | Drops silently with metric if semaphore saturated or `update_service` unreachable |

#### Unified Graceful Shutdown Sequence (`SIGINT` / `SIGTERM`)
1. **Signal received** (`tokio::signal::ctrl_c()` or Unix `SIGTERM`).
2. **Flip readiness flag (`AtomicBool`) to `false`** → `GET /health/ready` immediately returns `503` so Ingress/load balancer drains traffic off this replica (optional configurable `BACKEND_SHUTDOWN_DRAIN_DELAY_MS` for K8s endpoint propagation).
3. **HTTP Server Drain:** `axum::serve(listener, app).with_graceful_shutdown(...)` stops accepting new connections and waits up to `BACKEND_SHUTDOWN_TIMEOUT_SECS` (default `15 s`) for in-flight HTTP requests to finish.
4. **Background Task Drain:** Cancel master `CancellationToken` → stops the NATS JetStream cache-invalidation consumer cleanly and awaits in-flight bounded Temporal refresh tasks via `TaskTracker::close()` + `wait()` (with timeout cap).
5. **Telemetry Flush:** Call `telemetry.shutdown()` to flush final OpenTelemetry traces/metrics before exit.

### 6.4 Configuration Schema (`BackendSettings`)

Follows `crates/common/src/config.rs` (`CommonSettings` env → `.env` → validated defaults; fail-fast on startup; `crates/backend_core` never reads `std::env` directly):

| Setting Group | Environment Variables (Defaults) | Notes |
|---|---|---|
| **Server** | `BACKEND_HOST` (`0.0.0.0`), `BACKEND_PORT` (`8000`), `BACKEND_GLOBAL_TIMEOUT_MS` (`15000`), `BACKEND_SHUTDOWN_TIMEOUT_SECS` (`15`) | Port `8000` avoids dev collisions (`8001` vector, `8002` enrichment, `8003` review_page, `8004` postgres, `8005` agent) |
| **Downstream Endpoints** | `POSTGRES_SERVICE_URL` (`http://localhost:8004`), `VECTOR_SERVICE_URL` (`http://localhost:8001`), `UPDATE_SERVICE_URL` (`http://localhost:8006`), `AGENT_SERVICE_URL` (`http://localhost:8005`), `USERS_SERVICE_URL` (optional) | Validated URLs; optional TLS cert paths (`GRPC_TLS_CA_PATH`, `GRPC_TLS_CERT_PATH`, `GRPC_TLS_KEY_PATH`) for shared envs. **Zero `REDIS_URL`, zero `NATS_URL`, and zero `TEMPORAL_ADDRESS` in Milestone 1** (`R-16`). |
| **Caching** | `BACKEND_L1_MAX_BYTES` (`536870912` = `512 MiB`), `BACKEND_ENTITY_FRESH_TTL_SECS` (`30` if edge cached / `60` if edge off), `BACKEND_ENTITY_STALE_TTL_SECS` (`3600`), `BACKEND_FACETS_TTL_SECS` (`900`) | Byte-budgeted in-process `moka` cache (`weigher`) + per-key single-flight stale-refresh guard + `1 h` bounded stale-on-error |
| **Rate Limits & Refresh** | `BACKEND_RATE_LIMIT_RPS` (`30`), `BACKEND_RATE_LIMIT_BURST` (`60`), `BACKEND_REFRESH_CONCURRENCY` (`32`), `BACKEND_REFRESH_PER_VISITOR_COOLDOWN_SECS` (`300` = `1 / 5 min`), `BACKEND_VISUAL_SEARCH_RPM_PER_IP` (`15`) | Per-replica in-memory GCRA + bounded refresh semaphore; global `UPDATE_MAX_USER_REFRESHES_PER_MINUTE=3` & `UPDATE_USER_REFRESH_DEDUPE_SECS=900` live in **`crates/update_service`** (`R-05`, `R-16`) |
| **Security & Edge** | `BACKEND_CORS_ALLOWED_ORIGINS` (explicit CSV), `BACKEND_TRUSTED_PROXY_CIDRS`, `BACKEND_BOT_HEADER_NAME`, `BACKEND_DISABLE_INTROSPECTION` (auto `true` when `ENVIRONMENT=production`) | Never accepts wildcard `*` with credentials |
| **Temporary Rollout Toggles** | `BACKEND_ENABLE_REFRESH_ON_OPEN` (`true`), `BACKEND_ENABLE_GRAPH_QUERIES` (`false`), `BACKEND_ENABLE_AI_SEARCH` (`false`), `BACKEND_ENABLE_USER_LIBRARY` (`false`) | Deleted per Zero Legacy policy once each downstream milestone ships permanently |

### 6.5 Four-Layer Testing Strategy (Aligned with `AGENTS.md` & `crates/AGENTS.md`)

1. **Layer 1 — Pure Unit Tests (`#[cfg(test)]` in `backend_core`, zero infra):**
   - Exhaustive `echora_protos` → View Model ACL mappers (verifying proto maps sort deterministically, operational fields stay hidden, AI-only fields stay nullable, spoilers stay isolated).
   - `tonic::Status` / `ErrorDetails` → `AppError` → `ErrorExtensions` mapping (verifying zero raw SQL/host/stack leakage on `INTERNAL_ERROR`).
   - Visual upload validator (`5 MiB` cap, JPEG/PNG/WebP magic bytes, spoofed extension rejection, decompression bomb `> 4096×4096` rejection via `imagesize`).
   - 4-stage refresh-on-open gate (bot skip, fresh skip, dedupe hit skip, rate-cap skip, due trigger) & `BackendSettings` parsing.
2. **Layer 2 — GraphQL, `DataLoader` & HTTP Router Tests (`crates/backend_core/tests/` & `crates/backend/tests/`, synthetic in-memory port fakes):**
   - **`crates/backend_core/tests/`:** Execute real GraphQL operations against the built `async-graphql::Schema` with synthetic in-memory port fakes:
     - **N+1 regression test:** Assert `search` / `connections` returning 20 items triggers **exactly 1** `ListAnimeByIds` batch call.
     - **Redirect union test:** `anime(old_id)` returns `AnimeMoved { targetAnimeId }` without triggering refresh-on-open.
     - **Partial-failure isolation test (`R-02`):** Assert **every** separately loaded field (`anime`, `browseAnime` aliased shelves, `search`, `airingSchedule`, `Anime.episodes`, `Anime.characters`, `ResolvedAnimeRelation.anime`, `PartialSource.sharedWithAnime`, `similarAnime`) degrades independently to `null` + typed `errors[].extensions.code` + `Cache-Control: no-store` without null-bubbling its parent or sibling shelves.
     - **Security & Trusted Document guard tests:** Depth `> 8`, complexity `> 500`, directives `> 5`, `first > 50`, batch array requests, **sending an unlisted raw `query` alongside its valid SHA-256 hash in production (`R-11` bypass test)**, and CI validation of every real query in `persisted-documents.json` (`R-15`) all pass cleanly.
   - **`crates/backend/tests/`:** HTTP router integration tests (`tower::ServiceExt::oneshot`) exercising `POST /graphql` (Trusted Documents), `POST /api/v1/refresh-hint` (CORS + per-visitor cap), `POST /api/v1/search/visual`, `GET /health/live`, `GET /health/ready`, internal SSR port `:8007` vs. public `:8000` header-trust isolation (`R-22`), `Cache-Control`/`Vary` headers, and pre-GraphQL `413`/`415`/`429`.
3. **Layer 3 — Contract & CI Drift Tests:**
   - `cargo run -p backend --bin export_schema -- --check` ensures `contracts/graphql/schema.graphql` and `contracts/openapi/visual-search.json` match code identically.
   - `graphql-inspector diff` and `buf breaking` in CI prevent accidental breaking changes; `SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings` enforces zero lint/doc warnings.
4. **Layer 4 — Mocked gRPC + Real Redis/NATS Integration Tests (`crates/backend_core/tests/`, `#[ignore]` / dedicated infra):**
   - In-process Tonic mock servers (`127.0.0.1:0`) verify real HTTP/2 timeouts, `.ready()` hang protection, 1-retry with jitter on `UNAVAILABLE`, circuit breaker open/half-open transitions, and W3C `traceparent` header propagation (`GAP-10`).
   - Dedicated Redis test DB (`16–31`) + dedicated test NATS (`NATS_TEST_URL=nats://127.0.0.1:4223`, never dev broker!) verify L1/L2 `< 1 s` cache invalidation, `anime.deleted` hard eviction, bounded stale-on-error fallback, and L1 flush on NATS reconnect.

### 6.6 Phase 6 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 6.1` — Workspace Crate Split (`crates/backend_core` + `crates/backend`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — split into **`crates/backend_core`** (pure library crate: ports, ACL mappers, View Models, GraphQL schema/`DataLoader`s, shared search/detail use cases, cache/NATS invalidator, Tonic/Redis/Temporal adapters — zero `std::env` reads) and **`crates/backend`** (thin HTTP binary: `MiMalloc`, env loading, `common::init_telemetry`, Axum `Router` + Tower middleware onion, graceful shutdown, and `export_schema` bin). Mirrors `postgres_db` + `postgres_service` and `temporal_workflows` + `update_service` (`crates/AGENTS.md`) and keeps files well under the 500 LOC limit. Rejected Option B (single crate blends binary/CLI startup concerns with core testable library code).

#### `Decision 6.2` — Crate Stack & Redis Client (`redis 1.0+` vs. `fred`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Approved Section 6.2 crate stack (`axum 0.8`, `async-graphql 7` + `async-graphql-axum 7`, `tower 0.5`, `tower-http 0.6`, `tower_governor 0.8`, `moka 0.12`, `imagesize`, `utoipa 5`, `tokio-util 0.7`, official first-party lockstep `opentelemetry-http 0.32`, plus all existing pinned workspace deps) with **Option A: `redis 1.0+` (`redis-rs` with `tokio-comp`, `connection-manager`)** wrapped behind `EntityCachePort` with our own `#[tracing::instrument]` spans and cache metrics. Rejected Option B (`fred 10.1.0` — last updated Feb 2025, ~1.5+ years of single-maintainer inactivity).

#### `Decision 6.3` — Resilience Stack (Deadlines, 1-Retry Policy, Circuit Breakers & Graceful Shutdown) — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 6.3 resilience blueprint — hard `tokio::time::timeout` wrapping `.ready().await` + RPC per downstream budget, max-1-retry with 20–50 ms jitter strictly for idempotent reads on transient `UNAVAILABLE`/HTTP2 reset (never on timeouts or mutations), independent per-service circuit breakers (`PostgresService`, `VectorService`, `AgentService`, `Redis`) failing fast in `< 1 ms` with automatic fallback, bounded `Semaphore(32)` for background Temporal refresh starts, HTTP/2 keepalive/gzip/mTLS channel hygiene, and the 5-step `CancellationToken` + `TaskTracker` graceful shutdown sequence. Expandable as downstream services come online.

#### `Decision 6.4` — `BackendSettings` Configuration & 4-Layer Testing Strategy — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 6.4 `BackendSettings` (default port `8000`, Redis DB `3`, configurable Tier 2 `tower_governor` RPS/burst & Tier 3 Redis visual/refresh quotas as tunable starting baselines, explicit CORS/proxy/bot settings, and temporary rollout feature flags deleted per Zero Legacy policy once downstream services ship) and Section 6.5 four-layer testing strategy following standard Cargo & Echora workspace conventions (`#[cfg(test)]` inline unit tests in `backend_core/src/`, library/GraphQL/mocked-gRPC/Redis/NATS integration tests in `crates/backend_core/tests/`, and Axum router `oneshot` tests in `crates/backend/tests/`). Phase 6 and the full Backend Service architectural specification are complete.

---

## Phase 7 — Capacity Estimation, Traffic Modeling & Infrastructure Sizing

**Status:** `[Decided]`

*Verification notes (Phase 7 research & hardware-independent baseline):*
- **Hardware-independent dataset & recall facts (`docs/vector_service_capacity_plan.md`, `docs/postgres_service_benchmark_plan.md`):** Real catalogue counts (`~40.3k` anime, `~192k` provider pages, `~480k–514k` episodes, `~770k` characters → **`~1.32M` Qdrant points**, `~450k` relations; weekly background sweep = only `~0.06 anime/s`) and algorithmic accuracy math (Scalar Int8 + 4× oversampling rescoring achieves `0.958` hybrid recall vs. exact search). **Explicitly excludes local laptop throughput measurements** (`RTX 4070 Laptop` / `Ryzen laptop`) from production sizing—all server throughput baselines below use **cloud/datacenter hardware profiles** and must be calibrated with open-model k6 tests directly on the target European cloud VMs before launch.
- **External 2025–2026 server-grade sizing formulas & profiles:** Verified Qdrant RAM/quantization formulas (`Float32` vs. `Scalar Int8` 4× reduction + NVMe originals for rescoring), PostgreSQL connection pool law (`(CPU Cores × 2–4)` behind PgBouncer `pool_mode = transaction` with `max_prepared_statements`), and datacenter GPU VRAM/throughput profiles (`BGE-M3` ~1.5 GB FP16 + `OpenCLIP ViT-L-14` ~1.5 GB FP16: NVIDIA L4 24 GB ~400–900 text QPS / ~80–150 image QPS; L40S 48 GB ~1,000–3,000+ text QPS / ~200–500 image QPS; vs. `vLLM` KV-cache memory).

### 7.1 Traffic, QPS & Spike Modeling (Launch → Growth → Scale)

> **Authoritative Launch Baseline (Provisional):** This section (`1k–10k DAU`, `~2.3 req/s` avg, `~23 req/s` 10× spike) is the **sole** launch capacity baseline across Echora, superseding the outdated figures in `docs/product_requirement_docs.md` and `docs/vector_service_capacity_plan.md`. All numbers remain **provisional assumptions** until validated by open-model `k6` load testing on target OVHcloud hardware before launch.

**Assumptions (explicit & tunable):**
- **Session volume:** `20 API requests / DAU / day` (45% detail/browse/schedule/facets, 25% typeahead keystrokes, 15% traditional hybrid/similar search, 5% Knowledge Graph, 5% AI/visual search, 5% M5 watchlist reads/writes → **~95:5 Read:Write ratio**).
- **Peak multipliers:** **5×** daily evening peak; **10×** seasonal premiere / Sunday simulcast episode-drop burst.
- **Cache absorption:** CDN + L1 `moka` + L2 Redis absorb **~75–85%** of detail/browse/facet/schedule reads and **~60–70%** of hot-prefix typeahead reads before reaching `PostgresService`.

| Metric | Launch (`1k–10k DAU`, modeled at `10k`) | Growth (`100k DAU`) | Scale Horizon (`1M DAU`, modular check) |
|---|---|---|---|
| **Daily API Requests** | `200,000 / day` | `2,000,000 / day` | `20,000,000 / day` |
| **Average QPS** | `~2.3 req/s` | `~23 req/s` | `~230 req/s` |
| **Daily Peak QPS (5×)** | `~12 req/s` | `~115 req/s` | `~1,150 req/s` |
| **Premiere Spike QPS (10×)** | **`~23 req/s`** | **`~230 req/s`** | **`~2,300 req/s`** |
| **Origin `PostgresService` Reads @ 10× Spike** | `~5–6 req/s` | `~45–55 req/s` | `~350–450 req/s` *(add 1–2 read replicas)* |
| **`VectorService` Hybrid/Similar @ 10× Spike** | **`~3.5 req/s`** *(modest server CPU or tiny shared GPU)* | **`~35 req/s`** *(1× datacenter L4 handles ~400–900 text QPS)* | `~350 req/s` *(1–2× L4 / L40S GPU nodes)* |
| **Visual Search (`OpenCLIP`) @ 10× Spike** | `< 0.5 req/s` | `~2–5 req/s` | `~25–40 req/s` |
| **`AgentService` (`aiSearch`, M3) @ 10× Spike** | `~1 req/s` | `~10 req/s` | `~80–100 req/s` |
| **M5 Watchlist Writes (`UsersService`) @ 10×** | `~1 req/s` | `~12 req/s` | `~115 req/s` |

### 7.2 Network Bandwidth & Payload Sizing (Why Images Dominate Egress)

| Traffic Class | Avg Compressed Payload | Launch (`10k DAU`) | Growth (`100k DAU`) | Scale (`1M DAU`) |
|---|---|---|---|---|
| **GraphQL JSON API (Brotli/Gzip)** | `~5 KB` avg (`0.8 KB` typeahead, `4–6 KB` browse/detail) | `~1 GB/day` (`~30 GB/mo`) | `~10 GB/day` (`~300 GB/mo`, `~1.2 MB/s` @ 10×) | `~100 GB/day` (`~3 TB/mo`, `~12 MB/s` @ 10×) |
| **Visual Search Ingress** | `~200 KB` client-downscaled WebP/JPEG | `< 0.2 GB/day` | `~2 GB/day` | `~20 GB/day` |
| **Anime Cover / Poster / Banner Images** *(~15–20 thumbnails/page @ `~30–40 KB` WebP/AVIF, 60% browser cache hit)* | `~600 KB` uncached page view | **`~20 GB/day` (`~600 GB/mo`)** | **`~200 GB/day` (`~6 TB/mo`)** | **`~2 TB/day` (`~60 TB/mo`)** |

> **Critical Architectural Insight:** Anime media images consume **~20× more egress bandwidth than the entire GraphQL API**. This math directly drives **Phase 8** (zero-egress object storage + CDN image proxy rather than paying hyperscaler S3/CloudFront egress rates or hotlinking external providers!).

### 7.3 Memory, Storage & Connection Pool Sizing Across All Datastores

#### A. Qdrant (`1.32M` Points: `40k` Anime + `514k` Episodes + `770k` Characters)

| Vector Component | Points × Dim | Full Float32 RAM | **Selected: Pure `Float16` in RAM** | Scalar Int8 RAM *(NVMe Rescore)* |
|---|---|---|---|---|
| **`text_vector` (BGE-M3 dense)** | `1.32M × 1024d` | `5.41 GB` | **`2.70 GB`** | `1.35 GB` |
| **`image_vector` (OpenCLIP)** | `810k × 768d` | `2.49 GB` | **`1.24 GB`** | `0.62 GB` |
| **M4 Named Sub-Vectors (`story`/`themes`/`char`/`atmos`/`setting`)** | `40k × 5 × 1024d` | `0.82 GB` | **`0.41 GB`** | `0.20 GB` |
| **HNSW Graph (`m=64` on text, `m=16` on others) + ID Tracker** | `1.32M` | `~0.95 GB` | **`~0.95 GB`** | `~0.95 GB` |
| **Sparse `text_sparse_vector` + Payload Indexes (`company_ids`, `themes`, `episode_count`, ...)** | `1.32M` | `~1.20 GB` | **`~1.20 GB`** | `~1.20 GB` |
| **Total Raw → Recommended RAM (+30% headroom)** | — | `10.9 GB` → `14–16 GB` | **`6.5 GB` → `8–10 GB RAM`** *(~8–10 GB disk)* | `4.3 GB` → `6–8 GB` *(~15 GB NVMe)* |

#### B. PostgreSQL, Redis, `moka`, NATS & Temporal Sizing

| Component | Storage Footprint | Target RAM Budget | Connection / Concurrency Sizing |
|---|---|---|---|
| **Catalogue PostgreSQL *(19 if OVHcloud offers it at launch; else 18)*** | **Launch (`40k` anime):** `~10 GB` avg → **`~25 GB` max** *(only `~4.6–11 GB` hot!)*<br/>**5-Year (`55k` anime):** `~15 GB` avg → **`~36 GB` max**<br/>**Provisioned NVMe:** `80–160 GB` (Launch) → `160–320 GB` (Growth) *(see 7.3C below!)* | **Launch:** `7–8 GB` (`db1-7` — entire hot catalogue fits in RAM!)<br/>**Growth:** `15–16 GB` (`db1-15`) | **PgBouncer (`pool_mode = transaction`, `max_prepared_statements > 0`)**:<br/>• 4 vCPU → `default_pool_size = 12–16` (`max_connections = 40`)<br/>• 8 vCPU → `default_pool_size = 24–32` (`max_connections = 60`)<br/>• Per `postgres_service` replica: `sqlx max_connections(15–20)` |
| **Users PostgreSQL (M5)** | `10k` users: `0.6 → 2.5 GB` · `100k`: `6 → 25 GB` · `1M`: `60 → 250 GB` *(starts as separate logical `users_db` on same PG cluster at Launch; splits physically at Growth!)* | Shared on same PG cluster at Launch (`CA$0` extra!) → dedicated `7–15 GB` cluster at Growth | Separate locked-down DB role + separate PgBouncer pool so user writes never contend with catalogue reads |
| **Valkey L2 Cache (Deferred at Launch)** | Not deployed for `crates/backend` in Milestone 1 *(added only when replicas pass `~4` or Postgres CPU crosses §13.3)* | When added: `~2 GB` (`maxmemory-policy allkeys-lru`); note `enrichment`/`vector`/`agent` keep their own separate Redis/Valkey instance | Multiplexed `redis 1.0+ ConnectionManager` when enabled |
| **`crates/backend` (Rust + L1 `moka`)** | Stateless (`0` disk) | Byte-budgeted L1 `moka` (`512 MiB` cap covering the `~320 MB` hot catalogue + headroom) + Rust RSS (`mimalloc`) → **pod memory limit `768 MiB` / replica** | Launch: `2` replicas (HA, `1–2 vCPU` each); Growth: `2–4` replicas (`2 vCPU` each) |
| **NATS JetStream (`ANIME_EVENTS`)** | Thin notices, `7–14 day` retention → `< 1 GB` | `512 MB – 1 GB` | Launch: `1` server with persistent volume (`NATS_STREAM_REPLICAS=1`); upgrade to 3-node `R3` once `>= 3` independent CPU nodes exist |
| **Temporal History & Visibility DB** | 7-day closed-workflow retention → `~5–15 GB` (`40–50 GiB` PVC) | `2–4 GB` RAM (dedicated **in-cluster PostgreSQL 16** StatefulSet; `numHistoryShards = 512` locked at init; tuned aggressive autovacuum) | Strictly isolated from Catalogue PG; `UpdateService.RequestRefresh` (`:8006`) owns refresh admission (`R-16`) |

#### C. Bottom-Up PostgreSQL Storage Estimation (Physical Formula + Real Redis Calibration)

- **PostgreSQL Physical Row & Page Formula (Verified against `crates/postgres_db/migrations/` 5NF schema):**
  - `TupleSize = MAXALIGN(23 B HeapTupleHeader + ceil(cols/8) null bitmap + payload + 8-byte alignment padding)`
  - `Rows/Page = floor(((8192 - 24) * fillfactor) / (TupleSize + 4))`, `HeapBytes = ceil(N / Rows/Page) * 8192`
  - **B-Tree Indexes:** Time-ordered **`uuidv7()`** PKs pack near `~90%` density; secondary indexes (`anime_id`, `user_id`, etc.) operate around `~67%–75%` density (`~1.35–1.5×` raw key width + `16 B` overhead/row).
  - **TOAST `EXTERNAL` (`provider_page_response.body`):** Values `> ~2 KB` split into ~2 KB (`1,996 B`) TOAST chunks with `(chunk_id, chunk_seq)` B-tree index overhead (~3% + ~1 KB avg tail waste).
  - **Bloat & Provisioning Multiplier:** Apply **`1.3×`** MVCC/index bloat on clean `Heap + Indexes + TOAST`, and provision **`~2×` max upper bound** so NVMe stays `< 50%` full for WAL, temp sorts, and `CREATE INDEX CONCURRENTLY`.
- **Real Measured Provider Payload Calibration (Sampled 5,000+ Keys from Dev Redis DB 0 — 812,648 keys / `1.82 GB`):**
  - `api.anidb.net:9001`: `35.9 KB` raw → **`9.4 KB`** compressed (`3.8×`, P95 `23.5 KB`)
  - `animeschedule.net`: `7.1 KB` raw → **`2.3 KB`** compressed (`3.1×`, P95 `11.2 KB`)
  - `mal_anime_scraped`: `4.1 KB` raw → **`1.7 KB`** compressed (`2.5×`, P95 `4.1 KB`)
  - `graphql.anilist.co`: `3.8 KB` raw → **`1.5 KB`** compressed (`2.6×`, P95 `2.9 KB`)
  - `anisearch_anime`: `1.9 KB` raw → **`1.0 KB`** compressed (`2.0×`) · `kitsu.io`: `3.3 KB` → **`0.8 KB`** (`4.0×`) · `animeplanet_anime`: `1.9 KB` → **`0.7 KB`** (`2.5×`)
  - **Weighted `hishel_cache` average:** `6.8 KB` raw → **`1.87 KB`** compressed (`3.7×` — most responses fit inline without spawning TOAST chunks!).

| Database / Component (`× 1.3` Bloat Included) | Realistic Avg | Max Upper Bound *(Long Text + All Ep/Char Pages + Power Users)* |
|---|---:|---:|
| **`catalogue_db` — Core 5NF tables + indexes** (`40k` anime, `550k` eps, `250k` chars, `graph_edge`, `anime_search_name`) | `3.0 GB` | `4.5 GB` |
| **`catalogue_db` — Rich Text & AI Values** (`synopsis`, `description`, `spoilers`, `attributes`, `ai_value`, drafts) | `1.6 GB` | `6.5 GB` *(5-Yr: `9.0 GB`)* |
| **`catalogue_db` — `provider_page_response`** (Anime *measured `~20 KB`* + Character `250k` + Episode `550k` + TOAST/PK) | `4.8 GB` | `14.0 GB` *(5-Yr: `19.0 GB`)* |
| **`catalogue_db` — `provider_page_statistics_history`** (§3.2 weekly insert-on-change; measured on PG 19: `93 B` data + `85 B` PK index/row, `<= 14.5M` rows/yr) | `~1.3 GB / yr` | **`~2.6 GB / yr`** *(5-Yr: `~13.0 GB`)* |
| **→ Total `catalogue_db` (Launch `40k` → 5-Yr `55k` anime)** | **`~10 GB → ~21.5 GB`** | **`~25 GB → ~49 GB`** |
| **`users_db` (M5) — `users`, `user_taste_profile`, `user_oauth_links` *(AES-256-GCM encrypted OAuth tokens only)*, `user_watchlist_entry` (`150` avg / `300` max w/ notes), `custom_lists`, bounded activity log** *(Warning: keep `episodes_watched` as an `int` counter — storing unbounded per-episode timestamp rows would add `+40 GB` at `100k` users / `+400 GB` at `1M`!)* | `~60 KB / user`<br/>(`10k`: `0.6 GB` · `100k`: `6 GB` · `1M`: `60 GB`) | `~250 KB / user`<br/>(`10k`: `2.5 GB` · `100k`: `25 GB` · `1M`: `250 GB`) |
| **Combined Provisioned NVMe Target** | Launch **`80–160 GB`** (`db1-4`/`db1-7`) | Growth **`160–320 GB`** (`db1-15`) · Scale: Cat `160 GB` + Users `500 GB` |

- **Pre-Launch Calibration Query:** Once `~1,000` real enriched anime (with episodes & characters) are loaded into staging Postgres, verify exact scaling with `pg_total_relation_size(relid)` (includes Heap + FSM + VM + Indexes + TOAST + TOAST indexes) and `pgstattuple` (live vs. dead tuple bloat), multiplying by `40×` (`55×` for 5-year) to finalize production disk sizing.

### 7.4 Phase 7 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 7.1` — Launch & Growth Capacity Envelope + Qdrant Quantization Strategy — `[Decided]` → Option B (`Pure Float16` in RAM)

> **Decision (`[Decided]`):** Locked the Section 7.1–7.2 capacity envelope (**Launch `1k–10k DAU`** up to `~23 req/s` 10× spike; **Growth `100k DAU`** up to `~230 req/s` 10× spike; modular path to `1M DAU`, explicitly calibrated via k6 on target European cloud VMs rather than local laptop benchmarks). Adopted **Option B: Pure `Float16` (`datatype: float16`) vectors pinned in RAM (`~8–10 GB` RAM with 30% headroom)** — cuts RAM and disk cleanly in half vs. `Float32` with ~99%+ recall (matching BGE-M3/OpenCLIP FP16 native precision) and eliminates disk-rescoring I/O tail-latency spikes on cloud storage. Rejected Option A (`Scalar Int8` + NVMe rescore; remains available later if scaling past multi-million points) and Option C (Full `Float32` 2× RAM cost). *(Note: update `libs/common/src/common/config/qdrant_config.py` to match `float16` when deploying production collections.)*

#### `Decision 7.2` — PostgreSQL Connection Pooling Strategy (`PgBouncer` vs. Direct `sqlx`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — deploy **`PgBouncer`** (`pool_mode = transaction`, `max_prepared_statements > 0`, verified against `sqlx` in staging) in front of PostgreSQL from Day 1 in production, keeping PostgreSQL `max_connections` tight (`40–60`, `default_pool_size = 2–4× CPU cores`) so `postgres_service` can scale horizontally without exhausting PostgreSQL backend processes and freed RAM goes to `shared_buffers`. Rejected Option B (deferring PgBouncer creates a migration seam under live Growth traffic).

#### `Decision 7.3` — GPU Compute Strategy, Zero GPU Sharing & `llm-d` Inference Routing — `[Decided]` → Option A (No Sharing + Weekly Batch `l40s-1-gpu` in M1–M2)

> **Decision (`[Decided]`):** Adopt **strict GPU isolation (never share a physical GPU between `vLLM` and `VectorService`)**: NVIDIA L4 and L40S lack hardware MIG, so CUDA MPS / Time-Slicing offers zero memory or fault isolation (`R-10`), and `agent_service.md`'s writer candidate (`Qwen4-35B-A3B` FP8, `~40 GB` VRAM) cannot fit on a `24 GB` L4.
> - **Pre-launch AI fill (`Q-03`):** Executed locally on the author's machine before launch (anime first, later episodes/characters as they ship); exact writer/judge models and quality gating remain owned by `agent_service.md`.
> - **Launch (Milestones 1–2) `VectorService`:** Decide whether search needs a dedicated `l4-1-gpu` via a **mandatory 3-part pre-launch staging benchmark on target OVHcloud nodes** (never a dev laptop): (1) `BGE-M3` text search vs. `80 ms` median, (2) `OpenCLIP` image search vs. `200 ms` median (split outcome allowed, e.g., text on CPU + image on GPU or deferred), and (3) full `40,000`-work bulk re-embed wall time on CPU. Size Launch CPU nodes independently (never borrowing `l4-1-gpu` host RAM).
> - **Launch (Milestones 1–2) post-launch AI writing:** Run a **weekly batch** on a dedicated `l40s-1-gpu` pool resized `0 → 1 → 0` explicitly via OVHcloud's node-pool API (not Cluster Autoscaler, whose `15 min` default fails OVHcloud's `> 1 h` GPU readiness), guarded by `activeDeadlineSeconds`, an **independent hourly CPU reaper CronJob**, and a `> 6 h` active-GPU alert. Keep `agent-model` workers scaled to `0` outside the batch window.
> - **Milestone 3 (`Discover` / `aiSearch`) & `llm-d`:** Decide the permanent online LLM runtime (dedicated `l40s-1-gpu`, smaller measured online model GPU, or EU serverless LLM API) when Milestone 3 ships; activate **`llm-d` + Kubernetes Gateway API Inference Extension (`InferencePool` + Envoy `EPP`)** strictly once `vLLM` scales to `>= 2` dedicated GPU replicas. Phase 7 is complete.

### Study & Reference Links
- System Design Primer — [Back-of-the-envelope calculations](https://github.com/donnemartin/system-design-primer#use-back-of-the-envelope-calculations) · [Latency numbers every programmer should know](https://github.com/donnemartin/system-design-primer#latency-numbers-every-programmer-should-know) · [Cache](https://github.com/donnemartin/system-design-primer#cache)
- Qdrant — [Storage, Memory & Quantization](https://qdrant.tech/documentation/guides/quantization/)
- LLM Inference Routing — [llm-d](https://llm-d.ai/) · [Kubernetes Gateway API Inference Extension (GAIE)](https://gateway-api-inference-extension.sigs.k8s.io/)
- Internal — [Vector Service Capacity Plan](../vector_service_capacity_plan.md) · [PostgreSQL Service Benchmark Plan](../postgres_service_benchmark_plan.md)

---

## Phase 8 — Edge, DNS, CDN, Media/Image Delivery Pipeline & Load Balancing

**Status:** `[Decided]`

*Verification notes (Phase 8 research & repo audit):*
- **Internal repo audit:** Verified `Cargo.toml` already pins `object_store = 0.14` (enable `features = ["fs", "aws"]` for S3-compatible URLs across OVHcloud Object Storage, Cloudflare R2, and local SeaweedFS; archived MinIO is removed everywhere).
- **External 2025–2026 verification:** Verified zero-egress image CDN pipelines (`Cloudflare R2` private master bucket + self-hosted `imgproxy` (`libvips`, HMAC-signed preset URLs, `IMGPROXY_AUTO_AVIF`, `IMGPROXY_AUTO_WEBP`) + `BunnyCDN` edge with `Vary: Accept`), **Cloudflare CDN Service-Specific Terms** (**critical ToS catch:** Cloudflare restricts serving a disproportionate volume of images over its free CDN when originating from an *external* server like self-hosted `imgproxy` on Hetzner — the safe harbor applies only to Cloudflare-hosted origins like direct R2 Custom Domains, whereas **BunnyCDN** explicitly welcomes external image origins at `$0.01/GB` EU/NA!), **Cloudflare Free Cache Rules** (up to 10 rules included free, supporting `http.cookie` bypass so `echora_session` never leaks cached `GET /graphql` responses), **Bunny Shield WAF & Edge Rules** (EU-headquartered, Basic tier `$0/mo` for 25M clean reqs/mo with DDoS/bad bots excluded, Advanced `$9.50/mo` for 50M clean reqs/mo, full cookie/header cache bypass via Edge Rules), **Envoy Gateway API `BackendTrafficPolicy`** (`LeastRequest`/P2C, Peak EWMA + passive Outlier Detection preventing the fast-fail `500` trap), HTTP/3 QUIC termination at edge, and the upstream keepalive golden rule (`proxy keepalive_timeout < Axum idle timeout`) preventing random `502 Bad Gateway` errors.

### 8.1 End-to-End Edge, API & Media Delivery Topology

```mermaid
flowchart LR
    User["User Browser<br/>(HTTP/3 QUIC, TLS 1.3)"]

    subgraph Edge["Global Edge Layer (Anycast DNS + WAF + AI Crawl Control + CDN)"]
        APICDN["Web / API Edge<br/>(echora.app / api.echora.app)<br/>• Cloudflare Free WAF, AOP (mTLS), AI Crawl Control<br/>• Browser Cache: Respect Existing Headers<br/>• HTML & /graphql uncached at Launch"]
        MediaCDN["Media Edge<br/>(cdn.echora.app)<br/>• Immutable 1y Cache + Vary: Accept<br/>• Serves AVIF / WebP / JPEG"]
    end

    subgraph Origin["Origin Compute (European Cloud)"]
        Ingress["L7 Origin Ingress (Envoy Gateway)<br/>• Verifies Cloudflare AOP client cert<br/>• Strips X-Echora-Client-IP & X-Is-Verified-Bot<br/>• LeastRequest / Peak EWMA + Outlier Detection<br/>• Upstream keepalive 50s (< Axum 65s)"]
        WebSSR["web (Hybrid SSR Server, 2 pods)<br/>• SSR: /anime/:id, /schedule, /anime p1<br/>• Calls BFF internal SSR port :8007"]
        BFF["crates/backend Replicas<br/>• :8000 Public (CF-Connecting-IP only)<br/>• :8007 Internal SSR (web pods only)"]
        ImgProxy["imgproxy (libvips)<br/>• Verifies HMAC signature<br/>• Resizes to preset (300x450, 600x900, ...)<br/>• Auto AVIF / WebP"]
    end

    R2[("Private OVHcloud S3 Master Bucket<br/>(echora-media — $0 Egress & $0 API Fees)<br/>masters/&lt;aa&gt;/&lt;sha256&gt;.&lt;ext&gt;<br/>Mirrored by update_service")]

    User -->|"echora.app HTML"| APICDN
    User -->|"api.echora.app /graphql & hints"| APICDN
    User -->|"Images"| MediaCDN
    APICDN -->|"echora.app"| Ingress --> WebSSR -->|":8007 internal"| BFF
    APICDN -->|"api.echora.app"| Ingress -->|":8000 public"| BFF
    MediaCDN -->|"Cache miss (~2-5%)"| ImgProxy -->|"Private S3 API"| R2
```

### 8.2 Media, Image Mirroring Pipeline & Unified Object Store (`R-13`, `Q-06`)

Phase 7 proved images are **~20× more egress bandwidth** (`~600 GB/mo` Launch → `~6 TB/mo` Growth) than the entire GraphQL API, and external anime providers (MAL, AniList, Kitsu, AniDB) rate-limit, expire, or block hotlinking:

1. **Unified Object Store Contract (`Q-06` — Zero Archived MinIO):**
   - **Production primary:** **OVHcloud Object Storage** (`echora-seed`, `echora-models`, `echora-media`, `echora-tfstate` — verified **$0 API call, inbound, and outbound traffic fees**). *(Open region check: choose 1-AZ in the MKS cluster's region at `99.9%` SLA vs. 3-AZ in Paris at `99.99%` SLA once the MKS region is selected.)*
   - **Production off-provider DR:** **Cloudflare R2** holds strictly the off-provider 3-2-1 backups (`pg_dump` + `data/seed_cleaning/`).
   - **Local dev & cloud-fetch testing:** **SeaweedFS (`:8333`)** for local dev (author decision; archived MinIO removed everywhere), with `MEDIA_STORE_URL`, `SEED_STORE_URL`, and `IMGPROXY_S3_ENDPOINT` switchable via env vars to a dev Cloudflare R2 or OVHcloud bucket anytime with zero code changes.
2. **Mirroring Pipeline (`crates/update_service` + `PostgresService` + `VectorService` — `GAP-11`):**
   - **Candidate ordering:** Add `provider` (existing provider lookup enum) and `position` to `AnimeImages` (`anime.proto`) and `anime_image`; replace the alphabetical sort in `anime_proto_mapper.py` with deterministic `(provider_order, position)` aligned via `check_postgres_schema.py`. Select up to **2 candidates per category (`cover`, `poster`, `banner`)** skipping `failed_permanent` rows.
   - **Downloader activity (`crates/update_service`):** `mirror_entity_images` runs after `SaveAnime` commits (and later after episode/character saves) on dedicated **`image-fetch` Temporal task queue(s)** with polite per-host limits (never competing with provider metadata queues). Streams download → validates magic bytes + `imagesize` (`<= 25 MB`, `<= 8192×8192`) → computes SHA-256 → uploads via `object_store` (`aws` feature) to **`masters/<sha256[0..2]>/<sha256>.<ext>`** (extension strictly from magic bytes; immutable forever; **masters are never deleted at launch**, `~20–35 GB` across `40k` anime).
   - **Retries & lookup status:** `404`, `410`, non-image body, or over-limit images return a Temporal non-retryable failure → recorded as `failed_permanent` in `mirrored_image` (backed by lookup table `mirrored_image_status` covered by `check_postgres_schema.py`) and try the next candidate (unit-tested so wrapping never drops non-retryable). `5xx`, timeouts, and `429` retry via Temporal backoff; if retries exhaust, record **nothing permanent** so the next refresh retries cleanly. *(Open pre-launch check: test whether MAL, AniList, or Kitsu replace artwork at the same URL; only add conditional `ETag`/`Last-Modified` checks if one does.)*
   - **Storage, events & `VectorService` unification:** `PostgresService` owns **`mirrored_image(source_url PK, sha256, ext, byte_size, width, height, status, mirrored_at)`** and `RecordMirroredImage`, which bumps referring works' versions and writes `anime.updated` in the same transaction. `VectorService` drops `ImageDownloader` provider fetches and reads mirrored objects with **read-only** `echora-media` S3 credentials (`update_service` holds **read-write**; both in the secrets plan; cross-doc follow-up: redefine `image_embed_hash` over mirrored keys in `event_driven_architecture.md`).
   - **Launch readiness gate (no placeholders at launch):** All Milestone 1 anime with available cover URLs complete mirroring before launch (`AnimeCard.coverUrl` stays nullable in GraphQL for ongoing edge cases; provider URLs never reach browsers).
3. **Self-Hosted `imgproxy` + Media CDN (`cdn.echora.app` — BunnyCDN):**
   - `imgproxy` pulls `s3://echora-media/masters/<aa>/<sha256>.<ext>` via `IMGPROXY_USE_S3` + `IMGPROXY_S3_ENDPOINT`, verifies mandatory HMAC signatures (`IMGPROXY_KEY` + `IMGPROXY_SALT`) over bounded presets (`card_cover` `300×450`, `detail_poster` `600×900`, `banner` `1440×400`, `avatar` `200×200`), and emits `AVIF`/`WebP` (`IMGPROXY_AUTO_AVIF`, `IMGPROXY_AUTO_WEBP`).
   - BunnyCDN caches immutable 1-year `Vary: Accept` variants at `>95%` hit rate (`$0.01/GB`).

### 8.3 Hybrid SSR Rendering, Visitor Identity (`R-22`), Trusted Documents & Edge Hygiene

- **Hybrid SSR Rendering (`Q-02`, §3.1):** Public pages (`/anime/:id`, `/schedule`, first page of `/anime`; later episode/character/company pages) are server-rendered on demand by a stateless `web` Deployment (`2` pods, Golden Helm Chart) emitting real HTTP `301`/`308` (`AnimeMoved`), `404` (`EntityNotFound`), and `503` + `Retry-After` (backend errors) — always in **safe mode** (never varying by cookie, never placing an adult cover in `og:image`, and marking thin post-M1 Episode/Character pages without AI text `noindex`). Interactive tools (search, graph, compare, visual search, M4 sliders, M5 library, `viewerEntry` overlays) and the anonymous `localStorage` NSFW toggle run client-side.
- **Zero Edge Caching at Launch (`R-11`):** Leave both `POST /graphql` and SSR HTML uncached at Cloudflare at Launch (Cloudflare's default; Cloudflare Browser Cache TTL set to **"Respect Existing Headers"**), letting `crates/backend`'s `60 s` `moka` cache satisfy the `<= 60 s` end-to-end bar cleanly. SSR HTML emits `Cache-Control: private, no-cache` (or `no-store` on error pages); any authenticated or `viewer*` response emits `Cache-Control: private, no-store` + `Vary: Cookie`.
- **Visitor Identity & Anti-Spoofing Chain (`R-22`):**
  1. **Cloudflare Authenticated Origin Pulls (mTLS, available on Free)** verified at Envoy's TLS listener so external callers cannot bypass Cloudflare or forge `CF-Connecting-IP`.
  2. **Envoy strips `X-Echora-Client-IP` and `X-Is-Verified-Bot`** on every external request.
  3. **`crates/backend` exposes two distinct HTTP listeners:** public **`:8000`** (trusts **only** `CF-Connecting-IP` from Envoy) and internal SSR **`:8007`** (allow-listed strictly to `web` pods via Calico `NetworkPolicy`; trusts `X-Echora-Client-IP` and optional `X-Is-Verified-Bot` forwarded by `web`).
- **Bot Control & AI Crawler Blocking:** Block AI crawlers strictly via `robots.txt` + **Cloudflare AI Crawl Control** (available on all plans including Free), while explicitly keeping search engines (`Googlebot`/`Bingbot`) and **link-preview fetchers (Discord, Slack, X, etc.)** allowed (verified in staging!). *(Open staging check: verify whether `to_string(cf.client.bot)` works in a Cloudflare Free Request Header Transform Rule for `X-Is-Verified-Bot`; nothing depends on it because refreshes require JS via `POST /api/v1/refresh-hint` and Free AI Crawl Control / Bot Fight Mode require no Transform Rule.)*

### 8.4 Load Balancing, Keepalive Hygiene & End-to-End Timeout Chaining

#### End-to-End Request Timeout & Keepalive Chain (Outer Strictly > Inner)

| Layer | Request Timeout | Idle Keepalive Timeout | Why This Exact Ordering Matters |
|---|---|---|---|
| **1. Global Edge / CDN (HTTP/3 QUIC)** | `30 s` | Edge managed | Terminates public TLS 1.3 & HTTP/3 QUIC (avoids origin proxy QUIC reload drops!) |
| **2. Origin L7 Ingress (`Envoy Gateway`)** | `20 s` | **`50 s` *(strictly < Axum!)*** | **Golden Rule:** Proxy closes idle upstream sockets *before* Axum does, preventing race-condition `502 Bad Gateway` errors under load! |
| **3. `crates/backend` (Axum Global `TimeoutLayer`)** | `15 s` | **`65 s`** | Clean JSON `504` ceiling above the longest RPC (`aiSearch` `5 s`) |
| **4. Downstream Tonic Per-RPC Timeout** | `250 ms – 5,000 ms` | HTTP/2 keepalive `30 s` | Cuts off slow services cleanly before Axum's global ceiling |
| **5. PostgreSQL `SET LOCAL statement_timeout`** | `450 ms` (browse) / `2,000 ms` (graph) | Managed by PgBouncer | Kills runaway SQL inside Postgres before Tonic gives up (zero orphan queries!) |

- **Load-Balancing Algorithm:** Use **`Envoy Gateway` (`BackendTrafficPolicy` `LeastRequest` / Peak EWMA + passive outlier detection)** from Day 1 — never blind Round Robin, because `/graphql` mixes `2 ms` typeahead queries with `2,000 ms` Knowledge Graph and `5,000 ms` `aiSearch` queries. Pairing EWMA with outlier detection prevents the fast-fail trap (where a broken pod returning instant `500`s looks "fastest").

### 8.5 Phase 8 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 8.1` — Media & Anime Image Delivery Pipeline — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — mirror up to 2 curated master images per category (`cover`, `poster`, `banner`) in deterministic `(provider_order, position)` order via `crates/update_service`'s `mirror_entity_images` Temporal activity (`GAP-11`, dedicated `image-fetch` queue) into private **OVHcloud Object Storage (`echora-media`**, `$0` API/traffic fees; SeaweedFS `:8333` in local dev with env-switchable R2/OVH endpoints for cloud testing; archived MinIO removed; Cloudflare R2 strictly for off-provider 3-2-1 backups) under immutable keys **`masters/<sha256[0..2]>/<sha256>.<ext>`** (never deleted at launch), recorded in `PostgresService`'s `mirrored_image` + `mirrored_image_status` table (`RecordMirroredImage` bumps work versions & emits `anime.updated`, feeding read-only `VectorService` OpenCLIP reads). Fronted by self-hosted **`imgproxy`** (HMAC-signed bounded presets, `AVIF`/`WebP`) and **BunnyCDN (`cdn.echora.app`)**. Milestone 1 launches with all available anime images mirrored (zero placeholders at launch; episodes/characters follow the same pipeline post-M1). Rejected Option B (hotlinking provider URLs) and Option C (managed image SaaS).

#### `Decision 8.2` — Edge CDN + Origin Ingress Stack & GraphQL APQ Cookie-Bypass Rule — `[Decided]` → Option A (Hybrid)

> **Decision (`[Decided]`):** Adopt **Option A (Hybrid — Best-of-Both & Strictly ToS-Safe)**: **Cloudflare Free** for DNS + Web/API (`echora.app`, `api.echora.app` — WAF, DDoS, HTTP/3 QUIC termination at edge, and a Free-tier Cache Rule with explicit `http.cookie contains "echora_session"` / `Authorization` bypass), paired with **BunnyCDN** (EU-headquartered, Slovenia, `$0.01/GB` EU/NA → `~$6/mo` Launch, `~$60/mo` Growth) for `cdn.echora.app` fronting self-hosted `imgproxy` (staying 100% compliant with Cloudflare's CDN Service-Specific Terms, which restrict high-volume images from external origins). At the Origin L7 Ingress, run **`Envoy Gateway`** (Kubernetes Gateway API with `BackendTrafficPolicy` `LeastRequest`/Peak EWMA + passive Outlier Detection) from Day 1 — chosen for native gRPC support, request-aware load balancing (`Decision 8.3`), and because community `ingress-nginx` was retired in March 2026 with no further security fixes *(Cloudflare already terminates HTTP/3 at the edge; Caddy is removed)*. Rejected Option B (all-Bunny.net edge; remains a clean fallback if full EU-only edge consolidation is ever required).

#### `Decision 8.3` — End-to-End Timeout Chain, Keepalive Hygiene & Origin Load Balancing — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 8.4 end-to-end nested timeout chain (`Cloudflare Edge 30 s > Origin Ingress 20 s > Axum 15 s > Tonic 250 ms–5 s > Postgres statement_timeout 450 ms–2 s`), the keepalive golden rule (`Origin Ingress 50 s < Axum 65 s` preventing race-condition `502 Bad Gateway` errors), and request/latency-aware origin load balancing via **`Envoy Gateway` `BackendTrafficPolicy` (`LeastRequest` P2C / Peak EWMA + Passive Outlier Detection)** on Day-1 Kubernetes (`Decision 11.1`) — **never blind Round Robin** and **never Sticky Sessions**! Specifically for Milestone 5 **`UsersService`**, because user login sessions (`echora_session`) live in **shared OVHcloud Managed Valkey (`noeviction` + HA)** rather than pod RAM, every `crates/backend` and `users_service` replica is **100% stateless**: Alice's consecutive clicks can land safely on any healthy replica (zero logouts on pod restarts/deploys, zero power-user hotspotting), while `LeastRequest`/Peak EWMA balances `3 ms` watchlist checks against multi-second MAL XML imports, AI taste summaries, and Jev recommendations cleanly without needing Consistent Hashing. Phase 8 is complete.

### Study & Reference Links
- System Design Primer — [Domain Name System (DNS)](https://github.com/donnemartin/system-design-primer#domain-name-system) · [Content Delivery Network (CDN)](https://github.com/donnemartin/system-design-primer#content-delivery-network) · [Load Balancer](https://github.com/donnemartin/system-design-primer#load-balancer) · [Reverse Proxy (Web Server)](https://github.com/donnemartin/system-design-primer#reverse-proxy-web-server) · [CDN Caching](https://github.com/donnemartin/system-design-primer#cdn-caching)
- MDN — [HTTP Caching (`Cache-Control`, `Vary`, `stale-while-revalidate`)](https://developer.mozilla.org/en-US/docs/Web/HTTP/Caching)
- imgproxy — [Documentation](https://docs.imgproxy.net/) · Cloudflare — [R2 Docs](https://developers.cloudflare.com/r2/) · [Cache Rules (`http.cookie`)](https://developers.cloudflare.com/cache/how-to/cache-rules/) · [Service-Specific Terms (CDN)](https://www.cloudflare.com/service-specific-terms-application-services/) · Bunny.net — [Bunny Shield WAF & Edge Rules](https://bunny.net/shield/) · Envoy Gateway — [BackendTrafficPolicy (Load Balancing & Outlier Detection)](https://gateway.envoyproxy.io/docs/tasks/traffic/backend-traffic-policy/)

---

## Phase 9 — Deep Resilience, Consistency (CAP/PACELC), Backpressure & FMEA

**Status:** `[Decided]`

*Verification notes (Phase 9 research — 2025–2026):*
- Verified **PACELC consistency modeling** and **Read-Your-Own-Writes (RYOW)** implementation patterns (primary-direct writes + session-pinned primary read windows / causal tokens when read replicas exist).
- Verified **Google SRE 10% Retry Budget** (rolling token-bucket capping retry traffic at `<= 10%` of total calls, limiting amplification to `<= 1.1×` during downstream outages) paired with AWS Builders' Library **exponential backoff + full jitter**.
- Verified **Cache Stampede Prevention** trade-offs between **Stale-While-Revalidate (SWR) + Redis Short Lease Lock (`SET NX PX`) + TTL Jitter (`±15%`)** vs. **XFetch (Probabilistic Early Expiration, Vattani et al.)**.
- Verified **Rust Tower/Axum Priority Load Shedding & Adaptive Concurrency Limits** (Little's Law $L = \lambda \cdot W$, AIMD / TCP Vegas queue-delay control via `tower-resilience` / custom 3-tier priority bulkheads).
- Verified **Postgres ↔ NATS JetStream ↔ Qdrant Sync & Drift Reconciliation** (Transactional Outbox + `Nats-Msg-Id` deduplication + Pull consumers batching 50–100 updates + generous `AckWait` + DLQ stream + periodic cursor-based `updated_at`/checksum reconciliation scan).

### 9.1 Formal Consistency Matrix (CAP / PACELC per User Flow)

Instead of treating the whole system as "strongly consistent" or "eventually consistent," Echora assigns an explicit **PACELC** guarantee per user flow *(**P**artition: **A**vailability vs. **C**onsistency; **E**lse healthy: **L**atency vs. **C**onsistency)*:

| User Flow / Store | PACELC | Freshness / Guarantee | How It Works in Practice |
|---|---|---|---|
| **Catalogue Writes (`PostgresService` primary)** | **PC / EC** | Strong ACID consistency | Single authoritative source of truth for anime, characters, episodes, graph edges, and `anime_redirect`. |
| **Anonymous Public Catalogue Reads (Edge CDN → L1 `moka`)** | **PA / EL** | Eventual (`<= 60 s` end-to-end normal freshness; up to `1 h` bounded stale-on-error only if `PostgresService` fails) | Prioritizes sub-50 ms speed and uptime during brownouts; stale-on-error keeps `/anime/:id` and cached cards alive even if PostgreSQL briefly restarts. |
| **Semantic Search & Similarity (`Qdrant`)** | **PA / EL** | Eventual (seconds via `ANIME_EVENTS` outbox + periodic reconciliation) | BFF hydrates Qdrant IDs from Postgres/cache; if Qdrant returns a freshly merged/deleted ID, BFF silently resolves via `GetAnimeRedirect` or drops orphaned IDs without failing the response. |
| **User Accounts, Auth & Watchlist Mutations (`UsersService` — M5)** | **PC / EC** + **RYOW** | **Strong Read-Your-Own-Writes (RYOW)** | **Stateless sessions in shared Redis** (any BFF replica authenticates Alice without sticky sessions!). Watchlist writes (`WATCHING → COMPLETED`, score edits, bulk chain adds) commit to `UsersService` primary; Alice's own subsequent reads **always see her latest write** (reads hit `UsersService` primary at Launch/Growth; once read replicas are added at Scale, set a short `15–30 s` per-user Redis `ryow:<user_id>` flag forcing primary reads right after any mutation!). `viewerEntry` is **never** placed in shared L1/L2 public caches. |
| **Personalized Recommendations & AI Taste Summary (M5)** | **PA / EL** | Eventual (recomputed asynchronously or on user trigger) | Slight lag after rating an anime is invisible; heavy `Jev` reranking / `vLLM` taste summary never blocks watchlist saves. |

### 9.2 Failure Mode & Effects Analysis (FMEA) Matrix

| Component | Failure Mode | Blast Radius | Detection Signal | Automated Mitigation / Degraded UX |
|---|---|---|---|---|
| **Catalogue PostgreSQL** | Down or slow (`> 2 s` lock/I/O) | Cache-miss catalogue reads, Graph, Browse | Tonic `DEADLINE_EXCEEDED`, PgBouncer queue depth, PG `statement_timeout` | Circuit breaker opens; L1/L2 serves **Bounded Stale-on-Error** (up to `1 h` with `stale: true` log/metric); uncached requests fail fast (`503` / GraphQL `SERVICE_UNAVAILABLE`) without exhausting Axum sockets. |
| **Redis (L2 Cache & Quotas)** | Crash, OOM eviction storm, or network blip | L2 cache misses, cross-pod rate quotas, M5 sessions | `redis 1.0+` `50 ms` timeout, `evicted_keys` spike | **Catalogue cache & quotas:** fail-open to L1 `moka` + per-pod `tower_governor` (zero outage!). **M5 Auth Sessions:** isolate M5 session Redis (`noeviction` + AOF/replica in Phase 11) so cache evictions **never** randomly log users out! |
| **Qdrant (`VectorService`)** | Down, slow, or OOM | `search`, `similarAnime`, visual search, M5 vector candidates | Tonic `600 ms` (text/similarity) / `1,200 ms` (visual) timeouts, Qdrant circuit breaker | Core `/anime/:id`, `browseAnime`, `connections`, and watchlists stay **100% online**! `search` can optionally degrade to Postgres trigram `anime_search_name` typeahead; `similarAnime`/visual return clean `SERVICE_UNAVAILABLE`. |
| **`AgentService` / `vLLM` GPU** | Saturated queue, GPU OOM, or `vLLM` restart | `aiSearch`, M5 Jev rerank, M5 taste summary | `5,000 ms` timeout, `vLLM` queue depth, **Tier-3** bulkhead full | **Tier-3** load shedding sheds `aiSearch` cleanly first (`503` + `Retry-After`) while core site and Tier-2 vector search stay fast; M5 recommendations fall back to deterministic Qdrant RRF + user stats without Jev rerank. |
| **NATS JetStream** | Broker down or high consumer lag during bulk seed re-merge | Delayed Qdrant vector sync (zero impact on M1 `crates/backend`, which uses time-based TTL) | JetStream `num_pending` lag alert | BFF is unaffected; Qdrant pull consumers batch-drain once NATS recovers; two-way `ListEntityVersions` reconciler heals any missed events. |
| **Temporal (`update_service`)** | Queue backlog or server unavailable | On-demand `Refresh*Workflow` & M5 background MAL sync | `Semaphore(32)` wait / Tonic error | Background refresh triggers drop silently (non-blocking); user still receives current catalogue data immediately. |
| **`imgproxy` / S3-R2 Origin** | `imgproxy` crash or R2 transient `5xx` | Uncached thumbnail sizes (~2–5% miss rate) | `5xx` on `cdn.echora.app` origin pulls | BunnyCDN serves `95%+` cached covers unaffected + `stale-if-error`; frontend renders crisp fallback placeholder until `imgproxy` restarts. |
| **Single `crates/backend` Pod** | Grey failure (slow memory leak, hung thread, or fast-failing `500`s) | 1 of N replicas | Envoy Passive Outlier Detection (`consecutive_5xx`, readiness probe fail) | Envoy immediately ejects the sick pod out of the pool before Peak EWMA routes traffic into it; K8s restarts the container. |
| **Users PostgreSQL (M5)** | Primary down or saturated | Login, watchlist reads/writes, imports | `UsersService` circuit breaker | Public browsing, search, and Knowledge Graph remain **100% online** (zero shared fate with Catalogue Postgres!). Watchlist UI degrades cleanly to read-only notice. |

### 9.3 Cross-Replica Cache Stampede Prevention, 10% Retry Budget & Priority Load Shedding

#### 1. Cross-Replica Cache Stampede (Thundering Herd)
When a viral page (e.g., a newly aired episode or `animeFilterFacets`) expires while 500 concurrent requests hit 4 `crates/backend` pods:
- **Layer 1 (In-Pod — already built):** `moka` coalesces concurrent misses inside 1 pod into 1 upstream call, and every TTL applies **`±15%` random jitter** so keys loaded during a bulk warm never expire in a synchronized wave.
- **Layer 2 (Cross-Pod — `Decision 9.2`):** Combine **Stale-While-Revalidate (SWR)** (store `soft_ttl` inside the cached envelope while giving Redis a longer `hard_ttl = 3× soft_ttl`) with a **Redis Short Lease Lock (`SET lock:<key> <uuid> NX PX 3000`)**:
  - When `soft_ttl` passes, **only the 1 pod** that acquires the Redis lease refreshes from `PostgresService` in the background; all other pods immediately return the still-valid soft-stale value (`~1 ms`, zero blocking, zero DB spike!).
  - On a **cold cache** (nothing in Redis yet), the lease holder fetches while up to a small bounded waiter window retries Redis after `50 ms` — preventing 4–20 pods from slamming Postgres simultaneously after a cache flush.

#### 2. Global 10% Retry Budget (Google SRE Standard)
- **Why jittered retries alone aren't enough:** If `PostgresService` hits 100% CPU and starts failing requests, even "max 1 retry" across every user doubles traffic (`2×` load) — turning a 10-second hiccup into a 30-minute outage (**retry storm**).
- **The Rule:** Each downstream Tonic client wrapper maintains a lightweight rolling-window **10% Retry Budget** (token bucket refilled on every attempt, drained on retries, plus a tiny floor of `~1–2 retries/sec` for low-traffic Launch periods).
  - Healthy traffic (`0.1%` transient blips): 100% of transient `UNAVAILABLE` read blips retry and succeed seamlessly.
  - Systemic overload (`> 10%` failures): budget drains immediately → retries stop → downstream load is capped at **`<= 1.1×`** so it can actually recover!

#### 3. Priority Load Shedding & Concurrency Bulkheads (Axum / Tower)
Static RPS limits alone cannot stop overload when a downstream service slows down (`20 ms → 2,000 ms`, in-flight requests pile up 100× by Little's Law $L = \lambda \cdot W$). Every request entering `crates/backend` is classified into **3 Priority Bulkheads** — isolating each infrastructure layer into its own waterproof compartment with env-configurable concurrency caps in `BackendSettings` (calibrated via k6 load testing on target EU production hardware):

| Priority Tier | Infrastructure Layer | Operations | Behavior Under Overload |
|---|---|---|---|
| **Tier 1 — Core (Shed LAST)** | Postgres / Auth *(no Vector, no AI)* | `/health/live`, `/health/ready`, Auth/Session, M5 Watchlist Writes, `anime(id)`, `browseAnime`, `animeFilterFacets`, `airingSchedule`, `character(id)`, `episode(id)`, `company(id)` | Protected core concurrency slots; stays online even if Vector/Graph and LLM GPUs are completely slammed. |
| **Tier 2 — Vector & Deep Graph (Shed SECOND)** | Qdrant / OpenCLIP / Heavy Graph *(no LLM GPU)* | Text `search`, `similarAnime`, `POST /api/v1/search/visual`, Knowledge Graph `connections` | Shed if Qdrant or deep graph queues saturate without affecting Tier 1 core browsing or watchlists. |
| **Tier 3 — AI / LLM & Bulk Jobs (Shed FIRST)** | `AgentService` / `vLLM` GPU / Bulk XML | `aiSearch`, M5 `generateTasteSummary`, `POST /api/v1/library/import`, background `Refresh*Workflow` | First to shed fast with HTTP `503 Service Unavailable` + `Retry-After` (or GraphQL `SERVICE_UNAVAILABLE`) so slow LLM/GPU/Import bursts **never** starve Vector Search (Tier 2) or Core Browsing (Tier 1). |

### 9.4 Cross-Store Drift Reconciliation (Aligned 1:1 with `event_driven_architecture.md`)

Echora **already** solves Postgres↔Qdrant sync cleanly (see [event_driven_architecture.md](event_driven_architecture.md)) — `crates/backend` builds directly on top of this existing architecture without duplicating it:

1. **Atomic Transactional Outbox + Relay (Already Built in `postgres_db` & `crates/postgres_service/src/outbox_relay.rs`):**
   - Every save commits entity tables + an `outbox` row (`subject`, `entity_id`, `version`, `payload`, `traceparent`) in **one PostgreSQL transaction**.
   - **Important flow detail:** NATS does *not* pull from Postgres — `postgres_service`'s own `outbox_relay` background task claims batches of up to `100` rows via `FOR UPDATE SKIP LOCKED` (30 s `claimed_until` lease), **publishes** them to NATS JetStream (`ANIME_EVENTS`) with **`Nats-Msg-Id = UUIDv7`** (10-minute dedupe window), marks confirmed rows `published_at`, and parks permanently refused rows (`parked_at` + `OutboxRowParked` alert) so one bad row never blocks the queue.
2. **Vector Service Indexing Replicas, Conditional Writes & Drift Healing (Specified in `event_driven_architecture.md`):**
   - `vector_service` splits **search replicas** (no consumers) from **indexing replicas** running durable JetStream **pull consumers** (`vector-anime-consumer`, `BackOff [2m, 5m, 15m, 30m]`, `max_deliver = 5`, `in_progress()` every `30 s`, dead-letter advisories into **`ANIME_DLQ`**).
   - Indexing replicas read back current state via primary-only `GetAnime`/`GetEpisode`/`GetCharacter` (`R-08`), skip unnecessary GPU work via `text_embed_hash` / `image_embed_hash`, guard out-of-order deliveries with **Qdrant conditional version writes (`update_filter`)** and **8-day delete tombstones**, and run a **two-way scheduled comparison job (`ListEntityVersions` vs. Qdrant, `ECHO-121`)**: (1) a Qdrant tombstone whose work is in `anime_visible` is re-indexed, and (2) a live Qdrant point whose work is not in `anime_visible` is deleted — **neither may be skipped on matching versions**.
3. **What `crates/backend` Does on Top:**
   - In Milestone 1, relies on `<= 60 s` time-based expiry in `moka` (`Decision 3.2`) with zero NATS consumer; if event invalidation is ever re-enabled later, it must use atomic version-checked fills (`R-07`).
   - During the brief window before Qdrant catches up to a delete/merge, if `VectorService` returns an ID that `PostgresService` reports missing/merged, `crates/backend` transparently resolves via `GetAnimeRedirect` or drops the dead ID without erroring the search result.

### 9.5 Phase 9 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 9.1` — Consistency (PACELC + M5 RYOW) & FMEA Degradation Matrix — `[Decided]`

> **Decision (`[Decided]`):** Locked the per-flow PACELC consistency contract (Section 9.1) — **PA/EL** (Availability + Latency first) for public catalogue reads & semantic search, paired with **PC/EC + Read-Your-Own-Writes (RYOW)** for Milestone 5 `UsersService` auth & watchlists (stateless sessions in an isolated `noeviction` Redis store so cache evictions never log users out, primary-direct writes, and RYOW primary reads/short session pinning once read replicas exist, never caching `viewerEntry` in shared L1/L2 caches) — and the Section 9.2 FMEA graceful-degradation matrix ensuring no optional dependency (`Qdrant`, `AgentService`/`vLLM`, `NATS`, `Temporal`, or `UsersService`) can take down core public anime browsing.

#### `Decision 9.2` — Cross-Replica Cache Stampede Prevention & Drift Reconciliation — `[Decided]` → Option A

> **Decision (`[Decided]`):** At Launch, `crates/backend` uses in-process `moka` (`fresh_until <= 60 s` end-to-end, `1 h` hard stale-on-error) protected by a **per-key single-flight in-flight guard** on the stale refresh path (with a concurrency unit test asserting `N` concurrent stale refreshes issue exactly 1 `PostgresService` call) plus `±15%` TTL jitter — **zero Redis and zero NATS in M1 BFF**. If shared L2 Valkey is added later (`> 4` replicas / §13.3 trigger), pair it with a Redis short lease lock (`SET lock:<key> <uuid> NX PX 3000`, never locking Postgres rows), and if NATS invalidation is ever re-enabled later, enforce atomic version-checked fills (`R-07`). Align cross-store Postgres↔Qdrant drift handling 1:1 with **`postgres_service/src/outbox_relay.rs`** + **`event_driven_architecture.md`** + **two-way `ListEntityVersions` reconciliation (`ECHO-121`)** (re-indexing tombstones for visible works and deleting live points for invisible works regardless of matching versions).

#### `Decision 9.3` — Global 10% Retry Budget & Priority Load Shedding Mechanics — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — enforce a rolling **10% Retry Budget** per downstream Tonic client (capping outage load amplification at `<= 1.1×`) paired with lightweight, **env-configurable 3-Tier Static Concurrency Bulkheads** (`tokio::sync::Semaphore::try_acquire()`) cleanly separating failure domains into **Tier 1 — Core (Postgres/Redis/Auth, shed LAST)**, **Tier 2 — Vector & Deep Graph (Qdrant/OpenCLIP/Graph, shed SECOND)**, and **Tier 3 — AI/LLM & Bulk Jobs (`AgentService`/`vLLM`/MAL Import, shed FIRST)**. Caps live in `BackendSettings` (generous by default, calibrated via pre-launch k6 load testing on actual EU production hardware rather than guessed numbers), emitting `in_flight`, `shed_total`, and `retry_budget_exhausted` metrics so graduating to Adaptive Concurrency Limits (AIMD/Vegas) at Growth is optional and data-driven. Rejected Option B (Day-1 AIMD/Vegas risks false-positive shedding at low Launch QPS). Phase 9 is complete.

### Study & Reference Links
- System Design Primer — [Availability vs. Consistency (CAP Theorem)](https://github.com/donnemartin/system-design-primer#availability-vs-consistency-cap-theorem) · [Consistency Patterns](https://github.com/donnemartin/system-design-primer#consistency-patterns) · [Availability Patterns](https://github.com/donnemartin/system-design-primer#availability-patterns) · [Asynchronism](https://github.com/donnemartin/system-design-primer#asynchronism) · [Communication](https://github.com/donnemartin/system-design-primer#communication)
- AWS Builders' Library — [Timeouts, Retries, and Backoff with Jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) · [Using Load Shedding to Avoid Overload](https://aws.amazon.com/builders-library/using-load-shedding-to-avoid-overload/)
- Google SRE Book — [Handling Overload](https://sre.google/sre-book/handling-overload/) & [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)
- Cache Stampede & Sync — [Optimal Probabilistic Cache Stampede Prevention (XFetch Paper)](https://cseweb.ucsd.edu/~avattani/papers/cache_stampede.pdf) · [Qdrant Documentation](https://qdrant.tech/documentation/) · [NATS JetStream Consumers](https://docs.nats.io/nats-concepts/jetstream/consumers)

---

## Phase 10 — Security Architecture, STRIDE Threat Model, Secrets & Privacy/GDPR

**Status:** `[Decided]`

*Verification notes (Phase 10 research — 2025–2026):*
- Verified **Rust XML & Gzip Upload Safety**: `quick-xml` streaming pull-parser (`read_event_into`) does not resolve external DTDs/URLs (inherently immune to XXE and Billion Laughs when no custom DTD entity expander is attached), while `flate2::read::GzDecoder` has **no built-in decompression cap** — wrapping it in `.take(MAX_DECOMPRESSED_BYTES + 1)` is mandatory to neutralize `.xml.gz` zip bombs!
- Verified **SEO-Safe Anti-Scraping**: Allowlist legitimate crawlers using Cloudflare's cryptographically verified `cf.client.bot` (reverse+forward DNS verified — never raw `User-Agent` matching!), serve SEO pages via SSR/ISR HTML so Googlebot doesn't need to crawl `/graphql` directly, disable GraphQL introspection, cap depth/complexity/cursor limits (`first <= 50`), and keep optional persisted-query allowlisting ready at Growth.
- Verified **Secrets & Internal mTLS Stack (`R-06`):** Separated static/bootstrap secrets (`SOPS + age` zero-server GitOps encryption vs. `Infisical` / `OpenBao`) from internal service-to-service mTLS (**App-Native `cert-manager` Internal CA mTLS + Per-Method Rust Interceptor + Calico `NetworkPolicy`**, skipping Istio Ambient at launch because Istio `ztunnel` is L4-only and hides client certificates from `postgres_service`'s per-method interceptor unless an extra L7 Waypoint proxy is added, while OVHcloud Managed PostgreSQL sits outside the cluster and requires explicit `sslmode=verify-full` + pinned OVHcloud CA anyway).
- Verified **GDPR Article 17 Right-to-Erasure Across Backups (`Q-13`, `R-21`):** Confirmed UK ICO & EU DPA guidance accepts placing rolling DR-only backups **"beyond use"** until deterministic store-enforced expiry (`<= 30 days`) paired with an automated post-restore **erasure replay ledger** (classified accurately as minimal, purpose-limited pseudonymized personal data under GDPR Recital 26) verified in quarterly restore drills — avoiding the DEK key-backup paradox while keeping watchlists queryable in plain SQL.

### 10.1 Formal STRIDE Threat Model

| Threat Category | Concrete Attack on Echora | Defense-in-Depth Control |
|---|---|---|
| **S — Spoofing** | Attacker fakes `X-Forwarded-For` / `User-Agent: Googlebot` to dodge rate limits; OAuth login CSRF/state fixation; forged internal gRPC call | Origin ingress overwrites client IP headers (`BACKEND_TRUSTED_PROXY_CIDRS` only); Cloudflare verified `cf.client.bot`; OAuth 2.0 **PKCE + signed `state` nonce** + `HttpOnly; Secure; SameSite=Lax` cookie + CSRF header; private VPC + internal mTLS. |
| **T — Tampering** | Client tampers with GraphQL pagination cursor or `imgproxy` dimensions (`/w:9999/h:9999/`) to OOM the image server; forged `anime.deleted` event | `PostgresService` validates opaque cursor sort/filter integrity; **mandatory HMAC-SHA256 signing** on all `imgproxy` preset URLs; NATS NKey/JWT ACLs ensure **only `postgres_service`** can publish `ANIME_EVENTS` (and `vector_service` verifies deletes via `GetAnime` read-back!). |
| **R — Repudiation** | Disputed account deletion / GDPR erasure claim; unauthorized admin refresh flood | Structured audit log (non-PII `user_id` hash, action, timestamp, trace ID) for auth, OAuth linking, and GDPR erasure; Temporal workflow history provides immutable proof of `UserErasureWorkflow` execution. |
| **I — Information Disclosure** | CDN caches Alice's `viewerEntry` and serves it to Bob; GraphQL introspection exposes internal schema; stack traces or OAuth tokens leak in logs/DB | Explicit Cloudflare `http.cookie contains "echora_session"` Cache Bypass Rule + `Cache-Control: private, no-store`; prod introspection OFF; generic client error codes (`INTERNAL_ERROR`); **PII/secret log scrubber** (zero cookies, tokens, emails, or raw `Authorization` headers in logs/OTLP traces); application-level encrypted OAuth tokens in `UsersService`. |
| **D — Denial of Service** | Deep nested GraphQL queries; **Gzip/XML bombs** on `/api/v1/library/import` (`.xml.gz`); **image pixel bombs** on `/api/v1/search/visual`; `aiSearch` GPU flood | `async-graphql` hard depth/complexity/alias caps + batching OFF; Axum `5 MiB` body cap + `flate2::GzDecoder::take(25 MiB + 1)` + `quick-xml` streaming pull-parser (zero XXE/Billion Laughs); `imagesize` header check before pixel decoding; 3-Tier concurrency bulkheads (`Decision 9.3`) + Cloudflare WAF + quotas. |
| **E — Elevation of Privilege** | Compromised `crates/backend` pod tries to write directly to Catalogue Postgres, call `DeleteAnime`, or start arbitrary Temporal workflows | Strict least-privilege service identities: `crates/backend` holds **zero** Postgres, NATS, Redis, or Temporal credentials in Milestone 1 (only its own `echora-internal-ca` client cert); `postgres_service` enforces a CI-tested per-method mTLS allowlist rejecting all write/delete/admin RPCs from `sa/backend`; Temporal trusts only separate `echora-temporal-ca` certs; workload `ServiceAccount`s have zero K8s `Secret` RBAC read access. |

### 10.2 Hardening Untrusted File Uploads & Anti-Scraping Without Hurting SEO

1. **MAL List Import (`POST /api/v1/library/import` — `.xml` / `.xml.gz`):**
   - **Layer 1 (HTTP body cap):** Axum `DefaultBodyLimit` rejects raw uploads `> 5 MiB` before reading.
   - **Layer 2 (Gzip-bomb cap):** Wrap `flate2::read::GzDecoder` in `.take(25 * 1024 * 1024 + 1)` (`25 MiB + 1 B`) — aborts immediately with `413 Payload Too Large` if decompressed bytes exceed `25 MiB` (a 10,000-anime MAL XML export is typically `~2–4 MiB`).
   - **Layer 3 (Zero XXE / Billion Laughs):** Parse iteratively with Rust **`quick-xml`** (`read_event_into`) with zero DTD/external-entity resolution and hard row cap (e.g., max `15,000` anime rows per upload).
2. **Visual Search Upload (`POST /api/v1/search/visual`):**
   - `5 MiB` HTTP cap + magic-byte validation (`JPEG`/`PNG`/`WebP` only) + **`imagesize`** header inspection rejecting pixel bombs (`> 4096×4096` or `> 16 MP`) before any pixel decoding touches RAM.
3. **Anti-Scraping Without Hurting SEO (`Googlebot` / `Bingbot`):**
   - **SEO Pages via SSR/ISR HTML:** Serve public anime/character pages as rendered HTML so legitimate search engines index Echora cleanly without hammering `/graphql`.
   - **Verified Bots Only:** Cloudflare WAF allowlists **verified** crawlers (`cf.client.bot` — reverse+forward DNS verified), never trusting raw `User-Agent: Googlebot` headers.
   - **GraphQL Extraction Friction:** Introspection disabled in prod, opaque cursor pagination capped at `first <= 50` (no `OFFSET` scraping!), query depth/complexity caps, and optional **Persisted-Query Allowlisting** (`allow_only_persisted_queries`) ready to flip on if aggressive scraper farms target curated AI synopses or Knowledge Graph edges at Growth.

### 10.3 Five-Layer Day-1 Security Architecture (Secrets, Origin Lockout, Datastore Auth, Containers & True mTLS)

Echora enforces **defense-in-depth from Day 1** across five layers (zero "add security later" shortcuts):

1. **Layer 1 — Edge → Origin Lockout (Prevents Direct-IP Bypass):**
   - EU cloud firewall drops **100%** of public internet traffic to origin port `443` except **Cloudflare & BunnyCDN official IP ranges**.
   - **Cloudflare Authenticated Origin Pulls (mTLS)** verifies Cloudflare's client certificate at the Origin Ingress so nobody can bypass Cloudflare WAF even if they discover the origin IP.
2. **Layer 2 — Private Network & Default-Deny Firewalling:**
   - Zero public IPs for all internal services (`postgres_service`, `vector_service`, `agent_service`, `enrichment_service`, `update_service`, `users_service`, Postgres, Qdrant, Redis, NATS, Temporal).
   - **Default-Deny Kubernetes `NetworkPolicy`:** All pod-to-pod traffic is blocked by default; only exact required edges are allowlisted (e.g., `crates/backend` → `postgres_service:8004`, never Postgres `:5432` directly).
3. **Layer 3 — Mandatory Least-Privilege Datastore Authentication & External TLS (Never Trust the Network Alone):**
   - **OVHcloud Managed PostgreSQL (Catalogue + M5 `users_db`) & Future Managed Valkey:** Hosted on private vRack subnet (`10.20.16.0/24`, OpenStack Security Group restricted strictly to MKS workers `10.20.0.0/20`). All clients connect with **`scram-sha-256`** isolated DB roles (app roles hold zero `DROP`/`ALTER` DDL privileges; only migration jobs hold DDL rights) and mandatory **`sslmode=verify-full`** verifying the pinned OVHcloud cluster CA (`sslrootcert`) — **never** OVHcloud's UI default `sslmode=require` (which does not verify server identity!).
   - **In-Cluster Datastores:** Protected by Calico `NetworkPolicy`, per-service datastore auth, and TLS from `echora-internal-ca` where supported:
     - **NATS JetStream (`:4222`):** NKey/JWT accounts (`postgres_service` = publish-only on `ANIME_EVENTS`; `vector_service` = durable pull consumer only; `crates/backend` has zero NATS access in M1) + NATS TLS.
     - **Qdrant (`:6334`):** API key auth (separate read-only key for search replicas vs. read-write key for indexing replicas; `vector_service` only) + Qdrant TLS.
     - **Internal Cache Redis (`:6379`):** Scoped ACLs for `enrichment_service` (DB 0), `vector_service` (DB 1), and `agent_service` (DB 2) only; `crates/backend` has zero Redis credentials in M1.
     - **Temporal (`:7233`) & Temporal PG 16 (`:5432`):** Dedicated `echora-temporal-ca` frontend/internode mTLS (`requireClientAuth: true`, certs issued strictly to `update-service`, `agent-service`, and private `temporal-ui`) + isolated `scram-sha-256` role & TLS on Temporal PG 16.
4. **Layer 4 — Secrets Management, Container Hardening & Encryption at Rest:**
   - **Secrets & Workload RBAC Isolation (`R-06`):** **`SOPS + age`** encrypted files in Git (upgradable to `Infisical`/`OpenBao` + ESO later). **Every service runs under its own dedicated Kubernetes `ServiceAccount` matching its certificate SPIFFE URI SAN; zero workload `ServiceAccount`s in `echora-prod` hold `get`, `list`, or `watch` RBAC permissions on `Secret`s (only `cert-manager` and the reloader controller may read Secrets); each Deployment mounts only its own certificate Secret read-only — enforced by a CI Helm-manifest check!**
   - **Containers & Supply Chain:** Non-root (`USER 65532`), read-only root filesystem (`readOnlyRootFilesystem: true`), drop `ALL` Linux capabilities, minimal `distroless`/scratch images for Rust (no `bash`/`curl`), pinned lockfiles (`Cargo.lock`, `uv.lock`), and `Trivy` CVE scanning in CI.
   - **Encryption at Rest:** Encrypted EU cloud block volumes/backups (AES-256) + application-level AES-256-GCM encryption **strictly for M5 `user_oauth_links` access/refresh tokens** (one rotated application KEK — watchlists and scores stay plain queryable SQL per `Decision 10.3`).
5. **Layer 5 — App-Native Per-Service mTLS (`cert-manager` Internal CA) & Per-Method gRPC Authorization (`R-06`, No Istio at Launch):**
   - **Internal PKI & Single Rotation Path:** `cert-manager` (already deployed in Wave-0 for Origin TLS) runs a private internal CA (`echora-internal-ca`) issuing one `Certificate` Secret per service (`duration: 720h` / 30 days, `renewBeforePercentage: 33` ≈ 10-day overlap, canary alert `< 14 d`) carrying URI SAN **`spiffe://echora.internal/ns/echora-prod/sa/<service>`** and DNS SANs. Shared TLS loaders live once in **`crates/common`** (Rust `tonic`) and once in **`libs/common`** (Python `grpc.aio`). Local dev (`ENVIRONMENT=development`) may run plaintext when TLS paths are unset; every non-development environment **fails fast at startup** if TLS certs/CA are missing. Because Python `grpcio` client channels (`ssl_channel_credentials`) and Tonic channels hold fixed certs for their lifetime, **one single rotation mechanism** covers all servers and clients in both languages: **automatic zero-downtime rolling restart on Secret update via Reloader** (`maxUnavailable: 0` + `preStop.sleep: 10s`), validated by a staging renewal test (§12.4).
   - **Per-Method Authorization on `PostgresService` (`postgres_integration_architecture_decision.md`):** A Tonic/Tower interceptor extracts the caller's DER cert via `request.peer_certs()`, parses the SPIFFE URI SAN (`x509-parser`), and checks `(caller, full_grpc_method_path)` against one static Rust allowlist (`Status::unauthenticated` on missing/invalid cert; `Status::permission_denied` + structured audit log on unlisted pair). **Bidirectional CI contract test** against the compiled `FileDescriptorSet` asserts: (a) every RPC method on `PostgresService` appears in the allowlist, (b) every allowlist entry names an existing RPC method (catching stale grants after renames), and (c) `backend` holds zero write/delete/admin RPCs (`backend` = read-only; `update-service` = refresh/writes/merges/deletes/`RecordMirroredImage`; `vector-service` = `GetAnime`/`GetEpisode`/`GetCharacter`/`ListEntityVersions`; `agent-service` = agent field/judgment RPCs + reads; `review-page` = review/approval/correction/feel-pass RPCs).
   - **All Other Internal gRPC Servers:** `vector_service:8001`, `enrichment_service:8002` (prerequisite: remove `RunPipeline` per `ECHO-123` before any shared deployment), `agent_service:8005`, `update_service:8006` (`sa/backend` only), and M5 `users_service:8008` (`sa/backend` only) require `echora-internal-ca` client certs and verify caller SPIFFE URI SANs against their allowed-caller lists. Defer a service mesh until service/language count makes shared TLS helpers harder to operate than a mesh control plane.

### 10.4 Privacy, Data Classification & Milestone 5 GDPR Right-to-Erasure (Article 17 — `Q-13`, `R-21`)

- **Data Classification:**
  - **Class 0 (Public Catalogue — Non-PII):** Anime, characters, episodes, studios, public ratings, Knowledge Graph, AI synopses/feel terms. Exempt from user erasure.
  - **Class 1 (Operational Metadata):** Hashed/truncated IP logs, OTLP traces (strictly scrubbed of cookies, emails, OAuth tokens, and raw query PII; max `<= 30 day` retention).
  - **Class 2 (User Personal Data — Milestone 5 `UsersService`):** Email, password hash (Argon2id), OAuth provider user IDs & AES-256-GCM encrypted OAuth tokens, watchlists, scores, AI taste summary (stored as plain queryable SQL so statistics and recommendations work without per-user DEKs).
- **Account Deletion (`UserErasureWorkflow` via Temporal — Durable & Idempotent, Run by `users_service`):**
  1. **Immediate Auth Kill:** `users_service` revokes & unlinks all `auth_valkey` keys (`user:<id>:*`, `session:*`) so the user is logged out across every replica in `< 1 s`.
  2. **Cancel Active User Jobs:** Cancel any running MAL import, provider sync, or taste-summary Temporal workflows for `user_id`.
  3. **Hard-Delete Live Data:** Application-orchestrated cascade deleting all live `users_db` PostgreSQL rows (`users`, `user_oauth_links`, `user_watchlist_entry`, `user_taste_profile`, `custom_lists`, activity logs).
  4. **Historical Backups ("Beyond Use" + Store-Enforced Expiry + Automated Replay Ledger — `Decision 10.3`):**
     - Rolling backups (`14-day` OVHcloud Business PITR + `30-day` nightly `age`-encrypted `pg_dump` in Cloudflare R2) are locked strictly for disaster recovery ("beyond use") and expire deterministically via **R2 Object Lifecycle rules** (`30 days`). **Hard rule:** never apply a bucket lock / WORM retention longer than the erasure window on the `users_db` backup prefix or erasure-ledger bucket (WORM locks in §12.2 apply strictly to public catalogue seed releases in `echora-seed`).
     - Write a minimal, purpose-limited **erasure replay ledger** record (`erasure_id`, `user_id`, `erased_at`, `expires_at = erased_at + 35 days`) to an isolated encrypted store outside the `users_db` backup, auto-deleted by lifecycle at `expires_at`. Under **GDPR Recital 26**, because `user_id` links to rows inside 30-day backups, this ledger is **minimal pseudonymized personal data** (never labeled "non-PII") — strictly purpose-limited to preventing account resurrection on restore and disclosed in the privacy notice and record of processing.
     - **Mandatory Restore Order (Asserted in Quarterly Drills):** Restore `users_db` with `users_service` and all user-touching workers **stopped** (preventing restored accounts from emitting outbox events or starting jobs) → run `replay_erasure_ledger` → assert `0` resurrected rows for every active ledger ID → only then start `users_service` and enable traffic.
- **Per-Store User-Data Erasure & Retention Ceiling (Basis for Privacy Notice):**

| Store Holding User Data / `user_id` | Erasure Path or Store-Enforced Expiry | Max Retention After Deletion |
|---|---|---|
| **`users_db` (Live PostgreSQL)** | Immediate hard-delete cascade in `UserErasureWorkflow` | Immediate (`< 1 min`) |
| **`auth_valkey` (Sessions & OAuth State)** | Immediate revocation & unlink by `users_service` | Immediate (`< 1 s`) |
| **`users_db` Backups (OVH PITR + R2 Dumps)** | DR-only ("beyond use"); `14 d` PITR / `30 d` R2 lifecycle rule (no lock `> 30 d`); scrubbed by `replay_erasure_ledger` if restored | `<= 30 days` |
| **Logs & Traces (`Loki`, `Tempo`)** | PII-scrubbed at ingest; store-enforced retention cap | `<= 30 days` |
| **Temporal Workflow Histories** | `echora` namespace retention counted from workflow close | `7 days` after close |
| **NATS `NOTIFICATION_EVENTS`** | JetStream max-age retention | `3 days` |
| **Erasure Replay Ledger (Isolated S3/R2)** | Purpose-limited minimal personal data (Recital 26); lifecycle-deleted at `expires_at` | `35 days` (`30 d` backup + `5 d` margin) |

### 10.5 Authentication, Session Lifecycle & Multi-Provider OAuth Architecture

Following OWASP 2025–2026 Authentication & Session Management guidance, authentication lives natively inside **`users_service` (Rust)** rather than an external Java/Go IdP or per-MAU SaaS — keeping `$0` per-user auth cost, 100% EU data sovereignty, native integration with `UserErasureWorkflow` (`Decision 10.3`), and first-class support for MAL/AniList OAuth refresh-token storage:

1. **Opaque Session Cookies (Never JWTs in `localStorage`):**
   - Cookie name: **`__Host-echora_session`** (`__Host-` prefix enforces HTTPS `Secure`, `Path=/`, and forbids `Domain=` subdomain injection; paired with **`HttpOnly; SameSite=Lax`**; matches Cloudflare's `http.cookie contains "echora_session"` cache-bypass rule!).
   - Token format: **256-bit cryptographically random opaque token** (`32` bytes base64url); **only its SHA-256 hash** is stored in **`auth_valkey`** (`noeviction` + HA), so even a Valkey memory dump cannot hijack live sessions.
   - Lifecycle: Rotate session ID on every login/privilege change (stops session fixation), `7–14 day` idle timeout / `90 day` absolute ceiling, **`< 1 ms` instant revocation** on logout/password reset/GDPR erasure, plus **"Sign out all devices"** (`user:<id>:sessions` set).
2. **Passwords, Brute-Force Defense & Transactional Email:**
   - **Argon2id** hashing (`min_length >= 12`, no arbitrary complexity rules that push users to weak patterns), constant-time dummy Argon2id verification on unknown emails (blocks email-enumeration timing attacks), and per-IP + per-email-blind-index lockout / Turnstile challenge after 5 failed tries.
   - Email verification & password reset use single-use hashed random tokens (`15–30 min` TTL) sent via an EU transactional email provider (e.g., Scaleway TEM / Brevo EU). Optional future Passkeys via Rust `webauthn-rs`.
3. **Social Login (OIDC Client) & Multi-Provider Linking (OAuth 2.0):**
   - **Social Login (`Google`, `Apple`, `Discord`) — OIDC Client (`openidconnect` Rust crate):** Uses OpenID Connect Authorization Code + **PKCE (`S256`)** + signed short-lived `state` + `nonce` stored in `auth_valkey`. `users_service` verifies the provider's signed `id_token` server-side and immediately issues Echora's own `__Host-echora_session` opaque cookie (the provider's JWT never reaches the browser). Echora does **not** run its own OIDC *Provider* (Keycloak/Hydra), since there is no third-party "Sign in with Echora" or multi-product SSO requirement.
   - **Anime Provider Linking (`MAL`, `AniList`, `Kitsu`) — Plain OAuth 2.0 (`oauth2` Rust crate):** These APIs do not support OIDC; `users_service` runs Authorization Code + PKCE (`S256`) + signed `state` nonce and fetches `/users/@me`. **Account-Takeover Guard:** Linking requires an **already-authenticated Echora session** before attaching AES-256-GCM encrypted OAuth access/refresh tokens to `user_oauth_links` (`UNIQUE (provider, external_user_id)` mapping multiple providers cleanly to 1 single `user_id`).
4. **CSRF, Sole `auth_valkey` Ownership & Outage Degradation (`R-21`):**
   - Mutations (`/graphql` POST, `/api/v1/library/import`, `/auth/*`, `/api/v1/refresh-hint`) enforce `SameSite=Lax` + strict `Origin` header check (`https://echora.app`) + custom request header **`X-Echora-Client`** (`X-Requested-With` removed).
   - **One-owner-per-store session validation:** **`users_service` alone reads and writes `auth_valkey`** (`crates/backend` never holds `auth_valkey` credentials or network access!). On authenticated M5 requests, `crates/backend` calls **`UsersService.ValidateSession`** over app-native `cert-manager` mTLS (`users_service:8008`, verified caller SAN `sa/backend`) with no local session cache by default (`< 1 ms` intra-VPC, preserving `< 1 s` instant logout/revocation).
   - **Graceful outage degradation (`R-02`):** If `UsersService.ValidateSession` fails or times out during a public catalogue request (`anime(id)`, `browseAnime`, `search`), `crates/backend` **continues as anonymous** — serving public catalogue data normally and returning personal fields (`viewer`, `viewerEntry`) as `null` with `errors[]` and `Cache-Control: no-store` so a `users_service` outage never takes down public discovery.

### 10.6 Phase 10 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 10.1` — STRIDE Threat Model, Upload Hardening & SEO-Safe Anti-Scraping — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 10.1 STRIDE controls (trusted proxy IP overwrite, OAuth PKCE + signed `state` nonce, HMAC-signed `imgproxy` URLs, log/trace PII scrubbing, and least-privilege BFF identities with zero direct Postgres credentials), Section 10.2 upload defenses (`5 MiB` body cap + `flate2::GzDecoder::take(25 MiB + 1)` + streaming `quick-xml` without DTD/entity expansion against Gzip/XXE/Billion-Laughs bombs on MAL `.xml.gz` imports; `5 MiB` + magic-byte + `imagesize` header pixel-bomb check on visual search), and SEO-safe anti-scraping (SSR HTML for public pages, Cloudflare AI Crawl Control + verified search-engine allowlist, prod introspection off, opaque cursor cap `first <= 50`, and Trusted Documents allowlist per `Decision 3.1B`).

#### `Decision 10.2` — Day-1 Five-Layer Security, Secrets Management & App-Native mTLS (`R-06`) — `[Decided]` → Option A (`cert-manager` Per-Service mTLS + Rust Per-Method Interceptor + Calico `NetworkPolicy`, No Istio at Launch)

> **Decision (`[Decided]`):** Adopt **Option A** — full **5-layer Day-1 Zero-Trust security** with zero service-mesh overhead at launch, aligned with `postgres_integration_architecture_decision.md`: (1) EU cloud firewall allowing only Cloudflare/BunnyCDN IPs + **Cloudflare Authenticated Origin Pulls (mTLS)**, (2) zero public IPs + default-deny Calico **`NetworkPolicy`**, (3) mandatory per-service auth + TLS on every datastore (OVHcloud Managed PostgreSQL & M5 Valkey on private vRack with **`sslmode=verify-full`** + pinned OVHcloud CA; isolated `scram-sha-256` roles, NATS NKey/JWT, Qdrant RO/RW API keys, and dedicated **`echora-temporal-ca`** mTLS on Temporal `:7233` replacing Topic 5's unbacked JWT mapper), (4) **`SOPS + age`** encrypted GitOps secrets + strict workload RBAC isolation (**1 ServiceAccount per service, zero workload `Secret` `get`/`list`/`watch` RBAC, own cert Secret mounted only — CI-checked on Helm manifests**) + hardened non-root/read-only `distroless` containers + `Trivy` CI scanning, and (5) **app-native per-service mTLS via `cert-manager` (`echora-internal-ca`, `spiffe://echora.internal/ns/echora-prod/sa/<service>`, `duration: 720h`, `renewBeforePercentage: 33`, single Reloader rolling-restart rotation across Rust `crates/common` and Python `libs/common`, fail-closed outside `development`)** feeding `postgres_service`'s **bidirectional CI-tested per-method Rust interceptor** (and caller-SAN checks on all other gRPC servers; `RunPipeline` removed per `ECHO-123` before shared deploy). Rejected Option B (Istio Ambient + Waypoint L7 proxy adds mesh/waypoint ops & double-hop latency for ~7 services in 2 languages) and Option C (split read/write ports cannot cleanly isolate `agent_service`'s narrow write subset). Defer any service mesh until service/language count justifies it.

#### `Decision 10.3` — Milestone 5 GDPR Right-to-Erasure, Backup Handling & Session Ownership (`Q-13`, `R-21`) — `[Decided]` → Option A (Live Delete + "Beyond Use" Backups + Automated Replay Ledger)

> **Decision (`[Decided]`):** Adopt **Option A** — orchestrate GDPR Article 17 deletions via a durable, idempotent Temporal **`UserErasureWorkflow`** owned by `users_service` (immediate `< 1 s` `auth_valkey` session kill → cancel active user workflows → hard-delete all live `users_db` rows), keep rolling backups strictly DR-only ("beyond use") with store-enforced deterministic expiry (`14 d` OVHcloud PITR; `30 d` R2 Object Lifecycle rule with no bucket lock outlasting the erasure window), and maintain an isolated **erasure replay ledger** (classified accurately under GDPR Recital 26 as minimal, purpose-limited pseudonymized personal data, auto-deleted at `35 days` and disclosed in the privacy notice) automatically replayed during every restore **with `users_service` and user workers stopped** and verified in quarterly restore drills. Encrypt **only OAuth access/refresh tokens** (`user_oauth_links`, AES-256-GCM with one rotated application KEK) so watchlists and scores remain plain queryable SQL. Enforce sole `auth_valkey` ownership in `users_service` (`crates/backend` validates sessions via `UsersService.ValidateSession` over mTLS, degrading gracefully to anonymous on outage per `R-02`). Rejected Option B (per-user DEK crypto-shredding introduces key-backup expiry traps, key-store fragility, and prevents SQL watchlist stats).

#### `Decision 10.4` — Authentication & Session Architecture — `[Decided]` → Option A (Built-In Rust Auth in `users_service`)

> **Decision (`[Decided]`):** Adopt **Option A** — implement authentication natively inside **`users_service` (Rust)** using **`Argon2id`**, **OIDC Client (`openidconnect`)** for Google/Apple/Discord social login + **OAuth 2.0 (`oauth2`) + PKCE (`S256`) + signed `state` nonce** for authenticated multi-provider linking (`MAL`/`AniList`/`Kitsu`) (no self-hosted OIDC *Provider* needed), **OWASP `__Host-echora_session`** `HttpOnly; Secure; SameSite=Lax` cookies holding 256-bit random opaque tokens (stored SHA-256-hashed in HA `auth_valkey` for `< 1 ms` instant revocation & rotation on login), CSRF `Origin` + custom-header checks, EU transactional email for verification/reset, and optional future Passkeys (`webauthn-rs`). Rejected Option B (`Ory Kratos` extra Go IdP/schema sync overhead) and Option C (`Clerk` US residency + steep per-MAU cost while still requiring custom MAL/AniList OAuth linking). Phase 10 is complete.

### Study & Reference Links
- System Design Primer — [Security](https://github.com/donnemartin/system-design-primer#security)
- OWASP — [GraphQL Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/GraphQL_Cheat_Sheet.html) · [XML External Entity (XXE) Prevention](https://cheatsheetseries.owasp.org/cheatsheets/XML_External_Entity_Prevention_Cheat_Sheet.html) · [Threat Modeling (STRIDE)](https://owasp.org/www-community/Threat_Modeling_Process)
- IETF — [OAuth 2.0 for Browser-Based Applications](https://datatracker.ietf.org/doc/html/draft-ietf-oauth-browser-based-apps)
- Rust & Cloud Security — [quick-xml](https://docs.rs/quick-xml/) · [SOPS + age](https://getsops.io/) · [cert-manager](https://cert-manager.io/docs/) · [tonic TLS & `peer_certs`](https://docs.rs/tonic/latest/tonic/struct.Request.html) · [OVHcloud PostgreSQL TLS (`verify-full`)](https://docs.ovhcloud.com/en/guides/public-cloud/databases/postgresql-connect-cli) · [OpenBao](https://openbao.org/) · [GDPR Article 17 (Right to Erasure)](https://gdpr-info.eu/art-17-gdpr/)

---

## Phase 11 — Deployment Topology, Autoscaling, Zero-Downtime Rollouts & Rollback

**Status:** `[Decided]`

*Verification notes (Phase 11 research — 2025–2026):*
- Verified **Full Cloud Kubernetes Landscape (EU Managed vs. Self-Managed vs. AWS/GCP/Azure in Europe)**:
  - **OVHcloud MKS (France/Germany):** `€0` Free single-AZ control plane (flat fee for multi-AZ Standard), native autoscaling, NVIDIA L4 **`~€0.68/hr`**, largely unmetered EU egress, all-in-one EU VPC (compute + GPU + storage + S3 + optional Managed PG).
  - **Scaleway Kapsule (France/Netherlands/Poland):** **`€0`** managed control plane, native autoscaling, per-minute billing, NVIDIA L4 **`~€0.85/hr`** (`L40S ~$1.61/hr`), free/generous EU egress, all-in-one EU VPC.
  - **UpCloud Managed K8s (EU):** Free dev control plane (hourly HA prod), NVIDIA L4/L40S/Blackwell GPUs, zero-cost egress (Fair Transfer Policy).
  - **Hetzner + `Talos Linux`/`k3s` (Self-Managed):** Lowest raw hardware cost (dedicated GPU boxes starting `~€184/mo` + `20 TB` traffic), **but** no first-party managed K8s or native autoscaler → **`6–12+ hrs/month`** solo-dev ops overhead (community Cluster Autoscaler, CCM/CSI volume detach debugging, control-plane upgrades) vs. **`1–2.5 hrs/month`** on Managed K8s!
  - **US Hyperscalers in Europe (`AWS EKS Auto Mode`, `GCP GKE Autopilot`, `Azure AKS`):** `$0.10/hr` (`~$73/mo`) control plane (note: **GKE Autopilot** offsets 1 cluster via a `$74.40/mo` credit and offers serverless pod-spec L4 GPU autoscaling; **AWS EKS** charges `$438/mo` Extended Support if versions lag; **Azure AKS** Free has no SLA, Standard `$73/mo`, Automatic `~$117/mo`) — all three carry steep **`€0.08–€0.11/GB` EU internet egress + cross-AZ fees**.
- Verified **CloudNativePG (CNPG) for PostgreSQL 18 on Kubernetes**: CNCF-hosted operator providing native streaming replication (`-rw` primary + `-ro` read-replica Kubernetes Services), built-in **`PgBouncer` `Pooler` CRD** that automatically repoints on LSN-fenced primary failover, and native Barman/WAL-G object-storage backups — compared against European Managed PostgreSQL.
- Verified **Zero-Downtime Rollouts & Migrations**: PostgreSQL **Expand → Backfill → Cutover → Contract** (`CREATE INDEX CONCURRENTLY`, `SET lock_timeout = '5s'`), **Qdrant Collection Aliases** for atomic blue/green vector cutovers (`anime_alias → anime_v2`), and Kubernetes native **`lifecycle.preStop.sleep`** (GA since K8s 1.30 — works inside shell-less `distroless` Rust containers!) paired with `maxUnavailable: 0` + Rust `CancellationToken`/`TaskTracker`.

### 11.1 Lean European Kubernetes Topology (Launch Right-Sized)

Running **one lean Managed Kubernetes cluster (`OVHcloud MKS` Free 1-AZ control plane, `€0/mo`, `99.5%` control-plane SLA)** from Day 1 fits Echora's multi-node launch footprint (2 independently sized CPU nodes, optional dedicated search GPU, weekly batch LLM GPU pool, cross-host rolling deploys, managed LB, and SSR web server) without Docker Compose's single-host ceiling, while pruning Day-1 complexity (no permanent second staging cluster, no Istio mesh at launch per `Decision 10.2`, no KEDA, no Chaos Mesh, no BFF L2 Valkey, and 1 NATS server). *(Cross-doc follow-up: `agent_service.md` "Production" still cites Compose and should be synced by its owner.)*

- **Documented Launch Platform Risks:**
  1. **Control-plane `99.5%` SLA:** Running pods continue serving traffic during an MKS control-plane blip; only scheduling, scaling, and deploys pause.
  2. **Stateful single-attach PVC failover (~5–6 min):** Qdrant, NATS, and single-node monitoring use single-attach block volumes; on an ungraceful node death, Kubernetes waits ~5–6 minutes before detaching/rescheduling unless an operator marks the node out of service (included in the runbook; verify OVHcloud CSI behavior during pre-launch staging).
  3. **Kubernetes version upgrades:** Even on managed MKS, minor Kubernetes upgrades happen several times a year and must be budgeted in solo-ops time.

```mermaid
flowchart TB
    Edge["Cloudflare (Web/API) + BunnyCDN (Media)<br/>+ Authenticated Origin Pulls (mTLS)"]

    subgraph Cluster["EU Kubernetes Cluster (App-Native cert-manager mTLS + Calico NetworkPolicy)"]
        GW["Envoy Gateway (Kubernetes Gateway API)<br/>LeastRequest / Peak EWMA + Outlier Detection"]

        subgraph Stateless["CPU Worker Pool (2 Nodes Launch — Independently Sized)"]
            Web["web SSR Server (2→N pods)<br/>Golden Helm Chart"]
            BFF["crates/backend (2→N pods)<br/>:8000 public, :8007 SSR, distroless"]
            PGSvc["postgres_service (2→N pods)"]
            VecSearch["vector_service [search role]<br/>(CPU if benchmark passes)"]
            VecIdx["vector_service [indexing role]<br/>(1 pod CPU trickle, no KEDA)"]
            Agent["agent_service (2→N pods;<br/>agent-model scaled to 0 outside batch)"]
            ImgP["imgproxy (2→N pods)"]
            Update["update_service (1 pod launch, :8006)"]
            Temporal["Temporal Server (1 pod, :7233)"]
            Users["users_service (M5, isolated)"]
        end

        subgraph GPU["Isolated GPU Pools (Never Shared — Zero MPS/Time-Slicing)"]
            SearchGPU["Optional Search GPU (l4-1-gpu)<br/>vector_service [search] ONLY if CPU benchmark misses"]
            BatchGPU["Weekly Batch / M3 LLM Pool (l40s-1-gpu)<br/>0→1 via OVH API in M1–M2; 1→2+ behind llm-d in M3+"]
        end

        subgraph Stateful["Stateful Data Tier (Isolated PVCs / Managed)"]
            PGCat[("Catalogue PG (19 or 18 fallback) + PgBouncer<br/>Managed Business HA (verify-full)")]
            PGTemporal[("Temporal PG 16 (In-Cluster StatefulSet)<br/>512 shards, 7d retention, isolated PVC")]
            PGUsers[("Users PG (M5 Isolated, verify-full)")]
            Qdrant[("Qdrant (Float16 RAM)<br/>Collection Aliases")]
            RedisCache[("Valkey L2 Cache (Deferred at Launch)<br/>Added only when >4 pods or PG trigger")]
            RedisAuth[("Managed Valkey Auth (M5)<br/>(noeviction + HA)")]
            NATS[("NATS JetStream<br/>(1 node launch → 3-node R3 Growth)")]
        end
    end

    Edge --> GW --> Web -->|":8007"| BFF
    GW -->|":8000"| BFF
    Edge -->|"cdn.echora.app"| ImgP
    BFF --> PGSvc & VecSearch & Update & Agent & Users
    Update & Agent --> Temporal
    Temporal --> PGTemporal
    Agent --> BatchGPU
    PGSvc --> PGCat & NATS
    Users --> PGUsers & RedisAuth
    VecSearch & VecIdx --> Qdrant
    SearchGPU -.->|"if enabled"| Qdrant
```

#### Internal Port & `NetworkPolicy` Caller Allow-List (`echora-prod` — Paired with App-Native mTLS per `Decision 10.2`)

| Target Service | Internal Port | Allowed Caller(s) Only (Calico `NetworkPolicy`) | Notes / mTLS & Authz |
|---|---|---|---|
| **`web` (SSR Frontend)** | `:3000` | `envoy-gateway` | Public `echora.app` HTML |
| **`crates/backend` (Public API)** | `:8000` | `envoy-gateway` | Trusts `CF-Connecting-IP` only (verified via Cloudflare AOP) |
| **`crates/backend` (Internal SSR)** | `:8007` | `web` pods **only** | Trusts `X-Echora-Client-IP` + optional `X-Is-Verified-Bot` (`R-22`) |
| **`imgproxy`** | `:8080` | `envoy-gateway` (`cdn.echora.app` origin pull) | HMAC-signed presets only |
| **`postgres_service`** | `:8004` | `crates/backend`, `update_service`, `vector_service`, `agent_service`, `review_page` | `echora-internal-ca` mTLS + CI-tested per-method SPIFFE SAN interceptor (`R-06`) |
| **`vector_service`** | `:8001` | `crates/backend`, `agent_service` | `echora-internal-ca` mTLS + caller-SAN check (RO Qdrant key on search role) |
| **`agent_service`** | `:8005` | `crates/backend` (M3 `Discover`), `enrichment_service` (`JudgeOpenCases`), `review_page` (`SuggestPageAnswers`) | `echora-internal-ca` mTLS + caller-SAN check |
| **`update_service` (`RequestRefresh`)** | `:8006` | `crates/backend` **only** | `echora-internal-ca` mTLS (`sa/backend` only); isolates Temporal `:7233` (`R-16`) |
| **`enrichment_service`** | `:8002` | `update_service`, `agent_service` (`ReadProviderTexts`), `review_page` | `echora-internal-ca` mTLS + caller-SAN check; remove `RunPipeline` (`ECHO-123`) before shared deploy |
| **`users_service` (M5)** | `:8008` | `crates/backend` **only** | `echora-internal-ca` mTLS (`sa/backend` only); **sole owner** of `users_db` & `auth_valkey` (`R-21`) |
| **`Temporal Server`** | `:7233` | `update_service`, `agent_service`, `users_service` *(when M5 enabled)*, optional private `temporal-ui` **only** | Dedicated **`echora-temporal-ca`** frontend & internode mTLS (`requireClientAuth: true`) + `USE_INTERNAL_FRONTEND=true` (`R-16`, `R-06`, `R-21`) |
| **`temporal-postgres`** | `:5432` | `temporal-server`, `temporal-schema-setup` **only** | Dedicated in-cluster PostgreSQL 16 StatefulSet (`R-20`) + `scram-sha-256` & TLS |
| **`qdrant`** | `:6334` | `vector_service` **only** | RO/RW API keys + internal TLS |
| **`nats`** | `:4222` | `postgres_service`, `vector_service` **only** | NKey/JWT accounts + internal TLS (zero access from `crates/backend` in M1) |
| **`internal cache redis`** | `:6379` | `enrichment_service` (DB 0), `vector_service` (DB 1), `agent_service` (DB 2) **only** | Scoped Redis ACLs (zero access from `crates/backend` in M1) |
| **`searxng` / `vllm`** | `:8080` / `:8000` | `agent_service` **only** | `vllm` active only during weekly batch / M3+ |
| **`review_page` / `Grafana` / `Temporal UI`** | `ClusterIP` | `kubectl port-forward` / VPN **only** | Zero Envoy public route |

### 11.2 Stateless vs. Stateful Scaling Architecture (Launch → Growth → Scale)

| Component | Launch (`1k–10k DAU`) | Growth (`100k DAU`) | Scale (`1M DAU`) |
|---|---|---|---|
| **`crates/backend`, `postgres_service`, `imgproxy`** | `2` pods each (HA, `PodDisruptionBudget: minAvailable: 1`) | **HPA** (`2→8` pods) scaling on CPU (`65%`) + in-flight request count | Multi-AZ HPA (`6→25` pods) |
| **Catalogue PostgreSQL *(19 if OVHcloud offers it at launch; else 18)*** | **1 Primary + 1 Hot Standby** (`PgBouncer` transaction mode, `sslmode=verify-full` + OVH CA); L1 `moka` absorbs hot reads. *(Pre-launch version gate: OVHcloud currently lists PG 15–18; if 19 is not listed at launch, rewrite the single PG 19 `ON CONFLICT ... DO SELECT` at `crates/postgres_db/src/anime_relations.rs:1284` and run the `postgres_db` CI suite on PG 18 too!)* | **Read-Replica Rule (`R-08` — written into `postgres_service.proto` now):** `GetAnime`, `GetAnimeDetail`, `GetEpisode`, `GetEpisodeByNumber`, `GetCharacter`, `GetAnimeRedirect`, `ListEntityVersions`, and all writes/outbox stay **primary-only (`-rw`)** forever; browse, list (`ListAnimeByIds`, etc.), facet, typeahead, and graph reads may route to streaming `-ro` read replicas **with automatic fallback to primary whenever replay lag exceeds `10 s`**! | Vertical primary NVMe + `2–3` streaming read replicas (same `10 s` lag fallback) |
| **Users PostgreSQL (M5)** | Separate logical **`users_db`** on the same OVHcloud Managed PG cluster (isolated role, migrations & PgBouncer pool, `sslmode=verify-full`, `CA$0` extra!) | Graduate `users_db` to its own dedicated physical OVHcloud PG cluster once shared CPU `> 50%` (primary-direct writes + RYOW reads) | Declarative hash partitioning on `user_watchlist_entry(user_id)` + read replicas |
| **Qdrant (`Float16` in RAM)** | `1` node (`~8–10 GB` RAM, Collection Aliases active from Day 1) | **2-node HA** (`replication_factor: 2`, `16 GB` RAM/node) — zero downtime on node upgrades! | Horizontal sharding (`2–4` shards × RF 2) |
| **Valkey (Redis-Compatible)** | **BFF L2 Cache:** **None at Launch** (`crates/backend` uses byte-budgeted `512 MiB` L1 `moka` only; zero Redis config in M1)<br/>**M5 Auth/Sessions:** OVHcloud Managed Valkey **HA (Primary + Replica, `noeviction`)** when M5 launches | **BFF L2 Cache:** Add in-cluster Valkey Sentinel HA (`1P + 1–2R`) only when replicas pass `~4` or PG CPU hits §13.3 trigger<br/>**M5 Auth:** OVHcloud Managed Valkey HA | **L2 Cache:** Valkey Cluster (`3P + 3R`)<br/>**M5 Auth:** Managed Valkey Cluster |
| **NATS JetStream (`ANIME_EVENTS`)** | **`1` NATS JetStream pod with persistent volume (`NATS_STREAM_REPLICAS=1`)** *(honest for 2 CPU nodes — putting 3 Raft voters on 2 nodes breaks quorum on 1 node loss; zero data loss on restart because Postgres `outbox` holds unsent rows!)* | **3-node JetStream cluster (`R3` file storage)** once `>= 3` independent CPU nodes exist across AZs | 3–5 node R3 cluster |
| **Temporal Server & Temporal PostgreSQL 16 (`R-20`)** | **`1` Temporal Server pod (`:7233`) + `1` dedicated in-cluster PostgreSQL 16 StatefulSet** (`temporal` + `temporal_visibility`, `40–50 GiB` PVC, `2–4 GB` RAM, **`numHistoryShards = 512`** fixed at init, `7-day` retention, tuned aggressive autovacuum; strictly separate from Catalogue PG). Runs **PostgreSQL 16** (newest version actively tested by Temporal: `13.18–16.6`); upgrade major PG version only when Temporal lists it as tested. Size Temporal Server RAM limit from the §12.4 staging run. | Migrate to **OVHcloud Managed PostgreSQL Essential `db1-4` (PG 16, `~CA$87/mo`)** if in-cluster DB upkeep becomes noisy, or Business HA if lossless timers become required | Split Frontend/History/Matching services + Managed HA PG (or OpenSearch visibility if list volume demands it) |
| **GPU Pools & `VectorService` (`R-10`, Zero Sharing)** | **Zero GPU sharing (L4/L40S lack MIG; CUDA MPS/Time-Slicing & `Recreate` coupling deleted!).**<br/>• **Pre-launch AI fill (`Q-03`):** Runs **locally** on the author's machine before launch (anime first, later ep/char).<br/>• **`VectorService` (`search` + `indexing`):** Mandatory **3-part pre-launch benchmark** on target OVHcloud CPU nodes vs. `1× l4-1-gpu` (never dev laptop): `BGE-M3` text (`80 ms` median), `OpenCLIP` image (`200 ms` median; split outcome allowed), and full `40k`-work bulk re-embed on CPU. Launch CPU pool (`2` nodes) is sized independently without relying on GPU-node host RAM. If CPU passes: `0` always-on GPUs; if search needs GPU: `1× dedicated l4-1-gpu` (`min: 1`, `VectorService` alone). **`vector_service [indexing]`** runs as `1` lightweight CPU pod for daily trickle updates (**no KEDA at launch**), with a temporary hourly GPU job for full bulk re-embeds if CPU re-embed proves too slow.<br/>• **M1–M2 Post-Launch AI Writing (`vLLM`):** **Weekly batch** on a dedicated `l40s-1-gpu` (`48 GB`) pool resized `0 → 1 → 0` explicitly via **OVHcloud's node-pool API** (NOT Cluster Autoscaler, whose `15 min` default fails OVHcloud's `> 1 h` GPU readiness; staging confirms `desiredNodes: 0` with create/delete fallback). Guarded by `activeDeadlineSeconds`, an **independent hourly CPU reaper CronJob** (resizes pool to `0` + alerts if no batch Job is active), and a `> 6 h` active-GPU alert. Scale `agent-model` worker to `0` outside the weekly window (`agent_service.md` follow-up: `schedule_to_close >= 1 wk + margin`). | **Milestone 3+ (`Discover` / `aiSearch`):** Decide permanent online LLM runtime (**dedicated `1–2× l40s-1-gpu`** behind **`llm-d` + GAIE** once `>= 2` vLLM GPUs, or EU serverless LLM API), kept 100% separate from `vector_service [search]` compute! | Autoscale dedicated `vLLM` GPU pool behind `llm-d` + isolated `VectorService` pool |

#### Sharding Policy (Strict 4-Step Escalation — Sharding Is Always the Last Resort)
Because distributed sharding breaks cross-shard joins, global sorts, and simple migrations, Echora strictly follows the modern PostgreSQL scaling ladder:
1. **Vertical Scaling + `PgBouncer`** (Launch: single Postgres node handles `1–4 TB` active data; `catalogue_db` is only `~10–36 GB` even in 5 years).
2. **Streaming Read Replicas (`-ro`)** (Growth: 95%+ of Echora traffic is reads).
3. **Declarative Table Partitioning on 1 Node** (Scale `500k–1M+` users: hash-partition `user_watchlist_entry` by `user_id` on the dedicated `users_db` server to keep indexes & `VACUUM` fast without distributed overhead).
4. **True Multi-Node Sharding (ONLY when single-node writes or multi-TB RAM/disk hit a hard wall):**
   - **`catalogue_db`:** **Never needs sharding** (`~350–400` new anime/yr; `< 100 GB` even over decades).
   - **`users_db`:** Only past multi-million active users / write saturation → **`Citus` sharded by `user_id`** (natural shard key: Alice's watchlist queries only hit Alice's shard).
   - **`Qdrant`:** Native built-in horizontal sharding (`shard_number: 2–4`) only if vectors exceed `~3M–5M+` points or single-node RAM.

### 11.3 Zero-Downtime Rollouts, Expand-Contract Migrations & Rollback Playbooks

#### 1. Zero-Downtime Pod Rollouts (Compatible with Shell-Less `distroless` Containers!)
- Deployment strategy: `RollingUpdate` with **`maxSurge: 1`**, **`maxUnavailable: 0`**, and `PodDisruptionBudget` (`minAvailable: 1`) so node upgrades never drop all replicas simultaneously.
- **Drain Sequence (`distroless`-safe):**
  1. K8s marks pod `Terminating` and removes it from Envoy Gateway / Kubernetes Service endpoints.
  2. **Native Kubernetes `lifecycle.preStop.sleep: { seconds: 10 }`** (GA since K8s 1.30 — requires **no `sh`/`sleep` binary** inside our hardened `distroless` Rust image!) waits `10 s` while in-flight routes finish propagating out of Envoy Gateway / kube-proxy.
  3. `SIGTERM` hits `crates/backend` → our Phase 6 `CancellationToken` + `TaskTracker` finishes active HTTP/gRPC requests and exits cleanly well inside `terminationGracePeriodSeconds: 30`.
- **Temporal Worker Versioning:** `update_service` uses Temporal Build IDs / Worker Versioning so in-flight refreshes finish cleanly on their original workflow code without non-determinism errors during deploys. Episode trackers wake on the new build, and sweeps and seed loads move to it when they continue as new (see `temporal_infrastructure.md`).

#### 2. Backward-Compatible Migrations (Expand-Contract & Qdrant Aliases)
- **PostgreSQL (Expand → Backfill → Cutover → Contract):**
  - *Rule:* Never rename or drop a column/table in the same deploy as code changes! Every DDL migration runs with **`SET lock_timeout = '5s'`** and **`CREATE INDEX CONCURRENTLY`** so migrations never pile up an `AccessExclusiveLock` outage.
  - 1) **Expand:** Add nullable column/table + backfill in batches. 2) **Cutover:** Deploy code reading/writing new column (dual-write if needed). 3) **Contract:** Drop obsolete column in a *later* release after old pods are 100% gone.
- **Qdrant (Zero-Downtime Blue/Green Collection Aliases):**
  - `VectorService` **always** queries an alias (`anime_alias → anime_v1`), never a raw versioned collection name. When upgrading embedding models or quantization (`Float32 → Float16`), build & backfill `anime_v2` in the background, validate recall, then **atomically swap** `anime_alias → anime_v2` in `< 1 ms` (keep `anime_v1` for 24–72 h as an instant rollback target!).
- **Protobuf & GraphQL Rolling Compatibility:** Enforced in CI (`buf breaking` + `graphql-inspector diff` from `Decision 5.4`); additive fields ship first, removals wait until zero active clients/pods use them.

#### 3. Concrete Rollback Playbooks
- **Bad `crates/backend` or service deploy:** Instant GitOps revert / `kubectl rollout undo deployment/backend` (`< 30 s`); `PodDisruptionBudget` keeps healthy pods up.
- **Bad GraphQL manifest / frontend mismatch:** `crates/backend` always rolls out first with a **14-day additive `persisted-documents.json` manifest** baked into the image, so reverting `web` (`< 30 s`) keeps all open browser tabs working seamlessly.
- **Bad PostgreSQL migration:** Because we enforce Expand-Contract, rolling back app pods works cleanly against the expanded schema (old binary simply ignores new nullable columns — zero panic `DROP` needed!).
- **Bad Qdrant re-index / model regression:** Single atomic Qdrant alias POST swapping `anime_alias` right back to `anime_v1` (`< 1 s`!).
- **Corrupted Redis L2 cache:** Flush **only** the L2 cache Redis instance (`FLUSHDB` — never the isolated M5 Auth/Session Redis!); `Decision 9.2`'s Redis lease lock prevents a cold-start DB stampede while warm keys repopulate.

### 11.4 Helm Chart Layout & Launch Delivery (`GitHub Actions + Helm 4` → `Argo CD` Later)

To avoid copy-pasted YAML across microservices without running an extra GitOps controller at solo-dev launch, Echora uses **ONE reusable Golden Helm Chart (`deploy/apps/charts/echora-service/`)** deployed via **GitHub Actions + Helm 4 (`helm upgrade --install --rollback-on-failure`)** and `SOPS + age` encrypted values. Graduate to **Argo CD** (`ApplicationSet` + `helm-secrets`) only when a second permanent cluster or a second deployer appears.

```text
deploy/
├── infra/                            # Official upstream Helm charts (pinned versions)
│   ├── wave-0-platform/              # cert-manager (Origin TLS + echora-internal-ca + echora-temporal-ca), reloader, envoy-gateway
│   └── wave-1-data-obs/              # qdrant, nats (1-node launch), temporal, single-node victoriametrics/loki/tempo/grafana/otel
└── apps/
    ├── charts/echora-service/        # ONE reusable "Golden Helm Chart" for all Echora services
    │                                 # Bakes in: non-root, readOnlyRootFilesystem, drop ALL caps,
    │                                 # preStop.sleep 10s, maxUnavailable: 0, PDB, NetworkPolicy, OTel env
    └── values/
        ├── backend/                  # values.yaml, values-prod.yaml, secrets.enc.yaml
        ├── postgres-service/
        ├── vector-service/           # search role (RO key) + indexing role (RW key)
        ├── agent-service/
        ├── enrichment-service/
        ├── update-service/
        ├── imgproxy/
        ├── review-page/              # ClusterIP-only private operator UI (zero public Envoy route!)
        └── users-service/            # enabled when user accounts launch
```

- **Private Operator UIs (`review_page`, Grafana, Temporal Web):** Never exposed on the public Envoy Gateway or public DNS! During local file-backed seed cleaning, `apps/review_page/` runs locally on `127.0.0.1:8003`. In production, operator UIs run as `ClusterIP`-only Deployments accessed strictly via **`kubectl port-forward`** (`127.0.0.1` over encrypted K8s API) or Cloudflare Zero Trust Access / VPN.
- **Least-Privilege CI Delivery & Drift Control (Launch):**
  1. Merge to `main` → GitHub Actions builds & `Trivy`-scans only changed service paths (`crates/backend/**`, `apps/vector_service/**`, ignoring `deploy/**`) and pushes immutable Git-SHA container images to **OVHcloud Managed Private Registry**.
  2. **Model Weights Stay Out of Images (`s3://echora-models/`):** Pin model weights in OVHcloud 3-AZ Object Storage; pod `initContainer` syncs missing weights into local node NVMe (`/app/model_cache`) at intra-DC speed.
  3. **Production Deploy Gate & 3-Step Smoke Test (`R-01`):** GitHub Actions authenticates with a dedicated Kubernetes **`ServiceAccount` restricted strictly to the `echora-prod` namespace** (never cluster-admin kubeconfig!), requires a **GitHub Environment manual approval gate**, decrypts `secrets.enc.yaml` (`SOPS + age`), and runs a **3-step deploy pipeline** (since Helm 4 `--rollback-on-failure` waits for readiness and does *not* execute chart test hooks): **(a)** `helm upgrade --install --rollback-on-failure`, **(b)** `helm test` (or fixed GraphQL read smoke test through the new release's Service), and **(c)** `helm rollback` if the smoke test fails — catching misconfigured `POSTGRES_SERVICE_URL` or credentials even though `/health/ready` stays strictly local-only!
  4. **Drift Detection Without Argo CD:** A scheduled CI job runs `helm diff` against `echora-prod` to catch any accidental out-of-band cluster edits; never make manual `kubectl edit` changes.
- **Graduation & Repo-Split Portability:** Because every service already ships through the same Golden Helm Chart and Git-stored `values-prod.yaml`, adding **Argo CD** later (when a second cluster or second deployer appears) or splitting a service into its own repo requires zero changes to the chart or Kubernetes workloads.

### 11.5 Infrastructure as Code (`OpenTofu` 1.10+ — Pure Cloud Provisioning)

IaC (`infra/`) is strictly limited to **provisioning cloud infrastructure** — **zero Kubernetes or Helm providers inside OpenTofu!** After `tofu apply` stands up the cluster, GitHub Actions + Helm 4 (`deploy/infra/` wave-0/wave-1 followed by `deploy/apps/charts/echora-service/`) handles all in-cluster lifecycle management (graduating to Argo CD only when a second permanent cluster or second deployer appears per `Decision 11.4`).

```text
infra/  (OpenTofu 1.10+ — Pure Cloud Resources Only)
├── modules/
│   ├── ovh-network/       # vRack private network, Gateway/NAT, firewall (Cloudflare & BunnyCDN IPs only)
│   ├── ovh-mks/           # OVHcloud MKS cluster + independent CPU worker pool + optional l4-1-gpu search pool + weekly batch l40s-1-gpu pool (0→1 via OVH API)
│   ├── ovh-databases/     # OVHcloud Managed PG (19 if listed; else 18 — catalogue_db + optional users_db/PgBouncer) + optional auth_valkey (+ optional Essential PG 16 if Temporal graduates)
│   ├── ovh-storage/       # OVHcloud Object Storage buckets (echora-seed, echora-models, echora-media, echora-tfstate) + Private Registry
│   └── edge-cloudflare/   # DNS, WAF, Authenticated Origin Pulls, AI Crawl Control
└── envs/
    ├── staging/           # Ephemeral on-demand staging; isolated state: s3://echora-tfstate/staging/terraform.tfstate
    └── prod/              # Isolated state: s3://echora-tfstate/prod/terraform.tfstate
```

- **Virtual Network Layout (`ovh-network` inside OVHcloud `vRack` — Zero Public Node/DB IPs):**
  - **1 Permanent Managed K8s Cluster at Launch + On-Demand Staging & Clean Namespace Convention:** **1 `prod` OVHcloud MKS cluster** (**Free 1-AZ plan `€0/mo`, `99.5%` control-plane SLA** at Launch — matching §13.1; upgrade to Multi-AZ Standard when `99.9%` prerequisites activate — zero public worker IPs) running all Echora services & in-cluster stores in **ONE product namespace (`echora-prod`)** — matching `docker-compose.dev.yml` short DNS names (`postgres-service:8004`, `qdrant:6334`), keeping a single `imagePullSecret`, and enforcing least-privilege isolation via per-service `ServiceAccount`s + pod-label `NetworkPolicy` — alongside standard isolated upstream platform namespaces (`observability`, `envoy-gateway-system`, `cert-manager`). Spin up **ephemeral `staging` (`10.10.0.0/16`) on demand via `OpenTofu`** for pre-launch k6 benchmarks, failure checklists, cluster upgrades, and quarterly restore drills rather than maintaining a permanent idle staging cluster at Launch. *(Local dev stays on `docker compose`.)*
  - **Non-Overlapping RFC 1918 CIDRs:**
    - `staging` vRack `10.10.0.0/16` → Worker & LB subnet `10.10.0.0/20` (`4,094` IPs), Managed Data subnet `10.10.16.0/24`.
    - `prod` vRack `10.20.0.0/16` → Worker & LB subnet `10.20.0.0/20` (`4,094` IPs), Managed Data subnet `10.20.16.0/24` (OpenStack Security Group restricts Managed PG & `auth_valkey` strictly to `10.20.0.0/20`; clients connect with `sslmode=verify-full` + pinned OVH CA).
    - Cluster-local overlays: Pod CIDR `10.100.0.0/16`, Service CIDR `10.101.0.0/16`.
  - **Ingress, Static Floating IP & Public vs. Private Domain Split:**
    - OpenTofu reserves **1 static OVHcloud Floating IP** (`ovh-network`) and wires Cloudflare DNS (`echora.app` web frontend, `api.echora.app` → `crates/backend`, `cdn.echora.app` CNAME → BunnyCDN pulling from `imgproxy`) + OpenStack Security Group (port `443` **strictly** from Cloudflare & BunnyCDN IPs) + Cloudflare `Full (Strict)` TLS & Authenticated Origin Pulls in one `tofu apply`; Envoy Gateway's Octavia `LoadBalancer` Service attaches directly to that pre-allocated Floating IP (`PROXY` protocol / `CF-Connecting-IP` preserving real client IPs) so public IPs never drift across cluster rebuilds.
    - Outbound traffic from private worker nodes exits via **OVHcloud Managed Gateway (HA SNAT)** with one predictable static egress IP.
    - **Zero Public Routes for Operator UIs:** `review_page`, Argo CD, Grafana, and Temporal Web have no public DNS or Envoy `HTTPRoute` — accessed strictly via `kubectl port-forward` (or optionally Cloudflare Tunnel + Cloudflare Zero Trust Access SSO/MFA later).
- **State Security & Locking:** Remote state lives in a versioned **OVHcloud 3-AZ Object Storage** bucket using **OpenTofu's built-in client-side state encryption** (no plaintext DB passwords in `.tfstate`!) and **S3 native state locking (`use_lockfile = true`)** (verified supported by OVHcloud S3 conditional writes — zero DynamoDB needed!), with `prevent_destroy = true` on databases and buckets.
- **Safe CI/CD Gate:** Every PR touching `infra/` runs `tofu fmt -check`, `tofu validate`, and posts the full `tofu plan` diff as a PR comment; `tofu apply` runs only after explicit human review and approval.
- **Clean Domain Naming:** Optional account infrastructure (`users_db`, `auth_valkey`) uses clean domain names gated by a boolean toggle (`enable_user_accounts = false` → `true` when user accounts launch), never milestone numbers.
- **Pre-Launch OVHcloud Quota Request (Critical Gate):** New OVHcloud Public Cloud accounts start at anti-fraud sandbox caps (as low as `3` instances / `6` vCPUs / `24 GB` RAM and **`0` GPU quota**; OVHcloud's automatic quota scaling only triggers after 30 consecutive days above 60%). Request quota **2–3 weeks before launch and ahead of the first batch window** via *Quota & Regions* during OVHcloud Startup Program onboarding: **`>= 32–64 vCPUs`, `128–256 GB RAM`, `10–15` instances, `1–2× l40s-1-gpu` (weekly batch / Milestone 3), and `1–2× l4-1-gpu` (if the staging search benchmark requires a search GPU)** — confirming regional GPU stock at the same time!
- **Disaster Rebuild (`RTO < 4 h`):** Two clean steps in a new OVHcloud region: (1) `tofu apply` (provisions vRack, MKS, forked cross-region PG, buckets, DNS), then (2) run the Helm 4 bootstrap workflow (`deploy/infra/` + `deploy/apps/charts/echora-service/` via GitHub Actions).

### 11.6 Phase 11 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 11.1` — Day-1 Single-Cloud Kubernetes Compute Topology — `[Decided]` → `OVHcloud MKS` (Portable CNCF K8s, Zero GPU Sharing)

> **Decision (`[Decided]`):** Run all compute, databases, queues, vectors, and GPUs inside **ONE single cloud & private VPC** on **Managed Kubernetes** (`~1–2.5 hrs/mo` ops vs. `6–12+ hrs/mo` on self-managed Hetzner), **targeting `OVHcloud MKS`** (Free 1-AZ control plane at Launch; upgrade to Multi-AZ Standard at `99.9%` graduation) with independently sized CPU nodes (`2` nodes at Launch — never relying on GPU-node host RAM). **Strict zero-GPU-sharing rule (`R-10`):** `vLLM` and `VectorService` never share a physical GPU (L4/L40S lack MIG). Initial AI prose fill runs locally before launch; in Milestones 1–2, post-launch AI prose runs in a **weekly batch** on an API-resized `l40s-1-gpu` pool (`0 → 1 → 0`, guarded by `activeDeadlineSeconds` + independent hourly CPU reaper + `> 6 h` alert); `VectorService` runs on CPU or a dedicated `l4-1-gpu` strictly based on the §12.4 3-part staging benchmark; permanent online LLM compute is decided at Milestone 3 (with `llm-d` deferred until `>= 2` vLLM GPU replicas). Temporal Server runs on its own **dedicated in-cluster PostgreSQL 16 StatefulSet** (`numHistoryShards = 512`, `7-day` retention, isolated from Catalogue PG). All manifests stay 100% portable CNCF Kubernetes (`Envoy Gateway API` + `cert-manager` + `SOPS + age` + `object_store` S3) so migrating post-credit to any CNCF K8s cloud requires zero app code changes. *(Full planning TCO captured in Phase 13.)*

#### `Decision 11.2` — Stateful Database Operations & Read-Replica Timing — `[Decided]` → Option C (Hybrid)

> **Decision (`[Decided]`):** Adopt **Option C (Hybrid)** inside the same OVHcloud private VPC: use **OVHcloud Managed PostgreSQL** (`19` if OVHcloud lists it at launch; otherwise `18`, rewriting the single PG 19 `ON CONFLICT ... DO SELECT` at `crates/postgres_db/src/anime_relations.rs:1284` and running `postgres_db` CI tests on PG 18; native `PgBouncer` transaction mode with `max_prepared_statements`; mandatory `sslmode=verify-full` + OVH CA) — starting on **ONE OVHcloud Managed PostgreSQL cluster** hosting two strictly isolated **logical databases** (`catalogue_db` on Day 1, and `users_db` once user accounts launch, with its own locked-down `scram-sha-256` role, migrations, and dedicated PgBouncer pool at `CA$0` extra DB cost; zero cross-DB SQL joins!), graduating `users_db` onto its own **second physical PostgreSQL cluster** only when shared CPU `> 50%` or noisy-neighbor contention triggers at Growth (`< 1 h`, zero app code changes; and reversible to `CloudNativePG` in `< 1 day` if trimming post-credit costs later). **BFF L2 Valkey is deferred at Launch** (`crates/backend` uses L1 `moka` only; add in-cluster Valkey Sentinel only when replicas pass `~4` or PG CPU hits §13.3), and add **OVHcloud Managed Valkey (`auth_valkey`, `noeviction` + HA)** strictly when user login sessions launch. **Topology evolution:** Active-Passive (`1 Primary + 1 Standby`) at Launch → Single-Writer / Multi-Reader (`1 Primary + streaming -ro Read Replicas` respecting `R-08`'s primary-only `Get*` rule) once primary CPU crosses `~50%` at Growth. Qdrant (`Float16` RAM, Collection Aliases), 1-node NATS JetStream (upgrading to 3-node R3 once `>= 3` CPU nodes exist), and Temporal's dedicated PostgreSQL 16 StatefulSet run in-cluster.

#### `Decision 11.3` — Zero-Downtime Rollout, Expand-Contract Migrations & Rollback Standard — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 11.3 zero-downtime rollout & migration standards: `RollingUpdate` (`maxSurge: 1`, `maxUnavailable: 0`) + `PodDisruptionBudget` (`minAvailable: 1`), Kubernetes native `lifecycle.preStop.sleep: { seconds: 10 }` (compatible with shell-less `distroless` Rust containers) feeding Rust `CancellationToken` + `TaskTracker`, Temporal Worker Versioning for `update_service`, strict PostgreSQL **Expand → Backfill → Cutover → Contract** (`SET lock_timeout = '5s'`, `CREATE INDEX CONCURRENTLY`), mandatory **Qdrant Collection Aliases** from Day 1 (`anime_alias → anime_v1` with `< 1 s` atomic blue/green swap & rollback), and isolated L2 Cache (`allkeys-lru`) vs. `auth_valkey` (`noeviction`) Valkey instances (backed by our full caching stack: Cache-Aside, Event-Driven Active Invalidation via NATS, 3-Tier Hierarchy, In-Pod Singleflight + W-TinyLFU, Cross-Pod SWR + Lease Lock, `±15%` TTL Jitter, Negative Caching against Cache Penetration, and Bounded Stale-on-Error).

#### `Decision 11.4` — Golden Helm Chart & Launch Delivery (`GitHub Actions + Helm 4` → `Argo CD` Later) — `[Decided]`

> **Decision (`[Decided]`):** Launch with **ONE reusable Golden Helm Chart (`deploy/apps/charts/echora-service/`)** and **GitHub Actions CI + Helm 4 (`helm upgrade --install --rollback-on-failure`)** using `SOPS + age` encrypted values, a Kubernetes `ServiceAccount` restricted strictly to `echora-prod`, a manual GitHub Environment approval gate for production, and a scheduled `helm diff` drift check (building & `Trivy`-scanning changed services into OVHcloud Managed Private Registry). Defer **Argo CD** until a second permanent cluster or second deployer appears, keeping the exact same Helm chart and Git values layout so graduating to Argo CD or splitting services into separate repos requires zero workload rework.

#### `Decision 11.5` — Infrastructure as Code (`OpenTofu` 1.10+ Pure Cloud Provisioning) — `[Decided]`

> **Decision (`[Decided]`):** Adopt **`OpenTofu` (v1.10+, MPL 2.0)** strictly for **cloud infrastructure provisioning** (`infra/`: OVHcloud vRack/firewall, MKS + independent CPU / optional `l4-1-gpu` search / weekly batch `l40s-1-gpu` node pools, OVHcloud Managed PG `catalogue_db`/`users_db` + optional `auth_valkey`, OVHcloud Object Storage buckets + Private Registry, and Cloudflare edge/WAF/AI Crawl Control) with **zero Kubernetes or Helm providers inside OpenTofu**. Store isolated `staging` (ephemeral on-demand) and `prod` state files in a versioned OVHcloud Object Storage bucket with **client-side state encryption** and **S3 native state locking (`use_lockfile = true`)** plus `prevent_destroy = true` on databases/buckets, gated by PR `tofu plan` diffs. After `tofu apply`, GitHub Actions + Helm 4 deploys all in-cluster infrastructure and Golden Helm Chart services (adding Argo CD only when a second cluster or deployer triggers `Decision 11.4`), keeping IaC and cluster delivery cleanly decoupled. Phase 11 is complete.

### Study & Reference Links
- System Design Primer — [Database](https://github.com/donnemartin/system-design-primer#database) · [RDBMS](https://github.com/donnemartin/system-design-primer#relational-database-management-system-rdbms) · [Master-Slave Replication](https://github.com/donnemartin/system-design-primer#master-slave-replication) · [Federation](https://github.com/donnemartin/system-design-primer#federation) · [Sharding](https://github.com/donnemartin/system-design-primer#sharding)
- IaC, Kubernetes, Helm & GitOps — [OpenTofu (State Encryption & S3 `use_lockfile`)](https://opentofu.org/docs/) · [OVHcloud Provider](https://registry.opentofu.org/providers/ovh/ovh/latest/docs) · [Argo CD ApplicationSet](https://argo-cd.readthedocs.io/en/stable/user-guide/application-set/) · [helm-secrets (`SOPS + age`)](https://github.com/jkroepke/helm-secrets) · [OVHcloud Managed Kubernetes](https://www.ovhcloud.com/en/public-cloud/kubernetes/) · [Kubernetes Native `preStop` Sleep](https://kubernetes.io/docs/concepts/containers/container-lifecycle-hooks/)
- PostgreSQL 18 & CNPG — [CloudNativePG Documentation](https://cloudnative-pg.io/documentation/current/) · [PostgreSQL 18 High Availability & Replication](https://www.postgresql.org/docs/current/high-availability.html)
- Qdrant — [Collection Aliases (Zero-Downtime Re-Indexing)](https://qdrant.tech/documentation/concepts/collections/#collection-aliases)

---

## Phase 12 — Disaster Recovery (RPO/RTO), Backups, Alerting, Chaos & Runbooks

**Status:** `[Decided]`

*Verification notes (Phase 12 research — 2025–2026):*
- Verified **OVHcloud Managed PostgreSQL Automated Backups, Limits & Cross-Region DR**: Continuous base backups + continuous WAL archiving to object storage (**Point-in-Time Recovery to any exact minute**) with **automatic off-site cross-region backup replication**, `~100` connections per `4 GB` RAM (up to `1,000` max) + built-in PgBouncer (`max_prepared_statements` up to `3,000`), and **tier-specific PITR retention** (**Essential** 1-node = `2 days`; **Business** 2-node HA = **`14 days`**; **Enterprise** 3-node 3-AZ = **`30 days`**). Pairing **Business plan 14-day PITR** with our nightly `age`-encrypted `pg_dump` to an independent **Cloudflare R2** bucket (`30-day` retention, `< $1/mo`) achieves both 30-day backup history and vendor-independent 3-2-1 DR without needing Enterprise-tier pricing at Launch!
- Verified **Google SRE Multi-Window, Multi-Burn-Rate SLO Alerting**: Dual-window evaluation (`14.4×` over `1h` AND `5m` → Page; `6×` over `6h` AND `30m` → Page; `3×` over `1d` AND `2h` → Ticket; `1×` over `3d` AND `6h` → Ticket) with short `for: 2m` scrape-blip guard so alerts detect fast AND auto-resolve fast without pager fatigue.
- Verified **Open-Model Load & Chaos Testing**: Grafana **`k6` `constant-arrival-rate`** executor (prevents **Coordinated Omission**, where closed-loop VU scripts hide queuing collapse when latency rises!) paired with **`Chaos Mesh`** (`NetworkChaos`, `PodChaos`) in staging.

### 12.1 Per-Datastore RPO / RTO Targets & Rebuild Classification

Not every datastore deserves the same backup spend — Echora separates **Irreplaceable Tier-0 data** from **Rebuildable derived stores**:

| Datastore | Classification | Target RPO *(Max Data Loss)* | Target RTO *(Max Restore Time)* | Backup & Recovery Mechanism |
|---|---|---|---|---|
| **Milestone 5 `UsersService` PostgreSQL** | **Tier-0 Irreplaceable** *(User accounts, watchlists, scores)* | **`< 5 min`** (days 1–14 PITR) / **`<= 24 h`** (days 15–30) | **`< 30 min`** (in-region) / **`< 4 h`** (cross-region) | OVHcloud Business PG continuous WAL PITR (**14-day** minute-level cross-region) **+ nightly `age`-encrypted `pg_dump` to independent Cloudflare R2 covering days 15–30** (expired deterministically via R2 Object Lifecycle rule; no bucket lock `> 30 d`; scrubbed by `replay_erasure_ledger` with `users_service` stopped before traffic per `Decision 10.3`!). |
| **Catalogue PostgreSQL** | **Tier-0 Expensive-to-Recreate** *(`provider_page`, manual corrections, AI synopses/feel terms)* | **`< 5 min`** (days 1–14 PITR) / **`<= 24 h`** (days 15–30) | **`< 30 min`** (in-region) / **`< 4 h`** (cross-region) | OVHcloud Business PG continuous WAL PITR (**14-day** minute-level cross-region) **+ nightly `age`-encrypted `pg_dump` to independent Cloudflare R2 covering days 15–30**. |
| **Master Image Bucket (R2 / S3)** | **Tier-1 Durable** *(SHA-256 master covers)* | `0` (multi-AZ object durability) | Immediate | S3/R2 built-in 11-nines durability + bucket versioning (re-downloadable from providers only as last resort). |
| **Qdrant (`VectorService`)** | **Tier-2 Rebuildable** *(Derived from Catalogue Postgres)* | `0` (source in Postgres) | **`< 15 min`** (snapshot) / **`~2–4 h`** (full rebuild) | Daily Qdrant collection snapshots to S3/R2 for fast 15-min restore + `event_driven_architecture.md` `ListEntityVersions` comparison job can rebuild 100% from scratch! |
| **NATS JetStream (`ANIME_EVENTS`)** | **Tier-2 Rebuildable** | `0` (source in Postgres `outbox`) | **`< 15 min`** | `1` NATS pod with PV (`NATS_STREAM_REPLICAS=1`) at Launch (unsent notices wait in Postgres `outbox`; ~5–6 min PVC reattach on node loss); upgrades to 3-node R3 once `>= 3` CPU nodes exist; catastrophic loss replays via `ListEntityVersions`. |
| **Temporal PostgreSQL 16 (`temporal` + `temporal_visibility`, `R-20`)** | **Tier-2 Operational / Rebuildable** *(In-flight job state only; zero catalogue data)* | **In-flight workflow history & open timers acceptable to lose** *(zero catalogue data lost)* | **`< 30 min` rebuild + up to `24 h` sweep catch-up** | Dedicated in-cluster PG 16 StatefulSet (`512` shards, `7-day` retention); on catastrophic loss, recreate schema via `admin-tools`, `update_service` recreates search attributes, schedules & `FetchBudgetedPagesWorkflow` at startup, and the next daily sweep + episode-tracking schedule catch up. Optional nightly `pg_dump` to OVH S3/R2 as a convenience snapshot. |
| **Valkey L2 Cache (Deferred)** | **Tier-3 Ephemeral** | N/A | **`< 1 min`** | Not deployed for `crates/backend` at Launch (L1 `moka` only). |
| **M5 Auth/Session Valkey** | **Tier-2 Operational** | `< 5 min` (AOF/HA) | **`< 5 min`** | OVHcloud Managed Valkey HA (worst-case catastrophic loss only asks users to sign in again — zero permanent data loss!). |

### 12.2 3-2-1 Backup Hygiene, Quarterly Restore Drills & Regional DR

- **3-2-1 Vendor-Independent Safety Net:** OVHcloud Managed Postgres handles continuous PITR + automatic OVHcloud cross-region replication, **AND** a tiny Kubernetes `CronJob` runs a nightly compressed, `age`-encrypted `pg_dump` uploaded to an **independent Cloudflare R2 (or Scaleway S3) bucket** (separate provider, separate credentials — protects against an entire OVHcloud account/region catastrophe!).
- **Seed-Cleaning Workspace & Release Durability (`data/seed_cleaning/`, ~89 MB total — Zero Mounted-Disk Risk in Production):**
  - *Active Operator Workspace (`corrections.jsonl` [8.3 MB priceless human review answers], `review.jsonl` [9.3 MB] + POSIX `review.jsonl.lock`, `cleaned_seed.jsonl` [6.6 MB], `provider_pages.jsonl` [63 MB], `entries_to_check.json`, `not_listed_searches.jsonl`, `review_run.json`):* Because `review_page` / `enrichment_service` require POSIX file locking (`review.jsonl.lock`), active seed cleaning runs on a replicated block volume (or local operator workstation) paired with an **automated 15–30 min + post-run sync (`rclone sync` / S3 upload)** copying the **entire `data/seed_cleaning/` directory** into **OVHcloud 3-AZ Object Storage** (`s3://echora-seed/workspace/`, **11-nines durability across 3 AZs**, `$0` API/egress fees, `~CA$0.01/GB/mo`, **S3 Versioning ON** so accidental corruption of `corrections.jsonl` rolls back in seconds!) **AND** mirroring to the independent **Cloudflare R2** bucket (`$0` inside R2's 10 GB free tier).
  - *Published Production Releases & `seed_load_plan.jsonl` (`crates/update_service`):* Enable `object_store = { workspace = true, features = ["fs", "aws"] }` and set **`SEED_STORE_URL=s3://echora-seed/...`** in production (keeping `file://` for local dev only). Freeze each published `cleaned_seed.jsonl` + `.sha256` + `corrections.jsonl` snapshot with **per-object S3 Object Lock (WORM)** (+ R2 mirror), while leaving `seed_load_plan.jsonl` unlocked so `LoadSeedReleaseWorkflow` writes and reads batches via S3 conditional range reads + ETags across pod crashes with **zero mounted volumes**! *(Long-term, as `review_page` transitions from `file_review_case_source.py` to Postgres `approval_request` + `anime_field_correction`, live review answers inherit 5-min WAL PITR automatically.)*
- **Untested Backups Don't Exist (Quarterly Automated Restore Drill):** Once per quarter (automated staging job), restore the latest backup into a temporary staging Postgres instance **with `users_service` and every user-touching worker stopped**, run `replay_erasure_ledger` against the restored `users_db`, assert **both** the stopped-service execution order and `0` resurrected rows for every active erasure-ledger ID (`Decision 10.3`), run row-count + schema sanity checks, and tear the temp DB down!
- **Regional DR Strategy (Launch vs. Growth):**
  - **Launch & Growth (`Decision 12.1`):** **Single-region Multi-AZ HA + Fast Cold/Warm Cross-Region Rebuild (RTO `< 4 h`)** using IaC (`OpenTofu` + Helm charts + OVHcloud cross-region PG fork + R2 snapshots + Cloudflare DNS flip). Avoids paying 2× continuously for idle Active-Active multi-region compute + GPU clusters while still surviving a complete datacenter fire!

### 12.3 Concrete 30-Day SLOs, Solo-Operator Alerting & `99.9%` Graduation Policy

#### Service Level Objectives (30-Day Rolling Window)

| SLI (User-Facing Metric) | Launch Target (`99.5%`, Solo Ops) | Post-Graduation Target (`99.9%` — Triggered & Gated Below) | Monthly Error Budget (`99.5%` = `3.6 h` · `99.9%` = `43.2 min`) |
|---|---|---|---|
| **Core Catalogue & Watchlist Availability** *(Tier 1: `/anime/:id`, `browseAnime`, M5 watchlist)* | **`99.5%`** (`216 min/mo` budget) | **`99.9%`** (`43.2 min/mo` budget) | **`(good + degraded) / (good + degraded + failed)`** from `echora_backend_operations_total{tier, operation, outcome}` (`R-09`: partial & stale-on-error = `degraded`; client `4xx`/`BAD_USER_INPUT`/`EntityNotFound` excluded) |
| **Internal Catalogue-Read Objective (`R-09`)** *(BFF → `PostgresService` call success)* | Tracked separately (morning email + `BackendServingStale` warning) | Tracked separately | Ensures a long PostgreSQL outage hidden behind `1 h` stale-on-error still burns an internal objective and alerts |
| **Core Catalogue Latency** *(Tier 1 P95)* | `99%` of requests **`< 300 ms`** | `99%` of requests **`< 200 ms`** | Measured at `crates/backend` Axum ingress |
| **Vector Search & Graph Availability** *(Tier 2)* | **`99.0%`** | **`99.5%`** | Isolated from Tier 1 budget! |
| **AI Search (`aiSearch`) Availability** *(Tier 3)* | **`98.0%`** | **`99.0%`** | Shedding Tier 3 during GPU spikes does NOT burn Tier 1 SLO! |

#### Launch On-Call & Paging Policy (Keeping `99.5%` Honest for a Solo Maintainer)
- **Why one narrow night page is required:** `99.5%` allows `216 min/mo`; an unaddressed 7-hour overnight outage (`420 min`) burns nearly two months of budget in one night.
- **The ONLY night-time wake-up page at Launch:** External synthetic check running an **uncached request through the BFF** (e.g., a lightweight `POST /graphql` read — never an edge-cached homepage!) observing a **site-wide outage lasting `>= 15 minutes`**.
- **Alerting Dead Man's Switch:** Alertmanager continuously fires a `Watchdog` alert to an external heartbeat service so a dead monitoring pod cannot silently disable alerting.
- **Single-Replica Divergence Alert (`R-09`):** Because GraphQL failures return HTTP `200` (invisible to Envoy `consecutive_5xx`), alert whenever **any single `crates/backend` pod's `failed` share exceeds `5%` AND is `>= 5×` the combined failed share of all other replicas for `5 minutes`** (works accurately for `N = 2` and `N > 2` replicas).
- **Everything else → morning email / async notification:** Multi-window burn-rate alerts, partial failures (search degraded, refresh backlog), and canary warnings wait for waking hours; container restarts, local-only readiness (`R-01`), and L1 stale-on-error prevent transient single-component faults from becoming site-wide outages.

#### Explicit Graduation Policy (`99.5%` → `99.9%`)
- **Triggers (when to begin upgrading):** Either a **paid availability commitment / SLA** OR sustained traffic reaching **`>= 25k DAU`** *(decoupled from §7.1's `100k DAU` Growth capacity envelope)*.
- **Prerequisites (ALL must be live before promising `99.9%`):**
  1. At least **2 on-call responders** (rotating coverage for Google SRE `14.4×`/`6×` burn-rate paging below).
  2. At least **3 CPU nodes across availability zones** + **OVHcloud MKS Standard Multi-AZ control plane**.
  3. **2-node Qdrant (`replication_factor: 2`)** and **3-node NATS JetStream (`R3`)**.

#### Google SRE Multi-Window, Multi-Burn-Rate Alerting (Zero Alert Fatigue!)
An alert fires **only when BOTH the long window AND short window breach**, giving rapid detection *and* rapid auto-resolution (with `for: 2m` scrape-blip buffer):

| Severity | Burn Rate | Long Window | Short Window | Monthly Budget Burned | Action |
|---|---|---|---|---|---|
| **Critical Page** | **`14.4×`** | `1 hour` | `5 minutes` | `2%` in 1 h | Immediate wake-up / phone notification |
| **Warning Page** | **`6×`** | `6 hours` | `30 minutes` | `5%` in 6 h | Urgent same-day investigation |
| **Ticket** | **`3×`** | `1 day` | `2 hours` | `10%` in 1 d | Next-business-day fix |
| **Ticket** | **`1×`** | `3 days` | `6 hours` | `10%` in 3 d | Slow leak / creeping regression |

- **Error Budget Policy:** If a 30-day Tier 1 error budget hits **`0%` remaining**, pause non-critical feature releases and prioritize reliability fixes / capacity tuning until burn rate stabilizes!
- **Infrastructure Canary Alerts (Non-SLO):** `OutboxRowParked > 0` (already in `event_driven_architecture.md`!), `ANIME_DLQ` message arrival, backup CronJob failed (`> 26 h` since last success), PVC disk `> 80%`, TLS certificate expiry `< 14 d`, and OVHcloud Public Cloud quota utilization `> 75%`.

### 12.4 Pre-Launch Failure Checklist, Open-Model `k6` & Top-5 3 AM Runbooks

#### Open-Model Load & Manual Failure Validation (Staging Gate Before Production Launch)
- **Open-Model `k6` (`constant-arrival-rate`):** Drives steady target RPS (`150–200%` expected peak) regardless of server slowdowns — eliminating **Coordinated Omission** and proving exact saturation thresholds to calibrate `Decision 9.3` Tier 1/2/3 bulkheads on real OVHcloud hardware!
- **7-Item Manual Pre-Launch Staging Checklist (Run Once in Ephemeral Staging — Permanent `Chaos Mesh` Deferred Until an On-Call Rotation Exists):**
  1. **Stop `PostgresService` briefly:** Verify L1 `moka` serves hot cached pages cleanly via Bounded Stale-on-Error without readiness killing replicas (`R-01`).
  2. **Block/delay `VectorService` (`2,000 ms`):** Verify Tier 2 bulkhead sheds search cleanly while Tier 1 `/anime/:id` stays `< 50 ms`!
  3. **Restart the single NATS JetStream pod:** Verify `crates/backend` keeps serving normally on TTLs and `outbox_relay` drains cleanly with zero duplicates.
  4. **Kill a `crates/backend` Pod Mid-Request (`kubectl delete pod`):** Verify `preStop.sleep: 10s` + Rust `CancellationToken` achieves **`0` dropped HTTP requests (`0` `502`s)** during rollout, and measure OVHcloud CSI single-attach PVC reattach timing on node termination!
  5. **Temporal on PostgreSQL 16 + `echora-temporal-ca` mTLS (`R-20`, `R-06`):** Initialize Temporal Server against in-cluster PostgreSQL 16 (`numHistoryShards = 512`) with frontend + internode mTLS (`echora-temporal-ca`), run a real seed-load slice + daily sweep, verify `crates/backend`'s `echora-internal-ca` cert is rejected by `:7233`, and measure Temporal Server pod RAM (setting its K8s memory limit from measurement), disk growth, and autovacuum behavior.
  6. **`VectorService` 3-Part Benchmark + Weekly Batch GPU Check (`R-10`):** Benchmark on target OVHcloud CPU nodes vs. `1× l4-1-gpu` (never the dev laptop): (a) `BGE-M3` text search vs. `80 ms` median, (b) `OpenCLIP` image search vs. `200 ms` median (split outcome allowed), and (c) full `40,000`-work bulk re-embed wall time on CPU. Confirm whether OVHcloud MKS accepts `desiredNodes: 0` on the `l40s-1-gpu` batch pool (validating API create/delete fallback if not), and measure real first-window GPU boot + weight-load + run cost.
  7. **mTLS Certificate Renewal Rollout (`R-06`):** Shorten a staging service's `cert-manager` `Certificate` duration, watch one automatic renewal trigger Reloader's rolling restart across Rust and Python pods, and verify **`0` failed gRPC calls** during rotation.

#### Top-5 3 AM Operational Runbooks (Actionable 60-Second Triage)
1. **Catalogue PostgreSQL Slow / Unreachable:** Check OVHcloud PG dashboard & PgBouncer queue → confirm `crates/backend` Bounded Stale-on-Error is serving hot pages → kill runaway SQL (`pg_terminate_backend`) or promote Standby / trigger PITR restore.
2. **Valkey L2 OOM / Crash:** Verify M5 Auth Valkey is unaffected (isolated!) → restart/flush L2 Valkey pod (`FLUSHDB`) → monitor Postgres CPU while Redis lease lock warms keys safely.
3. **NATS Invalidation / Qdrant Indexing Lag (`num_pending` spike):** Check `OutboxRowParked` and `ANIME_DLQ` alerts → scale up `vector_service` indexing replicas (or burst batch GPU pool) → inspect & replay parked/DLQ payloads after fixing root cause.
4. **GPU / `vLLM` Saturation (`aiSearch` 503 spike):** Confirm Tier 3 bulkhead is protecting Tier 1 & Tier 2 → inspect `vLLM` KV-cache utilization & queue depth → scale `l4-1-gpu` node pool `+1` (or temporarily flip `AgentService` fallback to hosted LLM API if single GPU died).
5. **DDoS / Aggressive Scraper Spike:** Check Cloudflare WAF & `shed_total` metrics → tighten Cloudflare Managed Challenge / rate-limit rule (keeping `cf.client.bot` verified SEO crawlers allowlisted!) → flip `allow_only_persisted_queries` if scraping GraphQL directly.

### 12.5 Phase 12 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 12.1` — Per-Datastore RPO/RTO, 3-2-1 Cross-Provider Backup & Regional DR Tier — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — classify Milestone 5 `UsersService` PG & Catalogue PG as Tier-0 (`RPO < 5 min` for days 1–14 via OVHcloud Business PG continuous WAL PITR with cross-region replication, plus a nightly `age`-encrypted `pg_dump` uploaded to an independent **Cloudflare R2** bucket covering days 15–30 at `<= 24 h` RPO and `< $1/mo` for vendor-independent 3-2-1 protection), Qdrant, NATS & Temporal PG 16 as Tier-2 rebuildable, and any future L2 Valkey as ephemeral. Pair with quarterly automated restore verification drills in ephemeral staging and fast `OpenTofu` cross-region rebuild (`RTO < 4 h`) instead of paying 2× continuously for an idle second-region cluster (Option B).

#### `Decision 12.2` — 30-Day SLO Targets, Solo-Ops Paging & `99.9%` Graduation Policy — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 12.3 tiered 30-day SLO targets (`99.5%` Launch across the entire spec, fixing §2.2; `99.9%` triggered only by a paid availability commitment or sustained `>= 25k DAU` and gated behind all HA prerequisites: `>= 2` responders, `>= 3` CPU nodes across AZs, Standard Multi-AZ MKS control plane, 2-node Qdrant `RF=2`, and 3-node NATS `R3`), solo-operator alerting (only a `>= 15 min` external site-wide outage pages at night + Alertmanager `Watchdog` external heartbeat; all other burn-rate/canary alerts route to morning email until multi-person on-call exists), Error Budget release-freeze policy when Tier 1 hits `0%`, and Canary infrastructure alerts (`OutboxRowParked > 0`, `ANIME_DLQ`, backup CronJob `> 26 h`, PVC `> 80%`, TLS cert `< 14 d`).

#### `Decision 12.3` — Pre-Launch Manual Failure Checklist, Open-Model `k6` & Top-5 Runbooks — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 12.4 ephemeral-staging pre-launch validation gate — open-model Grafana **`k6` (`constant-arrival-rate`)** stress testing at `150–200%` expected peak to eliminate Coordinated Omission and calibrate `Decision 9.3` Tier 1/2/3 concurrency bulkheads on real OVHcloud hardware, paired with the **7-item manual pre-launch staging checklist** (stop `PostgresService` briefly, delay `VectorService` `2,000 ms`, restart single NATS pod, kill a `crates/backend` pod mid-request confirming `0` `502`s + OVHcloud CSI PVC reattach timing, validate Temporal Server on PostgreSQL 16 with `512` shards + `echora-temporal-ca` mTLS + seed-slice/sweep RAM/autovacuum sizing, run the 3-part `VectorService` CPU-vs-L4 benchmark + weekly `l40s-1-gpu` zero-node API/cost check, and verify zero-error `cert-manager` + Reloader mTLS cert renewal; permanent `Chaos Mesh` deferred until an on-call rotation exists) — plus documented Top-5 operational runbooks. Phase 12 is complete.

### Study & Reference Links
- System Design Primer — [Availability in Numbers](https://github.com/donnemartin/system-design-primer#availability-in-numbers) · [Fail-Over](https://github.com/donnemartin/system-design-primer#fail-over) · [Replication](https://github.com/donnemartin/system-design-primer#replication)
- Google SRE Workbook — [Alerting on SLOs (Multi-Window Burn Rates)](https://sre.google/workbook/alerting-on-slos/) · [Error Budget Policy](https://sre.google/workbook/error-budget-policy/)
- PostgreSQL 18 & Backups — [Continuous Archiving and PITR](https://www.postgresql.org/docs/current/continuous-archiving.html) · [OVHcloud Managed PostgreSQL Backups & PITR](https://help.ovhcloud.com/csm/en-public-cloud-databases-postgresql-backups)
- Testing & Chaos — [Grafana k6 Open vs. Closed Models](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/) · [Chaos Mesh](https://chaos-mesh.org/docs/)

---

## Phase 13 — Cost Model (TCO) & Scale-Tier Evolution Roadmap

**Status:** `[Decided]`

*Verification notes (Phase 13 research — 2025–2026):*
- Verified **OVHcloud `en-ca` & EU Public Cloud Pricing**: `l4-1-gpu` (`CA$1.23/hr` / `~CA$897/mo` CAD, `€0.75/hr` / `€540/mo` EU — 24 GiB VRAM, ~20 vCores, 80 GB RAM), `l40s-1-gpu` (`CA$2.29/hr` / `~CA$1,675/mo` CAD), Managed PostgreSQL Business HA (`db1-4` `CA$222/mo`, `db1-7` `CA$444/mo`, `db1-15` `CA$887/mo` — 2 HA nodes), Managed Valkey (`~€47–€55/mo`), Load Balancer + GW (`~€28/mo` / `~CA$42/mo`), and Startup Program (`€10,000` / `~CA$14,000` START credit, 12 mo, 0% equity).
- Verified **AWS Frankfurt (`eu-central-1`) Equivalent Benchmark**: `g6.xlarge` L4 GPU (`$734/mo`, only 16 GB RAM!), EKS (`$73/mo`), RDS PG Multi-AZ `db.m6i.xlarge` (`$591/mo`), NAT/EBS (`$60/mo`), plus CPU nodes & `€0.09–€0.11/GB` EU egress → **`~$1,860–$2,100+ USD/mo` (`~CA$2,600–$2,950/mo`)** (~1.6–1.8× OVHcloud with 5× less GPU-node RAM!).
- Verified **Self-Hosted Observability with OTel Collector Tail-Based Sampling**: Self-hosted **VictoriaMetrics + Grafana Tempo + Grafana Loki** inside K8s paired with OpenTelemetry Collector **`tail_sampling`** (100% of error & slow traces + 5% of healthy traces, generating **Span Metrics** *before* sampling so dashboards remain 100% accurate at `$0` external SaaS markup!).

### 13.1 Bottom-Up Monthly TCO Across 3 Scale Tiers (`OVHcloud MKS` Planning Estimates, Excl. Tax)

> **Pricing Disclaimer:** All OVHcloud hourly/monthly prices and START Program credit figures below are **planning estimates** derived from public pricing and must be re-confirmed against the active OVHcloud account, chosen region, and Startup Program offer at onboarding. Weekly batch GPU cost per window must be measured on the first staging batch (accounting for `~1+ h` GPU node readiness + `~40 GB` model weight sync before writing starts).

| Component | Tier 1 — Launch (`1k–10k DAU`, M1–M2) | Tier 2 — Growth (`100k DAU`, M3+ Online LLM) | Tier 3 — Scale (`1M DAU`) |
|---|---|---|---|
| **K8s Control Plane (OVHcloud MKS)** | `CA$0` (`€0` Free 1-AZ) | `~CA$100` (`€66` Multi-AZ Standard) | `~CA$100` (`€66` Multi-AZ Standard) |
| **CPU Worker Pool (Independently Sized — Stateless + Qdrant `Float16` + 1-Node NATS + Temporal + Obs)** | `2` dedicated CPU nodes (e.g., `b3-32`, never relying on GPU-node host RAM!): **`~CA$220–$350`** (`€150–€240`) | `4–5` dedicated CPU nodes (incl. 2-node HA Qdrant `RF=2` + 3-node NATS `R3` + L2 Valkey): **`~CA$750–$1,000`** (`€500–€680`) | `10–15` CPU nodes (multi-AZ HPA + sharded Qdrant): **`~CA$2,200–$3,200`** |
| **Load Balancer + Gateway / IP** | **`~CA$42`** (`€28`) | **`~CA$70`** (`€48`) | **`~CA$140`** (`€95`) |
| **Catalogue PostgreSQL (OVH Managed Business HA, 19 or 18 fallback)** | `Business db1-4` or `db1-7` (2-node HA): **`CA$222–$444`** (`€150–€300`) | `db1-15` Primary + Standby + **1 Streaming Read Replica**: **`~CA$1,330`** (`€900`) | Large Primary + Standby + 2–3 Read Replicas: **`~CA$2,600+`** |
| **Temporal PostgreSQL 16 (`R-20`)** | **`CA$0` extra** *(dedicated 1-pod in-cluster PG 16 StatefulSet + PVC inside CPU pool)* | **`CA$0`–`CA$87`** *(optional graduation to OVHcloud Managed PG Essential `db1-4`, `~€54/mo`)* | **`~CA$87–$222`** (Managed Essential or Business HA PG 16+) |
| **Users PG + Auth Valkey (M5 Isolated)** | **`CA$0` extra for PG** *(separate logical `users_db` on same PG cluster)* → `+CA$75` (`€50`) Managed Valkey when M5 ships | **`~CA$520`** *(graduate `users_db` to dedicated physical PG cluster + Managed Valkey HA once CPU/contention trigger fires)* | **`~CA$1,200+`** (scaled physical Users PG + Valkey Cluster) |
| **Search Compute (`VectorService`, `R-10`)** | **Path 1 (CPU benchmark passes):** **`CA$0`** *(runs on CPU pool)*<br/>**Path 2 (GPU needed):** `1× dedicated l4-1-gpu`: **`~CA$897`** (`€540` EU) | `1× dedicated l4-1-gpu` (`~CA$897`) or dedicated CPU search pool (isolated from `vLLM`) | Dedicated search GPU / CPU pool (`~CA$1,800`) |
| **LLM Compute (`vLLM`, `Q-03` / `R-10`)** | **Pre-launch fill:** local (`CA$0`)<br/>**M1–M2 weekly batch (`l40s-1-gpu`, `0→1→0` via OVH API):** **`~CA$20–$80+`** *(planning estimate; measure `~1+ h` boot + model-load fixed cost per weekly window in staging!)* | **M3+ Online LLM (`Discover`):** `1–2× dedicated l40s-1-gpu` behind **`llm-d`** (`~CA$1,675–$3,350`, **or** EU serverless LLM API at lower M3 volume) | `4–8× l40s`/`h100` behind **`llm-d`**: **`~CA$6,700–$12,000+`** |
| **Edge CDN + Images + Object Stores + 3-2-1 Backups** | Cloudflare Free (`$0`) + BunnyCDN `600 GB` (`CA$8`) + OVH S3 (`~CA$1`) + R2 DR (`$0–$3`): **`~CA$11`** | Cloudflare Free/Pro (`$0–$28`) + BunnyCDN `6 TB` (`CA$85`) + OVH S3/R2 (`CA$6`): **`~CA$91–$119`** | Cloudflare Pro/Biz + BunnyCDN `60 TB` (`CA$420–$840`) + OVH S3/R2: **`~CA$500–$900`** |
| **Observability (VictoriaMetrics + Tempo + Loki + OTel Tail-Sampling)** | **`CA$0`** *(self-hosted single-node in-cluster)* | **`CA$0`** *(self-hosted in-cluster)* | Dedicated small obs node: **`~CA$150`** |
| **Estimated Monthly Total** | **Path 1 (CPU search):** **`~CA$520–$930/mo`** *(`~€350–€630/mo`)*<br/>**Path 2 (L4 search GPU):** **`~CA$1,420–$1,830/mo`** *(`~€960–€1,240/mo`)*<br/>*Verify exact runway against active START credit offer (planning est. `~CA$14k` / `€10k` covers 8–12 months)!* | **`~CA$5,450–$7,400/mo`** *(with dedicated `l40s-1-gpu` LLM + L4 search; significantly lower if M3 uses EU serverless LLM API!)* | **`~CA$15,400–$22,000+/mo`** *(`~CA$0.015–$0.022 / DAU / mo`)* |

#### Cloud-to-Cloud Launch Sanity Check (Same Footprint: M1–M2 Launch w/ Optional Search GPU + HA PG + K8s + CDN)
| Cloud Option | Launch Monthly Estimate | Notes |
|---|---|---|
| **OVHcloud MKS (With START Credits — Planning Est.)** | **`CA$0/mo` (under credits)** → `~CA$520–$930/mo` (CPU search) or `~CA$1,420–$1,830/mo` (dedicated L4 search) | Best Year-1 runway + unmetered EU traffic + `$0` OVH Object Storage API/egress fees |
| **Post-Credit Lean Escape Hatch (`Scaleway Kapsule` + `CloudNativePG` + Serverless LLM API)** | **`~CA$450–$550/mo`** (`~€300–€370/mo`) | Rock-bottom out-of-pocket spend after credits expire before revenue catches up |
| **AWS Frankfurt (`eu-central-1`: EKS + `g6.xlarge` + Multi-AZ RDS + Egress)** | **`~CA$2,600–$2,950/mo`** (`~$1,860–$2,100 USD`) | ~1.6–1.8× pricier (with L4), steep egress & Extended Support fees |

### 13.2 Top 4 Cost-Optimization Levers (Built Into Our Architecture)

1. **Observability Without the Datadog Tax (`Decision 13.1`):** Self-host **VictoriaMetrics** (much lower RAM than Prometheus) + **Grafana Tempo** + **Grafana Loki** inside K8s, fronted by an **OpenTelemetry Collector** running **`tail_sampling`**:
   - Generate **Span Metrics** *before* sampling (so request rate, error rate, and P95/P99 SLO dashboards are **100% exact**!).
   - Keep **100% of error traces & slow traces (`> 500 ms`)**, and keep **5% of healthy fast traces** (cutting trace storage & ingest by **~90–95%** with zero loss of debugging signal!).
2. **GPU & AI Elasticity (`Q-03` / `R-10` — Zero Idle LLM Burn in M1–M2):**
   - Run the pre-launch AI fill locally (`CA$0` cloud GPU), run post-launch M1–M2 AI writing via a **weekly API-resized `l40s-1-gpu` batch window** (`0 → 1 → 0`, protected by `activeDeadlineSeconds` + independent hourly CPU reaper + `> 6 h` alert), and **benchmark `VectorService` on CPU vs. L4** before paying `~CA$897/mo` for an always-on search GPU!
   - When Milestone 3 launches interactive `Discover` (`aiSearch`), evaluate pay-per-token EU serverless LLM APIs (`~CA$20–$80/mo` at low volume) before committing to a 24/7 `l40s-1-gpu` (`~CA$1,675/mo`).
3. **Zero-Egress-Shock Image Pipeline (`Decision 8.1` & `8.2`):** Private OVHcloud Object Storage (`$0` API/egress) + self-hosted `imgproxy` (AVIF/WebP 70% smaller!) + BunnyCDN (`$0.01/GB`, dropping to `$0.005/GB` Volume Network at Scale) keeps `6 TB/mo` Growth media under **`CA$95/mo`** (vs. `CA$750+/mo` on AWS S3 + CloudFront!).
4. **TypeSafe Jev & M5 AI Taste Summary Guardrails:**
   - Cache Jev rerank results per user taste-profile hash (`15–30 min`), make M5 `generateTasteSummary` strictly **user-triggered** (rate-limited to `1/day`), and enforce hard monthly API spend caps!

### 13.3 Measurable Tier Graduation Triggers (Upgrade ONLY When Metrics Prove It!)

Never guess when to scale up — only pay for the next tier when a concrete metric crosses its trigger for **3+ consecutive days**:

| Upgrade Action | Concrete Metric Trigger | What You Turn On |
|---|---|---|
| **Add `crates/backend` replicas** | Pod CPU `> 65%` OR Tier 1 in-flight `> 70%` | K8s HPA adds pods automatically (`2 → 4 → 8`) |
| **Add Catalogue Postgres Streaming Read Replica (`-ro`)** | Primary CPU `> 50%` sustained OR P95 read query `> 80 ms` | Provision 1 OVHcloud Read Replica + enable `postgres_service` `-ro` pool |
| **Add Shared L2 Valkey for `crates/backend`** | `crates/backend` replicas `> 4` OR Postgres CPU `> 50%` sustained | Plug `ValkeyCacheStore` behind `CacheStore` trait |
| **Upgrade to `99.9%` HA Tier (Qdrant `RF=2`, 3-Node NATS, Multi-AZ MKS)** | Paid availability commitment OR sustained `>= 25k DAU` *(requires `>= 2` responders)* | Upgrade to Standard Multi-AZ MKS, `>= 3` CPU nodes across AZs, 2-node Qdrant (`RF=2`), 3-node NATS (`R3`) |
| **Add Argo CD GitOps Controller** | Second permanent cluster OR second active deployer | Install Argo CD over the existing Golden Helm Chart + `values-*.yaml` |
| **Move Temporal PostgreSQL 16 to Managed DB (`R-20`)** | In-cluster PG 16 disk/autovacuum/upgrade maintenance becomes noisy (or lossless timers become an SLA requirement) | Migrate Temporal DB to **OVHcloud Managed PostgreSQL Essential `db1-4` (PG 16, `~CA$87/mo`)** (or Business HA for lossless timers) |
| **Activate Permanent Online LLM & Scale to `llm-d` (`R-10`)** | Milestone 3 `Discover` launches (1st online LLM runtime); then `vLLM` KV-cache `> 80%` OR Tier 3 `aiSearch` shed rate `> 1%` OR P95 `> 3.5 s` | Provision dedicated `l40s-1-gpu` (or EU serverless LLM API) at M3; add 2nd dedicated `l40s-1-gpu` + activate **`llm-d` `InferencePool` + Envoy EPP** (`Decision 7.3`) when trigger fires |
| **Move M5 Auth/Sessions to Managed Valkey HA** | Milestone 5 user accounts launch | Provision isolated OVHcloud Managed Valkey (`noeviction` + HA); host `users_db` as a separate logical DB on the existing OVHcloud PG cluster (`CA$0` extra PG cost!) |
| **Split `users_db` onto Dedicated Physical PG Cluster** | Shared PG cluster CPU `> 50%` sustained OR noisy-neighbor contention (`~50k+ DAU`) | Move `users_db` onto its own physical OVHcloud PG cluster (`< 1 h`, zero code changes — already isolated logical DB + role!) |
| **Activate Post-Credit Lean Mode (If Needed)** | Month 10 of OVHcloud START credits AND monthly revenue `< CA$2k` | Migrate PG → `CloudNativePG` (`< 1 day`) &/or keep `AgentService` on EU serverless LLM API until revenue scales! |

### 13.4 Phase 13 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 13.1` — Observability Cost Model (Self-Hosted OTel Tail-Sampling vs. Managed SaaS) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A (Small Self-Hosted Launch Stack)** — run a single-node in-cluster **VictoriaMetrics + Grafana Loki + Grafana + Grafana Tempo (strictly with OTel Collector `tail_sampling`: exact Span Metrics computed before sampling, keeping 100% of error & slow `> 500 ms` traces and 5% of healthy fast traces)** under explicit Kubernetes CPU/RAM limits so monitoring cannot starve app pods on 2 CPU nodes, paired with an external **uncached BFF synthetic check (`POST /graphql` read)** and an Alertmanager continuous `Watchdog` heartbeat. Measure actual active series in staging before ever evaluating Grafana Cloud Free's `10k`-series cap as a later way to remove stateful monitoring pods. Rejected Option B (assuming Grafana Cloud Free fits unproven cluster series counts).

#### `Decision 13.2` — Full TCO Model, Post-Credit Escape Hatch & Measurable Graduation Triggers — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 13.1–13.3 planning TCO roadmap — running on **OVHcloud MKS** (all OVHcloud prices and START credit figures marked as planning estimates to re-confirm at onboarding), eliminating idle M1–M2 LLM GPU spend via local pre-launch fill + weekly API-resized `l40s-1-gpu` batch windows (`0 → 1 → 0` + hourly CPU reaper + `> 6 h` alert), gating any always-on `l4-1-gpu` search GPU behind the §12.4 3-part CPU-vs-L4 staging benchmark (`~CA$520–$930/mo` CPU-search launch vs. `~CA$1,420–$1,830/mo` dedicated L4-search launch), hosting Temporal on a dedicated in-cluster PostgreSQL 16 StatefulSet (`CA$0` extra until Managed Essential graduation triggers), hosting `catalogue_db` and Milestone 5 `users_db` as separate logical databases with isolated roles & PgBouncer pools on **one** OVHcloud Managed PostgreSQL cluster (19 if listed at launch; else 18 fallback) until Growth triggers justify a second physical cluster, maintaining the documented Month-10 post-credit lean escape hatch (`CloudNativePG` + EU serverless LLM API / portable `Scaleway Kapsule` at `~CA$450–$550/mo`), enforcing TypeSafe Jev / M5 AI taste-summary spend guardrails, and gating all tier upgrades behind measurable 3-day metric triggers. Phase 13 is complete.

### Study & Reference Links
- System Design Primer — [Performance vs. Scalability](https://github.com/donnemartin/system-design-primer#performance-vs-scalability) · [Latency vs. Throughput](https://github.com/donnemartin/system-design-primer#latency-vs-throughput)
- OpenTelemetry & Observability — [Tail Sampling Processor](https://opentelemetry.io/docs/concepts/sampling/#tail-sampling) · [VictoriaMetrics](https://docs.victoriametrics.com/) · [Grafana Tempo](https://grafana.com/docs/tempo/latest/)
- Cloud & Storage Pricing — [OVHcloud Public Cloud Pricing (CA)](https://www.ovhcloud.com/en-ca/public-cloud/prices/) · [OVHcloud Startup Program](https://startup.ovhcloud.com/en-ca/) · [Scaleway Pricing](https://www.scaleway.com/en/pricing/) · [Cloudflare R2 Pricing](https://developers.cloudflare.com/r2/pricing/) · [Bunny.net Pricing](https://bunny.net/pricing/)

---

## Appendix — Verified References & Official Documentation

Every architectural decision in this document was verified against Echora's internal specifications and the following official external standards and crate/library documentation:

### Internal Echora Specifications
- [Architecture Index](Architecture%20Index.md) · [Frontend & Backend Discovery Plan](frontend_plan.md) · [Database Schema](Database%20Schema.md) · [PostgreSQL Integration Architecture Decision](postgres_integration_architecture_decision.md) · [Echora Contracts](echora_contracts.md) · [Event-Driven Architecture](event_driven_architecture.md) · [Event Schema Specification](event_schema_specification.md) · [Update Service](update_service.md) · [Agent Service](agent_service.md) · [Observability](../observability.md) · [Coding Style](../CODING_STYLE.md) · [Rust Guidelines](../rust-guidelines.txt) · [Timezone Analysis](../timezone_analysis.md) · [Vector Service Capacity Plan](../vector_service_capacity_plan.md) · [PostgreSQL Service Benchmark Plan](../postgres_service_benchmark_plan.md)

### Architecture, API, Security & GraphQL Standards
- **Foundational System Design Reference:** Donne Martin — *The System Design Primer* (`https://github.com/donnemartin/system-design-primer`)
- **BFF & Edge Layering:** Sam Newman — *Backends For Frontends* (`https://samnewman.io/patterns/architectural/bff/`) & Microsoft Azure Architecture Center — *Backends for Frontends Pattern* (`https://learn.microsoft.com/en-us/azure/architecture/patterns/backends-for-frontends`)
- **gRPC / API Design (Google AIPs):** AIP-122 Resource Names (`https://google.aip.dev/122`), AIP-136 Custom Methods (`https://google.aip.dev/136`), AIP-158 Pagination (`https://google.aip.dev/158`), AIP-164 Soft Delete (`https://google.aip.dev/164`)
- **GraphQL Standards & Security:** GraphQL-over-HTTP Spec (`https://graphql.github.io/graphql-over-http/`), Relay Cursor Connections Spec (`https://relay.dev/graphql/connections.htm`), OWASP GraphQL Cheat Sheet (`https://cheatsheetseries.owasp.org/cheatsheets/GraphQL_Cheat_Sheet.html`), GraphQL Inspector (`https://the-guild.dev/graphql/inspector`), GraphQL Code Generator (`https://the-guild.dev/graphql/codegen`), Buf Breaking Change Detection (`https://buf.build/docs/breaking/overview`)
- **Browser Auth & BFF Token Isolation:** IETF *OAuth 2.0 for Browser-Based Applications* (`https://datatracker.ietf.org/doc/html/draft-ietf-oauth-browser-based-apps`)

### Vector Search, Recommendations & TypeSafe Jev
- **Qdrant Query, Recommend (`BEST_SCORE`) & Hybrid `Prefetch` + `RRF` API:** `https://qdrant.tech/documentation/concepts/explore/` & `https://qdrant.tech/documentation/concepts/hybrid-queries/`
- **PostgreSQL 18 Indexing (`pg_trgm` GIN & `text_pattern_ops` B-tree):** `https://www.postgresql.org/docs/current/pgtrgm.html` & `https://www.postgresql.org/docs/current/indexes-opclass.html`
- **TypeSafe Jev (System One Calibrated Decision Models):** Documentation Index (`https://docs.typesafe.ai/llms.txt`), Primitives (`https://docs.typesafe.ai/go/primitives.md`), Patterns (`https://docs.typesafe.ai/go/patterns.md`), Cookbooks (`https://docs.typesafe.ai/go/cookbooks.md`)
- **NATS JetStream Ephemeral Pull Consumers:** `https://docs.nats.io/nats-concepts/jetstream/consumers`

### Rust Backend Crates (Verified for Edition 2024 / MSRV 1.92)
- `axum` (`https://docs.rs/axum`) · `async-graphql` (`https://async-graphql.github.io/async-graphql/en/`) · `tower` & `tower-http` (`https://docs.rs/tower-http`) · `tower_governor` (`https://docs.rs/tower_governor`) · `moka` (`https://docs.rs/moka`) · `fred` (`https://docs.rs/fred`) · `redis` (`https://docs.rs/redis`) · `tonic` (`https://docs.rs/tonic`) · `utoipa` (`https://docs.rs/utoipa`) · `imagesize` (`https://docs.rs/imagesize`) · `tokio-util` (`https://docs.rs/tokio-util`) · `opentelemetry-http` (`https://docs.rs/opentelemetry-http`)

---

**Status**: Draft *(Phases 0–6 `[Decided]`; Phases 7–13 `[Open]`)* | **Last Updated**: 2026-12-17
