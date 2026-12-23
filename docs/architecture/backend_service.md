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
>
> **Authoritative Section Index (`SDR-14` — Single Source of Truth):**
> - **Timeouts, Retries & Circuit Breakers:** **§6.3** (per-downstream gRPC budgets & breakers) and **§8.4** (end-to-end HTTP / SSR / DB timeout & keepalive chain) — any summary mention elsewhere defers to these two tables.
> - **Cache Lifetimes & Keys:** **§3.3** (Cache Waterfall & Placement Matrix).
> - **Downstream RPC Inventory:** **§5.3** (replaced by committed `protos/` once implemented).
> - **Public GraphQL & REST Contracts:** **§5.1** (replaced by committed `contracts/graphql/schema.graphql` and `contracts/openapi/visual-search.json` once implemented).
> - **Planned Doc Split (`SDR-14`):** Platform, recovery, and cost (§7–§13) move into `docs/architecture/platform_infrastructure.md` on their next major edit rather than delaying Milestone 1.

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
| **PostgreSQL Service** | Rust (`crates/postgres_service`, `:8004`) | **Built (core)** — storage, merges, outbox relay, basic reads (`GetAnime`, `GetEpisode`, `ListEpisodes`, `GetCharacter`, `ListEntityVersions`) | Primary read store (read-only mTLS ACL for Backend); returns `version` + `next_refresh_at` | Missing **11 M1 anime-first RPCs** (`GetAnimeDetail`, `GetAnimeRedirect`, `ListAnimeByIds`, `BrowseAnime`, `ResolveCompanyIds`, `ListAnimeEpisodes`, `ListAnimeCharacters`, `ListAiringSchedule`, `ListFilterFacets`, `SuggestAnimeTitles`, `SearchCompanies`) + additive `EntityVersion.is_nsfw = 3` on `ListEntityVersions` (`M-05`), Post-M1 standalone-page RPCs (`ListCharacterAnime`, `GetCompany`, `ListCompanyAnime`; `/episode/:id` reuses existing `GetEpisode` + `is_nsfw`), M2 Knowledge Graph & batch RPCs (`ListCompaniesByIds`, `ListSourceMaterialsByIds`, `ListCharactersByIds`, `FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities`), and M4 `ListEpisodesByIds` |
| **Vector Service** | Python (`apps/vector_service`, `:8001`) | **Built (search)** — `VectorSearchService.Search` (BGE-M3 dense+sparse, OpenCLIP image, payload filters, `with_payload=false`) | Direct hybrid text & visual search (returns IDs + scores) | NATS catalogue event consumers (`vector-anime`, `vector-episode`, `vector-character`) planned; `similar_to_entity_id` (Phase 2) and multi-dimensional named vectors / weighted RRF (Phase 4) planned; `vector_search.proto` not yet in `crates/echora_protos` |
| **Update Service / Temporal** | Rust (`crates/update_service` + `crates/temporal_workflows`, `:8006` / `:7233`) | **Built (core)** — refresh workflows, sweep, requested merges, episode tracking, seed load | Backend calls `UpdateService.RequestRefresh` (`:8006`) on post-load browser hint when `next_refresh_at` is due (non-bot, rate-capped); **zero direct Temporal client in Backend (`R-16`)** | `RequestRefresh` gRPC endpoint + `UPDATE_MAX_USER_REFRESHES_PER_MINUTE=3` cap & `15 min` dedupe to be added |
| **Agent Service** | Python (`apps/agent_service`, `:8005`) | **Built (Jev review suggestions only)** — `SuggestPageAnswers`, `JudgeOpenCases` | Milestone 3 unified synchronous gRPC natural-language search (`Discover` across Anime/Character/Episode) + Milestone 5 TypeSafe **Jev** calibrated recommendation re-ranking | Temporal AI-field worker (synopsis/plot/setting/feel terms) and `Discover` / Jev recommendation RPCs not built yet; `agent_service.proto` not in `crates/echora_protos` |
| **Enrichment Service** | Python (`apps/enrichment_service`, `:8002`) | **Built** — `FetchPage`, `Merge*`, `StartSeedCleaning` | **No direct Backend call** (called only via Temporal workflows / operator tools) | `RunPipeline` removal tracked separately |
| **Users Service** | Undecided (Planned, Phase 5) | **Not built** | Phase 5 accounts, MAL/AniList OAuth, watchlists, ratings, taste profiles over gRPC | Entire service, proto, and DB are future work |
| **Notification Service** | Undecided (Planned) | **Not built** | **No direct Backend call** (consumes `NOTIFICATION_EVENTS` from NATS) | Future work |
| **Review Page** | Python (`apps/review_page`, `127.0.0.1:8003`) | **Built (local HTTP)** | Separate internal operator UI; **not** routed through public Backend | Moves to PostgreSQL approval queue later |
| **Redis / Valkey** | `redis:8.10.2` (`:6379`, 32 DBs in dev) | **Running in dev** (DB 0 enrichment, DB 1 vector, DB 2 agent, DB 16–31 tests) | **No Redis/Valkey in `crates/backend` for Milestone 1** (`moka`-only; narrow `CacheStore` trait kept for Growth L2 Valkey; M5 `auth_valkey` owned strictly by `UsersService`) | Growth L2 Valkey & M5 `auth_valkey` deferred to their triggers |
| **NATS JetStream** | `nats:2.15.3-alpine` (`:4222`) | **Running in dev** (`ANIME_EVENTS`, `ANIME_DLQ`, `NOTIFICATION_EVENTS`) | **No NATS consumer in `crates/backend` for Milestone 1** (used for `PostgresService` → `VectorService` sync; Backend uses `<= 60 s` time-based `moka` expiry) | `VectorService` catalogue consumers (`ECHO-114`) |
| **Frontend** | Undecided (Planned) | **Not built** | Sole external consumer of Backend (Phases 1–5 in `frontend_plan.md`) | Framework (SSR vs. SPA), client types, and launch scope to be confirmed |

### 0.2 Repository, Rust & Observability Guardrails (Inherited)

All design decisions for `crates/backend` must respect existing repository contracts:

- **Rust Toolchain & Workspace (`Cargo.toml`, `crates/AGENTS.md`):** Edition `2024`, MSRV `1.92`, workspace resolver `3`, centralized `[workspace.dependencies]` and `[workspace.lints]` (`unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::all + pedantic` under `-D warnings`, `wildcard_enum_match_arm = "deny"`, `unwrap_used = "warn"`, `expect_used = "warn"`).
- **Crate Layering (`crates/AGENTS.md`):** Thin binary entry point over library crate(s); production binaries use `mimalloc` and compile with `target-cpu=x86-64-v3`. Existing reusable crates for `crates/backend`: `common`, `echora_domain`, `echora_protos` (zero `event_bus` or `temporal_workflows` dependency in M1 BFF).
- **Coding Style (`docs/CODING_STYLE.md`, `docs/rust-guidelines.txt`, `ms-rust` skill):** Verb-first 2+ word function names (`get_`, `find_`, `resolve_`, `build_`, `read_`/`load_`/`fetch_`, `is_`/`has_`), domain-aligned nouns, no bare adjectives, **500 LOC/file** (models exempt), **50 LOC/function** (tests exempt), zero legacy aliases or shims, M-CANONICAL-DOCS format.
- **Contracts (`docs/architecture/echora_contracts.md`):** `anime.py` → `anime.proto` is the single catalogue schema source of truth; Backend is strictly a schema consumer via `crates/echora_protos` (exhaustive destructuring/matching so proto changes fail at compile time).
- **Security (`docs/architecture/postgres_integration_architecture_decision.md`):** Unauthenticated in local dev; before shared deployment: mTLS between internal gRPC services with per-method ACLs (Backend gets read-only `PostgresService` RPCs and zero Postgres/NATS/Redis/Temporal credentials).
- **Observability (`docs/observability.md`):** OTLP gRPC (`:4317`) via `common::init_telemetry`, W3C `traceparent` propagation, JSON logs with `trace_id`/`span_id`; launch availability target is **`99.5%`** (graduating to `99.9%` per §12.3 — note `docs/observability.md` §3 needs a follow-up sync from `99.9%`), P99 < 500 ms search / < 2 s other RPCs.

### 0.3 Entry-Point Pattern Decision (`[Decided]`)

**Selected Pattern:** **Experience-Focused GraphQL BFF (`crates/backend`) behind a Thin Infrastructure Edge (Reverse Proxy / Ingress / CDN)**.

| Dimension | Pure API Gateway *(Rejected)* | Pure BFF Direct to Internet *(Rejected)* | Selected: Thin Infra Edge + Rust GraphQL BFF (`crates/backend`) |
|---|---|---|---|
| **Edge L4/L7 Defense (TLS, WAF, DDoS, Static CDN)** | Strong | Weak — mixes infra defense into app binary | Handled cleanly by Reverse Proxy / Ingress / CDN |
| **Multi-Service Read Aggregation & Hydration** | Poor — risks "Bloated Gateway" anti-pattern | Strong | Strong — `crates/backend` owns Vector→Postgres hydration, Graph→Entity hydration, `DataLoader` batching, view shaping |
| **Protocol Translation (GraphQL/HTTP ↔ Internal gRPC)** | Partial (generic transcoding only) | Strong | Strong — typed Tonic clients (`PostgresService`, `VectorService`, `UpdateService.RequestRefresh`, `AgentService`, `UsersService`), in-process L1 `moka` cache, and `imgproxy` HMAC signing |
| **Domain / Business Logic Isolation** | High | Moderate (requires discipline) | High — explicit ownership matrix keeps merging, ranking, persistence, and auth stores in downstream services |
| **Operational Overhead** | Low (if off-the-shelf) | Low (1 service) | Low — single Rust service (`crates/backend`) behind standard deployment ingress; responsive web only (no mobile BFF split needed) |

*Verification notes:* Grounded in Sam Newman's BFF pattern (avoiding a bloated general-purpose gateway), Microsoft Azure Architecture Center's complementary Edge Gateway + BFF layering, and modern Rust `axum` + `async-graphql` + `DataLoader` + `tower-http` + `tonic` BFF architecture patterns.

### 0.4 Phase Roadmap & Order Rationale (`[Decided]`)

1. **Phase 1 — Scope, Service Boundaries & Functional Requirements:** Lock down the exact ownership matrix, end-to-end top-down flows across Milestones 1–5 of `frontend_plan.md`, read-only vs. side-effecting flows (refresh-on-open), downstream contract gaps, and isolation/stubbing strategy for unfinished services.
2. **Phase 2 — Non-Functional Requirements (NFRs) & Operational Constraints:** Define latency/throughput/payload budgets, availability/degradation goals, caching/CDN expectations, security/auth/rate-limiting posture, and observability targets *before* locking transport/caching details.
3. **Phase 3 — High-Level Architecture & Communication Patterns:** Design GraphQL execution (`POST /graphql` Trusted Documents) + minimal companion HTTP routes (health, visual search, post-load refresh hint), downstream Tonic mTLS gRPC transports, in-process L1 `moka` caching (with `CacheStore` Growth seam), request lifecycle, middleware pipeline, and fan-out/hydration patterns.
4. **Phase 4 — Entity, Domain & Contract Models:** Design anti-corruption View Models / DTOs (`AnimeCard`, `AnimeDetail`, `SearchResult`, `AnimeLookupResult` redirect union), canonical error model (bridging `tonic::Status` and `ErrorDetails`), cursor pagination/filtering conventions, and schema evolution rules.
5. **Phase 5 — API Surface & Contract Specification:** Define the concrete GraphQL SDL & companion HTTP route inventory, status codes, idempotency & cache headers, exact downstream gRPC contract delta (`PostgresService`, `VectorService`, `AgentService`), and frontend TypeScript codegen workflow (framework-agnostic for SSR or SPA).
6. **Phase 6 — Rust Implementation Blueprint & Resilience Design:** Define workspace crate layout (`crates/backend` + library split), exact crate choices (`axum`, `tower`/`tower-http`, `async-graphql`, `moka`, `tonic`, `echora_protos`, `common`, `mimalloc`), resilience mechanics (deadlines, retries, circuit breakers, load shedding, graceful shutdown), and layered test strategy.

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
    Web["Responsive Web App<br/>(Hybrid SSR + Client)"]
    Edge["Cloudflare Edge +<br/>Envoy Gateway<br/>(TLS, WAF, AOP mTLS)"]
    BFF["crates/backend<br/>(Rust GraphQL BFF + L1 moka)"]
    PG["PostgresService<br/>(gRPC :8004, Read-Only ACL)"]
    VS["VectorService<br/>(gRPC :8001)"]
    UP["UpdateService<br/>(gRPC :8006, RequestRefresh)"]
    AS["AgentService<br/>(gRPC :8005, Milestone 3)"]
    US["UsersService<br/>(gRPC :8008, Milestone 5)"]

    Web <-->|"HTTPS / POST /graphql"| Edge
    Edge <-->|"HTTP / GraphQL"| BFF
    BFF -->|"Batch hydration, browse, detail, graph"| PG
    BFF -->|"Hybrid text/image & similarity IDs"| VS
    BFF -->|"Post-load /api/v1/refresh-hint (non-bot, capped)"| UP
    BFF -.->|"Milestone 3: NL search"| AS
    BFF -.->|"Milestone 5: Auth, watchlist, ratings"| US
```

| Product Milestone | User-Facing Flow | Traversal Path | Read / Side Effect |
|---|---|---|---|
| **Milestone 1 (MVP)** | **Catalogue Browse & Structured Filters** (`/anime`) | Web → BFF (`browseAnime`) → `PostgresService.BrowseAnime` (cursor-paged `AnimeCard`) | Pure read |
| **Milestone 1 (MVP)** | **Filter Facets & Studio Lookup** (filter sidebar) | Web → BFF (`animeFilterFacets`, `searchCompanies`) → `PostgresService` (cached in L1 `moka`, `15 min` facets / `60 s` typeahead) | Pure read *(gap identified)* |
| **Milestone 1 (MVP)** | **Quick Title Autocomplete** (header search bar) | Web → BFF (`suggestAnimeTitles`) → `PostgresService` prefix/trigram lookup (bypasses BGE-M3 inference) | Pure read *(gap identified)* |
| **Milestone 1 (MVP)** | **Airing Schedule** (`/schedule`) | Web → BFF (`airingSchedule(fromUtc, toUtc)`) → `PostgresService.ListAiringSchedule` | Pure read (UTC window; client groups local weekday) |
| **Milestone 1 (MVP — Anime First)** | **Anime Detail Page** (`/anime/:id`) | Web → BFF → L1 `moka` cache → miss → `PostgresService.GetAnimeDetail` (+ `AnimeCardLoader` for relation/partial-source cards; studios, cast, and episode rows shown inline; standalone Episode/Character/Company pages follow once their pipelines & AI text are ready) | **Pure side-effect-free read.** Refresh-on-open triggers from a separate uncached post-load browser call → `UpdateService.RequestRefresh`. *Known launch limits:* finished works' inline casts refresh only via character discovery passes until standalone character pages ship, and inline episode rows show number/title/air date only (no AI synopses yet). |
| **Milestone 1 (MVP)** | **Merged-Anime Redirect** (`/anime/:oldId`) | Web → BFF (`anime(id)`) → `PostgresService.GetAnimeDetail` (`NOT_FOUND`) → `GetAnimeRedirect` → GraphQL union `AnimeMoved` (SSR `307` `< 30 d` / `301`/`308` `>= 30 d`) | Pure read (no refresh triggered on tombstoned work) |
| **Milestone 1 (MVP)** | **Regular Hybrid Text Search** (`/search`) | Web → BFF (`search`) → `VectorService.Search(with_payload=false)` → `DataLoader` → `PostgresService.ListAnimeByIds` | Pure read (preserves Vector rank, drops deleted IDs) |
| **Milestone 1 (MVP)** | **Visual / Image Search** (screenshot/poster) | Web → BFF (validates MIME/magic bytes/size) → `VectorService.Search(image, with_payload=false)` → `PostgresService.ListAnimeByIds` | Pure read |
| **Milestone 2** | **Similar Anime** (Overall / Content / Visual) | Web → BFF (`similarAnime`) → `VectorService.Search(similar_to_entity_id)` → `PostgresService.ListAnimeByIds` | Pure read |
| **Milestone 2** | **Knowledge Graph Explorer & Connection Paths** | Web → BFF (`connections`, `connectionPath`) → `PostgresService.FindNeighbors`/`FindReachable`/`FindPath` (default walk: work→work relation types `SEQUEL`/`PREQUEL`/`SIDE_STORY`/`PARENT_STORY`/`SUMMARY`/`FULL_STORY`/`SAME_FRANCHISE`/`SAME_SETTING`/`ALTERNATIVE_VERSION`/`ALTERNATIVE_SETTING`/`SPIN_OFF`/`CROSSOVER`/`CHARACTER`/`ADAPTATION`/`OTHER` + `STUDIO`; `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, `ADAPTED_FROM`/`WAS_ADAPTED_TO` opt-in on request; surfaces provider-agreement counts) → `DataLoader` batch hydration | Pure read |
| **Milestone 2** | **Structural Compare** (2 anime) | Web → BFF (`compareAnime(firstId, secondId)`) → `PostgresService.CompareEntities` + `ListAnimeByIds` | Pure read |
| **Milestone 2** | **Discovery Dashboard** (`/`) | Web → BFF fans out independent section resolvers (`CurrentlyAiring`, `TopRated`, `NewestReleases` with `aired_from <= now()`, `HiddenGems`, optional `Upcoming` with `aired_from > now()`) | Pure read (partial-response resilient) |
| **Milestone 3** | **Unified Natural-Language AI Search** (`aiSearch`) | Web → BFF → `AgentService.Discover` (owns 100% of intent parsing; returns ranked mixed Anime/Character/Episode IDs) → parallel `DataLoader`s (`ListAnimeByIds`/`ListCharactersByIds`/`ListEpisodesByIds`); chip tweaks re-run deterministic `search` directly | Pure read |
| **Milestone 3** | **Character Semantic Search** | Web → BFF (`searchCharacters`, `similarCharacters`) → `VectorService` → `PostgresService.ListCharactersByIds` | Pure read |
| **Milestone 4** | **Multi-Dim Weight & Direction Sliders** | Single `similarAnime(animeId, modality, weights?, directions?, first)` → `VectorService` (Weighted RRF + direction vector/boost math over full index) → `ListAnimeByIds` *(client debounces ~150ms on drag — zero duplicated JS scoring math)* | Pure read |
| **Milestone 4** | **People (Staff/VAs) & Episode Search** | Additive GraphQL types/queries over `PostgresService` (`P-ECHO-20`) and `VectorService` (`vector-episode-consumer`) | Pure read |
| **Milestone 5** | **Accounts, OAuth Linking, Unlinked List Import/Sync, Watchlist & Franchise Bulk-Add** | Web (`HttpOnly` cookie) → BFF (`/graphql` + `/auth/*` + `/auth/callback/<provider>` + `/api/v1/library/import`) → `UsersService` (+ Temporal sync/import job resolving provider IDs via `PostgresService.FindEntitiesByPages`); `franchiseChainPreview` walks `PostgresService` `graph_edge` (`SEQUEL`/`PREQUEL`, type-filtered) → `bulkUpsertWatchlistEntries` | Reads + authenticated mutations delegated to `UsersService` |
| **Milestone 5** | **Multi-Interest + Jev Personalized Recommendations** | Pre-computed asynchronously (Temporal → `UsersService` multi-interest clusters + negative vectors → `VectorService` Qdrant Recommend + `PostgresService` graph → `AgentService` TypeSafe **Jev** calibrated fit/dealbreaker re-ranking); BFF reads cached personalized `discoveryFeed` shelves in `< 30 ms` + `dismissRecommendation` feedback | Pure read on homepage (`< 30 ms`); async recompute on list updates |

#### Closed Product Scope Decisions (Resolving `frontend_plan.md` Open Questions)
- **Public discovery first:** Launch Milestones 1–4 are strictly public discovery; user accounts, watchlists, ratings, and personalization ship in **Milestone 5 (`UsersService`)**.
- **Milestone 1 entity scope (Anime-first, `Q-10`, `SDR-13`, `H-02`):** Launch ships **Anime** first (`browseAnime`, `search`, `airingSchedule`, and Anime detail pages with studios, cast, and episodes inline). **`ECHO-134` (duplicate company & source-material merges/redirects) is a pre-production fill prerequisite** — not just a gate on standalone `/company/:id` pages — because conflicting duplicate company/source-material xrefs currently refuse saving affected works (`crates/postgres_db/src/anime_relations.rs`) and split studio filter results (`/anime?companyIds=...`). Standalone Episode, Character, and Company pages are **Post-M1** — their contracts remain fully specified in §5.1 and §5.3 so they can be pulled forward additively if their pipelines finish before launch without blocking M1. **Zero dead links in M1:** Episodes and Characters tab cards on `/anime/:id` render without links until their standalone pages ship, and studio chips link to `/anime` filtered by `companyIds` until `/company/:id` ships (when Episode/Character pages ship without AI text, mark them `noindex`); People/Staff wait for Milestone 4 (`P-ECHO-20`).
- **Search entry points:** Conventional `browseAnime` + deterministic `search` launch in Milestone 1 and coexist alongside `aiSearch` in Milestone 3.
- **Milestone 2 Knowledge Graph defaults:** Default walks follow `graph_edge_shape` work→work relation types plus `STUDIO`, with `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, and `ADAPTED_FROM`/`WAS_ADAPTED_TO` opt-in on request, surfacing provider-agreement counts.

### 1.2 Explicit Ownership Matrix & Anti-Bloat Guardrails

To prevent domain logic, ranking algorithms, or persistence rules from leaking into the BFF:

| Responsibility | Owning Layer | Explicit Non-Owner / Pushback Rule |
|---|---|---|
| **TLS termination, HTTP/2–3, WAF, DDoS, IP throttling, edge bot scoring headers, static/image CDN** | **Infra Edge** (Reverse Proxy / Ingress / CDN) | `crates/backend` never terminates public TLS or serves static media |
| **GraphQL schema, query depth/complexity caps, input bounds, request-scoped `DataLoader` batching, view-model shaping (ACL), partial-failure isolation** | **`crates/backend` (BFF)** | Downstream services never format UI-specific GraphQL view shapes |
| **Cross-service read fan-out & hydration** (Vector IDs → Postgres cards; Graph node IDs → typed entities; Phase 5 `UsersService` library overlay) | **`crates/backend` (BFF)** | `PostgresService` never calls other services; `VectorService` never hydrates full catalogue pages |
| **Entity & facet read caching (in-process L1 `moka`, `<= 60 s` TTL; optional Growth L2 Valkey behind `CacheStore` trait) + `imgproxy` HMAC preset URL signing** | **`crates/backend` (BFF)** | `PostgresService` owns DB + outbox publishing + pure `MirroredImageRef` metadata, never BFF response caches or CDN signing keys |
| **Refresh-on-open trigger gating** (browser post-load call, per-visitor `1 / 5 min` IP cap, `next_refresh_at <= now` due check, stale-on-error skip, fire-and-forget call to `UpdateService.RequestRefresh`) | **`crates/backend` (BFF)** | `crates/backend` **never** connects to Temporal (`:7233`) or imports `temporalio-client` (`R-16`); detail reads have zero side effects |
| **Canonical catalogue persistence, SQL filtering/sorting/cursor pagination, `*_visible` visibility filtering, redirect resolution (`merged_into_anime_id`), Knowledge Graph SQL walks (`graph_edge`)** | **`PostgresService`** | `crates/backend` never connects to PostgreSQL or sorts/filters unpaginated tables in memory |
| **Embeddings (BGE-M3, OpenCLIP), vector/sparse search, RRF/Weighted RRF fusion, Qdrant payload filters, similarity-by-ID** | **`VectorService`** | `crates/backend` never queries Qdrant, runs ML models, or computes vector re-ranking |
| **Provider crawling, rate-limited fetching, multi-provider merging, field corrections, deduplication, budgeted-provider pacing (`FetchBudgetedPagesWorkflow`)** | **`EnrichmentService` + `UpdateService` (Temporal)** | `crates/backend` never calls `EnrichmentService` and never owns provider budgets |
| **NL intent parsing, query expansion, multi-hop AI retrieval planning, grounded match explanations, AI-written text fields, TypeSafe Jev calibrated judgments** | **`AgentService`** | `crates/backend` never calls vLLM/LLMs/Jev or constructs prompts |
| **User accounts, multi-provider OAuth tokens (MAL PKCE, AniList, Kitsu), unlinked XML/JSON list import & deterministic sync, watchlists (`WatchStatus`, `BulkUpsertEntries`), ratings, preferences, multi-interest taste clusters & pre-computed recommendation shelves** | **`UsersService` (Milestone 5)** | `crates/backend` validates/propagates session identity & delegates mutations; never persists user domain state, tokens, or recommendation scoring |
| **Operator seed cleaning, approval queue review, feel-term rating** | **`apps/review_page` + Temporal CLI** | `crates/backend` exposes **zero** admin/operator mutations or backdoors |

### 1.3 Refresh-on-Open Policy, Cap & Temporal Security Boundary (`R-05`, `R-16`, `Q-04`)

Because opening a detail page may trigger an asynchronous background write workflow, refresh-on-open is strictly isolated behind **`UpdateService.RequestRefresh(entity_type, entity_id)`** (internal gRPC on `:8006`, allow-listed strictly to `crates/backend`) so **`crates/backend` has zero Temporal client and zero network path to Temporal `:7233`**:

1. **Zero side effects on detail reads + stateless signed `refreshHintToken` (`F-06`):** `GetAnimeDetail`, `GetEpisode`, and `GetCharacter` reads are 100% pure. When resolving `Anime`, `Episode`, or `Character`, a field resolver checks the entity's cached `next_refresh_at` and stale-on-error flag **per request** (never storing tokens inside `moka` entries!):
   - **If fresh (`next_refresh_at > now`) or served via stale-on-error:** `refreshHintToken` is `null`, so the browser sends **zero** refresh-hint requests (eliminating >95% of beacon HTTP chatter).
   - **If due (`next_refresh_at <= now`) and not stale-on-error:** emits a short-lived signed token `v1:<ENTITY_TYPE>:<uuid>:<exp_unix>` + `.` + `HMAC-SHA256(BACKEND_REFRESH_HINT_SECRET, payload)` (`60 s` TTL; `SOPS + age` secret with comma-separated `new,old` rotation).
2. **BFF pre-gates on `POST /api/v1/refresh-hint` (before calling `UpdateService.RequestRefresh`):**
   - **Stateless HMAC + expiry verification (`< 5 µs` in RAM):** Accepts same-origin `{ "token": "..." }` (`Cache-Control: no-store`, `Content-Type: application/json`, strict `Origin` check matching the canonical site origin, and `X-Echora-Client` — which a cross-origin page cannot attach because the browser would preflight and production emits no CORS policy). Any replica (Pod A or Pod B) verifies signature and `60 s` expiry without touching `moka` or `PostgresService`, rejecting arbitrary-UUID probing immediately.
   - **Per-visitor cap:** Max **`1` refresh trigger per visitor IP per `5 minutes`** (`CF-Connecting-IP`, per-replica in-memory GCRA) to bound replay within the 60-second token window.
   - **Non-blocking & fail-open:** Fire-and-forget inside a bounded `Semaphore(32)` with a `500 ms` timeout; errors increment the backend refresh-hint counter (carrying aggregate attribute `client = browser | flagged_bot` from Cloudflare bot signals — never a per-IP label, `Q-09`) and never affect reads.
3. **Centralized admission & Temporal dispatch in `UpdateService` (`R-05` Option A start, `F-06`, `Q-09`):**
   - **Global cap (`UPDATE_MAX_USER_REFRESHES_PER_MINUTE = 3`, env-configurable, `M-03`, `M-06`):** Kept strictly below the slowest shared provider queues (`MAL_QUEUE_RPS_LIMIT = 0.08` and `ANISEARCH_QUEUE_RPS_LIMIT = 0.08` = `4.8` pages/min = `48,384` pages/wk each; a saturated `3/min` cap is `30,240` pages/wk = `62.5%`). **Honest sweep capacity:** MAL is the higher-volume of the two `0.08` queues (`31,112` linked works = `64.3%` vs. AniSearch's `21,415` = `44.3%`; MAL's 30-year weekly sweep alone covers `~26,452` works = `55%`). Milestone 1 is safe because user refreshes and weekly sweeps overlap on the same works (a user-refreshed work is no longer due), **but Priority 1 user refreshes dispatch ahead of Priority 3 sweeps in Temporal — monitor `update_service.sweep.oldest_overdue_seconds` (no `provider` label, alerting `> 72 h` past `next_refresh_at`), `update_service.provider.last_success_timestamp_seconds{provider}` (loaded from PostgreSQL at start across all 8 providers: `anidb`, `anilist`, `anime_planet`, `animeschedule`, `anisearch`, `kitsu`, `mal`, `syoboi`; alerting on `time() - ... > 36 h` for `anidb` and `> 24 h` for the other 7, silenced when per-provider due count is `0`), and `update_service.provider.paused{provider}` (`0`/`1`, default `0`, alerting when `1` for `> 50%` of 7 days to catch flapping bans), and recalculate the cap (or add per-entity shares) for both queues before Post-M1 standalone character/episode pages ship**. Runs on **1 `update_service` pod** at launch; dropped hints only delay a refresh until a later visit or scheduled sweep and never fail page loads.
   - **Per-entity coalescing (`UPDATE_USER_REFRESH_DEDUPE_SECS = 900` = `15 min`):** Bounded in-memory dedupe map in `UpdateService` so re-opening an already queued page never re-spends the `3/min` cap; Temporal's `USE_EXISTING` + `RefreshAnimeWorkflow::user_opened` signal-with-start (`ECHO-119`) remains the durable idempotency backstop across restarts.
   - **Refusal metric & Month-1 trigger (`Q-09`):** `update_service` emits OTel counter **`update_service.refresh_hint.requests`** (`outcome = accepted | deduped | dropped_rate_limit`). If `dropped_rate_limit / (accepted + dropped_rate_limit)` exceeds **`15%` for 7 consecutive days** (reviewed after Month 1): **(1)** inspect `crates/backend`'s `client = browser | flagged_bot` breakdown first and tighten Cloudflare bot rules if JS-executing automated clients dominate; **(2)** if drops are genuine human visitors, revisit the `3 / min` global cap alongside per-provider RPS budgets and future provider-quota rebalancing across anime, episode tracking, and characters (owned by `update_service.md`).
   - **Clean `:8006` shutdown separation during Worker Versioning rollouts (`F-06`):** On `SIGTERM`, `update_service` immediately flips its `:8006` readiness probe to `503` (removing the draining pod from K8s endpoints so only the new pod serves `RequestRefresh`) and closes the `:8006` gRPC listener after `preStop.sleep: 10s`, while the Temporal worker loop keeps draining in-flight pinned refreshes up to `WORKER_GRACEFUL_SHUTDOWN_SECONDS`.
   - **Temporal security (`R-16`, refined in Topic 9):** Standard `networking.k8s.io/v1` `NetworkPolicy` (enforced by the cluster's CNI: Calico on MKS Free, Cilium on MKS Standard) allow-lists Temporal `:7233` strictly to `update-service`, `agent-service` workers, and optional private `temporal-ui`. Temporal enforces **frontend & internode mTLS (`requireClientAuth: true` + `clientCaFiles`)** trusting a **dedicated `cert-manager` CA (`echora-temporal-ca`)** separate from `echora-internal-ca` (certificates issued strictly to `update-service`, `agent-service`, and private `temporal-ui`, so `crates/backend`'s `echora-internal-ca` cert can never authenticate to Temporal `:7233`), alongside `USE_INTERNAL_FRONTEND=true`. Namespace JWT roles (`ClaimMapper`) are deferred until a token issuer or second trust boundary exists.
   - **Measured escalation & multi-pod gate:**
     - **Before adding a 2nd `update_service` pod:** Run a dev Temporal (1.32.3, `matching.enableFairness=true`) spike validating `--fairness-key-rps-limit-default` + per-key weights on `provider-mal` and `provider-anisearch` (cross-worker enforcement + backlog weight behavior). Once verified, Temporal enforces the slow-queue cap server-side and the in-memory cap becomes a crawler guard only.
     - **Episode-tracking escalation:** Monitor `provider-mal` / `provider-anisearch` `schedule_to_start_latency` and refused refreshes. Episode tracking stays Priority 2 at launch; move to Option B (Priority 1 + separate Temporal Fairness Key) if episode alerts arrive late, or Option D (queue-depth admission inside `UpdateService`) if legitimate visitors are refused while queues are idle.
4. **Budgeted-provider boundary (`AniDB`, `ECHO-119`):**
   - `UpdateService.RequestRefresh` sends `RefreshAnimeWorkflow::user_opened` (`RefreshTrigger::User`, Priority 1, signal-with-start), and `RefreshAnimeWorkflow` calls `request_budgeted_pages` to bump due AniDB pages.
   - **Documented limit:** Because `next_refresh_at` excludes budgeted pages, a work refreshed recently by the sweep whose AniDB page is overdue waits up to **7 days** until the work is next due (`Decision 1.3` Option A).

### 1.4 Downstream Contract Gap Register (Caught Top-Down)

These gaps belong to **downstream services** (not Backend business logic), recorded here so contracts can be specified cleanly before/alongside implementation:

| Gap ID | Downstream Service | Missing Contract / Capability | Needed By | Notes / Proposal |
|---|---|---|---|---|
| **GAP-1** | `PostgresService` | Slim card projections (`AnimeCard`, `CharacterCard`, `EpisodeCard` with parent `anime_id`/`anime_title`, `CompanySummary`, `SourceMaterialSummary`) + batch hydrators (`ListAnimeByIds`, `ListCharactersByIds`, `ListEpisodesByIds`, `ListCompaniesByIds`, **`ListSourceMaterialsByIds`**) | Milestone 1 (Search/Browse), Milestone 2 (Graph), Milestone 4 (Episode Search) | `ListSourceMaterialsByIds` was missing from `frontend_plan.md` (`source_material` is a `graph_edge` node); `ListEpisodesByIds` + `EpisodeCard` hydrate vector/AI episode search hits without N+1 parent anime fetches |
| **GAP-2** | `PostgresService` | **M1 anime-first reads:** **`GetAnimeDetail(anime_id)`** (page-shaped `REPEATABLE READ` snapshot carrying inline companies `(company_id, name, roles)`, inline source materials `(source_material_id, title, type, relation_type)`, resolved `(relation_type, target_anime_id)`, unresolved `(relation_type, title?, sources)`, and `partial_sources` with `shared_with_anime_ids`; returns `NOT_FOUND` on deleted/merged works so redirects keep working while `GetAnime` stays untouched for internal callers), `BrowseAnime`, `ListAiringSchedule`, `ListAnimeEpisodes` (paginated slim; `ListEpisodes` untouched), `ListAnimeCharacters`. **Post-M1 standalone-page reads (kept fully specified in §5.3):** `ListCharacterAnime`, `GetCompany`, `ListCompanyAnime` (`ECHO-134` lands pre-fill; `/episode/:id` reuses existing `GetEpisode` with `is_nsfw`, `M-02`) | Milestone 1 (Anime-first) & Post-M1 (standalone pages) | Resolves `R-04` without polluting Enrichment's `anime.proto` merge model; inline company/source-material names keep `/anime/:id` at 1 snapshot read, and BFF hydrates relation & sibling cards via `AnimeCardLoader` refreshed by time-based expiry (`SDR-13`) |
| **GAP-3** | `PostgresService` | Merged-anime redirect lookup (`Decision 1.2` Option A): keep `GetAnime` and `GetAnimeDetail` returning `NOT_FOUND` on deleted/merged works (preserving `VectorService`'s deletion-confirmation contract and Google AIP uniformity), paired with dedicated `GetAnimeRedirect(anime_id)` RPC (multi-hop `A → B → C` CTE against `anime_visible`; cached 24h in BFF & reusable by M5 `UsersService`) | Milestone 1 | Rejected `oneof` inside `GetAnimeResponse` and `ErrorInfo`-only metadata |
| **GAP-4** | `PostgresService` | `ListFilterFacets` (dynamic open tables with visible counts) + `SuggestAnimeTitles` / `SearchCompanies` backed by unified `anime_search_name` projection (`text_pattern_ops` B-tree + `pg_trgm` GIN, 1–15 ms, zero GPU) | Milestone 1 | Locked in `Decision 1.1A` & `1.1B`; protects GPU/BGE-M3 capacity from 5–10× keystroke autocomplete bursts |
| **GAP-5** | `VectorService` & `crates/echora_protos` | **Migrate `VectorSearchService.Search` to real gRPC statuses (`R-03`)** (`INVALID_ARGUMENT`, `UNAVAILABLE`, `INTERNAL` with `google.rpc.ErrorInfo { reason, domain }`) and **delete `SearchResponse.error`** (renumbered without `reserved`, updating `scripts/populate_vector_observability.py`; follow-up PR converts `vector_admin.proto` + `enrichment_service.proto` and deletes `shared_proto/v1/error.proto`); compile `vector_search.proto` into `crates/echora_protos`; add `company_ids` & `themes` to `qdrant_config.py` payload indexes (`Decision 1.4B`), plus `atmosphere`/`mood` in M3–M4; sync stale `docs/qdrant_payload_filters.md` | Milestone 1 | Locked in `Decision 1.4A`, `1.4B`, and `R-03` (prevents Qdrant outages from looking like HTTP 200 "no results" to breakers/metrics) |
| **GAP-6** | `VectorService` | NATS catalogue event consumers (`ECHO-114`) so Qdrant stays in sync with PostgreSQL; `similar_to_entity_id` + modality selection (`overall`/`content`/`visual`); Milestone 4 named vectors, Weighted RRF, and server-side Movie Tuner `direction_axes` scoring inside `Search` | Milestone 1 (sync), Milestone 2, Milestone 4 | Until consumers ship, Backend handles IDs present in Qdrant but missing in Postgres gracefully; all similarity & direction scoring stays strictly inside `VectorService` |
| **GAP-7** | `PostgresService` | Knowledge Graph RPCs (`FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities`) returning provenance/claim counts | Milestone 2 | Specified in `Database Schema.md` (`P-ECHO-22`), not yet in `postgres_service.proto` |
| **GAP-8** | `AgentService` & `crates/echora_protos` | Unified `Discover` RPC (handles intent parsing + mixed Anime/Character/Episode retrieval) + `agent_service.proto` in `crates/echora_protos`; AI-written synopsis/fields | Milestone 3–4 | Intent parsing lives strictly in `AgentService`; returns ranked mixed `(entity_type, id)` hits that BFF hydrates in parallel via `DataLoader`s; degrades cleanly when `synopsis` is `None` |
| **GAP-9** | `UsersService` *(+ `AgentService` Jev / Temporal)* | Native accounts, multi-provider OAuth linking (MAL PKCE, AniList, etc.), unlinked XML/JSON list import & dry-run diff (canonical mapping via `PostgresService.FindEntitiesByPages`), watchlist CRUD + `BulkUpsertEntries`, `ListUserAnimeEntries`, negative feedback, and pre-computed multi-interest + TypeSafe Jev personalized recommendation shelves | Milestone 5 | Isolated behind `UserLibraryPort` + capability toggle; BFF never stores tokens, parses XML, or runs recommendation scoring |
| **GAP-11** | `UpdateService`, `PostgresService`, `Enrichment`, `VectorService` | **Image Mirroring Pipeline & Pre-Launch Anime Backfill (`R-13`, `Q-06`, Pass 2 `F-01`/`F-07`):** Leave `anime.proto`, `merge.proto`, and `postgres_service.proto` **untouched** for image candidates — remove the 3 alphabetical `sorted(anime.images.*)` lines in `libs/enrichment/src/enrichment/pipeline/anime_proto_mapper.py:635–637` (`merge_images(ranked)` in `link_rules.py:96–115` already produces deterministic provider-priority + page order); add **only** `position smallint NOT NULL` (no `provider` column) to `anime_image` (PK remains `(anime_id, image_type, source)`, `position` updates in place on reorder, reads use `ORDER BY image_type, position`); add `mirrored_image` + `mirrored_image_status` lookup table + `RecordMirroredImage` RPC (returning pure `MirroredImageRef { sha256, ext, width, height }` on read RPCs and bumping referring works' versions + emitting `anime.updated`); add `mirror_entity_images` Temporal activity in `crates/update_service` on dedicated `image-fetch` queue(s) selecting the first `1–2` non-failed URLs by `position` paced by URL hostname; switch `VectorService` from `ImageDownloader` provider fetches to read-only `echora-media` S3 reads (follow-up: redefine `image_embed_hash` over mirrored keys in `event_driven_architecture.md`); complete pre-launch anime cover/poster/banner backfill (`~80k–120k` masters, zero placeholders at launch) | Milestone 1 (anime first; episodes/characters follow same pipeline post-M1) | Permanent key format `masters/<sha256[0..2]>/<sha256>.<ext>` (extension from magic bytes); masters never deleted at launch |

### 1.5 Isolating `crates/backend` from Unfinished Microservices

To let `crates/backend` build, test, and ship Phase 1 independently while downstream services evolve:

1. **Hexagonal Ports & Adapters (Rust Traits):** GraphQL resolvers depend **only** on narrow async port traits (`CatalogueReadPort`, `VectorSearchPort`, `RefreshTriggerPort`, `EntityCachePort`, and later `AgentDiscoveryPort`, `UserLibraryPort`), never on raw `tonic` client structs or proto messages.
2. **Contract-First Protos + In-Memory Fakes:** Once Phase 1 RPCs are added to `protos/postgres_service/v1/postgres_service.proto`, `crates/echora_protos` generates compile-checked Rust types immediately. Backend can implement and test its entire GraphQL schema, `DataLoader` batching, redirect handling, and caching against synthetic in-memory fakes before `postgres_service` finishes every SQL query.
3. **Explicit Capability Flags (Temporary Rollout Gates):** Runtime config toggles (`ENABLE_REFRESH_ON_OPEN`, `ENABLE_GRAPH_QUERIES`, `ENABLE_AI_SEARCH`, `ENABLE_USER_LIBRARY`) allow cleanly disabling unbuilt downstream features without crashing startup, returning a well-defined `FEATURE_UNAVAILABLE` error or omitting optional sections. Per Echora's Zero Legacy policy, each toggle is deleted once its downstream service ships permanently.
4. **GraphQL Partial-Response Nullability (`R-02`):** Every GraphQL field resolved by its own remote RPC call (including root query fields and separately fetched tabs/loaders like `Anime.episodes`, `Anime.characters`, `ResolvedAnimeRelation.anime`, `PartialSource.sharedWithAnime`, `similarAnime`, `connections`, `viewerEntry`) is **nullable** so any single downstream failure degrades only that section without null-bubbling the parent or sibling homepage shelves. Only fields arriving atomically inside the parent payload (or list items returned together from one batch call, such as `[AnimeCard!]`) stay non-null.
5. **Non-Critical Dependency Fail-Open:** `UpdateService.RequestRefresh` errors never delay or fail a read; when optional Growth L2 Valkey is later plugged behind `CacheStore`, cache errors fail open directly to `PostgresService` (with metrics/circuit breaker).

### 1.6 Phase 1 Trade-Off Analysis & Decisions (`[Decided]`)

> **Timezone & Airing Schedule Note (Baseline):** Per `docs/timezone_analysis.md`, all stored air times are normalized to **UTC** (after converting JST from MAL/Kitsu). `PostgresService.ListAiringSchedule(from_utc, to_utc)` operates on UTC windows so Backend can cache the active 7-day schedule under a single L1 `moka` cache key (and later L2 Valkey key) rather than fragmenting cache keys across ~400 IANA timezones; the responsive web UI groups timestamps into the visitor's local weekday.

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

> **Decision (`[Decided]`):** Adopt **Option 1** — new PostgreSQL unified `anime_search_name` projection table (cross-doc follow-up: design and document this projection beside `graph_edge` in `Database Schema.md`, maintained transactionally on save, delete, and first merge) with `is_nsfw boolean NOT NULL` stored directly on the table (partial indexes `WHERE NOT is_nsfw` for the 95%+ safe-mode default), indexed with `lower(name) text_pattern_ops` B-tree (for 1–2 char prefixes) + `gin_trgm_ops` GIN **`WITH (fastupdate = off)`** (for 3+ char infix/typos without pending-list flush spikes; plus `company.name` autocomplete) under a verified UTF-8/ICU locale (`SHOW lc_ctype` checked at OVHcloud provisioning; `#[sqlx::test]` covering `"進撃"`, `"フリーレン"`, `"86"`, `"aot"`), paired with a BFF hot-prefix cache in `crates/backend`. *Documented limit (`F-09`, `SDR-06`):* 2-character CJK queries match title starts only (`similarity('進撃の巨人','進撃') = 0.29 < 0.30` on dev PG 19; `pg_bigm` is confirmed unavailable on OVHcloud Managed PostgreSQL, which does not allow installing unsupported extensions). Rejected Options 2–4 (dedicated search engine adds a 5th datastore for ~40k rows; BGE-M3 wastes ML compute on partial keystrokes; deferring degrades day-one UX). Exact DTOs and GraphQL/gRPC contracts will be specified in Phases 4 and 5.

| Option | Algorithmic & Infra Cost | System-Wide Trade-Offs & Ripple Effects |
|---|---|---|
| **Option 1 *(Selected)*: PostgreSQL unified projection table (`anime_search_name` maintained transactionally inside `SaveAnime`/`DeleteAnime`, matching `graph_edge`) with `lower(...) text_pattern_ops` B-tree + `gin_trgm_ops` GIN + BFF hot-prefix cache** | **1–15 ms** (single index scan; `<1 ms` on BFF cache hit), **zero ML/GPU compute**, zero extra datastore (40k anime fit in a few MB of Postgres `shared_buffers`). | **Pros:** Maximizes efficiency on *any* machine—never wastes a 568M-param BGE-M3 transformer pass on partial keystrokes (`"f"`, `"fr"`, `"fri"`) or 5–10× keystroke bursts; **single unified table avoids the 5-branch `UNION ALL` planner trap** (where Postgres scans `anime`, `anime_title`, `anime_synonym` separately and sorts in memory before `LIMIT`); `text_pattern_ops` handles 1–2 char prefixes & 2-char Kanji (`"86"`, `"進撃"`) while `gin_trgm_ops` handles 3+ char infix & typos; ACID-consistent with `anime_visible`; deterministic ranking (exact → prefix → trigram, tie-broken by popularity/`score_weighted`). **Cons:** Adds `anime_search_name` projection maintenance inside `postgres_db` (same transactional pattern as `graph_edge`), 2 `PostgresService` RPCs, and simpler typo-cost tuning than a dedicated search engine (no 2-char arbitrary Kanji *infix* matching unless `PGroonga` is added later). |
| **Option 2 *(Rejected)*: Dedicated Search Engine (Meilisearch / Typesense)** | **<5 ms** queries, but adds a **5th stateful datastore** + sync pipeline. | **Pros:** Best-in-class typo tolerance, highlighting, and ranking tuning out of the box. **Cons:** Heavy operational tax for ~40k rows—requires a new NATS consumer, drift-reconciliation job, backups, and monitoring, with eventual consistency + split-brain failure modes. |
| **Option 3 *(Rejected)*: Route Typeahead through `VectorService` (BGE-M3)** | Transformer forward pass on every keystroke (**O(model)** vs. **O(log N)**). | **Pros:** Zero new `PostgresService` RPCs/indexes. **Cons:** Algorithmically mismatched on *any* hardware—burns GPU/CPU inference & batching slots on 5–10× partial-prefix bursts, poor partial-word prefix recall (`"Stei"`, `"86"`), and eventual consistency lag with Qdrant. |
| **Option 4 *(Rejected)*: Defer Typeahead in Milestone 1 (Submit-only Traditional Search)** | Zero Milestone 1 SQL/index work. | **Pros:** Smaller initial `PostgresService` scope. **Cons:** Worse UX on day one and pushes simple navigational lookups (*"go to Frieren"*) onto full BGE-M3 semantic searches anyway. |

##### Sub-Decision 1.1B — Filter Facets (`ListFilterFacets`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — Global `PostgresService.ListFilterFacets` for dynamic open tables (`genre`, `tag`, `theme` + description, `demographic`, `content_warning`, approved `atmosphere`/`mood`, plus `min_year`/`max_year`), scoped to `anime_visible` with global visible-work counts. Fixed canonical enums (`anime_type`, `anime_status`, `anime_rating`, `anime_season`, `source_material_type`) come directly from GraphQL/TypeScript codegen. Rejected Option B (per-click cross-filtered counts) and Option C (hardcoded frontend lists). Exact caching layers, TTLs, and invalidation mechanics will be finalized in Phases 2–3.

> `genre`, `tag`, `demographic` and `content_warning` hold one row per word: the key every spelling shares, the word's one label and the rank of the spelling it came from. Works link to the key. So a facet groups by key and shows the label, a filter sends keys, and the same word never appears as two facets (`Aliens`/`alien`) (~~ECHO-191~~).

Fixed enums (`anime_type`, `anime_status`, `anime_rating`, `anime_season`, `source_material_type`) are **already compiled into GraphQL enums** via `anime.py` → `anime.proto` → TypeScript codegen—no facet RPC is needed for them. Open data-driven tables (`genre`, `tag`, `theme` + description, `demographic`, `content_warning`, and later approved `atmosphere`/`mood` feel terms + `min_year`/`max_year`) cannot be static enums. All 7 junction tables already have covering indexes (`anime_genre_genre_key_idx`, `anime_tag_tag_key_idx`, `anime_theme_theme_idx`, `anime_demographic_demographic_key_idx`, `anime_content_warning_content_warning_key_idx`, `anime_atmosphere_atmosphere_idx`, `anime_mood_mood_idx`) in migration `0004`.

| Option | Freshness & Load | System-Wide Trade-Offs & Ripple Effects |
|---|---|---|
| **Option A *(Selected)*: Global `PostgresService.ListFilterFacets` for dynamic tables only (scoped to values present on `anime_visible`, with global visible-work counts; cached in BFF—details in Phases 2–3)** | **~1 ms** on cache hit; ~1 lightweight DB query per cache window globally (single-flight coalesced). | Always stays in sync when enrichment discovers new tags/themes or the feel pass approves new `mood`/`atmosphere` terms (zero frontend redeploys); hides zero-result dead tags; global counts let the sidebar sort popular tags first and show theme descriptions + exact `min_year`/`max_year` slider bounds. **Explicitly avoids dynamic cross-filtered facet recalculation** (which would force uncacheable multi-table `GROUP BY` queries on every filter click). |
| **Option B *(Rejected)*: Dynamic cross-filtered facet counts (recomputed per active filter combination)** | High DB load (multi-table `GROUP BY` per filter click; combinatorial cache explosion). | Shows exact remaining counts for every tag given active filters, but adds heavy PostgreSQL CPU pressure for marginal gain on a 40k catalogue. |
| **Option C *(Rejected)*: Hardcoded facet JSON lists in Frontend** | Zero backend queries. | Immediately drifts from DB tables, breaks silently on typos/renames, and requires frontend redeploys whenever new feel terms or tags appear. |

#### `Decision 1.2` — Merged-Anime Redirect Contract (`GAP-3`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — keep `PostgresService.GetAnime` returning `NOT_FOUND` on deleted/merged works (preserving Google AIP uniformity and `VectorService`'s deletion-confirmation contract), and add a dedicated `PostgresService.GetAnimeRedirect(anime_id)` RPC encapsulating the bounded multi-hop `A → B → C` CTE against `anime_visible` and returning `(target_anime_id, is_permanent)` where `is_permanent = bool_and(deleted_at + interval '30 days' <= now())` across every walked hop (`H-03`, `H-05`). `crates/backend` caches redirects (`60 s` while temporary, `24 h` once permanent) and returns the GraphQL union `AnimeLookupResult = Anime | AnimeMoved | EntityNotFound`; the web frontend emits HTTP `307` (`Cache-Control: public, max-age=300`) during the 30-day unmerge window and `301`/`308` (`Cache-Control: public, max-age=86400`) after 30 days, or SPA route redirect. Rejected Option B (`ErrorInfo` metadata on every 404) and Option C (`oneof` / transparent server-side following).

*Verified against:* Google API Improvement Proposals (**AIP-122**, **AIP-136**, **AIP-164**) and existing `GetAnime` callers (`VectorService` confirms deletion via `GetAnime` → `NOT_FOUND` per `docs/architecture/event_driven_architecture.md`).

**Layer Separation for Redirects (No HTTP Leakage into gRPC):**
- **`PostgresService.GetAnime(id)`:** Pure visible-entity lookup (`anime_visible` or `NOT_FOUND`). Knows nothing about redirects or HTTP.
- **`PostgresService.GetAnimeRedirect(id)`:** Walks multi-hop `merged_into_anime_id` chains (`A → B → C`) via a bounded recursive CTE with cycle protection, verifying the final target is in `anime_visible`, and returns `optional string target_anime_id` (no HTTP concepts).
- **`crates/backend` (`Query.anime(id)`):** Checks BFF cache (`anime:<id>`, then `redirect:<id>`); on cache miss calls `PostgresService.GetAnimeDetail` over gRPC (never PostgreSQL directly), and only on `NOT_FOUND` calls `PostgresService.GetAnimeRedirect` over gRPC. Returns nullable `AnimeLookupResult` (`Anime | AnimeMoved { targetAnimeId, isPermanent } | EntityNotFound`); **`EntityNotFound` → SSR `404`**, **`AnimeMoved { isPermanent: false }` (`< 30 d`) → SSR `307` (`Cache-Control: public, max-age=300`)**, **`AnimeMoved { isPermanent: true }` (`>= 30 d`) → SSR `301`/`308` (`Cache-Control: public, max-age=86400`)**, and **`null` + non-empty `errors[]` → SSR `5xx` (never `404`)**.
- **Responsive Web Frontend (SSR / Router):** Receives `AnimeMoved { targetAnimeId, isPermanent }` and performs the actual browser redirect (`307` during the 30-day unmerge window, `301`/`308` once permanent during SSR with explicit `Cache-Control`, or client-side router replace in SPA mode).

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
- **Live code (`libs/common/src/common/config/qdrant_config.py` lines 316–361):** Actually indexes `type`, `status`, `rating`, `source_material`, **`is_nsfw`** *(note: `docs/qdrant_payload_filters.md` stalely says `nsfw`)*, `genres[].key`, `tags[].key`, `demographics[].key`, `content_warnings[].key` *(the key every spelling of a word shares, ECHO-191)*, `year`, `season`, **`duration_seconds`** *(doc stalely says `duration`)*, `sources`, `score.mean`, `score.weighted`, and per-provider `statistics.*`.
- **PostgreSQL-only today (not yet indexed in Qdrant):** `company_ids` (studios/producers), `themes`, `atmosphere`, `mood`, `episode_count`, `streaming_platforms`, `country_of_origin`.
- **External best practices:** Apollo & The Guild GraphQL schema design guidelines (operation-specific filter input types composing shared scalar/range operator inputs).

##### Sub-Decision 1.4A — GraphQL Filter Input Modeling (`[Decided]` → Option A)

> **Decision (`[Decided]`):** Adopt **Option A** — separate `AnimeBrowseFilterInput` (PostgreSQL `browseAnime`) and `AnimeSearchFilterInput` (Qdrant `search`), composing shared scalar/range operator inputs (`IntRangeInput`, `FloatRangeInput`) and canonical GraphQL enums. Guarantees compile-time schema accuracy with zero silent filter drops. Rejected Option B (single shared filter with runtime rejection).

| Option | Type Safety & DX | System & Evolution Impact |
|---|---|---|
| **Option A *(Selected)*: Separate `AnimeBrowseFilterInput` (PostgreSQL) vs. `AnimeSearchFilterInput` (Qdrant) composing shared scalar/range inputs (`IntRangeInput`, `FloatRangeInput`, enums)** | **Compile-time safe.** GraphQL schema + TypeScript codegen make sending an unsupported filter to Qdrant impossible; zero silent filter drops (*"Factual constraints win"*). | Matches Apollo & The Guild's recommended composition pattern. Adding a new Qdrant payload index later is a clean additive field on `AnimeSearchFilterInput` with zero breaking changes. |
| **Option B *(Rejected)*: Single shared `AnimeFilterInput` with runtime rejection on `search`** | Weak — shifts capability mismatches to runtime `BAD_USER_INPUT` errors. | Frontend can accidentally send Postgres-only filters (`studioId`, `episodeCount`) to `search`, requiring fragile UI-side allowlists that duplicate backend knowledge. |

##### Sub-Decision 1.4B — Expanding Qdrant Payload Indexes (`GAP-5`) — `[Decided]` → Option 1

> **Decision (`[Decided]`):** Adopt **Option 1** — add `company_ids` (canonical `company.id` UUIDv7s) and `themes` as **Qdrant payload keyword indexes** (zero new embeddings; <5 MB RAM across 40k anime points) in `qdrant_config.py` / `VectorService` indexer, and plan `atmosphere`/`mood` payload indexes for Milestones 3–4. When `AnimeSearchFilterInput.companyIds` is non-empty, `crates/backend` resolves any merged company IDs via `PostgresService.ResolveCompanyIds` (cached in `moka`: `60 s` for live IDs, `24 h` for permanently merged IDs) **before** calling `VectorService.Search` so `/search` and `/anime` stay in parity (`M-08`). Note also the live-code field names `is_nsfw` and `duration_seconds` (`docs/qdrant_payload_filters.md` needs syncing). Rejected Option 2 (keeping studio/theme filtering Browse-only).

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
| **Filter Facets** | `animeFilterFacets` *(M1)* | `< 2 ms` (cache hit) | `< 30 ms` | `< 2 ms` | Single L1 `moka` cache entry (`15 min` TTL) + per-key single-flight refresh guard |
| **Detail Page Read (Cached)** | `anime` *(M1)*; `episode`, `character`, `company` *(Post-M1)* | `< 5 ms` | `< 30 ms` | `< 3 ms` | In-process L1 `moka` entity cache (`<= 60 s` fresh TTL + `1 h` bounded stale-on-error) |
| **Detail Page Read (Uncached) & Browse** | `anime`, `browseAnime`, `airingSchedule` *(M1)*; `episode`, `character`, `company` *(Post-M1)* | `< 25 ms` | `< 150 ms` | `< 10 ms` | `PostgresService` indexed read + `DataLoader` batching |
| **Traditional Hybrid Text Search** | `search` anime *(M1)*; `searchCharacters` / `similarCharacters` *(M3)*; `searchEpisodes` *(M4)* | **`<= 300 ms` (Launch CPU)** · `< 80 ms` *(Growth GPU)* | **`< 1,000 ms` provisional (Launch CPU, calibrated in staging)** · `< 150–200 ms` *(Growth GPU)* | `< 10 ms` | `VectorService` BGE-M3 + Qdrant (fixed `prefetch_limit >= 100`) + `ListAnimeByIds` *(design budget / dashboard; §12.3 Tier P99 governs alerts)* |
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
| **Cursor pagination & batch caps** | `<= 50 – 100` | **`first <= 50`** (Relay cursor pagination `first`/`after`), `connections limit <= 50`, `connectionPath maxPaths <= 10`, `compareAnime` `2` works, `bulkUpsertWatchlistEntries <= 100` | Bounds `DataLoader` batch sizes (`max_batch_size(100)`), memory per request, and response size, matching `Database Schema.md` hard caps |
| **Runtime variable & string caps (`F-11`)** | Bounded per argument | **`query <= 256` chars** (`search`, `searchCharacters`, `searchEpisodes`, `suggestAnimeTitles`, `searchCompanies`); **`<= 500` chars** (`aiSearch`); **`<= 25` items per filter array** & **`<= 50` total active filter terms**; `Anime.images(limitPerCategory)` clamped **`0..=10`** (`BAD_USER_INPUT` on violation) | Trusted Documents lock the AST, not runtime variables — caps stop giant tokenization/trigram strings and 500-join filter queries |
| **Catalogue Freshness & Stale-on-Error TTL (`Q-07`, `R-07`)** | Bounded TTL + stale-on-error | **`<= 60 s` end-to-end fresh TTL** for detail pages, cards, and `airingSchedule` (Cloudflare zone set to *"Respect Existing Headers"*; `30 s` BFF + `s-maxage=30` + `max-age=0` if edge caching is enabled, or `60 s` BFF if edge caching is off); `1 h` hard stale-on-error ceiling only when `PostgresService` fails. *Author-confirmed exceptions:* `animeFilterFacets` (`15 min`), `Company.animeCount` (`5 min`), permanent merge redirects (`24 h`). **Zero NATS consumer in `crates/backend` for Milestone 1** | Removes an entire consumer/reconnect subsystem from M1 while meeting `<= 60 s` public freshness; M5 user data stays uncached & RYOW |

### 2.2 Availability & Graceful Degradation Matrix

**Platform Availability Target:** **`99.5%` monthly at Launch** (`~3.6 h/month` error budget; solo-maintainer operational model per §12.3), graduating to **`99.9%` monthly** (`43.2 min/month`) only when the explicit §12.3 triggers and HA prerequisites are met. *(Note: `docs/observability.md` §3 still lists `99.9%` and is tracked for follow-up sync.)*

| Downstream Dependency | When Degraded / Unavailable | Required `crates/backend` Behavior | User-Visible Impact |
|---|---|---|---|
| **Valkey L2 Cache *(Growth-only behind `CacheStore`)*** | Timeout / connection error | Not a `crates/backend` dependency in Milestone 1 (`moka`-only); once enabled at Growth (`> 4` replicas or PG CPU trigger), **fail-open** directly to `PostgresService` behind a circuit breaker & single-flight guard | Slightly higher latency; **zero** page failures |
| **NATS JetStream (`ANIME_EVENTS`)** | Disconnected / lag | Not a `crates/backend` dependency in Milestone 1 (only `PostgresService` → `VectorService` sync uses NATS) | Zero impact on `crates/backend` reads |
| **`UpdateService.RequestRefresh` (`:8006`)** | Timeout / unavailable | **Fail-open:** log structured event + increment `echora_backend_refresh_triggers_total`; **never** delay or fail page reads | Stored entity renders normally; on-demand refresh resumes once `update_service` / Temporal recovers |
| **`VectorService` (`:8001`)** | Timeout / `UNAVAILABLE` | **Partial degradation:** `/anime` Browse, Detail pages, Schedule, Autocomplete, and Graph Explorer keep working 100%; nullable `similarAnime` / dashboard similarity widgets return `null` + GraphQL error entry; `/search` returns typed `SERVICE_UNAVAILABLE` (with retry hint) | Catalogue & detail pages stay up; only vector search/similarity sections degrade |
| **`AgentService` (`:8005`, Milestone 3)** | Timeout / `UNAVAILABLE` | **Partial degradation:** `aiSearch` returns typed `SERVICE_UNAVAILABLE`; UI can offer 1-click fallback to Traditional `search` | Deterministic search and catalogue remain 100% unaffected |
| **`UsersService` (Milestone 5)** | Timeout / `UNAVAILABLE` | **Partial degradation:** public catalogue/search/detail pages keep rendering (nullable `userEntry` degrades cleanly); user watchlist mutations & `/library` return typed `SERVICE_UNAVAILABLE` | Site stays browsable anonymously; personal library actions temporarily unavailable |
| **`PostgresService` (`:8004`)** | Timeout / `UNAVAILABLE` | **Bounded Stale-on-Error (`Decision 2.4` Option A):** public read-only catalogue entries in `moka` (`fresh_until <= 60 s`, hard `1 h` expiry) always attempt `PostgresService` first past `fresh_until` (guarded by a per-key single-flight refresh lock) and serve the stale copy **only** if `PostgresService` returns `UNAVAILABLE`, times out, or has an open breaker; uncached reads & M5 writes/auth fail closed with `SERVICE_UNAVAILABLE` | Hot catalogue pages stay readable during brief DB outages; uncached reads & writes degrade cleanly |

### 2.3 Security Boundaries (OWASP GraphQL + IETF OAuth 2.0 BFF Pattern)

- **Milestones 1–4 (Public Anonymous Discovery):**
  - **No public mutations** and **zero admin/operator endpoints** (all operator tooling stays in `apps/review_page` + Temporal CLI).
  - **GraphQL hardening:** `limit_depth`, `limit_complexity`, `disable_introspection()` in `production` (enabled in `development` for local DX/tooling), batch requests disabled, strict input bounds.
  - **Same-Origin Path Routing & Zero CORS (`SDR-01`):** Public HTML and API endpoints (`/graphql`, `/api/v1/*`, `/auth/*`) share one canonical site origin (documented as `https://echora.app` as a placeholder; the final production `.com` domain follows the exact same single-host rules, while `cdn.echora.app` stays separate on BunnyCDN). Local development routes those paths through the `web` dev-server proxy so dev and production are both strictly same-origin; `crates/backend` emits **no CORS headers** and carries **no `CorsLayer`**.
  - **Upload & SSRF defense:** Image search validates magic bytes, file size, and decoded dimensions; `crates/backend` **never** fetches user-supplied URLs (zero SSRF surface).
  - **Internal service security:** Unauthenticated in local dev; before any shared deployment, **mTLS** to all gRPC services with `PostgresService`'s per-method caller ACL restricting `crates/backend` to **read-only RPCs** (zero Postgres, NATS, Redis, or Temporal credentials in M1 `crates/backend`).
- **Milestone 5 Readiness (Authenticated Responsive Web App — Anonymous SSR + Same-Origin Hydration, `Q-02`, `SDR-01`):**
  - **BFF Token Isolation (IETF OAuth 2.0 for Browser-Based Applications):** Browser JavaScript **never** sees OAuth access/refresh tokens (no `localStorage` tokens, protecting against XSS). `UsersService` owns MAL/AniList OAuth tokens; `crates/backend` sets a single-host **`__Host-echora_session`** (`HttpOnly; Secure; SameSite=Lax; Path=/`, no `Domain=`) cookie automatically sent on same-origin `/graphql`, `/api/v1/*`, and `/auth/*` requests and never leaked to `cdn.echora.app`. **Anonymous SSR (`Q-02`):** Server-rendered HTML is always anonymous and safe-mode (`web` never reads or forwards `__Host-echora_session` during SSR, preventing cross-user cache leaks and preserving future public HTML edge caching); signed-in personal UI (navbar avatar, watchlist controls) hydrates via same-origin `/graphql` after load.
  - **Same-Origin CSRF Defense-in-Depth (`SDR-01`, `SDR-15`):** On **public port `:8000` only**, `POST /graphql`, `POST /api/v1/*`, and all non-callback `/auth/*` routes enforce `SameSite=Lax` + strict `Origin` (or `Referer` fallback when `Origin` is absent) verification matching the canonical site origin + required custom header **`X-Echora-Client`** (same-origin requests are never preflighted, whereas a cross-origin page cannot attach a custom header because the browser would preflight and no CORS policy allows it; `X-Requested-With` removed) + `Content-Type: application/json` on JSON endpoints. Internal SSR port `:8007` omits this browser CSRF guard and rejects any request carrying a `Cookie` header with `400` (§8.3). OAuth/OIDC callback routes (`/auth/callback/<provider>`) follow the separate `__Host-echora_oauth_tx` browser-binding cookie + atomic single-use `state` + per-provider protocol matrix in §10.5.
  - **Per-Resolver Authorization:** Never rely solely on root-level auth; every user-scoped field/mutation enforces verified `UserContext` ownership to prevent IDOR.
  - **Cache-Isolation Invariant:** Any GraphQL response touching authenticated user fields (`viewer`, `userEntry`) **must** set `Cache-Control: private, no-store` and `Vary: Cookie`, and **never** enter shared L1 `moka` (or future L2 Valkey) catalogue cache keys.

### 2.4 Observability Requirements (Aligned with `docs/observability.md`)

- **Telemetry Bootstrap:** Reuse `common::init_telemetry("echora-backend", &settings)` (`tracing` JSON logs with `trace_id`/`span_id` + OTLP gRPC `:4317`).
- **Workspace Gap Identified (`GAP-10`):** `crates/common/src/telemetry.rs` must register `global::set_text_map_propagator(TraceContextPropagator::new())` during `init_telemetry` so W3C `traceparent`/`tracestate` works across all Rust services.
- **End-to-End Trace Propagation:**
  1. Incoming HTTP (`axum` middleware): extract `traceparent` via `opentelemetry-http::HeaderExtractor` and attach to root HTTP span.
  2. GraphQL execution: attach `async-graphql`'s **`tracing` extension** (bridges into workspace `tracing-opentelemetry = 0.33` without `opentelemetry` crate version skew; scalar field tracing disabled to prevent span explosion).
  3. Outgoing gRPC (`tonic` client interceptor): inject current span context into `tonic::metadata::MetadataMap` so `PostgresService`, `VectorService`, and `AgentService` nest cleanly under the BFF span.
  4. Outgoing `UpdateService.RequestRefresh` gRPC call: propagate trace context header (which `update_service` forwards into Temporal per `docs/observability.md` Phase D).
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
| **Option A *(Selected)*: Tiered Hybrid (No Redis in M1 `crates/backend`) — (1) Infra Edge (coarse IP/WAF + AI Crawl Control), (2) `tower_governor` in-memory GCRA in `crates/backend` for GraphQL reads, visual search, and per-visitor refresh hints (`1 / 5 min`), (3) Centralized global refresh cap (`3/min` + `15 min` dedupe) inside `UpdateService`; distributed Valkey quotas added only when M5 `auth_valkey` or `> 4` BFF replicas warrant them** | **~0 ms** overhead on all reads (lock-free atomic GCRA); zero Redis dependency in Milestone 1. | **Best balance of speed, resilience, and Launch simplicity.** Cheap catalogue reads stay blazing fast with zero network hop; global refresh budgets are enforced centrally by `UpdateService` (`1` pod at Launch, graduating to Temporal Fairness Keys before adding a 2nd `update_service` pod). Memory-bounded GCRA map prevents random-IP heap bloat. |
| **Option B *(Deferred to Growth / M5)*: Distributed Valkey rate limiting on every incoming HTTP/GraphQL request** | Adds **1–3 ms** Valkey round-trip + Lua script execution to *every* request. | Globally exact across many autoscaled pods, but unnecessary at 2 Launch replicas when Infra Edge handles coarse IP throttling and `UpdateService` caps global refreshes. |
| **Option C *(Rejected)*: Infra Edge rate limiting only (zero rate limiting in `crates/backend`)** | Zero code in `crates/backend`. | Infra Edge only sees `POST /graphql`—cannot enforce operation-specific budgets (`aiSearch` vs. `browseAnime` vs. refresh-on-open) and leaves local/internal environments unprotected. |

#### `Decision 2.3` — Security Posture & Milestone 5 Auth/CSRF Readiness — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 2.3 security posture — disable GraphQL introspection in `production` (enabled in `development`; frontend codegen uses exported `.graphql` SDL), disable GraphQL query batching, enforce same-origin path routing with zero CORS headers (dev uses the `web` dev-server proxy) + internal mTLS & read-only `PostgresService` ACL, and standardize Milestone 5 authentication on the IETF BFF-for-Web pattern (`__Host-echora_session` `HttpOnly; Secure; SameSite=Lax; Path=/` cookie with Anonymous SSR and same-origin client hydration; MAL/AniList OAuth tokens isolated in `UsersService`; public `:8000` same-origin CSRF defense via `Origin` + `X-Echora-Client` + JSON content type while internal SSR `:8007` omits CSRF and rejects `Cookie` headers; `/auth/callback/<provider>` OAuth/OIDC callbacks protected by `__Host-echora_oauth_tx` + atomic single-use `state` + the §10.5 per-provider protocol matrix; per-resolver authorization; strict public/private cache isolation with `Cache-Control: private, no-store` and `Vary: Cookie` on user-scoped responses).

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
- Verified `async-graphql` v7 built-in **`ApolloPersistedQueries`** (`apollo_persisted_queries` feature) repurposed with a read-only build-time `CacheStorage` + production raw-`query` rejection for **Trusted Documents (`R-11`)**, plus `@defer` / SSE streaming support if Milestone 3 `aiSearch` ever requires incremental delivery.
- Verified in-process **`moka` byte-budgeted L1 caching** (`<= 60 s` time-based expiry + explicit per-key single-flight stale-refresh guard + `1 h` bounded stale-on-error) keeping Milestone 1 free of Redis and NATS consumers while retaining the `CacheStore` trait for Growth L2 Valkey.
- Verified **Axum / `tower::ServiceBuilder`** onion layer execution order (`TraceLayer` → Same-Origin `Origin` / `X-Echora-Client` CSRF Guard → Rate Limit → `TimeoutLayer` → route `DefaultBodyLimit` → Handler; `CorsLayer` removed per `SDR-01` same-origin routing and origin compression omitted per `F-10` so Cloudflare Free serves Zstandard cleanly).

### 3.1 Frontend-Facing Protocol & Companion HTTP Routes

- **Primary API:** **GraphQL over HTTP** on `crates/backend`:
  - `POST /graphql` (`Content-Type: application/json`, `128 KiB` body cap) — all queries (strictly **Trusted Documents** allowlist in production; raw queries allowed in `development`) and Milestone 5 mutations. **No `GET /graphql` or GraphQL CDN caching at Launch (`R-11`).**
- **Minimal Companion HTTP Routes (kept strictly focused):**
  - `GET /health/live` — liveness probe (local process up, zero downstream checks).
  - `GET /health/ready` — **local-only Kubernetes readiness probe (`R-01`)** (returns `200 OK` when started, config valid, and not draining; flips to `503` immediately on `SIGTERM`/`SIGINT` drain; **never** probes `PostgresService`, `VectorService`, or any remote dependency so stale-on-error stays live during DB outages; `startupProbe` is local-only too).
  - `GET /health/upstream` *(`F-03`, `SDR-02`, `SDR-03`, internal Envoy active health check **only** — served on both `:8000` and `:8007`, NEVER on the public `HTTPRoute`)* — returns `503` purely from local in-process state (zero probe RPCs!) **strictly while the Core `PostgresService` circuit breaker is `Open`**, and returns `200 OK` **only once** the pod's own lightweight background recovery probe (`GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)`) succeeds and closes the breaker — visitors are never used as trial probes; during a global DB outage (`0/2` healthy), Envoy's panic mode routes across all pods so stale-on-error keeps serving.
  - `POST /api/v1/refresh-hint` *(`R-22`, `F-06`, `SDR-01`)* — fire-and-forget same-origin post-load browser beacon (`{ "token": "<signed refreshHintToken>" }` → `204 No Content`, `Cache-Control: no-store`, `Content-Type: application/json` + strict `Origin` check + `X-Echora-Client` — which a cross-origin page cannot attach because the browser would preflight and no CORS policy allows it — plus `1 / 5 min` per visitor IP on `CF-Connecting-IP`). Fired **only** when `Anime`/`Episode`/`Character.refreshHintToken` is non-null (~5% of views). Keeps Milestone 1 GraphQL strictly read-only.
  - `POST /api/v1/search/visual` *(`Decision 3.1A`, `[Decided]`)* — dedicated `multipart/form-data` endpoint for image-only and multimodal (text + image) search (`5 MiB` body cap, magic-byte + `4096×4096` header check, GPU quota; `payload` JSON `{ "queryText"?: string, "filter"?: AnimeSearchFilterInput, "first"?: 1..=50 }`) returning `{ "items": [AnimeCard] }` JSON (canonical contract in §5.1).
  - `POST /api/v1/character-view` *(Post-M1, Character only)* — fire-and-forget same-origin post-load beacon (`{ "characterId": "<uuid>" }` → `204 No Content`, `Origin` + `X-Echora-Client`, bot-filtered via `cf.client.bot`/`X-Is-Verified-Bot`, rate-limited) computing length-prefixed daily-salted HMAC dedupe keys and batching every `60 s` (and flushing on `SIGTERM`) to `UpdateService.RecordCharacterViews` (`:8006`) so `/character/:id` stays pure-read and `sa/backend` stays read-only against `PostgresService`.
  - `POST /api/v1/presence` *(M5 / Growth, pullable earlier when ephemeral Valkey exists)* — tab-visible (`document.visibilityState === "visible"`) `45–60 s` heartbeat (`{ "entityType", "entityId", "tabId" }` → `204 No Content`, ephemeral in-memory tab UUID, zero cookies/PII, per-IP-hash cap & bot filter) feeding an ephemeral non-auth Valkey Sorted Set (`90 s` active window, `120 s` key TTL) for `liveViewerCount` on `Anime`, `Character`, and future `Manga`.
  - `POST /api/v1/library/import`, `/auth/*`, & `/auth/callback/<provider>` *(Milestone 5)* — unlinked MAL/AniDB MyList XML/JSON list import upload, non-callback auth/linking initiation (CSRF-guarded on `:8000`), and OAuth/OIDC sign-in & account-linking callbacks (`/auth/callback/<provider>`, CSRF-exempt, `__Host-echora_oauth_tx` + §10.5 per-provider matrix) delegated to `UsersService`.

### 3.2 Request Lifecycle & Tower Middleware Onion

Layers in `tower::ServiceBuilder` execute **top → bottom** on incoming requests and **bottom → top** on outgoing responses:

```mermaid
flowchart TD
    Req["Incoming HTTP Request (from Infra Edge)"]
    L1["1. TraceLayer + W3C traceparent extractor<br/>(outermost: captures total latency & final HTTP status)"]
    L2["2. Public :8000 Same-Origin CSRF Guard (Origin + X-Echora-Client)<br/>(exempts /auth/callback/*; :8007 SSR omits CSRF & rejects any Cookie)"]
    L3["3. Trusted-Proxy IP / Bot-Flag Extractor +<br/>Tier 2 tower_governor In-Memory GCRA"]
    L4["4. Global TimeoutLayer (safety ceiling, e.g. 15s)"]
    L5["5. Route DefaultBodyLimit<br/>(/graphql: 128 KiB | /api/v1/search/visual: 5 MiB)"]
    H["6. Axum Handler (uncompressed origin; Cloudflare handles Zstd/Brotli)<br/>Builds request-scoped GraphQLContext<br/>(UserContext, BotFlag, fresh DataLoaders)"]
    GQL["7. async-graphql Execution<br/>(depth/complexity/directive checks → Resolvers → DataLoaders)"]
    Res["Outgoing HTTP Response + Cache-Control / Vary"]

    Req --> L1 --> L2 --> L3 --> L4 --> L5 --> H --> GQL --> Res
```

**Critical State Invariant:** Global Axum `State` (`Arc<AppState>`) holds **only** thread-safe shared handles (compiled `Schema`, Tonic `Channel`s for `PostgresService`/`VectorService`/`UpdateService` and later `AgentService`/`UsersService`, `CacheStore` backed by L1 `moka`, `imgproxy` HMAC signer, rate limiters, config — **zero Redis, NATS, or Temporal handles in Milestone 1**). **Request-scoped `DataLoader`s and `UserContext` are created fresh per HTTP request** and injected into `async_graphql::Request::data(...)` so one user's batch cache or identity can never leak into another request.

### 3.3 Cross-Service Fan-Out, `DataLoader` Hydration & Downstream Transports

```mermaid
sequenceDiagram
    participant Web as Web App (SSR / Browser)
    participant BFF as crates/backend (GraphQL + DataLoader)
    participant VS as VectorService (gRPC :8001)
    participant PG as PostgresService (gRPC :8004)
    participant Cache as L1 moka (In-Process)
    participant UP as UpdateService (gRPC :8006)

    Note over Web,PG: Flow A — Traditional Hybrid Search (Fan-Out & Batch Hydration)
    Web->>BFF: POST /graphql { search(text, filters, first: 20) }
    BFF->>VS: Search(query_text, filters, with_payload=false, limit=25)
    VS-->>BFF: [(id_1, 0.92), (id_2, 0.89), ... (id_25, 0.71)]
    BFF->>PG: ListAnimeByIds([id_1..id_25]) via AnimeCardLoader
    PG-->>BFF: Visible AnimeCards (omits any tombstoned/deleted IDs)
    BFF-->>Web: Ordered AnimeCardConnection (top 20 visible hits)

    Note over Web,UP: Flow B — Pure Detail Read + Post-Load Refresh Hint
    Web->>BFF: POST /graphql { anime(id) { ... } }
    BFF->>Cache: GET anime:<id>
    alt Cache Miss or Past fresh_until (Single-Flight Guarded)
        BFF->>PG: GetAnimeDetail(id)
        PG-->>BFF: AnimeDetail (version, next_refresh_at, MirroredImageRef)
        BFF->>Cache: SET anime:<id> (fresh_until=60s, hard=1h)
    end
    BFF-->>Web: AnimeLookupResult::Anime (+ refreshHintToken ONLY if due & not stale-on-error)
    opt refreshHintToken != null (browser post-load beacon, ~5% of views)
        Web->>BFF: POST /api/v1/refresh-hint { token }
        Note over BFF: Stateless HMAC + 60s expiry verify in RAM + 1/5min visitor IP cap
        BFF--)UP: Async RequestRefresh(entity_type, id) [500ms timeout, Semaphore(32)]
        BFF-->>Web: 204 No Content (Cache-Control: no-store)
    end
```

#### Downstream Transport Configuration Summary

| Downstream | Protocol & Crate | Connection & Execution Pattern |
|---|---|---|
| **`PostgresService`**, **`VectorService`**, **`AgentService`**, **`UsersService`** | **Tonic gRPC (`tonic 0.14`)** via `crates/echora_protos` | **Headless K8s Services (`clusterIP: None`)** to avoid L4 HTTP/2 pinning (`F-05`): Rust callers use a shared `crates/common` helper around `Channel::balance_channel` (15–30 s DNS `lookup_host` refresh + `ClientTlsConfig::domain_name` set to the Service DNS name because connections target pod IPs); Python callers (`vector_service`, `agent_service`, `enrichment_service`) use gRPC's built-in `dns:///<service>:<port>` with a `round_robin` service config. All servers enforce `max_connection_age = 300 s` + `15 s` grace (`grpc.max_connection_age_ms` / `grpc.max_connection_age_grace_ms` in Python). Calls carry `http2_keep_alive_interval`, `tcp_nodelay`, `CompressionEncoding::Gzip`, W3C `traceparent`, and one cumulative per-operation deadline propagated as `grpc-timeout` via `request.set_timeout(remaining)`. |
| **`UpdateService.RequestRefresh` (`:8006`)** | **Tonic gRPC (`tonic 0.14`)** via `crates/echora_protos` | Internal fire-and-forget gRPC client behind bounded `Semaphore(32)` + `500 ms` timeout (`R-16`). `crates/backend` holds **zero** Temporal SDK/address; `UpdateService` owns the global `3/min` cap, `15 min` dedupe, and Temporal dispatch. |
| **In-Process L1 Cache (`CacheStore`)** | **`moka 0.12` (`future`)** | Byte-budgeted in-process TinyLFU cache (`fresh_until <= 60 s`, `1 h` hard stale-on-error) + per-key single-flight stale-refresh guard. **Zero Redis and zero NATS in Milestone 1** (`CacheStore` trait reserves the clean seam for Growth L2 Valkey). |

### 3.4 Phase 3 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 3.1` — Companion Image Upload Route, Trusted Documents (`R-11`) & `aiSearch` Delivery — `[Decided]`

##### Sub-Decision 3.1A — Visual & Multimodal Search Upload Wire Shape (`Text-Only`, `Image-Only`, `Text + Image`) — `[Decided]` → Option 1

> **Decision (`[Decided]`):** Adopt **Option 1** — keep `/graphql` strictly `application/json` (`128 KiB` cap) for text-only search (`search`), and route image-only and text+image (multimodal) searches to a dedicated companion Axum route `POST /api/v1/search/visual` (`multipart/form-data`: `image` binary + JSON `payload`, `5 MiB` cap, magic-byte/`4096×4096` check, Tier 3 GPU quota) calling the exact same internal `backend_core` search + `ListAnimeByIds` hydration service. Rejected Option 2 (GraphQL Multipart Request Spec widens `/graphql` body limit & CSRF surface) and Option 3 (two-step upload adds extra round-trip & temporary storage for throwaway search images).

`VectorSearchService.Search` (`protos/vector_service/v1/vector_search.proto`) supports all three modalities: **text-only** (`query_text`), **image-only** (`image`), and **multimodal text + image** (`query_text` + `image`).

| Option | Security & Memory Profile | Developer Experience & Round-Trips |
|---|---|---|
| **Option 1 *(Selected)*: Text-only on `POST /graphql`; Image-only & Text+Image on dedicated companion route `POST /api/v1/search/visual` (`multipart/form-data`: `image` binary + `payload` JSON `{ "queryText"?: string, "filter"?: AnimeSearchFilterInput, "first"?: 1..=50 }`) sharing one internal Rust `execute_anime_search(...)` service** | **Strongest isolation:** `/graphql` stays strictly `application/json` with a tight `128 KiB` cap (zero CORS simple-request multipart CSRF exposure or 5 MiB JSON AST bombs on `/graphql`); `/api/v1/search/visual` gets its own `5 MiB` streaming `axum::extract::Multipart` cap, magic-byte/dimension guard, custom header `X-Echora-Client` check, and Tier 3 GPU quota. | **1 HTTP round-trip**, zero temp storage/S3 cleanup, zero duplicated search/hydration logic (both routes call the same `backend_core` use case and return `{ "items": [AnimeCard] }` reusing the exact `AnimeCard` schema per §5.1). Minor trade-off: frontend calls one companion route when an image is attached (typed via exported OpenAPI schema) with a fixed card projection rather than arbitrary GraphQL field selection. |
| **Option 2 *(Rejected)*: GraphQL Multipart Request Spec (`async-graphql::Upload` on `/graphql`) for all 3 modalities** | **Weaker isolation / more custom guards:** Forces `/graphql` to accept `multipart/form-data` (a CORS "simple request" skipping preflight, requiring custom anti-CSRF header enforcement on `/graphql`) and requires content-type-aware body limiting so `5 MiB` multipart uploads don't accidentally allow `5 MiB` JSON AST bombs. | Unified single `/graphql` URL (`search(text, image, filters, limit)`) and full GraphQL field selection even when an image is attached. Requires GraphQL multipart client wiring (`operations` + `map`). |
| **Option 3 *(Rejected)*: Two-step upload (`POST /api/v1/uploads` → `uploadId` → GraphQL `search(text, imageUploadId)`)** | Good isolation on `/graphql`, but requires temporary server/Redis/S3 storage and TTL cleanup for ephemeral search screenshots we never persist. | **2 HTTP round-trips** (extra latency & infra state for throwaway query images). *(Better reserved for persistent user avatars in Milestone 5 if needed.)* |

##### Sub-Decision 3.1B — First-Party Trusted Documents Allowlist (`R-11`) & Milestone 3 `aiSearch` Delivery — `[Decided]` → Option A *(Streaming `[Deferred]` for Milestone 3 Benchmark)*

> **Decision (`[Decided]`):** Because `/graphql` serves **only Echora's first-party frontend (`Q-10`)**, replace open APQ and `GET /graphql` CDN caching with a **build-time Trusted Documents allowlist (`R-11` Option A, refined in `Q-01`/`F-11`)**: `@graphql-codegen/cli` (`client-preset`, `persistedDocuments: true`) emits `persisted-documents.json` (SHA-256 hash → query), loaded into a read-only `CacheStorage` (`set` is a no-op) behind `async-graphql`'s `ApolloPersistedQueries` extension. **Wire format & bypass closure:** clients send `{ "extensions": { "persistedQuery": { "version": 1, "sha256Hash": "<hex>" } }, "variables": {...} }` and show a soft-reload prompt on `PersistedQueryNotFound` (>14-day tabs); in `production`, the HTTP handler rejects any request containing a non-empty `query` string with `BAD_USER_INPUT` *before* it reaches the schema (only hash-only requests execute; raw queries stay allowed in `development`; covered by a mandatory unit test sending an unlisted query with its valid SHA-256 hash). **Decoupled ConfigMap delivery (`Q-01`/`F-11`):** mount the merged 14-day additive manifest (`linguist-generated=true`, CI fails above **`900 KiB`** under K8s's `1 MiB` ConfigMap ceiling) as a **Kubernetes ConfigMap mounted as a whole volume (never `subPath`)** at `BACKEND_PERSISTED_DOCUMENTS_PATH`; `backend`'s pod template carries a Helm checksum annotation of the manifest so `helm upgrade` rolls `backend` without rebuilding the Rust image and finishes before `web` deploys (keeping Reloader strictly for certificates; identical workflow today in-monorepo and after `web/` splits to its own repo). Leave **both** `/graphql` (`POST` only) and SSR HTML uncached at Cloudflare at Launch (giving BFF `moka` the full `60 s` end-to-end fresh TTL). Start Milestone 3 `aiSearch` with **Option A (standard Request/Response)** while keeping `AiDiscoveryResponse` `@defer`-ready (`[Deferred]` for Milestone 3 benchmark).

| Topic | Proposed Approach | Trade-Off |
|---|---|---|
| **Trusted Documents (`POST /graphql` Only) vs. Open APQ + `GET /graphql`** | **Option A *(Selected)*:** Strictly `POST /graphql` with build-time **Trusted Documents allowlist** (`R-11`: `persisted-documents.json` loaded into a read-only `CacheStorage`, rejecting any non-empty `query` string in production before schema execution). Leave both `/graphql` and SSR HTML uncached at Cloudflare at Launch so BFF `moka` gets the full `60 s` fresh budget.<br/>**Option B *(Rejected for Launch)*:** Open APQ + `GET /graphql` with CDN caching (widens query surface and requires CDN cookie-bypass coordination before traffic justifies edge GraphQL caching). | Option A eliminates arbitrary third-party GraphQL queries in production, avoids URL-length/CDN-cache-key complexity, and stays cleanly compatible with Milestone 5 authenticated queries without cache-leak risk. |
| **Milestone 3 `aiSearch` Delivery** | **Option A *(Selected for initial Milestone 3)*:** Start with standard **synchronous GraphQL request/response** (`< 5 s` P99 with skeleton loading UI) and `@defer`-ready field separation (`interpretedQuery`, `hits`, `explanation`).<br/>**Option B *(`[Deferred]` — planned upgrade & benchmark in Milestone 3)*:** Progressive streaming (`@defer` / SSE + server-streaming `AgentService.Discover`) once vLLM explanations are live and measured. | Avoids premature SSE/proxy-buffering complexity during Milestone 1 while keeping a clean ~1–2 day non-breaking upgrade path to streaming in Milestone 3. |

#### `Decision 3.2` — Launch Caching Topology (In-Process `moka` Only, Time-Based `<= 60 s` Expiry, Zero Redis & Zero NATS in M1) — `[Decided]`

> **Decision (`[Decided]`):** Launch `crates/backend` with **in-process `moka::future::Cache` ONLY** — **zero Redis/Valkey AND zero NATS consumer** in `crates/backend` during Milestone 1 (per Echora's Zero Legacy rule; keep only the `CacheStore` trait in `crates/backend_core` so shared L2 Valkey can plug in at `> 4` replicas or §13.3 PG CPU trigger). Size `moka` by a **byte budget (`384 MiB` default via `weigher` covering the measured `~320 MB` hot catalogue inside a `1 GiB` pod memory limit**, calibrated in staging from `container_memory_working_set_bytes` with no guessed per-entry overhead constant; `F-10`). Because public catalogue pages allow **`<= 60 s` end-to-end staleness (`Q-07`)**, expiry uses **true background Stale-While-Revalidate (`45 s` soft / `60 s` hard fresh ceiling / `1 h` stale-on-error)**: between `45 s` and `60 s`, requests return immediately (`< 2 ms`) and trigger ONE single-flight background refresh so hot pages avoid 60-second P99 stalls; past `60 s`, requests refresh synchronously behind the single-flight guard and fall back to stale-on-error if `PostgresService` fails or the breaker is open (with `DEADLINE_EXCEEDED` counted as a breaker failure — no duplicate per-entry `retry_after` timer). Pair with a separate **negative `moka` cache (`10,000` entries, `60 s` TTL)** strictly to absorb repeated 404s on the same dead UUID (old links, retrying crawlers). *Supersedes Topic 1's version-checked-fill requirement (version-checked atomic stores become required only if NATS event invalidation is ever re-enabled later); Topic 2's per-ID `AnimeCard` cache stands on reuse + bounded `<= 60 s` freshness; Milestone 5 user data is never cached and stays strictly RYOW.*

##### Cache Lookup Waterfall & Placement Matrix (Exact Routing Rule)

Every read checks layers strictly **fastest-first** and stops on the first valid hit:
`1. Browser Cache (max-age=0 on dynamic pages; Cloudflare "Respect Existing Headers") → 2. Edge/CDN (if enabled in Topic 6) → 3. L1 moka (RAM, fresh_until <= 30–60 s) → 4. Downstream gRPC behind per-key single-flight refresh guard (serves moka stale-on-error up to 1 h ONLY if PostgresService fails)`. Every lookup records `cache.tier` (`l1` / `origin` / `stale_on_error`) in OTel traces and `echora_backend_cache_lookups_total`.

| Data Class | End-to-End Freshness / Headers | L1 `moka` (RAM, per replica) | Notes |
|---|---|---|---|
| **Detail Entities (`GetAnimeDetail`), `AnimeCard`s & `airingSchedule`** | **`<= 60 s` end-to-end** (`60 s` BFF `moka` fresh TTL; Cloudflare uncached at Launch, zone on *"Respect Existing Headers"*; if edge caching turns on later: `30 s` BFF + `s-maxage=30` + `max-age=0`) | **Yes** (`fresh_until = 60 s`, hard `1 h` stale-on-error) | Time-based expiry; single-flight guard coalesces concurrent refreshes past `fresh_until` |
| **Autocomplete Hot Prefixes (`suggest*`, `searchCompanies`)** | `<= 60 s` end-to-end | **Yes** (`60 s`, hard `1 h` stale-on-error) | Time-based expiry |
| **Filter Facets (`animeFilterFacets`) & `Company.animeCount`** | *Author-confirmed exceptions:* `15 min` facets / `5 min` `animeCount` | **Yes** (`15 min` / `5 min`, hard `1 h` stale-on-error) | Time-based expiry |
| **Merged Redirects (`redirect:<old_id>`, `H-03`)** | **`< 30 d` (`isPermanent = false`):** `<= 60 s` BFF / SSR `307` + `Cache-Control: public, max-age=300`<br/>**`>= 30 d` (`isPermanent = true`):** `24 h` BFF / SSR `301`/`308` + `Cache-Control: public, max-age=86400` | **Yes** (`60 s` while `< 30 d`; `24 h` once `>= 30 d`) | Explicit `Cache-Control` prevents heuristic permanent browser caching during the 30-day unmerge window; `is_permanent` is `bool_and` across all walked hops |
| **Browse / Hybrid Search / Visual Search / Graph / AI Search** | `no-store` (Visual & AI) / short or off (Topic 6) | **No** *(combinatorial keys waste RAM)* | Hydrates cards via per-ID `AnimeCard` cache |
| **Milestone 5 User Data (`viewer`, `viewerEntry`, mutations)** | **`private, no-store` + `Vary: Cookie`** | **No** | Never cached; strict RYOW against `UsersService` primary |

> **Entity `version` Cache Invariant:** Saving Work B can rewrite the pair's `graph_edge`, changing a relation type displayed on Work A (`coalesce(pair_edge.edge_type, r.relation_type)`) without raising Work A's `version`. Harmless under Milestone 1's `<= 60 s` time-based expiry, but **never** base an ETag or shared cache key on `version` alone.

#### `Decision 3.3` — Request Lifecycle, Middleware Onion & `DataLoader` Hydration Sign-Off — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 3.2 Tower middleware ordering (`TraceLayer` → Same-Origin `Origin` / `X-Echora-Client` CSRF Guard → Trusted-Proxy IP/Bot + Tier 2 `tower_governor` → Global `TimeoutLayer` → Route `DefaultBodyLimit` → Request-scoped `GraphQLContext` + `DataLoader`s; `CorsLayer` removed per `SDR-01` same-origin routing and origin `CompressionLayer` removed per `F-10` so Cloudflare Free serves Zstandard), the fastest-first cache lookup waterfall & placement matrix, persistent HTTP/2 Tonic channels, and the unified vector-search over-fetch window (`limit = min(first + 5, 100 - offset)`, `SDR-04`) before `ListAnimeByIds` hydration. Phase 3 is complete.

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
| **Canonical Detail Models** | `VisibleAnime`, `VisibleEpisode`, `VisibleCharacter` | `Anime`, `Episode`, `Character`, `Company` | **Strips internal operational fields only:** `version`, `next_refresh_at`, and `entity_type` stay internal to `crates/backend` (for caching, refresh-on-open, and GraphQL `__typename`). **`partialSources` stays exposed** on full `Anime` detail as `PartialSource { provider, url, sharedWithAnime: [AnimeCard!] }` (locked in `Decision 5.1`, nullable per `R-02`, enabling direct navigation to Echora's own sibling `/anime/:id` pages alongside external provider URLs). |
| **Proto `map<string, T>` Fields** | `Anime.titles`, `Anime.statistics`, `Character.attributes`, `Character.spoiler_attributes`, `Episode.streaming` | Typed GraphQL lists (`[LocalizedTitle!]!`, `[ProviderStatistics!]!`, `[CharacterAttribute!]!`, `[EpisodeStreamingLink!]!`) | GraphQL has no native `Map` type; explicit key/value objects stay strongly typed and deterministic (sorted by key). |
| **AI-Only & Spoiler Fields** | `Anime.synopsis`/`plot`/`setting`/`spoilers`/`atmosphere`/`mood`; `Episode.synopsis`/`spoilers`; `Character.description`/`spoilers`/`spoiler_attributes` | Nullable scalars (`String`) / empty lists (`[String!]!`), with **spoilers isolated in separate explicit fields** | Never falls back to provider synopses; frontend renders gracefully when null/empty and only fetches/reveals `spoilers` / `spoilerAttributes` behind an explicit user spoiler toggle. |
| **Retrieval & Search Wrappers** | `VectorService.SearchData` + hydrated `AnimeCard` / `CharacterCard` / `EpisodeCard`; `AgentService.Discover` (mixed entity hits) | Milestone 1 `search` → `AnimeCardConnection` directly (no synthetic signals); `searchCharacters` / `searchEpisodes` → `CharacterCardConnection` / `EpisodeCardConnection`; Milestone 2/4 `similarAnime` → `SimilarAnimeResult`; Milestone 3–4 unified `aiSearch` → `AiDiscoveryResponse` wrapping union `AiDiscoveryEntity` (`AnimeCard \| CharacterCard \| EpisodeCard`) + `signals`, `explanation`, and `relationshipEvidence` (reusing `GraphPath`) | Keeps canonical cards (`AnimeCard`, `CharacterCard`, `EpisodeCard`, etc.) pure and reusable everywhere; avoids fake Milestone 1 signals; lets `AgentService` return any single type or mixed combination in one ranked response; keeps `interpretedQuery`, `hits`, and `explanation` cleanly separated for Milestone 3 `@defer` streaming. |
| **Typeahead Suggestions** | `PostgresService.SuggestAnimeTitles` / `SearchCompanies` | `AnimeSuggestion { id, title, titleRomaji, titleJapanese, type, year, cover }`, `CompanySuggestion { id, name, animeCount }` | Ultra-slim (~150 bytes/item) for `< 20 ms` dropdown rendering. |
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
| **2. GraphQL Execution (`POST /graphql`)** *(covers BOTH BFF pre-checks AND downstream gRPC failures)* | **Always HTTP `200 OK`** *(GraphQL convention; enables partial responses where unaffected fields still resolve in `data`)* | **BFF pre-checks (never hit downstream):** invalid bounds (`first: 500`), bad/mismatched cursor, depth/complexity exceeded, unlisted raw `query` in prod, missing M5 session cookie, disabled feature flag, per-IP/route rate limits.<br/>**Downstream failures:** `PostgresService`/`VectorService`/`AgentService` timeout, unavailable, internal error. | `{ "data": ..., "errors": [{ "message", "path", "extensions": { "code", "retryable", "field?", "requestId" } }] }` |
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

> **Decision (`[Decided]`):** Adopt **Choice A (Nullable Lookup Unions per `R-02`, `R-17`, `M-02`)** — use typed GraphQL lookup unions from day one for `anime(id): AnimeLookupResult` (`Anime | AnimeMoved | EntityNotFound`), `episode(id): EpisodeLookupResult` (`Episode | EntityNotFound` — matching `/episode/:id`'s clean `404` vs. `5xx` split; additive if `EpisodeMoved` is ever needed), `character(id): CharacterLookupResult` (`Character | CharacterMoved | EntityNotFound`), and **`company(id): CompanyLookupResult` (`Company | CompanyMoved | EntityNotFound`)** so `P-ECHO-23` character merges and `ECHO-134` `merged_into_company_id` company merges add zero breaking schema changes later (`CharacterMoved` and `CompanyMoved` simply stay unused until those issues ship; `ECHO-134` lands ahead of the pre-production fill per `H-02`). When standalone source-material/manga/novel pages are designed later, they will adopt the identical `SourceMaterialLookupResult` (`SourceMaterial | SourceMaterialMoved | EntityNotFound`) pattern for `ECHO-134` `merged_into_source_material_id` merges. **SSR / Client Status Mapping (`H-03`):** `EntityNotFound` (non-null, empty `errors[]`) → HTTP `404`; `*Moved { isPermanent: false }` (`< 30 d`) → HTTP `307` (`Cache-Control: public, max-age=300`); `*Moved { isPermanent: true }` (`>= 30 d`) → HTTP `301`/`308` (`Cache-Control: public, max-age=86400`); `null` + non-empty `errors[]` → HTTP `5xx` / retry (never `404`!). Rejected Option B (nullable lookups with redirect inside `errors[]`).

##### Sub-Decision 4.2.2 — Canonical Error Extensions, HTTP 200 GraphQL Convention & Pre-GraphQL Rejections — `[Decided]`

> **Decision (`[Decided]`):** Adopt the Section 4.2 three-layer error boundary:
> 1. **Pre-GraphQL Axum/Tower rejections** → real HTTP `400`/`413`/`415`/`429`/`504` before GraphQL parses the query.
> 2. **GraphQL execution** → always HTTP `200 OK` with `{ data, errors: [{ message, path, extensions: { code, retryable, field?, requestId } }] }`, covering **both** BFF pre-checks (validation, cursor, depth/complexity, Trusted Documents, auth, feature flag, rate limits) **and** mapped downstream gRPC failures (enabling partial responses).
> 3. **Companion REST (`POST /api/v1/search/visual`)** → standard HTTP status codes carrying the identical `{ error: { code, message, retryable, field?, requestId } }` JSON envelope.
> *(Exact HTTP status/header/payload contract elaborated in Phase 5; Rust `AppError` / `ErrorExtensions` implementation elaborated in Phase 6.)*

#### `Decision 4.3` — Cursor Pagination (`totalCount` Trade-Off) & Schema Evolution Rules — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — forward-only Relay Connections (`first`/`after`, `limit + 1` for `hasNextPage`) **without** `totalCount` on filtered `browseAnime` (keeping stored counts like `Anime.episodeCount`; note `Company.animeCount` is **not** a stored column — it is computed via an indexed `COUNT(*)` on `anime_company` at read time or with a short time-based TTL since companies emit no NATS events). All SQL filtering, sorting, and opaque Base64URL sort-checked keyset cursor construction/validation live in **`PostgresService`** (`VectorService` for Qdrant); `crates/backend` only enforces input bounds and wraps returned pages into Relay `Connection`s. Adopt versionless continuous evolution on `/graphql` (`@deprecated` + CI schema diff) and `/api/v1/` versioning on companion REST routes. Phase 4 is complete.

| Option | Query Cost on `/anime` Browse | UX Trade-Off |
|---|---|---|
| **Option A *(Selected)*: Forward-only Relay Connections (`first`/`after`, `limit + 1` for `hasNextPage`) WITHOUT `totalCount` on filtered `browseAnime` (cheap stored counts like `Anime.episodeCount` stay on entity types)** | **`O(1)` page-depth cost** via PostgreSQL keyset index scan (eliminating deep `OFFSET` scans); filtered scan latency depends on filter selectivity (`SDR-11`), verified on full ~40k catalogue data in OVHcloud staging against the §2.1 browse budget (`< 25 ms` P50, `< 150 ms` P99; `450 ms` abort ceiling). | Infinite scroll / "Load More" / Next-Page work instantaneously; avoids an expensive `SELECT COUNT(*)` across multi-table genre/tag/studio joins on every filter click (`totalCount` stays omitted, additive later if ever desired). |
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
| `/api/v1/refresh-hint` | `POST` | Same-origin `application/json` `{ "token": "..." }` + `Origin` + `X-Echora-Client` (no CORS policy in prod) → `204 No Content`, `no-store` | Post-load browser beacon fired **only** when `Anime`/`Episode`/`Character.refreshHintToken` is non-null; verifies HMAC + `60 s` expiry in RAM, enforces `1 / 5 min` IP cap (`CF-Connecting-IP`), forwards to `UpdateService.RequestRefresh` |
| `/api/v1/search/visual` | `POST` | `multipart/form-data` (`image` <= `5 MiB` + JSON `payload`, `X-Echora-Client` header) | Image-only & multimodal (text + image) search sharing internal search/hydration logic |
| `/api/v1/character-view` *(Post-M1)* | `POST` | Same-origin `application/json` `{ "characterId": "..." }` + `Origin` + `X-Echora-Client` + optional session cookie (bot-filtered, rate-limited) → `204 No Content`, `no-store` | Post-load character view beacon (`Character` only); hashes `user_id` (logged-in) or `ip` + `user_agent` (anonymous) with shared daily salt and batches every `60 s` (+ `SIGTERM` flush) to `UpdateService.RecordCharacterViews` |
| `/api/v1/presence` *(M5 / Growth, pullable earlier)* | `POST` | Same-origin `application/json` `{ "entityType", "entityId", "tabId" }` + `Origin` + `X-Echora-Client` (bot-filtered, per-IP-hash cap) → `204 No Content`, `no-store` | Tab-visible `45–60 s` heartbeat updating ephemeral non-auth Valkey Sorted Set (`90 s` window, `120 s` key TTL) for `liveViewerCount` (`Anime`, `Character`, future `Manga`) |
| `/api/v1/library/import` *(M5)* | `POST` | `multipart/form-data` (MAL/AniDB MyList `.xml`/`.xml.gz` or JSON list export) + session cookie + `X-Echora-Client` | Unlinked list import dry-run preview & async Temporal sync delegated to `UsersService` (AniDB is XML export import-only, never live sync) |
| `/auth/*` *(M5, non-callback)* | `POST` | Same-origin `application/json` + `Origin` + `X-Echora-Client` (public `:8000` only; session cookie on logout, email change & provider linking start) | Auth actions (email-code start/verify, OAuth/OIDC start returning `200` JSON `{ authorizationUrl }` + `Set-Cookie` for `window.location.assign`, logout, email change, provider linking) delegated to `UsersService` |
| `/auth/callback/<provider>` *(M5)* | `GET`/`POST` | CSRF-exempt browser OAuth/OIDC callback (`__Host-echora_oauth_tx` + atomic `state` + §10.5 per-provider matrix; supports Apple `POST form_post`) | Social login & external provider account linking callbacks; tokens stay strictly in `UsersService` |
| `/health/live` | `GET` | Plain JSON `{ "status": "ok" }` (internal/probe network only) | Process liveness probe — local state only |
| `/health/ready` | `GET` | Plain JSON `{ "status": "ready" \| "draining" }` (internal/probe network only) | **Local-only Kubernetes readiness probe (`R-01`)** — `200 OK` when started/valid/not draining, `503` on shutdown drain; **never** fails on downstream outages (`startupProbe` is local-only too) |
| `/health/upstream` | `GET` | Plain JSON `{ "status": "healthy" \| "degraded" }` (served on `:8000` & `:8007` for Envoy active checks **only** — NEVER on public `HTTPRoute`) | **Envoy-only active health check (`F-03`, `SDR-02`, `SDR-03`)** — returns `503` purely from in-process state (zero probe RPCs) strictly while the **Core `PostgresService` breaker** is `Open`, returning `200 OK` only once the pod's background recovery probe (`GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)`) succeeds and closes Core (visitors are never used as recovery probes), while Envoy panic mode preserves stale-on-error during global DB outages |

#### GraphQL Root Operations (Milestone 1 Core + Additive Milestone 2–5 Seams)

| Product Milestone | Root Operation | Signature | Downstream Owner(s) |
|---|---|---|---|
| **Milestone 1 (MVP)** | **Anime Detail** | `anime(id: ID!): AnimeLookupResult` *(nullable per `R-02`)* | L1 `moka` → `PostgresService.GetAnimeDetail` (+ `GetAnimeRedirect` on `NOT_FOUND`) + `AnimeCardLoader` for relation/sibling cards *(pure read; browser calls `POST /api/v1/refresh-hint` post-load)* |
| **Post-M1** | **Episode Detail** (`/episode/:id`) | `episode(id: ID!): EpisodeLookupResult` *(nullable union `Episode \| EntityNotFound` per `R-02` & `M-02`; canonical UUID URL independent of mutable episode numbers)* | L1 `moka` → `PostgresService.GetEpisode` *(pure read; browser calls `POST /api/v1/refresh-hint` post-load)* |
| **Post-M1** | **Character Detail** | `character(id: ID!): CharacterLookupResult` *(nullable per `R-02`)* | L1 `moka` → `PostgresService.GetCharacter` (+ future `GetCharacterRedirect`) *(pure read; browser calls `POST /api/v1/refresh-hint` post-load)* |
| **Post-M1** | **Company Detail** | `company(id: ID!): CompanyLookupResult` *(nullable union per `R-02` & `R-17`; `CompanyMoved` unused until `ECHO-134`)* | L1 Cache → `PostgresService.GetCompany` (+ future redirect lookup on `ECHO-134`) |
| **Milestone 1 (MVP)** | **Catalogue Browse** | `browseAnime(filter: AnimeBrowseFilterInput, sort: AnimeSort = POPULARITY_DESC, first: Int = 20, after: String): AnimeCardConnection` *(nullable per `R-02`; default sort `POPULARITY_DESC` on `popularity_members DESC NULLS LAST, id DESC`; `HIDDEN_GEMS` is a tunable filtered query over `(score_weighted, popularity_members, total_scored_by)` ordered by `(score_weighted DESC NULLS LAST, id DESC)`)* | `PostgresService.BrowseAnime` |
| **Milestone 1 (MVP)** | **Traditional Hybrid Search** | `search(query: String!, filter: AnimeSearchFilterInput, first: Int = 20, after: String): AnimeCardConnection` *(nullable per `R-02`; "Load More" cursor paging via `VectorSearchService.Search(offset)` capped at `offset + limit <= 100`, cursor hashed on `query + filter + includeNsfw` & advancing by vector hits consumed)* | `VectorService.Search(with_payload=false, offset)` → `AnimeCardLoader` (`ListAnimeByIds`) |
| **Milestone 1 (MVP)** | **Header Title Typeahead** | `suggestAnimeTitles(query: String!, includeNsfw: Boolean = false, limit: Int = 8): [AnimeSuggestion!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.SuggestAnimeTitles` |
| **Milestone 1 (MVP)** | **Sidebar Studio Picker** | `searchCompanies(query: String!, includeNsfw: Boolean = false, limit: Int = 10): [CompanySuggestion!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.SearchCompanies` |
| **Milestone 1 (MVP)** | **Dynamic Filter Facets** | `animeFilterFacets(includeNsfw: Boolean = false): AnimeFilterFacets` *(nullable per `R-02`)* | L1 Cache (`facets:safe` / `facets:all`) → `PostgresService.ListFilterFacets` |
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

- **Canonical Popularity, NULL-Safe Keyset Indexes & Hidden Gems (`R-14`, `F-09`):**
  - **Computed in `MergeAnime` (Python, beside `merge_score`):** Computes `popularity_members` as **`MAX(members)`** across providers reporting `members` (MAL, AniList, Kitsu, AnimeSchedule — honestly documented as MAL-led, with `NULL` when no provider reports `members` and **no `scored_by` fallback** so units are never mixed) plus **`total_scored_by`** (`sum(scored_by)`). Both are added to `anime.proto` and stored as columns on `anime` inside `SaveAnime` on each weekly sweep/refresh.
  - **NULL-safe `BrowseAnime` keyset partial indexes (`WHERE merged_at IS NOT NULL AND deleted_at IS NULL`, matching `anime_visible` and `anime_refresh_order_idx`):**
    - `POPULARITY_DESC` (default): `(coalesce(popularity_members, -1) DESC, id DESC)`
    - `SCORE_DESC` & `HIDDEN_GEMS`: `(coalesce(score_weighted, -1.0) DESC, id DESC)`
    - `RELEASE_DATE_DESC` ("Newest Releases" adds `aired_from <= now()`): `(coalesce(aired_from, '-infinity'::timestamptz) DESC, id DESC)`
    - `RELEASE_DATE_ASC` ("Upcoming" adds `aired_from > now()`): `(coalesce(aired_from, 'infinity'::timestamptz) ASC, id ASC)` *(same sort direction on both tuple columns so single row-value keyset predicates `(coalesce(col, sentinel), id) > ($1, $2)` match index order cleanly with undated works last)*
    - Every sort uses exact index expressions in `ORDER BY` and single row-value keyset predicates. **Split verification (`SDR-11` — supersedes tiny-table `EXPLAIN` assertions):** (1) `#[sqlx::test]` verifies keyset **correctness** per sort × `{unfiltered, common filter, rare filter, rare combination}` (every matching work returned once, in exact order, across `NULL` boundaries); (2) the realistic-data `ECHO-136` benchmark run (`docs/postgres_service_benchmark_plan.md` on a full ~40k catalogue copy, tracked in `X-13`) records `EXPLAIN (ANALYZE, BUFFERS)` per sort × filter class plus deep-cursor checks per sort and `includeNsfw = false | true` on each unfiltered sort, with latency judged strictly on **OVHcloud staging hardware** against the **§2.1 browse budget (`< 25 ms` P50, `< 150 ms` P99 at backend; `450 ms` is the abort ceiling)** as the trigger for escalating to a filter-first query shape (`SDR-11` Option B).
  - **Hidden Gems (no baked-in column):** Implemented as a tunable filtered query over `(score_weighted, popularity_members, total_scored_by)` on `anime` — `score_weighted >= :min_score AND total_scored_by >= :min_votes AND popularity_members <= :max_members` ordered by `(coalesce(score_weighted, -1.0) DESC, id DESC)` — reusing the `SCORE_DESC` keyset cursor cleanly while keeping thresholds tunable without backfills.
- **Adult Content (`is_nsfw`, `R-19`, `SDR-07`, `Q-01`):**
  - **Schema & merge guarantee:** `Anime.isNsfw` and `AnimeCard.isNsfw` remain **`Boolean!`**, backed by PostgreSQL constraint **`CHECK (merged_at IS NULL OR is_nsfw IS NOT NULL)`** (synced into `Database Schema.md` via `X-07`). In `libs/enrichment/src/enrichment/pipeline/metadata_rules.py`, **`merge_is_nsfw`** returns `true` if **any** provider sets `is_nsfw = true` (AniList, Kitsu, AniDB) **OR** **any** provider's own `rating` maps to `AnimeRating.RX` (checked across all providers before priority resolution so a higher-ranked provider's non-RX rating never hides a lower-ranked provider's `RX`), defaulting to `false` otherwise; update `merge_is_nsfw`'s docstring to match.
  - **Full `include_nsfw` contract parity (Discovery, Facets & Counts):** Every discovery list, search, suggestion, facet, or count field returning anime, characters, or episodes accepts **`includeNsfw: Boolean = false`** — see the single authoritative contract across §5.1's **Root Operations table, Nested Detail Fields, and GraphQL SDL** (replaced by committed `contracts/graphql/schema.graphql` once implemented; `CompanySuggestion.animeCount` follows `searchCompanies(includeNsfw)`, and `Viewer.watchlist` is excluded as the user's own list handled under forced safe mode below). `animeFilterFacets` caches strictly two keys (`facets:safe` and `facets:all`) in `moka`; `GetCompany` and `CompanySummary` return both `safe_anime_count` and `total_anime_count` so one `moka` cache entry serves both modes.
  - **Server-side kill-switch (`BACKEND_FORCE_SAFE_MODE`, default `false`):** Applied at **response-construction time over cached data** (never mutating cache-fill entries). When `true`, `crates/backend` unconditionally forces `includeNsfw = false` everywhere, returns `EntityNotFound` on direct lookups of `is_nsfw = true` entities, and strips `is_nsfw = true` entries from `Anime.relations`, `Anime.partialSources`, and M5 `franchiseChainPreview`. **M5 `Viewer.watchlist` under forced safe mode (`SDR-07`):** `users_db` stays free of `is_nsfw`, adult rows remain stored and still importable (zero user data loss), and while `BACKEND_FORCE_SAFE_MODE = true` the resolver runs a **capped fill-the-page loop** (cap set in the M5 benchmark) over `users_service` + `ListAnimeByIds` until `first + 1` visible cards or list end (Relay-compliant `endCursor` and `hasNextPage`; when the cap is hit with empty `edges`, `hasNextPage = true` and `endCursor` = last scanned row so the frontend fetches on; with default `false`, the single-read path runs with zero overhead), showing a static notice with no count (*"Adult titles are hidden on this site right now; your list is unchanged"*).
  - **Default mode (`BACKEND_FORCE_SAFE_MODE = false`):** Discovery defaults to safe mode and anonymous visitors can toggle adult content on. Structural detail lists (`Anime.relations`, `Anime.partialSources`) keep adult entries with `isNsfw: true` and blurred covers in safe mode so franchise reading order never breaks. Direct `/anime/:id` links to `is_nsfw = true` works render anonymous safe-mode SSR HTML with **`<meta name="rating" content="adult">`** (emitted strictly on `is_nsfw = true` pages, never `noindex` and never on safe pages, and **never** putting an adult cover in `og:image`), plus an **ask-once** client-side **"18+ Continue / Go Back"** interstitial persisted in `localStorage` (preference only, never an identifier; both the button and adult toggle display a visible note *"Your choice is saved on this device until you change it"* per ePrivacy Art. 5(3) / WP29 Opinion 04/2012) until the visitor re-enables safe mode or clears site data.
  - **Mandatory pre-launch legal gate (UK Online Safety Act Part 5, s.79–81 & s.236, `SDR-07` Option B):** Under UK OSA s.79(6) and Ofcom's Jan 2025 Part 5 guidance, animated images can qualify as pornographic content, blurred-then-clicked images still count as displayed, and an "18+ Continue" tick-box/interstitial does **not** satisfy s.81 highly effective age assurance. Recorded as a **mandatory blocking pre-launch sign-off in §12.4** (owned by the operator, naming who gave the advice, before public DNS cutover) answering: **(i)** whether Echora has links with the UK under `s.80(4)`, and **(ii)** if yes, whether `is_nsfw = true` artwork is "pornographic content" under `s.236(1)` and confirming `is_nsfw = false` artwork (e.g., `R+` and below) is not. If Part 5 applies, before public cutover either choose among: **(a)** text-only adult entries (`s.79(4)` — **no images of any kind** for `is_nsfw = true` works: covers, posters, banners, `Episode.images`, `Character.images` of characters appearing only in adult works, trailer thumbnails/embeds, related-entry thumbnails, and `og:image`; real-person staff/VA photos stay out of scope), **(b)** per-country forced safe mode for UK visitors, or **(c)** highly effective age verification/estimation **plus** `s.81(4)` written record and `s.81(5)` public summary statement — **or** temporarily set `BACKEND_FORCE_SAFE_MODE = true` in production Helm values until the chosen option ships. Until decided, only the global `BACKEND_FORCE_SAFE_MODE` switch is built (no speculative geo-blocking code).
  - **Episode & Character `isNsfw` parity across PostgreSQL, GraphQL, Qdrant & UK Option (a) (`H-04`, `Q-05`):**
    - **Episodes (`Episode.isNsfw`, `EpisodeCard.isNsfw`):** Computed on read by `PostgresService` directly from the parent `anime.is_nsfw` (`Boolean!`).
    - **Characters (`Character.isNsfw`, `CharacterCard.isNsfw`):** Computed on read by `PostgresService` over the exact same `character_animeography` join to `anime_visible` that `Character.appearances` reads: **`COALESCE(bool_and(a.is_nsfw), false)`** — i.e., a character is adult **only when ALL** of their visible linked works are `is_nsfw = true` (`anime_visible` guarantees non-NULL `is_nsfw` via the `CHECK` constraint; `COALESCE(..., false)` handles only zero-linked-works without deciding character visibility). Crossover characters stay visible on safe pages while their adult works stay filtered out of `appearances(includeNsfw = false)`. Under `BACKEND_FORCE_SAFE_MODE = true`, `episode(id)` / `character(id)` checks `isNsfw` directly (returning `null` / `EntityNotFound`), and UK legal Option (a) uses the **exact same** `isNsfw == true` rule.
    - **Qdrant propagation & repair (`M-05`, `X-08`):** Episode and character Qdrant points carry the exact same derived `is_nsfw` rule (`must: is_nsfw = false`). Because an anime `is_nsfw` flip or visibility change (merge/delete/unmerge) does **not** bump episode or character `version`, `PostgresService` sets **`derived_flags_changed: bool`** on the anime outbox event in the same transaction (always `true` on merge, delete, and unmerge) and emits **only** the anime event (zero per-episode/per-character outbox fan-out). Whenever `derived_flags_changed` is `true`, `VectorService`'s consumer runs two idempotent steps bypassing per-entity version checks (safe across crash-and-redelivery): **(1)** updates all of that anime's episode points in **one** filtered Qdrant `set_payload` call (`anime_id = X`), and **(2)** queries `PostgresService` at apply time for linked characters' current `is_nsfw` (`COALESCE(bool_and(a.is_nsfw), false)` over `character_animeography → anime_visible`) and updates affected character points. Every Qdrant point stores **`derived_payload_hash`** beside `text_embed_hash`/`image_embed_hash`, and `PostgresService.ListEntityVersions` adds **`bool is_nsfw = 3`** on `EntityVersion` so `VectorService` alone owns the `derived_payload_hash` recipe and `ECHO-121`'s comparison job repairs any point whose `version` matches but whose `derived_payload_hash` drifted!
- **Semantic Search "Load More" Paging (`R-18`, `SDR-04`):**
  - `search`, `searchCharacters`, and `searchEpisodes` accept `first` (`1..=50`, default `20`) and `after: String` (opaque Base64URL cursor hashing `query + filter + includeNsfw`), capped cleanly at **`100` results** (if `offset >= 100`, return an empty page with `hasNextPage = false` without calling `VectorService`).
  - **Strict validation in `VectorSearchService.Search`:** Add `optional int32 offset` and enforce `offset >= 0`, `limit >= 1`, `offset + limit <= 100`, returning gRPC **`INVALID_ARGUMENT`** naming the received values and bound (e.g., `offset 90 + limit 20 exceeds 100`) with `google.rpc.ErrorInfo.reason` set (`R-03`, removing `_normalize_limit`'s silent clamping).
  - **Unified overfetch & exact cursor rule:** For `offset < 100`, BFF requests **`limit = min(first + 5, 100 - offset)`** (at most `first + 5` to absorb hydration misses, never exceeding `100 - offset`). Advance **`next_offset = offset + (0-based position of the last hit whose card was returned) + 1`** (or `offset + len(hits)` if every hit in the batch failed hydration so it never loops), and set **`hasNextPage = next_offset < 100 AND (hits remain in the batch after that last returned card OR VectorService returned a full limit window)`**. Short pages after deletions are allowed per AIP-158.
  - **Fixed `prefetch_limit` (`>= 100`, Zero Legacy):** Replace `QdrantConfig.prefetch_limit_multiplier` with one fixed **`prefetch_limit` (`ge=100`)** calibrated in staging as the smallest depth that preserves `recall@100` against an exact-search baseline while meeting `<= 300 ms` P50 / P99 at `>= 3.5 req/s`. Because every page slices the same fused candidate list, ranking never drifts across pages — verified by a required **5-page walk test** (`first = 20`) over disagreeing rankings **including a mid-page hydration miss**, asserting zero repeated and zero skipped visible works! *(Option B — caching the 100 ranked IDs in `moka` for `~60 s` to skip BGE-M3 re-embedding on Load More — is the first optimization step before ever provisioning an `l4-90` GPU.)*
- **Weekly Score & Popularity History (§3.2, `Q-11`):**
  - Recorded from the seed load onwards in plain PostgreSQL table **`provider_page_statistics_history`** keyed by **`(provider, entity_type, address, fetched_at)`** (following pages cleanly across work merges/moves) storing `score`, `scored_by`, `members`, `favorites`, `rank`, and `popularity`.
  - **Zero-extra-lookup `SaveAnime` write path:** Inside `SaveAnime`, read each provider's `fetched_at` from `provider_page` via `anime_source` (never via `MergeAnime`), compare incoming stats against the **existing `anime_statistics` rows before updating `anime_statistics`** (eliminating lookups into the history table!), and insert changed rows with **`ON CONFLICT (provider, entity_type, address, fetched_at) DO NOTHING`** so re-merges reusing the same `fetched_at` are idempotent. *Relink edge case:* when a page moves to another work, the new work has no prior row for that provider and may insert one harmless duplicate point; charts dedupe consecutive identical `(page, values)`.
  - **Retention & partitioning trigger:** Retain raw weekly snapshots (no premature downsampling; charts deferred past Milestone 1); trigger declarative yearly range partitioning on `fetched_at` once table + index reaches **`~20M` rows** (`~3.6 GB` at the Round 1 measured `178 B/row`: `93 B` data + `85 B` PK index).
  - **Gap contract:** Missing weeks remain explicit gaps and are **never** interpolated (older works refresh only on open, failing pages back off, and AniDB runs on an ~82-day budget).

##### 5.1.1 Milestone 1–2: Landing Page, Paginated Detail Tabs, `PartialSource` Navigation & Knowledge Graph Hub Limits
- **Landing Page (`/`) vs. Catalogue (`/anime`):** In Milestone 1, `browseAnime(filter, sort, first, after)` powers both `/anime` (with optional sidebar filters; `filter = null` renders the full paginated catalogue) and Milestone 1 curated homepage shelves via GraphQL aliases (*Currently Airing*, *Top Rated*, *Newest Releases* via `RELEASE_DATE_DESC` + `aired_from <= now()`, optional *Upcoming* via `RELEASE_DATE_ASC` + `aired_from > now()`, and *Hidden Gems* via `AnimeSort.HIDDEN_GEMS`). In Milestone 2, `/` upgrades to `discoveryFeed` adding Knowledge Graph shelves.
- **Paginated Detail Tabs (`Anime.episodes`, `Anime.characters`, `Character.appearances`, `Company.anime`):** Detail pages never fetch unbounded sub-lists up front (protecting 1,100+ episode works like *One Piece* and 800+ work studios like *Toei Animation*). Initial `/anime/:id` queries select only Overview fields (`Anime` + small `relations` list); clicking **Episodes** or **Characters** issues a targeted paginated query (`first: 25, after`) hitting the warm L1 `moka` cache for the parent entity and running a single keyset-paginated `PostgresService` RPC for the tab.
- **Canonical + External `PartialSource` Navigation:** Per `Database Schema.md` (`anime_source` + `anime_partial_source`), works that share a provider page (e.g., AniDB bundling Season 3 Part 1 and Part 2 into one page) are partial sources of each other both ways via join. `Anime` exposes two clean fields with zero redundant boolean flags:
  - `sources: [ExternalSource!]!` — canonical 1:1 provider pages (`{ provider, url }`).
  - `partialSources: [PartialSource!]!` — `{ provider, url, sharedWithAnime: [AnimeCard!] }` (nullable per `R-02`; named `sharedWithAnime` to avoid colliding with canonical franchise `Anime.relations`), letting users click straight to Echora's own sibling `/anime/:id` pages as well as the external provider page.
- **Knowledge Graph Explorer (`connections`, `connectionPath`, `compareAnime`):** Loaded on demand only when the user opens the **Connections** tab on `/anime/:id`, `/character/:id`, or `/company/:id` *(no standalone source-material page query yet — when manga/novel/source-material pages are designed later, they will adopt `SourceMaterialLookupResult` for `ECHO-134` merges)*. Uses Echora's bidirectional `graph_edge` types (`SEQUEL`, `PREQUEL`, `SIDE_STORY`, `SPIN_OFF`, `SUMMARY`, `CROSSOVER`, `SAME_FRANCHISE`, `STUDIO`, `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, `ADAPTED_FROM`/`WAS_ADAPTED_TO`) with provider agreement provenance. `connections` enforces **`limit: Int = 50` (hard cap `<= 50`)**, `connectionPath` returns up to **`10` paths (default `3`)**, and `compareAnime` compares **`2` works** — matching `Database Schema.md` hard caps exactly.

##### 5.1.2 Milestone 3: Unified `aiSearch` & Strict Intent Ownership in `AgentService`
- **Intent lives 100% in `AgentService` (single `AgentService.Discover(query, scope)` method):** Neither the frontend nor `crates/backend` parses natural-language intent or forces users to pick an entity tab before typing an AI query (e.g., *"dark anime like Monster, a manipulative villain, and the best confrontation episode"*).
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

> *Doc boundary note:* Personalization, two-way provider sync, and `users_db` table specifications live here as the M5 BFF integration preview and will move into a dedicated `docs/architecture/users_service.md` on their next major edit (before Milestone 5 implementation begins).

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
   - Users create native Echora accounts and may link **multiple external providers** (`MAL`, `AniList`, `Kitsu`, etc., per the §10.5 protocol matrix) to **one single canonical `user_id`** (`user_oauth_links` table).
   - OAuth access/refresh tokens are encrypted and stored strictly inside `UsersService` (never exposed to browser JS or `crates/backend` caches). Browser auth uses an `HttpOnly; Secure; SameSite=Lax` session cookie validated by `crates/backend`, with CSRF protection (`Origin` + `X-Echora-Client`) and `Cache-Control: private, no-store` + `Vary: Cookie`.
2. **Unlinked List Import & Two-Way Multi-Provider Sync (`UsersService`):**
   - Users who do **not** link an OAuth account (and all **AniDB** users — AniDB has no OAuth, only a legacy UDP password-auth socket that violates our no-provider-password rule and risks IP-banning Echora's egress) can import lists via `POST /api/v1/library/import` (`multipart/form-data` accepting MAL/AniDB MyList `.xml`/`.xml.gz` or JSON exports, or syncing by public username) — kept off `/graphql` to preserve `/graphql`'s tight `128 KiB` JSON body cap.
   - **Per-Provider Sync Toggles & Pull-Only Confirmed First Sync (`M-04`, `Q-12`):** Linking **MAL**, **AniList**, or **Kitsu** *(Kitsu gated on §10.5 M5 redirect-OAuth verification; never collecting passwords)* reveals two per-provider toggles in **Profile → Linked Accounts**: `"Sync with <Provider>"` (`user_oauth_links.sync_enabled BOOLEAN NOT NULL DEFAULT true`) and a separate opt-in `"Also delete from <Provider> when I remove an anime on Echora"` (`user_oauth_links.sync_deletions BOOLEAN NOT NULL DEFAULT false`; applies going forward only — never replaying earlier removals, noted explicitly in the toggle's UI help text). **First sync after linking is strictly pull-only with confirmation:** runs the dry-run merge preview diff showing **only what will change on Echora** (never mutating the external provider on first link) and applies only after one user confirmation; ongoing direct edits on Echora follow the outbound push rules thereafter.
   - **Canonical ID Resolution:** `UsersService` executes a durable Temporal workflow calling **`PostgresService.FindEntitiesByPages(page_keys)`** + **`GetAnimeRedirect`** to map external IDs (`myanimelist:anime:52991`, `anilist:anime:154587`) directly to Echora's canonical `anime_id` (falling back to normalized title + year + type only when provider IDs are absent).
   - **Shared AniList IP Budget & Adaptive Reserve (`H-07`, `Q-09`):** Because `enrichment_service`'s **catalogue GraphQL fetcher** (`anilist_fetcher.py`) and M5 `users_service` share one static outbound IP (§11.5) and AniList enforces an IP-level cap (normally `90 req/min`, currently degraded to `30 req/min`, with IP blocks for persistent `429`s), lower the catalogue GraphQL fetcher's Temporal rate now from `0.50` to **`0.13 pages/s`** (`<= 25 req/min` at 3 req/page, configurable upward if AniList restores `90 req/min`; tracked in `X-01`, measuring daily AniList works + character page volume pre-M5). Before shipping M5 AniList sync, run a `Q-09` check confirming per-IP vs. per-token counting. Under per-IP counting, each service keeps its own Temporal ceiling (zero cross-service Redis/Valkey) and coordinates via AniList's own **`X-RateLimit-Remaining`** response header: `enrichment_service`'s catalogue GraphQL fetcher pauses **`60 s`** (`_RATE_LIMIT_SLEEP_S`) whenever `X-RateLimit-Remaining` falls below a configurable reserve (e.g., `< 10` of 30) while `users_service` spends down to `0` prioritized strictly as **(1) outbound pushes → (2) manual "Sync Now" (`1–2 min` per-user cooldown) → (3) 30-min Sync-on-Visit** (skipping Sync-on-Visit gracefully when low and obeying `Retry-After`). If `Q-09` shows separate per-token counts, the reserve is a harmless no-op and each service keeps its own budget. A dedicated second static outbound IP for `users_service` stays a documented post-M5 Growth escape hatch if sync traffic outgrows the shared IP cap.
   - **Outbound Push (Local-First RYOW, Direct User Actions Only — `M-04`, `Q-12`):** Every `user_watchlist_entry` mutation carries an explicit **`change_origin`** (`USER_ACTION`, `PROVIDER_PULL`, `IMPORT`, `ANIME_MERGE`, `ANIME_UNMERGE`, `GDPR_ERASURE`, `PROVIDER_UNLINK`). **Only `USER_ACTION`** may enqueue an outbound provider push; internal Echora lifecycle actions (`ANIME_MERGE`, `ANIME_UNMERGE`, `GDPR_ERASURE`, `PROVIDER_UNLINK`) **never** push edits or `DELETE`s to MAL, AniList, or Kitsu. Edits commit immediately to `users_db` (local-first **RYOW**), then enqueue a **debounced (`~5 s`) async Temporal push** per enabled linked provider strictly on **1:1 canonical `anime_source`** links (`MAL PUT/DELETE /v2/anime/{id}/my_list_status`, `AniList SaveMediaListEntry/DeleteMediaListEntry`, `Kitsu POST/PATCH/DELETE /edge/library-entries`); if a push or manual *"Sync Now"* stays in flight `> 3 s`, the UI shows a non-blocking *"Syncing in background…"* indicator:
     - Missing on provider `P` → record `NOT_ON_PROVIDER` and skip `P` (zero retries; other linked providers still sync).
     - Shared `partialSources` page (1 provider page covers 2+ Echora entries) → skip auto-sync (`PARTIAL_SOURCE_SKIPPED`) with a non-error UI badge so updating Part 1 never corrupts Part 2 on MAL/AniList.
     - Score & episode mapping (`H-09`, `M-14`): MAL integer `0–10`, AniList format-independent `scoreRaw` `0–100` (read back via `score(format: POINT_100)` so comparisons use one scale across all `scoreFormat` settings), Kitsu `ratingTwenty`; clamp `episodesWatched` if a provider's episode ceiling is lower (recording a non-blocking sync warning). Before sending an outbound push, persist the outgoing normalized values as **`pending_provider_status`**, **`pending_provider_episodes`**, and **`pending_provider_score`** (in `POINT_100` for AniList) in `user_watchlist_provider_state`; on confirmed push success, promote them to **`last_seen_provider_*`** alongside the provider's returned `updatedAt` and clear `pending_provider_*` (on confirmed failure, clear `pending_provider_*`), so neither normal nor timed-out pushes ever cause Echora's own rounded/clamped writes to look like provider edits.
     - Outbound `DELETE` pushes only when `sync_deletions = true` for that provider; retried `DELETE` activities treat HTTP `404` as idempotent success (documented for MAL & Kitsu; AniList's already-deleted response shape confirmed at M5 build time). Delete the `user_watchlist_provider_state` row whenever an entry is removed on either side so a later re-add starts fresh.
   - **Inbound Pull, Deterministic Merge Policy & Anti-Resurrection (`M-04`, `H-09`, `M-14`, `M-17`, `Q-10` — Zero 24/7 Polling, No Cross-Provider Relay):** When a signed-in user opens **any page** (landing, anime, episode, character, profile), `viewer` hydration checks `last_synced_at` per enabled provider and triggers one deduplicated background incremental pull if `>= 30 min` (`MAL sort=list_updated_at`, `AniList UPDATED_TIME_DESC`, `Kitsu -updatedAt` — endpoints/limits verified at M5 build time; stops at `updated_at <= last_synced_at`). **`PROVIDER_PULL` updates Echora only** — there is no automatic provider-to-provider relay (eliminating cross-provider echo loops by construction; an edit made directly in MAL's app updates Echora, while AniList keeps its prior value until edited on Echora). Removals are caught **only** via a complete full-list diff on manual **"Sync Now"** and once every **24 h on visit** (`MAL limit=1000`, `AniList MediaListCollection`), requiring **(a)** an existing synced row in `user_watchlist_provider_state` for that `(user_id, anime_id, provider)` defined strictly as **`last_seen_provider_updated_at IS NOT NULL`** (set only on a confirmed push [using push-time fallback if the provider returns no timestamp] or a pull that sees the entry — never treating Echora-only, other-provider-only, `NOT_ON_PROVIDER`, `PARTIAL_SOURCE_SKIPPED`, failed first pushes, or waiting/timed-out first pushes as deleted; covered by a Rust `#[sqlx::test]` in `users_service` asserting a failed first push + full comparison preserves the entry), **(b)** every page of the listing succeeding, and **(c)** for MAL (whose `list_updated_at` pagination can shift an item across a page boundary on concurrent edits), a single-entry confirmation check (`GET /v2/anime/{id}?fields=my_list_status`, confirming exact missing-`my_list_status` behavior at M5 build time) before recording a removal — all behind a **mass-deletion guard** (pausing for confirmation *"N entries missing on `<Provider>`, remove them here too?"* if a diff exceeds a small count/share, archiving removed rows for 90 days):
     - **Per-field echo & known-drift guard (`user_watchlist_provider_state`, `H-09`, `M-14`):** Store per-`(user_id, anime_id, provider)` `last_seen_provider_updated_at` plus **`last_seen_provider_status`**, **`last_seen_provider_episodes`**, and **`last_seen_provider_score`** (updated after **every confirmed push AND every pull**), alongside `pending_provider_*` for in-flight pushes. A difference during a 24-hour full comparison counts as a conflict **only when the provider's `updatedAt` has advanced past `last_seen_provider_updated_at`** (preventing archive floods from known drift). Comparing **field by field**, any provider field matching `last_seen_provider_*` or `pending_provider_*` is ignored as Echora's own echo (when a pull matches `pending_provider_*`, promote it to `last_seen_provider_*` and clear `pending_provider_*` in the same write so a stale pending value can never mask a later edit); any value differing from both is a genuine provider edit (handling both MAL episode edits alongside untouched rounded `8` scores AND score round-trips `8 → 9 → 8` cleanly).
     - **Deterministic conflict resolution (`Q-10`, `H-09`):** For each genuinely changed field whose provider timestamp *has* moved, the **newest edit timestamp wins per field** (`updated_at` vs. `provider_updated_at`), with **Echora winning ties within `<= 5 s` clock skew or missing provider timestamps**; the displaced snapshot is archived for 90 days, and Echora-only fields (`notes`) are always preserved. For edit vs. full-diff deletion, an Echora edit beats a removal found by full comparison iff Echora's `updated_at` is **later than the last full comparison that still observed the entry on that provider**.
     - **Anti-resurrection tombstone (`user_watchlist_removal`):** Store a minimal `(user_id, anime_id, removed_at)` record (no scores/notes/history; wiped on `UserErasureWorkflow` GDPR erasure, and pruned automatically once no linked provider still lists the entry on a full diff or when all providers are unlinked). Full comparisons never re-add a tombstoned entry (even after the 90-day archive purges) unless the provider's `updatedAt > removed_at`.
   - **Character Favorites & Token Upkeep:** **AniList** (`ToggleFavourite(characterId)`) runs in a per-`(user_id, provider, character_id)` Temporal activity that reads current `isFavourite` first, toggles only if differing, and re-reads to confirm (preventing double-flips on retry); **Kitsu** uses `/edge/favorites`; MAL v2 has no user-favorites API (stored natively in Echora). A lightweight scheduled keepalive refreshes MAL's 1-month refresh tokens ahead of expiry without syncing data; AniList's 1-year tokens (no refresh tokens) surface an advance *"Reconnect AniList"* notice before expiry.
3. **User Activity Enum (`WatchStatus`), Per-Entity Score Overlay, Global Counters & Live Presence:**
   - Activity enum: `WATCHING`, `PLAN_TO_WATCH`, `COMPLETED`, `ON_HOLD`, `DROPPED`, `REWATCHING`, paired with personal `score` (`0.0–10.0`), `episodesWatched` *(prefix-based count of episodes watched for that anime — clicking episode `K` sets `episodesWatched = K`, automatically marking `1..K` watched; summed across entries for total episodes watched, never a mutable episode position, `M-02`)*, `rewatchCount`, `startedAt`, `completedAt`, and `notes`.
   - `Anime.viewerEntry` and `AnimeCard.viewerEntry` hydrate the user's status & personal score directly onto cards and detail pages in **one batched gRPC call** via request-scoped `UserLibraryLoader` (`UsersService.ListUserAnimeEntries`) — zero N+1.
   - **Global `watchedCount` & Daily Active Watch/Read History (`Anime` & `Episode`, extensible to future `Manga` — M5, nullable `Int`, `5 min` BFF `moka` cache, exact counts):** Owned by `users_service` (`users_db`, zero full-table scans!). Every watchlist write, `UserErasureWorkflow` deletion, and merge reconciliation appends a **signed transactional delta** folded every minute into `anime_watch_stats` and a per-anime progress histogram `(anime_id, episodes_watched) → count`, plus a weekly full reconciliation. Multi-provider imports already merge into 1 `(user_id, anime_id)` row, so a user watching on both MAL & AniList counts once. `COMPLETED` and `REWATCHING` count as `1` watch for the anime and for all regular episodes (`episode_number >= 1`; `REWATCHING` never double-counts and never drops to `0`; specials `episode_number = 0` return `null`); `WATCHING`/`ON_HOLD`/`DROPPED` count `1` for `1..episodesWatched` (after `renumber_episodes_batch`, counts follow the episode number since `episodesWatched` is a count, and newly added episodes inherit the completed count). **Daily Watch/Read Activity History (`anime_daily_activity(anime_id, activity_day, active_user_count)` kept daily forever [`< 1.5 GiB/yr` max] and future `manga_daily_activity`):** Storing `last_active_day DATE` on `user_watchlist_entry` lets every live `WATCHING` / episode-progress / `COMPLETED` update (and future Manga `READING` / chapter-progress / `COMPLETED` update) append a `+1` delta only when `last_active_day IS DISTINCT FROM activity_day` — **zero historical import backfill** (bulk imports stay out of daily activity), **inbound provider syncs credit the UTC day of `provider_updated_at` only when within the last `2 days`** (skipping older edits), **same-day undos stay counted** (*"users active on this anime that day"*), and **GDPR erasure leaves anonymous daily buckets untouched**. On anime merge, **`users_service`'s merge reconciliation** (not the `catalogue_db` transaction) sums loser `anime_daily_activity` rows onto the winner with `ON CONFLICT DO UPDATE` and records moved `(day, count)` pairs so `UnmergeAnime`'s outbox notice can subtract and restore them cleanly.
   - **Global `Character.viewCount` & Daily/Monthly View History (`Character` only — Post-M1, nullable `Int`, `M-07`):** Browser sends `POST /api/v1/character-view` (same-origin, bot-filtered, rate-limited). `crates/backend` stamps **`view_day` when the view arrives** (not at batch flush time) and computes a **length-prefixed daily-salted HMAC** (`daily_salt = HMAC-SHA256(BACKEND_VIEW_SALT_SECRET, "YYYY-MM-DD")` shared across pods — zero Redis!) over `("u", user_id, character_id)` when signed in (M5) or `("a", ip, user_agent, character_id)` when anonymous (once per person/browser per UTC day, zero permanent browsing history; anonymous views capped at **`<= 5` distinct User-Agents per `(daily_salted_ip_hash, character_id, view_day)` per pod** via a size-bounded `moka` cache expiring at UTC midnight to resist User-Agent spoofing), batching every `60 s` (and flushing on `SIGTERM`) to `UpdateService.RecordCharacterViews` (`:8006`) → `PostgresService`. Inside `catalogue_db` (keeping `sa/backend` strictly read-only against `PostgresService` and keeping `users_db` pure PII), the batch upsert **`INNER JOIN`s incoming rows against `character_visible`** (so unknown or deleted UUIDs never fail a batch, returning `dropped_count` to increment **`update_service.character_views_dropped_total`**), executes `INSERT ... ON CONFLICT DO NOTHING` into `UNLOGGED` `character_view_daily_dedupe(view_day, dedupe_hash)`, pre-aggregates inserted rows in SQL, and performs **one** upsert per `character_id` (zero contention with `SaveCharacter` and zero wide-row rewrites) into dedicated **`character_view_total(character_id UUID PRIMARY KEY REFERENCES character(id), view_count BIGINT NOT NULL DEFAULT 0)`** (never resets) and **`character_daily_views(character_id, view_day, view_count)`** (**monthly range-partitioned on `view_day` from Day 1**). Keep **12 months of daily detail**, then a monthly rollup job sums partitions older than 12 months into **`character_monthly_views(character_id, view_month, view_count)`** (kept monthly forever) and runs `DETACH`/`DROP PARTITION`. Old dedupe days are deleted at **`01:00 UTC`** via `DELETE FROM character_view_daily_dedupe WHERE view_day < current_date` (avoiding midnight flush races; `<= 25 h` max retention; graduating to per-day rotated `UNLOGGED` tables per §13.3 if autovacuum lag appears), and `P-ECHO-23` character merges sum `character_view_total`, `character_daily_views`, and `character_monthly_views` onto the winner inside the `catalogue_db` merge transaction with moved `(period, count)` bookkeeping for 30-day unmerge.
   - **Additive `liveViewerCount` (`Anime`, `Character`, and extensible to future `Manga` — M5 / Growth, pullable earlier when ephemeral Valkey exists):** Tab-visible (`document.visibilityState === "visible"`) `45–60 s` HTTP heartbeat (`POST /api/v1/presence` with random in-memory per-tab UUID — zero WebSockets, zero Postgres writes, zero cookies/PII; bot-filtered & capped per IP hash per entity against fake-UUID inflation) writing to an **ephemeral non-auth Valkey** Sorted Set (`ZADD presence:<entity_type>:<id> <now> <tab_id>`, `ZREMRANGEBYSCORE` `> 90 s`, `EXPIRE 120 s`, `ZCARD`) — **strictly isolated from HA `noeviction` `auth_valkey`**. UI hides the *"N viewing now"* badge below a small threshold (e.g., `< 3` or `< 5`) so quiet pages never display *"1 viewing"*.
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

> **Single Placeholder-to-`null` Rule (`Q-06`, Pass 2 Block 1, `M-01`):** Storage missing-data placeholders never reach GraphQL clients — they map to `null` on scalar/enum output fields (so every GraphQL enum with a storage `*_UNKNOWN` variant is nullable on output, e.g. `SourceMaterialSummary.type`), are omitted from GraphQL enums and from non-null enum lists (`AnimeCompanyEntry.roles: [CompanyRole!]!` drops `UNKNOWN` entries, returning `[]` if only `UNKNOWN` was stored), and are excluded from equality/range filters (`episode_count = 0`, `NULL`/`""` on nullable titles such as `Episode.title`, and every `*_UNKNOWN` enum value across `AnimeType`, `AnimeStatus`, `AnimeRating`, `SourceMaterialType`, `CharacterRole`, `CompanyRole`). Explicit `OTHER` enum values stay in GraphQL enums where they represent a real category (`AnimeType`, `SourceMaterialType`, `RelationType`, `SourceMaterialRelationType`); the frontend labels relation `OTHER` neutrally (`"Related"`, not `"Other"`), since unmapped provider relation strings fall back to `OTHER` with a warning per `AGENTS.md`.
>
> **Sort & Tie-Breaker Rule (`Q-05`):** Internal `merged_at` (`RECENTLY_ADDED`) is never exposed as an end-user sort. `RELEASE_DATE_DESC` orders by `(aired_from DESC NULLS LAST, id DESC)`, and the Launch "Newest Releases" shelf filters `aired_from <= now()` (excluding `UPCOMING` works); an optional "Upcoming" shelf uses `RELEASE_DATE_ASC` with `aired_from > now()`. `id DESC` is strictly a hidden unique pagination tie-breaker (never UI UUID sorting). `RECENTLY_AIRED_EPISODE` follows post-launch once episode airing timestamps are populated.
>
> **Entity ID Validation Rule (`F-10`):** GraphQL retains standard **`ID!`** across all 40+ SDL types (preserving Relay `Node` compatibility and uniform input/output types). Every entity lookup resolver validates input IDs through one shared `parse_entity_uuid(&ID)` helper wrapping `uuid::Uuid::try_parse` (`uuid 1.16`, already in workspace), returning `BAD_USER_INPUT` naming the refused value and expected UUID form before touching `moka` or `PostgresService`. On `web`, SSR entity routes (`/anime/:id`, etc.) validate the UUID shape *before* calling `/graphql` and return HTTP `404` directly on malformed paths (so malformed URLs never map to SSR `5xx`).
>
> **Phased Milestone 1 Committed SDL Rule:** Milestone 5 additive nullable fields (`watchedCount`, `dailyActiveWatchers`, `liveViewerCount`, and `Viewer`/auth seams) remain documented below as the M5 contract preview, but are **omitted from the initial Milestone 1 committed `contracts/graphql/schema.graphql`** until Milestone 5 begins (adding nullable fields later is non-breaking and avoids shipping dead M1 fields).

```graphql
scalar DateTime  # RFC 3339 UTC timestamp (ISO-8601)
scalar Date      # Calendar date YYYY-MM-DD (no time/tz)

# --- Canonical Enums (parity with protos/shared_proto/v1/anime.proto; *_UNKNOWN mapped to null) ---
enum AnimeType { TV MOVIE OVA ONA SPECIAL TV_SPECIAL TV_SHORT MUSIC PV CM OTHER }
enum AnimeStatus { ONGOING FINISHED UPCOMING CANCELLED }
enum AnimeRating { G PG PG13 R RPLUS RX }
enum AnimeSeason { WINTER SPRING SUMMER FALL }
enum AnimeSort { POPULARITY_DESC SCORE_DESC RELEASE_DATE_DESC RELEASE_DATE_ASC HIDDEN_GEMS }
enum CharacterRole { MAIN SUPPORTING BACKGROUND }
enum CompanyRole { STUDIO PRODUCER LICENSOR }
enum SourceMaterialType {
  # All 27 non-UNKNOWN values from protos/shared_proto/v1/anime.proto (UNKNOWN -> null)
  ORIGINAL MANGA LIGHT_NOVEL VISUAL_NOVEL GAME WEB_MANGA WEB_NOVEL NOVEL
  ONE_SHOT DOUJINSHI KOMA_4 MIXED_MEDIA MUSIC RADIO BOOK PICTURE_BOOK
  CARD_GAME OTHER MANHWA MANHUA COMIC LIVE_ACTION ILLUSTRATION
  WESTERN_MEDIA WEBTOON FAIRY_TALE SHORT_STORY
}
enum RelationType {
  ADAPTATION ALTERNATIVE_SETTING ALTERNATIVE_VERSION CHARACTER CROSSOVER
  FULL_STORY OTHER PARENT_STORY PREQUEL SAME_FRANCHISE SAME_SETTING
  SEQUEL SIDE_STORY SPIN_OFF SUMMARY
}
enum SourceMaterialRelationType {
  ADAPTATION SOURCE SPIN_OFF ALTERNATIVE OTHER CHARACTER SEQUEL PREQUEL
  PARENT_STORY SIDE_STORY
}

# --- Structured Media Delivery (F-07: Postgres MirroredImageRef -> BFF HMAC-signed imgproxy URL) ---
enum ImagePreset { CARD_COVER CARD_COVER_2X DETAIL_POSTER BANNER AVATAR }

type MediaImage {
  width: Int!
  height: Int!
  url(preset: ImagePreset!): String!
}

# --- Lookup Unions (Decision 4.2.1, R-17, M-02) ---
union AnimeLookupResult = Anime | AnimeMoved | EntityNotFound
union EpisodeLookupResult = Episode | EntityNotFound
union CharacterLookupResult = Character | CharacterMoved | EntityNotFound
union CompanyLookupResult = Company | CompanyMoved | EntityNotFound

type AnimeMoved {
  targetAnimeId: ID!
  isPermanent: Boolean!  # true iff every walked hop has now() >= deleted_at + 30 days (H-03, H-05)
  reason: String!        # e.g. "MERGED"
}

type CharacterMoved {
  targetCharacterId: ID!
  isPermanent: Boolean!
  reason: String!
}

type CompanyMoved {
  canonicalCompanyId: ID!
  isPermanent: Boolean!
  reason: String!        # Populated by ECHO-134 (merged_into_company_id)
}

type EntityNotFound {
  entityType: String!
  id: ID!
}

# --- Shared Typed Helper Objects (Proto map<string, T> -> sorted typed lists) ---
type LocalizedTitle {
  language: String!     # Canonical BCP 47 tag (e.g. "ja-Latn", "en", "ja")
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

# --- Slim Card & Summary Projections (Decision 4.1 & Pass 2 Block 1) ---
type AnimeCard {
  id: ID!
  title: String!
  titleRomaji: String            # Strictly anime_title WHERE language = 'ja-Latn' (null if absent; no fallback to anime.title)
  titleJapanese: String
  type: AnimeType                # Nullable: *_UNKNOWN maps to null
  status: AnimeStatus            # Nullable: *_UNKNOWN maps to null
  nextEpisodeAt: DateTime        # UTC timestamp for airing badge (no isOnHiatus on cards until airing agent closes hiatuses)
  season: AnimeSeason
  year: Int
  episodeCount: Int              # Nullable: storage placeholder 0 maps to null
  score: Float                   # score_weighted
  cover: MediaImage              # Primary mirrored cover with intrinsic dimensions & signed imgproxy presets
  genres: [DefinedTerm!]!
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
  title: String                  # Nullable: NULL and "" map to null (UI renders "Episode N")
  thumbnail: MediaImage
  airedAt: DateTime
  durationSeconds: Int
  score: Float
  isFiller: Boolean!
  isRecap: Boolean!
  isNsfw: Boolean!               # Derived from parent anime.is_nsfw (H-04)
}

type CharacterCard {
  id: ID!
  name: String!
  nameNative: String
  image: MediaImage
  favoritesCount: Int
  isNsfw: Boolean!               # Derived: COALESCE(bool_and(anime.is_nsfw), false) over anime_visible (H-04)
}

type CompanySummary {
  id: ID!
  name: String!
  animeCount(includeNsfw: Boolean = false): Int!
}

type SourceMaterialSummary {
  id: ID!
  title: String!
  type: SourceMaterialType       # Nullable: *_UNKNOWN maps to null (M-01)
}

# --- Rich Supporting Detail Types (exact parity with anime.proto) ---
type ScoreSummary {
  weighted: Float
  mean: Float
  median: Float
}

type AnimeImages {
  # Capped to 1-2 curated mirrored images per category by default to keep detail payloads lean
  covers: [MediaImage!]!
  posters: [MediaImage!]!
  banners: [MediaImage!]!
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
  relationType: SourceMaterialRelationType!
  sourceMaterial: SourceMaterialSummary!
  status: AnimeStatus
  chapters: Int
  volumes: Int
}

type VoiceActorSummary {
  name: String!
  nativeName: String
  language: String               # BCP 47
  image: MediaImage
}

type EpisodeCharacterCredit {
  characterId: ID                # Present when resolved to a canonical Character row
  name: String!
  role: CharacterRole            # Nullable: *_UNKNOWN maps to null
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
  titleRomaji: String            # Strictly anime_title WHERE language = 'ja-Latn' (null if absent)
  titleEnglish: String
  titleJapanese: String
  titles: [LocalizedTitle!]!
  synonyms: [String!]!
  type: AnimeType                # Nullable: *_UNKNOWN maps to null
  status: AnimeStatus            # Nullable: *_UNKNOWN maps to null
  rating: AnimeRating            # Nullable: *_UNKNOWN maps to null
  season: AnimeSeason
  year: Int
  month: Int
  countryOfOrigin: String        # ISO 3166-1 alpha-2
  sourceMaterial: SourceMaterialType  # Nullable: *_UNKNOWN maps to null
  episodeCount: Int              # Nullable: storage placeholder 0 maps to null
  durationSeconds: Int
  isNsfw: Boolean!
  airedDates: AiredDates
  broadcast: BroadcastInfo
  hiatus: AnimeHiatus            # Detail page only (omitted from AnimeCard until airing agent closes hiatuses)
  score: ScoreSummary
  images(limitPerCategory: Int = 2): AnimeImages!  # Validated 0..=10 (BAD_USER_INPUT outside range)
  trailers: [TrailerEntry!]!
  # AI-only text fields (nullable until AgentService populates; zero provider fallback)
  synopsis: String
  plot: String
  setting: String
  atmosphere: [String!]!
  mood: [String!]!
  spoilers: String               # Isolated behind explicit spoiler toggle in UI
  # Structured taxonomy, music & companies
  genres: [DefinedTerm!]!
  tags: [DefinedTerm!]!
  themes: [ThemeEntry!]!
  demographics: [DefinedTerm!]!
  contentWarnings: [DefinedTerm!]!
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
  watchedCount: Int              # M5 additive (nullable per R-02; unique COMPLETED + REWATCHING users, 5 min BFF cache)
  dailyActiveWatchers(days: Int = 30): [DailyCountPoint!]  # M5 nullable daily users watching or completing that day (anime_daily_activity)
  liveViewerCount: Int           # M5 / Growth additive (nullable; ephemeral non-auth Valkey heartbeat, UI hides < threshold)
  refreshHintToken: String       # Generated per request in resolver ONLY when next_refresh_at <= now & not stale-on-error (never stored in moka)
}

type Episode {
  id: ID!
  animeId: ID!
  animeTitle: String!
  episodeNumber: Int!
  seasonNumber: Int
  title: String                  # Nullable: NULL and "" map to null (UI renders "Episode N"; anime.proto uses optional string title = 12)
  titleRomaji: String
  titleJapanese: String
  titles: [LocalizedTitle!]!
  airedAt: DateTime
  durationSeconds: Int
  score: Float
  isFiller: Boolean!
  isRecap: Boolean!
  isNsfw: Boolean!               # Derived from parent anime.is_nsfw (H-04)
  images: [MediaImage!]!         # Capped to 1-2 curated mirrored images by default
  synopsis: String               # AI-only, nullable
  spoilers: String               # Isolated behind spoiler toggle
  streamingLinks: [EpisodeStreamingLink!]!
  sources: [ExternalSource!]!
  characters: [EpisodeCharacterCredit!]!
  staff: [EpisodeStaffCredit!]!
  watchedCount: Int              # M5 additive (nullable per R-02; derived from anime progress histogram; null for specials episodeNumber == 0)
  refreshHintToken: String       # Generated per request in resolver ONLY when next_refresh_at <= now & not stale-on-error (never stored in moka)
}

type DailyCountPoint {
  date: String!                  # UTC ISO date (YYYY-MM-DD) or month (YYYY-MM) for >12m character history
  count: Int!
}

type Character {
  id: ID!
  name: String!
  nameNative: String
  nameVariations: [String!]!
  nicknames: [String!]!
  images: [MediaImage!]!         # Capped to 1-2 curated mirrored images by default
  favoritesCount: Int
  viewCount: Int                 # Post-M1 cumulative all-time total (once per person/browser per UTC day; never resets)
  dailyViews(days: Int = 30): [DailyCountPoint!]  # Post-M1 nullable daily view trend (last 12m character_daily_views; older months via character_monthly_views)
  liveViewerCount: Int           # M5 / Growth additive (nullable; ephemeral non-auth Valkey heartbeat)
  isNsfw: Boolean!               # Derived: COALESCE(bool_and(anime.is_nsfw), false) over anime_visible (H-04)
  description: String            # AI-only, nullable
  traits: [DefinedTerm!]!
  attributes: [CharacterAttribute!]!
  spoilers: String               # Isolated behind spoiler toggle
  spoilerAttributes: [CharacterAttribute!]!
  voiceActors: [VoiceActorSummary!]!
  sources: [ExternalSource!]!
  appearances(includeNsfw: Boolean = false, first: Int = 20, after: String): CharacterAppearanceConnection
  mangaography: [SourceAppearance!]!
  refreshHintToken: String       # Generated per request in resolver ONLY when next_refresh_at <= now & not stale-on-error (never stored in moka)
}

type SourceAppearance {
  title: String!
  role: CharacterRole            # Nullable: *_UNKNOWN maps to null
}

type Company {
  id: ID!
  name: String!
  description: String
  sources: [ExternalSource!]!
  animeCount(includeNsfw: Boolean = false): Int! # Backed by safe_anime_count / total_anime_count on one cache entry
  anime(role: CompanyRole, sort: AnimeSort = POPULARITY_DESC, includeNsfw: Boolean = false, first: Int = 20, after: String): AnimeCardConnection
}

# --- Relations, Tabs, Facets, Typeahead & Schedule ---
# GetAnimeDetail returns resolved IDs + unresolved metadata; AnimeCardLoader hydrates cards
# refreshed by time-based expiry in M1 (R-04).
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
  newestReleases: [AnimeCard!]               # RELEASE_DATE_DESC filtered by aired_from <= now() (excludes UPCOMING)
  upcoming: [AnimeCard!]                     # Optional shelf: RELEASE_DATE_ASC filtered by aired_from > now()
  hiddenGems: [AnimeCard!]
  recommendedForYou: [PersonalizedShelf!]    # M5 additive (null when logged out)
}

type AnimeCharacterEntry {
  role: CharacterRole                        # Nullable: *_UNKNOWN maps to null
  character: CharacterCard!
}

type CharacterAppearance {
  role: CharacterRole                        # Nullable: *_UNKNOWN maps to null
  anime: AnimeCard!
}

type AnimeSuggestion {
  id: ID!
  title: String!
  titleRomaji: String            # Strictly anime_title WHERE language = 'ja-Latn' (null if absent)
  titleJapanese: String
  type: AnimeType                # Nullable: *_UNKNOWN maps to null
  year: Int
  cover: MediaImage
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

# A genre, tag, demographic, content warning, or character trait: the key every spelling
# shares and the word's one label. Filters take the key.
type DefinedTerm {
  key: String!
  name: String!
}

type DefinedTermFacet {
  key: String!
  name: String!
  count: Int!
}

type ThemeFacet {
  name: String!
  description: String
  count: Int!
}

type AnimeFilterFacets {
  genres: [DefinedTermFacet!]!
  tags: [DefinedTermFacet!]!
  themes: [ThemeFacet!]!
  demographics: [DefinedTermFacet!]!
  contentWarnings: [DefinedTermFacet!]!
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
#   - Missing-data storage placeholders (`episode_count = 0`, `*_UNKNOWN`) are ALWAYS excluded
#     from equality and range filters (`episodeCount`, `types`, `statuses`, `ratings`, `sourceMaterials`).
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
  genres: [String!]              # DefinedTerm keys, as are the tag, demographic and warning fields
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
  genres: [String!]              # DefinedTerm keys, as are the tag, demographic and warning fields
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
  anime: [AnimeCard!]!           # 2 compared works
  sharedGenres: [DefinedTerm!]!
  sharedTags: [DefinedTerm!]!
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
  genres: [String!]!             # DefinedTerm keys, as are the tag, demographic and warning fields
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
enum WatchlistSort    { UPDATED_AT_DESC ADDED_AT_DESC USER_SCORE_DESC PROGRESS_DESC STARTED_AT_DESC COMPLETED_AT_DESC }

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
  avoidGenres: [String!]!                 # DefinedTerm keys
  avoidTags: [String!]!                   # DefinedTerm keys
  avoidContentWarnings: [String!]!        # DefinedTerm keys
}

type Viewer {
  id: ID!
  username: String!
  displayName: String
  avatar: MediaImage
  tasteSummary: String                    # Private AI-generated & user-editable summary; null unless allowAiTasteProfile=true (purged on revoke)
  linkedAccounts: [LinkedAccount!]!       # Multiple external providers linked to one Echora user
  preferences: ViewerPreferences!
  # Reuses AnimeCardConnection directly (nullable — separate RPC per R-02; user-owned WatchlistSort per SDR-08)
  # users_db starts with (user_id, anime_id) + (user_id, status) indexes only; M5 benchmark EXPLAIN (ANALYZE, BUFFERS)
  # decides if any sort needs an extra index. Merged work IDs resolve via a request-scoped redirect loader on read and
  # a scheduled users_service sweep paging ListAnimeByIds (100/batch) -> GetAnimeRedirect only for omitted IDs; conflicts
  # keep higher episodes_watched (tie-break: rewatch_count, score, updated_at) and archive displaced rows in
  # watchlist_merge_conflict_archive (covered by UserErasureWorkflow + scheduled purge). UnmergeAnime's outbox notice
  # reverses watchlist merge reconciliation within the 30-day deleted_at window (X-07, H-05).
  watchlist(
    status: WatchStatus
    sort: WatchlistSort = UPDATED_AT_DESC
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
| `POST /api/v1/refresh-hint` | `204 No Content` / `429` | `application/json` | `no-store` | `Origin` | Same-origin `application/json` + `Origin` + `X-Echora-Client` (cross-origin pages cannot attach it because the browser would preflight and no CORS policy allows it) |
| SSR HTML (`web` on `echora.app`) | `200`, `307` (`AnimeMoved`, `< 30 d`), `301`/`308` (`AnimeMoved`, `>= 30 d`), `404` (`EntityNotFound`), `503` (+ `Retry-After`) | `text/html` | `private, no-cache` on HTML (`public, max-age=300` on `307`; `public, max-age=86400` on `301`/`308`; `no-store` on errors; uncached at Cloudflare at Launch) | `Accept-Encoding` | Always rendered in safe mode (never varies by cookie; never puts an adult cover in `og:image`; thin post-M1 Episode/Character pages without AI text emit `<meta name="robots" content="noindex">`) |
| Pre-GraphQL Transport / Guard Rejections | `400`, `413`, `415`, `429`, `504` | `application/json` | `no-store` | `Accept` | `429` includes `Retry-After`; body uses canonical `{ "error": { ... } }` |
| `POST /api/v1/search/visual` | `200`, `400`, `413`, `415`, `429`, `503`, `504`, `500` | `application/json` | `no-store` | `Accept` | Same `{ "error": { "code", "message", "retryable", "field?", "requestId" } }` envelope on errors |
| `GET /health/live` / `/health/ready` | `200 OK` / `503 Service Unavailable` | `application/json` | `no-store` | — | Never cached |

- **Idempotency Rules:**
  - **All Read Queries (`POST /graphql` queries, `POST /api/v1/search/visual`):** Strictly idempotent and safe to retry automatically on `retryable: true` (`UPSTREAM_TIMEOUT`, `SERVICE_UNAVAILABLE`). Post-load `POST /api/v1/refresh-hint` beacons are coalesced by `UpdateService`'s `15 min` in-memory dedupe map + Temporal `WORKFLOW_ID_REUSE_POLICY_USE_EXISTING`.
  - **Milestone 5 Mutations (`POST /graphql`):** State mutations are naturally idempotent by composite key (`upsertWatchlistEntry(animeId, status, score, progress)` → upsert by `(user_id, anime_id)`) or require an explicit client-generated `idempotencyKey: UUID!` forwarded to `UsersService` for non-idempotent actions (e.g., triggering a MAL/AniList import job).

### 5.3 Downstream gRPC Contract Delta (`protos/` & `crates/echora_protos`)

#### A. `protos/postgres_service/v1/postgres_service.proto` & `protos/shared_proto/v1/anime.proto` Additions

- **Shared `MirroredImageRef` message (`postgres_service.proto`, `F-07`):** Every public card/detail projection (`AnimeCard`, `AnimeDetail`, `EpisodeCard`, `CharacterCard`, `AnimeSuggestion`, etc.) returns pure mirrored metadata **`MirroredImageRef { string sha256 = 1; string ext = 2; int32 width = 3; int32 height = 4; }`** (zero CDN hostnames, pixel presets, or HMAC keys in `PostgresService`; `crates/backend` signs `imgproxy` URLs).
- **Pre-production `anime.proto` cleanup (`F-01`, `Q-06`):** Change `Episode.title` to **`optional string title = 12`** before production (proto3 wire-compatible) so database `NULL` episode titles survive the wire instead of arriving as `""`. Leave `AnimeImages` in `anime.proto`, `merge.proto`, and `postgres_service.proto` **100% untouched** (`GAP-11`).

| Milestone (First Caller) | New RPC | Request → Response Summary | Why Needed / Compatibility Note |
|---|---|---|---|
| **M1** (`/anime/:id`) | `GetAnimeDetail` | `string anime_id` → `AnimeDetail` (`REPEATABLE READ` snapshot: work fields, `version`, `next_refresh_at`, inline companies `(company_id, name, roles)` [omitting `animeCount`], inline source materials `(source_material_id, title, type, relation_type)`, resolved relations `(relation_type, target_anime_id)`, unresolved relations `(relation_type, optional title, sources)`, `partial_sources` `(provider, url, repeated shared_with_anime_ids)`) | **Replaces `GetAnime` for `Query.anime(id)` (`R-04`, `SDR-13`)**; inline company/source-material names keep `/anime/:id` at 1 snapshot read (persisted-documents CI check asserts no M1 document selects `Anime.companies.company.animeCount`); returns `NOT_FOUND` on deleted/merged works so redirects keep working; leaves `GetAnime` untouched for internal callers; BFF hydrates relation & sibling cards via `AnimeCardLoader` refreshed by time-based expiry |
| **M1** (`/anime/:id`, `/search`) | `ListAnimeByIds` | `repeated string anime_ids` (max 100) → `repeated AnimeCard items` | Batch hydration for `VectorService`, `AgentService`, `GetAnimeDetail` relations/partial sources, and Graph (omits deleted/invisible IDs) — **the only batch loader required in M1** |
| **M1** (`/`, `/anime`) | `BrowseAnime` | `BrowseAnimeFilter` (includes `bool include_nsfw` & `repeated string company_ids`), `AnimeSort`, `int32 page_size`, `optional string page_token` → `repeated AnimeCardEdge edges`, `optional string next_page_token`, `bool has_next_page`, `repeated string resolved_company_ids` | Keyset-paginated catalogue browse (`PostgresService` owns SQL filter/sort/cursor; resolves any merged `company_ids` via a bounded cycle-safe recursive walk to live targets and returns canonical `resolved_company_ids` so the frontend can rewrite `/anime?companyIds=<oldId>` cleanly, `H-02`) |
| **M1** (`/anime/:id` Episodes tab) | `ListAnimeEpisodes` | `string anime_id`, `int32 page_size`, `optional string page_token` → `repeated EpisodeCardEdge edges`, `optional string next_page_token`, `bool has_next_page` | **New paginated slim RPC** — leaves existing unpaginated `ListEpisodes(anime_id)` untouched for internal `update_service` / `vector_service` callers (tab cards render without `/episode/:id` links until standalone episode pages ship) |
| **M1** (`/anime/:id` Characters tab) | `ListAnimeCharacters` | `string anime_id`, `optional CharacterRole role`, `int32 page_size`, `optional string page_token` → paginated `AnimeCharacterEdge` | `/anime/:id` Characters tab (returns inline character card fields directly; tab cards render without `/character/:id` links until standalone character pages ship) |
| **M1** (`/schedule`) | `ListAiringSchedule` | `Timestamp from_utc`, `Timestamp to_utc`, `bool include_nsfw` → `repeated AiringSlot slots` | `/schedule` UTC window query |
| **M1** (`/anime/:id`) | `GetAnimeRedirect` | `string anime_id` → `optional string target_anime_id`, `bool is_permanent` *(and later `GetCharacterRedirect` in `P-ECHO-23`)* | Bounded multi-hop `A → B → C` CTE against `anime_visible` returning `is_permanent = bool_and(deleted_at + interval '30 days' <= now())` across all walked hops (`H-03`, `H-05`); keeps `GetAnime` pure `NOT_FOUND` |
| **M1** (`/search`, `M-08`) | `ResolveCompanyIds` | `repeated string company_ids` → `map<string, string> resolved_ids` | Reuses `BrowseAnime`'s bounded cycle-safe recursive walk over `merged_into_company_id`; called by `crates/backend` before `VectorService.Search` when `companyIds` is non-empty and cached in `moka` (`60 s` live / `24 h` permanently merged) |
| **M1** (`/anime`, `/search`) | `ListFilterFacets` | `bool include_nsfw` → genres, tags, themes (+ desc), demographics, content warnings, approved atmosphere/mood, `min_year`/`max_year` with visible counts | Populates `/anime` & `/search` dynamic filter sidebars (cached under `facets:safe` / `facets:all`) |
| **M1** (Header / Sidebar) | `SuggestAnimeTitles` & `SearchCompanies` | `string query`, `bool include_nsfw`, `int32 limit` → slim `AnimeSuggestion` / `CompanySuggestion` | Instant keystroke autocomplete (`anime_search_name` B-tree + `pg_trgm` GIN; studio chips link to `/anime` filtered by `companyIds` until `/company/:id` ships) |
| **M1** (`ECHO-121`, `M-05`) | `ListEntityVersions` *(existing, additive `bool is_nsfw = 3`)* | `EntityVersion { string entity_id = 1; int64 version = 2; bool is_nsfw = 3; }` | Supplies derived `is_nsfw` alongside `version` so `VectorService` remains single owner of `derived_payload_hash` and `ECHO-121` repairs payload drift |
| **Post-M1** (`/episode/:id`, `M-02`) | `GetEpisode` *(existing, additive `bool is_nsfw`)* | `string episode_id` → `VisibleEpisode` + `bool is_nsfw` (derived from parent `anime.is_nsfw`, `H-04`) | Canonical `/episode/:id` UUID lookup — immune to `renumber_episodes_batch`; `GetEpisodeByNumber` removed |
| **Post-M1** (`/character/:id`) | `ListCharacterAnime` | `string character_id`, `bool include_nsfw`, `int32 page_size`, `optional string page_token` → paginated `CharacterAppearanceEdge` | `/character/:id` Appearances tab; contract specified now, additive if characters finish early |
| **Post-M1** (`/company/:id`, gated on `ECHO-134`) | `GetCompany` & `ListCompanyAnime` | `company_id` → `Company` (carries `safe_anime_count` + `total_anime_count`); `company_id`, `optional CompanyRole`, `AnimeSort`, `bool include_nsfw`, `page_size`, `page_token` → paginated `AnimeCardEdge` | `/company/:id` Studio detail page; waits for `ECHO-134` company merges/redirects (`Q-08`) |
| **M2** (Knowledge Graph; also M3 character search) | `ListCharactersByIds` | `repeated string character_ids` (max 100) → `repeated CharacterCard items` | Batch hydration for M2 Graph character nodes & M3 character search |
| **M2** (Knowledge Graph) | `ListCompaniesByIds` | `repeated string company_ids` (max 100) → `repeated CompanySummary items` (carries `safe_anime_count` + `total_anime_count`) | Batch hydration for M2 Graph studio nodes (and post-M1 `CompanySummary.animeCount` if selected) |
| **M2** (Knowledge Graph) | `ListSourceMaterialsByIds` | `repeated string source_material_ids` (max 100) → `repeated SourceMaterialSummary items` | Batch hydration for M2 `source_material` Graph nodes |
| **M2** (Knowledge Graph) | `FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities` | Graph traversal & structural comparison over `graph_edge` (`bool include_nsfw`) returning edge types, direction, and provenance counts | Knowledge Graph explorer & compare views (`P-ECHO-22`) |
| **M4** (Episode search) | `ListEpisodesByIds` | `repeated string episode_ids` (max 100) → `repeated EpisodeCard items` | Batch hydration for M4 episode search (includes parent `anime_id` + `anime_title`) |

#### B. `protos/vector_service/v1/vector_search.proto` & `protos/agent_service/v1/agent_service.proto`
- **`crates/echora_protos/build.rs`:** Add `vector_search.proto` (Milestone 1) and `agent_service.proto` (Milestone 3) to centralized Tonic codegen (currently missing both).
- **`vector_search.proto` (`R-03`, `R-18`, `R-19`, `SDR-04`):** Milestone 1 migrates `VectorSearchService.Search` to real gRPC statuses (`INVALID_ARGUMENT`, `UNAVAILABLE`, `INTERNAL`) with `google.rpc.ErrorInfo { reason, domain }` and **deletes `SearchResponse.error`** (renumbered without `reserved` pre-production, updating `scripts/populate_vector_observability.py`; follow-up PR converts `vector_admin.proto` + `enrichment_service.proto` and deletes `shared_proto/v1/error.proto`), adds **`optional int32 offset`** (validating `offset >= 0`, `limit >= 1`, `offset + limit <= 100` with descriptive `INVALID_ARGUMENT` + `ErrorInfo.reason` instead of `_normalize_limit` clamping; replacing `QdrantConfig.prefetch_limit_multiplier` with one fixed staging-calibrated `prefetch_limit >= 100` + 5-page walk test with mid-page hydration miss), and adds `company_ids` & `themes` payload indexes in `libs/common/src/common/config/qdrant_config.py` (plus `is_nsfw` indexed on episode & character points when those entity consumers ship, updated via Qdrant `set_payload` on flag flips). Milestone 2/4 add additive fields onto `SearchRequest` (`similar_to_entity_id`, `modality`, `named_vector_weights`, `direction_axes`) — keeping all similarity & Movie Tuner scoring strictly inside `VectorService`.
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
- **Frontend consumption (framework-agnostic, `Q-01`):** `web/` starts inside this monorepo treated strictly as an independent project so it can split into its own repo later without changing CI/deploy mechanics. `@graphql-codegen/cli` reads `schema.graphql` directly (explicit scalar mappings `DateTime`/`Date`/`ID` → `string`), emits `persisted-documents.json` (mounted to `crates/backend` via a Helm ConfigMap with a `900 KiB` CI guard), and `openapi-typescript` reads `visual-search.json`.

### 5.5 Phase 5 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 5.1` — Operation Inventory & `partialSources` Canonical Navigation — `[Decided]`

> **Decision (`[Decided]`):** Locked the Milestone 1–5 HTTP route & GraphQL operation inventory in Section 5.1 (including unified `aiSearch`, unified `similarAnime` with optional M4 `weights`/`directions`, `connections(..., limit)`, `HIDDEN_GEMS` sort, and Milestone 5 multi-provider OAuth/unlinked list sync, `franchiseChainPreview` + `bulkUpsertWatchlistEntries`, and pre-computed multi-interest + TypeSafe Jev recommendations). Full `Anime` exposes `sources: [ExternalSource!]!` and `partialSources: [PartialSource!]!` where each `PartialSource` includes `{ provider, url, sharedWithAnime: [AnimeCard!] }` (nullable per `R-02`; avoiding collision with `Anime.relations`, with zero redundant boolean flag).

#### `Decision 5.2` — HTTP Caching Headers, `ETag` (`304`) & Idempotency Rules — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — lock Section 5.2 HTTP status codes, `Cache-Control: no-store` + `Vary` headers on `POST /graphql` Trusted Documents (zero `GET /graphql` edge caching at Launch per `Decision 3.1B`), and read/mutation idempotency rules, starting **without** custom BFF `ETag` hashing (relying on Brotli/Gzip compression and in-process L1 `moka` `<= 60 s` TTL caching). Rejected Option B (BFF-side JSON hashing adds CPU/buffering overhead for minimal bandwidth gain on compressed GraphQL payloads; remains additive later if profiling ever warrants it).

#### `Decision 5.3` — Downstream gRPC Proto Delta (`ListAnimeEpisodes` vs. Modifying `ListEpisodes`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — lock Section 5.3's **10 anime-first Milestone 1** `postgres_service.proto` additions (`GetAnimeDetail` with inline company & source-material names so `ListAnimeByIds` is the sole M1 batch loader, `GetAnimeRedirect`, `ListAnimeByIds`, `BrowseAnime`, dedicated paginated slim **`ListAnimeEpisodes`** leaving existing internal unpaginated `ListEpisodes` untouched, `ListAnimeCharacters`, `ListAiringSchedule`, `ListFilterFacets`, `SuggestAnimeTitles`, and `SearchCompanies`) while keeping all Post-M1 (`GetEpisode` + `is_nsfw`, `ListCharacterAnime`, `GetCompany` + `ListCompanyAnime`) and M2–M4 contracts fully specified and cleanly pullable as additive RPCs whenever their pipelines finish, and add `vector_search.proto` (M1) + `agent_service.proto` (M3) to `crates/echora_protos/build.rs`. Rejected Option B (modifying `ListEpisodes` mixes internal full-entity reads with UI pagination and over-fetches heavy `VisibleEpisode` payloads).

#### `Decision 5.4` — Committed Schema Artifacts Location & CI Breaking-Change Gates — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — export generated frontend contracts to a top-level **`contracts/`** directory (`contracts/graphql/schema.graphql` via `async-graphql`'s `Schema::sdl()` and `contracts/openapi/visual-search.json` via `utoipa`), marked `linguist-generated=true` in `.gitattributes`. Enforce automated CI gates: `export_schema --check` (zero drift), `graphql-inspector diff` against `main` (zero accidental breaking GraphQL changes), and root `buf.yaml` (`buf lint` + `buf breaking` already active on stored protos today, expanding to every other proto message **before** the first production release per `echora_contracts.md`). Frontend consumes committed contracts offline via `@graphql-codegen/cli` (explicit scalar mappings `DateTime`/`Date`/`ID` → `string`) and `openapi-typescript`. Rejected Option B (placing public contracts inside `crates/backend/`). Phase 5 is complete.
>
> **Cross-Cutting Follow-Up (`[Deferred]` — Post-Phase 6 Contract Consolidation RFC):** Today, `.proto` files live in `protos/`, while generated Python stubs are scattered into per-service folders (`scripts/generate-proto.py`) and Pydantic/Rust/Postgres model parity relies on separate drift scripts (`check_postgres_schema.py`). On the Rust side, `crates/backend` strictly consumes the single compiled `crates/echora_protos` crate. A dedicated follow-up RFC after Phase 6 will evaluate unifying repo-wide Protobuf generation and model single-source-of-truth tooling (e.g., `buf.yaml` + `buf generate` into a single shared Python proto package).

---

## Phase 6 — Rust Implementation Blueprint & Resilience Design

**Status:** `[Decided]`

*Verification notes (Phase 6 research & repo workspace audit):*
- **Workspace audit:** Inspected root `Cargo.toml` (Rust Edition `2024`, MSRV `1.92`, resolver `3`, `unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::all + pedantic` under `-D warnings`, `wildcard_enum_match_arm = "deny"`, `unwrap_used`/`expect_used` warnings; existing pinned versions `tokio 1.45`, `tonic 0.14`, `prost 0.14`, `async-nats 0.53`, `temporalio-client 1.3`, `opentelemetry 0.32`, `tracing-opentelemetry 0.33`, `mimalloc 0.1`, `uuid 1.16`), `crates/AGENTS.md` (thin binary over library crate pattern: `postgres_db` + `postgres_service`, `temporal_workflows` + `update_service`; `target-cpu=x86-64-v3`; 500 LOC/file & 50 LOC/function caps), and `crates/common/src/config.rs` (`CommonSettings` env → `.env` → validated defaults).
- **External Rust ecosystem verification (2025–2026):** Verified `axum 0.8` (`axum::serve(...).with_graceful_shutdown(...)`, `/{id}` path syntax, `http 1.0`), `async-graphql 7` + `async-graphql-axum 7` (`dataloader`, `tracing`, `apollo_persisted_queries` for read-only Trusted Documents), `tower 0.5` + `tower-http 0.6`, `tower_governor 0.8` (Axum 0.8 / Tower 0.5 compatible GCRA), `moka 0.12` (`future` byte-budgeted L1 cache), `hmac` + `sha2` (HMAC-SHA256 `imgproxy` URL signing), `imagesize` (zero-allocation header-only width/height parsing to prevent decompression bombs), `tokio_util::sync::CancellationToken` + `TaskTracker`, and Tonic 0.14 resilience watchouts (including wrapping `.ready().await` inside explicit timeouts and retrying idempotent reads cleanly inside typed gRPC adapters since `http::Request` is not `Clone`).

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
│   │   │   ├── catalogue.rs           # CatalogueReadPort (GetAnimeDetail, Browse*, List*ByIds, Redirect, Facets, Typeahead)
│   │   │   ├── search.rs              # VectorSearchPort (and later AgentDiscoveryPort)
│   │   │   ├── cache.rs               # CacheStore trait (L1 moka at Launch; Growth L2 Valkey seam + stale-on-error envelope)
│   │   │   └── refresh.rs             # RefreshTriggerPort (UpdateService.RequestRefresh over Tonic gRPC; zero Temporal SDK)
│   │   ├── use_cases/                 # Shared orchestration (reused by GraphQL & companion HTTP routes!)
│   │   │   ├── mod.rs
│   │   │   ├── anime_detail.rs        # Pure L1 moka waterfall + single-flight refresh + GetAnimeDetail/GetAnimeRedirect
│   │   │   ├── anime_search.rs        # Shared text/visual/multimodal Vector -> AnimeCardLoader hydration
│   │   │   ├── visual_validation.rs   # 5 MiB cap + magic bytes + imagesize (<= 4096x4096) check
│   │   │   ├── refresh_gate.rs        # Stateless HMAC refreshHintToken sign/verify (60s TTL) + 1/5min IP cap -> semaphore
│   │   │   └── media_signer.rs        # HMAC-SHA256 imgproxy preset URL signer (IMGPROXY_KEY/IMGPROXY_SALT)
│   │   ├── models/                    # Public View Models (exempt from 500 LOC cap per CODING_STYLE.md)
│   │   │   ├── mod.rs                 # Anime, AnimeCard, MediaImage, Episode, EpisodeCard, Character, PartialSource, ...
│   │   │   ├── filters.rs             # AnimeBrowseFilterInput, AnimeSearchFilterInput, IntRangeInput, ...
│   │   │   └── mappers/               # Exhaustive prost -> View Model pure ACL mapping functions (placeholder -> null)
│   │   ├── graphql/                   # async-graphql Schema, QueryRoot, DataLoaders, complexity weights
│   │   │   ├── mod.rs                 # build_graphql_schema(...) + Schema::sdl() + Trusted Documents allowlist
│   │   │   ├── context.rs             # Per-request RequestContext (fresh DataLoaders, BotFlag, UserContext)
│   │   │   ├── loaders.rs             # Cache-aware loaders (Value = Result<Card, LoadError>, max_batch_size(100))
│   │   │   └── resolvers/             # Split by domain: anime.rs, browse.rs, search.rs, schedule.rs, facets.rs
│   │   └── adapters/                  # Concrete infrastructure implementations of ports/
│   │       ├── mod.rs
│   │       ├── grpc/                  # Headless DNS balance_channel (crates/common) + ClientTlsConfig::domain_name, grpc-timeout, breaker
│   │       └── cache/                 # In-process byte-budgeted L1 moka + per-key single-flight stale-refresh guard
│   └── tests/                         # GraphQL execution + DataLoader batching + fake-port + mocked-Tonic tests
└── backend/                           # Thin binary crate (wiring, Axum router, Tower onion, lifecycle)
    └── src/
        ├── main.rs                    # MiMalloc global allocator, CommonSettings + BackendSettings, OTel, dual-port serve (:8000 / :8007)
        ├── router.rs                  # Axum Router (POST /graphql, /api/v1/refresh-hint, /api/v1/search/visual, /health/live|ready|upstream)
        ├── middleware.rs              # Tower onion (Trace -> Same-Origin CSRF -> TrustedIP/Bot + Governor -> Timeout -> Limits; no CorsLayer or CompressionLayer)
        ├── handlers/                  # Thin HTTP handlers (graphql.rs, refresh_hint.rs, visual_search.rs, health.rs)
        └── bin/
            └── export_schema.rs       # Deterministic offline exporter -> contracts/graphql/ & contracts/openapi/
```

### 6.2 Crate Selection & Dependency Mapping

Every workspace dependency is pinned in root `[workspace.dependencies]` (`default-features = false` with minimal explicit features, matching `Cargo.toml` style):

| Capability | Crate & Version | Already in Workspace? | Rationale / Features |
|---|---|---|---|
| **Async Runtime & Allocator** | `tokio 1.45`, `mimalloc 0.1`, `tokio-util 0.7` | `tokio`, `mimalloc` Yes (`tokio-util` new) | Matches `postgres_service`/`update_service`; `CancellationToken` + `TaskTracker` for unified shutdown |
| **HTTP Server & Middleware** | `axum 0.8` (`multipart`), `tower 0.5`, `tower-http 0.6` (`trace`, `timeout`, `limit`) | New | Hyper 1 / `http 1.0`, native `axum::serve(...).with_graceful_shutdown(...)`, zero-copy streaming multipart; `cors` removed (`SDR-01` same-origin + dev-server proxy) and `compression-gzip`/`compression-br` removed (`F-10` — Cloudflare Free handles Zstandard compression) |
| **GraphQL Engine & Trusted Docs** | `async-graphql 7` (`chrono`, `uuid`, `dataloader`, `tracing`, `apollo_persisted_queries`), `async-graphql-axum 7` | New | Built-in `DataLoader`, depth/complexity/directive guards, `Schema::sdl()`, read-only build-time Trusted Documents on `POST /graphql` (raw `query` rejected in prod), and `tracing` feature (zero OTel crate skew) |
| **Tier 2 Rate Limiting** | `tower_governor 0.8` | New | Lock-free in-memory GCRA compatible with Axum 0.8 / Tower 0.5; custom trusted-proxy IP key extractor |
| **L1 In-Process Cache** | `moka 0.12` (`future`) | New | Bounded TinyLFU async cache (`weigher` byte budget) + per-key single-flight stale-refresh guard |
| **Media URL Signing (`imgproxy`)** | `hmac`, `sha2`, `base64` | `base64` / `sha2` Check workspace | Computes HMAC-SHA256 URL signatures over semantic `imgproxy` presets (`IMGPROXY_KEY` + `IMGPROXY_SALT`) |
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
        TO["Cumulative Operation Deadline<br/>(Wraps .ready().await + retries;<br/>propagates grpc-timeout via set_timeout;<br/>skips retry if remaining < 50 ms)"]
        Trace["W3C traceparent<br/>Client Interceptor"]
        Chan["Tonic Balance Channel<br/>(Headless DNS 15-30s refresh,<br/>ClientTlsConfig::domain_name,<br/>keepalive 30s, gzip, mTLS)"]
        CB --> Retry --> TO --> Trace --> Chan
    end
```

#### Per-Downstream Timeout, Retry & Circuit Breaker Budgets

> **Cumulative Deadline & Server Aging Rule (`F-05`):** Each row's timeout is **one overall per-operation deadline** covering attempt 1 + jitter + any retry (so retries never double the budget), propagated on the wire via `request.set_timeout(remaining)` (`grpc-timeout`), skipping retries whenever `remaining < 50 ms`. All Rust Tonic servers set `max_connection_age(300s)` + `max_connection_age_grace(15s)` (Python `grpc.aio` servers set `grpc.max_connection_age_ms = 300_000` and `grpc.max_connection_age_grace_ms = 15_000`).
>
> **Cache-Aware Card `DataLoader` Rule (`F-11`):** `AnimeCardLoader`, `CharacterCardLoader`, and `EpisodeCardLoader` check `moka` per ID first, batch only cache misses to `PostgresService.List*ByIds` (`max_batch_size(100)`, default `1 ms` delay), and return per-key **`Value = Result<Card, LoadError>`** so genuinely absent IDs omit the key (`null` without error) while failed uncached IDs resolve to `null` + `errors[]` without discarding cached hits. Single-batch root resolvers (`search`) call the cache+port helper directly to skip the `1 ms` loader delay.

| Downstream Call | Overall Operation Deadline (incl. `.ready()` + retry, sent as `grpc-timeout`) | Safe Retry Policy | Circuit Breaker Trigger & Recovery |
|---|---|---|---|
| **`PostgresService` — Core PK/FK Lookups** (`GetAnimeDetail`, `GetAnimeRedirect`, `ListAnimeByIds`, `ListAnimeEpisodes`, `ListAnimeCharacters`; later `GetEpisode`, `GetCharacter`, `GetCompany`) | `250 ms` *(initial target; calibrate from staging P99.9 on largest works)* | **1 retry** (+ 20–40 ms jitter) on `UNAVAILABLE` / H2 reset only | **Core `PostgresService` Breaker (`SDR-03`, `H-01`):** Strictly PK/FK-indexed lookups matching what the probe tests. Opens after 5 consecutive failures or >50% over `>= 20` calls (**failure set:** transport errors, `UNAVAILABLE`, local `tokio::time::error::Elapsed`, `DEADLINE_EXCEEDED`, and Tonic `CANCELLED` `"Timeout expired"`); cached reads serve L1 `moka` stale-on-error (`F-10` — no duplicate per-entry `retry_after`). **Background recovery probe (zero visitor trials):** strictly while `Open`, 1 in-pod background loop (cancelled on shutdown) calls `GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID = 00000000-0000-7000-8000-000000000000)` directly via the Tonic client (bypassing BFF caches & breaker gate; `250 ms` deadline, `0` retries; pinned by an M1 `#[sqlx::test]` asserting `OK` with empty target; emits `backend.recovery_probe.attempts{outcome}`). `/health/upstream` stays `503` until that probe succeeds and closes Core! **Anti-flap backoff:** probe wait starts at `10 s`, doubles on a quick re-trip (`10 s → 20 s → 40 s`, capped at `60 s`), and resets after a sustained closed window (values tuned in §12.4 staging). |
| **`PostgresService` — Browse / Facets / Schedule / Typeahead** (`BrowseAnime`, `ListFilterFacets`, `ListAiringSchedule` [`500 ms`]; `SuggestAnimeTitles`, `SearchCompanies` [`250 ms`]) | **Per-RPC deadline:** `500 ms` (browse/facets/schedule) · `250 ms` (typeahead, `200 ms` DB statement timeout) *(deadlines stay per RPC, breakers per group)* | **1 retry** (+ 20–50 ms jitter) on `UNAVAILABLE` only | **Independent Browse Breaker (`H-01`, open `15 s`, clock-driven `HalfOpen`):** Shares the Tonic `balance_channel` but **never** feeds `/health/upstream` and can never open the Core breaker — slow combinatorial browse filters or CJK/short trigram typeahead scans never eject pods or fail uncached detail pages; cached facets, schedule & hot typeahead prefixes still serve L1 `moka` stale-on-error while Browse is open |
| **`PostgresService` — Knowledge Graph (M2)** | `2,200 ms` *(above Postgres 2 s statement timeout)* | **0 retries** *(avoid doubling expensive graph walks)* | **Independent Graph Breaker (`SDR-03`, open `15 s`, clock-driven `HalfOpen`):** shares the Tonic `balance_channel` but **never** feeds `/health/upstream` and can never open the Core breaker |
| **`VectorService` — Text / Similarity** | **`1,200 ms` provisional on CPU** *(set strictly above staging P99.9; tighten to `600 ms` once on GPU, `SDR-05`)* | **1 retry** on `UNAVAILABLE` only (never on timeouts) | Dedicated `VectorService` breaker (open 15 s → fails fast so `/anime/:id` doesn't stall waiting for `similarAnime`) |
| **`VectorService` — Visual / Image** | `1,200 ms` | **0 retries** *(avoid re-sending 5 MiB multipart image)* | Shares `VectorService` breaker |
| **`AgentService` — `aiSearch` (M3)** | `5,000 ms` | **0 retries** *(LLM latency too high)* | Dedicated `AgentService` breaker (open 20 s) |
| **Valkey L2 Cache *(Growth-only behind `CacheStore`)*** | `50 ms` | **0 retries** *(fail-open immediately!)* | Dedicated Valkey breaker once enabled at Growth (not deployed in M1) |
| **`UpdateService` — `RequestRefresh` (`:8006`)** | `500 ms` inside **bounded `Semaphore(32)`** background task | **0 retries** *(best-effort SWR)* | Drops silently with metric if semaphore saturated or `update_service` unreachable |

#### Unified Graceful Shutdown Sequence (`SIGINT` / `SIGTERM`)
1. **Signal received** (`tokio::signal::ctrl_c()` or Unix `SIGTERM`).
2. **Flip readiness flag (`AtomicBool`) to `false`** → `GET /health/ready` immediately returns `503` so Ingress/load balancer drains traffic off this replica (optional configurable `BACKEND_SHUTDOWN_DRAIN_DELAY_MS` for K8s endpoint propagation).
3. **HTTP Server Drain:** `axum::serve(listener, app).with_graceful_shutdown(...)` stops accepting new connections and waits up to `BACKEND_SHUTDOWN_TIMEOUT_SECS` (default `15 s`) for in-flight HTTP requests to finish.
4. **Background Task Drain:** Cancel master `CancellationToken` → flush any pending `UpdateService.RecordCharacterViews` view batch and await in-flight bounded `UpdateService.RequestRefresh` background tasks via `TaskTracker::close()` + `wait()` (within the existing drain window so rollouts never drop up to 60 s of character views).
5. **Telemetry Flush:** Call `telemetry.shutdown()` to flush final OpenTelemetry traces/metrics before exit.

### 6.4 Configuration Schema (`BackendSettings`)

Follows `crates/common/src/config.rs` (`CommonSettings` env → `.env` → validated defaults; fail-fast on startup; `crates/backend_core` never reads `std::env` directly):

| Setting Group | Environment Variables (Defaults) | Notes |
|---|---|---|
| **Server** | `BACKEND_HOST` (`0.0.0.0`), `BACKEND_PORT` (`8000`), `BACKEND_SSR_PORT` (`8007`), `BACKEND_GLOBAL_TIMEOUT_MS` (`15000`), `BACKEND_SHUTDOWN_TIMEOUT_SECS` (`15`) | Port `8000` (public) + `8007` (internal SSR) avoid dev collisions (`8001` vector, `8002` enrichment, `8003` review_page, `8004` postgres, `8005` agent, `8006` update) |
| **Downstream Endpoints** | `POSTGRES_SERVICE_URL` (`http://localhost:8004`), `VECTOR_SERVICE_URL` (`http://localhost:8001`), `UPDATE_SERVICE_URL` (`http://localhost:8006`), `AGENT_SERVICE_URL` (`http://localhost:8005`), `USERS_SERVICE_URL` (optional) | Validated URLs; optional TLS cert paths (`GRPC_TLS_CA_PATH`, `GRPC_TLS_CERT_PATH`, `GRPC_TLS_KEY_PATH`) for shared envs. **Zero `REDIS_URL`, zero `NATS_URL`, and zero `TEMPORAL_ADDRESS` in Milestone 1** (`R-16`). |
| **Media / `imgproxy` Signing (`F-07`)** | `IMGPROXY_BASE_URL` (`https://cdn.echora.app`), `IMGPROXY_KEY` (hex secret), `IMGPROXY_SALT` (hex secret) | BFF owns HMAC-SHA256 signing of semantic `ImagePreset` URLs over `PostgresService`'s `MirroredImageRef { sha256, ext, width, height }`; fail-fast at startup outside `development` if key/salt missing |
| **Caching** | `BACKEND_L1_MAX_BYTES` (`402653184` = `384 MiB` in `1 GiB` pod, calibrated in staging), `BACKEND_ENTITY_SOFT_TTL_SECS` (`45`), `BACKEND_ENTITY_FRESH_TTL_SECS` (`60`), `BACKEND_ENTITY_STALE_TTL_SECS` (`3600`), `BACKEND_FACETS_TTL_SECS` (`900`), `BACKEND_NEGATIVE_CACHE_MAX_ENTRIES` (`10000`), `BACKEND_NEGATIVE_CACHE_TTL_SECS` (`60`) | Byte-budgeted in-process `moka` cache (`weigher`) + background SWR (`45 s` soft / `60 s` hard) + `1 h` bounded stale-on-error + separate `10k`-entry negative cache for repeat 404s on the same dead UUID (`F-10`) |
| **Rate Limits & Refresh** | `BACKEND_RATE_LIMIT_RPS` (`30`), `BACKEND_RATE_LIMIT_BURST` (`60`), `BACKEND_VISUAL_SEARCH_MAX_INFLIGHT` *(set from staging OpenCLIP concurrency ÷ backend replicas)*, `BACKEND_REFRESH_CONCURRENCY` (`32`), `BACKEND_REFRESH_PER_VISITOR_COOLDOWN_SECS` (`300` = `1 / 5 min`), `BACKEND_REFRESH_HINT_SECRET` (hex secret, comma-separated rotation), `BACKEND_VIEW_SALT_SECRET` *(Post-M1 hex secret, comma-separated rotation, deriving shared cross-pod daily character-view dedupe salt)*, `BACKEND_VISUAL_SEARCH_RPM_PER_IP` (`15`) | Per-replica in-memory GCRA + staging-calibrated visual sub-bulkhead (acquired before Tier 2 permit, `F-12`) + stateless HMAC `refreshHintToken` (`60 s` TTL) + daily-salted `character-view` batching + bounded refresh semaphore; global `UPDATE_MAX_USER_REFRESHES_PER_MINUTE=3` & `UPDATE_USER_REFRESH_DEDUPE_SECS=900` live in **`crates/update_service`** (`R-05`, `R-16`, `F-06`) |
| **Security & Edge** | `BACKEND_ALLOWED_ORIGIN` (canonical site origin, e.g. `https://echora.app`), `BACKEND_FORCE_SAFE_MODE` (`false`), `BACKEND_TRUSTED_PROXY_CIDRS`, `BACKEND_BOT_HEADER_NAME`, `BACKEND_DISABLE_INTROSPECTION` (auto `true` when `ENVIRONMENT=production`), `BACKEND_PERSISTED_DOCUMENTS_PATH` (`/etc/echora/persisted-documents.json`) | Same-origin CSRF `Origin` check with zero CORS headers (local dev uses the `web` dev-server proxy); `BACKEND_FORCE_SAFE_MODE=true` filters at response-construction time over cached data (`SDR-07`); ConfigMap mounted as a whole volume (never `subPath`), rolled via Helm pod checksum annotation (`F-11`, `SDR-01`) |
| **Temporary Rollout Toggles** | `BACKEND_ENABLE_REFRESH_ON_OPEN` (`true`), `BACKEND_ENABLE_GRAPH_QUERIES` (`false`), `BACKEND_ENABLE_AI_SEARCH` (`false`), `BACKEND_ENABLE_USER_LIBRARY` (`false`) | Deleted per Zero Legacy policy once each downstream milestone ships permanently |

### 6.5 Four-Layer Testing Strategy (Aligned with `AGENTS.md` & `crates/AGENTS.md`)

1. **Layer 1 — Pure Unit Tests (`#[cfg(test)]` in `backend_core`, zero infra):**
   - Exhaustive `echora_protos` → View Model ACL mappers (verifying proto maps sort deterministically, placeholder `0`/`""`/`*_UNKNOWN` → `null` mapping, operational fields stay hidden, AI-only fields stay nullable, spoilers stay isolated).
   - `tonic::Status` / `ErrorDetails` → `AppError` → `ErrorExtensions` mapping (verifying zero raw SQL/host/stack leakage on `INTERNAL_ERROR`).
   - Visual upload validator (`5 MiB` cap, JPEG/PNG/WebP magic bytes, spoofed extension rejection, decompression bomb `> 4096×4096` rejection via `imagesize`).
   - `imgproxy` HMAC-SHA256 preset URL signer (deterministic signature vectors matching `imgproxy` spec) & `BackendSettings` parsing.
   - Stateless HMAC `refreshHintToken` sign/verify (`60 s` TTL, comma-separated secret rotation, per-request field-resolver generation never stored in `moka`), variable bounds (`256`/`500` chars, `<= 25`/`<= 50` filter terms, `limitPerCategory` `0..=10`), and `BackendSettings` parsing.
2. **Layer 2 — GraphQL, `DataLoader` & HTTP Router Tests (`crates/backend_core/tests/` & `crates/backend/tests/`, synthetic in-memory port fakes):**
   - **`crates/backend_core/tests/`:** Execute real GraphQL operations against the built `async-graphql::Schema` with synthetic in-memory port fakes:
     - **N+1 & partial-batch loader regression test (`F-11`):** Assert `connections` / relations batch uncached IDs into **exactly 1** `ListAnimeByIds` call (`max_batch_size(100)`), and assert that when `ListAnimeByIds` fails for misses, cached cards still resolve while failed uncached IDs return `null` + `errors[]` (distinct from absent/deleted IDs returning `null` with no error).
     - **Redirect union test (`H-03`):** `anime(old_id)` returns `AnimeMoved { targetAnimeId, isPermanent }` without emitting `refreshHintToken`, caching for `60 s` when `isPermanent == false` and `24 h` when `isPermanent == true`.
     - **Partial-failure isolation test (`R-02`):** Assert **every** separately loaded field (`anime`, `browseAnime` aliased shelves, `search`, `airingSchedule`, `Anime.episodes`, `Anime.characters`, `ResolvedAnimeRelation.anime`, `PartialSource.sharedWithAnime`, `similarAnime`) degrades independently to `null` + typed `errors[].extensions.code` + `Cache-Control: no-store` without null-bubbling its parent or sibling shelves.
     - **Security, placeholder-enum & Trusted Document guard tests (`M-01`):** Depth `> 8`, complexity `> 500`, directives `> 5`, `first > 50`, variable-cap rejections (`> 256` query chars, `> 25` filter array items, `> 50` total filter terms, `limitPerCategory > 10`), batch array requests, **sending an unlisted raw `query` alongside its valid SHA-256 hash in production (`R-11` bypass test)**, an **enum-driven schema test** mapping every `echora_domain` enum carrying an `Unknown` variant to its GraphQL enum name and asserting no non-null scalar output field uses it (plus verifying `CompanyRole::Unknown` is dropped from `AnimeCompanyEntry.roles`), and CI validation of every real query + **`< 900 KiB`** size cap on `persisted-documents.json` (`R-15`, `F-11`).
   - **`crates/backend/tests/`:** HTTP router integration tests (`tower::ServiceExt::oneshot`) exercising `POST /graphql` (Trusted Documents, always HTTP `200` on execution), `POST /api/v1/refresh-hint` (signed token verify + same-origin `Origin`/`X-Echora-Client` CSRF guard + `1/5min` IP cap), `POST /api/v1/search/visual`, `GET /health/live`, `GET /health/ready`, `GET /health/upstream` on both `:8000` and `:8007` (`503` while Core breaker is `Open` until background probe closes it, `200` once closed), internal SSR port `:8007` vs. public `:8000` header-trust & CSRF isolation (`R-22`, `SDR-15` — `POST /graphql` without `Origin` rejected on `:8000` and accepted on `:8007`; `POST /graphql` with any `Cookie` rejected `400` on `:8007`), `Cache-Control`/`Vary` headers, and pre-GraphQL `413`/`415`/`429`.
3. **Layer 3 — Contract & CI Drift Tests:**
   - `cargo run -p backend --bin export_schema -- --check` ensures `contracts/graphql/schema.graphql` and `contracts/openapi/visual-search.json` match code identically.
   - `graphql-inspector diff` and `buf breaking` in CI prevent accidental breaking changes; `SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings` enforces zero lint/doc warnings.
4. **Layer 4 — Mocked gRPC & Cache Concurrency Integration Tests (`crates/backend_core/tests/`):**
   - In-process Tonic mock servers (`127.0.0.1:0`) verify real HTTP/2 timeouts, `.ready()` hang protection, 1-retry with jitter on `UNAVAILABLE`, W3C `traceparent` header propagation (`GAP-10`), and **one hung-call breaker test per timeout failure kind** (transport error, `UNAVAILABLE`, local `Elapsed`, `DEADLINE_EXCEEDED`, and Tonic `CANCELLED` `"Timeout expired"`), asserting the Core breaker counts each, both the **Browse breaker** (tested with slow `BrowseAnime` **and** slow `SuggestAnimeTitles`, `H-01`) and the **Graph breaker** stay completely isolated from Core and `/health/upstream`, `/health/upstream` stays `503` across elapsed cooldowns until the background `GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)` probe succeeds, and anti-flap probe backoff (`10 s → 60 s`) doubles on quick re-trips and resets after a sustained closed window (`SDR-03`).
   - Concurrency tests over `moka` verify the per-key single-flight stale-refresh guard (asserting `N` concurrent stale hits issue exactly `1` `PostgresService` call) and Bounded Stale-on-Error fallback when the mock `PostgresService` returns `UNAVAILABLE`.

### 6.6 Phase 6 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 6.1` — Workspace Crate Split (`crates/backend_core` + `crates/backend`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — split into **`crates/backend_core`** (pure library crate: ports, ACL mappers, View Models, GraphQL schema/`DataLoader`s, shared search/detail/media-signing use cases, in-process `moka` `CacheStore`, Tonic gRPC adapters — zero `std::env` reads and zero Redis/NATS/Temporal SDK dependencies in M1) and **`crates/backend`** (thin HTTP binary: `MiMalloc`, env loading, `common::init_telemetry`, dual-port Axum `Router` `:8000`/`:8007` + Tower middleware onion, graceful shutdown, and `export_schema` bin). Mirrors `postgres_db` + `postgres_service` and `temporal_workflows` + `update_service` (`crates/AGENTS.md`) and keeps files well under the 500 LOC limit. Rejected Option B (single crate blends binary/CLI startup concerns with core testable library code).

#### `Decision 6.2` — Crate Stack & Deferred Growth Valkey Client (`redis 1.0+` vs. `fred`) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Approved Section 6.2 crate stack (`axum 0.8`, `async-graphql 7` + `async-graphql-axum 7`, `tower 0.5`, `tower-http 0.6`, `tower_governor 0.8`, `moka 0.12`, `hmac`/`sha2`, `imagesize`, `utoipa 5`, `tokio-util 0.7`, official first-party lockstep `opentelemetry-http 0.32`, plus existing pinned workspace deps — zero Redis, NATS, or Temporal SDK in Milestone 1). When shared Growth L2 Valkey is later plugged behind `CacheStore`, standardize on **Option A: `redis 1.0+` (`redis-rs` with `tokio-comp`, `connection-manager`)** with our own `#[tracing::instrument]` spans and cache metrics. Rejected Option B (`fred 10.1.0` — ~1.5+ years of single-maintainer inactivity).

#### `Decision 6.3` — Resilience Stack (Deadlines, 1-Retry Policy, Circuit Breakers & Graceful Shutdown) — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 6.3 resilience blueprint — hard `tokio::time::timeout` wrapping `.ready().await` + RPC per downstream budget, max-1-retry with 20–50 ms jitter strictly for idempotent reads on transient `UNAVAILABLE`/HTTP2 reset (never on timeouts or mutations), independent per-service circuit breakers (`PostgresService`, `VectorService`, `AgentService`, plus Growth L2 Valkey when enabled) failing fast in `< 1 ms` with automatic fallback, bounded `Semaphore(32)` for background `UpdateService.RequestRefresh` calls, HTTP/2 keepalive/gzip/mTLS channel hygiene, and the 5-step `CancellationToken` + `TaskTracker` graceful shutdown sequence. Expandable as downstream services come online.

#### `Decision 6.4` — `BackendSettings` Configuration & 4-Layer Testing Strategy — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 6.4 `BackendSettings` (ports `8000` public / `8007` internal SSR, `IMGPROXY_BASE_URL`/`IMGPROXY_KEY`/`IMGPROXY_SALT`, zero `REDIS_URL`/`NATS_URL`/`TEMPORAL_ADDRESS` in M1, configurable `tower_governor` RPS/burst & per-visitor refresh cooldown, canonical same-origin `BACKEND_ALLOWED_ORIGIN` + proxy/bot settings with zero `CorsLayer`, and temporary rollout feature flags deleted per Zero Legacy policy once downstream services ship) and Section 6.5 four-layer testing strategy following standard Cargo & Echora workspace conventions (`#[cfg(test)]` inline unit tests in `backend_core/src/`, library/GraphQL/mocked-gRPC/`moka`-concurrency tests in `crates/backend_core/tests/`, and Axum router `oneshot` tests in `crates/backend/tests/`). Phase 6 and the full Backend Service architectural specification are complete.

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
- **Cache absorption:** L1 `moka` (and Growth L2 Valkey / optional edge CDN later) absorb **~75–85%** of detail/browse/facet/schedule reads and **~60–70%** of hot-prefix typeahead reads before reaching `PostgresService`.
- **Month-1 Measurement Calibration (`Q-07`):** Within the first 30 days after launch, replace the provisional model above with live VictoriaMetrics measurements: actual average/peak RPS (`echora_backend_http_requests_total`), real operation shares (`echora_backend_graphql_operations_total` — detail vs. browse vs. typeahead vs. search), share of `anime(id)` requests resolving to `AnimeMoved` (sizing redirect caches & `307` traffic), L1 `moka` hit ratio (`echora_backend_cache_lookups_total`), and origin `PostgresService` / `VectorService` QPS & P99 latency (`echora_backend_downstream_rpc_duration_seconds`) — re-tuning breaker thresholds, `moka` byte budget, and §13.3 growth triggers from real numbers.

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
| **`crates/backend` (Rust + L1 `moka`)** | Stateless (`0` disk) | Byte-budgeted L1 `moka` (**`384 MiB` budget** covering the `~320 MB` hot catalogue, calibrated in staging) + negative cache (`10k` entries) + Rust RSS (`mimalloc`) → **pod memory limit `1 GiB` / replica** (`requests == limits`, `F-08`/`F-10`) | Launch: `2` replicas (HA, `1–2 vCPU` each); Growth: `2–4` replicas (`2 vCPU` each) |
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

#### `Decision 7.3` — GPU Compute Strategy, Zero GPU Sharing, Two-Mode AI Writing & `llm-d` Inference Routing — `[Decided]` → Option A (Zero GPUs at Launch When CPU Benchmark Passes + EU Hosted AI Trickle)

> **Decision (`[Decided]`):** Adopt **strict GPU isolation (never share a physical GPU between `vLLM` and `VectorService`)**: NVIDIA L4 (`l4-90`) and L40S (`l40s-90`) lack hardware MIG, so CUDA MPS / Time-Slicing offers zero memory or fault isolation (`R-10`).
> - **Launch (Milestones 1–2) `VectorService` (`Q-02`, `SDR-05`):** Optimize the CPU serving path first and decide whether search needs a dedicated **`l4-90`** (`CA$1.20/hr` / `CA$864/mo`) strictly via a **mandatory 3-part pre-launch staging benchmark on real OVHcloud CPU nodes** (never a dev laptop): (1) open-model **`>= 3.5 searches/s`** concurrent `BGE-M3` text search measured **end-to-end through `crates/backend`** gating on **`<= 300 ms` P50** + P99 (also picking the smallest fixed `prefetch_limit >= 100` that preserves `recall@100` vs. exact search; if CPU is close, try `SDR-04` Option B 100-ID `moka` cache first before buying a GPU!), (2) `OpenCLIP` image search (`200 ms` target; split outcome allowed), and (3) full `40,000`-work bulk re-embed wall time on CPU. Launch CPU nodes are sized independently without relying on GPU-node host RAM.
> - **Two-mode AI writing (`Q-03`, `F-13` — zero LLM GPU nodes & zero weekly resize/reaper automation at Launch!):**
>   - **Initial bulk fills** (40k anime, later episodes/characters): self-hosted (local or temporarily rented cloud GPU; **Scaleway Batches** `-50%` at `~€500–€550` for the works phase is also a documented option owned by `agent_service.md`). Exact model & quality/VRAM selection stays owned by `agent_service.md`.
>   - **Ongoing post-launch writes** (new anime, newly airing episodes, new characters): **EU pay-per-token open-weight API** (`qwen3.6-35b-a3b` on **OVHcloud AI Endpoints** [`fp4`, `CA$0.27/M` in / `CA$1.85/M` out, `400 RPM` limit + billing alert — no hard spend cap] OR **Scaleway Generative APIs** Paris [`€0.25/M` in / `€1.50/M` out, `-50%` Batches, `user_monthly_budget` in tokens per API key via Consumption Limits API] — `~CA$15–$25/mo` at dev prompt lengths, measured in staging, naming the chosen provider and its guardrail at deploy).
>   - **Model & quantization parity + switching rule:** Initial fill and post-launch trickle MUST use the **same model and quantization**, with judge agreement measured on the post-launch endpoint. Switching later between hosted inference and self-hosted `vLLM` requires a **provider config + model profile** (e.g., Scaleway `reasoning_effort: none` vs. `vLLM` `chat_template_kwargs: {"enable_thinking": false}`, verifying strict-tool checks with Pydantic re-validating every result) measured once on the target endpoint.
> - **Milestone 3 (`Discover` / `aiSearch`) & `llm-d`:** Decide the permanent online LLM runtime (dedicated `l40s-90`, smaller measured GPU, or EU serverless LLM API) when Milestone 3 ships or monthly hosted spend approaches dedicated GPU cost; activate **`llm-d` + Kubernetes Gateway API Inference Extension (`InferencePool` + Envoy `EPP`)** strictly once `vLLM` scales to `>= 2` dedicated GPU replicas. Phase 7 is complete.

### Study & Reference Links
- System Design Primer — [Back-of-the-envelope calculations](https://github.com/donnemartin/system-design-primer#use-back-of-the-envelope-calculations) · [Latency numbers every programmer should know](https://github.com/donnemartin/system-design-primer#latency-numbers-every-programmer-should-know) · [Cache](https://github.com/donnemartin/system-design-primer#cache)
- Qdrant — [Storage, Memory & Quantization](https://qdrant.tech/documentation/guides/quantization/)
- LLM Inference Routing — [llm-d](https://llm-d.ai/) · [Kubernetes Gateway API Inference Extension (GAIE)](https://gateway-api-inference-extension.sigs.k8s.io/)
- Internal — [Vector Service Capacity Plan](../vector_service_capacity_plan.md) · [PostgreSQL Service Benchmark Plan](../postgres_service_benchmark_plan.md)

---

## Phase 8 — Edge, DNS, CDN, Media/Image Delivery Pipeline & Load Balancing

**Status:** `[Decided]`

*Verification notes (Phase 8 research & repo audit):*
- **Internal repo audit:** Verified `Cargo.toml` already pins `object_store = 0.14` (enable `features = ["fs", "aws"]` for S3-compatible URLs across OVHcloud Object Storage, Cloudflare R2, and the local-dev S3-compatible store selected by `ECHO-180`; every service accesses object storage strictly through the S3 API; archived MinIO is removed everywhere).
- **External 2025–2026 verification:** Verified zero-egress image CDN pipelines (`OVHcloud Object Storage` private master bucket + self-hosted `imgproxy` (`libvips`, `IMGPROXY_ONLY_PRESETS=true`, `IMGPROXY_ALLOWED_SOURCES=s3://echora-media/masters/`, HMAC-signed semantic presets, comma-separated `IMGPROXY_KEY`/`IMGPROXY_SALT` rotation, `IMGPROXY_AUTO_AVIF`, `IMGPROXY_AUTO_WEBP`) + `BunnyCDN` edge with `Vary: Accept`), **Cloudflare CDN Service-Specific Terms** (**critical ToS catch:** Cloudflare restricts serving a disproportionate volume of images over its free CDN when originating from an *external* server like self-hosted `imgproxy` — the safe harbor applies only to Cloudflare-hosted origins like direct R2 Custom Domains, whereas **BunnyCDN** explicitly welcomes external image origins at `$0.01/GB` EU/NA!), **Cloudflare Free Cache Rules** (keeping `/graphql` and SSR HTML uncached at Launch, with `http.cookie contains "echora_session"` defense-in-depth bypass if edge caching ever activates), **Bunny Shield WAF & Edge Rules** (EU-headquartered, Basic tier `$0/mo` for 25M clean reqs/mo with DDoS/bad bots excluded, Advanced `$9.50/mo` for 50M clean reqs/mo), **Envoy Gateway API `BackendTrafficPolicy`** (`loadBalancer.type: LeastRequest`, `healthCheck.active` on internal `/health/upstream`, `healthCheck.passive` with `consecutive5XxErrors` / `consecutiveGatewayErrors` / `consecutiveLocalOriginFailures` / `maxEjectionPercent: 50`, and Envoy `50%` panic mode), HTTP/3 QUIC termination at edge, and the upstream keepalive golden rule (`proxy keepalive_timeout < Axum idle timeout`) preventing random `502 Bad Gateway` errors.

### 8.1 End-to-End Edge, API & Media Delivery Topology

```mermaid
flowchart LR
    User["User Browser<br/>(HTTP/3 QUIC, TLS 1.3)"]

    subgraph Edge["Global Edge Layer (Anycast DNS + WAF + AI Crawl Control + CDN)"]
        APICDN["Web / API Edge<br/>(echora.app — placeholder for final .com)<br/>• Cloudflare Free WAF, AOP (mTLS), AI Crawl Control<br/>• Browser Cache: Respect Existing Headers<br/>• Cache Bypass on /graphql, /api/v1/*, /auth/* & HTML"]
        MediaCDN["Media Edge<br/>(cdn.echora.app)<br/>• Immutable 1y Cache + Vary: Accept<br/>• Serves AVIF / WebP / JPEG"]
    end

    subgraph Origin["Origin Compute (European Cloud)"]
        Ingress["Public L7 Ingress (Envoy Gateway — LoadBalancer)<br/>• Verifies Cloudflare AOP client cert<br/>• Strips X-Echora-Client-IP & X-Is-Verified-Bot<br/>• LeastRequest + Active (/health/upstream) & Passive Checks<br/>• Upstream keepalive 50s (< Axum 65s)"]
        WebSSR["web (Hybrid SSR Server, 2 pods, M1 confirmed)<br/>• SSR: /anime/:id, /schedule, /anime p1<br/>• Calls Internal Envoy → BFF :8007"]
        InternalGW["Internal L7 Gateway (Envoy — ClusterIP, 2 pods)<br/>• Dedicated fleet (echora-serving-critical, PDB: 1)<br/>• Same LeastRequest + /health/upstream policy<br/>• Route timeout 4.5s (< web 5s), keepalive 50s"]
        BFF["crates/backend Replicas<br/>• :8000 Public (CF-Connecting-IP only)<br/>• :8007 Internal SSR (Internal Envoy pods only)"]
        ImgProxy["imgproxy (libvips)<br/>• Verifies HMAC signature<br/>• Resizes to preset (300x450, 600x900, ...)<br/>• Auto AVIF / WebP"]
    end

    R2[("Private OVHcloud S3 Master Bucket<br/>(echora-media — $0 Egress & $0 API Fees)<br/>masters/&lt;aa&gt;/&lt;sha256&gt;.&lt;ext&gt;<br/>Mirrored by update_service")]

    User -->|"echora.app HTML"| APICDN
    User -->|"echora.app /graphql, /api/v1/*, /auth/*"| APICDN
    User -->|"Images"| MediaCDN
    APICDN -->|"echora.app (/)"| Ingress --> WebSSR --> InternalGW -->|":8007 internal"| BFF
    APICDN -->|"echora.app (/graphql, /api/v1/*, /auth/*)"| Ingress -->|":8000 public"| BFF
    MediaCDN -->|"Cache miss (~2-5%)"| ImgProxy -->|"Private S3 API"| R2
```

### 8.2 Media, Image Mirroring Pipeline & Unified Object Store (`R-13`, `Q-06`)

Phase 7 proved images are **~20× more egress bandwidth** (`~600 GB/mo` Launch → `~6 TB/mo` Growth) than the entire GraphQL API, and external anime providers (MAL, AniList, Kitsu, AniDB) rate-limit, expire, or block hotlinking:

1. **Unified Object Store Contract (`Q-06` — Zero Archived MinIO):**
   - **Production primary:** **OVHcloud Object Storage** (`echora-seed`, `echora-models`, `echora-media`, `echora-tfstate` — verified **$0 API call, inbound, and outbound traffic fees**). *(Open region check: choose 1-AZ in the MKS cluster's region at `99.9%` SLA vs. 3-AZ in Paris at `99.99%` SLA once the MKS region is selected.)*
   - **Production off-provider DR:** **Cloudflare R2** holds strictly the off-provider 3-2-1 backups (`pg_dump` + `data/seed_cleaning/`).
   - **Local dev & cloud-fetch testing:** Development uses the S3-compatible store selected by **`ECHO-180`** (still open between SeaweedFS and Garage; archived MinIO removed everywhere; every service accesses object storage strictly through the S3 API), with `MEDIA_STORE_URL`, `SEED_STORE_URL`, and `IMGPROXY_S3_ENDPOINT` switchable via env vars to a dev Cloudflare R2 or OVHcloud bucket anytime with zero code changes.
2. **Mirroring Pipeline (`crates/update_service` + `PostgresService` + `VectorService` — `GAP-11`, Pass 2 `F-01`):**
   - **Zero-proto-change candidate ordering:** Leave `anime.proto`, `merge.proto`, and `postgres_service.proto` **100% untouched** for image candidates — remove the 3 alphabetical `sorted(anime.images.*)` lines in `libs/enrichment/src/enrichment/pipeline/anime_proto_mapper.py:635–637`, since `merge_images(ranked)` (`link_rules.py:96–115`) already emits `covers`, `posters`, and `banners` in exact deterministic provider-priority + page order. Add **only** `position smallint NOT NULL` (no `provider` column!) to `anime_image` in PostgreSQL; the table remains keyed by `(anime_id, image_type, source)` so reorders update `position` in place rather than delete+insert, and reads use `ORDER BY image_type, position`. Select the first **`1–2` non-failed URLs per category (`cover`, `poster`, `banner`) by `position`**, skipping `failed_permanent` rows and pacing downloads by URL hostname.
   - **Downloader activity (`crates/update_service`):** `mirror_entity_images` runs after `SaveAnime` commits (and later after episode/character saves) on dedicated **`image-fetch` Temporal task queue(s)** with polite per-host limits (never competing with provider metadata queues). Streams download → validates magic bytes + `imagesize` (`<= 25 MB`, `<= 8192×8192`) → computes SHA-256 → uploads via `object_store` (`aws` feature) to **`masters/<sha256[0..2]>/<sha256>.<ext>`** (extension strictly from magic bytes; immutable forever; **masters are never deleted at launch**, `~20–35 GB` across `40k` anime).
   - **Retries & lookup status:** `404`, `410`, non-image body, or over-limit images return a Temporal non-retryable failure → recorded as `failed_permanent` in `mirrored_image` (backed by lookup table `mirrored_image_status` covered by `check_postgres_schema.py`) and try the next candidate (unit-tested so wrapping never drops non-retryable). `5xx`, timeouts, and `429` retry via Temporal backoff; if retries exhaust, record **nothing permanent** so the next refresh retries cleanly. *(Open pre-launch check: test whether MAL, AniList, or Kitsu replace artwork at the same URL; only add conditional `ETag`/`Last-Modified` checks if one does.)*
   - **Storage, metadata boundary & `VectorService` unification (`F-07`):** `PostgresService` owns **`mirrored_image(source_url PK, sha256, ext, byte_size, width, height, status, mirrored_at)`** and `RecordMirroredImage` (bumping referring works' versions and writing `anime.updated` in the same transaction), and returns pure metadata **`MirroredImageRef { sha256, ext, width, height }`** on read RPCs (zero CDN hostnames, layout presets, or signing keys in `PostgresService`). `VectorService` drops `ImageDownloader` provider fetches and reads mirrored objects with **read-only** `echora-media` S3 credentials (`update_service` holds **read-write**; both in the secrets plan; cross-doc follow-up: redefine `image_embed_hash` over mirrored keys in `event_driven_architecture.md`).
   - **Launch readiness gate (no placeholders at launch):** All Milestone 1 anime with available cover URLs complete mirroring before launch (`AnimeCard.cover: MediaImage` stays nullable in GraphQL for ongoing edge cases; provider URLs never reach browsers).
3. **Self-Hosted `imgproxy` + Media CDN (`cdn.echora.app` — BunnyCDN, `F-07`):**
   - `crates/backend` owns URL construction & HMAC-SHA256 signing (`IMGPROXY_BASE_URL`, `IMGPROXY_KEY`, `IMGPROXY_SALT` in §6.4 `BackendSettings` and §10.3 secrets), resolving GraphQL `MediaImage { width, height, url(preset: ImagePreset!) }` cleanly for responsive `1x`/`2x` `srcset` and zero CLS.
   - `imgproxy` pulls `s3://echora-media/masters/<aa>/<sha256>.<ext>` via `IMGPROXY_USE_S3` + `IMGPROXY_S3_ENDPOINT`, hardened with **`IMGPROXY_ONLY_PRESETS=true`**, **`IMGPROXY_ALLOWED_SOURCES=s3://echora-media/masters/`** (trailing slash mandatory to prevent prefix bypass), explicit **`IMGPROXY_KEY` + `IMGPROXY_SALT`** (signing enabled, verified in §12.4 staging test rejecting `/unsafe/...` or bad signatures with `403`), semantic **`IMGPROXY_PRESETS`** (`card_cover_1x`, `card_cover_2x`, `detail_poster`, `banner`, `avatar` — freely tunable when frontend design lands without DB or master changes), and `IMGPROXY_AUTO_AVIF` / `IMGPROXY_AUTO_WEBP`.
   - **Zero-downtime key rotation:** Uses `imgproxy`'s native comma-separated `IMGPROXY_KEY=new,old` and `IMGPROXY_SALT=new,old` (deploy `imgproxy` with `new,old` → deploy `crates/backend` signing with `new` → remove `old` from `imgproxy` after CDN/client cache window).
   - BunnyCDN caches immutable 1-year `Vary: Accept` variants at `>95%` hit rate (`$0.01/GB`).

### 8.3 Hybrid SSR Rendering, Visitor Identity (`R-22`), Trusted Documents & Edge Hygiene

- **Hybrid SSR Rendering (`Q-02`, §3.1, `F-10`, `H-03`):** Public pages (`/anime/:id`, `/schedule`, first page of `/anime`; later episode/character/company pages) are server-rendered on demand by a stateless `web` Deployment (`2` pods, Golden Helm Chart) emitting real HTTP `307` (`AnimeMoved`, `< 30 d`, `Cache-Control: public, max-age=300`), `301`/`308` (`AnimeMoved`, `>= 30 d`, `Cache-Control: public, max-age=86400`), `404` (`EntityNotFound` — **and validating UUID path shape before calling `/graphql` so malformed URLs return `404` directly rather than `5xx`**), and `503` + `Retry-After` (backend errors) — always in **safe mode** (never varying by cookie, never placing an adult cover in `og:image`, and marking thin post-M1 Episode/Character pages without AI text `noindex`). Interactive tools (search, graph, compare, visual search, M4 sliders, M5 library, `viewerEntry` overlays) and the anonymous `localStorage` NSFW toggle run client-side.
- **Zero Edge Caching & Edge Zstandard Compression (`R-11`, `F-10`):** Leave both `POST /graphql` and SSR HTML uncached at Cloudflare at Launch (Cloudflare's default; Cloudflare Browser Cache TTL set to **"Respect Existing Headers"**), letting `crates/backend`'s `45 s` soft / `60 s` hard `moka` cache satisfy the `<= 60 s` end-to-end bar cleanly. `crates/backend` sends uncompressed responses (no `CompressionLayer` on `:8007` or `:8000`; OVHcloud→Cloudflare egress is included) so **Cloudflare Free compresses visitor traffic with Zstandard** automatically, paired with **1 Cloudflare Free Compression Rule** covering `application/graphql-response+json`. SSR HTML emits `Cache-Control: private, no-cache` (or `no-store` on error pages); any authenticated or `viewer*` response emits `Cache-Control: private, no-store` + `Vary: Cookie`.
- **Visitor Identity & Anti-Spoofing Chain (`R-22`, `F-04`):**
  1. **Cloudflare Zone-Level Custom Authenticated Origin Pulls (available on all plans including Free)** verified on Envoy's dedicated Cloudflare listener (`echora.app` — path-routing `/graphql`, `/api/v1/`, `/auth/` to `crates/backend:8000` and `/` to `web`, never exposing `/health/*` or `/metrics`; a separate `api.` host remains an additive future option if a non-browser client is ever built), pinned strictly to our own private **`echora-edge-aop-ca`** (never Cloudflare's shared Global CA, closing cross-tenant bypass!) with strict `HTTPRoute` `hostnames` matching so external callers cannot bypass Cloudflare or forge `CF-Connecting-IP`. *(Free staging fallback only: Global AOP + rotating `X-Origin-Verify` header accepting `new,old`.)* BunnyCDN (`cdn.echora.app`) uses a **separate Envoy listener** requiring no client cert and enforcing BunnyCDN's IP allowlist + rotating `X-Echora-CDN-Secret` (`new,old`).
  2. **Envoy strips `X-Echora-Client-IP` and `X-Is-Verified-Bot`** on every external request.
  3. **`crates/backend` exposes two distinct HTTP listeners (`R-22`, `SDR-02`, `SDR-15`):** public **`:8000`** (allow-listed strictly to the public Envoy Gateway; trusts **only** `CF-Connecting-IP`; enforces the same-origin `Origin` + `X-Echora-Client` CSRF guard, exempting `/auth/callback/*`) and internal SSR **`:8007`** (allow-listed strictly to the dedicated **Internal Envoy Gateway** `ClusterIP` fleet via `NetworkPolicy`, which in turn allows **only `web` pods**; trusts `X-Echora-Client-IP` and optional `X-Is-Verified-Bot` passed through from `web`; **omits** the browser `Origin`/`X-Echora-Client` guard and **rejects any request carrying a `Cookie` header with `400`** to enforce Anonymous SSR structurally).
- **Bot Control & AI Crawler Blocking:** Block AI crawlers strictly via `robots.txt` + **Cloudflare AI Crawl Control** (available on all plans including Free), while explicitly keeping search engines (`Googlebot`/`Bingbot`) and **link-preview fetchers (Discord, Slack, X, etc.)** allowed (verified in staging!). *(Open staging check: verify whether `to_string(cf.client.bot)` works in a Cloudflare Free Request Header Transform Rule for `X-Is-Verified-Bot`; nothing depends on it because refreshes require JS via `POST /api/v1/refresh-hint` and Free AI Crawl Control / Bot Fight Mode require no Transform Rule.)*

### 8.4 Load Balancing, Keepalive Hygiene & End-to-End Timeout Chaining

#### End-to-End Request Timeout & Keepalive Chain (Outer Strictly > Inner)

| Layer | Request Timeout | Idle Keepalive Timeout | Why This Exact Ordering Matters |
|---|---|---|---|
| **1. Global Edge / CDN (HTTP/3 QUIC)** | `30 s` | Edge managed | Terminates public TLS 1.3 & HTTP/3 QUIC (avoids origin proxy QUIC reload drops!) |
| **2. Public Origin L7 Ingress (`Envoy Gateway` `LoadBalancer`)** | `20 s` | **`50 s` *(strictly < Axum!)*** | **Golden Rule:** Proxy closes idle upstream sockets *before* Axum does, preventing race-condition `502 Bad Gateway` errors under load! |
| **2b. SSR Path (`web` → Internal `ClusterIP` Envoy → `:8007`, `SDR-02`)** | `web` fetch **`5 s`** > Internal Envoy `HTTPRoute` **`4.5 s`** | `web` **`30 s`** < Internal Envoy **`50 s`** < Axum **`65 s`** | Shrinks strictly inward so SSR never leaves work running after `web` gives up, while giving SSR the exact same `LeastRequest` + `/health/upstream` sick-pod protection as public `:8000` |
| **3. `crates/backend` (Axum Global `TimeoutLayer`)** | `15 s` *(public `:8000`; SSR `:8007` bounded tighter by Internal Envoy `4.5 s`)* | **`65 s`** | Clean JSON `504` ceiling above the longest public RPC (`aiSearch` `5 s`) |
| **4. Downstream Tonic Per-RPC Timeout** | `250 ms – 5,000 ms` *(M1 Postgres reads `<= 500 ms`; CPU Vector text `1,200 ms` provisional)* | HTTP/2 keepalive `30 s` | Cuts off slow services cleanly before outer ceilings (`grpc-timeout` cancels waiting SQLx `.acquire().await`) |
| **5. PostgreSQL Read Helper (`begin_timed_read_snapshot`, `SDR-10`, `SDR-16`)** | **`200 ms`** (detail/redirect/typeahead, calibrated in staging) / **`450 ms`** (browse/list/facets/schedule) / **`2,000 ms`** (M2 graph) | Managed by PgBouncer (`PgPoolOptions::acquire_timeout(2s)`) | `crates/postgres_db/src/lib.rs` adds `begin_timed_read_snapshot(pool, timeout)` wrapping existing `begin_read_snapshot` (`BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY` — every backend read RPC uses it; batch callers keep `begin_read_snapshot`) **before** executing `SELECT set_config('statement_timeout', '<n>ms', true)`. `postgres_db::Error` adds `is_statement_timeout()` (`57014`) and `is_pool_timeout()` (`PoolTimedOut`), mapped by `map_db_error` to **`DEADLINE_EXCEEDED`** and **`UNAVAILABLE`** (extending `map_db_error_maps_error_kinds_to_expected_grpc_codes`) so DB overload trips the BFF Core breaker. Guarded by a 4-assertion `#[sqlx::test]` on a **`max_connections(1)`** pool (clean start, `57014` on `pg_sleep`, `25006` on write, default `statement_timeout` after commit). |

- **Load-Balancing & Sick-Pod Ejection (`F-03`, `Q-12`, `SDR-02`, `SDR-03`):** Use **`Envoy Gateway` `BackendTrafficPolicy`** from Day 1 with **`loadBalancer.type: LeastRequest`** (never blind Round Robin — `/graphql` mixes `2 ms` typeahead queries with `2,000 ms` Knowledge Graph and `5,000 ms` `aiSearch` queries; note Envoy Gateway has no `PeakEWMA` load-balancer type). Run a **dedicated internal `ClusterIP` Envoy Gateway fleet** (`envoyService.type: ClusterIP`, never merged with the public `LoadBalancer` Gateway — `2` replicas, 1 per node, `PDB: minAvailable: 1`, `echora-serving-critical` with memory `requests == limits` counted in the surviving-node sum) for `web → :8007` using the **exact same `BackendTrafficPolicy`** as the public Gateway. Because GraphQL execution always returns **`HTTP 200 OK`** per the GraphQL-over-HTTP spec (nullable root fields still emit a non-null `data` object), Envoy steers traffic around a single sick `crates/backend` pod using:
  1. **Active Health Check (`spec.healthCheck.active` on both Public `:8000` and Internal `:8007` Envoy `BackendTrafficPolicy`):** Explicitly configured with `type: HTTP`, `http: { path: /health/upstream }`, **`interval: 3s`, `timeout: 1s`, `unhealthyThreshold: 2`, `healthyThreshold: 1`** (served on both `:8000` and `:8007`, NEVER exposed on the public `HTTPRoute`; K8s `readinessProbe` stays strictly local-only on `GET /health/ready` per `R-01`). `/health/upstream` stays strictly RPC-free: returns `503` purely from in-process state while the **Core `PostgresService` breaker** is `Open`, returning `200 OK` only once the pod's background `GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)` recovery probe succeeds and closes Core (zero visitor trial errors, with anti-flap `10 s → 60 s` probe backoff). During a *global* PostgreSQL outage (`0/2` healthy), Envoy's panic mode disregards health status and routes across all pods so `moka` stale-on-error stays live; §12.4 Test #1 explicitly verifies **no panic at `1/2` healthy** (lowering `spec.healthCheck.panicThreshold` below `50` on both fleets if staging panics at `1/2`, while keeping `0/2` in panic).
  2. **Passive Health Check (`healthCheck.passive`):** Exact Envoy Gateway fields `consecutive5XxErrors`, `consecutiveGatewayErrors`, `consecutiveLocalOriginFailures`, `interval`, `baseEjectionTime`, and **`maxEjectionPercent: 50`** (explicitly overriding Envoy's `10%` default) to catch connection-level and pre-GraphQL `5xx` faults.

### 8.5 Phase 8 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 8.1` — Media & Anime Image Delivery Pipeline — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — leave `anime.proto`, `merge.proto`, and `postgres_service.proto` untouched for image candidates (`F-01`); remove the 3 alphabetical `sorted()` lines in `anime_proto_mapper.py:635–637` (since `merge_images` already outputs provider-priority + page order) and store only `position smallint NOT NULL` on `anime_image` (PK `(anime_id, image_type, source)`, updated in place on reorder, read via `ORDER BY image_type, position`). Mirror the first `1–2` non-failed master images per category (`cover`, `poster`, `banner`) by `position` (paced by URL hostname) via `crates/update_service`'s `mirror_entity_images` Temporal activity (`GAP-11`, dedicated `image-fetch` queue) into private **OVHcloud Object Storage (`echora-media`**, `$0` API/traffic fees — final for production; local dev uses the S3-compatible store selected by `ECHO-180` via the S3 API only, with env-switchable R2/OVH endpoints for cloud testing and archived MinIO removed; Cloudflare R2 strictly for off-provider 3-2-1 backups) under immutable keys **`masters/<sha256[0..2]>/<sha256>.<ext>`** (never deleted at launch), recorded in `PostgresService`'s `mirrored_image` + `mirrored_image_status` table (`RecordMirroredImage` bumps work versions & emits `anime.updated`, feeding read-only `VectorService` OpenCLIP reads). `PostgresService` returns pure `MirroredImageRef { sha256, ext, width, height }`; `crates/backend` signs semantic `MediaImage { width, height, url(preset: ImagePreset!) }` URLs (`F-07`) fronted by self-hosted **`imgproxy`** (`IMGPROXY_ONLY_PRESETS=true`, `IMGPROXY_ALLOWED_SOURCES=s3://echora-media/masters/`, explicit `IMGPROXY_KEY`/`IMGPROXY_SALT` with comma-separated zero-downtime rotation, semantic presets `card_cover_1x`/`card_cover_2x`/`detail_poster`/`banner`/`avatar`, `AVIF`/`WebP`) and **BunnyCDN (`cdn.echora.app`)**. Milestone 1 launches with all available anime images mirrored (zero placeholders at launch; episodes/characters follow the same pipeline post-M1). Rejected Option B (hotlinking provider URLs) and Option C (managed image SaaS).

#### `Decision 8.2` — Edge CDN + Origin Ingress Stack (`echora.app` Same-Origin Path Routing + `cdn.echora.app`) — `[Decided]` → Option A (Hybrid)

> **Decision (`[Decided]`):** Adopt **Option A (Hybrid — Best-of-Both & Strictly ToS-Safe)** with **Same-Origin Path Routing (`SDR-01`)**: **Cloudflare Free** for DNS + unified Web/API hostname (`echora.app` as the placeholder for the final `.com` domain — WAF, DDoS, HTTP/3 QUIC termination at edge, AI Crawl Control, Zone-Level Custom Authenticated Origin Pulls, explicit cache bypass on `/graphql`, `/api/v1/*`, `/auth/*` and SSR HTML at Launch, Cloudflare Browser Cache TTL on *"Respect Existing Headers"*, and `http.cookie contains "echora_session"` defense-in-depth bypass for M5; a separate `api.` hostname remains an additive option only if a native mobile or third-party client is ever introduced), paired with **BunnyCDN** (EU-headquartered, Slovenia, `$0.01/GB` EU/NA → `~$6/mo` Launch, `~$60/mo` Growth) for `cdn.echora.app` fronting self-hosted `imgproxy` (staying 100% compliant with Cloudflare's CDN Service-Specific Terms, which restrict high-volume images from external origins, and keeping `__Host-echora_session` strictly isolated from BunnyCDN). At the Origin L7 Ingress, run **`Envoy Gateway`** (Kubernetes Gateway API with path-based `HTTPRoute` routing `/graphql`, `/api/v1/`, `/auth/` → `crates/backend:8000` and `/` → `web`, `BackendTrafficPolicy` `loadBalancer.type: LeastRequest`, active check on internal `/health/upstream`, and passive outlier detection) from Day 1 — chosen for native gRPC support, request-aware load balancing (`Decision 8.3`), and because community `ingress-nginx` was retired in March 2026 with no further security fixes *(Cloudflare already terminates HTTP/3 at the edge; Caddy is removed)*. Rejected Option B (all-Bunny.net edge; remains a clean fallback if full EU-only edge consolidation is ever required).

#### `Decision 8.3` — End-to-End Timeout Chain, Keepalive Hygiene & Origin Load Balancing — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 8.4 end-to-end nested timeout chain (`Cloudflare Edge 30 s > Origin Ingress 20 s > Axum 15 s > Tonic 250 ms–5 s > Postgres statement_timeout 200 ms–2 s`), the keepalive golden rule (`Origin Ingress 50 s < Axum 65 s` preventing race-condition `502 Bad Gateway` errors), and request-aware origin load balancing via **`Envoy Gateway` `BackendTrafficPolicy` (`loadBalancer.type: LeastRequest` + active check on internal `GET /health/upstream` + `50%` panic mode + passive `consecutive5XxErrors`/`consecutiveGatewayErrors`/`consecutiveLocalOriginFailures` with `maxEjectionPercent: 50`)** on Day-1 Kubernetes (`Decision 11.1`) — **never blind Round Robin** and **never Sticky Sessions**! Specifically for Milestone 5 **`UsersService`**, because user login sessions (`echora_session`) live in **shared OVHcloud Managed Valkey (`noeviction` + HA)** rather than pod RAM, every `crates/backend` and `users_service` replica is **100% stateless**: Alice's consecutive clicks can land safely on any healthy replica (zero logouts on pod restarts/deploys, zero power-user hotspotting), while `LeastRequest` balances `3 ms` watchlist checks against multi-second MAL XML imports, AI taste summaries, and Jev recommendations cleanly without needing Consistent Hashing. Phase 8 is complete.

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
- Verified **Cache Stampede Prevention** trade-offs between **Stale-While-Revalidate (SWR) + Redis Short Lease Lock (`SET NX PX`) + Downward-Only TTL Jitter (`-15%..0%`)** vs. **XFetch (Probabilistic Early Expiration, Vattani et al.)**.
- Verified **Rust Tower/Axum Priority Load Shedding & Adaptive Concurrency Limits** (Little's Law $L = \lambda \cdot W$, AIMD / TCP Vegas queue-delay control via `tower-resilience` / custom 3-tier priority bulkheads).
- Verified **Postgres ↔ NATS JetStream ↔ Qdrant Sync & Drift Reconciliation** (Transactional Outbox + `Nats-Msg-Id` deduplication + Pull consumers batching 50–100 updates + generous `AckWait` + DLQ stream + periodic cursor-based `updated_at`/checksum reconciliation scan).

### 9.1 Formal Consistency Matrix (CAP / PACELC per User Flow)

Instead of treating the whole system as "strongly consistent" or "eventually consistent," Echora assigns an explicit **PACELC** guarantee per user flow *(**P**artition: **A**vailability vs. **C**onsistency; **E**lse healthy: **L**atency vs. **C**onsistency)*:

| User Flow / Store | PACELC | Freshness / Guarantee | How It Works in Practice |
|---|---|---|---|
| **Catalogue Writes (`PostgresService` primary)** | **PC / EC** | Strong ACID consistency | Single authoritative source of truth for anime, characters, episodes, graph edges, and `anime_redirect`. |
| **Anonymous Public Catalogue Reads (Edge CDN → L1 `moka`)** | **PA / EL** | Eventual (`<= 60 s` end-to-end normal freshness; up to `1 h` bounded stale-on-error only if `PostgresService` fails) | Prioritizes sub-50 ms speed and uptime during brownouts; stale-on-error keeps `/anime/:id` and cached cards alive even if PostgreSQL briefly restarts. |
| **Semantic Search & Similarity (`Qdrant`)** | **PA / EL** | Eventual (seconds via `ANIME_EVENTS` outbox + periodic reconciliation) | BFF hydrates Qdrant IDs from Postgres/cache via `ListAnimeByIds`; if Qdrant returns a freshly merged/deleted ID, `ListAnimeByIds` omits it and BFF drops orphaned hits cleanly without failing the response (no batch redirect lookup). |
| **User Accounts, Auth & Watchlist Mutations (`UsersService` — M5)** | **PC / EC** + **RYOW** | **Strong Read-Your-Own-Writes (RYOW)** | **Stateless sessions in shared Redis** (any BFF replica authenticates Alice without sticky sessions!). Watchlist writes (`WATCHING → COMPLETED`, score edits, bulk chain adds) commit to `UsersService` primary; Alice's own subsequent reads **always see her latest write** (reads hit `UsersService` primary at Launch/Growth; once read replicas are added at Scale, set a short `15–30 s` per-user Redis `ryow:<user_id>` flag forcing primary reads right after any mutation!). `viewerEntry` is **never** placed in shared L1/L2 public caches. |
| **Personalized Recommendations & AI Taste Summary (M5)** | **PA / EL** | Eventual (recomputed asynchronously or on user trigger) | Slight lag after rating an anime is invisible; heavy `Jev` reranking / `vLLM` taste summary never blocks watchlist saves. |

### 9.2 Failure Mode & Effects Analysis (FMEA) Matrix

| Component | Failure Mode | Blast Radius | Detection Signal | Automated Mitigation / Degraded UX |
|---|---|---|---|---|
| **Catalogue PostgreSQL** | Down or slow (`> 2 s` lock/I/O) | Cache-miss catalogue reads, Graph, Browse | Tonic `DEADLINE_EXCEEDED`, PgBouncer queue depth, PG `statement_timeout` | Circuit breaker opens; L1 `moka` serves **Bounded Stale-on-Error** (up to `1 h` with `stale: true` log/metric); uncached requests fail fast (`503` / GraphQL `SERVICE_UNAVAILABLE`) without exhausting Axum sockets. |
| **Valkey L2 Cache *(Growth-only)* & M5 `auth_valkey`** | Crash, OOM eviction storm, or network blip | Growth L2 misses (not deployed in M1); M5 sessions | `redis 1.0+` `50 ms` timeout, `evicted_keys` spike | **Growth L2 catalogue cache (when enabled behind `CacheStore`):** fail-open to L1 `moka` + `PostgresService` (zero outage!). **M5 Auth Sessions (`users_service`):** isolated OVHcloud Managed Valkey (`noeviction` + HA) so cache evictions **never** randomly log users out; public reads continue as anonymous on outage (`R-02`). |
| **Qdrant (`VectorService`)** | Down, slow, or OOM | `search`, `similarAnime`, visual search, M5 vector candidates | Tonic `1,200 ms` CPU (`600 ms` GPU) text / `1,200 ms` visual timeouts, Qdrant circuit breaker | Core `/anime/:id`, `browseAnime`, `connections`, and watchlists stay **100% online**! `search` can optionally degrade to Postgres trigram `anime_search_name` typeahead; `similarAnime`/visual return clean `SERVICE_UNAVAILABLE`. |
| **`AgentService` / `vLLM` GPU** | Saturated queue, GPU OOM, or `vLLM` restart | `aiSearch`, M5 Jev rerank, M5 taste summary | `5,000 ms` timeout, `vLLM` queue depth, **Tier-3** bulkhead full | **Tier-3** load shedding sheds `aiSearch` cleanly first (`503` + `Retry-After`) while core site and Tier-2 vector search stay fast; M5 recommendations fall back to deterministic Qdrant RRF + user stats without Jev rerank. |
| **NATS JetStream** | Broker down or high consumer lag during bulk seed re-merge | Delayed Qdrant vector sync (zero impact on M1 `crates/backend`, which uses time-based TTL) | JetStream `num_pending` lag alert | BFF is unaffected; Qdrant pull consumers batch-drain once NATS recovers; two-way `ListEntityVersions` reconciler heals any missed events. |
| **Temporal (`update_service`)** | Queue backlog or server unavailable | On-demand `Refresh*Workflow` & M5 background MAL sync | `Semaphore(32)` wait / Tonic error | Background refresh triggers drop silently (non-blocking); user still receives current catalogue data immediately. |
| **`imgproxy` / S3-R2 Origin** | `imgproxy` crash or R2 transient `5xx` | Uncached thumbnail sizes (~2–5% miss rate) | `5xx` on `cdn.echora.app` origin pulls | BunnyCDN serves `95%+` cached covers unaffected + `stale-if-error`; frontend renders crisp fallback placeholder until `imgproxy` restarts. |
| **Single `crates/backend` Pod** | Grey failure (broken mTLS cert, poisoned Tonic channel, hung thread, or fast-failing errors) | 1 of N replicas | Envoy `healthCheck.active` (`GET /health/upstream` returning `503`), `healthCheck.passive` (`consecutive5XxErrors`/`consecutiveGatewayErrors`/`consecutiveLocalOriginFailures`, `maxEjectionPercent: 50`), and §12.3 single-replica divergence alert | Envoy immediately steers traffic off the sick pod onto healthy replicas without affecting Kubernetes local-only `/health/ready`; in a global DB outage, Envoy's `50%` panic mode routes to all pods so `moka` stale-on-error stays live. |
| **Users PostgreSQL (M5)** | Primary down or saturated | Login, watchlist reads/writes, imports *(plus catalogue if sharing physical PG cluster)* | `UsersService` circuit breaker | `users_service` runtime failures (`auth_valkey` blips, breaker open, app crashes) never affect public browsing (`R-02`; watchlist UI degrades cleanly to read-only notice). **Honest physical shared fate (`SDR-09`):** while `users_db` and `catalogue_db` share one OVHcloud Managed PG cluster at M5 launch, a physical cluster outage, failover, or disk-full event affects both databases until `users_db` graduates onto its own dedicated physical PG cluster at the §13.3 trigger (`> 50%` shared CPU or noisy-neighbor contention). |

### 9.3 Cross-Replica Cache Stampede Prevention, 10% Retry Budget & Priority Load Shedding

#### 1. Cache Stampede Prevention (Launch In-Pod → Growth Cross-Pod)
When a viral page (e.g., a newly aired episode or `animeFilterFacets`) expires while 500 concurrent requests hit `crates/backend` pods:
- **Layer 1 (Launch — In-Pod `moka` + Single-Flight Guard):** `moka` coalesces cold misses inside each pod, an explicit **per-key single-flight in-flight guard** coalesces concurrent refreshes past `fresh_until` (`Decision 3.2`), and every TTL applies **downward-only random jitter (`-15%..0%`)** so keys loaded during a bulk warm never expire in a synchronized wave while strictly honoring the `<= 60 s` freshness cap.
- **Layer 2 (Growth-Only — Once Shared L2 Valkey Is Plugged Behind `CacheStore` at `> 4` Replicas):** Combine **Stale-While-Revalidate (SWR)** (store `soft_ttl` inside the cached envelope while giving Valkey a longer `hard_ttl = 3× soft_ttl`) with a **Valkey Short Lease Lock (`SET lock:<key> <uuid> NX PX 3000`)**:
  - When `soft_ttl` passes, **only the 1 pod** that acquires the lease refreshes from `PostgresService` in the background; all other pods immediately return the still-valid soft-stale value (`~1 ms`, zero blocking, zero DB spike!).
  - On a **cold cache** (nothing in Valkey yet), the lease holder fetches while up to a small bounded waiter window retries Valkey after `50 ms` — preventing 4–20 pods from slamming Postgres simultaneously after a cache flush.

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
| **Tier 2 — Vector & Deep Graph (Shed SECOND)** | Qdrant / OpenCLIP / Heavy Graph *(no LLM GPU)* | Text `search`, `similarAnime`, `POST /api/v1/search/visual` *(guarded by a dedicated inner sub-bulkhead `BACKEND_VISUAL_SEARCH_MAX_INFLIGHT` calibrated from staging `pod_concurrency / backend_replicas`, acquired **before** the Tier 2 permit so shed visual requests never occupy a Tier 2 slot per `F-12`)*, Knowledge Graph `connections` | Shed if Qdrant or deep graph queues saturate without affecting Tier 1 core browsing or watchlists; OpenCLIP visual bursts shed cleanly before starving text search. |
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
   - During the brief window before Qdrant catches up to a delete/merge, `ListAnimeByIds` omits missing/merged IDs and `crates/backend` drops orphaned search hits cleanly without erroring the search result (no per-hit redirect lookup).

### 9.5 Phase 9 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 9.1` — Consistency (PACELC + M5 RYOW) & FMEA Degradation Matrix — `[Decided]`

> **Decision (`[Decided]`):** Locked the per-flow PACELC consistency contract (Section 9.1) — **PA/EL** (Availability + Latency first) for public catalogue reads & semantic search, paired with **PC/EC + Read-Your-Own-Writes (RYOW)** for Milestone 5 `UsersService` auth & watchlists (stateless sessions in an isolated `noeviction` Redis store so cache evictions never log users out, primary-direct writes, and RYOW primary reads/short session pinning once read replicas exist, never caching `viewerEntry` in shared L1/L2 caches) — and the Section 9.2 FMEA graceful-degradation matrix ensuring no optional dependency (`Qdrant`, `AgentService`/`vLLM`, `NATS`, `Temporal`, or `UsersService`) can take down core public anime browsing.

#### `Decision 9.2` — Cross-Replica Cache Stampede Prevention & Drift Reconciliation — `[Decided]` → Option A

> **Decision (`[Decided]`):** At Launch, `crates/backend` uses in-process `moka` (`fresh_until <= 60 s` end-to-end, `1 h` hard stale-on-error) protected by a **per-key single-flight in-flight guard** on the stale refresh path (with a concurrency unit test asserting `N` concurrent stale refreshes issue exactly 1 `PostgresService` call) plus downward-only `-15%..0%` TTL jitter — **zero Redis and zero NATS in M1 BFF**. If shared L2 Valkey is added later (`> 4` replicas / §13.3 trigger), pair it with a Redis short lease lock (`SET lock:<key> <uuid> NX PX 3000`, never locking Postgres rows), and if NATS invalidation is ever re-enabled later, enforce atomic version-checked fills (`R-07`). Align cross-store Postgres↔Qdrant drift handling 1:1 with **`postgres_service/src/outbox_relay.rs`** + **`event_driven_architecture.md`** + **two-way `ListEntityVersions` reconciliation (`ECHO-121`)** (re-indexing tombstones for visible works and deleting live points for invisible works regardless of matching versions).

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
- Verified **Secrets & Internal mTLS Stack (`R-06`):** Separated static/bootstrap secrets (`SOPS + age` zero-server GitOps encryption vs. `Infisical` / `OpenBao`) from internal service-to-service mTLS (**App-Native `cert-manager` Internal CA mTLS + Per-Method Rust Interceptor + standard `networking.k8s.io/v1` `NetworkPolicy`**, skipping Istio Ambient at launch because Istio `ztunnel` is L4-only and hides client certificates from `postgres_service`'s per-method interceptor unless an extra L7 Waypoint proxy is added, while OVHcloud Managed PostgreSQL sits outside the cluster and requires explicit `sslmode=verify-full` + pinned OVHcloud CA anyway).
- Verified **GDPR Article 17 Right-to-Erasure Across Backups (`Q-13`, `R-21`):** Confirmed UK ICO & EU DPA guidance accepts placing rolling DR-only backups **"beyond use"** until deterministic store-enforced expiry (`<= 30 days`) paired with an automated post-restore **erasure replay ledger** (classified accurately as minimal, purpose-limited pseudonymized personal data under GDPR Recital 26) verified in quarterly restore drills — avoiding the DEK key-backup paradox while keeping watchlists queryable in plain SQL.

### 10.1 Formal STRIDE Threat Model

| Threat Category | Concrete Attack on Echora | Defense-in-Depth Control |
|---|---|---|
| **S — Spoofing** | Attacker fakes `X-Forwarded-For` / `User-Agent: Googlebot` to dodge rate limits; OAuth login CSRF/state fixation; forged internal gRPC call | Origin ingress overwrites client IP headers (`BACKEND_TRUSTED_PROXY_CIDRS` only); Cloudflare verified `cf.client.bot`; §10.5 per-provider OAuth/OIDC matrix + `__Host-echora_oauth_tx` browser-binding cookie + atomic single-use `state` + `HttpOnly; Secure; SameSite=Lax` session cookie + `:8000` CSRF guard; private VPC + internal mTLS. |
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
   - **GraphQL Extraction Friction:** Introspection disabled in prod, opaque cursor pagination capped at `first <= 50` (no `OFFSET` scraping!), query depth/complexity caps, and **build-time Trusted Documents allowlisting enforced from Day 1 in production** (`Decision 3.1B` — rejecting any raw `query` string before execution).

### 10.3 Five-Layer Day-1 Security Architecture (Secrets, Origin Lockout, Datastore Auth, Containers & True mTLS)

Echora enforces **defense-in-depth from Day 1** across five layers (zero "add security later" shortcuts):

1. **Layer 1 — Edge → Origin Lockout (`F-04`, Prevents Direct-IP & Cross-Tenant Bypass):**
   - EU cloud firewall drops **100%** of public internet traffic to origin port `443` except **Cloudflare & BunnyCDN official IP ranges**.
   - **Cloudflare Zone-Level Custom Authenticated Origin Pulls (mTLS, available on Free):** Envoy's Cloudflare listener (`echora.app` — path-routing `/graphql`, `/api/v1/`, `/auth/` to `crates/backend:8000` and `/` to `web`) verifies client certs strictly against our private **`echora-edge-aop-ca`** (never Cloudflare's shared Global CA) with strict `HTTPRoute` `hostnames` matching. *(Free staging fallback only: Global AOP + rotating `X-Origin-Verify` header accepting `new,old`.)*
   - **BunnyCDN Media Origin (`cdn.echora.app`):** Separate Envoy listener (no client cert) enforcing BunnyCDN's IP allowlist + rotating `X-Echora-CDN-Secret` (`new,old`).
2. **Layer 2 — Private Network & Default-Deny Firewalling:**
   - Zero public IPs for all internal services (`postgres_service`, `vector_service`, `agent_service`, `enrichment_service`, `update_service`, `users_service`, Postgres, Qdrant, Redis, NATS, Temporal).
   - **Default-Deny Kubernetes `NetworkPolicy`:** All pod-to-pod traffic is blocked by default; only exact required edges are allowlisted (e.g., `crates/backend` → `postgres_service:8004`, never Postgres `:5432` directly).
3. **Layer 3 — Mandatory Least-Privilege Datastore Authentication & External TLS (Never Trust the Network Alone):**
   - **OVHcloud Managed PostgreSQL (Catalogue + M5 `users_db`) & Future Managed Valkey:** Hosted on private vRack subnet (`10.20.16.0/24`, OpenStack Security Group restricted strictly to MKS workers `10.20.0.0/20`). All clients connect with **`scram-sha-256`** isolated DB roles (app roles hold zero `DROP`/`ALTER` DDL privileges; only migration jobs hold DDL rights) and mandatory **`sslmode=verify-full`** verifying the pinned OVHcloud cluster CA (`sslrootcert`) — **never** OVHcloud's UI default `sslmode=require` (which does not verify server identity!).
   - **In-Cluster Datastores:** Protected by standard `networking.k8s.io/v1` `NetworkPolicy` (enforced by the cluster's CNI: Calico on MKS Free, Cilium on MKS Standard), per-service datastore auth, and TLS from `echora-internal-ca` where supported:
     - **NATS JetStream (`:4222`):** NKey/JWT accounts (`postgres_service` = publish-only on `ANIME_EVENTS`; `vector_service` = durable pull consumer only; `crates/backend` has zero NATS access in M1) + NATS TLS.
     - **Qdrant (`:6334`):** API key auth (separate read-only key for search replicas vs. read-write key for indexing replicas; `vector_service` only) + Qdrant TLS.
     - **Internal Cache Redis (`:6379`):** Scoped ACLs for `enrichment_service` (DB 0), `vector_service` (DB 1), and `agent_service` (DB 2) only; `crates/backend` has zero Redis credentials in M1.
     - **Temporal (`:7233`) & Temporal PG 16 (`:5432`):** Dedicated `echora-temporal-ca` frontend/internode mTLS (`requireClientAuth: true`, certs issued strictly to `update-service`, `agent-service`, and private `temporal-ui`) + isolated `scram-sha-256` role & TLS on Temporal PG 16.
4. **Layer 4 — Secrets Management, Container Hardening & Encryption at Rest:**
   - **Secrets, Dual-Recipient `age` Keys & Workload RBAC Isolation (`R-06`, `F-07`, `F-06`, `C-01`):** **`SOPS + age`** encrypted files in Git (upgradable to `Infisical`/`OpenBao` + ESO later), encrypted to **two post-quantum `age` public recipients** (`age1pq1...`; confirm the pinned `sops` version accepts `age1pq1...` at setup, and use `sops updatekeys` whenever a recipient is added/rotated): (1) the operator's working `age` key, and (2) a separate **offline/external recovery `age` key** stored outside both the workstation and OVHcloud (solo operator access, alongside the OpenTofu `pbkdf2` state encryption passphrase). Secrets include the shared **`IMGPROXY_KEY` + `IMGPROXY_SALT`** signing pair (mounted strictly into `crates/backend` and `imgproxy`, comma-separated `new,old` rotation) and **`BACKEND_REFRESH_HINT_SECRET`** (mounted strictly into `crates/backend` for stateless `refreshHintToken` HMAC-SHA256 signing/verification, comma-separated `new,old` rotation). **Every service runs under its own dedicated Kubernetes `ServiceAccount` matching its certificate SPIFFE URI SAN; zero workload `ServiceAccount`s in `echora-prod` hold `get`, `list`, or `watch` RBAC permissions on `Secret`s (only `cert-manager` and the reloader controller may read Secrets); each Deployment mounts only its own certificate Secret read-only — enforced by a CI Helm-manifest check!**
   - **Containers & Supply Chain:** Non-root (`USER 65532`), read-only root filesystem (`readOnlyRootFilesystem: true`), drop `ALL` Linux capabilities, minimal `distroless`/scratch images for Rust (no `bash`/`curl`), pinned lockfiles (`Cargo.lock`, `uv.lock`), and `Trivy` CVE scanning in CI.
   - **Encryption at Rest:** Encrypted EU cloud block volumes/backups (AES-256) + application-level AES-256-GCM encryption **strictly for M5 `user_oauth_links` access/refresh tokens** (one rotated application KEK — watchlists and scores stay plain queryable SQL per `Decision 10.3`).
5. **Layer 5 — App-Native Per-Service mTLS (`cert-manager` + `trust-manager` Internal CA) & Per-Method gRPC Authorization (`R-06`, `F-04`, No Istio at Launch):**
   - **Internal PKI, Staggered Leaf Renewal & Zero-Downtime CA Rotation:** `cert-manager` (deployed in Wave-0 alongside **`trust-manager`**) runs private internal root CAs (**`echora-internal-ca`** and **`echora-temporal-ca`**, `5–10 year` root lifetimes; CA Secrets live in `trust-manager`'s trust namespace and distribute combined `ca.crt` ConfigMap `Bundle`s into `echora-prod`). Leaf `Certificate` Secrets carry URI SAN **`spiffe://echora.internal/ns/echora-prod/sa/<service>`** and DNS SANs with **staggered per-service `duration` values (`672h` to `960h` in `48h` steps**, `renewBeforePercentage: 33`, canary alert `< 14 d`) so `Reloader` never rolling-restarts two heavy services in the same renewal window. Shared TLS loaders live once in **`crates/common`** (Rust `tonic`, setting `ClientTlsConfig::domain_name` for pod-IP headless connections) and once in **`libs/common`** (Python `grpc.aio`). Local dev (`ENVIRONMENT=development`) may run plaintext when TLS paths are unset; every non-development environment **fails fast at startup** if TLS certs/CA are missing. Because Python `grpcio` client channels (`ssl_channel_credentials`) and Tonic channels hold fixed certs for their lifetime, **one single rotation mechanism** covers leaf renewal across both languages: **automatic zero-downtime rolling restart on Secret update via Reloader** (`maxUnavailable: 0` + `preStop.sleep: 10s`), validated by a staging renewal test (§12.4). **Zero-downtime root CA rotation (`trust-manager` `Bundle`):** (1) **Trust** — add the incoming CA Secret alongside the current CA Secret in `Bundle.spec.sources` and roll workloads to trust both; (2) **Swap** — reissue leaf certs under the new CA **one service at a time (`cmctl renew`)** or in a quiet window so it never recreates a synchronized restart herd; (3) **Cleanup** — remove the old CA from `Bundle.spec.sources`.
   - **Per-Method Authorization on `PostgresService` (`postgres_integration_architecture_decision.md`):** A Tonic/Tower interceptor extracts the caller's DER cert via `request.peer_certs()`, parses the SPIFFE URI SAN (`x509-parser`), and checks `(caller, full_grpc_method_path)` against one static Rust allowlist (`Status::unauthenticated` on missing/invalid cert; `Status::permission_denied` + structured audit log on unlisted pair). **Bidirectional CI contract test** against the compiled `FileDescriptorSet` asserts: (a) every RPC method on `PostgresService` appears in the allowlist, (b) every allowlist entry names an existing RPC method (catching stale grants after renames), and (c) `backend` holds zero write/delete/admin RPCs (`backend` = read-only; `update-service` = refresh/writes/merges/deletes/`RecordMirroredImage`; `vector-service` = `GetAnime`/`GetEpisode`/`GetCharacter`/`ListEntityVersions`; `agent-service` = agent field/judgment RPCs + reads; `review-page` = review/approval/correction/feel-pass RPCs).
   - **All Other Internal gRPC Servers:** `vector_service:8001`, `enrichment_service:8002` (prerequisite: remove `RunPipeline` per `ECHO-123` before any shared deployment), `agent_service:8005`, `update_service:8006` (`sa/backend` only), and M5 `users_service:8008` (`sa/backend` only) require `echora-internal-ca` client certs and verify caller SPIFFE URI SANs against their allowed-caller lists. Defer a service mesh until service/language count makes shared TLS helpers harder to operate than a mesh control plane.

### 10.4 Privacy, Data Classification & Milestone 5 GDPR Right-to-Erasure (Article 17 — `Q-13`, `R-21`)

- **Data Classification:**
  - **Class 0 (Public Catalogue — Non-PII):** Anime, characters, episodes, studios, public ratings, Knowledge Graph, AI synopses/feel terms, and aggregate non-PII count tables (`character_view_total`, `character_daily_views`, `character_monthly_views`, and `anime_daily_activity` — zero `user_id`s; exempt from retroactive user erasure).
  - **Class 1 (Operational Metadata):** Hashed/truncated IP logs, OTLP traces (strictly scrubbed of cookies, emails, OAuth tokens, and raw query PII; max `<= 30 day` retention), and `catalogue_db`'s `UNLOGGED` `character_view_daily_dedupe(view_day, dedupe_hash)` keys (pseudonymous personal data kept **`<= 25 hours`** — deleted at `01:00 UTC` after each UTC day closes, `M-07` — zero raw IPs stored, excluded from WAL/PITR/standby replication and excluded from nightly R2 dumps via `--no-unlogged-table-data`; note that after a crash or failover the `UNLOGGED` table starts empty so a visitor can add `+1` once more that day).
  - **Class 2 (User Personal Data — Milestone 5 `UsersService`):** Verified email, OAuth provider user IDs & AES-256-GCM encrypted OAuth tokens, watchlists, scores, AI taste summary (stored as plain queryable SQL so statistics and recommendations work without per-user DEKs; zero passwords stored).
- **Account Deletion (`UserErasureWorkflow` via Temporal — Durable & Idempotent, Run by `users_service`):**
  1. **Immediate Auth Kill:** `users_service` revokes & unlinks all `auth_valkey` keys tied to both `user_id` (`user:<id>:*`, `session:*`) **and** canonical `email_hash` (via a per-`email_hash` tracking set — zero Valkey `SCAN` — deleting active OTP challenges, OAuth state, and short-lived per-email rate-limit/cooldown keys) so the user is logged out and wiped from `auth_valkey` across every replica in `< 1 s`.
  2. **Cancel Active User Jobs:** Cancel any running MAL import, provider sync, or taste-summary Temporal workflows for `user_id`.
  3. **Write-Ahead Erasure Replay Ledger (`F-12` — Written BEFORE Live Delete!):** Write the minimal, purpose-limited **erasure replay ledger** record (`erasure_id`, `user_id`, `erased_at`, `expires_at = erased_at + 35 days`) to an isolated encrypted store outside the `users_db` backup, auto-deleted by lifecycle at `expires_at`. Writing the ledger *before* live deletion closes the crash window where live deletion commits without a durable replay record (if the workflow crashes between Step 3 and Step 4, Temporal retries the delete, and any restore replay cleanly deletes the user anyway). **Alert if `UserErasureWorkflow` has not finished within `24 h`** so a stalled workflow never eats into the 35-day margin over 30-day backups! Under **GDPR Recital 26**, because `user_id` links to rows inside 30-day backups, this ledger is **minimal pseudonymized personal data** (never labeled "non-PII") — strictly purpose-limited to preventing account resurrection on restore and disclosed in the privacy notice and record of processing.
  4. **Hard-Delete Live Data:** Application-orchestrated cascade deleting all live `users_db` PostgreSQL rows (`users`, `user_oauth_links`, `user_watchlist_entry`, `user_taste_profile`, `custom_lists`, activity logs).
  5. **Historical Backups ("Beyond Use" + Store-Enforced Expiry + Mandatory Restore Order — `Decision 10.3`):**
     - Rolling backups (`14-day` OVHcloud Business PITR + `30-day` nightly `age`-encrypted `pg_dump` in Cloudflare R2) are locked strictly for disaster recovery ("beyond use") and expire deterministically via **R2 Object Lifecycle rules** (`30 days`). **Hard rule:** never apply a bucket lock / WORM retention longer than the erasure window on the `users_db` backup prefix or erasure-ledger bucket (WORM locks in §12.2 apply strictly to public catalogue seed releases in `echora-seed`).
     - **Mandatory Restore Order (Asserted in Quarterly Drills):** Restore `users_db` with `users_service` and all user-touching workers **stopped** (preventing restored accounts from emitting outbox events or starting jobs) → run `replay_erasure_ledger` → assert `0` resurrected rows for every active ledger ID → only then start `users_service` and enable traffic.
- **Per-Store User-Data Erasure & Retention Ceiling (Basis for Privacy Notice):**

| Store Holding User Data / `user_id` | Erasure Path or Store-Enforced Expiry | Max Retention After Deletion |
|---|---|---|
| **`users_db` (Live PostgreSQL)** | Immediate hard-delete cascade in `UserErasureWorkflow` (including `watchlist_merge_conflict_archive`, `user_watchlist_provider_state`, and `user_watchlist_removal` tombstones) | Immediate (`< 1 min`) |
| **`watchlist_merge_conflict_archive` (Displaced Merge/Sync Rows, `SDR-08`, `Q-14`, `M-04`)** | Immediate deletion in `UserErasureWorkflow` + scheduled automatic purge (indexed on `archived_at`; disclosed in privacy notice per GDPR Art. 5(1)(e); purge also runs in §12.2 Step 4 on `users_db` restore) | **`<= 90 days` + 1 purge interval** |
| **`user_watchlist_removal` (Anti-Resurrection Tombstones, `M-04`)** | Minimal `(user_id, anime_id, removed_at)` row only; immediate deletion in `UserErasureWorkflow`, and pruned automatically once no linked provider lists the entry on a full diff or all providers are unlinked | Until unlinked / pruned / account erasure |
| **`auth_valkey` (Sessions, OAuth State, OTP & Per-Email Cooldowns)** | Immediate revocation & direct unlink by `users_service` (both `user_id` and per-`email_hash` tracking set — zero `SCAN`) | Immediate (`< 1 s`) |
| **`users_db` Backups (OVH PITR + R2 Dumps)** | DR-only ("beyond use"); `14 d` PITR / `30 d` R2 lifecycle rule (no lock `> 30 d`); scrubbed by `replay_erasure_ledger` if restored | `<= 30 days` |
| **`character_view_daily_dedupe` (`UNLOGGED` in `catalogue_db`, Post-M1, `M-07`)** | Pseudonymous daily-salted keys (zero raw IPs); scheduled `01:00 UTC` `DELETE WHERE view_day < current_date`; excluded from WAL/PITR/standby and from R2 dumps (`--no-unlogged-table-data`) | `<= 25 hours` |
| **Logs & Traces (`Loki`, `Tempo`)** | PII-scrubbed at ingest; store-enforced retention cap | `<= 30 days` |
| **Temporal Workflow Histories** | `echora` namespace retention counted from workflow close | `7 days` after close |
| **NATS `NOTIFICATION_EVENTS`** | JetStream max-age retention | `3 days` |
| **Erasure Replay Ledger (Isolated S3/R2)** | Purpose-limited minimal personal data (Recital 26); lifecycle-deleted at `expires_at` | `35 days` (`30 d` backup + `5 d` margin) |

### 10.5 Authentication, Session Lifecycle & Multi-Provider OAuth Architecture

Following OWASP 2025–2026 Authentication & Session Management guidance, authentication lives natively inside **`users_service` (Rust)** rather than an external Java/Go IdP or per-MAU SaaS — keeping `$0` per-user auth cost, 100% EU data sovereignty, native integration with `UserErasureWorkflow` (`Decision 10.3`), and first-class support for MAL/AniList OAuth refresh-token storage:

1. **Opaque Session Cookies (Never JWTs in `localStorage`):**
   - Cookie name: **`__Host-echora_session`** (`__Host-` prefix enforces HTTPS `Secure`, `Path=/`, and forbids `Domain=` subdomain injection; paired with **`HttpOnly; SameSite=Lax`**; matches Cloudflare's `http.cookie contains "echora_session"` cache-bypass rule!).
   - Token format: **256-bit cryptographically random opaque token** (`32` bytes base64url); **only its SHA-256 hash** is stored in **`auth_valkey`** (`noeviction` + HA), so even a Valkey memory dump cannot hijack live sessions.
   - Lifecycle: Rotate session ID on every login/privilege change (stops session fixation), `7–14 day` idle timeout / `90 day` absolute ceiling, **`< 1 ms` instant revocation** on logout / GDPR erasure / provider unlink, plus **"Sign out all devices"** (`user:<id>:sessions` set).
2. **Passwordless Email Verification Codes (`Linear`-Style — Zero Passwords, `Q-16`, `Q-17`, `Q-18`, `SDR-18`, `SDR-19`) & Transactional Email:**
   - **No passwords or `Argon2id`:** Both email sign-up and sign-in use a single-use **6-digit numeric** verification code sent to the user's email; signing back in after logout uses a fresh email code. Because email ownership is verified before any account or session is created, unverified password accounts and password pre-hijacking cannot exist.
   - **OTP challenge storage, browser binding & anti-lockout cooldowns (owned by `users_service` in `auth_valkey`, `Q-17`, `SDR-19`):**
     - Generate CSPRNG **6-digit numeric** codes (`10 min` TTL, single-use, **purpose-bound** to `login`, `email_change_old`, or `email_change_new` so codes cannot be replayed across flows), stored in `auth_valkey` **only as a keyed HMAC-SHA256 digest** (key held in `users_service`'s secret store, never in `auth_valkey`, so a Valkey dump cannot be brute-forced offline).
     - **Browser-binding cookie (`__Host-echora_otp_tx`, `HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=600`):** Set on `POST /auth/email/start` and cleared on verify/lockout; challenges are keyed per `(email_hash, sha256(tx))` and tracked in a per-`email_hash` set for `O(1)` erasure. Requesting a new code cancels **only that browser's** prior challenge — a stranger typing the owner's email in another browser cannot cancel the owner's active code or burn its attempts. *(Trade-off recorded: the code must be entered in the same browser where it was requested; the code email explicitly says "Enter this code in the browser where you asked for it".)*
     - **Short progressive cooldowns (no 24-hour lockout):** Max **`5` wrong attempts** per challenge (invalidating that challenge immediately). Count both request limits (**`60 s`** resend cooldown + max **`3–5` requests per `15 min`** returning `429` + `Retry-After`) and repeated-failure cooldowns **per `email_hash`** (never per `tx`, since an attacker can drop the cookie), stacked with Turnstile and per-IP throttling (`30–60 min` IP challenge/block on cross-account abuse). After `3` consecutive failed/exhausted OTP challenges for an `email_hash`, apply a **progressive short cooldown (`15 min → 30 min → 60 min`, doubling up to a `< 24 h` cap finalized at M5 build time and resetting on successful sign-in)** and send at most one daily security notice (*"Someone is trying to sign in to your Echora account"*) after the first cooldown. *(Sustained-guessing reference at `10^6` space: `~0.24%/day` [`~58%/yr`] at `2,400` tries/day uncapped; `~0.13%/day` [`~37%/yr`] at a flat `15 min` cooldown; `~0.036%/day` [`~12%/yr`] at a `60 min` cap — accepted alongside the residual risk that a stranger can consume the `15 min` request budget on a new device.)* Consume codes atomically (`GETDEL` / Lua) and rotate `__Host-echora_session` on success.
   - **Canonicalization & anti-enumeration:** Return a generic *"If that email is valid, we sent a verification code"* response on `/auth/email/start`. Canonicalize emails strictly by **trim + lowercase only** (never strip dots or `+tags`, which are Gmail-specific) with `UNIQUE (lower(email))` in `users_db` and immutable UUIDv7 `user_id` as the account primary key.
   - **Email change & lost-mailbox recovery (`Q-18`):**
     - *Normal email change (authenticated user):* Require verifying **both** the current email (`email_change_old`) and the new email (`email_change_new`) with purpose-bound 6-digit codes, enforce `UNIQUE (lower(new_email))` (never auto-merge accounts), update `users.email` atomically, send a **security notice to the old email**, and **revoke all other active sessions** (rotating the current session).
     - *Lost / unreachable old mailbox ("dead email"):* If the user has a linked social login (**Google, Apple, or Discord**), allow self-serve email change only after a **fresh provider confirmation** — completing a `/auth/callback/<provider>` round trip for the same `(provider, external_user_id)` linked to `user_id` within the last **`5 min`**, stored single-use in `auth_valkey` keyed by the current session ID and consumed atomically on email change *(optionally passing Google `prompt=select_account` or Discord `prompt=consent` for a visible confirmation step; none of the three providers advertises `prompt=login` or `auth_time`, so this proves the **same browser** holds the victim's provider session — blocking a stolen `__Host-echora_session` cookie on another machine, while someone already sitting at an unlocked browser with an active provider session passes)* — followed by verifying `email_change_new`, enforcing `UNIQUE (lower(new_email))`, sending a security notice to the old email, and revoking all other sessions. If the user has **no linked social login**, there is no automated recovery (documented in settings/help, encouraging users to link a backup social login or future Passkey).
   - **Transactional delivery & NIST SP 800-63B accepted trade-off:** Send codes and link/unlink/email-change security alerts via an EU transactional email provider (e.g., Scaleway TEM / Brevo EU), registering Echora's outbound sender domain with **SPF + DKIM** in **Apple's Private Email Relay** settings before M5 launch so emails to Apple `is_private_email` users do not bounce (§12.4). Under NIST SP 800-63B §3.1.3.1, email-code login is an explicitly accepted UX trade-off: Echora account security equals the user's mailbox security, mitigated by security alert emails and code emails stating *"Echora will only ask for this code on echora.app — enter it in the browser where you asked for it"*, with optional future **Passkeys (`webauthn-rs`)** as the phishing-resistant upgrade path.
3. **Social Login & Multi-Provider Linking (`Q-15`, `Q-16`, `SDR-18` — Per-Provider OAuth/OIDC Matrix):**
   - **Day-1 social logins:** **Google, Apple, and Discord** ship on Day 1 of Milestone 5 accounts. Echora does **not** run its own OIDC *Provider* (Keycloak/Hydra), since there is no third-party "Sign in with Echora" or multi-product SSO requirement.
   - **Per-provider protocol matrix (checked against provider discovery docs & references — never assume uniform PKCE/`id_token` across providers):**

     | Provider | Role | Protocol | PKCE | `id_token` + `nonce` | Callback & Pre-Auth Cookie `SameSite` |
     |---|---|---|---|---|---|
     | **Google** | Social login | OIDC (`openidconnect`; scopes `openid email profile`) | `S256` | Yes | `GET` (`SameSite=Lax`) |
     | **Apple** | Social login | OIDC (`openidconnect`; scopes `name email`) | None advertised (`state`, `nonce`, signed `client_secret` JWT) | Yes | `POST` `form_post` (`SameSite=None; Secure`) |
     | **Discord** | Social login | **OAuth 2.0** (`oauth2`; scopes **`identify email`**, identity from `/users/@me` over access token) | `S256` | No | `GET` (`SameSite=Lax`) |
     | **MAL** | Account linking | OAuth 2.0 (`oauth2`) | **`plain` only** *(browser-binding cookie is essential)* | No | `GET` (`SameSite=Lax`) |
     | **AniList & Kitsu** | Account linking | **Open M5 build-time check** (grant types & PKCE verified before build; Echora **never** collects provider passwords — if no redirect flow exists, replacement [import vs. no linking] is an open M5 author decision) | Check at M5 build | No | Check at M5 build |

   - **Social Login Account Resolution & Collision Guard (`Q-16`, `SDR-18` Option A — Never Auto-Merge by Email):**
     1. Look up `(provider, external_user_id)` in `user_oauth_links`. If found → sign in directly to that `user_id`.
     2. Otherwise, **require a provider-verified email before querying `users_db` by email:** accept boolean `true` **or** string `"true"` for Google & Apple `email_verified` (Google's documented example sends `"true"` as a string; pin with a unit test and reject anything else) and boolean `true` for Discord `verified` (requires `identify email` scopes). If email is missing or unverified → reject before touching `users_db` (*"Please verify your email on `<provider>` first, or sign in with an email code"*).
     3. Query canonical `lower(email)` in `users_db`:
        - **No match:** Create the new `user_id` with that verified email and link `(provider, external_user_id)` in `user_oauth_links` by default *(Apple `is_private_email` relay addresses create a distinct account unless manually linked; email-code login works normally once the sender domain is registered with Apple)*.
        - **Match exists (`SDR-18` Option A):** **Never auto-merge.** Return a collision prompt explaining an account with that email already exists and offering a user-clicked **"Sign in with email code"** button (never auto-sending an email inside `/auth/callback/<provider>`), after which they can link the social provider in **Profile → Linked Accounts**. *(Showing "account already exists" here is safe against email enumeration **strictly because** Step 2 verified email ownership via the IdP first — never reorder Steps 2 and 3.)*
   - **Profile → Linked Accounts & Account-Takeover Guard:** Any already-authenticated user (`__Host-echora_session`) can link or unlink social login providers (**Google, Apple, Discord**) and anime-list providers (**MAL, AniList, Kitsu**) via `user_oauth_links` (`UNIQUE (provider, external_user_id)`, AES-256-GCM encrypted OAuth access/refresh tokens). Every account holds a verified email by construction, so email-code sign-in remains available even if all social providers are unlinked. Send an out-of-band security notification email to the user's primary email whenever a sign-in provider is linked or unlinked.
4. **CSRF, Ephemeral Pre-Auth Cookie (`__Host-echora_oauth_tx`), Sole `auth_valkey` Ownership & Outage Degradation (`R-21`, `SDR-01`, `Q-15`):**
   - **Non-callback endpoints (`POST /graphql`, `POST /api/v1/*`, and non-callback `/auth/*` routes such as email code request/verify, logout, linking initiation):** Enforce `SameSite=Lax` on `__Host-echora_session` + strict `Origin` header check matching the canonical site origin (`https://echora.app`) + custom request header **`X-Echora-Client`** (same-origin browser calls are never preflighted, while cross-origin pages cannot attach a custom header because the browser would preflight and no CORS policy allows it; `X-Requested-With` removed) + `Content-Type: application/json` on JSON routes.
   - **OAuth / OIDC callback routes (`/auth/callback/<provider>`) & `__Host-echora_oauth_tx` browser-binding flow:** Exempt from the `Origin` / `X-Echora-Client` / JSON rule (covering Apple's cross-site `form_post` `application/x-www-form-urlencoded` `POST` from `appleid.apple.com`). Because `users_service` is gRPC-only and stays the sole owner of `auth_valkey`:
     1. **`UsersService.StartAuth`** generates a 256-bit random browser-binding token `tx`, stores `SHA-256(tx)` alongside `(state, pkce_verifier?, nonce?, provider, mode, user_id?)` in `auth_valkey` (`600 s` TTL), and returns `(tx, authorization_url)`.
     2. **`crates/backend`** returns **`200 OK` JSON `{ "authorizationUrl": "..." }`** alongside **`Set-Cookie: __Host-echora_oauth_tx=<tx>; HttpOnly; Secure; Path=/; Max-Age=600`** (no `Domain=`; `SameSite=Lax` for `GET` callbacks, `SameSite=None` **strictly** for Apple `form_post`) — never a `302` on a `fetch()` route, which browsers fail when following cross-site — and the frontend navigates with `window.location.assign(authorizationUrl)`. *(Concurrent sign-ins in two tabs of the same browser overwrite this single cookie; the earlier callback fails safely with `"Sign-in expired, please try again"`.)*
     3. On `/auth/callback/<provider>`, **`crates/backend`** forwards `(cookie_tx, callback_params)` to **`UsersService.CompleteAuth`**, which enforces the two universal invariants (**atomic single-use `state` consumed via `GETDEL`** + **`SHA-256(cookie_tx)` match**) plus the provider's matrix checks above (PKCE / `id_token` + `nonce` / `/users/@me`), issuing `__Host-echora_session` on success. **`crates/backend` clears `__Host-echora_oauth_tx` (`Max-Age=0`) on every callback outcome.** *(Apple disallows `localhost` and IP redirect URIs, so local Sign in with Apple testing requires an HTTPS dev hostname.)*
   - **One-owner-per-store session validation:** **`users_service` alone reads and writes `auth_valkey`** (`crates/backend` never holds `auth_valkey` credentials or network access!). On authenticated M5 requests, `crates/backend` calls **`UsersService.ValidateSession`** over app-native `cert-manager` mTLS (`users_service:8008`, verified caller SAN `sa/backend`) with no local session cache by default (`< 1 ms` intra-VPC, preserving `< 1 s` instant logout/revocation).
   - **Graceful outage degradation (`R-02`):** If `UsersService.ValidateSession` fails or times out during a public catalogue request (`anime(id)`, `browseAnime`, `search`), `crates/backend` **continues as anonymous** — serving public catalogue data normally and returning personal fields (`viewer`, `viewerEntry`) as `null` with `errors[]` and `Cache-Control: no-store` so a `users_service` outage never takes down public discovery.

### 10.6 Phase 10 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 10.1` — STRIDE Threat Model, Upload Hardening & SEO-Safe Anti-Scraping — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 10.1 STRIDE controls (trusted proxy IP overwrite, §10.5 per-provider OAuth/OIDC matrix + `__Host-echora_oauth_tx` browser-binding cookie + atomic single-use `state`, HMAC-signed `imgproxy` URLs, log/trace PII scrubbing, and least-privilege BFF identities with zero direct Postgres credentials), Section 10.2 upload defenses (`5 MiB` body cap + `flate2::GzDecoder::take(25 MiB + 1)` + streaming `quick-xml` without DTD/entity expansion against Gzip/XXE/Billion-Laughs bombs on MAL `.xml.gz` imports; `5 MiB` + magic-byte + `imagesize` header pixel-bomb check on visual search), and SEO-safe anti-scraping (SSR HTML for public pages, Cloudflare AI Crawl Control + verified search-engine allowlist, prod introspection off, opaque cursor cap `first <= 50`, and Trusted Documents allowlist per `Decision 3.1B`).

#### `Decision 10.2` — Day-1 Five-Layer Security, Secrets Management & App-Native mTLS (`R-06`) — `[Decided]` → Option A (`cert-manager` Per-Service mTLS + Rust Per-Method Interceptor + Standard `NetworkPolicy`, No Istio at Launch)

> **Decision (`[Decided]`):** Adopt **Option A** — full **5-layer Day-1 Zero-Trust security** with zero service-mesh overhead at launch, aligned with `postgres_integration_architecture_decision.md`: (1) EU cloud firewall allowing only Cloudflare/BunnyCDN IPs + **Cloudflare Zone-Level Custom AOP (`echora-edge-aop-ca`, Free-tier supported; Free staging fallback: Global AOP + rotating `X-Origin-Verify`)** on the Cloudflare Envoy listener and a **separate BunnyCDN listener** (IP allowlist + rotating `X-Echora-CDN-Secret`), (2) zero public IPs + default-deny **standard `networking.k8s.io/v1` `NetworkPolicy`** (enforced by the cluster's CNI: Calico on MKS Free, Cilium on MKS Standard — zero CNI-specific CRDs), (3) mandatory per-service auth + TLS on every datastore (OVHcloud Managed PostgreSQL & M5 Valkey on private vRack with **`sslmode=verify-full`** + pinned OVHcloud CA; isolated `scram-sha-256` roles, NATS NKey/JWT, Qdrant RO/RW API keys, and dedicated **`echora-temporal-ca`** mTLS on Temporal `:7233` replacing Topic 5's unbacked JWT mapper), (4) **`SOPS + age`** encrypted GitOps secrets + strict workload RBAC isolation (**1 ServiceAccount per service, zero workload `Secret` `get`/`list`/`watch` RBAC, own cert Secret mounted only — CI-checked on Helm manifests**) + hardened non-root/read-only `distroless` containers + `Trivy` CI scanning, and (5) **app-native per-service mTLS via `cert-manager` + `trust-manager` (`echora-internal-ca` 5–10 yr root, `spiffe://echora.internal/ns/echora-prod/sa/<service>`, staggered leaf durations `672h`–`960h` in `48h` steps, `renewBeforePercentage: 33`, single Reloader rolling-restart rotation across Rust `crates/common` and Python `libs/common`, zero-downtime 3-phase `trust-manager` CA rotation using one-at-a-time `cmctl renew`, fail-closed outside `development`)** feeding `postgres_service`'s **bidirectional CI-tested per-method Rust interceptor** (and caller-SAN checks on all other gRPC servers; `RunPipeline` removed per `ECHO-123` before shared deploy). Rejected Option B (Istio Ambient + Waypoint L7 proxy adds mesh/waypoint ops & double-hop latency for ~7 services in 2 languages) and Option C (split read/write ports cannot cleanly isolate `agent_service`'s narrow write subset). Defer any service mesh until service/language count justifies it.

#### `Decision 10.3` — Milestone 5 GDPR Right-to-Erasure, Backup Handling & Session Ownership (`Q-13`, `R-21`) — `[Decided]` → Option A (Live Delete + "Beyond Use" Backups + Automated Replay Ledger)

> **Decision (`[Decided]`):** Adopt **Option A** — orchestrate GDPR Article 17 deletions via a durable, idempotent Temporal **`UserErasureWorkflow`** owned by `users_service` (immediate `< 1 s` `auth_valkey` session kill → cancel active user workflows → **write-ahead erasure replay ledger BEFORE live delete**, alerting if `UserErasureWorkflow` has not finished within `24 h` per `F-12` → hard-delete all live `users_db` rows), keep rolling backups strictly DR-only ("beyond use") with store-enforced deterministic expiry (`14 d` OVHcloud PITR; `30 d` R2 Object Lifecycle rule with no bucket lock outlasting the erasure window), and maintain the isolated **erasure replay ledger** (classified accurately under GDPR Recital 26 as minimal, purpose-limited pseudonymized personal data, auto-deleted at `35 days` and disclosed in the privacy notice) automatically replayed during every restore **with `users_service` and user workers stopped** and verified in quarterly restore drills. Encrypt **only OAuth access/refresh tokens** (`user_oauth_links`, AES-256-GCM with one rotated application KEK) so watchlists and scores remain plain queryable SQL. Enforce sole `auth_valkey` ownership in `users_service` (`crates/backend` validates sessions via `UsersService.ValidateSession` over mTLS, degrading gracefully to anonymous on outage per `R-02`). Rejected Option B (per-user DEK crypto-shredding introduces key-backup expiry traps, key-store fragility, and prevents SQL watchlist stats).

#### `Decision 10.4` — Authentication & Session Architecture — `[Decided]` → Option A (Built-In Rust Auth in `users_service`)

> **Decision (`[Decided]`):** Adopt **Option A** — implement passwordless authentication natively inside **`users_service` (Rust)** using **`Linear`-style single-use 6-digit email verification codes** (zero passwords / zero `Argon2id`; purpose-bound keyed HMAC-SHA256 stored in HA `auth_valkey` owned solely by `users_service`, `10 min` TTL, `__Host-echora_otp_tx` browser binding, short progressive per-`email_hash` cooldowns `15 → 30 → 60 min` with daily attack notice and no 24-hour lockout, both-email change codes or `5 min` fresh provider confirmation on lost mailbox, and EU transactional email with Apple Private Email Relay SPF/DKIM registration), Day-1 social login via the §10.5 per-provider matrix (**Google** & **Apple** `form_post` via OIDC `openidconnect`; **Discord** `identify email` via OAuth 2.0 `S256` + `/users/@me`) with **`SDR-18` Option A strict `(provider, external_user_id)` matching** (requiring verified provider email before lookup, never auto-merging by email, and supporting **Profile → Linked Accounts** for Google/Apple/Discord alongside MAL/AniList/Kitsu; **MAL** OAuth 2.0 `plain` PKCE; **AniList/Kitsu** grant types checked at M5 build time, never collecting provider passwords; no self-hosted OIDC *Provider* needed), **OWASP `__Host-echora_session`** `HttpOnly; Secure; SameSite=Lax` opaque session cookies + ephemeral **`__Host-echora_oauth_tx`** browser-binding pre-auth cookie (set on `200` JSON `{ authorizationUrl }` and cleared on callback by `crates/backend`, SHA-256-hashed with atomic `GETDEL` `state` in `auth_valkey`), same-origin CSRF `Origin` + `X-Echora-Client` checks on `:8000`, and optional future Passkeys (`webauthn-rs`). Rejected Option B (`Ory Kratos` extra Go IdP/schema sync overhead) and Option C (`Clerk` US residency + steep per-MAU cost while still requiring custom MAL/AniList OAuth linking). Phase 10 is complete.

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

Running **one lean Managed Kubernetes cluster (`OVHcloud MKS` Free 1-AZ control plane, `€0/mo`, `99.5%` control-plane SLO — not SLA)** from Day 1 fits Echora's multi-node launch footprint (`2 × b3-32` CPU nodes with `PriorityClass` tiers, zero GPUs when CPU search clears staging, cross-host rolling deploys, managed LB, and SSR web server) without Docker Compose's single-host ceiling, while pruning Day-1 complexity (no permanent second staging cluster, no Istio mesh at launch per `Decision 10.2`, no KEDA, no Chaos Mesh, no BFF L2 Valkey, no weekly GPU node-pool resize automation, and 1 NATS server). All network isolation uses **standard Kubernetes `NetworkPolicy` only** (zero Calico CRDs) so manifests run unchanged on either MKS Free (`Canal`: Flannel + Calico) or MKS Standard (`Cilium` eBPF).

- **OVHcloud MKS Plan & Region Choice (`Q-07`, `F-08` — Region TBD, START Credits Pending):**
  - **Free plan (`€0/mo`, `99.5%` SLO, Canal/Calico):** Available in `GRA`, `SBG`, `DE1`, `UK1`, `WAW1`. Both minor upgrades and security patches use **in-place node reinstalls** (defaulting to `"Maximum security"` which reinstalls nodes whenever OVHcloud ships patches — configure the security update policy intentionally!).
  - **Standard plan (`CA$0.15/hr ≈ CA$110/mo`, `99.9%` SLA on 1-AZ, Cilium eBPF):** Available in `EU-WEST-RBX` (1-AZ), `EU-WEST-PAR` (3-AZ), and `EU-SOUTH-MIL` (3-AZ). Adds a temporary rolling **surge node during upgrades** (cheaper than a permanent 3rd `b3-32` at `CA$239/mo`, though an outright node crash still leaves 1 node). Recorded cleanly for when the region is picked.
- **`2 × b3-32` `PriorityClass` Upgrade Behavior & Documented Launch Risks (`F-08`):**
  1. **Control-plane `99.5%` SLO (Free):** Running pods continue serving traffic during an MKS control-plane blip; only scheduling, scaling, and deploys pause.
  2. **Explicit `PriorityClass` tiers (`requests == limits` on serving memory):** **`echora-serving-critical`** (`Envoy`, `web`, `backend`, `postgres_service`, `imgproxy`, `Qdrant`, `vector_service [search]` ≈ `~17–22 GB`, fitting cleanly on 1 surviving `b3-32` node's `~28–29 GB` allocatable) preempts **`echora-background-normal`** (`enrichment`, `update_service`, `vector_service [indexing]`, `agent_service`, `Temporal` + in-cluster PG 16, `NATS`, `review_page`, and full `VictoriaMetrics + Loki + Tempo + Grafana + OTel Collector` observability under strict limits) during a 5–10 min in-place upgrade or node failure.
  3. **Honest upgrade availability:** **Browsing and detail pages stay up** (`2` replicas each of `web`, `backend`, `postgres_service`, `imgproxy` + external Managed PG). **Search and similar-anime go down briefly once per upgrade** while single-replica `Qdrant` + `vector_service [search]` move, detach/reattach PVC (~5–6 min on ungraceful node death), pull images on a freshly reinstalled node, and load `Float16` vectors into RAM (measured in staging; covered by the Tier 2 search SLO).
  4. **Kubernetes version upgrades:** Even on managed MKS, minor Kubernetes upgrades happen several times a year and must be budgeted in solo-ops time.

```mermaid
flowchart TB
    Edge["Cloudflare (Web/API, Zstd + Zone Custom AOP) + BunnyCDN (Media)"]

    subgraph Cluster["EU Kubernetes Cluster (App-Native cert-manager + trust-manager mTLS + Standard NetworkPolicy)"]
        GW["Public Envoy Gateway (LoadBalancer)<br/>LeastRequest + Active (/health/upstream) & Passive"]
        IntGW["Internal Envoy Gateway (ClusterIP, 2 pods, serving-critical)<br/>Same LeastRequest + /health/upstream policy for web SSR"]

        subgraph Stateless["CPU Worker Pool (2× b3-32 Launch w/ PriorityClass → 3× b3-32 Growth)"]
            Web["web SSR Server (2→N pods, serving-critical)<br/>Golden Helm Chart"]
            BFF["crates/backend (2→N pods, 1 GiB / 384 MiB moka, serving-critical)<br/>:8000 public, :8007 SSR, distroless"]
            PGSvc["postgres_service (2→N pods, serving-critical)"]
            VecSearch["vector_service [search role] (serving-critical)<br/>(CPU if OVH staging benchmark <= 300 ms P50)"]
            VecIdx["vector_service [indexing role] (background-normal)<br/>(1 pod CPU trickle, no KEDA)"]
            Agent["agent_service (background-normal)<br/>(M1-M2 EU pay-per-token open-weight API)"]
            Enrich["enrichment_service (replicas: 1, strategy: Recreate)<br/>(background-normal; split fetch/merge later)"]
            Review["review_page (ClusterIP-only, mTLS, M1 prereq)<br/>(background-normal)"]
            ImgP["imgproxy (2→N pods, serving-critical)"]
            Update["update_service (1 pod launch, :8006, background-normal)"]
            Temporal["Temporal Server (1 pod, :7233, background-normal)"]
            Users["users_service (M5, isolated)"]
        end

        subgraph GPU["Optional / Future Isolated GPU Pools (Zero GPUs at Launch When CPU Clears Benchmark)"]
            SearchGPU["Optional Search GPU (l4-90)<br/>vector_service [search] ONLY if CPU benchmark misses"]
            OnlineLLM["Milestone 3+ Online LLM Pool (l40s-90)<br/>1→2+ behind llm-d when hosted spend or M3 volume warrants"]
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

    Edge --> GW --> Web --> IntGW -->|":8007"| BFF
    GW -->|":8000"| BFF
    Edge -->|"cdn.echora.app"| ImgP
    BFF --> PGSvc & VecSearch & Update & Agent & Users
    Update & Agent --> Temporal
    Temporal --> PGTemporal
    Agent -.->|"M3+ if self-hosted"| OnlineLLM
    PGSvc --> PGCat & NATS
    Users --> PGUsers & RedisAuth
    VecSearch & VecIdx --> Qdrant
    SearchGPU -.->|"if enabled"| Qdrant
```

#### Internal Port & `NetworkPolicy` Caller Allow-List (`echora-prod` — Paired with App-Native mTLS per `Decision 10.2`)

| Target Service | Internal Port | Allowed Caller(s) Only (Standard `NetworkPolicy`) | Notes / mTLS & Authz |
|---|---|---|---|
| **`web` (SSR Frontend)** | `:3000` | `envoy-gateway` | Public `echora.app` HTML |
| **`crates/backend` (Public API)** | `:8000` | `envoy-gateway` | Trusts `CF-Connecting-IP` only (verified via Cloudflare AOP) |
| **`internal-envoy-gateway` (ClusterIP)** | `:8007` | `web` pods **only** | Dedicated internal Envoy fleet (`2` pods, `echora-serving-critical`, `PDB: 1`); passes through `X-Echora-Client-IP` + `X-Is-Verified-Bot` (`SDR-02`) |
| **`crates/backend` (Internal SSR)** | `:8007` | `internal-envoy-gateway` pods **only** | Trusts `X-Echora-Client-IP` + optional `X-Is-Verified-Bot` from Internal Envoy (`R-22`, `SDR-02`) |
| **`imgproxy`** | `:8080` | `envoy-gateway` (`cdn.echora.app` origin pull) | HMAC-signed presets only |
| **`postgres_service`** | `:8004` | `crates/backend`, `update_service`, `vector_service`, `agent_service`, `review_page`, `users_service` *(M5 read-only: `ListAnimeByIds`, `GetAnimeRedirect`, `FindEntitiesByPages`)* | `echora-internal-ca` mTLS + CI-tested per-method SPIFFE SAN interceptor (`R-06`, `SDR-08`) |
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
| **`searxng` / `vllm`** | `:8080` / `:8000` | `agent_service` **only** | `vllm` optional in M3+ if self-hosted; EU pay-per-token API at Launch |
| **`review_page` / `Grafana` / `Temporal UI`** | `ClusterIP` | `kubectl port-forward` / VPN **only** | Zero Envoy public route |

### 11.2 Stateless vs. Stateful Scaling Architecture (Launch → Growth → Scale)

| Component | Launch (`1k–10k DAU`) | Growth (`100k DAU`) | Scale (`1M DAU`) |
|---|---|---|---|
| **`crates/backend`, `postgres_service`, `imgproxy`** | `2` pods each (HA, `PodDisruptionBudget: minAvailable: 1`) | **HPA** (`2→8` pods) scaling on CPU (`65%`) + in-flight request count | Multi-AZ HPA (`6→25` pods) |
| **Catalogue PostgreSQL *(19 if `STABLE` on OVHcloud pre-fill; else 18)*** | **1 Primary + 1 Hot Standby** (`PgBouncer` transaction mode, `sslmode=verify-full` + OVH CA; confirm `SHOW lc_ctype` is UTF-8/ICU at provisioning); L1 `moka` absorbs hot reads. *(Pre-fill version gate `SDR-06`, `Q-05` — supersedes earlier PG 18 CI job: dev & CI stay on `postgres:19` with a strict contributor guardrail **not to introduce new PG 19-only syntax** in Milestone 1 migrations/queries until the gate clears. **Before creating the pre-production fill database** [so pre-prod and prod share one major version and zero `19 → 18` `pg_dump` ever occurs], run two checks: (1) OVHcloud `GET /cloud/project/{serviceName}/database/availability` for `engine=POSTGRESQL` in the chosen region/plan must show version `19` with `lifecycle.status = STABLE` [`BETA` does not pass], and (2) verify every migration extension [currently `pg_trgm`] on OVHcloud's extensions page or `pg_available_extensions` on a throwaway Discovery instance. If either check fails, rewrite `upsert_company_by_xref`'s `ON CONFLICT ... DO SELECT` in `crates/postgres_db/src/anime_relations.rs` as `ON CONFLICT DO NOTHING` + `SELECT` [plus any slipped PG 19 syntax], switch Compose & CI to `postgres:18`, and pass the full `#[sqlx::test]` suite before creating the pre-prod DB!)* | **Read-Replica Rule (`R-08` — written into `postgres_service.proto` now):** `GetAnime`, `GetAnimeDetail`, `GetEpisode`, `GetCharacter`, `GetAnimeRedirect`, `ListEntityVersions`, and all writes/outbox stay **primary-only (`-rw`)** forever; browse, list (`ListAnimeByIds`, etc.), facet, typeahead, and graph reads may route to streaming `-ro` read replicas **with automatic fallback to primary whenever replay lag exceeds `10 s`**! | Vertical primary NVMe + `2–3` streaming read replicas (same `10 s` lag fallback) |
| **Users PostgreSQL (M5)** | Separate logical **`users_db`** on the same OVHcloud Managed PG cluster (isolated role, migrations & PgBouncer pool, `sslmode=verify-full`, `CA$0` extra!) | Graduate `users_db` to its own dedicated physical OVHcloud PG cluster once shared CPU `> 50%` (primary-direct writes + RYOW reads) | Declarative hash partitioning on `user_watchlist_entry(user_id)` + read replicas |
| **Qdrant (`Float16` in RAM)** | `1` node (`~8–10 GB` RAM, Collection Aliases active from Day 1) | **2-node HA** (`replication_factor: 2`, `16 GB` RAM/node) — zero downtime on node upgrades! | Horizontal sharding (`2–4` shards × RF 2) |
| **Valkey (Redis-Compatible)** | **BFF L2 Cache:** **None at Launch** (`crates/backend` uses byte-budgeted `384 MiB` L1 `moka` in a `1 GiB` pod only; zero Redis config in M1)<br/>**M5 Auth/Sessions:** OVHcloud Managed Valkey **HA (Primary + Replica, `noeviction`)** when M5 launches | **BFF L2 Cache:** Add in-cluster Valkey Sentinel HA (`1P + 1–2R`) only when replicas pass `~4` or PG CPU hits §13.3 trigger<br/>**M5 Auth:** OVHcloud Managed Valkey HA | **L2 Cache:** Valkey Cluster (`3P + 3R`)<br/>**M5 Auth:** Managed Valkey Cluster |
| **NATS JetStream (`ANIME_EVENTS`)** | **`1` NATS JetStream pod with persistent volume (`NATS_STREAM_REPLICAS=1`)** *(honest for 2 CPU nodes — putting 3 Raft voters on 2 nodes breaks quorum on 1 node loss; zero data loss on restart because Postgres `outbox` holds unsent rows!)* | **3-node JetStream cluster (`R3` file storage)** once `>= 3` independent CPU nodes exist across AZs | 3–5 node R3 cluster |
| **Temporal Server & Temporal PostgreSQL 16 (`R-20`)** | **`1` Temporal Server pod (`:7233`) + `1` dedicated in-cluster PostgreSQL 16 StatefulSet** (`temporal` + `temporal_visibility`, `40–50 GiB` PVC, `2–4 GB` RAM, **`numHistoryShards = 512`** fixed at init, `7-day` retention, tuned aggressive autovacuum; strictly separate from Catalogue PG). Runs **PostgreSQL 16** (newest version actively tested by Temporal: `13.18–16.6`); upgrade major PG version only when Temporal lists it as tested. Size Temporal Server RAM limit from the §12.4 staging run. | Migrate to **OVHcloud Managed PostgreSQL Essential `db1-4` (PG 16, `~CA$87/mo`)** if in-cluster DB upkeep becomes noisy, or Business HA if lossless timers become required | Split Frontend/History/Matching services + Managed HA PG (or OpenSearch visibility if list volume demands it) |
| **GPU Pools, `VectorService` & AI Writing (`R-10`, `Q-02`, `Q-03`, `F-13`, Zero Sharing)** | **Zero GPU sharing (`l4-90`/`l40s-90` lack MIG) & zero GPUs at Launch when CPU search passes:**<br/>• **`VectorService` (`search` + `indexing`, `Q-02`):** Optimize CPU serving first and run the **3-part pre-launch staging benchmark** strictly on real OVHcloud CPU nodes vs. `1× l4-90` (`CA$1.20/hr`, `CA$864/mo`): `BGE-M3` text (accepting **`<= 300 ms` P50** on CPU at Launch), `OpenCLIP` image (`200 ms` target; split outcome allowed), and full `40k`-work bulk re-embed on CPU. Launch CPU pool (`2 × b3-32`) is sized independently. **`vector_service [indexing]`** runs as `1` lightweight CPU pod (**no KEDA at launch**).<br/>• **Two-Mode AI Writing & Staged First Fill (`Q-03`, `F-13`, `C-02`):** Initial bulk fills (40k anime, later episodes/characters) run self-hosted (local or temporarily rented cloud GPU; **Scaleway Batches** `-50%` at `~€500–€550` for works is also a documented option owned by `agent_service.md`). Ongoing post-launch writes (new anime, newly airing episodes, new characters) use an **EU pay-per-token open-weight API** (`qwen3.6-35b-a3b` on OVHcloud AI Endpoints [`fp4`, `CA$0.27/M` in / `CA$1.85/M` out, `400 RPM` + billing alert] OR Scaleway Paris [`€0.25/M` in / `€1.50/M` out, token `user_monthly_budget`]; `~CA$15–$25/mo`, zero weekly GPU resize/reaper automation!). Initial fill and ongoing trickle MUST use the **same model & quantization** with judge agreement measured on the post-launch endpoint. **Never start the 38k bulk fill at `100%` review** (which would queue ~228k items): follow the §12.4 3-stage calibration → `1%` standing-floor bulk fill gate before Milestone 1 launch. Switching to self-hosted `vLLM` later is a **provider setting + model profile** measured once.<br/>• **`enrichment_service` (`Q-09`) & `review_page` (`Q-10`):** `enrichment_service` runs strictly at **`replicas: 1` with `strategy: Recreate`** (never HPA'd; split `ENRICHMENT_FETCH_SERVICE_ADDRESS` vs. scaled `ENRICHMENT_MERGE_SERVICE_ADDRESS` only when merge load warrants it). `review_page` (`P-ECHO-15` PostgreSQL `approval_request` + `DecideApproval`) is a **Milestone 1 launch prerequisite**, running both pre-production for the initial fill and in production (`ClusterIP`-only behind mTLS) from day one for post-launch trickle review. | **Milestone 3+ (`Discover` / `aiSearch`):** Decide permanent online LLM runtime (**dedicated `1–2× l40s-90`** behind **`llm-d` + GAIE** once `>= 2` vLLM GPUs, or EU serverless LLM API), kept 100% separate from `vector_service [search]` compute! | Autoscale dedicated `vLLM` GPU pool behind `llm-d` + isolated `VectorService` pool |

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
- Deployment strategy: `RollingUpdate` with **`maxSurge: 1`**, **`maxUnavailable: 0`**, and `PodDisruptionBudget` (`minAvailable: 1`) **strictly on multi-replica Deployments** (`web`, `backend`, `postgres_service`, `imgproxy`, etc.).
  - **Single-replica PDB rule (`F-08`):** Single-replica workloads (`Qdrant`, `NATS`, Temporal PG 16, `enrichment_service`, `update_service`) get **no PDB (or `maxUnavailable: 1`)** so OVHcloud in-place upgrades drain them immediately and gracefully instead of stalling 10 minutes before force-draining.
  - **Single `Recreate` exception (`Q-09`):** **`enrichment_service` (`replicas: 1`)** is the one explicit exception to `RollingUpdate` — it uses **`strategy: Recreate`** so deploys never overlap two pods fetching from the same provider simultaneously (protecting `polite_http.py` in-process rate pacing).
- **Drain Sequence (`distroless`-safe):**
  1. K8s marks pod `Terminating` and removes it from Envoy Gateway / Kubernetes Service endpoints.
  2. **Native Kubernetes `lifecycle.preStop.sleep: { seconds: 10 }`** (GA since K8s 1.30 — requires **no `sh`/`sleep` binary** inside our hardened `distroless` Rust image!) waits `10 s` while in-flight routes finish propagating out of Envoy Gateway / kube-proxy.
  3. `SIGTERM` hits `crates/backend` → our Phase 6 `CancellationToken` + `TaskTracker` finishes active HTTP/gRPC requests and exits cleanly well inside `terminationGracePeriodSeconds: 30`.
- **Temporal Worker Versioning & `:8006` Drain Separation (`F-06`):** `update_service` uses Temporal Build IDs / Worker Versioning so in-flight refreshes finish cleanly on their original workflow code without non-determinism errors during deploys. On `SIGTERM`, `update_service` flips its `:8006` readiness probe to `503` immediately and closes the `:8006` gRPC listener after `preStop.sleep: 10s` (so only the new pod receives `RequestRefresh`), while the Temporal worker loop keeps draining in-flight pinned refreshes up to `WORKER_GRACEFUL_SHUTDOWN_SECONDS`. Episode trackers wake on the new build, and sweeps and seed loads move to it when they continue as new (see `temporal_infrastructure.md`).

#### 2. Backward-Compatible Migrations (Expand-Contract & Qdrant Aliases)
- **PostgreSQL (Expand → Backfill → Cutover → Contract):**
  - *Rule:* Never rename or drop a column/table in the same deploy as code changes! Every DDL migration runs with **`SET lock_timeout = '5s'`** and **`CREATE INDEX CONCURRENTLY`** so migrations never pile up an `AccessExclusiveLock` outage.
  - 1) **Expand:** Add nullable column/table + backfill in batches. 2) **Cutover:** Deploy code reading/writing new column (dual-write if needed). 3) **Contract:** Drop obsolete column in a *later* release after old pods are 100% gone.
- **Qdrant (Zero-Downtime Blue/Green Collection Aliases):**
  - `VectorService` **always** queries an alias (`anime_alias → anime_v1`), never a raw versioned collection name. When upgrading embedding models or quantization (`Float32 → Float16`), build & backfill `anime_v2` in the background, validate recall, then **atomically swap** `anime_alias → anime_v2` in `< 1 ms` (keep `anime_v1` for 24–72 h as an instant rollback target!).
- **Protobuf & GraphQL Rolling Compatibility:** Enforced in CI (`buf breaking` + `graphql-inspector diff` from `Decision 5.4`); additive fields ship first, removals wait until zero active clients/pods use them.

#### 3. Concrete Rollback Playbooks (`SDR-12` — Helm 4 Exclusively; Zero `kubectl rollout undo`)
- **Computed Forward-Deploy & Rollback Compatibility Guard (`SDR-12`, `F-11`):** Both `backend` (carrying the additive 14-day `persisted-documents.json` ConfigMap mounted as a whole volume — never `subPath` — rolled via pod-template checksum annotation, CI cap `900 KiB`) and `web` deploy and roll back **exclusively via Helm 4** (`kubectl rollout undo` is forbidden so binaries and ConfigMaps never skew). Every deploy/rollback job computes compatibility directly from committed release artifacts (never a hand-bumped version number): (1) **`graphql-inspector validate`** of `web`'s documents against the target `backend` release's `contracts/graphql/schema.graphql` (catching missing fields/types), and (2) a **hash-subset check** verifying every hash in `web`'s manifest exists in the target `backend` release's `persisted-documents.json` (catching missing trusted documents).
  - **Forward deploy order:** Always deploy **`backend`** → healthy rollout → then **`web`** (the `web` deploy job runs both checks against the live `backend`, enforcing `backend`-first automatically).
  - **Bad `web` deploy alone:** Roll back **`web`** via Helm (`< 30 s`); `backend` keeps serving the 14-day additive document window cleanly, and >14-day stale tabs show a soft-reload prompt on `PersistedQueryNotFound`.
  - **Bad `crates/backend` deploy:** The `backend` Helm rollback job runs both checks against the live `web` release; if `web` passes, `backend` rolls back alone (`< 30 s`, `PodDisruptionBudget` keeping healthy pods up). If either check fails, the job **refuses** and names the newest passing `web` release (`<= X`), requiring **rolling back `web` → healthy → then rolling back `backend`** via Helm (rehearsed in §12.4 Test #10).
- **Bad PostgreSQL migration:** Because we enforce Expand-Contract, rolling back app pods works cleanly against the expanded schema (old binary simply ignores new nullable columns — zero panic `DROP` needed!).
- **Bad Qdrant re-index / model regression:** Single atomic Qdrant alias POST swapping `anime_alias` right back to `anime_v1` (`< 1 s`!).
- **Corrupted Growth L2 Valkey cache *(Growth-only, when enabled behind `CacheStore`)*:** Flush **only** the L2 cache Valkey instance (`FLUSHDB` — never the isolated M5 `auth_valkey`!); `Decision 9.2`'s Valkey lease lock prevents a cold-start DB stampede while warm keys repopulate. (At Launch, `crates/backend` uses in-process `moka` only; rolling restart clears L1 cleanly if ever needed.)

### 11.4 Helm Chart Layout & Launch Delivery (`GitHub Actions + Helm 4` → `Argo CD` Later)

To avoid copy-pasted YAML across microservices without running an extra GitOps controller at solo-dev launch, Echora uses **ONE reusable Golden Helm Chart (`deploy/apps/charts/echora-service/`)** deployed via **GitHub Actions + Helm 4 (`helm upgrade --install --rollback-on-failure`)** and `SOPS + age` encrypted values. Graduate to **Argo CD** (`ApplicationSet` + `helm-secrets`) only when a second permanent cluster or a second deployer appears.

```text
deploy/
├── infra/                            # Official upstream Helm charts (pinned versions)
│   ├── wave-0-platform/              # cert-manager + trust-manager (Origin TLS + echora-internal-ca + echora-temporal-ca), reloader, envoy-gateway
│   └── wave-1-data-obs/              # qdrant, nats (1-node launch), temporal, single-node victoriametrics/loki/tempo/grafana/otel
└── apps/
    ├── charts/echora-service/        # ONE reusable "Golden Helm Chart" for all Echora services
    │                                 # Bakes in: non-root, readOnlyRootFilesystem, drop ALL caps,
    │                                 # preStop.sleep 10s, maxUnavailable: 0, PDB, NetworkPolicy, OTel env,
    │                                 # Headless Services (clusterIP: None) for multi-replica gRPC services (F-05)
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
│   ├── ovh-mks/           # OVHcloud MKS cluster + 2× b3-32 CPU pool (→ 3× b3-32 Growth) + optional l4-90 search pool + future M3 l40s-90 pool
│   ├── ovh-databases/     # OVHcloud Managed PG (19 if listed; else 18 — catalogue_db + optional users_db/PgBouncer) + optional auth_valkey (+ optional Essential PG 16 if Temporal graduates)
│   ├── ovh-storage/       # OVHcloud Object Storage buckets (echora-seed, echora-models, echora-media, echora-tfstate) + Private Registry
│   └── edge-cloudflare/   # DNS, WAF, Authenticated Origin Pulls, AI Crawl Control
└── envs/
    ├── staging/           # Ephemeral on-demand staging; isolated state: s3://echora-tfstate/staging/terraform.tfstate
    └── prod/              # Isolated state: s3://echora-tfstate/prod/terraform.tfstate
```

- **Virtual Network Layout (`ovh-network` inside OVHcloud `vRack` — Zero Public Node/DB IPs):**
  - **1 Permanent Managed K8s Cluster at Launch + On-Demand Staging & Clean Namespace Convention:** **1 `prod` OVHcloud MKS cluster** (**Free 1-AZ plan `€0/mo`, `99.5%` control-plane SLO** at Launch — matching §13.1; upgrade to Multi-AZ Standard when `99.9%` prerequisites activate — zero public worker IPs) running all Echora services & in-cluster stores in **ONE product namespace (`echora-prod`)** — matching `docker-compose.dev.yml` short DNS names (`postgres-service:8004`, `qdrant:6334`), keeping a single `imagePullSecret`, and enforcing least-privilege isolation via per-service `ServiceAccount`s + pod-label `NetworkPolicy` — alongside standard isolated upstream platform namespaces (`observability`, `envoy-gateway-system`, `cert-manager`). Spin up **ephemeral `staging` (`10.10.0.0/16`) on demand via `OpenTofu`** for pre-launch k6 benchmarks, failure checklists, cluster upgrades, and quarterly restore drills rather than maintaining a permanent idle staging cluster at Launch. *(Local dev stays on `docker compose`.)*
  - **Non-Overlapping RFC 1918 CIDRs:**
    - `staging` vRack `10.10.0.0/16` → Worker & LB subnet `10.10.0.0/20` (`4,094` IPs), Managed Data subnet `10.10.16.0/24`.
    - `prod` vRack `10.20.0.0/16` → Worker & LB subnet `10.20.0.0/20` (`4,094` IPs), Managed Data subnet `10.20.16.0/24` (OpenStack Security Group restricts Managed PG & `auth_valkey` strictly to `10.20.0.0/20`; clients connect with `sslmode=verify-full` + pinned OVH CA).
    - Cluster-local overlays: Pod CIDR `10.100.0.0/16`, Service CIDR `10.101.0.0/16`.
  - **Ingress, Static Floating IP & Public vs. Private Domain Split:**
    - OpenTofu reserves **1 static OVHcloud Floating IP** (`ovh-network`) and wires Cloudflare DNS (`echora.app` unified web + path-routed `/graphql`, `/api/v1/*`, `/auth/*` API, `cdn.echora.app` CNAME → BunnyCDN pulling from `imgproxy`) + OpenStack Security Group (port `443` **strictly** from Cloudflare & BunnyCDN IPs) + Cloudflare `Full (Strict)` TLS & Authenticated Origin Pulls in one `tofu apply`; Envoy Gateway's Octavia `LoadBalancer` Service attaches directly to that pre-allocated Floating IP (`PROXY` protocol / `CF-Connecting-IP` preserving real client IPs) so public IPs never drift across cluster rebuilds.
    - Outbound traffic from private worker nodes exits via **OVHcloud Managed Gateway (HA SNAT)** with one predictable static egress IP.
    - **Zero Public Routes for Operator UIs:** `review_page`, Argo CD, Grafana, and Temporal Web have no public DNS or Envoy `HTTPRoute` — accessed strictly via `kubectl port-forward` (or optionally Cloudflare Tunnel + Cloudflare Zero Trust Access SSO/MFA later).
- **State Security & Locking (`C-01`):** Remote state lives in a versioned **OVHcloud 3-AZ Object Storage** bucket using **OpenTofu's built-in client-side state encryption (`pbkdf2` passphrase — stored outside both the workstation and OVHcloud alongside the offline `age` recovery key, rotated via OpenTofu's `fallback` block; configured before creating the first production state!)** (no plaintext DB passwords in `.tfstate`!) and **S3 native state locking (`use_lockfile = true`)** (verified supported by OVHcloud S3 conditional writes — zero DynamoDB needed!), with `prevent_destroy = true` on databases and buckets.
- **Safe CI/CD Gate:** Every PR touching `infra/` runs `tofu fmt -check`, `tofu validate`, and posts the full `tofu plan` diff as a PR comment; `tofu apply` runs only after explicit human review and approval.
- **Clean Domain Naming:** Optional account infrastructure (`users_db`, `auth_valkey`) uses clean domain names gated by a boolean toggle (`enable_user_accounts = false` → `true` when user accounts launch), never milestone numbers.
- **Pre-Launch OVHcloud Quota Request (Critical Gate):** New OVHcloud Public Cloud accounts start at anti-fraud sandbox caps (as low as `3` instances / `6` vCPUs / `24 GB` RAM and **`0` GPU quota**; OVHcloud's automatic quota scaling only triggers after 30 consecutive days above 60%). Request quota **2–3 weeks before launch** via *Quota & Regions* (once region is finalized): **`>= 32–64 vCPUs`, `128–256 GB RAM`, `10–15` instances, plus `1–2× l4-90` / `l40s-90` only if the staging search benchmark or self-hosted bulk fill/M3 needs cloud GPUs** — confirming regional flavor stock at the same time!
- **Disaster Rebuild (`RTO < 4 h`):** Two clean steps in a new OVHcloud region: (1) `tofu apply` (provisions vRack, MKS, forked cross-region PG, buckets, DNS), then (2) run the Helm 4 bootstrap workflow (`deploy/infra/` + `deploy/apps/charts/echora-service/` via GitHub Actions).

### 11.6 Phase 11 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 11.1` — Day-1 Single-Cloud Kubernetes Compute Topology — `[Decided]` → `OVHcloud MKS` (Portable CNCF K8s, Zero GPU Sharing)

> **Decision (`[Decided]`):** Run all compute, databases, queues, vectors, and optional GPUs inside **ONE single cloud & private VPC** on **Managed Kubernetes** (`~1–2.5 hrs/mo` MKS control-plane ops vs. `6–12+ hrs/mo` on self-managed Hetzner), **targeting `OVHcloud MKS`** (Free 1-AZ `99.5%` SLO at Launch in `GRA`/`SBG`/`DE1`/`UK1`/`WAW1` with intentional security-update policy, or Standard `~CA$110/mo` in `RBX`/`PAR`/`MIL` if surge-node upgrades are chosen at region selection) with **`2 × b3-32`** (`~CA$478/mo`) + `PriorityClass` tiers (`echora-serving-critical` memory `requests == limits` keeps browsing/detail pages up during in-place upgrades; upgrade `2 → 3 × b3-32` once credits or growth hit). **Strict zero-GPU-sharing rule (`R-10`):** `vLLM` and `VectorService` never share a physical GPU (`l4-90`/`l40s-90` lack MIG). **Zero GPUs at Launch when CPU clears staging (`Q-02`, `Q-03`, `F-13`):** `VectorService` runs on CPU if OVHcloud staging hits `<= 300 ms` P50 (else dedicated `l4-90`); initial bulk AI fills run self-hosted (or optional Scaleway Batches) while ongoing post-launch writes use an EU pay-per-token open-weight API (`qwen3.6-35b-a3b`, same model & quantization as the fill — zero weekly GPU resize/reaper automation!); permanent online LLM compute is decided at Milestone 3 (with `llm-d` deferred until `>= 2` vLLM GPU replicas). `enrichment_service` stays pinned at `replicas: 1` (`strategy: Recreate`); `review_page` (`P-ECHO-15`) runs both pre-production for the fill and in production (`ClusterIP`-only behind mTLS) from Launch. Temporal Server runs on its own **dedicated in-cluster PostgreSQL 16 StatefulSet** (`numHistoryShards = 512`, `7-day` retention, isolated from Catalogue PG). All manifests stay 100% portable CNCF Kubernetes (`Envoy Gateway API` + `cert-manager` + `trust-manager` + standard `NetworkPolicy` + `SOPS + age` + `object_store` S3). *(Full planning TCO captured in Phase 13.)*

#### `Decision 11.2` — Stateful Database Operations & Read-Replica Timing — `[Decided]` → Option C (Hybrid)

> **Decision (`[Decided]`):** Adopt **Option C (Hybrid)** inside the same OVHcloud private VPC: use **OVHcloud Managed PostgreSQL** (dev/CI stay on `postgres:19` with zero new PG 19-only syntax until the **pre-fill version + extension gate** in §11.2 clears before creating the pre-production fill DB — checking `lifecycle.status = STABLE` for version `19` in the chosen region/plan plus required extensions like `pg_trgm`, otherwise rewriting `upsert_company_by_xref` in `crates/postgres_db/src/anime_relations.rs`, moving Compose & CI to `postgres:18`, and passing `#[sqlx::test]` before creating pre-prod so zero `19 → 18` `pg_dump` ever happens; native `PgBouncer` transaction mode with `max_prepared_statements`; mandatory `sslmode=verify-full` + OVH CA) — starting on **ONE OVHcloud Managed PostgreSQL cluster** hosting two strictly isolated **logical databases** (`catalogue_db` on Day 1, and `users_db` once user accounts launch, with its own locked-down `scram-sha-256` role, migrations, and dedicated PgBouncer pool at `CA$0` extra DB cost; zero cross-DB SQL joins!), graduating `users_db` onto its own **second physical PostgreSQL cluster** only when shared CPU `> 50%` or noisy-neighbor contention triggers at Growth (`< 1 h`, zero app code changes; and reversible to `CloudNativePG` in `< 1 day` if trimming post-credit costs later). **BFF L2 Valkey is deferred at Launch** (`crates/backend` uses L1 `moka` only; add in-cluster Valkey Sentinel only when replicas pass `~4` or PG CPU hits §13.3), and add **OVHcloud Managed Valkey (`auth_valkey`, `noeviction` + HA)** strictly when user login sessions launch. **Topology evolution:** Active-Passive (`1 Primary + 1 Standby`) at Launch → Single-Writer / Multi-Reader (`1 Primary + streaming -ro Read Replicas` respecting `R-08`'s primary-only `Get*` rule) once primary CPU crosses `~50%` at Growth. Qdrant (`Float16` RAM, Collection Aliases), 1-node NATS JetStream (upgrading to 3-node R3 once `>= 3` CPU nodes exist), and Temporal's dedicated PostgreSQL 16 StatefulSet run in-cluster.

#### `Decision 11.3` — Zero-Downtime Rollout, Expand-Contract Migrations & Rollback Standard — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 11.3 zero-downtime rollout & migration standards: `RollingUpdate` (`maxSurge: 1`, `maxUnavailable: 0`) + `PodDisruptionBudget` (`minAvailable: 1`), Kubernetes native `lifecycle.preStop.sleep: { seconds: 10 }` (compatible with shell-less `distroless` Rust containers) feeding Rust `CancellationToken` + `TaskTracker`, Temporal Worker Versioning for `update_service`, strict PostgreSQL **Expand → Backfill → Cutover → Contract** (`SET lock_timeout = '5s'`, `CREATE INDEX CONCURRENTLY`), mandatory **Qdrant Collection Aliases** from Day 1 (`anime_alias → anime_v1` with `< 1 s` atomic blue/green swap & rollback), and clean caching isolation (Launch: in-process L1 `moka` `<= 60 s` TTL + per-key single-flight guard + downward-only `-15%..0%` jitter + Bounded Stale-on-Error; Growth: isolated L2 Cache `allkeys-lru` behind `CacheStore` with SWR lease lock; M5: separate `auth_valkey` `noeviction` + HA owned solely by `users_service`).

#### `Decision 11.4` — Golden Helm Chart & Launch Delivery (`GitHub Actions + Helm 4` → `Argo CD` Later) — `[Decided]`

> **Decision (`[Decided]`):** Launch with **ONE reusable Golden Helm Chart (`deploy/apps/charts/echora-service/`)** and **GitHub Actions CI + Helm 4 (`helm upgrade --install --rollback-on-failure`)** using `SOPS + age` encrypted values, a Kubernetes `ServiceAccount` restricted strictly to `echora-prod`, a manual GitHub Environment approval gate for production, and a scheduled `helm diff` drift check (building & `Trivy`-scanning changed services into OVHcloud Managed Private Registry). Defer **Argo CD** until a second permanent cluster or second deployer appears, keeping the exact same Helm chart and Git values layout so graduating to Argo CD or splitting services into separate repos requires zero workload rework.

#### `Decision 11.5` — Infrastructure as Code (`OpenTofu` 1.10+ Pure Cloud Provisioning) — `[Decided]`

> **Decision (`[Decided]`):** Adopt **`OpenTofu` (v1.10+, MPL 2.0)** strictly for **cloud infrastructure provisioning** (`infra/`: OVHcloud vRack/firewall, MKS + `2 × b3-32` CPU pool [`→ 3 × b3-32` Growth] / optional `l4-90` search pool / future M3 `l40s-90` pool, OVHcloud Managed PG `catalogue_db`/`users_db` + optional `auth_valkey`, OVHcloud Object Storage buckets + Private Registry, and Cloudflare edge/WAF/Zone-Level Custom AOP/AI Crawl Control/Compression Rule) with **zero Kubernetes or Helm providers inside OpenTofu**. Store isolated `staging` (ephemeral on-demand) and `prod` state files in a versioned OVHcloud Object Storage bucket with **client-side state encryption** and **S3 native state locking (`use_lockfile = true`)** plus `prevent_destroy = true` on databases/buckets, gated by PR `tofu plan` diffs. After `tofu apply`, GitHub Actions + Helm 4 deploys all in-cluster infrastructure and Golden Helm Chart services (adding Argo CD only when a second cluster or deployer triggers `Decision 11.4`), keeping IaC and cluster delivery cleanly decoupled. Phase 11 is complete.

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
| **Milestone 5 `UsersService` PostgreSQL** | **Tier-0 Irreplaceable** *(User accounts, watchlists, scores)* | **`< 5 min`** (days 1–14 PITR) / **`<= 24 h`** (days 15–30) | **`< 30 min` provisional** *(in-region fresh-DB restore + cutover, measured in first quarterly drill, `SDR-09`)* / **`< 4 h`** (cross-region) | OVHcloud Business PG continuous WAL PITR (**14-day** minute-level cross-region) **+ nightly `pg_dump --format=custom`, `age`-encrypted to independent Cloudflare R2 covering days 15–30** (expired deterministically via R2 Object Lifecycle rule; no bucket lock `> 30 d`; fresh-DB `--exit-on-error` restore + `replay_erasure_ledger` + single `helm upgrade --wait` cutover per `Decision 10.3` & §12.2!). |
| **Catalogue PostgreSQL** | **Tier-0 Expensive-to-Recreate** *(`provider_page`, manual corrections, AI synopses/feel terms)* | **`< 5 min`** (days 1–14 PITR) / **`<= 24 h`** (days 15–30) | **`< 30 min` provisional** *(in-region fresh-DB restore + cutover, measured in first quarterly drill, `SDR-09`)* / **`< 4 h`** (cross-region) | OVHcloud Business PG continuous WAL PITR (**14-day** minute-level cross-region) **+ nightly `pg_dump --format=custom`, `age`-encrypted to independent Cloudflare R2 covering days 15–30**; fresh-DB `--exit-on-error` restore + `helm upgrade --wait` cutover (relay on) + **`ECHO-121` Qdrant comparison job to completion with `update_service` & `review_page` stopped BEFORE restarting writers** (§12.2). |
| **Master Image Bucket (R2 / S3)** | **Tier-1 Durable** *(SHA-256 master covers)* | `0` (multi-AZ object durability) | Immediate | S3/R2 built-in 11-nines durability + bucket versioning (re-downloadable from providers only as last resort). |
| **Qdrant (`VectorService`)** | **Tier-2 Rebuildable** *(Derived from Catalogue Postgres)* | `0` (source in Postgres) | **`< 15 min`** (snapshot) / **`~2–4 h`** (full rebuild) | Daily Qdrant collection snapshots to S3/R2 for fast 15-min restore + `event_driven_architecture.md` `ListEntityVersions` comparison job can rebuild 100% from scratch! |
| **NATS JetStream (`ANIME_EVENTS`)** | **Tier-2 Rebuildable** | `0` (source in Postgres `outbox`) | **`< 15 min`** | `1` NATS pod with PV (`NATS_STREAM_REPLICAS=1`) at Launch (unsent notices wait in Postgres `outbox`; ~5–6 min PVC reattach on node loss); upgrades to 3-node R3 once `>= 3` CPU nodes exist; catastrophic loss replays via `ListEntityVersions`. |
| **Temporal PostgreSQL 16 (`temporal` + `temporal_visibility`, `R-20`)** | **Tier-2 Operational / Rebuildable** *(In-flight job state only; zero catalogue data)* | **In-flight workflow history & open timers acceptable to lose** *(zero catalogue data lost)* | **`< 30 min` rebuild + up to `24 h` sweep catch-up** | Dedicated in-cluster PG 16 StatefulSet (`512` shards, `7-day` retention); on catastrophic loss, recreate schema via `admin-tools`, `update_service` recreates search attributes, schedules & `FetchBudgetedPagesWorkflow` at startup, and the next daily sweep + episode-tracking schedule catch up. Optional nightly `pg_dump` to OVH S3/R2 as a convenience snapshot. |
| **Valkey L2 Cache (Deferred)** | **Tier-3 Ephemeral** | N/A | **`< 1 min`** | Not deployed for `crates/backend` at Launch (L1 `moka` only). |
| **M5 Auth/Session Valkey** | **Tier-2 Operational** | `< 5 min` (AOF/HA) | **`< 5 min`** | OVHcloud Managed Valkey HA (worst-case catastrophic loss only asks users to sign in again — zero permanent data loss!). |

### 12.2 3-2-1 Backup Hygiene, Quarterly Restore Drills & Regional DR

- **3-2-1 Vendor-Independent Safety Net (`C-01`):** OVHcloud Managed Postgres handles continuous PITR + automatic OVHcloud cross-region replication, **AND** a tiny Kubernetes `CronJob` runs a nightly **`pg_dump --format=custom --no-unlogged-table-data`, `age`-encrypted** (compressed natively by `--format=custom`, excluding `UNLOGGED` `character_view_daily_dedupe` rows so `<= 25 h` dedupe hashes never reach 30-day backups; CronJob holds **only the two post-quantum `age` public recipients** [`age1pq1...`: working key + offline/external recovery key stored outside both the workstation and OVHcloud, configured before the first production backup], while a private key is mounted strictly into the temporary restore Job at restore time!) uploaded to an **independent Cloudflare R2 (or Scaleway S3) bucket** (separate provider, separate credentials — protects against an entire OVHcloud account/region catastrophe!).
- **Seed-Cleaning Workspace & Release Durability (`data/seed_cleaning/`, ~89 MB total — Zero Mounted-Disk Risk in Production):**
  - *Active Operator Workspace (`corrections.jsonl` [8.3 MB priceless human review answers], `review.jsonl` [9.3 MB] + POSIX `review.jsonl.lock`, `cleaned_seed.jsonl` [6.6 MB], `provider_pages.jsonl` [63 MB], `entries_to_check.json`, `not_listed_searches.jsonl`, `review_run.json`):* Because `review_page` / `enrichment_service` require POSIX file locking (`review.jsonl.lock`), active seed cleaning runs on a replicated block volume (or local operator workstation) paired with an **automated 15–30 min + post-run sync (`rclone sync` / S3 upload)** copying the **entire `data/seed_cleaning/` directory** into **OVHcloud 3-AZ Object Storage** (`s3://echora-seed/workspace/`, **11-nines durability across 3 AZs**, `$0` API/egress fees, `~CA$0.01/GB/mo`, **S3 Versioning ON** so accidental corruption of `corrections.jsonl` rolls back in seconds!) **AND** mirroring to the independent **Cloudflare R2** bucket (`$0` inside R2's 10 GB free tier).
  - *Published Production Releases & `seed_load_plan.jsonl` (`crates/update_service`):* Enable `object_store = { workspace = true, features = ["fs", "aws"] }` and set **`SEED_STORE_URL=s3://echora-seed/...`** in production (keeping `file://` for local dev only). Freeze each published `cleaned_seed.jsonl` + `.sha256` + `corrections.jsonl` snapshot with **per-object S3 Object Lock (WORM)** (+ R2 mirror), while leaving `seed_load_plan.jsonl` unlocked so `LoadSeedReleaseWorkflow` writes and reads batches via S3 conditional range reads + ETags across pod crashes with **zero mounted volumes**! *(Long-term, as `review_page` transitions from `file_review_case_source.py` to Postgres `approval_request` + `anime_field_correction`, live review answers inherit 5-min WAL PITR automatically.)*
- **Single-Database Fresh-DB Restore & Cutover Runbook (Shared PG Cluster, `SDR-09`, `Q-13`):** Never run `pg_restore --clean --if-exists` over a live database (post-backup migrations with foreign keys cause partial drops and half-restored state). Instead, restore **only** `catalogue_db` or **only** `users_db` into a fresh empty database while unaffected readers stay online:
  1. **Check disk headroom & prepare restore source:** Check the live OVHcloud disk metric and verify free space **`>= 1.5×`** target DB size (`~10 GB` avg / `~25 GB` max at Launch, `~36 GB` max at 5 years; expand storage first if needed). Then take the source for the target window:
     - **Days 1–14 (OVHcloud PITR):** Fork the service via OVHcloud **v1** `POST /cloud/project/{serviceName}/database/postgresql` with `forkFrom: { serviceId, pointInTime }` (or `backupId`, which is mutually exclusive with `pointInTime`), passing the restore Job's `ipRestrictions` (or `networkId`/`subnetId`) in the same creation call so network rules exist from creation, then reset the fork's admin password so the API returns it (app roles already exist on the live cluster and are not recreated on the fork).
     - **Days 15–30 (Cloudflare R2 backup):** Download the nightly `age`-encrypted `--format=custom` `pg_dump` from R2 and decrypt it with the `age` private key mounted strictly into the in-cluster restore Job.
  2. **Stop writers only & wait for full pod deletion (`SDR-17`):** Scale writers to `0` and run `kubectl wait --for=delete` on their pods with a timeout covering each chart's `terminationGracePeriodSeconds` plus margin (for `update_service`, at least `WORKER_GRACEFUL_SHUTDOWN_SECONDS + 10 s preStop`). If any wait times out, stop and investigate rather than continuing — a still-draining writer can still commit to the old database after scaling to `0` (and on `users_db`, any edit accepted during drain would be lost at cutover).
     - **`catalogue_db`:** Stop **`update_service`** and **`review_page`** (`postgres_service` and its `outbox_relay` stay online serving the old DB, and `users_db` stays 100% online for live profile/watchlist writes).
     - **`users_db`:** Stop **`users_service`** and all user-touching workers (preventing lost profile/watchlist edits across cutover while `catalogue_db` keeps public browsing online).
  3. **Create fresh empty database + new OVHcloud connection pool + `--exit-on-error` restore:** Create a fresh database (`catalogue_restore_<ts>` or `users_restore_<ts>`), assert it is truly empty (zero user tables in `pg_tables`), and create a **new OVHcloud connection pool** (`POST .../connectionPool`, same mode/size/user as the live pool — never `PUT`-ing the live pool in place and never renaming databases outside the OVHcloud API). Restore with **`pg_restore --exit-on-error`** (piped stream vs. `pg_dump --format=directory --jobs N` + `pg_restore --jobs N --exit-on-error` in a size-limited `emptyDir` — the quarterly drill times both and locks in the faster command) and run row-count/schema sanity checks.
  4. **Pre-cutover hook (`users_db` only):** Run `replay_erasure_ledger` **and the `> 90 days` `watchlist_merge_conflict_archive` purge** against the fresh restored `users_db` while `users_service` and user workers remain stopped (`Decision 10.3`, `Q-14`), asserting `0` resurrected erasure-ledger rows and `0` archive rows older than 90 days.
  5. **Verify `_sqlx_migrations`, cut over via one `helm upgrade --wait`, & wait for old pods to delete (`SDR-17`):** Query `SELECT max(version) FROM _sqlx_migrations` on the fresh database and pick the newest release whose embedded `crates/postgres_db/migrations/` includes every applied version (avoiding `VersionMissing`) and omits any bad migration *(released migrations must never be edited after apply, which triggers `VersionMismatch`)*. For `catalogue_db`, record the current old-pool `postgres_service` pod names before upgrading (`kubectl get pods -l app.kubernetes.io/name=postgres-service -o name`). Run **one** `helm upgrade --wait` setting the new pool name in `DATABASE_URL` (persisted in Helm values) and, if needed, that release image. A mismatched image fails on `VersionMissing` and stalls safely while old pods keep serving the old DB; `helm rollback` returns immediately to the previous pool. For `catalogue_db`, `postgres_service` runs with `outbox_relay` enabled; because `helm upgrade --wait` returns as soon as the *new* pods are ready (before old pods finish their `10 s` `preStop` and `30 s` grace period), immediately run **`kubectl wait --for=delete <old-pods> --timeout=120s`** (pods already gone count as deleted; stop and investigate if the wait times out).
  6. **Post-rollout hook (`catalogue_db` only) & resume writers (`SDR-17`):** Strictly **after `kubectl wait --for=delete` confirms zero old-pool `postgres_service` pods remain**, run the **`ECHO-121` two-way `ListEntityVersions` ↔ Qdrant comparison job to completion** while `update_service` and `review_page` remain stopped, and **only then** restart `update_service` and `review_page` (preventing post-restore saves from recreating an existing version number with different content that Qdrant conditional writes and the version-only reconciler would permanently skip; BFF `moka` entries refresh automatically within `<= 60 s`).
  7. **Cleanup (including `users_db` dump wipe):** Delete the temporary OVHcloud fork and **delete the in-cluster restore Job (wiping its `emptyDir` holding any `users_db` personal data dump)** in Step 7 at the latest; drop the old pre-restore database and its old connection pool once verification passes.
- **Untested Backups Don't Exist (Quarterly Automated Restore Drill & Annual Recovery-Key Verification, `C-01`):** Once per quarter (automated staging job using the working `age` key), apply a **synthetic post-backup migration** (adding a child table with a foreign key referencing `anime`) after taking the backup, rehearse the full fresh-DB `--exit-on-error` restore + cutover procedure, time piped vs. `--jobs N` directory restore (measuring end-to-end RTO against the provisional `< 30 min` target), verify Step 2 (`kubectl wait --for=delete` on stopped writers) and Step 5 (`helm upgrade --wait` followed by `kubectl wait --for=delete` on the recorded pre-upgrade `postgres_service` pod names before starting `ECHO-121`), run the Step 5 rollout **twice** (once with the post-migration image re-applying cleanly, and once with an image older than the restored DB confirming it stalls safely on `VersionMissing` while old pods keep serving), and verify `replay_erasure_ledger` (`0` resurrected rows with `users_service` stopped) and `ECHO-121` (with writers stopped after old pods are deleted). **Once per year** (in the drill exercising the Day 15–30 R2 dump source), use the **offline recovery key** in one controlled session to verify three recoveries: (1) decrypting the R2 `age` dump, (2) decrypting one `SOPS` secrets file, and (3) running `tofu plan` using the stored `pbkdf2` state passphrase!
- **Regional DR Strategy (Launch vs. Growth):**
  - **Launch & Growth (`Decision 12.1`):** **Single-region Multi-AZ HA + Fast Cold/Warm Cross-Region Rebuild (RTO `< 4 h`)** using IaC (`OpenTofu` + Helm charts + OVHcloud cross-region PG fork + R2 snapshots + Cloudflare DNS flip). Avoids paying 2× continuously for idle Active-Active multi-region compute + GPU clusters while still surviving a complete datacenter fire!

### 12.3 Concrete 30-Day SLOs, Solo-Operator Alerting & `99.9%` Graduation Policy

#### Service Level Objectives (30-Day Rolling Window)

| SLI (User-Facing Metric) | Launch Target (`99.5%`, Solo Ops) | Post-Graduation Target (`99.9%` — Triggered & Gated Below) | Monthly Error Budget (`99.5%` = `3.6 h` · `99.9%` = `43.2 min`) |
|---|---|---|---|
| **Core Catalogue & Watchlist Availability** *(Tier 1: `/anime/:id`, `browseAnime`, M5 watchlist)* | **`99.5%`** (`216 min/mo` budget) | **`99.9%`** (`43.2 min/mo` budget) | **`(good + degraded) / (good + degraded + failed)`** from `echora_backend_operations_total{tier, operation, outcome}` (`R-09`: partial & stale-on-error = `degraded`; client `4xx`/`BAD_USER_INPUT`/`EntityNotFound` excluded) |
| **Internal Catalogue-Read Objective (`R-09`)** *(BFF → `PostgresService` call success)* | Tracked separately (morning email + `BackendServingStale` warning) | Tracked separately | Ensures a long PostgreSQL outage hidden behind `1 h` stale-on-error still burns an internal objective and alerts |
| **Core Catalogue Latency** *(Tier 1 **P99** — alerting SLO; §2.1 per-flow rows are design budgets/dashboards, `Q-11`)* | `99%` of requests **`< 300 ms`** | `99%` of requests **`< 200 ms`** | Measured at `crates/backend` Axum ingress |
| **Vector Search & Graph Availability** *(Tier 2)* | **`99.0%`** | **`99.5%`** | Isolated from Tier 1 budget! |
| **Tier 2 Search Latency** *(`search`; `searchCharacters`/`similarCharacters` from M3, `searchEpisodes` from M4 — excludes `similarAnime`, visual search & graph)* | `99%` of requests **`< 1,000 ms` provisional on Launch CPU** *(calibrated from staging P99)* | `99%` of requests **`< 200 ms`** *(once GPU-backed)* | Non-paging morning-email burn-rate alert; strictly isolated from Tier 1! |
| **AI Search (`aiSearch`) Availability** *(Tier 3)* | **`98.0%`** | **`99.0%`** | Shedding Tier 3 during GPU spikes does NOT burn Tier 1 SLO! |

#### Launch On-Call & Paging Policy (Keeping `99.5%` Honest for a Solo Maintainer)
- **Why one narrow night page is required:** `99.5%` allows `216 min/mo`; an unaddressed 7-hour overnight outage (`420 min`) burns nearly two months of budget in one night.
- **The ONLY night-time wake-up page at Launch:** External synthetic check running an **uncached request through the BFF** (e.g., a lightweight `POST /graphql` read — never an edge-cached homepage!) observing a **site-wide outage lasting `>= 15 minutes`**.
- **Alerting Dead Man's Switch:** Alertmanager continuously fires a `Watchdog` alert to an external heartbeat service so a dead monitoring pod cannot silently disable alerting.
- **Single-Replica Divergence Alert (`R-09`, `F-03`):** Human backstop alongside Envoy's `/health/upstream` active health check (especially for partial-only degradation): alert whenever **any single `crates/backend` pod's `failed` share exceeds `5%` AND is `>= 5×` the combined failed share of all other replicas for `5 minutes`** (works accurately for `N = 2` and `N > 2` replicas).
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
- **Infrastructure Canary Alerts (Non-SLO):** `OutboxRowParked > 0` (already in `event_driven_architecture.md`!), `ANIME_DLQ` message arrival, **`update_service.sweep.oldest_overdue_seconds > 72 h`** (no `provider` label, `M-03`, `M-06`), **`time() - update_service.provider.last_success_timestamp_seconds{provider}`** (`> 36 h` for `anidb`, `> 24 h` for the other 7 providers: `anilist`, `anime_planet`, `animeschedule`, `anisearch`, `kitsu`, `mal`, `syoboi`; loaded from PostgreSQL at start and silenced when per-provider due count is `0`), **`update_service.provider.paused{provider} == 1`** for `> 50%` of the last 7 days (default `0`, catches flapping bans, `M-06`), backup CronJob failed (`> 26 h` since last success), PVC disk `> 80%`, TLS certificate expiry `< 14 d`, and OVHcloud Public Cloud quota utilization `> 75%`.

### 12.4 Pre-Launch Failure Checklist, Open-Model `k6` & Top-5 3 AM Runbooks

#### Open-Model Load & Manual Failure Validation (Staging Gate Before Production Launch)
- **Open-Model `k6` (`constant-arrival-rate`):** Drives steady target RPS (`150–200%` expected peak) regardless of server slowdowns — eliminating **Coordinated Omission** and proving exact saturation thresholds to calibrate `Decision 9.3` Tier 1/2/3 bulkheads on real OVHcloud hardware!
- **10-Item Manual Pre-Launch Staging Checklist (Run Once in Ephemeral Staging — Permanent `Chaos Mesh` Deferred Until an On-Call Rotation Exists):**
  1. **Single-pod vs. global `PostgresService` fault, slow-browse isolation & automatic self-probe recovery (`R-01`, `F-03`, `SDR-02`, `SDR-03`, `H-01`):** First inject slow/failing `BrowseAnime` and `SuggestAnimeTitles` calls and verify the **Browse breaker opens** while **Core stays closed**, `/health/upstream` stays `200 OK`, no pods are ejected, and uncached `/anime/:id` detail pages keep succeeding. Next break `PostgresService` connectivity on **1 of 2** `crates/backend` pods for `>= 30 s` and send **both** direct API traffic and `web` SSR page traffic (`/anime/:id`), verifying both Public and Internal Envoy's active check (`3 s` interval, `unhealthyThreshold: 2`) eject only the broken pod with **no panic at `1/2` healthy** and **`0%` visitor failures after ejection** (`GET /health/upstream` also verified unreachable from public `echora.app`; if Envoy panics at `1/2`, set `spec.healthCheck.panicThreshold` below `50` on both fleets). Next **restore** `PostgresService` connectivity on that pod and verify the background `GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)` probe closes Core and Envoy re-admits the pod automatically within `~10–15 s` without manual restart. Finally stop `PostgresService` **globally** (`0/2` healthy) and verify Envoy's panic mode keeps routing to **both** pods while L1 `moka` serves hot cached pages cleanly via Bounded Stale-on-Error without Kubernetes readiness killing replicas.
  2. **Block/delay `VectorService` (`2,000 ms`):** Verify Tier 2 bulkhead sheds search cleanly while Tier 1 `/anime/:id` stays `< 50 ms`!
  3. **Restart the single NATS JetStream pod:** Verify `crates/backend` keeps serving normally on TTLs and `outbox_relay` drains cleanly with zero duplicates.
  4. **Kill a `crates/backend` Pod Mid-Request (`kubectl delete pod`):** Verify `preStop.sleep: 10s` + Rust `CancellationToken` achieves **`0` dropped HTTP requests (`0` `502`s)** during rollout, and measure OVHcloud CSI single-attach PVC reattach timing on node termination!
  5. **Temporal on PostgreSQL 16 + `echora-temporal-ca` mTLS (`R-20`, `R-06`):** Initialize Temporal Server against in-cluster PostgreSQL 16 (`numHistoryShards = 512`) with frontend + internode mTLS (`echora-temporal-ca`), run a real seed-load slice + daily sweep, verify `crates/backend`'s `echora-internal-ca` cert is rejected by `:7233`, and measure Temporal Server pod RAM (setting its K8s memory limit from measurement), disk growth, and autovacuum behavior.
  6. **`VectorService` 3-Part Benchmark, `Qdrant` Move Time & Hosted AI Trickle Calibration (`R-10`, `Q-02`, `F-08`, `F-12`, `F-13`, `SDR-04`, `SDR-05`):** Benchmark on real OVHcloud CPU nodes vs. `1× l4-90` (never the dev laptop): (a) open-model **`>= 3.5 searches/s`** concurrent `BGE-M3` text search measured **end-to-end through `crates/backend`** gating on **`<= 300 ms` P50** + P99, calibrating the smallest fixed `prefetch_limit >= 100` that preserves `recall@100` vs. exact search and setting the `VectorService` text deadline above measured P99.9, (b) `OpenCLIP` image search (`200 ms` target) + sustainable pod concurrency to set `BACKEND_VISUAL_SEARCH_MAX_INFLIGHT = pod_concurrency / backend_replicas`, (c) full `40,000`-work bulk re-embed wall time on CPU, (d) single-replica `Qdrant` + `vector_service [search]` PVC reattach + RAM-reload outage duration during a 1-node drain, and (e) `crates/backend` `container_memory_working_set_bytes` (calibrating `384 MiB` `moka` in `1 GiB` pod) + real prompt-length token cost and judge agreement on the chosen EU hosted `qwen3.6-35b-a3b` endpoint.
  7. **mTLS Certificate Renewal Rollout (`R-06`):** Shorten a staging service's `cert-manager` `Certificate` duration, watch one automatic renewal trigger Reloader's rolling restart across Rust and Python pods, and verify **`0` failed gRPC calls** during rotation.
  8. **`imgproxy` Preset Signature Enforcement (`F-07`):** With `IMGPROXY_ONLY_PRESETS=true`, `IMGPROXY_ALLOWED_SOURCES=s3://echora-media/masters/`, and `IMGPROXY_KEY`/`IMGPROXY_SALT` set, verify that an unsigned (`/unsafe/...`) or wrongly signed preset URL returns HTTP **`403`** while a BFF-signed `MediaImage` preset URL succeeds and serves `AVIF`/`WebP`.
  9. **Zone-Level Custom AOP Origin Lockout & `:8007` `NetworkPolicy` Boundary (`F-04`, `SDR-15`):** Confirm Envoy's Cloudflare listener (`echora.app`) rejects any request presenting a client certificate not signed by `echora-edge-aop-ca`, confirm the separate BunnyCDN listener (`cdn.echora.app`) rejects requests missing the active `X-Echora-CDN-Secret`, and confirm a throwaway pod outside the Internal Envoy fleet (e.g., in another namespace) **cannot connect to `backend:8007`**.
  10. **Coupled `backend` + `web` Helm Rollback Guard (`SDR-12`):** Deploy a coupled `backend` + `web` schema/document release in staging, confirm the rollback workflow blocks rolling back `backend` ahead of the live dependent `web` (via `graphql-inspector validate` + hash-subset check), and verify rolling back `web` → `backend` via Helm 4 completes cleanly with zero `PersistedQueryNotFound` or unknown-field errors.
- **Mandatory Pre-Launch Legal Sign-Off (Before Public DNS Cutover — `Q-01`, `SDR-07` Option B):**
  - **Owner:** Solo operator (naming who provided legal advice in the release record).
  - **Questions to record:** **(i)** UK links under Online Safety Act `s.80(4)`, and **(ii)** if yes, whether `is_nsfw = true` artwork is "pornographic content" under `s.236(1)` and confirming `is_nsfw = false` artwork (`R+` and below) is not.
  - **Launch posture:** Either **(1)** confirmed outside Part 5 (citing (i) or (ii)) → launch with default `BACKEND_FORCE_SAFE_MODE = false`, OR **(2)** Part 5 applies → ship §5.1 option (a), (b), or (c) before cutover, or temporarily set `BACKEND_FORCE_SAFE_MODE = true` in production Helm values until the chosen option ships.
- **Pre-Launch Staged Anime AI Fill Gate (Before Public DNS Cutover — `C-02`, `H-06`, `M-09`, `M-10`, `M-12`, `M-13`, `M-15`, `M-16`, `M-18`, `Q-08`, `Q-13`, `Q-14`, `Q-15`):**
  - Milestone 1 launch waits for the **~38–40k anime works' AI fill** across all 6 anime fields (episodes and characters fill post-launch). All runtime rollout primitives stay **100% branch-agnostic** (reusable across `anime`, `episode`, `character`, future `manga`, and prompt/model upgrades; internal external eval-harness details live in `agent_service.md` via `X-04`): configure each agent branch with a mode (**`off` | `fill_only` | `on`**) and add **`AgentConfig.disabled_output_kinds: frozenset[OutputKind]`** (`M-16`, `M-18`, validated at worker start rejecting unknown kinds and `feel_terms`, read **only in activities** for Temporal replay determinism — never in workflow code; changes take effect on worker restart; if every field of a branch is disabled, `list_blank_field_entities` ends without calling `ListBlankFieldEntities` and `prepare_agent_branch_run` returns nothing; to re-enable a deferred `OutputKind` post-launch, set the branch to `fill_only`, remove the kind from `disabled_output_kinds`, and set its `AGENT_REVIEW_PERCENT = 100` in **one config change and restart**, run its tuning + `300 → 600` calibration fill passes, then lower it to `1%`, switch the branch back to `on`, and hand-start `FillBlankFieldsWorkflow`, which also fills works that arrived during the pause via `USE_EXISTING`). Set `anime` to **`fill_only`** during seed load and Stages 1–2 so seed loading and daily sweeps collect/merge provider pages without spawning AI runs. Give `FillBlankFieldsWorkflow` generic subset & control inputs (`entity_ids` list or SHA-256 **`digest_range`** over `entity_id` [applied either in the Python activity or as a `ListBlankFieldEntities` SQL input — open design choice tracked in `agent_service.md`], **`from_fill_pass = true`** on `RunAgentBranchWorkflowInput` [never overloading `RefreshTrigger = 'seed'`], and **`ignore_due_wait: bool = false`** which skips **only** the 7-day blank-field cooldown while preserving open-approval, finished-only spoiler, unaired-episode, and `UPCOMING` guards), allowing `prepare_agent_branch_run` to run a `fill_only` branch **only** when `from_fill_pass == true` (verified by a test asserting refresh-started runs exit immediately). Run in three explicit stages on the **exact production writer/judge model and quantization**:
    1. **Stage 1 (Stratified tuning & 500-work feel-list ladder `100 → 250 → 500` + 100-work pre-freeze feel review + frozen digest-random calibration slice → `~1,000` works total):**
       - **Checkpoints 1–3 (`100`, `250`, `500` anime — stratified sample for tuning & feel list, `M-09`, `M-13`, `M-15`, `Q-14`):** Select a varied stratified sample spanning release eras (old vs. new), finished vs. currently airing, partial/cross-sourced vs. single-source, popularity buckets, and sparse vs. rich provider metadata. Run **Checkpoint 1 (`100` anime)** at `100%` review (~3 h) and **record actual median review seconds per `OutputKind`** (passed and refused), then run **Checkpoints 2–3 (`250`, `500` anime)** with targeted/sampled review (~2–4 h total) to tune prompts/writer/judge from an initial `<= 5%` refusal tolerance down toward `<= 2%`. **Automatic pre-list feel rule (`M-13`):** while a feel list is empty, `SaveAiFieldOutcomes` always saves an empty pre-list `atmosphere`/`mood` draft directly regardless of `AGENT_REVIEW_PERCENT` (storing proposed terms for the feel pass, writing **no `anime_field_ai_value` row**, and **keeping the attempt row** — eliminating up to 1,000 empty-draft approvals with zero manual config toggle to forget). After Checkpoint 3, run the feel pass, approve the initial `feel_terms` vocabulary, and run `FillBlankFieldsWorkflow` with **`ignore_due_wait = true`** on **only `100` of those 500 works** (`~200` feel items ≈ `~1 h` at `100%` review, zero extra 800 items, `M-15`) **before freezing prompts** so `atmosphere`/`mood` are tuned too.
       - **Checkpoint 4 (Frozen digest-selected random calibration slice):** Freeze prompts, criteria, and models, then run a **digest-selected random slice** (`sha256(entity_id)`, excluding all 500 tuning works) at `100%` review sized to yield **`>= 300` actual non-blank post-freeze outputs per `OutputKind`** (typically `~400–500` works / `~2,400–3,000` items ≈ `~12–15 h` at `18 s/item`; unbiased catalogue-wide error estimate).
    2. **Stage 2 (Per-field NIST double-sampling gate, diagnostic kappa, retest limit & empirical hour check — `M-10`, `M-12`, `M-16`):** Evaluate each `OutputKind` **independently** (a single weak field never fails or restarts passing fields):
       - **Published error & copying (per-field `300 → 600` double sampling, `n1 = n2 = 300`, `c1 = 6`, `r1 = 13`, `c2 = 12`, `r2 = 13`):** Gate the move from `100%` to `1%` strictly on **published error** and **zero copying**: **`0–6` bad in `300`** passes immediately; **`7–12` bad in `300`** (near miss) draws `300` more fresh random outputs of **that single `OutputKind`** (~1–1.5 h) and passes at **`<= 12` total bad in `600`** (`>= 13` fails); **`>= 13` in `300`** fails immediately.
       - **Diagnostic Cohen's kappa (`M-12`):** Record Cohen's kappa alongside all four confusion-matrix counts (TP/FP/FN/TN, TPR/TNR) in Stage 2 reports to diagnose and tune judge strictness, **not** as a blocking gate on any row of the review-gate table (avoiding the low-prevalence kappa paradox where `98%+` agreement still drops below `0.70`).
       - **Refusal rate warning (`M-12`, `M-16`):** Treat `> 2%` refusals on the 300-item calibration slice as a **warning** (re-checked over `>= 2,000` random outputs per `OutputKind` in Stage 3A below, with zero human review cost).
       - **Anti-p-hacking retest guard:** A failed `OutputKind` may be retested **only after a recorded prompt, criterion, or model change**, on a **fresh random slice** (~1.5–2 h for that single field), logging attempts per `OutputKind`, up to a maximum of **`3` retests per `OutputKind`** before adding that field to **`disabled_output_kinds`** and deferring it post-launch.
       - **Consistent reading-speed math & `30 h` soft warning:** At a consistent `18 s/item`, happy-path total pre-launch review is **`29–34 h`** (`18–23 h` Stage 1 including ~1 h pre-freeze feel review + `11.1 h` Stage 3 `1%` standing sample), checked empirically using Checkpoint 1's measured median seconds per `OutputKind`. **`30 h` is a checkpoint warning**: if Stage 2 projects `> 30 h` purely from human reading speed (while quality passes), either spread review over an extra week or add a non-essential `OutputKind` (e.g., `anime_spoilers`) to **`disabled_output_kinds`** and defer it post-launch rather than weakening the gate. Passing `OutputKind`s lower `AGENT_REVIEW_PERCENT` to `1%` (never `0%`).
    3. **Stage 3 (Two-step `digest_range` bulk fill + 500-work refill at `1%`, `NULL`-reason post-launch refusal batch rejection & `on` switch — `M-15`, `M-16`, `Q-13`, `Q-15`):**
       - **Stage 3A (First `>= 2,000` random outputs per `OutputKind`):** Run `FillBlankFieldsWorkflow` with a SHA-256 `digest_range` sized to yield **`>= 2,000` outputs per enabled `OutputKind`** (widening slightly if finished-only `anime_spoilers` is under 2,000), then perform **one quick manual check** of the automated refusal count per `OutputKind` (`> 2%`, e.g., `> 40/2,000` → add that `OutputKind` to `disabled_output_kinds` and restart worker for tuning).
       - **Stage 3B (Complement `digest_range` + 500-work tuning refill at `1%`):** Batch-reject every remaining unreviewed tuning `ai_draft` across **all 500 tuning works** with `decision_message = NULL`, then run `FillBlankFieldsWorkflow` on the complement `digest_range` **plus** all 500 tuning works with `ignore_due_wait = true` (already-approved fields skip via write-once; Checkpoint 1 reviewer-rejected fields keep their human reason; remaining tuning fields generate only ~20–25 sampled items at `1%` plus up to ~2% refused items instead of up to 2,400 items at `100%`). Review **100% of the `1%` standing sample (~2,220 items)** pre-launch and confirm standing-sample metrics remain within gate; open refused drafts stay unpublished (`NULL`) approval items and **carry over post-launch** (`agent_service.md:463, 844`), where they are **batch-rejected with `decision_message = NULL`** (so the field is omitted from `rejection_reasons` — never passing boilerplate or leaking older human reasons — while improved prompts/models retry them in the background per `:430`, accepting dropped proposed terms on rejected `atmosphere`/`mood` refusals per `:870`, with optional manual review for popular works). Switch `anime` branch mode from `fill_only` to **`on`** for steady-state refreshes and proceed to DNS cutover.
- **Pre-Milestone 5 Auth Prerequisite (Before Turning On Sign in with Apple — `Q-16`, `SDR-18`):**
  - Register Echora's outbound transactional email sender domain (Scaleway TEM / Brevo EU) with **SPF + DKIM** in **Apple's Private Email Relay** settings and verify in staging that both email verification codes and link/unlink security notices deliver cleanly (no bounces) to an Apple `is_private_email` relay address.

#### Top-5 3 AM Operational Runbooks (Actionable 60-Second Triage)
1. **Catalogue PostgreSQL Slow / Unreachable:** Check OVHcloud PG dashboard & PgBouncer queue → confirm `crates/backend` Bounded Stale-on-Error is serving hot pages → kill runaway SQL (`pg_terminate_backend`) or promote Standby / trigger PITR restore.
2. **BFF L1 Memory / Growth Valkey OOM (`moka` or M5 `auth_valkey`):** At Launch, verify `crates/backend` `moka` weigher cap & RSS (`kubectl top pod`); once Growth L2 Valkey is enabled, verify M5 `auth_valkey` is unaffected (isolated!) → restart/flush L2 Valkey pod (`FLUSHDB`) while Valkey lease lock warms keys safely.
3. **Qdrant Indexing Lag (`ANIME_EVENTS` `num_pending` spike):** Check `OutboxRowParked` and `ANIME_DLQ` alerts → scale up `vector_service` indexing replicas (or burst batch GPU pool) → inspect & replay parked/DLQ payloads after fixing root cause (`crates/backend` reads stay unaffected on `moka` TTLs).
4. **GPU / `vLLM` Saturation (`aiSearch` 503 spike):** Confirm Tier 3 bulkhead is protecting Tier 1 & Tier 2 → inspect `vLLM` KV-cache utilization & queue depth → scale `l40s-90` node pool `+1` (or temporarily switch `AgentService` provider config + model profile to the EU hosted LLM API if single GPU died).
5. **DDoS / Aggressive Scraper Spike:** Check Cloudflare WAF & `shed_total` metrics → tighten Cloudflare Managed Challenge / rate-limit rule (keeping `cf.client.bot` verified SEO crawlers allowlisted; Trusted Documents allowlisting is already active from Day 1 in production!).

### 12.5 Phase 12 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 12.1` — Per-Datastore RPO/RTO, 3-2-1 Cross-Provider Backup & Regional DR Tier — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A** — classify Milestone 5 `UsersService` PG & Catalogue PG as Tier-0 (`RPO < 5 min` for days 1–14 via OVHcloud Business PG continuous WAL PITR with cross-region replication, plus a nightly `age`-encrypted `pg_dump` uploaded to an independent **Cloudflare R2** bucket covering days 15–30 at `<= 24 h` RPO and `< $1/mo` for vendor-independent 3-2-1 protection), Qdrant, NATS & Temporal PG 16 as Tier-2 rebuildable, and any future L2 Valkey as ephemeral. Pair with quarterly automated restore verification drills in ephemeral staging and fast `OpenTofu` cross-region rebuild (`RTO < 4 h`) instead of paying 2× continuously for an idle second-region cluster (Option B).

#### `Decision 12.2` — 30-Day SLO Targets, Solo-Ops Paging & `99.9%` Graduation Policy — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 12.3 tiered 30-day SLO targets (`99.5%` Launch across the entire spec, fixing §2.2; `99.9%` triggered only by a paid availability commitment or sustained `>= 25k DAU` and gated behind all HA prerequisites: `>= 2` responders, `>= 3` CPU nodes across AZs, Standard Multi-AZ MKS control plane, 2-node Qdrant `RF=2`, and 3-node NATS `R3`), solo-operator alerting (only a `>= 15 min` external site-wide outage pages at night + Alertmanager `Watchdog` external heartbeat; all other burn-rate/canary alerts route to morning email until multi-person on-call exists), Error Budget release-freeze policy when Tier 1 hits `0%`, and Canary infrastructure alerts (`OutboxRowParked > 0`, `ANIME_DLQ`, backup CronJob `> 26 h`, PVC `> 80%`, TLS cert `< 14 d`).

#### `Decision 12.3` — Pre-Launch Manual Failure Checklist, Open-Model `k6` & Top-5 Runbooks — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 12.4 ephemeral-staging pre-launch validation gate — open-model Grafana **`k6` (`constant-arrival-rate`)** stress testing at `150–200%` expected peak to eliminate Coordinated Omission and calibrate `Decision 9.3` Tier 1/2/3 concurrency bulkheads on real OVHcloud hardware, paired with the **10-item manual pre-launch staging checklist** (stop `PostgresService` on 1 pod + globally proving Envoy `/health/upstream` + `50%` panic mode + SSR + auto-recovery, delay `VectorService` `2,000 ms`, restart single NATS pod, kill a `crates/backend` pod mid-request confirming `0` `502`s + OVHcloud CSI PVC reattach timing, validate Temporal Server on PostgreSQL 16 with `512` shards + `echora-temporal-ca` mTLS + seed-slice/sweep RAM/autovacuum sizing, run the 3-part `VectorService` CPU-vs-`l4-90` benchmark + `Qdrant` move-time / `crates/backend` RSS / hosted `qwen3.6-35b-a3b` trickle calibration, verify zero-error `cert-manager` + Reloader mTLS cert renewal, verify unsigned/wrongly signed `imgproxy` preset URLs return `403`, verify Zone-Level Custom AOP rejects any non-`echora-edge-aop-ca` client cert, and rehearse a coupled `web` → `backend` Helm rollback exercising the computed SDL + manifest guard; permanent `Chaos Mesh` deferred until an on-call rotation exists) — plus documented Top-5 operational runbooks. Phase 12 is complete.

### Study & Reference Links
- System Design Primer — [Availability in Numbers](https://github.com/donnemartin/system-design-primer#availability-in-numbers) · [Fail-Over](https://github.com/donnemartin/system-design-primer#fail-over) · [Replication](https://github.com/donnemartin/system-design-primer#replication)
- Google SRE Workbook — [Alerting on SLOs (Multi-Window Burn Rates)](https://sre.google/workbook/alerting-on-slos/) · [Error Budget Policy](https://sre.google/workbook/error-budget-policy/)
- PostgreSQL 18 & Backups — [Continuous Archiving and PITR](https://www.postgresql.org/docs/current/continuous-archiving.html) · [OVHcloud Managed PostgreSQL Backups & PITR](https://help.ovhcloud.com/csm/en-public-cloud-databases-postgresql-backups)
- Testing & Chaos — [Grafana k6 Open vs. Closed Models](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/) · [Chaos Mesh](https://chaos-mesh.org/docs/)

---

## Phase 13 — Cost Model (TCO) & Scale-Tier Evolution Roadmap

**Status:** `[Decided]`

*Verification notes (Phase 13 research — 2025–2026):*
- Verified **OVHcloud `en-ca` & EU Public Cloud Pricing**: `b3-32` (`8 vCores`, `32 GB` RAM: **`CA$0.3274/hr` / `CA$239/mo`** pay-as-you-go, `CA$203.15/mo` on 12-mo Savings Plan; `€149.36/mo` EU), `b3-64` (`16 vCores`, `64 GB` RAM: `CA$478/mo` / `€298.72/mo`), **`l4-90`** (`CA$1.20/hr` / **`CA$864/mo`**), **`l40s-90`** (`CA$2.20/hr` / `~CA$1,606/mo`), MKS Standard (`CA$0.15/hr` / `~CA$110/mo`), Managed PostgreSQL Business HA (`db1-4` `CA$222/mo`, `db1-7` `CA$444/mo`, `db1-15` `CA$887/mo` — 2 HA nodes), Managed Valkey (`~€47–€55/mo`), Load Balancer + GW (`~€28/mo` / `~CA$42/mo`), **OVHcloud AI Endpoints `qwen3.6-35b-a3b`** (`fp4`, `CA$0.27/M` in / `CA$1.85/M` out, `400 RPM`, no spend cap), **Scaleway Generative APIs `qwen3.6-35b-a3b`** (Paris, `€0.25/M` in / `€1.50/M` out, `-50%` Batches, token `user_monthly_budget`), and Startup Program (`€10,000` / `~CA$14,000` START credit, 12 mo, 0% equity — pending application once working app is ready).
- Verified **AWS Frankfurt (`eu-central-1`) Equivalent Benchmark**: `g6.xlarge` L4 GPU (`$734/mo`, only 16 GB RAM!), EKS (`$73/mo`), RDS PG Multi-AZ `db.m6i.xlarge` (`$591/mo`), NAT/EBS (`$60/mo`), plus CPU nodes & `€0.09–€0.11/GB` EU egress → **`~$1,860–$2,100+ USD/mo` (`~CA$2,600–$2,950/mo`)** (~1.6–1.8× OVHcloud with 5× less GPU-node RAM!).
- Verified **Self-Hosted Observability with OTel Collector Tail-Based Sampling**: Self-hosted **VictoriaMetrics + Grafana Tempo + Grafana Loki** inside K8s paired with OpenTelemetry Collector **`tail_sampling`** (100% of error & slow traces + 5% of healthy traces, generating **Span Metrics** *before* sampling so dashboards remain 100% accurate at `$0` external SaaS markup!).

### 13.1 Bottom-Up Monthly TCO Across 3 Scale Tiers (`OVHcloud MKS` Planning Estimates, Excl. Tax)

> **Pricing Disclaimer & Launch Philosophy:** All OVHcloud hourly/monthly prices and START Program credit figures below are **planning estimates** derived from public pricing and must be re-confirmed against the active OVHcloud account, chosen region (TBD), and Startup Program offer (not yet applied for). **Guiding principle:** keep initial Launch out-of-pocket costs lean while the user base grows, avoid architectural dead ends, and document the concrete scaling triggers and upgrade steps in §13.3 so moving up requires minimal friction.

| Component | Tier 1 — Launch (`1k–10k DAU`, M1–M2) | Tier 2 — Growth (`100k DAU`, M3+ Online LLM) | Tier 3 — Scale (`1M DAU`) |
|---|---|---|---|
| **K8s Control Plane (OVHcloud MKS)** | `CA$0` (`€0` Free 1-AZ `99.5%` SLO; optional Standard `~CA$110/mo` in RBX/PAR/MIL if surge upgrades chosen) | `~CA$110` (`CA$0.15/hr` Multi-AZ Standard `99.9%` SLA) | `~CA$110` (Multi-AZ Standard) |
| **CPU Worker Pool (Independently Sized — Stateless + Qdrant `Float16` + 1-Node NATS + Temporal + Full Obs w/ Traces)** | **`2 × b3-32`** (`8 vCores`, `32 GB` each, with `PriorityClass` tiers): **`~CA$478`** (`€299`; `~CA$406` on 12-mo Savings Plan). *First scale-up: `3 × b3-32` (`~CA$717`) once credits/growth hit!* | `4–5 × b3-32` (incl. 2-node HA Qdrant `RF=2` + 3-node NATS `R3` + L2 Valkey): **`~CA$956–$1,195`** (`€600–€747`) | `10–15 × b3-32` / `b3-64` (multi-AZ HPA + sharded Qdrant): **`~CA$2,390–$3,585`** |
| **Load Balancer + Gateway / IP** | **`~CA$42`** (`€28`) | **`~CA$70`** (`€48`) | **`~CA$140`** (`€95`) |
| **Catalogue PostgreSQL (OVH Managed Business HA, 19 or 18 fallback)** | `Business db1-4` or `db1-7` (2-node HA): **`CA$222–$444`** (`€150–€300`) | `db1-15` Primary + Standby + **1 Streaming Read Replica**: **`~CA$1,330`** (`€900`) | Large Primary + Standby + 2–3 Read Replicas: **`~CA$2,600+`** |
| **Temporal PostgreSQL 16 (`R-20`)** | **`CA$0` extra** *(dedicated 1-pod in-cluster PG 16 StatefulSet + PVC inside CPU pool)* | **`CA$0`–`CA$87`** *(optional graduation to OVHcloud Managed PG Essential `db1-4`, `~€54/mo`)* | **`~CA$87–$222`** (Managed Essential or Business HA PG 16+) |
| **Users PG + Auth Valkey (M5 Isolated)** | **`CA$0` extra for PG** *(separate logical `users_db` on same PG cluster)* → `+CA$75` (`€50`) Managed Valkey when M5 ships | **`~CA$520`** *(graduate `users_db` to dedicated physical PG cluster + Managed Valkey HA once CPU/contention trigger fires)* | **`~CA$1,200+`** (scaled physical Users PG + Valkey Cluster) |
| **Search Compute (`VectorService`, `R-10`, `Q-02`)** | **Path 1 (CPU clears `<= 300 ms` P50 staging bar):** **`CA$0`** *(runs on CPU pool)*<br/>**Path 2 (GPU needed):** `1× dedicated l4-90`: **`~CA$864`** (`CA$1.20/hr`) | `1× dedicated l4-90` (`~CA$864`) or dedicated CPU search pool (isolated from `vLLM`) | Dedicated search GPU / CPU pool (`~CA$1,728`) |
| **LLM Compute (`Q-03` / `F-13`)** | **Initial bulk fills:** self-hosted (local or rented GPU; Scaleway Batches `~€500–€550` works option)<br/>**M1–M2 ongoing trickle (EU pay-per-token `qwen3.6-35b-a3b`, OVHcloud AI Endpoints or Scaleway Paris):** **`~CA$15–$25`** *(measured in staging; zero LLM GPU nodes at Launch!)* | **M3+ Online LLM (`Discover`):** EU serverless LLM API at low volume OR `1–2× dedicated l40s-90` behind **`llm-d`** (`~CA$1,606–$3,212`) | `4–8× l40s-90`/`h100` behind **`llm-d`**: **`~CA$6,424–$12,000+`** |
| **Edge CDN + Images + Object Stores + 3-2-1 Backups** | Cloudflare Free (`$0`, Zstd + 1 Compression Rule) + BunnyCDN `600 GB` (`CA$8`) + OVH S3 (`~CA$1`) + R2 DR (`$0–$3`): **`~CA$11`** | Cloudflare Free/Pro (`$0–$28`) + BunnyCDN `6 TB` (`CA$85`) + OVH S3/R2 (`CA$6`): **`~CA$91–$119`** | Cloudflare Pro/Biz + BunnyCDN `60 TB` (`CA$420–$840`) + OVH S3/R2: **`~CA$500–$900`** |
| **Observability (VictoriaMetrics + Tempo + Loki + Grafana + OTel Tail-Sampling)** | **`CA$0`** *(self-hosted single-node in-cluster w/ full traces, `background-normal` priority)* | **`CA$0`** *(self-hosted in-cluster)* | Dedicated small obs node: **`~CA$239`** |
| **Estimated Monthly Total** | **Path 1 (Zero GPUs, CPU search):** **`~CA$763–$1,005/mo`**<br/>**Path 2 (`+ l4-90` search GPU):** **`~CA$1,627–$1,869/mo`**<br/>*(12-mo Savings Plan trims `~CA$72/mo` on `2 × b3-32`; START credits pending application!)* | **`~CA$5,500–$7,400/mo`** *(with dedicated `l40s-90` LLM + `l4-90` search; significantly lower if M3 stays on EU serverless LLM API!)* | **`~CA$15,400–$22,000+/mo`** *(`~CA$0.015–$0.022 / DAU / mo`)* |

#### Cloud-to-Cloud Launch Sanity Check (Same Footprint: M1–M2 Launch w/ Optional Search GPU + HA PG + K8s + CDN)
| Cloud Option | Launch Monthly Estimate | Notes |
|---|---|---|
| **OVHcloud MKS (Before / Under START Credits — Planning Est.)** | **`~CA$763–$1,005/mo`** (Path 1, zero GPUs) or **`~CA$1,627–$1,869/mo`** (Path 2, `+ l4-90`); `CA$0/mo` if START credits are granted | Unmetered EU traffic (incl. Cloudflare egress) + `$0` OVH Object Storage API/egress fees |
| **Post-Credit Lean Escape Hatch (`Scaleway Kapsule` + `CloudNativePG` + EU Serverless LLM API)** | **`~CA$450–$550/mo`** (`~€300–€370/mo`) | Rock-bottom out-of-pocket spend if minimizing cash burn before revenue catches up |
| **AWS Frankfurt (`eu-central-1`: EKS + `g6.xlarge` + Multi-AZ RDS + Egress)** | **`~CA$2,600–$2,950/mo`** (`~$1,860–$2,100 USD`) | ~1.5–1.8× pricier (with L4), steep egress & Extended Support fees |

### 13.2 Top 4 Cost-Optimization Levers (Built Into Our Architecture)

1. **Observability Without the Datadog Tax (`Decision 13.1`):** Self-host **VictoriaMetrics** (much lower RAM than Prometheus) + **Grafana Tempo** + **Grafana Loki** inside K8s (under strict resource limits and `echora-background-normal` priority), fronted by an **OpenTelemetry Collector** running **`tail_sampling`**:
   - Generate **Span Metrics** *before* sampling (so request rate, error rate, and P95/P99 SLO dashboards are **100% exact**!).
   - Keep **100% of error traces & slow traces (`> 500 ms`)**, and keep **5% of healthy fast traces** (cutting trace storage & ingest by **~90–95%** with zero loss of debugging signal!).
2. **Zero-GPU Launch Elasticity (`Q-02`, `Q-03`, `F-13`):**
   - Run initial bulk AI fills self-hosted (or optional Scaleway Batches) and ongoing M1–M2 post-launch writes on an **EU pay-per-token open-weight API** (`qwen3.6-35b-a3b`, `~CA$15–$25/mo` — eliminating idle GPU spend and weekly resize/reaper automation!), and optimize + **benchmark `VectorService` on real OVHcloud CPU nodes** (`<= 300 ms` P50 launch bar) before paying `~CA$864/mo` for an always-on `l4-90` search GPU!
   - When Milestone 3 launches interactive `Discover` (`aiSearch`), keep measuring pay-per-token EU API spend vs. dedicated `l40s-90` (`~CA$1,606/mo`) before committing to 24/7 LLM GPU hardware.
3. **Zero-Egress-Shock Image Pipeline (`Decision 8.1` & `8.2`):** Private OVHcloud Object Storage (`$0` API/egress) + self-hosted `imgproxy` (AVIF/WebP 70% smaller!) + BunnyCDN (`$0.01/GB`, dropping to `$0.005/GB` Volume Network at Scale) keeps `6 TB/mo` Growth media under **`CA$95/mo`** (vs. `CA$750+/mo` on AWS S3 + CloudFront!).
4. **TypeSafe Jev & M5 AI Taste Summary Guardrails:**
   - Cache Jev rerank results per user taste-profile hash (`15–30 min`), make M5 `generateTasteSummary` strictly **user-triggered** (rate-limited to `1/day`), and enforce billing alerts / token budgets!

### 13.3 Measurable Tier Graduation Triggers & Scale-Up Playbook (Upgrade ONLY When Metrics Prove It!)

Never guess when to scale up — only pay for the next tier when a concrete metric crosses its trigger for **3+ consecutive days** (each step below documents both the expected scaling complication and the exact playbook):

| Upgrade Action | Concrete Metric Trigger / Scaling Friction | Concrete Playbook (What You Turn On) |
|---|---|---|
| **Expand CPU pool (`2 → 3 × b3-32`)** | START credits land, upgrade-window search pause becomes unacceptable, OR cluster memory requests `> 75%` of `2 × b3-32` | Bump `desired_nodes = 3` in `infra/modules/ovh-mks` (`+CA$239/mo` → `~CA$717/mo`); gives true N+1 headroom (no background pod preemption during upgrades) and unlocks 3-node NATS JetStream (`R3`) |
| **Add `crates/backend` replicas** | Pod CPU `> 65%` OR Tier 1 in-flight `> 70%` | K8s HPA adds pods automatically (`2 → 4 → 8`); headless DNS `balance_channel` picks up new downstream replicas within `15–30 s` |
| **Split `enrichment_service` fetch vs. merge (`Q-09`)** | Merge queue latency rises while `enrichment_service` stays pinned at `replicas: 1` (`strategy: Recreate`) for polite provider pacing | Deploy 1-replica `enrichment-fetch` (`strategy: Recreate`, `ENRICHMENT_FETCH_SERVICE_ADDRESS`) + horizontally scaled `enrichment-merge` (`ENRICHMENT_MERGE_SERVICE_ADDRESS`) — already supported by `update_service` |
| **Move `VectorService` search from CPU to `l4-90` (`Q-02`, `SDR-05`)** | Staging misses `<= 300 ms` P50 (or queues at `3.5 req/s`) **after** trying `SDR-04` Option B 100-ID `moka` cache, OR live search P50 `> 300 ms` / CPU search pod saturates | First enable `SDR-04` Option B (cache 100 ranked IDs in `moka` `~60 s` to skip Load More BGE-M3 re-embedding); if still over budget, provision `1× dedicated l4-90` (`~CA$864/mo`) isolated for `vector_service [search]` alone (`< 80 ms` P50 / `< 150–200 ms` P99, tighten deadline to `600 ms`) and recalibrate `BACKEND_VISUAL_SEARCH_MAX_INFLIGHT` |
| **Add Catalogue Postgres Streaming Read Replica (`-ro`)** | Primary CPU `> 50%` sustained OR P95 read query `> 80 ms` | Provision 1 OVHcloud Read Replica + enable `postgres_service` `-ro` pool (respecting `R-08` primary-only `Get*` + `10 s` lag fallback) |
| **Add Shared L2 Valkey for `crates/backend`** | `crates/backend` replicas `> 4` OR Postgres CPU `> 50%` sustained | Plug `ValkeyCacheStore` behind `CacheStore` trait (`redis 1.0+` + SWR lease lock) |
| **Upgrade to `99.9%` HA Tier (Qdrant `RF=2`, 3-Node NATS, Multi-AZ MKS)** | Paid availability commitment OR sustained `>= 25k DAU` *(requires `>= 2` responders)* | Upgrade to Standard Multi-AZ MKS (`~CA$110/mo`, Cilium + surge upgrades), `>= 3` CPU nodes across AZs, 2-node Qdrant (`RF=2`), 3-node NATS (`R3`) |
| **Add Argo CD GitOps Controller** | Second permanent cluster OR second active deployer | Install Argo CD over the existing Golden Helm Chart + `values-*.yaml` |
| **Move Temporal PostgreSQL 16 to Managed DB (`R-20`)** | In-cluster PG 16 disk/autovacuum/upgrade maintenance becomes noisy (or lossless timers become an SLA requirement) | Migrate Temporal DB to **OVHcloud Managed PostgreSQL Essential `db1-4` (PG 16, `~CA$87/mo`)** (or Business HA for lossless timers) |
| **Graduate AI Inference from EU Hosted API → Self-Hosted `vLLM` + `llm-d` (`R-10`, `F-13`)** | Monthly hosted token bill approaches dedicated GPU cost (`> ~CA$1,200/mo`) OR Milestone 3 `Discover` P95/quota triggers; then `vLLM` KV-cache `> 80%` OR Tier 3 shed `> 1%` | Switch `agent_service` provider config + model profile (measured once!) to `1× dedicated l40s-90` (`~CA$1,606/mo`); add 2nd dedicated `l40s-90` + activate **`llm-d` `InferencePool` + Envoy EPP** (`Decision 7.3`) when trigger fires |
| **Move M5 Auth/Sessions to Managed Valkey HA** | Milestone 5 user accounts launch | Provision isolated OVHcloud Managed Valkey (`noeviction` + HA); host `users_db` as a separate logical DB on the existing OVHcloud PG cluster (`CA$0` extra PG cost!) |
| **Split `users_db` onto Dedicated Physical PG Cluster** | Shared PG cluster CPU `> 50%` sustained OR noisy-neighbor contention (`~50k+ DAU`) | Move `users_db` onto its own physical OVHcloud PG cluster (`< 1 h`, zero code changes — already isolated logical DB + role!) |
| **Month-1 Full-Stack Ops Review & Offload Ladder (`Q-12`)** | Full-stack solo upkeep (MKS, Public + Internal Envoy, Qdrant, Temporal + PG 16, NATS, VictoriaMetrics/Loki/Tempo/Grafana/OTel) exceeds **`3 hrs/week`** over 4 consecutive weeks *(author ceiling `~10 hrs/week`, steady-state target `<= 2–3 hrs/week`)* | Offload the noisiest self-hosted component in priority order: **(1)** move Temporal PG 16 → Managed Essential `db1-4` (`~CA$87/mo`, PG 16 confirmed available); **(2)** prune self-hosted observability retention/traces or move metrics/logs to managed; **(3)** MKS Free → Standard (`~CA$110/mo`, surge upgrades) — **note:** in a Free region (`GRA`/`SBG`/`DE1`/`UK1`/`WAW1`) this is a planned cross-region cluster migration (not a toggle), and drops out if Launch already selected a Standard region (`RBX`/`PAR`/`MIL`) per `Q-07` |
| **Revisit Refresh-Hint Admission / Provider Budgets (`Q-09`)** | `update_service.refresh_hint.requests` `dropped_rate_limit / (accepted + dropped_rate_limit)` **`> 15%` for 7 consecutive days** *(reviewed after Month 1)* | **(1)** Check `crates/backend`'s `client = browser | flagged_bot` aggregate attribute (never per-IP) and tighten Cloudflare bot rules if automated JS clients dominate; **(2)** if drops are real visitors, revisit the `3 / min` cap alongside per-provider RPS budgets and future provider-quota rebalancing across anime, episode tracking, and characters (`update_service.md`) |
| **Rotate Character-View Dedupe Tables / Decouple View Ingestion** | `character_view_daily_dedupe` daily `DELETE` shows up in autovacuum lag, OR `RecordCharacterViews` P99 impacts `update_service` refresh RPC budgets, OR view writes become a visible share of primary WAL | **(1)** Switch `character_view_daily_dedupe` from daily `DELETE` to per-day rotated `UNLOGGED` tables dropped whole the next day (confirming PG 18/19 `UNLOGGED` partition support at build time); **(2)** decouple view ingestion off `update_service` (e.g., dedicated lightweight NATS consumer) |
| **Activate Post-Credit Lean Mode (If Needed)** | Month 10 of OVHcloud START credits AND monthly revenue `< CA$2k` | Migrate PG → `CloudNativePG` (`< 1 day`) &/or keep `AgentService` on EU serverless LLM API until revenue scales! |

### 13.4 Phase 13 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 13.1` — Observability Cost Model (Self-Hosted OTel Tail-Sampling vs. Managed SaaS) — `[Decided]` → Option A

> **Decision (`[Decided]`):** Adopt **Option A (Self-Hosted Full-Traces Launch Stack)** — run a single-node in-cluster **VictoriaMetrics + Grafana Loki + Grafana + Grafana Tempo (full traces from Launch, strictly with OTel Collector `tail_sampling`: exact Span Metrics computed before sampling, keeping 100% of error & slow `> 500 ms` traces and 5% of healthy fast traces)** under explicit Kubernetes CPU/RAM limits and **`echora-background-normal` `PriorityClass`** so monitoring cannot starve `echora-serving-critical` pods during 1-node upgrades, paired with an external **uncached BFF synthetic check (`POST /graphql` read)** and an Alertmanager continuous `Watchdog` heartbeat. Measure actual active series in staging before ever evaluating Grafana Cloud Free's `10k`-series cap. Rejected Option B (assuming Grafana Cloud Free fits unproven cluster series counts).

#### `Decision 13.2` — Full TCO Model, Post-Credit Escape Hatch & Measurable Graduation Triggers — `[Decided]`

> **Decision (`[Decided]`):** Locked the Section 13.1–13.3 planning TCO roadmap — running on **OVHcloud MKS** (region TBD, START credits pending application, all prices re-confirmed at onboarding), launching lean on **`2 × b3-32` (`~CA$478/mo`)** with `PriorityClass` tiers (`requests == limits` on serving pods; PDBs strictly on multi-replica Deployments; `enrichment_service` pinned to `replicas: 1` with `strategy: Recreate`; `review_page` `P-ECHO-15` in pre-prod and prod from Launch), running **zero GPUs at Launch** when OVHcloud CPU staging clears `<= 300 ms` P50 (`~CA$763–$1,005/mo` Path 1 vs. `~CA$1,627–$1,869/mo` Path 2 with `l4-90` at `CA$864/mo`), using a two-mode AI writing split (self-hosted or Scaleway Batches bulk fill + EU pay-per-token `qwen3.6-35b-a3b` trickle at `~CA$15–$25/mo`, same model & quantization across both — zero weekly GPU resize/reaper automation!), hosting Temporal on a dedicated in-cluster PostgreSQL 16 StatefulSet (`CA$0` extra until Managed Essential graduation triggers), hosting `catalogue_db` and Milestone 5 `users_db` as separate logical databases with isolated roles & PgBouncer pools on **one** OVHcloud Managed PostgreSQL cluster (19 if `STABLE` + extensions verified at the §11.2 pre-fill gate; else 18 fallback), maintaining the lean post-credit escape hatch (`CloudNativePG` + EU serverless LLM API / portable `Scaleway Kapsule` at `~CA$450–$550/mo`), and documenting every measurable 3-day scaling trigger and step-by-step playbook in §13.3. Phase 13 is complete.

### Study & Reference Links
- System Design Primer — [Performance vs. Scalability](https://github.com/donnemartin/system-design-primer#performance-vs-scalability) · [Latency vs. Throughput](https://github.com/donnemartin/system-design-primer#latency-vs-throughput)
- OpenTelemetry & Observability — [Tail Sampling Processor](https://opentelemetry.io/docs/concepts/sampling/#tail-sampling) · [VictoriaMetrics](https://docs.victoriametrics.com/) · [Grafana Tempo](https://grafana.com/docs/tempo/latest/)
- Cloud & Storage Pricing — [OVHcloud Public Cloud Pricing (CA)](https://www.ovhcloud.com/en-ca/public-cloud/prices/) · [OVHcloud Startup Program](https://startup.ovhcloud.com/en-ca/) · [Scaleway Pricing](https://www.scaleway.com/en/pricing/) · [Cloudflare R2 Pricing](https://developers.cloudflare.com/r2/pricing/) · [Bunny.net Pricing](https://bunny.net/pricing/)

---

## Appendix A — Verified References & Official Documentation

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
- `axum` (`https://docs.rs/axum`) · `async-graphql` (`https://async-graphql.github.io/async-graphql/en/`) · `tower` & `tower-http` (`https://docs.rs/tower-http`) · `tower_governor` (`https://docs.rs/tower_governor`) · `moka` (`https://docs.rs/moka`) · `hmac` / `sha2` (`https://docs.rs/hmac`) · `redis` *(Growth L2 / M5 `users_service`)* (`https://docs.rs/redis`) · `tonic` (`https://docs.rs/tonic`) · `utoipa` (`https://docs.rs/utoipa`) · `imagesize` (`https://docs.rs/imagesize`) · `tokio-util` (`https://docs.rs/tokio-util`) · `opentelemetry-http` (`https://docs.rs/opentelemetry-http`)

---

## Appendix B — Cross-Doc Sync Ledger (`X-01`–`X-13`)

> **Lifecycle Rule:** Delete each row in the PR that updates its target sibling doc(s) or code, and delete this appendix once empty so `backend_service.md` stays a pure architecture specification rather than a historical to-do list.

### B.1 Pre-Milestone 1 Sync Gates (Before M1 Implementation / Launch)
| Conflict ID | Target Sibling Doc(s) / File(s) | Exact Sync Required | Owning PR / Milestone |
|---|---|---|---|
| **X-01** | `Architecture Index.md`, `Architecture Overview.canvas`, `update_service.md`, `frontend_plan.md`, `AGENTS.md` | Replace direct BFF → Temporal `:7233` calls with stateless `refreshHintToken` + `POST /api/v1/refresh-hint` → `UpdateService.RequestRefresh` (`:8006`, with `:8006` readiness drain separation during Worker Versioning); in `Architecture Index.md`, update both **PostgreSQL Service** and **Update Service** status rows from `Planned` to `Built` and update the build order (`GraphQL or REST` undecided → `GraphQL` decided); in `update_service.md`, set AniDB cycle from `110` to `82` days under section `"Refresh cadence"`, lower AniList's **catalogue GraphQL fetcher** (`anilist_fetcher.py`) rate from `0.50` to **`0.13 pages/s`** (`<= 25 req/min` at 3 req/page under AniList's degraded `30 req/min` cap; configurable; measure daily AniList works + character page volume pre-M5; add configurable `X-RateLimit-Remaining` reserve pausing `60 s` for M5 shared-IP priority, `H-07`), document `enrichment_service` `replicas: 1` + `strategy: Recreate` under section `"One fetch process per provider"`, and record the §1.3 MAL/AniSearch sweep-overlap capacity math + `update_service.sweep.oldest_overdue_seconds` (no `provider` label, `> 72 h`), `update_service.provider.last_success_timestamp_seconds{provider}` (all 8 providers, PG-loaded, `> 36 h` AniDB / `> 24 h` others, silenced when due count is `0`), and `update_service.provider.paused{provider}` (`> 50%` of 7 days) alerts (`M-03`, `M-06`) & pre-standalone-page cap recalculation. Add `crates/backend` (`:8000`/`:8007`) and `update_service` (`:8006`) to `AGENTS.md` **in the code PRs that create them** (not ahead of code). | Docs sync PR (arch docs) + `crates/backend` & `RequestRefresh` code PRs (`AGENTS.md`) |
| **X-02** | `Architecture Index.md`, `Architecture Overview.canvas` | Remove Redis DB 3 L2 cache and NATS `ANIME_EVENTS` invalidation from M1 `crates/backend` (`moka`-only `384 MiB` in `1 GiB` pod, `45 s`/`60 s` SWR). | Pre-M1 architecture docs sync PR |
| **X-04** | `agent_service.md`, `Architecture Overview.canvas` | Replace Compose + shared-GPU `vLLM` + `"no hosted model"` with OVHcloud MKS K8s, strict zero GPU sharing, two-mode AI writing (self-hosted or Scaleway Batches bulk fill + EU pay-per-token `qwen3.6-35b-a3b` trickle using the same model/quantization & judge measurement on the post-launch endpoint), `review_page` (`P-ECHO-15`) running in both pre-prod and prod from M1, and the §12.4 **branch-agnostic runnable 3-stage AI fill gate (`C-02`, `H-06`, `M-09`, `M-10`, `M-12`, `M-13`, `M-15`, `M-16`, `M-18`, `Q-08`, `Q-13`, `Q-14`, `Q-15`)**: per-branch mode (`off | fill_only | on`), **`AgentConfig.disabled_output_kinds: frozenset[OutputKind]`** (validated at start refusing unknown kinds & `feel_terms`, read only in activities for replay determinism; ends pass if every branch field is disabled; to re-enable a deferred kind post-launch, set the branch to `fill_only`, remove the kind from `disabled_output_kinds`, and set its `AGENT_REVIEW_PERCENT = 100` in one config change and restart, run tuning + `300 → 600` calibration passes, then lower it to `1%`, set the branch back to `on`, and hand-start `FillBlankFieldsWorkflow` [which also fills works that arrived during the pause]), generic `FillBlankFieldsWorkflow` inputs (`entity_ids` list or SHA-256 `digest_range` [activity filter vs. `ListBlankFieldEntities` SQL input open in `agent_service.md`], `from_fill_pass = true` on `RunAgentBranchWorkflowInput`, and `ignore_due_wait: bool = false` skipping **only** the 7-day cooldown clock while preserving open-approval/finished-only/unaired/`UPCOMING` guards) so `prepare_agent_branch_run` allows `fill_only` branches only from the fill pass (plus test proving refresh-started runs exit immediately); while a feel list is empty, `SaveAiFieldOutcomes` saves empty pre-list `atmosphere`/`mood` drafts directly regardless of `AGENT_REVIEW_PERCENT` (storing proposed terms, writing **no `anime_field_ai_value` row**, and **keeping the attempt row**), building the feel list across all 500 stratified tuning works before a **100-work** `ignore_due_wait = true` pre-freeze feel refill (`:880` applies only to fields that already hold a value); remove `kappa` as a gating threshold from **all three rows** of `agent_service.md`'s review-gate table (`"Review all to a sample"`, `"A sample to the floor"`, and `"Back to review all"`, rewording `"which is why both are required"` while keeping kappa + 4 confusion-matrix counts as diagnostics) and gate per `OutputKind` on **`300 → 600` published error** (`c1 = 6, r1 = 13, c2 = 12, r2 = 13`) and **zero copying**; run Stage 3A (`digest_range` yielding `>= 2,000` outputs per kind → manual refusal check, disabling via `disabled_output_kinds` if `> 2%`) then Stage 3B (complement range + batch-rejecting remaining unreviewed tuning drafts across all 500 works with `decision_message = NULL` and refilling them with `ignore_due_wait = true` at `1%`); retests only after recorded prompt/criterion/model change on fresh random slices (logged, max `3` retests before disabling that `OutputKind`); batch rejections store **`decision_message = NULL`** and **"latest rejected item" reads the latest item even when `decision_message IS NULL`** so older human reasons never leak onto later retries; decoupled offline `Pydantic Evals` harness (see `agent_service.md` `## Still Open`). **`F-13` 7-day `agent-model` `schedule_to_close` timeout item is closed** (removed the weekly pause; do **not** add a 1-week timeout). | Pre-M1 (before initial AI fill / M1 deploy) |
| **X-07** | `Database Schema.md`, `echora_contracts.md` | Document `anime_search_name` (`is_nsfw`, `fastupdate = off`, UTF-8/ICU `SHOW lc_ctype`, 2-char CJK start-only limit — `pg_bigm` unavailable on OVHcloud), `CHECK (merged_at IS NULL OR is_nsfw IS NOT NULL)` on `anime` (`SDR-07`), `mirrored_image` + `mirrored_image_status`, `provider_page_statistics_history` (`anime_statistics` pre-update diff + `ON CONFLICT DO NOTHING` + `20M`-row yearly partition trigger), `anime.popularity_members` + `total_scored_by`, `COALESCE` sentinel partial browse indexes (including `'infinity' ASC, id ASC`), `anime_image.position` **only** (no `provider` column; `anime.proto` untouched for images), `optional string title = 12` on `Episode` in `anime.proto` (**passes `buf breaking` (`WIRE`); no skip**), additive `EntityVersion.is_nsfw = 3` on `ListEntityVersions` (`M-05`), `ResolveCompanyIds` (`M-08`), Post-M1 dedicated **`character_view_total(character_id PK, view_count BIGINT)`** table (`M-07`, replacing `character.view_count` column) + monthly-partitioned `character_daily_views(character_id, view_day, view_count)` (12 months daily → `character_monthly_views(character_id, view_month, view_count)` + `DETACH`/`DROP PARTITION`) + `UNLOGGED` `character_view_daily_dedupe(view_day, dedupe_hash)` (`INNER JOIN character_visible` returning `dropped_count`; `01:00 UTC` `DELETE WHERE view_day < current_date` [`<= 25 h` retention]; excluded from R2 dumps via `--no-unlogged-table-data`; `P-ECHO-23` character merge count bookkeeping), **`ECHO-134` ahead of the pre-production fill (`H-02`)** including changing the two conflicting-xref `Error::invalid_argument` calls in `crates/postgres_db/src/anime_relations.rs` to the precondition error variant (`FAILED_PRECONDITION` via `map_db_error`, updating `Database Schema.md:1460` wording), **30-day reversible anime merges (`H-03`, `H-05`, `H-08`, `M-11`, `Q-11`)** (`is_permanent = bool_and(deleted_at + interval '30 days' <= now())` across walked hops; record moved provider page links **and removed partial source links** from the first merge; **pre-M1 launch** outermost-first reviewed `UnmergeAnime` valid strictly while `now() < deleted_at + interval '30 days'`, returning `FAILED_PRECONDITION` when `merged_into_anime_id IS NULL`, moving provider page links back through `apply_source_owner_changes` with `relating_rows` [so third-party incoming relations move graph edges back], restoring recorded partial source links through existing partial-source write rules, clearing `deleted_at`/`merged_into_anime_id` while **preserving `merged_at`** and retained details for immediate visibility, clearing `merged_record_hash = NULL` and setting `merge_requested_at = now()` on **both** the restored work and the survivor [so normal `save_anime` + `restore_deleted_episodes_batch` rebuilds relations, edges, and original `episode_id`s], deleting survivor AI rows written since the merge [`DELETE FROM anime_field_ai_value WHERE anime_id = <survivor> AND written_at >= <loser deleted_at>`], clearing the corresponding visible survivor fields [`anime.synopsis`, `anime.plot`, `anime.setting`, `anime.spoilers`, `anime_atmosphere`, `anime_mood`] via the existing correction rule [`agent_service.md:1071`, raising `version` and emitting `.updated`], rejecting open survivor `ai_draft` items created since `loser.deleted_at` with existing `approval_request.status = 'rejected'`, `decision_message = NULL`, and the unmerge workflow as `decided_by`, deleting survivor `anime_feel_proposal` rows with `proposed_at >= loser.deleted_at`, requesting immediate refresh of both works, and emitting outbox notices for Qdrant and M5 `users_service` merge-reconciliation reversal; day-30 purge acquires the ascending-ID row lock [`anime_links.rs:834`] and re-checks `deleted_at + interval '30 days' <= now()` under the lock; add regression tests merging a >30-day-old `merged_at` work asserting `is_permanent = false`, and unmerging with unchanged provider data asserting exact restored `episode_id`s/relations/edges, a third work relating to the moved page, a partial-source page claimed elsewhere, cleared visible survivor AI fields [respecting active corrections], rejected merged-period `ai_draft` items, and deleted merged-period `anime_feel_proposal` rows), switch the four consumer sample queries (`"Premiering this week"`, `"What airs on Sundays"`, the character's works through `character_animeography`, and `"Works by genre"`) to `anime_visible` (leaving the internal due and merge-requested queries reading `anime`), and replace unconditional `"PostgreSQL 19+ required"` with the §11.2 pre-fill OVHcloud `STABLE` + extension gate and PG 18 fallback (`upsert_company_by_xref` + Compose/CI switch before pre-prod DB creation). | M1 migrations & proto PRs (unmerge before M1 launch) |
| **X-08** | `event_driven_architecture.md`, `postgres_integration_architecture_decision.md`, `docs/qdrant_payload_filters.md` | Align launch NATS (`1` pod `R=1` → `3`-node `R=3` on `>= 3` CPU nodes), daily Qdrant snapshots (`< 15 min` RTO), `VectorService` reading mirrored S3 keys (`image_embed_hash` over mirrored SHA-256 keys), **derived episode/character `is_nsfw` propagation & repair (`H-04`, `M-05`)** (character `is_nsfw` uses **`all` visible linked works** [`COALESCE(bool_and(a.is_nsfw), false)` over `character_animeography` → `anime_visible`], not `any`; `PostgresService` sets **`derived_flags_changed: bool`** on the anime outbox event in the same transaction [always `true` on merge/delete/unmerge] and emits only the anime event — zero per-episode/per-character outbox fan-out; when set, `VectorService` runs 1 idempotent filtered Qdrant `set_payload` call [`anime_id = X`] for episodes and refreshes linked characters from PostgreSQL at apply time, both bypassing version checks; `EntityVersion` gains `bool is_nsfw = 3` and `VectorService` alone owns the `derived_payload_hash` recipe so `ECHO-121` repairs payload drift even when `version` matches), and in `postgres_integration_architecture_decision.md` ("Backups and Restore") sync the finalized §12.2 restore order: stop catalogue writers (`update_service`, `review_page`) and wait for writer pod deletion (`kubectl wait --for=delete`) → record old `postgres_service` pod names & `helm upgrade --wait` `postgres_service` to the restored DB pool (relay on) → `kubectl wait --for=delete` on the old `postgres_service` pods → run `ECHO-121` comparison job to completion → restart catalogue writers (`SDR-09`, `SDR-17`). In `docs/qdrant_payload_filters.md`: rename `nsfw` → `is_nsfw` and `duration` → `duration_seconds` now to match `qdrant_config.py`; add `company_ids`, `themes`, and `episode_count` in the `GAP-5` PR that creates their indexes. | Pre-M1 docs sync PR + `GAP-5` / `GAP-11` code PRs |
| **X-09** | `Architecture Index.md`, `temporal_infrastructure.md` | Document Temporal running on its own dedicated in-cluster **PostgreSQL 16** StatefulSet (`numHistoryShards = 512`, `7-day` retention, `echora-temporal-ca` mTLS) instead of sharing Catalogue PG 19. | Pre-M1 infra / Temporal docs PR |
| **X-10** | `ingestion_pipeline.md` | Sync production object storage to **OVHcloud Object Storage** with **Cloudflare R2** for off-provider 3-2-1 backups (final); development uses the S3-compatible store selected by `ECHO-180`, and every service accesses object storage strictly through the S3 API (archived MinIO removed). | Pre-M1 infra / ingestion docs PR (and `ECHO-180` closure) |
| **X-11** | `docs/observability.md`, `libs/observability` (`AioServerInterceptor`) | Align `99.5%` launch SLO (`99.9%` graduation triggers) plus both **Tier 1 Core Catalogue Latency** (`P99 < 300 ms` Launch / `< 200 ms` post-graduation) and **Tier 2 Search Latency** (`P99 < 1,000 ms` provisional Launch CPU / `< 200 ms` GPU, non-paging email alert), add **`update_service.sweep.oldest_overdue_seconds`** (no `provider` label, non-paging alert `> 72 h`), **`update_service.provider.last_success_timestamp_seconds{provider}`** (all 8 providers, PG-loaded, `> 36 h` AniDB / `> 24 h` others, silenced when due count is `0`), **`update_service.provider.paused{provider}`** (default `0`, alert `> 50%` of 7 days, `M-03`, `M-06`), and **`update_service.character_views_dropped_total`** (`M-07`), switch metrics backend from Prometheus/Alertmanager to **VictoriaMetrics**, replace `10%` probabilistic sampling with OTel `5% / > 500 ms` tail sampling (Tempo + Loki), add a production row to the §5 retention table matching §12, and update `AioServerInterceptor` from `response.error` to real gRPC status codes + `google.rpc.ErrorInfo` in lockstep with `R-03`. | Pre-M1 docs sync PR + `R-03` `VectorService` PR |
| **X-12** | `frontend_plan.md`, `echora_contracts.md`, `postgres_integration_architecture_decision.md` | Update `frontend_plan.md` Phase 1 from "paginate `ListEpisodes`" to the new `ListAnimeEpisodes` RPC, align Phase 1 scope to **anime first** (moving standalone character/company/episode pages to Post-M1, additive if finished early; canonical `/episode/:id` UUID URLs removing `/anime/:id/episodes/:num` & `GetEpisodeByNumber` per `M-02`; `ECHO-134` ahead of pre-prod fill per `H-02`), align the search contract to `search(query, filter, first, after)` → `AnimeCardConnection` + REST `POST /api/v1/search/visual` (`{ items: [AnimeCard] }` instead of `imageBase64` / `SearchResultConnection!`), replace `weekday` airing schedule with UTC `fromUtc`/`toUtc`, and align root fields to nullable (`R-02`); sync `echora_contracts.md` and `postgres_integration_architecture_decision.md` to centralized `crates/echora_protos`. | Pre-M1 architecture docs sync PR |
| **X-13** | `docs/postgres_service_benchmark_plan.md` | Add `BrowseAnime` `EXPLAIN (ANALYZE, BUFFERS)` cases (`SDR-11`) on a full ~40k catalogue copy: all 5 `AnimeSort` values × `{unfiltered, common filter, rare filter, rare combination}`, plus a deep-cursor case per sort and `includeNsfw = false | true` on each unfiltered sort, judged on OVHcloud staging against the §2.1 browse budget (`< 25 ms` P50, `< 150 ms` P99 at backend; `450 ms` is the abort ceiling). | `ECHO-136` benchmark PR |

### B.2 Post-Milestone 1 Sync Gates (Before Their Target Milestone)
| Conflict ID | Target Sibling Doc(s) | Exact Sync Required | Owning Milestone |
|---|---|---|---|
| **X-06** | `frontend_plan.md` | Align `compareAnime` to `2` works (`compareAnime(firstId, secondId)` matching `Database Schema.md` `CompareEntities`). | Before Milestone 2 |
| **X-03** | `agent_service.md`, `frontend_plan.md` | Reconcile unified `AgentService.Discover(query, scope)` (typed `enum SearchScope` with strict server-side prompt routing) vs. separate `DiscoverAnime` / `DiscoverCharacters` RPCs before drafting Milestone 3 `agent_service.proto`. | Before Milestone 3 |
| **X-05** | `frontend_plan.md` | Align Milestone 4 sliders (§Phase 4: How Each Kind Runs) to server-side `VectorService` `similarAnime(..., weights?, directions?)` (debounced ~150 ms over the full 40k index, zero duplicated JS scoring math). | Before Milestone 4 |

---

**Status**: Approved — Launch Blueprint *(Phases 0–13 `[Decided]`)* | **Last Updated**: 2026-12-23
