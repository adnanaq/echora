---
title: Backend Service Design
date: 2026-12-29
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
> - **Timeouts, Retries & Circuit Breakers:** **§6.3** (per-downstream gRPC budgets & breakers) and **[[platform_infrastructure|§8.4]]** (end-to-end HTTP / SSR / DB timeout & keepalive chain) — any summary mention elsewhere defers to these two tables.
> - **Cache Lifetimes & Keys:** **§3.3** (Cache Waterfall & Placement Matrix).
> - **Downstream RPC Inventory:** **§5.3** (replaced by committed `protos/` once implemented).
> - **Public GraphQL & REST Contracts:** **§5.1** (replaced by committed `contracts/graphql/schema.graphql` and `contracts/openapi/visual-search.json` once implemented).
> - **Contracts and rules the backend uses from other docs:**
>   - [[postgres_integration_architecture_decision|PostgreSQL Service]] — typeahead and filter facets (`Sub-Decision 1.1A`, `1.1B`), merged-anime redirects (`Decision 1.2`), popularity, Hidden Gems, adult-content flags and weekly history (§5.1.1A), and the read RPCs (§5.3, `Decision 5.3`).
>   - [[vector_service|Vector Service]] — filterable Qdrant fields (`Sub-Decision 1.4B`), search paging limits (§5.1.1A), `similarAnime` sliders (§5.1.3), and `vector_search.proto` (§5.3).
>   - [[agent_service|Agent Service]] — the `aiSearch` flow with its backend hydration steps (§5.1.2) and `agent_service.proto` (§5.3).
>   - [[update_service|Update Service]] — refresh-on-open admission (§1.3, `Decision 1.3`) and image mirroring (§8.2).
>   - [[users_service|Users Service]] — watchlists, provider sync and recommendations (§5.1.4), privacy (§10.4, `Decision 10.3`), and authentication (§10.5, `Decision 10.4`).
>   - [[platform_infrastructure|Platform Infrastructure]] — every other section and decision numbered 7–13.

## Active Discussion / Resume Checkpoint

- **Current Design Phase:** **Approved — All 14 Design Phases (`Phase 0`–`Phase 13`) `[Decided]`** — ready for Milestone 1 implementation (`crates/backend_core` + `crates/backend`)! (ECHO-233)
- **Completed Phases:** **Phase 0**–**Phase 13** all `[Decided]` (including calibrated PostgreSQL storage math in [[platform_infrastructure|Section 7.3C]], stateless `UsersService` load balancing in `Decision 8.3`, 4-step sharding ladder in [[platform_infrastructure|Section 11.2]], and full `data/seed_cleaning/` 3-AZ S3 + WORM + R2 durability in [[platform_infrastructure|Section 12.2]]). (ECHO-236)
- **Next Action:** Begin Milestone 1 implementation (downstream `postgres_service.proto` delta + `crates/backend_core` + `crates/backend`), or tackle the deferred Proto/Model Consolidation RFC (`Decision 5.4`). (ECHO-233, ECHO-246, ECHO-262)
- **Deferred Follow-Ups (`[Deferred]`):**
  - Milestone 3 progressive `@defer` / SSE streaming benchmark for `aiSearch` (`Decision 3.1B`) (ECHO-276)
  - Repo-wide Proto/Model single-source-of-truth consolidation RFC via `buf.yaml` + shared Python proto package (`Decision 5.4`) (ECHO-262, ECHO-179)

## Phase Progress — ECHO-233, ECHO-236

| Design Phase | Topic | Status |
|---|---|---|
| **Phase 0** | Discovery, Context Mapping & Phase Roadmap | `[Decided]` |
| **Phase 1** | Scope, Service Boundaries & Functional Requirements | `[Decided]` |
| **Phase 2** | Non-Functional Requirements (NFRs) & Operational Constraints | `[Decided]` |
| **Phase 3** | High-Level Architecture & Communication Patterns | `[Decided]` |
| **Phase 4** | Entity, Domain & Contract Models | `[Decided]` |
| **Phase 5** | API Surface & Contract Specification | `[Decided]` |
| **Phase 6** | Rust Implementation Blueprint & Resilience Design | `[Decided]` |
| **[[platform_infrastructure\|Phase 7]]** | Capacity Estimation, Traffic Modeling & Infrastructure Sizing | `[Decided]` |
| **[[platform_infrastructure\|Phase 8]]** | Edge, DNS, CDN, Media/Image Delivery Pipeline & Load Balancing | `[Decided]` |
| **[[platform_infrastructure\|Phase 9]]** | Deep Resilience, Consistency (CAP/PACELC), Backpressure & FMEA | `[Decided]` |
| **[[platform_infrastructure\|Phase 10]]** | Security Architecture, STRIDE Threat Model, Secrets & Privacy/GDPR | `[Decided]` |
| **[[platform_infrastructure\|Phase 11]]** | Deployment Topology, Autoscaling, Zero-Downtime Rollouts & Rollback | `[Decided]` |
| **[[platform_infrastructure\|Phase 12]]** | Disaster Recovery (RPO/RTO), Backups, Alerting, Chaos & Runbooks | `[Decided]` |
| **[[platform_infrastructure\|Phase 13]]** | Cost Model (TCO) & Scale-Tier Evolution Roadmap | `[Decided]` |

---

## Phase 0 — Discovery, Context Mapping & Phase Roadmap — ECHO-233, ECHO-236

**Status:** `[Decided]`

### Document Role (System-Wide Spine vs. Per-Service Docs) — ECHO-236

Echora keeps individual microservice internals in dedicated documents (`postgres_integration_architecture_decision.md`, `update_service.md`, `agent_service.md`). Because `crates/backend` is the sole user-facing entry point where every discovery, search, graph, refresh-on-open, and user-library flow converges, **this document serves as both the end-to-end read/discovery system design spine and the `crates/backend` architectural specification**. Downstream gaps discovered top-down are captured in the **Downstream Contract Gap Register** and feed directly into `event_schema_specification.md` and `protos/`.

### 0.1 Context & System Inventory (Repository Reality vs. Planned Architecture)

Echora enforces **one owner per datastore**, **Temporal-orchestrated writes**, **thin NATS notices after commit**, and **gRPC-only internal services** (`vector_service`, `enrichment_service`, `postgres_service`, `agent_service`). The planned Rust **Backend** is the frontend's sole public entry point.

| Component | Language / Location | Current Repo Status | Integration Role with Backend | Known Gaps Blocking Full Frontend |
|---|---|---|---|---|
| **PostgreSQL Service** | Rust (`crates/postgres_service`, `:8004`) | **Built (core)** — storage, merges, outbox relay, basic reads (`GetAnime`, `GetEpisode`, `ListEpisodes`, `GetCharacter`, `ListEntityVersions`) | Primary read store (read-only mTLS ACL for Backend); returns `version` + `next_refresh_at` | Missing **11 M1 anime-first RPCs** (`GetAnimeDetail`, `GetAnimeRedirect`, `ListAnimeByIds`, `BrowseAnime`, `ResolveCompanyIds`, `ListAnimeEpisodes`, `ListAnimeCharacters`, `ListAiringSchedule`, `ListFilterFacets`, `SuggestAnimeTitles`, `SearchCompanies`) + additive `EntityVersion.is_nsfw = 3` on `ListEntityVersions` (`M-05`), Post-M1 standalone-page RPCs (`ListCharacterAnime`, `GetCompany`, `ListCompanyAnime`; `/episode/:id` reuses existing `GetEpisode` + `is_nsfw`), M2 Knowledge Graph & batch RPCs (`ListCompaniesByIds`, `ListSourceMaterialsByIds`, `ListCharactersByIds`, `FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities`), and M4 `ListEpisodesByIds` (ECHO-232, ECHO-244, ECHO-246, ECHO-249, ECHO-252) |
| **Vector Service** | Python (`apps/vector_service`, `:8001`) | **Built (search)** — `VectorSearchService.Search` (BGE-M3 dense+sparse, OpenCLIP image, payload filters, `with_payload=false`) | Direct hybrid text & visual search (returns IDs + scores) | NATS catalogue event consumers (`vector-anime`, `vector-episode`, `vector-character`) planned; `similar_to_entity_id` (Phase 2) and multi-dimensional named vectors / weighted RRF (Phase 4) planned; `vector_search.proto` not yet in `crates/echora_protos` (ECHO-250, ECHO-290, ECHO-255, ECHO-257) |
| **Update Service / Temporal** | Rust (`crates/update_service` + `crates/temporal_workflows`, `:8006` / `:7233`) | **Built (core)** — refresh workflows, sweep, requested merges, episode tracking, seed load | Backend calls `UpdateService.RequestRefresh` (`:8006`) on post-load browser hint when `next_refresh_at` is due (non-bot, rate-capped); **zero direct Temporal client in Backend (`R-16`)** | `RequestRefresh` gRPC endpoint + `UPDATE_MAX_USER_REFRESHES_PER_MINUTE=3` cap & `15 min` dedupe to be added (ECHO-238, ECHO-279, ECHO-253, ECHO-254) |
| **Agent Service** | Python (`apps/agent_service`, `:8005`) | **Built (Jev review suggestions only)** — `SuggestPageAnswers`, `JudgeOpenCases` | Milestone 3 unified synchronous gRPC natural-language search (`Discover` across Anime/Character/Episode) + Milestone 5 TypeSafe **Jev** calibrated recommendation re-ranking | Temporal AI-field worker (synopsis/plot/setting/feel terms) and `Discover` / Jev recommendation RPCs not built yet; `agent_service.proto` not in `crates/echora_protos` (ECHO-258, ECHO-260, ECHO-266, ECHO-305) |
| **Enrichment Service** | Python (`apps/enrichment_service`, `:8002`) | **Built** — `FetchPage`, `Merge*`, `StartSeedCleaning` | **No direct Backend call** (called only via Temporal workflows / operator tools) | `RunPipeline` removal tracked separately (ECHO-230, ECHO-231, ECHO-123, ECHO-219) |
| **Users Service** | Undecided (Planned, Phase 5) | **Not built** | Phase 5 accounts, MAL/AniList OAuth, watchlists, ratings, taste profiles over gRPC | Entire service, proto, and DB are future work (ECHO-245, ECHO-247, ECHO-251, ECHO-269, ECHO-308) |
| **Notification Service** | Undecided (Planned) | **Not built** | **No direct Backend call** (consumes `NOTIFICATION_EVENTS` from NATS) | Future work |
| **Review Page** | Python (`apps/review_page`, `127.0.0.1:8003`) | **Built (local HTTP)** | Separate internal operator UI; **not** routed through public Backend | Moves to PostgreSQL approval queue later (ECHO-265, ECHO-132) |
| **Redis / Valkey** | `redis:8.10.2` (`:6379`, 32 DBs in dev) | **Running in dev** (DB 0 enrichment, DB 1 vector, DB 2 agent, DB 16–31 tests) | **No Redis/Valkey in `crates/backend` for Milestone 1** (`moka`-only; narrow `CacheStore` trait kept for Growth L2 Valkey; M5 `auth_valkey` owned strictly by `UsersService`) | Growth L2 Valkey & M5 `auth_valkey` deferred to their triggers (ECHO-239, ECHO-240, ECHO-272, ECHO-275) |
| **NATS JetStream** | `nats:2.15.3-alpine` (`:4222`) | **Running in dev** (`ANIME_EVENTS`, `ANIME_DLQ`, `NOTIFICATION_EVENTS`) | **No NATS consumer in `crates/backend` for Milestone 1** (used for `PostgresService` → `VectorService` sync; Backend uses `<= 60 s` time-based `moka` expiry) | `VectorService` catalogue consumers (`ECHO-114`) (ECHO-239, ECHO-257, ECHO-265, ECHO-114) |
| **Frontend** | Undecided (Planned) | **Not built** | Sole external consumer of Backend (Phases 1–5 in `frontend_plan.md`) | Framework (SSR vs. SPA), client types, and launch scope to be confirmed (ECHO-298, ECHO-304) |

### 0.2 Repository, Rust & Observability Guardrails (Inherited)

All design decisions for `crates/backend` must respect existing repository contracts:

- **Rust Toolchain & Workspace (`Cargo.toml`, `crates/AGENTS.md`):** Edition `2024`, MSRV `1.94`, workspace resolver `3`, centralized `[workspace.dependencies]` and `[workspace.lints]` (`unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::all + pedantic` under `-D warnings`, `wildcard_enum_match_arm = "deny"`, `unwrap_used = "warn"`, `expect_used = "warn"`). (ECHO-233)
- **Crate Layering (`crates/AGENTS.md`):** Thin binary entry point over library crate(s); production binaries use `mimalloc` and compile with `target-cpu=x86-64-v3`. Existing reusable crates for `crates/backend`: `common`, `echora_domain`, `echora_protos` (zero `event_bus` or `temporal_workflows` dependency in M1 BFF). (ECHO-233)
- **Coding Style (`docs/CODING_STYLE.md`, `docs/rust-guidelines.txt`, `ms-rust` skill):** Verb-first 2+ word function names (`get_`, `find_`, `resolve_`, `build_`, `read_`/`load_`/`fetch_`, `is_`/`has_`), domain-aligned nouns, no bare adjectives, no line limits for Rust files or functions (modules are split where responsibilities differ), zero legacy aliases or shims, M-CANONICAL-DOCS format. (ECHO-233)
- **Contracts (`docs/architecture/echora_contracts.md`):** `anime.py` → `anime.proto` is the single catalogue schema source of truth; Backend is strictly a schema consumer via `crates/echora_protos` (exhaustive destructuring/matching so proto changes fail at compile time). (ECHO-230, ECHO-233, ECHO-259)
- **Security (`docs/architecture/postgres_integration_architecture_decision.md`):** Unauthenticated in local dev; before shared deployment: mTLS between internal gRPC services with per-method ACLs (Backend gets read-only `PostgresService` RPCs and zero Postgres/NATS/Redis/Temporal credentials). (ECHO-231, ECHO-232, ECHO-242, ECHO-296)
- **Observability (`docs/observability.md`):** OTLP gRPC (`:4317`) via `common::init_telemetry`, W3C `traceparent` propagation, JSON logs with `trace_id`/`span_id`; launch availability target is **`99.5%`** (graduating to `99.9%` per [[platform_infrastructure|§12.3]] — note `docs/observability.md` §3 needs a follow-up sync from `99.9%`), P99 < 500 ms search / < 2 s other RPCs. (ECHO-236, ECHO-300, ECHO-268, ECHO-306)

### 0.3 Entry-Point Pattern Decision (`[Decided]`) — ECHO-233, ECHO-259, ECHO-261

**Selected Pattern:** **Experience-Focused GraphQL BFF (`crates/backend`) behind a Thin Infrastructure Edge (Reverse Proxy / Ingress / CDN)**.

| Dimension | Pure API Gateway *(Rejected)* | Pure BFF Direct to Internet *(Rejected)* | Selected: Thin Infra Edge + Rust GraphQL BFF (`crates/backend`) |
|---|---|---|---|
| **Edge L4/L7 Defense (TLS, WAF, DDoS, Static CDN)** | Strong | Weak — mixes infra defense into app binary | Handled cleanly by Reverse Proxy / Ingress / CDN |
| **Multi-Service Read Aggregation & Hydration** | Poor — risks "Bloated Gateway" anti-pattern | Strong | Strong — `crates/backend` owns Vector→Postgres hydration, Graph→Entity hydration, `DataLoader` batching, view shaping |
| **Protocol Translation (GraphQL/HTTP ↔ Internal gRPC)** | Partial (generic transcoding only) | Strong | Strong — typed Tonic clients (`PostgresService`, `VectorService`, `UpdateService.RequestRefresh`, `AgentService`, `UsersService`), in-process L1 `moka` cache, and `imgproxy` HMAC signing |
| **Domain / Business Logic Isolation** | High | Moderate (requires discipline) | High — explicit ownership matrix keeps merging, ranking, persistence, and auth stores in downstream services |
| **Operational Overhead** | Low (if off-the-shelf) | Low (1 service) | Low — single Rust service (`crates/backend`) behind standard deployment ingress; responsive web only (no mobile BFF split needed) |

*Verification notes:* Grounded in Sam Newman's BFF pattern (avoiding a bloated general-purpose gateway), Microsoft Azure Architecture Center's complementary Edge Gateway + BFF layering, and modern Rust `axum` + `async-graphql` + `DataLoader` + `tower-http` + `tonic` BFF architecture patterns.

### 0.4 Phase Roadmap & Order Rationale (`[Decided]`) — ECHO-233, ECHO-236

1. **Phase 1 — Scope, Service Boundaries & Functional Requirements:** Lock down the exact ownership matrix, end-to-end top-down flows across Milestones 1–5 of `frontend_plan.md`, read-only vs. side-effecting flows (refresh-on-open), downstream contract gaps, and isolation/stubbing strategy for unfinished services. (ECHO-233, ECHO-238, ECHO-246)
2. **Phase 2 — Non-Functional Requirements (NFRs) & Operational Constraints:** Define latency/throughput/payload budgets, availability/degradation goals, caching/CDN expectations, security/auth/rate-limiting posture, and observability targets *before* locking transport/caching details. (ECHO-298, ECHO-299, ECHO-300, ECHO-306)
3. **Phase 3 — High-Level Architecture & Communication Patterns:** Design GraphQL execution (`POST /graphql` Trusted Documents) + minimal companion HTTP routes (health, visual search, post-load refresh hint), downstream Tonic mTLS gRPC transports, in-process L1 `moka` caching (with `CacheStore` Growth seam), request lifecycle, middleware pipeline, and fan-out/hydration patterns. (ECHO-239, ECHO-256, ECHO-297, ECHO-261)
4. **Phase 4 — Entity, Domain & Contract Models:** Design anti-corruption View Models / DTOs (`AnimeCard`, `AnimeDetail`, `SearchResult`, `AnimeLookupResult` redirect union), canonical error model (bridging `tonic::Status` and `ErrorDetails`), cursor pagination/filtering conventions, and schema evolution rules. (ECHO-233, ECHO-244, ECHO-246, ECHO-259)
5. **Phase 5 — API Surface & Contract Specification:** Define the concrete GraphQL SDL & companion HTTP route inventory, status codes, idempotency & cache headers, exact downstream gRPC contract delta (`PostgresService`, `VectorService`, `AgentService`), and frontend TypeScript codegen workflow (framework-agnostic for SSR or SPA). (ECHO-246, ECHO-250, ECHO-297, ECHO-261)
6. **Phase 6 — Rust Implementation Blueprint & Resilience Design:** Define workspace crate layout (`crates/backend` + library split), exact crate choices (`axum`, `tower`/`tower-http`, `async-graphql`, `moka`, `tonic`, `echora_protos`, `common`, `mimalloc`), resilience mechanics (deadlines, retries, circuit breakers, load shedding, graceful shutdown), and layered test strategy. (ECHO-233, ECHO-256, ECHO-300, ECHO-263)

### 0.5 Phase 0 Decisions Log (`[Decided]`) — ECHO-233, ECHO-239, ECHO-259, ECHO-261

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
| **Milestone 1 (MVP)** | **Catalogue Browse & Structured Filters** (`/anime`) | Web → BFF (`browseAnime`) → `PostgresService.BrowseAnime` (cursor-paged `AnimeCard`) | Pure read (ECHO-244, ECHO-297) |
| **Milestone 1 (MVP)** | **Filter Facets & Studio Lookup** (filter sidebar) | Web → BFF (`animeFilterFacets`, `searchCompanies`) → `PostgresService` (cached in L1 `moka`, `15 min` facets / `60 s` typeahead) | Pure read *(gap identified)* (ECHO-284, ECHO-297) |
| **Milestone 1 (MVP)** | **Quick Title Autocomplete** (header search bar) | Web → BFF (`suggestAnimeTitles`) → `PostgresService` prefix/trigram lookup (bypasses BGE-M3 inference) | Pure read *(gap identified)* (ECHO-244, ECHO-297) |
| **Milestone 1 (MVP)** | **Airing Schedule** (`/schedule`) | Web → BFF (`airingSchedule(fromUtc, toUtc)`) → `PostgresService.ListAiringSchedule` | Pure read (UTC window; client groups local weekday) (ECHO-244, ECHO-297) |
| **Milestone 1 (MVP — Anime First)** | **Anime Detail Page** (`/anime/:id`) | Web → BFF → L1 `moka` cache → miss → `PostgresService.GetAnimeDetail` (+ `AnimeCardLoader` for relation/partial-source cards; studios, cast, and episode rows shown inline; standalone Episode/Character/Company pages follow once their pipelines are ready (marking pages without AI text `noindex` while popular/newly-airing entries pre-fill and rare ones fill on open when due)) | **Pure side-effect-free read.** Refresh-on-open triggers from a separate uncached post-load browser call → `UpdateService.RequestRefresh`. *Known launch limits:* finished works' inline casts refresh only via character discovery passes until standalone character pages ship, and inline episode rows show number/title/air date only (no AI synopses yet). (ECHO-239, ECHO-246, ECHO-297) |
| **Milestone 1 (MVP)** | **Merged-Anime Redirect** (`/anime/:oldId`) | Web → BFF (`anime(id)`) → `PostgresService.GetAnimeDetail` (`NOT_FOUND`) → `GetAnimeRedirect` → GraphQL union `AnimeMoved` (SSR `307` `< 30 d` / `301`/`308` `>= 30 d`) | Pure read (no refresh triggered on tombstoned work) (ECHO-243, ECHO-246, ECHO-297) |
| **Milestone 1 (MVP)** | **Regular Hybrid Text Search** (`/search`) | Web → BFF (`search`) → `VectorService.Search(with_payload=false)` → `DataLoader` → `PostgresService.ListAnimeByIds` | Pure read (preserves Vector rank, drops deleted IDs) (ECHO-290, ECHO-259, ECHO-297) |
| **Milestone 1 (MVP)** | **Visual / Image Search** (screenshot/poster) | Web → BFF (validates MIME/magic bytes/size) → `VectorService.Search(image, with_payload=false)` → `PostgresService.ListAnimeByIds` | Pure read (ECHO-290, ECHO-259, ECHO-261) |
| **Milestone 2** | **Similar Anime** (Overall / Content / Visual) | Web → BFF (`similarAnime`) → `VectorService.Search(similar_to_entity_id)` → `PostgresService.ListAnimeByIds` | Pure read (ECHO-255, ECHO-267) |
| **Milestone 2** | **Knowledge Graph Explorer & Connection Paths** | Web → BFF (`connections`, `connectionPath`) → `PostgresService.FindNeighbors`/`FindReachable`/`FindPath` (default walk: work→work relation types `SEQUEL`/`PREQUEL`/`SIDE_STORY`/`PARENT_STORY`/`SUMMARY`/`FULL_STORY`/`SAME_FRANCHISE`/`SAME_SETTING`/`ALTERNATIVE_VERSION`/`ALTERNATIVE_SETTING`/`SPIN_OFF`/`CROSSOVER`/`CHARACTER`/`ADAPTATION`/`OTHER` + `STUDIO`; `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, `ADAPTED_FROM`/`WAS_ADAPTED_TO` opt-in on request; surfaces provider-agreement counts) → `DataLoader` batch hydration | Pure read (ECHO-252, ECHO-267) |
| **Milestone 2** | **Structural Compare** (2 anime) | Web → BFF (`compareAnime(firstId, secondId)`) → `PostgresService.CompareEntities` + `ListAnimeByIds` | Pure read (ECHO-252, ECHO-267) |
| **Milestone 2** | **Discovery Dashboard** (`/`) | Web → BFF fans out independent section resolvers (`CurrentlyAiring`, `TopRated`, `NewestReleases` with `aired_from <= now()`, `HiddenGems`, optional `Upcoming` with `aired_from > now()`) | Pure read (partial-response resilient) (ECHO-244, ECHO-267) |
| **Milestone 3** | **Unified Natural-Language AI Search** (`aiSearch`) | Web → BFF → `AgentService.Discover` (owns 100% of intent parsing; returns ranked mixed Anime/Character/Episode IDs) → parallel `DataLoader`s (`ListAnimeByIds`/`ListCharactersByIds`/`ListEpisodesByIds`); chip tweaks re-run deterministic `search` directly | Pure read (ECHO-258, ECHO-270) |
| **Milestone 3** | **Character Semantic Search** | Web → BFF (`searchCharacters`, `similarCharacters`) → `VectorService` → `PostgresService.ListCharactersByIds` | Pure read (ECHO-294, ECHO-309) |
| **Milestone 4** | **Multi-Dim Weight & Direction Sliders** | Single `similarAnime(animeId, modality, weights?, directions?, first)` → `VectorService` (Weighted RRF + direction vector/boost math over full index) → `ListAnimeByIds` *(client debounces ~150ms on drag — zero duplicated JS scoring math)* | Pure read (ECHO-295, ECHO-309) |
| **Milestone 4** | **People (Staff/VAs) & Episode Search** | Additive GraphQL types/queries over `PostgresService` (`P-ECHO-20`) and `VectorService` (`vector-episode-consumer`) | Pure read (ECHO-289, ECHO-294, ECHO-309, ECHO-310) |
| **Milestone 5** | **Accounts, OAuth Linking, Unlinked List Import/Sync, Watchlist & Franchise Bulk-Add** | Web (`HttpOnly` cookie) → BFF (`/graphql` + `/auth/*` + `/auth/callback/<provider>` + `/api/v1/library/import`) → `UsersService` (+ Temporal sync/import job resolving provider IDs via `PostgresService.FindEntitiesByPages`); `franchiseChainPreview` walks `PostgresService` `graph_edge` (`SEQUEL`/`PREQUEL`, type-filtered) → `bulkUpsertWatchlistEntries` | Reads + authenticated mutations delegated to `UsersService` (ECHO-245, ECHO-247, ECHO-293, ECHO-314) |
| **Milestone 5** | **Multi-Interest + Jev Personalized Recommendations** | Pre-computed asynchronously (Temporal → `UsersService` multi-interest clusters + negative vectors → `VectorService` Qdrant Recommend + `PostgresService` graph → `AgentService` TypeSafe **Jev** calibrated fit/dealbreaker re-ranking); BFF reads cached personalized `discoveryFeed` shelves in `< 30 ms` + `dismissRecommendation` feedback | Pure read on homepage (`< 30 ms`); async recompute on list updates (ECHO-260, ECHO-269, ECHO-314) |

#### Closed Product Scope Decisions (Resolving `frontend_plan.md` Open Questions)
- **Public discovery first:** Launch Milestones 1–4 are strictly public discovery; user accounts, watchlists, ratings, and personalization ship in **Milestone 5 (`UsersService`)**. (ECHO-245, ECHO-286, ECHO-287, ECHO-274)
- **Milestone 1 entity scope (Anime-first, `Q-10`, `SDR-13`, `H-02`):** Launch ships **Anime** first (`browseAnime`, `search`, `airingSchedule`, and Anime detail pages with studios, cast, and episodes inline). **`ECHO-134` (duplicate company & source-material merges/redirects) is a pre-production fill prerequisite** — not just a gate on standalone `/company/:id` pages — because conflicting duplicate company/source-material xrefs currently refuse saving affected works (`crates/postgres_db/src/anime_relations.rs`) and split studio filter results (`/anime?companyIds=...`). Standalone Episode, Character, and Company pages are **Post-M1** — their contracts remain fully specified in §5.1 and §5.3 so they can be pulled forward additively if their pipelines finish before launch without blocking M1. **Zero dead links in M1:** Episodes and Characters tab cards on `/anime/:id` render without links until their standalone pages ship, and studio chips link to `/anime` filtered by `companyIds` until `/company/:id` ships (when Episode/Character pages ship without AI text, mark them `noindex`); People/Staff wait for Milestone 4 (`P-ECHO-20`). (ECHO-237, ECHO-246, ECHO-249, ECHO-264, ECHO-310)
- **Member edits come later.** They need user accounts (Milestone 5) and public API operations to send, list and undo an edit. ECHO-132 adds these calls to the PostgreSQL Service, and the public API needs its own, which has no issue yet. The rules are in [[Database Schema#5. Corrections and Member Edits|Database Schema]]. (ECHO-314, ECHO-132, ECHO-219)
- **Search entry points:** Conventional `browseAnime` + deterministic `search` launch in Milestone 1 and coexist alongside `aiSearch` in Milestone 3. (ECHO-297, ECHO-310)
- **Milestone 2 Knowledge Graph defaults:** Default walks follow `graph_edge_shape` work→work relation types plus `STUDIO`, with `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, and `ADAPTED_FROM`/`WAS_ADAPTED_TO` opt-in on request, surfacing provider-agreement counts. (ECHO-252, ECHO-267)

### 1.2 Explicit Ownership Matrix & Anti-Bloat Guardrails

To prevent domain logic, ranking algorithms, or persistence rules from leaking into the BFF:

| Responsibility | Owning Layer | Explicit Non-Owner / Pushback Rule |
|---|---|---|
| **TLS termination, HTTP/2–3, WAF, DDoS, IP throttling, edge bot scoring headers, static/image CDN** | **Infra Edge** (Reverse Proxy / Ingress / CDN) | `crates/backend` never terminates public TLS or serves static media (ECHO-282, ECHO-302) |
| **GraphQL schema, query depth/complexity caps, input bounds, request-scoped `DataLoader` batching, view-model shaping (ACL), partial-failure isolation** | **`crates/backend` (BFF)** | Downstream services never format UI-specific GraphQL view shapes (ECHO-297, ECHO-261, ECHO-299) |
| **Cross-service read fan-out & hydration** (Vector IDs → Postgres cards; Graph node IDs → typed entities; Phase 5 `UsersService` library overlay) | **`crates/backend` (BFF)** | `PostgresService` never calls other services; `VectorService` never hydrates full catalogue pages (ECHO-297, ECHO-267, ECHO-270, ECHO-314) |
| **Entity & facet read caching (in-process L1 `moka`, `<= 60 s` TTL; optional Growth L2 Valkey behind `CacheStore` trait) + `imgproxy` HMAC preset URL signing** | **`crates/backend` (BFF)** | `PostgresService` owns DB + outbox publishing + pure `MirroredImageRef` metadata, never BFF response caches or CDN signing keys (ECHO-239, ECHO-275) |
| **Refresh-on-open trigger gating** (browser post-load call, per-visitor `1 / 5 min` IP cap, `next_refresh_at <= now` due check, stale-on-error skip, fire-and-forget call to `UpdateService.RequestRefresh`) | **`crates/backend` (BFF)** | `crates/backend` **never** connects to Temporal (`:7233`) or imports `temporalio-client` (`R-16`); detail reads have zero side effects (ECHO-238, ECHO-281, ECHO-261) |
| **Canonical catalogue persistence, SQL filtering/sorting/cursor pagination, `*_visible` visibility filtering, redirect resolution (`merged_into_anime_id`), Knowledge Graph SQL walks (`graph_edge`)** | **`PostgresService`** | `crates/backend` never connects to PostgreSQL or sorts/filters unpaginated tables in memory (ECHO-244, ECHO-246, ECHO-252) |
| **Embeddings (BGE-M3, OpenCLIP), vector/sparse search, RRF/Weighted RRF fusion, Qdrant payload filters, similarity-by-ID** | **`VectorService`** | `crates/backend` never queries Qdrant, runs ML models, or computes vector re-ranking (ECHO-250, ECHO-290, ECHO-255, ECHO-257) |
| **Provider crawling, rate-limited fetching, multi-provider merging, field corrections, deduplication, budgeted-provider pacing (`FetchBudgetedPagesWorkflow`)** | **`EnrichmentService` + `UpdateService` (Temporal)** | `crates/backend` never owns provider budgets, and never calls `EnrichmentService`, with one exception: the call that builds the key of a word a member types in an edit (ECHO-219). The key rule exists only there, and a second copy could give different keys (ECHO-230, ECHO-238, ECHO-253, ECHO-119) |
| **NL intent parsing, query expansion, multi-hop AI retrieval planning, grounded match explanations, AI-written text fields, TypeSafe Jev calibrated judgments** | **`AgentService`** | `crates/backend` never calls vLLM/LLMs/Jev or constructs prompts (ECHO-258, ECHO-260, ECHO-266, ECHO-305) |
| **User accounts, multi-provider OAuth tokens (MAL PKCE, AniList, Kitsu), unlinked XML list import & deterministic sync, watchlists (`WatchStatus`, `BulkUpsertEntries`), ratings, preferences, multi-interest taste clusters & pre-computed recommendation shelves** | **`UsersService` (Milestone 5)** | `crates/backend` validates/propagates session identity & delegates mutations; never persists user domain state, tokens, or recommendation scoring (ECHO-245, ECHO-247, ECHO-293, ECHO-269) |
| **Operator seed cleaning, approval queue review, feel-term rating** | **`apps/review_page` + Temporal CLI** | `crates/backend` exposes **zero** admin/operator mutations or backdoors (ECHO-315) |

### 1.3 Refresh-on-Open Policy, Cap & Temporal Security Boundary (`R-05`, `R-16`, `Q-04`)

Because opening a detail page may trigger an asynchronous background write workflow, refresh-on-open is strictly isolated behind **`UpdateService.RequestRefresh(entity_type, entity_id)`** (internal gRPC on `:8006`, allow-listed strictly to `crates/backend`) so **`crates/backend` has zero Temporal client and zero network path to Temporal `:7233`**:

1. **Zero side effects on detail reads + stateless signed `refreshHintToken` (`F-06`):** `GetAnimeDetail`, `GetEpisode`, and `GetCharacter` reads are 100% pure. When resolving `Anime`, `Episode`, or `Character`, a field resolver checks the entity's cached `next_refresh_at` and stale-on-error flag **per request** (never storing tokens inside `moka` entries!): (ECHO-239, ECHO-246, ECHO-297)
   - **If fresh (`next_refresh_at > now`) or served via stale-on-error:** `refreshHintToken` is `null`, so the browser sends **zero** refresh-hint requests (eliminating >95% of beacon HTTP chatter). (ECHO-281, ECHO-297)
   - **If due (`next_refresh_at <= now`) and not stale-on-error:** emits a short-lived signed token `v1:<ENTITY_TYPE>:<uuid>:<exp_unix>` + `.` + `HMAC-SHA256(BACKEND_REFRESH_HINT_SECRET, payload)` (`60 s` TTL; `SOPS + age` secret with comma-separated `new,old` rotation). (ECHO-281, ECHO-297)
2. **BFF pre-gates on `POST /api/v1/refresh-hint` (before calling `UpdateService.RequestRefresh`):** (ECHO-261, ECHO-299)
   - **Stateless HMAC + expiry verification (`< 5 µs` in RAM):** Accepts same-origin `{ "token": "..." }` (`Cache-Control: no-store`, `Content-Type: application/json`, strict `Origin` check matching the canonical site origin, and `X-Echora-Client` — which a cross-origin page cannot attach because the browser would preflight and production emits no CORS policy). Any replica (Pod A or Pod B) verifies signature and `60 s` expiry without touching `moka` or `PostgresService`, rejecting arbitrary-UUID probing immediately. (ECHO-281, ECHO-261)
   - **Per-visitor cap:** Max **`1` refresh trigger per visitor IP per `5 minutes`** (`CF-Connecting-IP`, per-replica in-memory GCRA) to bound replay within the 60-second token window. (ECHO-261)
   - **Bots never start a refresh:** Refreshing for a bot only adds load, so Cloudflare blocks known bots on this route before they reach the backend, see [[platform_infrastructure|§8.3]]. If the backend itself still recognises a request as a bot's, it answers with the same `204`, sends nothing to `UpdateService` and counts it as `skipped_bot`. The page itself still loads normally for bots, so search engines can index it. (ECHO-282, ECHO-261, ECHO-300)
   - **Non-blocking & fail-open:** Fire-and-forget inside a bounded `Semaphore(32)` with a `500 ms` timeout; errors increment the backend refresh-hint counter (carrying aggregate attribute `client = browser | flagged_bot` from Cloudflare bot signals — never a per-IP label, `Q-09`) and never affect reads. (ECHO-256, ECHO-261)
3. **Admission in `UpdateService` (`:8006`):** `UpdateService` decides whether a refresh starts, and starts its workflow in Temporal. Its cap, coalescing and AniDB rules are in [[update_service|Update Service]]. (ECHO-238, ECHO-279, ECHO-119)

### 1.4 Downstream Contract Gap Register (Caught Top-Down)

These gaps belong to **downstream services** (not Backend business logic), recorded here so contracts can be specified cleanly before/alongside implementation:

| Gap ID | Downstream Service | Missing Contract / Capability | Needed By | Notes / Proposal |
|---|---|---|---|---|
| **GAP-1** | `PostgresService` | Slim card projections (`AnimeCard`, `CharacterCard`, `EpisodeCard` with parent `anime_id`/`anime_title`, `CompanySummary`, `SourceMaterialSummary`) + batch hydrators (`ListAnimeByIds`, `ListCharactersByIds`, `ListEpisodesByIds`, `ListCompaniesByIds`, **`ListSourceMaterialsByIds`**) | Milestone 1 (Search/Browse), Milestone 2 (Graph), Milestone 4 (Episode Search) | `ListSourceMaterialsByIds` was missing from `frontend_plan.md` (`source_material` is a `graph_edge` node); `ListEpisodesByIds` + `EpisodeCard` hydrate vector/AI episode search hits without N+1 parent anime fetches (ECHO-246, ECHO-289, ECHO-252) |
| **GAP-2** | `PostgresService` | **M1 anime-first reads:** **`GetAnimeDetail(anime_id)`** (page-shaped `REPEATABLE READ` snapshot carrying inline companies `(company_id, name, roles)`, inline source materials `(source_material_id, title, type, relation_type)`, resolved `(relation_type, target_anime_id)`, unresolved `(relation_type, title?, sources)`, and `partial_sources` with `shared_with_anime_ids`; returns `NOT_FOUND` on deleted/merged works so redirects keep working while `GetAnime` stays untouched for internal callers), `BrowseAnime`, `ListAiringSchedule`, `ListAnimeEpisodes` (paginated slim; `ListEpisodes` untouched), `ListAnimeCharacters`. **Post-M1 standalone-page reads (kept fully specified in §5.3):** `ListCharacterAnime`, `GetCompany`, `ListCompanyAnime` (`ECHO-134` lands pre-fill; `/episode/:id` reuses existing `GetEpisode` with `is_nsfw`, `M-02`) | Milestone 1 (Anime-first) & Post-M1 (standalone pages) | Resolves `R-04` without polluting Enrichment's `anime.proto` merge model; inline company/source-material names keep `/anime/:id` at 1 snapshot read, and BFF hydrates relation & sibling cards via `AnimeCardLoader` refreshed by time-based expiry (`SDR-13`) (ECHO-246, ECHO-249) |
| **GAP-3** | `PostgresService` | Merged-anime redirect lookup (`Decision 1.2` Option A): keep `GetAnime` and `GetAnimeDetail` returning `NOT_FOUND` on deleted/merged works (preserving `VectorService`'s deletion-confirmation contract and Google AIP uniformity), paired with dedicated `GetAnimeRedirect(anime_id)` RPC (multi-hop `A → B → C` CTE against `anime_visible`; cached 24h in BFF & reusable by M5 `UsersService`) | Milestone 1 | Rejected `oneof` inside `GetAnimeResponse` and `ErrorInfo`-only metadata (ECHO-243, ECHO-246) |
| **GAP-4** | `PostgresService` | `ListFilterFacets` (dynamic open tables with visible counts) + `SuggestAnimeTitles` / `SearchCompanies` backed by unified `anime_search_name` projection (`text_pattern_ops` B-tree + `pg_trgm` GIN, 1–15 ms, zero GPU) | Milestone 1 | Locked in `Decision 1.1A` & `1.1B`; protects GPU/BGE-M3 capacity from 5–10× keystroke autocomplete bursts (ECHO-244, ECHO-284) |
| **GAP-5** | `VectorService` & `crates/echora_protos` | **Migrate `VectorSearchService.Search` to real gRPC statuses (`R-03`)** (`INVALID_ARGUMENT`, `UNAVAILABLE`, `INTERNAL` with `google.rpc.ErrorInfo { reason, domain }`) and **delete `SearchResponse.error`** (renumbered without `reserved`, updating `scripts/populate_vector_observability.py`; follow-up PR converts `vector_admin.proto` + `enrichment_service.proto` and deletes `shared_proto/v1/error.proto`); compile `vector_search.proto` into `crates/echora_protos`; add `company_ids` & `themes` to `qdrant_config.py` payload indexes (`Decision 1.4B`), plus `atmosphere`/`mood` in M3–M4; sync stale `docs/qdrant_payload_filters.md` | Milestone 1 | Locked in `Decision 1.4A`, `1.4B`, and `R-03` (prevents Qdrant outages from looking like HTTP 200 "no results" to breakers/metrics) (ECHO-290, ECHO-255) |
| **GAP-6** | `VectorService` | NATS catalogue event consumers (`ECHO-114`) so Qdrant stays in sync with PostgreSQL; `similar_to_entity_id` + modality selection (`overall`/`content`/`visual`); Milestone 4 named vectors, Weighted RRF, and server-side Movie Tuner `direction_axes` scoring inside `Search` | Milestone 1 (sync), Milestone 2, Milestone 4 | Until consumers ship, Backend handles IDs present in Qdrant but missing in Postgres gracefully; all similarity & direction scoring stays strictly inside `VectorService` (ECHO-294, ECHO-114) |
| **GAP-7** | `PostgresService` | Knowledge Graph RPCs (`FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities`) returning provenance/claim counts | Milestone 2 | Specified in `Database Schema.md` (`P-ECHO-22`), not yet in `postgres_service.proto` (ECHO-252) |
| **GAP-8** | `AgentService` & `crates/echora_protos` | Unified `Discover` RPC (handles intent parsing + mixed Anime/Character/Episode retrieval) + `agent_service.proto` in `crates/echora_protos`; AI-written synopsis/fields | Milestone 3–4 | Intent parsing lives strictly in `AgentService`; returns ranked mixed `(entity_type, id)` hits that BFF hydrates in parallel via `DataLoader`s; degrades cleanly when `synopsis` is `None` (ECHO-258) |
| **GAP-9** | `UsersService` *(+ `AgentService` Jev / Temporal)* | Native accounts, multi-provider OAuth linking (MAL PKCE, AniList, etc.), unlinked XML list import & dry-run diff (canonical mapping via `PostgresService.FindEntitiesByPages`), watchlist CRUD + `BulkUpsertEntries`, `ListUserAnimeEntries`, negative feedback, and pre-computed multi-interest + TypeSafe Jev personalized recommendation shelves | Milestone 5 | Isolated behind `UserLibraryPort` + capability toggle; BFF never stores tokens, parses XML, or runs recommendation scoring (ECHO-245, ECHO-247, ECHO-293, ECHO-269) |
| **GAP-11** | `UpdateService`, `PostgresService`, `Enrichment`, `VectorService` | **Image Mirroring Pipeline & Pre-Launch Anime Backfill (`R-13`, `Q-06`, Pass 2 `F-01`/`F-07`):** Leave `anime.proto`, `merge.proto`, and `postgres_service.proto` **untouched** for image candidates — remove the 3 alphabetical `sorted(anime.images.*)` lines in `libs/enrichment/src/enrichment/pipeline/anime_proto_mapper.py:635–637` (`merge_images(ranked)` in `link_rules.py:96–115` already produces deterministic provider-priority + page order); add **only** `position smallint NOT NULL` (no `provider` column) to `anime_image` (PK remains `(anime_id, image_type, source)`, `position` updates in place on reorder, reads use `ORDER BY image_type, position`); add `mirrored_image` + `mirrored_image_status` lookup table + `RecordMirroredImage` RPC (returning pure `MirroredImageRef { sha256, ext, width, height }` on read RPCs and bumping referring works' versions + emitting `anime.updated`); add `mirror_entity_images` Temporal activity in `crates/update_service` on dedicated `image-fetch` queue(s) selecting the first `1–2` non-failed URLs by `position` paced by URL hostname; switch `VectorService` from `ImageDownloader` provider fetches to read-only `echora-media` S3 reads (follow-up: redefine `image_embed_hash` over mirrored keys in `event_driven_architecture.md`); complete pre-launch anime cover/poster/banner backfill (`~80k–120k` masters, zero placeholders at launch) | Milestone 1 (anime first; episodes/characters follow same pipeline post-M1) | Permanent key format `masters/<sha256[0..2]>/<sha256>.<ext>` (extension from magic bytes); masters never deleted at launch (ECHO-248, ECHO-253, ECHO-257, ECHO-225) |

### 1.5 Isolating `crates/backend` from Unfinished Microservices

To let `crates/backend` build, test, and ship Phase 1 independently while downstream services evolve:

1. **Hexagonal Ports & Adapters (Rust Traits):** GraphQL resolvers depend **only** on narrow async port traits (`CatalogueReadPort`, `VectorSearchPort`, `RefreshTriggerPort`, `CacheStore`, and later `AgentDiscoveryPort`, `UserLibraryPort`), never on raw `tonic` client structs or proto messages. (ECHO-233)
2. **Contract-First Protos + In-Memory Fakes:** Once Phase 1 RPCs are added to `protos/postgres_service/v1/postgres_service.proto`, `crates/echora_protos` generates compile-checked Rust types immediately. Backend can implement and test its entire GraphQL schema, `DataLoader` batching, redirect handling, and caching against synthetic in-memory fakes before `postgres_service` finishes every SQL query. (ECHO-233, ECHO-246)
3. **Explicit Capability Flags (Temporary Rollout Gates):** Runtime config toggles (`BACKEND_ENABLE_REFRESH_ON_OPEN`, `BACKEND_ENABLE_GRAPH_QUERIES`, `BACKEND_ENABLE_AI_SEARCH`, `BACKEND_ENABLE_USER_LIBRARY`) allow cleanly disabling unbuilt downstream features without crashing startup, returning a well-defined `FEATURE_UNAVAILABLE` error or omitting optional sections. Per Echora's Zero Legacy policy, each toggle is deleted once its downstream service ships permanently. (ECHO-233, ECHO-267, ECHO-270, ECHO-314)
4. **GraphQL Partial-Response Nullability (`R-02`):** Every GraphQL field resolved by its own remote RPC call (including root query fields and separately fetched tabs/loaders like `Anime.episodes`, `Anime.characters`, `ResolvedAnimeRelation.anime`, `PartialSource.sharedWithAnime`, `similarAnime`, `connections`, `viewerEntry`) is **nullable** so any single downstream failure degrades only that section without null-bubbling the parent or sibling homepage shelves. Only fields arriving atomically inside the parent payload (or list items returned together from one batch call, such as `[AnimeCard!]`) stay non-null. (ECHO-297, ECHO-263)
5. **Non-Critical Dependency Fail-Open:** `UpdateService.RequestRefresh` errors never delay or fail a read; when optional Growth L2 Valkey is later plugged behind `CacheStore`, cache errors fail open directly to `PostgresService` (with metrics/circuit breaker). (ECHO-256, ECHO-275)

### 1.6 Phase 1 Trade-Off Analysis & Decisions (`[Decided]`)

> **Timezone & Airing Schedule Note (Baseline):** Per `docs/timezone_analysis.md`, all stored air times are normalized to **UTC** (a date without a time means midnight in Japan). `PostgresService.ListAiringSchedule(from_utc, to_utc)` operates on UTC windows so Backend can cache the active 7-day schedule under a single L1 `moka` cache key (and later L2 Valkey key) rather than fragmenting cache keys across ~400 IANA timezones; the responsive web UI groups timestamps into the visitor's local weekday.

#### `Decision 1.1` — Header Autocomplete & Dynamic Filter Facets (`GAP-4`) — `[Decided]` — ECHO-244, ECHO-284

*Verified against:*
- **Internal schema & docs:** `crates/postgres_db/migrations/20261118000001_create_lookup_and_name_tables.sql` (enum tables vs. dynamic `genre`, `tag`, `demographic`, `content_warning`, `atmosphere`, `mood`), `20261118000003_create_anime_and_outbox_tables.sql` (`anime.title`, `title_english`, `title_japanese`, `anime_visible`), `20261118000004_create_anime_names_classification_images_tables.sql` (`anime_title`, `anime_synonym`, `theme`), `20261118000006_...sql` (`company.name`), and `docs/vector_service_capacity_plan.md` (local baseline benchmarks; note that production VM specs will be higher, so our goal is **hardware-agnostic algorithmic optimization** that carries over to any machine). (ECHO-284)
- **External docs & 2025–2026 practices:** PostgreSQL 18 `pg_trgm` GIN vs. GiST, `text_pattern_ops` B-tree for 1–2 char prefixes/Kanji, single unified search-name projection table vs. multi-table `UNION ALL` query-planner overhead, and 40k-row PostgreSQL vs. Meilisearch/Typesense architecture trade-offs. (ECHO-244)

##### How the 3 Search Modes Fit Together (No Overlap)

| User Action | Search Mode | Backing Engine | Purpose |
|---|---|---|---|
| **Typing in search bar / studio picker** *(before Enter)* | **1. Instant Typeahead / Autocomplete** *(Sub-Decision 1.1A)* | `PostgresService` (`SuggestAnimeTitles`, `SearchCompanies`) + BFF cache | Sub-20 ms navigational jump to a known anime/studio (`"frie"`, `"86"`, `"aot"`, `"進撃"`) with zero ML compute |
| **Pressing Enter / browsing catalogue** *(Milestone 1)* | **2. Traditional Search** (`browseAnime` + `search`) | `PostgresService` (structured browse/sort) + `VectorService` (BGE-M3 dense+sparse text & OpenCLIP image) | Deterministic catalogue filtering and fast keyword/semantic/visual retrieval—no LLM in the loop |
| **Conversational / multi-constraint discovery** *(Milestone 3)* | **3. Unified Natural-Language AI Search** (`aiSearch`) | `AgentService` (`Discover`) → `VectorService` + Knowledge Graph | Intent parsing (mixed Anime/Character/Episode), multi-hop graph+vector retrieval, grounded explanations, and tweakable constraint chips |

#### `Decision 1.4` — Search vs. Browse Filter Inputs & Qdrant Parity (`GAP-5`) — `[Decided]` — ECHO-290, ECHO-255, ECHO-297

*Verified against:*
- **Live code (`libs/common/src/common/config/qdrant_config.py` lines 316–361):** Actually indexes `type`, `status`, `rating`, `source_material`, `is_nsfw`, `genres[].key`, `tags[].key`, `demographics[].key`, `content_warnings[].key` *(the key every spelling of a word shares, ECHO-191)*, `year`, `season`, `duration_seconds`, `sources`, `score.mean`, `score.weighted`, and per-provider `statistics.*`. (ECHO-290)
- **PostgreSQL-only today (not yet indexed in Qdrant):** `company_ids` (studios/producers), `themes`, `atmosphere`, `mood`, `episode_count`, `streaming_platforms`, `country_of_origin`. (ECHO-290, ECHO-294, ECHO-295)
- **External best practices:** Apollo & The Guild GraphQL schema design guidelines (operation-specific filter input types composing shared scalar/range operator inputs). (ECHO-297)

##### Sub-Decision 1.4A — GraphQL Filter Input Modeling (`[Decided]` → Option A) — ECHO-297

> **Decision (`[Decided]`):** Adopt **Option A** — separate `AnimeBrowseFilterInput` (PostgreSQL `browseAnime`) and `AnimeSearchFilterInput` (Qdrant `search`), composing shared scalar/range operator inputs (`IntRangeInput`, `FloatRangeInput`) and canonical GraphQL enums. Guarantees compile-time schema accuracy with zero silent filter drops. Rejected Option B (single shared filter with runtime rejection).

| Option | Type Safety & DX | System & Evolution Impact |
|---|---|---|
| **Option A *(Selected)*: Separate `AnimeBrowseFilterInput` (PostgreSQL) vs. `AnimeSearchFilterInput` (Qdrant) composing shared scalar/range inputs (`IntRangeInput`, `FloatRangeInput`, enums)** | **Compile-time safe.** GraphQL schema + TypeScript codegen make sending an unsupported filter to Qdrant impossible; zero silent filter drops (*"Factual constraints win"*). | Matches Apollo & The Guild's recommended composition pattern. Adding a new Qdrant payload index later is a clean additive field on `AnimeSearchFilterInput` with zero breaking changes. |
| **Option B *(Rejected)*: Single shared `AnimeFilterInput` with runtime rejection on `search`** | Weak — shifts capability mismatches to runtime `BAD_USER_INPUT` errors. | Frontend can accidentally send Postgres-only filters (`studioId`, `episodeCount`) to `search`, requiring fragile UI-side allowlists that duplicate backend knowledge. |

#### `Decision 1.5` — Ownership Matrix & Flow Boundaries Sign-Off — `[Decided]` — ECHO-233, ECHO-297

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
| **Traditional Hybrid Text Search** | `search` anime *(M1)*; `searchCharacters` / `similarCharacters` *(M3)*; `searchEpisodes` *(M4)* | **`<= 300 ms` (Launch CPU)** · `< 80 ms` *(Growth GPU)* | **`< 1,000 ms` provisional (Launch CPU, calibrated in staging)** · `< 150–200 ms` *(Growth GPU)* | `< 10 ms` | `VectorService` BGE-M3 + Qdrant (fixed `prefetch_limit >= 100`) + `ListAnimeByIds` *(design budget / dashboard; [[platform_infrastructure\|§12.3]] Tier P99 governs alerts)* |
| **Visual / Image Search** | `search(image)` *(M1)* | `< 200 ms` | `< 1,000 ms` | `< 15 ms` | Multipart validation + OpenCLIP ViT-L-14 + `ListAnimeByIds` |
| **Knowledge Graph Queries** | `connections`, `connectionPath`, `compareAnime` *(M2)* | `< 100 ms` | `< 2,000 ms` *(matches 2s SQL `SET LOCAL` timeout)* | `< 15 ms` | `PostgresService` bounded recursive SQL (max 5 hops, 50 results) + batch hydration |
| **Natural-Language AI Search** | `aiSearch` *(M3)* | `< 1,500 ms` | `< 5,000 ms` | `< 15 ms` | `AgentService` LLM + multi-hop retrieval (separate SLO from deterministic search) |

#### Image Upload Strategy (Verified for OpenCLIP ViT-L-14) — ECHO-261, ECHO-299

- **Client-Side Optimization (Frontend):** Resize image preserving aspect ratio so the longest edge is **`<= 512–1024 px`** and compress to **WebP (`75–80%` quality) or JPEG (`80–85%` quality)** before upload (shrinks 5–10 MiB screenshots to `~100–250 KiB`). Avoid `< 70%` quality (blocking artifacts distort CLIP embeddings) and avoid rigid square cropping on the client (let OpenCLIP's processor run its canonical `224×224` transform).
- **Transport:** **`multipart/form-data`** binary upload (never Base64 inside JSON, which adds ~33% bloat and doubles RAM via simultaneous string + decoded buffer). Exact route shape (companion HTTP route vs. GraphQL multipart upload) settled in Phase 3. (ECHO-261)
- **Backend Safety Enforcement (`crates/backend`):** Enforce **`5 MiB`** server-side byte cap (never trust the client), check **magic bytes** (JPEG/PNG/WebP only), read header dimensions (`<= 4096×4096` pixels) to stop **decompression bombs** without decoding huge bitmaps, and forward raw bytes to `VectorService` (no redundant re-encoding in BFF). `VectorService` converts RGBA/CMYK → RGB and runs OpenCLIP. (ECHO-261, ECHO-263)

#### GraphQL & Payload Safety Caps (OWASP Recommended vs. Echora Baselines) — ECHO-298, ECHO-299, ECHO-263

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

**Platform Availability Target:** **`99.5%` monthly at Launch** (`~3.6 h/month` error budget; solo-maintainer operational model per [[platform_infrastructure|§12.3]]), graduating to **`99.9%` monthly** (`43.2 min/month`) only when the explicit [[platform_infrastructure|§12.3]] triggers and HA prerequisites are met. *(Note: `docs/observability.md` §3 still lists `99.9%` and is tracked for follow-up sync.)*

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

- **Milestones 1–4 (Public Anonymous Discovery):** (ECHO-298, ECHO-299)
  - **No public mutations** and **zero admin/operator endpoints** (all operator tooling stays in `apps/review_page` + Temporal CLI). (ECHO-298, ECHO-265)
  - **GraphQL hardening:** `limit_depth`, `limit_complexity`, `disable_introspection()` in `production` (enabled in `development` for local DX/tooling), batch requests disabled, strict input bounds. (ECHO-298, ECHO-263)
  - **Same-Origin Path Routing & Zero CORS (`SDR-01`):** Public HTML and API endpoints (`/graphql`, `/api/v1/*`, `/auth/*`) share one canonical site origin (documented as `https://echora.app` as a placeholder; the final production `.com` domain follows the exact same single-host rules, while `cdn.echora.app` stays separate on BunnyCDN). Local development routes those paths through the `web` dev-server proxy so dev and production are both strictly same-origin; `crates/backend` emits **no CORS headers** and carries **no `CorsLayer`**. (ECHO-282, ECHO-299, ECHO-302)
  - **Upload & SSRF defense:** Image search validates magic bytes, file size, and decoded dimensions; `crates/backend` **never** fetches user-supplied URLs (zero SSRF surface). (ECHO-299, ECHO-263)
  - **Internal service security:** Unauthenticated in local dev; before any shared deployment, **mTLS** to all gRPC services with `PostgresService`'s per-method caller ACL restricting `crates/backend` to **read-only RPCs** (zero Postgres, NATS, Redis, or Temporal credentials in M1 `crates/backend`). (ECHO-232, ECHO-242, ECHO-296, ECHO-256)
- **Milestone 5 Readiness (Authenticated Responsive Web App — Anonymous SSR + Same-Origin Hydration, `Q-02`, `SDR-01`):** (ECHO-274)
  - **BFF Token Isolation (IETF OAuth 2.0 for Browser-Based Applications):** Browser JavaScript **never** sees OAuth access/refresh tokens (no `localStorage` tokens, protecting against XSS). `UsersService` owns MAL/AniList OAuth tokens; `crates/backend` sets a single-host **`__Host-echora_session`** (`HttpOnly; Secure; SameSite=Lax; Path=/`, no `Domain=`) cookie automatically sent on same-origin `/graphql`, `/api/v1/*`, and `/auth/*` requests and never leaked to `cdn.echora.app`. **Anonymous SSR (`Q-02`):** Server-rendered HTML is always anonymous and safe-mode (`web` never reads or forwards `__Host-echora_session` during SSR, preventing cross-user cache leaks and preserving future public HTML edge caching); signed-in personal UI (navbar avatar, watchlist controls) hydrates via same-origin `/graphql` after load. (ECHO-245, ECHO-274)
  - **Same-Origin CSRF Defense-in-Depth (`SDR-01`, `SDR-15`):** On **public port `:8000` only**, `POST /graphql`, `POST /api/v1/*`, and all non-callback `/auth/*` routes enforce `SameSite=Lax` + strict `Origin` (or `Referer` fallback when `Origin` is absent) verification matching the canonical site origin + required custom header **`X-Echora-Client`** (same-origin requests are never preflighted, whereas a cross-origin page cannot attach a custom header because the browser would preflight and no CORS policy allows it; `X-Requested-With` removed) + `Content-Type: application/json` on JSON endpoints. Internal SSR port `:8007` omits this browser CSRF guard and rejects any request carrying a `Cookie` header with `400` ([[platform_infrastructure|§8.3]]). OAuth/OIDC callback routes (`/auth/callback/<provider>`) follow the separate `__Host-echora_oauth_tx` browser-binding cookie + atomic single-use `state` + per-provider protocol matrix in [[users_service|§10.5]]. (ECHO-299, ECHO-274)
  - **Per-Resolver Authorization:** Never rely solely on root-level auth; every user-scoped field/mutation enforces verified `UserContext` ownership to prevent IDOR. (ECHO-314)
  - **Cache-Isolation Invariant:** Any GraphQL response touching authenticated user fields (`viewer`, `userEntry`) **must** set `Cache-Control: private, no-store` and `Vary: Cookie`, and **never** enter shared L1 `moka` (or future L2 Valkey) catalogue cache keys. (ECHO-239, ECHO-274, ECHO-314, ECHO-275)

### 2.4 Observability Requirements (Aligned with `docs/observability.md`) — ECHO-300, ECHO-268, ECHO-306

- **Telemetry Bootstrap:** Reuse `common::init_telemetry("echora-backend", &settings)` (`tracing` JSON logs with `trace_id`/`span_id` + OTLP gRPC `:4317`). (ECHO-300)
- ~~**Workspace Gap Identified (`GAP-10`):** `crates/common/src/telemetry.rs` must register `global::set_text_map_propagator(TraceContextPropagator::new())` during `init_telemetry` so W3C `traceparent`/`tracestate` works across all Rust services. (ECHO-196)~~ (ECHO-196)
- **End-to-End Trace Propagation:** (ECHO-256, ECHO-300)
  1. Incoming HTTP (`axum` middleware): extract `traceparent` via `opentelemetry-http::HeaderExtractor` and attach to root HTTP span. (ECHO-300)
  2. GraphQL execution: attach `async-graphql`'s **`tracing` extension** (bridges into workspace `tracing-opentelemetry = 0.33` without `opentelemetry` crate version skew; scalar field tracing disabled to prevent span explosion). (ECHO-300)
  3. Outgoing gRPC (`tonic` client interceptor): inject current span context into `tonic::metadata::MetadataMap` so `PostgresService`, `VectorService`, and `AgentService` nest cleanly under the BFF span. (ECHO-256)
  4. Outgoing `UpdateService.RequestRefresh` gRPC call: propagate trace context header (which `update_service` forwards into Temporal per `docs/observability.md` Phase D). (ECHO-279, ECHO-256)
- **Metrics (extending `docs/observability.md` registry):** (ECHO-300, ECHO-268, ECHO-306)
  - `echora_backend_http_requests_total` / `echora_backend_http_duration_seconds` (with `TraceBasedExemplarFilter`) (ECHO-300)
  - `echora_backend_graphql_operations_total` & `echora_backend_graphql_errors_total` (labeled by `operation_name`, `error_code` — critical because GraphQL errors return HTTP `200`!) (ECHO-300)
  - `echora_backend_inflight_requests` (UpDownCounter) (ECHO-300)
  - `echora_backend_cache_lookups_total` (by `cache_tier`, `key_kind`, `outcome`: `hit`/`miss`/`error`) (ECHO-300)
  - `echora_backend_refresh_triggers_total` (by `entity_type`, `outcome`: `started`/`skipped_bot`/`skipped_fresh`/`skipped_dedupe`/`skipped_rate_cap`/`failed`) (ECHO-300)
  - `echora_backend_downstream_rpc_duration_seconds` & `echora_backend_downstream_rpc_errors_total` (by `service`, `method`, `grpc_code`) (ECHO-256, ECHO-300)
- **PII Hygiene:** Mirror `OTEL_RECORD_QUERY_TEXT=false` in production (never record raw user search text, cookies, `Authorization` headers, or raw client IPs in traces/logs; log hashed/anonymized rate-limit buckets only if needed). (ECHO-300)

### 2.5 Phase 2 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 2.1` — Latency SLOs, Payload Caps & GraphQL Safety Budgets — `[Decided]` — ECHO-298, ECHO-299, ECHO-263

> **Decision (`[Decided]`):** Approved Section 2.1 latency baselines (all entities: anime, characters, episodes, companies; to be benchmarked/tuned with k6 once live), client-side image downscale (`<= 512–1024 px`, WebP `75–80%` / JPEG `80–85%`) + `multipart/form-data` + backend `5 MiB` / magic-byte / `4096×4096` safety enforcement, OWASP-aligned `async-graphql` caps (`128 KiB` JSON body, `limit_depth(8)`, `limit_recursive_depth(8)`, `limit_complexity(500)` charged per remote call/list + CI check over every Trusted Document, `limit_directives(5)`, batching disabled, Relay `first <= 50` paired with optional `after`), and `<= 60 s` end-to-end public freshness (`Q-07`, `R-07`, zero NATS consumer in M1 BFF).

*Verified against:* OWASP GraphQL Cheat Sheet, `async-graphql` v7 `SchemaBuilder` guards (`limit_depth`, `limit_recursive_depth`, `limit_complexity`, `limit_directives`), and OpenCLIP ViT-L-14 visual search upload/preprocessing best practices.

#### `Decision 2.2` — Rate Limiting & Bot Protection Layering — `[Decided]` → Option A — ECHO-238, ECHO-282, ECHO-299

> **Decision (`[Decided]`):** Adopt **Option A (Tiered Hybrid — No Redis in `crates/backend` for Milestone 1)** — Infra Edge (coarse IP/WAF) + `tower_governor` in-memory GCRA inside `crates/backend` for reads, GraphQL, and launch visual-search per-IP caps (explicitly divided by replica count at Launch, acceptable at 2 replicas; refresh-on-open cap ownership settled in Refresh/Temporal policy). Distributed Valkey quotas are added only when Milestone 5 `auth_valkey` or `> 4` replicas warrant them. Rejected Option C (edge-only).

*Verified against:* `tower_governor` / `governor` (in-memory atomic GCRA, nanosecond latency, per-replica approximate limits) vs. distributed Redis rate limiting (1–3 ms TCP hop per request, globally exact across replicas, Redis failure-mode coupling).

**Trusted-Proxy & Bot-Signal Rule:** Because `crates/backend` sits behind an Infra Edge reverse proxy/CDN, client IPs and bot-classification flags are read **only** from trusted proxy headers (stripped/overwritten at the edge so clients cannot spoof them), falling back in local dev to peer socket IP + known-crawler User-Agent filtering (`Googlebot`, `Bingbot`, `GPTBot`, CLI clients) for refresh-on-open gating.

| Option | Latency & Complexity | System-Wide Trade-Offs |
|---|---|---|
| **Option A *(Selected)*: Tiered Hybrid (No Redis in M1 `crates/backend`) — (1) Infra Edge (coarse IP/WAF + AI Crawl Control), (2) `tower_governor` in-memory GCRA in `crates/backend` for GraphQL reads, visual search, and per-visitor refresh hints (`1 / 5 min`), (3) Centralized global refresh cap (`3/min` + `15 min` dedupe) inside `UpdateService`; distributed Valkey quotas added only when M5 `auth_valkey` or `> 4` BFF replicas warrant them** | **~0 ms** overhead on all reads (lock-free atomic GCRA); zero Redis dependency in Milestone 1. | **Best balance of speed, resilience, and Launch simplicity.** Cheap catalogue reads stay blazing fast with zero network hop; global refresh budgets are enforced centrally by `UpdateService` (`1` pod at Launch, graduating to Temporal Fairness Keys before adding a 2nd `update_service` pod). Memory-bounded GCRA map prevents random-IP heap bloat. |
| **Option B *(Deferred to Growth / M5)*: Distributed Valkey rate limiting on every incoming HTTP/GraphQL request** | Adds **1–3 ms** Valkey round-trip + Lua script execution to *every* request. | Globally exact across many autoscaled pods, but unnecessary at 2 Launch replicas when Infra Edge handles coarse IP throttling and `UpdateService` caps global refreshes. |
| **Option C *(Rejected)*: Infra Edge rate limiting only (zero rate limiting in `crates/backend`)** | Zero code in `crates/backend`. | Infra Edge only sees `POST /graphql`—cannot enforce operation-specific budgets (`aiSearch` vs. `browseAnime` vs. refresh-on-open) and leaves local/internal environments unprotected. |

#### `Decision 2.3` — Security Posture & Milestone 5 Auth/CSRF Readiness — `[Decided]`

> **Decision (`[Decided]`):** Approved Section 2.3 security posture — disable GraphQL introspection in `production` (enabled in `development`; frontend codegen uses exported `.graphql` SDL), disable GraphQL query batching, enforce same-origin path routing with zero CORS headers (dev uses the `web` dev-server proxy) + internal mTLS & read-only `PostgresService` ACL, and standardize Milestone 5 authentication on the IETF BFF-for-Web pattern (`__Host-echora_session` `HttpOnly; Secure; SameSite=Lax; Path=/` cookie with Anonymous SSR and same-origin client hydration; MAL/AniList OAuth tokens isolated in `UsersService`; public `:8000` same-origin CSRF defense via `Origin` + `X-Echora-Client` + JSON content type while internal SSR `:8007` omits CSRF and rejects `Cookie` headers; `/auth/callback/<provider>` OAuth/OIDC callbacks protected by `__Host-echora_oauth_tx` + atomic single-use `state` + the [[users_service|§10.5]] per-provider protocol matrix; per-resolver authorization; strict public/private cache isolation with `Cache-Control: private, no-store` and `Vary: Cookie` on user-scoped responses).

*Verified against:* OWASP GraphQL Security Cheat Sheet + IETF OAuth 2.0 for Browser-Based Applications (BFF pattern).

| Topic | Proposed Policy | Trade-Off |
|---|---|---|
| **Production Introspection** | Disabled in `production` (`disable_introspection()`), enabled in `development`. Frontend codegen reads the exported `.graphql` SDL artifact in CI/repo. | Harder for casual attackers to enumerate schema; zero impact on DX because frontend uses checked-in/released SDL. |
| **GraphQL Query Batching** | **Disabled** (single operation per HTTP request). | Prevents OWASP batch brute-force/amplification; frontend still fetches multiple widgets in 1 round-trip using standard GraphQL field aliases inside one complexity-capped query. |
| **Milestone 5 Cookie `SameSite` Policy** | `HttpOnly`, `Secure`, **`SameSite=Lax`** (not `Strict`) + CSRF defense-in-depth (`Content-Type: application/json` + `Origin` check + custom header on mutations). | **`SameSite=Lax` vs. `Strict` trade-off:** `Strict` drops the session cookie on top-level cross-site links (e.g., clicking an Echora anime link from Reddit/Discord makes the user appear logged out on first load!), whereas `Lax` preserves login on top-level GET navigations while still blocking cross-site POSTs, paired with explicit CSRF header/Origin checks on mutations. |

#### `Decision 2.4` — Graceful Degradation Matrix & Observability Contract — `[Decided]` → Option A — ECHO-239, ECHO-256, ECHO-300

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

- **Primary API:** **GraphQL over HTTP** on `crates/backend`: (ECHO-297, ECHO-261)
  - `POST /graphql` (`Content-Type: application/json`, `128 KiB` body cap) — all queries (strictly **Trusted Documents** allowlist in production; raw queries allowed in `development`) and Milestone 5 mutations. **No `GET /graphql` or GraphQL CDN caching at Launch (`R-11`).** (ECHO-297, ECHO-261)
- **Minimal Companion HTTP Routes (kept strictly focused):** (ECHO-261, ECHO-301, ECHO-274)
  - `GET /health/live` — liveness probe (local process up, zero downstream checks). (ECHO-261)
  - `GET /health/ready` — **local-only Kubernetes readiness probe (`R-01`)** (returns `200 OK` when started, config valid, and not draining; flips to `503` immediately on `SIGTERM`/`SIGINT` drain; **never** probes `PostgresService`, `VectorService`, or any remote dependency so stale-on-error stays live during DB outages; `startupProbe` is local-only too). (ECHO-261)
  - `GET /health/upstream` *(`F-03`, `SDR-02`, `SDR-03`, internal Envoy active health check **only** — served on both `:8000` and `:8007`, NEVER on the public `HTTPRoute`)* — returns `503` purely from local in-process state (zero probe RPCs!) **strictly while the Core `PostgresService` circuit breaker is `Open`**, and returns `200 OK` **only once** the pod's own lightweight background recovery probe (`GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)`) succeeds and closes the breaker — visitors are never used as trial probes; during a global DB outage (`0/2` healthy), Envoy's panic mode routes across all pods so stale-on-error keeps serving. (ECHO-256, ECHO-261, ECHO-302)
  - `POST /api/v1/refresh-hint` *(`R-22`, `F-06`, `SDR-01`)* — fire-and-forget same-origin post-load browser beacon (`{ "token": "<signed refreshHintToken>" }` → `204 No Content`, `Cache-Control: no-store`, `Content-Type: application/json` + strict `Origin` check + `X-Echora-Client` — which a cross-origin page cannot attach because the browser would preflight and no CORS policy allows it — plus `1 / 5 min` per visitor IP on `CF-Connecting-IP`). Fired **only** when `Anime`/`Episode`/`Character.refreshHintToken` is non-null (~5% of views). Keeps Milestone 1 GraphQL strictly read-only. (ECHO-238, ECHO-281, ECHO-261)
  - `POST /api/v1/search/visual` *(`Decision 3.1A`, `[Decided]`)* — dedicated `multipart/form-data` endpoint for image-only and multimodal (text + image) search (`5 MiB` body cap, magic-byte + `4096×4096` header check, GPU quota; `payload` JSON `{ "queryText"?: string, "filter"?: AnimeSearchFilterInput, "first"?: 1..=50 }`) returning `{ "items": [AnimeCard] }` JSON (canonical contract in §5.1). (ECHO-259, ECHO-261)
  - `POST /api/v1/character-view` *(Post-M1, Character only)* — fire-and-forget same-origin post-load beacon (`{ "characterId": "<uuid>" }` → `204 No Content`, `Origin` + `X-Echora-Client`, bot-filtered via `cf.client.bot`/`X-Is-Verified-Bot`, rate-limited) computing length-prefixed daily-salted HMAC dedupe keys and batching every `60 s` or `2,000` views (and flushing on `SIGTERM`; at most `10,000` held per pod) to `UpdateService.RecordCharacterViews` (`:8006`) so `/character/:id` stays pure-read and `sa/backend` stays read-only against `PostgresService`. (ECHO-288, ECHO-254, ECHO-301)
  - `POST /api/v1/presence` *(M5 / Growth, pullable earlier when ephemeral Valkey exists)* — tab-visible (`document.visibilityState === "visible"`) `45–60 s` heartbeat (`{ "entityType", "entityId", "tabId" }` → `204 No Content`, ephemeral in-memory tab UUID, zero cookies/PII, per-IP-hash cap & bot filter) feeding an ephemeral non-auth Valkey Sorted Set (`90 s` active window, `120 s` key TTL) for `liveViewerCount` on `Anime`, `Character`, and future `Manga`. (ECHO-274)
  - `POST /api/v1/library/import`, `/auth/*`, & `/auth/callback/<provider>` *(Milestone 5)* — unlinked MAL/Kitsu/AniDB XML list import upload, non-callback auth/linking initiation (CSRF-guarded on `:8000`), and OAuth/OIDC sign-in & account-linking callbacks (`/auth/callback/<provider>`, CSRF-exempt, `__Host-echora_oauth_tx` + [[users_service|§10.5]] per-provider matrix) delegated to `UsersService`. (ECHO-292, ECHO-274)

### 3.2 Request Lifecycle & Tower Middleware Onion — ECHO-299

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

### 3.3 Cross-Service Fan-Out, `DataLoader` Hydration & Downstream Transports — ECHO-239, ECHO-256, ECHO-259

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

#### Downstream Transport Configuration Summary — ECHO-231, ECHO-232, ECHO-238, ECHO-256

| Downstream | Protocol & Crate | Connection & Execution Pattern |
|---|---|---|
| **`PostgresService`**, **`VectorService`**, **`AgentService`**, **`UsersService`** | **Tonic gRPC (`tonic 0.14`)** via `crates/echora_protos` | **Headless K8s Services (`clusterIP: None`)** to avoid L4 HTTP/2 pinning (`F-05`): Rust callers use a shared `crates/common` helper around `Channel::balance_channel` (15–30 s DNS `lookup_host` refresh + `ClientTlsConfig::domain_name` set to the Service DNS name because connections target pod IPs); Python callers (`vector_service`, `agent_service`, `enrichment_service`) use gRPC's built-in `dns:///<service>:<port>` with a `round_robin` service config. All servers enforce `max_connection_age = 300 s` + `15 s` grace (`grpc.max_connection_age_ms` / `grpc.max_connection_age_grace_ms` in Python). Calls carry `http2_keep_alive_interval`, `tcp_nodelay`, `CompressionEncoding::Gzip`, W3C `traceparent`, and one cumulative per-operation deadline propagated as `grpc-timeout` via `request.set_timeout(remaining)`. |
| **`UpdateService.RequestRefresh` (`:8006`)** | **Tonic gRPC (`tonic 0.14`)** via `crates/echora_protos` | Internal fire-and-forget gRPC client behind bounded `Semaphore(32)` + `500 ms` timeout (`R-16`). `crates/backend` holds **zero** Temporal SDK/address; `UpdateService` owns the global `3/min` cap, `15 min` dedupe, and Temporal dispatch. |
| **In-Process L1 Cache (`CacheStore`)** | **`moka 0.12` (`future`)** | Byte-budgeted in-process TinyLFU cache (`fresh_until <= 60 s`, `1 h` hard stale-on-error) + per-key single-flight stale-refresh guard. **Zero Redis and zero NATS in Milestone 1** (`CacheStore` trait reserves the clean seam for Growth L2 Valkey). |

### 3.4 Phase 3 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 3.1` — Companion Image Upload Route, Trusted Documents (`R-11`) & `aiSearch` Delivery — `[Decided]` — ECHO-297, ECHO-261, ECHO-270, ECHO-276

##### Sub-Decision 3.1A — Visual & Multimodal Search Upload Wire Shape (`Text-Only`, `Image-Only`, `Text + Image`) — `[Decided]` → Option 1 — ECHO-297, ECHO-261

> **Decision (`[Decided]`):** Adopt **Option 1** — keep `/graphql` strictly `application/json` (`128 KiB` cap) for text-only search (`search`), and route image-only and text+image (multimodal) searches to a dedicated companion Axum route `POST /api/v1/search/visual` (`multipart/form-data`: `image` binary + JSON `payload`, `5 MiB` cap, magic-byte/`4096×4096` check, Tier 3 GPU quota) calling the exact same internal `backend_core` search + `ListAnimeByIds` hydration service. Rejected Option 2 (GraphQL Multipart Request Spec widens `/graphql` body limit & CSRF surface) and Option 3 (two-step upload adds extra round-trip & temporary storage for throwaway search images).

`VectorSearchService.Search` (`protos/vector_service/v1/vector_search.proto`) supports all three modalities: **text-only** (`query_text`), **image-only** (`image`), and **multimodal text + image** (`query_text` + `image`).

| Option | Security & Memory Profile | Developer Experience & Round-Trips |
|---|---|---|
| **Option 1 *(Selected)*: Text-only on `POST /graphql`; Image-only & Text+Image on dedicated companion route `POST /api/v1/search/visual` (`multipart/form-data`: `image` binary + `payload` JSON `{ "queryText"?: string, "filter"?: AnimeSearchFilterInput, "first"?: 1..=50 }`) sharing one internal Rust `execute_anime_search(...)` service** | **Strongest isolation:** `/graphql` stays strictly `application/json` with a tight `128 KiB` cap (zero CORS simple-request multipart CSRF exposure or 5 MiB JSON AST bombs on `/graphql`); `/api/v1/search/visual` gets its own `5 MiB` streaming `axum::extract::Multipart` cap, magic-byte/dimension guard, custom header `X-Echora-Client` check, and Tier 3 GPU quota. | **1 HTTP round-trip**, zero temp storage/S3 cleanup, zero duplicated search/hydration logic (both routes call the same `backend_core` use case and return `{ "items": [AnimeCard] }` reusing the exact `AnimeCard` schema per §5.1). Minor trade-off: frontend calls one companion route when an image is attached (typed via exported OpenAPI schema) with a fixed card projection rather than arbitrary GraphQL field selection. |
| **Option 2 *(Rejected)*: GraphQL Multipart Request Spec (`async-graphql::Upload` on `/graphql`) for all 3 modalities** | **Weaker isolation / more custom guards:** Forces `/graphql` to accept `multipart/form-data` (a CORS "simple request" skipping preflight, requiring custom anti-CSRF header enforcement on `/graphql`) and requires content-type-aware body limiting so `5 MiB` multipart uploads don't accidentally allow `5 MiB` JSON AST bombs. | Unified single `/graphql` URL (`search(text, image, filters, limit)`) and full GraphQL field selection even when an image is attached. Requires GraphQL multipart client wiring (`operations` + `map`). |
| **Option 3 *(Rejected)*: Two-step upload (`POST /api/v1/uploads` → `uploadId` → GraphQL `search(text, imageUploadId)`)** | Good isolation on `/graphql`, but requires temporary server/Redis/S3 storage and TTL cleanup for ephemeral search screenshots we never persist. | **2 HTTP round-trips** (extra latency & infra state for throwaway query images). *(Better reserved for persistent user avatars in Milestone 5 if needed.)* |

##### Sub-Decision 3.1B — First-Party Trusted Documents Allowlist (`R-11`) & Milestone 3 `aiSearch` Delivery — `[Decided]` → Option A *(Streaming `[Deferred]` for Milestone 3 Benchmark)* — ECHO-298, ECHO-263, ECHO-270, ECHO-276

> **Decision (`[Decided]`):** Because `/graphql` serves **only Echora's first-party frontend (`Q-10`)**, replace open APQ and `GET /graphql` CDN caching with a **build-time Trusted Documents allowlist (`R-11` Option A, refined in `Q-01`/`F-11`)**: `@graphql-codegen/cli` (`client-preset`, `persistedDocuments: true`) emits `persisted-documents.json` (SHA-256 hash → query), loaded into a read-only `CacheStorage` (`set` is a no-op) behind `async-graphql`'s `ApolloPersistedQueries` extension. **Wire format & bypass closure:** clients send `{ "extensions": { "persistedQuery": { "version": 1, "sha256Hash": "<hex>" } }, "variables": {...} }` and show a soft-reload prompt on `PersistedQueryNotFound` (>14-day tabs); in `production`, the HTTP handler rejects any request containing a non-empty `query` string with `BAD_USER_INPUT` *before* it reaches the schema (only hash-only requests execute; raw queries stay allowed in `development`; covered by a mandatory unit test sending an unlisted query with its valid SHA-256 hash). **Decoupled ConfigMap delivery (`Q-01`/`F-11`):** mount the merged 14-day additive manifest (`linguist-generated=true`, CI fails above **`900 KiB`** under K8s's `1 MiB` ConfigMap ceiling) as a **Kubernetes ConfigMap mounted as a whole volume (never `subPath`)** at `BACKEND_PERSISTED_DOCUMENTS_PATH`; `backend`'s pod template carries a Helm checksum annotation of the manifest so `helm upgrade` rolls `backend` without rebuilding the Rust image and finishes before `web` deploys (keeping Reloader strictly for certificates; identical workflow today in-monorepo and after `web/` splits to its own repo). Leave **both** `/graphql` (`POST` only) and SSR HTML uncached at Cloudflare at Launch (giving BFF `moka` the full `60 s` end-to-end fresh TTL). Start Milestone 3 `aiSearch` with **Option A (standard Request/Response)** while keeping `AiDiscoveryResponse` `@defer`-ready (`[Deferred]` for Milestone 3 benchmark).

| Topic | Proposed Approach | Trade-Off |
|---|---|---|
| **Trusted Documents (`POST /graphql` Only) vs. Open APQ + `GET /graphql`** | **Option A *(Selected)*:** Strictly `POST /graphql` with build-time **Trusted Documents allowlist** (`R-11`: `persisted-documents.json` loaded into a read-only `CacheStorage`, rejecting any non-empty `query` string in production before schema execution). Leave both `/graphql` and SSR HTML uncached at Cloudflare at Launch so BFF `moka` gets the full `60 s` fresh budget.<br/>**Option B *(Rejected for Launch)*:** Open APQ + `GET /graphql` with CDN caching (widens query surface and requires CDN cookie-bypass coordination before traffic justifies edge GraphQL caching). | Option A eliminates arbitrary third-party GraphQL queries in production, avoids URL-length/CDN-cache-key complexity, and stays cleanly compatible with Milestone 5 authenticated queries without cache-leak risk. |
| **Milestone 3 `aiSearch` Delivery** | **Option A *(Selected for initial Milestone 3)*:** Start with standard **synchronous GraphQL request/response** (`< 5 s` P99 with skeleton loading UI) and `@defer`-ready field separation (`interpretedQuery`, `hits`, `explanation`).<br/>**Option B *(`[Deferred]` — planned upgrade & benchmark in Milestone 3)*:** Progressive streaming (`@defer` / SSE + server-streaming `AgentService.Discover`) once vLLM explanations are live and measured. | Avoids premature SSE/proxy-buffering complexity during Milestone 1 while keeping a clean ~1–2 day non-breaking upgrade path to streaming in Milestone 3. |

#### `Decision 3.2` — Launch Caching Topology (In-Process `moka` Only, Time-Based `<= 60 s` Expiry, Zero Redis & Zero NATS in M1) — `[Decided]` — ECHO-239, ECHO-263, ECHO-275

> **Decision (`[Decided]`):** Launch `crates/backend` with **in-process `moka::future::Cache` ONLY** — **zero Redis/Valkey AND zero NATS consumer** in `crates/backend` during Milestone 1 (per Echora's Zero Legacy rule; keep only the `CacheStore` trait in `crates/backend_core` so shared L2 Valkey can plug in at `> 4` replicas or [[platform_infrastructure|§13.3]] PG CPU trigger). Size `moka` by a **byte budget (`384 MiB` default via `weigher` covering the measured `~320 MB` hot catalogue inside a `1 GiB` pod memory limit**, calibrated in staging from `container_memory_working_set_bytes` with no guessed per-entry overhead constant; `F-10`). Because public catalogue pages allow **`<= 60 s` end-to-end staleness (`Q-07`)**, expiry uses **true background Stale-While-Revalidate (`45 s` soft / `60 s` hard fresh ceiling / `1 h` stale-on-error)**: between `45 s` and `60 s`, requests return immediately (`< 2 ms`) and trigger ONE single-flight background refresh so hot pages avoid 60-second P99 stalls; past `60 s`, requests refresh synchronously behind the single-flight guard and fall back to stale-on-error if `PostgresService` fails or the breaker is open (with `DEADLINE_EXCEEDED` counted as a breaker failure — no duplicate per-entry `retry_after` timer). Pair with a separate **negative `moka` cache (`10,000` entries, `60 s` TTL)** strictly to absorb repeated 404s on the same dead UUID (old links, retrying crawlers). *Supersedes Topic 1's version-checked-fill requirement (version-checked atomic stores become required only if NATS event invalidation is ever re-enabled later); Topic 2's per-ID `AnimeCard` cache stands on reuse + bounded `<= 60 s` freshness; Milestone 5 user data is never cached and stays strictly RYOW.*

##### Cache Lookup Waterfall & Placement Matrix (Exact Routing Rule) — ECHO-239, ECHO-259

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

#### `Decision 3.3` — Request Lifecycle, Middleware Onion & `DataLoader` Hydration Sign-Off — `[Decided]` — ECHO-256, ECHO-259, ECHO-299

> **Decision (`[Decided]`):** Approved Section 3.2 Tower middleware ordering (`TraceLayer` → Same-Origin `Origin` / `X-Echora-Client` CSRF Guard → Trusted-Proxy IP/Bot + Tier 2 `tower_governor` → Global `TimeoutLayer` → Route `DefaultBodyLimit` → Request-scoped `GraphQLContext` + `DataLoader`s; `CorsLayer` removed per `SDR-01` same-origin routing and origin `CompressionLayer` removed per `F-10` so Cloudflare Free serves Zstandard), the fastest-first cache lookup waterfall & placement matrix, persistent HTTP/2 Tonic channels, and the unified vector-search over-fetch window (`limit = min(first + 5, 100 - offset)`, `SDR-04`) before `ListAnimeByIds` hydration. Phase 3 is complete.

---

## Phase 4 — Entity, Domain & Contract Models

**Status:** `[Decided]`

*Verification notes (Phase 4 research):*
- **Internal proto audit:** Verified every field in `protos/shared_proto/v1/anime.proto` (`Anime`, `Character`, `Episode`, enums, `map<string, T>` fields, AI-only fields `synopsis`/`plot`/`setting`/`spoilers`/`atmosphere`/`mood`, and `Character.spoiler_attributes`), plus `protos/shared_proto/v1/error.proto` (`ErrorDetails`) and `protos/postgres_service/v1/postgres_service.proto` (`VisibleAnime`, `VisibleEpisode`, `VisibleCharacter`).
- **External standards & Rust built-ins:** Verified GraphQL **Errors-as-Data (Union)** vs. **Top-Level `errors` + `extensions`** (`async-graphql::ErrorExtensions`), Relay Cursor Connection built-ins (`async-graphql::connection::{Connection, Edge, PageInfo}`) with opaque Base64URL keyset cursors and `limit + 1` `hasNextPage` calculation (avoiding `SELECT COUNT(*)`), and versionless GraphQL schema evolution (`@deprecated(reason: "...")`, additive changes, CI breaking-change checks).

### 4.1 Anti-Corruption Layer: Internal Protos vs. Public View Models — ECHO-246, ECHO-259, ECHO-267

`crates/backend` **never** exposes raw `prost`/Tonic protobuf structs directly to GraphQL. Pure mapping functions translate downstream messages into tailored View Models (destructured exhaustively so proto additions fail at compile time, matching `echora_contracts.md`):

| Layer | Downstream Internal Model (`protos/`) | Public BFF View Model (GraphQL / JSON) | Anti-Corruption Rule |
|---|---|---|---|
| **Slim Card Projection** | New `PostgresService` `AnimeCard` / `CharacterCard` / `EpisodeCard` / `CompanySummary` / `SourceMaterialSummary` | `AnimeCard`, `CharacterCard`, `EpisodeCard` *(includes parent `animeId` & `animeTitle` so episode search hits render without N+1 lookups)*, `CompanySummary`, `SourceMaterialSummary` | Purpose-built slim projections returned directly by `BrowseAnime` & `List*ByIds` (never fetching full 15-table `VisibleAnime` just to render a browse/search card). |
| **Canonical Detail Models** | `VisibleAnime`, `VisibleEpisode`, `VisibleCharacter` | `Anime`, `Episode`, `Character`, `Company` | **Strips internal operational fields only:** `version`, `next_refresh_at`, and `entity_type` stay internal to `crates/backend` (for caching, refresh-on-open, and GraphQL `__typename`). **`partialSources` stays exposed** on full `Anime` detail as `PartialSource { provider, url, sharedWithAnime: [AnimeCard!] }` (locked in `Decision 5.1`, nullable per `R-02`, enabling direct navigation to Echora's own sibling `/anime/:id` pages alongside external provider URLs). |
| **Proto `map<string, T>` Fields** | `Anime.titles`, `Anime.statistics`, `Character.attributes`, `Character.spoiler_attributes`, `Episode.streaming` | Typed GraphQL lists (`[LocalizedTitle!]!`, `[ProviderStatistics!]!`, `[CharacterAttribute!]!`, `[EpisodeStreamingLink!]!`) | GraphQL has no native `Map` type; explicit key/value objects stay strongly typed and deterministic (sorted by key). |
| **AI-Only & Spoiler Fields** | `Anime.synopsis`/`plot`/`setting`/`spoilers`/`atmosphere`/`mood`; `Episode.synopsis`/`spoilers`; `Character.description`/`spoilers`/`spoiler_attributes` | Nullable scalars (`String`) / empty lists (`[String!]!`), with **spoilers isolated in separate explicit fields** | Never falls back to provider synopses; frontend renders gracefully when null/empty and only fetches/reveals `spoilers` / `spoilerAttributes` behind an explicit user spoiler toggle. |
| **Retrieval & Search Wrappers** | `VectorService.SearchData` + hydrated `AnimeCard` / `CharacterCard` / `EpisodeCard`; `AgentService.Discover` (mixed entity hits) | Milestone 1 `search` → `AnimeCardConnection` directly (no synthetic signals); `searchCharacters` / `searchEpisodes` → `CharacterCardConnection` / `EpisodeCardConnection`; Milestone 2/4 `similarAnime` → `SimilarAnimeResult`; Milestone 3–4 unified `aiSearch` → `AiDiscoveryResponse` wrapping union `AiDiscoveryEntity` (`AnimeCard \| CharacterCard \| EpisodeCard`) + `signals`, `explanation`, and `relationshipEvidence` (reusing `GraphPath`) | Keeps canonical cards (`AnimeCard`, `CharacterCard`, `EpisodeCard`, etc.) pure and reusable everywhere; avoids fake Milestone 1 signals; lets `AgentService` return any single type or mixed combination in one ranked response; keeps `interpretedQuery`, `hits`, and `explanation` cleanly separated for Milestone 3 `@defer` streaming. |
| **Typeahead Suggestions** | `PostgresService.SuggestAnimeTitles` / `SearchCompanies` | `AnimeSuggestion { id, title, titleRomaji, titleJapanese, type, year, cover }`, `CompanySuggestion { id, name, animeCount }` | Ultra-slim (~150 bytes/item) for `< 20 ms` dropdown rendering. |
| **Knowledge Graph (Milestone 2)** | `PostgresService` `FindNeighbors`/`FindReachable`/`FindPath`/`CompareEntities` + `DataLoader` hydrators | `GraphNode` (`interface` or `union`: `AnimeCard \| CharacterCard \| CompanySummary \| SourceMaterialSummary`), `GraphEdge { edgeType, direction, providerAgreementCount }`, `GraphPath`, `AnimeComparison` | Preserves edge type, direction, and provenance counts so a *Shared Studio* edge is never conflated with a *Sequel*. |

### 4.2 Canonical Error Model (Two-Tier GraphQL Standard + Transport Layer) — ECHO-233, ECHO-250, ECHO-297, ECHO-261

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

#### HTTP Transport vs. GraphQL Execution Error Boundary — ECHO-233, ECHO-261

| Layer | HTTP Status | Examples | Response Format |
|---|---|---|---|
| **1. Pre-GraphQL Axum / Tower Middleware** *(rejected before GraphQL parses/runs)* | **`400`**, **`413`**, **`415`**, **`429`** (+ `Retry-After`), **`504`** | Malformed JSON body (`400`), JSON `> 128 KiB` (`413`), wrong `Content-Type` on `/graphql` (`415`), Tier 2 `tower_governor` IP burst limit (`429`), global Tower request timeout (`504`) | Canonical JSON `{ "error": { "code", "message", "retryable", "requestId" } }` |
| **2. GraphQL Execution (`POST /graphql`)** *(covers BOTH BFF pre-checks AND downstream gRPC failures)* | **Always HTTP `200 OK`** *(GraphQL convention; enables partial responses where unaffected fields still resolve in `data`)* | **BFF pre-checks (never hit downstream):** invalid bounds (`first: 500`), bad/mismatched cursor, depth/complexity exceeded, unlisted raw `query` in prod, missing M5 session cookie, disabled feature flag, per-IP/route rate limits.<br/>**Downstream failures:** `PostgresService`/`VectorService`/`AgentService` timeout, unavailable, internal error. | `{ "data": ..., "errors": [{ "message", "path", "extensions": { "code", "retryable", "field?", "requestId" } }] }` |
| **3. Companion REST Route (`POST /api/v1/search/visual`)** | Standard HTTP **`400`**, **`413`**, **`415`**, **`429`**, **`503`**, **`504`**, **`500`** | Image `> 5 MiB` (`413`), invalid magic bytes / `> 4096×4096` (`415`/`400`), GPU quota (`429`), `VectorService` unavailable (`503`) / timeout (`504`) | Exact same canonical JSON `{ "error": { "code", "message", "retryable", "field?", "requestId" } }` sharing identical `code` values |

#### Downstream gRPC & BFF Pre-Check → Canonical BFF `ErrorCode` Mapping (Single Mapping Function) — ECHO-233, ECHO-241, ECHO-250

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

### 4.3 Cursor Pagination, Sorting & Schema Evolution — ECHO-244, ECHO-297, ECHO-298

- **Forward-Only Relay Connections (`async-graphql::connection::Connection`):** (ECHO-297)
  - Arguments: `first: Int = 20` (clamped/validated `1..=50`) and `after: String` (optional). No `last`/`before` (backward cursor pagination is unnecessary for web infinite scroll / "Load More" and complicates keyset SQL). (ECHO-297)
  - **Server-Side Filtering, Sorting & Opaque Keyset Cursor Ownership (`PostgresService`):** All SQL `WHERE` filtering, `ORDER BY` sorting, `LIMIT (first + 1)` fetching, and opaque keyset cursor encoding/validation (Google AIP-158 `page_token` / per-edge cursors encoding `{ "v": 1, "s": "<sort_key>", "k": "<primary_sort_value>", "id": "<uuidv7>" }`) live inside **`PostgresService`** (and Qdrant payload filtering/ranking inside **`VectorService`**). `crates/backend` **never** sorts or filters rows in memory—it only validates input bounds (`1..=50`), forwards the filter/sort/opaque token, maps `INVALID_ARGUMENT` (e.g., sort-key mismatch) to `BAD_USER_INPUT`, and wraps the returned page into a Relay `Connection`. (ECHO-244)
  - **`limit + 1` `hasNextPage`:** `PostgresService` fetches `page_size + 1` rows; if `page_size + 1` come back, `hasNextPage = true` and the extra row is dropped—zero `SELECT COUNT(*)` overhead! (ECHO-244, ECHO-246)
- **Schema Evolution & Versioning Strategy:** (ECHO-298, ECHO-261)
  - **`/graphql`:** **Versionless continuous evolution** — additive types, fields, and optional inputs only; retiring fields uses `@deprecated(reason: "Use X instead")` monitored via GraphQL operation telemetry until usage hits zero, then removed cleanly (Zero Legacy policy). Automated CI schema diff check prevents accidental breaking changes. (ECHO-298)
  - **`/api/v1/search/visual`:** Explicit `/api/v1/` path prefix for the companion binary upload endpoint. (ECHO-299)
  - **Downstream Protos:** Governed by `echora_contracts.md` (`buf breaking` + compile-time exhaustive destructuring/matching in `crates/backend`). (ECHO-298)

### 4.4 Phase 4 Trade-Off Analysis & Open Decisions (`[Decided]`) — ECHO-233, ECHO-244, ECHO-297, ECHO-264

#### `Decision 4.1` — View Model Projections & Anti-Corruption Mapping Rules — `[Decided]` — ECHO-259, ECHO-263

> **Decision (`[Decided]`):** Approved all five ACL rules:
> - **4.1.1:** Dedicated slim card projections (`AnimeCard`, `CharacterCard`, `EpisodeCard` with parent `animeId`/`animeTitle`, `CompanySummary`, `SourceMaterialSummary`) returned directly from `PostgresService` for browse/search/hover/graph views; full entity models loaded only on detail pages.
> - **4.1.2.1:** Hide strictly operational fields (`version`, `next_refresh_at`, `entity_type`); **keep `partialSources` exposed** on full `Anime` detail (revisit displaying partial vs. canonical provider links in Phase 5 / UI design).
> - **4.1.2.2:** Convert protobuf `map<string, T>` fields (`titles`, `statistics`, `attributes`, `spoiler_attributes`, `streaming`) into sorted typed GraphQL object lists.
> - **4.1.2.3:** Keep AI-only text fields nullable with zero provider fallback (expanded as we progress and measure); isolate `spoilers` and `spoilerAttributes` into explicit separate fields.
> - **4.1.2.4:** Adopt the zero-bloat return-type split (**Option B refined**) across all searchable entity types (anime, characters, episodes): `browseAnime` & Traditional `search` / `searchCharacters` / `searchEpisodes` return `*CardConnection` directly (no redundant wrapper or synthetic Milestone 1 signals); `similarAnime` (M2/M4) uses `SimilarAnimeResult` for per-dimension similarity; Milestone 3–4 unified `aiSearch` uses `AiDiscoveryResponse` wrapping union `AiDiscoveryEntity` (`AnimeCard | CharacterCard | EpisodeCard`) with grounded `signals`, `explanation` (`@defer`-ready), and `relationshipEvidence` (reusing Knowledge Graph `GraphPath`). Rejected premature synthetic signals on Milestone 1 `search`.

#### `Decision 4.2` — Lookup Result Modeling (Unions vs. Nullable) & Canonical Error Extensions — `[Decided]` — ECHO-233, ECHO-297, ECHO-264

##### Sub-Decision 4.2.1 — Lookup Result Unions (`Anime`, `Character`, `Company`, `Episode`) — `[Decided]` → Choice A — ECHO-297, ECHO-264

> **Decision (`[Decided]`):** Adopt **Choice A (Nullable Lookup Unions per `R-02`, `R-17`, `M-02`)** — use typed GraphQL lookup unions from day one for `anime(id): AnimeLookupResult` (`Anime | AnimeMoved | EntityNotFound`), `episode(id): EpisodeLookupResult` (`Episode | EntityNotFound` — matching `/episode/:id`'s clean `404` vs. `5xx` split; additive if `EpisodeMoved` is ever needed), `character(id): CharacterLookupResult` (`Character | CharacterMoved | EntityNotFound`), and **`company(id): CompanyLookupResult` (`Company | CompanyMoved | EntityNotFound`)** so `P-ECHO-23` character merges and `ECHO-134` `merged_into_company_id` company merges add zero breaking schema changes later (`CharacterMoved` and `CompanyMoved` simply stay unused until those issues ship; `ECHO-134` lands ahead of the pre-production fill per `H-02`). When standalone source-material/manga/novel pages are designed later, they will adopt the identical `SourceMaterialLookupResult` (`SourceMaterial | SourceMaterialMoved | EntityNotFound`) pattern for `ECHO-134` `merged_into_source_material_id` merges. **SSR / Client Status Mapping (`H-03`):** `EntityNotFound` (non-null, empty `errors[]`) → HTTP `404`; `*Moved { isPermanent: false }` (`< 30 d`) → HTTP `307` (`Cache-Control: public, max-age=300`); `*Moved { isPermanent: true }` (`>= 30 d`) → HTTP `301`/`308` (`Cache-Control: public, max-age=86400`); `null` + non-empty `errors[]` → HTTP `5xx` / retry (never `404`!). Rejected Option B (nullable lookups with redirect inside `errors[]`).

##### Sub-Decision 4.2.2 — Canonical Error Extensions, HTTP 200 GraphQL Convention & Pre-GraphQL Rejections — `[Decided]` — ECHO-233, ECHO-261

> **Decision (`[Decided]`):** Adopt the Section 4.2 three-layer error boundary:
> 1. **Pre-GraphQL Axum/Tower rejections** → real HTTP `400`/`413`/`415`/`429`/`504` before GraphQL parses the query.
> 2. **GraphQL execution** → always HTTP `200 OK` with `{ data, errors: [{ message, path, extensions: { code, retryable, field?, requestId } }] }`, covering **both** BFF pre-checks (validation, cursor, depth/complexity, Trusted Documents, auth, feature flag, rate limits) **and** mapped downstream gRPC failures (enabling partial responses).
> 3. **Companion REST (`POST /api/v1/search/visual`)** → standard HTTP status codes carrying the identical `{ error: { code, message, retryable, field?, requestId } }` JSON envelope.
> *(Exact HTTP status/header/payload contract elaborated in Phase 5; Rust `AppError` / `ErrorExtensions` implementation elaborated in Phase 6.)*

#### `Decision 4.3` — Cursor Pagination (`totalCount` Trade-Off) & Schema Evolution Rules — `[Decided]` → Option A — ECHO-244, ECHO-297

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

#### HTTP Route Surface (`crates/backend`) — ECHO-261, ECHO-301, ECHO-274

| Route | Method | Content-Type / Auth | Purpose |
|---|---|---|---|
| `/graphql` | `POST` | `application/json` (`128 KiB` cap); production accepts hash-only **Trusted Documents** (`R-11`; raw `query` rejected with `BAD_USER_INPUT`); anonymous (M1–M4) / optional cookie + `X-Echora-Client` + `Origin` (M5 mutations) | Primary GraphQL endpoint (all queries & Milestone 5 mutations; no `GET /graphql` at launch) (ECHO-297, ECHO-261) |
| `/api/v1/refresh-hint` | `POST` | Same-origin `application/json` `{ "token": "..." }` + `Origin` + `X-Echora-Client` (no CORS policy in prod) → `204 No Content`, `no-store` | Post-load browser beacon fired **only** when `Anime`/`Episode`/`Character.refreshHintToken` is non-null; verifies HMAC + `60 s` expiry in RAM, enforces `1 / 5 min` IP cap (`CF-Connecting-IP`), forwards to `UpdateService.RequestRefresh` (ECHO-238, ECHO-281, ECHO-261) |
| `/api/v1/search/visual` | `POST` | `multipart/form-data` (`image` <= `5 MiB` + JSON `payload`, `X-Echora-Client` header) | Image-only & multimodal (text + image) search sharing internal search/hydration logic (ECHO-259, ECHO-261) |
| `/api/v1/character-view` *(Post-M1)* | `POST` | Same-origin `application/json` `{ "characterId": "..." }` + `Origin` + `X-Echora-Client` + optional session cookie (bot-filtered, rate-limited) → `204 No Content`, `no-store` | Post-load character view beacon (`Character` only); hashes `user_id` (logged-in) or `ip` + `user_agent` (anonymous) with shared daily salt and batches every `60 s` (+ `SIGTERM` flush) to `UpdateService.RecordCharacterViews` (ECHO-288, ECHO-254, ECHO-301) |
| `/api/v1/presence` *(M5 / Growth, pullable earlier)* | `POST` | Same-origin `application/json` `{ "entityType", "entityId", "tabId" }` + `Origin` + `X-Echora-Client` (bot-filtered, per-IP-hash cap) → `204 No Content`, `no-store` | Tab-visible `45–60 s` heartbeat updating ephemeral non-auth Valkey Sorted Set (`90 s` window, `120 s` key TTL) for `liveViewerCount` (`Anime`, `Character`, future `Manga`) (ECHO-274) |
| `/api/v1/library/import` *(M5)* | `POST` | `multipart/form-data` (MAL, Kitsu or AniDB `.xml`/`.xml.gz` list export) + session cookie + `X-Echora-Client` | Unlinked list import dry-run preview & async Temporal sync delegated to `UsersService` (AniDB is XML export import-only, never live sync) (ECHO-292, ECHO-274) |
| `/auth/*` *(M5, non-callback)* | `POST` | Same-origin `application/json` + `Origin` + `X-Echora-Client` (public `:8000` only; session cookie on logout, email change & provider linking start) | Auth actions (email-code start/verify, OAuth/OIDC start returning `200` JSON `{ authorizationUrl }` + `Set-Cookie` for `window.location.assign`, logout, email change, provider linking) delegated to `UsersService` (ECHO-245, ECHO-286, ECHO-274) |
| `/auth/callback/<provider>` *(M5)* | `GET`/`POST` | CSRF-exempt browser OAuth/OIDC callback (`__Host-echora_oauth_tx` + atomic `state` + [[users_service\|§10.5]] per-provider matrix; supports Apple `POST form_post`) | Social login & external provider account linking callbacks; tokens stay strictly in `UsersService` (ECHO-287, ECHO-274) |
| `/health/live` | `GET` | Plain JSON `{ "status": "ok" }` (internal/probe network only) | Process liveness probe — local state only (ECHO-261) |
| `/health/ready` | `GET` | Plain JSON `{ "status": "ready" \| "draining" }` (internal/probe network only) | **Local-only Kubernetes readiness probe (`R-01`)** — `200 OK` when started/valid/not draining, `503` on shutdown drain; **never** fails on downstream outages (`startupProbe` is local-only too) (ECHO-261) |
| `/health/upstream` | `GET` | Plain JSON `{ "status": "healthy" \| "degraded" }` (served on `:8000` & `:8007` for Envoy active checks **only** — NEVER on public `HTTPRoute`) | **Envoy-only active health check (`F-03`, `SDR-02`, `SDR-03`)** — returns `503` purely from in-process state (zero probe RPCs) strictly while the **Core `PostgresService` breaker** is `Open`, returning `200 OK` only once the pod's background recovery probe (`GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)`) succeeds and closes Core (visitors are never used as recovery probes), while Envoy panic mode preserves stale-on-error during global DB outages (ECHO-256, ECHO-261, ECHO-302) |

#### GraphQL Root Operations (Milestone 1 Core + Additive Milestone 2–5 Seams)

| Product Milestone | Root Operation | Signature | Downstream Owner(s) |
|---|---|---|---|
| **Milestone 1 (MVP)** | **Anime Detail** | `anime(id: ID!): AnimeLookupResult` *(nullable per `R-02`)* | L1 `moka` → `PostgresService.GetAnimeDetail` (+ `GetAnimeRedirect` on `NOT_FOUND`) + `AnimeCardLoader` for relation/sibling cards *(pure read; browser calls `POST /api/v1/refresh-hint` post-load)* (ECHO-239, ECHO-246, ECHO-297) |
| **Post-M1** | **Episode Detail** (`/episode/:id`) | `episode(id: ID!): EpisodeLookupResult` *(nullable union `Episode \| EntityNotFound` per `R-02` & `M-02`; canonical UUID URL independent of mutable episode numbers)* | L1 `moka` → `PostgresService.GetEpisode` *(pure read; browser calls `POST /api/v1/refresh-hint` post-load)* (ECHO-249, ECHO-264) |
| **Post-M1** | **Character Detail** | `character(id: ID!): CharacterLookupResult` *(nullable per `R-02`)* | L1 `moka` → `PostgresService.GetCharacter` (+ future `GetCharacterRedirect`) *(pure read; browser calls `POST /api/v1/refresh-hint` post-load)* (ECHO-249, ECHO-264, ECHO-217) |
| **Post-M1** | **Company Detail** | `company(id: ID!): CompanyLookupResult` *(nullable union per `R-02` & `R-17`; `CompanyMoved` unused until `ECHO-134`)* | L1 Cache → `PostgresService.GetCompany` (+ future redirect lookup on `ECHO-134`) (ECHO-249, ECHO-264, ECHO-134) |
| **Milestone 1 (MVP)** | **Catalogue Browse** | `browseAnime(filter: AnimeBrowseFilterInput, sort: AnimeSort = POPULARITY_DESC, first: Int = 20, after: String): AnimeCardConnection` *(nullable per `R-02`; default sort `POPULARITY_DESC` on `popularity_members DESC NULLS LAST, id DESC`; `HIDDEN_GEMS` is a tunable filtered query over `(score_weighted, popularity_members, total_scored_by)` ordered by `(score_weighted DESC NULLS LAST, id DESC)`)* | `PostgresService.BrowseAnime` (ECHO-244, ECHO-297) |
| **Milestone 1 (MVP)** | **Traditional Hybrid Search** | `search(query: String!, filter: AnimeSearchFilterInput, first: Int = 20, after: String): AnimeCardConnection` *(nullable per `R-02`; "Load More" cursor paging via `VectorSearchService.Search(offset)` capped at `offset + limit <= 100`, cursor hashed on `query + filter + includeNsfw` & advancing by vector hits consumed)* | `VectorService.Search(with_payload=false, offset)` → `AnimeCardLoader` (`ListAnimeByIds`) (ECHO-290, ECHO-259, ECHO-297) |
| **Milestone 1 (MVP)** | **Header Title Typeahead** | `suggestAnimeTitles(query: String!, includeNsfw: Boolean = false, limit: Int = 8): [AnimeSuggestion!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.SuggestAnimeTitles` (ECHO-284, ECHO-297) |
| **Milestone 1 (MVP)** | **Sidebar Studio Picker** | `searchCompanies(query: String!, includeNsfw: Boolean = false, limit: Int = 10): [CompanySuggestion!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.SearchCompanies` (ECHO-284, ECHO-297) |
| **Milestone 1 (MVP)** | **Dynamic Filter Facets** | `animeFilterFacets(includeNsfw: Boolean = false): AnimeFilterFacets` *(nullable per `R-02`)* | L1 Cache (`facets:safe` / `facets:all`) → `PostgresService.ListFilterFacets` (ECHO-244, ECHO-297) |
| **Milestone 1 (MVP)** | **Airing Schedule** | `airingSchedule(fromUtc: DateTime!, toUtc: DateTime!, includeNsfw: Boolean = false): [AiringSlot!]` *(nullable per `R-02`)* | L1 Cache → `PostgresService.ListAiringSchedule` (ECHO-244, ECHO-297) |
| **Milestone 2** | **Similar Anime** *(extended additively in M4 with optional `weights` & `directions`)* | `similarAnime(animeId: ID!, modality: SimilarityModality = OVERALL, filter: AnimeSearchFilterInput, weights: SimilarityWeightsInput, directions: SimilarityDirectionsInput, first: Int = 12): [SimilarAnimeResult!]` *(nullable; `filter.includeNsfw` defaults `false`)* | `VectorService.Search(similar_to_entity_id)` → `AnimeCardLoader` (ECHO-255, ECHO-267, ECHO-309) |
| **Milestone 2** | **Knowledge Graph** | `connections(entityId: ID!, entityType: GraphEntityType!, maxDepth: Int = 1, edgeTypes: [GraphEdgeType!], includeNsfw: Boolean = false, limit: Int = 50): GraphNeighborhood`<br/>`connectionPath(fromId: ID!, fromType: GraphEntityType!, toId: ID!, toType: GraphEntityType!, maxDepth: Int = 4, maxPaths: Int = 3, includeNsfw: Boolean = false): [GraphPath!]` *(hard caps: `limit <= 50`, `maxPaths <= 10`)* | `PostgresService` (`FindNeighbors`/`FindReachable`/`FindPath`) → multi-entity `DataLoader`s (ECHO-252, ECHO-267) |
| **Milestone 2** | **Structural Compare** | `compareAnime(firstId: ID!, secondId: ID!, includeNsfw: Boolean = false): AnimeComparison` *(2 works matching `CompareEntities`)* | `PostgresService.CompareEntities` + `AnimeCardLoader` (ECHO-252, ECHO-267) |
| **Milestone 2** | **Discovery Home Feed** | `discoveryFeed(includeNsfw: Boolean = false): DiscoveryFeed` *(nullable root; sections nullable independently)* | Fan-out to `PostgresService` (bounded independent resolvers) (ECHO-244, ECHO-267) |
| **Milestone 3** | **Unified AI Natural-Language Search** | `aiSearch(query: String!, scope: SearchScope = ALL, filter: AnimeSearchFilterInput, first: Int = 20): AiDiscoveryResponse` *(returns mixed `AnimeCard \| CharacterCard \| EpisodeCard` union hits; `filter.includeNsfw` defaults `false`)* | `AgentService.Discover` (owns all intent parsing & entity routing) → parallel `AnimeCardLoader` / `CharacterCardLoader` / `EpisodeCardLoader` + `GraphPath` hydrators (ECHO-258, ECHO-270) |
| **Milestone 3** | **Traditional Character Search & Similarity** | `searchCharacters(query: String!, includeNsfw: Boolean = false, first: Int = 20, after: String): CharacterCardConnection`<br/>`similarCharacters(characterId: ID!, includeNsfw: Boolean = false, first: Int = 12): [CharacterCard!]` | `VectorService` → `CharacterCardLoader` (ECHO-294, ECHO-309) |
| **Milestone 4** | **Multi-Dim Similarity Sliders** | Additive optional arguments `weights` & `directions` on existing **`similarAnime`** *(no extra endpoints needed; client debounces ~150ms on drag)* | `VectorService` (Weighted RRF / direction scoring) → `AnimeCardLoader` (ECHO-294, ECHO-309) |
| **Milestone 4** | **Traditional Episode Search & People** | `searchEpisodes(query: String!, animeId: ID, includeNsfw: Boolean = false, first: Int = 20, after: String): EpisodeCardConnection`<br/>`person(id: ID!): Person` / `searchPeople(...)` *(also adds `\| PersonCard` to `AiDiscoveryEntity`)* | `VectorService` → `EpisodeCardLoader` (`ListEpisodesByIds`); `PostgresService` (`P-ECHO-20`) (ECHO-289, ECHO-309, ECHO-310) |
| **Milestone 5** | **Accounts, Multi-Provider Sync, Franchise Bulk-Add & Personalized Discovery** | **Queries:** `viewer` *(profile, `linkedAccounts`, `tasteSummary`, preferences, `watchlist`)*; `Anime.viewerEntry` / `AnimeCard.viewerEntry` *(status enum + user score via `UserLibraryLoader`)*; `franchiseChainPreview(animeId, direction, includeTypes, includeEdgeTypes)` *(stateless forward/backward sequel/prequel checklist filtering out Movies/Specials/CMs)*; `importJobStatus(jobId)`; personalized `discoveryFeed.recommendedForYou`<br/>**Mutations (`POST` only):** `upsertWatchlistEntry`, `bulkUpsertWatchlistEntries`, `deleteWatchlistEntry`, `updateViewerPreferences`, `generateTasteSummary`, `updateTasteSummary`, `deleteTasteSummary`, `dismissRecommendation`, `startProviderSync`, `unlinkProviderAccount`, `logout` | `UsersService` (accounts, OAuth tokens, sync/import Temporal workflows, `BulkUpsertEntries`, automatic multi-interest clusters + manually-triggered AI taste summary + **TypeSafe Jev** calibrated recommendation shelves) + `PostgresService` (`graph_edge` chain walk & `FindEntitiesByPages` canonical ID mapping); `Cache-Control: private, no-store` + `Vary: Cookie` (ECHO-247, ECHO-269, ECHO-314) |

#### Nested Detail Fields (Nullable When Separately Resolved via `DataLoader` / Bounded RPC per `R-02`) — ECHO-297, ECHO-264
- `Anime.episodes(first: Int = 25, after: String): EpisodeCardConnection` *(nullable — separate RPC; protects 1,000+ episode works like One Piece)* (ECHO-246, ECHO-297)
- `Anime.characters(role: CharacterRole, first: Int = 20, after: String): AnimeCharacterConnection` *(nullable — separate RPC)* (ECHO-246, ECHO-297)
- `Anime.relations: [AnimeRelation!]!` *(arrives inside `GetAnimeDetail`; each resolved relation's `anime: AnimeCard` is nullable because `AnimeCardLoader` loads it separately)* (ECHO-246, ECHO-297)
- `Character.appearances(includeNsfw: Boolean = false, first: Int = 20, after: String): CharacterAppearanceConnection` *(nullable — separate RPC)* (ECHO-249, ECHO-264)
- `Company.anime(role: CompanyRole, sort: AnimeSort = POPULARITY_DESC, includeNsfw: Boolean = false, first: Int = 20, after: String): AnimeCardConnection` *(nullable — separate RPC)* (ECHO-249, ECHO-264)

#### Detailed End-to-End Flow & Product Architecture Notes (Milestones 1–5)

To preserve full architectural context across milestones (and clarify exact service ownership so domain logic never leaks into `crates/backend`):

##### 5.1.1A Catalogue Definitions: Popularity, Hidden Gems, Adult Content, Search Paging & Weekly Stats History (`R-14`, `R-18`, `R-19`, §3.2)

- **Definitions owned by other services:** [[postgres_integration_architecture_decision|PostgreSQL Service]] defines popularity, the browse sort order, Hidden Gems, the adult-content flags and the weekly history. [[vector_service|Vector Service]] keeps `is_nsfw` in step in Qdrant.
- **Adult Content (`is_nsfw`, `R-19`, `SDR-07`, `Q-01`):** (ECHO-230, ECHO-237, ECHO-249, ECHO-257, ECHO-311)
  - **Full `include_nsfw` contract parity (Discovery, Facets & Counts):** Every discovery list, search, suggestion, facet, or count field returning anime, characters, or episodes accepts **`includeNsfw: Boolean = false`** — see the single authoritative contract across §5.1's **Root Operations table, Nested Detail Fields, and GraphQL SDL** (replaced by committed `contracts/graphql/schema.graphql` once implemented; `CompanySuggestion.animeCount` follows `searchCompanies(includeNsfw)`, and `Viewer.watchlist` is excluded as the user's own list handled under forced safe mode below). `animeFilterFacets` caches strictly two keys (`facets:safe` and `facets:all`) in `moka`; `GetCompany` and `CompanySummary` return both `safe_anime_count` and `total_anime_count` so one `moka` cache entry serves both modes. (ECHO-244, ECHO-249, ECHO-290, ECHO-297)
  - **Server-side kill-switch (`BACKEND_FORCE_SAFE_MODE`, default `false`):** Applied at **response-construction time over cached data** (never mutating cache-fill entries). When `true`, `crates/backend` unconditionally forces `includeNsfw = false` everywhere, returns `EntityNotFound` on direct lookups of `is_nsfw = true` entities, and strips `is_nsfw = true` entries from `Anime.relations`, `Anime.partialSources`, and M5 `franchiseChainPreview`. **M5 `Viewer.watchlist` under forced safe mode (`SDR-07`):** `users_db` stays free of `is_nsfw`, adult rows remain stored and still importable (zero user data loss), and while `BACKEND_FORCE_SAFE_MODE = true` the resolver runs a **capped fill-the-page loop** (cap set in the M5 benchmark) over `users_service` + `ListAnimeByIds` until `first + 1` visible cards or list end (Relay-compliant `endCursor` and `hasNextPage`; when the cap is hit with empty `edges`, `hasNextPage = true` and `endCursor` = last scanned row so the frontend fetches on; with default `false`, the single-read path runs with zero overhead), showing a static notice with no count (*"Adult titles are hidden on this site right now; your list is unchanged"*). (ECHO-259, ECHO-264, ECHO-314)
  - **Default mode (`BACKEND_FORCE_SAFE_MODE = false`):** Discovery defaults to safe mode and anonymous visitors can toggle adult content on. Structural detail lists (`Anime.relations`, `Anime.partialSources`) keep adult entries with `isNsfw: true` and blurred covers in safe mode so franchise reading order never breaks. Direct `/anime/:id` links to `is_nsfw = true` works render anonymous safe-mode SSR HTML with **`<meta name="rating" content="adult">`** (emitted strictly on `is_nsfw = true` pages, never `noindex` and never on safe pages, and **never** putting an adult cover in `og:image`), plus an **ask-once** client-side **"18+ Continue / Go Back"** interstitial persisted in `localStorage` (preference only, never an identifier; both the button and adult toggle display a visible note *"Your choice is saved on this device until you change it"* per ePrivacy Art. 5(3) / WP29 Opinion 04/2012) until the visitor re-enables safe mode or clears site data. (ECHO-259)
  - **Mandatory pre-launch legal gate (UK Online Safety Act Part 5, s.79–81 & s.236, `SDR-07` Option B):** Under UK OSA s.79(6) and Ofcom's Jan 2025 Part 5 guidance, animated images can qualify as pornographic content, blurred-then-clicked images still count as displayed, and an "18+ Continue" tick-box/interstitial does **not** satisfy s.81 highly effective age assurance. Recorded as a **mandatory blocking pre-launch sign-off in [[platform_infrastructure|§12.4]]** (owned by the operator, naming who gave the advice, before public DNS cutover) answering: **(i)** whether Echora has links with the UK under `s.80(4)`, and **(ii)** if yes, whether `is_nsfw = true` artwork is "pornographic content" under `s.236(1)` and confirming `is_nsfw = false` artwork (e.g., `R+` and below) is not. If Part 5 applies, before public cutover either choose among: **(a)** text-only adult entries (`s.79(4)` — **no images of any kind** for `is_nsfw = true` works: covers, posters, banners, `Episode.images`, `Character.images` of characters appearing only in adult works, trailer thumbnails/embeds, related-entry thumbnails, and `og:image`; real-person staff/VA photos stay out of scope), **(b)** per-country forced safe mode for UK visitors, or **(c)** highly effective age verification/estimation **plus** `s.81(4)` written record and `s.81(5)` public summary statement — **or** temporarily set `BACKEND_FORCE_SAFE_MODE = true` in production Helm values until the chosen option ships. Until decided, only the global `BACKEND_FORCE_SAFE_MODE` switch is built (no speculative geo-blocking code). (ECHO-311)
- **Semantic Search "Load More" Paging (`R-18`, `SDR-04`):** (ECHO-290, ECHO-259, ECHO-275)
  - `search`, `searchCharacters`, and `searchEpisodes` accept `first` (`1..=50`, default `20`) and `after: String` (opaque Base64URL cursor hashing `query + filter + includeNsfw`), capped cleanly at **`100` results** (if `offset >= 100`, return an empty page with `hasNextPage = false` without calling `VectorService`). (ECHO-259, ECHO-270)
  - **Limits in `VectorSearchService.Search`:** [[vector_service|Vector Service]] rejects an `offset + limit` above `100` with `INVALID_ARGUMENT`. (ECHO-290)
  - **Unified overfetch & exact cursor rule:** For `offset < 100`, BFF requests **`limit = min(first + 5, 100 - offset)`** (at most `first + 5` to absorb hydration misses, never exceeding `100 - offset`). Advance **`next_offset = offset + (0-based position of the last hit whose card was returned) + 1`** (or `offset + len(hits)` if every hit in the batch failed hydration so it never loops), and set **`hasNextPage = next_offset < 100 AND (hits remain in the batch after that last returned card OR VectorService returned a full limit window)`**. Short pages after deletions are allowed per AIP-158. (ECHO-259)

##### 5.1.1 Milestone 1–2: Landing Page, Paginated Detail Tabs, `PartialSource` Navigation & Knowledge Graph Hub Limits
- **Landing Page (`/`) vs. Catalogue (`/anime`):** In Milestone 1, `browseAnime(filter, sort, first, after)` powers both `/anime` (with optional sidebar filters; `filter = null` renders the full paginated catalogue) and Milestone 1 curated homepage shelves via GraphQL aliases (*Currently Airing*, *Top Rated*, *Newest Releases* via `RELEASE_DATE_DESC` + `aired_from <= now()`, optional *Upcoming* via `RELEASE_DATE_ASC` + `aired_from > now()`, and *Hidden Gems* via `AnimeSort.HIDDEN_GEMS`). In Milestone 2, `/` upgrades to `discoveryFeed` adding Knowledge Graph shelves. (ECHO-244, ECHO-297, ECHO-267)
- **Paginated Detail Tabs (`Anime.episodes`, `Anime.characters`, `Character.appearances`, `Company.anime`):** Detail pages never fetch unbounded sub-lists up front (protecting 1,100+ episode works like *One Piece* and 800+ work studios like *Toei Animation*). Initial `/anime/:id` queries select only Overview fields (`Anime` + small `relations` list); clicking **Episodes** or **Characters** issues a targeted paginated query (`first: 25, after`) hitting the warm L1 `moka` cache for the parent entity and running a single keyset-paginated `PostgresService` RPC for the tab. (ECHO-246, ECHO-249, ECHO-297, ECHO-264)
- **Canonical + External `PartialSource` Navigation:** Per `Database Schema.md` (`anime_source` + `anime_partial_source`), works that share a provider page (e.g., AniDB bundling Season 3 Part 1 and Part 2 into one page) are partial sources of each other both ways via join. `Anime` exposes two clean fields with zero redundant boolean flags: (ECHO-246, ECHO-297)
  - `sources: [ExternalSource!]!` — canonical 1:1 provider pages (`{ provider, url }`). (ECHO-246, ECHO-297)
  - `partialSources: [PartialSource!]!` — `{ provider, url, sharedWithAnime: [AnimeCard!] }` (nullable per `R-02`; named `sharedWithAnime` to avoid colliding with canonical franchise `Anime.relations`), letting users click straight to Echora's own sibling `/anime/:id` pages as well as the external provider page. (ECHO-246, ECHO-297)
- **Knowledge Graph Explorer (`connections`, `connectionPath`, `compareAnime`):** Loaded on demand only when the user opens the **Connections** tab on `/anime/:id`, `/character/:id`, or `/company/:id` *(no standalone source-material page query yet — when manga/novel/source-material pages are designed later, they will adopt `SourceMaterialLookupResult` for `ECHO-134` merges)*. Uses Echora's bidirectional `graph_edge` types (`SEQUEL`, `PREQUEL`, `SIDE_STORY`, `SPIN_OFF`, `SUMMARY`, `CROSSOVER`, `SAME_FRANCHISE`, `STUDIO`, `PRODUCER`, `LICENSOR`, `FEATURES`/`APPEARS_IN`, `ADAPTED_FROM`/`WAS_ADAPTED_TO`) with provider agreement provenance. `connections` enforces **`limit: Int = 50` (hard cap `<= 50`)**, `connectionPath` returns up to **`10` paths (default `3`)**, and `compareAnime` compares **`2` works** — matching `Database Schema.md` hard caps exactly. (ECHO-252, ECHO-267)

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
  key: String!
  name: String!
  description: String
}

# Changes with ECHO-217: a character field holds a list of values, each with a note and a spoiler
# mark, so one text value per name no longer fits and `attributes` and `spoilerAttributes` change too.
# Characters also gain sections of text.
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
  pastHiatuses: [AnimeHiatus!]!  # Detail page only, newest first; an empty hiatusUntil means the end date is unknown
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
  key: String!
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
  # PERSON added in M4 when P-ECHO-20 ships (ECHO-310)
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
  # PERSON added in M4 when P-ECHO-20 ships (ECHO-310)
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
  syncEnabled: Boolean!                   # "Sync with <Provider>", on by default
  syncDeletions: Boolean!                 # "Also delete from <Provider>", off by default, applies going forward only
  firstSyncConfirmed: Boolean!            # false until the user confirms the first, pull-only sync
}

# Why a provider does not hold exactly what Echora holds for an entry. Shown as a badge, never as an error.
enum SyncWarningKind  { NOT_ON_PROVIDER PARTIAL_SOURCE_SKIPPED EPISODES_CLAMPED }

type SyncWarning {
  provider: ExternalProvider!
  kind: SyncWarningKind!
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
  # reverses watchlist merge reconciliation within the 30-day deleted_at window (ECHO-243, H-05).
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
  syncWarnings: [SyncWarning!]!           # Empty when every linked provider is in step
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

#### Companion REST Payloads & Canonical Error Envelopes (Chunk 3) — ECHO-233, ECHO-261, ECHO-274

- **`POST /api/v1/search/visual` (`M1`, `multipart/form-data`, `X-Echora-Client: web`):** (ECHO-261)
  - Parts: `image` *(JPEG/PNG/WebP `<= 5 MiB`, magic-byte verified, header `<= 4096×4096`)* + optional `payload` JSON `{ "queryText"?: string, "filter"?: AnimeSearchFilterInput, "first"?: 1..=50 }`. (ECHO-261)
  - `200 OK` (`Cache-Control: no-store`): `{ "items": [AnimeCard] }` *(reuses the exact `AnimeCard` schema; exported via `utoipa` to `contracts/openapi/visual-search.json`)*. (ECHO-259, ECHO-261)
- **`POST /api/v1/library/import` (`M5`, `multipart/form-data`, session cookie + `X-Echora-Client: web`):** (ECHO-292, ECHO-274)
  - Parts: `file` *(MAL, Kitsu or AniDB `.xml`/`.xml.gz` export, `<= 5 MiB` compressed / `<= 25 MiB` decompressed gzip-bomb cap)* + `payload` JSON `{ "sourceFormat": "MAL_XML" | "ANIDB_XML", "mode": "DRY_RUN" | "COMMIT", "conflictPolicy": "HIGHER_PROGRESS" | "OVERWRITE" | "SKIP_EXISTING", "idempotencyKey": "<uuid>" }`. (ECHO-292, ECHO-274)
  - `200 OK` on `DRY_RUN`: `{ "preview": { "toAdd", "toUpdate", "conflicts", "unmapped" } }`; `202 Accepted` on `COMMIT`: `{ "jobId", "status": "QUEUED" }` (polled via GraphQL `importJobStatus(jobId)`). (ECHO-292, ECHO-274)
- **`GET /health/live` & `GET /health/ready` (`Cache-Control: no-store`):** (ECHO-261)
  - `/health/live`: `200 OK` `{ "status": "ok" }` (local state only). (ECHO-261)
  - `/health/ready`: `200 OK` `{ "status": "ready" }` or `503` only while draining on shutdown (never checks `PostgresService` or other downstreams per `R-01`; downstream health goes strictly to metrics & alerts). (ECHO-261)
- **Canonical Error Envelope (`ErrorCode`: `BAD_USER_INPUT`, `UNAUTHENTICATED`, `FORBIDDEN`, `RATE_LIMITED`, `UPSTREAM_TIMEOUT`, `SERVICE_UNAVAILABLE`, `FEATURE_UNAVAILABLE`, `PAYLOAD_TOO_LARGE`, `UNSUPPORTED_MEDIA_TYPE`, `INTERNAL_ERROR`):** (ECHO-233, ECHO-261)
  - GraphQL (`HTTP 200`): `errors[].extensions = { code, retryable, field?, suggestedBackoffMs?, requestId }` (`requestId` = trace ID). (ECHO-233)
  - Pre-GraphQL middleware & Companion REST (`400`/`413`/`415`/`429` + `Retry-After`/`503`/`504`/`500`): `{ "error": { code, message, retryable, field?, suggestedBackoffMs?, requestId } }`. (ECHO-233, ECHO-261)

### 5.2 HTTP Status Codes, Caching Headers & Idempotency Rules — ECHO-297, ECHO-261, ECHO-274

| Endpoint / Scenario | HTTP Status | `Content-Type` | `Cache-Control` | `Vary` | Notes / Extra Headers |
|---|---|---|---|---|---|
| `POST /graphql` (Trusted Documents in prod; normal queries & mutations, including `errors[]`) | `200 OK` | `application/json` | `no-store` *(or `private, no-store` if authenticated; **strictly `no-store` whenever `errors[]` is non-empty**)* | `Accept, Accept-Encoding, Cookie` *(M5)* | Partial responses allowed (`data` + `errors[]`); `X-Request-Id` = trace ID; no `GET /graphql` edge caching at Launch (`R-11`) |
| `POST /api/v1/refresh-hint` | `204 No Content` / `429` | `application/json` | `no-store` | `Origin` | Same-origin `application/json` + `Origin` + `X-Echora-Client` (cross-origin pages cannot attach it because the browser would preflight and no CORS policy allows it) |
| SSR HTML (`web` on `echora.app`) | `200`, `307` (`AnimeMoved`, `< 30 d`), `301`/`308` (`AnimeMoved`, `>= 30 d`), `404` (`EntityNotFound`), `503` (+ `Retry-After`) | `text/html` | `private, no-cache` on HTML (`public, max-age=300` on `307`; `public, max-age=86400` on `301`/`308`; `no-store` on errors; uncached at Cloudflare at Launch) | `Accept-Encoding` | Always rendered in safe mode (never varies by cookie; never puts an adult cover in `og:image`; thin post-M1 Episode/Character pages without AI text emit `<meta name="robots" content="noindex">`) |
| Pre-GraphQL Transport / Guard Rejections | `400`, `413`, `415`, `429`, `504` | `application/json` | `no-store` | `Accept` | `429` includes `Retry-After`; body uses canonical `{ "error": { ... } }` |
| `POST /api/v1/search/visual` | `200`, `400`, `413`, `415`, `429`, `503`, `504`, `500` | `application/json` | `no-store` | `Accept` | Same `{ "error": { "code", "message", "retryable", "field?", "requestId" } }` envelope on errors |
| `GET /health/live` / `/health/ready` | `200 OK` / `503 Service Unavailable` | `application/json` | `no-store` | — | Never cached |

- **Idempotency Rules:** (ECHO-256, ECHO-314)
  - **All Read Queries (`POST /graphql` queries, `POST /api/v1/search/visual`):** Strictly idempotent and safe to retry automatically on `retryable: true` (`UPSTREAM_TIMEOUT`, `SERVICE_UNAVAILABLE`). Post-load `POST /api/v1/refresh-hint` beacons are coalesced by `UpdateService`'s `15 min` in-memory dedupe map + Temporal `WORKFLOW_ID_REUSE_POLICY_USE_EXISTING`. (ECHO-256, ECHO-261)
  - **Milestone 5 Mutations (`POST /graphql`):** State mutations are naturally idempotent by composite key (`upsertWatchlistEntry(animeId, status, score, progress)` → upsert by `(user_id, anime_id)`) or require an explicit client-generated `idempotencyKey: UUID!` forwarded to `UsersService` for non-idempotent actions (e.g., triggering a MAL/AniList import job). (ECHO-247, ECHO-314)

### 5.3 Downstream gRPC Contract Delta (`protos/` & `crates/echora_protos`)

The new messages and RPCs are listed with the service that owns them, in [[postgres_integration_architecture_decision|PostgreSQL Service]] for `postgres_service.proto` and `anime.proto`, in [[vector_service|Vector Service]] for `vector_search.proto`, and in [[agent_service|Agent Service]] for `agent_service.proto`. (ECHO-246, ECHO-250, ECHO-290, ECHO-255, ECHO-258)

### 5.4 Schema Export, Frontend TypeScript Codegen & CI Drift/Breaking-Change Gates — ECHO-298, ECHO-263

```mermaid
flowchart LR
    Rust["crates/backend<br/>(async-graphql + utoipa)"] -->|"cargo run --bin export_schema"| SDL["Committed Contracts<br/>contracts/graphql/schema.graphql<br/>contracts/openapi/visual-search.json"]
    SDL -->|"CI drift check:<br/>git diff --exit-code"| CIDrift["Zero Drift Guarantee"]
    SDL -->|"CI breaking check:<br/>graphql-inspector diff vs main"| CIBreak["Zero Accidental Breaking Changes"]
    SDL -->|"@graphql-codegen/cli +<br/>openapi-typescript"| WebTS["Frontend TypeScript<br/>Typed Hooks / Queries / DTOs"]
    Protos["protos/**/*.proto"] -->|"buf breaking vs main +<br/>echora_protos compile"| Rust
```

- **Code-first Rust as single source of truth:** `async-graphql`'s built-in `Schema::sdl()` exports deterministic SDL without running a live server or enabling production introspection. `utoipa` exports the OpenAPI 3.1 spec for `POST /api/v1/search/visual` (`multipart/form-data` + error schema). (ECHO-298)
- **Frontend consumption (framework-agnostic, `Q-01`):** `web/` starts inside this monorepo treated strictly as an independent project so it can split into its own repo later without changing CI/deploy mechanics. `@graphql-codegen/cli` reads `schema.graphql` directly (explicit scalar mappings `DateTime`/`Date`/`ID` → `string`), emits `persisted-documents.json` (mounted to `crates/backend` via a Helm ConfigMap with a `900 KiB` CI guard), and `openapi-typescript` reads `visual-search.json`. (ECHO-298)

### 5.5 Phase 5 Trade-Off Analysis & Decisions (`[Decided]`) — ECHO-246, ECHO-297, ECHO-261, ECHO-262

#### `Decision 5.1` — Operation Inventory & `partialSources` Canonical Navigation — `[Decided]` — ECHO-246, ECHO-297

> **Decision (`[Decided]`):** Locked the Milestone 1–5 HTTP route & GraphQL operation inventory in Section 5.1 (including unified `aiSearch`, unified `similarAnime` with optional M4 `weights`/`directions`, `connections(..., limit)`, `HIDDEN_GEMS` sort, and Milestone 5 multi-provider OAuth/unlinked list sync, `franchiseChainPreview` + `bulkUpsertWatchlistEntries`, and pre-computed multi-interest + TypeSafe Jev recommendations). Full `Anime` exposes `sources: [ExternalSource!]!` and `partialSources: [PartialSource!]!` where each `PartialSource` includes `{ provider, url, sharedWithAnime: [AnimeCard!] }` (nullable per `R-02`; avoiding collision with `Anime.relations`, with zero redundant boolean flag).

#### `Decision 5.2` — HTTP Caching Headers, `ETag` (`304`) & Idempotency Rules — `[Decided]` → Option A — ECHO-261

> **Decision (`[Decided]`):** Adopt **Option A** — lock Section 5.2 HTTP status codes, `Cache-Control: no-store` + `Vary` headers on `POST /graphql` Trusted Documents (zero `GET /graphql` edge caching at Launch per `Decision 3.1B`), and read/mutation idempotency rules, starting **without** custom BFF `ETag` hashing (relying on Brotli/Gzip compression and in-process L1 `moka` `<= 60 s` TTL caching). Rejected Option B (BFF-side JSON hashing adds CPU/buffering overhead for minimal bandwidth gain on compressed GraphQL payloads; remains additive later if profiling ever warrants it).

#### `Decision 5.4` — Committed Schema Artifacts Location & CI Breaking-Change Gates — `[Decided]` → Option A — ECHO-298, ECHO-262, ECHO-179

> **Decision (`[Decided]`):** Adopt **Option A** — export generated frontend contracts to a top-level **`contracts/`** directory (`contracts/graphql/schema.graphql` via `async-graphql`'s `Schema::sdl()` and `contracts/openapi/visual-search.json` via `utoipa`), marked `linguist-generated=true` in `.gitattributes`. Enforce automated CI gates: `export_schema --check` (zero drift), `graphql-inspector diff` against `main` (zero accidental breaking GraphQL changes), and root `buf.yaml` (`buf lint` + `buf breaking` already active on stored protos today, expanding to every other proto message **before** the first production release per `echora_contracts.md`). Frontend consumes committed contracts offline via `@graphql-codegen/cli` (explicit scalar mappings `DateTime`/`Date`/`ID` → `string`) and `openapi-typescript`. Rejected Option B (placing public contracts inside `crates/backend/`). Phase 5 is complete.
>
> **Cross-Cutting Follow-Up (`[Deferred]` — Post-Phase 6 Contract Consolidation RFC):** Today, `.proto` files live in `protos/`, while generated Python stubs are scattered into per-service folders (`scripts/generate-proto.py`) and Pydantic/Rust/Postgres model parity relies on separate drift scripts (`check_postgres_schema.py`). On the Rust side, `crates/backend` strictly consumes the single compiled `crates/echora_protos` crate. A dedicated follow-up RFC after Phase 6 will evaluate unifying repo-wide Protobuf generation and model single-source-of-truth tooling (e.g., `buf.yaml` + `buf generate` into a single shared Python proto package).

---

## Phase 6 — Rust Implementation Blueprint & Resilience Design

**Status:** `[Decided]`

*Verification notes (Phase 6 research & repo workspace audit):*
- **Workspace audit:** Inspected root `Cargo.toml` (Rust Edition `2024`, MSRV `1.94`, resolver `3`, `unsafe_code = "forbid"`, `missing_docs = "warn"`, `clippy::all + pedantic` under `-D warnings`, `wildcard_enum_match_arm = "deny"`, `unwrap_used`/`expect_used` warnings; existing pinned versions `tokio 1.45`, `tonic 0.14`, `prost 0.14`, `async-nats 0.53`, `temporalio-client 1.3`, `opentelemetry 0.32`, `tracing-opentelemetry 0.33`, `mimalloc 0.1`, `uuid 1.16`), `crates/AGENTS.md` (thin binary over library crate pattern: `postgres_db` + `postgres_service`, `temporal_workflows` + `update_service`; `target-cpu=x86-64-v3`), and `crates/common/src/config.rs` (`CommonSettings` env → `.env` → validated defaults).
- **External Rust ecosystem verification (2025–2026):** Verified `axum 0.8` (`axum::serve(...).with_graceful_shutdown(...)`, `/{id}` path syntax, `http 1.0`), `async-graphql 7` + `async-graphql-axum 7` (`dataloader`, `tracing`, `apollo_persisted_queries` for read-only Trusted Documents), `tower 0.5` + `tower-http 0.6`, `tower_governor 0.8` (Axum 0.8 / Tower 0.5 compatible GCRA), `moka 0.12` (`future` byte-budgeted L1 cache), `hmac` + `sha2` (HMAC-SHA256 `imgproxy` URL signing), `imagesize` (zero-allocation header-only width/height parsing to prevent decompression bombs), `tokio_util::sync::CancellationToken` + `TaskTracker`, and Tonic 0.14 resilience watchouts (including wrapping `.ready().await` inside explicit timeouts and retrying idempotent reads cleanly inside typed gRPC adapters since `http::Request` is not `Clone`).

### 6.1 Cargo Workspace & Module Architecture

Mirroring `postgres_db` + `postgres_service` and `temporal_workflows` + `update_service` (`crates/AGENTS.md`), split Backend into a pure library crate (**`crates/backend_core`**) and a thin executable binary (**`crates/backend`**) so unit/GraphQL tests run without spinning up sockets:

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
│   │   ├── models/                    # Public View Models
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
| **L2 Shared Valkey Cache (Deferred at Launch)** | **`redis 1.0+` (`redis-rs` + `ConnectionManager`)** *(deferred behind `CacheStore` trait; not in M1 `crates/backend`)* | Deferred | Added only at Growth when replicas pass `~4` or PG CPU hits [[platform_infrastructure\|§13.3]] (`backend:` key prefix; refresh deduplication lives in `update_service`, not BFF Redis) |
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

#### Per-Downstream Timeout, Retry & Circuit Breaker Budgets — ECHO-256, ECHO-267, ECHO-270, ECHO-275

> **Cumulative Deadline & Server Aging Rule (`F-05`):** Each row's timeout is **one overall per-operation deadline** covering attempt 1 + jitter + any retry (so retries never double the budget), propagated on the wire via `request.set_timeout(remaining)` (`grpc-timeout`), skipping retries whenever `remaining < 50 ms`. All Rust Tonic servers set `max_connection_age(300s)` + `max_connection_age_grace(15s)` (Python `grpc.aio` servers set `grpc.max_connection_age_ms = 300_000` and `grpc.max_connection_age_grace_ms = 15_000`).
>
> **Cache-Aware Card `DataLoader` Rule (`F-11`):** `AnimeCardLoader`, `CharacterCardLoader`, and `EpisodeCardLoader` check `moka` per ID first, batch only cache misses to `PostgresService.List*ByIds` (`max_batch_size(100)`, default `1 ms` delay), and return per-key **`Value = Result<Card, LoadError>`** so genuinely absent IDs omit the key (`null` without error) while failed uncached IDs resolve to `null` + `errors[]` without discarding cached hits. Single-batch root resolvers (`search`) call the cache+port helper directly to skip the `1 ms` loader delay.

| Downstream Call | Overall Operation Deadline (incl. `.ready()` + retry, sent as `grpc-timeout`) | Safe Retry Policy | Circuit Breaker Trigger & Recovery |
|---|---|---|---|
| **`PostgresService` — Core PK/FK Lookups** (`GetAnimeDetail`, `GetAnimeRedirect`, `ListAnimeByIds`, `ListAnimeEpisodes`, `ListAnimeCharacters`; later `GetEpisode`, `GetCharacter`, `GetCompany`) | `250 ms` *(initial target; calibrate from staging P99.9 on largest works)* | **1 retry** (+ 20–40 ms jitter) on `UNAVAILABLE` / H2 reset only | **Core `PostgresService` Breaker (`SDR-03`, `H-01`):** Strictly PK/FK-indexed lookups matching what the probe tests. Opens after 5 consecutive failures or >50% over `>= 20` calls (**failure set:** transport errors, `UNAVAILABLE`, local `tokio::time::error::Elapsed`, `DEADLINE_EXCEEDED`, and Tonic `CANCELLED` `"Timeout expired"`); cached reads serve L1 `moka` stale-on-error (`F-10` — no duplicate per-entry `retry_after`). **Background recovery probe (zero visitor trials):** strictly while `Open`, 1 in-pod background loop (cancelled on shutdown) calls `GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID = 00000000-0000-7000-8000-000000000000)` directly via the Tonic client (bypassing BFF caches & breaker gate; `250 ms` deadline, `0` retries; pinned by an M1 `#[sqlx::test]` asserting `OK` with empty target; emits `backend.recovery_probe.attempts{outcome}`). `/health/upstream` stays `503` until that probe succeeds and closes Core! **Anti-flap backoff:** probe wait starts at `10 s`, doubles on a quick re-trip (`10 s → 20 s → 40 s`, capped at `60 s`), and resets after a sustained closed window (values tuned in [[platform_infrastructure\|§12.4]] staging). |
| **`PostgresService` — Browse / Facets / Schedule / Typeahead** (`BrowseAnime`, `ListFilterFacets`, `ListAiringSchedule` [`500 ms`]; `SuggestAnimeTitles`, `SearchCompanies` [`250 ms`]) | **Per-RPC deadline:** `500 ms` (browse/facets/schedule) · `250 ms` (typeahead, `200 ms` DB statement timeout) *(deadlines stay per RPC, breakers per group)* | **1 retry** (+ 20–50 ms jitter) on `UNAVAILABLE` only | **Independent Browse Breaker (`H-01`, open `15 s`, clock-driven `HalfOpen`):** Shares the Tonic `balance_channel` but **never** feeds `/health/upstream` and can never open the Core breaker — slow combinatorial browse filters or CJK/short trigram typeahead scans never eject pods or fail uncached detail pages; cached facets, schedule & hot typeahead prefixes still serve L1 `moka` stale-on-error while Browse is open |
| **`PostgresService` — Knowledge Graph (M2)** | `2,200 ms` *(above Postgres 2 s statement timeout)* | **0 retries** *(avoid doubling expensive graph walks)* | **Independent Graph Breaker (`SDR-03`, open `15 s`, clock-driven `HalfOpen`):** shares the Tonic `balance_channel` but **never** feeds `/health/upstream` and can never open the Core breaker |
| **`VectorService` — Text / Similarity** | **`1,200 ms` provisional on CPU** *(set strictly above staging P99.9; tighten to `600 ms` once on GPU, `SDR-05`)* | **1 retry** on `UNAVAILABLE` only (never on timeouts) | Dedicated `VectorService` breaker (open 15 s → fails fast so `/anime/:id` doesn't stall waiting for `similarAnime`) |
| **`VectorService` — Visual / Image** | `1,200 ms` | **0 retries** *(avoid re-sending 5 MiB multipart image)* | Shares `VectorService` breaker |
| **`AgentService` — `aiSearch` (M3)** | `5,000 ms` | **0 retries** *(LLM latency too high)* | Dedicated `AgentService` breaker (open 20 s) |
| **Valkey L2 Cache *(Growth-only behind `CacheStore`)*** | `50 ms` | **0 retries** *(fail-open immediately!)* | Dedicated Valkey breaker once enabled at Growth (not deployed in M1) |
| **`UpdateService` — `RequestRefresh` (`:8006`)** | `500 ms` inside **bounded `Semaphore(32)`** background task | **0 retries** *(best-effort SWR)* | Drops silently with metric if semaphore saturated or `update_service` unreachable |

#### Unified Graceful Shutdown Sequence (`SIGINT` / `SIGTERM`) — ECHO-300, ECHO-301
1. **Signal received** (`tokio::signal::ctrl_c()` or Unix `SIGTERM`). (ECHO-300)
2. **Flip readiness flag (`AtomicBool`) to `false`** → `GET /health/ready` immediately returns `503` so Ingress/load balancer drains traffic off this replica (optional configurable `BACKEND_SHUTDOWN_DRAIN_DELAY_MS` for K8s endpoint propagation). (ECHO-300)
3. **HTTP Server Drain:** `axum::serve(listener, app).with_graceful_shutdown(...)` stops accepting new connections and waits up to `BACKEND_SHUTDOWN_TIMEOUT_SECS` (default `15 s`) for in-flight HTTP requests to finish. (ECHO-300)
4. **Background Task Drain:** Cancel master `CancellationToken` → flush any pending `UpdateService.RecordCharacterViews` view batch and await in-flight bounded `UpdateService.RequestRefresh` background tasks via `TaskTracker::close()` + `wait()` (within the existing drain window so rollouts never drop up to 60 s of character views). (ECHO-300, ECHO-301)
5. **Telemetry Flush:** Call `telemetry.shutdown()` to flush final OpenTelemetry traces/metrics before exit. (ECHO-300)

### 6.4 Configuration Schema (`BackendSettings`) — ECHO-233, ECHO-280, ECHO-281, ECHO-301

Follows `crates/common/src/config.rs` (`CommonSettings` env → `.env` → validated defaults; fail-fast on startup; `crates/backend_core` never reads `std::env` directly):

| Setting Group | Environment Variables (Defaults) | Notes |
|---|---|---|
| **Server** | `BACKEND_HOST` (`0.0.0.0`), `BACKEND_PORT` (`8000`), `BACKEND_SSR_PORT` (`8007`), `BACKEND_GLOBAL_TIMEOUT_MS` (`15000`), `BACKEND_SHUTDOWN_TIMEOUT_SECS` (`15`) | Port `8000` (public) + `8007` (internal SSR) avoid dev collisions (`8001` vector, `8002` enrichment, `8003` review_page, `8004` postgres, `8005` agent, `8006` update) (ECHO-233, ECHO-261) |
| **Downstream Endpoints** | `POSTGRES_SERVICE_URL` (`http://localhost:8004`), `VECTOR_SERVICE_URL` (`http://localhost:8001`), `UPDATE_SERVICE_URL` (`http://localhost:8006`), `AGENT_SERVICE_URL` (`http://localhost:8005`), `USERS_SERVICE_URL` (optional) | Validated URLs; optional TLS cert paths (`GRPC_TLS_CA_PATH`, `GRPC_TLS_CERT_PATH`, `GRPC_TLS_KEY_PATH`) for shared envs. **Zero `REDIS_URL`, zero `NATS_URL`, and zero `TEMPORAL_ADDRESS` in Milestone 1** (`R-16`). (ECHO-233, ECHO-256) |
| **Media / `imgproxy` Signing (`F-07`)** | `IMGPROXY_BASE_URL` (`https://cdn.echora.app`), `IMGPROXY_KEY` (hex secret), `IMGPROXY_SALT` (hex secret) | BFF owns HMAC-SHA256 signing of semantic `ImagePreset` URLs over `PostgresService`'s `MirroredImageRef { sha256, ext, width, height }`; fail-fast at startup outside `development` if key/salt missing (ECHO-233, ECHO-239) |
| **Caching** | `BACKEND_L1_MAX_BYTES` (`402653184` = `384 MiB` in `1 GiB` pod, calibrated in staging), `BACKEND_ENTITY_SOFT_TTL_SECS` (`45`), `BACKEND_ENTITY_FRESH_TTL_SECS` (`60`), `BACKEND_ENTITY_STALE_TTL_SECS` (`3600`), `BACKEND_FACETS_TTL_SECS` (`900`), `BACKEND_NEGATIVE_CACHE_MAX_ENTRIES` (`10000`), `BACKEND_NEGATIVE_CACHE_TTL_SECS` (`60`) | Byte-budgeted in-process `moka` cache (`weigher`) + background SWR (`45 s` soft / `60 s` hard) + `1 h` bounded stale-on-error + separate `10k`-entry negative cache for repeat 404s on the same dead UUID (`F-10`) (ECHO-233, ECHO-280) |
| **Rate Limits & Refresh** | `BACKEND_RATE_LIMIT_RPS` (`30`), `BACKEND_RATE_LIMIT_BURST` (`60`), `BACKEND_VISUAL_SEARCH_MAX_INFLIGHT` *(set from staging OpenCLIP concurrency ÷ backend replicas)*, `BACKEND_REFRESH_CONCURRENCY` (`32`), `BACKEND_REFRESH_PER_VISITOR_COOLDOWN_SECS` (`300` = `1 / 5 min`), `BACKEND_REFRESH_HINT_SECRET` (hex secret, comma-separated rotation), `BACKEND_VIEW_SALT_SECRET` *(Post-M1 hex secret, comma-separated rotation, deriving shared cross-pod daily character-view dedupe salt)*, `BACKEND_VISUAL_SEARCH_RPM_PER_IP` (`15`) | Per-replica in-memory GCRA + staging-calibrated visual sub-bulkhead (acquired before Tier 2 permit, `F-12`) + stateless HMAC `refreshHintToken` (`60 s` TTL) + daily-salted `character-view` batching + bounded refresh semaphore; global `UPDATE_MAX_USER_REFRESHES_PER_MINUTE=3` & `UPDATE_USER_REFRESH_DEDUPE_SECS=900` live in **`crates/update_service`** (`R-05`, `R-16`, `F-06`) (ECHO-233, ECHO-281, ECHO-299, ECHO-301) |
| **Security & Edge** | `BACKEND_ALLOWED_ORIGIN` (canonical site origin, e.g. `https://echora.app`), `BACKEND_FORCE_SAFE_MODE` (`false`), `BACKEND_TRUSTED_PROXY_CIDRS`, `BACKEND_BOT_HEADER_NAME`, `BACKEND_DISABLE_INTROSPECTION` (auto `true` when `ENVIRONMENT=production`), `BACKEND_PERSISTED_DOCUMENTS_PATH` (`/etc/echora/persisted-documents.json`) | Same-origin CSRF `Origin` check with zero CORS headers (local dev uses the `web` dev-server proxy); `BACKEND_FORCE_SAFE_MODE=true` filters at response-construction time over cached data (`SDR-07`); ConfigMap mounted as a whole volume (never `subPath`), rolled via Helm pod checksum annotation (`F-11`, `SDR-01`) (ECHO-233, ECHO-298, ECHO-299) |
| **Temporary Rollout Toggles** | `BACKEND_ENABLE_REFRESH_ON_OPEN` (`true`), `BACKEND_ENABLE_GRAPH_QUERIES` (`false`), `BACKEND_ENABLE_AI_SEARCH` (`false`), `BACKEND_ENABLE_USER_LIBRARY` (`false`) | Deleted per Zero Legacy policy once each downstream milestone ships permanently (ECHO-233, ECHO-267, ECHO-270, ECHO-314) |

### 6.5 Four-Layer Testing Strategy (Aligned with `AGENTS.md` & `crates/AGENTS.md`) — ECHO-263

1. **Layer 1 — Pure Unit Tests (`#[cfg(test)]` in `backend_core`, zero infra):** (ECHO-263)
   - Exhaustive `echora_protos` → View Model ACL mappers (verifying proto maps sort deterministically, placeholder `0`/`""`/`*_UNKNOWN` → `null` mapping, operational fields stay hidden, AI-only fields stay nullable, spoilers stay isolated). (ECHO-263)
   - `tonic::Status` / `ErrorDetails` → `AppError` → `ErrorExtensions` mapping (verifying zero raw SQL/host/stack leakage on `INTERNAL_ERROR`). (ECHO-263)
   - Visual upload validator (`5 MiB` cap, JPEG/PNG/WebP magic bytes, spoofed extension rejection, decompression bomb `> 4096×4096` rejection via `imagesize`). (ECHO-263)
   - `imgproxy` HMAC-SHA256 preset URL signer (deterministic signature vectors matching `imgproxy` spec) & `BackendSettings` parsing. (ECHO-263)
   - Stateless HMAC `refreshHintToken` sign/verify (`60 s` TTL, comma-separated secret rotation, per-request field-resolver generation never stored in `moka`), variable bounds (`256`/`500` chars, `<= 25`/`<= 50` filter terms, `limitPerCategory` `0..=10`), and `BackendSettings` parsing. (ECHO-263)
2. **Layer 2 — GraphQL, `DataLoader` & HTTP Router Tests (`crates/backend_core/tests/` & `crates/backend/tests/`, synthetic in-memory port fakes):** (ECHO-263)
   - **`crates/backend_core/tests/`:** Execute real GraphQL operations against the built `async-graphql::Schema` with synthetic in-memory port fakes: (ECHO-263)
     - **N+1 & partial-batch loader regression test (`F-11`):** Assert `connections` / relations batch uncached IDs into **exactly 1** `ListAnimeByIds` call (`max_batch_size(100)`), and assert that when `ListAnimeByIds` fails for misses, cached cards still resolve while failed uncached IDs return `null` + `errors[]` (distinct from absent/deleted IDs returning `null` with no error). (ECHO-263)
     - **Redirect union test (`H-03`):** `anime(old_id)` returns `AnimeMoved { targetAnimeId, isPermanent }` without emitting `refreshHintToken`, caching for `60 s` when `isPermanent == false` and `24 h` when `isPermanent == true`. (ECHO-263)
     - **Partial-failure isolation test (`R-02`):** Assert **every** separately loaded field (`anime`, `browseAnime` aliased shelves, `search`, `airingSchedule`, `Anime.episodes`, `Anime.characters`, `ResolvedAnimeRelation.anime`, `PartialSource.sharedWithAnime`, `similarAnime`) degrades independently to `null` + typed `errors[].extensions.code` + `Cache-Control: no-store` without null-bubbling its parent or sibling shelves. (ECHO-263)
     - **Security, placeholder-enum & Trusted Document guard tests (`M-01`):** Depth `> 8`, complexity `> 500`, directives `> 5`, `first > 50`, variable-cap rejections (`> 256` query chars, `> 25` filter array items, `> 50` total filter terms, `limitPerCategory > 10`), batch array requests, **sending an unlisted raw `query` alongside its valid SHA-256 hash in production (`R-11` bypass test)**, an **enum-driven schema test** mapping every `echora_domain` enum carrying an `Unknown` variant to its GraphQL enum name and asserting no non-null scalar output field uses it (plus verifying `CompanyRole::Unknown` is dropped from `AnimeCompanyEntry.roles`), and CI validation of every real query + **`< 900 KiB`** size cap on `persisted-documents.json` (`R-15`, `F-11`). (ECHO-263)
   - **`crates/backend/tests/`:** HTTP router integration tests (`tower::ServiceExt::oneshot`) exercising `POST /graphql` (Trusted Documents, always HTTP `200` on execution), `POST /api/v1/refresh-hint` (signed token verify + same-origin `Origin`/`X-Echora-Client` CSRF guard + `1/5min` IP cap), `POST /api/v1/search/visual`, `GET /health/live`, `GET /health/ready`, `GET /health/upstream` on both `:8000` and `:8007` (`503` while Core breaker is `Open` until background probe closes it, `200` once closed), internal SSR port `:8007` vs. public `:8000` header-trust & CSRF isolation (`R-22`, `SDR-15` — `POST /graphql` without `Origin` rejected on `:8000` and accepted on `:8007`; `POST /graphql` with any `Cookie` rejected `400` on `:8007`), `Cache-Control`/`Vary` headers, and pre-GraphQL `413`/`415`/`429`. (ECHO-263)
3. **Layer 3 — Contract & CI Drift Tests:** (ECHO-298, ECHO-263)
   - `cargo run -p backend --bin export_schema -- --check` ensures `contracts/graphql/schema.graphql` and `contracts/openapi/visual-search.json` match code identically. (ECHO-298, ECHO-263)
   - `graphql-inspector diff` and `buf breaking` in CI prevent accidental breaking changes; `SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings` enforces zero lint/doc warnings. (ECHO-298, ECHO-263)
4. **Layer 4 — Mocked gRPC & Cache Concurrency Integration Tests (`crates/backend_core/tests/`):** (ECHO-263)
   - In-process Tonic mock servers (`127.0.0.1:0`) verify real HTTP/2 timeouts, `.ready()` hang protection, 1-retry with jitter on `UNAVAILABLE`, W3C `traceparent` header propagation (`GAP-10`), and **one hung-call breaker test per timeout failure kind** (transport error, `UNAVAILABLE`, local `Elapsed`, `DEADLINE_EXCEEDED`, and Tonic `CANCELLED` `"Timeout expired"`), asserting the Core breaker counts each, both the **Browse breaker** (tested with slow `BrowseAnime` **and** slow `SuggestAnimeTitles`, `H-01`) and the **Graph breaker** stay completely isolated from Core and `/health/upstream`, `/health/upstream` stays `503` across elapsed cooldowns until the background `GetAnimeRedirect(RECOVERY_PROBE_ANIME_ID)` probe succeeds, and anti-flap probe backoff (`10 s → 60 s`) doubles on quick re-trips and resets after a sustained closed window (`SDR-03`). (ECHO-263)
   - Concurrency tests over `moka` verify the per-key single-flight stale-refresh guard (asserting `N` concurrent stale hits issue exactly `1` `PostgresService` call) and Bounded Stale-on-Error fallback when the mock `PostgresService` returns `UNAVAILABLE`. (ECHO-263)

#### Later: measured once the backend runs

These need the running backend, so no result exists for them yet.

- **Memory of the per-IP limits.** Send requests from 2 million distinct IPv6 addresses, first spread over many `/64` networks and then inside one, and watch the pod's memory. A plain map of 5 million addresses took 212 MB in a spike, so the limiter's own entries should be measured too. More than 100 MB means the map needs a size cap or one entry per `/64`.
- **Many cached pages expiring together.** Let several hundred different pages pass 45 seconds at the same moment and count the refreshes running at once. More than 32 means the background refreshes need a limit of their own.
- **The circuit breaker at launch traffic.** At 2.3 requests a second, 20 calls take about 9 seconds. Fail half the calls at that rate and check that the breaker opens, then check that old failures stop counting once the service recovers.
- **Load more after a repeated search.** Fetch two pages of 20 for a few hundred real queries while other searches share the batch, and count repeated and missing works. In a spike an unchanged query vector gave the same pages every time, while a slightly changed one gave repeats and gaps. That spike used random vectors, so its counts say nothing about real searches.
- **What the page cache counts.** Fill the cache with real detail pages and compare the pod's memory with `BACKEND_L1_MAX_BYTES`. The byte budget only holds if the size of an entry includes the text and lists inside it.

### 6.6 Phase 6 Trade-Off Analysis & Decisions (`[Decided]`)

#### `Decision 6.1` — Workspace Crate Split (`crates/backend_core` + `crates/backend`) — `[Decided]` → Option A — ECHO-233

> **Decision (`[Decided]`):** Adopt **Option A** — split into **`crates/backend_core`** (pure library crate: ports, ACL mappers, View Models, GraphQL schema/`DataLoader`s, shared search/detail/media-signing use cases, in-process `moka` `CacheStore`, Tonic gRPC adapters — zero `std::env` reads and zero Redis/NATS/Temporal SDK dependencies in M1) and **`crates/backend`** (thin HTTP binary: `MiMalloc`, env loading, `common::init_telemetry`, dual-port Axum `Router` `:8000`/`:8007` + Tower middleware onion, graceful shutdown, and `export_schema` bin). Mirrors `postgres_db` + `postgres_service` and `temporal_workflows` + `update_service` (`crates/AGENTS.md`). Rejected Option B (single crate blends binary/CLI startup concerns with core testable library code).

#### `Decision 6.2` — Crate Stack & Deferred Growth Valkey Client (`redis 1.0+` vs. `fred`) — `[Decided]` → Option A — ECHO-233, ECHO-275

> **Decision (`[Decided]`):** Approved Section 6.2 crate stack (`axum 0.8`, `async-graphql 7` + `async-graphql-axum 7`, `tower 0.5`, `tower-http 0.6`, `tower_governor 0.8`, `moka 0.12`, `hmac`/`sha2`, `imagesize`, `utoipa 5`, `tokio-util 0.7`, official first-party lockstep `opentelemetry-http 0.32`, plus existing pinned workspace deps — zero Redis, NATS, or Temporal SDK in Milestone 1). When shared Growth L2 Valkey is later plugged behind `CacheStore`, standardize on **Option A: `redis 1.0+` (`redis-rs` with `tokio-comp`, `connection-manager`)** with our own `#[tracing::instrument]` spans and cache metrics. Rejected Option B (`fred 10.1.0` — ~1.5+ years of single-maintainer inactivity).

#### `Decision 6.3` — Resilience Stack (Deadlines, 1-Retry Policy, Circuit Breakers & Graceful Shutdown) — `[Decided]` — ECHO-256, ECHO-299, ECHO-300

> **Decision (`[Decided]`):** Approved Section 6.3 resilience blueprint — hard `tokio::time::timeout` wrapping `.ready().await` + RPC per downstream budget, max-1-retry with 20–50 ms jitter strictly for idempotent reads on transient `UNAVAILABLE`/HTTP2 reset (never on timeouts or mutations), independent per-service circuit breakers (`PostgresService`, `VectorService`, `AgentService`, plus Growth L2 Valkey when enabled) failing fast in `< 1 ms` with automatic fallback, bounded `Semaphore(32)` for background `UpdateService.RequestRefresh` calls, HTTP/2 keepalive/gzip/mTLS channel hygiene, and the 5-step `CancellationToken` + `TaskTracker` graceful shutdown sequence. Expandable as downstream services come online.

#### `Decision 6.4` — `BackendSettings` Configuration & 4-Layer Testing Strategy — `[Decided]` — ECHO-233, ECHO-263

> **Decision (`[Decided]`):** Approved Section 6.4 `BackendSettings` (ports `8000` public / `8007` internal SSR, `IMGPROXY_BASE_URL`/`IMGPROXY_KEY`/`IMGPROXY_SALT`, zero `REDIS_URL`/`NATS_URL`/`TEMPORAL_ADDRESS` in M1, configurable `tower_governor` RPS/burst & per-visitor refresh cooldown, canonical same-origin `BACKEND_ALLOWED_ORIGIN` + proxy/bot settings with zero `CorsLayer`, and temporary rollout feature flags deleted per Zero Legacy policy once downstream services ship) and Section 6.5 four-layer testing strategy following standard Cargo & Echora workspace conventions (`#[cfg(test)]` inline unit tests in `backend_core/src/`, library/GraphQL/mocked-gRPC/`moka`-concurrency tests in `crates/backend_core/tests/`, and Axum router `oneshot` tests in `crates/backend/tests/`). Phase 6 and the full Backend Service architectural specification are complete.

### 6.7 Code Patterns — ECHO-233, ECHO-256, ECHO-259, ECHO-261, ECHO-299, ECHO-300

`crates/backend` owns no datastore and no write logic. Its complexity is in mapping, partial failures, batching, caching and containing the failures of five downstream services. The patterns below say how the code is shaped to handle that. The patterns of `crates/users_service` are in [[users_service#Code Patterns|Users Service]], and the ones the existing crates already follow are in [[postgres_integration_architecture_decision#Patterns new crates reuse|PostgreSQL Service]].

The guiding rule is `M-RUST-SHAPED` in `docs/rust-guidelines.txt`: use Rust's enums, exhaustive `match`, ownership and `From`/`TryFrom`, plus crates that already solve the problem, instead of class hierarchies, factories or dependency-injection containers.

| Pattern | Where | What it gives | Cost |
|---|---|---|---|
| Thin binary over a library crate | `backend_core` + `backend` | GraphQL and unit tests without sockets | Low |
| Ports behind `Clone` handles | `backend_core/src/ports/` | Build and test before downstream services are finished | Low to medium |
| Two listeners with separate middleware | `backend/src/{main,router,middleware}.rs` | Anonymous SSR and CSRF rules enforced by structure | Low |
| Decisions kept free of I/O | `backend_core/src/use_cases/` | Signing, validation and paging rules tested directly | Low |
| Exhaustive mapping and contract export | `backend_core/src/models/mappers/`, `export_schema` | A proto change fails the build instead of being dropped | Low to medium |
| One owner per store | `backend` to `users_service` and `update_service` | No datastore or Temporal credentials in an internet-facing pod | Low |
| Validated types | `backend_core/src/models/`, `use_cases/` | Safe mode, IDs and identity cannot be bypassed by mistake | Low |
| Request-scoped `DataLoader` with per-key errors | `backend_core/src/graphql/{context,loaders}.rs` | No N+1 calls, and cached cards survive a failed batch | Medium |
| One error type, two outputs | `backend_core/src/error.rs`, `backend/src/handlers/` | The same codes in GraphQL and REST, and nothing internal leaked | Low |
| Settings from a lookup function | `backend_core/src/settings.rs` | No environment reads in libraries, and a failed start on a missing secret | Low |
| Safe mode applied on output, secrets in a key ring | `safe_mode.rs`, `refresh_gate.rs`, `media_signer.rs` | A clean cache and secret rotation without downtime | Low |
| One wrapper for every gRPC call | `backend_core/src/adapters/grpc/resilience.rs` | Separate breakers, one retry budget, one deadline | Medium to high |
| Three-zone cache | `backend_core/src/adapters/cache/` | Fast hot reads, and stale data only when PostgreSQL fails | Medium |
| Bulkheads and a bounded view batch | `backend/src/middleware.rs`, `character_views.rs` | AI load is shed before search, and search before browsing | Medium |
| Cooperative shutdown, local readiness | `backend/src/main.rs`, `handlers/health.rs` | Rollouts without dropped requests | Low to medium |

#### Crates and ports — ECHO-233

- **Library crates stay pure.** `backend_core` never reads `std::env`, never sets up telemetry or `MiMalloc`, and exposes its own types instead of transport wrappers (`M-DONT-LEAK-TYPES`). The binary sets the allocator (`M-MIMALLOC-APPS`), loads `CommonSettings` and `BackendSettings`, starts telemetry, wires the adapters and runs the shutdown.
- **A trait only where one is needed** (`M-DI-HIERARCHY`). Prefer concrete types, then generics, then `dyn Trait`. The downstream ports need a trait, because `async-graphql` erases types in its `Context` and downstream services arrive over several milestones.
- **Ports follow `crates/temporal_workflows/src/ports.rs`.** Each is a narrow, object-safe trait returning `BoxFuture<'_, Result<T, PortError>>`. `Arc<dyn Port>` stays private inside a `#[derive(Clone)]` struct, `BackendPorts`, so no public signature shows it (`M-SERVICES-CLONE`, `M-AVOID-WRAPPERS`). The allocation per call is negligible next to a network call.
- **No port that does everything.** Split `CatalogueReadPort` by domain when the Milestone 2 graph and the later entity pages make it large.
- **Test doubles sit behind `#[cfg(feature = "test-util")]`** (`M-TEST-UTIL`) or in `tests/support/`, as `UpdateServicePorts::noop()` does, so a production binary cannot contain them.
- **An unbuilt feature is an absent port.** `BackendPorts` holds the graph, AI and user-library ports as `Option`. A missing one returns `AppError::feature_unavailable(...)`. Each option goes away with its rollout toggle. (ECHO-267, ECHO-270, ECHO-314)

#### Two listeners — ECHO-261, ECHO-299

- `main.rs` binds two `TcpListener`s, `:8000` and `:8007`. Both share one `Arc<AppState>` and mount **two different `Router`s**.
- **Both** have tracing with `traceparent` extraction (`opentelemetry-http::HeaderExtractor`), a time limit and body limits per route.
- **Public `:8000`** follows the layer order of `Decision 3.3`: the CSRF guard, then the `CF-Connecting-IP` extractor and the rate limit. The guard is mounted on a sub-router that leaves out `/auth/callback/<provider>` and `/health/*`.
- **Internal `:8007`** reads `X-Echora-Client-IP` and `X-Is-Verified-Bot`, and a `RejectCookieLayer` answers `400` to any request with a `Cookie` header, so a session can never reach server-rendered HTML. It serves `/graphql` and `/health/upstream` only, with no `/auth/*` routes and no mutations.
- Routes are listed explicitly, so `/health/upstream` cannot end up on a public `HTTPRoute` by accident.
- GraphQL `search` and `POST /api/v1/search/visual` are thin adapters over the same `execute_anime_search(...)` function, so ranking and card loading exist once. (ECHO-259)
- `POST /api/v1/library/import` has its own `5 MiB` body limit, so `/graphql` keeps `128 KiB` of JSON. (ECHO-274)

#### Decisions free of I/O — ECHO-233, ECHO-259

- Rules are plain functions that take their inputs, including the current time, and return a result. Async code around them does the calls (`M-IMPL-IO`, `M-MOCKABLE-SYSCALLS`).
- This covers the visual upload check, the `imgproxy` URL signer, the refresh token, the search cursor and overfetch rule (`SDR-04`) and the safe-mode filter.
- The upload check takes `&[u8]`, checks the size, the magic bytes and `imagesize::blob_size`, and returns `Result<ValidatedVisualUpload, AppError>` without decoding the image. (ECHO-261)
- The inputs are small flat structs named after the domain, so the functions stay readable and copy little.

#### Mapping and contract export — ECHO-259, ECHO-298

- Mappers (`map_anime_detail_to_view`, `map_anime_card_to_view`) destructure every `prost` message **without `..`**, as `crates/postgres_service` does. A new proto field breaks the build until it is mapped or ignored by name.
- `echora_protos` generates `BTreeMap` for proto maps, so they turn into sorted `Vec`s without sorting again.
- `*_UNKNOWN` becomes `None`, `CompanyRole::Unknown` is filtered out of its list, and `episode_count == 0` and a blank episode title become `None`. The enum-driven schema test in Section 6.5 pins this.
- A new proto field therefore costs a few lines in a mapper. That is intended.
- `export_schema` writes the GraphQL schema from `Schema::sdl()` and the OpenAPI file from `utoipa`, without a network. With `--check` it compares them with the committed files.

#### One owner per store — ECHO-261, ECHO-274

- `crates/backend` holds no PostgreSQL, NATS, Redis, `auth_valkey` or Temporal credentials. Refreshes go through `UpdateService.RequestRefresh`, and sessions through `UsersService`.
- There is no local session cache, so a revoked session stops working in under a second. When `UsersService` is down, public pages continue as anonymous, while mutations and `/library` answer `SERVICE_UNAVAILABLE`.
- `auth_valkey` (`noeviction`, HA), a later shared catalogue cache (`allkeys-lru`) and the presence store are three separate Valkey instances. (ECHO-274, ECHO-275)

#### Validated types — ECHO-233

Each rule gets a small type with a fallible constructor and no infallible `From<String>` (`M-STRONG-TYPES-GUARD`).

- **`EntityUuid`** comes from one `parse_entity_uuid(&ID)`, called before the cache or any RPC.
- **`SafeModePolicy`** is `ForcedSafe`, `VisitorRequestedSafe` or `VisitorAllowedNsfw`. It is worked out once per request from `BACKEND_FORCE_SAFE_MODE` and `includeNsfw`, and resolvers receive it instead of a `bool`. (ECHO-259)
- **`ViewerIdentity`** is `Anonymous` or `Authenticated(VerifiedUser)`. Only the answer of `UsersService.ValidateSession` can build a `VerifiedUser`, private resolvers require `&VerifiedUser`, and `CacheStore` keys cannot hold user-scoped types. (ECHO-274)
- **`ValidatedVisualUpload`** has a private constructor in `visual_validation.rs`, so holding one proves the size, type and dimensions were checked. (ECHO-261)

#### Loaders with per-key errors — ECHO-259

- The Axum handler creates every `DataLoader` per request and attaches it with `Request::data(...)`, never `Schema::data(...)`. The loaders cover anime, character and episode cards, company and source material summaries, and for Milestone 5 the user library and merged-work redirects. (ECHO-264, ECHO-267, ECHO-314)
- Each loader uses `DataLoader::new(loader, tokio::spawn).max_batch_size(100)` with `type Value = Result<AnimeCard, LoadError>`. The loader's own error type is `Infallible`, or used only for fatal errors. By default one failed batch would discard the cards already found in the cache.
  1. Split the keys into cache hits and misses, and insert the hits as `Ok(card)`.
  2. Fetch only the misses, in one `list_anime_by_ids` call.
  3. On success, store and return the cards. An ID missing from the answer is left out of the map, so the field is `null` with no error.
  4. On failure, insert `Err(LoadError)` for each missed key and keep every hit. The resolver turns it into a field error.
- One generic `hydrate_cached_batch` helper holds these steps, so five loaders do not repeat them.
- `search` and `similarAnime` already have the whole ID list, so they call `hydrate_anime_cards(...)` directly and skip the loader's `1 ms` wait.

#### Errors — ECHO-233, ECHO-261

- `AppError` is an opaque struct with a private kind, a captured `Backtrace`, a client-safe message with an optional field name, and the source error, like `crates/common/src/error.rs` (`M-ERRORS-CANONICAL-STRUCTS`). `From` implementations let `?` work (`M-FROM-ERROR`).
- `ErrorCode` has `BadUserInput`, `Unauthenticated`, `Forbidden`, `RateLimited`, `UpstreamTimeout`, `ServiceUnavailable`, `FeatureUnavailable`, `PayloadTooLarge`, `UnsupportedMediaType` and `InternalError`.
- Two thin outputs share it. `ErrorExtensions` gives GraphQL `{ code, retryable, field?, suggestedBackoffMs?, requestId }`. `HttpApiError` implements `IntoResponse` with the same fields plus the message, the status code, `Cache-Control: no-store` and, on `429`, `Retry-After`.
- `NOT_FOUND` is an answer, not a fault. The port returns `Result<Option<T>, PortError>`, and a missing work goes on to `GetAnimeRedirect` and then to `AnimeMoved` or `EntityNotFound`.

#### Settings — ECHO-233

- `BackendSettings` copies the shape of `crates/common/src/config.rs`: `from_env()` calls `from_sources(...)`, which calls `from_lookup(F)`. Tests pass a closure and never touch the environment.
- Settings are grouped into `ServerSettings`, `DownstreamSettings`, `CacheSettings`, `RateLimitSettings`, `SecuritySettings`, `MediaSigningSettings` and `FeatureFlags` (`M-INIT-CASCADED`).
- Construction checks rules that span fields: soft TTL < fresh TTL, fresh TTL ≤ `60 s`, and fresh TTL < stale TTL. Outside `development` the start fails when `IMGPROXY_KEY`, `IMGPROXY_SALT`, `BACKEND_REFRESH_HINT_SECRET`, `GRPC_TLS_*` or `BACKEND_PERSISTED_DOCUMENTS_PATH` is missing.
- A component with four or more options, such as the cache or the gRPC wrapper, uses `Foo::builder(required).option(...).build() -> Result<Foo, ConfigError>`. Setters cannot fail, and `build` checks everything once (`M-INIT-BUILDER`, `M-BUILD-RESULT`).
- Backend settings never go into `CommonSettings`, since every other service would inherit them. (ECHO-317)

#### Safe mode and secret rotation — ECHO-259, ECHO-281

- The cache holds unfiltered works. One pure function, `apply_safe_mode_policy(&SafeModePolicy, view)`, runs when a resolver builds its output, so forced safe mode never changes a cache entry.
- **`HmacKeyRing { signing_key, verify_keys }`** parses a comma-separated `new,old` secret. It signs with the first key and accepts any of them, comparing in constant time with `Mac::verify_slice`. The refresh token, `imgproxy` signing and the daily character-view salt share it. (ECHO-239, ECHO-301)
- `SecretBytes` prints `[REDACTED]` in `Debug`, so a secret cannot reach the logs (`M-PUBLIC-DEBUG`).

#### One wrapper for every gRPC call — ECHO-256

Every downstream call goes through `ResilientRpcExecutor`, which applies the budgets of Section 6.3 and the retry budget of [[platform_infrastructure|§9.3]].

```rust
pub async fn execute_grpc_call<Req, Resp, F, Fut>(
    policy: &CallPolicy,
    request_body: Req,
    mut send_fn: F,
) -> Result<Resp, PortError>
where
    Req: Clone,
    F: FnMut(tonic::Request<Req>) -> Fut,
    Fut: Future<Output = Result<tonic::Response<Resp>, tonic::Status>>,
```

1. Ask the breaker. When it is open, fail at once with `PortError::circuit_open()`.
2. Work out the deadline of the whole operation.
3. Up to `1 + max_retries` times:
   - Stop when no time remains.
   - Build a new `tonic::Request` from the cloned body, set the remaining time as `grpc-timeout` and add `traceparent`.
   - Run the send, which covers `.ready().await` and the call, inside `tokio::time::timeout`.
   - Retry only on `UNAVAILABLE` or an HTTP/2 reset, only with at least `50 ms` left, and only when the retry budget allows it, after a random wait of `20–50 ms`.
4. Report the result to the breaker and to `echora_backend_downstream_rpc_duration_seconds` and `_errors_total`.

- `NOT_FOUND` and `INVALID_ARGUMENT` never count against a breaker.
- **The Core breaker recovers through one background task per pod.** It sleeps on a `tokio::sync::Notify` while the breaker is closed and wakes when it opens. It probes on the raw Tonic client, around the cache and the breaker, and stops on the shutdown token.
- **Tower's `RetryLayer` does not fit.** `http::Request<tonic::body::Body>` is not `Clone`, and the layer cannot see how much of the deadline is left. A breaker around the whole channel does not fit either, since `PostgresService` needs three breakers over one channel.
- **The breaker is one small state machine in `backend_core`, used for every service.** [`tower-resilience`](https://docs.rs/tower-resilience-circuitbreaker) opens either on failures in a row or on a failure rate, while Core needs both. Its open state ends on a timer with trial calls, while Core may only close after its own probe. Using the crate for some services and a state machine for Core would leave two breaker behaviours to understand. The two are measured against each other when this is built. (ECHO-256)
- The headless-DNS channel, the TLS loader and the `traceparent` interceptor live once in `crates/common`, shared with the other Rust services. (ECHO-232)

#### Three-zone cache — ECHO-239

- An entry is `CachedEntry { value: Arc<V>, soft_expires_at, hard_expires_at, cache_ttl }`. The `Arc` makes a hit a counter increment instead of a copy of a whole work.
- One `moka::future::Cache` holds entries with different lifetimes through its `Expiry` trait, together with the `weigher`: `1 h` for detail, cards and facets, `60 s` for a redirect that can still be undone and `24 h` for a permanent one.
- Random `-15%..0%` jitter applies to both the soft and the hard limit when an entry is stored.

| Zone | When | What happens | `cache.tier` |
|---|---|---|---|
| Fresh | Before the soft limit | Return the value | `l1` |
| Refresh in the background | Between the soft and hard limit | Return the value, and start one refresh in the `TaskTracker` unless one is running for the key | `l1` |
| Expired | After the hard limit | All callers of the key wait for one shared refresh (a `watch` channel or a shared future per key) | `origin`, or `stale_on_error` when it fails |

- A `stale_on_error` value is marked `is_stale_on_error = true`, which leaves out `refreshHintToken`.
- A cold miss uses moka's own `try_get_with`, which already makes one call per key. It wraps errors in `Arc<E>`, so the adapter unwraps them.
- An ID enters the separate negative cache only after `GetAnimeRedirect` has confirmed there is no redirect.
- `CacheStore` stays narrow (`get_or_load_anime_detail`, `get_or_load_cards`, `get_or_load_facets`), so a Valkey version can replace it later. (ECHO-275)
- moka adds about `48–64` bytes or more per entry on top of key and value, so the byte budget is tuned against the measured memory of the pod. (ECHO-280)

#### Bulkheads and the view batch — ECHO-299, ECHO-301

- The three tiers are in [[platform_infrastructure|§9.3]]. A request takes its permit with `try_acquire_owned()` and never waits for one. A refusal increments `echora_backend_bulkhead_shed_total{tier}`.
- **`/graphql` finds its tier by document.** Each Trusted Document in `persisted-documents.json` is mapped to its tier once at startup, so a request needs one map lookup and no query inspection. (ECHO-298)
- **The refresh route** checks the signature, the expiry and the visitor's limit first, in microseconds, and then takes one of the 32 permits. When none is free it drops the refresh and counts `skipped_saturated`. (ECHO-281)
- **Character views go through one background task per pod.** The handler stamps the day, applies the User-Agent cap, computes the hash and sends it with `try_send` on a bounded `mpsc` channel. (ECHO-301)
  - The task flushes on whichever comes first: `60 s`, `2,000` waiting views, or shutdown.
  - A pod holds at most `10,000` views. Above that it drops new ones and counts them, so a spike cannot exhaust the pod's memory.

#### Shutdown — ECHO-300

- Kubernetes runs the `10 s` `preStop.sleep` first and sends `SIGTERM` after it ([[platform_infrastructure|§11.3]]). The sequence of Section 6.3 starts at that signal.
- One `CancellationToken` drains **both** listeners at the same time.
- Dropping the `TelemetryGuard` flushes the last spans and metrics.
- `terminationGracePeriodSeconds` (`30 s`) must stay above the `10 s` sleep plus `BACKEND_SHUTDOWN_TIMEOUT_SECS` (`15 s`), or Kubernetes kills the pod during its last flush. (ECHO-265)
- `update_service` and `users_service` follow the same split: the gRPC listener drains first, and the Temporal worker finishes its running work.

#### Patterns left out

| Pattern | Why it is left out |
|---|---|
| Abstract factories, service locators, dependency-injection containers | Constructor wiring in `main.rs` is checked by the compiler and easier to follow (`M-RUST-SHAPED`, `M-AVOID-STATICS`) |
| Tower `RetryLayer` or a breaker around the whole channel | See the gRPC wrapper above |
| Shared cache and NATS consumer in Milestone 1 | `Decision 3.2`: the in-process cache meets the `60 s` freshness goal |
| Adaptive concurrency limits at launch | `Decision 9.3`: they shed by mistake at launch traffic of about `2.3–23 req/s` |
| GraphQL federation, open persisted queries, cached `GET /graphql` | One first-party client and gRPC services behind it. Trusted Documents on `POST` close arbitrary queries and cookie leaks at the edge (`R-11`) |
| A Temporal client in `crates/backend` | An internet-facing pod must not reach Temporal (`R-16`) |
| A service mesh at launch | `Decision 10.2`: too much to run for about seven services |
| Sticky sessions | `Decision 8.3`: sessions live in `auth_valkey`, so any pod serves any user, and `LeastRequest` spreads slow and fast requests |
| Hashing ETags, or sorting, filtering and scoring in the backend or the browser | `Decision 4.3`, `Decision 5.2`: PostgreSQL sorts and pages, and [[vector_service\|Vector Service]] scores over the full index |

#### Build order

1. **Shared gRPC transport** in `crates/common`: channel, TLS loader, `traceparent`. (ECHO-232, ECHO-256)
2. **Crate skeleton:** settings, errors, validated types, ports and their fakes. (ECHO-233)
3. **Mappers and contract export**, with the CI gates and the Trusted Documents list. (ECHO-259, ECHO-298)
4. **gRPC wrapper, cache and card loader.** (ECHO-239, ECHO-256)
5. **Listeners, bulkheads, companion routes, health routes and shutdown**, with all four test layers from the first pull requests. (ECHO-261, ECHO-263, ECHO-297, ECHO-299, ECHO-300)

These come first because adding them later would touch every resolver. Everything after plugs into them:

- **After Milestone 1:** the episode, character and company pages and the view batch. (ECHO-264, ECHO-301)
- **Milestone 2:** the graph breaker, the remaining card loaders and the independent `DiscoveryFeed` shelves. (ECHO-267)
- **Milestones 3 and 4:** the agent port with its breaker, the `AiDiscoveryEntity` union, the streaming benchmark, the `similarAnime` sliders and the `Person` types. (ECHO-270, ECHO-276, ECHO-309, ECHO-310)
- **Milestone 5:** the user-library port and loader, `/auth/*`, and the watchlist loop under forced safe mode. (ECHO-274, ECHO-314)
- **Growth, when the metrics of [[platform_infrastructure|§13.3]] call for it:**
  - The Valkey cache, at more than 4 replicas or above `50%` catalogue CPU. (ECHO-275)
  - Read replicas inside `postgres_service`, with a fallback to the primary at `10 s` of replay lag. The `Get*` calls that need the primary stay on it. (ECHO-273)
  - Adaptive concurrency limits, and view dedupe tables rotated per day.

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

### Rust Backend Crates (Verified for Edition 2024 / MSRV 1.94)
- `axum` (`https://docs.rs/axum`) · `async-graphql` (`https://async-graphql.github.io/async-graphql/en/`) · `tower` & `tower-http` (`https://docs.rs/tower-http`) · `tower_governor` (`https://docs.rs/tower_governor`) · `moka` (`https://docs.rs/moka`) · `hmac` / `sha2` (`https://docs.rs/hmac`) · `redis` *(Growth L2 / M5 `users_service`)* (`https://docs.rs/redis`) · `tonic` (`https://docs.rs/tonic`) · `utoipa` (`https://docs.rs/utoipa`) · `imagesize` (`https://docs.rs/imagesize`) · `tokio-util` (`https://docs.rs/tokio-util`) · `opentelemetry-http` (`https://docs.rs/opentelemetry-http`)

---

## Appendix B — Cross-Doc Sync Ledger (`X-01`–`X-13`) — ECHO-236, ECHO-285

> **Lifecycle Rule:** Delete each row in the PR that updates its target sibling doc(s) or code, and delete this appendix once empty so `backend_service.md` stays a pure architecture specification rather than a historical to-do list.

### B.1 Pre-Milestone 1 Sync Gates (Before M1 Implementation / Launch) — ECHO-236, ECHO-285
| Conflict ID | Target Sibling Doc(s) / File(s) | Exact Sync Required | Owning PR / Milestone |
|---|---|---|---|
| **X-01** | `AGENTS.md` | Add `crates/backend` (`:8000`/`:8007`) and the Update Service's gRPC port (`:8006`) **in the code PRs that create them**, not ahead of code. | `crates/backend` & `RequestRefresh` code PRs (ECHO-238, ECHO-300) |
| **X-04** | `Architecture Overview.canvas` *(completed in `agent_service.md`)* | Replace Compose + shared-GPU `vLLM` + `"no hosted model"` with OVHcloud MKS K8s, strict zero GPU sharing, **OVHcloud-first** AI writing (OVHcloud AI Endpoints `qwen3.6-35b-a3b` subject to the pre-Checkpoint 1 host smoke test, fallback to another passing EU hosted API or temporary rented OVHcloud GPU — no permanent production GPU), and `review_page` (`P-ECHO-15`) running in both pre-prod and prod from M1. | Pre-M1 (before initial AI fill / M1 deploy) (ECHO-236) |
| **X-09** | `Architecture Index.md`, `temporal_infrastructure.md` | Document Temporal running on its own dedicated in-cluster **PostgreSQL 16** StatefulSet (`numHistoryShards = 512`, `7-day` retention, `echora-temporal-ca` mTLS) instead of sharing Catalogue PG 19. | Pre-M1 infra / Temporal docs PR (ECHO-236, ECHO-283, ECHO-265) |
| **X-10** | `ingestion_pipeline.md` | Sync production object storage to **OVHcloud Object Storage** with **Cloudflare R2** for off-provider 3-2-1 backups (final); development uses the S3-compatible store selected by `ECHO-180`, and every service accesses object storage strictly through the S3 API (archived MinIO removed). | Pre-M1 infra / ingestion docs PR (and `ECHO-180` closure) (ECHO-236, ECHO-278, ECHO-180) |
| **X-11** | `docs/observability.md`, `libs/observability` (`AioServerInterceptor`) | Align `99.5%` launch SLO (`99.9%` graduation triggers) plus both **Tier 1 Core Catalogue Latency** (`P99 < 300 ms` Launch / `< 200 ms` post-graduation) and **Tier 2 Search Latency** (`P99 < 1,000 ms` provisional Launch CPU / `< 200 ms` GPU, non-paging email alert), add **`update_service.sweep.oldest_overdue_seconds`** (no `provider` label, non-paging alert `> 72 h`), **`update_service.provider.last_success_timestamp_seconds{provider}`** (all 8 providers, PG-loaded, `> 36 h` AniDB / `> 24 h` others, silenced when due count is `0`), **`update_service.provider.paused{provider}`** (default `0`, alert `> 50%` of 7 days, `M-03`, `M-06`), and **`update_service.character_views_dropped_total`** (`M-07`), switch metrics backend from Prometheus/Alertmanager to **VictoriaMetrics**, replace `10%` probabilistic sampling with OTel `5% / > 500 ms` tail sampling (Tempo + Loki), add a production row to the §5 retention table matching §12, and update `AioServerInterceptor` from `response.error` to real gRPC status codes + `google.rpc.ErrorInfo` in lockstep with `R-03`. | Pre-M1 docs sync PR + `R-03` `VectorService` PR (ECHO-236, ECHO-250, ECHO-254, ECHO-306) |
| **X-13** | `docs/postgres_service_benchmark_plan.md` | Add `BrowseAnime` `EXPLAIN (ANALYZE, BUFFERS)` cases (`SDR-11`) on a full ~40k catalogue copy: all 5 `AnimeSort` values × `{unfiltered, common filter, rare filter, rare combination}`, plus a deep-cursor case per sort and `includeNsfw = false \| true` on each unfiltered sort, judged on OVHcloud staging against the §2.1 browse budget (`< 25 ms` P50, `< 150 ms` P99 at backend; `450 ms` is the abort ceiling). | `ECHO-136` benchmark PR (ECHO-236, ECHO-285) |

---

**Status**: Approved — Launch Blueprint *(Phases 0–13 `[Decided]`)* | **Last Updated**: 2026-12-29
