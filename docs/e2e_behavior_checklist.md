# E2E Behavior & Verification Checklist

Comprehensive behavior checklist extracted from completed Update Service & PostgreSQL Service tickets and architecture specs (`docs/architecture/update_service.md`, `docs/architecture/temporal_infrastructure.md`, `docs/architecture/Database Schema.md`). Designed so we can append future and earlier tickets and run full isolated real-Docker E2E verification without skipping any branch or edge case.

> **Rebuild note:** Before running full real-Docker E2E tests against the compose stack, rebuild the updated images (`docker compose --env-file .env -f docker/docker-compose.dev.yml build postgres-service enrichment-service update-service`).

---

## Services Matrix

| Ticket | Title | Primary Crates / Apps | Real-Stack Dependencies |
| --- | --- | --- | --- |
| `ECHO-87` / `ECHO-93` | Rust workspace, PostgreSQL schema & `sqlx` migrations | `common`, `postgres_db`, `postgres_service` | `postgres` |
| `ECHO-95` | Set up the Temporal dev server and `update_service` worker | `temporal_workflows`, `update_service`, `docker/` | `temporal`, `update-service` |
| `ECHO-97` | Store fetched provider pages (`StorePage`) | `postgres_db`, `postgres_service` | `postgres`, `postgres-service` |
| `ECHO-98` / `ECHO-100..102` / `ECHO-133` | Load, merge-save, graph projection & outbox (`LoadAnime`, `SaveAnime`) | `postgres_db`, `postgres_service` | `postgres`, `postgres-service` |
| `ECHO-103` | Episode load, save & air notification (`LoadEpisode`, `SaveEpisode`, `MarkEpisodeAired`) | `postgres_db`, `postgres_service` | `postgres`, `postgres-service` |
| `ECHO-104` | Character load & save (`LoadCharacter`, `SaveCharacter`) | `postgres_db`, `postgres_service` | `postgres`, `postgres-service` |
| `ECHO-108` | Add the scheduling and read methods | `postgres_db`, `postgres_service` | `postgres`, `postgres-service` |
| `ECHO-111` | Refresh a work with `RefreshAnimeWorkflow` | `temporal_workflows`, `update_service` | `temporal`, `update-service`, `postgres-service`, `enrichment-service` |
| `ECHO-112` | Refresh episodes and characters with their own workflows | `temporal_workflows`, `update_service` | `temporal`, `update-service`, `postgres-service`, `enrichment-service` |
| `ECHO-113` | Rate-limit each provider and order requests by priority & fairness | `temporal_workflows`, `update_service`, `enrichment_service`, `docker/temporal/` | `temporal`, `update-service`, `enrichment-service` |

---

## 0. PostgreSQL Storage & Core RPCs (`ECHO-87`, `ECHO-93`, `ECHO-97`, `ECHO-98..104`, `ECHO-133`)

| ID | Ticket | Behavior / Branch | Expected Outcome | Current Coverage | Real E2E Status |
| --- | --- | --- | --- | --- | --- |
| `E93-01` | `ECHO-87`, `ECHO-93` | `sqlx` migrations, `*_visible` views & typed errors | Migrations apply cleanly on fresh Postgres; `Error::is_not_found`, `is_version_conflict`, `is_invalid_argument`, `is_unique_violation`, `is_foreign_key_violation` classify SQLSTATEs and map to gRPC statuses | Covered (`#[sqlx::test]`, `common` unit tests) | Verified against Postgres |
| `E97-01` | `ECHO-97` | `StorePage` lossless upsert & staleness guard | Stores raw responses lossless by `PageKey`; ignores fetches with older `fetched_at` (`has_changed == false`); handles gzip payloads cleanly | Covered (`#[sqlx::test]`, `test_postgres_round_trip_e2e.py`) | Pending `update_service` -> `postgres_service` E2E |
| `E97-02` | `ECHO-97` | `StorePage` `has_changed` triggers `merge_requested_at` | When stored response hash changes, bumps `version` and sets `merge_requested_at` on linked `source` works so concurrent stale saves fail optimistic lock | Covered (`#[sqlx::test]`) | Pending `update_service` -> `postgres_service` E2E |
| `E97-03` | `ECHO-97` | `StorePage` `is_not_found` & failure tracking | Empty responses record `fetch_failed_at` & increment `fetch_failures`; `is_not_found` tracks missing answers (promoting to `is_dead` / dead-page review after threshold) | Covered (`#[sqlx::test]`) | Pending live E2E |
| `E98-01` | `ECHO-98`, `ECHO-133` | `LoadAnime` & `SaveAnime` roundtrip + no-op skip | `LoadAnime` returns `version`, `source_pages`, `partial_source_pages`, `corrections`, `known_episodes`; `SaveAnime` checks `expected_version` (`ABORTED` on conflict), rejects `merge_version <= 0`, skips writes & outbox on no-op, and replaces detail rows + writes `anime.created`/`anime.updated` outbox row atomically | Covered (`#[sqlx::test]`, `test_postgres_round_trip_e2e.py`) | Pending `update_service` -> `postgres_service` E2E |
| `E101-01` | `ECHO-100..102` | `SaveAnime` graph projection & episode sync | Bidirectional relation edges recomputed under symmetric advisory lock; new/updated `EpisodeReference` rows created/synced in same transaction and returned in `created_episode_ids` / `updated_episode_ids` | Covered (`#[sqlx::test]`) | Pending `RefreshAnimeWorkflow` -> `RefreshEpisodeWorkflow` E2E |
| `E103-01` | `ECHO-103` | `LoadEpisode`, `SaveEpisode` & `MarkEpisodeAired` | `LoadEpisode` returns pages + `list_entries` + `corrections`; `SaveEpisode` enforces `expected_version` (`ABORTED`) and `merge_version >= 1`, and writes outbox; `MarkEpisodeAired` emits `notification.episode.aired` at most once (idempotent on repeat calls) | Covered (`#[sqlx::test]`, `test_merge_episode_integration.py`) | Pending `RefreshEpisodeWorkflow` E2E |
| `E104-01` | `ECHO-104` | `LoadCharacter` & `SaveCharacter` | `LoadCharacter` returns character pages + `corrections`; `SaveCharacter` enforces `expected_version` (`ABORTED`) and `merge_version >= 1`, writes animeography & voice actor details, and emits outbox event atomically | Covered (`#[sqlx::test]`, `test_merge_character_integration.py`) | Pending `RefreshCharacterWorkflow` E2E |

---

## 1. `ECHO-95` — Temporal Server, Task Queues & Worker Setup

| ID | Behavior / Branch | Expected Outcome | Current Coverage | Real E2E Status |
| --- | --- | --- | --- | --- |
| `E95-01` | Worker startup polls all 9 Update Service queues | One `Worker` polls `update-service` and all 8 `provider-<name>` queues (`anidb`, `anilist`, `anime_planet`, `animeschedule`, `anisearch`, `kitsu`, `mal`, `syoboi`); `agent-service` is left to `agent_service` | Unit + server test (`worker_config.rs`, `server.rs`) | Pending full compose E2E |
| `E95-02` | Namespace & `RefreshTrigger` search attribute | `echora-dev` (dev) / `echora` (prod) namespace exists with `RefreshTrigger` (`Keyword`) search attribute (auto-created by `update_service` if absent); workflows queryable via visibility | Covered (`sdk_spike.rs`, `worker_config.rs`) | Pending full compose E2E |
| `E95-03` | `USE_EXISTING` conflict policy & `signal_with_start` | Duplicate start with same workflow ID returns existing run instead of spawning a second workflow; `signal_with_start` delivers signal atomically | Covered (`sdk_spike.rs`, `grpc_integration.rs`) | Pending full compose E2E |
| `E95-04` | Graceful shutdown on `SIGINT`/`SIGTERM` & unreachable server error | `run_workers` drains in-flight tasks within `WORKER_GRACEFUL_SHUTDOWN_SECONDS`, exits cleanly on signal, and returns error on invalid/unreachable URL | Covered (`server.rs`, `worker_config.rs`) | Verified |
| `E95-05` | Worker Deployment Versioning | `WorkerDeploymentOptions` respects `WORKER_DEPLOYMENT_NAME`, `WORKER_BUILD_ID`, `WORKER_VERSIONING_ENABLED`, `WORKER_VERSIONING_BEHAVIOR` | Covered (`worker_config.rs`) | Pending rollout test |

---

## 2. `ECHO-108` — PostgreSQL Scheduling & Read RPCs

| ID | Behavior / Branch | Expected Outcome | Current Coverage | Real E2E Status |
| --- | --- | --- | --- | --- |
| `E108-01` | `ListEntityPages` for Anime / Episode / Character | Returns all linked pages with `is_partial_source`, `fetched_at`, `is_dead`, `fetch_failed_at`, `fetch_failures`; empty for unknown/deleted entities or `EntityType::Unspecified` -> `INVALID_ARGUMENT` | Covered (`#[sqlx::test]` + tonic service test) | Pending cross-container call |
| `E108-02` | `RecordRefresh` outcome scheduling | `Succeeded` sets `next_refresh_at = now + refresh_after_days`; `PagesFailed` sets `next_refresh_at` to earliest failed page retry time (`2^failures`h, max 168h); `Failed` sets error backoff | Covered (`#[sqlx::test]` + tonic service test) | Pending cross-container call |
| `E108-03` | `ListDueAnime` / `ListDueEpisodes` / `ListDueCharacters` | Keyset pagination (`after_next_refresh_at`, `after_id`); respects cutoff, `ON_DEMAND_REFRESH_AGE_YEARS` (works <=30 yrs + unknown year), and ongoing/upcoming episode/character filters; includes outdated `merge_version` | Covered (`#[sqlx::test]`) | Pending cross-container call |
| `E108-04` | `ListUpcomingEpisodes` & `ListScoreAnime` | Returns upcoming aired-window episodes and ongoing/recently-finished works needing daily score sync | Covered (`#[sqlx::test]`) | Pending cross-container call |
| `E108-05` | `ListRequestedMerges` & `ListDuePages` | Returns entities with `merge_requested_at IS NOT NULL`, and budgeted-provider due source pages in due order | Covered (`#[sqlx::test]`) | Pending cross-container call |
| `E108-06` | `GetAnime` / `GetEpisode` / `ListEpisodes` / `GetCharacter` | Returns merged undeleted record + `version` + `next_refresh_at`; soft-deleted or unmerged (`merged_at IS NULL` in `*_visible` views) returns `NOT_FOUND`, while `ListEntityPages`/`ListDue*` still return unmerged entities | Covered (`#[sqlx::test]` + tonic) | Pending cross-container call |
| `E108-07` | `ListEntityVersions` | Keyset-paged visible entity versions for Vector Service drift checks; excludes soft-deleted and unmerged rows | Covered (`#[sqlx::test]`) | Pending cross-container call |
| `E108-08` | `RecordRefresh(Failed)` exponential backoff | Sets `refresh_failed_at = now()`, increments `refresh_failures`, and moves `next_refresh_at = now() + min(2^refresh_failures, 168)h` so repeatedly failing entities back off from sweeps | Covered (`#[sqlx::test]`) | Pending cross-container call |

---

## 3. `ECHO-111` — Work Refresh (`RefreshAnimeWorkflow`)

| ID | Behavior / Branch | Expected Outcome | Current Coverage | Real E2E Status |
| --- | --- | --- | --- | --- |
| `E111-01` | Fixed workflow ID (`refresh-anime-<anime_id>`) & `USE_EXISTING` | Concurrent starts for the same `anime_id` join one active workflow | Covered (`refresh.rs`) | Pending real DB+Enrichment E2E |
| `E111-02` | Due page selection (`is_page_due`) | Fetches never-fetched or stale (`> REFRESH_AFTER_DAYS`) source pages; skips `is_dead`, `is_partial_source`, and pages still inside `2^failures`h exponential backoff (capped at 168h) | Covered (`refresh.rs`) | Pending real DB+Enrichment E2E |
| `E111-03` | Concurrent `refresh_page` (`FetchPage` + `StorePage`) | Runs all selected pages concurrently on each `provider-<name>` queue; returns claim-check `(page_key, has_changed, has_failed, has_stored_responses)` | Covered (mock ports in `refresh.rs` + mock gRPC in `grpc_integration.rs`) | Pending real `enrichment_service` + `postgres_service` |
| `E111-04` | Partial-source & failed page tolerance | `is_partial_source` pages are never fetched/merged; failed `refresh_page` records failure via `record_page_failure` (`StorePage` with empty responses) and finishes with `PagesFailed` without failing the workflow | Covered (`refresh.rs`) | Pending real E2E |
| `E111-05` | `MERGE_FIRST_WAIT_MINUTES` early merge + late page coalesce | If slow provider exceeds timer after first page finishes (or immediately when `0`), early merge #1 runs; late-arriving changes coalesce into follow-up merge #2 | Covered (`refresh.rs`) | Pending real E2E |
| `E111-06` | `merge_version` upgrade & `pages_relinked` re-merge | Merges stored pages without fetching when `entity_merge_version < merge_version` or `pages_relinked == true` | Covered (`refresh.rs`) | Pending real DB E2E |
| `E111-07` | `merge_anime` 10x `ABORTED` retry loop inside 1 attempt | Optimistic concurrency conflicts (`ABORTED`) reload/remerge/resave up to 10 times inside one activity attempt; >10 conflicts fail attempt retryably | Covered (`refresh.rs`, `grpc_integration.rs`) | Pending real Postgres contention E2E |
| `E111-08` | Permanent merge/save failure & workflow cancellation record `Failed` | Non-retryable `merge_anime` error or workflow cancellation calls `RecordRefresh(Failed)` (via detached cancellation token) and ends cleanly | Covered (`refresh.rs`) | Pending real E2E |
| `E111-09` | Non-retryable gRPC status mapping | `INVALID_ARGUMENT`, `NOT_FOUND`, `PERMISSION_DENIED`, `RESOURCE_EXHAUSTED`, `FAILED_PRECONDITION`, `UNIMPLEMENTED` -> `NonRetryable`; `UNAVAILABLE`/`DEADLINE_EXCEEDED`/`INTERNAL`/`UNKNOWN` -> `Retryable`; `x-echora-fetch-error: provider_blocked` -> non-retryable `ProviderBlocked` | Covered (`refresh.rs`, `grpc_integration.rs`) | Verified |
| `E111-10` | Long activity 20s heartbeat & cancellation | `refresh_page`, `merge_*`, and `start_entity_workflows` emit heartbeats while gRPC runs and return `ActivityError::Cancelled` when cancelled | Covered (`refresh.rs`) | Pending long real-crawl E2E |
| `E111-11` | Validated `fetch_requested` Update & `merge_requested` signal + priority escalation | `fetch_requested` validates payload in `#[update_validator]` before writing to history; escalates `current_priority` to highest received; `max_age_seconds == 0` forces fetch; `merge_requested` triggers re-merge check before workflow exits | Covered (`refresh.rs`) | Verified live on dev stack |
| `E111-12` | Downstream top-level starts (`start_entity_workflows`) | Starts `RefreshEpisodeWorkflow` after each merge for created/updated episodes (demoting `User` fan-out to `Fanout` P3) and `WriteSynopsisWorkflow` once after all pages settle if synopses changed (preserving trigger/priority); deduplicates overlapping IDs; zero child workflows | Covered (`refresh.rs`, `grpc_integration.rs`) | Pending real `RefreshEpisodeWorkflow` E2E |
| `E111-13` | `64 MiB` gRPC limits, gzip compression & payload gauge | Both `build_postgres_client` and `build_enrichment_client` send/accept gzip, allow 64 MiB messages, and record `update_service.grpc.max_message_bytes` | Covered (`grpc_integration.rs`) | Pending real large-payload E2E |

---

## 4. `ECHO-112` — Episode & Character Refreshes (`RefreshEpisodeWorkflow`, `RefreshCharacterWorkflow`)

| ID | Behavior / Branch | Expected Outcome | Current Coverage | Real E2E Status |
| --- | --- | --- | --- | --- |
| `E112-01` | Fixed workflow IDs (`refresh-episode-<id>`, `refresh-character-<id>`) + `USE_EXISTING` | Unique workflow per episode and character | Covered (`refresh.rs`, `grpc_integration.rs`) | Verified live on dev stack |
| `E112-02` | Shared parameterized orchestration (`run_entity_refresh`) | All three workflows share `list_pages` -> `refresh_page` -> `merge_*` -> `record_refresh`, deferred `RawValue` start-input decoding (non-retryable fail on bad JSON), validated `fetch_requested` Updates, and `merge_requested` signals | Covered (`refresh.rs`) | Verified live on dev stack |
| `E112-03` | `GrpcCatalogueAdapter` episode & character merge roundtrip | `LoadEpisode -> MergeEpisode -> SaveEpisode` and `LoadCharacter -> MergeCharacter -> SaveCharacter` handle `Saved`, `Aborted` -> `VersionConflict`, and error mapping | Covered (mock gRPC in `grpc_integration.rs`) | Pending real `postgres_service` + `enrichment_service` |
| `E112-04` | Character discovery `execute_update_with_start_workflow(fetch_requested)` | `TemporalWorkflowStarter` starts `RefreshCharacterWorkflow` for `character_ids`, coalesces overlapping targets, and atomically validates & delivers `fetch_requested` via `execute_update_with_start_workflow` | Covered (`grpc_integration.rs`) | Verified live on dev stack (pending `ECHO-135` caller) |
| `E112-05` | 2D `has_page_fetcher(provider, entity_type)` matrix & unmerged empty-response guard | Skips unsupported `(provider, entity_type)` pairs (such as `anidb:episode:*`) with a log instead of dispatching failing fetches; skips merging unmerged anime/characters with zero stored non-dead source responses; preserves failed-page retry backoff across follow-up cycles | Covered (`refresh.rs`) | Verified live on dev stack |

---

## 5. `ECHO-113` — Provider Rate Limits, Priority, Fairness & Browser Pool

| ID | Behavior / Branch | Expected Outcome | Current Coverage | Real E2E Status |
| --- | --- | --- | --- | --- |
| `E113-01` | One-shot `update_service configure-queues` (`UpdateTaskQueueConfig`) | Applies authoritative server-side `queue-rps-limit` for all 8 `provider-*` activity queues from `resolve_provider_worker_policy` (`anidb = 150/day`, `mal = 0.08`, `anisearch = 0.08`, `anime_planet = 0.33`, `anilist = 0.50`, `kitsu = 0.50`, `animeschedule = 1.0`, `syoboi = 1.0` XML) via decoupled `QueueConfigSettings` (ignoring worker-only env vars, plus `--help`/`-h` exit `0`) without overwriting live operator overrides during normal worker restarts; verified idempotent via `DescribeTaskQueue` | Covered (`worker_config.rs`, `server.rs`) | Verified live on `echora-dev-temporal` (all 8 queues, `WORKER_VERSIONING_ENABLED=true`, `--help`, and operator override preserved across worker restart) |
| `E113-02` | Temporal dynamic config (fairness & 1 partition) | `docker/temporal/dynamic_config.yaml` (all namespaces) and dev compose set `matching.enableFairness=true` and `1` read/write partition for all 8 `provider-*` queues | Covered (`worker_config.rs` drift test) & dev flags verified | Verified live on `echora-dev` |
| `E113-03` | Priority, fairness weights & child fan-out cap | `build_priority` attaches `priority_key` (`1` user, `2` episode/review, `3` fanout/sweep/seed, `4` remerge), `fairness_key`, and `fairness_weight = Some(1.0)` on priority-3 triggers (`fanout`, `sweep`, `seed`); `child_fanout_priority` caps escalated P1 parent refreshes so child episode fan-out never steals Priority 1 | Covered (`refresh.rs`, doctests) | Verified live in Temporal history on real `RefreshCharacterWorkflow` & `RefreshAnimeWorkflow` runs (`sweep` P3 weight `1`, `user` P1, `remerge` P4) |
| `E113-04` | Worker fallback RPS & activity concurrency caps | `resolve_provider_worker_policy` sets `max_task_queue_activities_per_second` on all `provider-*` workers and passes a capped `WorkerTuner` (`FixedSizeSlotSupplier`) via `WorkerOptionsBuilder::tuner` (`anidb = 1`, `mal`/`anime_planet`/`anisearch` = `2`) | Covered (`refresh.rs`, `worker_config.rs`) | Verified live via Prometheus `temporal_worker_task_slots_available` (`anidb=1`, `mal/anime_planet/anisearch=2`, HTTP/API=`100`) |
| `E113-05` | `enrichment_service` browser pool startup limit | `serve()` calls `configure_browser_pool(settings.enrichment.enrichment_max_concurrent_browsers)` and logs the configured limit at startup; forwarded in dev/prd Compose | Covered (`test_main.py`) | Verified live on rebuilt `echora-dev-enrichment-service` (`max_concurrent_browsers=4`) |
| `E113-06` | Single-container default & split-ready fetch/merge routing | `ENRICHMENT_FETCH_SERVICE_ADDRESS` & `ENRICHMENT_MERGE_SERVICE_ADDRESS` default to `ENRICHMENT_SERVICE_ADDRESS` (sharing one gRPC channel when equal) and route `FetchPage` vs. `Merge*` independently when split; forwarded in dev/prd Compose | Covered (`worker_config.rs`, `grpc_integration.rs`) | Single-container verified live; pending split-container test |
| `E113-07` | Live queue preemption & weighted fairness sharing | Under queued contention on a 1-partition `provider-*` queue, priority `1` (`user`) dispatches before priority `2`/`3`, and `fanout`/`sweep`/`seed` (`weight 1.0`) share priority `3` capacity evenly | Covered (`refresh.rs`) | Verified live on `echora-dev` (`P1 > P2 > P3` preemption & 1:1 `fanout`/`seed` interleaving) |
| `E113-08` | Python intra-page spacing & fail-fast circuit breaker (`PoliteHttpClient`) | `PoliteHttpClient` enforces `min_interval` across concurrent `asyncio` coroutines in 1 process, and trips `_blocked_reason` on 403/423/429/refused connection so subsequent calls fail fast without HTTP requests | Covered in `libs/enrichment` unit tests | Pending real E2E block simulation |
