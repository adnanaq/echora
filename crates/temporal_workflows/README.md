# `temporal_workflows`

Temporal workflows, activities, and the names every Echora worker and client must agree on.

## Contents

- `DEFAULT_TEMPORAL_NAMESPACE` (`echora-dev`): the development namespace, used when `TEMPORAL_NAMESPACE` is unset. Production sets `echora`.
- `UPDATE_SERVICE_TASK_QUEUE` (`update-service`): workflows, merges, and workflow starter activities.
- `AGENT_SERVICE_TASK_QUEUE` (`agent-service`): AI activities run by `agent_service`.
- `PAGE_FETCH_PROVIDERS` and `has_page_fetcher(provider, entity_type)`: the providers whose pages the enrichment service fetches (each with its own `provider-<name>` queue: `provider-anidb`, `provider-anilist`, `provider-anime_planet`, `provider-animeschedule`, `provider-anisearch`, `provider-kitsu`, `provider-mal`, `provider-syoboi`) and the two-dimensional `(Provider, EntityType)` capability matrix matching `libs/enrichment`. A refresh skips and logs any unsupported `(provider, entity_type)` pair (such as `anidb:episode:*`). `Provider`, `EntityType` and `PageKey` come from [`echora_domain`](../echora_domain/README.md).
- `REFRESH_TRIGGER_SEARCH_ATTRIBUTE` (`RefreshTrigger`): the keyword search attribute recording what started a refresh.
- `WorkerQueueSpec`: the queue a worker polls.
- `RefreshTrigger` (including `Fanout` at priority 3 / fairness key `fanout` for user-triggered child fan-out, and `fairness_weight() == Some(1.0)` on priority-3 triggers `Fanout`, `Sweep`, and `Seed`), `RefreshOutcome`, `RefreshSettings` (with guarded invariants for `refresh_after_days >= 1` and `merge_version >= 1`, and `budgeted_providers`, whose work and character pages refreshes never fetch), `RefreshTarget` and `StartEntityWorkflowsInput` (one batch of refresh starts, requested merges, `fetch_requested` updates, and episode tracking starts for any entity type), `RefreshEntityInput` (the start input of all three refresh workflows), `RefreshAnimeOutcome`, `RefreshEntityOutcome`, `RefreshState`, `MergeEntityOutput`, `EntityFetchTarget`, `FetchRequestedUpdate`, `TrackEpisodesWorkflow`, `TrackEpisodeWorkflow`, `EpisodeTrackingSettings`, `SynopsisWorkflowInput`, `WriteSynopsisWorkflow`, and `encode_workflow_input`: strongly typed inputs, outputs, signals/updates, and enums shared by all entity refresh and episode tracking workflows. External workflow and update payloads use `#[serde(deny_unknown_fields)]` and unsigned durations.
- `CatalogueDataPort`, `WorkflowStarterPort`, `SeedLoadDataPort`, `UpdateServicePorts`, `PortError`: dependency-injected port traits and structured error type keeping workflow and activity logic independent of gRPC clients.
- `UpdateServiceActivities`, `ProviderActivities`, `RefreshAnimeWorkflow`, `RefreshEpisodeWorkflow`, `RefreshCharacterWorkflow`: work, episode, and character refresh workflows sharing one parameterized orchestration loop (`run_entity_refresh`), deferred `RawValue` start-input decoding (so malformed inputs fail cleanly once as non-retryable failures), validated `fetch_requested` Temporal Updates (`#[update_validator]`), activity bundles (`load_refresh_state`, `refresh_page`, `record_page_failure`, `merge_anime`, `merge_episode`, `merge_character`, `start_entity_workflows`, `record_refresh`), and deterministic scheduling helpers (`is_page_due`, `matches_fetch_request`, `select_pages_to_refresh`, `compute_page_backoff_seconds`, `compute_refresh_after`, `build_priority`). `compute_refresh_after` decides when an entity is next due from the pages a refresh fetches, so budgeted and fetcher-less pages never move it.
- `SweepCatalogueWorkflow` and `RequestedMergesWorkflow`, with the `start_due_refreshes`, `signal_requested_merges` and `count_remaining_bulk_capacity` activities: the daily sweep, which pages through every due work, episode and character from a fixed cutoff (`SweepCatalogueInput`, `DueCursor`, `find_next_sweep_input`), starts at most the remaining capacity below `MAX_PENDING_BULK_REFRESHES` (`build_running_refreshes_query`), and continues as new between pages; and the 15-minute pass that sends `merge_requested` to entities still marked, bounded by remaining `review` refresh capacity. `BulkRefreshSettings` holds their page size, on-demand age and pending cap; `SWEEP_CATALOGUE_SCHEDULE_ID` and `REQUESTED_MERGES_SCHEDULE_ID` name their schedules.
- `FetchBudgetedPagesWorkflow` (`build_budgeted_fetch_workflow_id`), with the `list_budgeted_pages` activity: the long-running fetcher of a provider with a daily budget. It fetches one work page at a time, pages named by `page_requested` signals first and due pages after them, asks the work of a changed page for a merge, and pauses for days when the provider blocks the client or fails three fetches in a row by not answering or answering with an error (`ProviderPause`). `RefreshAnimeWorkflow::user_opened` lets a visit reach a running refresh, which then sends the work's due budgeted pages to the fetcher.
- `LoadSeedReleaseWorkflow`, with the `plan_seed_load`, `apply_seed_load_items`, `start_seed_load_refreshes` and `count_remaining_bulk_capacity` activities: the seed load, started with workflow ID `SEED_LOAD_WORKFLOW_ID` and the `FAIL` conflict policy. The plan activity reads the cleaned seed from the seed store, checks its SHA-256, looks up the stored links of its pages and the source pages of the works they touch, decides every change with `build_seed_load_plan` (which never depends on line order) and writes the plan to `SEED_LOAD_PLAN_KEY`. Later runs read only their batch slice via conditional range reads (`GetOptions` range + ETag), applying `SEED_LOAD_BATCH_SIZE` items each, creates then relinks (including atomic split work creations) then deletes then refreshes, and continue as new between batches. Refresh batches wait until both the refreshes and their agent runs are below `MAX_PENDING_BULK_REFRESHES` (`build_open_bulk_runs_query`). `SeedLoadDataPort` holds its PostgreSQL calls, and `UpdateServicePorts::with_seed_load` adds it with the seed store, any `object_store::ObjectStore`.
- `ProviderWorkerPolicy`, `resolve_provider_worker_policy`, `DEFAULT_ANIDB_DAILY_BUDGET`, `DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS`, `build_worker_options`, and `build_update_service_worker_options`: single-source-of-truth per-provider queue RPS limits and concurrency caps (`anidb = 1`; browser-crawled `mal`, `anime_planet`, and strictly paced `anisearch` = `2`), plus Worker Versioning, graceful shutdown drain (`graceful_shutdown_period`), and workflow/activity registration. `None` leaves the worker unversioned and `Some(behavior)` turns versioning on with that default behavior, so the two Temporal settings cannot disagree.

## Features

- `spike`: the ECHO-95 SDK spike, `SpikeWorkflow` and `SpikeActivities`, and `build_spike_worker_options`, which registers them.
- `test-util`: `testing::start_local_environment` (a Temporal CLI dev server configured like `docker/docker-compose.dev.yml`, with `echora-dev`, `RefreshTrigger`, fairness on, and one partition per queue) and `UpdateServicePorts::noop`.

Building needs no `protoc`, since Temporal's protobuf files are compiled with the SDK's `vendored-protox` feature.

## Layout

- `src/lib.rs` holds the queue/attribute names, `PAGE_FETCH_PROVIDERS`, `has_page_fetcher`, `WorkerQueueSpec`, `build_worker_options`, `build_update_service_worker_options`, and the `spike` and `testing` modules.
- `src/refresh_types.rs` holds the typed workflow, activity, signal/update, and enum models, `RefreshSettings`, `WriteSynopsisWorkflow`, and workflow ID builders.
- `src/ports.rs` defines `CatalogueDataPort`, `WorkflowStarterPort`, `SeedLoadDataPort`, `UpdateServicePorts`, and `PortError`.
- `src/activities.rs` implements `UpdateServiceActivities` and `ProviderActivities`.
- `src/refresh_workflow.rs` implements `RefreshAnimeWorkflow`, the shared `run_entity_refresh` engine, and deterministic scheduling/priority helpers.
- `src/refresh_entity_workflows.rs` implements `RefreshEpisodeWorkflow` and `RefreshCharacterWorkflow`.
- `src/sweep_types.rs` holds the sweep and requested-merge payloads, `BulkRefreshSettings`, and the schedule IDs and intervals.
- `src/sweep_workflows.rs` implements `SweepCatalogueWorkflow`, `RequestedMergesWorkflow`, and the capacity wait the seed load reuses.
- `src/budgeted_fetch_types.rs` holds the budgeted fetcher's payloads, limits, pause rules and `select_due_budgeted_pages`; `src/budgeted_fetch_workflow.rs` implements `FetchBudgetedPagesWorkflow`.
- `src/seed_load_types.rs` holds the seed load's input, plan items and constants; `src/seed_load_plan.rs` reads the cleaned seed and decides the plan without I/O; `src/seed_load_steps.rs` holds the activity bodies; `src/seed_load_workflow.rs` implements `LoadSeedReleaseWorkflow`.
- `tests/refresh.rs` covers scheduling helpers, `ActivityEnvironment` unit tests, and end-to-end work, episode, and character refresh workflow tests, the sweep and the requested-merge pass against a local dev server.
- `tests/budgeted_fetch.rs` runs `FetchBudgetedPagesWorkflow` against the time-skipping test server: order, requests, pauses, failures, cancellation and continue-as-new.
- `tests/seed_load.rs` runs `LoadSeedReleaseWorkflow` against a local dev server with an in-memory catalogue and seed store: a rename, a join, a split, a new work and an unchanged work, a repeated load that changes nothing, and a changed seed refused by its hash.
- `tests/sdk_spike.rs` checks the names and worker options, and runs the ECHO-95 spike against a local dev server.

## Tests

```bash
cargo test -p temporal_workflows --all-features
cargo clippy -p temporal_workflows --all-targets --all-features -- -D warnings
```

The spike tests need the `spike` and `test-util` features and download the Temporal CLI on first use.

See [the crates README](../README.md) for the setup and the checks every crate shares.
