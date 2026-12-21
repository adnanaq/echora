# `update_service`

The Temporal worker binary for Echora's Update Service. It opens one Temporal client and runs one worker per task queue it owns: `update-service`, `episode-tracking`, and a `provider-<name>` queue for each provider in `PAGE_FETCH_PROVIDERS`. The `agent-service` queue belongs to `agent_service` and is not polled here.

## Task Queues

| Queue | What runs on it |
| --- | --- |
| `update-service` | `RefreshAnimeWorkflow`, `RefreshEpisodeWorkflow`, `RefreshCharacterWorkflow`, `SweepCatalogueWorkflow`, `RequestedMergesWorkflow`, `LoadSeedReleaseWorkflow`, `load_refresh_state`, `record_page_failure`, `merge_anime`, `merge_episode`, `merge_character`, `start_entity_workflows`, `record_refresh`, `start_due_refreshes`, `signal_requested_merges`, `count_remaining_bulk_capacity`, `plan_seed_load`, `apply_seed_load_items`, `start_seed_load_refreshes`, `start_upcoming_episode_trackers`, `get_episode_airing`, and `mark_episode_aired` |
| `episode-tracking` | `TrackEpisodesWorkflow` and `TrackEpisodeWorkflow` (`AutoUpgrade` when Worker Versioning is enabled) |
| `provider-<name>` | `refresh_page` fetches for that provider, one queue per provider the enrichment service fetches |

## Configuration

The binary reads the [`common`](../common/README.md) settings (`ENVIRONMENT`, `LOG_LEVEL`, `OTEL_*`) and the settings below. When `OTEL_ENABLED` and `OTEL_ENABLE_METRICS` are enabled in `CommonSettings`, Temporal SDK Core exports worker, workflow, and activity metrics over OTLP gRPC to `OTEL_EXPORTER_OTLP_ENDPOINT` (graphed in `docker/observability/grafana/dashboards/update-service-overview.json`), and `GrpcCatalogueAdapter` records the `update_service.grpc.max_message_bytes` gauge.

The Temporal connection comes from the Temporal SDK's environment configuration, so every variable it documents works here, and a `temporal.toml` profile can replace them.

| Variable | Default | Description |
| --- | --- | --- |
| `TEMPORAL_ADDRESS` | `localhost:7233` | Temporal frontend, as `host:port` or a URL |
| `TEMPORAL_NAMESPACE` | `echora-dev` | Namespace the workers poll; production sets `echora` |
| `TEMPORAL_API_KEY` | unset | API key; turns TLS on |
| `TEMPORAL_TLS` | unset | `true` turns TLS on, `false` keeps it off even with an API key |
| `TEMPORAL_TLS_*` | unset | Client certificate and key, server CA, and server name |

An address without a scheme gets `https://` when TLS is on and `http://` otherwise.

Worker Versioning, shutdown drain, downstream gRPC endpoints, and refresh defaults are set with these variables.

| Variable | Default | Description |
| --- | --- | --- |
| `WORKER_VERSIONING_BEHAVIOR` | unset | `pinned` or `auto_upgrade`; set together with `WORKER_BUILD_ID` to enable Worker Versioning (`episode-tracking` always uses `auto_upgrade` when versioning is enabled) |
| `WORKER_DEPLOYMENT_NAME` | `update-service` | Worker Deployment name |
| `WORKER_BUILD_ID` | crate version | Build ID; set together with `WORKER_VERSIONING_BEHAVIOR` to enable Worker Versioning, since each deploy needs its own |
| `WORKER_GRACEFUL_SHUTDOWN_SECONDS` | `20` | Grace window before in-flight activities receive cancellation on shutdown |
| `POSTGRES_SERVICE_ADDRESS` | `http://localhost:8004` | PostgreSQL Service gRPC URL (64 MiB + gzip) |
| `ENRICHMENT_SERVICE_ADDRESS` | `http://localhost:8002` | Default Enrichment Service gRPC URL (64 MiB + gzip) |
| `ENRICHMENT_FETCH_SERVICE_ADDRESS` | `ENRICHMENT_SERVICE_ADDRESS` | Optional dedicated URL for `FetchPage` (one fetch process per provider) |
| `ENRICHMENT_MERGE_SERVICE_ADDRESS` | `ENRICHMENT_SERVICE_ADDRESS` | Optional dedicated URL for scalable `Merge*` RPCs |
| `REFRESH_AFTER_DAYS` | `7` | Age in days before a work or page counts as due |
| `MERGE_VERSION` | `1` | Current mapping/merge code version |
| `MERGE_FIRST_WAIT_MINUTES` | `10` | Wait after the first stored page before merging |
| `ANIDB_DAILY_BUDGET` | `200` | Daily AniDB request budget used to pace `provider-anidb` (`budget / 86_400` RPS) |
| `BUDGETED_PROVIDERS` | `anidb` | Comma-separated providers whose work and character pages refreshes never fetch; startup starts one `budgeted-fetch-<provider>` workflow for each; a set but blank value budgets none |
| `SWEEP_PAGE_SIZE` | `500` | Entities the sweep lists and starts per page, and requested merges signalled per kind per pass; 1 to 1000 |
| `ON_DEMAND_REFRESH_AGE_YEARS` | `30` | Works first aired longer ago, with their episodes and characters, refresh only when opened; 0 to 1000 |
| `MAX_PENDING_BULK_REFRESHES` | `500` | Running refreshes a sweep or seed load allows before it waits; the seed load also waits while this many of its refreshes' agent runs are open |
| `SEED_STORE_URL` | `file:///app/data/seed_cleaning` | Where the seed load reads the cleaned seed and writes `seed_load_plan.jsonl`, through the `object_store` crate; a `file://` folder today, an `s3://` bucket once the store exists. The compose files mount the seed-cleaning folder at this path |
| `EPISODE_TRACKING_WINDOW_DAYS` | `7` | Forward days `ListUpcomingEpisodes` tracks (`1` to `36500`) |
| `EPISODE_RETRY_DAYS` | `3` | Lookback days `ListUpcomingEpisodes` includes for delayed episodes (`0` to `36500`) |
| `EPISODE_FOLLOW_UP_DAYS` | `1,3,7` | Strictly increasing positive whole days after `aired_at` for post-air episode refreshes; blank disables follow-ups |
| `EPISODE_DAILY_RETRIES` | `3` | Retry rounds after the initial air-time check before alerting (`>= 0`) |
| `EPISODE_RETRY_WAIT_HOURS` | `2` | Wait in hours between air-time fetch and airing check (`>= 1`) |

The binary refuses to start when a value is not one it accepts, when only one of `WORKER_BUILD_ID` and `WORKER_VERSIONING_BEHAVIOR` is set, when the namespace does not exist on the server, or when `RefreshTrigger` exists with a non-`Keyword` type.

## Schedules

At startup the binary creates three schedules when they are missing: `sweep-catalogue` (daily on `update-service`), `requested-merges` (every 15 minutes on `update-service`), and `track-episodes` (daily on `episode-tracking`), all with the `Skip` overlap policy, so a lost Temporal database needs no manual setup. An existing schedule gets this build's action, interval and overlap policy when any differs, so a workflow input stored by an older build is replaced. The update starts from the stored schedule, so an operator's pause and its note survive restarts, and an unchanged schedule is not rewritten.

## Shutdown

On `SIGINT` or `SIGTERM`, every worker stops polling, finishes the tasks it is running (cancelling activities after `WORKER_GRACEFUL_SHUTDOWN_SECONDS`), and releases its slots on the server before the process exits with status 0. If any worker stops with an error, the others stop the same way and the process exits with an error.

## Running

```bash
# Locally, against the dev Temporal container
docker compose --env-file .env -f docker/docker-compose.dev.yml up -d temporal
cargo run -p update_service -- configure-queues   # one-shot: applies server-side provider queue RPS limits
cargo run -p update_service -- start-seed-load cleaned_seed.jsonl <sha256>   # starts seed-release (FAIL if running)
cargo run -p update_service

# In Docker, with the rest of the dev stack
docker compose --env-file .env -f docker/docker-compose.dev.yml up -d --build update-service
```

Run `update_service configure-queues` once per deploy (for example as a pre-deploy Job or init container) to apply authoritative server-side `queue-rps-limit` settings via Temporal's `UpdateTaskQueueConfig` API. Normal worker startup (`update_service` with no subcommand) never overwrites server-side queue limits, so live operator overrides made with `temporal task-queue config set` stay intact across worker restarts and scaling.

## Docker Images

- `Dockerfile.dev` builds the debug image used by `docker/docker-compose.dev.yml`.
- `Dockerfile.prd` builds the release image for production (`target-cpu=x86-64-v3`) used by `docker/docker-compose.prd.yml`, which requires `WORKER_BUILD_ID`.
- Both images are multi-stage, run as a non-root `appuser`, and check that the process is alive with `pgrep -x update_service`.

## Layout

- `src/main.rs` sets `MiMalloc` as the allocator, parses the optional `configure-queues` subcommand, starts telemetry, loads the settings, and runs either queue configuration or the worker fleet until `SIGINT` or `SIGTERM`.
- `src/lib.rs` defines `QueueConfigSettings`, `UpdateServiceSettings`, `ConfiguredProviderQueue`, `configure_provider_queues`, `configure_provider_queues_with_client`, `create_or_update_schedules`, `build_runtime_options`, `list_worker_queue_specs`, `build_all_worker_options`, and `run_workers`.
- `src/grpc_clients.rs` defines `GrpcCatalogueAdapter`, `TemporalWorkflowStarter` (with batch target deduplication and `execute_update_with_start_workflow` for `fetch_requested` updates), gzip/64 MiB tonic client builders, and exhaustive gRPC and Temporal client error mapping (`map_workflow_start_error`, `map_workflow_update_with_start_error`) using shared protobuf stubs from `crates/echora_protos`.
- `tests/support/mod.rs` holds the shared in-process gRPC mock server and workflow-completion helpers.
- `tests/worker_config.rs` covers settings, worker options, OpenTelemetry runtime options, the startup schedules, and `run_workers` against a local dev server.
- `tests/grpc_integration.rs` tests `GrpcCatalogueAdapter` (anime, episode, character merges, due and requested-merge listing, and scheduling), `TemporalWorkflowStarter` (deduplication and the running-refresh count), gzip round-trips, and `ServiceBlockedError` metadata against in-process gRPC mocks.
- `tests/server.rs` runs the binary and covers both shutdown signals and startup failures.

## Tests

The tests start their own Temporal CLI dev server through `temporal_workflows`' `test-util` feature, so no running Temporal is needed. The SDK downloads the CLI on first use.

```bash
cargo test -p update_service
cargo clippy -p update_service --all-targets -- -D warnings
```

See [the crates README](../README.md) for the setup and the checks every crate shares.
