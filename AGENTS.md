# Repository Guidelines

## Project Structure

Echora is a polyglot Python and Rust monorepo orchestrated with Pants (`pants.toml`), `uv`, Cargo, and Docker Compose. Read the nearest scoped guides before editing a subtree: `docs/CODING_STYLE.md` for shared naming/size rules and Python docstrings, class member ordering, and test conventions, and `crates/AGENTS.md` plus `docs/rust-guidelines.txt` for Rust services.

- `apps/` holds Python services and local tools:
  - `apps/agent_service/` — gRPC AI service for Jev review answer suggestions and judging (`:8005`); gRPC handlers live under `src/agent_service/routes/`.
  - `apps/vector_service/` — gRPC semantic search service (text, image, multimodal) over Qdrant (`:8001`); gRPC handlers live under `src/vector_service/routes/`.
  - `apps/enrichment_service/` — gRPC data enrichment service (`:8002`).
  - `apps/review_page/` — local HTTP web UI for seed-cleaning review cases (`127.0.0.1:8003`); reads cases through `ReviewCaseSource` (only `file_review_case_source.py` imports `seed_cleaning`).
- `libs/` holds shared Python business logic and infrastructure libraries:
  - `libs/common/` — shared configuration (`config/`) and core domain models (`models/`, including `AnimeRecord`).
  - `libs/enrichment/` — external provider API helpers, crawlers, scrapers, and data merging pipeline.
  - `libs/http_cache/` — Redis-backed RFC 9111 HTTP and result caching utilities.
  - `libs/match_suggestions/` — match suggestion helpers for review cases.
  - `libs/observability/` — shared OpenTelemetry traces, metrics, and structured logging bootstrap.
  - `libs/qdrant_db/` — Qdrant client and persistence layer.
  - `libs/seed_cleaning/` — seed-entry inspection, fetching, and correction pipeline (invoked via `EnrichmentService/StartSeedCleaning`).
  - `libs/vector_db_interface/` — abstract vector database interface.
  - `libs/vector_processing/` — text/image processors (`processors/`) and embedding models (`embedding_models/`: BGE-M3, OpenCLIP).
  - `libs/work_matching/` — work-entry matching rules and review answers (never imports from `enrichment`).
- `crates/` is the Rust Cargo workspace (`crates/AGENTS.md`), including `postgres_service` (gRPC on `:8004`), `update_service` (Temporal worker), and shared libraries (`common`, `echora_domain`, `echora_protos`, `event_bus` for NATS JetStream, `postgres_db`, `temporal_workflows`).
- `protos/` defines language-neutral gRPC service contracts and wire schemas.
- `scripts/` holds repository automation, including protobuf codegen (`generate-proto.py`) and PostgreSQL schema verification (`check_postgres_schema.py`).
- `tests/` holds unit, integration, and repository-enforcement suites (`tests/test_docstrings.py`).
- `3rdparty/python/` stores Pants Python constraints and lockfiles synced from `uv.lock`.
- `docker/` contains development Compose files (`docker/docker-compose.dev.yml`) and service container definitions.
- `docs/` holds engineering standards (`docs/CODING_STYLE.md`, `docs/rust-guidelines.txt`) and maintainer guides.

## Architecture & Dependency Boundaries

Services follow strict layered ownership:

- **API / Transport (`apps/`, `crates/`) → Business Logic (`libs/`, domain modules) → Persistence (Qdrant, PostgreSQL, Redis, NATS).**
- `libs/` never imports from `apps/`. Shared models and settings live in `libs/common/`.
- Cross-language service boundaries communicate through `protos/` (gRPC) or NATS JetStream streams—never by sharing internal Python/Rust modules or bypassing another service's owning datastore.
- Lookup enums, PostgreSQL stored field names, the related anime provider order and the correctable fields share one contract across Python and Rust; never let them drift (`./pants run scripts/check_postgres_schema.py` enforces parity).
- `vector_service`, `enrichment_service`, `postgres_service`, and `agent_service` are **gRPC-only** with server reflection disabled; only `review_page` serves HTTP.

### Python Configuration & Validation Conventions

#### Configuration, Redis, and Cache

- Every config is a sub-config of `Settings` in `libs/common/src/common/config/`, extending `EnvSettings`. Each field is read from the uppercase environment variable of the same name, then `.env`, then its default; values passed in code win over both.
- Only `apps/` and `scripts/` call `get_settings()`. Libraries receive the sub-config they need via constructors (`QdrantClient(settings.qdrant)`, `EnrichmentPipeline(settings.enrichment, cache)`). No library reads environment variables or builds config at import time.
- Redis clients come from `common.redis_client.create_redis_client(settings.redis)`. `REDIS_URL` defaults to `redis://localhost:6379/0`. Databases `0–15` belong to services (enrichment `0`, vector `1`, agent `2`); tests use `16–31` on the dev Redis, which runs with `--databases 32`.
- The HTTP and result cache is configured once with `http_cache.configure_cache(settings.cache, settings.redis)` and closed with `close_cache()`. Code without a cache passed in (such as `@cached_result` crawler functions) calls `get_cache()` when executed, never at import time.

#### Field Validation & Canonical Models

- Validate and convert field values inside the Pydantic model that holds them, not in surrounding code. Crawlers and parsers pass extracted text; provider models convert it into typed field values; mappers copy model fields into canonical models.
- Conversions needed by multiple providers live as `Annotated` types in `enrichment/sources/base/field_types.py` (`StrippedText`, `PlainText`, `NumberFromText`). Single-provider conversions live as validators on that provider's model.
- Canonical models (`libs/common/src/common/models/anime.py`) reject undefined keys (`StrictFieldsModel`) and bound numeric values (counts `NonNegativeInt`, ranks `PositiveInt`, scores `0–10`).
- Canonical enums map provider strings in `provider_value_map()`. Unmapped provider values fall back to `UNKNOWN` or `OTHER` and log a warning—add new provider terms there.
- Every language field holds a BCP 47 code (`LanguageCode`) and every country field holds an ISO 3166-1 code (`CountryCode`) from `common/models/language_codes.py`. Provider-specific codes or regional names are converted in the provider model; plain English names and standard codes need no extra conversion.
- Settings follow the same rule: `QdrantConfig` types fixed choices as `Literal` and per-priority settings as models so callers read them without ad-hoc defaults or checks.

### Zero Legacy & Clean Updates Policy

Do not keep legacy code or add backward compatibility. Keep the entire codebase clean and up to date:

- Never introduce legacy aliases, deprecated wrappers, dual keyword arguments, fallback branches, or migration shims (such as `from_form_field = parse_form_field` or `page_list_rows = paginate_rows`).
- When renaming, reshaping, or replacing code, contracts, or schemas, remove the obsolete version completely and update every caller, fixture, test, proto, and doc in the same change.

## Generated & Synced Files

Never hand-edit generated stubs, lockfiles, or offline query caches. Always update the source of truth and regenerate in the same change. Mark generated, locked, and frozen outputs with `linguist-generated=true` in the root `.gitattributes` (with no `diff` or `merge` attributes) so pull request diffs stay focused on authored code.

| Generated / Synced Output                                                    | Triggered When Changing  | Regenerate / Verify Command                                        |
| ---------------------------------------------------------------------------- | ------------------------ | ------------------------------------------------------------------ |
| `uv.lock`, `3rdparty/python/constraints.txt`, `3rdparty/python/default.lock` | `pyproject.toml`         | `uv lock` → `uv export` → `./pants generate-lockfiles` (see below) |
| Protobuf stubs                                                               | `protos/`                | `./pants run scripts/generate-proto.py`                            |
| SQLx offline metadata (`.sqlx/`)                                             | SQL queries in `crates/` | `DATABASE_URL=... cargo sqlx prepare --workspace -- --all-targets` |
| PostgreSQL lookup enums, stored field names, provider order & correctable fields | Models, DB schema, provider order or correctable fields | `./pants run scripts/check_postgres_schema.py`                     |

### Changing Python Dependencies

Dependencies live in `pyproject.toml` and are locked twice: `uv.lock` (for `uv` and Docker builds) and `3rdparty/python/default.lock` (for Pants test execution). `uv.lock` is authoritative—it exports to `3rdparty/python/constraints.txt`, which Pants locks via `resolves_to_constraints_file`. After any `pyproject.toml` edit, run all three in order:

```bash
uv lock
uv export --frozen --no-hashes --all-extras --no-emit-project --format requirements-txt -o 3rdparty/python/constraints.txt
./pants generate-lockfiles
```

To upgrade a single package, run `uv lock --upgrade-package <name>` followed by the last two commands. Pants never resolves newer versions on its own.

## Build, Test, and Development Commands

### Local & Docker Setup

```bash
# Python environment
uv sync
uv sync --extra dev

# Start Qdrant only, or full dev stack (services, Qdrant, Redis, NATS)
docker compose -f docker/docker-compose.dev.yml up -d qdrant
docker compose -f docker/docker-compose.dev.yml up -d
docker compose -f docker/docker-compose.dev.yml logs -f vector-service
docker compose -f docker/docker-compose.dev.yml down

# Run a Python service locally via Pants
./pants run apps/vector_service:vector_service
```

### Python Quality & Tests (Pants + uv)

Use Pants for running tests so monorepo dependencies resolve automatically. Tools: `ruff` (formatting, linting, import sorting) and `ty` (type checking).

```bash
# Run tests (all, library, single file, keyword, markers)
./pants test ::
./pants test libs/qdrant_db::
./pants test tests/libs/qdrant_db/integration/test_qdrant_client_integration.py
./pants test :: -- -k test_client -v --tb=short
./pants test :: -- -m "not integration"
./pants test :: -- -m integration

# Format, lint, and type-check
./pants fmt ::
./pants lint ::
./pants fmt lint check ::
uv run ruff format .
uv run ruff check --fix .
uv run ty check scripts/ libs/ apps/
uv run ty check libs/http_cache/

# Standalone uv equivalents for proto generation and PostgreSQL schema checks (lookup enums and stored field names)
uv run --only-group model-checks python scripts/generate-proto.py
PYTHONPATH=libs/common/src uv run --only-group model-checks python scripts/check_postgres_schema.py
```

For Rust commands (`cargo fmt`, `clippy`, `sqlx prepare`, `cargo test`, container packaging), see `crates/AGENTS.md`.

## Validation Loop

Run checks in three tiers so iteration stays fast without letting regressions slip into commits:

1. **While iterating:** Run only the touched test target and type checker:
   - Python: `./pants test <path_or_target> -- -k <name>` and `uv run ty check <pkg>/`
   - Rust: `cargo test -p <crate> <name>`
2. **Before committing (mandatory for every touched stack):**
   - Python: `./pants --changed-since=origin/main fmt lint check test` for fast diff-scoped validation, plus `./pants fmt lint check ::`, `uv run ty check scripts/ libs/ apps/`, and `./pants test :: -- -m "not integration"` (includes `tests/test_docstrings.py`).
   - Rust: `cargo fmt --all --check` and `SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings`.
   - Contracts: Regenerate every affected row in the **Generated & Synced Files** table and run `./pants run scripts/check_postgres_schema.py` if models, schemas, the provider order or the correctable fields changed.
3. **Integration verification:** Run `./pants test :: -- -m integration` when changing Qdrant, embeddings, or ML pipelines, and the Postgres/NATS Cargo suite (`crates/AGENTS.md`) when changing persistence or messaging code.

A timeout or out-of-memory failure during a heavily loaded local run (especially embedding or container suites) is not evidence of a regression—rerun the failing test file alone before treating it as one.

## Testing Guidelines

- **Test every behavior change:** Add a focused test for every bug fix or new behavior.
- **Framework tests only:** Put tests in `pytest` modules under `tests/` or Rust `#[cfg(test)]` / `crates/*/tests/*.rs`. Never write ad-hoc standalone scripts with custom runners as substitutes for tests.
- **No silent skips:** Do not silently skip tests when an environment variable or service is absent. Either provide the dependency, mark the test `-m integration` / `#[ignore]`, or keep it out of default runs.
- **No unauthorized live or paid calls:** Never run live external provider crawls or paid LLM API calls unless explicitly asked, even if credentials are present in the environment.
- **Database tests live in Rust:** Only the PostgreSQL Service owns a database. Python tests never connect to one or call the PostgreSQL Service; every database test is a Rust `#[sqlx::test]`.
- **Independent fixtures:** Use minimal synthetic fixtures rather than asserting against brittle production dataset counts.
- **Python test conventions (`docs/CODING_STYLE.md`):** Follow the naming format (`test_<unit>_<scenario>_<expected_result>`), one-file-per-module layout, autospec mocking (`create_autospec` / `autospec=True`), saved crawler regression page workflow, and shared `tests/conftest.py` OpenTelemetry/settings rules in `docs/CODING_STYLE.md`.

## Coding Style Summary

- **Shared Naming & Size Limits (`docs/CODING_STYLE.md`):** Both Python and Rust follow the same naming conventions (domain-aligned identifiers, verb-first 2+ word functions/methods, consistent verb prefixes, no bare adjectives or vague placeholders). Python alone has hard limits of **500 lines of code per file** and **50 lines of code per function** (blank lines, comments, and docstrings/doc comments are excluded; model files are exempt from the 500-line file limit; test files are exempt from both limits); Rust has no line limits.
- **Python (`docs/CODING_STYLE.md`):** Google-style docstrings without bare pronoun openers, 11-section class member ordering, and Python test conventions; line limits and docstring rules are enforced by `tests/test_docstrings.py`.
- **Rust (`crates/AGENTS.md` and `docs/rust-guidelines.txt`):** Strictly follow `docs/rust-guidelines.txt` together with the shared naming conventions in `docs/CODING_STYLE.md`, keep code `rustfmt`-clean, zero Clippy warnings under `-D warnings`, and maintain offline SQLx compatibility.
- **Comments and docs:** Do not put bare issue or PR numbers (`#N`) in source files, comments, or tests. Explain _why_ the code behaves that way directly; keep ticket references in commit messages and PR descriptions.

## Service Health Checks

The vector, enrichment, PostgreSQL, and agent services are gRPC-only (`curl` will fail). The review page is HTTP on `127.0.0.1:8003`.

```bash
# gRPC & HTTP service health (grpc_health_probe ships in the images)
docker exec echora-dev-vector-service     grpc_health_probe -addr=localhost:8001
docker exec echora-dev-enrichment-service grpc_health_probe -addr=localhost:8002
docker inspect -f '{{.State.Health.Status}}' echora-dev-review-page   # GET /health
docker exec echora-dev-postgres-service   grpc_health_probe -addr=localhost:8004
docker exec echora-dev-agent-service      grpc_health_probe -addr=localhost:8005

# Qdrant & NATS JetStream
curl http://localhost:6333/healthz
curl "http://localhost:8222/healthz?js-enabled-only=true"
docker exec echora-dev-nats-box nats stream ls

# Vector DB stats: VectorAdminService/GetStats
# Server reflection is disabled; pass protos/vector_service/v1/vector_admin.proto
```

## Commit & Pull Request Guidelines

- Use concise imperative commit subjects stating what changed (for example, `Enforce lookup enum parity in postgres schema check`).
- Keep pull requests focused: state the problem and solution briefly, list the exact validation commands run, and attach before/after screenshots for `review_page` UI changes.

## Development Credentials & Security

- Prefer credentials already exported in the environment. Check only whether a variable is set (`test -n "${DATABASE_URL:-}"`); never print secret values or dump the environment (`env`, `printenv`).
- Never commit real credentials, tokens, or production connection strings. Use obvious placeholders in examples and configs.
- `apps/review_page/` is a local-only operator tool (`127.0.0.1:8003`). Keep it bound to localhost and never expose it to untrusted networks.
