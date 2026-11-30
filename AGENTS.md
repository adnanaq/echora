## Repository Overview

This is a specialized microservice for semantic search over anime content using vector embeddings and Qdrant database. The service provides text, image, and multimodal search over gRPC, with health checks and monitoring.

## Development Commands

### Local Development Setup

```bash
# Install dependencies
uv sync

# Install with dev dependencies (includes pytest, ty, etc.)
uv sync --extra dev

# Start Qdrant database only
docker compose -f docker/docker-compose.dev.yml up -d qdrant

# Run service locally for development
./pants run apps/vector_service:vector_service
```

### Changing Dependencies

Dependencies live in `pyproject.toml` and are locked twice: `uv.lock` for uv and the Docker images, and `3rdparty/python/default.lock` for Pants, which runs the tests. `uv.lock` decides the versions: it is exported to `3rdparty/python/constraints.txt`, and Pants locks exactly those (`resolves_to_constraints_file` in `pants.toml`). After any change to `pyproject.toml`, run all three in order:

```bash
uv lock
uv export --frozen --no-hashes --all-extras --no-emit-project --format requirements-txt -o 3rdparty/python/constraints.txt
./pants generate-lockfiles
```

To upgrade a package, upgrade it in uv (`uv lock --upgrade-package <name>`) and run the last two commands; Pants never picks newer versions on its own.

### Docker Development (Recommended)

```bash
# Start full stack (service + database + redis + redisinsight)
docker compose -f docker/docker-compose.dev.yml up -d

# View logs
docker compose -f docker/docker-compose.dev.yml logs -f vector-service

# Stop services
docker compose -f docker/docker-compose.dev.yml down
```

### RedisInsight (Redis GUI)

RedisInsight provides a graphical interface for debugging and monitoring the HTTP cache.

```bash
# Start Redis with RedisInsight
docker compose -f docker/docker-compose.dev.yml up -d redis redisinsight

# Access RedisInsight GUI
# Open browser: http://localhost:5540

# First-time setup in RedisInsight:
# 1. Add Database → Host: redis, Port: 6379
# 2. Test connection → Connect
```

**Use cases:**

- View cached HTTP responses (keys, TTLs, content)
- Debug cache hit/miss patterns
- Monitor cache memory usage
- Manually inspect/delete cache entries
- Analyze cache key distribution

### Testing

**Note**: Use Pants for running tests as it handles monorepo dependencies automatically.

```bash
# Run all tests
./pants test ::

# Run tests for a specific library
./pants test libs/qdrant_db::

# Run a specific test file
./pants test tests/libs/qdrant_db/integration/test_qdrant_client_integration.py

# Run integration tests only (requires Qdrant + ML models)
./pants test :: -- -m integration

# Skip integration tests (fast, no DB/models required)
./pants test :: -- -m "not integration"

# Run tests matching keyword
./pants test :: -- -k test_client

# Verbose output with short traceback
./pants test :: -- -v --tb=short
```

### Code Quality Tools

- Type checking: ty
- Formatting: ruff format
- Import sorting: ruff
- Linting: ruff check

```bash
# Format code
uv run ruff format .
./pants fmt ::

# Lint code
uv run ruff check --fix .
./pants lint ::

# Type check (ty works standalone)
uv run ty check scripts/ libs/ apps/

# Type check one library
uv run ty check libs/http_cache/

# Format, lint, and check (recommended before commits)
./pants fmt lint check ::

# Rust workspace (crates/) — /target/ is gitignored; prod images set target-cpu=x86-64-v3
cargo fmt --all
SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
DATABASE_URL=postgres://<user>:<password>@127.0.0.1:5432/<db> NATS_TEST_URL=nats://127.0.0.1:4223 cargo test --workspace  # needs a separate NATS, since the tests recreate the streams
DATABASE_URL=postgres://<user>:<password>@127.0.0.1:5432/<db> cargo sqlx prepare --workspace -- --all-targets
cargo run -p postgres_service                        # gRPC on :8004 (requires DATABASE_URL)
cargo run -p update_service                          # Temporal worker (requires TEMPORAL_ADDRESS, default :7233)
./pants package crates/postgres_service:postgres-service-image

# Proto stubs & PostgreSQL schema check: lookup enums and stored field names (uv and Pants equivalents)
uv run --only-group model-checks python scripts/generate-proto.py
./pants run scripts/generate-proto.py
PYTHONPATH=libs/common/src uv run --only-group model-checks python scripts/check_postgres_schema.py
./pants run scripts/check_postgres_schema.py
```

**MANDATORY**: All code must pass ty type checking before commits.

### Code Quality

#### General Principles

- Focus on making code expressive, cohesive, and efficient using appropriate data structures.
- Always use plain language and established project glossary terms; avoid terse shorthands, complex jargon, metaphorical language, or made-up terminology.
- Never introduce legacy aliases, dual keyword arguments, or backward-compatibility shims (`from_form_field = parse_form_field`, `page_list_rows = paginate_rows`). Refactor definitions, call sites, and test cases directly to avoid accumulating technical debt.
- A source file holds at most 500 lines and a function at most 50. Only lines of code count, so blank lines and docstrings (module, class and function) are left out, while comments count. Model files (`model_<concept>.py`, `<provider>_models.py`, `models.py` and files in a `models/` package) have no file limit, since a model's fields belong together, but their functions keep the 50-line limit. `tests/test_docstrings.py` checks both across `apps/`, `libs/` and `scripts/`.

#### Naming Conventions

- **Domain alignment over vague words**: Name variables, functions, constants, and values after the specific domain concept or model they hold (`retry_delay_seconds`, `pages_by_provider`, `failed_requests`). Prohibit bare, generic placeholder names such as `data`, `info`, `group`, `item`, `result`, or `stuff` when a concrete domain noun applies, and keep names aligned with the value's actual domain type (e.g., `run_summary` or `last_run_summary` for a `RunSummary`, `last_run_result` for a `SeedCleaningRunResult`, and `check_result` for a `RuleCheckResult`—never a bare `result` or a mismatched name). In list comprehensions and loops, use domain nouns (`[check_case(case) for case in cases]`, not `for item in items`).
- **No bare adjectives**: Never use bare adjectives as variable, parameter, or field names (e.g., `original`, `saved`, `unsaved`, `chosen`, `selected`). Always pair adjectives with the concrete domain noun they qualify (`original_answer`, `saved_answer`, `unsaved_answer`, `chosen_answer`).
- **Functions and methods**: Every function or method name must have at least two words and start with an active verb (`fetch_entry_pages`, `build_corrected_entries`, `read_answer_placements`, `parse_form_field`, `paginate_rows`), never bare nouns (`entry_pages`, `entry_labels`, `from_form_field`). Choose verb prefixes consistently by operation kind:
  - `get_` / `set_`: Methods on an object or source that directly retrieve or mutate a stored value (`get_page`, `get_case`, `set_page`). Never use `get_` on standalone functions or for computations/builders.
  - `find_`: Searching or querying across a collection, sequence, or fallback chain where the target might not exist (`find_by_page_key`, `find_next_case_name`, `_find_page_address`).
  - `resolve_`: Evaluating conditions, priorities, or rules to determine a state or classification (`resolve_saved_change`, `resolve_case_edit_state`).
  - `build_`: Constructing a new model, view projection, or composite structure (`build_case_view`, `build_case_buttons`, `build_run_summary`).
  - `read_` / `load_` / `fetch_`: Extracting a value from a message or payload (`read_case_answer`), loading from disk (`load_seed_entries`), or fetching over the network (`fetch_entry_pages`).
  - `is_` / `has_`: Functions and properties answering yes or no start with `is_` (`is_expired`), or `has_` when checking for presence (`has_errors`).
- **Classes**: Classes hold state or models, so their names are nouns describing what they represent (`SeedCorrection`, `failed_pages`, `REFERENCE_ORDER`). Name classes after domain concepts, models, and projections (`CaseView`, `TargetEntrySuggestion`), never transient UI widget mechanics or presentation templates.
- **Accuracy and specificity**: A name says why the thing exists, what it does, and how it is used, so a reader needs no other context. Never claim an action the code does not take (`update_user` that inserts), and never reuse a domain word for something else: a field holding a reference page key is `entry_reference_page`, not `entry` (which means a `WorkEntry`); a field holding a page key is `page_key`, not `page` (which means a `ProviderPage`).
- **Consistency and searchability**: One word for one idea everywhere (if one class has `is_dead_page`, no other has `is_dead` for the same concept; do not call the same action `add` in one place and `insert` in another). Avoid single-character names (loop counters included), abbreviations that read as another word, and names differing only by a small suffix.
- **No articles, possessives, or embedded types**: Do not include articles (`a`, `an`, `the`), possessives (`its`, `their`), or hedging words. Leave the type out of names: `pages`, not `pages_list` or `pages_dict`; type annotations already specify data types.

#### Docstring and Documentation Rules

- **Module and package docstrings**: Every Python file, including package `__init__.py` files, must begin with a module docstring stating what the module or package provides.
- **Active imperative opening**: Start the very first sentence with an active imperative verb (e.g., "Check," "Report," "Calculate") to state exactly what the function does in a single line. Prohibit passive introductory phrases like "This function is used to" or "A report is generated for."
- **Natural, complete sentences**: Enforce a strict limit of one idea per sentence to avoid dense, run-on explanations, but ensure sentences remain complete, naturally connected, and grammatically sound. Do not produce staccato, telegraphic fragments or omit necessary conjunctions and transitions.
- **Domain concepts over colloquial developer thoughts**: Avoid casual developer notes-to-self, narrative monologues, or conversational prose (e.g., avoid "another tab saved since, and that answer must not be replaced unseen"; write "Detects optimistic concurrency conflicts when another session modified storage concurrently"). Use standard domain and software engineering concepts.
- **Explicit domain subjects without bare pronoun openers**: Automated docstring tests fail when sentences open with bare third-person pronouns (`It`, `They`, `Its`, `Their`). Explicitly state the domain subject (`The review case`, `The baseline answer`, `This validator`) rather than chopping sentences into staccato fragments to avoid pronouns.
- **Formatting and section blocks**:
  - Separate the brief summary line from the rest of the documentation using a clear blank line before the extended description.
  - Include standard Google Style section blocks titled exactly "Args:" and "Returns:" (or "Yields:") to explicitly detail data types and expected outputs for all functions that accept arguments or return values.
  - Use clean bulleted lists inside the extended description to break down multiple rules, conditions, or attributes instead of writing them in a single paragraph. Never use Markdown tables in docstrings or comments (they do not render in terminal help text; tables belong in `.md` files only). When each item has several parts, put one line above the list naming them, such as "Each item reads ``<check>: <outcome>. <reason>``."

### Service Health Checks

The vector, enrichment, and PostgreSQL services are gRPC only — they expose no
HTTP endpoints, so `curl` will not reach them. The review page is HTTP, on
`127.0.0.1:8003` only.

```bash
# Service health (grpc_health_probe ships in the images)
docker exec echora-dev-vector-service     grpc_health_probe -addr=localhost:8001
docker exec echora-dev-enrichment-service grpc_health_probe -addr=localhost:8002
docker inspect -f '{{.State.Health.Status}}' echora-dev-review-page   # GET /health
docker exec echora-dev-postgres-service   grpc_health_probe -addr=localhost:8004

# Qdrant health (plain HTTP)
curl http://localhost:6333/healthz

# NATS JetStream health and streams (event bus)
curl "http://localhost:8222/healthz?js-enabled-only=true"
docker exec echora-dev-nats-box nats stream ls

# Database statistics: VectorAdminService/GetStats
# Server reflection is not enabled, so a gRPC client must be given the protos
# from protos/vector_service/v1/vector_admin.proto
```

## Architecture Overview

### Core Architecture Pattern

The service follows a layered microservice architecture with clear separation of concerns:

**API Layer** (`apps/service/`) → **Business Logic** (libs) → **Database Layer** (Qdrant)

### Directory Structure

```text
echora/
├── apps/
│   ├── vector_service/             # gRPC vector search service
│   │   └── src/vector_service/
│   │       └── routes/            # gRPC route handlers
│   ├── enrichment_service/        # Data enrichment service
│   └── review_page/               # Local web page for seed-cleaning review cases
│
├── libs/                          # Shared libraries (business logic)
│   ├── common/                    # Shared configuration & models
│   │   ├── config/                # Settings and every sub-config
│   │   └── models/                # AnimeRecord data model
│   ├── vector_processing/         # Embedding generation
│   │   ├── processors/            # Text/Image processors
│   │   └── embedding_models/      # BGE-M3, OpenCLIP
│   ├── qdrant_db/                 # Vector database client
│   ├── seed_cleaning/             # Finds and fetches the seed entries to check
│   ├── http_cache/                # HTTP caching (Hishel + Redis)
│   ├── enrichment/                # Data enrichment pipeline
│   ├── vector_db_interface/       # Abstract DB interface
│   └── work_matching/             # Which provider pages belong to the same work
│
├── tests/                         # Test suite (mirrors libs/)
├── crates/                        # Rust workspace (active: common, echora_domain, echora_protos, event_bus, postgres_db, postgres_service, temporal_workflows, update_service; planned: backend)
├── data/                          # Data files & Qdrant storage
├── docker/                        # Docker Compose configurations
└── scripts/                       # Utility scripts
```

### Key Components

- **gRPC Service** (`apps/vector_service/`) - Search and admin gRPC endpoints
- **Configuration** (`libs/common/config/`) - One `Settings` with a sub-config per concern (Qdrant, embedding, service, observability, Redis, cache, enrichment)
- **Vector Processing** (`libs/vector_processing/`) - BGE-M3 text (1024-dim) + OpenCLIP image (768-dim) embeddings
- **Qdrant Client** (`libs/qdrant_db/`) - Vector DB operations with quantization & multi-vector support
- **HTTP Cache** (`libs/http_cache/`) - RFC 9111 compliant caching with Redis backend
- **Work Matching** (`libs/work_matching/`) - Work entries, provider page keys and details, the lookup of known work entries by page or by title, type and year, the rules deciding from links which pages of a doubled provider belong to an entry, whether entries are one split work and whether a linked page no known work holds joins an entry, and the review file whose answers are kept across runs; imports nothing from enrichment
- **Review Page** (`apps/review_page/`) - FastAPI + htmx page to answer review cases, Run `clean_seed.py --no-fetch`, and see corrections; reads cases only through `ReviewCaseSource` (proto messages), and only `file_review_case_source.py` imports `seed_cleaning`; see its README
- **Seed Cleaning** (`libs/seed_cleaning/`) - Lists the seed entries that need checking (doubled providers and split-work candidates), fetches their pages into the provider page store through the enrichment helpers, writes their corrections, and adds checked linked pages the seed lacks; run with `scripts/clean_seed.py`, deleted once discovery replaces the seed
- **Enrichment Pipeline** (`libs/enrichment/`)

- **API Helpers**: Integration with 6+ external anime APIs (AniList, Kitsu, AniDB, etc.)
- **Crawlers**: Heavy-duty browser automation using zendriver (CDP) for robust data extraction
- **Scrapers**: Web scraping with Cloudflare bypass capabilities
- **Multi-stage AI Pipeline**: Modular prompt system for data enhancement
- **Auto-Agent Assignment**: Automatic agent ID assignment for concurrent processing with gap-filling logic

### Enrichment Pipeline Usage

**Script**: `scripts/run_enrichment.py` - Main entry point for programmatic enrichment

**Database**: Reads from `assets/seed_data/anime-offline-database.json` (39,244+ anime entries)

**Arguments**:

- `--index N`: Process anime at index N (0-based)
- `--title "Title"`: Search for anime by title (case-insensitive, partial match)
- `--file PATH`: Use custom database file (optional)
- `--agent "name"`: Specify agent directory name (optional, auto-generated if not provided)
- `--skip service1 service2`: Skip specific services (e.g., `--skip mal anidb`)
- `--only service1 service2`: Only fetch specific services (e.g., `--only anime_planet`)

**Available Services**: `mal`, `anilist`, `kitsu`, `anidb`, `anime_planet`, `anisearch`, `animeschedule`

**Example Usage**:

```bash
# Process first anime in database
python scripts/run_enrichment.py --index 0

# Process One Piece
python scripts/run_enrichment.py --title "One Piece"

# Use custom database
python scripts/run_enrichment.py --file custom.json --index 5

# Specify agent directory
python scripts/run_enrichment.py --title "Dandadan" --agent "Dandadan_test"

# Skip specific services
python scripts/run_enrichment.py --title "Dandadan" --skip animeschedule anidb

# Only fetch from specific services
python scripts/run_enrichment.py --title "Dandadan" --only anime_planet anisearch
```

**Notes**:

- `--skip` and `--only` are mutually exclusive
- **Auto-Agent Assignment**: Pipeline automatically assigns agent IDs using gap-filling logic if `--agent` not specified

### Stage Script Directory Detection

All stage scripts follow a consistent pattern for multi-agent concurrent processing. Each stage accepts an `agent_id` positional argument that specifies the directory name within the temp directory.

**Common Pattern**: `python process_stage<N>.py <agent_id> [--temp-dir <base>]`

- `agent_id`: Directory name (e.g., `One_agent1`, `Dandadan_agent1`)
- `--temp-dir`: Base directory path (default: `temp`) - optional

**Multi-agent Directory Structure**: `temp/<agent_id>/` (e.g., `temp/One_agent1/`, `temp/Dandadan_agent1/`)

**Note**: When using `scripts/run_enrichment.py`, agent IDs are assigned automatically. Manual specification only needed for independent stage script execution.

#### Stage 1: Metadata, Relationships and Statistics

Merged by the library, not a script: `enrichment.pipeline.metadata_merger`. `merge_provider_records` takes the provider payloads in memory, and `merge_agent_metadata(Path("temp/<agent_id>"))` reads an agent folder. It covers what the old stage 1, 3 and 4 scripts did. It has no command-line entry point yet.

#### Stage 2: Episode Processing (`process_stage2_episodes.py`)

**Arguments**: `agent_id` (positional), `--temp-dir` (default: `temp`)

**Required File**: `episodes_detailed.json` (must exist in agent directory)

**Example Usage**:

```bash
# Recommended: Use agent_id
python process_stage2_episodes.py One_agent1

# Custom temp directory
python process_stage2_episodes.py One_agent1 --temp-dir custom_temp
```

#### Stage 5: AI Character Matching (`process_stage5_characters.py`)

**Arguments**: `agent_id` (positional), `--temp-dir` (default: `temp`), `--restart` (optional flag)

**Example Usage**:

```bash
# Process with resume support (recommended)
python process_stage5_characters.py One_agent1

# Force restart from scratch
python process_stage5_characters.py One_agent1 --restart

# Custom temp directory
python process_stage5_characters.py One_agent1 --temp-dir custom_temp
```

### Vector Database Management

#### Selective Vector Updates (`scripts/update_vectors.py`)

Update specific vectors without full reindexing.

**Arguments**:

- `--vectors VECTOR [VECTOR ...]`: Vector names to update (required)
- `--index N`: Update specific anime by index (0-based)
- `--title "TITLE"`: Update anime matching title (partial match)
- `--batch-size N`: Anime per batch (default: 100)
- `--file PATH`: Custom data file path

**Example Usage**:

```bash
# Update single vector for all anime
uv run python scripts/update_vectors.py --vectors title_vector

# Update multiple vectors
uv run python scripts/update_vectors.py --vectors genre_vector character_vector

# Update specific anime by index
uv run python scripts/update_vectors.py --vectors staff_vector --index 5

# Update by title search
uv run python scripts/update_vectors.py --vectors temporal_vector --title "Bungaku"

# Custom batch size
uv run python scripts/update_vectors.py --vectors image_vector --batch-size 50
```

#### Full Database Reindexing (`scripts/reindex_anime_database.py`)

Complete reindexing with all vectors. Deletes and recreates collection.

```bash
uv run python scripts/reindex_anime_database.py
```

### Multi-Vector Collection Design

The service uses a single Qdrant collection with named vectors:

- `text_vector`: 1024-dimensional BGE-M3 embeddings for semantic search
- `image_vector`: 768-dimensional OpenCLIP ViT-L/14 embeddings for cover art, posters, banners

This design enables efficient multimodal search while maintaining data locality and reducing storage overhead.

### Configuration-Driven Model Selection

The service supports multiple embedding providers through configuration:

- **Text Models**: BGE-M3, BGE-small/base/large-v1.5, custom HuggingFace models
- **Vision Models**: OpenCLIP ViT-L/14, OpenCLIP ViT-B/32 (primary: ViT-L/14)
- **Provider Flexibility**: Easy switching between embedding providers per modality

### Performance Optimization Features

- **Vector Quantization**: Binary/Scalar/Product quantization for 40x speedup potential
- **HNSW Tuning**: Optimized parameters for anime-specific search patterns
- **Payload Indexing**: Fast filtering on genre, year, type, status fields
- **Hybrid Search**: Single-request API for combined text+image queries
- **GPU Acceleration**: Support for GPU-accelerated model inference

## Environment Variables

### Critical Configuration

- `QDRANT_URL`: Vector database URL (default: http://localhost:6333)
- `QDRANT_COLLECTION_NAME`: Collection name (default: anime_database)
- `TEXT_EMBEDDING_MODEL`: Text model (default: BAAI/bge-m3)
- `IMAGE_EMBEDDING_MODEL`: Image model (default: ViT-L-14/laion2b_s32b_b82k)

### Performance Tuning

- `QDRANT_ENABLE_QUANTIZATION`: Enable vector quantization (default: false)
- `QDRANT_QUANTIZATION_TYPE`: Quantization type (scalar, binary, product)
- `MODEL_WARM_UP`: Pre-load models during startup (default: false)
- `MAX_BATCH_SIZE`: Maximum batch size for operations (default: 500)

### Service Configuration

- `VECTOR_SERVICE_PORT`: Service port (default: 8001)
- `DEBUG`: Enable debug mode (default: true)
- `LOG_LEVEL`: Logging level (default: INFO)

## Code Conventions

### Configuration

- Every config is a sub-config of `Settings` in `libs/common/src/common/config/`, extending `EnvSettings`. Each field is read from the environment variable of the same name in upper case, then `.env`, then its default; values passed in code win over both.
- Only apps and scripts call `get_settings()`. Libraries get config passed in: constructors take the sub-config they need (`QdrantClient(settings.qdrant)`, `EnrichmentPipeline(settings.enrichment, cache)`).
- Redis clients come from `common.redis_client.create_redis_client(settings.redis)`. `REDIS_URL` defaults to `redis://localhost:6379/0`. Databases 0-15 belong to the services (enrichment 0, vector 1); tests use 16-31 on the dev Redis, which runs with `--databases 32`.
- The HTTP and result cache is set up once with `http_cache.configure_cache(settings.cache, settings.redis)` and closed with `close_cache()`. Code without a cache passed in, such as `@cached_result` crawler functions, calls `get_cache()` when it runs, never at import.
- No library reads environment variables or builds config at import.

### Field Validation

- A field's value is checked and converted in the Pydantic model that holds it, not in the code around it. Crawlers and parsers pass on the text they extracted; the provider model turns it into the field value; mappers copy model fields into the canonical model.
- Conversions more than one provider needs are `Annotated` types in `enrichment/sources/base/field_types.py` (`StrippedText`, `PlainText`, `NumberFromText`). A conversion one provider needs is a validator in that provider's model.
- Canonical models (`common/models/anime.py`) reject keys they do not define (`StrictFieldsModel`) and bound their numbers (counts `NonNegativeInt`, ranks `PositiveInt`, scores 0-10).
- Canonical enums list the values providers send in `provider_value_map()`. A provider word with no mapping becomes the fallback value (`UNKNOWN` or `OTHER`) and logs a warning, so add new provider words there.
- Every language field holds a BCP 47 code (`LanguageCode`) and every country field an ISO 3166-1 code (`CountryCode`), from `common/models/language_codes.py`. A provider's own codes or regional names are converted in its provider model; plain English names and standard codes need nothing.
- Settings follow the same rule: `QdrantConfig` types its fixed choices as `Literal` and its per-priority settings as models, so code reads them without defaults or checks.

### Class Member Ordering

Order class members top to bottom as follows:

```
 1. ClassVar / class-level constants     (TYPE_MAPPING = {...}, etc.)
 2. __slots__
 3. __init__                             (always first method)
 4. Representation dunders              (__repr__, __str__, __eq__, __hash__, __len__)
 5. @property                           (getter → setter → deleter as a unit, one property at a time)
 6. @classmethod
 7. @staticmethod                        (rare; prefer classmethod or plain function)
 8. Public instance methods             (async before sync when both exist for same operation)
 9. Protected methods  (_name)          (async before sync when both exist)
10. Private methods   (__name)          (very rare in this codebase)
11. Context-manager protocol last       (__enter__/__exit__, __aenter__/__aexit__)
```

**Key rules:**

- **Visibility grouping over decorator grouping.** All public methods go in section 8, all protected in section 9 — regardless of whether they're async. Do not scatter protected helpers between public methods.

- **Logical cohesion within a section.** Within sections 8 and 9, group related operations together (e.g. `encode_text` followed by `encode_texts_batch`, not separated by unrelated methods). No strict alphabetical ordering inside a section.

- **Async before sync for the same operation.** When an async and sync variant exist in the same section, put async first:

  ```python
  async def encode_text(self, text: str) -> list[float]: ...
  def encode_text_sync(self, text: str) -> list[float]: ...  # sync variant
  ```

- **`@property` pairs stay together.** Getter, setter, and deleter for the same property must be adjacent.

**Special cases:**

- **Pydantic `BaseModel`**: Field declarations come first (no `__init__`). Validator methods after fields. Regular methods after validators.
- **`@dataclass`**: Fields are the class body; if methods are added follow sections 3–11.
- **gRPC servicers**: Thin adapter classes — method order should mirror the proto service definition order, no reordering needed.

> **Enforcement**: ruff has no class-member-order rule; enforce via PR review.

### Test Conventions

**Names** follow `test_<unit>_<scenario>_<expected_result>`:

- `<unit>` is the function, method or class under test (without a leading underscore), so the name starts with what is tested.
- `<scenario>` is the case being exercised; leave it out for the default case.
- `<expected_result>` is the observable outcome.
- No articles (`a`, `an`, `the`) and no hedging, contrast or filler words (`instead`, `maybe`, `could`, `would`, `might`, `probably`, `as long as`). Domain terms that match one, such as Qdrant's `should` clause, are fine.

```python
def test_submit_wrong_result_count_fails_every_request(): ...
def test_get_by_id_missing_point_returns_none(): ...
def test_encode_text_empty_string_returns_zero_embedding(): ...
```

**Files**

- One test file per source module, named after it: `qdrant_db/tracing.py` is tested by `tests/libs/qdrant_db/unit/test_tracing.py`. Add tests to the existing file rather than splitting it.
- The file and function line limits apply to source files only; test files have no line limit.
- No comments or docstrings in test files; the test name says what it checks.

**Saved pages** (crawler tests; AniSearch so far)

- A saved page sits in the folder named after the test module that reads it (`test_anisearch_anime_crawler/one_piece_main.html`), read through pytest-datadir's `original_datadir`, which does not copy files. Keep the whole page as received; markup that looks like noise is often what a parser depends on.
- What a crawler extracts from a page is checked with `data_regression.check(values, basename=<page name>)`, saved beside the page as `<page name>.yml`. Do not keep hand-copied extraction output: it drifts from the page.
- Hand-written assertions stay only for the facts a test is about (a rule shown on one page), not for values the saved output already checks.
- After an intended change to what a crawler extracts, regenerate with plain pytest (`--force-regen`, or `--regen-all` for many files), not Pants, which runs tests in a copy of the tree, and review the `.yml` diff before committing.
- The module's `conftest.py` lists where each page came from and when it was captured.

**Mocks, fakes and spies** (from [Thea Flowers' Python testing style guide](https://blog.thea.codes/my-python-testing-style-guide/))

- Use the real object when it is cheap to build: `Settings`, `EmbeddingConfig`, dataclasses such as `VectorRuntime`, protobuf messages, Qdrant's response models (`qdrant_client.http.models.QueryResponse`, `ScoredPoint`, `Record`), grpc's `HealthServicer`.
- When a collaborator must be replaced, autospec it: `create_autospec(AsyncQdrantClient, instance=True)` or `patch.object(module, "name", autospec=True)`. Never a plain `Mock()`, `MagicMock()` or `AsyncMock()`, and never a hand-written `spec=[...]` list: they accept any method and arguments, so a test keeps passing after the real interface changes. Autospec gives async methods an `AsyncMock` automatically.
- To see calls on a real object while keeping its behaviour, use a spy: `Mock(wraps=real_object)`.
- A fake (a working implementation with shortcuts, such as an in-memory store) should subclass the collaborator it stands in for.
- Name a mock like the collaborator it replaces (`client`, `text_model`), without a `mock_` prefix.
- Assert outcomes (return values, published state, recorded spans and metrics) rather than which calls were made. Check call arguments only when the request sent to an external service is what the test is about, such as the query a search builds for Qdrant.

**Shared setup** (`tests/conftest.py`)

- Tests that check spans or metrics use the `span_exporter` and `metric_reader` fixtures. Never call `trace.set_tracer_provider` or `metrics.set_meter_provider` in a test file: OpenTelemetry keeps only the first provider set in a process, so a second one makes other files' tests collect nothing when pytest runs them together.
- Settings classes ignore `.env` during tests, so tests see code defaults plus explicitly set environment variables. Set what a test needs with `patch.dict("os.environ", ...)`, never through `.env`.
- Tests must pass both under Pants (one process per file) and in a single `pytest` process over many files.
