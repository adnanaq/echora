# Rust Workspace Guidelines (`crates/`)

Read the root `AGENTS.md` for repo-wide boundaries, zero-legacy policy, and security rules. All Rust code in this workspace must strictly follow `docs/rust-guidelines.txt` and the shared naming and size conventions in `docs/CODING_STYLE.md`.

## Scope & Services

`/target/` is gitignored. Production container builds compile with `target-cpu=x86-64-v3`.

- **Binaries / services:**
  - `postgres_service`: gRPC persistence service on `:8004` (requires `DATABASE_URL`).
  - `update_service`: Temporal workflow worker (requires `TEMPORAL_ADDRESS`, defaults to `:7233`).
- **Libraries:**
  - `common`: Environment settings, shared error type, and OpenTelemetry/logging bootstrap.
  - `echora_domain`: Shared domain types (`Provider`, `EntityType`, `PageKey`).
  - `echora_protos`: Rust protobuf/gRPC bindings generated from `protos/`.
  - `event_bus`: NATS JetStream client, event subjects, and stream definitions.
  - `postgres_db`: PostgreSQL schema (`sqlx` migrations) and catalogue queries.
  - `temporal_workflows`: Temporal workflows, activities, task queues, and Worker Versioning helpers.

## Build, Run, and Package Commands

```bash
# Format and lint (offline SQLx check must pass without a live DB)
cargo fmt --all
cargo fmt --all --check
SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings

# Run services locally
cargo run -p postgres_service
cargo run -p update_service

# Package container image via Pants
./pants package crates/postgres_service:postgres-service-image
```

## Testing & Infrastructure Isolation

```bash
# Unit / non-DB workspace tests
cargo test --workspace
cargo test -p <crate> <test_name>

# Full Postgres + NATS integration suite
DATABASE_URL=postgres://<user>:<password>@127.0.0.1:5432/<db> \
NATS_TEST_URL=nats://127.0.0.1:4223 \
cargo test --workspace
```

**NATS isolation rule:** Integration tests recreate JetStream streams. Always point `NATS_TEST_URL` at a dedicated test NATS instance (such as `:4223`), never the main local dev broker.

## SQLx Offline Metadata & Schema Parity

Whenever you add or modify compile-time checked SQLx queries:

1. Regenerate offline query metadata against a migrated database:
   ```bash
   DATABASE_URL=postgres://<user>:<password>@127.0.0.1:5432/<db> \
   cargo sqlx prepare --workspace -- --all-targets
   ```
2. Verify offline compilation succeeds:
   ```bash
   SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings
   ```
3. If lookup enums, table columns, stored field names, or the provider order changed, run the cross-language schema check from repo root:
   ```bash
   ./pants run scripts/check_postgres_schema.py
   ```

## Rust Code Standards

- **Authoritative Rust guide:** Strictly follow `docs/rust-guidelines.txt` for architecture, error handling, logging, safety, and idiomatic Rust patterns.
- **Shared naming conventions (`docs/CODING_STYLE.md`):** Follow the exact same naming conventions as Python—domain-aligned names, verb-first 2+ word functions and methods, consistent verb prefixes (`get_`/`set_`, `find_`, `resolve_`, `build_`, `read_`/`load_`/`fetch_`, `is_`/`has_`), no bare adjectives, and no vague placeholders. Where naming rules overlap with generic Rust naming conventions (such as omitting `get_` prefixes), `docs/CODING_STYLE.md` takes precedence—except on required standard or external trait method signatures (such as `fmt`, `from`, `default`).
- **Zero warnings:** All workspace targets must pass `cargo fmt --all --check` and `SQLX_OFFLINE=true cargo clippy --workspace --all-targets -- -D warnings`.
- **Line limits:** Non-test production files stay within 500 lines of code and functions within 50 lines of code (blank lines, comments, and doc comments are excluded). Model files are exempt from the 500-line file cap; test files (`crates/*/tests/*.rs`) and `#[cfg(test)]` modules are exempt from both limits.
- **Zero legacy code:** Do not retain deprecated aliases, fallback branches, or compatibility shims. Update all definitions, callers, and tests directly.
