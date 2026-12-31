# `postgres_db`

The PostgreSQL schema and every query of the Echora catalogue. Only `postgres_service` uses it. Callers pass a `sqlx::PgPool`, and get typed inputs and outcomes back, never SQL.

## Schema

The migrations in `migrations/` are the only source of the schema, and are written by hand. `run_migrations` applies the ones a database lacks, so the service runs it at every start.

| Migration | Tables |
| --- | --- |
| `..._create_lookup_and_name_tables.sql` | Lookup tables for every enum, such as `anime_type`, `provider`, `approval_kind` and `feel_type`, the shared names `genre`, `tag`, `demographic`, `content_warning`, `trait`, `atmosphere` and `mood`, and the shared codes `language` and `country` |
| `..._create_provider_page_tables.sql` | `provider_page` and `provider_page_response`, the pages as received, `approval_request`, and `dead_page_review`, which names the page a `dead_page` request is about and allows one open request per page |
| `..._create_anime_and_outbox_tables.sql` | `anime`, `anime_visible`, `anime_source`, `anime_partial_source`, `anime_field_correction`, the work AI value tables (`anime_field_ai_value`, `anime_field_ai_value_source`, `anime_field_ai_draft`, `anime_field_ai_value_attempt`), the history of a work's own scores (`anime_score_history`) and `outbox` |
| `..._create_anime_names_classification_images_tables.sql` | Titles, synonyms, genres, feel terms and proposals (`anime_atmosphere`, `anime_mood`, `anime_feel_proposal`, `feel_proposed_term_review`), tags, demographics, content warnings, themes and images of a work, and the shared `theme` table |
| `..._create_anime_songs_streaming_stats_broadcast_hiatus_tables.sql` | Opening and ending songs (one `anime_theme_song` row per song, its episode ranges as one multirange), trailers, external sources, streaming sources, statistics, the history of each provider page's numbers (`provider_page_statistics_history`), broadcast and hiatus history, and the shared `trailer` and `external_source` tables |
| `..._create_anime_relations_source_material_companies_graph_tables.sql` | Related anime as each provider states them, related source material, companies and `graph_edge` |
| `..._create_episode_tables.sql` | `episode`, `episode_visible`, its pages, list entries, titles, images, streaming, characters, corrections and AI value tables (`episode_field_ai_value`, `episode_field_ai_value_source`, `episode_field_ai_draft`, `episode_field_ai_value_attempt`) |
| `..._create_character_tables.sql` | `character`, `character_visible`, its pages, the works it appears in (`character_animeography`), names, nicknames, traits, images, attributes, spoiler attributes (`character_spoiler_attribute`), mangaography, corrections and AI value tables (`character_field_ai_value`, `character_field_ai_value_source`, `character_field_ai_draft`, `character_field_ai_value_attempt`) |

Every table and column is named after the model field it stores, by the rule in `docs/architecture/Database Schema.md` (Naming Rule), which `scripts/check_postgres_schema.py` checks in CI. A value shared across works, such as a URL's platform or a theme's description, is stored once in a shared table, and a relation stores only its target page, so the target work is always found by a join. A character stores the works it appears in the same way, by each work's page.

A migration that builds an index with `CREATE INDEX CONCURRENTLY` starts with `-- no-transaction` and holds only that statement. The full design, with the reasons for each table, is in `docs/architecture/Database Schema.md`.

## Operations

| Function | What it does |
| --- | --- |
| `connect_pool`, `run_migrations` | Open a pool whose connection waits, lock waits and statements are limited, and bring the schema up to date on a connection without limits (see [Time Limits](../postgres_service/README.md#time-limits)) |
| `record_page_observation` | Store one fetch of a provider page: a success, the provider's "not found", or a failure |
| `decide_approval` | Record a reviewer's decision on an open `dead_page` request and apply it in the same transaction: an approval marks the page dead and requests a merge of every entity built from it, a rejection starts the page's "not found" count again |
| `load_anime`, `save_anime` | Read a work's pages, corrections, known episodes (undeleted ones, then soft-deleted ones) and version; save its merged record, soft-deleting episodes no provider lists any more and bringing back a deleted one the merge lists again |
| `find_entities_by_pages` | Batch-lookup undeleted anime, episode and character owners of provider pages with their roles and current versions |
| `create_anime`, `relink_pages`, `delete_anime` | Create unmerged works with caller-assigned UUIDv7 IDs and page links, move or promote source and partial-source pages between works (a work losing a source page also loses the episode pages and list entries its episodes held from it), and soft-delete works (along with undeleted child episodes and their page links) while updating graph edges, versions and outbox events |
| `load_episode`, `save_episode` | The same for an episode |
| `mark_episode_aired` | Write the aired notification once, after the episode's air time has passed |
| `load_character`, `save_character` | The same for a character; its save stores the works it appears in by each work's page, with their graph edges |
| `OutboxListener` | Report when a transaction that wrote outbox rows commits, and when a lost connection was replaced. It opens one connection of its own with the settings of the pool it is given, which must not go through PgBouncer in transaction mode |
| `claim_outbox_rows`, `mark_outbox_rows_published`, `record_outbox_publish_failures`, `release_outbox_claims` | The outbox relay's statements: claim a batch of due rows, mark the confirmed ones, count refusals and park a row at the limit, and hand back rows NATS was unavailable for |
| `load_refresh_state`, `record_refresh` | Load where a refresh starts (an entity's linked pages with fetch metadata, its stored merge version and its version), and record refresh outcomes: `next_refresh_at = now() + refresh_after`, which the refresh workflow computes, or a backoff after a failed refresh. Every outcome stores the version the refresh loaded as `refreshed_version`, and a finished refresh that had nothing to merge clears a merge request still at that version |
| `list_due_entities` | Keyset-paged due query for one entity type, from a fixed cutoff, through a `DueCursor`, with `on_demand_refresh_age_years` and `merge_version` filters. An entity merged by older code is due once per sweep, after failure backoff, and once refreshed only while it has a stored source page |
| `list_upcoming_episodes`, `read_episode_airing`, `list_requested_merges`, `list_due_pages` | Tracking window episodes, per-episode airing state, pending merge requests (an entity whose last refresh loaded its current version waits for its `next_refresh_at`), and one provider's due source pages for the budgeted fetcher |

Every paged list takes a `page_size` from 1 to `echora_domain::MAX_PAGE_SIZE`, and `list_requested_merges` a `limit` in the same range.
| `read_visible_anime`, `read_visible_episode`, `list_visible_episodes`, `read_visible_character`, `list_entity_versions` | Read merged, undeleted entities through `*_visible` views, each in one read-only snapshot, with page URLs from `provider_page.source` and the rows that name one target grouped into one entry, whose relation type is the pair's `graph_edge` type; and page visible entity versions |

## Rules Every Save Follows

- **Version check.** A save names the version it loaded. A different stored version fails with a version conflict, and the caller loads again.
- **Unchanged saves write nothing.** When the merged record hash and its format match the stored ones, the save only clears `merge_requested_at` and records `merge_version`. It raises no version and sends no event.
- **Changed saves write only the rows that differ.** Each detail table is synced in place by one statement keyed by its natural key, which deletes the rows the merge no longer lists, inserts new ones and updates a row only when a value differs. Shared rows and graph edges follow the same rule, and reads list rows in the merge's order, so an unchanged row keeps its row version and still reads back where the merged record lists it.
- **Score history only grows.** A save that changes a provider's score, votes, members, favorites, rank or popularity adds a `provider_page_statistics_history` row under the provider's page and its fetch time, and one that changes the work's own scores adds an `anime_score_history` row. Both compare with the current values, so a save never reads the history. Merging one fetch again adds nothing, and `relink_pages` moves a renamed page's history to the new address.
- **Outbox.** A changing save raises the version and writes its event in the same transaction: `anime.created`, `episode.created` or `character.created` on the first merge, `.updated` afterwards. A changed work status also writes `notification.anime.status.changed`. The insert also notifies the relays, which PostgreSQL does once per transaction and only if it commits. Every function that writes events takes an `EventEncoder`, which turns an `OutboxEvent` into the subject and bytes to store. It runs inside the transaction, so the message holds the version and time that commit with it, and this crate depends on neither Protobuf nor NATS.
- **One clock.** Every timestamp in a transaction is PostgreSQL's transaction time, so a save's rows and events agree with each other, whichever server wrote them.
- **No deadlocks.** Every save takes its locks in one order: the work pages it names, then shared rows in sorted key order, then its own row. A save holds a work page's advisory lock shared, so saves naming the same page run side by side, while `create_anime`, `relink_pages`, `delete_anime`, `record_page_observation` and `decide_approval` hold it exclusively, so a page link and a save naming the page never miss each other's rows. A save never waits for a stored page row it only names, since the save changing that row may be waiting for this one. For any page, its advisory lock comes first, then its row, then the row of the entity it belongs to, the order a page fetch takes them in. `SaveAnime` therefore locks the episode pages it links before it writes those pages or their episodes. Everything that changes an episode's page links or deletes an episode (`save_anime`, `relink_pages`, `delete_anime` and the test helper `delete_episode`) locks the episode's work first. A relink deletes the page links before it updates their episodes, and only the lock on the work keeps that from deadlocking with a delete, which takes them the other way round. A manga page has a lock of its own, which a work's save holds exclusively and a character's save shared. A pair of related works has a lock of its own, `anime_pair:<lower id>:<higher id>`, and a save takes all its pair locks before it reads the first pair. A save that locks several page, source material or pair keys takes each kind in one statement, in ascending hash order. Companies are locked one key at a time, sorted by provider and URL.
- **Pages.** A fetch stamped more than five minutes ahead of the database's clock is refused, and a fetch older than what is stored is ignored. A changed page raises the version of every entity built from it and requests its merge. Two "not found" answers at least a day apart open a `dead_page` review, or mark the page dead when that provider's review is off.
- **Validation.** Inputs are checked before any write, and a broken rule fails with an invalid-argument error.

## Errors

`postgres_db::Error` has a private kind. Callers ask one question per outcome:

- `is_not_found()` for a missing or deleted entity;
- `is_version_conflict()` for a stale `expected_version`, or a serialization failure;
- `is_invalid_argument()` for input that breaks a rule, such as a page body over `MAX_PAGE_BODY_BYTES` (64 MiB), or text PostgreSQL cannot store, such as a NUL byte;
- `is_corrupt_data()` for a stored value that cannot be read, such as an unknown provider, an invalid page address, a damaged page body or one that decompresses to more than `MAX_PAGE_BODY_BYTES`. The message names the entity and field. A column the query itself reads wrongly, such as an unexpected `NULL`, is `is_database()` instead;
- `is_precondition_failed()` for stored state conflicts, such as a page already owned by another work, a work already deleted with a different merge target, a delete PostgreSQL refuses because other rows name the row, or an exclusion violation;
- `is_unique_violation()` and `is_foreign_key_violation()` for constraints PostgreSQL enforced;
- `is_unavailable()` for a failure that passes by itself: no free connection, a lost connection, PostgreSQL's connection limit, a connection PgBouncer closed, a database shutdown, a lock timeout or a deadlock. A deadlock is never a version conflict, so it stays visible. PgBouncer reports its own failures as `08P01` with severity `FATAL`. PostgreSQL sends the same code as `ERROR` for a wrong number of parameters, which is a fault in this crate and stays `is_database()`;
- `is_statement_timeout()` for a statement PostgreSQL canceled, usually at `statement_timeout`;
- `is_migration()` and `is_database()` for everything else.

When `RUST_BACKTRACE` is set, the error also captures a backtrace and prints it after the message. `format_without_backtrace()` returns the message alone, for text sent to a caller. For an unavailable database or a statement timeout it also leaves out the driver's text.

## Log Events

- `postgres_db.migrations.applied`
- `postgres_db.provider_page.recorded`, with the page key and whether it changed
- `postgres_db.anime.saved`, `postgres_db.episode.saved` and `postgres_db.character.saved`, with the ID, version and event subject
- `postgres_db.scheduling.page_key_skipped`, a warning with the entity's ID, for a malformed page key left out by `load_refresh_state` or `list_due_pages`, so the other pages are still fetched
- `postgres_db.anime.created`, `postgres_db.anime.pages_relinked` and `postgres_db.anime.deleted`, for work creation, page relinking and soft deletion

## Features

- `test-util` adds what only tests call. It is never turned on outside tests.
  - `Error::not_found`, `Error::invalid_argument`, `Error::corrupt_data`, `Error::version_conflict`, `Error::precondition_failed`, `Error::unique_violation`, `Error::foreign_key_violation` and `Error::statement_timeout` let other crates' tests build those errors.
  - `insert_test_outbox_row`, `read_outbox_row_state` and the `OutboxRowState` it returns are shared by the outbox tests here and the relay's tests in `postgres_service`.
  - `compress_page_body` compresses a body as it is stored, for tests that put a damaged or oversized one in the database, and `hold_page_body_jobs` keeps every page body job from starting.
  - `link_anime_source_page` links one page to a work, `delete_episode` soft-deletes one episode, and `list_character_anime` lists the stored works a character appears in. Production links pages through `create_anime` and `relink_pages`, deletes episodes through `save_anime` and `delete_anime`, and lists a character's works through `read_visible_character`.

## Tests

Unit tests sit beside the code they test. Integration tests are in `tests/`, one file per area, with shared helpers in `tests/support/`. Both kinds pass `TestEventEncoder`, so the events production sends are checked by the tests of `postgres_service`. Each test gets a fresh database with every migration applied.

- A test fails when PostgreSQL would cut a table, index or constraint name at its 63-byte limit, so a long generated name is named explicitly in its migration.
- `#[sqlx::test]` builds its own pool without time limits, so `tests/connection_limits.rs` opens the pools it checks with `connect_pool`.
- The number of page body jobs is limited for the whole process, so the tests that take every job are alone in `tests/page_body_job_limit.rs`.
- Saves that share rows are tested running at the same moment, so a change to the lock order shows up as a deadlock in the tests.

```bash
cargo test -p postgres_db
cargo test -p postgres_db --test provider_page
cargo test -p postgres_db --test outbox
cargo clippy -p postgres_db --all-targets -- -D warnings
cargo sqlx prepare --workspace -- --all-targets
```

See [the crates README](../README.md) for the setup and the checks every crate shares.
