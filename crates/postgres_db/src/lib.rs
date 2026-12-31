//! PostgreSQL schema, queries and write rules of the Echora catalogue.
//!
//! Callers connect with [`connect_pool`], apply the schema with [`run_migrations`], and pass
//! the [`sqlx::PgPool`] to one function per use case, such as [`save_anime`]. They get typed
//! records back and never see SQL. The crate also keeps these rules:
//!
//! - **Transactions.** Each write is one transaction, and each read of an entity sees one
//!   snapshot.
//! - **Locking.** Every write takes its advisory and row locks in one fixed order, so writes
//!   running at once wait for each other and never deadlock.
//! - **Versions.** A save names the version it loaded and fails when another save came first.
//!   A save that changes nothing raises no version.
//! - **Outbox.** A change and the event that reports it commit together. The caller's
//!   [`EventEncoder`] turns each event into its subject and message. An [`OutboxListener`]
//!   reports new events to a relay, which claims them with [`claim_outbox_rows`] and publishes
//!   them.
//! - **Page ownership.** Fetched provider pages are stored as received, each work page belongs
//!   to at most one work, and moving a page notifies every entity built from it.
//! - **Refresh scheduling.** The crate records when each entity is due and lists what is.

mod advisory_locks;
mod anime;
mod anime_details;
mod anime_links;
mod anime_reads;
mod anime_relation_type;
mod anime_relations;
mod anime_schedule_and_stats;
mod approval;
mod character;
mod character_reads;
mod defined_term;
mod episode;
mod episode_airing;
mod episode_reads;
mod episode_sync;
mod episode_sync_writes;
mod error;
mod graph_projection;
mod outbox;
mod provider_page;
mod scheduling;
// Lets the encoder the unit and integration tests share name this crate the same way in both.
#[cfg(test)]
extern crate self as postgres_db;
#[cfg(test)]
#[path = "../tests/support/event_encoder.rs"]
mod test_event_encoder;

use std::time::Duration;

use chrono::{DateTime, Utc};
use sqlx::migrate::Migrator;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;

#[doc(inline)]
pub use anime::{
    FieldCorrectionRecord, LoadAnimeOutcome, LoadedSourcePage, SaveAnimeInput, SaveAnimeOutcome,
    load_anime, save_anime,
};
#[doc(inline)]
pub use anime_details::{AnimeDetailsInput, AnimeImage, AnimeTheme, AnimeTitle};
#[doc(inline)]
pub use anime_links::{
    AnimeSourcePageRecord, DeleteAnimeInput, DeleteAnimeOutcome, NewAnimeInput, PageMoveInput,
    PageOwnerRecord, PageRenameInput, create_anime, delete_anime, find_entities_by_pages,
    list_anime_source_pages, relink_pages,
};
#[doc(inline)]
pub use anime_reads::{
    RelatedAnimeSummary, VisibleAnimeRecord, VisibleAnimeRelation, read_visible_anime,
};
#[cfg(feature = "test-util")]
#[doc(inline)]
pub use anime_relations::link_anime_source_page;
#[doc(inline)]
pub use anime_relations::{
    AnimeCompany, AnimeRelationInput, AnimeRelationsAndGraphInput, AnimeSourceMaterial,
    CompanyXref, SourceMaterialXref,
};
#[doc(inline)]
pub use anime_schedule_and_stats::{
    AnimeBroadcast, AnimeContextualRank, AnimeExternalSource, AnimeHiatus,
    AnimeScheduleAndStatsInput, AnimeStatistics, AnimeStreamingSource, AnimeThemeSong,
    AnimeTrailer, EpisodeRange,
};
#[doc(inline)]
pub use approval::{ApprovalDecision, DecideApprovalInput, DecideApprovalOutcome, decide_approval};
#[cfg(feature = "test-util")]
#[doc(inline)]
pub use character::list_character_anime;
#[doc(inline)]
pub use character::{
    CharacterAnime, CharacterAppearanceInput, CharacterMangaographyInput, LoadCharacterOutcome,
    MangaographyPage, SaveCharacterInput, SaveCharacterOutcome, load_character, save_character,
};
#[doc(inline)]
pub use character_reads::{VisibleCharacterRecord, VisibleOgraphyEntry, read_visible_character};
#[doc(inline)]
pub use defined_term::DefinedTerm;
#[cfg(feature = "test-util")]
#[doc(inline)]
pub use episode::delete_episode;
#[doc(inline)]
pub use episode::{
    EpisodeCharacterInput, EpisodeListEntry, EpisodeReference, EpisodeStreaming, EpisodeTitle,
    LoadEpisodeOutcome, MarkEpisodeAiredOutcome, SaveEpisodeInput, SaveEpisodeOutcome,
    load_episode, mark_episode_aired, save_episode,
};
#[doc(inline)]
pub use episode_airing::{
    EpisodeAiringRecord, UpcomingEpisodeRecord, list_upcoming_episodes, read_episode_airing,
};
#[doc(inline)]
pub use episode_reads::{
    VisibleEpisodeCharacter, VisibleEpisodeRecord, list_visible_episodes, read_visible_episode,
};
#[doc(inline)]
pub use error::Error;
#[doc(inline)]
pub use outbox::{
    ClaimedOutboxRow, EncodedEvent, EventEncoder, OutboxEvent, OutboxListener, ParkedOutboxRow,
    claim_outbox_rows, mark_outbox_rows_published, record_outbox_publish_failures,
    release_outbox_claims,
};
#[cfg(feature = "test-util")]
#[doc(inline)]
pub use outbox::{OutboxRowState, insert_test_outbox_row, read_outbox_row_state};
#[doc(inline)]
pub use provider_page::{
    FetchOutcome, MAX_PAGE_BODY_BYTES, PageObservation, PageResponse, PageSource,
    record_page_observation,
};
#[cfg(feature = "test-util")]
#[doc(inline)]
pub use provider_page::{compress_page_body, hold_page_body_jobs};
#[doc(inline)]
pub use scheduling::{
    DueCursor, DueEntitiesQuery, DueEntityRecord, DuePageRecord, EntityPageRecord,
    EntityVersionRecord, RefreshOutcome, RefreshStateRecord, list_due_entities, list_due_pages,
    list_entity_versions, list_requested_merges, load_refresh_state, record_refresh,
};

/// Embeds the `migrations/` folder at build time, so the binary carries its own schema.
static MIGRATOR: Migrator = sqlx::migrate!("./migrations");

/// Longest a statement waits for a lock before PostgreSQL cancels it.
///
/// Saves hold their locks for well under a second, so a wait this long means the lock's holder
/// is stuck. It is shorter than [`STATEMENT_TIMEOUT`], so a blocked statement fails with
/// PostgreSQL's lock error, which names the cause.
pub const LOCK_TIMEOUT: Duration = Duration::from_secs(5);

/// Longest a statement runs, lock waits included, before PostgreSQL cancels it.
///
/// Every statement of the largest work's save finishes far below it. A lower value could refuse
/// a large save on a busy server, and a higher one keeps a connection busy for longer. The
/// gRPC server's request timeout must stay above it.
pub const STATEMENT_TIMEOUT: Duration = Duration::from_secs(10);

/// Longest a caller waits for a free connection of a pool.
///
/// A pool that is still full after this long is held by slow or blocked statements, so the
/// caller fails early and tries again later. A connection wait and a full
/// [`STATEMENT_TIMEOUT`] still fit in the gRPC server's request timeout.
pub const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(5);

const _: () = assert!(
    LOCK_TIMEOUT.as_millis() > 0,
    "LOCK_TIMEOUT must be at least 1 ms, since PostgreSQL reads 0 as no limit"
);
const _: () = assert!(
    LOCK_TIMEOUT.as_millis() < STATEMENT_TIMEOUT.as_millis(),
    "LOCK_TIMEOUT must be shorter than STATEMENT_TIMEOUT, or a blocked statement never fails with the lock error"
);
const _: () = assert!(
    !ACQUIRE_TIMEOUT.is_zero(),
    "ACQUIRE_TIMEOUT must be above 0, or no caller ever gets a connection"
);

/// Connects a pool of at most `max_connections` to `database_url`, with every wait limited.
///
/// Each connection has [`LOCK_TIMEOUT`] and [`STATEMENT_TIMEOUT`] set on its session, and
/// waiting for a free one ends after [`ACQUIRE_TIMEOUT`]. A canceled statement returns its
/// error to the caller, and its connection can be used again.
///
/// # Examples
///
/// ```no_run
/// # async fn example() -> Result<(), postgres_db::Error> {
/// let pool = postgres_db::connect_pool("postgres://localhost/echora", 5).await?;
/// assert_eq!(pool.options().get_max_connections(), 5);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an error when `database_url` is invalid or the database cannot be reached
/// within [`ACQUIRE_TIMEOUT`].
pub async fn connect_pool(database_url: &str, max_connections: u32) -> Result<PgPool, Error> {
    // PostgreSQL reads both settings as milliseconds when they carry no unit.
    let connect_options = database_url.parse::<PgConnectOptions>()?.options([
        ("lock_timeout", LOCK_TIMEOUT.as_millis()),
        ("statement_timeout", STATEMENT_TIMEOUT.as_millis()),
    ]);
    let pool = PgPoolOptions::new()
        .max_connections(max_connections)
        .acquire_timeout(ACQUIRE_TIMEOUT)
        .connect_with(connect_options)
        .await?;
    Ok(pool)
}

/// Applies all embedded `sqlx` migrations to the database at `database_url`.
///
/// Migrations already applied are skipped, so this is safe to run at every start. They run on a
/// connection of their own with the lock and statement limits turned off, since building an
/// index can take minutes, and a second service starting at the same time waits here for the
/// first. Limits set for the role, the database or in `database_url` are turned off too. A
/// database that is still starting is retried for `sqlx`'s default of 30 seconds.
///
/// # Examples
///
/// ```no_run
/// # async fn example() -> Result<(), postgres_db::Error> {
/// let database_url = "postgres://localhost/echora";
/// postgres_db::run_migrations(database_url).await?;
/// let pool = postgres_db::connect_pool(database_url, 5).await?;
/// let has_schema: bool =
///     sqlx::query_scalar("SELECT to_regclass('anime_source') IS NOT NULL")
///         .fetch_one(&pool)
///         .await?;
/// assert!(has_schema, "every table exists once the migrations ran");
///
/// // A second run finds every migration applied and changes nothing.
/// postgres_db::run_migrations(database_url).await?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an error when `database_url` is invalid, the database cannot be reached, applying
/// any migration fails, or recorded checksums diverge from the database history.
pub async fn run_migrations(database_url: &str) -> Result<(), Error> {
    // PostgreSQL reads 0 as no limit, and a session's own setting wins over every default.
    let connect_options = database_url
        .parse::<PgConnectOptions>()?
        .options([("lock_timeout", 0), ("statement_timeout", 0)]);
    // A pool rather than a bare connection, since only a pool retries a database still starting.
    let migration_pool = PgPoolOptions::new()
        .max_connections(1)
        .connect_with(connect_options)
        .await?;
    let migration_outcome = MIGRATOR.run(&migration_pool).await;
    migration_pool.close().await;
    migration_outcome?;
    tracing::event!(
        name: "postgres_db.migrations.applied",
        Level::INFO,
        "applied embedded PostgreSQL migrations",
    );
    Ok(())
}

/// Begins a read-only transaction that sees one consistent snapshot of the database.
///
/// Every query in the transaction sees the same committed state, so a read made of several
/// queries never mixes an entity's row with child rows from a later save.
///
/// # Errors
///
/// Returns a database error when no connection can be acquired or the transaction cannot begin.
pub(crate) async fn begin_snapshot_transaction(
    pool: &PgPool,
) -> Result<Transaction<'static, Postgres>, Error> {
    Ok(pool
        .begin_with("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        .await?)
}

/// Reads the start time of `tx`, which PostgreSQL's `now()` returns throughout it.
///
/// Every timestamp one write sets comes from this clock, so the rows and events of
/// one save agree with each other and with `now()` defaults, whichever replica wrote them.
///
/// # Errors
///
/// Returns a database error when the query fails.
pub(crate) async fn read_transaction_time(
    tx: &mut Transaction<'_, Postgres>,
) -> Result<DateTime<Utc>, Error> {
    let transaction_time = sqlx::query_scalar!(r#"SELECT now() AS "transaction_time!""#)
        .fetch_one(&mut **tx)
        .await?;
    Ok(transaction_time)
}
