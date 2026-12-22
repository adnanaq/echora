//! PostgreSQL connection pool and `sqlx` schema migrations for Echora.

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
mod lookup_text;
mod outbox;
mod provider_page;
mod scheduling;

#[doc(inline)]
pub use anime::{
    FieldCorrectionRecord, LoadAnimeOutcome, LoadedSourcePage, SaveAnimeInput, SaveAnimeOutcome,
    load_anime, save_anime, to_proto_timestamp,
};
#[doc(inline)]
pub use anime_details::{AnimeDetailsInput, AnimeImageInput, AnimeThemeInput, AnimeTitleInput};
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
#[doc(inline)]
pub use anime_relations::{
    AnimeCompanyInput, AnimeRelationInput, AnimeRelationsAndGraphInput, AnimeSourceMaterialInput,
    CompanyXrefInput, SourceMaterialXrefInput, link_anime_source_page,
};
#[doc(inline)]
pub use anime_schedule_and_stats::{
    AnimeBroadcastInput, AnimeContextualRankInput, AnimeExternalSourceInput, AnimeHiatusInput,
    AnimeScheduleAndStatsInput, AnimeStatisticsInput, AnimeStreamingSourceInput,
    AnimeThemeSongInput, AnimeTrailerInput, EpisodeRangeInput,
};
#[doc(inline)]
pub use approval::{ApprovalDecision, DecideApprovalInput, DecideApprovalOutcome, decide_approval};
#[doc(inline)]
pub use character::{
    CharacterAnime, CharacterAppearanceInput, CharacterMangaographyInput, LoadCharacterOutcome,
    SaveCharacterInput, SaveCharacterOutcome, list_character_anime, load_character, save_character,
};
#[doc(inline)]
pub use character_reads::{VisibleCharacterRecord, VisibleOgraphyEntry, read_visible_character};
use chrono::{DateTime, Utc};
#[doc(inline)]
pub use defined_term::DefinedTermInput;
#[doc(inline)]
pub use episode::{
    EpisodeCharacterInput, EpisodeListEntry, EpisodeReference, EpisodeStreamingInput,
    EpisodeTitleInput, LoadEpisodeOutcome, MarkEpisodeAiredOutcome, SaveEpisodeInput,
    SaveEpisodeOutcome, delete_episode, load_episode, mark_episode_aired, save_episode,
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
pub use lookup_text::LookupText;
#[doc(inline)]
pub use outbox::{
    ClaimedOutboxRow, ParkedOutboxRow, claim_outbox_rows, mark_outbox_rows_published,
    record_outbox_publish_failures, release_outbox_claims,
};
#[cfg(feature = "test-util")]
#[doc(inline)]
pub use outbox::{OutboxRowState, insert_test_outbox_row, read_outbox_row_state};
#[doc(inline)]
pub use provider_page::{
    FetchOutcome, PageObservation, PageResponse, PageSource, compute_responses_hash,
    encode_page_key_proto, record_page_observation,
};
#[doc(inline)]
pub use scheduling::{
    DueCursor, DueEntitiesQuery, DueEntityRecord, DuePageRecord, EntityPageRecord,
    EntityVersionRecord, RefreshOutcome, RefreshStateRecord, list_due_entities, list_due_pages,
    list_entity_versions, list_requested_merges, load_refresh_state, record_refresh,
};
use sqlx::migrate::Migrator;
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;

/// Embeds the `migrations/` folder at build time, so the binary carries its own schema.
static MIGRATOR: Migrator = sqlx::migrate!("./migrations");

/// Connects a PostgreSQL connection pool using `database_url` and `max_connections`.
///
/// # Examples
///
/// ```no_run
/// # async fn example() -> Result<(), postgres_db::Error> {
/// let pool = postgres_db::connect_pool("postgres://localhost/echora", 5).await?;
/// assert_eq!(pool.options().get_max_connections(), 5);
/// postgres_db::run_migrations(&pool).await?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an error when `database_url` is invalid or the database cannot be
/// reached.
pub async fn connect_pool(database_url: &str, max_connections: u32) -> Result<PgPool, Error> {
    let pool = PgPoolOptions::new()
        .max_connections(max_connections)
        .connect(database_url)
        .await?;
    Ok(pool)
}

/// Applies all embedded `sqlx` migrations to `pool`.
///
/// Migrations already applied are skipped, so this is safe to run at every start.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// postgres_db::run_migrations(pool).await?;
/// let has_schema: bool =
///     sqlx::query_scalar("SELECT to_regclass('anime_source') IS NOT NULL")
///         .fetch_one(pool)
///         .await?;
/// assert!(has_schema, "every table exists once the migrations ran");
///
/// // A second run finds every migration applied and changes nothing.
/// postgres_db::run_migrations(pool).await?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an error when applying any migration fails or recorded checksums
/// diverge from the database history.
pub async fn run_migrations(pool: &PgPool) -> Result<(), Error> {
    MIGRATOR.run(pool).await?;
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
pub(crate) async fn begin_read_snapshot(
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
