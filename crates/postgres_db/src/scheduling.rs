//! Scheduling queries: due entities, linked pages, refresh outcomes and upcoming episodes.
//!
//! The Update Service finds its work through these queries:
//!
//! - the daily sweep pages [`list_due_entities`] for each entity type from a fixed cutoff, and
//!   reads [`list_requested_merges`] first;
//! - a refresh starts with [`load_refresh_state`] and ends with [`record_refresh`];
//! - episode tracking reads [`crate::list_upcoming_episodes`] and [`crate::read_episode_airing`],
//!   and the budgeted fetcher [`list_due_pages`];
//! - the vector service's comparison job pages [`list_entity_versions`].
//!
//! The due queries, [`load_refresh_state`] and [`list_requested_merges`] read the tables, since
//! an entity that was never merged is due. The other reads go through the `*_visible` views,
//! which hold only merged, undeleted rows.
//!
//! Every paged list takes a `page_size` from 1 to [`MAX_PAGE_SIZE`].

use chrono::{DateTime, Duration, Utc};
use echora_domain::{
    EntityType, MAX_ON_DEMAND_REFRESH_AGE_YEARS, MAX_PAGE_SIZE, PageKey, Provider,
};
use sqlx::PgPool;
use sqlx::postgres::types::PgInterval;
use uuid::Uuid;

use crate::error::ErrorKind;
use crate::{Error, begin_snapshot_transaction};

/// Longest wait, in hours, before a failed page or a failed refresh is tried again.
///
/// One week, so a page or entity that keeps failing is retried weekly instead of on every
/// sweep. The plan sets this limit for both the page retry and the refresh backoff.
const MAX_BACKOFF_HOURS: i32 = 168;

/// Largest exponent used in the `2^failures` backoff before the week limit applies.
///
/// `2^10` hours already passes [`MAX_BACKOFF_HOURS`], so a larger failure count changes
/// nothing, and capping the exponent keeps `power(2, failures)` inside a 32-bit integer.
const MAX_BACKOFF_EXPONENT: i32 = 10;

/// How a refresh ended, passed to [`record_refresh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshOutcome {
    /// Every page was fetched or was not due, whether or not the merge changed anything.
    Succeeded,
    /// The merge ran, but some pages failed every fetch attempt.
    PagesFailed,
    /// The merge or the save failed.
    Failed,
}

/// Where a refresh of an entity starts: its linked pages and stored merge version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshStateRecord {
    /// Linked provider pages with their last fetch state.
    pub pages: Vec<EntityPageRecord>,
    /// Merge code version that last saved the entity, or `None` when never merged.
    pub merge_version: Option<i32>,
    /// The entity's version when the state was loaded.
    ///
    /// Every write that requests a merge raises it, so [`record_refresh`] can tell whether a
    /// merge request arrived after the refresh loaded the entity.
    pub version: i64,
    /// Whether the database holds a merge request, which the refresh then serves by merging.
    pub is_merge_requested: bool,
}

/// A provider page linked to an entity, with its last fetch state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityPageRecord {
    /// The page's provider, entity type and address.
    pub page_key: PageKey,
    /// Whether the page is a partial source, linked for reference and never merged.
    pub is_partial_source: bool,
    /// When the page was last fetched, or `None` when it never was.
    pub fetched_at: Option<DateTime<Utc>>,
    /// Whether the page was confirmed dead.
    pub is_dead: bool,
    /// When the last failed fetch happened, or `None` after a successful fetch.
    pub fetch_failed_at: Option<DateTime<Utc>>,
    /// Failed fetches since the last successful one.
    pub fetch_failures: i32,
    /// When the provider last answered that the page does not exist, or `None` when it never did
    /// or a later fetch found the page.
    pub missing_last_at: Option<DateTime<Utc>>,
}

/// Parameters of one page of a due query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DueEntitiesQuery {
    /// The sweep's fixed cutoff, compared with `next_refresh_at`.
    pub due_before: DateTime<Utc>,
    /// Entities first aired more than this many years ago refresh only when opened.
    pub on_demand_refresh_age_years: i32,
    /// Most rows to return, from 1 to [`MAX_PAGE_SIZE`].
    pub page_size: i32,
    /// The previous page's last row, or `None` for the first page.
    pub previous_page_cursor: Option<DueCursor>,
    /// The current merge code version; entities merged by older code are always due.
    pub merge_version: i32,
}

/// The last row of a due page, where the next page starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DueCursor {
    /// The row's `next_refresh_at`, or `None` when it was due now.
    pub next_refresh_at: Option<DateTime<Utc>>,
    /// The row's entity ID.
    pub entity_id: Uuid,
}

/// A due entity and its keyset cursor value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DueEntityRecord {
    /// The entity's ID.
    pub entity_id: Uuid,
    /// When the entity is next due, or `None` when it is due now.
    pub next_refresh_at: Option<DateTime<Utc>>,
}

/// A visible entity's ID and version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntityVersionRecord {
    /// The entity's ID.
    pub entity_id: Uuid,
    /// The entity's version.
    pub version: i64,
}

/// A provider's due source page and the work it is merged into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuePageRecord {
    /// The page's provider, entity type and address.
    pub page_key: PageKey,
    /// The work whose merge reads the page.
    pub anime_id: Uuid,
}

/// Loads where a refresh of an entity starts: its linked pages and stored merge version.
///
/// The pages come with their last fetch state, which decides what the refresh fetches, and an
/// older merge version makes the refresh merge even when nothing is fetched. Reads the link
/// tables, not the visible views, so an entity that was never merged can be
/// refreshed. The entity check and the page rows come from one read-only snapshot, so an
/// entity deleted between them is not reported as present with no pages. A work lists its
/// source pages first, then its partial-source pages; episodes and characters have source
/// pages only. Each group is ordered by provider and address.
///
/// # Examples
///
/// ```no_run
/// # use uuid::Uuid;
/// # async fn example(pool: &sqlx::PgPool, anime_id: Uuid) -> Result<(), postgres_db::Error> {
/// let refresh_state =
///     postgres_db::load_refresh_state(pool, echora_domain::EntityType::Anime, anime_id).await?;
/// let due_pages = refresh_state
///     .pages
///     .iter()
///     .filter(|page| !page.is_partial_source && !page.is_dead);
/// assert!(due_pages.count() <= refresh_state.pages.len());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_not_found`] when the entity does not exist or is deleted, a corrupt-data
/// error when a stored provider or entity type is unknown, or a database error when a query
/// fails.
pub async fn load_refresh_state(
    pool: &PgPool,
    entity_type: EntityType,
    entity_id: Uuid,
) -> Result<RefreshStateRecord, Error> {
    let mut tx = begin_snapshot_transaction(pool).await?;
    let entity_row = sqlx::query!(
        r#"
        SELECT merge_version,
               version AS "version!",
               merge_requested_at IS NOT NULL AS "is_merge_requested!"
        FROM anime
        WHERE $2 = 'anime' AND id = $1 AND deleted_at IS NULL
        UNION ALL
        SELECT merge_version, version, merge_requested_at IS NOT NULL
        FROM episode
        WHERE $2 = 'episode' AND id = $1 AND deleted_at IS NULL
        UNION ALL
        SELECT merge_version, version, merge_requested_at IS NOT NULL
        FROM character
        WHERE $2 = 'character' AND id = $1 AND deleted_at IS NULL
        "#,
        entity_id,
        entity_type.as_str()
    )
    .fetch_optional(&mut *tx)
    .await?;
    let Some(entity_row) = entity_row else {
        return Err(Error::new(ErrorKind::NotFound(None)));
    };

    let page_rows = sqlx::query!(
        r#"
        SELECT page.provider AS "provider!: Provider",
               page.entity_type AS "entity_type!: EntityType",
               page.address AS "address!",
               link.is_partial_source AS "is_partial_source!",
               page.fetched_at,
               page.is_dead,
               page.fetch_failed_at,
               page.fetch_failures,
               page.missing_last_at
        FROM (
            SELECT provider, entity_type, address, false AS is_partial_source
            FROM anime_source WHERE $2 = 'anime' AND anime_id = $1
            UNION ALL
            SELECT provider, entity_type, address, true
            FROM anime_partial_source WHERE $2 = 'anime' AND anime_id = $1
            UNION ALL
            SELECT provider, entity_type, address, false
            FROM episode_source WHERE $2 = 'episode' AND episode_id = $1
            UNION ALL
            SELECT provider, entity_type, address, false
            FROM character_source WHERE $2 = 'character' AND character_id = $1
        ) link
        JOIN provider_page page USING (provider, entity_type, address)
        ORDER BY link.is_partial_source, page.provider, page.address
        "#,
        entity_id,
        entity_type.as_str()
    )
    .fetch_all(&mut *tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("provider or entity type of a page of {entity_type} {entity_id}"),
        )
    })?;

    let mut pages = Vec::with_capacity(page_rows.len());
    for page_row in page_rows {
        let Some(page_key) = resolve_listed_page_key(
            page_row.provider,
            page_row.entity_type,
            page_row.address,
            entity_id,
        ) else {
            continue;
        };
        pages.push(EntityPageRecord {
            page_key,
            is_partial_source: page_row.is_partial_source,
            fetched_at: page_row.fetched_at,
            is_dead: page_row.is_dead,
            fetch_failed_at: page_row.fetch_failed_at,
            fetch_failures: page_row.fetch_failures,
            missing_last_at: page_row.missing_last_at,
        });
    }

    Ok(RefreshStateRecord {
        pages,
        merge_version: entity_row.merge_version,
        version: entity_row.version,
        is_merge_requested: entity_row.is_merge_requested,
    })
}

/// Builds the key of a page listed for `entity_id`, or logs a malformed one and returns `None`.
///
/// These lists decide which pages to fetch, and a page without a valid address cannot be
/// fetched. Skipping it lets the other pages be fetched, where an error would stop the whole
/// refresh, or every due page of the provider. The merge does not skip it: loading an entity
/// fails with a corrupt-data error when a page it was built from is malformed.
fn resolve_listed_page_key(
    provider: Provider,
    entity_type: EntityType,
    address: impl Into<String>,
    entity_id: Uuid,
) -> Option<PageKey> {
    PageKey::new(provider, entity_type, address)
        .inspect_err(|err| {
            tracing::event!(
                name: "postgres_db.scheduling.page_key_skipped",
                tracing::Level::WARN,
                entity.id = %entity_id,
                provider = provider.as_str(),
                error.message = %err,
                "skipping malformed page key on {{entity.id}} ({{provider}}): {{error.message}}",
            );
        })
        .ok()
}

/// Records how a refresh ended and sets the entity's `next_refresh_at`.
///
/// Each outcome writes one statement, timed by the transaction's `now()`:
///
/// - `Succeeded` and `PagesFailed`: `refreshed_at = now()`, `refresh_failures = 0`, and
///   `next_refresh_at = now() + refresh_after`.
/// - `Failed`: `refreshed_at = now()`, one more `refresh_failures`, and
///   `next_refresh_at = now() + 2^refresh_failures` hours, at most a week; `refresh_after`
///   and `has_nothing_to_merge` are ignored.
///
/// Every outcome sets `refreshed_version` to `loaded_version`, the entity's version from
/// [`load_refresh_state`], or to the current version when the refresh failed before loading
/// one. Every write that requests a merge raises the version, so [`list_requested_merges`]
/// tells by `version <> refreshed_version` whether a request arrived after the refresh loaded
/// the entity.
///
/// `refresh_after` comes from the refresh workflow, which knows which providers it fetches:
/// `REFRESH_AFTER_DAYS` after a full success, and otherwise the earliest retry or due time
/// among the pages it fetches. Budgeted and fetcher-less pages, which this crate cannot tell
/// apart, therefore never move `next_refresh_at`.
///
/// `has_nothing_to_merge` is set by a refresh that finished with every page it fetches stored
/// but could not merge, such as a work whose only source page belongs to a budgeted provider
/// and was never fetched. Its merge request is cleared when the entity is still at
/// `loaded_version`, since no merge can serve it and the requested-merge pass would otherwise
/// signal it every 15 minutes. A request that arrived during the refresh raised the version and
/// stays.
///
/// # Examples
///
/// ```no_run
/// # use chrono::Duration;
/// # use uuid::Uuid;
/// # async fn example(pool: &sqlx::PgPool, anime_id: Uuid) -> Result<(), postgres_db::Error> {
/// postgres_db::record_refresh(
///     pool,
///     echora_domain::EntityType::Anime,
///     anime_id,
///     postgres_db::RefreshOutcome::Succeeded,
///     Duration::days(7),
///     Some(3),
///     false,
/// )
/// .await?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `refresh_after` is negative, [`Error::is_not_found`]
/// when the entity does not exist or is deleted, or a database error when the update fails.
pub async fn record_refresh(
    pool: &PgPool,
    entity_type: EntityType,
    entity_id: Uuid,
    outcome: RefreshOutcome,
    refresh_after: Duration,
    loaded_version: Option<i64>,
    has_nothing_to_merge: bool,
) -> Result<(), Error> {
    let refresh_interval = build_refresh_interval(refresh_after)?;

    let rows_affected = match outcome {
        RefreshOutcome::Succeeded | RefreshOutcome::PagesFailed => {
            record_finished_refresh(
                pool,
                entity_type,
                entity_id,
                refresh_interval,
                loaded_version,
                has_nothing_to_merge,
            )
            .await?
        }
        RefreshOutcome::Failed => {
            record_failed_refresh(pool, entity_type, entity_id, loaded_version).await?
        }
    };

    if rows_affected == 0 {
        return Err(Error::new(ErrorKind::NotFound(None)));
    }
    Ok(())
}

/// Converts `refresh_after` to a PostgreSQL interval.
///
/// # Errors
///
/// Returns an invalid-argument error when `refresh_after` is negative or does not fit
/// PostgreSQL's microsecond intervals.
fn build_refresh_interval(refresh_after: Duration) -> Result<PgInterval, Error> {
    if refresh_after < Duration::zero() {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "refresh_after must not be negative, got {refresh_after}"
        ))));
    }
    PgInterval::try_from(refresh_after).map_err(|conversion_error| {
        Error::new(ErrorKind::InvalidArgument(format!(
            "refresh_after {refresh_after} is not a PostgreSQL interval: {conversion_error}"
        )))
    })
}

/// Writes a refresh that finished, with or without failed pages, and returns the rows updated.
///
/// Records `loaded_version`, and clears the merge request of a refresh with nothing to merge
/// when the entity is still at it; see [`record_refresh`].
async fn record_finished_refresh(
    pool: &PgPool,
    entity_type: EntityType,
    entity_id: Uuid,
    refresh_interval: PgInterval,
    loaded_version: Option<i64>,
    has_nothing_to_merge: bool,
) -> Result<u64, Error> {
    let update_outcome = match entity_type {
        EntityType::Anime => {
            sqlx::query!(
                r#"
                UPDATE anime
                SET refreshed_at = now(),
                    refresh_failures = 0,
                    next_refresh_at = now() + $2,
                    refreshed_version = coalesce($3, version),
                    merge_requested_at = CASE
                        WHEN $4 AND version = $3 THEN NULL
                        ELSE merge_requested_at
                    END
                WHERE id = $1 AND deleted_at IS NULL
                "#,
                entity_id,
                refresh_interval,
                loaded_version,
                has_nothing_to_merge,
            )
            .execute(pool)
            .await?
        }
        EntityType::Episode => {
            sqlx::query!(
                r#"
                UPDATE episode
                SET refreshed_at = now(),
                    refresh_failures = 0,
                    next_refresh_at = now() + $2,
                    refreshed_version = coalesce($3, version),
                    merge_requested_at = CASE
                        WHEN $4 AND version = $3 THEN NULL
                        ELSE merge_requested_at
                    END
                WHERE id = $1 AND deleted_at IS NULL
                "#,
                entity_id,
                refresh_interval,
                loaded_version,
                has_nothing_to_merge,
            )
            .execute(pool)
            .await?
        }
        EntityType::Character => {
            sqlx::query!(
                r#"
                UPDATE character
                SET refreshed_at = now(),
                    refresh_failures = 0,
                    next_refresh_at = now() + $2,
                    refreshed_version = coalesce($3, version),
                    merge_requested_at = CASE
                        WHEN $4 AND version = $3 THEN NULL
                        ELSE merge_requested_at
                    END
                WHERE id = $1 AND deleted_at IS NULL
                "#,
                entity_id,
                refresh_interval,
                loaded_version,
                has_nothing_to_merge,
            )
            .execute(pool)
            .await?
        }
    };
    Ok(update_outcome.rows_affected())
}

/// Writes a failed refresh with its exponential backoff and returns the rows updated.
///
/// Records `loaded_version`, or the current version when the refresh failed before loading
/// one, so the requested-merge pass waits for the backoff; see [`record_refresh`].
async fn record_failed_refresh(
    pool: &PgPool,
    entity_type: EntityType,
    entity_id: Uuid,
    loaded_version: Option<i64>,
) -> Result<u64, Error> {
    let update_outcome = match entity_type {
        EntityType::Anime => {
            sqlx::query!(
                r#"
                UPDATE anime
                SET refreshed_at = now(),
                    refresh_failures = refresh_failures + 1,
                    next_refresh_at = now() + make_interval(
                        hours => least(power(2, least(refresh_failures + 1, $2))::int, $3)),
                    refreshed_version = coalesce($4, version)
                WHERE id = $1 AND deleted_at IS NULL
                "#,
                entity_id,
                MAX_BACKOFF_EXPONENT,
                MAX_BACKOFF_HOURS,
                loaded_version
            )
            .execute(pool)
            .await?
        }
        EntityType::Episode => {
            sqlx::query!(
                r#"
                UPDATE episode
                SET refreshed_at = now(),
                    refresh_failures = refresh_failures + 1,
                    next_refresh_at = now() + make_interval(
                        hours => least(power(2, least(refresh_failures + 1, $2))::int, $3)),
                    refreshed_version = coalesce($4, version)
                WHERE id = $1 AND deleted_at IS NULL
                "#,
                entity_id,
                MAX_BACKOFF_EXPONENT,
                MAX_BACKOFF_HOURS,
                loaded_version
            )
            .execute(pool)
            .await?
        }
        EntityType::Character => {
            sqlx::query!(
                r#"
                UPDATE character
                SET refreshed_at = now(),
                    refresh_failures = refresh_failures + 1,
                    next_refresh_at = now() + make_interval(
                        hours => least(power(2, least(refresh_failures + 1, $2))::int, $3)),
                    refreshed_version = coalesce($4, version)
                WHERE id = $1 AND deleted_at IS NULL
                "#,
                entity_id,
                MAX_BACKOFF_EXPONENT,
                MAX_BACKOFF_HOURS,
                loaded_version
            )
            .execute(pool)
            .await?
        }
    };
    Ok(update_outcome.rows_affected())
}

/// Refuses a `page_size` (or `limit`) named `field_name` outside 1 to [`MAX_PAGE_SIZE`].
fn validate_page_size(field_name: &str, page_size: i32) -> Result<(), Error> {
    if (1..=i32::from(MAX_PAGE_SIZE)).contains(&page_size) {
        Ok(())
    } else {
        Err(Error::new(ErrorKind::InvalidArgument(format!(
            "{field_name} must be between 1 and {MAX_PAGE_SIZE}"
        ))))
    }
}

/// Checks the parameters every due query shares.
fn validate_due_query(query: &DueEntitiesQuery) -> Result<(), Error> {
    validate_page_size("page_size", query.page_size)?;
    if !(0..=i32::from(MAX_ON_DEMAND_REFRESH_AGE_YEARS))
        .contains(&query.on_demand_refresh_age_years)
    {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "on_demand_refresh_age_years must be between 0 and {MAX_ON_DEMAND_REFRESH_AGE_YEARS}"
        ))));
    }
    Ok(())
}

/// Lists one entity type's entities due for refresh, paged by `(next_refresh_at, id)`.
///
/// Each type has its own rule for what is due, and every type pages from the fixed cutoff
/// `due_before`. An entity with no `next_refresh_at` is due now, sorts first, and is passed on as
/// a cursor with no time. Deleted entities are left out.
///
/// An entity merged by merge code older than `merge_version`, or never merged, is also due
/// whatever its age, status or `next_refresh_at`, so a mapping fix reaches every entity. Three
/// limits keep such an entity from being refreshed again and again:
///
/// - Once per sweep. Its last refresh, finished or failed, must be before `due_before`, so a
///   refresh the sweep started moves it out of the sweep's later pages.
/// - Failure backoff. After failed refreshes it waits for its `next_refresh_at`.
/// - Something to merge. Once refreshed, a work or character is due this way only while it
///   has a fetched source page, since its refresh cannot merge without one. A work whose only
///   source page belongs to a budgeted provider is not refreshed daily; its due time applies.
///   An episode always merges.
///
/// - **Works** are due when their `next_refresh_at` is before `due_before` and they are
///   ongoing, upcoming, or not older than `on_demand_refresh_age_years`.
/// - **Episodes** are due the same way, and only those of ongoing and upcoming works whose
///   `aired_at` is unset or at or before `due_before`. Future-dated episodes are owned by
///   episode tracking instead of the weekly sweep. Those of finished works refresh when opened
///   or when their work's save changes them.
/// - **Characters** are due through any undeleted ongoing or upcoming work listed in their
///   `character_animeography` pages. A character with no such work is left out.
///
/// # Examples
///
/// ```no_run
/// # use chrono::Utc;
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// use echora_domain::EntityType;
/// use postgres_db::{DueCursor, DueEntitiesQuery, list_due_entities};
///
/// let query = DueEntitiesQuery {
///     due_before: Utc::now(),
///     on_demand_refresh_age_years: 30,
///     page_size: 100,
///     previous_page_cursor: None,
///     merge_version: 1,
/// };
/// let first_page = list_due_entities(pool, EntityType::Anime, &query).await?;
/// if let Some(last_row) = first_page.last() {
///     let next_query = DueEntitiesQuery {
///         previous_page_cursor: Some(DueCursor {
///             next_refresh_at: last_row.next_refresh_at,
///             entity_id: last_row.entity_id,
///         }),
///         ..query
///     };
///     let next_page = list_due_entities(pool, EntityType::Anime, &next_query).await?;
///     assert!(next_page.iter().all(|row| row.entity_id != last_row.entity_id));
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `page_size` is outside 1 to [`MAX_PAGE_SIZE`] or
/// `on_demand_refresh_age_years` is outside 0 to [`MAX_ON_DEMAND_REFRESH_AGE_YEARS`], or a
/// database error when the query fails.
pub async fn list_due_entities(
    pool: &PgPool,
    entity_type: EntityType,
    query: &DueEntitiesQuery,
) -> Result<Vec<DueEntityRecord>, Error> {
    validate_due_query(query)?;
    match entity_type {
        EntityType::Anime => list_due_anime(pool, query).await,
        EntityType::Episode => list_due_episodes(pool, query).await,
        EntityType::Character => list_due_characters(pool, query).await,
    }
}

/// Lists due works; see [`list_due_entities`] for the rule.
async fn list_due_anime(
    pool: &PgPool,
    query: &DueEntitiesQuery,
) -> Result<Vec<DueEntityRecord>, Error> {
    let due_records = sqlx::query_as!(
        DueEntityRecord,
        r#"
        SELECT id AS entity_id, next_refresh_at
        FROM anime
        WHERE deleted_at IS NULL
          AND (
                (coalesce(next_refresh_at, '-infinity'::timestamptz) < $1
                 AND (status IN ('ONGOING', 'UPCOMING')
                      OR year IS NULL
                      OR year > extract(year FROM now())::int - $2))
             OR (coalesce(merge_version, 0) < $6
                 AND coalesce(refreshed_at, '-infinity'::timestamptz) < $1
                 AND (refresh_failures = 0 OR coalesce(next_refresh_at, '-infinity'::timestamptz) < $1)
                 AND (refreshed_at IS NULL
                      OR EXISTS (
                          SELECT 1
                          FROM anime_source link
                          JOIN provider_page page USING (provider, entity_type, address)
                          WHERE link.anime_id = anime.id
                            AND NOT page.is_dead
                            AND page.fetched_at IS NOT NULL
                      )))
          )
          AND (coalesce(next_refresh_at, '-infinity'::timestamptz), id)
              > (coalesce($3, '-infinity'::timestamptz), coalesce($4, '00000000-0000-0000-0000-000000000000'::uuid))
        ORDER BY coalesce(next_refresh_at, '-infinity'::timestamptz), id
        LIMIT $5
        "#,
        query.due_before,
        query.on_demand_refresh_age_years,
        query.previous_page_cursor.and_then(|cursor| cursor.next_refresh_at),
        query.previous_page_cursor.map(|cursor| cursor.entity_id),
        i64::from(query.page_size),
        query.merge_version
    )
    .fetch_all(pool)
    .await?;
    Ok(due_records)
}

/// Lists due episodes; see [`list_due_entities`] for the rule.
async fn list_due_episodes(
    pool: &PgPool,
    query: &DueEntitiesQuery,
) -> Result<Vec<DueEntityRecord>, Error> {
    let due_records = sqlx::query_as!(
        DueEntityRecord,
        r#"
        SELECT episode.id AS entity_id, episode.next_refresh_at
        FROM episode
        JOIN anime ON anime.id = episode.anime_id
        WHERE episode.deleted_at IS NULL
          AND anime.deleted_at IS NULL
          AND (
                (coalesce(episode.next_refresh_at, '-infinity'::timestamptz) < $1
                 AND anime.status IN ('ONGOING', 'UPCOMING')
                 AND (episode.aired_at IS NULL OR episode.aired_at <= $1))
             OR (coalesce(episode.merge_version, 0) < $5
                 AND coalesce(episode.refreshed_at, '-infinity'::timestamptz) < $1
                 AND (episode.refresh_failures = 0
                      OR coalesce(episode.next_refresh_at, '-infinity'::timestamptz) < $1))
          )
          AND (coalesce(episode.next_refresh_at, '-infinity'::timestamptz), episode.id)
              > (coalesce($2, '-infinity'::timestamptz), coalesce($3, '00000000-0000-0000-0000-000000000000'::uuid))
        ORDER BY coalesce(episode.next_refresh_at, '-infinity'::timestamptz), episode.id
        LIMIT $4
        "#,
        query.due_before,
        query.previous_page_cursor.and_then(|cursor| cursor.next_refresh_at),
        query.previous_page_cursor.map(|cursor| cursor.entity_id),
        i64::from(query.page_size),
        query.merge_version
    )
    .fetch_all(pool)
    .await?;
    Ok(due_records)
}

/// Lists due characters; see [`list_due_entities`] for the rule.
async fn list_due_characters(
    pool: &PgPool,
    query: &DueEntitiesQuery,
) -> Result<Vec<DueEntityRecord>, Error> {
    let due_records = sqlx::query_as!(
        DueEntityRecord,
        r#"
        SELECT character.id AS entity_id, character.next_refresh_at
        FROM character
        WHERE character.deleted_at IS NULL
          AND (
                (coalesce(character.next_refresh_at, '-infinity'::timestamptz) < $1
                 AND EXISTS (
                     SELECT 1
                     FROM character_animeography appearance
                     JOIN anime_source work_page
                       ON work_page.provider = appearance.anime_page_provider
                      AND work_page.entity_type = 'anime'
                      AND work_page.address = appearance.anime_page_address
                     JOIN anime ON anime.id = work_page.anime_id
                     WHERE appearance.character_id = character.id
                       AND anime.deleted_at IS NULL
                       AND anime.status IN ('ONGOING', 'UPCOMING')
                 ))
             OR (coalesce(character.merge_version, 0) < $5
                 AND coalesce(character.refreshed_at, '-infinity'::timestamptz) < $1
                 AND (character.refresh_failures = 0
                      OR coalesce(character.next_refresh_at, '-infinity'::timestamptz) < $1)
                 AND (character.refreshed_at IS NULL
                      OR EXISTS (
                          SELECT 1
                          FROM character_source link
                          JOIN provider_page page USING (provider, entity_type, address)
                          WHERE link.character_id = character.id
                            AND NOT page.is_dead
                            AND page.fetched_at IS NOT NULL
                      )))
          )
          AND (coalesce(character.next_refresh_at, '-infinity'::timestamptz), character.id)
              > (coalesce($2, '-infinity'::timestamptz), coalesce($3, '00000000-0000-0000-0000-000000000000'::uuid))
        ORDER BY coalesce(character.next_refresh_at, '-infinity'::timestamptz), character.id
        LIMIT $4
        "#,
        query.due_before,
        query.previous_page_cursor.and_then(|cursor| cursor.next_refresh_at),
        query.previous_page_cursor.map(|cursor| cursor.entity_id),
        i64::from(query.page_size),
        query.merge_version
    )
    .fetch_all(pool)
    .await?;
    Ok(due_records)
}

/// Lists entities whose merge the database requested, oldest request first.
///
/// Returns undeleted entities with `merge_requested_at` set, whatever their age, status or
/// `next_refresh_at`, through each table's partial index on `merge_requested_at`. An entity
/// whose last refresh loaded its current version already saw every open request and kept it,
/// because the refresh failed or a page fetch did, so it waits until its `next_refresh_at`.
/// A page of such entities would otherwise be listed on every pass and hide newer requests.
/// Every write that requests a merge raises the version, so a request that arrived during or
/// after that refresh lists the entity again.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// let anime_ids =
///     postgres_db::list_requested_merges(pool, echora_domain::EntityType::Anime, 100).await?;
/// assert!(anime_ids.len() <= 100);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `limit` is outside 1 to [`MAX_PAGE_SIZE`], or a
/// database error when the query fails.
pub async fn list_requested_merges(
    pool: &PgPool,
    entity_type: EntityType,
    limit: i32,
) -> Result<Vec<Uuid>, Error> {
    validate_page_size("limit", limit)?;
    let entity_ids = sqlx::query_scalar!(
        r#"
        SELECT requested.id AS "id!"
        FROM (
            SELECT id, merge_requested_at FROM anime
            WHERE $1 = 'anime' AND merge_requested_at IS NOT NULL AND deleted_at IS NULL
              AND (refreshed_version IS DISTINCT FROM version
                   OR coalesce(next_refresh_at, '-infinity'::timestamptz) <= now())
            UNION ALL
            SELECT id, merge_requested_at FROM episode
            WHERE $1 = 'episode' AND merge_requested_at IS NOT NULL AND deleted_at IS NULL
              AND (refreshed_version IS DISTINCT FROM version
                   OR coalesce(next_refresh_at, '-infinity'::timestamptz) <= now())
            UNION ALL
            SELECT id, merge_requested_at FROM character
            WHERE $1 = 'character' AND merge_requested_at IS NOT NULL AND deleted_at IS NULL
              AND (refreshed_version IS DISTINCT FROM version
                   OR coalesce(next_refresh_at, '-infinity'::timestamptz) <= now())
        ) requested
        ORDER BY requested.merge_requested_at, requested.id
        LIMIT $2
        "#,
        entity_type.as_str(),
        i64::from(limit)
    )
    .fetch_all(pool)
    .await?;
    Ok(entity_ids)
}

/// Pages one kind's visible entities by ID, with their versions.
///
/// Reads the `*_visible` views, so unmerged and deleted entities are left out. The vector
/// service's comparison job uses it to find points whose version differs.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// let versions =
///     postgres_db::list_entity_versions(pool, echora_domain::EntityType::Anime, 100, None).await?;
/// assert!(versions.windows(2).all(|pair| pair[0].entity_id < pair[1].entity_id));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `page_size` is outside 1 to [`MAX_PAGE_SIZE`], or a
/// database error when the query fails.
pub async fn list_entity_versions(
    pool: &PgPool,
    entity_type: EntityType,
    page_size: i32,
    after_id: Option<Uuid>,
) -> Result<Vec<EntityVersionRecord>, Error> {
    validate_page_size("page_size", page_size)?;
    let versions = sqlx::query_as!(
        EntityVersionRecord,
        r#"
        SELECT visible.id AS "entity_id!", visible.version AS "version!"
        FROM (
            SELECT id, version FROM anime_visible WHERE $1 = 'anime'
            UNION ALL
            SELECT id, version FROM episode_visible WHERE $1 = 'episode'
            UNION ALL
            SELECT id, version FROM character_visible WHERE $1 = 'character'
        ) visible
        WHERE visible.id > coalesce($2, '00000000-0000-0000-0000-000000000000'::uuid)
        ORDER BY visible.id
        LIMIT $3
        "#,
        entity_type.as_str(),
        after_id,
        i64::from(page_size)
    )
    .fetch_all(pool)
    .await?;
    Ok(versions)
}

/// Lists one provider's due source pages, never-fetched first, then oldest fetch.
///
/// The budgeted fetcher reads it for a provider whose daily requests are limited; the service
/// itself does not know which providers are budgeted. Only source pages of undeleted works are
/// listed, since a partial-source page is never merged. Dead pages are left out, as is a page
/// stored, or answered as not found, less than `refresh_after` ago, so neither a small catalogue
/// nor a page the provider no longer has is fetched in a loop. A page whose last fetch failed
/// waits `2^fetch_failures` hours, at most a week, after the failure. A stored page key that is
/// malformed is logged and left out, and the next due page takes its place.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// let due_pages = postgres_db::list_due_pages(
///     pool,
///     echora_domain::Provider::AniDb,
///     chrono::Duration::days(7),
///     50,
/// )
/// .await?;
/// assert!(due_pages.len() <= 50);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `page_size` is outside 1 to [`MAX_PAGE_SIZE`] or
/// `refresh_after` is negative, a corrupt-data error when a stored entity type is unknown, or a
/// database error when the query fails.
pub async fn list_due_pages(
    pool: &PgPool,
    provider: Provider,
    refresh_after: Duration,
    page_size: i32,
) -> Result<Vec<DuePageRecord>, Error> {
    validate_page_size("page_size", page_size)?;
    let refresh_interval = build_refresh_interval(refresh_after)?;

    let mut malformed_addresses: Vec<String> = Vec::new();
    loop {
        let page_rows = sqlx::query!(
            r#"
        SELECT page.provider AS "provider: Provider",
               page.entity_type AS "entity_type: EntityType",
               page.address,
               link.anime_id
        FROM provider_page page
        JOIN anime_source link USING (provider, entity_type, address)
        JOIN anime ON anime.id = link.anime_id
        WHERE page.provider = $1
          AND NOT page.is_dead
          AND anime.deleted_at IS NULL
          AND (page.fetch_failed_at IS NULL
               OR page.fetch_failed_at < now() - make_interval(
                      hours => least(power(2, least(page.fetch_failures, $3))::int, $4)))
          AND (page.fetched_at IS NULL OR page.fetched_at <= now() - $5::interval)
          AND (page.missing_last_at IS NULL OR page.missing_last_at <= now() - $5::interval)
          AND page.address <> ALL($6::text[])
        ORDER BY page.fetched_at NULLS FIRST, page.address
        LIMIT $2
        "#,
            provider.as_str(),
            i64::from(page_size),
            MAX_BACKOFF_EXPONENT,
            MAX_BACKOFF_HOURS,
            refresh_interval,
            &malformed_addresses
        )
        .fetch_all(pool)
        .await
        .map_err(|err| {
            Error::from_typed_query(err, format_args!("entity type of a due {provider} page"))
        })?;

        let row_count = page_rows.len();
        let mut due_pages = Vec::with_capacity(row_count);
        for page_row in page_rows {
            let anime_id = page_row.anime_id;
            match resolve_listed_page_key(
                page_row.provider,
                page_row.entity_type,
                &page_row.address,
                anime_id,
            ) {
                Some(page_key) => due_pages.push(DuePageRecord { page_key, anime_id }),
                None => malformed_addresses.push(page_row.address),
            }
        }
        // A malformed page is never fetched, so it stays first in the order. Reading a full batch
        // again without it keeps such pages from hiding every other due page. A batch that is not
        // full already holds the last due page.
        let is_last_batch = usize::try_from(page_size).is_ok_and(|limit| row_count < limit);
        if is_last_batch || due_pages.len() == row_count {
            return Ok(due_pages);
        }
    }
}

#[cfg(test)]
mod tests {
    use tracing_test::traced_test;

    use super::*;

    #[traced_test]
    #[test]
    fn resolve_listed_page_key_malformed_address_logs_warning_and_returns_none() {
        let entity_id = Uuid::now_v7();

        let listed_key = resolve_listed_page_key(
            Provider::Mal,
            EntityType::Anime,
            "not-a-number".to_owned(),
            entity_id,
        );

        assert_eq!(listed_key, None);
        logs_assert(|log_lines: &[&str]| match log_lines {
            [warning_line]
                if warning_line.contains("WARN")
                    && warning_line.contains(&entity_id.to_string())
                    && warning_line.contains("not-a-number") =>
            {
                Ok(())
            }
            _ => Err(format!(
                "expected one warning naming the page, found {log_lines:?}"
            )),
        });
    }

    #[traced_test]
    #[test]
    fn resolve_listed_page_key_valid_address_returns_key_and_logs_nothing() {
        let listed_key = resolve_listed_page_key(
            Provider::Mal,
            EntityType::Anime,
            "21".to_owned(),
            Uuid::now_v7(),
        );

        assert_eq!(
            listed_key,
            PageKey::new(Provider::Mal, EntityType::Anime, "21").ok()
        );
        logs_assert(|log_lines: &[&str]| match log_lines {
            [] => Ok(()),
            _ => Err(format!("expected no log, found {log_lines:?}")),
        });
    }
}
