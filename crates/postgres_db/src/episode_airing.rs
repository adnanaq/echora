//! Episode airing schedule queries: upcoming episodes and per-episode airing state.
//!
//! Episode tracking uses two queries in this module:
//!
//! - [`list_upcoming_episodes`] finds episodes of ongoing and upcoming works expected to air
//!   within the tracking window (including recently delayed episodes within `retry_days`).
//! - [`read_episode_airing`] inspects one episode's current airing state, its work's current
//!   hiatus, and the work's latest verified refresh timestamp.

use chrono::{DateTime, Utc};
use echora_domain::MAX_WINDOW_DAYS;
use sqlx::PgPool;
use uuid::Uuid;

use crate::Error;
use crate::error::ErrorKind;

/// An episode expected to air within the tracking window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UpcomingEpisodeRecord {
    /// The work's ID.
    pub anime_id: Uuid,
    /// The episode's ID, or `None` when no episode row exists for the announced number yet.
    pub episode_id: Option<Uuid>,
    /// The episode number.
    pub episode_number: i32,
    /// When the episode is expected to air.
    pub expected_air_at: DateTime<Utc>,
}

/// One episode's airing state, its work's hiatus, and its work's verified refresh timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpisodeAiringRecord {
    /// The undeleted episode row's ID, or `None` when no row has this number yet.
    pub episode_id: Option<Uuid>,
    /// The merged episode's `aired_at`, or `None` when unmerged or undated.
    pub aired_at: Option<DateTime<Utc>>,
    /// The merged episode's `aired_at`, or the work's `anime_broadcast.next_episode_at` when it
    /// names this episode number.
    pub expected_air_at: Option<DateTime<Utc>>,
    /// Whether `mark_episode_aired` has already emitted `notification.episode.aired`.
    pub has_aired_notification: bool,
    /// Whether the work's current hiatus covers today (UTC).
    pub is_on_hiatus: bool,
    /// Latest verified work refresh timestamp (`LEAST(refreshed_at, max live source fetched_at)`
    /// when `refresh_failures = 0`), or `None` when no live source fetch has been verified.
    pub work_refreshed_at: Option<DateTime<Utc>>,
    /// Whether `anime_broadcast.next_episode_number` has already advanced past this episode.
    pub has_broadcast_advanced: bool,
    /// PostgreSQL transaction `now()`, used to compare `aired_at` without clock skew.
    pub checked_at: DateTime<Utc>,
}

/// Refuses a day-window parameter named `field_name` outside `0..=MAX_WINDOW_DAYS`.
fn validate_window_days(field_name: &str, days: i32) -> Result<(), Error> {
    if (0..=i32::from(MAX_WINDOW_DAYS)).contains(&days) {
        Ok(())
    } else {
        Err(Error::new(ErrorKind::InvalidArgument(format!(
            "{field_name} must be between 0 and {MAX_WINDOW_DAYS}, got {days}"
        ))))
    }
}

/// Lists episodes expected to air within `window_days` or due within `retry_days`.
///
/// Two kinds of episode are returned, both from merged, undeleted works regardless of premiere
/// year:
///
/// - Merged episodes whose `aired_at` falls between `now() - retry_days` and
///   `now() + window_days` and whose aired notification has not been written yet.
/// - The next episode a work's broadcast announces, at its announced time within the same
///   window, unless a merged episode with that number already has an air date or an aired
///   notification. It carries the undeleted episode row's ID when one exists without an air
///   date, and `None` when no row exists yet.
///
/// A finished work returns only episodes whose time has passed, since a provider often marks a
/// work finished as its last episode airs, before that episode is confirmed.
///
/// Rows are ordered by `(expected_air_at, anime_id, episode_number)`.
///
/// # Examples
///
/// ```no_run
/// # async fn example(pool: &sqlx::PgPool) -> Result<(), postgres_db::Error> {
/// let upcoming_episodes = postgres_db::list_upcoming_episodes(pool, 7, 3).await?;
/// assert!(upcoming_episodes
///     .windows(2)
///     .all(|pair| pair[0].expected_air_at <= pair[1].expected_air_at));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `window_days` or `retry_days` is outside
/// `0..=MAX_WINDOW_DAYS`, or a database error when the query fails.
pub async fn list_upcoming_episodes(
    pool: &PgPool,
    window_days: i32,
    retry_days: i32,
) -> Result<Vec<UpcomingEpisodeRecord>, Error> {
    validate_window_days("window_days", window_days)?;
    validate_window_days("retry_days", retry_days)?;

    let upcoming_episodes = sqlx::query_as!(
        UpcomingEpisodeRecord,
        r#"
        SELECT episode.anime_id AS "anime_id!",
               episode.id AS "episode_id?",
               episode.episode_number AS "episode_number!",
               episode.aired_at AS "expected_air_at!"
        FROM episode_visible episode
        JOIN anime_visible anime ON anime.id = episode.anime_id
        WHERE (anime.status IN ('ONGOING', 'UPCOMING')
               OR (anime.status = 'FINISHED' AND episode.aired_at <= now()))
          AND episode.aired_at BETWEEN now() - make_interval(days => $2)
                                   AND now() + make_interval(days => $1)
          AND episode.aired_notified_at IS NULL
        UNION ALL
        SELECT broadcast.anime_id AS "anime_id!",
               (SELECT pending.id
                FROM episode pending
                WHERE pending.anime_id = broadcast.anime_id
                  AND pending.episode_number = broadcast.next_episode_number
                  AND pending.deleted_at IS NULL) AS "episode_id?",
               broadcast.next_episode_number AS "episode_number!",
               broadcast.next_episode_at AS "expected_air_at!"
        FROM anime_broadcast broadcast
        JOIN anime_visible anime ON anime.id = broadcast.anime_id
        WHERE (anime.status IN ('ONGOING', 'UPCOMING')
               OR (anime.status = 'FINISHED' AND broadcast.next_episode_at <= now()))
          AND broadcast.next_episode_number IS NOT NULL
          AND broadcast.next_episode_at BETWEEN now() - make_interval(days => $2)
                                            AND now() + make_interval(days => $1)
          AND NOT EXISTS (
              SELECT 1
              FROM episode_visible dated
              WHERE dated.anime_id = broadcast.anime_id
                AND dated.episode_number = broadcast.next_episode_number
                AND (dated.aired_at IS NOT NULL OR dated.aired_notified_at IS NOT NULL)
          )
        ORDER BY 4, 1, 3
        "#,
        window_days,
        retry_days,
    )
    .fetch_all(pool)
    .await?;
    Ok(upcoming_episodes)
}

/// Reads one episode's airing state, its work's hiatus, and its work's verified refresh time.
///
/// Looks up the merged, undeleted work in `anime_visible`, the undeleted episode row (if any)
/// for `episode_number`, its `anime_broadcast` row, its current `anime_hiatus` row, and the
/// latest `provider_page.fetched_at` among its non-dead source pages.
///
/// `work_refreshed_at` is `LEAST(anime.refreshed_at, latest_live_source_fetched_at)` only when
/// `anime.refresh_failures = 0` and both timestamps are present, so a failed work refresh, a
/// merge-only run, or a total page failure never falsely confirms airing.
///
/// # Examples
///
/// ```no_run
/// # use uuid::Uuid;
/// # async fn example(pool: &sqlx::PgPool, anime_id: Uuid) -> Result<(), postgres_db::Error> {
/// let airing = postgres_db::read_episode_airing(pool, anime_id, 1).await?;
/// assert!(!airing.has_aired_notification || airing.episode_id.is_some());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `episode_number` is negative, [`Error::is_not_found`]
/// when the work is deleted or unmerged, or a database error when the query fails.
pub async fn read_episode_airing(
    pool: &PgPool,
    anime_id: Uuid,
    episode_number: i32,
) -> Result<EpisodeAiringRecord, Error> {
    if episode_number < 0 {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "episode_number must not be negative, got {episode_number}"
        ))));
    }

    sqlx::query_as!(
        EpisodeAiringRecord,
        r#"
        SELECT episode.id AS "episode_id?",
               visible_episode.aired_at AS "aired_at?",
               coalesce(
                   visible_episode.aired_at,
                   CASE
                       WHEN broadcast.next_episode_number = $2 THEN broadcast.next_episode_at
                   END
               ) AS "expected_air_at?",
               coalesce(episode.aired_notified_at IS NOT NULL, false) AS "has_aired_notification!",
               coalesce(
                   current_hiatus.hiatus_from <= (now() AT TIME ZONE 'UTC')::date
                   AND (
                       current_hiatus.hiatus_until IS NULL
                       OR current_hiatus.hiatus_until >= (now() AT TIME ZONE 'UTC')::date
                   ),
                   false
               ) AS "is_on_hiatus!",
               CASE
                   WHEN anime.refresh_failures = 0
                    AND anime.refreshed_at IS NOT NULL
                    AND live_sources.latest_fetched_at IS NOT NULL
                   THEN least(anime.refreshed_at, live_sources.latest_fetched_at)
               END AS "work_refreshed_at?",
               coalesce(broadcast.next_episode_number > $2, false) AS "has_broadcast_advanced!",
               now() AS "checked_at!"
        FROM anime_visible anime
        LEFT JOIN episode
               ON episode.anime_id = anime.id
              AND episode.episode_number = $2
              AND episode.deleted_at IS NULL
        LEFT JOIN episode_visible visible_episode
               ON visible_episode.id = episode.id
        LEFT JOIN anime_broadcast broadcast
               ON broadcast.anime_id = anime.id
        LEFT JOIN anime_hiatus current_hiatus
               ON current_hiatus.anime_id = anime.id
              AND current_hiatus.ended_at IS NULL
        LEFT JOIN LATERAL (
            SELECT max(page.fetched_at) AS latest_fetched_at
            FROM anime_source link
            JOIN provider_page page USING (provider, entity_type, address)
            WHERE link.anime_id = anime.id
              AND NOT page.is_dead
        ) live_sources ON true
        WHERE anime.id = $1
        "#,
        anime_id,
        episode_number,
    )
    .fetch_optional(pool)
    .await?
    .ok_or_else(|| Error::new(ErrorKind::NotFound(None)))
}
