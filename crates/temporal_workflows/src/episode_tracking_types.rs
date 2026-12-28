//! Typed inputs, outputs, settings, and constants for episode airing tracking workflows.
//!
//! `TrackEpisodesWorkflow` runs daily on [`EPISODE_TRACKING_TASK_QUEUE`] and starts one
//! `TrackEpisodeWorkflow` per upcoming episode. Each tracker wakes at the expected air time,
//! triggers fresh work and episode fetches, emits `notification.episode.aired` once confirmed,
//! and schedules post-air follow-up episode refreshes.

use std::backtrace::{Backtrace, BacktraceStatus};
use std::fmt;
use std::time::{Duration, SystemTime};

use echora_domain::MAX_WINDOW_DAYS;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::refresh_types::SECONDS_PER_DAY;

/// Dedicated Temporal task queue for episode tracking workflows (`AutoUpgrade` when versioned).
pub const EPISODE_TRACKING_TASK_QUEUE: &str = "episode-tracking";

/// Temporal schedule ID for the daily [`crate::TrackEpisodesWorkflow`] run.
pub const TRACK_EPISODES_SCHEDULE_ID: &str = "track-episodes";

/// Interval between scheduled [`crate::TrackEpisodesWorkflow`] runs (24 hours).
pub const TRACK_EPISODES_INTERVAL: Duration = Duration::from_secs(SECONDS_PER_DAY as u64);

/// Default forward window in days for `ListUpcomingEpisodes` (`EPISODE_TRACKING_WINDOW_DAYS`).
pub const DEFAULT_EPISODE_TRACKING_WINDOW_DAYS: u16 = 7;

/// Default lookback window in days for delayed episodes (`EPISODE_RETRY_DAYS`).
pub const DEFAULT_EPISODE_RETRY_DAYS: u16 = 3;

/// Default post-air follow-up refresh offsets in whole days (`EPISODE_FOLLOW_UP_DAYS`).
pub const DEFAULT_EPISODE_FOLLOW_UP_DAYS: [u32; 3] = [1, 3, 7];

/// Default retry rounds after the initial air-time check (`EPISODE_DAILY_RETRIES`).
pub const DEFAULT_EPISODE_DAILY_RETRIES: u32 = 3;

/// Default wait in hours between air-time fetch and check (`EPISODE_RETRY_WAIT_HOURS`).
pub const DEFAULT_EPISODE_RETRY_WAIT_HOURS: u32 = 2;

/// Builds the deterministic Temporal workflow ID for one episode's airing tracker.
///
/// # Examples
///
/// ```
/// use temporal_workflows::build_track_episode_workflow_id;
/// use uuid::Uuid;
///
/// let anime_id = Uuid::nil();
/// assert_eq!(
///     build_track_episode_workflow_id(anime_id, 12),
///     "track-episode-00000000-0000-0000-0000-000000000000-12"
/// );
/// ```
#[must_use]
pub fn build_track_episode_workflow_id(anime_id: Uuid, episode_number: u32) -> String {
    format!("track-episode-{anime_id}-{episode_number}")
}

/// Error returned when episode tracking settings fail validation.
pub struct InvalidEpisodeTrackingSettingsError {
    setting: &'static str,
    reason: String,
    backtrace: Backtrace,
}

impl InvalidEpisodeTrackingSettingsError {
    /// Creates a validation error naming `setting` and explaining `reason`.
    #[must_use]
    pub(crate) fn new(setting: &'static str, reason: impl Into<String>) -> Self {
        Self {
            setting,
            reason: reason.into(),
            backtrace: Backtrace::capture(),
        }
    }

    /// Returns the name of the episode tracking setting that failed validation.
    #[must_use]
    pub const fn get_setting_name(&self) -> &'static str {
        self.setting
    }
}

impl PartialEq for InvalidEpisodeTrackingSettingsError {
    fn eq(&self, other: &Self) -> bool {
        self.setting == other.setting && self.reason == other.reason
    }
}

impl Eq for InvalidEpisodeTrackingSettingsError {}

impl fmt::Debug for InvalidEpisodeTrackingSettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InvalidEpisodeTrackingSettingsError")
            .field("setting", &self.setting)
            .field("reason", &self.reason)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for InvalidEpisodeTrackingSettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid {}: {}", self.setting, self.reason)?;
        if self.backtrace.status() == BacktraceStatus::Captured {
            write!(f, "\n{}", self.backtrace)?;
        }
        Ok(())
    }
}

impl std::error::Error for InvalidEpisodeTrackingSettingsError {}

/// Wire representation validated when deserializing [`EpisodeTrackingSettings`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEpisodeTrackingSettings {
    window_days: u16,
    retry_days: u16,
    follow_up_days: Vec<u32>,
    daily_retries: u32,
    retry_wait_hours: u32,
}

/// Validated settings controlling daily episode discovery, air-time retries, and follow-ups.
///
/// Enforces every documented range at construction and deserialization so invalid values are
/// rejected at worker startup and on Temporal payload boundaries:
///
/// - `window_days`: `1..=MAX_WINDOW_DAYS` (default `7`)
/// - `retry_days`: `0..=MAX_WINDOW_DAYS` (default `3`)
/// - `follow_up_days`: strictly increasing positive whole days `>= 1`, possibly empty
///   (default `[1, 3, 7]`)
/// - `daily_retries`: `0..` (default `3`)
/// - `retry_wait_hours`: `1..` (default `2`)
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(try_from = "RawEpisodeTrackingSettings")]
pub struct EpisodeTrackingSettings {
    window_days: u16,
    retry_days: u16,
    follow_up_days: Vec<u32>,
    daily_retries: u32,
    retry_wait_hours: u32,
}

impl TryFrom<RawEpisodeTrackingSettings> for EpisodeTrackingSettings {
    type Error = InvalidEpisodeTrackingSettingsError;

    fn try_from(raw: RawEpisodeTrackingSettings) -> Result<Self, Self::Error> {
        Self::new()
            .try_with_window_days(raw.window_days)?
            .try_with_retry_days(raw.retry_days)?
            .try_with_follow_up_days(raw.follow_up_days)?
            .with_daily_retries(raw.daily_retries)
            .try_with_retry_wait_hours(raw.retry_wait_hours)
    }
}

impl EpisodeTrackingSettings {
    /// Creates [`EpisodeTrackingSettings`] with the documented default values.
    #[must_use]
    pub fn new() -> Self {
        Self {
            window_days: DEFAULT_EPISODE_TRACKING_WINDOW_DAYS,
            retry_days: DEFAULT_EPISODE_RETRY_DAYS,
            follow_up_days: DEFAULT_EPISODE_FOLLOW_UP_DAYS.to_vec(),
            daily_retries: DEFAULT_EPISODE_DAILY_RETRIES,
            retry_wait_hours: DEFAULT_EPISODE_RETRY_WAIT_HOURS,
        }
    }

    /// Returns the forward tracking window in days (`1..=MAX_WINDOW_DAYS`).
    #[must_use]
    pub const fn get_window_days(&self) -> u16 {
        self.window_days
    }

    /// Returns the lookback retry window in days (`0..=MAX_WINDOW_DAYS`).
    #[must_use]
    pub const fn get_retry_days(&self) -> u16 {
        self.retry_days
    }

    /// Returns the strictly increasing post-air follow-up offsets in whole days.
    #[must_use]
    pub fn get_follow_up_days(&self) -> &[u32] {
        &self.follow_up_days
    }

    /// Returns the number of retry rounds after the initial air-time check.
    #[must_use]
    pub const fn get_daily_retries(&self) -> u32 {
        self.daily_retries
    }

    /// Returns the wait duration in hours between a refresh request and the next airing check.
    #[must_use]
    pub const fn get_retry_wait_hours(&self) -> u32 {
        self.retry_wait_hours
    }

    /// Builds `retry_wait_hours` as a [`Duration`].
    #[must_use]
    pub fn build_retry_wait_duration(&self) -> Duration {
        Duration::from_secs(u64::from(self.retry_wait_hours) * 3_600)
    }

    /// Builds `window_days` as a [`Duration`].
    #[must_use]
    pub fn build_window_duration(&self) -> Duration {
        Duration::from_secs(u64::from(self.window_days) * SECONDS_PER_DAY as u64)
    }

    /// Sets `window_days`, rejecting `0` or values above [`MAX_WINDOW_DAYS`].
    ///
    /// # Errors
    ///
    /// Returns [`InvalidEpisodeTrackingSettingsError`] when `days` is outside `1..=MAX_WINDOW_DAYS`.
    pub fn try_with_window_days(
        mut self,
        days: u16,
    ) -> Result<Self, InvalidEpisodeTrackingSettingsError> {
        if !(1..=MAX_WINDOW_DAYS).contains(&days) {
            return Err(InvalidEpisodeTrackingSettingsError::new(
                "EPISODE_TRACKING_WINDOW_DAYS",
                format!("must be between 1 and {MAX_WINDOW_DAYS}, got {days}"),
            ));
        }
        self.window_days = days;
        Ok(self)
    }

    /// Sets `retry_days`, rejecting values above [`MAX_WINDOW_DAYS`].
    ///
    /// # Errors
    ///
    /// Returns [`InvalidEpisodeTrackingSettingsError`] when `days` exceeds [`MAX_WINDOW_DAYS`].
    pub fn try_with_retry_days(
        mut self,
        days: u16,
    ) -> Result<Self, InvalidEpisodeTrackingSettingsError> {
        if days > MAX_WINDOW_DAYS {
            return Err(InvalidEpisodeTrackingSettingsError::new(
                "EPISODE_RETRY_DAYS",
                format!("must be between 0 and {MAX_WINDOW_DAYS}, got {days}"),
            ));
        }
        self.retry_days = days;
        Ok(self)
    }

    /// Sets `follow_up_days`, requiring strictly increasing positive whole days (`>= 1`).
    ///
    /// # Errors
    ///
    /// Returns [`InvalidEpisodeTrackingSettingsError`] when any offset is `0` or not strictly
    /// greater than the preceding offset.
    pub fn try_with_follow_up_days(
        mut self,
        days: Vec<u32>,
    ) -> Result<Self, InvalidEpisodeTrackingSettingsError> {
        let mut previous_day: Option<u32> = None;
        for &day in &days {
            if day == 0 {
                return Err(InvalidEpisodeTrackingSettingsError::new(
                    "EPISODE_FOLLOW_UP_DAYS",
                    format!("every follow-up offset must be >= 1 whole day, got {days:?}"),
                ));
            }
            if let Some(prev) = previous_day
                && day <= prev
            {
                return Err(InvalidEpisodeTrackingSettingsError::new(
                    "EPISODE_FOLLOW_UP_DAYS",
                    format!(
                        "follow-up offsets must be strictly increasing, got {day} after {prev} in {days:?}"
                    ),
                ));
            }
            previous_day = Some(day);
        }
        self.follow_up_days = days;
        Ok(self)
    }

    /// Sets `daily_retries` (`0` disables retries after the initial check).
    #[must_use]
    pub const fn with_daily_retries(mut self, retries: u32) -> Self {
        self.daily_retries = retries;
        self
    }

    /// Sets `retry_wait_hours`, rejecting `0`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidEpisodeTrackingSettingsError`] when `hours` is `0`.
    pub fn try_with_retry_wait_hours(
        mut self,
        hours: u32,
    ) -> Result<Self, InvalidEpisodeTrackingSettingsError> {
        if hours == 0 {
            return Err(InvalidEpisodeTrackingSettingsError::new(
                "EPISODE_RETRY_WAIT_HOURS",
                "must be >= 1 hour, got 0",
            ));
        }
        self.retry_wait_hours = hours;
        Ok(self)
    }
}

impl Default for EpisodeTrackingSettings {
    fn default() -> Self {
        Self::new()
    }
}

/// One upcoming episode returned by `PostgresService.ListUpcomingEpisodes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct UpcomingEpisode {
    /// Owning work UUID.
    pub anime_id: Uuid,
    /// Episode UUID when an episode row already exists, or `None` for broadcast-only entries.
    pub episode_id: Option<Uuid>,
    /// Episode number (`>= 0`).
    pub episode_number: u32,
    /// Expected air timestamp.
    pub expected_air_at: SystemTime,
}

/// Current airing state of one episode returned by `PostgresService.GetEpisodeAiring`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EpisodeAiring {
    /// Undeleted episode row UUID, or `None` when no row has this number yet.
    pub episode_id: Option<Uuid>,
    /// Merged episode's `aired_at`, or `None` when unmerged or undated.
    pub aired_at: Option<SystemTime>,
    /// Merged episode's `aired_at`, else `anime_broadcast.next_episode_at` when matching number.
    pub expected_air_at: Option<SystemTime>,
    /// Whether `MarkEpisodeAired` has already emitted `notification.episode.aired`.
    pub has_aired_notification: bool,
    /// Whether the work's current hiatus covers today (UTC).
    pub is_on_hiatus: bool,
    /// Verified work refresh timestamp (`LEAST(refreshed_at, max live source fetched_at)` when
    /// `refresh_failures = 0`), or `None` when unverified.
    pub work_refreshed_at: Option<SystemTime>,
    /// Whether `anime_broadcast.next_episode_number` has already advanced past this episode.
    pub has_broadcast_advanced: bool,
    /// PostgreSQL transaction `now()`, preventing workflow-vs-database clock skew.
    pub checked_at: SystemTime,
}

/// Input to the `get_episode_airing` activity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GetEpisodeAiringInput {
    /// Owning work UUID.
    pub anime_id: Uuid,
    /// Episode number to inspect.
    pub episode_number: u32,
}

/// Result of `get_episode_airing`, carrying both the DB snapshot and worker tracking settings.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GetEpisodeAiringOutput {
    /// Current airing snapshot from `PostgresService.GetEpisodeAiring`.
    pub airing: EpisodeAiring,
    /// Active episode-tracking worker settings recorded deterministically in workflow history.
    pub settings: EpisodeTrackingSettings,
}

/// Input to `TrackEpisodeWorkflow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrackEpisodeInput {
    /// Owning work UUID.
    pub anime_id: Uuid,
    /// Episode number being tracked.
    pub episode_number: u32,
    /// Expected air timestamp that wakes the tracker.
    pub expected_air_at: SystemTime,
}

/// Result returned by `TrackEpisodesWorkflow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrackEpisodesOutcome {
    /// Number of per-episode tracker workflows started or joined.
    pub trackers_started: usize,
}

/// Final outcome returned by a cleanly completed `TrackEpisodeWorkflow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum TrackEpisodeOutcome {
    /// Episode aired, `MarkEpisodeAired` ran, and all future follow-ups completed.
    Aired,
    /// Aired notification was already emitted before this tracker notified.
    AlreadyNotified,
    /// Owning anime was deleted or unmerged (`GetEpisodeAiring` returned `NOT_FOUND`).
    AnimeNotFound,
    /// Owning anime is on hiatus and no moved future time was set.
    OnHiatus,
    /// Episode moved past `EPISODE_TRACKING_WINDOW_DAYS`; a future daily run will re-track it.
    MovedBeyondWindow,
    /// Expected air time was cleared and broadcast did not roll past this episode.
    NoAirTime,
}

/// Decision derived from one [`EpisodeAiring`] snapshot after a fetch-and-wait round.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiringDecision {
    /// Aired notification was already recorded before this tracker called `MarkEpisodeAired`.
    AlreadyNotified,
    /// Episode is stored with `aired_at <= checked_at` and verified fresh work data arrived
    /// strictly after `aired_at`.
    Aired {
        /// Stored episode UUID to pass to `MarkEpisodeAired` and follow-up refreshes.
        episode_id: Uuid,
        /// Confirmed episode air timestamp from PostgreSQL.
        aired_at: SystemTime,
    },
    /// Expected air time moved later, still within `EPISODE_TRACKING_WINDOW_DAYS`.
    MovedWithinWindow(SystemTime),
    /// Expected air time moved past `EPISODE_TRACKING_WINDOW_DAYS`.
    MovedBeyondWindow(SystemTime),
    /// Owning work's current hiatus covers today and no later air time is scheduled.
    OnHiatus,
    /// Expected air time is unset and broadcast has not rolled past this episode number.
    NoAirTime,
    /// Airing is not confirmed yet; retry another fetch-and-wait round.
    AiringUnconfirmed,
}

/// Whether a future expected air time falls inside or outside `EPISODE_TRACKING_WINDOW_DAYS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MovedTimeBound {
    WithinWindow,
    BeyondWindow,
}

/// Resolves an [`EpisodeAiring`] snapshot in the documented 5-step decision order.
///
/// Order:
/// 1. Already notified -> [`AiringDecision::AlreadyNotified`].
/// 2. Confirmed aired (`episode_id` present, `aired_at <= checked_at`, `work_refreshed_at > aired_at`)
///    -> [`AiringDecision::Aired`].
/// 3. Moved later (`expected_air_at > checked_at`) -> [`AiringDecision::MovedWithinWindow`] or
///    [`AiringDecision::MovedBeyondWindow`].
/// 4. On hiatus (`is_on_hiatus`) -> [`AiringDecision::OnHiatus`].
/// 5. No time (`expected_air_at` unset, and either `!has_broadcast_advanced` or the episode's row
///    is gone after `was_episode_stored`) -> [`AiringDecision::NoAirTime`].
/// 6. Otherwise -> [`AiringDecision::AiringUnconfirmed`].
///
/// Once the broadcast names the next number, a missing row means either that the episode is not
/// stored yet, which is worth retrying, or that it was deleted. `was_episode_stored` says whether
/// an earlier read found the row, which tells the two apart.
#[must_use]
pub fn resolve_airing_decision(
    airing: &EpisodeAiring,
    was_episode_stored: bool,
    settings: &EpisodeTrackingSettings,
) -> AiringDecision {
    if airing.has_aired_notification {
        return AiringDecision::AlreadyNotified;
    }
    if let (Some(episode_id), Some(aired_at), Some(work_refreshed_at)) =
        (airing.episode_id, airing.aired_at, airing.work_refreshed_at)
        && aired_at <= airing.checked_at
        && work_refreshed_at > aired_at
    {
        return AiringDecision::Aired {
            episode_id,
            aired_at,
        };
    }
    if let Some(moved_time) = airing.expected_air_at
        && moved_time > airing.checked_at
    {
        return match resolve_moved_air_time_bound(moved_time, airing.checked_at, settings) {
            MovedTimeBound::WithinWindow => AiringDecision::MovedWithinWindow(moved_time),
            MovedTimeBound::BeyondWindow => AiringDecision::MovedBeyondWindow(moved_time),
        };
    }
    if airing.is_on_hiatus {
        return AiringDecision::OnHiatus;
    }
    let is_episode_deleted = was_episode_stored && airing.episode_id.is_none();
    if airing.expected_air_at.is_none() && (!airing.has_broadcast_advanced || is_episode_deleted) {
        return AiringDecision::NoAirTime;
    }
    AiringDecision::AiringUnconfirmed
}

/// Resolves whether a future `moved_time` falls within or beyond `settings.get_window_days()`.
#[must_use]
pub(crate) fn resolve_moved_air_time_bound(
    moved_time: SystemTime,
    checked_at: SystemTime,
    settings: &EpisodeTrackingSettings,
) -> MovedTimeBound {
    let window_end = checked_at
        .checked_add(settings.build_window_duration())
        .unwrap_or(moved_time);
    if moved_time > window_end {
        MovedTimeBound::BeyondWindow
    } else {
        MovedTimeBound::WithinWindow
    }
}
