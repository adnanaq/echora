//! Serializable workflow, update, signal, and activity payloads for entity refresh workflows.

use std::backtrace::{Backtrace, BacktraceStatus};
use std::collections::BTreeSet;
use std::fmt;
use std::num::NonZeroU32;
use std::str::FromStr;
use std::time::Duration;

use echora_domain::{EntityType, PageKey, Provider};
use serde::{Deserialize, Serialize};
use temporalio_common::data_converters::{
    GenericPayloadConverter as _, PayloadConversionError, PayloadConverter, RawValue,
    SerializationContext, SerializationContextData, TemporalSerializable,
};
use temporalio_common::{HasWorkflowDefinition, WorkflowDefinition};
use uuid::Uuid;

use crate::budgeted_fetch_types::BudgetedPage;
use crate::episode_tracking_types::TrackEpisodeInput;

/// Seconds in one minute, used to convert wait-minute settings into seconds.
pub const SECONDS_PER_MINUTE: u64 = 60;

/// Seconds in one day, shared across due-page calculations and gRPC duration conversions.
pub const SECONDS_PER_DAY: i64 = 86_400;

/// Default days before a stored page or entity counts as due for refresh.
///
/// Matches `REFRESH_AFTER_DAYS` in `docs/architecture/update_service.md`.
pub const DEFAULT_REFRESH_AFTER_DAYS: i64 = 7;

/// Default `MERGE_VERSION` written on entity saves when unset.
///
/// Matches `MERGE_VERSION` in `docs/architecture/update_service.md`.
pub const DEFAULT_MERGE_VERSION: i32 = 1;

/// Default minutes to wait after the first stored page before running the first merge.
///
/// Matches `MERGE_FIRST_WAIT_MINUTES` in `docs/architecture/update_service.md`, so fast
/// providers finish together while slower queues do not delay initial visibility.
pub const DEFAULT_MERGE_FIRST_WAIT_MINUTES: u64 = 10;

/// Default seconds to coalesce late-arriving pages after the first merge has run.
///
/// Keeps pages finishing close together grouped into one follow-up merge without making
/// a fast late page wait indefinitely for a slow provider.
pub const DEFAULT_MERGE_COALESCE_WAIT_SECONDS: u64 = 5;

/// Default providers whose pages a refresh leaves to the budgeted fetcher.
///
/// Matches `BUDGETED_PROVIDERS` in `docs/architecture/update_service.md`. `AniDB` bans on daily
/// request volume, so its 200-a-day queue cannot keep up with a weekly cycle of its
/// pages; `FetchBudgetedPagesWorkflow` fetches them at the budget's pace.
pub const DEFAULT_BUDGETED_PROVIDERS: [Provider; 1] = [Provider::AniDb];

/// Maximum exponential backoff hours (7 days = 168 hours) for failed page retries.
///
/// Matches the 1-week cap in `docs/architecture/update_service.md` and `postgres_db`.
pub const MAX_PAGE_RETRY_BACKOFF_HOURS: i64 = 168;

/// Highest Temporal priority key accepted by refresh workflows (`1` = highest urgency).
pub const MIN_PRIORITY_KEY: u32 = 1;

/// Lowest Temporal priority key accepted by refresh workflows (`5` = lowest urgency).
pub const MAX_PRIORITY_KEY: u32 = 5;

/// Temporal fairness weight shared equally by priority-3 background triggers (`fanout`, `sweep`, `seed`).
///
/// Matches `docs/architecture/update_service.md` so concurrent bulk queues split provider
/// capacity evenly without starving higher-priority user or episode refreshes.
const PRIORITY_3_FAIRNESS_WEIGHT: f32 = 1.0;

pub(crate) mod duration_seconds {
    use std::time::Duration;

    use serde::{Deserialize as _, Deserializer, Serializer};

    pub(crate) fn serialize<S>(duration: &Duration, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_u64(duration.as_secs())
    }

    pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<Duration, D::Error>
    where
        D: Deserializer<'de>,
    {
        u64::deserialize(deserializer).map(Duration::from_secs)
    }
}

/// Validates that an optional priority key falls inside `1..=5`.
///
/// # Errors
///
/// Returns an error message naming the invalid value when `priority` exceeds [`MAX_PRIORITY_KEY`].
pub(crate) fn validate_priority_key(priority: Option<NonZeroU32>) -> Result<(), String> {
    if let Some(value) = priority
        && value.get() > MAX_PRIORITY_KEY
    {
        return Err(format!(
            "priority must be between {MIN_PRIORITY_KEY} and {MAX_PRIORITY_KEY}, got {}",
            value.get()
        ));
    }
    Ok(())
}

/// Encodes a typed workflow input into a [`RawValue`] without panicking.
///
/// Refresh workflows accept [`RawValue`] so malformed external payloads fail cleanly inside
/// `#[run]` instead of looping inside the SDK's workflow factory. Typed Rust callers use this
/// helper to serialize [`RefreshEntityInput`] with the client's
/// [`PayloadConverter`].
///
/// # Errors
///
/// Returns [`PayloadConversionError`] if the payload converter cannot serialize `value`.
///
/// # Examples
///
/// ```
/// use temporal_workflows::{RefreshEntityInput, encode_workflow_input};
/// use temporalio_common::data_converters::PayloadConverter;
///
/// let converter = PayloadConverter::serde_json();
/// let raw = encode_workflow_input(&converter, &RefreshEntityInput::default())?;
/// assert_eq!(raw.payloads.len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn encode_workflow_input<T: TemporalSerializable + 'static>(
    converter: &PayloadConverter,
    value: &T,
) -> Result<RawValue, PayloadConversionError> {
    let context_data = SerializationContextData::None;
    let ser_ctx = SerializationContext::new(&context_data, converter);
    let payload = converter.to_payload(&ser_ctx, value)?;
    Ok(RawValue::new(vec![payload]))
}

/// Error returned when parsing a refresh trigger name fails.
pub struct ParseTriggerError {
    input: String,
    backtrace: Backtrace,
}

impl ParseTriggerError {
    /// Creates a parse error for the rejected trigger name `input`.
    #[must_use]
    pub(crate) fn new(input: impl Into<String>) -> Self {
        Self {
            input: input.into(),
            backtrace: Backtrace::capture(),
        }
    }

    /// Returns the unrecognized trigger name that failed to parse.
    #[must_use]
    pub fn input(&self) -> &str {
        &self.input
    }
}

impl PartialEq for ParseTriggerError {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
    }
}

impl Eq for ParseTriggerError {}

impl fmt::Debug for ParseTriggerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParseTriggerError")
            .field("input", &self.input)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for ParseTriggerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown refresh trigger: {:?}; expected user, episode, review, fanout, sweep, seed, or remerge",
            self.input
        )?;
        if self.backtrace.status() == BacktraceStatus::Captured {
            write!(f, "\n{}", self.backtrace)?;
        }
        Ok(())
    }
}

impl std::error::Error for ParseTriggerError {}

/// Error returned when constructing refresh or sweep settings with out-of-range values.
pub struct InvalidRefreshSettingsError {
    setting: &'static str,
    value: i64,
    minimum: i64,
    maximum: Option<i64>,
    backtrace: Backtrace,
}

impl InvalidRefreshSettingsError {
    /// Creates an error for `setting`, which must be at least `1`.
    #[must_use]
    fn new(setting: &'static str, value: i64) -> Self {
        Self::out_of_range(setting, value, 1, None)
    }

    /// Creates an error for `setting`, which must lie in `minimum..=maximum`.
    #[must_use]
    pub(crate) fn out_of_range(
        setting: &'static str,
        value: i64,
        minimum: i64,
        maximum: Option<i64>,
    ) -> Self {
        Self {
            setting,
            value,
            minimum,
            maximum,
            backtrace: Backtrace::capture(),
        }
    }

    /// Returns the name of the setting that failed validation.
    #[must_use]
    pub const fn setting(&self) -> &'static str {
        self.setting
    }

    /// Returns the rejected numeric value supplied for [`Self::setting`].
    #[must_use]
    pub const fn value(&self) -> i64 {
        self.value
    }
}

impl PartialEq for InvalidRefreshSettingsError {
    fn eq(&self, other: &Self) -> bool {
        self.setting == other.setting
            && self.value == other.value
            && self.minimum == other.minimum
            && self.maximum == other.maximum
    }
}

impl Eq for InvalidRefreshSettingsError {}

impl fmt::Debug for InvalidRefreshSettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InvalidRefreshSettingsError")
            .field("setting", &self.setting)
            .field("value", &self.value)
            .field("minimum", &self.minimum)
            .field("maximum", &self.maximum)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for InvalidRefreshSettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message_written = match self.maximum {
            Some(maximum) => write!(
                f,
                "{} must be between {} and {maximum}, got {}",
                self.setting, self.minimum, self.value
            ),
            None => write!(
                f,
                "{} must be >= {}, got {}",
                self.setting, self.minimum, self.value
            ),
        };
        message_written.and_then(|()| {
            if self.backtrace.status() == BacktraceStatus::Captured {
                write!(f, "\n{}", self.backtrace)
            } else {
                Ok(())
            }
        })
    }
}

impl std::error::Error for InvalidRefreshSettingsError {}

/// Origin that started a refresh workflow, mapped to priority and fairness keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(try_from = "String", into = "&'static str")]
pub enum RefreshTrigger {
    /// Direct interactive open by a user (priority 1, fairness `user`).
    User,
    /// Episode tracking around expected air time (priority 2, fairness `episode`).
    Episode,
    /// Requested merge from an approval, page move, or new AI text (priority 2, fairness `review`).
    Review,
    /// Background episode or character fan-out started from a user refresh (priority 3, fairness `fanout`).
    Fanout,
    /// Daily catalogue sweep (priority 3, fairness `sweep`).
    #[default]
    Sweep,
    /// Cleaned seed release load (priority 3, fairness `seed`).
    Seed,
    /// Re-merge after raising `MERGE_VERSION` (priority 4, fairness `remerge`).
    Remerge,
}

impl RefreshTrigger {
    /// Every supported refresh trigger, each listed once.
    pub const ALL: [Self; 7] = [
        Self::User,
        Self::Episode,
        Self::Review,
        Self::Fanout,
        Self::Sweep,
        Self::Seed,
        Self::Remerge,
    ];

    /// Returns the keyword value stored in the `RefreshTrigger` search attribute.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::RefreshTrigger;
    ///
    /// assert_eq!(RefreshTrigger::User.as_str(), "user");
    /// assert_eq!(RefreshTrigger::Fanout.as_str(), "fanout");
    /// assert_eq!(RefreshTrigger::Remerge.as_str(), "remerge");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Episode => "episode",
            Self::Review => "review",
            Self::Fanout => "fanout",
            Self::Sweep => "sweep",
            Self::Seed => "seed",
            Self::Remerge => "remerge",
        }
    }

    /// Returns the default Temporal priority key (`1` = highest, `4` = lowest used).
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::RefreshTrigger;
    ///
    /// assert_eq!(RefreshTrigger::User.default_priority_key(), 1);
    /// assert_eq!(RefreshTrigger::Fanout.default_priority_key(), 3);
    /// assert_eq!(RefreshTrigger::Sweep.default_priority_key(), 3);
    /// assert_eq!(RefreshTrigger::Remerge.default_priority_key(), 4);
    /// ```
    #[must_use]
    pub const fn default_priority_key(self) -> u32 {
        match self {
            Self::User => 1,
            Self::Episode | Self::Review => 2,
            Self::Fanout | Self::Sweep | Self::Seed => 3,
            Self::Remerge => 4,
        }
    }

    /// Returns the Temporal task-queue fairness key for this trigger.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::RefreshTrigger;
    ///
    /// assert_eq!(RefreshTrigger::Seed.fairness_key(), "seed");
    /// assert_eq!(RefreshTrigger::Fanout.fairness_key(), "fanout");
    /// ```
    #[must_use]
    pub const fn fairness_key(self) -> &'static str {
        self.as_str()
    }

    /// Returns the Temporal fairness weight for this trigger, if explicitly balanced.
    ///
    /// Priority-3 triggers (`fanout`, `sweep`, and `seed`) each carry weight `1.0` so
    /// background traffic shares provider capacity evenly when queues back up. Other
    /// priorities omit an explicit weight and inherit Temporal's default (`1.0`).
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::RefreshTrigger;
    ///
    /// assert_eq!(RefreshTrigger::Fanout.fairness_weight(), Some(1.0));
    /// assert_eq!(RefreshTrigger::Sweep.fairness_weight(), Some(1.0));
    /// assert_eq!(RefreshTrigger::Seed.fairness_weight(), Some(1.0));
    /// assert_eq!(RefreshTrigger::User.fairness_weight(), None);
    /// ```
    #[must_use]
    pub const fn fairness_weight(self) -> Option<f32> {
        match self {
            Self::Fanout | Self::Sweep | Self::Seed => Some(PRIORITY_3_FAIRNESS_WEIGHT),
            Self::User | Self::Episode | Self::Review | Self::Remerge => None,
        }
    }

    /// Returns the trigger used for child entity fan-out started by a work refresh.
    ///
    /// Demotes `User` to `Fanout` (priority 3, fairness `"fanout"`) so a user opening a
    /// long-running work never queues other users' P1 opens or P2 episode/review work behind
    /// hundreds of child refreshes, while keeping bulk triggers (`Seed`, `Sweep`, `Remerge`)
    /// intact for visibility caps and fairness weights.
    #[must_use]
    pub const fn child_fanout_trigger(self) -> Self {
        match self {
            Self::User => Self::Fanout,
            Self::Episode
            | Self::Review
            | Self::Fanout
            | Self::Sweep
            | Self::Seed
            | Self::Remerge => self,
        }
    }

    /// Returns the priority key passed to child entity fan-out started by a work refresh.
    ///
    /// Never propagates a higher urgency than `self.default_priority_key()` so a user
    /// escalating an in-flight `Sweep` or `Seed` work refresh to priority `1` cannot launch
    /// hundreds of child episode refreshes at priority `1` and starve interactive opens.
    #[must_use]
    pub const fn child_fanout_priority(
        self,
        current_priority: Option<NonZeroU32>,
    ) -> Option<NonZeroU32> {
        match self {
            Self::User => None,
            Self::Episode
            | Self::Review
            | Self::Fanout
            | Self::Sweep
            | Self::Seed
            | Self::Remerge => match current_priority {
                Some(priority_key) => {
                    let default_priority_key = self.default_priority_key();
                    if priority_key.get() < default_priority_key {
                        NonZeroU32::new(default_priority_key)
                    } else {
                        Some(priority_key)
                    }
                }
                None => None,
            },
        }
    }
}

impl From<RefreshTrigger> for &'static str {
    fn from(value: RefreshTrigger) -> Self {
        value.as_str()
    }
}

impl TryFrom<String> for RefreshTrigger {
    type Error = ParseTriggerError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

impl fmt::Display for RefreshTrigger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for RefreshTrigger {
    type Err = ParseTriggerError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|trigger| trigger.as_str() == input)
            .ok_or_else(|| ParseTriggerError::new(input))
    }
}

/// Raw wire representation used to validate [`RefreshSettings`] on deserialization.
#[derive(Deserialize)]
struct RawRefreshSettings {
    refresh_after_days: i64,
    merge_version: i32,
    merge_first_wait_seconds: u64,
    merge_coalesce_wait_seconds: u64,
    budgeted_providers: BTreeSet<Provider>,
    #[cfg(feature = "test-util")]
    #[serde(default)]
    refresh_page_timeout_seconds: Option<u64>,
}

/// Worker-level refresh policy settings applied deterministically via `load_refresh_state`.
///
/// Guarantees `refresh_after_days >= 1` and `merge_version >= 1`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Deserialize, Serialize)]
#[serde(try_from = "RawRefreshSettings")]
pub struct RefreshSettings {
    /// Age in days before a stored page or entity counts as due (`REFRESH_AFTER_DAYS`).
    refresh_after_days: i64,
    /// Current mapping and merge code version (`MERGE_VERSION`).
    merge_version: i32,
    /// Seconds to wait after the first stored page before running the first merge.
    merge_first_wait_seconds: u64,
    /// Seconds to coalesce late-arriving pages after the first merge has run.
    merge_coalesce_wait_seconds: u64,
    /// Providers whose pages a refresh never fetches (`BUDGETED_PROVIDERS`).
    budgeted_providers: BTreeSet<Provider>,
    #[cfg(feature = "test-util")]
    #[serde(default)]
    pub(crate) refresh_page_timeout_seconds: Option<u64>,
}

impl TryFrom<RawRefreshSettings> for RefreshSettings {
    type Error = InvalidRefreshSettingsError;

    fn try_from(raw: RawRefreshSettings) -> Result<Self, Self::Error> {
        let settings = Self::default()
            .try_with_refresh_after_days(raw.refresh_after_days)?
            .try_with_merge_version(raw.merge_version)?
            .with_merge_first_wait_seconds(raw.merge_first_wait_seconds)
            .with_merge_coalesce_wait_seconds(raw.merge_coalesce_wait_seconds)
            .with_budgeted_providers(raw.budgeted_providers);
        #[cfg(feature = "test-util")]
        let settings = if let Some(timeout) = raw.refresh_page_timeout_seconds {
            settings.with_refresh_page_timeout(timeout)
        } else {
            settings
        };
        Ok(settings)
    }
}

impl RefreshSettings {
    /// Creates [`RefreshSettings`] populated with the documented default values.
    #[must_use]
    pub fn new() -> Self {
        Self {
            refresh_after_days: DEFAULT_REFRESH_AFTER_DAYS,
            merge_version: DEFAULT_MERGE_VERSION,
            merge_first_wait_seconds: DEFAULT_MERGE_FIRST_WAIT_MINUTES * SECONDS_PER_MINUTE,
            merge_coalesce_wait_seconds: DEFAULT_MERGE_COALESCE_WAIT_SECONDS,
            budgeted_providers: DEFAULT_BUDGETED_PROVIDERS.into_iter().collect(),
            #[cfg(feature = "test-util")]
            refresh_page_timeout_seconds: None,
        }
    }

    /// Returns the age in days before a stored page or entity counts as due.
    #[must_use]
    pub const fn refresh_after_days(&self) -> i64 {
        self.refresh_after_days
    }

    /// Returns `refresh_after_days` as a [`Duration`].
    #[must_use]
    pub fn refresh_after(&self) -> Duration {
        Duration::from_secs(
            u64::try_from(self.refresh_after_days.saturating_mul(SECONDS_PER_DAY)).unwrap_or(0),
        )
    }

    /// Returns the current mapping and merge code version (`>= 1`).
    #[must_use]
    pub const fn merge_version(&self) -> i32 {
        self.merge_version
    }

    /// Returns the seconds to wait after the first stored page before running the first merge.
    #[must_use]
    pub const fn merge_first_wait_seconds(&self) -> u64 {
        self.merge_first_wait_seconds
    }

    /// Returns the seconds to coalesce late-arriving pages after the first merge has run.
    #[must_use]
    pub const fn merge_coalesce_wait_seconds(&self) -> u64 {
        self.merge_coalesce_wait_seconds
    }

    /// Returns the providers whose pages a refresh never fetches.
    #[must_use]
    pub const fn budgeted_providers(&self) -> &BTreeSet<Provider> {
        &self.budgeted_providers
    }

    /// Returns whether a refresh leaves `page_key` to the budgeted fetcher.
    ///
    /// Every page of a budgeted provider is left out, work and character pages alike, since
    /// they share the provider's queue and its daily budget. Emptying `BUDGETED_PROVIDERS`
    /// makes refreshes fetch them again.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::{EntityType, PageKey, Provider};
    /// use temporal_workflows::RefreshSettings;
    ///
    /// let settings = RefreshSettings::default();
    /// let work_page = PageKey::new(Provider::AniDb, EntityType::Anime, "1").expect("valid key");
    /// let character_page =
    ///     PageKey::new(Provider::AniDb, EntityType::Character, "2").expect("valid key");
    /// let mal_page = PageKey::new(Provider::Mal, EntityType::Anime, "3").expect("valid key");
    /// assert!(settings.is_budgeted_page(&work_page));
    /// assert!(settings.is_budgeted_page(&character_page));
    /// assert!(!settings.is_budgeted_page(&mal_page));
    /// assert!(!settings.with_budgeted_providers([]).is_budgeted_page(&work_page));
    /// ```
    #[must_use]
    pub fn is_budgeted_page(&self, page_key: &PageKey) -> bool {
        self.budgeted_providers.contains(&page_key.provider())
    }

    /// Sets `refresh_after_days`, returning an error if `days < 1`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidRefreshSettingsError`] when `days` is less than `1`.
    pub fn try_with_refresh_after_days(
        mut self,
        days: i64,
    ) -> Result<Self, InvalidRefreshSettingsError> {
        if days < 1 {
            return Err(InvalidRefreshSettingsError::new("refresh_after_days", days));
        }
        self.refresh_after_days = days;
        Ok(self)
    }

    /// Sets `merge_version`, returning an error if `merge_version < 1`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidRefreshSettingsError`] when `merge_version` is less than `1`.
    pub fn try_with_merge_version(
        mut self,
        merge_version: i32,
    ) -> Result<Self, InvalidRefreshSettingsError> {
        if merge_version < 1 {
            return Err(InvalidRefreshSettingsError::new(
                "merge_version",
                i64::from(merge_version),
            ));
        }
        self.merge_version = merge_version;
        Ok(self)
    }

    /// Sets `refresh_after_days` in `const` or pre-validated contexts.
    ///
    /// # Panics
    ///
    /// Panics if `days < 1`.
    #[must_use]
    pub fn with_refresh_after_days(mut self, days: i64) -> Self {
        assert!(days >= 1, "refresh_after_days must be >= 1");
        self.refresh_after_days = days;
        self
    }

    /// Sets `merge_version` in `const` or pre-validated contexts.
    ///
    /// # Panics
    ///
    /// Panics if `merge_version < 1`.
    #[must_use]
    pub fn with_merge_version(mut self, merge_version: i32) -> Self {
        assert!(merge_version >= 1, "merge_version must be >= 1");
        self.merge_version = merge_version;
        self
    }

    /// Sets the seconds to wait after the first stored page before running the first merge.
    #[must_use]
    pub fn with_merge_first_wait_seconds(mut self, seconds: u64) -> Self {
        self.merge_first_wait_seconds = seconds;
        self
    }

    /// Sets the seconds to coalesce late-arriving pages after the first merge has run.
    #[must_use]
    pub fn with_merge_coalesce_wait_seconds(mut self, seconds: u64) -> Self {
        self.merge_coalesce_wait_seconds = seconds;
        self
    }

    /// Sets the providers whose pages a refresh never fetches.
    #[must_use]
    pub fn with_budgeted_providers(
        mut self,
        budgeted_providers: impl IntoIterator<Item = Provider>,
    ) -> Self {
        self.budgeted_providers = budgeted_providers.into_iter().collect();
        self
    }

    /// Overrides the `refresh_page` start-to-close timeout for fast timeout tests.
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn with_refresh_page_timeout(mut self, timeout_seconds: u64) -> Self {
        self.refresh_page_timeout_seconds = Some(timeout_seconds);
        self
    }
}

impl Default for RefreshSettings {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds the fixed Temporal workflow ID for any entity refresh (`refresh-<entity_type>-<id>`).
///
/// # Examples
///
/// ```
/// use echora_domain::EntityType;
/// use temporal_workflows::build_refresh_entity_workflow_id;
/// use uuid::Uuid;
///
/// assert_eq!(
///     build_refresh_entity_workflow_id(EntityType::Episode, Uuid::nil()),
///     "refresh-episode-00000000-0000-0000-0000-000000000000"
/// );
/// ```
#[must_use]
pub fn build_refresh_entity_workflow_id(entity_type: EntityType, entity_id: Uuid) -> String {
    format!("refresh-{entity_type}-{entity_id}")
}

/// Builds the fixed Temporal workflow ID for a work refresh.
///
/// # Examples
///
/// ```
/// use temporal_workflows::build_refresh_anime_workflow_id;
/// use uuid::Uuid;
///
/// let anime_id = Uuid::nil();
/// assert_eq!(
///     build_refresh_anime_workflow_id(anime_id),
///     "refresh-anime-00000000-0000-0000-0000-000000000000"
/// );
/// ```
#[must_use]
pub fn build_refresh_anime_workflow_id(anime_id: Uuid) -> String {
    build_refresh_entity_workflow_id(EntityType::Anime, anime_id)
}

/// Builds the fixed Temporal workflow ID for an episode refresh.
///
/// # Examples
///
/// ```
/// use temporal_workflows::build_refresh_episode_workflow_id;
/// use uuid::Uuid;
///
/// assert_eq!(
///     build_refresh_episode_workflow_id(Uuid::nil()),
///     "refresh-episode-00000000-0000-0000-0000-000000000000"
/// );
/// ```
#[must_use]
pub fn build_refresh_episode_workflow_id(episode_id: Uuid) -> String {
    build_refresh_entity_workflow_id(EntityType::Episode, episode_id)
}

/// Builds the fixed Temporal workflow ID for a character refresh.
///
/// # Examples
///
/// ```
/// use temporal_workflows::build_refresh_character_workflow_id;
/// use uuid::Uuid;
///
/// assert_eq!(
///     build_refresh_character_workflow_id(Uuid::nil()),
///     "refresh-character-00000000-0000-0000-0000-000000000000"
/// );
/// ```
#[must_use]
pub fn build_refresh_character_workflow_id(character_id: Uuid) -> String {
    build_refresh_entity_workflow_id(EntityType::Character, character_id)
}

/// Builds the fixed Temporal workflow ID for a work's synopsis workflow.
///
/// # Examples
///
/// ```
/// use temporal_workflows::build_write_synopsis_workflow_id;
/// use uuid::Uuid;
///
/// assert_eq!(
///     build_write_synopsis_workflow_id(Uuid::nil()),
///     "synopsis-anime-00000000-0000-0000-0000-000000000000"
/// );
/// ```
#[must_use]
pub fn build_write_synopsis_workflow_id(anime_id: Uuid) -> String {
    format!("synopsis-anime-{anime_id}")
}

/// Input payload for the external `WriteSynopsisWorkflow` (ECHO-115).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct SynopsisWorkflowInput {
    /// Target work UUID.
    pub anime_id: Uuid,
    /// `RefreshTrigger` search attribute value inherited from the work refresh.
    pub trigger: RefreshTrigger,
    /// Priority key inherited from the work refresh.
    pub priority: Option<NonZeroU32>,
}

/// Typed workflow definition stub for the external `WriteSynopsisWorkflow` (ECHO-115).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WriteSynopsisWorkflow;

impl WorkflowDefinition for WriteSynopsisWorkflow {
    type Input = SynopsisWorkflowInput;
    type Output = ();

    fn name(&self) -> &'static str {
        "WriteSynopsisWorkflow"
    }
}

impl HasWorkflowDefinition for WriteSynopsisWorkflow {
    type Run = Self;
}

/// Page metadata returned by the `load_refresh_state` activity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct EntityPageSummary {
    /// Provider page reference.
    pub page_key: PageKey,
    /// Whether this page is a partial source (never fetched or merged for this entity).
    #[serde(default)]
    pub is_partial_source: bool,
    /// UTC epoch seconds when responses were last stored, or `None` if never stored.
    #[serde(default)]
    pub fetched_at_epoch_seconds: Option<i64>,
    /// Whether the page has been confirmed dead.
    #[serde(default)]
    pub is_dead: bool,
    /// UTC epoch seconds of the most recent failed fetch attempt.
    #[serde(default)]
    pub fetch_failed_at_epoch_seconds: Option<i64>,
    /// Consecutive failed fetch count since the last success.
    #[serde(default)]
    pub fetch_failures: i32,
    /// UTC epoch seconds of the provider's last "not found" answer, or `None` when it never gave
    /// one or a later fetch found the page.
    #[serde(default)]
    pub missing_last_at_epoch_seconds: Option<i64>,
}

/// Input passed to the `load_refresh_state` activity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct LoadRefreshStateInput {
    /// Catalogue entity type (`anime`, `episode`, or `character`).
    pub entity_type: EntityType,
    /// Target entity UUID.
    pub entity_id: Uuid,
}

/// Where a refresh of an entity starts, returned by [`crate::CatalogueDataPort::load_refresh_state`].
///
/// The pages decide what the refresh fetches, and a stored `merge_version` older than the
/// worker's makes the first cycle merge even when nothing is fetched.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct RefreshState {
    /// All linked pages of the entity, with their last fetch state.
    #[serde(default)]
    pub pages: Vec<EntityPageSummary>,
    /// Stored `merge_version` of the entity (`None` when never merged).
    #[serde(default)]
    pub merge_version: Option<i32>,
    /// The entity's version when the state was loaded, which every merge request raises.
    #[serde(default)]
    pub version: i64,
    /// Whether the database holds a merge request, which the refresh serves by merging.
    #[serde(default)]
    pub is_merge_requested: bool,
}

/// Output of the `load_refresh_state` activity: the entity's refresh state and worker settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct LoadRefreshStateOutput {
    /// Where the refresh starts, or `None` when the entity does not exist or is deleted.
    #[serde(default)]
    pub refresh_state: Option<RefreshState>,
    /// Worker refresh policy settings recorded deterministically in workflow history.
    #[serde(default)]
    pub refresh_settings: RefreshSettings,
}

/// Input passed to the `refresh_page` activity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RefreshPageInput {
    /// Provider page to fetch and store.
    pub page_key: PageKey,
    /// Maximum acceptable cache age (`Duration::ZERO` bypasses the HTTP cache).
    #[serde(default, rename = "max_age_seconds", with = "duration_seconds")]
    pub max_age: Duration,
}

/// Claim-check output returned by the `refresh_page` activity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RefreshPageOutput {
    /// Provider page that was refreshed.
    pub page_key: PageKey,
    /// Whether the stored response hash changed.
    #[serde(default)]
    pub has_changed: bool,
    /// Whether every fetch attempt failed (recorded on the page; does not fail the refresh).
    #[serde(default)]
    pub has_failed: bool,
    /// Whether the fetch stored non-empty responses (false for `is_not_found` or failures).
    #[serde(default)]
    pub has_stored_responses: bool,
}

/// Claim-check output returned by `merge_anime`, `merge_episode`, and `merge_character`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct MergeEntityOutput {
    /// Whether the saved record changed.
    #[serde(default)]
    pub has_changed: bool,
    /// Episode IDs newly created by `SaveAnime` that need an initial episode refresh.
    #[serde(default)]
    pub created_episode_ids: Vec<Uuid>,
    /// Existing episode IDs whose list entries changed in `SaveAnime` and need a merge.
    #[serde(default)]
    pub updated_episode_ids: Vec<Uuid>,
    /// Whether provider synopses changed compared to the current synopsis input hash.
    #[serde(default)]
    pub has_changed_synopses: bool,
}

/// Entity notified via `fetch_requested` update-with-start (work, episode, or character).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct EntityFetchTarget {
    /// Target entity type and UUID.
    pub target: RefreshTarget,
    /// Fetch request delivered atomically with `USE_EXISTING` update-with-start.
    pub fetch: FetchRequestedUpdate,
}

/// A work, episode or character whose refresh workflow a batch starts or signals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Deserialize, Serialize)]
pub struct RefreshTarget {
    /// Catalogue entity type, which picks the refresh workflow.
    pub entity_type: EntityType,
    /// Target entity UUID.
    pub entity_id: Uuid,
}

impl RefreshTarget {
    /// Creates a refresh target for `entity_id` of `entity_type`.
    #[must_use]
    pub const fn new(entity_type: EntityType, entity_id: Uuid) -> Self {
        Self {
            entity_type,
            entity_id,
        }
    }
}

/// Input passed to `start_entity_workflows` to launch top-level downstream workflows.
///
/// One batch carries plain starts and requested merges for any mix of works, episodes and
/// characters, so a work's fan-out, the sweep, the requested-merge pass and the seed load all
/// start refreshes through one path.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct StartEntityWorkflowsInput {
    /// Entities whose refresh is started with `USE_EXISTING`; a running refresh is joined.
    #[serde(default)]
    pub refresh_starts: Vec<RefreshTarget>,
    /// Entities whose refresh is sent `merge_requested` with signal-with-start.
    ///
    /// Used when an entity's inputs changed without a fetch, such as a page move, a work's
    /// changed episode list entry or a correction, since a plain start would leave a running
    /// refresh without the merge.
    #[serde(default)]
    pub merge_requests: Vec<RefreshTarget>,
    /// Entities that need a `fetch_requested` update-with-start (work, episode, or character).
    #[serde(default)]
    pub fetch_requests: Vec<EntityFetchTarget>,
    /// Per-episode airing tracker workflows started on `episode-tracking` with `USE_EXISTING`.
    #[serde(default)]
    pub episode_tracking_starts: Vec<TrackEpisodeInput>,
    /// Budgeted pages sent to their provider's fetcher with a `page_requested` signal-with-start.
    #[serde(default)]
    pub page_requests: Vec<BudgetedPage>,
    /// Work UUID whose `WriteSynopsisWorkflow` should be started, if provider synopses changed.
    #[serde(default)]
    pub synopsis_anime_id: Option<Uuid>,
    /// `RefreshTrigger` search attribute value passed to started workflows.
    #[serde(default)]
    pub trigger: RefreshTrigger,
    /// Temporal priority key (`1` = highest, `5` = lowest) passed to started workflows.
    #[serde(default)]
    pub priority: Option<NonZeroU32>,
}

impl StartEntityWorkflowsInput {
    /// Returns the total number of downstream workflow dispatch items in this request.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::EntityType;
    /// use temporal_workflows::{RefreshTarget, StartEntityWorkflowsInput};
    /// use uuid::Uuid;
    ///
    /// let input = StartEntityWorkflowsInput {
    ///     refresh_starts: vec![RefreshTarget::new(EntityType::Episode, Uuid::nil())],
    ///     synopsis_anime_id: Some(Uuid::nil()),
    ///     ..StartEntityWorkflowsInput::default()
    /// };
    /// assert_eq!(input.target_count(), 2);
    /// ```
    #[must_use]
    pub fn target_count(&self) -> usize {
        self.refresh_starts.len()
            + self.merge_requests.len()
            + self.fetch_requests.len()
            + self.episode_tracking_starts.len()
            + self.page_requests.len()
            + usize::from(self.synopsis_anime_id.is_some())
    }
}

/// Outcome recorded at the end of a refresh via `record_refresh`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize)]
pub enum RefreshOutcome {
    /// Every due page succeeded or no pages were due, and no linked page is in failure backoff.
    Succeeded,
    /// Refresh finished, but one or more fetcher-supported source pages failed or remain in backoff.
    PagesFailed,
    /// Merge, save, or refresh orchestration failed.
    Failed,
}

/// Input passed to the `record_refresh` activity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RecordRefreshInput {
    /// Catalogue entity type (`anime`, `episode`, or `character`).
    pub entity_type: EntityType,
    /// Target entity UUID.
    pub entity_id: Uuid,
    /// Final refresh outcome.
    pub outcome: RefreshOutcome,
    /// How long until the entity is next due, which `RecordRefresh` adds to `now()`.
    ///
    /// The workflow computes it from the entity's pages (`compute_refresh_after`); a `Failed`
    /// outcome ignores it, since `RecordRefresh` then applies its own backoff.
    #[serde(rename = "refresh_after_seconds", with = "duration_seconds")]
    pub refresh_after: Duration,
    /// The version the refresh loaded, stored as the entity's `refreshed_version`, or `None`
    /// when it failed before loading one; `RecordRefresh` then stores the current version.
    #[serde(default)]
    pub loaded_version: Option<i64>,
    /// Every page the refresh fetches was stored but the entity could not merge, so a merge
    /// request still at `loaded_version` is cleared. A `Failed` outcome ignores it.
    #[serde(default)]
    pub has_nothing_to_merge: bool,
}

/// Update payload requesting specific provider pages (`fetch_requested`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FetchRequestedUpdate {
    /// Providers requested to refresh (empty means all non-dead fetcher-supported source pages).
    #[serde(default)]
    pub providers: Vec<Provider>,
    /// Maximum acceptable cache age (`Duration::ZERO` always fetches).
    #[serde(default, rename = "max_age_seconds", with = "duration_seconds")]
    pub max_age: Duration,
    /// Priority key requested by the caller (`1..=5`, `None` keeps current priority).
    #[serde(default)]
    pub priority: Option<NonZeroU32>,
}

/// Final summary returned by `RefreshAnimeWorkflow::run`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RefreshAnimeOutcome {
    /// Target work UUID.
    pub anime_id: Uuid,
    /// Number of `refresh_page` calls completed.
    pub pages_refreshed: usize,
    /// Number of `refresh_page` calls that ended in page failure during this run.
    pub pages_failed: usize,
    /// Number of `merge_anime` executions performed.
    pub merges_run: usize,
    /// Number of episode workflow dispatch requests sent via `start_entity_workflows`.
    pub episode_workflows_started: usize,
    /// Whether `WriteSynopsisWorkflow` was requested after all pages settled.
    pub synopsis_workflow_started: bool,
    /// Final outcome recorded via `record_refresh`, or `None` when the work was gone when the
    /// last cycle loaded it, so that cycle recorded nothing.
    pub final_outcome: Option<RefreshOutcome>,
}

/// Input passed when starting `RefreshAnimeWorkflow`, `RefreshEpisodeWorkflow` or `RefreshCharacterWorkflow`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RefreshEntityInput {
    /// Target work, episode or character UUID.
    pub entity_id: Uuid,
    /// `RefreshTrigger` search attribute value (`user`, `episode`, `review`, `fanout`, `sweep`, `seed`, `remerge`).
    #[serde(default)]
    pub trigger: RefreshTrigger,
    /// Initial priority key (`1..=5`, `None` uses `trigger.default_priority_key()`).
    #[serde(default)]
    pub priority: Option<NonZeroU32>,
    /// Whether the entity's pages were recently relinked and require a merge even without fetches.
    #[serde(default)]
    pub pages_relinked: bool,
}

/// Final summary returned by `RefreshEpisodeWorkflow::run` and `RefreshCharacterWorkflow::run`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct RefreshEntityOutcome {
    /// Target episode or character UUID.
    pub entity_id: Uuid,
    /// Number of `refresh_page` calls completed.
    pub pages_refreshed: usize,
    /// Number of `refresh_page` calls that ended in page failure during this run.
    pub pages_failed: usize,
    /// Number of merge executions performed.
    pub merges_run: usize,
    /// Final outcome recorded via `record_refresh`, or `None` when the entity was gone when
    /// the last cycle loaded it, so that cycle recorded nothing.
    pub final_outcome: Option<RefreshOutcome>,
}
