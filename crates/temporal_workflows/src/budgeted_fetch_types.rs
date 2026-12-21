//! Payloads, pause rules and limits of `FetchBudgetedPagesWorkflow`.

use std::time::{Duration, SystemTime};

use echora_domain::{EntityType, PageKey, Provider};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::refresh_types::{EntityPageSummary, RefreshSettings, duration_seconds};
use crate::refresh_workflow::is_page_due;
use crate::{SECONDS_PER_DAY, has_page_fetcher};

/// Most pages one run fetches before it continues as new.
///
/// At 200 pages a day a run lasts about two and a half hours, so a deploy or a changed
/// `BUDGETED_PROVIDERS` takes effect within that time. A larger batch would also fetch pages
/// from an older due list.
pub const BUDGETED_FETCH_BATCH_SIZE: u32 = 20;

/// Longest timer wait in one run before the fetcher continues as new.
///
/// A run waits this long when nothing is due or fetching is paused. Each new run lists the due
/// pages again on the current worker build, so newly due pages and deploys are picked up within the
/// hour. A shorter wait would only add empty runs.
pub const BUDGETED_FETCH_CHECK_INTERVAL: Duration = Duration::from_hours(1);

/// Most pages users can have waiting in front of the due pages.
///
/// Requests are carried through every continue-as-new, so the cap keeps the workflow input far
/// below Temporal's 512 KB payload warning. It holds five days of a 200-a-day budget. A page
/// beyond it is still fetched in due order.
pub const MAX_PENDING_PAGE_REQUESTS: usize = 1_000;

/// First wait after a provider blocks the client.
///
/// `AniDB` publishes no ban length, and its staff say that a request sent during a ban may extend
/// it. A whole day without requests costs under 1% of a full round of its pages, while an
/// earlier retry could prolong the ban.
pub const FIRST_PROVIDER_PAUSE: Duration = Duration::from_secs(SECONDS_PER_DAY.unsigned_abs());

/// Longest wait between two attempts while a provider keeps blocking the client.
///
/// Waits double after each refused attempt. Staff describe bans lasting from minutes to days, so
/// a week leaves room for the longest of them without giving up on the provider.
pub const MAX_PROVIDER_PAUSE: Duration = Duration::from_secs(7 * SECONDS_PER_DAY.unsigned_abs());

/// Failed fetches in a row that pause fetching from a provider.
///
/// A failed fetch is one the provider leaves unanswered or answers with an error. A provider can
/// enforce a ban by not answering. An error answer, such as `AniDB`'s refusal of an
/// unknown client, repeats on every request until a setting is fixed. One or two failures are
/// ordinary trouble, and each failed page waits out its own backoff, so three failures always
/// concern different pages.
pub const PROVIDER_FAILURES_BEFORE_PAUSE: u32 = 3;

/// A budgeted provider's work page and the work it merges into.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct BudgetedPage {
    /// Provider page to fetch.
    pub page_key: PageKey,
    /// Work that merges the page once it changed.
    pub anime_id: Uuid,
}

/// Output of the `list_budgeted_pages` activity: the next pages and the worker's page age limit.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct BudgetedPageBatch {
    /// Due pages, never-fetched first, then oldest fetch.
    pub due_pages: Vec<BudgetedPage>,
    /// Age a stored page must reach before it is fetched again (`REFRESH_AFTER_DAYS`).
    #[serde(rename = "refresh_after_seconds", with = "duration_seconds")]
    pub refresh_after: Duration,
}

/// Whether fetching from a provider is paused, and its refusals in a row.
///
/// Travels in the workflow input, so neither a restart nor a deploy shortens a pause.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ProviderPause {
    /// When the next fetch may start, or `None` while the provider answers.
    #[serde(default)]
    pub paused_until: Option<SystemTime>,
    /// Pauses in a row without an answered fetch between them.
    #[serde(default)]
    pub consecutive_pauses: u32,
    /// Fetches in a row the provider left unanswered or answered with an error.
    #[serde(default)]
    pub provider_failures: u32,
}

impl ProviderPause {
    /// Starts a pause twice as long as the previous one and returns its length.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::SystemTime;
    ///
    /// use temporal_workflows::{FIRST_PROVIDER_PAUSE, MAX_PROVIDER_PAUSE, ProviderPause};
    ///
    /// let now = SystemTime::UNIX_EPOCH;
    /// let mut pause = ProviderPause::default();
    /// assert_eq!(pause.start_pause(now), FIRST_PROVIDER_PAUSE);
    /// assert_eq!(pause.start_pause(now), FIRST_PROVIDER_PAUSE * 2);
    /// assert_eq!(pause.start_pause(now), FIRST_PROVIDER_PAUSE * 4);
    /// assert_eq!(pause.start_pause(now), MAX_PROVIDER_PAUSE);
    /// ```
    pub fn start_pause(&mut self, now: SystemTime) -> Duration {
        let pause_length = FIRST_PROVIDER_PAUSE
            .saturating_mul(2_u32.saturating_pow(self.consecutive_pauses))
            .min(MAX_PROVIDER_PAUSE);
        self.consecutive_pauses = self.consecutive_pauses.saturating_add(1);
        self.paused_until = Some(now + pause_length);
        pause_length
    }

    /// Counts a failed fetch and pauses once [`PROVIDER_FAILURES_BEFORE_PAUSE`] is reached.
    ///
    /// A failed fetch is one the provider left unanswered or answered with an error. The count
    /// stays at the limit until a fetch is answered, so a single failure after a pause starts the
    /// next, longer one. Returns the length of a started pause.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::SystemTime;
    ///
    /// use temporal_workflows::{FIRST_PROVIDER_PAUSE, ProviderPause};
    ///
    /// let now = SystemTime::UNIX_EPOCH;
    /// let mut pause = ProviderPause::default();
    /// assert_eq!(pause.record_provider_failure(now), None);
    /// assert_eq!(pause.record_provider_failure(now), None);
    /// assert_eq!(pause.record_provider_failure(now), Some(FIRST_PROVIDER_PAUSE));
    /// assert_eq!(pause.record_provider_failure(now), Some(FIRST_PROVIDER_PAUSE * 2));
    /// ```
    pub fn record_provider_failure(&mut self, now: SystemTime) -> Option<Duration> {
        self.provider_failures = self.provider_failures.saturating_add(1);
        (self.provider_failures >= PROVIDER_FAILURES_BEFORE_PAUSE).then(|| self.start_pause(now))
    }

    /// Returns how long fetching stays paused at `now`, or `None` when it may continue.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::time::SystemTime;
    ///
    /// use temporal_workflows::{FIRST_PROVIDER_PAUSE, ProviderPause};
    ///
    /// let now = SystemTime::UNIX_EPOCH;
    /// let mut pause = ProviderPause::default();
    /// assert_eq!(pause.find_remaining_pause(now), None);
    /// pause.start_pause(now);
    /// assert_eq!(pause.find_remaining_pause(now), Some(FIRST_PROVIDER_PAUSE));
    /// assert_eq!(pause.find_remaining_pause(now + FIRST_PROVIDER_PAUSE), None);
    /// ```
    #[must_use]
    pub fn find_remaining_pause(&self, now: SystemTime) -> Option<Duration> {
        self.paused_until?
            .duration_since(now)
            .ok()
            .filter(|remaining| !remaining.is_zero())
    }
}

/// Input of `FetchBudgetedPagesWorkflow`, carried through each continue-as-new.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FetchBudgetedPagesInput {
    /// Provider whose pages the workflow fetches.
    pub provider: Provider,
    /// Pages of works users opened, fetched before the due pages.
    #[serde(default)]
    pub requested_pages: Vec<BudgetedPage>,
    /// The provider's current pause and refusal counts.
    #[serde(default)]
    pub provider_pause: ProviderPause,
}

impl FetchBudgetedPagesInput {
    /// Creates the input of a fetcher that has no requests and is not paused.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::Provider;
    /// use temporal_workflows::{FetchBudgetedPagesInput, ProviderPause};
    ///
    /// let input = FetchBudgetedPagesInput::new(Provider::AniDb);
    /// assert!(input.requested_pages.is_empty());
    /// assert_eq!(input.provider_pause, ProviderPause::default());
    /// ```
    #[must_use]
    pub fn new(provider: Provider) -> Self {
        Self {
            provider,
            requested_pages: Vec::new(),
            provider_pause: ProviderPause::default(),
        }
    }
}

/// Builds the fixed workflow ID of a provider's budgeted fetcher (`budgeted-fetch-<provider>`).
///
/// # Examples
///
/// ```
/// use echora_domain::Provider;
/// use temporal_workflows::build_budgeted_fetch_workflow_id;
///
/// assert_eq!(
///     build_budgeted_fetch_workflow_id(Provider::AniDb),
///     "budgeted-fetch-anidb"
/// );
/// ```
#[must_use]
pub fn build_budgeted_fetch_workflow_id(provider: Provider) -> String {
    format!("budgeted-fetch-{provider}")
}

/// Returns whether the provider answered "not found" for `page` within `refresh_after_days`.
///
/// A budgeted provider's requests are counted, and asking for a page it does not have again the
/// same day can get the client banned, so such a page waits as long as a stored one. Refreshes of
/// other providers keep asking at once, since their requests are not counted.
///
/// # Examples
///
/// ```
/// use echora_domain::{EntityType, PageKey, Provider};
/// use temporal_workflows::{EntityPageSummary, has_recent_missing_answer};
///
/// let now = 1_700_000_000;
/// let page = EntityPageSummary {
///     page_key: PageKey::new(Provider::AniDb, EntityType::Anime, "41").expect("valid page key"),
///     is_partial_source: false,
///     fetched_at_epoch_seconds: None,
///     is_dead: false,
///     fetch_failed_at_epoch_seconds: None,
///     fetch_failures: 0,
///     missing_last_at_epoch_seconds: Some(now - 86_400),
/// };
/// assert!(has_recent_missing_answer(&page, now, 7));
/// assert!(!has_recent_missing_answer(&page, now + 7 * 86_400, 7));
/// ```
#[must_use]
pub fn has_recent_missing_answer(
    page: &EntityPageSummary,
    now_epoch_seconds: i64,
    refresh_after_days: i64,
) -> bool {
    page.missing_last_at_epoch_seconds
        .is_some_and(|missing_last_at| {
            now_epoch_seconds.saturating_sub(missing_last_at)
                < refresh_after_days.saturating_mul(SECONDS_PER_DAY)
        })
}

/// Selects a work's due pages that are left to the budgeted fetcher.
///
/// A budgeted page of a provider without a work-page fetcher is left out, since no worker
/// would take its fetch, and so is a page the provider recently answered as not found
/// ([`has_recent_missing_answer`]).
///
/// # Examples
///
/// ```
/// use echora_domain::{EntityType, PageKey, Provider};
/// use temporal_workflows::{EntityPageSummary, RefreshSettings, select_due_budgeted_pages};
/// use uuid::Uuid;
///
/// let now = 1_700_000_000;
/// let build_page = |provider, fetched_at| EntityPageSummary {
///     page_key: PageKey::new(provider, EntityType::Anime, "1").expect("valid page key"),
///     is_partial_source: false,
///     fetched_at_epoch_seconds: fetched_at,
///     is_dead: false,
///     fetch_failed_at_epoch_seconds: None,
///     fetch_failures: 0,
///     missing_last_at_epoch_seconds: None,
/// };
/// let settings = RefreshSettings::default();
/// let select = |page| select_due_budgeted_pages(Uuid::nil(), &[page], now, &settings);
///
/// assert_eq!(select(build_page(Provider::AniDb, None)).len(), 1);
/// let missing_page = EntityPageSummary {
///     missing_last_at_epoch_seconds: Some(now - 60),
///     ..build_page(Provider::AniDb, None)
/// };
/// assert!(select(missing_page).is_empty());
/// assert!(select(build_page(Provider::AniDb, Some(now - 60))).is_empty());
/// assert!(select(build_page(Provider::Mal, None)).is_empty());
/// ```
#[must_use]
pub fn select_due_budgeted_pages(
    anime_id: Uuid,
    pages: &[EntityPageSummary],
    now_epoch_seconds: i64,
    settings: &RefreshSettings,
) -> Vec<BudgetedPage> {
    pages
        .iter()
        .filter(|page| {
            settings.is_budgeted_page(&page.page_key)
                && has_page_fetcher(page.page_key.provider(), EntityType::Anime)
                && is_page_due(page, now_epoch_seconds, settings.refresh_after_days())
                && !has_recent_missing_answer(
                    page,
                    now_epoch_seconds,
                    settings.refresh_after_days(),
                )
        })
        .map(|page| BudgetedPage {
            page_key: page.page_key.clone(),
            anime_id,
        })
        .collect()
}
