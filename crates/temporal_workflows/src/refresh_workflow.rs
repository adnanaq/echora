//! Deterministic entity refresh orchestration shared by work, episode, and character workflows.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::num::NonZeroU32;
use std::pin::Pin;
use std::task::Poll;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use echora_domain::{EntityType, PageKey, Provider};
use futures::FutureExt as _;
use futures::future::OptionFuture;
use temporalio_common::data_converters::{
    GenericPayloadConverter as _, PayloadConverter, RawValue, SerializationContext,
    SerializationContextData, TemporalDeserializable,
};
use temporalio_common::{Priority, RetryPolicy};
use temporalio_macros::{workflow, workflow_methods};
use temporalio_sdk::workflows::{WorkflowImplementation, select};
use temporalio_sdk::{
    ActivityOptions, ApplicationFailure, CancellableFuture, SyncWorkflowContext, WorkflowContext,
    WorkflowContextView, WorkflowResult,
};
use temporalio_workflow::{
    ActivityExecutionError, TimerResult, WorkflowCancellationToken, WorkflowTermination,
};
use tracing::{Level, event};
use uuid::Uuid;

use crate::activities::{ProviderActivities, UpdateServiceActivities};
use crate::refresh_types::{
    EntityPageSummary, FetchRequestedUpdate, ListEntityPagesInput, ListEntityPagesOutput,
    MAX_PAGE_RETRY_BACKOFF_HOURS, MAX_PRIORITY_KEY, MIN_PRIORITY_KEY, MergeEntityOutput,
    RecordRefreshInput, RefreshAnimeInput, RefreshAnimeOutcome, RefreshEntityInput,
    RefreshEntityOutcome, RefreshOutcome, RefreshPageInput, RefreshPageOutput, RefreshSettings,
    RefreshTrigger, SECONDS_PER_DAY, StartEntityWorkflowsInput, validate_priority_key,
};
use crate::{UPDATE_SERVICE_TASK_QUEUE, WorkerQueueSpec, has_page_fetcher};

/// Seconds in one hour, used to convert backoff hours into seconds.
const SECONDS_PER_HOUR: i64 = 3_600;

/// Largest exponent for `2^failures` hours before clamping to [`MAX_PAGE_RETRY_BACKOFF_HOURS`].
///
/// `2^10 = 1024` already exceeds 168 hours (one week), preventing integer shift overflow.
const MAX_BACKOFF_EXPONENT: u32 = 10;

/// Start-to-close timeout for `list_pages` (`docs/architecture/update_service.md`).
const LIST_PAGES_TIMEOUT: Duration = Duration::from_secs(30);

/// Start-to-close timeout for `refresh_page` (browser-crawled pages can take minutes).
const REFRESH_PAGE_TIMEOUT: Duration = Duration::from_secs(300);

/// Heartbeat timeout for `refresh_page`, matching `docs/architecture/update_service.md`.
const REFRESH_PAGE_HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(60);

/// Start-to-close timeout for `record_page_failure`.
const RECORD_PAGE_FAILURE_TIMEOUT: Duration = Duration::from_secs(30);

/// Start-to-close timeout for `merge_anime`, `merge_episode`, and `merge_character`,
/// including in-attempt `ABORTED` retries.
const MERGE_ENTITY_TIMEOUT: Duration = Duration::from_secs(120);

/// Start-to-close timeout for `start_entity_workflows` batches.
const START_WORKFLOWS_TIMEOUT: Duration = Duration::from_secs(60);

/// Start-to-close timeout for `record_refresh`.
const RECORD_REFRESH_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum attempts per activity under Temporal's exponential retry policy.
const STANDARD_MAX_ATTEMPTS: u32 = 5;

/// Returns the standard 5-attempt exponential retry policy for Update Service activities.
fn standard_retry_policy() -> RetryPolicy {
    RetryPolicy::builder()
        .maximum_attempts(STANDARD_MAX_ATTEMPTS)
        .build()
}

/// Resolves an optional priority key override against `trigger`'s default priority key.
#[must_use]
fn resolve_priority_key(priority_key: Option<NonZeroU32>, trigger: RefreshTrigger) -> u32 {
    priority_key.map_or_else(
        || trigger.default_priority_key(),
        |key| key.get().clamp(MIN_PRIORITY_KEY, MAX_PRIORITY_KEY),
    )
}

/// Validates a `fetch_requested` update payload inside `#[update_validator]`.
pub(crate) fn validate_fetch_request(
    request: &FetchRequestedUpdate,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    validate_priority_key(request.priority).map_err(Into::into)
}

/// Decodes a deferred [`RawValue`] workflow start input inside `#[run]`.
fn decode_raw_workflow_input<T: TemporalDeserializable + 'static>(
    converter: &PayloadConverter,
    raw_input: RawValue,
) -> Result<T, String> {
    let context_data = SerializationContextData::None;
    let ser_ctx = SerializationContext::new(&context_data, converter);
    converter
        .from_payloads(&ser_ctx, raw_input.payloads)
        .map_err(|err| err.to_string())
}

/// Builds Temporal `Priority` metadata for a task (`1` = highest, `3` = default).
///
/// Attaches `trigger.fairness_key()` and `trigger.fairness_weight()` so priority-3
/// background triggers (`fanout`, `sweep`, `seed`) share provider queues evenly.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroU32;
///
/// use temporal_workflows::{RefreshTrigger, build_priority};
///
/// let priority = build_priority(None, RefreshTrigger::Sweep);
/// assert_eq!(priority.priority_key, Some(3));
/// assert_eq!(priority.fairness_key.as_deref(), Some("sweep"));
/// assert_eq!(priority.fairness_weight, Some(1.0));
///
/// let clamped = build_priority(NonZeroU32::new(9), RefreshTrigger::User);
/// assert_eq!(clamped.priority_key, Some(5));
/// assert_eq!(clamped.fairness_weight, None);
/// ```
#[must_use]
pub fn build_priority(priority_key: Option<NonZeroU32>, trigger: RefreshTrigger) -> Priority {
    Priority::builder()
        .priority_key(resolve_priority_key(priority_key, trigger))
        .fairness_key(trigger.fairness_key())
        .maybe_fairness_weight(trigger.fairness_weight())
        .build()
}

/// Selects the highest (numerically lowest) priority key among two optional overrides.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroU32;
///
/// use temporal_workflows::merge_priority;
///
/// assert_eq!(
///     merge_priority(NonZeroU32::new(3), NonZeroU32::new(1)),
///     NonZeroU32::new(1)
/// );
/// assert_eq!(merge_priority(None, NonZeroU32::new(2)), NonZeroU32::new(2));
/// ```
#[must_use]
pub fn merge_priority(
    current: Option<NonZeroU32>,
    incoming: Option<NonZeroU32>,
) -> Option<NonZeroU32> {
    match (current, incoming) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(priority), None) | (None, Some(priority)) => Some(priority),
        (None, None) => None,
    }
}

/// Builds standard `ActivityOptions` for activities running on `update-service`.
fn build_update_service_activity_options(
    timeout: Duration,
    priority_key: Option<NonZeroU32>,
    trigger: RefreshTrigger,
    cancellation_token: Option<WorkflowCancellationToken>,
) -> ActivityOptions {
    ActivityOptions::with_start_to_close_timeout(timeout)
        .task_queue(UPDATE_SERVICE_TASK_QUEUE)
        .retry_policy(standard_retry_policy())
        .priority(build_priority(priority_key, trigger))
        .maybe_cancellation_token(cancellation_token)
        .build()
}

/// Converts a workflow `SystemTime` into UTC epoch seconds.
fn to_epoch_seconds(timestamp: Option<SystemTime>) -> i64 {
    timestamp
        .and_then(|ts| ts.duration_since(UNIX_EPOCH).ok())
        .and_then(|duration| i64::try_from(duration.as_secs()).ok())
        .unwrap_or(0)
}

/// Computes the exponential failure retry backoff in seconds, capped at one week (168h).
///
/// # Examples
///
/// ```
/// use temporal_workflows::compute_page_backoff_seconds;
///
/// assert_eq!(compute_page_backoff_seconds(1), 7_200);
/// assert_eq!(compute_page_backoff_seconds(20), 168 * 3_600);
/// ```
#[must_use]
pub fn compute_page_backoff_seconds(fetch_failures: i32) -> i64 {
    if fetch_failures <= 0 {
        return 0;
    }
    let exponent = u32::try_from(fetch_failures).unwrap_or(MAX_BACKOFF_EXPONENT);
    let hours = 1_i64
        .checked_shl(exponent.min(MAX_BACKOFF_EXPONENT))
        .unwrap_or(MAX_PAGE_RETRY_BACKOFF_HOURS)
        .min(MAX_PAGE_RETRY_BACKOFF_HOURS);
    hours * SECONDS_PER_HOUR
}

/// Evaluates whether a source page is due for refresh at `now_epoch_seconds`.
///
/// # Examples
///
/// ```
/// use echora_domain::{EntityType, PageKey, Provider};
/// use temporal_workflows::{EntityPageSummary, is_page_due};
///
/// let page = EntityPageSummary {
///     page_key: PageKey::new(Provider::Mal, EntityType::Anime, "1").expect("valid page key"),
///     is_partial_source: false,
///     fetched_at_epoch_seconds: None,
///     is_dead: false,
///     fetch_failed_at_epoch_seconds: None,
///     fetch_failures: 0,
/// };
/// assert!(is_page_due(&page, 1_700_000_000, 7));
/// ```
#[must_use]
pub fn is_page_due(
    page: &EntityPageSummary,
    now_epoch_seconds: i64,
    refresh_after_days: i64,
) -> bool {
    if page.is_partial_source || page.is_dead {
        return false;
    }

    if let Some(failed_at) = page.fetch_failed_at_epoch_seconds
        && page.fetch_failures > 0
    {
        let retry_at = failed_at.saturating_add(compute_page_backoff_seconds(page.fetch_failures));
        if now_epoch_seconds < retry_at {
            return false;
        }
    }

    match page.fetched_at_epoch_seconds {
        None => true,
        Some(fetched_at) => {
            now_epoch_seconds.saturating_sub(fetched_at)
                >= refresh_after_days.saturating_mul(SECONDS_PER_DAY)
        }
    }
}

/// Evaluates whether a page should be refreshed due to a `fetch_requested` update.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroU32;
/// use std::time::Duration;
///
/// use echora_domain::{EntityType, PageKey, Provider};
/// use temporal_workflows::{EntityPageSummary, FetchRequestedUpdate, matches_fetch_request};
///
/// let page = EntityPageSummary {
///     page_key: PageKey::new(Provider::Kitsu, EntityType::Anime, "1").expect("valid page key"),
///     is_partial_source: false,
///     fetched_at_epoch_seconds: Some(1_700_000_000),
///     is_dead: false,
///     fetch_failed_at_epoch_seconds: None,
///     fetch_failures: 0,
/// };
/// let signal = FetchRequestedUpdate {
///     providers: vec![Provider::Kitsu],
///     max_age: Duration::ZERO,
///     priority: NonZeroU32::new(1),
/// };
/// assert!(matches_fetch_request(&page, &signal, 1_700_000_010));
/// ```
#[must_use]
pub fn matches_fetch_request(
    page: &EntityPageSummary,
    request: &FetchRequestedUpdate,
    now_epoch_seconds: i64,
) -> bool {
    if page.is_partial_source || page.is_dead {
        return false;
    }
    if !request.providers.is_empty() && !request.providers.contains(&page.page_key.provider()) {
        return false;
    }
    if request.max_age.is_zero() {
        return true;
    }
    let max_age_seconds = i64::try_from(request.max_age.as_secs()).unwrap_or(i64::MAX);
    match page.fetched_at_epoch_seconds {
        None => true,
        Some(fetched_at) => now_epoch_seconds.saturating_sub(fetched_at) >= max_age_seconds,
    }
}

/// Lists the providers of `pages` that [`select_pages_to_refresh`] skips, each once.
///
/// These providers have no fetcher for that page's [`EntityType`], so their pages are never
/// refreshed. The workflow logs them on each cycle, which tells a refresh that skipped pages
/// apart from one where nothing was due.
///
/// # Examples
///
/// ```
/// use echora_domain::{EntityType, PageKey, Provider};
/// use temporal_workflows::{EntityPageSummary, find_providers_without_page_fetcher};
///
/// let build_page = |provider, entity_type, address| EntityPageSummary {
///     page_key: PageKey::new(provider, entity_type, address).expect("valid page key"),
///     is_partial_source: false,
///     fetched_at_epoch_seconds: None,
///     is_dead: false,
///     fetch_failed_at_epoch_seconds: None,
///     fetch_failures: 0,
/// };
/// let pages = [
///     build_page(Provider::Mal, EntityType::Episode, "1:1"),
///     build_page(Provider::AniDb, EntityType::Episode, "2"),
/// ];
/// assert_eq!(find_providers_without_page_fetcher(&pages), vec![Provider::AniDb]);
/// ```
#[must_use]
pub fn find_providers_without_page_fetcher(pages: &[EntityPageSummary]) -> Vec<Provider> {
    pages
        .iter()
        .filter(|page| !has_page_fetcher(page.page_key.provider(), page.page_key.entity_type()))
        .map(|page| page.page_key.provider())
        .collect::<BTreeSet<Provider>>()
        .into_iter()
        .collect()
}

/// Selects the deduplicated list of [`RefreshPageInput`] tasks to run.
///
/// Pages whose `(provider, entity_type)` lacks a fetcher in [`has_page_fetcher`] are never
/// selected.
///
/// # Examples
///
/// ```
/// use echora_domain::{EntityType, PageKey, Provider};
/// use temporal_workflows::{EntityPageSummary, select_pages_to_refresh};
///
/// let build_page = |provider, address| EntityPageSummary {
///     page_key: PageKey::new(provider, EntityType::Anime, address).expect("valid page key"),
///     is_partial_source: false,
///     fetched_at_epoch_seconds: None,
///     is_dead: false,
///     fetch_failed_at_epoch_seconds: None,
///     fetch_failures: 0,
/// };
/// let pages = [build_page(Provider::Mal, "1"), build_page(Provider::Ann, "2")];
/// let selected = select_pages_to_refresh(&pages, 1_700_000_000, 7, &[], true);
/// assert_eq!(selected.len(), 1);
/// assert_eq!(selected[0].page_key.provider(), Provider::Mal);
/// ```
#[must_use]
pub fn select_pages_to_refresh(
    pages: &[EntityPageSummary],
    now_epoch_seconds: i64,
    refresh_after_days: i64,
    requests: &[FetchRequestedUpdate],
    include_due_pages: bool,
) -> Vec<RefreshPageInput> {
    let mut selected: BTreeMap<PageKey, Duration> = BTreeMap::new();
    let default_max_age = Duration::from_secs(
        u64::try_from(refresh_after_days.max(0).saturating_mul(SECONDS_PER_DAY)).unwrap_or(0),
    );

    for page in pages
        .iter()
        .filter(|page| has_page_fetcher(page.page_key.provider(), page.page_key.entity_type()))
    {
        if include_due_pages && is_page_due(page, now_epoch_seconds, refresh_after_days) {
            selected.insert(page.page_key.clone(), default_max_age);
        }
        for request in requests {
            if matches_fetch_request(page, request, now_epoch_seconds) {
                selected
                    .entry(page.page_key.clone())
                    .and_modify(|existing| *existing = (*existing).min(request.max_age))
                    .or_insert(request.max_age);
            }
        }
    }

    selected
        .into_iter()
        .map(|(page_key, max_age)| RefreshPageInput { page_key, max_age })
        .collect()
}

/// Returns whether `entity_type` can merge given whether at least one source page has responses.
///
/// Episodes can merge from `episode_list_entry` rows even with zero fetched episode pages,
/// whereas works and characters require at least one non-dead source page with stored responses.
const fn can_merge_entity(entity_type: EntityType, has_stored_source_page: bool) -> bool {
    match entity_type {
        EntityType::Episode => true,
        EntityType::Anime | EntityType::Character => has_stored_source_page,
    }
}

/// State machine for dispatching `WriteSynopsisWorkflow` after an anime refresh settles.
enum SynopsisDispatchState {
    NotNeeded,
    Pending { already_started: bool },
    Started,
}

impl SynopsisDispatchState {
    fn mark_pending(&mut self) {
        let already_started = self.was_started();
        *self = Self::Pending { already_started };
    }

    const fn is_pending(&self) -> bool {
        matches!(self, Self::Pending { .. })
    }

    fn record_dispatch(&mut self, started_any: bool) {
        let already_started = self.was_started();
        *self = if started_any || already_started {
            Self::Started
        } else {
            Self::NotNeeded
        };
    }

    const fn was_started(&self) -> bool {
        matches!(
            self,
            Self::Started
                | Self::Pending {
                    already_started: true
                }
        )
    }
}

/// Tracks accumulated progress and merge state across an entity refresh run.
struct RefreshProgress {
    pages_refreshed: usize,
    pages_failed: usize,
    merges_run: usize,
    episode_workflows_started: usize,
    synopsis_state: SynopsisDispatchState,
    pending_merge: bool,
    has_stored_source_page: bool,
    unresolved_failed_pages: BTreeSet<PageKey>,
}

impl RefreshProgress {
    fn new() -> Self {
        Self {
            pages_refreshed: 0,
            pages_failed: 0,
            merges_run: 0,
            episode_workflows_started: 0,
            synopsis_state: SynopsisDispatchState::NotNeeded,
            pending_merge: false,
            has_stored_source_page: false,
            unresolved_failed_pages: BTreeSet::new(),
        }
    }

    /// Refreshes stored-page availability and failed-page backoff tracking from `pages`.
    fn sync_from_listed_pages(&mut self, pages: &[EntityPageSummary]) {
        self.has_stored_source_page = pages.iter().any(|page| {
            !page.is_partial_source && !page.is_dead && page.fetched_at_epoch_seconds.is_some()
        });
        let active_fetchable_keys: BTreeSet<&PageKey> = pages
            .iter()
            .filter(|page| {
                !page.is_partial_source
                    && !page.is_dead
                    && has_page_fetcher(page.page_key.provider(), page.page_key.entity_type())
            })
            .map(|page| &page.page_key)
            .collect();
        self.unresolved_failed_pages
            .retain(|page_key| active_fetchable_keys.contains(page_key));
        for page in pages {
            if active_fetchable_keys.contains(&page.page_key)
                && page.fetch_failures > 0
                && page.fetch_failed_at_epoch_seconds.is_some()
            {
                self.unresolved_failed_pages.insert(page.page_key.clone());
            }
        }
    }
}

/// Error returned from the inner refresh body distinguishing `record_refresh` failures.
enum RefreshBodyError {
    /// A step before `record_refresh` failed or was cancelled; `record_refresh(Failed)` still runs.
    NeedsFailureRecord(WorkflowTermination),
    /// `record_refresh` itself failed; propagate without calling it a second time.
    RecordRefreshFailed(WorkflowTermination),
}

/// Shared mutable state embedded inside anime, episode, and character refresh workflows.
#[derive(Debug)]
pub(crate) struct RefreshCoreState {
    pub(crate) raw_input: Option<RawValue>,
    pub(crate) current_priority: Option<NonZeroU32>,
    pub(crate) merge_requested: bool,
    pub(crate) pending_fetch_requests: Vec<FetchRequestedUpdate>,
}

impl RefreshCoreState {
    /// Initializes shared workflow state with deferred `raw_input` decoding.
    pub(crate) const fn from_raw(raw_input: RawValue) -> Self {
        Self {
            raw_input: Some(raw_input),
            current_priority: None,
            merge_requested: false,
            pending_fetch_requests: Vec::new(),
        }
    }

    /// Merges the validated start input's priority into `current_priority`.
    pub(crate) fn apply_initial_priority(&mut self, input: &RefreshEntityInput) {
        let initial_priority = NonZeroU32::new(resolve_priority_key(input.priority, input.trigger));
        self.current_priority = merge_priority(self.current_priority, initial_priority);
    }

    /// Enqueues a `fetch_requested` update and promotes `current_priority` when higher.
    pub(crate) fn apply_fetch_requested(&mut self, request: FetchRequestedUpdate) {
        self.current_priority = merge_priority(self.current_priority, request.priority);
        self.pending_fetch_requests.push(request);
    }

    /// Marks that the entity needs another merge before the workflow finishes.
    pub(crate) fn apply_merge_requested(&mut self) {
        self.merge_requested = true;
    }
}

/// Trait implemented by refresh workflows so anime, episode, and character runs share one engine.
pub(crate) trait EntityRefreshWorkflowState: WorkflowImplementation + Sized {
    const ENTITY_TYPE: EntityType;
    fn core_state(&self) -> &RefreshCoreState;
    fn core_state_mut(&mut self) -> &mut RefreshCoreState;
}

/// Internal summary returned by [`run_entity_refresh`] for workflow-specific output mapping.
pub(crate) struct SharedRefreshSummary {
    pub(crate) outcome: RefreshEntityOutcome,
    pub(crate) episode_workflows_started: usize,
    pub(crate) synopsis_workflow_started: bool,
}

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod workflow_impl {
    use super::{
        EntityRefreshWorkflowState, EntityType, FetchRequestedUpdate, RawValue, RefreshAnimeInput,
        RefreshAnimeOutcome, RefreshCoreState, SyncWorkflowContext, WorkflowContext,
        WorkflowContextView, WorkflowResult, run_entity_refresh, validate_fetch_request, workflow,
        workflow_methods,
    };

    /// Durable workflow refreshing one work (`refresh-anime-<anime_id>`).
    #[workflow]
    #[derive(Debug)]
    pub struct RefreshAnimeWorkflow {
        core: RefreshCoreState,
    }

    impl EntityRefreshWorkflowState for RefreshAnimeWorkflow {
        const ENTITY_TYPE: EntityType = EntityType::Anime;

        fn core_state(&self) -> &RefreshCoreState {
            &self.core
        }

        fn core_state_mut(&mut self) -> &mut RefreshCoreState {
            &mut self.core
        }
    }

    #[workflow_methods]
    impl RefreshAnimeWorkflow {
        /// Stores raw start input for deferred decoding inside [`Self::run`].
        #[init]
        fn new(_ctx: &WorkflowContextView, raw_input: RawValue) -> Self {
            Self {
                core: RefreshCoreState::from_raw(raw_input),
            }
        }

        /// Rejects malformed or out-of-range `fetch_requested` updates before writing history.
        ///
        /// # Errors
        ///
        /// Returns an error if `request.priority` is outside `1..=5`.
        #[update_validator(fetch_requested)]
        pub fn validate_fetch_requested(
            &self,
            _ctx: &WorkflowContextView,
            request: &FetchRequestedUpdate,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            validate_fetch_request(request)
        }

        /// Requests specific providers to refresh with a custom `max_age` and priority.
        #[update]
        pub fn fetch_requested(
            &mut self,
            _ctx: &mut SyncWorkflowContext<Self>,
            request: FetchRequestedUpdate,
        ) {
            self.core.apply_fetch_requested(request);
        }

        /// Marks that the work needs a merge even if no provider page changed.
        #[signal]
        pub fn merge_requested(&mut self, _ctx: &mut SyncWorkflowContext<Self>) {
            self.core.apply_merge_requested();
        }

        /// Runs the full refresh lifecycle and records the outcome via `record_refresh`.
        ///
        /// Malformed start inputs fail cleanly once with a non-retryable `ApplicationFailure`
        /// so the workflow ID is freed immediately. Every runtime failure or cancellation path
        /// records `RefreshOutcome::Failed` before returning. Any `merge_requested` signal or
        /// `fetch_requested` update arriving during the final activities triggers another cycle
        /// before the workflow completes.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable workflow failure on invalid input, or a workflow failure or
        /// cancellation when `list_pages`, `merge_anime`, `record_page_failure`,
        /// `start_entity_workflows`, or `record_refresh` fails, or when the workflow is cancelled.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<RefreshAnimeOutcome> {
            let summary = run_entity_refresh::<Self, RefreshAnimeInput>(ctx).await?;
            Ok(RefreshAnimeOutcome {
                anime_id: summary.outcome.entity_id,
                pages_refreshed: summary.outcome.pages_refreshed,
                pages_failed: summary.outcome.pages_failed,
                merges_run: summary.outcome.merges_run,
                episode_workflows_started: summary.episode_workflows_started,
                synopsis_workflow_started: summary.synopsis_workflow_started,
                final_outcome: summary.outcome.final_outcome,
            })
        }
    }
}

#[doc(inline)]
pub use workflow_impl::RefreshAnimeWorkflow;

/// Emits a structured warning when cleanup `record_refresh(Failed)` also fails.
fn log_cleanup_failure(entity_type: EntityType, entity_id: Uuid, err: &WorkflowTermination) {
    event!(
        name: "update_service.refresh.cleanup_record_failed",
        Level::WARN,
        entity.type = %entity_type,
        entity.id = %entity_id,
        error.message = %err,
        "failed to record Failed outcome for {{entity.type}} {{entity.id}}: {{error.message}}",
    );
}

/// Emits a structured info event when linked pages belong to providers without a fetcher.
fn log_skipped_providers(entity_type: EntityType, entity_id: Uuid, skipped_providers: &[Provider]) {
    let skipped_provider_names = skipped_providers
        .iter()
        .map(|provider| provider.as_str())
        .collect::<Vec<_>>()
        .join(",");
    event!(
        name: "update_service.refresh.skipped_providers_without_fetcher",
        Level::INFO,
        entity.type = %entity_type,
        entity.id = %entity_id,
        provider.names = %skipped_provider_names,
        "skipping pages of {{provider.names}} for {{entity.type}} {{entity.id}}, which have no fetcher yet",
    );
}

/// Emits a structured warning before calling `record_page_failure` on a failed page fetch.
fn log_page_failure_recording(
    entity_type: EntityType,
    entity_id: Uuid,
    page_key: &PageKey,
    err: &ActivityExecutionError,
) {
    event!(
        name: "update_service.refresh.page_fetch_failed",
        Level::WARN,
        entity.type = %entity_type,
        entity.id = %entity_id,
        provider = page_key.provider().as_str(),
        page.address = page_key.address().as_str(),
        error.message = %err,
        "recording page fetch failure for {{provider}}:{{page.address}} on {{entity.type}} {{entity.id}}: {{error.message}}",
    );
}

/// Decodes the start input, runs the entity refresh lifecycle, and records `Failed` on error.
pub(crate) async fn run_entity_refresh<W, Input>(
    ctx: &mut WorkflowContext<W>,
) -> WorkflowResult<SharedRefreshSummary>
where
    W: EntityRefreshWorkflowState,
    Input: TemporalDeserializable + Into<RefreshEntityInput> + 'static,
{
    let raw_input = ctx
        .state_mut(|state| state.core_state_mut().raw_input.take())
        .unwrap_or_default();
    let decoded: Input = decode_raw_workflow_input(ctx.payload_converter(), raw_input)
        .map_err(|err| invalid_start_input_failure(W::ENTITY_TYPE, &err))?;
    let input: RefreshEntityInput = decoded.into();
    if let Err(err) = validate_priority_key(input.priority) {
        return Err(invalid_start_input_failure(W::ENTITY_TYPE, &err));
    }
    ctx.state_mut(|state| state.core_state_mut().apply_initial_priority(&input));

    match run_refresh_cycles(ctx, &input).await {
        Ok(summary) => Ok(summary),
        Err(RefreshBodyError::RecordRefreshFailed(termination)) => Err(termination),
        Err(RefreshBodyError::NeedsFailureRecord(termination)) => {
            if let Err(record_err) = call_record_refresh(
                ctx,
                &input,
                RefreshOutcome::Failed,
                Some(WorkflowCancellationToken::new()),
            )
            .await
                && !ctx.is_replaying()
            {
                log_cleanup_failure(W::ENTITY_TYPE, input.entity_id, &record_err);
            }
            Err(termination)
        }
    }
}

/// Builds a non-retryable workflow termination for an invalid start payload.
fn invalid_start_input_failure(entity_type: EntityType, reason: &str) -> WorkflowTermination {
    WorkflowTermination::from(ApplicationFailure::non_retryable(format!(
        "invalid {entity_type} refresh input: {reason}"
    )))
}

/// Executes refresh cycles until no `merge_requested` or `fetch_requested` updates remain.
async fn run_refresh_cycles<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
) -> Result<SharedRefreshSummary, RefreshBodyError> {
    let mut progress = RefreshProgress::new();
    let mut is_first_cycle = true;
    let mut pages_relinked = input.pages_relinked;

    loop {
        let priority_key = ctx.state(|state| state.core_state().current_priority);
        let list_output: ListEntityPagesOutput = ctx
            .execute_activity(
                UpdateServiceActivities::list_pages,
                ListEntityPagesInput {
                    entity_type: W::ENTITY_TYPE,
                    entity_id: input.entity_id,
                },
                build_update_service_activity_options(
                    LIST_PAGES_TIMEOUT,
                    priority_key,
                    input.trigger,
                    None,
                ),
            )
            .await
            .map_err(|err| RefreshBodyError::NeedsFailureRecord(WorkflowTermination::from(err)))?;

        progress.sync_from_listed_pages(&list_output.pages);

        let settings = list_output.refresh_settings;
        let needs_remerge = is_first_cycle
            && list_output
                .entity_merge_version
                .is_none_or(|stored_version| stored_version < settings.merge_version());

        let pending_requests = ctx
            .state_mut(|state| std::mem::take(&mut state.core_state_mut().pending_fetch_requests));
        let include_due_pages = is_first_cycle && input.trigger != RefreshTrigger::Remerge;
        let now_epoch_seconds = to_epoch_seconds(ctx.workflow_time());
        let skipped_providers = find_providers_without_page_fetcher(&list_output.pages);
        if !skipped_providers.is_empty() && !ctx.is_replaying() {
            log_skipped_providers(W::ENTITY_TYPE, input.entity_id, &skipped_providers);
        }
        let pages_to_refresh = select_pages_to_refresh(
            &list_output.pages,
            now_epoch_seconds,
            settings.refresh_after_days(),
            &pending_requests,
            include_due_pages,
        );
        is_first_cycle = false;

        progress.pending_merge |= pages_relinked
            || needs_remerge
            || ctx.state(|state| state.core_state().merge_requested);
        pages_relinked = false;
        ctx.state_mut(|state| state.core_state_mut().merge_requested = false);

        if !pages_to_refresh.is_empty() {
            run_refresh_page_batch(ctx, input, pages_to_refresh, settings, &mut progress)
                .await
                .map_err(RefreshBodyError::NeedsFailureRecord)?;
        }

        while progress.pending_merge || ctx.state(|state| state.core_state().merge_requested) {
            if !can_merge_entity(W::ENTITY_TYPE, progress.has_stored_source_page) {
                progress.pending_merge = false;
                ctx.state_mut(|state| state.core_state_mut().merge_requested = false);
                break;
            }
            run_pending_merge(ctx, input, &mut progress)
                .await
                .map_err(RefreshBodyError::NeedsFailureRecord)?;
        }

        let final_outcome = finish_cycle(ctx, input, &mut progress).await?;

        let has_more_work = ctx.state(|state| {
            let core = state.core_state();
            core.merge_requested || !core.pending_fetch_requests.is_empty()
        });
        if !has_more_work {
            return Ok(SharedRefreshSummary {
                outcome: RefreshEntityOutcome {
                    entity_id: input.entity_id,
                    pages_refreshed: progress.pages_refreshed,
                    pages_failed: progress.pages_failed,
                    merges_run: progress.merges_run,
                    final_outcome,
                },
                episode_workflows_started: progress.episode_workflows_started,
                synopsis_workflow_started: progress.synopsis_state.was_started(),
            });
        }
    }
}

/// Starts `WriteSynopsisWorkflow` when provider synopses changed, then calls `record_refresh`.
async fn finish_cycle<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
    progress: &mut RefreshProgress,
) -> Result<RefreshOutcome, RefreshBodyError> {
    if W::ENTITY_TYPE == EntityType::Anime && progress.synopsis_state.is_pending() {
        let started = start_synopsis_workflow(ctx, input)
            .await
            .map_err(RefreshBodyError::NeedsFailureRecord)?;
        progress.synopsis_state.record_dispatch(started > 0);
    }

    let final_outcome = if progress.unresolved_failed_pages.is_empty() {
        RefreshOutcome::Succeeded
    } else {
        RefreshOutcome::PagesFailed
    };
    call_record_refresh(ctx, input, final_outcome, None)
        .await
        .map_err(RefreshBodyError::RecordRefreshFailed)?;
    Ok(final_outcome)
}

/// Pending `refresh_page` activity paired with its page key for workflow-side failure recording.
struct PendingPageFetch<F> {
    page_key: PageKey,
    future: Pin<Box<F>>,
}

/// Runs one concurrent batch of `refresh_page` activities with early-merge and late-coalesce timers.
async fn run_refresh_page_batch<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
    pages_to_refresh: Vec<RefreshPageInput>,
    settings: RefreshSettings,
    progress: &mut RefreshProgress,
) -> WorkflowResult<()> {
    let page_timeout = resolve_refresh_page_timeout(settings);
    let merge_first_wait = Duration::from_secs(settings.merge_first_wait_seconds());
    let merge_coalesce_wait = Duration::from_secs(settings.merge_coalesce_wait_seconds());

    let mut page_futures: Vec<_> = pages_to_refresh
        .into_iter()
        .map(|page_input| {
            let page_key = page_input.page_key.clone();
            let task_queue = WorkerQueueSpec::Provider(page_key.provider()).task_queue();
            let activity_priority_key = ctx.state(|state| state.core_state().current_priority);
            let options = ActivityOptions::with_start_to_close_timeout(page_timeout)
                .task_queue(task_queue)
                .heartbeat_timeout(REFRESH_PAGE_HEARTBEAT_TIMEOUT)
                .retry_policy(standard_retry_policy())
                .priority(build_priority(activity_priority_key, input.trigger))
                .build();
            PendingPageFetch {
                page_key,
                future: Box::pin(ctx.execute_activity(
                    ProviderActivities::refresh_page,
                    page_input,
                    options,
                )),
            }
        })
        .collect();

    let mut merge_timer: Option<Pin<Box<dyn CancellableFuture<Output = TimerResult> + '_>>> = None;

    while !page_futures.is_empty() {
        let batch_event = wait_next_batch_event(ctx, &mut page_futures, &mut merge_timer).await;
        match batch_event {
            BatchEvent::Cancelled => {
                cancel_batch_handles(&page_futures, merge_timer.as_deref());
                return Err(WorkflowTermination::cancelled());
            }
            BatchEvent::PageCompleted(page_key, page_result) => {
                let was_stored = match handle_page_completion(
                    ctx,
                    input,
                    page_key,
                    *page_result,
                    progress,
                )
                .await
                {
                    Ok(was_stored) => was_stored,
                    Err(err) => {
                        cancel_batch_handles(&page_futures, merge_timer.as_deref());
                        return Err(err);
                    }
                };
                if page_futures.is_empty() {
                    if let Some(timer) = merge_timer.take() {
                        timer.cancel();
                    }
                } else if progress.pending_merge
                    && can_merge_entity(W::ENTITY_TYPE, progress.has_stored_source_page)
                    && merge_timer.is_none()
                {
                    let wait_duration = if progress.merges_run == 0 && was_stored {
                        Some(merge_first_wait)
                    } else if progress.merges_run > 0 {
                        Some(merge_coalesce_wait)
                    } else {
                        None
                    };
                    if let Some(wait) = wait_duration {
                        if wait.is_zero() {
                            if let Err(err) = run_pending_merge(ctx, input, progress).await {
                                cancel_batch_handles(&page_futures, merge_timer.as_deref());
                                return Err(err);
                            }
                        } else {
                            merge_timer = Some(Box::pin(ctx.timer(wait)));
                        }
                    }
                }
            }
            BatchEvent::TriggerMerge => {
                if let Some(timer) = merge_timer.take() {
                    timer.cancel();
                }
                let merge_wanted =
                    progress.pending_merge || ctx.state(|state| state.core_state().merge_requested);
                if merge_wanted && can_merge_entity(W::ENTITY_TYPE, progress.has_stored_source_page)
                {
                    if let Err(err) = run_pending_merge(ctx, input, progress).await {
                        cancel_batch_handles(&page_futures, merge_timer.as_deref());
                        return Err(err);
                    }
                } else if merge_wanted {
                    progress.pending_merge = false;
                    ctx.state_mut(|state| state.core_state_mut().merge_requested = false);
                }
            }
        }
    }

    Ok(())
}

/// Returns the `refresh_page` start-to-close timeout, honoring test overrides under `test-util`.
fn resolve_refresh_page_timeout(settings: RefreshSettings) -> Duration {
    #[cfg(feature = "test-util")]
    if let Some(seconds) = settings.refresh_page_timeout_seconds {
        return Duration::from_secs(seconds);
    }
    let _ = settings;
    REFRESH_PAGE_TIMEOUT
}

enum BatchEvent {
    Cancelled,
    PageCompleted(
        PageKey,
        Box<Result<RefreshPageOutput, ActivityExecutionError>>,
    ),
    TriggerMerge,
}

/// Waits for cancellation, a page result, a merge timer, or `merge_requested`.
async fn wait_next_batch_event<'a, W, F>(
    ctx: &'a WorkflowContext<W>,
    page_futures: &mut Vec<PendingPageFetch<F>>,
    merge_timer: &mut Option<Pin<Box<dyn CancellableFuture<Output = TimerResult> + 'a>>>,
) -> BatchEvent
where
    W: EntityRefreshWorkflowState,
    F: CancellableFuture<Output = Result<RefreshPageOutput, ActivityExecutionError>>,
{
    let mut cancelled = std::pin::pin!(ctx.cancelled());
    let mut merge_signal =
        std::pin::pin!(ctx.wait_condition(|state| state.core_state().merge_requested));
    let mut next_page = std::pin::pin!(poll_any_ready(page_futures).fuse());
    let mut timer_wait = std::pin::pin!(OptionFuture::from(merge_timer.as_mut()));

    let (batch_event, timer_fired) = select! {
        _ = cancelled => (BatchEvent::Cancelled, false),
        (page_key, result) = next_page => (BatchEvent::PageCompleted(page_key, Box::new(result)), false),
        _ = timer_wait => (BatchEvent::TriggerMerge, true),
        _ = merge_signal => (BatchEvent::TriggerMerge, false),
    };
    if timer_fired {
        *merge_timer = None;
    }
    batch_event
}

/// Cancels all in-flight page activities and any active merge timer cleanly.
fn cancel_batch_handles<F>(
    page_futures: &[PendingPageFetch<F>],
    merge_timer: Option<&(dyn CancellableFuture<Output = TimerResult> + '_)>,
) where
    F: CancellableFuture,
{
    if let Some(timer) = merge_timer {
        timer.cancel();
    }
    for pending in page_futures {
        pending.future.cancel();
    }
}

/// Polls pinned page activity futures in deterministic, order-preserving sequence.
///
/// Uses `poll_fn` over `&mut Vec` instead of `FuturesUnordered` (whose internal wakers trip
/// Temporal's `SdkGuardedFuture` nondeterminism detector) or `futures::future::select_all`
/// (which takes ownership of the `Vec` and would drop remaining in-flight handles when another
/// `select!` branch wins).
async fn poll_any_ready<F>(pending: &mut Vec<PendingPageFetch<F>>) -> (PageKey, F::Output)
where
    F: Future,
{
    std::future::poll_fn(|cx| {
        for index in 0..pending.len() {
            if let Poll::Ready(output) = pending[index].future.as_mut().poll(cx) {
                let completed = pending.remove(index);
                return Poll::Ready((completed.page_key, output));
            }
        }
        Poll::Pending
    })
    .await
}

/// Records page failure on non-cancelled activity errors; returns `true` when responses were stored.
async fn handle_page_completion<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
    page_key: PageKey,
    page_result: Result<RefreshPageOutput, ActivityExecutionError>,
    progress: &mut RefreshProgress,
) -> WorkflowResult<bool> {
    match page_result {
        Ok(output) => {
            progress.pages_refreshed += 1;
            if output.has_failed {
                progress.pages_failed += 1;
                progress.unresolved_failed_pages.insert(page_key);
                Ok(false)
            } else {
                progress.unresolved_failed_pages.remove(&page_key);
                if output.has_stored_responses {
                    progress.has_stored_source_page = true;
                }
                if output.has_changed {
                    progress.pending_merge = true;
                }
                Ok(output.has_stored_responses)
            }
        }
        Err(ActivityExecutionError::Cancelled(_)) => Err(WorkflowTermination::cancelled()),
        Err(activity_err) => {
            if !ctx.is_replaying() {
                log_page_failure_recording(
                    W::ENTITY_TYPE,
                    input.entity_id,
                    &page_key,
                    &activity_err,
                );
            }
            let priority_key = ctx.state(|state| state.core_state().current_priority);
            ctx.execute_activity(
                UpdateServiceActivities::record_page_failure,
                page_key.clone(),
                build_update_service_activity_options(
                    RECORD_PAGE_FAILURE_TIMEOUT,
                    priority_key,
                    input.trigger,
                    None,
                ),
            )
            .await?;
            progress.pages_refreshed += 1;
            progress.pages_failed += 1;
            progress.unresolved_failed_pages.insert(page_key);
            Ok(false)
        }
    }
}

/// Clears merge flags, runs the entity's merge activity, and starts anime episode refreshes.
async fn run_pending_merge<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
    progress: &mut RefreshProgress,
) -> WorkflowResult<()> {
    progress.pending_merge = false;
    ctx.state_mut(|state| state.core_state_mut().merge_requested = false);
    let priority_key = ctx.state(|state| state.core_state().current_priority);
    let merge_options = build_update_service_activity_options(
        MERGE_ENTITY_TIMEOUT,
        priority_key,
        input.trigger,
        None,
    );

    let merge_output: MergeEntityOutput = match W::ENTITY_TYPE {
        EntityType::Anime => {
            ctx.execute_activity(
                UpdateServiceActivities::merge_anime,
                input.entity_id,
                merge_options,
            )
            .await?
        }
        EntityType::Episode => {
            ctx.execute_activity(
                UpdateServiceActivities::merge_episode,
                input.entity_id,
                merge_options,
            )
            .await?
        }
        EntityType::Character => {
            ctx.execute_activity(
                UpdateServiceActivities::merge_character,
                input.entity_id,
                merge_options,
            )
            .await?
        }
    };

    progress.merges_run += 1;
    if W::ENTITY_TYPE == EntityType::Anime {
        if merge_output.has_changed_synopses {
            progress.synopsis_state.mark_pending();
        }
        if !merge_output.created_episode_ids.is_empty()
            || !merge_output.updated_episode_ids.is_empty()
        {
            let started = start_episode_fanout(
                ctx,
                input,
                merge_output.created_episode_ids,
                merge_output.updated_episode_ids,
            )
            .await?;
            progress.episode_workflows_started += started;
        }
    }

    Ok(())
}

/// Dispatches downstream episode refreshes from an anime merge, demoting `User` fan-out to `Fanout`.
async fn start_episode_fanout<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
    created_episode_ids: Vec<Uuid>,
    updated_episode_ids: Vec<Uuid>,
) -> WorkflowResult<usize> {
    let current_priority = ctx.state(|state| state.core_state().current_priority);
    let child_trigger = input.trigger.child_fanout_trigger();
    let child_priority = input.trigger.child_fanout_priority(current_priority);
    ctx.execute_activity(
        UpdateServiceActivities::start_entity_workflows,
        StartEntityWorkflowsInput {
            created_episode_ids,
            updated_episode_ids,
            trigger: child_trigger,
            priority: child_priority,
            ..StartEntityWorkflowsInput::default()
        },
        build_update_service_activity_options(
            START_WORKFLOWS_TIMEOUT,
            current_priority,
            input.trigger,
            None,
        ),
    )
    .await
    .map_err(WorkflowTermination::from)
}

/// Dispatches `WriteSynopsisWorkflow` for the work itself, preserving the work's trigger/priority.
async fn start_synopsis_workflow<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
) -> WorkflowResult<usize> {
    let priority_key = ctx.state(|state| state.core_state().current_priority);
    ctx.execute_activity(
        UpdateServiceActivities::start_entity_workflows,
        StartEntityWorkflowsInput {
            synopsis_anime_id: Some(input.entity_id),
            trigger: input.trigger,
            priority: priority_key,
            ..StartEntityWorkflowsInput::default()
        },
        build_update_service_activity_options(
            START_WORKFLOWS_TIMEOUT,
            priority_key,
            input.trigger,
            None,
        ),
    )
    .await
    .map_err(WorkflowTermination::from)
}

/// Records the final refresh outcome via `UpdateServiceActivities::record_refresh`.
async fn call_record_refresh<W: EntityRefreshWorkflowState>(
    ctx: &WorkflowContext<W>,
    input: &RefreshEntityInput,
    outcome: RefreshOutcome,
    cancellation_token: Option<WorkflowCancellationToken>,
) -> WorkflowResult<()> {
    let priority_key = ctx.state(|state| state.core_state().current_priority);
    ctx.execute_activity(
        UpdateServiceActivities::record_refresh,
        RecordRefreshInput {
            entity_type: W::ENTITY_TYPE,
            entity_id: input.entity_id,
            outcome,
        },
        build_update_service_activity_options(
            RECORD_REFRESH_TIMEOUT,
            priority_key,
            input.trigger,
            cancellation_token,
        ),
    )
    .await?;
    Ok(())
}
