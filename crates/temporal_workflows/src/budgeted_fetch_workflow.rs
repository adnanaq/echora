//! The long-running fetcher of a provider with a daily request budget.
//!
//! [`FetchBudgetedPagesWorkflow`] fetches one page at a time on the provider's queue, whose rate
//! limit spreads the budget evenly over the day. Pages of works users opened go first, then the
//! due pages. A page that changed asks its work for a merge. When the provider blocks the
//! client, the fetcher sends nothing until its pause ends.

use std::backtrace::{Backtrace, BacktraceStatus};
use std::fmt;
use std::time::Duration;

use echora_domain::{EntityType, PageKey, Provider};
use temporalio_common::RetryPolicy;
use temporalio_common::error::IncomingError;
use temporalio_sdk::workflows::select;
use temporalio_sdk::{ActivityOptions, WorkflowContext, WorkflowResult};
use temporalio_workflow::{ActivityExecutionError, TimerResult, WorkflowTermination};
use tracing::{Level, event};

use crate::activities::{ProviderActivities, UpdateServiceActivities};
use crate::budgeted_fetch_types::{
    BUDGETED_FETCH_BATCH_SIZE, BUDGETED_FETCH_CHECK_INTERVAL, BudgetedPage, BudgetedPageBatch,
    FetchBudgetedPagesInput, MAX_PENDING_PAGE_REQUESTS, ProviderPause,
};
use crate::ports::{
    INTERNAL_SERVICE_UNREACHABLE_FAILURE_TYPE, PROVIDER_BLOCKED_FAILURE_TYPE,
    PROVIDER_ERROR_RESPONSE_FAILURE_TYPE, PROVIDER_UNREACHABLE_FAILURE_TYPE,
};
use crate::refresh_types::{
    RefreshPageInput, RefreshTarget, RefreshTrigger, StartEntityWorkflowsInput,
};
use crate::refresh_workflow::{
    RECORD_PAGE_FAILURE_TIMEOUT, REFRESH_PAGE_HEARTBEAT_TIMEOUT, REFRESH_PAGE_TIMEOUT,
    SECONDS_PER_HOUR, START_WORKFLOWS_TIMEOUT, build_continue_on_current_build_options,
    build_priority, read_workflow_time, sleep_duration,
};
use crate::{UPDATE_SERVICE_TASK_QUEUE, WorkerQueueSpec};

/// Start-to-close timeout for `list_budgeted_pages`, one database query.
const LIST_BUDGETED_PAGES_TIMEOUT: Duration = Duration::from_secs(30);

/// Longest wait between two attempts of a step that runs on `update-service`.
///
/// Those steps are retried without a limit, since the fetcher has nothing better to do during an
/// outage of the PostgreSQL Service, and giving up would lose a changed page's merge.
const STEP_RETRY_INTERVAL_CAP: Duration = Duration::from_mins(5);

/// Wait before the fetcher tries a page again while an Echora service is down.
///
/// An Echora service, such as the Enrichment or PostgreSQL Service, refused the connection. Such
/// a failure says nothing about the page or the provider, so the page keeps its place and gets no
/// failure. A minute lets a restarting service come back, such as during a deploy, without
/// leaving the fetcher idle for long. The fetch then waits for the provider queue's next free
/// slot, so the actual wait can be longer.
///
/// A refused `FetchPage` asked no provider. A refused `StorePage` comes after `FetchPage` asked
/// the provider, and the next try fetches the page again. The Enrichment Service's HTTP cache
/// holds the response it just received, so that fetch is answered from the cache and does not
/// reach the provider.
const INTERNAL_SERVICE_RETRY_WAIT: Duration = Duration::from_mins(1);

/// Attempts per page fetch.
///
/// Every attempt takes a slot of the daily budget, so a failed page waits out its stored
/// backoff instead of being retried at once.
const PAGE_FETCH_ATTEMPTS: u32 = 1;

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod workflow_impl {
    use std::collections::VecDeque;

    use echora_domain::Provider;
    use temporalio_macros::{workflow, workflow_methods};
    use temporalio_sdk::{
        SyncWorkflowContext, WorkflowContext, WorkflowContextView, WorkflowResult,
    };

    use super::{BudgetedPage, FetchBudgetedPagesInput, log_refused_request, run_budgeted_fetches};
    use crate::budgeted_fetch_types::ProviderPause;

    /// Durable fetcher of one budgeted provider's work pages (`budgeted-fetch-<provider>`).
    #[workflow]
    #[derive(Debug)]
    pub struct FetchBudgetedPagesWorkflow {
        pub(super) provider: Provider,
        pub(super) requested_pages: VecDeque<BudgetedPage>,
        pub(super) provider_pause: ProviderPause,
    }

    #[workflow_methods]
    impl FetchBudgetedPagesWorkflow {
        /// Restores the requests and the pause the previous run ended with.
        #[init]
        fn new(_ctx: &WorkflowContextView, input: FetchBudgetedPagesInput) -> Self {
            Self {
                provider: input.provider,
                requested_pages: input.requested_pages.into(),
                provider_pause: input.provider_pause,
            }
        }

        /// Puts a page behind the pages already requested, and before every due page.
        ///
        /// A page that is already waiting is not added twice. A page of another provider, or one
        /// beyond [`crate::MAX_PENDING_PAGE_REQUESTS`], is logged and left out.
        #[signal]
        pub fn page_requested(
            &mut self,
            ctx: &mut SyncWorkflowContext<Self>,
            requested_page: BudgetedPage,
        ) {
            if let Err(refusal) = self.add_requested_page(requested_page)
                && !ctx.is_replaying()
            {
                log_refused_request(self.provider, &refusal);
            }
        }

        /// Fetches one batch of pages, then continues as new.
        ///
        /// Returns once the provider is no longer in `BUDGETED_PROVIDERS`, since refreshes then
        /// fetch its pages themselves.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure when the due pages cannot be listed for a reason a retry
        /// cannot fix, a continue-as-new termination between batches, or a cancellation.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<()> {
            run_budgeted_fetches(ctx).await
        }
    }
}

#[doc(inline)]
pub use workflow_impl::FetchBudgetedPagesWorkflow;

/// How a page fetch ended.
enum PageFetchOutcome {
    /// The provider answered, with a page or with "not found".
    Answered { has_changed: bool },
    /// The provider refused the client.
    ProviderBlocked { reason: String },
    /// The provider did not answer.
    ProviderUnreachable { reason: String },
    /// The provider answered with an error in place of the page.
    ProviderErrorResponse { reason: String },
    /// An Echora service, such as the Enrichment Service, refused the connection.
    InternalServiceUnreachable { reason: String },
    /// The fetch failed for a reason that says nothing about the provider.
    Failed { reason: String },
}

/// Why the fetcher left out a `page_requested` signal.
#[derive(Debug)]
enum PageRequestErrorKind {
    /// The page belongs to another provider than the fetcher's.
    OtherProvider { fetcher_provider: Provider },
    /// [`MAX_PENDING_PAGE_REQUESTS`] pages are already waiting.
    QueueFull,
}

/// Error returned when the fetcher refuses a page request.
///
/// The refused page is never lost: a page of the fetcher's own provider is still fetched in due
/// order.
#[derive(Debug)]
struct PageRequestError {
    page_key: PageKey,
    kind: PageRequestErrorKind,
    backtrace: Backtrace,
}

impl PageRequestError {
    /// Creates the error for `page_key` refused for `kind`.
    fn new(page_key: PageKey, kind: PageRequestErrorKind) -> Self {
        Self {
            page_key,
            kind,
            backtrace: Backtrace::capture(),
        }
    }
}

impl fmt::Display for PageRequestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let page_key = &self.page_key;
        match &self.kind {
            PageRequestErrorKind::OtherProvider { fetcher_provider } => write!(
                f,
                "page {page_key} belongs to {}, but this fetcher only takes {fetcher_provider} pages",
                page_key.provider()
            )?,
            PageRequestErrorKind::QueueFull => write!(
                f,
                "page {page_key} is not moved to the front, since {MAX_PENDING_PAGE_REQUESTS} \
                 requested pages are already waiting; it is fetched in due order instead"
            )?,
        }
        if self.backtrace.status() == BacktraceStatus::Captured {
            write!(f, "\n{}", self.backtrace)?;
        }
        Ok(())
    }
}

impl std::error::Error for PageRequestError {}

impl FetchBudgetedPagesWorkflow {
    /// Queues `requested_page` behind the pages already waiting.
    ///
    /// A page that is already waiting is accepted without a second entry.
    ///
    /// # Errors
    ///
    /// Returns [`PageRequestError`] when the page belongs to another provider, or when
    /// [`MAX_PENDING_PAGE_REQUESTS`] pages are already waiting.
    fn add_requested_page(&mut self, requested_page: BudgetedPage) -> Result<(), PageRequestError> {
        let page_key = &requested_page.page_key;
        if page_key.provider() != self.provider {
            return Err(PageRequestError::new(
                page_key.clone(),
                PageRequestErrorKind::OtherProvider {
                    fetcher_provider: self.provider,
                },
            ));
        }
        if self
            .requested_pages
            .iter()
            .any(|waiting_page| waiting_page.page_key == *page_key)
        {
            return Ok(());
        }
        if self.requested_pages.len() >= MAX_PENDING_PAGE_REQUESTS {
            return Err(PageRequestError::new(
                page_key.clone(),
                PageRequestErrorKind::QueueFull,
            ));
        }
        self.requested_pages.push_back(requested_page);
        Ok(())
    }
}

/// Fetches one batch of a budgeted provider's pages and continues as new.
async fn run_budgeted_fetches(
    ctx: &mut WorkflowContext<FetchBudgetedPagesWorkflow>,
) -> WorkflowResult<()> {
    let provider = ctx.state(|state| state.provider);
    let page_batch = ctx
        .execute_activity(
            UpdateServiceActivities::list_budgeted_pages,
            provider,
            build_fetcher_step_options(LIST_BUDGETED_PAGES_TIMEOUT),
        )
        .await?;
    let Some(BudgetedPageBatch {
        due_pages,
        refresh_after,
    }) = page_batch
    else {
        return Ok(());
    };

    let now = read_workflow_time(ctx)?;
    if let Some(remaining_pause) = ctx.state(|state| state.provider_pause.find_remaining_pause(now))
    {
        sleep_duration(ctx, remaining_pause.min(BUDGETED_FETCH_CHECK_INTERVAL)).await?;
        return continue_fetcher_as_new(ctx);
    }
    if due_pages.is_empty() {
        wait_for_requested_page(ctx).await?;
    }

    fetch_page_batch(ctx, due_pages, refresh_after).await?;
    continue_fetcher_as_new(ctx)
}

/// Fetches up to [`BUDGETED_FETCH_BATCH_SIZE`] pages, requested ones first, until fetching pauses.
async fn fetch_page_batch(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    mut due_pages: Vec<BudgetedPage>,
    refresh_after: Duration,
) -> WorkflowResult<()> {
    for _ in 0..BUDGETED_FETCH_BATCH_SIZE {
        let requested_page = ctx.state(|state| state.requested_pages.front().cloned());
        let trigger = if requested_page.is_some() {
            RefreshTrigger::User
        } else {
            RefreshTrigger::Sweep
        };
        let Some(page) = requested_page.or_else(|| due_pages.first().cloned()) else {
            return Ok(());
        };

        let fetch_outcome = fetch_budgeted_page(ctx, &page, refresh_after, trigger).await?;
        if let PageFetchOutcome::InternalServiceUnreachable { reason } = &fetch_outcome {
            log_internal_service_unreachable(ctx, &page, reason);
            sleep_duration(ctx, INTERNAL_SERVICE_RETRY_WAIT).await?;
            continue;
        }
        if !matches!(fetch_outcome, PageFetchOutcome::ProviderBlocked { .. }) {
            // A request that arrived while the page was fetched is served by that fetch.
            due_pages.retain(|due_page| due_page.page_key != page.page_key);
            ctx.state_mut(|state| {
                state
                    .requested_pages
                    .retain(|waiting_page| waiting_page.page_key != page.page_key);
            });
        }
        record_fetch_outcome(ctx, &page, fetch_outcome).await?;
        let now = read_workflow_time(ctx)?;
        if ctx.state(|state| state.provider_pause.find_remaining_pause(now).is_some()) {
            return Ok(());
        }
    }
    Ok(())
}

/// Runs `refresh_page` once for `page` and classifies how it ended.
async fn fetch_budgeted_page(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
    refresh_after: Duration,
    trigger: RefreshTrigger,
) -> WorkflowResult<PageFetchOutcome> {
    let task_queue = WorkerQueueSpec::Provider(page.page_key.provider()).task_queue();
    let options = ActivityOptions::with_start_to_close_timeout(REFRESH_PAGE_TIMEOUT)
        .task_queue(task_queue)
        .heartbeat_timeout(REFRESH_PAGE_HEARTBEAT_TIMEOUT)
        .retry_policy(
            RetryPolicy::builder()
                .maximum_attempts(PAGE_FETCH_ATTEMPTS)
                .build(),
        )
        .priority(build_priority(None, trigger))
        .build();
    let fetch_result = ctx
        .execute_activity(
            ProviderActivities::refresh_page,
            RefreshPageInput {
                page_key: page.page_key.clone(),
                max_age: refresh_after,
            },
            options,
        )
        .await;
    match fetch_result {
        Ok(page_output) => Ok(PageFetchOutcome::Answered {
            has_changed: page_output.has_changed,
        }),
        Err(ActivityExecutionError::Cancelled(_)) => Err(WorkflowTermination::cancelled()),
        Err(activity_error) => Ok(classify_fetch_error(&activity_error)),
    }
}

/// Reads from a failed `refresh_page` how the provider failed it.
///
/// The provider refused the client, did not answer, or answered with an error; any other failure
/// says nothing about the provider.
fn classify_fetch_error(activity_error: &ActivityExecutionError) -> PageFetchOutcome {
    let failure_type = match activity_error.reason() {
        Some(IncomingError::Application(application_failure)) => application_failure.type_name(),
        _ => None,
    };
    let reason = activity_error
        .reason()
        .map_or_else(|| activity_error.to_string(), ToString::to_string);
    match failure_type {
        Some(PROVIDER_BLOCKED_FAILURE_TYPE) => PageFetchOutcome::ProviderBlocked { reason },
        Some(PROVIDER_UNREACHABLE_FAILURE_TYPE) => PageFetchOutcome::ProviderUnreachable { reason },
        Some(PROVIDER_ERROR_RESPONSE_FAILURE_TYPE) => {
            PageFetchOutcome::ProviderErrorResponse { reason }
        }
        Some(INTERNAL_SERVICE_UNREACHABLE_FAILURE_TYPE) => {
            PageFetchOutcome::InternalServiceUnreachable { reason }
        }
        _ => PageFetchOutcome::Failed { reason },
    }
}

/// Acts on how a page fetch ended: merge, record a failure, or pause.
///
/// A page the provider refused keeps its place and gets no failure, since the refusal concerns
/// the client and not the page. An answered fetch ends every earlier pause and count.
async fn record_fetch_outcome(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
    fetch_outcome: PageFetchOutcome,
) -> WorkflowResult<()> {
    match fetch_outcome {
        PageFetchOutcome::Answered { has_changed } => {
            ctx.state_mut(|state| state.provider_pause = ProviderPause::default());
            if has_changed {
                request_work_merge(ctx, page).await?;
            }
        }
        PageFetchOutcome::ProviderBlocked { reason } => {
            let now = read_workflow_time(ctx)?;
            let pause_length = ctx.state_mut(|state| state.provider_pause.start_pause(now));
            log_pause(ctx, page, pause_length, "blocked the client", &reason);
        }
        PageFetchOutcome::ProviderUnreachable { reason } => {
            record_provider_failure(ctx, page, "did not answer", &reason).await?;
        }
        PageFetchOutcome::ProviderErrorResponse { reason } => {
            record_provider_failure(ctx, page, "answered with an error", &reason).await?;
        }
        PageFetchOutcome::Failed { reason } => record_page_failure(ctx, page, &reason).await?,
        PageFetchOutcome::InternalServiceUnreachable { .. } => {}
    }
    Ok(())
}

/// Records a fetch the provider failed, pausing once too many fail in a row.
async fn record_provider_failure(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
    pause_cause: &str,
    reason: &str,
) -> WorkflowResult<()> {
    record_page_failure(ctx, page, reason).await?;
    let now = read_workflow_time(ctx)?;
    let started_pause = ctx.state_mut(|state| state.provider_pause.record_provider_failure(now));
    if let Some(pause_length) = started_pause {
        log_pause(ctx, page, pause_length, pause_cause, reason);
    }
    Ok(())
}

/// Sends `merge_requested` to the refresh of the work whose page changed.
///
/// A request Temporal refuses for good is logged and left, so one broken work never stops the
/// fetcher. Storing the changed page already marked the work for a merge, so the 15-minute
/// requested-merge pass still merges it.
async fn request_work_merge(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
) -> WorkflowResult<()> {
    let merge_request = ctx
        .execute_activity(
            UpdateServiceActivities::start_entity_workflows,
            StartEntityWorkflowsInput {
                merge_requests: vec![RefreshTarget::new(EntityType::Anime, page.anime_id)],
                trigger: RefreshTrigger::Review,
                ..StartEntityWorkflowsInput::default()
            },
            build_fetcher_step_options(START_WORKFLOWS_TIMEOUT),
        )
        .await;
    skip_failed_step(ctx, page, "request the merge of its work", merge_request)
}

/// Records a failed fetch on its page, which then waits out its backoff.
async fn record_page_failure(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
    reason: &str,
) -> WorkflowResult<()> {
    if !ctx.is_replaying() {
        event!(
            name: "update_service.budgeted_fetch.page_failed",
            Level::WARN,
            provider = page.page_key.provider().as_str(),
            page.address = page.page_key.address().as_str(),
            anime.id = %page.anime_id,
            error.message = reason,
            "could not fetch {{provider}} page {{page.address}} of work {{anime.id}}; it is retried after its backoff: {{error.message}}",
        );
    }
    let failure_record = ctx
        .execute_activity(
            UpdateServiceActivities::record_page_failure,
            page.page_key.clone(),
            build_fetcher_step_options(RECORD_PAGE_FAILURE_TIMEOUT),
        )
        .await;
    skip_failed_step(ctx, page, "record its failed fetch", failure_record)
}

/// Logs a step that failed for good so the fetcher can continue.
///
/// A cancellation is passed on instead, since it ends the fetcher.
fn skip_failed_step<T>(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
    step: &'static str,
    step_result: Result<T, ActivityExecutionError>,
) -> WorkflowResult<()> {
    match step_result {
        Ok(_) => Ok(()),
        Err(ActivityExecutionError::Cancelled(_)) => Err(WorkflowTermination::cancelled()),
        Err(activity_error) => {
            if !ctx.is_replaying() {
                event!(
                    name: "update_service.budgeted_fetch.step_failed",
                    Level::ERROR,
                    provider = page.page_key.provider().as_str(),
                    page.address = page.page_key.address().as_str(),
                    anime.id = %page.anime_id,
                    fetch.step = step,
                    error.message = %activity_error,
                    "fetched {{provider}} page {{page.address}} of work {{anime.id}} but could not {{fetch.step}}: {{error.message}}",
                );
            }
            Ok(())
        }
    }
}

/// Waits until a page is requested, or until the due pages are worth listing again.
async fn wait_for_requested_page(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
) -> WorkflowResult<()> {
    let mut page_requested =
        std::pin::pin!(ctx.wait_condition(|state| !state.requested_pages.is_empty()));
    let mut check_timer = std::pin::pin!(ctx.timer(BUDGETED_FETCH_CHECK_INTERVAL));
    select! {
        wait_result = page_requested => {
            wait_result.map_err(|_cancellation| WorkflowTermination::cancelled())
        }
        timer_result = check_timer => match timer_result {
            TimerResult::Fired => Ok(()),
            TimerResult::Cancelled => Err(WorkflowTermination::cancelled()),
        },
    }
}

/// Ends the run by continuing as new with the waiting requests and the provider's pause.
fn continue_fetcher_as_new(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
) -> WorkflowResult<()> {
    let next_input = ctx.state(|state| FetchBudgetedPagesInput {
        provider: state.provider,
        requested_pages: state.requested_pages.iter().cloned().collect(),
        provider_pause: state.provider_pause,
    });
    match ctx.continue_as_new(next_input, build_continue_on_current_build_options()) {
        Ok(never) => match never {},
        Err(termination) => Err(termination),
    }
}

/// Builds the options of a step on `update-service`, which is retried until it succeeds.
fn build_fetcher_step_options(attempt_timeout: Duration) -> ActivityOptions {
    ActivityOptions::with_start_to_close_timeout(attempt_timeout)
        .task_queue(UPDATE_SERVICE_TASK_QUEUE)
        .retry_policy(
            RetryPolicy::builder()
                .maximum_interval(STEP_RETRY_INTERVAL_CAP)
                .build(),
        )
        .priority(build_priority(None, RefreshTrigger::Sweep))
        .build()
}

/// Logs that fetching from the provider pauses, why, and for how long.
fn log_pause(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
    pause_length: Duration,
    pause_cause: &str,
    reason: &str,
) {
    if ctx.is_replaying() {
        return;
    }
    event!(
        name: "update_service.budgeted_fetch.paused",
        Level::WARN,
        provider = page.page_key.provider().as_str(),
        page.address = page.page_key.address().as_str(),
        pause.hours = pause_length.as_secs() / SECONDS_PER_HOUR.unsigned_abs(),
        pause.cause = pause_cause,
        error.message = reason,
        "{{provider}} {{pause.cause}} at page {{page.address}}; sending it nothing for {{pause.hours}} hours: {{error.message}}",
    );
}

/// Logs that a page waits for an Echora service to accept connections again.
fn log_internal_service_unreachable(
    ctx: &WorkflowContext<FetchBudgetedPagesWorkflow>,
    page: &BudgetedPage,
    reason: &str,
) {
    if ctx.is_replaying() {
        return;
    }
    event!(
        name: "update_service.budgeted_fetch.internal_service_unreachable",
        Level::WARN,
        provider = page.page_key.provider().as_str(),
        page.address = page.page_key.address().as_str(),
        retry.seconds = INTERNAL_SERVICE_RETRY_WAIT.as_secs(),
        error.message = reason,
        "could not reach an Echora service for {{provider}} page {{page.address}}; trying the same page again in {{retry.seconds}} s without recording a failure: {{error.message}}",
    );
}

/// Logs a `page_requested` signal the fetcher does not take.
fn log_refused_request(provider: Provider, refusal: &PageRequestError) {
    event!(
        name: "update_service.budgeted_fetch.request_refused",
        Level::WARN,
        provider = provider.as_str(),
        error.message = %refusal,
        "the {{provider}} fetcher left out a page_requested signal: {{error.message}}",
    );
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use uuid::Uuid;

    use super::*;

    fn build_page(provider: Provider, address: usize) -> BudgetedPage {
        BudgetedPage {
            page_key: PageKey::new(provider, EntityType::Anime, address.to_string())
                .expect("valid page key"),
            anime_id: Uuid::nil(),
        }
    }

    #[test]
    fn add_requested_page_refuses_other_providers_and_pages_beyond_cap() {
        let mut fetcher = FetchBudgetedPagesWorkflow {
            provider: Provider::AniDb,
            requested_pages: VecDeque::new(),
            provider_pause: ProviderPause::default(),
        };
        let refusal = fetcher
            .add_requested_page(build_page(Provider::Mal, 1))
            .expect_err("a MAL page is refused");
        assert!(matches!(
            refusal.kind,
            PageRequestErrorKind::OtherProvider {
                fetcher_provider: Provider::AniDb
            }
        ));
        assert!(
            refusal.to_string().starts_with(
                "page mal:anime:1 belongs to mal, but this fetcher only takes anidb pages"
            ),
            "{refusal}"
        );

        for address in 1..=MAX_PENDING_PAGE_REQUESTS {
            fetcher
                .add_requested_page(build_page(Provider::AniDb, address))
                .expect("a request below the cap is queued");
        }
        fetcher
            .add_requested_page(build_page(Provider::AniDb, 1))
            .expect("a waiting page is accepted without a second entry");
        let refusal = fetcher
            .add_requested_page(build_page(Provider::AniDb, 5_000))
            .expect_err("a request beyond the cap is refused");
        assert!(matches!(refusal.kind, PageRequestErrorKind::QueueFull));
        assert!(
            refusal.to_string().starts_with(
                "page anidb:anime:5000 is not moved to the front, since 1000 requested pages are \
                 already waiting; it is fetched in due order instead"
            ),
            "{refusal}"
        );
        assert_eq!(fetcher.requested_pages.len(), MAX_PENDING_PAGE_REQUESTS);
    }
}
