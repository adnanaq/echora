//! The daily catalogue sweep and the 15-minute requested-merge pass.
//!
//! Both are started by schedules the Update Service creates at startup. The sweep pages
//! through every due work, episode and character from a fixed cutoff, starting one page of
//! refreshes at a time and continuing as new between pages. The requested-merge pass sends
//! `merge_requested` to every entity whose database row still asks for a merge.

use std::time::Duration;

use temporalio_common::WorkflowDefinition as _;
use temporalio_sdk::{ApplicationFailure, WorkflowContext, WorkflowResult};
use temporalio_workflow::{TimerResult, WorkflowTermination};

use crate::REFRESH_TRIGGER_SEARCH_ATTRIBUTE;
use crate::activities::UpdateServiceActivities;
use crate::refresh_entity_workflows::{RefreshCharacterWorkflow, RefreshEpisodeWorkflow};
use crate::refresh_types::RefreshTrigger;
use crate::refresh_workflow::{
    RefreshAnimeWorkflow, build_continue_on_current_build_options,
    build_update_service_activity_options,
};
use crate::seed_load_types::AGENT_RUN_WORKFLOW_TYPE;
use crate::sweep_types::{
    BULK_CAPACITY_CHECK_INTERVAL, CountBulkCapacityInput, CountedRuns, DueCursor,
    RequestedMergesOutcome, SWEEP_ENTITY_TYPE_ORDER, SignalRequestedMergesInput,
    StartDueRefreshesInput, SweepCatalogueInput, SweepCatalogueOutcome,
};

/// Start-to-close timeout for `start_due_refreshes`.
///
/// One page lists up to 1,000 entities and starts their refreshes 16 at a time, which takes
/// seconds; two minutes leaves room for a slow PostgreSQL Service or Temporal frontend.
const START_DUE_REFRESHES_TIMEOUT: Duration = Duration::from_secs(120);

/// Start-to-close timeout for `signal_requested_merges`, sized like [`START_DUE_REFRESHES_TIMEOUT`].
const SIGNAL_REQUESTED_MERGES_TIMEOUT: Duration = Duration::from_secs(120);

/// Start-to-close timeout for `count_remaining_bulk_capacity`, one visibility count query.
const BULK_CAPACITY_CHECK_TIMEOUT: Duration = Duration::from_secs(30);

/// Builds the visibility query counting open executions of `counted_runs` for `trigger`.
///
/// # Examples
///
/// ```
/// use temporal_workflows::{CountedRuns, RefreshTrigger, build_open_bulk_runs_query};
///
/// assert_eq!(
///     build_open_bulk_runs_query(RefreshTrigger::Seed, CountedRuns::AgentRuns),
///     "RefreshTrigger = 'seed' AND ExecutionStatus = 'Running' \
///      AND WorkflowType = 'RunAgentBranchWorkflow'"
/// );
/// ```
#[must_use]
pub fn build_open_bulk_runs_query(trigger: RefreshTrigger, counted_runs: CountedRuns) -> String {
    match counted_runs {
        CountedRuns::Refreshes => build_running_refreshes_query(trigger),
        CountedRuns::AgentRuns => build_open_agent_runs_query(trigger),
    }
}

/// Builds the visibility query counting the running refreshes a bulk `trigger` started.
///
/// The query names the three refresh workflow types, so other workflows carrying the same
/// `RefreshTrigger`, such as Agent Service runs, are never counted.
///
/// # Examples
///
/// ```
/// use temporal_workflows::{RefreshTrigger, build_running_refreshes_query};
///
/// assert_eq!(
///     build_running_refreshes_query(RefreshTrigger::Sweep),
///     "RefreshTrigger = 'sweep' AND ExecutionStatus = 'Running' AND WorkflowType IN \
///      ('RefreshAnimeWorkflow', 'RefreshEpisodeWorkflow', 'RefreshCharacterWorkflow')"
/// );
/// ```
#[must_use]
pub fn build_running_refreshes_query(trigger: RefreshTrigger) -> String {
    format!(
        "{REFRESH_TRIGGER_SEARCH_ATTRIBUTE} = '{trigger}' AND ExecutionStatus = 'Running' \
         AND WorkflowType IN ('{}', '{}', '{}')",
        RefreshAnimeWorkflow::run.name(),
        RefreshEpisodeWorkflow::run.name(),
        RefreshCharacterWorkflow::run.name(),
    )
}

/// Builds the visibility query counting the open agent runs a bulk `trigger`'s refreshes started.
///
/// Agent runs carry the `RefreshTrigger` of the refresh that started them (ECHO-165), so the
/// seed load can wait for the Agent Service as well as for its own refreshes.
///
/// # Examples
///
/// ```
/// use temporal_workflows::{RefreshTrigger, build_open_agent_runs_query};
///
/// assert_eq!(
///     build_open_agent_runs_query(RefreshTrigger::Seed),
///     "RefreshTrigger = 'seed' AND ExecutionStatus = 'Running' \
///      AND WorkflowType = 'RunAgentBranchWorkflow'"
/// );
/// ```
#[must_use]
pub fn build_open_agent_runs_query(trigger: RefreshTrigger) -> String {
    format!(
        "{REFRESH_TRIGGER_SEARCH_ATTRIBUTE} = '{trigger}' AND ExecutionStatus = 'Running' \
         AND WorkflowType = '{AGENT_RUN_WORKFLOW_TYPE}'"
    )
}

/// Finds the sweep input of the page after one that ended with `next_page_cursor`.
///
/// A cursor continues the same entity type; without one the sweep moves to the next entity
/// type in [`SWEEP_ENTITY_TYPE_ORDER`], from its first page. `None` means every entity type
/// is paged and the sweep is finished.
///
/// # Examples
///
/// ```
/// use echora_domain::EntityType;
/// use temporal_workflows::{SweepCatalogueInput, find_next_sweep_input};
///
/// let input = SweepCatalogueInput {
///     due_before: Some(std::time::SystemTime::UNIX_EPOCH),
///     ..SweepCatalogueInput::default()
/// };
/// let next_input = find_next_sweep_input(input, None, 3).expect("episodes follow works");
/// assert_eq!(next_input.entity_type, EntityType::Episode);
/// assert_eq!(next_input.refreshes_started, 3);
///
/// let last_input = SweepCatalogueInput { entity_type: EntityType::Character, ..input };
/// assert_eq!(find_next_sweep_input(last_input, None, 3), None);
/// ```
#[must_use]
pub fn find_next_sweep_input(
    input: SweepCatalogueInput,
    next_page_cursor: Option<DueCursor>,
    refreshes_started: u64,
) -> Option<SweepCatalogueInput> {
    if next_page_cursor.is_some() {
        return Some(SweepCatalogueInput {
            previous_page_cursor: next_page_cursor,
            refreshes_started,
            ..input
        });
    }
    let next_entity_type = SWEEP_ENTITY_TYPE_ORDER
        .iter()
        .skip_while(|&&entity_type| entity_type != input.entity_type)
        .nth(1)
        .copied()?;
    Some(SweepCatalogueInput {
        entity_type: next_entity_type,
        previous_page_cursor: None,
        refreshes_started,
        ..input
    })
}

/// How a wait for bulk refresh capacity ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CapacityWait {
    /// Fewer than `MAX_PENDING_BULK_REFRESHES` of the trigger's refreshes are running; holds
    /// how many more may start.
    Ready(u32),
    /// Temporal suggested continuing as new before capacity freed up.
    ContinueAsNew,
}

/// Waits until fewer than `MAX_PENDING_BULK_REFRESHES` of `trigger`'s `counted_runs` are open.
///
/// Checks with `count_remaining_bulk_capacity` and sleeps [`BULK_CAPACITY_CHECK_INTERVAL`] on a
/// workflow timer between checks, so a long wait costs a few events per check and never polls
/// the visibility store in a tight loop. Returns [`CapacityWait::ContinueAsNew`] when Temporal
/// suggests it, so a wait of hours never grows one run's history without bound.
pub(crate) async fn wait_for_bulk_capacity<W>(
    ctx: &WorkflowContext<W>,
    trigger: RefreshTrigger,
    counted_runs: CountedRuns,
) -> WorkflowResult<CapacityWait> {
    loop {
        let remaining_capacity = ctx
            .execute_activity(
                UpdateServiceActivities::count_remaining_bulk_capacity,
                CountBulkCapacityInput {
                    trigger,
                    counted_runs,
                },
                build_update_service_activity_options(
                    BULK_CAPACITY_CHECK_TIMEOUT,
                    None,
                    trigger,
                    None,
                ),
            )
            .await?;
        if remaining_capacity > 0 {
            return Ok(CapacityWait::Ready(remaining_capacity));
        }
        if ctx.continue_as_new_suggested() {
            return Ok(CapacityWait::ContinueAsNew);
        }
        match ctx.timer(BULK_CAPACITY_CHECK_INTERVAL).await {
            TimerResult::Fired => {}
            TimerResult::Cancelled => return Err(WorkflowTermination::cancelled()),
        }
    }
}

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod workflow_impl {
    use temporalio_macros::{workflow, workflow_methods};
    use temporalio_sdk::{WorkflowContext, WorkflowContextView, WorkflowResult};

    use super::{
        RequestedMergesOutcome, SweepCatalogueInput, SweepCatalogueOutcome, run_requested_merges,
        run_sweep_page,
    };

    /// Daily sweep refreshing every due work, episode and character, one page per run.
    #[workflow]
    #[derive(Debug)]
    pub struct SweepCatalogueWorkflow {
        pub(super) input: SweepCatalogueInput,
    }

    #[workflow_methods]
    impl SweepCatalogueWorkflow {
        /// Stores the input the run continues from.
        #[init]
        fn new(_ctx: &WorkflowContextView, input: SweepCatalogueInput) -> Self {
            Self { input }
        }

        /// Starts one page of due refreshes, then continues as new with the next page.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure when an activity fails after its retries, a
        /// continue-as-new termination between pages, or a cancellation.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<SweepCatalogueOutcome> {
            run_sweep_page(ctx).await
        }
    }

    /// Pass sending `merge_requested` to every entity whose row still asks for a merge.
    #[workflow]
    #[derive(Debug, Default)]
    pub struct RequestedMergesWorkflow;

    #[workflow_methods]
    impl RequestedMergesWorkflow {
        /// Creates the pass, which carries no state.
        #[init]
        fn new(_ctx: &WorkflowContextView) -> Self {
            Self
        }

        /// Signals the requested merges of works, episodes and characters.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure when `signal_requested_merges` fails after its retries.
        #[run]
        pub async fn run(
            ctx: &mut WorkflowContext<Self>,
        ) -> WorkflowResult<RequestedMergesOutcome> {
            run_requested_merges(ctx).await
        }
    }
}

#[doc(inline)]
pub use workflow_impl::{RequestedMergesWorkflow, SweepCatalogueWorkflow};

/// Runs one sweep page: waits for capacity, starts the page, and continues as new.
async fn run_sweep_page(
    ctx: &mut WorkflowContext<SweepCatalogueWorkflow>,
) -> WorkflowResult<SweepCatalogueOutcome> {
    let stored_input = ctx.state(|state| state.input);
    let due_before = match stored_input.due_before {
        Some(due_before) => due_before,
        None => ctx.workflow_time().ok_or_else(|| {
            WorkflowTermination::from(ApplicationFailure::non_retryable(
                "the sweep has no workflow time to fix its cutoff at",
            ))
        })?,
    };
    let input = SweepCatalogueInput {
        due_before: Some(due_before),
        ..stored_input
    };

    let remaining_capacity =
        match wait_for_bulk_capacity(ctx, RefreshTrigger::Sweep, CountedRuns::Refreshes).await? {
            CapacityWait::Ready(remaining_capacity) => remaining_capacity,
            CapacityWait::ContinueAsNew => return continue_sweep_as_new(ctx, input),
        };

    let page = ctx
        .execute_activity(
            UpdateServiceActivities::start_due_refreshes,
            StartDueRefreshesInput {
                entity_type: input.entity_type,
                due_before,
                previous_page_cursor: input.previous_page_cursor,
                remaining_capacity,
            },
            build_update_service_activity_options(
                START_DUE_REFRESHES_TIMEOUT,
                None,
                RefreshTrigger::Sweep,
                None,
            ),
        )
        .await?;
    let refreshes_started = input
        .refreshes_started
        .saturating_add(u64::try_from(page.refreshes_started).unwrap_or(u64::MAX));

    match find_next_sweep_input(input, page.next_page_cursor, refreshes_started) {
        Some(next_input) => continue_sweep_as_new(ctx, next_input),
        None => Ok(SweepCatalogueOutcome { refreshes_started }),
    }
}

/// Ends the run by continuing the sweep as new with `next_input`.
fn continue_sweep_as_new(
    ctx: &WorkflowContext<SweepCatalogueWorkflow>,
    next_input: SweepCatalogueInput,
) -> WorkflowResult<SweepCatalogueOutcome> {
    match ctx.continue_as_new(next_input, build_continue_on_current_build_options()) {
        Ok(never) => match never {},
        Err(termination) => Err(termination),
    }
}

/// Signals the requested merges of every entity type, works first, bounded by `review` capacity.
///
/// Checks how many `RefreshTrigger::Review` refreshes may still open below
/// `MAX_PENDING_BULK_REFRESHES` before each entity type. Stopping early when capacity is full
/// prevents unbounded open workflows and avoids re-signalling workflows still queued behind
/// provider rate limits on every 15-minute pass.
async fn run_requested_merges(
    ctx: &mut WorkflowContext<RequestedMergesWorkflow>,
) -> WorkflowResult<RequestedMergesOutcome> {
    let mut merges_requested: u64 = 0;
    for entity_type in SWEEP_ENTITY_TYPE_ORDER {
        let remaining_capacity = ctx
            .execute_activity(
                UpdateServiceActivities::count_remaining_bulk_capacity,
                CountBulkCapacityInput {
                    trigger: RefreshTrigger::Review,
                    counted_runs: CountedRuns::Refreshes,
                },
                build_update_service_activity_options(
                    BULK_CAPACITY_CHECK_TIMEOUT,
                    None,
                    RefreshTrigger::Review,
                    None,
                ),
            )
            .await?;
        if remaining_capacity == 0 {
            break;
        }
        let signalled_count = ctx
            .execute_activity(
                UpdateServiceActivities::signal_requested_merges,
                SignalRequestedMergesInput {
                    entity_type,
                    remaining_capacity,
                },
                build_update_service_activity_options(
                    SIGNAL_REQUESTED_MERGES_TIMEOUT,
                    None,
                    RefreshTrigger::Review,
                    None,
                ),
            )
            .await?;
        merges_requested =
            merges_requested.saturating_add(u64::try_from(signalled_count).unwrap_or(u64::MAX));
    }
    Ok(RequestedMergesOutcome { merges_requested })
}
