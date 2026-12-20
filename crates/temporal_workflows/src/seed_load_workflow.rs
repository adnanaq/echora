//! `LoadSeedReleaseWorkflow`: turns a cleaned seed into works and page links in PostgreSQL.
//!
//! The operator starts it with the workflow ID `seed-release` and the `FAIL` conflict policy,
//! so a second load is refused while one runs, passing the cleaned seed's key in the seed store
//! and the hash from `cleaned_seed.jsonl.sha256`:
//!
//! ```text
//! temporal workflow start --namespace echora-dev --task-queue update-service \
//!   --type LoadSeedReleaseWorkflow --workflow-id seed-release \
//!   --id-conflict-policy Fail --fail-existing \
//!   --input '{"seed_key":"cleaned_seed.jsonl","seed_sha256":"<hash>"}'
//! ```
//!
//! The first run plans; every run then applies one batch of the plan and continues as new, so
//! the load's history stays small however large the seed. Creates come first, then relinks in
//! page-key order, then deletes, so no page is ever a source of two works, and refreshes last.
//! Before each refresh batch the load waits until both its running refreshes and the agent
//! runs they started are below `MAX_PENDING_BULK_REFRESHES`.

use std::time::Duration;

use temporalio_common::RetryPolicy;
use temporalio_sdk::{ActivityOptions, WorkflowContext, WorkflowResult};

use crate::UPDATE_SERVICE_TASK_QUEUE;
use crate::activities::UpdateServiceActivities;
use crate::refresh_types::RefreshTrigger;
use crate::refresh_workflow::{build_continue_on_current_build_options, build_priority};
use crate::seed_load_types::{
    ApplySeedLoadItemsInput, LoadSeedReleaseInput, LoadSeedReleaseOutcome, PlanSeedLoadInput,
    SEED_LOAD_BATCH_SIZE, SeedLoadPlan, SeedLoadStep,
};
use crate::sweep_types::CountedRuns;
use crate::sweep_workflows::{CapacityWait, wait_for_bulk_capacity};

/// Start-to-close timeout of `plan_seed_load`.
///
/// Reading a seed of tens of thousands of works and looking up a few hundred batches of page
/// owners takes a few minutes; half an hour leaves room for a slow PostgreSQL Service.
const PLAN_SEED_LOAD_TIMEOUT: Duration = Duration::from_mins(30);

/// Start-to-close timeout of `apply_seed_load_items`.
///
/// One batch is one `CreateAnime` transaction or up to [`SEED_LOAD_BATCH_SIZE`] relinks or
/// deletes, each a short transaction; ten minutes covers a batch of slow ones.
const APPLY_SEED_LOAD_ITEMS_TIMEOUT: Duration = Duration::from_mins(10);

/// Start-to-close timeout of `start_seed_load_refreshes`, sized like the sweep's page start.
const START_SEED_LOAD_REFRESHES_TIMEOUT: Duration = Duration::from_secs(120);

/// Heartbeat timeout of the seed load's activities.
///
/// The activities heartbeat every 20 seconds, so a worker that dies mid-batch is noticed
/// within a minute and the batch moves to another replica instead of waiting out its
/// start-to-close timeout.
const SEED_LOAD_HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(60);

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod workflow_impl {
    use temporalio_macros::{workflow, workflow_methods};
    use temporalio_sdk::{WorkflowContext, WorkflowContextView, WorkflowResult};

    use super::{LoadSeedReleaseInput, LoadSeedReleaseOutcome, run_seed_load_batch};

    /// Seed load applying one batch of its plan per run.
    #[workflow]
    #[derive(Debug)]
    pub struct LoadSeedReleaseWorkflow {
        pub(super) input: LoadSeedReleaseInput,
    }

    #[workflow_methods]
    impl LoadSeedReleaseWorkflow {
        /// Stores the input the run continues from.
        #[init]
        fn new(_ctx: &WorkflowContextView, input: LoadSeedReleaseInput) -> Self {
            Self { input }
        }

        /// Plans on the first run, applies one batch, and continues as new until done.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure when an activity fails after its retries, such as for a
        /// changed seed or plan, a continue-as-new termination between batches, or a
        /// cancellation.
        #[run]
        pub async fn run(
            ctx: &mut WorkflowContext<Self>,
        ) -> WorkflowResult<LoadSeedReleaseOutcome> {
            run_seed_load_batch(ctx).await
        }
    }
}

#[doc(inline)]
pub use workflow_impl::LoadSeedReleaseWorkflow;

/// Initial retry backoff for seed-load activities after a transient infrastructure error.
const SEED_LOAD_RETRY_INITIAL_INTERVAL: Duration = Duration::from_secs(2);

/// Maximum retry backoff interval for seed-load activities (~1 minute cap).
const SEED_LOAD_RETRY_MAX_INTERVAL: Duration = Duration::from_secs(60);

/// Maximum attempts for seed-load activities (~10 minutes of backoff headroom before failing).
///
/// Permanent errors (hash mismatches, malformed lines, invalid arguments, ownership conflicts)
/// are returned as non-retryable failures and fail on attempt 1.
const SEED_LOAD_RETRY_MAX_ATTEMPTS: u32 = 15;

/// Builds the retry policy of the seed load's activities so brief PostgreSQL or store outages
/// do not abort a multi-hour load while permanent errors still fail immediately.
fn seed_load_retry_policy() -> RetryPolicy {
    RetryPolicy::builder()
        .initial_interval(SEED_LOAD_RETRY_INITIAL_INTERVAL)
        .maximum_interval(SEED_LOAD_RETRY_MAX_INTERVAL)
        .maximum_attempts(SEED_LOAD_RETRY_MAX_ATTEMPTS)
        .build()
}

/// Builds the options of the seed load's activities on the `update-service` queue.
fn build_seed_load_activity_options(timeout: Duration) -> ActivityOptions {
    ActivityOptions::with_start_to_close_timeout(timeout)
        .task_queue(UPDATE_SERVICE_TASK_QUEUE)
        .heartbeat_timeout(SEED_LOAD_HEARTBEAT_TIMEOUT)
        .retry_policy(seed_load_retry_policy())
        .priority(build_priority(None, RefreshTrigger::Seed))
        .build()
}

/// Ensures `input.plan` is populated, planning the seed once on the first run.
async fn ensure_seed_load_plan(
    ctx: &WorkflowContext<LoadSeedReleaseWorkflow>,
    input: &mut LoadSeedReleaseInput,
) -> WorkflowResult<SeedLoadPlan> {
    if let Some(plan) = input.plan.clone() {
        return Ok(plan);
    }
    let plan = ctx
        .execute_activity(
            UpdateServiceActivities::plan_seed_load,
            PlanSeedLoadInput {
                seed_key: input.seed_key.clone(),
                seed_sha256: input.seed_sha256.clone(),
            },
            build_seed_load_activity_options(PLAN_SEED_LOAD_TIMEOUT),
        )
        .await?;
    input.plan = Some(plan.clone());
    Ok(plan)
}

/// Runs one batch of the load: plans first if needed, then applies the next run of items.
async fn run_seed_load_batch(
    ctx: &mut WorkflowContext<LoadSeedReleaseWorkflow>,
) -> WorkflowResult<LoadSeedReleaseOutcome> {
    let mut input = ctx.state(|state| state.input.clone());
    let plan = ensure_seed_load_plan(ctx, &mut input).await?;

    let Some((step, step_end)) = plan.find_step(input.next_item) else {
        return Ok(LoadSeedReleaseOutcome {
            plan,
            refreshes_started: input.refreshes_started,
        });
    };
    let batch_limit = u32::try_from(step_end.saturating_sub(input.next_item))
        .unwrap_or(u32::MAX)
        .min(SEED_LOAD_BATCH_SIZE);

    let (item_count, next_byte_offset) = if step == SeedLoadStep::Refresh {
        let Some(item_count) = wait_for_refresh_capacity(ctx, batch_limit).await? else {
            return continue_seed_load_as_new(ctx, input);
        };
        let refresh_output = ctx
            .execute_activity(
                UpdateServiceActivities::start_seed_load_refreshes,
                build_item_run(&plan, input.next_item, input.next_byte_offset, item_count),
                build_seed_load_activity_options(START_SEED_LOAD_REFRESHES_TIMEOUT),
            )
            .await?;
        input.refreshes_started = input
            .refreshes_started
            .saturating_add(u64::try_from(refresh_output.refreshes_started).unwrap_or(u64::MAX));
        (item_count, refresh_output.next_byte_offset)
    } else {
        let apply_output = ctx
            .execute_activity(
                UpdateServiceActivities::apply_seed_load_items,
                build_item_run(&plan, input.next_item, input.next_byte_offset, batch_limit),
                build_seed_load_activity_options(APPLY_SEED_LOAD_ITEMS_TIMEOUT),
            )
            .await?;
        (apply_output.items_applied, apply_output.next_byte_offset)
    };
    input.next_item = input.next_item.saturating_add(u64::from(item_count));
    input.next_byte_offset = next_byte_offset;
    continue_seed_load_as_new(ctx, input)
}

/// Waits until both the load's refreshes and their agent runs have remaining capacity.
///
/// The two counts are read one after the other, so the second wait can let some of the
/// first count's refreshes finish; the batch then starts slightly fewer than it could. Both
/// counts come from Temporal's visibility store and are approximate anyway.
///
/// Returns how many refreshes the batch may start, at most `batch_limit`, or `None` when
/// Temporal suggested continuing as new during the wait.
async fn wait_for_refresh_capacity(
    ctx: &WorkflowContext<LoadSeedReleaseWorkflow>,
    batch_limit: u32,
) -> WorkflowResult<Option<u32>> {
    let refresh_capacity =
        match wait_for_bulk_capacity(ctx, RefreshTrigger::Seed, CountedRuns::Refreshes).await? {
            CapacityWait::Ready(remaining_capacity) => remaining_capacity,
            CapacityWait::ContinueAsNew => return Ok(None),
        };
    let agent_run_capacity =
        match wait_for_bulk_capacity(ctx, RefreshTrigger::Seed, CountedRuns::AgentRuns).await? {
            CapacityWait::Ready(remaining_capacity) => remaining_capacity,
            CapacityWait::ContinueAsNew => return Ok(None),
        };
    Ok(Some(
        batch_limit.min(refresh_capacity).min(agent_run_capacity),
    ))
}

/// Names a run of `item_count` plan items starting at `first_item` and `byte_offset`.
fn build_item_run(
    plan: &SeedLoadPlan,
    first_item: u64,
    byte_offset: u64,
    item_count: u32,
) -> ApplySeedLoadItemsInput {
    ApplySeedLoadItemsInput {
        plan_key: plan.plan_key.clone(),
        plan_sha256: plan.plan_sha256.clone(),
        plan_etag: plan.plan_etag.clone(),
        first_item,
        byte_offset,
        item_count,
    }
}

/// Ends the run by continuing the load as new with `next_input`.
fn continue_seed_load_as_new(
    ctx: &WorkflowContext<LoadSeedReleaseWorkflow>,
    next_input: LoadSeedReleaseInput,
) -> WorkflowResult<LoadSeedReleaseOutcome> {
    match ctx.continue_as_new(next_input, build_continue_on_current_build_options()) {
        Ok(never) => match never {},
        Err(termination) => Err(termination),
    }
}
