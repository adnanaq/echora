//! Episode airing tracking workflows running on the `episode-tracking` task queue.
//!
//! - [`TrackEpisodesWorkflow`]: daily schedule workflow that calls
//!   `start_upcoming_episode_trackers` on `update-service` and returns only the count of
//!   started trackers, keeping episode lists out of workflow history.
//! - [`TrackEpisodeWorkflow`]: per-episode durable tracker (`track-episode-<anime_id>-<number>`)
//!   that sleeps until expected air time, re-reading that time at least daily, triggers fresh
//!   work and episode fetches, confirms airing via `GetEpisodeAiring`, emits `notification.episode.aired` through
//!   `MarkEpisodeAired`, and runs post-air follow-up refreshes.

use std::num::NonZeroU32;
use std::time::{Duration, SystemTime};

use echora_domain::EntityType;
use temporalio_common::{ActivityCloseTimeouts, RetryPolicy};
use temporalio_sdk::{
    ActivityOptions, ApplicationFailure, ContinueAsNewOptions, WorkflowContext, WorkflowResult,
};
use temporalio_workflow::{TimerResult, WorkflowTermination};
use tracing::{Level, event};
use uuid::Uuid;

use crate::UPDATE_SERVICE_TASK_QUEUE;
use crate::activities::UpdateServiceActivities;
use crate::episode_tracking_types::{
    AiringDecision, EpisodeAiring, EpisodeTrackingSettings, GetEpisodeAiringInput,
    GetEpisodeAiringOutput, MovedTimeBound, TrackEpisodeInput, TrackEpisodeOutcome,
    TrackEpisodesOutcome, resolve_airing_decision, resolve_moved_air_time_bound,
};
use crate::refresh_types::{
    EntityFetchTarget, FetchRequestedUpdate, RefreshTarget, RefreshTrigger, SECONDS_PER_DAY,
    StartEntityWorkflowsInput,
};
use crate::refresh_workflow::build_priority;

/// Start-to-close timeout for `start_upcoming_episode_trackers` (lists + starts in parallel).
const START_TRACKERS_TIMEOUT: Duration = Duration::from_secs(120);

/// Start-to-close timeout for single-entity PostgreSQL checks and notifications.
const AIRING_RPC_TIMEOUT: Duration = Duration::from_secs(30);

/// Start-to-close timeout for `start_entity_workflows` dispatch calls.
const DISPATCH_TIMEOUT: Duration = Duration::from_secs(60);

/// How long one tracker step is retried before the tracker fails.
///
/// A tracker already waits days, so riding out an outage costs nothing, while failing loses the
/// notification or the remaining follow-ups. Half a day still ends before the next daily run,
/// which starts a new tracker for an episode that is not notified yet.
const TRACKER_STEP_RETRY_WINDOW: Duration = Duration::from_hours(12);

/// Longest wait between two attempts of one tracker step.
const TRACKER_STEP_RETRY_INTERVAL_CAP: Duration = Duration::from_mins(5);

/// Longest sleep before a waiting tracker reads the expected air time again.
///
/// The daily run joins a running tracker instead of replacing it, so the tracker itself has to
/// notice an episode that moved earlier.
const AIR_TIME_CHECK_INTERVAL: Duration = Duration::from_secs(SECONDS_PER_DAY as u64);

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod workflow_impl {
    use temporalio_macros::{workflow, workflow_methods};
    use temporalio_sdk::{WorkflowContext, WorkflowContextView, WorkflowResult};

    use super::{
        TrackEpisodeInput, TrackEpisodeOutcome, TrackEpisodesOutcome, run_episode_tracker,
        run_upcoming_episodes_scheduler,
    };

    /// Daily scheduler starting one [`TrackEpisodeWorkflow`] per upcoming episode.
    #[workflow]
    #[derive(Debug, Default)]
    pub struct TrackEpisodesWorkflow;

    #[workflow_methods]
    impl TrackEpisodesWorkflow {
        /// Creates the scheduler workflow, which carries no state.
        #[init]
        fn new(_ctx: &WorkflowContextView) -> Self {
            Self
        }

        /// Lists upcoming episodes and starts their trackers in one activity, returning the count.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure when `start_upcoming_episode_trackers` fails after retries.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<TrackEpisodesOutcome> {
            run_upcoming_episodes_scheduler(ctx).await
        }
    }

    /// Per-episode durable tracker waking at air time, confirming airing, and running follow-ups.
    #[workflow]
    #[derive(Debug)]
    pub struct TrackEpisodeWorkflow {
        pub(super) input: TrackEpisodeInput,
    }

    #[workflow_methods]
    impl TrackEpisodeWorkflow {
        /// Stores the episode tracking target and initial expected air time.
        #[init]
        fn new(_ctx: &WorkflowContextView, input: TrackEpisodeInput) -> Self {
            Self { input }
        }

        /// Runs the full sleep, air-time fetch/check, notification, and follow-up lifecycle.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable workflow failure if the episode remains missing after
        /// `EPISODE_DAILY_RETRIES` rounds, a continue-as-new termination if repeated delays
        /// fill workflow history, or a cancellation.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<TrackEpisodeOutcome> {
            run_episode_tracker(ctx).await
        }
    }
}

#[doc(inline)]
pub use workflow_impl::{TrackEpisodeWorkflow, TrackEpisodesWorkflow};

/// Executes `start_upcoming_episode_trackers` on `update-service` and returns only the count.
async fn run_upcoming_episodes_scheduler(
    ctx: &WorkflowContext<TrackEpisodesWorkflow>,
) -> WorkflowResult<TrackEpisodesOutcome> {
    let trackers_started = ctx
        .execute_activity(
            UpdateServiceActivities::start_upcoming_episode_trackers,
            (),
            build_tracker_activity_options(START_TRACKERS_TIMEOUT),
        )
        .await?;
    Ok(TrackEpisodesOutcome { trackers_started })
}

/// Builds the options of a tracker step, which keeps retrying through a service outage.
fn build_tracker_activity_options(attempt_timeout: Duration) -> ActivityOptions {
    ActivityOptions::with_close_timeouts(ActivityCloseTimeouts::ScheduleAndStartToClose {
        schedule_to_close: TRACKER_STEP_RETRY_WINDOW,
        start_to_close: attempt_timeout,
    })
    .task_queue(UPDATE_SERVICE_TASK_QUEUE)
    .retry_policy(
        RetryPolicy::builder()
            .maximum_interval(TRACKER_STEP_RETRY_INTERVAL_CAP)
            .build(),
    )
    .priority(build_priority(None, RefreshTrigger::Episode))
    .build()
}

/// Action to take after waking and checking stored state.
enum WakeAction {
    Completed(TrackEpisodeOutcome),
    Resleep(AirTimeWait),
    ProceedToConfirm {
        episode_id: Option<Uuid>,
        was_episode_stored: bool,
        settings: EpisodeTrackingSettings,
        skip_initial_work_fetch: bool,
    },
}

/// An expected air time, how long is left until it, and whether its episode is stored.
#[derive(Debug, Clone, Copy)]
struct AirTimeWait {
    expected_air_at: SystemTime,
    remaining: Duration,
    was_episode_stored: bool,
}

impl AirTimeWait {
    /// Builds the wait until `expected_air_at`, zero when that time has passed at `checked_at`.
    fn new(expected_air_at: SystemTime, checked_at: SystemTime, was_episode_stored: bool) -> Self {
        Self {
            expected_air_at,
            remaining: expected_air_at
                .duration_since(checked_at)
                .unwrap_or_default(),
            was_episode_stored,
        }
    }
}

/// Returns whether the episode the tracker waits for has been stored, as of `airing`.
///
/// A missing row keeps the earlier answer only while the record names no air time for the
/// number. A number with an air time and no row belongs to an episode that is not stored yet.
const fn resolve_episode_stored(airing: &EpisodeAiring, was_episode_stored: bool) -> bool {
    airing.episode_id.is_some() || (airing.expected_air_at.is_none() && was_episode_stored)
}

/// Runs the sleep -> wake-up check -> fetch/retry -> notify -> follow-up loop.
async fn run_episode_tracker(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
) -> WorkflowResult<TrackEpisodeOutcome> {
    let input = ctx.state(|state| state.input);
    let mut air_time_wait =
        AirTimeWait::new(input.expected_air_at, read_workflow_time(ctx)?, false);

    loop {
        sleep_duration(ctx, air_time_wait.remaining.min(AIR_TIME_CHECK_INTERVAL)).await?;
        air_time_wait = match inspect_episode_on_wake(ctx, input, air_time_wait).await? {
            WakeAction::Completed(outcome) => return Ok(outcome),
            WakeAction::Resleep(next_wait) => next_wait,
            WakeAction::ProceedToConfirm {
                episode_id,
                was_episode_stored,
                settings,
                skip_initial_work_fetch,
            } => {
                match run_airing_confirmation_rounds(
                    ctx,
                    input,
                    episode_id,
                    was_episode_stored,
                    settings,
                    skip_initial_work_fetch,
                )
                .await?
                {
                    RoundOutcome::Completed(outcome) => return Ok(outcome),
                    RoundOutcome::CheckAgain(next_wait) => next_wait,
                }
            }
        };
        continue_tracker_as_new_if_suggested(ctx, input, air_time_wait.expected_air_at)?;
    }
}

/// Continues the tracker as new if Temporal suggests compacting workflow history.
fn continue_tracker_as_new_if_suggested(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
    expected_air_at: SystemTime,
) -> WorkflowResult<()> {
    if ctx.continue_as_new_suggested() {
        let next_input = TrackEpisodeInput {
            expected_air_at,
            ..input
        };
        return match ctx.continue_as_new(next_input, ContinueAsNewOptions::default()) {
            Ok(never) => match never {},
            Err(termination) => Err(termination),
        };
    }
    Ok(())
}

/// Checks stored state at wake-up before issuing any refresh fetches.
async fn inspect_episode_on_wake(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
    air_time_wait: AirTimeWait,
) -> WorkflowResult<WakeAction> {
    let Some(GetEpisodeAiringOutput { airing, settings }) =
        fetch_episode_airing(ctx, input).await?
    else {
        log_quiet_exit(ctx, input, "anime_not_found");
        return Ok(WakeAction::Completed(TrackEpisodeOutcome::AnimeNotFound));
    };

    if airing.has_aired_notification {
        return Ok(
            match run_remaining_follow_ups(ctx, input, &airing, &settings).await? {
                Some(next_wait) => WakeAction::Resleep(next_wait),
                None => WakeAction::Completed(TrackEpisodeOutcome::AlreadyNotified),
            },
        );
    }
    let was_episode_stored = resolve_episode_stored(&airing, air_time_wait.was_episode_stored);
    // A time cleared before it arrives is followed as it was: the fetch at that time settles it.
    let current_air_at = airing
        .expected_air_at
        .unwrap_or(air_time_wait.expected_air_at);
    if current_air_at > airing.checked_at {
        return match resolve_moved_air_time_bound(current_air_at, airing.checked_at, &settings) {
            MovedTimeBound::BeyondWindow => {
                log_quiet_exit(ctx, input, "moved_beyond_window");
                Ok(WakeAction::Completed(
                    TrackEpisodeOutcome::MovedBeyondWindow,
                ))
            }
            MovedTimeBound::WithinWindow => Ok(WakeAction::Resleep(AirTimeWait::new(
                current_air_at,
                airing.checked_at,
                was_episode_stored,
            ))),
        };
    }

    let skip_initial_work_fetch = airing.episode_id.is_some()
        && airing
            .work_refreshed_at
            .is_some_and(|refreshed_at| refreshed_at > current_air_at);
    Ok(WakeAction::ProceedToConfirm {
        episode_id: airing.episode_id,
        was_episode_stored,
        settings,
        skip_initial_work_fetch,
    })
}

/// Result of running the air-time fetch-and-check retry rounds.
enum RoundOutcome {
    Completed(TrackEpisodeOutcome),
    CheckAgain(AirTimeWait),
}

/// Runs 1 initial fetch round plus up to `daily_retries` retry rounds.
async fn run_airing_confirmation_rounds(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
    mut episode_id: Option<Uuid>,
    mut was_episode_stored: bool,
    mut settings: EpisodeTrackingSettings,
    skip_initial_work_fetch: bool,
) -> WorkflowResult<RoundOutcome> {
    let max_rounds = settings.get_daily_retries().saturating_add(1);

    for round in 0..max_rounds {
        let refreshed_anime_id = (round > 0 || !skip_initial_work_fetch).then_some(input.anime_id);
        request_fresh_fetches(ctx, refreshed_anime_id, episode_id).await?;
        sleep_duration(ctx, settings.build_retry_wait_duration()).await?;

        let Some(check_output) = fetch_episode_airing(ctx, input).await? else {
            log_quiet_exit(ctx, input, "anime_not_found");
            return Ok(RoundOutcome::Completed(TrackEpisodeOutcome::AnimeNotFound));
        };
        settings = check_output.settings;
        episode_id = check_output.airing.episode_id;
        was_episode_stored = resolve_episode_stored(&check_output.airing, was_episode_stored);

        if let Some(round_outcome) = apply_airing_decision(
            ctx,
            input,
            &check_output.airing,
            was_episode_stored,
            &settings,
        )
        .await?
        {
            return Ok(round_outcome);
        }
    }

    Err(WorkflowTermination::from(
        ApplicationFailure::non_retryable(format!(
            "episode {} of anime {} was not confirmed aired after {} daily retries",
            input.episode_number,
            input.anime_id,
            settings.get_daily_retries()
        )),
    ))
}

/// Applies one post-wait [`AiringDecision`], returning `None` when another retry round is needed.
async fn apply_airing_decision(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
    airing: &EpisodeAiring,
    was_episode_stored: bool,
    settings: &EpisodeTrackingSettings,
) -> WorkflowResult<Option<RoundOutcome>> {
    let outcome = match resolve_airing_decision(airing, was_episode_stored, settings) {
        AiringDecision::AiringUnconfirmed => return Ok(None),
        AiringDecision::MovedWithinWindow(moved_time) => {
            return Ok(Some(RoundOutcome::CheckAgain(AirTimeWait::new(
                moved_time,
                airing.checked_at,
                was_episode_stored,
            ))));
        }
        AiringDecision::Aired {
            episode_id,
            aired_at,
        } => {
            if !mark_episode_aired(ctx, episode_id).await? {
                // The record changed after the check, so the tracker reads and decides again.
                return Ok(Some(RoundOutcome::CheckAgain(AirTimeWait::new(
                    aired_at,
                    airing.checked_at,
                    was_episode_stored,
                ))));
            }
            if let Some(next_wait) = run_remaining_follow_ups(ctx, input, airing, settings).await? {
                return Ok(Some(RoundOutcome::CheckAgain(next_wait)));
            }
            TrackEpisodeOutcome::Aired
        }
        AiringDecision::AlreadyNotified => {
            if let Some(next_wait) = run_remaining_follow_ups(ctx, input, airing, settings).await? {
                return Ok(Some(RoundOutcome::CheckAgain(next_wait)));
            }
            TrackEpisodeOutcome::AlreadyNotified
        }
        AiringDecision::MovedBeyondWindow(_) => {
            log_quiet_exit(ctx, input, "moved_beyond_window");
            TrackEpisodeOutcome::MovedBeyondWindow
        }
        AiringDecision::OnHiatus => {
            log_quiet_exit(ctx, input, "on_hiatus");
            TrackEpisodeOutcome::OnHiatus
        }
        AiringDecision::NoAirTime => {
            log_quiet_exit(ctx, input, "no_air_time");
            TrackEpisodeOutcome::NoAirTime
        }
    };
    Ok(Some(RoundOutcome::Completed(outcome)))
}

/// Calls `MarkEpisodeAired` and returns whether this call wrote the notification.
async fn mark_episode_aired(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    episode_id: Uuid,
) -> WorkflowResult<bool> {
    ctx.execute_activity(
        UpdateServiceActivities::mark_episode_aired,
        episode_id,
        build_tracker_activity_options(AIRING_RPC_TIMEOUT),
    )
    .await
    .map_err(Into::into)
}

/// Runs each post-air episode refresh whose time is still ahead.
///
/// The record is read at least daily on the way. Once the tracked number belongs to an episode
/// that is not notified, such as after a provider removed the notified one, the result holds the
/// wait for that episode's air time. No other tracker can run for the number meanwhile.
async fn run_remaining_follow_ups(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
    airing: &EpisodeAiring,
    settings: &EpisodeTrackingSettings,
) -> WorkflowResult<Option<AirTimeWait>> {
    let (Some(episode_id), Some(aired_at)) = (airing.episode_id, airing.aired_at) else {
        return Ok(None);
    };
    for &day_offset in settings.get_follow_up_days() {
        let follow_up_delay = Duration::from_secs(u64::from(day_offset) * SECONDS_PER_DAY as u64);
        let Some(follow_up_at) = aired_at.checked_add(follow_up_delay) else {
            continue;
        };
        let mut is_follow_up_ahead = false;
        while let Ok(remaining) = follow_up_at.duration_since(read_workflow_time(ctx)?)
            && !remaining.is_zero()
        {
            is_follow_up_ahead = true;
            sleep_duration(ctx, remaining.min(AIR_TIME_CHECK_INTERVAL)).await?;
            let Some(current) = fetch_episode_airing(ctx, input).await? else {
                return Ok(None);
            };
            if let Some(next_wait) = find_unnotified_air_time(&current.airing, aired_at) {
                return Ok(Some(next_wait));
            }
        }
        if is_follow_up_ahead {
            request_fresh_fetches(ctx, None, Some(episode_id)).await?;
        }
    }
    Ok(None)
}

/// Finds the wait for a later episode that now holds the number and is not notified yet.
///
/// A time no later than `followed_air_time` is the followed episode's own, which the broadcast
/// can still name after that episode was deleted.
fn find_unnotified_air_time(
    airing: &EpisodeAiring,
    followed_air_time: SystemTime,
) -> Option<AirTimeWait> {
    let expected_air_at = airing.expected_air_at?;
    let is_later_episode = expected_air_at > followed_air_time;
    (is_later_episode && !airing.has_aired_notification).then(|| {
        AirTimeWait::new(
            expected_air_at,
            airing.checked_at,
            airing.episode_id.is_some(),
        )
    })
}

/// Asks the refreshes of the named work and episode to fetch every page again.
///
/// The request carries the `episode` trigger's priority itself, since a refresh that is already
/// running, such as a sweep's, keeps its own lower priority otherwise.
async fn request_fresh_fetches(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    anime_id: Option<Uuid>,
    episode_id: Option<Uuid>,
) -> WorkflowResult<()> {
    let anime_target = anime_id.map(|id| RefreshTarget::new(EntityType::Anime, id));
    let episode_target = episode_id.map(|id| RefreshTarget::new(EntityType::Episode, id));
    let fetch_requests: Vec<EntityFetchTarget> = anime_target
        .into_iter()
        .chain(episode_target)
        .map(|target| EntityFetchTarget {
            target,
            fetch: FetchRequestedUpdate {
                providers: Vec::new(),
                max_age: Duration::ZERO,
                priority: NonZeroU32::new(RefreshTrigger::Episode.default_priority_key()),
            },
        })
        .collect();
    ctx.execute_activity(
        UpdateServiceActivities::start_entity_workflows,
        StartEntityWorkflowsInput {
            fetch_requests,
            trigger: RefreshTrigger::Episode,
            ..StartEntityWorkflowsInput::default()
        },
        build_tracker_activity_options(DISPATCH_TIMEOUT),
    )
    .await?;
    Ok(())
}

/// Reads current airing state and active tracking settings via `get_episode_airing`.
async fn fetch_episode_airing(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
) -> WorkflowResult<Option<GetEpisodeAiringOutput>> {
    ctx.execute_activity(
        UpdateServiceActivities::get_episode_airing,
        GetEpisodeAiringInput {
            anime_id: input.anime_id,
            episode_number: input.episode_number,
        },
        build_tracker_activity_options(AIRING_RPC_TIMEOUT),
    )
    .await
    .map_err(Into::into)
}

/// Sleeps for `duration` on a durable Temporal timer, returning cancelled if cancelled.
async fn sleep_duration(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    duration: Duration,
) -> WorkflowResult<()> {
    if duration.is_zero() {
        return Ok(());
    }
    match ctx.timer(duration).await {
        TimerResult::Fired => Ok(()),
        TimerResult::Cancelled => Err(WorkflowTermination::cancelled()),
    }
}

/// Reads deterministic workflow time or fails non-retryably if Temporal did not supply one.
fn read_workflow_time(ctx: &WorkflowContext<TrackEpisodeWorkflow>) -> WorkflowResult<SystemTime> {
    ctx.workflow_time().ok_or_else(|| {
        WorkflowTermination::from(ApplicationFailure::non_retryable(
            "TrackEpisodeWorkflow has no deterministic workflow time available",
        ))
    })
}

/// Emits a replay-safe structured info event when a tracker ends quietly without alerting.
fn log_quiet_exit(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
    reason: &'static str,
) {
    if !ctx.is_replaying() {
        event!(
            name: "update_service.episode_tracking.quiet_exit",
            Level::INFO,
            anime.id = %input.anime_id,
            episode.number = input.episode_number,
            exit.reason = reason,
            "episode tracker for anime {{anime.id}} episode {{episode.number}} ended quietly: {{exit.reason}}",
        );
    }
}
