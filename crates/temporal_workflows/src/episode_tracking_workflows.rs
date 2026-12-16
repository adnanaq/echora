//! Episode airing tracking workflows running on the `episode-tracking` task queue.
//!
//! - [`TrackEpisodesWorkflow`]: daily schedule workflow that calls
//!   `start_upcoming_episode_trackers` on `update-service` and returns only the count of
//!   started trackers, keeping episode lists out of workflow history.
//! - [`TrackEpisodeWorkflow`]: per-episode durable tracker (`track-episode-<anime_id>-<number>`)
//!   that sleeps until expected air time, triggers fresh work and episode fetches, confirms
//!   airing via `GetEpisodeAiring`, emits `notification.episode.aired` through
//!   `MarkEpisodeAired`, and runs post-air follow-up refreshes.

use std::time::{Duration, SystemTime};

use echora_domain::EntityType;
use temporalio_sdk::{ApplicationFailure, ContinueAsNewOptions, WorkflowContext, WorkflowResult};
use temporalio_workflow::{TimerResult, WorkflowTermination};
use tracing::{Level, event};
use uuid::Uuid;

use crate::activities::UpdateServiceActivities;
use crate::episode_tracking_types::{
    AiringDecision, EpisodeTrackingSettings, GetEpisodeAiringInput, GetEpisodeAiringOutput,
    MovedTimeBound, TrackEpisodeInput, TrackEpisodeOutcome, TrackEpisodesOutcome,
    resolve_airing_decision, resolve_moved_air_time_bound,
};
use crate::refresh_types::{
    EntityFetchTarget, FetchRequestedUpdate, RefreshTarget, RefreshTrigger, SECONDS_PER_DAY,
    StartEntityWorkflowsInput,
};
use crate::refresh_workflow::build_update_service_activity_options;

/// Start-to-close timeout for `start_upcoming_episode_trackers` (lists + starts in parallel).
const START_TRACKERS_TIMEOUT: Duration = Duration::from_secs(120);

/// Start-to-close timeout for single-entity PostgreSQL checks and notifications.
const AIRING_RPC_TIMEOUT: Duration = Duration::from_secs(30);

/// Start-to-close timeout for `start_entity_workflows` dispatch calls.
const DISPATCH_TIMEOUT: Duration = Duration::from_secs(60);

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
            build_update_service_activity_options(
                START_TRACKERS_TIMEOUT,
                None,
                RefreshTrigger::Episode,
                None,
            ),
        )
        .await?;
    Ok(TrackEpisodesOutcome { trackers_started })
}

/// Action to take right after waking at `expected_air_at` and checking stored state.
enum WakeAction {
    Completed(TrackEpisodeOutcome),
    Resleep(SystemTime, Option<Uuid>),
    ProceedToConfirm {
        episode_id: Option<Uuid>,
        settings: EpisodeTrackingSettings,
        skip_initial_work_fetch: bool,
    },
}

/// Runs the sleep -> wake-up check -> fetch/retry -> notify -> follow-up loop.
async fn run_episode_tracker(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
) -> WorkflowResult<TrackEpisodeOutcome> {
    let input = ctx.state(|state| state.input);
    let mut expected_air_at = input.expected_air_at;

    loop {
        sleep_until_time(ctx, expected_air_at).await?;
        let (mut current_episode_id, settings, skip_initial_work_fetch) =
            match inspect_episode_on_wake(
                ctx,
                input.anime_id,
                input.episode_number,
                expected_air_at,
            )
            .await?
            {
                WakeAction::Completed(outcome) => return Ok(outcome),
                WakeAction::Resleep(moved_time, episode_id) => {
                    expected_air_at = moved_time;
                    continue_tracker_as_new_if_suggested(ctx, input, episode_id, expected_air_at)?;
                    continue;
                }
                WakeAction::ProceedToConfirm {
                    episode_id,
                    settings,
                    skip_initial_work_fetch,
                } => (episode_id, settings, skip_initial_work_fetch),
            };

        match run_airing_confirmation_rounds(
            ctx,
            input.anime_id,
            input.episode_number,
            &mut current_episode_id,
            &settings,
            skip_initial_work_fetch,
        )
        .await?
        {
            RoundOutcome::Completed(outcome) => return Ok(outcome),
            RoundOutcome::MovedWithinWindow(moved_time) => {
                expected_air_at = moved_time;
                continue_tracker_as_new_if_suggested(
                    ctx,
                    input,
                    current_episode_id,
                    expected_air_at,
                )?;
            }
        }
    }
}

/// Continues the tracker as new if Temporal suggests compacting workflow history.
fn continue_tracker_as_new_if_suggested(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    input: TrackEpisodeInput,
    episode_id: Option<Uuid>,
    expected_air_at: SystemTime,
) -> WorkflowResult<()> {
    if ctx.continue_as_new_suggested() {
        let next_input = TrackEpisodeInput {
            anime_id: input.anime_id,
            episode_id,
            episode_number: input.episode_number,
            expected_air_at,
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
    anime_id: Uuid,
    episode_number: u32,
    expected_air_at: SystemTime,
) -> WorkflowResult<WakeAction> {
    let Some(wake_output) = fetch_episode_airing(ctx, anime_id, episode_number).await? else {
        log_quiet_exit(ctx, anime_id, episode_number, "anime_not_found");
        return Ok(WakeAction::Completed(TrackEpisodeOutcome::AnimeNotFound));
    };
    let episode_id = wake_output.airing.episode_id;

    if wake_output.airing.has_aired_notification {
        return Ok(WakeAction::Completed(TrackEpisodeOutcome::AlreadyNotified));
    }
    if let Some(moved_time) = wake_output.airing.expected_air_at
        && moved_time > wake_output.airing.checked_at
    {
        return match resolve_moved_air_time_bound(
            moved_time,
            wake_output.airing.checked_at,
            &wake_output.settings,
        ) {
            MovedTimeBound::BeyondWindow => {
                log_quiet_exit(ctx, anime_id, episode_number, "moved_beyond_window");
                Ok(WakeAction::Completed(
                    TrackEpisodeOutcome::MovedBeyondWindow,
                ))
            }
            MovedTimeBound::WithinWindow => Ok(WakeAction::Resleep(moved_time, episode_id)),
        };
    }

    let skip_initial_work_fetch = episode_id.is_some()
        && wake_output
            .airing
            .work_refreshed_at
            .is_some_and(|refreshed_at| refreshed_at > expected_air_at);
    Ok(WakeAction::ProceedToConfirm {
        episode_id,
        settings: wake_output.settings,
        skip_initial_work_fetch,
    })
}

/// Result of running the air-time fetch-and-check retry rounds.
enum RoundOutcome {
    Completed(TrackEpisodeOutcome),
    MovedWithinWindow(SystemTime),
}

/// Runs 1 initial fetch round plus up to `daily_retries` retry rounds.
async fn run_airing_confirmation_rounds(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    anime_id: Uuid,
    episode_number: u32,
    current_episode_id: &mut Option<Uuid>,
    initial_settings: &EpisodeTrackingSettings,
    skip_initial_work_fetch: bool,
) -> WorkflowResult<RoundOutcome> {
    let mut settings = initial_settings.clone();
    let max_rounds = settings.get_daily_retries().saturating_add(1);

    for round in 0..max_rounds {
        let include_work = !(round == 0 && skip_initial_work_fetch);
        dispatch_airing_fetches(ctx, anime_id, *current_episode_id, include_work).await?;
        sleep_duration(ctx, settings.build_retry_wait_duration()).await?;

        let Some(check_output) = fetch_episode_airing(ctx, anime_id, episode_number).await? else {
            log_quiet_exit(ctx, anime_id, episode_number, "anime_not_found");
            return Ok(RoundOutcome::Completed(TrackEpisodeOutcome::AnimeNotFound));
        };
        settings = check_output.settings;
        *current_episode_id = check_output.airing.episode_id;

        if let Some(outcome) = apply_airing_decision(
            ctx,
            anime_id,
            episode_number,
            resolve_airing_decision(&check_output.airing, &settings),
            &settings,
        )
        .await?
        {
            return Ok(outcome);
        }
    }

    Err(WorkflowTermination::from(
        ApplicationFailure::non_retryable(format!(
            "episode {episode_number} of anime {anime_id} was not confirmed aired after {} daily retries",
            settings.get_daily_retries()
        )),
    ))
}

/// Applies one post-wait [`AiringDecision`], returning `None` when another retry round is needed.
async fn apply_airing_decision(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    anime_id: Uuid,
    episode_number: u32,
    decision: AiringDecision,
    settings: &EpisodeTrackingSettings,
) -> WorkflowResult<Option<RoundOutcome>> {
    match decision {
        AiringDecision::AlreadyNotified => Ok(Some(RoundOutcome::Completed(
            TrackEpisodeOutcome::AlreadyNotified,
        ))),
        AiringDecision::Aired {
            episode_id,
            aired_at,
        } => {
            complete_aired_episode(ctx, episode_id, aired_at, settings).await?;
            Ok(Some(RoundOutcome::Completed(TrackEpisodeOutcome::Aired)))
        }
        AiringDecision::MovedWithinWindow(moved_time) => {
            Ok(Some(RoundOutcome::MovedWithinWindow(moved_time)))
        }
        AiringDecision::MovedBeyondWindow(_) => {
            log_quiet_exit(ctx, anime_id, episode_number, "moved_beyond_window");
            Ok(Some(RoundOutcome::Completed(
                TrackEpisodeOutcome::MovedBeyondWindow,
            )))
        }
        AiringDecision::OnHiatus => {
            log_quiet_exit(ctx, anime_id, episode_number, "on_hiatus");
            Ok(Some(RoundOutcome::Completed(TrackEpisodeOutcome::OnHiatus)))
        }
        AiringDecision::NoAirTime => {
            log_quiet_exit(ctx, anime_id, episode_number, "no_air_time");
            Ok(Some(RoundOutcome::Completed(
                TrackEpisodeOutcome::NoAirTime,
            )))
        }
        AiringDecision::AiringUnconfirmed => Ok(None),
    }
}

/// Calls `MarkEpisodeAired` and runs each future post-air episode follow-up refresh.
async fn complete_aired_episode(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    episode_id: Uuid,
    aired_at: SystemTime,
    settings: &EpisodeTrackingSettings,
) -> WorkflowResult<()> {
    ctx.execute_activity(
        UpdateServiceActivities::mark_episode_aired,
        episode_id,
        build_update_service_activity_options(
            AIRING_RPC_TIMEOUT,
            None,
            RefreshTrigger::Episode,
            None,
        ),
    )
    .await?;

    for &day_offset in settings.get_follow_up_days() {
        let Some(follow_up_at) = aired_at.checked_add(Duration::from_secs(
            u64::from(day_offset) * SECONDS_PER_DAY as u64,
        )) else {
            continue;
        };
        let workflow_now = read_workflow_time(ctx)?;
        if follow_up_at <= workflow_now {
            continue;
        }
        sleep_until_time(ctx, follow_up_at).await?;
        dispatch_episode_follow_up(ctx, episode_id).await?;
    }
    Ok(())
}

/// Requests immediate `max_age = 0` fetches for the work and/or episode at air time.
async fn dispatch_airing_fetches(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    anime_id: Uuid,
    episode_id: Option<Uuid>,
    include_work: bool,
) -> WorkflowResult<()> {
    let mut fetch_requests = Vec::with_capacity(2);
    let fresh_fetch = FetchRequestedUpdate {
        providers: Vec::new(),
        max_age: Duration::ZERO,
        priority: None,
    };
    if include_work {
        fetch_requests.push(EntityFetchTarget {
            target: RefreshTarget::new(EntityType::Anime, anime_id),
            fetch: fresh_fetch.clone(),
        });
    }
    if let Some(ep_id) = episode_id {
        fetch_requests.push(EntityFetchTarget {
            target: RefreshTarget::new(EntityType::Episode, ep_id),
            fetch: fresh_fetch,
        });
    }
    if fetch_requests.is_empty() {
        return Ok(());
    }
    ctx.execute_activity(
        UpdateServiceActivities::start_entity_workflows,
        StartEntityWorkflowsInput {
            fetch_requests,
            trigger: RefreshTrigger::Episode,
            ..StartEntityWorkflowsInput::default()
        },
        build_update_service_activity_options(
            DISPATCH_TIMEOUT,
            None,
            RefreshTrigger::Episode,
            None,
        ),
    )
    .await?;
    Ok(())
}

/// Requests a post-air follow-up `max_age = 0` refresh for `episode_id`.
async fn dispatch_episode_follow_up(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    episode_id: Uuid,
) -> WorkflowResult<()> {
    ctx.execute_activity(
        UpdateServiceActivities::start_entity_workflows,
        StartEntityWorkflowsInput {
            fetch_requests: vec![EntityFetchTarget {
                target: RefreshTarget::new(EntityType::Episode, episode_id),
                fetch: FetchRequestedUpdate {
                    providers: Vec::new(),
                    max_age: Duration::ZERO,
                    priority: None,
                },
            }],
            trigger: RefreshTrigger::Episode,
            ..StartEntityWorkflowsInput::default()
        },
        build_update_service_activity_options(
            DISPATCH_TIMEOUT,
            None,
            RefreshTrigger::Episode,
            None,
        ),
    )
    .await?;
    Ok(())
}

/// Reads current airing state and active tracking settings via `get_episode_airing`.
async fn fetch_episode_airing(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    anime_id: Uuid,
    episode_number: u32,
) -> WorkflowResult<Option<GetEpisodeAiringOutput>> {
    ctx.execute_activity(
        UpdateServiceActivities::get_episode_airing,
        GetEpisodeAiringInput {
            anime_id,
            episode_number,
        },
        build_update_service_activity_options(
            AIRING_RPC_TIMEOUT,
            None,
            RefreshTrigger::Episode,
            None,
        ),
    )
    .await
    .map_err(Into::into)
}

/// Sleeps on a durable workflow timer until `target_time` if it is still in the future.
async fn sleep_until_time(
    ctx: &WorkflowContext<TrackEpisodeWorkflow>,
    target_time: SystemTime,
) -> WorkflowResult<()> {
    let workflow_now = read_workflow_time(ctx)?;
    if let Ok(wait_duration) = target_time.duration_since(workflow_now)
        && !wait_duration.is_zero()
    {
        sleep_duration(ctx, wait_duration).await?;
    }
    Ok(())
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
    anime_id: Uuid,
    episode_number: u32,
    reason: &'static str,
) {
    if !ctx.is_replaying() {
        event!(
            name: "update_service.episode_tracking.quiet_exit",
            Level::INFO,
            anime.id = %anime_id,
            episode.number = episode_number,
            exit.reason = reason,
            "episode tracker for anime {{anime.id}} episode {{episode.number}} ended quietly: {{exit.reason}}",
        );
    }
}
