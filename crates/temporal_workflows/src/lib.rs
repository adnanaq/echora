//! Temporal workflow, activity, and task-queue definitions for Echora.
//!
//! Centralizes the names every Temporal worker and client must agree on:
//!
//! - the development namespace, `echora-dev` ([`DEFAULT_TEMPORAL_NAMESPACE`]); production
//!   runs in `echora`, set through `TEMPORAL_NAMESPACE`,
//! - the task queues ([`UPDATE_SERVICE_TASK_QUEUE`], [`AGENT_SERVICE_TASK_QUEUE`] and one
//!   `provider-<name>` queue per provider in [`PAGE_FETCH_PROVIDERS`]),
//! - the `RefreshTrigger` search attribute ([`REFRESH_TRIGGER_SEARCH_ATTRIBUTE`]).
//!
//! [`build_worker_options`] starts a Temporal `WorkerOptionsBuilder` for one queue with
//! deployment-based Worker Versioning applied, and [`build_update_service_worker_options`]
//! registers the Update Service workflows and activities on the appropriate queue.
//!
//! # Features
//!
//! - `spike`: the ECHO-95 SDK spike workflow and activities, plus
//!   `build_spike_worker_options`, which registers them.
//! - `test-util`: `testing::start_local_environment`, which starts a Temporal CLI dev server
//!   configured like the development server in `docker/docker-compose.dev.yml`, plus
//!   `UpdateServicePorts::noop` and `with_heartbeat_interval`.

mod activities;
mod budgeted_fetch_types;
mod budgeted_fetch_workflow;
mod episode_tracking_types;
mod episode_tracking_workflows;
mod ports;
mod refresh_entity_workflows;
mod refresh_types;
mod refresh_workflow;
mod seed_load_plan;
mod seed_load_steps;
mod seed_load_types;
mod seed_load_workflow;
mod sweep_types;
mod sweep_workflows;

use std::borrow::Cow;
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

use echora_domain::{EntityType, Provider};
use temporalio_common::worker::{
    VersioningBehavior, WorkerDeploymentOptions, WorkerDeploymentVersion,
};
use temporalio_sdk::runtime::worker_tuner::{FixedSizeSlotSupplier, WorkerTuner};
use temporalio_sdk::workflows::WorkflowRegistrationError;
use temporalio_sdk::{WorkerOptions, WorkerOptionsBuilder, worker_options_builder};

#[doc(inline)]
pub use activities::{
    MAX_ABORTED_RETRIES_PER_ATTEMPT, ProviderActivities, REFRESH_PAGE_HEARTBEAT_INTERVAL,
    UpdateServiceActivities,
};
#[doc(inline)]
pub use budgeted_fetch_types::{
    BUDGETED_FETCH_BATCH_SIZE, BUDGETED_FETCH_CHECK_INTERVAL, BudgetedPage, BudgetedPageBatch,
    FIRST_PROVIDER_PAUSE, FetchBudgetedPagesInput, MAX_PENDING_PAGE_REQUESTS, MAX_PROVIDER_PAUSE,
    PROVIDER_FAILURES_BEFORE_PAUSE, ProviderPause, build_budgeted_fetch_workflow_id,
    has_recent_missing_answer, select_due_budgeted_pages,
};
#[doc(inline)]
pub use budgeted_fetch_workflow::FetchBudgetedPagesWorkflow;
#[doc(inline)]
pub use episode_tracking_types::{
    AiringDecision, DEFAULT_EPISODE_DAILY_RETRIES, DEFAULT_EPISODE_FOLLOW_UP_DAYS,
    DEFAULT_EPISODE_RETRY_DAYS, DEFAULT_EPISODE_RETRY_WAIT_HOURS,
    DEFAULT_EPISODE_TRACKING_WINDOW_DAYS, EPISODE_TRACKING_TASK_QUEUE, EpisodeAiring,
    EpisodeTrackingSettings, GetEpisodeAiringInput, GetEpisodeAiringOutput,
    InvalidEpisodeTrackingSettingsError, TRACK_EPISODES_INTERVAL, TRACK_EPISODES_SCHEDULE_ID,
    TrackEpisodeInput, TrackEpisodeOutcome, TrackEpisodesOutcome, UpcomingEpisode,
    build_track_episode_workflow_id, resolve_airing_decision,
};
#[doc(inline)]
pub use episode_tracking_workflows::{TrackEpisodeWorkflow, TrackEpisodesWorkflow};
#[doc(inline)]
pub use ports::{
    CatalogueDataPort, MergeAttemptOutcome, PortError, SeedLoadDataPort, UpdateServicePorts,
    WorkflowStarterPort,
};
#[doc(inline)]
pub use refresh_entity_workflows::{RefreshCharacterWorkflow, RefreshEpisodeWorkflow};
#[doc(inline)]
pub use refresh_types::{
    DEFAULT_BUDGETED_PROVIDERS, DEFAULT_MERGE_COALESCE_WAIT_SECONDS,
    DEFAULT_MERGE_FIRST_WAIT_MINUTES, DEFAULT_MERGE_VERSION, DEFAULT_REFRESH_AFTER_DAYS,
    EntityFetchTarget, EntityPageSummary, FetchRequestedUpdate, InvalidRefreshSettingsError,
    LoadRefreshStateInput, LoadRefreshStateOutput, MAX_PAGE_RETRY_BACKOFF_HOURS, MAX_PRIORITY_KEY,
    MIN_PRIORITY_KEY, MergeEntityOutput, ParseTriggerError, RecordRefreshInput,
    RefreshAnimeOutcome, RefreshEntityInput, RefreshEntityOutcome, RefreshOutcome,
    RefreshPageInput, RefreshPageOutput, RefreshSettings, RefreshState, RefreshTarget,
    RefreshTrigger, SECONDS_PER_DAY, SECONDS_PER_MINUTE, StartEntityWorkflowsInput,
    SynopsisWorkflowInput, WriteSynopsisWorkflow, build_refresh_anime_workflow_id,
    build_refresh_character_workflow_id, build_refresh_entity_workflow_id,
    build_refresh_episode_workflow_id, build_write_synopsis_workflow_id, encode_workflow_input,
};
#[doc(inline)]
pub use refresh_workflow::{
    PageFetchResult, RefreshAnimeWorkflow, build_priority, compute_page_backoff_seconds,
    compute_refresh_after, find_providers_without_page_fetcher, is_page_due, matches_fetch_request,
    merge_priority, select_pages_to_refresh,
};
#[doc(inline)]
pub use seed_load_plan::{
    SeedLoadError, build_seed_load_plan, check_file_sha256, compute_sha256_hex,
    parse_plan_lines_prefix, read_seed_lines, write_plan_lines,
};
#[doc(inline)]
pub use seed_load_types::{
    AGENT_RUN_WORKFLOW_TYPE, AnimePageOwner, ApplySeedLoadItemsInput, ApplySeedLoadItemsOutput,
    DeleteAnimeAttempt, LoadSeedReleaseInput, LoadSeedReleaseOutcome, NewAnime,
    PAGE_OWNER_LOOKUP_BATCH_SIZE, PageMove, PageRename, PlanSeedLoadInput, SEED_LOAD_BATCH_SIZE,
    SEED_LOAD_PLAN_KEY, SEED_LOAD_WORKFLOW_ID, SeedLine, SeedLoadPlan, SeedLoadPlanItem,
    SeedLoadStep, StartSeedLoadRefreshesOutput,
};
#[doc(inline)]
pub use seed_load_workflow::LoadSeedReleaseWorkflow;
#[doc(inline)]
pub use sweep_types::{
    BULK_CAPACITY_CHECK_INTERVAL, BulkRefreshSettings, CountBulkCapacityInput, CountedRuns,
    DEFAULT_MAX_PENDING_BULK_REFRESHES, DEFAULT_ON_DEMAND_REFRESH_AGE_YEARS,
    DEFAULT_SWEEP_PAGE_SIZE, DueCursor, DueEntitiesRequest, DueEntity, REQUESTED_MERGES_INTERVAL,
    REQUESTED_MERGES_SCHEDULE_ID, RequestedMergesOutcome, SWEEP_CATALOGUE_INTERVAL,
    SWEEP_CATALOGUE_SCHEDULE_ID, SWEEP_ENTITY_TYPE_ORDER, SignalRequestedMergesInput,
    StartDueRefreshesInput, StartDueRefreshesOutput, SweepCatalogueInput, SweepCatalogueOutcome,
};
#[doc(inline)]
pub use sweep_workflows::{
    RequestedMergesWorkflow, SweepCatalogueWorkflow, build_open_agent_runs_query,
    build_open_bulk_runs_query, build_running_refreshes_query, find_next_sweep_input,
};

/// Development namespace, used when `TEMPORAL_NAMESPACE` is unset.
///
/// Production sets `TEMPORAL_NAMESPACE` to `echora`, so a worker started without it
/// polls the development namespace and never takes production work.
pub const DEFAULT_TEMPORAL_NAMESPACE: &str = "echora-dev";

/// Task queue for Update Service workflows, merges, and workflow starters.
pub const UPDATE_SERVICE_TASK_QUEUE: &str = "update-service";

/// Task queue for AI agent activities handled by `agent_service`.
pub const AGENT_SERVICE_TASK_QUEUE: &str = "agent-service";

/// Temporal Keyword search attribute recording the trigger of a refresh.
pub const REFRESH_TRIGGER_SEARCH_ATTRIBUTE: &str = "RefreshTrigger";

/// Providers whose pages the enrichment service fetches, sorted by name.
///
/// Each one has a `provider-<name>` task queue that an Update Service worker polls. A refresh
/// skips the pages of every other [`Provider`], since no worker would take their fetches.
// TODO: add each remaining provider here once the enrichment service fetches its pages,
// which ECHO-80 (Simkl), ECHO-81 (LiveChart) and ECHO-82 (Anime News Network) cover.
// AnimeCountdown has no fetcher issue yet. Once every provider has a fetcher, remove this
// list and `has_page_fetcher`, start a worker for each of `Provider::ALL`, and let
// `select_pages_to_refresh` accept pages of every provider.
pub const PAGE_FETCH_PROVIDERS: [Provider; 8] = [
    Provider::AniDb,
    Provider::AniList,
    Provider::AnimePlanet,
    Provider::AnimeSchedule,
    Provider::AniSearch,
    Provider::Kitsu,
    Provider::Mal,
    Provider::Syoboi,
];

/// Returns whether the enrichment service fetches pages for `(provider, entity_type)`.
///
/// Mirrors `supported_entity_types` on each fetcher in `libs/enrichment/src/enrichment/sources/`:
/// - `mal`, `kitsu`: anime, episode, character
/// - `anidb`, `anilist`, `anime_planet`, `anisearch`: anime, character
/// - `animeschedule`, `syoboi`: anime
/// - `ann`, `livechart`, `simkl`, `animecountdown`: none
///
/// # Examples
///
/// ```
/// use echora_domain::{EntityType, Provider};
/// use temporal_workflows::has_page_fetcher;
///
/// assert!(has_page_fetcher(Provider::Mal, EntityType::Episode));
/// assert!(!has_page_fetcher(Provider::AniDb, EntityType::Episode));
/// assert!(has_page_fetcher(Provider::AniDb, EntityType::Anime));
/// assert!(!has_page_fetcher(Provider::Ann, EntityType::Anime));
/// ```
#[must_use]
pub const fn has_page_fetcher(provider: Provider, entity_type: EntityType) -> bool {
    match provider {
        Provider::Mal | Provider::Kitsu => true,
        Provider::AniDb | Provider::AniList | Provider::AnimePlanet | Provider::AniSearch => {
            matches!(entity_type, EntityType::Anime | EntityType::Character)
        }
        Provider::AnimeSchedule | Provider::Syoboi => matches!(entity_type, EntityType::Anime),
        Provider::Ann | Provider::LiveChart | Provider::Simkl | Provider::AnimeCountdown => false,
    }
}

/// Task queue a worker polls, which decides what the worker registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WorkerQueueSpec {
    /// Registers workflows and core orchestration activities on `update-service`.
    UpdateService,
    /// Registers episode airing tracking workflows on `episode-tracking` (`AutoUpgrade` when versioned).
    EpisodeTracking,
    /// Registers provider fetch activities on `provider-<name>`.
    Provider(Provider),
    /// Registers AI activities on `agent-service`.
    AgentService,
}

impl WorkerQueueSpec {
    /// Returns the Temporal task queue name for this worker specification.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::Provider;
    /// use temporal_workflows::WorkerQueueSpec;
    ///
    /// assert_eq!(WorkerQueueSpec::UpdateService.task_queue(), "update-service");
    /// assert_eq!(
    ///     WorkerQueueSpec::Provider(Provider::Mal).task_queue(),
    ///     "provider-mal"
    /// );
    /// ```
    #[must_use]
    pub const fn task_queue(self) -> &'static str {
        match self {
            Self::UpdateService => UPDATE_SERVICE_TASK_QUEUE,
            Self::EpisodeTracking => EPISODE_TRACKING_TASK_QUEUE,
            Self::Provider(provider) => match provider {
                Provider::Mal => "provider-mal",
                Provider::AniList => "provider-anilist",
                Provider::AniDb => "provider-anidb",
                Provider::AniSearch => "provider-anisearch",
                Provider::Ann => "provider-ann",
                Provider::LiveChart => "provider-livechart",
                Provider::Simkl => "provider-simkl",
                Provider::AnimeCountdown => "provider-animecountdown",
                Provider::Syoboi => "provider-syoboi",
                Provider::Kitsu => "provider-kitsu",
                Provider::AnimePlanet => "provider-anime_planet",
                Provider::AnimeSchedule => "provider-animeschedule",
            },
            Self::AgentService => AGENT_SERVICE_TASK_QUEUE,
        }
    }
}

impl fmt::Display for WorkerQueueSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.task_queue())
    }
}

/// Default daily `AniDB` request budget (`ANIDB_DAILY_BUDGET` in `docs/architecture/update_service.md`).
///
/// `AniDB` publishes no daily limit, but banned this client after about 235 requests in one day.
/// 200 a day paces `provider-anidb` at one request about every 7 minutes (~0.00231 RPS) and
/// leaves about 35 requests a day for everything else that uses `AniDB` from the same address.
pub const DEFAULT_ANIDB_DAILY_BUDGET: NonZeroU32 = require_non_zero_budget(200);

/// Default concurrent `refresh_page` activity cap for browser-crawled and strictly paced providers.
///
/// Caps concurrent activity execution on `provider-mal` and `provider-anime_planet` (Chrome
/// browser crawlers) and `provider-anisearch` (strictly serialized `PoliteHttpClient` waits)
/// so slow page fetches cannot exhaust worker memory or pile up behind in-process locks.
pub const DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS: NonZeroUsize = require_non_zero_slots(2);

/// Seconds in one day as floating-point, derived from [`SECONDS_PER_DAY`] for daily-budget RPS math.
#[expect(
    clippy::cast_precision_loss,
    reason = "SECONDS_PER_DAY (86_400) fits losslessly in an IEEE-754 f64 significand"
)]
const SECONDS_PER_DAY_FOR_RPS: f64 = SECONDS_PER_DAY as f64;

/// Strict single-slot concurrency cap for `provider-anidb` so requests never burst concurrently.
const ANIDB_ACTIVITY_SLOTS: NonZeroUsize = require_non_zero_slots(1);

/// MAL page fetch pace (`1 req / 3s` across ~4 requests per page after ECHO-138 episode lists).
const MAL_QUEUE_RPS_LIMIT: f64 = 0.08;

/// aniSearch page fetch pace (`1 req / 3s` via `PoliteHttpClient` across ~4 requests per anime page).
const ANISEARCH_QUEUE_RPS_LIMIT: f64 = 0.08;

/// Anime-Planet page fetch pace (`1 req / 1.5s` across ~2 requests per page).
const ANIME_PLANET_QUEUE_RPS_LIMIT: f64 = 0.33;

/// `AniList` GraphQL page fetch pace (well below published 90 req/min limit with pagination headroom).
const ANILIST_QUEUE_RPS_LIMIT: f64 = 0.50;

/// Kitsu REST API page fetch pace (1 main request + 6 concurrent paginated sub-endpoints per anime page).
const KITSU_QUEUE_RPS_LIMIT: f64 = 0.50;

/// Conservative default page fetch pace for lightweight APIs (`animeschedule`, `syoboi`, future providers).
const DEFAULT_PROVIDER_QUEUE_RPS_LIMIT: f64 = 1.0;

const fn require_non_zero_budget(raw_budget: u32) -> NonZeroU32 {
    match NonZeroU32::new(raw_budget) {
        Some(daily_budget) => daily_budget,
        None => panic!("expected non-zero daily budget constant"),
    }
}

const fn require_non_zero_slots(raw_slots: usize) -> NonZeroUsize {
    match NonZeroUsize::new(raw_slots) {
        Some(slot_cap) => slot_cap,
        None => panic!("expected non-zero activity slot cap constant"),
    }
}

/// Per-provider task-queue rate limit and worker activity concurrency policy.
///
/// Serves as the single source of truth for both server-side queue rate limits
/// (`UpdateTaskQueueConfig`) and worker-side fallback limits and concurrency caps
/// in [`build_update_service_worker_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderWorkerPolicy {
    /// Target activities-per-second cap for this provider's task queue.
    pub queue_rps_limit: f64,
    /// Human-readable rationale attached to Temporal's `UpdateTaskQueueConfig` metadata.
    pub rate_limit_reason: Cow<'static, str>,
    /// Optional cap on concurrent `refresh_page` activities executed on one worker.
    pub max_concurrent_activities: Option<NonZeroUsize>,
}

/// Resolves the task-queue rate limit and concurrency policy for `provider`.
///
/// `anidb_daily_budget` sets `Provider::AniDb`'s pace (`daily_budget / 86_400` RPS) and
/// rationale string; it is ignored for all other providers.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use echora_domain::Provider;
/// use temporal_workflows::{DEFAULT_ANIDB_DAILY_BUDGET, resolve_provider_worker_policy};
///
/// let anidb_policy = resolve_provider_worker_policy(Provider::AniDb, DEFAULT_ANIDB_DAILY_BUDGET);
/// assert!((anidb_policy.queue_rps_limit * 86_400.0 - 200.0).abs() < 1e-9);
/// assert_eq!(
///     anidb_policy.rate_limit_reason,
///     "AniDB daily budget: 200 requests/day"
/// );
/// assert_eq!(anidb_policy.max_concurrent_activities, NonZeroUsize::new(1));
///
/// let mal_policy = resolve_provider_worker_policy(Provider::Mal, DEFAULT_ANIDB_DAILY_BUDGET);
/// assert!((mal_policy.queue_rps_limit - 0.08).abs() < 1e-12);
/// assert_eq!(mal_policy.max_concurrent_activities, NonZeroUsize::new(2));
///
/// let kitsu_policy = resolve_provider_worker_policy(Provider::Kitsu, DEFAULT_ANIDB_DAILY_BUDGET);
/// assert!(kitsu_policy.max_concurrent_activities.is_none());
/// ```
#[must_use]
pub fn resolve_provider_worker_policy(
    provider: Provider,
    anidb_daily_budget: NonZeroU32,
) -> ProviderWorkerPolicy {
    match provider {
        Provider::AniDb => ProviderWorkerPolicy {
            queue_rps_limit: f64::from(anidb_daily_budget.get()) / SECONDS_PER_DAY_FOR_RPS,
            rate_limit_reason: Cow::Owned(format!(
                "AniDB daily budget: {anidb_daily_budget} requests/day"
            )),
            max_concurrent_activities: Some(ANIDB_ACTIVITY_SLOTS),
        },
        Provider::Mal => ProviderWorkerPolicy {
            queue_rps_limit: MAL_QUEUE_RPS_LIMIT,
            rate_limit_reason: Cow::Borrowed("MAL: 1 req / 3s across ~4 requests per page"),
            max_concurrent_activities: Some(DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS),
        },
        Provider::AniSearch => ProviderWorkerPolicy {
            queue_rps_limit: ANISEARCH_QUEUE_RPS_LIMIT,
            rate_limit_reason: Cow::Borrowed("aniSearch: 1 req / 3s across ~4 requests per page"),
            max_concurrent_activities: Some(DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS),
        },
        Provider::AnimePlanet => ProviderWorkerPolicy {
            queue_rps_limit: ANIME_PLANET_QUEUE_RPS_LIMIT,
            rate_limit_reason: Cow::Borrowed(
                "Anime-Planet: 1 req / 1.5s across ~2 requests per page",
            ),
            max_concurrent_activities: Some(DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS),
        },
        Provider::AniList => ProviderWorkerPolicy {
            queue_rps_limit: ANILIST_QUEUE_RPS_LIMIT,
            rate_limit_reason: Cow::Borrowed("AniList: GraphQL pacing below 90 req/min limit"),
            max_concurrent_activities: None,
        },
        Provider::Kitsu => ProviderWorkerPolicy {
            queue_rps_limit: KITSU_QUEUE_RPS_LIMIT,
            rate_limit_reason: Cow::Borrowed(
                "Kitsu: REST API with ~7 concurrent sub-requests per page",
            ),
            max_concurrent_activities: None,
        },
        Provider::AnimeSchedule => ProviderWorkerPolicy {
            queue_rps_limit: DEFAULT_PROVIDER_QUEUE_RPS_LIMIT,
            rate_limit_reason: Cow::Borrowed("AnimeSchedule: REST API pacing"),
            max_concurrent_activities: None,
        },
        Provider::Syoboi => ProviderWorkerPolicy {
            queue_rps_limit: DEFAULT_PROVIDER_QUEUE_RPS_LIMIT,
            rate_limit_reason: Cow::Borrowed("Syoboi: XML API pacing (2 requests per page)"),
            max_concurrent_activities: None,
        },
        Provider::Ann | Provider::LiveChart | Provider::Simkl | Provider::AnimeCountdown => {
            ProviderWorkerPolicy {
                queue_rps_limit: DEFAULT_PROVIDER_QUEUE_RPS_LIMIT,
                rate_limit_reason: Cow::Borrowed("Default provider pacing"),
                max_concurrent_activities: None,
            }
        }
    }
}

/// Configuration bundle passed to [`build_update_service_worker_options`].
#[derive(Debug, Clone)]
pub struct UpdateServiceWorkerConfig {
    /// Worker Deployment name and build ID reported to Temporal.
    pub deployment_version: WorkerDeploymentVersion,
    /// Default versioning behavior, or `None` when Worker Versioning is disabled.
    pub versioning_behavior: Option<VersioningBehavior>,
    /// Grace period before Temporal cancels in-flight activities on worker shutdown.
    pub graceful_shutdown_period: Option<Duration>,
    /// External service and workflow-starter ports injected into activities.
    pub ports: UpdateServicePorts,
    /// Worker-level refresh policy settings supplied to `UpdateServiceActivities`.
    pub refresh_settings: RefreshSettings,
    /// Page size, on-demand age and pending cap of the sweep and other bulk refresh starters.
    pub bulk_refresh_settings: BulkRefreshSettings,
    /// Window, retry, and follow-up settings for episode airing tracking.
    pub episode_tracking_settings: EpisodeTrackingSettings,
    /// Daily request budget used to compute `provider-anidb`'s fallback rate limit.
    pub anidb_daily_budget: NonZeroU32,
}

/// Starts worker options for `queue_spec` with Worker Versioning applied.
///
/// `Some(behavior)` turns on deployment-based Worker Versioning with that
/// default behavior for workflows started on this worker. `None` leaves the
/// worker unversioned. Taking one `Option` keeps the two Temporal settings
/// consistent: the SDK rejects a default behavior on an unversioned worker.
///
/// The returned builder has no workflows or activities registered, so the
/// caller registers what its queue runs and then calls `build`.
///
/// # Examples
///
/// ```
/// use temporal_workflows::{WorkerQueueSpec, build_worker_options};
/// use temporalio_common::worker::{VersioningBehavior, WorkerDeploymentVersion};
///
/// let version = WorkerDeploymentVersion::builder()
///     .deployment_name("update-service".to_owned())
///     .build_id("0.1.0".to_owned())
///     .build();
/// let options = build_worker_options(
///     WorkerQueueSpec::UpdateService,
///     version,
///     Some(VersioningBehavior::Pinned),
/// )
/// .build();
/// assert_eq!(options.task_queue, "update-service");
/// assert!(options.deployment_options.use_worker_versioning);
/// ```
pub fn build_worker_options(
    queue_spec: WorkerQueueSpec,
    deployment_version: WorkerDeploymentVersion,
    versioning_behavior: Option<VersioningBehavior>,
) -> WorkerOptionsBuilder<worker_options_builder::SetDeploymentOptions> {
    let deployment_options = WorkerDeploymentOptions::new(deployment_version)
        .use_worker_versioning(versioning_behavior.is_some())
        .maybe_default_versioning_behavior(versioning_behavior)
        .build();

    WorkerOptions::new(queue_spec.task_queue()).deployment_options(deployment_options)
}

/// Builds `WorkerOptions` registering Update Service workflows and activities for `queue_spec`.
///
/// `UpdateService` registers [`RefreshAnimeWorkflow`], [`RefreshEpisodeWorkflow`],
/// [`RefreshCharacterWorkflow`], [`SweepCatalogueWorkflow`], [`RequestedMergesWorkflow`],
/// [`LoadSeedReleaseWorkflow`] and [`UpdateServiceActivities`]. `Provider(provider)`
/// registers [`ProviderActivities`], sets `max_task_queue_activities_per_second` from
/// [`resolve_provider_worker_policy`] as a fallback rate limit, and caps activity task slots
/// on browser-crawled and strictly paced providers. `AgentService` leaves registration empty
/// because `agent_service` owns that queue. Setting `graceful_shutdown_period` causes the SDK to
/// cancel in-flight activities after that duration during worker drain.
///
/// # Errors
///
/// Returns [`WorkflowRegistrationError`] if workflow registration fails inside the Temporal SDK.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "test-util")]
/// # fn example() -> Result<(), Box<dyn std::error::Error>> {
/// use std::time::Duration;
/// use temporal_workflows::{
///     BulkRefreshSettings, DEFAULT_ANIDB_DAILY_BUDGET, EpisodeTrackingSettings, RefreshSettings,
///     UpdateServicePorts, UpdateServiceWorkerConfig, WorkerQueueSpec,
///     build_update_service_worker_options,
/// };
/// use temporalio_common::worker::WorkerDeploymentVersion;
///
/// let config = UpdateServiceWorkerConfig {
///     deployment_version: WorkerDeploymentVersion::builder()
///         .deployment_name("update-service".to_owned())
///         .build_id("0.1.0".to_owned())
///         .build(),
///     versioning_behavior: None,
///     graceful_shutdown_period: Some(Duration::from_secs(20)),
///     ports: UpdateServicePorts::noop(),
///     refresh_settings: RefreshSettings::default(),
///     bulk_refresh_settings: BulkRefreshSettings::default(),
///     episode_tracking_settings: EpisodeTrackingSettings::default(),
///     anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
/// };
/// let options = build_update_service_worker_options(WorkerQueueSpec::UpdateService, &config)?;
/// assert_eq!(options.task_queue, "update-service");
/// assert_eq!(options.graceful_shutdown_period, Some(Duration::from_secs(20)));
/// # Ok(())
/// # }
/// ```
pub fn build_update_service_worker_options(
    queue_spec: WorkerQueueSpec,
    config: &UpdateServiceWorkerConfig,
) -> Result<WorkerOptions, WorkflowRegistrationError> {
    let effective_versioning = match queue_spec {
        WorkerQueueSpec::EpisodeTracking => config
            .versioning_behavior
            .map(|_| VersioningBehavior::AutoUpgrade),
        WorkerQueueSpec::UpdateService
        | WorkerQueueSpec::Provider(_)
        | WorkerQueueSpec::AgentService => config.versioning_behavior,
    };
    let builder = build_worker_options(
        queue_spec,
        config.deployment_version.clone(),
        effective_versioning,
    )
    .maybe_graceful_shutdown_period(config.graceful_shutdown_period);

    match queue_spec {
        WorkerQueueSpec::UpdateService => {
            let builder = builder.register_activities(UpdateServiceActivities::with_settings(
                config.ports.clone(),
                config.refresh_settings.clone(),
                config.bulk_refresh_settings,
                config.episode_tracking_settings.clone(),
            ));
            let builder = builder.register_workflow::<RefreshAnimeWorkflow>()?;
            let builder = builder.register_workflow::<RefreshEpisodeWorkflow>()?;
            let builder = builder.register_workflow::<RefreshCharacterWorkflow>()?;
            let builder = builder.register_workflow::<SweepCatalogueWorkflow>()?;
            let builder = builder.register_workflow::<RequestedMergesWorkflow>()?;
            let builder = builder.register_workflow::<FetchBudgetedPagesWorkflow>()?;
            Ok(builder
                .register_workflow::<LoadSeedReleaseWorkflow>()?
                .build())
        }
        WorkerQueueSpec::EpisodeTracking => {
            let builder = builder.register_workflow::<TrackEpisodesWorkflow>()?;
            Ok(builder.register_workflow::<TrackEpisodeWorkflow>()?.build())
        }
        WorkerQueueSpec::Provider(provider) => {
            let policy = resolve_provider_worker_policy(provider, config.anidb_daily_budget);
            let tuner = build_provider_worker_tuner(policy.max_concurrent_activities);
            Ok(builder
                .register_activities(ProviderActivities::new(config.ports.clone()))
                .max_task_queue_activities_per_second(policy.queue_rps_limit)
                .tuner(tuner)
                .build())
        }
        WorkerQueueSpec::AgentService => Ok(builder.build()),
    }
}

/// Builds a `WorkerTuner` applying `max_concurrent_activities` over Temporal SDK's default tuner.
fn build_provider_worker_tuner(max_concurrent_activities: Option<NonZeroUsize>) -> WorkerTuner {
    let Some(max_slots) = max_concurrent_activities else {
        return WorkerTuner::default();
    };
    let mut default_tuner = WorkerTuner::default();
    match &mut default_tuner {
        WorkerTuner::TunerHolder(holder) => {
            holder.activity_task_slot_supplier = FixedSizeSlotSupplier::new(max_slots.get()).into();
        }
        WorkerTuner::ResourceBased(_) | WorkerTuner::ResourceBasedWithController(_) => {
            unreachable!(
                "WorkerTuner::default() returned unexpected variant {default_tuner:?}; \
                 cannot apply max_concurrent_activities={max_slots}"
            );
        }
        unexpected_tuner => {
            unreachable!(
                "WorkerTuner::default() returned unexpected variant {unexpected_tuner:?}; \
                 cannot apply max_concurrent_activities={max_slots}"
            );
        }
    }
    default_tuner
}

#[cfg(feature = "spike")]
#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
#[expect(
    clippy::unused_async_trait_impl,
    reason = "temporalio_macros copies each async #[activity] into a generated trait impl"
)]
mod spike {
    use std::time::Duration;

    use serde::{Deserialize, Serialize};
    use temporalio_common::worker::{VersioningBehavior, WorkerDeploymentVersion};
    use temporalio_macros::{activities, workflow, workflow_methods};
    use temporalio_sdk::activities::{ActivityContext, ActivityError};
    use temporalio_sdk::workflows::WorkflowRegistrationError;
    use temporalio_sdk::{
        ActivityOptions, SyncWorkflowContext, WorkerOptions, WorkflowContext, WorkflowContextView,
        WorkflowResult,
    };

    use crate::{WorkerQueueSpec, build_worker_options};

    /// How long one `format_spike_tag` attempt may run before Temporal retries it.
    ///
    /// The activity only echoes its input, so any attempt that takes this long
    /// is stuck. Lowering the value below a worker's poll latency would make
    /// healthy attempts time out.
    const SPIKE_ACTIVITY_TIMEOUT: Duration = Duration::from_secs(30);

    /// Builds worker options registering the ECHO-95 spike workflow and activities.
    ///
    /// Every queue registers [`SpikeActivities`]; only `update-service` also
    /// registers [`SpikeWorkflow`].
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowRegistrationError`] if workflow registration fails
    /// inside the Temporal SDK.
    pub fn build_spike_worker_options(
        queue_spec: WorkerQueueSpec,
        deployment_version: WorkerDeploymentVersion,
        versioning_behavior: Option<VersioningBehavior>,
    ) -> Result<WorkerOptions, WorkflowRegistrationError> {
        let builder = build_worker_options(queue_spec, deployment_version, versioning_behavior)
            .register_activities(SpikeActivities);

        let builder = match queue_spec {
            WorkerQueueSpec::UpdateService => builder.register_workflow::<SpikeWorkflow>()?,
            WorkerQueueSpec::EpisodeTracking
            | WorkerQueueSpec::Provider(_)
            | WorkerQueueSpec::AgentService => builder,
        };

        Ok(builder.build())
    }

    /// Input payload for `SpikeWorkflow`.
    #[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
    pub struct SpikeInput {
        /// Human-readable label echoed in the spike workflow output.
        pub label: String,
    }

    /// Minimal activity set verifying worker polling and activity dispatch.
    #[derive(Debug)]
    pub struct SpikeActivities;

    #[activities]
    impl SpikeActivities {
        /// Echoes the completion tag to verify activity dispatch.
        ///
        /// # Errors
        ///
        /// Never fails; the `Result` is the signature Temporal activities require.
        #[activity]
        #[expect(
            clippy::unused_async,
            reason = "temporalio_macros #[activity] requires an async fn"
        )]
        pub async fn format_spike_tag(
            _ctx: ActivityContext,
            tag: String,
        ) -> Result<String, ActivityError> {
            Ok(tag)
        }
    }

    /// Spike workflow proving signals, conflict policy, search attributes, and versioning.
    #[workflow]
    #[derive(Debug)]
    pub struct SpikeWorkflow {
        label: String,
        completion_tag: Option<String>,
    }

    #[workflow_methods]
    impl SpikeWorkflow {
        /// Initializes `SpikeWorkflow` state from `input`.
        #[init]
        fn new(_ctx: &WorkflowContextView, input: SpikeInput) -> Self {
            Self {
                label: input.label,
                completion_tag: None,
            }
        }

        /// Waits for `finish`, runs one activity, and returns `<label>:<tag>`.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure if the activity execution fails.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<String> {
            ctx.wait_condition(|state| state.completion_tag.is_some())
                .await?;
            let tag = ctx.state(|state| state.completion_tag.clone().unwrap_or_default());
            let formatted = ctx
                .execute_activity(
                    SpikeActivities::format_spike_tag,
                    tag,
                    ActivityOptions::start_to_close_timeout(SPIKE_ACTIVITY_TIMEOUT),
                )
                .await?;
            let label = ctx.state(|state| state.label.clone());
            Ok(format!("{label}:{formatted}"))
        }

        /// Delivers the completion tag and unblocks `SpikeWorkflow::run`.
        ///
        /// The first `finish` signal wins, so later duplicates are ignored.
        #[signal]
        pub fn finish(&mut self, _ctx: &mut SyncWorkflowContext<Self>, tag: String) {
            self.completion_tag.get_or_insert(tag);
        }
    }
}

#[cfg(feature = "spike")]
#[doc(inline)]
pub use spike::{SpikeActivities, SpikeInput, SpikeWorkflow, build_spike_worker_options};

// Compile-time check ensuring primary public types stay Send + Sync across async tasks.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<UpdateServicePorts>();
    assert_send_sync::<UpdateServiceActivities>();
    assert_send_sync::<ProviderActivities>();
    assert_send_sync::<PortError>();
    assert_send_sync::<ParseTriggerError>();
    assert_send_sync::<InvalidRefreshSettingsError>();
    assert_send_sync::<InvalidEpisodeTrackingSettingsError>();
    assert_send_sync::<RefreshSettings>();
    assert_send_sync::<BulkRefreshSettings>();
    assert_send_sync::<EpisodeTrackingSettings>();
    assert_send_sync::<ProviderWorkerPolicy>();
    assert_send_sync::<WorkerQueueSpec>();
    assert_send_sync::<UpdateServiceWorkerConfig>();
};

#[cfg(feature = "test-util")]
pub mod testing {
    //! Starts a local Temporal dev server for tests.
    //!
    //! The server is the Temporal CLI dev server, downloaded and cached by the
    //! Temporal SDK on first use. It runs with the settings the development
    //! server in `docker/docker-compose.dev.yml` uses: the `echora-dev` namespace,
    //! the `RefreshTrigger` keyword search attribute, fairness turned on, and one
    //! partition per task queue. Each call starts its own server with in-memory
    //! storage, so tests never share workflows or pollers.

    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use temporalio_client::tonic::Request;
    use temporalio_client::{Client, ClientOptions, ConnectionOptions};
    use temporalio_common::protos::temporal::api::testservice::v1::UnlockTimeSkippingRequest;
    use temporalio_sdk::testing::{
        LocalServer, LocalWorkflowEnvironmentOptions, WorkflowEnvironment, WorkflowEnvironmentError,
    };
    use temporalio_sdk_core::ephemeral_server::{
        EphemeralServer, TestServerConfig, default_cached_download,
    };
    use url::Url;

    use crate::{DEFAULT_TEMPORAL_NAMESPACE, REFRESH_TRIGGER_SEARCH_ATTRIBUTE};

    /// Owned Temporal Java test server with automatic time skipping for long-timer tests.
    #[derive(Debug)]
    pub struct TimeSkippingEnvironment {
        client: Client,
        server: EphemeralServer,
    }

    impl TimeSkippingEnvironment {
        /// Returns the client connected to the test server's `default` namespace.
        #[must_use]
        pub const fn client(&self) -> &Client {
            &self.client
        }

        /// Reads the test server's current simulated UTC time.
        ///
        /// # Errors
        ///
        /// Returns an error if the `TestService.GetCurrentTime` RPC fails or returns no timestamp.
        pub async fn current_time(&self) -> Result<SystemTime, String> {
            let mut test_service = self.client.connection().test_service();
            let response = test_service
                .get_current_time(Request::new(()))
                .await
                .map_err(|err| format!("TestService.GetCurrentTime failed: {err}"))?
                .into_inner();
            let ts = response
                .time
                .ok_or_else(|| "TestService.GetCurrentTime returned no timestamp".to_owned())?;
            let secs = u64::try_from(ts.seconds)
                .map_err(|_| format!("negative test server timestamp seconds: {}", ts.seconds))?;
            let nanos = u32::try_from(ts.nanos)
                .map_err(|_| format!("invalid test server timestamp nanos: {}", ts.nanos))?;
            Ok(UNIX_EPOCH + Duration::new(secs, nanos))
        }

        /// Unlocks automatic time skipping so sleeping workflows fast-forward through timers.
        ///
        /// # Errors
        ///
        /// Returns an error if `TestService.UnlockTimeSkipping` fails.
        pub async fn unlock_time_skipping(&self) -> Result<(), String> {
            let mut test_service = self.client.connection().test_service();
            test_service
                .unlock_time_skipping(Request::new(UnlockTimeSkippingRequest {}))
                .await
                .map_err(|err| format!("TestService.UnlockTimeSkipping failed: {err}"))?;
            Ok(())
        }

        /// Shuts down the owned `temporal-test-server` process cleanly.
        ///
        /// # Errors
        ///
        /// Returns an error if stopping the ephemeral server process fails.
        pub async fn shutdown(mut self) -> Result<(), String> {
            self.server
                .shutdown()
                .await
                .map_err(|err| format!("failed to shut down temporal-test-server: {err}"))
        }
    }

    /// Starts a Temporal Java test server supporting automatic time skipping (`TestServerConfig`).
    ///
    /// Downloads and caches `temporal-test-server` in the system temp directory on first use.
    ///
    /// # Errors
    ///
    /// Returns an error if `temporal-test-server` cannot be started or connected to.
    pub async fn start_time_skipping_environment() -> Result<TimeSkippingEnvironment, String> {
        let server_config = TestServerConfig::builder()
            .exe(default_cached_download())
            .startup_timeout(Duration::from_secs(30))
            .build();
        let mut server = server_config
            .start_server()
            .await
            .map_err(|err| format!("failed to start temporal-test-server: {err}"))?;
        let target = Url::parse(&format!("http://{}", server.target)).map_err(|err| {
            format!(
                "invalid temporal-test-server target {}: {err}",
                server.target
            )
        })?;
        let connection_options = ConnectionOptions::new(target)
            .identity("temporalio-sdk-time-skipping".to_owned())
            .client_name("temporalio-sdk".to_owned())
            .client_version(env!("CARGO_PKG_VERSION").to_owned())
            .build();
        let client_options = ClientOptions::new("default").build();
        let client = match Client::connect(connection_options, client_options).await {
            Ok(client) => client,
            Err(connect_err) => {
                let _ = server.shutdown().await;
                return Err(format!(
                    "failed to connect client to temporal-test-server: {connect_err}"
                ));
            }
        };
        Ok(TimeSkippingEnvironment { client, server })
    }

    /// Starts a dev server configured like Echora's development server.
    ///
    /// `port` fixes the frontend port, for tests that hand the address to
    /// another process; `None` lets the operating system choose one.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowEnvironmentError`] if the Temporal CLI cannot be
    /// downloaded or started, or if the client cannot connect to it.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use temporal_workflows::testing::start_local_environment;
    ///
    /// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
    /// let environment = start_local_environment(None).await?;
    /// let client = environment.client().clone();
    /// // Start workers and workflows with `client`.
    /// # drop(client);
    /// environment.shutdown().await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn start_local_environment(
        port: Option<u16>,
    ) -> Result<WorkflowEnvironment<LocalServer>, WorkflowEnvironmentError> {
        start_local_environment_with_dynamic_config(port, &[]).await
    }

    /// Starts a dev server like [`start_local_environment`], with extra dynamic config values.
    ///
    /// Each value is a `key=value` pair passed as `--dynamic-config-value`, such as
    /// `limit.historyCount.suggestContinueAsNew=8`, for tests of behavior the defaults only
    /// reach after hours of history.
    ///
    /// # Errors
    ///
    /// Returns [`WorkflowEnvironmentError`] if the Temporal CLI cannot be
    /// downloaded or started, or if the client cannot connect to it.
    pub async fn start_local_environment_with_dynamic_config(
        port: Option<u16>,
        dynamic_config_values: &[&str],
    ) -> Result<WorkflowEnvironment<LocalServer>, WorkflowEnvironmentError> {
        let mut extra_args = vec![
            "--search-attribute".to_owned(),
            format!("{REFRESH_TRIGGER_SEARCH_ATTRIBUTE}=Keyword"),
        ];
        for dynamic_config_value in [
            "matching.enableFairness=true",
            "matching.numTaskqueueReadPartitions=1",
            "matching.numTaskqueueWritePartitions=1",
        ]
        .into_iter()
        .chain(dynamic_config_values.iter().copied())
        {
            extra_args.push("--dynamic-config-value".to_owned());
            extra_args.push(dynamic_config_value.to_owned());
        }
        let options = LocalWorkflowEnvironmentOptions::builder()
            .client_options(ClientOptions::new(DEFAULT_TEMPORAL_NAMESPACE).build())
            .maybe_port(port)
            .extra_args(extra_args)
            .build();
        WorkflowEnvironment::start_local(options).await
    }
}
