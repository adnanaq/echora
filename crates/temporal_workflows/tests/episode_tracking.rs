//! Scenario tests for episode airing tracking (`TrackEpisodesWorkflow` and `TrackEpisodeWorkflow`).
//!
//! Pure decision tests verify every branch of `resolve_airing_decision` and
//! `EpisodeTrackingSettings`. Workflow integration tests run real workers on both
//! `update-service` and `episode-tracking` against `temporal-test-server` with automatic
//! time skipping so multi-day timers and 2-hour retry waits execute in milliseconds.

#![expect(
    clippy::expect_used,
    reason = "tests unwrap setup locks and fixture timestamps"
)]
#![expect(
    clippy::too_many_lines,
    reason = "scenario integration tests verify multi-step end-to-end episode tracking flows"
)]

use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::ensure;
use echora_domain::{EntityType, MAX_WINDOW_DAYS, PageKey, Provider};
use futures::future::{BoxFuture, LocalBoxFuture};
use temporal_workflows::testing::{
    TimeSkippingEnvironment, start_local_environment, start_time_skipping_environment,
};
use temporal_workflows::{
    AiringDecision, BudgetedPage, BulkRefreshSettings, CatalogueDataPort, CountedRuns,
    DEFAULT_ANIDB_DAILY_BUDGET, DueEntitiesRequest, DueEntity, EPISODE_TRACKING_TASK_QUEUE,
    EpisodeAiring, EpisodeTrackingSettings, MergeAttemptOutcome, PortError, RecordRefreshInput,
    RefreshPageOutput, RefreshSettings, RefreshState, RefreshTarget, RefreshTrigger,
    SECONDS_PER_DAY, StartEntityWorkflowsInput, TrackEpisodeInput, TrackEpisodeOutcome,
    TrackEpisodeWorkflow, TrackEpisodesOutcome, TrackEpisodesWorkflow, UpcomingEpisode,
    UpdateServicePorts, UpdateServiceWorkerConfig, WorkerQueueSpec, WorkflowStarterPort,
    build_track_episode_workflow_id, build_update_service_worker_options, resolve_airing_decision,
};
use temporalio_client::{
    Client, UntypedWorkflow, WorkflowCancelOptions, WorkflowFetchHistoryOptions,
    WorkflowGetResultOptions, WorkflowHistory, WorkflowIdConflictPolicy, WorkflowStartOptions,
    WorkflowTerminateOptions,
};
use temporalio_common::data_converters::RawValue;
use temporalio_common::protos::temporal::api::history::v1::history_event::Attributes;
use temporalio_common::telemetry::TelemetryOptions;
use temporalio_common::telemetry::metrics::{
    CoreMeter, Counter, CounterBase, Gauge, GaugeF64, Histogram, HistogramDuration, HistogramF64,
    MetricAttributable, MetricAttributes, MetricParameters, NewAttributes, NoOpCoreMeter,
    UpDownCounter,
};
use temporalio_common::worker::{VersioningBehavior, WorkerDeploymentVersion};
use temporalio_sdk::Worker;
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use temporalio_sdk::workflow_replayer::{WorkflowReplayer, WorkflowReplayerOptions};
use tokio::sync::watch;
use uuid::Uuid;

const DAY: Duration = Duration::from_secs(SECONDS_PER_DAY as u64);
const HOUR: Duration = Duration::from_secs(3_600);

fn base_time() -> SystemTime {
    UNIX_EPOCH + Duration::from_hours(500_000)
}

#[test]
fn resolve_airing_decision_enforces_exact_decision_order() {
    let settings = EpisodeTrackingSettings::default();
    let now = base_time();
    let ep_id = Uuid::now_v7();

    // Already notified wins over everything.
    let notified = EpisodeAiring {
        episode_id: Some(ep_id),
        aired_at: Some(now - HOUR),
        expected_air_at: Some(now + DAY),
        has_aired_notification: true,
        is_on_hiatus: true,
        work_refreshed_at: Some(now),
        has_broadcast_advanced: false,
        checked_at: now,
    };
    assert_eq!(
        resolve_airing_decision(&notified, false, &settings),
        AiringDecision::AlreadyNotified
    );

    // Aired (aired_at <= checked_at && work_refreshed_at > aired_at) beats hiatus.
    let aired_during_old_hiatus = EpisodeAiring {
        episode_id: Some(ep_id),
        aired_at: Some(now - HOUR),
        expected_air_at: Some(now - HOUR),
        has_aired_notification: false,
        is_on_hiatus: true,
        work_refreshed_at: Some(now),
        has_broadcast_advanced: false,
        checked_at: now,
    };
    assert_eq!(
        resolve_airing_decision(&aired_during_old_hiatus, false, &settings),
        AiringDecision::Aired {
            episode_id: ep_id,
            aired_at: now - HOUR,
        }
    );

    // work_refreshed_at <= aired_at or None is NOT aired -> falls through to Missing.
    for stale_refreshed_at in [None, Some(now - HOUR), Some(now - HOUR * 2)] {
        let stale = EpisodeAiring {
            episode_id: Some(ep_id),
            aired_at: Some(now - HOUR),
            expected_air_at: Some(now - HOUR),
            has_aired_notification: false,
            is_on_hiatus: false,
            work_refreshed_at: stale_refreshed_at,
            has_broadcast_advanced: false,
            checked_at: now,
        };
        assert_eq!(
            resolve_airing_decision(&stale, false, &settings),
            AiringDecision::AiringUnconfirmed
        );
    }

    // Clock skew (aired_at > checked_at) is NOT aired yet -> MovedWithinWindow.
    let ahead_of_db_clock = EpisodeAiring {
        episode_id: Some(ep_id),
        aired_at: Some(now + Duration::from_secs(30)),
        expected_air_at: Some(now + Duration::from_secs(30)),
        has_aired_notification: false,
        is_on_hiatus: false,
        work_refreshed_at: Some(now + Duration::from_secs(60)),
        has_broadcast_advanced: false,
        checked_at: now,
    };
    assert_eq!(
        resolve_airing_decision(&ahead_of_db_clock, false, &settings),
        AiringDecision::MovedWithinWindow(now + Duration::from_secs(30))
    );

    // Moved within window beats hiatus.
    let moved_in_window = EpisodeAiring {
        episode_id: Some(ep_id),
        aired_at: None,
        expected_air_at: Some(now + DAY * 3),
        has_aired_notification: false,
        is_on_hiatus: true,
        work_refreshed_at: Some(now),
        has_broadcast_advanced: false,
        checked_at: now,
    };
    assert_eq!(
        resolve_airing_decision(&moved_in_window, false, &settings),
        AiringDecision::MovedWithinWindow(now + DAY * 3)
    );

    // Moved beyond window (8 days > 7d window) beats hiatus.
    let moved_beyond = EpisodeAiring {
        expected_air_at: Some(now + DAY * 8),
        ..moved_in_window
    };
    assert_eq!(
        resolve_airing_decision(&moved_beyond, false, &settings),
        AiringDecision::MovedBeyondWindow(now + DAY * 8)
    );

    // On hiatus with no later time.
    let hiatus = EpisodeAiring {
        episode_id: Some(ep_id),
        aired_at: None,
        expected_air_at: Some(now - HOUR),
        has_aired_notification: false,
        is_on_hiatus: true,
        work_refreshed_at: Some(now),
        has_broadcast_advanced: false,
        checked_at: now,
    };
    assert_eq!(
        resolve_airing_decision(&hiatus, false, &settings),
        AiringDecision::OnHiatus
    );

    // expected_air_at unset and broadcast has not advanced -> NoAirTime.
    let no_time = EpisodeAiring {
        episode_id: None,
        aired_at: None,
        expected_air_at: None,
        has_aired_notification: false,
        is_on_hiatus: false,
        work_refreshed_at: Some(now),
        has_broadcast_advanced: false,
        checked_at: now,
    };
    assert_eq!(
        resolve_airing_decision(&no_time, false, &settings),
        AiringDecision::NoAirTime
    );

    // expected_air_at unset but broadcast advanced -> Missing (retry, do not exit!).
    let rolled_over = EpisodeAiring {
        has_broadcast_advanced: true,
        ..no_time
    };
    assert_eq!(
        resolve_airing_decision(&rolled_over, false, &settings),
        AiringDecision::AiringUnconfirmed
    );

    // The same record once the episode had been stored means it was deleted.
    assert_eq!(
        resolve_airing_decision(&rolled_over, true, &settings),
        AiringDecision::NoAirTime
    );
}

#[test]
fn episode_tracking_settings_validates_bounds_and_serde() {
    let defaults = EpisodeTrackingSettings::default();
    assert_eq!(defaults.get_window_days(), 7);
    assert_eq!(defaults.get_retry_days(), 3);
    assert_eq!(defaults.get_follow_up_days(), &[1, 3, 7]);
    assert_eq!(defaults.get_daily_retries(), 3);
    assert_eq!(defaults.get_retry_wait_hours(), 2);

    assert!(
        EpisodeTrackingSettings::new()
            .try_with_window_days(0)
            .is_err()
    );
    assert!(
        EpisodeTrackingSettings::new()
            .try_with_window_days(MAX_WINDOW_DAYS + 1)
            .is_err()
    );
    assert!(
        EpisodeTrackingSettings::new()
            .try_with_retry_days(MAX_WINDOW_DAYS + 1)
            .is_err()
    );
    assert!(
        EpisodeTrackingSettings::new()
            .try_with_follow_up_days(vec![0, 1])
            .is_err()
    );
    assert!(
        EpisodeTrackingSettings::new()
            .try_with_follow_up_days(vec![3, 1])
            .is_err()
    );
    assert!(
        EpisodeTrackingSettings::new()
            .try_with_follow_up_days(vec![1, 1])
            .is_err()
    );
    assert!(
        EpisodeTrackingSettings::new()
            .try_with_follow_up_days(vec![])
            .is_ok()
    );
    assert!(
        EpisodeTrackingSettings::new()
            .try_with_retry_wait_hours(0)
            .is_err()
    );

    let window_error = EpisodeTrackingSettings::new()
        .try_with_window_days(0)
        .expect_err("a window of 0 days is refused");
    assert_eq!(
        window_error.get_setting_name(),
        "EPISODE_TRACKING_WINDOW_DAYS"
    );
    assert!(format!("{window_error:?}").contains("got 0"));
    assert_ne!(
        window_error,
        EpisodeTrackingSettings::new()
            .try_with_retry_wait_hours(0)
            .expect_err("a wait of 0 hours is refused")
    );

    let unknown_field_json = r#"{"window_days":7,"retry_days":3,"follow_up_days":[1],"daily_retries":3,"retry_wait_hours":2,"extra":true}"#;
    assert!(serde_json::from_str::<EpisodeTrackingSettings>(unknown_field_json).is_err());
}

#[test]
fn episode_tracking_worker_options_apply_auto_upgrade_when_versioned() {
    let deployment = WorkerDeploymentVersion::builder()
        .deployment_name("update-service".to_owned())
        .build_id("build-42".to_owned())
        .build();
    let pinned_config = UpdateServiceWorkerConfig {
        deployment_version: deployment.clone(),
        versioning_behavior: Some(VersioningBehavior::Pinned),
        graceful_shutdown_period: None,
        ports: UpdateServicePorts::noop(),
        refresh_settings: RefreshSettings::default(),
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };
    let update_opts =
        build_update_service_worker_options(WorkerQueueSpec::UpdateService, &pinned_config)
            .expect("update-service options");
    let tracking_opts =
        build_update_service_worker_options(WorkerQueueSpec::EpisodeTracking, &pinned_config)
            .expect("episode-tracking options");
    assert_eq!(
        update_opts.deployment_options.default_versioning_behavior,
        Some(VersioningBehavior::Pinned)
    );
    // The tracking workflows are registered only on their own queue.
    let tracking_workflows = format!("{:?}", tracking_opts.workflows());
    let update_workflows = format!("{:?}", update_opts.workflows());
    for workflow_type in ["TrackEpisodesWorkflow", "TrackEpisodeWorkflow"] {
        assert!(tracking_workflows.contains(workflow_type));
        assert!(!update_workflows.contains(workflow_type));
    }
    assert_eq!(tracking_opts.task_queue, EPISODE_TRACKING_TASK_QUEUE);
    assert!(tracking_opts.deployment_options.use_worker_versioning);
    assert_eq!(
        tracking_opts.deployment_options.default_versioning_behavior,
        Some(VersioningBehavior::AutoUpgrade)
    );

    let unversioned_config = UpdateServiceWorkerConfig {
        versioning_behavior: None,
        ..pinned_config
    };
    let unversioned_tracking =
        build_update_service_worker_options(WorkerQueueSpec::EpisodeTracking, &unversioned_config)
            .expect("unversioned episode-tracking options");
    assert!(
        !unversioned_tracking
            .deployment_options
            .use_worker_versioning
    );
    assert_eq!(
        unversioned_tracking
            .deployment_options
            .default_versioning_behavior,
        None
    );
}

/// Builds an unconfirmed, not notified episode whose own air time is `aired_at`.
fn build_airing(
    episode_id: Uuid,
    aired_at: SystemTime,
    checked_at: SystemTime,
    work_refreshed_at: SystemTime,
) -> EpisodeAiring {
    EpisodeAiring {
        episode_id: Some(episode_id),
        aired_at: Some(aired_at),
        expected_air_at: Some(aired_at),
        has_aired_notification: false,
        is_on_hiatus: false,
        work_refreshed_at: Some(work_refreshed_at),
        has_broadcast_advanced: false,
        checked_at,
    }
}

#[derive(Default)]
struct FakeTrackingState {
    upcoming_episodes: Vec<UpcomingEpisode>,
    list_upcoming_calls: Vec<(u16, u16)>,
    airing_responses: VecDeque<Option<EpisodeAiring>>,
    /// Answers every read after the scripted ones, such as the daily ones between follow-ups.
    follow_up_airing: Option<EpisodeAiring>,
    airing_queries: Vec<(Uuid, u32)>,
    failing_airing_reads: usize,
    marked_episode_ids: Vec<Uuid>,
    refused_marks: usize,
    dispatched_batches: Vec<StartEntityWorkflowsInput>,
}

#[derive(Clone, Default)]
struct FakeTrackingPorts {
    state: Arc<Mutex<FakeTrackingState>>,
}

impl FakeTrackingPorts {
    fn snapshot_dispatches(&self) -> Vec<StartEntityWorkflowsInput> {
        self.state.lock().expect("lock").dispatched_batches.clone()
    }

    fn snapshot_marked(&self) -> Vec<Uuid> {
        self.state.lock().expect("lock").marked_episode_ids.clone()
    }

    fn snapshot_list_calls(&self) -> Vec<(u16, u16)> {
        self.state.lock().expect("lock").list_upcoming_calls.clone()
    }
}

impl CatalogueDataPort for FakeTrackingPorts {
    fn load_refresh_state(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>> {
        Box::pin(async { Ok(None) })
    }

    fn fetch_and_store_page(
        &self,
        _page_key: PageKey,
        _max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        Box::pin(async { Err(PortError::non_retryable("unused in episode_tracking test")) })
    }

    fn record_page_failure(
        &self,
        _page_key: PageKey,
        _failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        Box::pin(async { Ok(()) })
    }

    fn merge_entity_attempt(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
        _merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>> {
        Box::pin(async { Err(PortError::non_retryable("unused in episode_tracking test")) })
    }

    fn record_refresh(&self, _input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>> {
        Box::pin(async { Ok(()) })
    }

    fn list_due_entities(
        &self,
        _request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn list_requested_merges(
        &self,
        _entity_type: EntityType,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn list_due_pages(
        &self,
        _provider: Provider,
        _refresh_after: Duration,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<BudgetedPage>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn list_upcoming_episodes(
        &self,
        window_days: u16,
        retry_days: u16,
    ) -> BoxFuture<'_, Result<Vec<UpcomingEpisode>, PortError>> {
        let mut guard = self.state.lock().expect("lock");
        guard.list_upcoming_calls.push((window_days, retry_days));
        let upcoming = guard.upcoming_episodes.clone();
        Box::pin(async move { Ok(upcoming) })
    }

    fn get_episode_airing(
        &self,
        anime_id: Uuid,
        episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>> {
        let mut guard = self.state.lock().expect("lock");
        guard.airing_queries.push((anime_id, episode_number));
        if guard.failing_airing_reads > 0 {
            guard.failing_airing_reads -= 1;
            return Box::pin(async { Err(PortError::retryable("PostgreSQL Service is down")) });
        }
        let response = guard
            .airing_responses
            .pop_front()
            .or_else(|| guard.follow_up_airing.map(Some))
            .expect("test must enqueue an EpisodeAiring response for each GetEpisodeAiring call");
        Box::pin(async move { Ok(response) })
    }

    fn mark_episode_aired(&self, episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>> {
        let mut guard = self.state.lock().expect("lock");
        if guard.refused_marks > 0 {
            guard.refused_marks -= 1;
            return Box::pin(async { Ok(false) });
        }
        guard.marked_episode_ids.push(episode_id);
        Box::pin(async { Ok(true) })
    }
}

impl WorkflowStarterPort for FakeTrackingPorts {
    fn start_entity_workflows(
        &self,
        input: StartEntityWorkflowsInput,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let count = input.target_count();
        self.state
            .lock()
            .expect("lock")
            .dispatched_batches
            .push(input);
        Box::pin(async move { Ok(count) })
    }

    fn count_open_bulk_runs(
        &self,
        _trigger: RefreshTrigger,
        _counted_runs: CountedRuns,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        Box::pin(async { Ok(0) })
    }
}

#[derive(Debug, Default)]
struct RecordedCounterEntry {
    name: String,
    labels: HashMap<String, String>,
    value: u64,
}

#[derive(Debug, Default, Clone)]
struct RecordingCoreMeter {
    records: Arc<Mutex<Vec<RecordedCounterEntry>>>,
}

impl RecordingCoreMeter {
    fn sum_counter(&self, name: &str, task_queue: &str, workflow_type: &str) -> u64 {
        self.records
            .lock()
            .expect("lock")
            .iter()
            .filter(|entry| {
                entry.name == name
                    && entry.labels.get("task_queue").map(String::as_str) == Some(task_queue)
                    && entry.labels.get("workflow_type").map(String::as_str) == Some(workflow_type)
            })
            .map(|entry| entry.value)
            .sum()
    }
}

#[derive(Debug, Clone)]
struct RecordingCounter {
    name: String,
    records: Arc<Mutex<Vec<RecordedCounterEntry>>>,
}

#[derive(Debug)]
struct BoundRecordingCounter {
    name: String,
    labels: HashMap<String, String>,
    records: Arc<Mutex<Vec<RecordedCounterEntry>>>,
}

impl CounterBase for BoundRecordingCounter {
    fn adds(&self, value: u64) {
        self.records
            .lock()
            .expect("lock")
            .push(RecordedCounterEntry {
                name: self.name.clone(),
                labels: self.labels.clone(),
                value,
            });
    }
}

impl MetricAttributable<Box<dyn CounterBase>> for RecordingCounter {
    fn with_attributes(
        &self,
        attributes: &MetricAttributes,
    ) -> Result<Box<dyn CounterBase>, Box<dyn std::error::Error>> {
        let labels = if let MetricAttributes::NoOp(map) = attributes {
            (**map).clone()
        } else {
            HashMap::new()
        };
        Ok(Box::new(BoundRecordingCounter {
            name: self.name.clone(),
            labels,
            records: Arc::clone(&self.records),
        }))
    }
}

impl CoreMeter for RecordingCoreMeter {
    fn new_attributes(&self, attribs: NewAttributes) -> MetricAttributes {
        NoOpCoreMeter.new_attributes(attribs)
    }

    fn extend_attributes(
        &self,
        existing: MetricAttributes,
        attribs: NewAttributes,
    ) -> MetricAttributes {
        NoOpCoreMeter.extend_attributes(existing, attribs)
    }

    fn counter(&self, params: MetricParameters) -> Counter {
        Counter::new(Arc::new(RecordingCounter {
            name: params.name.into_owned(),
            records: Arc::clone(&self.records),
        }))
    }

    fn histogram(&self, params: MetricParameters) -> Histogram {
        NoOpCoreMeter.histogram(params)
    }

    fn histogram_f64(&self, params: MetricParameters) -> HistogramF64 {
        NoOpCoreMeter.histogram_f64(params)
    }

    fn histogram_duration(&self, params: MetricParameters) -> HistogramDuration {
        NoOpCoreMeter.histogram_duration(params)
    }

    fn gauge(&self, params: MetricParameters) -> Gauge {
        NoOpCoreMeter.gauge(params)
    }

    fn gauge_f64(&self, params: MetricParameters) -> GaugeF64 {
        NoOpCoreMeter.gauge_f64(params)
    }

    fn up_down_counter(&self, params: MetricParameters) -> UpDownCounter {
        NoOpCoreMeter.up_down_counter(params)
    }
}

fn with_tracking_workers<'a, F, Fut, T>(
    fake: FakeTrackingPorts,
    settings: EpisodeTrackingSettings,
    body: F,
) -> LocalBoxFuture<'a, anyhow::Result<T>>
where
    F: FnOnce(Client, SystemTime) -> Fut + 'a,
    Fut: std::future::Future<Output = anyhow::Result<T>> + 'a,
    T: 'a,
{
    with_tracking_workers_and_meter(fake, settings, None, body)
}

fn with_tracking_workers_and_meter<'a, F, Fut, T>(
    fake: FakeTrackingPorts,
    settings: EpisodeTrackingSettings,
    meter: Option<Arc<RecordingCoreMeter>>,
    body: F,
) -> LocalBoxFuture<'a, anyhow::Result<T>>
where
    F: FnOnce(Client, SystemTime) -> Fut + 'a,
    Fut: std::future::Future<Output = anyhow::Result<T>> + 'a,
    T: 'a,
{
    Box::pin(async move {
        let env: TimeSkippingEnvironment = start_time_skipping_environment()
            .await
            .map_err(|err| anyhow::anyhow!(err))?;
        let client = env.client().clone();
        let start_time = env
            .current_time()
            .await
            .map_err(|err| anyhow::anyhow!(err))?;
        let runtime_options = match meter {
            Some(recording_meter) => {
                let core_meter: Arc<dyn CoreMeter> = recording_meter;
                RuntimeOptions::builder()
                    .telemetry_options(TelemetryOptions::builder().metrics(core_meter).build())
                    .build()
                    .map_err(|err| anyhow::anyhow!(err))?
            }
            None => RuntimeOptions::default(),
        };
        let runtime = Runtime::from_current_tokio(runtime_options)?;
        let config = UpdateServiceWorkerConfig {
            deployment_version: WorkerDeploymentVersion::builder()
                .deployment_name("update-service".to_owned())
                .build_id("episode-tracking-test".to_owned())
                .build(),
            versioning_behavior: None,
            graceful_shutdown_period: Some(Duration::from_secs(2)),
            ports: UpdateServicePorts::new(fake.clone(), fake),
            refresh_settings: RefreshSettings::default(),
            bulk_refresh_settings: BulkRefreshSettings::default(),
            episode_tracking_settings: settings,
            anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
        };
        let update_worker = Worker::new(
            &runtime,
            client.clone(),
            build_update_service_worker_options(WorkerQueueSpec::UpdateService, &config)?,
        )?;
        let tracking_worker = Worker::new(
            &runtime,
            client.clone(),
            build_update_service_worker_options(WorkerQueueSpec::EpisodeTracking, &config)?,
        )?;

        let (stop_tx, stop_rx) = watch::channel(false);
        let mut stop_update = stop_rx.clone();
        let mut stop_tracking = stop_rx;
        let run_update = update_worker.run_until(async move {
            let _ = stop_update.wait_for(|stopping| *stopping).await;
        });
        let run_tracking = tracking_worker.run_until(async move {
            let _ = stop_tracking.wait_for(|stopping| *stopping).await;
        });
        let test_body = async {
            // Unlock time skipping while the test awaits workflow results so multi-day timers finish immediately.
            env.unlock_time_skipping()
                .await
                .map_err(|err| anyhow::anyhow!(err))?;
            let output = body(client, start_time).await;
            stop_tx.send_replace(true);
            output
        };
        let (update_res, tracking_res, body_res) =
            tokio::join!(run_update, run_tracking, test_body);
        let shutdown_res = env.shutdown().await.map_err(|err| anyhow::anyhow!(err));
        update_res?;
        tracking_res?;
        shutdown_res?;
        body_res
    })
}

#[tokio::test]
async fn track_episodes_workflow_lists_and_starts_trackers_returning_only_count()
-> anyhow::Result<()> {
    let anime_a = Uuid::now_v7();
    let ep_a = Uuid::now_v7();
    let anime_b = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new()
        .try_with_window_days(10)?
        .try_with_retry_days(4)?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.upcoming_episodes = vec![
                UpcomingEpisode {
                    anime_id: anime_a,
                    episode_id: Some(ep_a),
                    episode_number: 1,
                    expected_air_at: now + DAY,
                },
                UpcomingEpisode {
                    anime_id: anime_b,
                    episode_id: None,
                    episode_number: 12,
                    expected_air_at: now + DAY * 2,
                },
            ];
        }
        let handle = client
            .start_workflow(
                TrackEpisodesWorkflow::run,
                (),
                WorkflowStartOptions::new(EPISODE_TRACKING_TASK_QUEUE, "track-episodes-1").build(),
            )
            .await?;
        let outcome: TrackEpisodesOutcome = handle
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        // The run returns only a count, so no episode enters its history.
        ensure!(outcome.trackers_started == 2);
        ensure!(fake.snapshot_list_calls() == vec![(10, 4)]);
        let dispatches = fake.snapshot_dispatches();
        ensure!(dispatches.len() == 1);
        ensure!(dispatches[0].trigger == RefreshTrigger::Episode);
        ensure!(dispatches[0].episode_tracking_starts.len() == 2);
        ensure!(dispatches[0].episode_tracking_starts[0].anime_id == anime_a);
        ensure!(dispatches[0].episode_tracking_starts[1].episode_number == 12);

        // Empty list dispatches nothing and returns 0.
        fake.state.lock().expect("lock").upcoming_episodes.clear();
        let empty_handle = client
            .start_workflow(
                TrackEpisodesWorkflow::run,
                (),
                WorkflowStartOptions::new(EPISODE_TRACKING_TASK_QUEUE, "track-episodes-empty")
                    .build(),
            )
            .await?;
        let empty_outcome: TrackEpisodesOutcome = empty_handle
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(empty_outcome.trackers_started == 0);
        ensure!(fake.snapshot_dispatches().len() == 1);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_sleeps_confirms_notifies_and_runs_follow_ups() -> anyhow::Result<()>
{
    let anime_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();

    with_tracking_workers(
        fake.clone(),
        EpisodeTrackingSettings::default(),
        |client, now| async move {
            let expected_air_at = now + DAY * 3;
            {
                let mut guard = fake.state.lock().expect("lock");
                guard.follow_up_airing = Some(EpisodeAiring {
                    has_aired_notification: true,
                    ..build_airing(episode_id, expected_air_at, expected_air_at + DAY, now)
                });
                // The two daily reads before the air time change nothing.
                for day in 1..3 {
                    guard.airing_responses.push_back(Some(build_airing(
                        episode_id,
                        expected_air_at,
                        now + DAY * day,
                        now,
                    )));
                }
                // Wake-up check: episode not yet refreshed post-air.
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: Some(episode_id),
                    aired_at: Some(expected_air_at),
                    expected_air_at: Some(expected_air_at),
                    has_aired_notification: false,
                    is_on_hiatus: false,
                    work_refreshed_at: Some(now),
                    has_broadcast_advanced: false,
                    checked_at: expected_air_at,
                }));
                // Post-wait check (T + 2h): confirmed aired even with an old hiatus.
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: Some(episode_id),
                    aired_at: Some(expected_air_at),
                    expected_air_at: Some(expected_air_at),
                    has_aired_notification: false,
                    is_on_hiatus: true,
                    work_refreshed_at: Some(expected_air_at + HOUR),
                    has_broadcast_advanced: false,
                    checked_at: expected_air_at + HOUR * 2,
                }));
            }
            let wf_id = build_track_episode_workflow_id(anime_id, 5);
            let handle = client
                .start_workflow(
                    TrackEpisodeWorkflow::run,
                    TrackEpisodeInput {
                        anime_id,
                        episode_number: 5,
                        expected_air_at,
                    },
                    WorkflowStartOptions::new(EPISODE_TRACKING_TASK_QUEUE, wf_id)
                        .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
                        .build(),
                )
                .await?;
            let outcome = handle
                .get_result(WorkflowGetResultOptions::default())
                .await?;
            ensure!(outcome == TrackEpisodeOutcome::Aired);
            ensure!(fake.snapshot_marked() == vec![episode_id]);

            // The follow-ups run although the record shows a hiatus. Only this work and
            // this episode are asked. 1 initial fetch + 3 follow-ups (+1d, +3d, +7d).
            let dispatches = fake.snapshot_dispatches();
            ensure!(dispatches.len() == 4);
            ensure!(dispatches[0].fetch_requests.len() == 2);
            ensure!(
                dispatches[0].fetch_requests[0].target
                    == RefreshTarget::new(EntityType::Anime, anime_id)
            );
            ensure!(dispatches[0].fetch_requests[0].fetch.max_age == Duration::ZERO);
            ensure!(dispatches[0].fetch_requests[0].fetch.providers.is_empty());
            // Every request names priority 2, so it also raises a refresh already running.
            ensure!(
                dispatches
                    .iter()
                    .flat_map(|dispatch| &dispatch.fetch_requests)
                    .all(|request| request.fetch.priority == NonZeroU32::new(2))
            );
            ensure!(
                dispatches[0].fetch_requests[1].target
                    == RefreshTarget::new(EntityType::Episode, episode_id)
            );
            for follow_up in &dispatches[1..] {
                ensure!(follow_up.trigger == RefreshTrigger::Episode);
                ensure!(follow_up.fetch_requests.len() == 1);
                ensure!(
                    follow_up.fetch_requests[0].target
                        == RefreshTarget::new(EntityType::Episode, episode_id)
                );
                ensure!(follow_up.fetch_requests[0].fetch.max_age == Duration::ZERO);
            }
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn track_episode_workflow_past_air_time_skips_past_follow_ups() -> anyhow::Result<()> {
    let anime_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();

    with_tracking_workers(
        fake.clone(),
        EpisodeTrackingSettings::default(),
        |client, now| async move {
            // Expected 2 days ago: +1d follow-up is in the past and skipped.
            let past_air = now - DAY * 2;
            {
                let mut guard = fake.state.lock().expect("lock");
                guard.follow_up_airing = Some(EpisodeAiring {
                    has_aired_notification: true,
                    ..build_airing(episode_id, past_air, now + DAY, now)
                });
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: Some(episode_id),
                    aired_at: Some(past_air),
                    expected_air_at: Some(past_air),
                    has_aired_notification: false,
                    is_on_hiatus: false,
                    work_refreshed_at: Some(past_air - HOUR),
                    has_broadcast_advanced: false,
                    checked_at: now,
                }));
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: Some(episode_id),
                    aired_at: Some(past_air),
                    expected_air_at: Some(past_air),
                    has_aired_notification: false,
                    is_on_hiatus: false,
                    work_refreshed_at: Some(now + HOUR),
                    has_broadcast_advanced: false,
                    checked_at: now + HOUR * 2,
                }));
            }
            let handle = client
                .start_workflow(
                    TrackEpisodeWorkflow::run,
                    TrackEpisodeInput {
                        anime_id,
                        episode_number: 8,
                        expected_air_at: past_air,
                    },
                    WorkflowStartOptions::new(
                        EPISODE_TRACKING_TASK_QUEUE,
                        build_track_episode_workflow_id(anime_id, 8),
                    )
                    .build(),
                )
                .await?;
            let outcome = handle
                .get_result(WorkflowGetResultOptions::default())
                .await?;
            ensure!(outcome == TrackEpisodeOutcome::Aired);
            // 1 initial fetch + 2 future follow-ups (+3d and +7d); +1d was skipped.
            ensure!(fake.snapshot_dispatches().len() == 3);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn track_episode_workflow_handles_wake_move_within_and_beyond_window() -> anyhow::Result<()> {
    let anime_within = Uuid::now_v7();
    let ep_within = Uuid::now_v7();
    let anime_beyond = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let initial_air = now + DAY;
        let moved_air = initial_air + DAY * 2;
        {
            let mut guard = fake.state.lock().expect("lock");
            // Wake-up check sees moved time within window -> sleeps again with no fetch.
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(ep_within),
                aired_at: Some(moved_air),
                expected_air_at: Some(moved_air),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(now),
                has_broadcast_advanced: false,
                checked_at: initial_air,
            }));
            // One daily read on the way to the moved time.
            guard.airing_responses.push_back(Some(build_airing(
                ep_within,
                moved_air,
                initial_air + DAY,
                now,
            )));
            // Second wake at moved_air: ready to fetch.
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(ep_within),
                aired_at: Some(moved_air),
                expected_air_at: Some(moved_air),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(initial_air),
                has_broadcast_advanced: false,
                checked_at: moved_air,
            }));
            // Post-wait check: confirmed aired.
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(ep_within),
                aired_at: Some(moved_air),
                expected_air_at: Some(moved_air),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(moved_air + HOUR),
                has_broadcast_advanced: false,
                checked_at: moved_air + HOUR * 2,
            }));
        }
        let within_handle = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime_within,
                    episode_number: 2,
                    expected_air_at: initial_air,
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime_within, 2),
                )
                .build(),
            )
            .await?;
        let within_outcome = within_handle
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(within_outcome == TrackEpisodeOutcome::Aired);
        // Only 1 fetch dispatch (no wasted fetch at initial_air!).
        ensure!(fake.snapshot_dispatches().len() == 1);

        // Moved 30 days out on wake -> ends quietly with zero fetches.
        let dispatches_before = fake.snapshot_dispatches().len();
        fake.state
            .lock()
            .expect("lock")
            .airing_responses
            .push_back(Some(EpisodeAiring {
                episode_id: None,
                aired_at: None,
                expected_air_at: Some(initial_air + DAY * 30),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(now),
                has_broadcast_advanced: false,
                checked_at: initial_air,
            }));
        let beyond_handle = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime_beyond,
                    episode_number: 3,
                    expected_air_at: initial_air,
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime_beyond, 3),
                )
                .build(),
            )
            .await?;
        let beyond_outcome = beyond_handle
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(beyond_outcome == TrackEpisodeOutcome::MovedBeyondWindow);
        ensure!(fake.snapshot_dispatches().len() == dispatches_before);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_sibling_optimization_and_dynamic_episode_id_discovery()
-> anyhow::Result<()> {
    let anime_sibling = Uuid::now_v7();
    let ep_sibling = Uuid::now_v7();
    let anime_new_ep = Uuid::now_v7();
    let discovered_ep = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        // Sibling already refreshed work after expected_air_at -> round 0 skips work fetch,
        // retry round 1 fetches BOTH work and episode.
        let air_time = now - Duration::from_secs(60);
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(ep_sibling),
                aired_at: None,
                expected_air_at: Some(air_time),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(now),
                has_broadcast_advanced: false,
                checked_at: now,
            }));
            // After round 0 wait: still Missing.
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(ep_sibling),
                aired_at: None,
                expected_air_at: Some(air_time),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(now),
                has_broadcast_advanced: false,
                checked_at: now + HOUR * 2,
            }));
            // After round 1 wait: confirmed Aired.
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(ep_sibling),
                aired_at: Some(air_time),
                expected_air_at: Some(air_time),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(now + HOUR * 3),
                has_broadcast_advanced: false,
                checked_at: now + HOUR * 4,
            }));
        }
        let sibling_handle = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime_sibling,
                    episode_number: 4,
                    expected_air_at: air_time,
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime_sibling, 4),
                )
                .build(),
            )
            .await?;
        ensure!(
            sibling_handle
                .get_result(WorkflowGetResultOptions::default())
                .await?
                == TrackEpisodeOutcome::Aired
        );
        let sibling_dispatches = fake.snapshot_dispatches();
        ensure!(sibling_dispatches.len() == 2);
        // Round 0: episode only (work skipped).
        ensure!(sibling_dispatches[0].fetch_requests.len() == 1);
        ensure!(
            sibling_dispatches[0].fetch_requests[0].target
                == RefreshTarget::new(EntityType::Episode, ep_sibling)
        );
        // The retry asks both the work and the episode again.
        ensure!(sibling_dispatches[1].fetch_requests.len() == 2);

        // Starts with episode_id: None -> round 0 asks work only; after round 0,
        // broadcast rolled forward (has_broadcast_advanced=true, expected_air_at=None) AND
        // episode row now exists -> round 1 asks both work and newly created episode_id!
        let offset = fake.snapshot_dispatches().len();
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: None,
                aired_at: None,
                expected_air_at: Some(air_time),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: None,
                has_broadcast_advanced: false,
                checked_at: now,
            }));
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(discovered_ep),
                aired_at: None,
                expected_air_at: None,
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(now + HOUR),
                has_broadcast_advanced: true,
                checked_at: now + HOUR * 2,
            }));
            guard.airing_responses.push_back(Some(EpisodeAiring {
                episode_id: Some(discovered_ep),
                aired_at: Some(air_time),
                expected_air_at: Some(air_time),
                has_aired_notification: false,
                is_on_hiatus: false,
                work_refreshed_at: Some(now + HOUR * 3),
                has_broadcast_advanced: true,
                checked_at: now + HOUR * 4,
            }));
        }
        let discover_handle = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: anime_new_ep,
                    episode_number: 1120,
                    expected_air_at: air_time,
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime_new_ep, 1120),
                )
                .build(),
            )
            .await?;
        ensure!(
            discover_handle
                .get_result(WorkflowGetResultOptions::default())
                .await?
                == TrackEpisodeOutcome::Aired
        );
        let new_ep_dispatches = &fake.snapshot_dispatches()[offset..];
        ensure!(new_ep_dispatches.len() == 2);
        ensure!(new_ep_dispatches[0].fetch_requests.len() == 1);
        ensure!(
            new_ep_dispatches[0].fetch_requests[0].target
                == RefreshTarget::new(EntityType::Anime, anime_new_ep)
        );
        ensure!(new_ep_dispatches[1].fetch_requests.len() == 2);
        ensure!(
            new_ep_dispatches[1].fetch_requests[1].target
                == RefreshTarget::new(EntityType::Episode, discovered_ep)
        );
        ensure!(fake.snapshot_marked().contains(&discovered_ep));
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_quiet_exits_and_exhausted_retries_failure() -> anyhow::Result<()> {
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new()
        .with_daily_retries(2)
        .try_with_follow_up_days(vec![])?;
    let meter = Arc::new(RecordingCoreMeter::default());

    with_tracking_workers_and_meter(
        fake.clone(),
        settings,
        Some(Arc::clone(&meter)),
        |client, now| async move {
            let past = now - Duration::from_secs(30);

            // Anime missing on wake -> AnimeNotFound cleanly.
            let anime_gone = Uuid::now_v7();
            fake.state
                .lock()
                .expect("lock")
                .airing_responses
                .push_back(None);
            let gone_res = client
                .start_workflow(
                    TrackEpisodeWorkflow::run,
                    TrackEpisodeInput {
                        anime_id: anime_gone,
                        episode_number: 1,
                        expected_air_at: past,
                    },
                    WorkflowStartOptions::new(
                        EPISODE_TRACKING_TASK_QUEUE,
                        build_track_episode_workflow_id(anime_gone, 1),
                    )
                    .build(),
                )
                .await?
                .get_result(WorkflowGetResultOptions::default())
                .await?;
            ensure!(gone_res == TrackEpisodeOutcome::AnimeNotFound);

            // Work enters hiatus after air-time refresh -> OnHiatus cleanly.
            let anime_hiatus = Uuid::now_v7();
            {
                let mut guard = fake.state.lock().expect("lock");
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: None,
                    aired_at: None,
                    expected_air_at: Some(past),
                    has_aired_notification: false,
                    is_on_hiatus: false,
                    work_refreshed_at: None,
                    has_broadcast_advanced: false,
                    checked_at: now,
                }));
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: None,
                    aired_at: None,
                    expected_air_at: Some(past),
                    has_aired_notification: false,
                    is_on_hiatus: true,
                    work_refreshed_at: Some(now + HOUR),
                    has_broadcast_advanced: false,
                    checked_at: now + HOUR * 2,
                }));
            }
            let hiatus_res = client
                .start_workflow(
                    TrackEpisodeWorkflow::run,
                    TrackEpisodeInput {
                        anime_id: anime_hiatus,
                        episode_number: 6,
                        expected_air_at: past,
                    },
                    WorkflowStartOptions::new(
                        EPISODE_TRACKING_TASK_QUEUE,
                        build_track_episode_workflow_id(anime_hiatus, 6),
                    )
                    .build(),
                )
                .await?
                .get_result(WorkflowGetResultOptions::default())
                .await?;
            ensure!(hiatus_res == TrackEpisodeOutcome::OnHiatus);

            // Cleared expected_air_at without broadcast advance -> NoAirTime cleanly.
            let anime_no_time = Uuid::now_v7();
            {
                let mut guard = fake.state.lock().expect("lock");
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: None,
                    aired_at: None,
                    expected_air_at: Some(past),
                    has_aired_notification: false,
                    is_on_hiatus: false,
                    work_refreshed_at: None,
                    has_broadcast_advanced: false,
                    checked_at: now,
                }));
                guard.airing_responses.push_back(Some(EpisodeAiring {
                    episode_id: None,
                    aired_at: None,
                    expected_air_at: None,
                    has_aired_notification: false,
                    is_on_hiatus: false,
                    work_refreshed_at: Some(now + HOUR),
                    has_broadcast_advanced: false,
                    checked_at: now + HOUR * 2,
                }));
            }
            let no_time_res = client
                .start_workflow(
                    TrackEpisodeWorkflow::run,
                    TrackEpisodeInput {
                        anime_id: anime_no_time,
                        episode_number: 7,
                        expected_air_at: past,
                    },
                    WorkflowStartOptions::new(
                        EPISODE_TRACKING_TASK_QUEUE,
                        build_track_episode_workflow_id(anime_no_time, 7),
                    )
                    .build(),
                )
                .await?
                .get_result(WorkflowGetResultOptions::default())
                .await?;
            ensure!(no_time_res == TrackEpisodeOutcome::NoAirTime);

            // Stays AiringUnconfirmed across initial + 2 daily retries (3 fetch rounds) -> fails!
            let anime_missing = Uuid::now_v7();
            let ep_missing = Uuid::now_v7();
            let dispatches_before = fake.snapshot_dispatches().len();
            {
                let mut guard = fake.state.lock().expect("lock");
                // 1 wake-up check + 3 post-wait checks (initial + 2 retries), all with stale refresh.
                for step in 0..4 {
                    guard.airing_responses.push_back(Some(EpisodeAiring {
                        episode_id: Some(ep_missing),
                        aired_at: Some(past),
                        expected_air_at: Some(past),
                        has_aired_notification: false,
                        is_on_hiatus: false,
                        work_refreshed_at: Some(past - HOUR),
                        has_broadcast_advanced: false,
                        checked_at: now + HOUR * (step * 2),
                    }));
                }
            }
            let missing_err = client
                .start_workflow(
                    TrackEpisodeWorkflow::run,
                    TrackEpisodeInput {
                        anime_id: anime_missing,
                        episode_number: 9,
                        expected_air_at: past,
                    },
                    WorkflowStartOptions::new(
                        EPISODE_TRACKING_TASK_QUEUE,
                        build_track_episode_workflow_id(anime_missing, 9),
                    )
                    .build(),
                )
                .await?
                .get_result(WorkflowGetResultOptions::default())
                .await
                .expect_err("exhausted retries must fail TrackEpisodeWorkflow for the alert");
            let err_text = format!("{missing_err:?}");
            ensure!(
                err_text.contains(&anime_missing.to_string())
                    && err_text.contains("2 daily retries"),
                "failure should name anime ID and retry count: {err_text}"
            );
            ensure!(fake.snapshot_dispatches().len() - dispatches_before == 3);
            ensure!(fake.snapshot_marked().is_empty());
            Ok(())
        },
    )
    .await?;

    // Check CoreMeter counters after worker shutdown so the last workflow completion/failure
    // response has finished recording its metric on the worker side.
    // The 3 quiet exits complete cleanly and only exhausted retries increment
    // temporal_workflow_failed on episode-tracking for TrackEpisodeWorkflow.
    let completed_count = meter.sum_counter(
        "temporal_workflow_completed",
        EPISODE_TRACKING_TASK_QUEUE,
        "TrackEpisodeWorkflow",
    );
    ensure!(
        completed_count == 3,
        "3 quiet exits must record 3 temporal_workflow_completed metrics on episode-tracking (got {completed_count}, recorded: {:?})",
        meter.records.lock().expect("lock")
    );
    let failed_count = meter.sum_counter(
        "temporal_workflow_failed",
        EPISODE_TRACKING_TASK_QUEUE,
        "TrackEpisodeWorkflow",
    );
    ensure!(
        failed_count == 1,
        "exhausted retries must emit temporal_workflow_failed on episode-tracking for TrackEpisodeWorkflow (got {failed_count}, recorded: {:?})",
        meter.records.lock().expect("lock")
    );
    Ok(())
}

/// How one scripted tracker run ended, read from its result and its history.
struct TrackerRun {
    outcome: TrackEpisodeOutcome,
    started_timers: Vec<Duration>,
    has_continued_as_new: bool,
}

/// Runs one tracker to its end against the responses `fake` already holds.
async fn run_tracker(client: &Client, expected_air_at: SystemTime) -> anyhow::Result<TrackerRun> {
    let anime_id = Uuid::now_v7();
    let handle = client
        .start_workflow(
            TrackEpisodeWorkflow::run,
            TrackEpisodeInput {
                anime_id,
                episode_number: 1,
                expected_air_at,
            },
            WorkflowStartOptions::new(
                EPISODE_TRACKING_TASK_QUEUE,
                build_track_episode_workflow_id(anime_id, 1),
            )
            .build(),
        )
        .await?;
    let outcome = handle
        .get_result(WorkflowGetResultOptions::default())
        .await?;
    let events = handle
        .fetch_history(WorkflowFetchHistoryOptions::default())
        .into_events()
        .await?;
    let mut started_timers = Vec::new();
    let mut has_continued_as_new = false;
    for attributes in events.into_iter().filter_map(|event| event.attributes) {
        if let Attributes::TimerStartedEventAttributes(timer) = &attributes {
            let delay = timer.start_to_fire_timeout.unwrap_or_default();
            started_timers.push(Duration::try_from(delay)?);
        }
        has_continued_as_new |= matches!(
            attributes,
            Attributes::WorkflowExecutionContinuedAsNewEventAttributes(_)
        );
    }
    Ok(TrackerRun {
        outcome,
        started_timers,
        has_continued_as_new,
    })
}

#[tokio::test]
async fn track_episode_workflow_listed_again_after_failure_starts_new_run() -> anyhow::Result<()> {
    let anime_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new()
        .with_daily_retries(0)
        .try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let air_time = now - HOUR;
        let start_tracker = || {
            client.start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id,
                    episode_number: 1,
                    expected_air_at: air_time,
                },
                WorkflowStartOptions::new(
                    EPISODE_TRACKING_TASK_QUEUE,
                    build_track_episode_workflow_id(anime_id, 1),
                )
                .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
                .build(),
            )
        };
        for checked_at in [now, now + HOUR * 2] {
            fake.state
                .lock()
                .expect("lock")
                .airing_responses
                .push_back(Some(build_airing(
                    episode_id,
                    air_time,
                    checked_at,
                    air_time - HOUR,
                )));
        }
        start_tracker()
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await
            .expect_err("the first day's tracker never confirms the episode");

        for (checked_at, work_refreshed_at) in [
            (now + DAY, air_time - HOUR),
            (now + DAY + HOUR * 2, now + DAY),
        ] {
            fake.state
                .lock()
                .expect("lock")
                .airing_responses
                .push_back(Some(build_airing(
                    episode_id,
                    air_time,
                    checked_at,
                    work_refreshed_at,
                )));
        }
        let next_day_outcome = start_tracker()
            .await?
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        ensure!(next_day_outcome == TrackEpisodeOutcome::Aired);
        ensure!(fake.snapshot_marked() == [episode_id]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_moved_earlier_confirms_at_new_time() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let moved_air = now + DAY + HOUR;
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.airing_responses.extend([
                Some(build_airing(episode_id, moved_air, now + DAY, now)),
                Some(build_airing(episode_id, moved_air, moved_air, now)),
                Some(build_airing(
                    episode_id,
                    moved_air,
                    moved_air + HOUR * 2,
                    moved_air + HOUR,
                )),
            ]);
        }
        let tracker_run = run_tracker(&client, now + DAY * 5).await?;
        ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
        ensure!(
            tracker_run.started_timers == [DAY, HOUR, HOUR * 2],
            "timers: {:?}",
            tracker_run.started_timers
        );
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_database_clock_behind_waits_out_difference() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;
    let clock_difference = Duration::from_secs(2);

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let air_time = now - HOUR;
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.airing_responses.extend([
                Some(build_airing(
                    episode_id,
                    air_time,
                    air_time - clock_difference,
                    air_time - HOUR,
                )),
                Some(build_airing(
                    episode_id,
                    air_time,
                    air_time,
                    air_time - HOUR,
                )),
                Some(build_airing(
                    episode_id,
                    air_time,
                    air_time + HOUR * 2,
                    air_time + HOUR,
                )),
            ]);
        }
        let tracker_run = run_tracker(&client, air_time).await?;
        ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
        ensure!(tracker_run.started_timers == [clock_difference, HOUR * 2]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_time_cleared_before_air_time_keeps_waiting() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();

    with_tracking_workers(
        fake.clone(),
        EpisodeTrackingSettings::default(),
        |client, now| async move {
            let air_time = now + DAY * 2;
            let build_cleared = |checked_at| EpisodeAiring {
                aired_at: None,
                expected_air_at: None,
                ..build_airing(episode_id, air_time, checked_at, now)
            };
            {
                let mut guard = fake.state.lock().expect("lock");
                guard.airing_responses.extend([
                    Some(build_cleared(now + DAY)),
                    Some(build_cleared(air_time)),
                    Some(build_cleared(air_time + HOUR * 2)),
                ]);
            }
            let tracker_run = run_tracker(&client, air_time).await?;
            ensure!(tracker_run.outcome == TrackEpisodeOutcome::NoAirTime);
            ensure!(tracker_run.started_timers.len() == 3);
            ensure!(fake.snapshot_dispatches().len() == 1);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn track_episode_workflow_many_moves_continue_as_new() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let second = Duration::from_secs(1);
        {
            let mut guard = fake.state.lock().expect("lock");
            for _ in 0..1_000 {
                guard.airing_responses.push_back(Some(build_airing(
                    episode_id,
                    now + second,
                    now,
                    now,
                )));
            }
            guard.airing_responses.push_back(None);
        }
        let tracker_run = run_tracker(&client, now).await?;
        ensure!(tracker_run.outcome == TrackEpisodeOutcome::AnimeNotFound);
        ensure!(tracker_run.has_continued_as_new);
        ensure!(fake.state.lock().expect("lock").airing_responses.is_empty());
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_already_notified_runs_remaining_follow_ups() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();

    with_tracking_workers(
        fake.clone(),
        EpisodeTrackingSettings::default(),
        |client, now| async move {
            let air_time = now - DAY * 2;
            fake.state.lock().expect("lock").follow_up_airing = Some(EpisodeAiring {
                has_aired_notification: true,
                ..build_airing(episode_id, air_time, now, now)
            });
            let tracker_run = run_tracker(&client, air_time).await?;
            ensure!(tracker_run.outcome == TrackEpisodeOutcome::AlreadyNotified);
            ensure!(fake.snapshot_marked().is_empty());
            let dispatches = fake.snapshot_dispatches();
            ensure!(dispatches.len() == 2);
            for dispatch in &dispatches {
                ensure!(dispatch.fetch_requests.len() == 1);
                ensure!(
                    dispatch.fetch_requests[0].target
                        == RefreshTarget::new(EntityType::Episode, episode_id)
                );
            }
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn track_episode_workflow_refused_notification_checks_again() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let air_time = now - HOUR;
        let moved_air = now + HOUR * 3;
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.refused_marks = 1;
            guard.airing_responses.extend([
                Some(build_airing(episode_id, air_time, now, air_time - HOUR)),
                Some(build_airing(
                    episode_id,
                    air_time,
                    now + HOUR * 2,
                    now + HOUR,
                )),
                Some(build_airing(
                    episode_id,
                    moved_air,
                    now + HOUR * 2,
                    now + HOUR,
                )),
                Some(build_airing(episode_id, moved_air, moved_air, now + HOUR)),
                Some(build_airing(
                    episode_id,
                    moved_air,
                    moved_air + HOUR * 2,
                    moved_air + HOUR,
                )),
            ]);
        }
        let tracker_run = run_tracker(&client, air_time).await?;
        ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
        ensure!(tracker_run.started_timers == [HOUR * 2, HOUR, HOUR * 2]);
        ensure!(fake.snapshot_marked() == [episode_id]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_deleted_before_notification_ends_quietly() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();

    with_tracking_workers(
        fake.clone(),
        EpisodeTrackingSettings::default(),
        |client, now| async move {
            let air_time = now - HOUR;
            for has_broadcast_advanced in [false, true] {
                let build_deleted = |checked_at| EpisodeAiring {
                    episode_id: None,
                    aired_at: None,
                    expected_air_at: None,
                    has_broadcast_advanced,
                    ..build_airing(episode_id, air_time, checked_at, now + HOUR)
                };
                {
                    let mut guard = fake.state.lock().expect("lock");
                    guard.refused_marks = 1;
                    guard.airing_responses.extend([
                        Some(build_airing(episode_id, air_time, now, air_time - HOUR)),
                        Some(build_airing(
                            episode_id,
                            air_time,
                            now + HOUR * 2,
                            now + HOUR,
                        )),
                        Some(build_deleted(now + HOUR * 2)),
                        Some(build_deleted(now + HOUR * 4)),
                    ]);
                }
                let tracker_run = run_tracker(&client, air_time).await?;
                ensure!(tracker_run.outcome == TrackEpisodeOutcome::NoAirTime);
            }
            ensure!(fake.snapshot_marked().is_empty());
            Ok(())
        },
    )
    .await
}

/// Scripts an episode that airs now and is notified, up to its first follow-up a day later.
fn script_notified_episode(fake: &FakeTrackingPorts, episode_id: Uuid, air_time: SystemTime) {
    let mut guard = fake.state.lock().expect("lock");
    guard.airing_responses.extend([
        Some(build_airing(
            episode_id,
            air_time,
            air_time,
            air_time - HOUR,
        )),
        Some(build_airing(
            episode_id,
            air_time,
            air_time + HOUR * 2,
            air_time + HOUR,
        )),
        Some(EpisodeAiring {
            has_aired_notification: true,
            ..build_airing(episode_id, air_time, air_time + DAY, air_time + HOUR)
        }),
    ]);
}

fn list_follow_up_targets(fake: &FakeTrackingPorts) -> Vec<Uuid> {
    fake.snapshot_dispatches()
        .into_iter()
        .filter(|dispatch| dispatch.fetch_requests.len() == 1)
        .map(|dispatch| dispatch.fetch_requests[0].target.entity_id)
        .collect()
}

#[tokio::test]
async fn track_episode_workflow_number_taken_during_follow_ups_notifies_next_episode_on_time()
-> anyhow::Result<()> {
    let notified_id = Uuid::now_v7();
    // A page address that holds the number keeps the stored episode; a page ID brings another.
    for next_id in [notified_id, Uuid::now_v7()] {
        // The next episode airs three days later, or a week later.
        for days_until_next in [3, 7] {
            let fake = FakeTrackingPorts::default();
            with_tracking_workers(
                fake.clone(),
                EpisodeTrackingSettings::default(),
                |client, now| async move {
                    let next_air = now + DAY * days_until_next;
                    script_notified_episode(&fake, notified_id, now);
                    {
                        let mut guard = fake.state.lock().expect("lock");
                        for day in 2..=days_until_next {
                            guard.airing_responses.push_back(Some(build_airing(
                                next_id,
                                next_air,
                                now + DAY * day,
                                now,
                            )));
                        }
                        guard.airing_responses.push_back(Some(build_airing(
                            next_id,
                            next_air,
                            next_air + HOUR * 2,
                            next_air + HOUR,
                        )));
                        guard.follow_up_airing = Some(EpisodeAiring {
                            has_aired_notification: true,
                            ..build_airing(next_id, next_air, next_air + DAY, next_air + HOUR)
                        });
                    }
                    let tracker_run = run_tracker(&client, now).await?;
                    ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
                    ensure!(fake.snapshot_marked() == [notified_id, next_id]);
                    ensure!(
                        list_follow_up_targets(&fake) == [notified_id, next_id, next_id, next_id]
                    );
                    let time_until_second_check: Duration = tracker_run.started_timers
                        [..=usize::try_from(days_until_next)? + 1]
                        .iter()
                        .sum();
                    ensure!(time_until_second_check <= DAY * days_until_next + HOUR * 2);
                    Ok(())
                },
            )
            .await?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn track_episode_workflow_follow_ups_continue_without_unnotified_later_episode()
-> anyhow::Result<()> {
    let notified_id = Uuid::now_v7();
    let build_deleted = |air_time, expected_air_at| EpisodeAiring {
        episode_id: None,
        aired_at: None,
        expected_air_at,
        ..build_airing(notified_id, air_time, air_time + DAY * 2, air_time)
    };
    let build_other_notified = |air_time| EpisodeAiring {
        has_aired_notification: true,
        ..build_airing(Uuid::now_v7(), air_time + DAY, air_time + DAY * 2, air_time)
    };
    for case in [
        "other notified episode",
        "deleted",
        "deleted, old broadcast",
    ] {
        let fake = FakeTrackingPorts::default();
        with_tracking_workers(
            fake.clone(),
            EpisodeTrackingSettings::default(),
            |client, now| async move {
                script_notified_episode(&fake, notified_id, now);
                fake.state.lock().expect("lock").follow_up_airing = Some(match case {
                    "deleted" => build_deleted(now, None),
                    "deleted, old broadcast" => build_deleted(now, Some(now)),
                    _ => build_other_notified(now),
                });
                let tracker_run = run_tracker(&client, now).await?;
                ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
                ensure!(list_follow_up_targets(&fake) == [notified_id; 3], "{case}");
                Ok(())
            },
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn track_episode_workflow_work_deleted_during_follow_ups_ends() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();

    with_tracking_workers(
        fake.clone(),
        EpisodeTrackingSettings::default(),
        |client, now| async move {
            script_notified_episode(&fake, episode_id, now);
            fake.state
                .lock()
                .expect("lock")
                .airing_responses
                .push_back(None);
            let tracker_run = run_tracker(&client, now).await?;
            ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
            ensure!(list_follow_up_targets(&fake) == [episode_id]);
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn track_episode_workflow_next_episode_not_stored_at_air_time_is_retried()
-> anyhow::Result<()> {
    let notified_id = Uuid::now_v7();
    let next_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![1, 3])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let next_air = now + DAY * 3;
        let build_not_stored = |expected_air_at, checked_at| EpisodeAiring {
            episode_id: None,
            aired_at: None,
            expected_air_at,
            has_broadcast_advanced: expected_air_at.is_none(),
            ..build_airing(next_id, next_air, checked_at, now)
        };
        script_notified_episode(&fake, notified_id, now);
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.airing_responses.extend([
                Some(build_not_stored(Some(next_air), now + DAY * 2)),
                Some(build_not_stored(None, next_air)),
                Some(build_not_stored(None, next_air + HOUR * 2)),
                Some(build_airing(
                    next_id,
                    next_air,
                    next_air + HOUR * 4,
                    next_air + HOUR * 3,
                )),
            ]);
            guard.follow_up_airing = Some(EpisodeAiring {
                has_aired_notification: true,
                ..build_airing(next_id, next_air, next_air + DAY, next_air + HOUR * 3)
            });
        }
        let tracker_run = run_tracker(&client, now).await?;
        ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
        ensure!(fake.snapshot_marked() == [notified_id, next_id]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_record_changed_during_retry_wait_is_followed() -> anyhow::Result<()>
{
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let air_time = now - HOUR;
        let after_wait = now + HOUR * 2;
        let moved_air = after_wait + HOUR;
        let on_wake = build_airing(episode_id, air_time, now, air_time - HOUR);
        let notified = EpisodeAiring {
            has_aired_notification: true,
            ..build_airing(episode_id, air_time, after_wait, now)
        };
        for (checks_after_wait, expected_outcome) in [
            (vec![Some(notified)], TrackEpisodeOutcome::AlreadyNotified),
            (vec![None], TrackEpisodeOutcome::AnimeNotFound),
            (
                vec![Some(build_airing(
                    episode_id,
                    after_wait + DAY * 30,
                    after_wait,
                    now,
                ))],
                TrackEpisodeOutcome::MovedBeyondWindow,
            ),
            (
                vec![
                    Some(build_airing(episode_id, moved_air, after_wait, now)),
                    Some(build_airing(episode_id, moved_air, moved_air, now)),
                    Some(build_airing(
                        episode_id,
                        moved_air,
                        moved_air + HOUR * 2,
                        moved_air + HOUR,
                    )),
                ],
                TrackEpisodeOutcome::Aired,
            ),
        ] {
            {
                let mut guard = fake.state.lock().expect("lock");
                guard.airing_responses.push_back(Some(on_wake));
                guard.airing_responses.extend(checks_after_wait);
            }
            let tracker_run = run_tracker(&client, air_time).await?;
            ensure!(tracker_run.outcome == expected_outcome);
            ensure!(fake.state.lock().expect("lock").airing_responses.is_empty());
        }
        ensure!(fake.snapshot_marked() == [episode_id]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_hours_long_outage_still_notifies() -> anyhow::Result<()> {
    let episode_id = Uuid::now_v7();
    let fake = FakeTrackingPorts::default();
    let settings = EpisodeTrackingSettings::new().try_with_follow_up_days(vec![])?;

    with_tracking_workers(fake.clone(), settings, |client, now| async move {
        let air_time = now - HOUR;
        {
            let mut guard = fake.state.lock().expect("lock");
            // At one attempt every five minutes, 40 failures outlast three hours.
            guard.failing_airing_reads = 40;
            guard.airing_responses.extend([
                Some(build_airing(episode_id, air_time, now, air_time - HOUR)),
                Some(build_airing(
                    episode_id,
                    air_time,
                    now + HOUR * 2,
                    now + HOUR,
                )),
            ]);
        }
        let tracker_run = run_tracker(&client, air_time).await?;
        ensure!(tracker_run.outcome == TrackEpisodeOutcome::Aired);
        ensure!(fake.snapshot_marked() == [episode_id]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_failing_workflow_task_is_counted_on_tracking_queue()
-> anyhow::Result<()> {
    let meter = Arc::new(RecordingCoreMeter::default());
    let shared_meter = Arc::clone(&meter);

    with_tracking_workers_and_meter(
        FakeTrackingPorts::default(),
        EpisodeTrackingSettings::default(),
        Some(Arc::clone(&meter)),
        |client, _now| async move {
            let handle = client
                .start_workflow(
                    UntypedWorkflow::new("TrackEpisodeWorkflow"),
                    RawValue::default(),
                    WorkflowStartOptions::new(EPISODE_TRACKING_TASK_QUEUE, "x02-bad-input").build(),
                )
                .await?;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
            while shared_meter.sum_counter(
                "temporal_workflow_task_execution_failed",
                EPISODE_TRACKING_TASK_QUEUE,
                "TrackEpisodeWorkflow",
            ) == 0
            {
                ensure!(
                    tokio::time::Instant::now() < deadline,
                    "no failed workflow task was counted: {:?}",
                    shared_meter.records.lock().expect("lock")
                );
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            handle
                .terminate(WorkflowTerminateOptions::default())
                .await?;
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn track_episode_workflow_cancelled_while_waiting_ends_cancelled() -> anyhow::Result<()> {
    let environment = start_local_environment(None).await?;
    let client = environment.client().clone();
    let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;
    let config = UpdateServiceWorkerConfig {
        deployment_version: WorkerDeploymentVersion::builder()
            .deployment_name("update-service".to_owned())
            .build_id("episode-tracking-cancel-test".to_owned())
            .build(),
        versioning_behavior: None,
        graceful_shutdown_period: None,
        ports: UpdateServicePorts::noop(),
        refresh_settings: RefreshSettings::default(),
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };
    let mut worker = Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(WorkerQueueSpec::EpisodeTracking, &config)?,
    )?;
    let stop_worker = worker.shutdown_handle();
    let cancel_check = async {
        let handle = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: Uuid::now_v7(),
                    episode_number: 1,
                    expected_air_at: SystemTime::now() + DAY,
                },
                WorkflowStartOptions::new(EPISODE_TRACKING_TASK_QUEUE, "cancelled-tracker").build(),
            )
            .await?;
        handle.cancel(WorkflowCancelOptions::default()).await?;
        let cancel_error = handle
            .get_result(WorkflowGetResultOptions::default())
            .await
            .expect_err("a cancelled tracker has no outcome");
        ensure!(format!("{cancel_error:?}").contains("Cancelled"));
        Ok::<(), anyhow::Error>(())
    };
    let (worker_outcome, cancel_outcome) = tokio::join!(worker.run(), async {
        let cancel_outcome = cancel_check.await;
        stop_worker();
        cancel_outcome
    });
    worker_outcome?;
    cancel_outcome?;
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn track_episode_workflow_saved_history_replays_on_current_code() -> anyhow::Result<()> {
    let saved_history = WorkflowHistory::from_json(include_bytes!("histories/track_episode.json"))?;
    let replayer = WorkflowReplayer::new(
        WorkflowReplayerOptions::new()
            .register_workflow::<TrackEpisodeWorkflow>()?
            .build(),
    )?;

    replayer.replay_workflow(saved_history).await?;
    Ok(())
}
