//! Unit and local-server integration tests for entity refresh workflows, activities, and ports.

#![expect(
    clippy::expect_used,
    clippy::struct_excessive_bools,
    reason = "integration tests unwrap setup locks and mock state flags"
)]

mod support;

use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::error::Error as _;
use std::future::Future;
use std::num::{NonZeroU32, NonZeroUsize};
use std::str::FromStr as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::ensure;
use echora_domain::{
    EntityType, MAX_ON_DEMAND_REFRESH_AGE_YEARS, MAX_PAGE_SIZE, PageKey, Provider,
};
use futures::future::{BoxFuture, join_all};
use support::ensure_tracing_enabled;
use temporal_workflows::testing::start_local_environment_with_dynamic_config;
use temporal_workflows::{
    BULK_CAPACITY_CHECK_INTERVAL, BudgetedPage, BulkRefreshSettings, CatalogueDataPort,
    CountBulkCapacityInput, CountedRuns, DEFAULT_ANIDB_DAILY_BUDGET,
    DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS, DEFAULT_MAX_PENDING_BULK_REFRESHES,
    DEFAULT_ON_DEMAND_REFRESH_AGE_YEARS, DEFAULT_SWEEP_PAGE_SIZE, DueCursor, DueEntitiesRequest,
    DueEntity, EPISODE_TRACKING_TASK_QUEUE, EntityFetchTarget, EntityPageSummary, EpisodeAiring,
    EpisodeTrackingSettings, FetchBudgetedPagesInput, FetchBudgetedPagesWorkflow,
    FetchRequestedUpdate, MAX_ABORTED_RETRIES_PER_ATTEMPT, MAX_PAGE_RETRY_BACKOFF_HOURS,
    MergeAttemptOutcome, MergeEntityOutput, PAGE_FETCH_PROVIDERS, PageFetchResult, PortError,
    ProviderActivities, RecordRefreshInput, RefreshAnimeOutcome, RefreshAnimeWorkflow,
    RefreshCharacterWorkflow, RefreshEntityInput, RefreshEntityOutcome, RefreshEpisodeWorkflow,
    RefreshOutcome, RefreshPageInput, RefreshPageOutput, RefreshSettings, RefreshState,
    RefreshTarget, RefreshTrigger, RequestedMergesOutcome, RequestedMergesWorkflow,
    SWEEP_ENTITY_TYPE_ORDER, SignalRequestedMergesInput, StartDueRefreshesInput,
    StartEntityWorkflowsInput, SweepCatalogueInput, SweepCatalogueOutcome, SweepCatalogueWorkflow,
    TrackEpisodeInput, TrackEpisodeWorkflow, UPDATE_SERVICE_TASK_QUEUE, UpcomingEpisode,
    UpdateServiceActivities, UpdateServicePorts, UpdateServiceWorkerConfig, WorkerQueueSpec,
    WorkflowStarterPort, WriteSynopsisWorkflow, build_budgeted_fetch_workflow_id, build_priority,
    build_refresh_anime_workflow_id, build_refresh_character_workflow_id,
    build_refresh_entity_workflow_id, build_refresh_episode_workflow_id,
    build_running_refreshes_query, build_update_service_worker_options, build_worker_options,
    build_write_synopsis_workflow_id, compute_page_backoff_seconds, compute_refresh_after,
    encode_workflow_input, find_next_sweep_input, find_providers_without_page_fetcher,
    has_page_fetcher, has_recent_missing_answer, is_page_due, matches_fetch_request,
    merge_priority, resolve_provider_worker_policy, select_due_budgeted_pages,
    select_pages_to_refresh,
};
use temporalio_client::tonic::Request;
use temporalio_client::{
    Client, NamespacedClient as _, WorkflowCancelOptions, WorkflowDescribeOptions,
    WorkflowExecuteUpdateOptions, WorkflowFetchHistoryOptions, WorkflowGetResultOptions,
    WorkflowIdConflictPolicy, WorkflowSignalOptions, WorkflowStartOptions,
    WorkflowUpdateWithStartOptions,
};
use temporalio_common::WorkflowDefinition as _;
use temporalio_common::data_converters::{
    GenericPayloadConverter as _, PayloadConverter, RawValue, SerializationContext,
    SerializationContextData, TemporalSerializable,
};
use temporalio_common::protos::temporal::api::common::v1::Payload;
use temporalio_common::protos::temporal::api::enums::v1::WorkflowExecutionStatus;
use temporalio_common::protos::temporal::api::history::v1::history_event;
use temporalio_common::protos::temporal::api::workflowservice::v1::SetWorkerDeploymentCurrentVersionRequest;
use temporalio_common::worker::{VersioningBehavior, WorkerDeploymentVersion};
use temporalio_sdk::Worker;
use temporalio_sdk::activities::ActivityError;
use temporalio_sdk::runtime::worker_tuner::{SlotSupplier, WorkerTuner};
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use temporalio_sdk::testing::{ActivityEnvironment, ActivityEnvironmentError};
use tokio::sync::{Notify, watch};
use uuid::Uuid;

const TEST_WAIT: Duration = Duration::from_secs(30);

const SECONDS_PER_DAY_U64: u64 = 86_400;

const SEVEN_DAYS_SECONDS: u64 = 7 * SECONDS_PER_DAY_U64;

#[derive(Default)]
struct FakeState {
    pages: RefreshState,
    is_entity_gone: bool,
    list_pages_fail: bool,
    aborted_remaining: usize,
    merge_fail_non_retryable: bool,
    synopsis_start_fail: bool,
    page_request_failures_left: usize,
    record_refresh_fail: bool,
    record_page_failure_fail: bool,
    has_changed_synopses: bool,
    created_episode_ids: Vec<Uuid>,
    updated_episode_ids: Vec<Uuid>,
    page_delays: BTreeMap<Provider, Duration>,
    page_errors: BTreeMap<Provider, PageErrorMode>,
    page_errors_once: BTreeMap<Provider, PageErrorMode>,
    page_changes: BTreeMap<Provider, bool>,
    page_reported_failed: BTreeMap<Provider, bool>,
    page_has_stored_responses: BTreeMap<Provider, bool>,
    page_started: BTreeMap<Provider, Arc<Notify>>,
    page_release: BTreeMap<Provider, Arc<Notify>>,
    merge_entered: Option<Arc<Notify>>,
    record_refresh_delay: Duration,
    record_refresh_entered: Option<Arc<Notify>>,
    synopsis_delay: Duration,
    synopsis_entered: Option<Arc<Notify>>,
    fetch_calls: Vec<(PageKey, Duration)>,
    recorded_page_failures: Vec<PageKey>,
    merge_calls: usize,
    merge_entity_types_seen: Vec<EntityType>,
    merge_versions_seen: Vec<i32>,
    started_batches: Vec<StartEntityWorkflowsInput>,
    recorded_outcomes: Vec<(EntityType, Uuid, RefreshOutcome, u64)>,
    recorded_refresh_versions: Vec<(Option<i64>, bool)>,
    due_entities: BTreeMap<EntityType, Vec<DueEntity>>,
    due_requests: Vec<DueEntitiesRequest>,
    list_due_entities_fail: bool,
    requested_merges: BTreeMap<EntityType, Vec<Uuid>>,
    requested_merge_limits: Vec<(EntityType, u32)>,
    running_refresh_counts: VecDeque<usize>,
    counted_triggers: Vec<RefreshTrigger>,
    list_delay: Duration,
}

#[derive(Clone, Copy)]
enum PageErrorMode {
    Transient,
    Blocked,
    NonRetryable,
}

#[derive(Clone, Default)]
struct FakePorts {
    state: Arc<Mutex<FakeState>>,
}

impl CatalogueDataPort for FakePorts {
    fn load_refresh_state(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>> {
        let guard = self.state.lock().expect("lock");
        if guard.list_pages_fail {
            return Box::pin(async {
                Err(PortError::non_retryable("load_refresh_state unavailable"))
            });
        }
        let output = (!guard.is_entity_gone).then(|| guard.pages.clone());
        Box::pin(async move { Ok(output) })
    }

    fn fetch_and_store_page(
        &self,
        page_key: PageKey,
        max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        let state = self.state.clone();
        Box::pin(async move {
            let (
                delay,
                error_mode,
                has_changed,
                has_failed,
                has_stored_responses,
                started_notify,
                release_notify,
            ) = {
                let mut guard = state.lock().expect("lock");
                guard.fetch_calls.push((page_key.clone(), max_age));
                let delay = guard
                    .page_delays
                    .get(&page_key.provider())
                    .copied()
                    .unwrap_or(Duration::ZERO);
                let error_mode = guard
                    .page_errors_once
                    .remove(&page_key.provider())
                    .or_else(|| guard.page_errors.get(&page_key.provider()).copied());
                let has_changed = guard
                    .page_changes
                    .get(&page_key.provider())
                    .copied()
                    .unwrap_or(true);
                let has_failed = guard
                    .page_reported_failed
                    .get(&page_key.provider())
                    .copied()
                    .unwrap_or(false);
                let has_stored_responses = guard
                    .page_has_stored_responses
                    .get(&page_key.provider())
                    .copied()
                    .unwrap_or(!has_failed);
                let started_notify = guard.page_started.get(&page_key.provider()).cloned();
                let release_notify = guard.page_release.get(&page_key.provider()).cloned();
                (
                    delay,
                    error_mode,
                    has_changed,
                    has_failed,
                    has_stored_responses,
                    started_notify,
                    release_notify,
                )
            };
            if let Some(notify) = started_notify {
                notify.notify_one();
            }
            if let Some(notify) = release_notify {
                notify.notified().await;
            }
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            match error_mode {
                Some(PageErrorMode::Transient) => {
                    Err(PortError::retryable("provider temporarily unavailable"))
                }
                Some(PageErrorMode::Blocked) => {
                    Err(PortError::provider_blocked("provider blocked IP"))
                }
                Some(PageErrorMode::NonRetryable) => {
                    Err(PortError::non_retryable("invalid page address"))
                }
                None => Ok(RefreshPageOutput {
                    page_key,
                    has_changed,
                    has_failed,
                    has_stored_responses,
                }),
            }
        })
    }

    fn record_page_failure(
        &self,
        page_key: PageKey,
        _failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        let should_fail = {
            let mut guard = self.state.lock().expect("lock");
            guard.recorded_page_failures.push(page_key);
            guard.record_page_failure_fail
        };
        Box::pin(async move {
            if should_fail {
                return Err(PortError::non_retryable("store_page failed"));
            }
            Ok(())
        })
    }

    fn merge_entity_attempt(
        &self,
        entity_type: EntityType,
        _entity_id: Uuid,
        merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>> {
        let mut guard = self.state.lock().expect("lock");
        guard.merge_calls += 1;
        guard.merge_entity_types_seen.push(entity_type);
        guard.merge_versions_seen.push(merge_version);
        if let Some(notify) = guard.merge_entered.as_ref() {
            notify.notify_one();
        }
        if guard.merge_fail_non_retryable {
            return Box::pin(async { Err(PortError::non_retryable("invalid entity_id in merge")) });
        }
        if guard.aborted_remaining > 0 {
            guard.aborted_remaining -= 1;
            return Box::pin(async {
                Ok(MergeAttemptOutcome::VersionConflict(
                    "concurrent save".to_owned(),
                ))
            });
        }
        let is_anime = entity_type == EntityType::Anime;
        let created_episode_ids = if is_anime {
            guard.created_episode_ids.clone()
        } else {
            Vec::new()
        };
        let updated_episode_ids = if is_anime {
            guard.updated_episode_ids.clone()
        } else {
            Vec::new()
        };
        let has_changed_synopses = is_anime && guard.has_changed_synopses;
        Box::pin(async move {
            Ok(MergeAttemptOutcome::Saved(MergeEntityOutput {
                has_changed: true,
                created_episode_ids,
                updated_episode_ids,
                has_changed_synopses,
            }))
        })
    }

    fn record_refresh(&self, input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>> {
        let state = self.state.clone();
        Box::pin(async move {
            let (delay, entered, should_fail) = {
                let mut guard = state.lock().expect("lock");
                guard
                    .recorded_refresh_versions
                    .push((input.loaded_version, input.has_nothing_to_merge));
                guard.recorded_outcomes.push((
                    input.entity_type,
                    input.entity_id,
                    input.outcome,
                    input.refresh_after.as_secs(),
                ));
                (
                    guard.record_refresh_delay,
                    guard.record_refresh_entered.take(),
                    guard.record_refresh_fail,
                )
            };
            if let Some(notify) = entered {
                notify.notify_one();
            }
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            if should_fail {
                return Err(PortError::non_retryable("missing entity in record_refresh"));
            }
            Ok(())
        })
    }

    fn list_due_entities(
        &self,
        request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>> {
        let mut guard = self.state.lock().expect("lock");
        guard.due_requests.push(request);
        if guard.list_due_entities_fail {
            return Box::pin(async { Err(PortError::non_retryable("invalid due query")) });
        }
        let due_entities = guard
            .due_entities
            .get(&request.entity_type)
            .cloned()
            .unwrap_or_default();
        let page_start = request.previous_page_cursor.map_or(0, |cursor| {
            due_entities
                .iter()
                .position(|due_entity| due_entity.entity_id == cursor.entity_id)
                .map_or(due_entities.len(), |cursor_index| cursor_index + 1)
        });
        let page_size = usize::try_from(request.page_size).expect("page size fits usize");
        let page: Vec<DueEntity> = due_entities
            .into_iter()
            .skip(page_start)
            .take(page_size)
            .collect();
        let list_delay = guard.list_delay;
        Box::pin(async move {
            tokio::time::sleep(list_delay).await;
            Ok(page)
        })
    }

    fn list_requested_merges(
        &self,
        entity_type: EntityType,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        let mut guard = self.state.lock().expect("lock");
        guard.requested_merge_limits.push((entity_type, limit));
        let entity_ids: Vec<Uuid> = guard
            .requested_merges
            .get(&entity_type)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .take(usize::try_from(limit).expect("limit fits usize"))
            .collect();
        let list_delay = guard.list_delay;
        Box::pin(async move {
            tokio::time::sleep(list_delay).await;
            Ok(entity_ids)
        })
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
        _window_days: u16,
        _retry_days: u16,
    ) -> BoxFuture<'_, Result<Vec<UpcomingEpisode>, PortError>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn get_episode_airing(
        &self,
        _anime_id: Uuid,
        _episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>> {
        Box::pin(async { Ok(None) })
    }

    fn mark_episode_aired(&self, _episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>> {
        Box::pin(async { Ok(false) })
    }
}

impl WorkflowStarterPort for FakePorts {
    fn start_entity_workflows(
        &self,
        input: StartEntityWorkflowsInput,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let state = self.state.clone();
        Box::pin(async move {
            let count = input.target_count();
            let (delay, entered, should_fail) = {
                let mut guard = state.lock().expect("lock");
                guard.started_batches.push(input.clone());
                if input.synopsis_anime_id.is_some() {
                    (
                        guard.synopsis_delay,
                        guard.synopsis_entered.take(),
                        guard.synopsis_start_fail,
                    )
                } else {
                    let is_refused =
                        guard.page_request_failures_left > 0 && !input.page_requests.is_empty();
                    if is_refused {
                        guard.page_request_failures_left -= 1;
                    }
                    (Duration::ZERO, None, is_refused)
                }
            };
            if let Some(notify) = entered {
                notify.notify_one();
            }
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            if should_fail {
                return Err(PortError::non_retryable("workflow start failed"));
            }
            Ok(count)
        })
    }

    fn count_open_bulk_runs(
        &self,
        trigger: RefreshTrigger,
        counted_runs: CountedRuns,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let mut guard = self.state.lock().expect("lock");
        let running_count = match counted_runs {
            CountedRuns::Refreshes => {
                guard.counted_triggers.push(trigger);
                guard.running_refresh_counts.pop_front().unwrap_or(0)
            }
            CountedRuns::AgentRuns => 0,
        };
        Box::pin(async move { Ok(running_count) })
    }
}

fn build_page_summary(
    provider: Provider,
    address: &str,
    is_partial_source: bool,
    fetched_at_epoch_seconds: Option<i64>,
) -> EntityPageSummary {
    EntityPageSummary {
        page_key: PageKey::new(provider, EntityType::Anime, address).expect("valid page key"),
        is_partial_source,
        fetched_at_epoch_seconds,
        is_dead: false,
        fetch_failed_at_epoch_seconds: None,
        fetch_failures: 0,
        missing_last_at_epoch_seconds: None,
    }
}

fn build_deployment(build_id: &str) -> WorkerDeploymentVersion {
    WorkerDeploymentVersion::builder()
        .deployment_name("update-service".to_owned())
        .build_id(build_id.to_owned())
        .build()
}

fn fast_refresh_settings(merge_version: i32) -> RefreshSettings {
    RefreshSettings::default()
        .with_refresh_after_days(7)
        .with_merge_version(merge_version)
        .with_merge_first_wait_seconds(0)
        .with_merge_coalesce_wait_seconds(0)
}

fn encode_raw<T: TemporalSerializable + 'static>(client: &Client, input: &T) -> RawValue {
    encode_workflow_input(client.data_converter().payload_converter(), input)
        .expect("encode test workflow input")
}

fn build_raw_json_payload(json: &str) -> Payload {
    Payload {
        metadata: [("encoding".to_owned(), b"json/plain".to_vec())]
            .into_iter()
            .collect(),
        data: json.as_bytes().to_vec(),
        external_payloads: Vec::new(),
    }
}

fn build_raw_json(json: &str) -> RawValue {
    RawValue::new(vec![build_raw_json_payload(json)])
}

async fn run_with_workers<T, F, Fut>(
    build_id: &str,
    fake: FakePorts,
    refresh_settings: RefreshSettings,
    providers: &[Provider],
    provider_heartbeat: Option<Duration>,
    body: F,
) -> anyhow::Result<T>
where
    F: FnOnce(Client) -> Fut,
    Fut: Future<Output = anyhow::Result<T>>,
{
    run_with_bulk_workers(
        build_id,
        fake,
        refresh_settings,
        BulkWorkerSetup::default(),
        providers,
        provider_heartbeat,
        body,
    )
    .await
}

#[derive(Default)]
struct BulkWorkerSetup<'a> {
    bulk_refresh_settings: BulkRefreshSettings,
    dynamic_config_values: &'a [&'a str],
}

async fn run_with_bulk_workers<T, F, Fut>(
    build_id: &str,
    fake: FakePorts,
    refresh_settings: RefreshSettings,
    bulk_setup: BulkWorkerSetup<'_>,
    providers: &[Provider],
    provider_heartbeat: Option<Duration>,
    body: F,
) -> anyhow::Result<T>
where
    F: FnOnce(Client) -> Fut,
    Fut: Future<Output = anyhow::Result<T>>,
{
    ensure_tracing_enabled();
    let environment =
        start_local_environment_with_dynamic_config(None, bulk_setup.dynamic_config_values).await?;
    let client = environment.client().clone();
    let ports = UpdateServicePorts::new(fake.clone(), fake);
    let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;
    let deployment = build_deployment(build_id);

    let config = UpdateServiceWorkerConfig {
        deployment_version: deployment.clone(),
        versioning_behavior: None,
        graceful_shutdown_period: Some(Duration::from_secs(2)),
        ports: ports.clone(),
        refresh_settings,
        bulk_refresh_settings: bulk_setup.bulk_refresh_settings,
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };

    let mut workers = Vec::with_capacity(1 + providers.len());
    workers.push(Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(WorkerQueueSpec::UpdateService, &config)?,
    )?);
    for &provider in providers {
        let options = if let Some(interval) = provider_heartbeat {
            build_worker_options(
                WorkerQueueSpec::Provider(provider),
                deployment.clone(),
                None,
            )
            .graceful_shutdown_period(Duration::from_secs(2))
            .register_activities(
                ProviderActivities::new(ports.clone()).with_heartbeat_interval(interval),
            )
            .build()
        } else {
            build_update_service_worker_options(WorkerQueueSpec::Provider(provider), &config)?
        };
        workers.push(Worker::new(&runtime, client.clone(), options)?);
    }

    let (stop_tx, stop_rx) = watch::channel(false);
    let worker_runs = workers.into_iter().map(|worker| {
        let mut rx = stop_rx.clone();
        async move {
            worker
                .run_until(async move {
                    let _ = rx.wait_for(|stopping| *stopping).await;
                })
                .await
        }
    });

    let test_run = async {
        let output = body(client).await;
        stop_tx.send_replace(true);
        output
    };

    let (test_outcome, worker_results) = tokio::join!(test_run, join_all(worker_runs));
    for worker_result in worker_results {
        worker_result?;
    }
    let output = test_outcome?;
    environment.shutdown().await?;
    Ok(output)
}

#[test]
fn scheduling_helpers_compute_backoff_priority_and_parse_slugs() {
    assert_eq!(compute_page_backoff_seconds(0), 0);
    assert_eq!(compute_page_backoff_seconds(-2), 0);
    assert_eq!(compute_page_backoff_seconds(1), 2 * 3_600);
    assert_eq!(compute_page_backoff_seconds(2), 4 * 3_600);
    assert_eq!(
        compute_page_backoff_seconds(20),
        MAX_PAGE_RETRY_BACKOFF_HOURS * 3_600
    );

    assert_eq!(merge_priority(None, None), None);
    assert_eq!(merge_priority(None, NonZeroU32::new(2)), NonZeroU32::new(2));
    assert_eq!(merge_priority(NonZeroU32::new(2), None), NonZeroU32::new(2));
    assert_eq!(
        merge_priority(NonZeroU32::new(3), NonZeroU32::new(1)),
        NonZeroU32::new(1)
    );
    assert_eq!(
        merge_priority(NonZeroU32::new(1), NonZeroU32::new(3)),
        NonZeroU32::new(1)
    );

    let remerge_priority = build_priority(None, RefreshTrigger::Remerge);
    assert_eq!(remerge_priority.priority_key, Some(4));
    assert_eq!(remerge_priority.fairness_key.as_deref(), Some("remerge"));
    assert_eq!(remerge_priority.fairness_weight, None);

    for provider in Provider::ALL {
        assert_eq!(Provider::from_str(provider.as_str()).ok(), Some(provider));
        assert_eq!(
            Provider::try_from(provider.as_str().to_owned()).ok(),
            Some(provider)
        );
        assert_eq!(<&'static str>::from(provider), provider.as_str());
    }
    assert!(Provider::from_str("unknown").is_err());

    for entity_type in EntityType::ALL {
        assert_eq!(
            EntityType::from_str(entity_type.as_str()).ok(),
            Some(entity_type)
        );
        assert_eq!(
            EntityType::try_from(entity_type.as_str().to_owned()).ok(),
            Some(entity_type)
        );
        assert_eq!(<&'static str>::from(entity_type), entity_type.as_str());
    }
    assert!(EntityType::from_str("unknown").is_err());

    for trigger in RefreshTrigger::ALL {
        assert_eq!(
            RefreshTrigger::from_str(trigger.as_str()).ok(),
            Some(trigger)
        );
        assert_eq!(
            RefreshTrigger::try_from(trigger.as_str().to_owned()).ok(),
            Some(trigger)
        );
        assert_eq!(<&'static str>::from(trigger), trigger.as_str());
        assert!((1..=4).contains(&trigger.default_priority_key()));
    }
    let bad_trigger = RefreshTrigger::from_str("manual").expect_err("unknown trigger");
    assert_eq!(bad_trigger.input(), "manual");
    assert_eq!(
        bad_trigger.to_string(),
        "unknown refresh trigger: \"manual\"; expected user, episode, review, fanout, sweep, seed, or remerge"
    );
    assert!(format!("{bad_trigger:?}").contains("manual"));
    assert_eq!(
        RefreshTrigger::User.child_fanout_trigger(),
        RefreshTrigger::Fanout
    );
    assert_eq!(
        RefreshTrigger::User.child_fanout_priority(NonZeroU32::new(1)),
        None
    );
    assert_eq!(
        RefreshTrigger::Seed.child_fanout_trigger(),
        RefreshTrigger::Seed
    );
    assert_eq!(
        RefreshTrigger::Seed.child_fanout_priority(NonZeroU32::new(3)),
        NonZeroU32::new(3)
    );
}

#[test]
fn child_fanout_priority_caps_escalated_bulk_triggers() {
    // Escalating a bulk or lower-priority parent to P1 never leaks P1 into child fan-out.
    for (trigger, escalated_priority, expected_priority) in [
        (RefreshTrigger::User, NonZeroU32::new(1), None),
        (
            RefreshTrigger::Episode,
            NonZeroU32::new(1),
            NonZeroU32::new(2),
        ),
        (
            RefreshTrigger::Review,
            NonZeroU32::new(1),
            NonZeroU32::new(2),
        ),
        (
            RefreshTrigger::Fanout,
            NonZeroU32::new(1),
            NonZeroU32::new(3),
        ),
        (
            RefreshTrigger::Sweep,
            NonZeroU32::new(1),
            NonZeroU32::new(3),
        ),
        (RefreshTrigger::Seed, NonZeroU32::new(1), NonZeroU32::new(3)),
        (
            RefreshTrigger::Remerge,
            NonZeroU32::new(1),
            NonZeroU32::new(4),
        ),
        (
            RefreshTrigger::Sweep,
            NonZeroU32::new(4),
            NonZeroU32::new(4),
        ),
        (RefreshTrigger::Sweep, None, None),
    ] {
        assert_eq!(
            trigger.child_fanout_priority(escalated_priority),
            expected_priority,
            "child_fanout_priority({trigger:?}, {escalated_priority:?})"
        );
    }
}

#[test]
fn priority_ordering_and_fairness_weights_match_trigger_tiers() {
    // Priority ordering: User < Episode == Review < Fanout == Sweep == Seed < Remerge.
    assert!(
        build_priority(None, RefreshTrigger::User).priority_key
            < build_priority(None, RefreshTrigger::Episode).priority_key
    );
    assert_eq!(
        build_priority(None, RefreshTrigger::Episode).priority_key,
        build_priority(None, RefreshTrigger::Review).priority_key
    );
    assert!(
        build_priority(None, RefreshTrigger::Review).priority_key
            < build_priority(None, RefreshTrigger::Sweep).priority_key
    );
    assert!(
        build_priority(None, RefreshTrigger::Sweep).priority_key
            < build_priority(None, RefreshTrigger::Remerge).priority_key
    );
    for trigger in RefreshTrigger::ALL {
        let built_priority = build_priority(None, trigger);
        assert_eq!(
            built_priority.fairness_key.as_deref(),
            Some(trigger.as_str())
        );
        if built_priority.priority_key == Some(3) {
            assert_eq!(built_priority.fairness_weight, Some(1.0));
        } else {
            assert_eq!(built_priority.fairness_weight, None);
        }
    }
}

#[test]
fn provider_worker_policies_wire_fallback_rps_and_activity_slot_caps() {
    let worker_config = UpdateServiceWorkerConfig {
        deployment_version: build_deployment("policy"),
        versioning_behavior: None,
        graceful_shutdown_period: None,
        ports: UpdateServicePorts::noop(),
        refresh_settings: RefreshSettings::default(),
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };
    let update_worker_options =
        build_update_service_worker_options(WorkerQueueSpec::UpdateService, &worker_config)
            .expect("update-service worker options");
    assert!(
        update_worker_options
            .max_task_queue_activities_per_second
            .is_none()
    );

    for provider in Provider::ALL {
        let policy = resolve_provider_worker_policy(provider, DEFAULT_ANIDB_DAILY_BUDGET);
        assert!(policy.queue_rps_limit.is_finite() && policy.queue_rps_limit > 0.0);
        assert_ne!(policy.rate_limit_reason, "");
    }
    let doubled_anidb_policy = resolve_provider_worker_policy(
        Provider::AniDb,
        NonZeroU32::new(400).expect("non-zero budget"),
    );
    let default_anidb_policy =
        resolve_provider_worker_policy(Provider::AniDb, DEFAULT_ANIDB_DAILY_BUDGET);
    assert!(
        (doubled_anidb_policy.queue_rps_limit - 2.0 * default_anidb_policy.queue_rps_limit).abs()
            < 1e-12
    );
    assert_eq!(
        default_anidb_policy.max_concurrent_activities,
        NonZeroUsize::new(1)
    );

    for provider in PAGE_FETCH_PROVIDERS {
        let expected_policy = resolve_provider_worker_policy(provider, DEFAULT_ANIDB_DAILY_BUDGET);
        let provider_worker_options = build_update_service_worker_options(
            WorkerQueueSpec::Provider(provider),
            &worker_config,
        )
        .expect("provider worker options");
        assert_eq!(
            provider_worker_options.max_task_queue_activities_per_second,
            Some(expected_policy.queue_rps_limit)
        );
        let WorkerTuner::TunerHolder(tuner_holder) = provider_worker_options.tuner else {
            panic!("expected TunerHolder for {provider:?}");
        };
        let expected_slots = expected_policy
            .max_concurrent_activities
            .map_or(100, NonZeroUsize::get);
        assert!(
            matches!(
                tuner_holder.activity_task_slot_supplier,
                SlotSupplier::FixedSize(slot_supplier) if slot_supplier.num_slots == expected_slots
            ),
            "unexpected activity slot supplier for {provider:?}: {:?}",
            tuner_holder.activity_task_slot_supplier
        );
    }
    for capped_provider in [Provider::Mal, Provider::AnimePlanet, Provider::AniSearch] {
        assert_eq!(
            resolve_provider_worker_policy(capped_provider, DEFAULT_ANIDB_DAILY_BUDGET)
                .max_concurrent_activities,
            Some(DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS)
        );
    }
}

#[test]
fn provider_worker_policies_pin_exact_rps_and_concurrency_caps() {
    let custom_budget = NonZeroU32::new(180).expect("non-zero budget");
    let expected_policies = [
        (
            Provider::AniDb,
            200.0 / 86_400.0,
            "AniDB daily budget: 200 requests/day",
            NonZeroUsize::new(1),
        ),
        (
            Provider::Mal,
            0.08,
            "MAL: 1 req / 3s across ~4 requests per page",
            NonZeroUsize::new(2),
        ),
        (
            Provider::AniSearch,
            0.08,
            "aniSearch: 1 req / 3s across ~4 requests per page",
            NonZeroUsize::new(2),
        ),
        (
            Provider::AnimePlanet,
            0.33,
            "Anime-Planet: 1 req / 1.5s across ~2 requests per page",
            NonZeroUsize::new(2),
        ),
        (
            Provider::AniList,
            0.50,
            "AniList: GraphQL pacing below 90 req/min limit",
            None,
        ),
        (
            Provider::Kitsu,
            0.50,
            "Kitsu: REST API with ~7 concurrent sub-requests per page",
            None,
        ),
        (
            Provider::AnimeSchedule,
            1.0,
            "AnimeSchedule: REST API pacing",
            None,
        ),
        (
            Provider::Syoboi,
            1.0,
            "Syoboi: XML API pacing (2 requests per page)",
            None,
        ),
        (Provider::Ann, 1.0, "Default provider pacing", None),
        (Provider::LiveChart, 1.0, "Default provider pacing", None),
        (Provider::Simkl, 1.0, "Default provider pacing", None),
        (
            Provider::AnimeCountdown,
            1.0,
            "Default provider pacing",
            None,
        ),
    ];
    assert_eq!(expected_policies.len(), Provider::ALL.len());

    for (provider, expected_rps, expected_reason, expected_slots) in expected_policies {
        let default_policy = resolve_provider_worker_policy(provider, DEFAULT_ANIDB_DAILY_BUDGET);
        assert!(
            (default_policy.queue_rps_limit - expected_rps).abs() < 1e-12,
            "unexpected default RPS for {provider:?}: got {}, expected {expected_rps}",
            default_policy.queue_rps_limit
        );
        assert_eq!(default_policy.rate_limit_reason, expected_reason);
        assert_eq!(default_policy.max_concurrent_activities, expected_slots);

        let custom_policy = resolve_provider_worker_policy(provider, custom_budget);
        if provider == Provider::AniDb {
            assert!((custom_policy.queue_rps_limit - 180.0 / 86_400.0).abs() < 1e-12);
            assert_eq!(
                custom_policy.rate_limit_reason,
                "AniDB daily budget: 180 requests/day"
            );
        } else {
            assert_eq!(custom_policy, default_policy);
        }
    }
}

#[test]
fn refresh_settings_fetcher_matrix_and_strict_serde_reject_invalid_values() {
    assert_eq!(RefreshSettings::new(), RefreshSettings::default());
    let err_days = RefreshSettings::new()
        .try_with_refresh_after_days(0)
        .expect_err("zero refresh_after_days rejected");
    assert_eq!(err_days.setting(), "refresh_after_days");
    assert_eq!(err_days.value(), 0);
    let err_settings = RefreshSettings::default()
        .try_with_merge_version(0)
        .expect_err("zero merge_version rejected");
    assert_eq!(err_settings.setting(), "merge_version");
    assert_eq!(err_settings.value(), 0);
    assert_eq!(
        err_settings,
        RefreshSettings::new()
            .try_with_merge_version(0)
            .expect_err("same invalid merge_version")
    );
    assert_ne!(err_days, err_settings);
    assert!(err_settings.to_string().contains("merge_version"));
    assert!(format!("{err_settings:?}").contains("InvalidRefreshSettingsError"));

    assert_eq!(WriteSynopsisWorkflow.name(), "WriteSynopsisWorkflow");
    assert_eq!(
        build_refresh_entity_workflow_id(EntityType::Episode, Uuid::nil()),
        build_refresh_episode_workflow_id(Uuid::nil())
    );
    assert!(has_page_fetcher(Provider::Mal, EntityType::Episode));
    assert!(has_page_fetcher(Provider::Kitsu, EntityType::Episode));
    assert!(!has_page_fetcher(Provider::AniDb, EntityType::Episode));
    assert!(has_page_fetcher(Provider::AniDb, EntityType::Character));
    assert!(!has_page_fetcher(Provider::Syoboi, EntityType::Character));
    assert!(has_page_fetcher(Provider::Syoboi, EntityType::Anime));
    assert!(!has_page_fetcher(Provider::Ann, EntityType::Anime));

    let converter = PayloadConverter::serde_json();
    let ser_ctx = SerializationContext::new(&SerializationContextData::None, &converter);
    assert!(
        converter
            .from_payload::<FetchRequestedUpdate>(
                &ser_ctx,
                build_raw_json_payload(r#"{"max_age_seconds":-1}"#),
            )
            .is_err()
    );
    assert!(
        converter
            .from_payload::<FetchRequestedUpdate>(
                &ser_ctx,
                build_raw_json_payload(r#"{"max_age":{"secs":0,"nanos":0}}"#),
            )
            .is_err()
    );
    assert!(
        converter
            .from_payload::<RefreshEntityInput>(
                &ser_ctx,
                build_raw_json_payload(
                    r#"{"entity_id":"00000000-0000-0000-0000-000000000000","extra":true}"#,
                ),
            )
            .is_err()
    );
}

#[test]
fn scheduling_helpers_format_errors_worker_options_and_workflow_ids() {
    let err_with_source =
        PortError::retryable("boom").with_source(std::io::Error::other("io failure"));
    assert!(err_with_source.source().is_some());
    assert!(format!("{err_with_source:?}").contains("has_source: true"));
    let invalid_key_error =
        PortError::from(Provider::from_str("bad").expect_err("invalid provider"));
    assert!(invalid_key_error.is_non_retryable());
    assert!(invalid_key_error.source().is_some());
    assert!(
        invalid_key_error
            .to_string()
            .starts_with("invalid page key: unknown provider")
    );
    assert_eq!(format!("{}", EntityType::Anime), "anime");
    assert_eq!(format!("{}", RefreshTrigger::User), "user");
    assert!(
        format!(
            "{}",
            Provider::from_str("bad").expect_err("invalid provider")
        )
        .contains("unknown provider")
    );
    let noop_ports = UpdateServicePorts::noop();
    assert!(format!("{noop_ports:?}").contains("UpdateServicePorts"));
    let agent_config = UpdateServiceWorkerConfig {
        deployment_version: build_deployment("agent"),
        versioning_behavior: None,
        graceful_shutdown_period: None,
        ports: noop_ports,
        refresh_settings: RefreshSettings::default(),
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };
    let agent_opts =
        build_update_service_worker_options(WorkerQueueSpec::AgentService, &agent_config)
            .expect("agent worker options");
    assert_eq!(agent_opts.task_queue, "agent-service");
    assert!(agent_opts.max_task_queue_activities_per_second.is_none());

    let sample_id = Uuid::nil();
    assert_eq!(
        build_refresh_anime_workflow_id(sample_id),
        "refresh-anime-00000000-0000-0000-0000-000000000000"
    );
    assert_eq!(
        build_refresh_episode_workflow_id(sample_id),
        "refresh-episode-00000000-0000-0000-0000-000000000000"
    );
    assert_eq!(
        build_refresh_character_workflow_id(sample_id),
        "refresh-character-00000000-0000-0000-0000-000000000000"
    );
    assert_eq!(
        build_write_synopsis_workflow_id(sample_id),
        "synopsis-anime-00000000-0000-0000-0000-000000000000"
    );
}

#[test]
fn scheduling_helpers_select_due_and_requested_pages() {
    let now = 1_700_000_000_i64;
    let partial = build_page_summary(Provider::Kitsu, "1", true, None);
    assert!(!is_page_due(&partial, now, 7));
    assert!(!matches_fetch_request(
        &partial,
        &FetchRequestedUpdate::default(),
        now
    ));

    let dead = EntityPageSummary {
        is_partial_source: false,
        is_dead: true,
        ..partial.clone()
    };
    assert!(!is_page_due(&dead, now, 7));

    let in_backoff = EntityPageSummary {
        is_dead: false,
        fetch_failed_at_epoch_seconds: Some(now - 60),
        fetch_failures: 1,
        ..dead.clone()
    };
    assert!(!is_page_due(&in_backoff, now, 7));

    let past_backoff = EntityPageSummary {
        fetch_failed_at_epoch_seconds: Some(now - 10_000),
        fetch_failures: 1,
        ..in_backoff
    };
    assert!(is_page_due(&past_backoff, now, 7));

    let fresh = EntityPageSummary {
        fetched_at_epoch_seconds: Some(now - 100),
        fetch_failed_at_epoch_seconds: None,
        fetch_failures: 0,
        ..past_backoff
    };
    assert!(!is_page_due(&fresh, now, 7));
    assert!(matches_fetch_request(
        &fresh,
        &FetchRequestedUpdate {
            providers: vec![Provider::Kitsu],
            max_age: Duration::ZERO,
            priority: NonZeroU32::new(1),
        },
        now
    ));
    assert!(!matches_fetch_request(
        &fresh,
        &FetchRequestedUpdate {
            providers: vec![Provider::Mal],
            max_age: Duration::ZERO,
            priority: NonZeroU32::new(1),
        },
        now
    ));
    assert!(!matches_fetch_request(
        &fresh,
        &FetchRequestedUpdate {
            providers: Vec::new(),
            max_age: Duration::from_secs(500),
            priority: NonZeroU32::new(1),
        },
        now
    ));

    let selected = select_pages_to_refresh(
        &[
            fresh,
            build_page_summary(Provider::Mal, "9", false, None),
            build_page_summary(Provider::Ann, "10", false, None),
            build_page_summary(Provider::AniDb, "11", false, None),
        ],
        now,
        &RefreshSettings::default(),
        &[
            FetchRequestedUpdate {
                providers: vec![Provider::Kitsu],
                max_age: Duration::from_secs(50),
                priority: NonZeroU32::new(3),
            },
            FetchRequestedUpdate {
                providers: vec![Provider::Kitsu, Provider::Ann, Provider::AniDb],
                max_age: Duration::ZERO,
                priority: NonZeroU32::new(1),
            },
        ],
        true,
    );
    assert_eq!(selected.len(), 2);
    assert!(selected.iter().all(|page_input| {
        page_input.page_key.provider() != Provider::Ann
            && page_input.page_key.provider() != Provider::AniDb
    }));
    assert!(matches_fetch_request(
        &build_page_summary(Provider::Mal, "9", false, None),
        &FetchRequestedUpdate {
            providers: vec![Provider::Mal],
            max_age: Duration::from_secs(60),
            priority: None,
        },
        now
    ));
}

#[test]
fn select_pages_to_refresh_request_naming_no_provider_takes_every_fetchable_page() {
    let now = 1_700_000_000_i64;
    let pages: Vec<EntityPageSummary> = Provider::ALL
        .into_iter()
        .map(|provider| {
            let address = if provider == Provider::AnimePlanet {
                "one-piece"
            } else {
                "21"
            };
            EntityPageSummary {
                fetched_at_epoch_seconds: Some(now - 60),
                ..build_page_summary(provider, address, false, None)
            }
        })
        .collect();

    let mut selected_providers: Vec<Provider> = select_pages_to_refresh(
        &pages,
        now,
        &RefreshSettings::default(),
        &[FetchRequestedUpdate::default()],
        false,
    )
    .into_iter()
    .map(|page_input| page_input.page_key.provider())
    .collect();
    selected_providers.sort_unstable();

    // AniDB has a page fetcher too, but its daily budget leaves it to its own fetcher.
    let mut expected_providers: Vec<Provider> = Provider::ALL
        .into_iter()
        .filter(|&provider| {
            has_page_fetcher(provider, EntityType::Anime) && provider != Provider::AniDb
        })
        .collect();
    expected_providers.sort_unstable();
    assert_eq!(selected_providers, expected_providers);
}

#[tokio::test]
async fn refresh_page_transient_error_returns_retryable_failure() {
    let fake = FakePorts::default();
    fake.state
        .lock()
        .expect("lock")
        .page_errors
        .insert(Provider::Mal, PageErrorMode::Transient);
    let ports = UpdateServicePorts::new(fake.clone(), fake);
    let env = ActivityEnvironment::builder()
        .register_activities(ProviderActivities::new(ports))
        .build();
    let error = env
        .run(
            ProviderActivities::refresh_page,
            RefreshPageInput {
                page_key: PageKey::new(Provider::Mal, EntityType::Anime, "21")
                    .expect("valid page key"),
                max_age: Duration::ZERO,
            },
        )
        .await
        .expect_err("transient error must return retryable failure");
    assert!(matches!(
        error,
        ActivityEnvironmentError::Activity(ActivityError::Application(ref failure))
            if !failure.is_non_retryable()
    ));
}

#[tokio::test]
async fn refresh_page_provider_blocked_returns_non_retryable_failure() {
    let fake = FakePorts::default();
    fake.state
        .lock()
        .expect("lock")
        .page_errors
        .insert(Provider::AniSearch, PageErrorMode::Blocked);
    let ports = UpdateServicePorts::new(fake.clone(), fake);
    let env = ActivityEnvironment::builder()
        .register_activities(ProviderActivities::new(ports))
        .build();
    let error = env
        .run(
            ProviderActivities::refresh_page,
            RefreshPageInput {
                page_key: PageKey::new(Provider::AniSearch, EntityType::Anime, "100")
                    .expect("valid page key"),
                max_age: Duration::ZERO,
            },
        )
        .await
        .expect_err("blocked provider must fail non-retryably on attempt 1");
    assert!(matches!(
        error,
        ActivityEnvironmentError::Activity(ActivityError::Application(ref failure))
            if failure.is_non_retryable()
    ));
}

#[tokio::test]
async fn refresh_page_permanent_error_returns_non_retryable_failure() {
    let fake = FakePorts::default();
    fake.state
        .lock()
        .expect("lock")
        .page_errors
        .insert(Provider::AniList, PageErrorMode::NonRetryable);
    let ports = UpdateServicePorts::new(fake.clone(), fake);
    let env = ActivityEnvironment::builder()
        .register_activities(ProviderActivities::new(ports))
        .build();
    let error = env
        .run(
            ProviderActivities::refresh_page,
            RefreshPageInput {
                page_key: PageKey::new(Provider::AniList, EntityType::Anime, "1")
                    .expect("valid page key"),
                max_age: Duration::ZERO,
            },
        )
        .await
        .expect_err("permanent error must surface as non-retryable");
    assert!(matches!(
        error,
        ActivityEnvironmentError::Activity(ActivityError::Application(ref failure))
            if failure.is_non_retryable()
    ));
}

#[tokio::test]
async fn refresh_page_emits_heartbeats_and_cancels_cleanly() {
    let fake = FakePorts::default();
    fake.state
        .lock()
        .expect("lock")
        .page_delays
        .insert(Provider::Mal, Duration::from_secs(10));
    let ports = UpdateServicePorts::new(fake.clone(), fake);

    let heartbeats = Arc::new(Mutex::new(Vec::<String>::new()));
    let heartbeats_cb = heartbeats.clone();
    let env = Arc::new(
        ActivityEnvironment::builder()
            .on_heartbeat(move |detail: Box<dyn Any>| {
                if let Some(text) = detail.downcast_ref::<String>() {
                    heartbeats_cb.lock().expect("lock").push(text.clone());
                }
            })
            .register_activities(
                ProviderActivities::new(ports).with_heartbeat_interval(Duration::from_millis(15)),
            )
            .build(),
    );

    let env_for_cancel = env.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(75)).await;
        env_for_cancel.cancel();
    });

    let result = env
        .run(
            ProviderActivities::refresh_page,
            RefreshPageInput {
                page_key: PageKey::new(Provider::Mal, EntityType::Anime, "42")
                    .expect("valid page key"),
                max_age: Duration::ZERO,
            },
        )
        .await;
    assert!(matches!(
        result,
        Err(ActivityEnvironmentError::Activity(
            ActivityError::Cancelled { .. }
        ))
    ));
    assert!(!heartbeats.lock().expect("lock").is_empty());
}

#[tokio::test]
async fn merge_anime_exceeding_aborted_limit_returns_retryable_failure() {
    ensure_tracing_enabled();
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").aborted_remaining = MAX_ABORTED_RETRIES_PER_ATTEMPT + 5;
    let ports = UpdateServicePorts::new(fake.clone(), fake.clone());

    let env = ActivityEnvironment::builder()
        .register_activities(UpdateServiceActivities::with_settings(
            ports,
            fast_refresh_settings(2),
            BulkRefreshSettings::default(),
            EpisodeTrackingSettings::default(),
        ))
        .build();
    let error = env
        .run(UpdateServiceActivities::merge_anime, Uuid::now_v7())
        .await
        .expect_err("exceeding ABORTED limit must return retryable failure");
    assert!(matches!(
        error,
        ActivityEnvironmentError::Activity(ActivityError::Application(ref failure))
            if !failure.is_non_retryable()
    ));
    assert_eq!(
        fake.state.lock().expect("lock").merge_calls,
        MAX_ABORTED_RETRIES_PER_ATTEMPT
    );
}

#[tokio::test]
async fn merge_anime_cancels_cleanly_when_activity_context_is_cancelled() {
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").aborted_remaining = 4;
    let ports = UpdateServicePorts::new(fake.clone(), fake.clone());

    let env = ActivityEnvironment::builder()
        .register_activities(
            UpdateServiceActivities::new(ports).with_heartbeat_interval(Duration::from_millis(15)),
        )
        .build();
    env.cancel();

    let merge_outcome = env
        .run(UpdateServiceActivities::merge_anime, Uuid::now_v7())
        .await;
    assert!(matches!(
        merge_outcome,
        Err(ActivityEnvironmentError::Activity(
            ActivityError::Cancelled { .. }
        ))
    ));
    assert_eq!(fake.state.lock().expect("lock").merge_calls, 0);
}

#[tokio::test]
async fn start_entity_workflows_cancels_cleanly_when_activity_context_is_cancelled() {
    let fake = FakePorts::default();
    let ports = UpdateServicePorts::new(fake.clone(), fake.clone());

    let env = ActivityEnvironment::builder()
        .register_activities(
            UpdateServiceActivities::new(ports).with_heartbeat_interval(Duration::from_millis(15)),
        )
        .build();
    env.cancel();

    let start_outcome = env
        .run(
            UpdateServiceActivities::start_entity_workflows,
            StartEntityWorkflowsInput {
                refresh_starts: vec![
                    RefreshTarget::new(EntityType::Episode, Uuid::now_v7()),
                    RefreshTarget::new(EntityType::Episode, Uuid::now_v7()),
                ],
                trigger: RefreshTrigger::User,
                priority: NonZeroU32::new(1),
                ..StartEntityWorkflowsInput::default()
            },
        )
        .await;
    assert!(matches!(
        start_outcome,
        Err(ActivityEnvironmentError::Activity(
            ActivityError::Cancelled { .. }
        ))
    ));
    assert_eq!(fake.state.lock().expect("lock").started_batches.len(), 0);
}

#[test]
fn find_providers_without_page_fetcher_lists_each_skipped_provider_once() {
    assert_eq!(
        find_providers_without_page_fetcher(&[
            build_page_summary(Provider::Ann, "10", false, None),
            build_page_summary(Provider::Mal, "9", false, None),
            build_page_summary(Provider::Ann, "11", true, None),
            build_page_summary(Provider::Simkl, "12", false, None),
        ]),
        vec![Provider::Ann, Provider::Simkl]
    );
    assert_eq!(
        find_providers_without_page_fetcher(&[build_page_summary(Provider::Mal, "9", false, None)]),
        Vec::<Provider>::new()
    );
}

#[tokio::test]
async fn noop_ports_reject_all_operations() {
    let ports = UpdateServicePorts::noop();
    let entity_id = Uuid::now_v7();
    let key = PageKey::new(Provider::Mal, EntityType::Anime, "1").expect("valid page key");
    assert!(
        ports
            .catalogue()
            .load_refresh_state(EntityType::Anime, entity_id)
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .fetch_and_store_page(key.clone(), Duration::ZERO)
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .record_page_failure(key, SystemTime::now())
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .merge_entity_attempt(EntityType::Episode, entity_id, 1)
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .record_refresh(RecordRefreshInput {
                entity_type: EntityType::Character,
                entity_id,
                outcome: RefreshOutcome::Succeeded,
                refresh_after: Duration::from_secs(SEVEN_DAYS_SECONDS),
                loaded_version: None,
                has_nothing_to_merge: false,
            })
            .await
            .is_err()
    );
    assert!(
        ports
            .starter()
            .start_entity_workflows(StartEntityWorkflowsInput {
                fetch_requests: vec![EntityFetchTarget {
                    target: RefreshTarget::new(EntityType::Character, entity_id),
                    fetch: FetchRequestedUpdate::default(),
                }],
                trigger: RefreshTrigger::Sweep,
                priority: NonZeroU32::new(3),
                ..StartEntityWorkflowsInput::default()
            })
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .list_due_entities(DueEntitiesRequest {
                entity_type: EntityType::Anime,
                due_before: SystemTime::now(),
                on_demand_refresh_age_years: 30,
                page_size: 1,
                previous_page_cursor: None,
                merge_version: 1,
            })
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .list_requested_merges(EntityType::Anime, 1)
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .list_due_pages(Provider::AniDb, Duration::ZERO, 1)
            .await
            .is_err()
    );
    assert!(
        ports
            .starter()
            .count_open_bulk_runs(RefreshTrigger::Sweep, CountedRuns::Refreshes)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn noop_ports_reject_episode_tracking_operations() {
    let ports = UpdateServicePorts::noop();
    let entity_id = Uuid::now_v7();
    assert!(
        ports
            .catalogue()
            .list_upcoming_episodes(7, 3)
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .get_episode_airing(entity_id, 1)
            .await
            .is_err()
    );
    assert!(
        ports
            .catalogue()
            .mark_episode_aired(entity_id)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn refresh_anime_workflow_refreshes_due_pages_retries_aborted_and_starts_downstream()
-> anyhow::Result<()> {
    let created_ep = Uuid::now_v7();
    let updated_ep = Uuid::now_v7();
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.aborted_remaining = 2;
        guard.has_changed_synopses = true;
        guard.created_episode_ids = vec![created_ep];
        guard.updated_episode_ids = vec![updated_ep];
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", true, None),
                build_page_summary(Provider::Ann, "3", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-happy",
        fake.clone(),
        fast_refresh_settings(2),
        &[Provider::Mal],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::User,
                            priority: NonZeroU32::new(1),
                            pages_relinked: false,
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
                    .priority(build_priority(NonZeroU32::new(1), RefreshTrigger::User))
                    .build(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.anime_id == anime_id);
    ensure!(outcome.pages_refreshed == 1);
    ensure!(outcome.pages_failed == 0);
    ensure!(outcome.merges_run == 1);
    ensure!(outcome.episode_workflows_started == 2);
    ensure!(outcome.synopsis_workflow_started);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));

    let state = fake.state.lock().expect("lock");
    ensure!(
        state
            .fetch_calls
            .iter()
            .all(|(page_key, _)| page_key.provider() != Provider::Ann)
    );
    ensure!(state.merge_calls == 3);
    ensure!(state.merge_versions_seen == vec![2, 2, 2]);
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Anime,
                anime_id,
                RefreshOutcome::Succeeded,
                SEVEN_DAYS_SECONDS
            )]
    );
    ensure!(state.started_batches.len() == 2);
    ensure!(
        state.started_batches[0].refresh_starts
            == vec![RefreshTarget::new(EntityType::Episode, created_ep)]
    );
    ensure!(
        state.started_batches[0].merge_requests
            == vec![RefreshTarget::new(EntityType::Episode, updated_ep)]
    );
    ensure!(state.started_batches[0].synopsis_anime_id.is_none());
    ensure!(state.started_batches[0].trigger == RefreshTrigger::Fanout);
    ensure!(state.started_batches[0].priority.is_none());
    ensure!(state.started_batches[1].synopsis_anime_id == Some(anime_id));
    ensure!(state.started_batches[1].trigger == RefreshTrigger::User);
    ensure!(state.started_batches[1].priority == NonZeroU32::new(1));
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_default_input_uses_worker_merge_version_and_sweep_remerges_without_fetching()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![build_page_summary(
                Provider::Mal,
                "1",
                false,
                Some(i64::MAX / 2),
            )],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-worker-settings",
        fake.clone(),
        RefreshSettings::default()
            .with_refresh_after_days(14)
            .with_merge_version(3)
            .with_merge_first_wait_seconds(0)
            .with_merge_coalesce_wait_seconds(0),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.pages_refreshed == 0);
    ensure!(outcome.merges_run == 1);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    let state = fake.state.lock().expect("lock");
    ensure!(state.fetch_calls.is_empty());
    ensure!(state.merge_versions_seen == vec![3]);
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Anime,
                anime_id,
                RefreshOutcome::Succeeded,
                14 * SECONDS_PER_DAY_U64
            )]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_remerge_trigger_skips_due_pages_and_merges_stored_pages()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![build_page_summary(Provider::Mal, "1", false, Some(1_000))],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-remerge",
        fake.clone(),
        fast_refresh_settings(2),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::Remerge,
                            priority: None,
                            pages_relinked: false,
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.pages_refreshed == 0);
    ensure!(outcome.merges_run == 1);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    ensure!(fake.state.lock().expect("lock").fetch_calls.is_empty());
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_signals_during_record_refresh_and_synopsis_trigger_another_cycle()
-> anyhow::Result<()> {
    let record_entered = Arc::new(Notify::new());
    let synopsis_entered = Arc::new(Notify::new());
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.has_changed_synopses = true;
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, Some(i64::MAX / 2)),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
        guard.synopsis_delay = Duration::from_millis(600);
        guard.synopsis_entered = Some(synopsis_entered.clone());
        guard.record_refresh_delay = Duration::from_millis(600);
        guard.record_refresh_entered = Some(record_entered.clone());
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-final-signals",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal, Provider::Kitsu],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::User,
                            priority: NonZeroU32::new(1),
                            pages_relinked: false,
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            synopsis_entered.notified().await;
            handle
                .signal(
                    RefreshAnimeWorkflow::merge_requested,
                    (),
                    WorkflowSignalOptions::default(),
                )
                .await?;
            record_entered.notified().await;
            handle
                .execute_update(
                    RefreshAnimeWorkflow::fetch_requested,
                    FetchRequestedUpdate {
                        providers: vec![Provider::Kitsu],
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(1),
                    },
                    WorkflowExecuteUpdateOptions::default(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.merges_run >= 2);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    let state = fake.state.lock().expect("lock");
    ensure!(
        state
            .fetch_calls
            .iter()
            .any(|(key, _)| key.provider() == Provider::Kitsu)
    );
    ensure!(state.recorded_outcomes.len() >= 2);
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_handles_early_merge_wait_condition_and_blocked_page()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_delays
            .insert(Provider::AniList, Duration::from_millis(1_800));
        guard
            .page_errors
            .insert(Provider::AniList, PageErrorMode::Blocked);
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::AniList, "2", false, None),
            ],
            merge_version: Some(2),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-early",
        fake.clone(),
        RefreshSettings::default()
            .with_refresh_after_days(7)
            .with_merge_version(2)
            .with_merge_first_wait_seconds(1)
            .with_merge_coalesce_wait_seconds(1),
        &[Provider::Mal, Provider::AniList],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::Sweep,
                            priority: NonZeroU32::new(3),
                            pages_relinked: false,
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
                    .build(),
                )
                .await?;
            tokio::time::sleep(Duration::from_millis(1_200)).await;
            handle
                .execute_update(
                    RefreshAnimeWorkflow::fetch_requested,
                    FetchRequestedUpdate {
                        providers: vec![Provider::Mal],
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(1),
                    },
                    WorkflowExecuteUpdateOptions::default(),
                )
                .await?;
            handle
                .signal(
                    RefreshAnimeWorkflow::merge_requested,
                    (),
                    WorkflowSignalOptions::default(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.final_outcome == Some(RefreshOutcome::PagesFailed));
    ensure!(outcome.pages_failed == 1);
    ensure!(outcome.merges_run >= 2);
    let state = fake.state.lock().expect("lock");
    ensure!(state.recorded_page_failures.len() == 1);
    ensure!(state.recorded_page_failures[0].provider() == Provider::AniList);
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_records_page_failures_for_non_retryable_and_timeout()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_errors
            .insert(Provider::AniList, PageErrorMode::NonRetryable);
        guard
            .page_delays
            .insert(Provider::Mal, Duration::from_secs(5));
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::AniList, "1", false, None),
                build_page_summary(Provider::Mal, "2", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-page-failures",
        fake.clone(),
        fast_refresh_settings(1).with_refresh_page_timeout(1),
        &[Provider::AniList, Provider::Mal],
        Some(Duration::from_millis(100)),
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.pages_failed == 2);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::PagesFailed));
    let state = fake.state.lock().expect("lock");
    ensure!(state.recorded_page_failures.len() == 2);
    ensure!(
        state
            .recorded_page_failures
            .iter()
            .any(|key| key.provider() == Provider::AniList)
    );
    ensure!(
        state
            .recorded_page_failures
            .iter()
            .any(|key| key.provider() == Provider::Mal)
    );
    Ok(())
}

async fn assert_workflow_failure_records_failed(
    build_id: &str,
    setup: impl FnOnce(&mut FakeState),
) -> anyhow::Result<()> {
    let fake = FakePorts::default();
    setup(&mut fake.state.lock().expect("lock"));
    let anime_id = Uuid::now_v7();
    let failed = run_with_workers(
        build_id,
        fake.clone(),
        fast_refresh_settings(2),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::User,
                            priority: NonZeroU32::new(1),
                            pages_relinked: true,
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: Result<RefreshAnimeOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            Ok(result.is_err())
        },
    )
    .await?;

    ensure!(failed, "{build_id} must fail workflow");
    let state = fake.state.lock().expect("lock");
    ensure!(state.recorded_outcomes.len() == 1);
    ensure!(state.recorded_outcomes[0].2 == RefreshOutcome::Failed);
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_records_failed_when_list_pages_fails() -> anyhow::Result<()> {
    assert_workflow_failure_records_failed("test-fail-list", |guard| {
        guard.list_pages_fail = true;
    })
    .await
}

#[tokio::test]
async fn refresh_anime_workflow_records_failed_when_merge_fails_non_retryably() -> anyhow::Result<()>
{
    assert_workflow_failure_records_failed("test-fail-merge", |guard| {
        guard.merge_fail_non_retryable = true;
        guard.pages = RefreshState {
            pages: vec![build_page_summary(
                Provider::Mal,
                "1",
                false,
                Some(i64::MAX / 2),
            )],
            merge_version: Some(0),
            version: 1,
            is_merge_requested: false,
        };
    })
    .await
}

#[tokio::test]
async fn refresh_anime_workflow_records_failed_when_synopsis_start_fails() -> anyhow::Result<()> {
    assert_workflow_failure_records_failed("test-fail-synopsis", |guard| {
        guard.has_changed_synopses = true;
        guard.synopsis_start_fail = true;
        guard.pages = RefreshState {
            pages: vec![build_page_summary(
                Provider::Mal,
                "1",
                false,
                Some(i64::MAX / 2),
            )],
            merge_version: Some(0),
            version: 1,
            is_merge_requested: false,
        };
    })
    .await
}

#[tokio::test]
async fn refresh_anime_workflow_propagates_error_when_cleanup_record_refresh_also_fails()
-> anyhow::Result<()> {
    assert_workflow_failure_records_failed("test-fail-cleanup", |guard| {
        guard.list_pages_fail = true;
        guard.record_refresh_fail = true;
    })
    .await
}

#[tokio::test]
async fn refresh_anime_workflow_cancellation_cancels_in_flight_pages_and_records_failed()
-> anyhow::Result<()> {
    let mal_started = Arc::new(Notify::new());
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_delays
            .insert(Provider::Mal, Duration::from_secs(30));
        guard
            .page_started
            .insert(Provider::Mal, mal_started.clone());
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Kitsu, "1", false, None),
                build_page_summary(Provider::Mal, "2", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let cancelled = run_with_workers(
        "test-cancel-wf",
        fake.clone(),
        RefreshSettings::default()
            .with_refresh_after_days(7)
            .with_merge_version(1)
            .with_merge_first_wait_seconds(60)
            .with_merge_coalesce_wait_seconds(60),
        &[Provider::Kitsu, Provider::Mal],
        Some(Duration::from_millis(50)),
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            mal_started.notified().await;
            tokio::time::sleep(Duration::from_millis(100)).await;
            handle.cancel(WorkflowCancelOptions::default()).await?;
            let result: Result<RefreshAnimeOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            Ok(result.is_err())
        },
    )
    .await?;

    ensure!(cancelled);
    let state = fake.state.lock().expect("lock");
    ensure!(state.merge_calls == 0);
    ensure!(state.recorded_page_failures.is_empty());
    ensure!(
        state.recorded_outcomes == vec![(EntityType::Anime, anime_id, RefreshOutcome::Failed, 0)]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_coalesces_late_pages_and_cancels_unused_timer() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_delays
            .insert(Provider::Kitsu, Duration::from_millis(1_400));
        guard
            .page_delays
            .insert(Provider::AniList, Duration::from_millis(1_700));
        guard.page_changes.insert(Provider::AniList, false);
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, None),
                build_page_summary(Provider::AniList, "3", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-coalesce",
        fake.clone(),
        RefreshSettings::default()
            .with_refresh_after_days(7)
            .with_merge_version(1)
            .with_merge_first_wait_seconds(1)
            .with_merge_coalesce_wait_seconds(5),
        &[Provider::Mal, Provider::Kitsu, Provider::AniList],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.pages_refreshed == 3);
    ensure!(outcome.merges_run == 2);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_record_refresh_failure_does_not_double_record() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.record_refresh_fail = true;
        guard.pages = RefreshState {
            pages: Vec::new(),
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let failed = run_with_workers(
        "test-record-fail",
        fake.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: Result<RefreshAnimeOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            Ok(result.is_err())
        },
    )
    .await?;

    ensure!(failed);
    ensure!(fake.state.lock().expect("lock").recorded_outcomes.len() == 1);
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_mid_batch_merge_failure_cancels_remaining_pages()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.merge_fail_non_retryable = true;
        guard
            .page_delays
            .insert(Provider::AniList, Duration::from_secs(10));
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::AniList, "2", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let failed = run_with_workers(
        "test-mid-batch-fail",
        fake.clone(),
        RefreshSettings::default()
            .with_refresh_after_days(7)
            .with_merge_version(1)
            .with_merge_first_wait_seconds(1)
            .with_merge_coalesce_wait_seconds(1),
        &[Provider::Mal, Provider::AniList],
        Some(Duration::from_millis(50)),
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: Result<RefreshAnimeOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            Ok(result.is_err())
        },
    )
    .await?;

    ensure!(failed);
    let state = fake.state.lock().expect("lock");
    ensure!(
        state.recorded_outcomes == vec![(EntityType::Anime, anime_id, RefreshOutcome::Failed, 0)]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_mid_batch_merge_signal_cancels_timer_and_tracks_reported_failure()
-> anyhow::Result<()> {
    let kitsu_started = Arc::new(Notify::new());
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_delays
            .insert(Provider::Kitsu, Duration::from_millis(800));
        guard
            .page_started
            .insert(Provider::Kitsu, kitsu_started.clone());
        guard.page_reported_failed.insert(Provider::Kitsu, true);
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-mid-batch-signal",
        fake.clone(),
        RefreshSettings::default()
            .with_refresh_after_days(7)
            .with_merge_version(1)
            .with_merge_first_wait_seconds(60)
            .with_merge_coalesce_wait_seconds(60),
        &[Provider::Mal, Provider::Kitsu],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            kitsu_started.notified().await;
            tokio::time::sleep(Duration::from_millis(150)).await;
            handle
                .signal(
                    RefreshAnimeWorkflow::merge_requested,
                    (),
                    WorkflowSignalOptions::default(),
                )
                .await?;
            let result: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.merges_run == 1);
    ensure!(outcome.pages_failed == 1);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::PagesFailed));
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_record_page_failure_error_cancels_remaining_pages_and_records_failed()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_errors
            .insert(Provider::AniList, PageErrorMode::NonRetryable);
        guard.record_page_failure_fail = true;
        guard
            .page_delays
            .insert(Provider::Mal, Duration::from_secs(10));
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::AniList, "1", false, None),
                build_page_summary(Provider::Mal, "2", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let anime_id = Uuid::now_v7();
    let failed = run_with_workers(
        "test-record-page-fail",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::AniList, Provider::Mal],
        Some(Duration::from_millis(50)),
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let result: Result<RefreshAnimeOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            Ok(result.is_err())
        },
    )
    .await?;

    ensure!(failed);
    let state = fake.state.lock().expect("lock");
    ensure!(
        state.recorded_outcomes == vec![(EntityType::Anime, anime_id, RefreshOutcome::Failed, 0)]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_executes_end_to_end_with_aborted_retry() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.aborted_remaining = 1;
        guard.pages = RefreshState {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
                missing_last_at_epoch_seconds: None,
            }],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let episode_id = Uuid::now_v7();
    let ep_out = run_with_workers(
        "test-112-episode",
        fake.clone(),
        fast_refresh_settings(2),
        &[Provider::Mal],
        None,
        |client| async move {
            let ep_handle = client
                .start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: episode_id,
                            trigger: RefreshTrigger::Episode,
                            priority: NonZeroU32::new(2),
                            pages_relinked: false,
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_episode_workflow_id(episode_id),
                    )
                    .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
                    .build(),
                )
                .await?;
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                ep_handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;

    ensure!(ep_out.entity_id == episode_id);
    ensure!(ep_out.pages_refreshed == 1);
    ensure!(ep_out.merges_run == 1);
    ensure!(ep_out.final_outcome == Some(RefreshOutcome::Succeeded));

    let state = fake.state.lock().expect("lock");
    ensure!(state.started_batches.is_empty());
    ensure!(state.merge_entity_types_seen == vec![EntityType::Episode, EntityType::Episode]);
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Episode,
                episode_id,
                RefreshOutcome::Succeeded,
                SEVEN_DAYS_SECONDS
            )]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_character_workflow_executes_end_to_end_with_signals() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Character, "1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: Some(i64::MAX / 2),
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
                missing_last_at_epoch_seconds: None,
            }],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let character_id = Uuid::now_v7();
    let ch_out = run_with_workers(
        "test-112-character",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            client
                .execute_update_with_start_workflow(
                    RefreshCharacterWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: character_id,
                            trigger: RefreshTrigger::User,
                            priority: NonZeroU32::new(1),
                            pages_relinked: false,
                        },
                    ),
                    RefreshCharacterWorkflow::fetch_requested,
                    FetchRequestedUpdate {
                        providers: vec![Provider::Mal],
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(1),
                    },
                    WorkflowUpdateWithStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_character_workflow_id(character_id),
                        WorkflowIdConflictPolicy::UseExisting,
                    )
                    .build(),
                )
                .await?;
            let ch_handle = client.get_workflow_handle::<RefreshCharacterWorkflow>(
                build_refresh_character_workflow_id(character_id),
            );
            ch_handle
                .signal(
                    RefreshCharacterWorkflow::merge_requested,
                    (),
                    WorkflowSignalOptions::default(),
                )
                .await?;
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                ch_handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;

    ensure!(ch_out.entity_id == character_id);
    ensure!(ch_out.pages_refreshed >= 1);
    ensure!(ch_out.merges_run >= 1);
    ensure!(ch_out.final_outcome == Some(RefreshOutcome::Succeeded));

    let state = fake.state.lock().expect("lock");
    ensure!(state.started_batches.is_empty());
    ensure!(
        state
            .merge_entity_types_seen
            .contains(&EntityType::Character)
    );
    ensure!(
        state
            .recorded_outcomes
            .iter()
            .any(|row| row.0 == EntityType::Character
                && row.1 == character_id
                && row.2 == RefreshOutcome::Succeeded)
    );
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_with_no_pages_merges_when_signaled_with_start()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: Vec::new(),
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let episode_id = Uuid::now_v7();
    let ep_out = run_with_workers(
        "test-112-ep-list-entry",
        fake.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move {
            let handle = client
                .signal_with_start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: episode_id,
                            trigger: RefreshTrigger::Sweep,
                            priority: None,
                            pages_relinked: false,
                        },
                    ),
                    RefreshEpisodeWorkflow::merge_requested,
                    (),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_episode_workflow_id(episode_id),
                    )
                    .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
                    .build(),
                )
                .await?;
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;

    ensure!(ep_out.pages_refreshed == 0);
    ensure!(ep_out.merges_run == 1);
    ensure!(ep_out.final_outcome == Some(RefreshOutcome::Succeeded));
    let state = fake.state.lock().expect("lock");
    ensure!(state.merge_entity_types_seen == vec![EntityType::Episode]);
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Episode,
                episode_id,
                RefreshOutcome::Succeeded,
                SEVEN_DAYS_SECONDS
            )]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_handles_fetch_requested_signal() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "2:1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: Some(i64::MAX / 2),
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
                missing_last_at_epoch_seconds: None,
            }],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }

    let episode_id = Uuid::now_v7();
    let ep_out = run_with_workers(
        "test-112-ep-fetch-signal",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            client
                .execute_update_with_start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: episode_id,
                            trigger: RefreshTrigger::Episode,
                            priority: NonZeroU32::new(2),
                            pages_relinked: false,
                        },
                    ),
                    RefreshEpisodeWorkflow::fetch_requested,
                    // A request that names no provider fetches the episode's own pages.
                    FetchRequestedUpdate {
                        providers: Vec::new(),
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(1),
                    },
                    WorkflowUpdateWithStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_episode_workflow_id(episode_id),
                        WorkflowIdConflictPolicy::UseExisting,
                    )
                    .build(),
                )
                .await?;
            let handle = client.get_workflow_handle::<RefreshEpisodeWorkflow>(
                build_refresh_episode_workflow_id(episode_id),
            );
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;

    ensure!(ep_out.pages_refreshed == 1);
    ensure!(ep_out.merges_run == 1);
    ensure!(ep_out.final_outcome == Some(RefreshOutcome::Succeeded));
    Ok(())
}

#[tokio::test]
async fn refresh_episode_and_character_workflows_record_failed_on_merge_error() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.merge_fail_non_retryable = true;
        guard.pages = RefreshState {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Character, "1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: Some(i64::MAX / 2),
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
                missing_last_at_epoch_seconds: None,
            }],
            merge_version: Some(0),
            version: 1,
            is_merge_requested: false,
        };
    }

    let episode_id = Uuid::now_v7();
    let character_id = Uuid::now_v7();
    let (ep_failed, ch_failed) = run_with_workers(
        "test-112-entity-failures",
        fake.clone(),
        fast_refresh_settings(2),
        &[],
        None,
        |client| async move {
            let ep_handle = client
                .start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: episode_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_episode_workflow_id(episode_id),
                    )
                    .build(),
                )
                .await?;
            let ep_res: Result<RefreshEntityOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                ep_handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;

            let ch_handle = client
                .start_workflow(
                    RefreshCharacterWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: character_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_character_workflow_id(character_id),
                    )
                    .build(),
                )
                .await?;
            let ch_res: Result<RefreshEntityOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                ch_handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            Ok((ep_res.is_err(), ch_res.is_err()))
        },
    )
    .await?;

    ensure!(ep_failed && ch_failed);
    let state = fake.state.lock().expect("lock");
    ensure!(
        state.recorded_outcomes
            == vec![
                (EntityType::Episode, episode_id, RefreshOutcome::Failed, 0),
                (
                    EntityType::Character,
                    character_id,
                    RefreshOutcome::Failed,
                    0
                ),
            ]
    );
    Ok(())
}

/// Sends a raw `fetch_requested` update directly via Temporal's gRPC client to test invalid JSON.
async fn send_raw_fetch_update(
    client: &Client,
    workflow_id: String,
    json: &str,
) -> Result<(), String> {
    use temporalio_client::grpc::WorkflowService as _;
    use temporalio_common::protos::temporal::api::common::v1::{Payloads, WorkflowExecution};
    use temporalio_common::protos::temporal::api::enums::v1::UpdateWorkflowExecutionLifecycleStage;
    use temporalio_common::protos::temporal::api::update::v1::{
        Input as UpdateInput, Meta as UpdateMeta, Request as UpdateRequest, WaitPolicy,
        outcome::Value as OutcomeValue,
    };
    use temporalio_common::protos::temporal::api::workflowservice::v1::UpdateWorkflowExecutionRequest;

    let mut rpc_client = client.clone();
    let request = UpdateWorkflowExecutionRequest {
        namespace: client.namespace(),
        workflow_execution: Some(WorkflowExecution {
            workflow_id,
            run_id: String::new(),
        }),
        wait_policy: Some(WaitPolicy {
            lifecycle_stage: UpdateWorkflowExecutionLifecycleStage::Completed as i32,
        }),
        request: Some(UpdateRequest {
            meta: Some(UpdateMeta {
                update_id: format!("bad-update-{}", Uuid::now_v7()),
                identity: "test-client".to_owned(),
            }),
            input: Some(UpdateInput {
                header: None,
                name: "fetch_requested".to_owned(),
                args: Some(Payloads {
                    payloads: vec![build_raw_json_payload(json)],
                }),
            }),
            ..UpdateRequest::default()
        }),
        first_execution_run_id: String::new(),
    };
    let response = rpc_client
        .update_workflow_execution(temporalio_client::tonic::Request::new(request))
        .await
        .map_err(|status| status.to_string())?
        .into_inner();
    match response.outcome.and_then(|outcome| outcome.value) {
        Some(OutcomeValue::Failure(failure)) => Err(failure.message),
        Some(OutcomeValue::Success(_)) => Ok(()),
        None => Err("update returned no outcome".to_owned()),
    }
}

#[tokio::test]
async fn bad_start_inputs_fail_cleanly_without_wedging_all_three_workflows() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    let sample_id = Uuid::now_v7();
    let bad_anime_payloads = [
        format!(r#"{{"anime_id":"{sample_id}","trigger":"manual"}}"#),
        format!(r#"{{"anime_id":"{sample_id}","priority":0}}"#),
        format!(r#"{{"anime_id":"{sample_id}","priority":9}}"#),
        format!(r#"{{"anime_id":"{sample_id}","unexpected_field":true}}"#),
    ];
    let bad_entity_payloads = [
        format!(r#"{{"entity_id":"{sample_id}","trigger":"manual"}}"#),
        format!(r#"{{"entity_id":"{sample_id}","priority":0}}"#),
        format!(r#"{{"entity_id":"{sample_id}","priority":9}}"#),
        format!(r#"{{"entity_id":"{sample_id}","unexpected_field":true}}"#),
    ];

    run_with_workers(
        "test-b1-bad-start",
        fake.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move {
            for (idx, payload) in bad_anime_payloads.iter().enumerate() {
                let wf_id = format!("bad-anime-{idx}-{}", Uuid::now_v7());
                let handle = client
                    .start_workflow(
                        RefreshAnimeWorkflow::run,
                        build_raw_json(payload),
                        WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, wf_id).build(),
                    )
                    .await?;
                let res: Result<RefreshAnimeOutcome, _> = tokio::time::timeout(
                    TEST_WAIT,
                    handle.get_result(WorkflowGetResultOptions::default()),
                )
                .await?;
                ensure!(res.is_err(), "bad anime start {payload} must fail");
                let desc = handle.describe(WorkflowDescribeOptions::default()).await?;
                let status = desc
                    .raw_description
                    .workflow_execution_info
                    .map(|info| info.status);
                ensure!(status == Some(WorkflowExecutionStatus::Failed as i32));
            }
            for (idx, payload) in bad_entity_payloads.iter().enumerate() {
                let ep_wf_id = format!("bad-ep-{idx}-{}", Uuid::now_v7());
                let ep_handle = client
                    .start_workflow(
                        RefreshEpisodeWorkflow::run,
                        build_raw_json(payload),
                        WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, ep_wf_id).build(),
                    )
                    .await?;
                let ep_res: Result<RefreshEntityOutcome, _> = tokio::time::timeout(
                    TEST_WAIT,
                    ep_handle.get_result(WorkflowGetResultOptions::default()),
                )
                .await?;
                ensure!(ep_res.is_err(), "bad episode start {payload} must fail");
                let ep_desc = ep_handle
                    .describe(WorkflowDescribeOptions::default())
                    .await?;
                ensure!(
                    ep_desc
                        .raw_description
                        .workflow_execution_info
                        .map(|info| info.status)
                        == Some(WorkflowExecutionStatus::Failed as i32)
                );

                let ch_wf_id = format!("bad-ch-{idx}-{}", Uuid::now_v7());
                let ch_handle = client
                    .start_workflow(
                        RefreshCharacterWorkflow::run,
                        build_raw_json(payload),
                        WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, ch_wf_id).build(),
                    )
                    .await?;
                let ch_res: Result<RefreshEntityOutcome, _> = tokio::time::timeout(
                    TEST_WAIT,
                    ch_handle.get_result(WorkflowGetResultOptions::default()),
                )
                .await?;
                ensure!(ch_res.is_err(), "bad character start {payload} must fail");
                let ch_desc = ch_handle
                    .describe(WorkflowDescribeOptions::default())
                    .await?;
                ensure!(
                    ch_desc
                        .raw_description
                        .workflow_execution_info
                        .map(|info| info.status)
                        == Some(WorkflowExecutionStatus::Failed as i32)
                );
            }
            Ok(())
        },
    )
    .await?;

    let state = fake.state.lock().expect("lock");
    ensure!(state.recorded_outcomes.is_empty());
    Ok(())
}

#[tokio::test]
async fn bad_fetch_requested_updates_are_rejected_without_wedging_all_three_workflows()
-> anyhow::Result<()> {
    let mal_started = Arc::new(Notify::new());
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_delays
            .insert(Provider::Mal, Duration::from_millis(600));
        guard
            .page_started
            .insert(Provider::Mal, mal_started.clone());
    }

    let bad_updates = [
        r#"{"providers":["myanimelist"]}"#,
        r#"{"max_age_seconds":-1}"#,
        r#"{"max_age":{"secs":0,"nanos":0}}"#,
        r#"{"priority":0}"#,
        r#"{"priority":9}"#,
    ];

    let anime_id = Uuid::now_v7();
    let fake_for_setup = fake.clone();
    run_with_workers(
        "test-b1-bad-updates",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            // 1. Anime workflow
            {
                let mut guard = fake_for_setup.state.lock().expect("lock");
                guard.pages = RefreshState {
                    pages: vec![build_page_summary(Provider::Mal, "1", false, None)],
                    merge_version: Some(1),
                    version: 1,
                    is_merge_requested: false,
                };
            }
            let anime_wf_id = build_refresh_anime_workflow_id(anime_id);
            let anime_handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, anime_wf_id.clone())
                        .build(),
                )
                .await?;
            mal_started.notified().await;
            for bad_json in bad_updates {
                ensure!(
                    send_raw_fetch_update(&client, anime_wf_id.clone(), bad_json)
                        .await
                        .is_err(),
                    "bad anime update {bad_json} must be rejected"
                );
            }
            let anime_out: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                anime_handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            ensure!(anime_out.final_outcome == Some(RefreshOutcome::Succeeded));
            Ok(())
        },
    )
    .await
}

fn build_entity_page_summary(
    provider: Provider,
    entity_type: EntityType,
    address: &str,
) -> EntityPageSummary {
    EntityPageSummary {
        page_key: PageKey::new(provider, entity_type, address).expect("valid page key"),
        is_partial_source: false,
        fetched_at_epoch_seconds: None,
        is_dead: false,
        fetch_failed_at_epoch_seconds: None,
        fetch_failures: 0,
        missing_last_at_epoch_seconds: None,
    }
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one run checks every refused update against both entity workflows"
)]
async fn bad_fetch_requested_updates_are_rejected_without_wedging_episode_and_character_workflows()
-> anyhow::Result<()> {
    let mal_started = Arc::new(Notify::new());
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_delays
            .insert(Provider::Mal, Duration::from_millis(600));
        guard
            .page_started
            .insert(Provider::Mal, mal_started.clone());
    }
    let episode_id = Uuid::now_v7();
    let character_id = Uuid::now_v7();
    let fake_for_setup = fake.clone();
    run_with_workers(
        "test-b1-bad-entity-updates",
        fake,
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            {
                let mut guard = fake_for_setup.state.lock().expect("lock");
                guard.pages = RefreshState {
                    pages: vec![build_entity_page_summary(
                        Provider::Mal,
                        EntityType::Episode,
                        "1:1",
                    )],
                    merge_version: Some(1),
                    version: 1,
                    is_merge_requested: false,
                };
            }
            let ep_wf_id = build_refresh_episode_workflow_id(episode_id);
            let ep_handle = client
                .start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: episode_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, ep_wf_id.clone()).build(),
                )
                .await?;
            mal_started.notified().await;
            ensure!(
                send_raw_fetch_update(&client, ep_wf_id, r#"{"providers":["myanimelist"]}"#)
                    .await
                    .is_err()
            );
            let ep_out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                ep_handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            ensure!(ep_out.final_outcome == Some(RefreshOutcome::Succeeded));

            {
                let mut guard = fake_for_setup.state.lock().expect("lock");
                guard.pages = RefreshState {
                    pages: vec![build_entity_page_summary(
                        Provider::Mal,
                        EntityType::Character,
                        "1",
                    )],
                    merge_version: Some(1),
                    version: 1,
                    is_merge_requested: false,
                };
            }
            let ch_wf_id = build_refresh_character_workflow_id(character_id);
            let ch_handle = client
                .start_workflow(
                    RefreshCharacterWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: character_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, ch_wf_id.clone()).build(),
                )
                .await?;
            mal_started.notified().await;
            ensure!(
                send_raw_fetch_update(&client, ch_wf_id, r#"{"priority":9}"#)
                    .await
                    .is_err()
            );
            let ch_out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                ch_handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            ensure!(ch_out.final_outcome == Some(RefreshOutcome::Succeeded));
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn unmerged_character_and_anime_skip_merge_when_all_fetches_fail_or_not_found()
-> anyhow::Result<()> {
    // 1. Unmerged character whose page fetch fails -> merges_run == 0, PagesFailed (never Failed)
    let fake_fail = FakePorts::default();
    {
        let mut guard = fake_fail.state.lock().expect("lock");
        guard
            .page_errors
            .insert(Provider::AniList, PageErrorMode::NonRetryable);
        guard.merge_fail_non_retryable = true;
        guard.pages = RefreshState {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::AniList, EntityType::Character, "99")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
                missing_last_at_epoch_seconds: None,
            }],
            merge_version: None,
            version: 1,
            is_merge_requested: false,
        };
    }
    let ch_fail_id = Uuid::now_v7();
    let ch_fail_out = run_with_workers(
        "test-b2-ch-fail",
        fake_fail.clone(),
        fast_refresh_settings(1),
        &[Provider::AniList],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshCharacterWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: ch_fail_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_character_workflow_id(ch_fail_id),
                    )
                    .build(),
                )
                .await?;
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(ch_fail_out.merges_run == 0);
    ensure!(ch_fail_out.pages_failed == 1);
    ensure!(ch_fail_out.final_outcome == Some(RefreshOutcome::PagesFailed));
    let fail_state = fake_fail.state.lock().expect("lock");
    ensure!(fail_state.merge_calls == 0);
    ensure!(fail_state.recorded_refresh_versions == vec![(Some(1), false)]);
    Ok(())
}

#[tokio::test]
async fn unmerged_anime_merge_requested_mid_batch_without_stored_page_is_dropped()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    let mal_started = Arc::new(Notify::new());
    let mal_release = Arc::new(Notify::new());
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![build_anime_page(Provider::Mal, "1", None)],
            merge_version: None,
            version: 1,
            is_merge_requested: false,
        };
        guard.page_has_stored_responses.insert(Provider::Mal, false);
        guard
            .page_started
            .insert(Provider::Mal, mal_started.clone());
        guard
            .page_release
            .insert(Provider::Mal, mal_release.clone());
    }
    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-dropped-merge",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::Sweep,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            mal_started.notified().await;
            handle
                .signal(
                    RefreshAnimeWorkflow::merge_requested,
                    (),
                    WorkflowSignalOptions::default(),
                )
                .await?;
            tokio::time::sleep(Duration::from_millis(500)).await;
            mal_release.notify_one();
            Ok(tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??)
        },
    )
    .await?;
    ensure!(outcome.merges_run == 0);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    let state = fake.state.lock().expect("lock");
    ensure!(state.merge_calls == 0);
    ensure!(state.recorded_refresh_versions == vec![(Some(1), true)]);
    Ok(())
}

#[tokio::test]
async fn unmerged_anime_skips_merge_when_all_fetches_return_not_found() -> anyhow::Result<()> {
    let fake_not_found = FakePorts::default();
    {
        let mut guard = fake_not_found.state.lock().expect("lock");
        guard.page_changes.insert(Provider::Mal, false);
        guard.page_has_stored_responses.insert(Provider::Mal, false);
        guard.merge_fail_non_retryable = true;
        guard.pages = RefreshState {
            pages: vec![build_page_summary(Provider::Mal, "999", false, None)],
            merge_version: None,
            version: 7,
            is_merge_requested: false,
        };
    }
    let anime_nf_id = Uuid::now_v7();
    let anime_nf_out = run_with_workers(
        "test-b2-anime-nf",
        fake_not_found.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_nf_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_nf_id),
                    )
                    .build(),
                )
                .await?;
            let out: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(anime_nf_out.merges_run == 0);
    ensure!(anime_nf_out.pages_failed == 0);
    ensure!(anime_nf_out.final_outcome == Some(RefreshOutcome::Succeeded));
    let state = fake_not_found.state.lock().expect("lock");
    ensure!(state.merge_calls == 0);
    ensure!(state.recorded_refresh_versions == vec![(Some(7), true)]);
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_stored_merge_request_merges_without_due_pages() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    let fetched_at = i64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock after 1970")
            .as_secs(),
    )
    .expect("epoch seconds fit i64")
        - 3_600;
    fake.state.lock().expect("lock").pages = RefreshState {
        pages: vec![build_page_summary(
            Provider::Mal,
            "1",
            false,
            Some(fetched_at),
        )],
        merge_version: Some(1),
        version: 4,
        is_merge_requested: true,
    };
    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-stored-merge-request",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let out: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(outcome.pages_refreshed == 0);
    ensure!(outcome.merges_run == 1);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    ensure!(fake.state.lock().expect("lock").recorded_refresh_versions == vec![(Some(4), false)]);
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_deleted_entity_ends_without_recording() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").is_entity_gone = true;
    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-entity-gone",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::Review,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            let out: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(outcome.anime_id == anime_id);
    ensure!(outcome.final_outcome.is_none());
    ensure!(outcome.pages_refreshed == 0);
    ensure!(outcome.merges_run == 0);
    let state = fake.state.lock().expect("lock");
    ensure!(state.recorded_outcomes.is_empty());
    ensure!(state.merge_calls == 0);
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_skips_anidb_episode_and_preserves_backoff() -> anyhow::Result<()>
{
    // 1. B3: AniDB episode page is skipped (no episode fetcher), MAL episode succeeds -> Succeeded
    let skip_ports = FakePorts::default();
    {
        let mut guard = skip_ports.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![
                EntityPageSummary {
                    page_key: PageKey::new(Provider::AniDb, EntityType::Episode, "877")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: None,
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: Some(i64::MAX / 2),
                    fetch_failures: 2,
                    missing_last_at_epoch_seconds: None,
                },
                EntityPageSummary {
                    page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:3")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: None,
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: None,
                    fetch_failures: 0,
                    missing_last_at_epoch_seconds: None,
                },
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }
    let skipped_episode_id = Uuid::now_v7();
    let skipped_out = run_with_workers(
        "test-b3-ep-skip",
        skip_ports.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: skipped_episode_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_episode_workflow_id(skipped_episode_id),
                    )
                    .build(),
                )
                .await?;
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(skipped_out.pages_refreshed == 1);
    ensure!(skipped_out.pages_failed == 0);
    ensure!(skipped_out.merges_run == 1);
    ensure!(skipped_out.final_outcome == Some(RefreshOutcome::Succeeded));
    ensure!(
        skip_ports
            .state
            .lock()
            .expect("lock")
            .recorded_refresh_versions
            == vec![(Some(1), false)]
    );
    Ok(())
}

#[tokio::test]
async fn followup_refresh_during_page_backoff_preserves_pages_failed_outcome() -> anyhow::Result<()>
{
    let backoff_ports = FakePorts::default();
    {
        let mut guard = backoff_ports.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![
                EntityPageSummary {
                    page_key: PageKey::new(Provider::Kitsu, EntityType::Episode, "229113")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: None,
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: Some(i64::MAX / 2),
                    fetch_failures: 2,
                    missing_last_at_epoch_seconds: None,
                },
                EntityPageSummary {
                    page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:3")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: Some(i64::MAX / 2),
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: None,
                    fetch_failures: 0,
                    missing_last_at_epoch_seconds: None,
                },
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }
    let backoff_episode_id = Uuid::now_v7();
    let backoff_out = run_with_workers(
        "test-b4-backoff",
        backoff_ports.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: backoff_episode_id,
                            pages_relinked: true,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_episode_workflow_id(backoff_episode_id),
                    )
                    .build(),
                )
                .await?;
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(backoff_out.pages_refreshed == 0);
    ensure!(backoff_out.merges_run == 1);
    ensure!(backoff_out.final_outcome == Some(RefreshOutcome::PagesFailed));
    Ok(())
}

#[tokio::test]
async fn refresh_character_workflow_clears_failed_outcome_when_second_cycle_recovers()
-> anyhow::Result<()> {
    let record_entered = Arc::new(Notify::new());
    let recovery_ports = FakePorts::default();
    {
        let mut guard = recovery_ports.state.lock().expect("lock");
        guard
            .page_errors_once
            .insert(Provider::Kitsu, PageErrorMode::NonRetryable);
        guard.record_refresh_delay = Duration::from_millis(500);
        guard.record_refresh_entered = Some(record_entered.clone());
        guard.pages = RefreshState {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Kitsu, EntityType::Character, "1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
                missing_last_at_epoch_seconds: None,
            }],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }
    let character_id = Uuid::now_v7();
    let recovery_out = run_with_workers(
        "test-f2-recover",
        recovery_ports.clone(),
        fast_refresh_settings(1),
        &[Provider::Kitsu],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshCharacterWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: character_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_character_workflow_id(character_id),
                    )
                    .build(),
                )
                .await?;
            record_entered.notified().await;
            handle
                .execute_update(
                    RefreshCharacterWorkflow::fetch_requested,
                    FetchRequestedUpdate {
                        providers: vec![Provider::Kitsu],
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(1),
                    },
                    WorkflowExecuteUpdateOptions::default(),
                )
                .await?;
            let out: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(recovery_out.final_outcome == Some(RefreshOutcome::Succeeded));
    ensure!(recovery_out.merges_run == 1);
    let state = recovery_ports.state.lock().expect("lock");
    ensure!(state.recorded_outcomes.len() >= 2);
    ensure!(state.recorded_outcomes[0].2 == RefreshOutcome::PagesFailed);
    ensure!(
        state
            .recorded_outcomes
            .last()
            .is_some_and(|row| row.2 == RefreshOutcome::Succeeded)
    );
    Ok(())
}

#[tokio::test]
async fn refresh_character_workflow_prunes_dead_and_unlinked_failed_pages_on_second_cycle()
-> anyhow::Result<()> {
    let record_entered = Arc::new(Notify::new());
    let ports = FakePorts::default();
    let mut mal_page = build_entity_page_summary(Provider::Mal, EntityType::Character, "1");
    mal_page.fetched_at_epoch_seconds = Some(4_000_000_000);
    let kitsu_page = build_entity_page_summary(Provider::Kitsu, EntityType::Character, "2");
    let anilist_page = build_entity_page_summary(Provider::AniList, EntityType::Character, "3");
    {
        let mut guard = ports.state.lock().expect("lock");
        guard
            .page_errors
            .insert(Provider::Kitsu, PageErrorMode::NonRetryable);
        guard
            .page_errors
            .insert(Provider::AniList, PageErrorMode::NonRetryable);
        guard.record_refresh_delay = Duration::from_millis(500);
        guard.record_refresh_entered = Some(record_entered.clone());
        guard.pages = RefreshState {
            pages: vec![mal_page.clone(), kitsu_page.clone(), anilist_page],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }
    let character_id = Uuid::now_v7();
    let ports_for_client = ports.clone();
    let mut dead_kitsu = kitsu_page;
    dead_kitsu.is_dead = true;
    let out = run_with_workers(
        "test-prune-dead-unlinked",
        ports.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal, Provider::Kitsu, Provider::AniList],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshCharacterWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: character_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_character_workflow_id(character_id),
                    )
                    .build(),
                )
                .await?;
            record_entered.notified().await;
            {
                let mut guard = ports_for_client.state.lock().expect("lock");
                // Between cycles, Kitsu is marked dead and AniList is unlinked.
                guard.pages.pages = vec![mal_page, dead_kitsu];
            }
            handle
                .signal(
                    RefreshCharacterWorkflow::merge_requested,
                    (),
                    WorkflowSignalOptions::default(),
                )
                .await?;
            let result: RefreshEntityOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;
    ensure!(out.final_outcome == Some(RefreshOutcome::Succeeded));
    ensure!(out.merges_run == 1);
    let state = ports.state.lock().expect("lock");
    ensure!(state.recorded_outcomes.len() == 2);
    ensure!(state.recorded_outcomes[0].2 == RefreshOutcome::PagesFailed);
    ensure!(state.recorded_outcomes[1].2 == RefreshOutcome::Succeeded);
    Ok(())
}

#[tokio::test]
async fn merge_first_wait_zero_runs_early_merge_before_slow_page_finishes() -> anyhow::Result<()> {
    // Kitsu stays blocked until merge_entity_attempt notifies `release_kitsu`, so this
    // test can only finish if merge_first_wait_seconds == 0 runs early merge before Kitsu completes.
    let release_kitsu = Arc::new(Notify::new());
    let fake_f3 = FakePorts::default();
    {
        let mut guard = fake_f3.state.lock().expect("lock");
        guard
            .page_release
            .insert(Provider::Kitsu, release_kitsu.clone());
        guard.merge_entered = Some(release_kitsu);
        guard.page_changes.insert(Provider::Kitsu, false);
        guard.pages = RefreshState {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, None),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }
    let anime_f3_id = Uuid::now_v7();
    let f3_out = run_with_workers(
        "test-f3-zero-wait",
        fake_f3.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal, Provider::Kitsu],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_f3_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_f3_id),
                    )
                    .build(),
                )
                .await?;
            let out: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(out)
        },
    )
    .await?;
    ensure!(f3_out.pages_refreshed == 2);
    ensure!(f3_out.merges_run == 1);
    ensure!(f3_out.final_outcome == Some(RefreshOutcome::Succeeded));
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_cancellation_records_failed_via_detached_token()
-> anyhow::Result<()> {
    let mal_started = Arc::new(Notify::new());
    let fake_cancel = FakePorts::default();
    {
        let mut guard = fake_cancel.state.lock().expect("lock");
        guard
            .page_delays
            .insert(Provider::Mal, Duration::from_secs(30));
        guard
            .page_started
            .insert(Provider::Mal, mal_started.clone());
        guard.pages = RefreshState {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:5")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
                missing_last_at_epoch_seconds: None,
            }],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
    }
    let ep_cancel_id = Uuid::now_v7();
    let ep_cancelled = run_with_workers(
        "test-f7-ep-cancel",
        fake_cancel.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        Some(Duration::from_millis(50)),
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshEpisodeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: ep_cancel_id,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_episode_workflow_id(ep_cancel_id),
                    )
                    .build(),
                )
                .await?;
            mal_started.notified().await;
            tokio::time::sleep(Duration::from_millis(100)).await;
            handle.cancel(WorkflowCancelOptions::default()).await?;
            let res: Result<RefreshEntityOutcome, _> = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            Ok(res.is_err())
        },
    )
    .await?;
    ensure!(ep_cancelled);
    let cancel_state = fake_cancel.state.lock().expect("lock");
    ensure!(
        cancel_state.recorded_outcomes
            == vec![(EntityType::Episode, ep_cancel_id, RefreshOutcome::Failed, 0)]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_workflow_records_activity_priority_and_fairness_weight_in_history()
-> anyhow::Result<()> {
    let fake_ports = FakePorts::default();
    fake_ports.state.lock().expect("lock").pages = RefreshState {
        pages: vec![build_page_summary(Provider::AniList, "1", false, None)],
        merge_version: Some(1),
        version: 1,
        is_merge_requested: false,
    };
    let sweep_id = Uuid::now_v7();
    let user_id = Uuid::now_v7();

    let (sweep_priority, user_priority) = run_with_workers(
        "test-priority-history",
        fake_ports,
        fast_refresh_settings(1),
        &[Provider::AniList],
        None,
        |client| async move {
            let mut recorded_priorities = Vec::new();
            for (entity_id, trigger, priority) in [
                (sweep_id, RefreshTrigger::Sweep, None),
                (user_id, RefreshTrigger::User, NonZeroU32::new(1)),
            ] {
                let handle = client
                    .start_workflow(
                        RefreshCharacterWorkflow::run,
                        encode_raw(
                            &client,
                            &RefreshEntityInput {
                                entity_id,
                                trigger,
                                priority,
                                ..RefreshEntityInput::default()
                            },
                        ),
                        WorkflowStartOptions::new(
                            UPDATE_SERVICE_TASK_QUEUE,
                            build_refresh_character_workflow_id(entity_id),
                        )
                        .build(),
                    )
                    .await?;
                let refresh_outcome: RefreshEntityOutcome = tokio::time::timeout(
                    TEST_WAIT,
                    handle.get_result(WorkflowGetResultOptions::default()),
                )
                .await??;
                ensure!(refresh_outcome.final_outcome == Some(RefreshOutcome::Succeeded));

                let history_events = handle
                    .fetch_history(WorkflowFetchHistoryOptions::default())
                    .into_events()
                    .await?;
                let refresh_page_priority = history_events
                    .iter()
                    .find_map(|history_event| {
                        if let Some(
                            history_event::Attributes::ActivityTaskScheduledEventAttributes(
                                scheduled_attributes,
                            ),
                        ) = history_event.attributes.as_ref()
                            && scheduled_attributes
                                .task_queue
                                .as_ref()
                                .map(|task_queue| task_queue.name.as_str())
                                == Some("provider-anilist")
                        {
                            scheduled_attributes.priority.clone()
                        } else {
                            None
                        }
                    })
                    .expect("provider-anilist ActivityTaskScheduled priority");
                recorded_priorities.push((
                    refresh_page_priority.priority_key,
                    refresh_page_priority.fairness_key,
                    refresh_page_priority.fairness_weight,
                ));
            }
            Ok((
                recorded_priorities[0].clone(),
                recorded_priorities[1].clone(),
            ))
        },
    )
    .await?;

    assert_eq!(sweep_priority, (3, "sweep".to_owned(), 1.0));
    assert_eq!(user_priority, (1, "user".to_owned(), 0.0));
    Ok(())
}

#[tokio::test]
async fn escalated_sweep_work_refresh_does_not_leak_priority_one_to_episode_fanout()
-> anyhow::Result<()> {
    let page_started = Arc::new(Notify::new());
    let page_release = Arc::new(Notify::new());
    let created_episode_id = Uuid::now_v7();
    let fake_ports = FakePorts::default();
    {
        let mut guard = fake_ports.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![build_page_summary(Provider::AniList, "1", false, None)],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
        guard.created_episode_ids = vec![created_episode_id];
        guard
            .page_started
            .insert(Provider::AniList, page_started.clone());
        guard
            .page_release
            .insert(Provider::AniList, page_release.clone());
    }
    let anime_id = Uuid::now_v7();
    let release_state = fake_ports.state.clone();
    run_with_workers(
        "test-escalated-sweep-fanout",
        fake_ports.clone(),
        fast_refresh_settings(1),
        &[Provider::AniList],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshEntityInput {
                            entity_id: anime_id,
                            trigger: RefreshTrigger::Sweep,
                            ..RefreshEntityInput::default()
                        },
                    ),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        build_refresh_anime_workflow_id(anime_id),
                    )
                    .build(),
                )
                .await?;
            page_started.notified().await;
            handle
                .execute_update(
                    RefreshAnimeWorkflow::fetch_requested,
                    FetchRequestedUpdate {
                        providers: vec![Provider::AniList],
                        max_age: Duration::ZERO,
                        priority: NonZeroU32::new(1),
                    },
                    WorkflowExecuteUpdateOptions::default(),
                )
                .await?;
            release_state
                .lock()
                .expect("lock")
                .page_release
                .remove(&Provider::AniList);
            page_release.notify_waiters();
            let outcome: RefreshAnimeOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
            Ok(())
        },
    )
    .await?;

    let fake_state = fake_ports.state.lock().expect("lock");
    let episode_batch = fake_state
        .started_batches
        .iter()
        .find(|batch| {
            batch
                .refresh_starts
                .contains(&RefreshTarget::new(EntityType::Episode, created_episode_id))
        })
        .expect("episode fan-out batch dispatched");
    assert_eq!(episode_batch.trigger, RefreshTrigger::Sweep);
    assert_eq!(episode_batch.priority, NonZeroU32::new(3));
    Ok(())
}

const SWEEP_TEST_NOW: i64 = 1_700_000_000;

/// Returns `offset_seconds` after `SWEEP_TEST_NOW`, with a sub-second part as PostgreSQL stores.
fn sweep_time(offset_seconds: i64) -> SystemTime {
    let seconds = u64::try_from(SWEEP_TEST_NOW + offset_seconds).expect("test time after 1970");
    UNIX_EPOCH + Duration::new(seconds, 387_537_000)
}

fn build_entity_page(
    provider: Provider,
    entity_type: EntityType,
    address: &str,
    fetched_at_epoch_seconds: Option<i64>,
    fetch_failed_at_epoch_seconds: Option<i64>,
    fetch_failures: i32,
) -> EntityPageSummary {
    EntityPageSummary {
        page_key: PageKey::new(provider, entity_type, address).expect("valid page key"),
        is_partial_source: false,
        fetched_at_epoch_seconds,
        is_dead: false,
        fetch_failed_at_epoch_seconds,
        fetch_failures,
        missing_last_at_epoch_seconds: None,
    }
}

fn build_anime_page(
    provider: Provider,
    address: &str,
    fetched_at_epoch_seconds: Option<i64>,
) -> EntityPageSummary {
    build_entity_page(
        provider,
        EntityType::Anime,
        address,
        fetched_at_epoch_seconds,
        None,
        0,
    )
}

fn days_ago(days: i64) -> i64 {
    SWEEP_TEST_NOW - days * 86_400
}

fn compute_refresh_after_seconds(
    pages: &[EntityPageSummary],
    cycle_fetch_results: &[(&EntityPageSummary, PageFetchResult)],
    settings: &RefreshSettings,
    is_full_run: bool,
) -> u64 {
    let results: BTreeMap<PageKey, PageFetchResult> = cycle_fetch_results
        .iter()
        .map(|(page, fetch_result)| (page.page_key.clone(), *fetch_result))
        .collect();
    compute_refresh_after(pages, &results, SWEEP_TEST_NOW, settings, is_full_run).as_secs()
}

#[test]
fn compute_refresh_after_full_run_without_failures_waits_whole_interval() {
    let settings = RefreshSettings::default();
    let stored_page = build_anime_page(Provider::Mal, "1", Some(days_ago(8)));
    let not_due_page = build_anime_page(Provider::Kitsu, "2", Some(days_ago(2)));
    let pages = [stored_page.clone(), not_due_page];
    assert_eq!(
        compute_refresh_after_seconds(
            &pages,
            &[(&stored_page, PageFetchResult::Stored)],
            &settings,
            true
        ),
        SEVEN_DAYS_SECONDS
    );
    assert_eq!(
        compute_refresh_after_seconds(&[], &[], &settings, true),
        SEVEN_DAYS_SECONDS
    );
    assert_eq!(
        compute_refresh_after_seconds(&[], &[], &settings, false),
        SEVEN_DAYS_SECONDS
    );
}

#[test]
fn compute_refresh_after_page_failed_in_cycle_waits_next_backoff() {
    let settings = RefreshSettings::default();
    let failed_page = build_anime_page(Provider::Mal, "1", Some(days_ago(8)));
    let stored_page = build_anime_page(Provider::Kitsu, "2", Some(days_ago(8)));
    let pages = [failed_page.clone(), stored_page.clone()];
    assert_eq!(
        compute_refresh_after_seconds(
            &pages,
            &[
                (&failed_page, PageFetchResult::Failed),
                (&stored_page, PageFetchResult::Stored)
            ],
            &settings,
            true
        ),
        2 * 3_600
    );

    let twice_failed_page = build_entity_page(
        Provider::Mal,
        EntityType::Anime,
        "3",
        None,
        Some(days_ago(1)),
        2,
    );
    assert_eq!(
        compute_refresh_after_seconds(
            std::slice::from_ref(&twice_failed_page),
            &[(&twice_failed_page, PageFetchResult::Failed)],
            &settings,
            true
        ),
        8 * 3_600
    );
}

#[test]
fn compute_refresh_after_failed_page_keeps_cadence_of_recent_fetch() {
    let settings = RefreshSettings::default();
    let failed_page = build_anime_page(Provider::Mal, "1", Some(days_ago(1)));
    assert_eq!(
        compute_refresh_after_seconds(
            std::slice::from_ref(&failed_page),
            &[(&failed_page, PageFetchResult::Failed)],
            &settings,
            true
        ),
        6 * SECONDS_PER_DAY_U64
    );
}

#[test]
fn compute_refresh_after_untouched_page_in_backoff_keeps_retry_time() {
    let settings = RefreshSettings::default();
    let backoff_page = build_entity_page(
        Provider::Kitsu,
        EntityType::Anime,
        "2",
        Some(days_ago(10)),
        Some(SWEEP_TEST_NOW - 3_600),
        2,
    );
    let stored_page = build_anime_page(Provider::Mal, "1", Some(days_ago(8)));
    let pages = [backoff_page, stored_page.clone()];
    for is_full_run in [true, false] {
        assert_eq!(
            compute_refresh_after_seconds(
                &pages,
                &[(&stored_page, PageFetchResult::Stored)],
                &settings,
                is_full_run
            ),
            3 * 3_600
        );
    }

    let expired_backoff_page = build_entity_page(
        Provider::Kitsu,
        EntityType::Anime,
        "4",
        Some(days_ago(31)),
        Some(days_ago(30)),
        1,
    );
    assert_eq!(
        compute_refresh_after_seconds(&[expired_backoff_page], &[], &settings, true),
        1
    );
}

#[test]
fn compute_refresh_after_partial_run_bounds_by_untouched_page_cadence() {
    let settings = RefreshSettings::default();
    let untouched_page = build_anime_page(Provider::Kitsu, "2", Some(days_ago(6)));
    assert_eq!(
        compute_refresh_after_seconds(std::slice::from_ref(&untouched_page), &[], &settings, false),
        SECONDS_PER_DAY_U64
    );
    assert_eq!(
        compute_refresh_after_seconds(&[untouched_page], &[], &settings, true),
        SEVEN_DAYS_SECONDS
    );

    let never_fetched_page = build_anime_page(Provider::Mal, "1", None);
    assert_eq!(
        compute_refresh_after_seconds(&[never_fetched_page], &[], &settings, false),
        1
    );
}

#[test]
fn compute_refresh_after_ignores_budgeted_fetcherless_dead_and_partial_pages() {
    let settings = RefreshSettings::default();
    let budgeted_work_page = build_entity_page(
        Provider::AniDb,
        EntityType::Anime,
        "1",
        None,
        Some(SWEEP_TEST_NOW - 60),
        3,
    );
    let budgeted_character_page =
        build_entity_page(Provider::AniDb, EntityType::Character, "9", None, None, 0);
    let fetcherless_page = build_anime_page(Provider::Ann, "2", None);
    let dead_page = EntityPageSummary {
        is_dead: true,
        ..build_anime_page(Provider::Mal, "3", None)
    };
    let partial_page = EntityPageSummary {
        is_partial_source: true,
        ..build_anime_page(Provider::Kitsu, "4", None)
    };
    let pages = [
        budgeted_work_page.clone(),
        budgeted_character_page,
        fetcherless_page,
        dead_page,
        partial_page,
    ];
    assert_eq!(
        compute_refresh_after_seconds(&pages, &[], &settings, false),
        SEVEN_DAYS_SECONDS
    );
    assert_eq!(
        compute_refresh_after_seconds(
            &pages,
            &[(&budgeted_work_page, PageFetchResult::Failed)],
            &settings,
            true
        ),
        SEVEN_DAYS_SECONDS
    );

    let unbudgeted_settings = RefreshSettings::default().with_budgeted_providers([]);
    assert_eq!(
        compute_refresh_after_seconds(&pages, &[], &unbudgeted_settings, true),
        8 * 3_600 - 60
    );
}

#[test]
fn compute_refresh_after_clamps_to_configured_interval() {
    let one_day_settings = RefreshSettings::default().with_refresh_after_days(1);
    let stored_page = build_anime_page(Provider::Mal, "1", Some(days_ago(3)));
    assert_eq!(
        compute_refresh_after_seconds(
            std::slice::from_ref(&stored_page),
            &[(&stored_page, PageFetchResult::Stored)],
            &one_day_settings,
            true
        ),
        SECONDS_PER_DAY_U64
    );
}

#[test]
fn refresh_settings_budgeted_providers_cover_work_and_character_pages() {
    let default_settings = RefreshSettings::default();
    assert_eq!(
        default_settings
            .budgeted_providers()
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![Provider::AniDb]
    );
    for entity_type in [EntityType::Anime, EntityType::Character] {
        let anidb_page = PageKey::new(Provider::AniDb, entity_type, "1").expect("valid key");
        assert!(default_settings.is_budgeted_page(&anidb_page));
    }
    let mal_page = PageKey::new(Provider::Mal, EntityType::Anime, "1").expect("valid key");
    assert!(!default_settings.is_budgeted_page(&mal_page));
    let kitsu_budget = default_settings
        .clone()
        .with_budgeted_providers([Provider::Kitsu, Provider::Kitsu]);
    assert_eq!(kitsu_budget.budgeted_providers().len(), 1);
    assert!(kitsu_budget.is_budgeted_page(
        &PageKey::new(Provider::Kitsu, EntityType::Episode, "229113").expect("valid key")
    ));
    assert_eq!(
        default_settings.refresh_after(),
        Duration::from_secs(SEVEN_DAYS_SECONDS)
    );

    let encoded = serde_json::to_value(&kitsu_budget).expect("encode settings");
    assert_eq!(encoded["budgeted_providers"], serde_json::json!(["kitsu"]));
    let decoded: RefreshSettings = serde_json::from_value(encoded).expect("decode settings");
    assert_eq!(decoded, kitsu_budget);

    let mut missing_budget = serde_json::to_value(&default_settings).expect("encode settings");
    missing_budget
        .as_object_mut()
        .expect("settings encode as an object")
        .remove("budgeted_providers");
    assert!(serde_json::from_value::<RefreshSettings>(missing_budget).is_err());
}

#[test]
fn bulk_refresh_settings_validate_page_size_age_and_pending_cap() {
    let defaults = BulkRefreshSettings::default();
    assert_eq!(defaults.page_size(), DEFAULT_SWEEP_PAGE_SIZE);
    assert_eq!(
        defaults.on_demand_refresh_age_years(),
        DEFAULT_ON_DEMAND_REFRESH_AGE_YEARS
    );
    assert_eq!(
        defaults.max_pending_bulk_refreshes(),
        DEFAULT_MAX_PENDING_BULK_REFRESHES
    );
    assert_eq!(BulkRefreshSettings::new(), defaults);

    for invalid_page_size in [0, u32::from(MAX_PAGE_SIZE) + 1] {
        let page_size_error = defaults
            .try_with_page_size(invalid_page_size)
            .expect_err("page size outside 1..=1000 rejected");
        assert_eq!(page_size_error.setting(), "page_size");
        assert_eq!(page_size_error.value(), i64::from(invalid_page_size));
        assert!(page_size_error.to_string().starts_with(&format!(
            "page_size must be between 1 and 1000, got {invalid_page_size}"
        )));
    }
    let edge_settings = defaults
        .try_with_page_size(1)
        .and_then(|settings| settings.try_with_page_size(u32::from(MAX_PAGE_SIZE)))
        .and_then(|settings| settings.try_with_on_demand_refresh_age_years(0))
        .and_then(|settings| {
            settings
                .try_with_on_demand_refresh_age_years(u32::from(MAX_ON_DEMAND_REFRESH_AGE_YEARS))
        })
        .and_then(|settings| settings.try_with_max_pending_bulk_refreshes(1))
        .expect("edge values accepted");
    assert_eq!(edge_settings.page_size(), u32::from(MAX_PAGE_SIZE));
    assert_eq!(
        edge_settings.on_demand_refresh_age_years(),
        u32::from(MAX_ON_DEMAND_REFRESH_AGE_YEARS)
    );
    assert_eq!(edge_settings.max_pending_bulk_refreshes(), 1);

    let age_error = defaults
        .try_with_on_demand_refresh_age_years(u32::from(MAX_ON_DEMAND_REFRESH_AGE_YEARS) + 1)
        .expect_err("age above 1000 rejected");
    assert_eq!(age_error.setting(), "on_demand_refresh_age_years");
    assert!(age_error.to_string().contains("between 0 and 1000"));

    let pending_error = defaults
        .try_with_max_pending_bulk_refreshes(0)
        .expect_err("zero pending cap rejected");
    assert_eq!(pending_error.setting(), "max_pending_bulk_refreshes");
    assert!(
        pending_error
            .to_string()
            .starts_with("max_pending_bulk_refreshes must be >= 1, got 0")
    );
    assert_ne!(pending_error, age_error);
    assert!(format!("{pending_error:?}").contains("maximum"));
}

#[test]
fn find_next_sweep_input_pages_works_then_episodes_then_characters() {
    let first_input = SweepCatalogueInput {
        due_before: Some(sweep_time(0)),
        ..SweepCatalogueInput::default()
    };
    assert_eq!(first_input.entity_type, SWEEP_ENTITY_TYPE_ORDER[0]);
    let cursor = DueCursor {
        next_refresh_at: Some(sweep_time(-10)),
        entity_id: Uuid::now_v7(),
    };

    let same_type_input =
        find_next_sweep_input(first_input, Some(cursor), 2).expect("cursor continues works");
    assert_eq!(same_type_input.entity_type, EntityType::Anime);
    assert_eq!(same_type_input.previous_page_cursor, Some(cursor));
    assert_eq!(same_type_input.due_before, Some(sweep_time(0)));
    assert_eq!(same_type_input.refreshes_started, 2);

    let episode_input =
        find_next_sweep_input(same_type_input, None, 3).expect("episodes follow works");
    assert_eq!(episode_input.entity_type, EntityType::Episode);
    assert_eq!(episode_input.previous_page_cursor, None);
    assert_eq!(episode_input.due_before, Some(sweep_time(0)));

    let character_input =
        find_next_sweep_input(episode_input, None, 4).expect("characters follow episodes");
    assert_eq!(character_input.entity_type, EntityType::Character);
    assert_eq!(find_next_sweep_input(character_input, None, 5), None);
    let next_character_page = find_next_sweep_input(character_input, Some(cursor), 5)
        .expect("cursor continues characters");
    assert_eq!(next_character_page.entity_type, EntityType::Character);
}

#[test]
fn sweep_payloads_round_trip_and_default_to_first_page() {
    let default_input: SweepCatalogueInput =
        serde_json::from_str("{}").expect("empty input decodes");
    assert_eq!(default_input, SweepCatalogueInput::default());
    assert_eq!(default_input.entity_type, EntityType::Anime);
    assert_eq!(default_input.due_before, None);
    assert_eq!(default_input.refreshes_started, 0);
    assert!(serde_json::from_str::<SweepCatalogueInput>(r#"{"unknown_field": 1}"#).is_err());

    let continued_input = SweepCatalogueInput {
        due_before: Some(sweep_time(0)),
        entity_type: EntityType::Episode,
        previous_page_cursor: Some(DueCursor {
            next_refresh_at: None,
            entity_id: Uuid::now_v7(),
        }),
        refreshes_started: 9,
    };
    let encoded = serde_json::to_string(&continued_input).expect("encode input");
    assert_eq!(
        serde_json::from_str::<SweepCatalogueInput>(&encoded).expect("decode input"),
        continued_input
    );

    let due_entity = DueEntity {
        entity_id: Uuid::now_v7(),
        next_refresh_at: Some(sweep_time(0)),
    };
    assert_eq!(
        due_entity.to_cursor(),
        DueCursor {
            next_refresh_at: Some(sweep_time(0)),
            entity_id: due_entity.entity_id,
        }
    );

    let record_input = serde_json::to_value(RecordRefreshInput {
        entity_type: EntityType::Anime,
        entity_id: Uuid::nil(),
        outcome: RefreshOutcome::Succeeded,
        refresh_after: Duration::from_secs(90),
        loaded_version: Some(4),
        has_nothing_to_merge: true,
    })
    .expect("encode record input");
    assert_eq!(record_input["refresh_after_seconds"], 90);
    assert_eq!(record_input["loaded_version"], 4);
    assert_eq!(record_input["has_nothing_to_merge"], true);
}

#[test]
fn build_running_refreshes_query_names_trigger_and_refresh_workflow_types_only() {
    for trigger in [RefreshTrigger::Sweep, RefreshTrigger::Seed] {
        assert_eq!(
            build_running_refreshes_query(trigger),
            format!(
                "RefreshTrigger = '{trigger}' AND ExecutionStatus = 'Running' AND WorkflowType IN \
                 ('RefreshAnimeWorkflow', 'RefreshEpisodeWorkflow', 'RefreshCharacterWorkflow')"
            )
        );
    }
}

#[test]
fn start_entity_workflows_input_target_count_sums_every_dispatch_kind() {
    let input = StartEntityWorkflowsInput {
        refresh_starts: vec![
            RefreshTarget::new(EntityType::Anime, Uuid::now_v7()),
            RefreshTarget::new(EntityType::Character, Uuid::now_v7()),
        ],
        merge_requests: vec![RefreshTarget::new(EntityType::Episode, Uuid::now_v7())],
        fetch_requests: vec![EntityFetchTarget {
            target: RefreshTarget::new(EntityType::Character, Uuid::now_v7()),
            fetch: FetchRequestedUpdate::default(),
        }],
        episode_tracking_starts: vec![TrackEpisodeInput {
            anime_id: Uuid::now_v7(),
            episode_number: 1,
            expected_air_at: SystemTime::UNIX_EPOCH,
        }],
        page_requests: vec![BudgetedPage {
            page_key: PageKey::new(Provider::AniDb, EntityType::Anime, "1").expect("valid key"),
            anime_id: Uuid::now_v7(),
        }],
        synopsis_anime_id: Some(Uuid::now_v7()),
        ..StartEntityWorkflowsInput::default()
    };
    assert_eq!(input.target_count(), 7);
    assert_eq!(StartEntityWorkflowsInput::default().target_count(), 0);
}

fn build_due_entity(next_refresh_at: Option<SystemTime>) -> DueEntity {
    DueEntity {
        entity_id: Uuid::now_v7(),
        next_refresh_at,
    }
}

fn build_bulk_activity_environment(
    fake: &FakePorts,
    bulk_refresh_settings: BulkRefreshSettings,
) -> ActivityEnvironment {
    ensure_tracing_enabled();
    ActivityEnvironment::builder()
        .register_activities(UpdateServiceActivities::with_settings(
            UpdateServicePorts::new(fake.clone(), fake.clone()),
            fast_refresh_settings(4),
            bulk_refresh_settings,
            EpisodeTrackingSettings::default(),
        ))
        .build()
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one environment pages full, last, empty and slot-limited pages in turn"
)]
async fn start_due_refreshes_pages_with_cursor_and_starts_sweep_refreshes() {
    let fake = FakePorts::default();
    let first_due = build_due_entity(None);
    let second_due = build_due_entity(Some(sweep_time(-50)));
    let third_due = build_due_entity(Some(sweep_time(-10)));
    fake.state
        .lock()
        .expect("lock")
        .due_entities
        .insert(EntityType::Anime, vec![first_due, second_due, third_due]);
    let bulk_settings = BulkRefreshSettings::default()
        .try_with_page_size(2)
        .and_then(|settings| settings.try_with_on_demand_refresh_age_years(25))
        .expect("valid sweep settings");
    let env = build_bulk_activity_environment(&fake, bulk_settings);

    let first_page = env
        .run(
            UpdateServiceActivities::start_due_refreshes,
            StartDueRefreshesInput {
                entity_type: EntityType::Anime,
                due_before: sweep_time(0),
                previous_page_cursor: None,
                remaining_capacity: 500,
            },
        )
        .await
        .expect("first page starts");
    assert_eq!(first_page.refreshes_started, 2);
    assert_eq!(first_page.next_page_cursor, Some(second_due.to_cursor()));

    let last_page = env
        .run(
            UpdateServiceActivities::start_due_refreshes,
            StartDueRefreshesInput {
                entity_type: EntityType::Anime,
                due_before: sweep_time(0),
                previous_page_cursor: first_page.next_page_cursor,
                remaining_capacity: 500,
            },
        )
        .await
        .expect("last page starts");
    assert_eq!(last_page.refreshes_started, 1);
    assert_eq!(last_page.next_page_cursor, None);

    let empty_page = env
        .run(
            UpdateServiceActivities::start_due_refreshes,
            StartDueRefreshesInput {
                entity_type: EntityType::Anime,
                due_before: sweep_time(0),
                previous_page_cursor: Some(third_due.to_cursor()),
                remaining_capacity: 500,
            },
        )
        .await
        .expect("empty page succeeds");
    assert_eq!(empty_page.refreshes_started, 0);
    assert_eq!(empty_page.next_page_cursor, None);

    let slot_limited_page = env
        .run(
            UpdateServiceActivities::start_due_refreshes,
            StartDueRefreshesInput {
                entity_type: EntityType::Anime,
                due_before: sweep_time(0),
                previous_page_cursor: None,
                remaining_capacity: 1,
            },
        )
        .await
        .expect("slot-limited page starts");
    assert_eq!(slot_limited_page.refreshes_started, 1);
    assert_eq!(
        slot_limited_page.next_page_cursor,
        Some(first_due.to_cursor())
    );

    let state = fake.state.lock().expect("lock");
    assert_eq!(state.due_requests.len(), 4);
    assert!(state.due_requests.iter().all(|request| {
        request.entity_type == EntityType::Anime
            && request.due_before == sweep_time(0)
            && request.on_demand_refresh_age_years == 25
            && request.merge_version == 4
    }));
    assert_eq!(
        state
            .due_requests
            .iter()
            .map(|request| request.page_size)
            .collect::<Vec<_>>(),
        vec![2, 2, 2, 1]
    );
    assert_eq!(state.due_requests[0].previous_page_cursor, None);
    assert_eq!(
        state.due_requests[1].previous_page_cursor,
        Some(second_due.to_cursor())
    );
    assert_eq!(state.started_batches.len(), 3);
    assert_eq!(
        state.started_batches[0].refresh_starts,
        vec![
            RefreshTarget::new(EntityType::Anime, first_due.entity_id),
            RefreshTarget::new(EntityType::Anime, second_due.entity_id),
        ]
    );
    assert_eq!(
        state.started_batches[1].refresh_starts,
        vec![RefreshTarget::new(EntityType::Anime, third_due.entity_id)]
    );
    assert!(state.started_batches.iter().all(|batch| {
        batch.trigger == RefreshTrigger::Sweep
            && batch.priority.is_none()
            && batch.merge_requests.is_empty()
    }));
}

#[tokio::test]
async fn start_due_refreshes_refused_listing_returns_non_retryable_failure() {
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").list_due_entities_fail = true;
    let env = build_bulk_activity_environment(&fake, BulkRefreshSettings::default());
    let error = env
        .run(
            UpdateServiceActivities::start_due_refreshes,
            StartDueRefreshesInput {
                entity_type: EntityType::Character,
                due_before: sweep_time(0),
                previous_page_cursor: None,
                remaining_capacity: 500,
            },
        )
        .await
        .expect_err("refused listing fails the activity");
    assert!(matches!(
        error,
        ActivityEnvironmentError::Activity(ActivityError::Application(ref failure))
            if failure.is_non_retryable()
    ));
    assert_eq!(fake.state.lock().expect("lock").started_batches.len(), 0);
}

#[tokio::test]
async fn signal_requested_merges_signals_one_page_under_review_trigger() {
    let fake = FakePorts::default();
    let character_ids = [Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7()];
    fake.state
        .lock()
        .expect("lock")
        .requested_merges
        .insert(EntityType::Character, character_ids.to_vec());
    let env = build_bulk_activity_environment(
        &fake,
        BulkRefreshSettings::default()
            .try_with_page_size(2)
            .expect("valid page size"),
    );

    let signalled_count = env
        .run(
            UpdateServiceActivities::signal_requested_merges,
            SignalRequestedMergesInput {
                entity_type: EntityType::Character,
                remaining_capacity: 500,
            },
        )
        .await
        .expect("requested merges signalled");
    assert_eq!(signalled_count, 2);
    let episode_count = env
        .run(
            UpdateServiceActivities::signal_requested_merges,
            SignalRequestedMergesInput {
                entity_type: EntityType::Episode,
                remaining_capacity: 500,
            },
        )
        .await
        .expect("no requested merges is not an error");
    assert_eq!(episode_count, 0);
    let zero_capacity_count = env
        .run(
            UpdateServiceActivities::signal_requested_merges,
            SignalRequestedMergesInput {
                entity_type: EntityType::Character,
                remaining_capacity: 0,
            },
        )
        .await
        .expect("zero capacity returns zero without listing");
    assert_eq!(zero_capacity_count, 0);

    let state = fake.state.lock().expect("lock");
    assert_eq!(
        state.requested_merge_limits,
        vec![(EntityType::Character, 2), (EntityType::Episode, 2)]
    );
    assert_eq!(state.started_batches.len(), 1);
    assert_eq!(
        state.started_batches[0].merge_requests,
        vec![
            RefreshTarget::new(EntityType::Character, character_ids[0]),
            RefreshTarget::new(EntityType::Character, character_ids[1]),
        ]
    );
    assert_eq!(state.started_batches[0].refresh_starts.len(), 0);
    assert_eq!(state.started_batches[0].trigger, RefreshTrigger::Review);
}

#[tokio::test]
async fn count_remaining_refresh_capacity_returns_starts_left_below_pending_cap() {
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").running_refresh_counts = VecDeque::from([2, 3, 4, 0]);
    let env = build_bulk_activity_environment(
        &fake,
        BulkRefreshSettings::default()
            .try_with_max_pending_bulk_refreshes(3)
            .expect("valid pending cap"),
    );
    let triggers = [
        RefreshTrigger::Sweep,
        RefreshTrigger::Seed,
        RefreshTrigger::Sweep,
        RefreshTrigger::Seed,
    ];
    let mut remaining_capacity = Vec::new();
    for trigger in triggers {
        remaining_capacity.push(
            env.run(
                UpdateServiceActivities::count_remaining_bulk_capacity,
                CountBulkCapacityInput {
                    trigger,
                    counted_runs: CountedRuns::Refreshes,
                },
            )
            .await
            .expect("remaining capacity counted"),
        );
    }
    assert_eq!(remaining_capacity, vec![1, 0, 0, 3]);
    assert_eq!(
        fake.state.lock().expect("lock").counted_triggers,
        triggers.to_vec()
    );
}

async fn run_sweep_workflow(
    client: &Client,
    workflow_id: &str,
) -> anyhow::Result<SweepCatalogueOutcome> {
    let handle = client
        .start_workflow(
            SweepCatalogueWorkflow::run,
            SweepCatalogueInput::default(),
            WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id).build(),
        )
        .await?;
    Ok(tokio::time::timeout(
        BULK_CAPACITY_CHECK_INTERVAL + TEST_WAIT,
        handle.get_result(WorkflowGetResultOptions::default()),
    )
    .await??)
}

#[tokio::test]
async fn sweep_catalogue_workflow_pages_every_entity_type_and_continues_as_new()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    let anime_due = [
        build_due_entity(None),
        build_due_entity(Some(sweep_time(0))),
        build_due_entity(Some(sweep_time(1))),
    ];
    let episode_due = build_due_entity(None);
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .due_entities
            .insert(EntityType::Anime, anime_due.to_vec());
        guard
            .due_entities
            .insert(EntityType::Episode, vec![episode_due]);
    }
    let bulk_settings = BulkRefreshSettings::default()
        .try_with_page_size(2)
        .expect("valid page size");

    let outcome = run_with_bulk_workers(
        "test-sweep",
        fake.clone(),
        fast_refresh_settings(1),
        BulkWorkerSetup {
            bulk_refresh_settings: bulk_settings,
            ..BulkWorkerSetup::default()
        },
        &[],
        None,
        |client| async move { run_sweep_workflow(&client, "sweep-catalogue-test").await },
    )
    .await?;
    ensure!(outcome.refreshes_started == 4);

    let state = fake.state.lock().expect("lock");
    let requested_pages: Vec<(EntityType, Option<Uuid>)> = state
        .due_requests
        .iter()
        .map(|request| {
            (
                request.entity_type,
                request.previous_page_cursor.map(|cursor| cursor.entity_id),
            )
        })
        .collect();
    ensure!(
        requested_pages
            == vec![
                (EntityType::Anime, None),
                (EntityType::Anime, Some(anime_due[1].entity_id)),
                (EntityType::Episode, None),
                (EntityType::Character, None),
            ]
    );
    let cutoff = state.due_requests[0].due_before;
    ensure!(cutoff > UNIX_EPOCH);
    ensure!(
        state
            .due_requests
            .iter()
            .all(|request| request.due_before == cutoff)
    );
    let started_targets: Vec<Vec<RefreshTarget>> = state
        .started_batches
        .iter()
        .map(|batch| batch.refresh_starts.clone())
        .collect();
    ensure!(
        started_targets
            == vec![
                vec![
                    RefreshTarget::new(EntityType::Anime, anime_due[0].entity_id),
                    RefreshTarget::new(EntityType::Anime, anime_due[1].entity_id),
                ],
                vec![RefreshTarget::new(
                    EntityType::Anime,
                    anime_due[2].entity_id
                )],
                vec![RefreshTarget::new(
                    EntityType::Episode,
                    episode_due.entity_id
                )],
            ]
    );
    ensure!(
        state
            .started_batches
            .iter()
            .all(|batch| batch.trigger == RefreshTrigger::Sweep)
    );
    ensure!(state.counted_triggers == vec![RefreshTrigger::Sweep; 4]);
    Ok(())
}

async fn set_current_build(client: &Client, build_id: &str) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + TEST_WAIT;
    loop {
        let request = SetWorkerDeploymentCurrentVersionRequest {
            namespace: client.namespace(),
            deployment_name: build_deployment(build_id).deployment_name,
            build_id: build_id.to_owned(),
            ..SetWorkerDeploymentCurrentVersionRequest::default()
        };
        let set_outcome = client
            .connection()
            .workflow_service()
            .set_worker_deployment_current_version(Request::new(request))
            .await;
        match set_outcome {
            Ok(_) => return Ok(()),
            Err(status) if tokio::time::Instant::now() >= deadline => return Err(status.into()),
            Err(_) => tokio::time::sleep(Duration::from_millis(200)).await,
        }
    }
}

/// Runs `checks` while two builds of every workflow queue poll, with the first one current.
async fn run_with_two_builds<F, Fut>(fake: &FakePorts, checks: F) -> anyhow::Result<()>
where
    F: FnOnce(Client) -> Fut,
    Fut: Future<Output = anyhow::Result<()>>,
{
    let environment = start_local_environment_with_dynamic_config(None, &[]).await?;
    let client = environment.client().clone();
    let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;
    let mut workers = Vec::new();
    for build_id in [FIRST_BUILD, SECOND_BUILD] {
        let config = UpdateServiceWorkerConfig {
            deployment_version: build_deployment(build_id),
            versioning_behavior: Some(VersioningBehavior::Pinned),
            graceful_shutdown_period: Some(Duration::from_secs(2)),
            ports: UpdateServicePorts::new(fake.clone(), fake.clone()),
            refresh_settings: fast_refresh_settings(1),
            bulk_refresh_settings: BulkRefreshSettings::default(),
            episode_tracking_settings: EpisodeTrackingSettings::default(),
            anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
        };
        for queue_spec in [
            WorkerQueueSpec::UpdateService,
            WorkerQueueSpec::EpisodeTracking,
            WorkerQueueSpec::Provider(Provider::AniDb),
        ] {
            workers.push(Worker::new(
                &runtime,
                client.clone(),
                build_update_service_worker_options(queue_spec, &config)?,
            )?);
        }
    }

    let (stop_tx, stop_rx) = watch::channel(false);
    let worker_runs = workers.into_iter().map(|worker| {
        let mut stop = stop_rx.clone();
        async move {
            worker
                .run_until(async move {
                    let _ = stop.wait_for(|stopping| *stopping).await;
                })
                .await
        }
    });
    let stopped_checks = async {
        let check_outcome = tokio::time::timeout(TEST_WAIT * 2, async {
            set_current_build(&client, FIRST_BUILD).await?;
            checks(client.clone()).await
        })
        .await;
        stop_tx.send_replace(true);
        check_outcome?
    };
    let (check_outcome, worker_results) = tokio::join!(stopped_checks, join_all(worker_runs));
    for worker_result in worker_results {
        worker_result?;
    }
    check_outcome?;
    environment.shutdown().await?;
    Ok(())
}

const FIRST_BUILD: &str = "build-v1";
const SECOND_BUILD: &str = "build-v2";

/// Reads the build that ran the last workflow task of `workflow_id`'s latest run.
async fn read_last_build<W: temporalio_common::HasWorkflowDefinition>(
    client: &Client,
    workflow_id: &str,
) -> anyhow::Result<Option<String>> {
    let description = client
        .get_workflow_handle::<W>(workflow_id)
        .describe(WorkflowDescribeOptions::default())
        .await?;
    Ok(description
        .raw_description
        .workflow_execution_info
        .and_then(|execution| execution.versioning_info)
        .and_then(|versioning| versioning.deployment_version)
        .map(|version| version.build_id))
}

#[tokio::test]
async fn sweep_catalogue_workflow_deploy_during_sweep_continues_on_new_build() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    // Long enough for the deploy to land while the sweep's first run lists its page.
    fake.state.lock().expect("lock").list_delay = Duration::from_secs(3);

    let shared_fake = fake.clone();
    run_with_two_builds(&fake, |client| async move {
        let fake = shared_fake;
        let workflow_id = "sweep-deploy-test";
        let handle = client
            .start_workflow(
                SweepCatalogueWorkflow::run,
                SweepCatalogueInput::default(),
                WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id).build(),
            )
            .await?;
        while fake.state.lock().expect("lock").due_requests.is_empty() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        set_current_build(&client, SECOND_BUILD).await?;
        handle
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        let last_build = read_last_build::<SweepCatalogueWorkflow>(&client, workflow_id).await?;
        ensure!(last_build.as_deref() == Some(SECOND_BUILD));
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_deploy_during_fetch_continues_on_new_build()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    let fetch_started = Arc::new(Notify::new());
    let fetch_release = Arc::new(Notify::new());
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .page_started
            .insert(Provider::AniDb, fetch_started.clone());
        guard
            .page_release
            .insert(Provider::AniDb, fetch_release.clone());
    }

    run_with_two_builds(&fake, |client| async move {
        let workflow_id = build_budgeted_fetch_workflow_id(Provider::AniDb);
        let input = FetchBudgetedPagesInput {
            requested_pages: vec![BudgetedPage {
                page_key: PageKey::new(Provider::AniDb, EntityType::Anime, "23")?,
                anime_id: Uuid::now_v7(),
            }],
            ..FetchBudgetedPagesInput::new(Provider::AniDb)
        };
        client
            .start_workflow(
                FetchBudgetedPagesWorkflow::run,
                input,
                WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id.clone()).build(),
            )
            .await?;
        fetch_started.notified().await;
        set_current_build(&client, SECOND_BUILD).await?;
        fetch_release.notify_one();
        while read_last_build::<FetchBudgetedPagesWorkflow>(&client, &workflow_id)
            .await?
            .as_deref()
            != Some(SECOND_BUILD)
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok(())
    })
    .await
}

#[tokio::test]
async fn track_episode_workflow_deploy_while_tracker_sleeps_wakes_on_new_build()
-> anyhow::Result<()> {
    let fake = FakePorts::default();

    run_with_two_builds(&fake, |client| async move {
        let workflow_id = "track-episode-deploy-test";
        let handle = client
            .start_workflow(
                TrackEpisodeWorkflow::run,
                TrackEpisodeInput {
                    anime_id: Uuid::now_v7(),
                    episode_number: 1,
                    expected_air_at: SystemTime::now() + Duration::from_secs(6),
                },
                WorkflowStartOptions::new(EPISODE_TRACKING_TASK_QUEUE, workflow_id).build(),
            )
            .await?;
        while read_last_build::<TrackEpisodeWorkflow>(&client, workflow_id)
            .await?
            .as_deref()
            != Some(FIRST_BUILD)
        {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        set_current_build(&client, SECOND_BUILD).await?;
        handle
            .get_result(WorkflowGetResultOptions::default())
            .await?;
        let last_build = read_last_build::<TrackEpisodeWorkflow>(&client, workflow_id).await?;
        ensure!(last_build.as_deref() == Some(SECOND_BUILD));
        Ok(())
    })
    .await
}

#[tokio::test]
async fn sweep_catalogue_workflow_waits_while_pending_refreshes_fill_cap() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    let anime_due = build_due_entity(None);
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .due_entities
            .insert(EntityType::Anime, vec![anime_due]);
        guard.running_refresh_counts =
            VecDeque::from([usize::try_from(DEFAULT_MAX_PENDING_BULK_REFRESHES)
                .expect("pending cap fits usize")]);
    }

    let outcome = run_with_workers(
        "test-sweep-wait",
        fake.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move { run_sweep_workflow(&client, "sweep-catalogue-wait-test").await },
    )
    .await?;
    ensure!(outcome.refreshes_started == 1);

    let state = fake.state.lock().expect("lock");
    ensure!(state.counted_triggers.len() == 4);
    ensure!(state.due_requests.len() == 3);
    ensure!(state.started_batches.len() == 1);
    Ok(())
}

#[tokio::test]
async fn sweep_catalogue_workflow_fails_when_due_listing_is_refused() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").list_due_entities_fail = true;

    let sweep_outcome =
        run_with_workers(
            "test-sweep-refused",
            fake.clone(),
            fast_refresh_settings(1),
            &[],
            None,
            |client| async move {
                Ok(run_sweep_workflow(&client, "sweep-catalogue-refused-test").await)
            },
        )
        .await?;
    ensure!(sweep_outcome.is_err());
    let state = fake.state.lock().expect("lock");
    ensure!(state.due_requests.len() == 1);
    ensure!(state.started_batches.is_empty());
    Ok(())
}

#[tokio::test]
async fn requested_merges_workflow_signals_every_entity_type() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    let anime_id = Uuid::now_v7();
    let character_ids = [Uuid::now_v7(), Uuid::now_v7()];
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .requested_merges
            .insert(EntityType::Anime, vec![anime_id]);
        guard
            .requested_merges
            .insert(EntityType::Character, character_ids.to_vec());
    }

    let outcome = run_with_workers(
        "test-requested-merges",
        fake.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RequestedMergesWorkflow::run,
                    (),
                    WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, "requested-merges-test")
                        .build(),
                )
                .await?;
            let result: RequestedMergesOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;
    ensure!(outcome.merges_requested == 3);

    let state = fake.state.lock().expect("lock");
    ensure!(
        state.requested_merge_limits
            == vec![
                (EntityType::Anime, DEFAULT_SWEEP_PAGE_SIZE),
                (EntityType::Episode, DEFAULT_SWEEP_PAGE_SIZE),
                (EntityType::Character, DEFAULT_SWEEP_PAGE_SIZE),
            ]
    );
    let merge_batches: Vec<Vec<RefreshTarget>> = state
        .started_batches
        .iter()
        .map(|batch| batch.merge_requests.clone())
        .collect();
    ensure!(
        merge_batches
            == vec![
                vec![RefreshTarget::new(EntityType::Anime, anime_id)],
                vec![
                    RefreshTarget::new(EntityType::Character, character_ids[0]),
                    RefreshTarget::new(EntityType::Character, character_ids[1]),
                ],
            ]
    );
    ensure!(
        state
            .started_batches
            .iter()
            .all(|batch| batch.trigger == RefreshTrigger::Review)
    );
    Ok(())
}

#[tokio::test]
async fn requested_merges_workflow_caps_signals_to_remaining_review_capacity_and_stops_when_full()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    let anime_ids = [Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7()];
    let episode_id = Uuid::now_v7();
    let full_cap = usize::try_from(DEFAULT_MAX_PENDING_BULK_REFRESHES).expect("cap fits usize");
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .requested_merges
            .insert(EntityType::Anime, anime_ids.to_vec());
        guard
            .requested_merges
            .insert(EntityType::Episode, vec![episode_id]);
        // First entity type (Anime) sees 2 slots remaining; second (Episode) sees the cap full.
        guard.running_refresh_counts = VecDeque::from([full_cap - 2, full_cap]);
    }

    let outcome = run_with_workers(
        "test-requested-merges-cap",
        fake.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    RequestedMergesWorkflow::run,
                    (),
                    WorkflowStartOptions::new(
                        UPDATE_SERVICE_TASK_QUEUE,
                        "requested-merges-cap-test",
                    )
                    .build(),
                )
                .await?;
            let result: RequestedMergesOutcome = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await??;
            Ok(result)
        },
    )
    .await?;

    ensure!(outcome.merges_requested == 2);
    let state = fake.state.lock().expect("lock");
    ensure!(state.requested_merge_limits == vec![(EntityType::Anime, 2)]);
    ensure!(
        state.counted_triggers == vec![RefreshTrigger::Review, RefreshTrigger::Review],
        "expected capacity checks for Review trigger, got {:?}",
        state.counted_triggers
    );
    Ok(())
}

async fn run_refresh_and_wait<W>(
    client: &Client,
    workflow: W,
    entity_type: EntityType,
    input: &RefreshEntityInput,
) -> anyhow::Result<W::Output>
where
    W: temporalio_common::HasWorkflowDefinition<Input = RawValue>,
    W::Output: temporalio_common::data_converters::TemporalDeserializable + Send + 'static,
{
    let handle = client
        .start_workflow(
            workflow,
            encode_raw(client, input),
            WorkflowStartOptions::new(
                UPDATE_SERVICE_TASK_QUEUE,
                build_refresh_entity_workflow_id(entity_type, input.entity_id),
            )
            .build(),
        )
        .await?;
    Ok(tokio::time::timeout(
        TEST_WAIT,
        handle.get_result(WorkflowGetResultOptions::default()),
    )
    .await??)
}

#[tokio::test]
async fn refresh_anime_workflow_skips_budgeted_pages_and_records_full_interval()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").pages = RefreshState {
        pages: vec![
            build_anime_page(Provider::Mal, "1", None),
            build_anime_page(Provider::AniDb, "2", None),
        ],
        merge_version: Some(1),
        version: 1,
        is_merge_requested: false,
    };
    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-budgeted-anime",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal, Provider::AniDb],
        None,
        |client| async move {
            run_refresh_and_wait(
                &client,
                RefreshAnimeWorkflow::run,
                EntityType::Anime,
                &RefreshEntityInput {
                    entity_id: anime_id,
                    trigger: RefreshTrigger::Sweep,
                    ..RefreshEntityInput::default()
                },
            )
            .await
        },
    )
    .await?;
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    let state = fake.state.lock().expect("lock");
    ensure!(
        state
            .started_batches
            .iter()
            .all(|batch| batch.page_requests.is_empty())
    );
    ensure!(
        state
            .fetch_calls
            .iter()
            .map(|(page_key, _)| page_key.provider())
            .collect::<Vec<_>>()
            == vec![Provider::Mal]
    );
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Anime,
                anime_id,
                RefreshOutcome::Succeeded,
                SEVEN_DAYS_SECONDS
            )]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_user_trigger_requests_due_budgeted_pages_even_when_refused()
-> anyhow::Result<()> {
    for is_request_refused in [false, true] {
        let fake = FakePorts::default();
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.page_request_failures_left = if is_request_refused { usize::MAX } else { 0 };
            guard.pages = RefreshState {
                pages: vec![
                    build_anime_page(Provider::Mal, "1", None),
                    build_anime_page(Provider::AniDb, "2", None),
                ],
                merge_version: Some(1),
                version: 1,
                is_merge_requested: false,
            };
        }
        let anime_id = Uuid::now_v7();
        let outcome = run_with_workers(
            "test-user-budgeted-anime",
            fake.clone(),
            fast_refresh_settings(1),
            &[Provider::Mal, Provider::AniDb],
            None,
            |client| async move {
                run_refresh_and_wait(
                    &client,
                    RefreshAnimeWorkflow::run,
                    EntityType::Anime,
                    &RefreshEntityInput {
                        entity_id: anime_id,
                        trigger: RefreshTrigger::User,
                        ..RefreshEntityInput::default()
                    },
                )
                .await
            },
        )
        .await?;
        ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
        ensure!(outcome.pages_refreshed == 1 && outcome.merges_run == 1);
        let state = fake.state.lock().expect("lock");
        let page_requests: Vec<_> = state
            .started_batches
            .iter()
            .flat_map(|batch| batch.page_requests.clone())
            .collect();
        ensure!(
            page_requests
                == vec![BudgetedPage {
                    page_key: PageKey::new(Provider::AniDb, EntityType::Anime, "2")?,
                    anime_id,
                }]
        );
    }
    Ok(())
}

#[test]
fn budgeted_pages_wait_after_not_found_while_other_providers_stay_due() {
    let now = 1_700_000_000;
    let settings = RefreshSettings::default();
    let missing_page = |provider, days_ago: i64| EntityPageSummary {
        missing_last_at_epoch_seconds: Some(now - days_ago * 86_400),
        ..build_anime_page(provider, "41", None)
    };

    let mal_missing_yesterday = missing_page(Provider::Mal, 1);
    assert!(is_page_due(&mal_missing_yesterday, now, 7));
    assert_eq!(
        select_pages_to_refresh(&[mal_missing_yesterday], now, &settings, &[], true).len(),
        1
    );

    let anime_id = Uuid::now_v7();
    assert_eq!(
        select_due_budgeted_pages(
            anime_id,
            &[missing_page(Provider::AniDb, 1)],
            now,
            &settings
        ),
        Vec::new()
    );
    assert!(has_recent_missing_answer(
        &missing_page(Provider::AniDb, 6),
        now,
        7
    ));
    assert_eq!(
        select_due_budgeted_pages(
            anime_id,
            &[missing_page(Provider::AniDb, 7)],
            now,
            &settings
        ),
        vec![BudgetedPage {
            page_key: PageKey::new(Provider::AniDb, EntityType::Anime, "41").expect("valid key"),
            anime_id,
        }]
    );
}

fn list_page_requests(fake: &FakePorts) -> Vec<BudgetedPage> {
    let state = fake.state.lock().expect("lock");
    state
        .started_batches
        .iter()
        .flat_map(|batch| batch.page_requests.clone())
        .collect()
}

#[tokio::test]
async fn refresh_anime_workflow_user_opened_during_sweep_refresh_sends_pages_once_and_retries_failed_send()
-> anyhow::Result<()> {
    for first_send_failures in [0, 1] {
        let fake = FakePorts::default();
        let mal_started = Arc::new(Notify::new());
        let mal_release = Arc::new(Notify::new());
        {
            let mut guard = fake.state.lock().expect("lock");
            guard.page_request_failures_left = first_send_failures;
            guard.pages = RefreshState {
                pages: vec![
                    build_anime_page(Provider::Mal, "1", None),
                    build_anime_page(Provider::AniDb, "2", None),
                ],
                merge_version: Some(1),
                version: 1,
                is_merge_requested: false,
            };
            guard
                .page_started
                .insert(Provider::Mal, mal_started.clone());
            guard
                .page_release
                .insert(Provider::Mal, mal_release.clone());
        }
        let anime_id = Uuid::now_v7();
        let shared_fake = fake.clone();
        let outcome = run_with_workers(
            "test-user-opened",
            fake.clone(),
            fast_refresh_settings(1),
            &[Provider::Mal, Provider::AniDb],
            None,
            |client| async move {
                let fake = shared_fake;
                let workflow_id = build_refresh_anime_workflow_id(anime_id);
                let handle = client
                    .start_workflow(
                        RefreshAnimeWorkflow::run,
                        encode_raw(
                            &client,
                            &RefreshEntityInput {
                                entity_id: anime_id,
                                trigger: RefreshTrigger::Sweep,
                                ..RefreshEntityInput::default()
                            },
                        ),
                        WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id).build(),
                    )
                    .await?;
                mal_started.notified().await;
                ensure!(list_page_requests(&fake).is_empty());
                for sent_visits in 1..=2 {
                    handle
                        .signal(
                            RefreshAnimeWorkflow::user_opened,
                            (),
                            WorkflowSignalOptions::default(),
                        )
                        .await?;
                    let expected_sends = sent_visits.min(1 + first_send_failures);
                    tokio::time::timeout(TEST_WAIT, async {
                        while list_page_requests(&fake).len() < expected_sends {
                            tokio::time::sleep(Duration::from_millis(20)).await;
                        }
                    })
                    .await?;
                }
                ensure!(fake.state.lock().expect("lock").merge_calls == 0);
                mal_release.notify_one();
                Ok(tokio::time::timeout(
                    TEST_WAIT,
                    handle.get_result(WorkflowGetResultOptions::default()),
                )
                .await??)
            },
        )
        .await?;
        ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
        ensure!(outcome.pages_refreshed == 1 && outcome.merges_run == 1);
        let anidb_request = BudgetedPage {
            page_key: PageKey::new(Provider::AniDb, EntityType::Anime, "2")?,
            anime_id,
        };
        ensure!(list_page_requests(&fake) == vec![anidb_request; 1 + first_send_failures]);
        let state = fake.state.lock().expect("lock");
        ensure!(state.fetch_calls.len() == 1);
        ensure!(
            state
                .fetch_calls
                .iter()
                .map(|(page_key, _)| page_key.provider())
                .collect::<Vec<_>>()
                == vec![Provider::Mal]
        );
    }
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_user_opened_with_start_requests_only_due_budgeted_pages()
-> anyhow::Result<()> {
    let now_epoch_seconds = i64::try_from(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())?;
    for (anidb_page, expected_request_count) in [
        (build_anime_page(Provider::AniDb, "2", None), 1),
        (
            build_anime_page(Provider::AniDb, "2", Some(now_epoch_seconds - 60)),
            0,
        ),
        (
            EntityPageSummary {
                missing_last_at_epoch_seconds: Some(now_epoch_seconds - 60),
                ..build_anime_page(Provider::AniDb, "2", None)
            },
            0,
        ),
    ] {
        let fake = FakePorts::default();
        fake.state.lock().expect("lock").pages = RefreshState {
            pages: vec![anidb_page],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
        let anime_id = Uuid::now_v7();
        run_with_workers(
            "test-user-opened-with-start",
            fake.clone(),
            fast_refresh_settings(1),
            &[Provider::AniDb],
            None,
            |client| async move {
                let workflow_id = build_refresh_anime_workflow_id(anime_id);
                client
                    .signal_with_start_workflow(
                        RefreshAnimeWorkflow::run,
                        encode_raw(
                            &client,
                            &RefreshEntityInput {
                                entity_id: anime_id,
                                trigger: RefreshTrigger::Sweep,
                                ..RefreshEntityInput::default()
                            },
                        ),
                        RefreshAnimeWorkflow::user_opened,
                        (),
                        WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id.clone())
                            .build(),
                    )
                    .await?;
                tokio::time::timeout(
                    TEST_WAIT,
                    client
                        .get_workflow_handle::<RefreshAnimeWorkflow>(workflow_id)
                        .get_result(WorkflowGetResultOptions::default()),
                )
                .await??;
                Ok(())
            },
        )
        .await?;
        ensure!(list_page_requests(&fake).len() == expected_request_count);
        ensure!(fake.state.lock().expect("lock").fetch_calls.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn refresh_character_workflow_skips_budgeted_character_pages() -> anyhow::Result<()> {
    for trigger in [RefreshTrigger::Sweep, RefreshTrigger::User] {
        let fake = FakePorts::default();
        fake.state.lock().expect("lock").pages = RefreshState {
            pages: vec![
                build_entity_page(Provider::Mal, EntityType::Character, "1", None, None, 0),
                build_entity_page(Provider::AniDb, EntityType::Character, "2", None, None, 0),
            ],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
        let character_id = Uuid::now_v7();
        let outcome = run_with_workers(
            "test-budgeted-character",
            fake.clone(),
            fast_refresh_settings(1),
            &[Provider::Mal, Provider::AniDb],
            None,
            |client| async move {
                run_refresh_and_wait(
                    &client,
                    RefreshCharacterWorkflow::run,
                    EntityType::Character,
                    &RefreshEntityInput {
                        entity_id: character_id,
                        trigger,
                        ..RefreshEntityInput::default()
                    },
                )
                .await
            },
        )
        .await?;
        ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
        let state = fake.state.lock().expect("lock");
        ensure!(state.started_batches.is_empty());
        ensure!(state.fetch_calls.len() == 1);
        ensure!(state.fetch_calls[0].0.provider() == Provider::Mal);
        ensure!(state.recorded_outcomes[0].3 == SEVEN_DAYS_SECONDS);
    }
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_remerge_records_earliest_untouched_page_due() -> anyhow::Result<()>
{
    let now_epoch_seconds = i64::try_from(
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_secs(),
    )
    .expect("epoch seconds fit i64");
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").pages = RefreshState {
        pages: vec![
            build_anime_page(Provider::Mal, "1", Some(now_epoch_seconds - 6 * 86_400)),
            build_anime_page(Provider::AniDb, "2", None),
        ],
        merge_version: Some(1),
        version: 1,
        is_merge_requested: false,
    };
    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-remerge-due",
        fake.clone(),
        fast_refresh_settings(2),
        &[Provider::Mal],
        None,
        |client| async move {
            run_refresh_and_wait(
                &client,
                RefreshAnimeWorkflow::run,
                EntityType::Anime,
                &RefreshEntityInput {
                    entity_id: anime_id,
                    trigger: RefreshTrigger::Remerge,
                    ..RefreshEntityInput::default()
                },
            )
            .await
        },
    )
    .await?;
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    ensure!(outcome.merges_run == 1);
    let state = fake.state.lock().expect("lock");
    ensure!(state.fetch_calls.is_empty());
    let recorded_seconds = state.recorded_outcomes[0].3;
    ensure!(
        (SECONDS_PER_DAY_U64 - 300..=SECONDS_PER_DAY_U64).contains(&recorded_seconds),
        "remerge recorded {recorded_seconds} seconds, expected about one day"
    );
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_failed_page_records_pages_failed_with_backoff() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = RefreshState {
            pages: vec![build_anime_page(Provider::Mal, "1", None)],
            merge_version: Some(1),
            version: 1,
            is_merge_requested: false,
        };
        guard
            .page_errors
            .insert(Provider::Mal, PageErrorMode::NonRetryable);
    }
    let anime_id = Uuid::now_v7();
    let outcome = run_with_workers(
        "test-failed-page-backoff",
        fake.clone(),
        fast_refresh_settings(1),
        &[Provider::Mal],
        None,
        |client| async move {
            run_refresh_and_wait(
                &client,
                RefreshAnimeWorkflow::run,
                EntityType::Anime,
                &RefreshEntityInput {
                    entity_id: anime_id,
                    trigger: RefreshTrigger::Sweep,
                    ..RefreshEntityInput::default()
                },
            )
            .await
        },
    )
    .await?;
    ensure!(outcome.final_outcome == Some(RefreshOutcome::PagesFailed));
    let state = fake.state.lock().expect("lock");
    ensure!(state.recorded_page_failures.len() == 1);
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Anime,
                anime_id,
                RefreshOutcome::PagesFailed,
                7_200
            )]
    );
    Ok(())
}

#[tokio::test]
async fn bulk_listing_activities_heartbeat_while_listing_runs() {
    let fake = FakePorts::default();
    let due_entity = build_due_entity(None);
    let character_id = Uuid::now_v7();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.list_delay = Duration::from_millis(150);
        guard
            .due_entities
            .insert(EntityType::Episode, vec![due_entity]);
        guard
            .requested_merges
            .insert(EntityType::Character, vec![character_id]);
    }
    ensure_tracing_enabled();
    let env = ActivityEnvironment::builder()
        .register_activities(
            UpdateServiceActivities::with_settings(
                UpdateServicePorts::new(fake.clone(), fake.clone()),
                fast_refresh_settings(1),
                BulkRefreshSettings::default(),
                EpisodeTrackingSettings::default(),
            )
            .with_heartbeat_interval(Duration::from_millis(20)),
        )
        .build();

    let page = env
        .run(
            UpdateServiceActivities::start_due_refreshes,
            StartDueRefreshesInput {
                entity_type: EntityType::Episode,
                due_before: sweep_time(0),
                previous_page_cursor: None,
                remaining_capacity: 500,
            },
        )
        .await
        .expect("slow listing still starts its page");
    assert_eq!(page.refreshes_started, 1);
    let signalled_count = env
        .run(
            UpdateServiceActivities::signal_requested_merges,
            SignalRequestedMergesInput {
                entity_type: EntityType::Character,
                remaining_capacity: 500,
            },
        )
        .await
        .expect("slow listing still signals its merges");
    assert_eq!(signalled_count, 1);
}

#[tokio::test]
async fn sweep_catalogue_workflow_cancelled_while_waiting_ends_cancelled() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    let full_cap = usize::try_from(DEFAULT_MAX_PENDING_BULK_REFRESHES).expect("cap fits usize");
    fake.state.lock().expect("lock").running_refresh_counts = VecDeque::from(vec![full_cap; 8]);
    let wait_fake = fake.clone();

    let sweep_status = run_with_workers(
        "test-sweep-cancel",
        fake.clone(),
        fast_refresh_settings(1),
        &[],
        None,
        |client| async move {
            let handle = client
                .start_workflow(
                    SweepCatalogueWorkflow::run,
                    SweepCatalogueInput::default(),
                    WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, "sweep-catalogue-cancel")
                        .build(),
                )
                .await?;
            let deadline = tokio::time::Instant::now() + TEST_WAIT;
            while wait_fake
                .state
                .lock()
                .expect("lock")
                .counted_triggers
                .is_empty()
            {
                ensure!(
                    tokio::time::Instant::now() < deadline,
                    "sweep never checked capacity"
                );
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            handle.cancel(WorkflowCancelOptions::default()).await?;
            let result = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?;
            ensure!(result.is_err(), "a cancelled sweep must not complete");
            let description = handle.describe(WorkflowDescribeOptions::default()).await?;
            Ok(description
                .raw_description
                .workflow_execution_info
                .map(|execution_info| execution_info.status))
        },
    )
    .await?;
    ensure!(sweep_status == Some(i32::from(WorkflowExecutionStatus::Canceled)));
    let state = fake.state.lock().expect("lock");
    ensure!(state.due_requests.is_empty());
    ensure!(state.started_batches.is_empty());
    Ok(())
}

#[tokio::test]
async fn sweep_catalogue_workflow_continues_as_new_when_suggested_during_wait() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    let anime_due = build_due_entity(None);
    {
        let mut guard = fake.state.lock().expect("lock");
        guard
            .due_entities
            .insert(EntityType::Anime, vec![anime_due]);
        let full_cap = usize::try_from(DEFAULT_MAX_PENDING_BULK_REFRESHES).expect("cap fits usize");
        guard.running_refresh_counts = VecDeque::from([full_cap]);
    }

    let outcome = run_with_bulk_workers(
        "test-sweep-suggested",
        fake.clone(),
        fast_refresh_settings(1),
        BulkWorkerSetup {
            dynamic_config_values: &["limit.historyCount.suggestContinueAsNew=4"],
            ..BulkWorkerSetup::default()
        },
        &[],
        None,
        |client| async move {
            let started_at = tokio::time::Instant::now();
            let outcome = run_sweep_workflow(&client, "sweep-catalogue-suggested").await?;
            ensure!(
                started_at.elapsed() < BULK_CAPACITY_CHECK_INTERVAL,
                "a suggested continue-as-new must replace the timer wait"
            );
            Ok(outcome)
        },
    )
    .await?;
    ensure!(outcome.refreshes_started == 1);
    let state = fake.state.lock().expect("lock");
    ensure!(state.counted_triggers.len() >= 2);
    ensure!(
        state
            .due_requests
            .first()
            .is_some_and(|request| request.entity_type == EntityType::Anime
                && request.previous_page_cursor.is_none())
    );
    ensure!(state.started_batches.len() == 1);
    Ok(())
}
