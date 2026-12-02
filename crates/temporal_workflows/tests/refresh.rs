//! Unit and local-server integration tests for entity refresh workflows, activities, and ports.

#![expect(
    clippy::expect_used,
    clippy::struct_excessive_bools,
    reason = "integration tests unwrap setup locks and mock state flags"
)]

use std::any::Any;
use std::collections::BTreeMap;
use std::error::Error as _;
use std::future::Future;
use std::num::{NonZeroU32, NonZeroUsize};
use std::str::FromStr as _;
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, SystemTime};

use anyhow::ensure;
use echora_domain::{EntityType, PageKey, Provider};
use futures::future::{BoxFuture, join_all};
use temporal_workflows::testing::start_local_environment;
use temporal_workflows::{
    CatalogueDataPort, CharacterFetchTarget, DEFAULT_ANIDB_DAILY_BUDGET,
    DEFAULT_CAPPED_PROVIDER_ACTIVITY_SLOTS, EntityPageSummary, EntityPages, FetchRequestedUpdate,
    MAX_ABORTED_RETRIES_PER_ATTEMPT, MAX_PAGE_RETRY_BACKOFF_HOURS, MergeAttemptOutcome,
    MergeEntityOutput, PAGE_FETCH_PROVIDERS, PortError, ProviderActivities, RefreshAnimeInput,
    RefreshAnimeOutcome, RefreshAnimeWorkflow, RefreshCharacterWorkflow, RefreshEntityInput,
    RefreshEntityOutcome, RefreshEpisodeWorkflow, RefreshOutcome, RefreshPageInput,
    RefreshPageOutput, RefreshSettings, RefreshTrigger, StartEntityWorkflowsInput,
    UPDATE_SERVICE_TASK_QUEUE, UpdateServiceActivities, UpdateServicePorts,
    UpdateServiceWorkerConfig, WorkerQueueSpec, WorkflowStarterPort, WriteSynopsisWorkflow,
    build_priority, build_refresh_anime_workflow_id, build_refresh_character_workflow_id,
    build_refresh_entity_workflow_id, build_refresh_episode_workflow_id,
    build_update_service_worker_options, build_worker_options, build_write_synopsis_workflow_id,
    compute_page_backoff_seconds, encode_workflow_input, find_providers_without_page_fetcher,
    has_page_fetcher, is_page_due, matches_fetch_request, merge_priority,
    resolve_provider_worker_policy, select_pages_to_refresh,
};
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
use temporalio_common::worker::WorkerDeploymentVersion;
use temporalio_sdk::Worker;
use temporalio_sdk::activities::ActivityError;
use temporalio_sdk::runtime::worker_tuner::{SlotSupplier, WorkerTuner};
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use temporalio_sdk::testing::{ActivityEnvironment, ActivityEnvironmentError};
use tokio::sync::{Notify, watch};
use uuid::Uuid;

const TEST_WAIT: Duration = Duration::from_secs(30);

struct EnabledTracingSubscriber;

impl tracing::Subscriber for EnabledTracingSubscriber {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, _event: &tracing::Event<'_>) {}

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

fn ensure_tracing_enabled() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let _ = tracing::subscriber::set_global_default(EnabledTracingSubscriber);
    });
}

#[derive(Default)]
struct FakeState {
    pages: EntityPages,
    list_pages_fail: bool,
    aborted_remaining: usize,
    merge_fail_non_retryable: bool,
    synopsis_start_fail: bool,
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
    recorded_outcomes: Vec<(EntityType, Uuid, RefreshOutcome, i64)>,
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
    fn list_entity_pages(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
    ) -> BoxFuture<'_, Result<EntityPages, PortError>> {
        let guard = self.state.lock().expect("lock");
        if guard.list_pages_fail {
            return Box::pin(async {
                Err(PortError::non_retryable("list_entity_pages unavailable"))
            });
        }
        let output = guard.pages.clone();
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

    fn record_refresh(
        &self,
        entity_type: EntityType,
        entity_id: Uuid,
        outcome: RefreshOutcome,
        refresh_after_days: i64,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        let state = self.state.clone();
        Box::pin(async move {
            let (delay, entered, should_fail) = {
                let mut guard = state.lock().expect("lock");
                guard
                    .recorded_outcomes
                    .push((entity_type, entity_id, outcome, refresh_after_days));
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
                    (Duration::ZERO, None, false)
                }
            };
            if let Some(notify) = entered {
                notify.notify_one();
            }
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            if should_fail {
                return Err(PortError::non_retryable("synopsis workflow start failed"));
            }
            Ok(count)
        })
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
    ensure_tracing_enabled();
    let environment = start_local_environment(None).await?;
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
        NonZeroU32::new(300).expect("non-zero budget"),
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
            150.0 / 86_400.0,
            "AniDB daily budget: 150 requests/day",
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
        ],
        now,
        7,
        &[
            FetchRequestedUpdate {
                providers: vec![Provider::Kitsu],
                max_age: Duration::from_secs(50),
                priority: NonZeroU32::new(3),
            },
            FetchRequestedUpdate {
                providers: vec![Provider::Kitsu, Provider::Ann],
                max_age: Duration::ZERO,
                priority: NonZeroU32::new(1),
            },
        ],
        true,
    );
    assert_eq!(selected.len(), 2);
    assert!(
        selected
            .iter()
            .all(|page_input| page_input.page_key.provider() != Provider::Ann)
    );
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
                created_episode_ids: vec![Uuid::now_v7(), Uuid::now_v7()],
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
            .list_entity_pages(EntityType::Anime, entity_id)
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
            .record_refresh(
                EntityType::Character,
                entity_id,
                RefreshOutcome::Succeeded,
                7
            )
            .await
            .is_err()
    );
    assert!(
        ports
            .starter()
            .start_entity_workflows(StartEntityWorkflowsInput {
                character_fetch_requests: vec![CharacterFetchTarget {
                    character_id: entity_id,
                    fetch: FetchRequestedUpdate::default(),
                }],
                trigger: RefreshTrigger::Sweep,
                priority: NonZeroU32::new(3),
                ..StartEntityWorkflowsInput::default()
            })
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", true, None),
                build_page_summary(Provider::Ann, "3", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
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
    ensure!(outcome.final_outcome == RefreshOutcome::Succeeded);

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
            == vec![(EntityType::Anime, anime_id, RefreshOutcome::Succeeded, 7)]
    );
    ensure!(state.started_batches.len() == 2);
    ensure!(state.started_batches[0].created_episode_ids == vec![created_ep]);
    ensure!(state.started_batches[0].updated_episode_ids == vec![updated_ep]);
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
        guard.pages = EntityPages {
            pages: vec![build_page_summary(
                Provider::Mal,
                "1",
                false,
                Some(i64::MAX / 2),
            )],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
    ensure!(outcome.final_outcome == RefreshOutcome::Succeeded);
    let state = fake.state.lock().expect("lock");
    ensure!(state.fetch_calls.is_empty());
    ensure!(state.merge_versions_seen == vec![3]);
    ensure!(
        state.recorded_outcomes
            == vec![(EntityType::Anime, anime_id, RefreshOutcome::Succeeded, 14)]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_remerge_trigger_skips_due_pages_and_merges_stored_pages()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = EntityPages {
            pages: vec![build_page_summary(Provider::Mal, "1", false, Some(1_000))],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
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
    ensure!(outcome.final_outcome == RefreshOutcome::Succeeded);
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, Some(i64::MAX / 2)),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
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
    ensure!(outcome.final_outcome == RefreshOutcome::Succeeded);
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::AniList, "2", false, None),
            ],
            entity_merge_version: Some(2),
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
                        &RefreshAnimeInput {
                            anime_id,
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

    ensure!(outcome.final_outcome == RefreshOutcome::PagesFailed);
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::AniList, "1", false, None),
                build_page_summary(Provider::Mal, "2", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
    ensure!(outcome.final_outcome == RefreshOutcome::PagesFailed);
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
                        &RefreshAnimeInput {
                            anime_id,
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
        guard.pages = EntityPages {
            pages: vec![build_page_summary(
                Provider::Mal,
                "1",
                false,
                Some(i64::MAX / 2),
            )],
            entity_merge_version: Some(0),
        };
    })
    .await
}

#[tokio::test]
async fn refresh_anime_workflow_records_failed_when_synopsis_start_fails() -> anyhow::Result<()> {
    assert_workflow_failure_records_failed("test-fail-synopsis", |guard| {
        guard.has_changed_synopses = true;
        guard.synopsis_start_fail = true;
        guard.pages = EntityPages {
            pages: vec![build_page_summary(
                Provider::Mal,
                "1",
                false,
                Some(i64::MAX / 2),
            )],
            entity_merge_version: Some(0),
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Kitsu, "1", false, None),
                build_page_summary(Provider::Mal, "2", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
        state.recorded_outcomes == vec![(EntityType::Anime, anime_id, RefreshOutcome::Failed, 7)]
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, None),
                build_page_summary(Provider::AniList, "3", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
    ensure!(outcome.final_outcome == RefreshOutcome::Succeeded);
    Ok(())
}

#[tokio::test]
async fn refresh_anime_workflow_record_refresh_failure_does_not_double_record() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.record_refresh_fail = true;
        guard.pages = EntityPages {
            pages: Vec::new(),
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::AniList, "2", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
        state.recorded_outcomes == vec![(EntityType::Anime, anime_id, RefreshOutcome::Failed, 7)]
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
    ensure!(outcome.final_outcome == RefreshOutcome::PagesFailed);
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::AniList, "1", false, None),
                build_page_summary(Provider::Mal, "2", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
        state.recorded_outcomes == vec![(EntityType::Anime, anime_id, RefreshOutcome::Failed, 7)]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_executes_end_to_end_with_aborted_retry() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.aborted_remaining = 1;
        guard.pages = EntityPages {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
            }],
            entity_merge_version: Some(1),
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
    ensure!(ep_out.final_outcome == RefreshOutcome::Succeeded);

    let state = fake.state.lock().expect("lock");
    ensure!(state.started_batches.is_empty());
    ensure!(state.merge_entity_types_seen == vec![EntityType::Episode, EntityType::Episode]);
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Episode,
                episode_id,
                RefreshOutcome::Succeeded,
                7
            )]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_character_workflow_executes_end_to_end_with_signals() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = EntityPages {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Character, "1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: Some(i64::MAX / 2),
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
            }],
            entity_merge_version: Some(1),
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
    ensure!(ch_out.final_outcome == RefreshOutcome::Succeeded);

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
        guard.pages = EntityPages {
            pages: Vec::new(),
            entity_merge_version: Some(1),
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
    ensure!(ep_out.final_outcome == RefreshOutcome::Succeeded);
    let state = fake.state.lock().expect("lock");
    ensure!(state.merge_entity_types_seen == vec![EntityType::Episode]);
    ensure!(
        state.recorded_outcomes
            == vec![(
                EntityType::Episode,
                episode_id,
                RefreshOutcome::Succeeded,
                7
            )]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_handles_fetch_requested_signal() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.pages = EntityPages {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "2:1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: Some(i64::MAX / 2),
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
            }],
            entity_merge_version: Some(1),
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
                    FetchRequestedUpdate {
                        providers: vec![Provider::Mal],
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
    ensure!(ep_out.final_outcome == RefreshOutcome::Succeeded);
    Ok(())
}

#[tokio::test]
async fn refresh_episode_and_character_workflows_record_failed_on_merge_error() -> anyhow::Result<()>
{
    let fake = FakePorts::default();
    {
        let mut guard = fake.state.lock().expect("lock");
        guard.merge_fail_non_retryable = true;
        guard.pages = EntityPages {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Character, "1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: Some(i64::MAX / 2),
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
            }],
            entity_merge_version: Some(0),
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
                (EntityType::Episode, episode_id, RefreshOutcome::Failed, 7),
                (
                    EntityType::Character,
                    character_id,
                    RefreshOutcome::Failed,
                    7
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
                guard.pages = EntityPages {
                    pages: vec![build_page_summary(Provider::Mal, "1", false, None)],
                    entity_merge_version: Some(1),
                };
            }
            let anime_wf_id = build_refresh_anime_workflow_id(anime_id);
            let anime_handle = client
                .start_workflow(
                    RefreshAnimeWorkflow::run,
                    encode_raw(
                        &client,
                        &RefreshAnimeInput {
                            anime_id,
                            ..RefreshAnimeInput::default()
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
            ensure!(anime_out.final_outcome == RefreshOutcome::Succeeded);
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
    }
}

#[tokio::test]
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
                guard.pages = EntityPages {
                    pages: vec![build_entity_page_summary(
                        Provider::Mal,
                        EntityType::Episode,
                        "1:1",
                    )],
                    entity_merge_version: Some(1),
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
            ensure!(ep_out.final_outcome == RefreshOutcome::Succeeded);

            {
                let mut guard = fake_for_setup.state.lock().expect("lock");
                guard.pages = EntityPages {
                    pages: vec![build_entity_page_summary(
                        Provider::Mal,
                        EntityType::Character,
                        "1",
                    )],
                    entity_merge_version: Some(1),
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
            ensure!(ch_out.final_outcome == RefreshOutcome::Succeeded);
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
        guard.pages = EntityPages {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::AniList, EntityType::Character, "99")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
            }],
            entity_merge_version: None,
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
    ensure!(ch_fail_out.final_outcome == RefreshOutcome::PagesFailed);
    ensure!(fake_fail.state.lock().expect("lock").merge_calls == 0);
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
        guard.pages = EntityPages {
            pages: vec![build_page_summary(Provider::Mal, "999", false, None)],
            entity_merge_version: None,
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
                        &RefreshAnimeInput {
                            anime_id: anime_nf_id,
                            ..RefreshAnimeInput::default()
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
    ensure!(anime_nf_out.final_outcome == RefreshOutcome::Succeeded);
    ensure!(fake_not_found.state.lock().expect("lock").merge_calls == 0);
    Ok(())
}

#[tokio::test]
async fn refresh_episode_workflow_skips_anidb_episode_and_preserves_backoff() -> anyhow::Result<()>
{
    // 1. B3: AniDB episode page is skipped (no episode fetcher), MAL episode succeeds -> Succeeded
    let skip_ports = FakePorts::default();
    {
        let mut guard = skip_ports.state.lock().expect("lock");
        guard.pages = EntityPages {
            pages: vec![
                EntityPageSummary {
                    page_key: PageKey::new(Provider::AniDb, EntityType::Episode, "877")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: None,
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: Some(i64::MAX / 2),
                    fetch_failures: 2,
                },
                EntityPageSummary {
                    page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:3")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: None,
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: None,
                    fetch_failures: 0,
                },
            ],
            entity_merge_version: Some(1),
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
    ensure!(skipped_out.final_outcome == RefreshOutcome::Succeeded);
    Ok(())
}

#[tokio::test]
async fn followup_refresh_during_page_backoff_preserves_pages_failed_outcome() -> anyhow::Result<()>
{
    let backoff_ports = FakePorts::default();
    {
        let mut guard = backoff_ports.state.lock().expect("lock");
        guard.pages = EntityPages {
            pages: vec![
                EntityPageSummary {
                    page_key: PageKey::new(Provider::Kitsu, EntityType::Episode, "229113")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: None,
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: Some(i64::MAX / 2),
                    fetch_failures: 2,
                },
                EntityPageSummary {
                    page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:3")
                        .expect("valid page key"),
                    is_partial_source: false,
                    fetched_at_epoch_seconds: Some(i64::MAX / 2),
                    is_dead: false,
                    fetch_failed_at_epoch_seconds: None,
                    fetch_failures: 0,
                },
            ],
            entity_merge_version: Some(1),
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
    ensure!(backoff_out.final_outcome == RefreshOutcome::PagesFailed);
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
        guard.pages = EntityPages {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Kitsu, EntityType::Character, "1")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
            }],
            entity_merge_version: Some(1),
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
    ensure!(recovery_out.final_outcome == RefreshOutcome::Succeeded);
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
        guard.pages = EntityPages {
            pages: vec![mal_page.clone(), kitsu_page.clone(), anilist_page],
            entity_merge_version: Some(1),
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
    ensure!(out.final_outcome == RefreshOutcome::Succeeded);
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
        guard.pages = EntityPages {
            pages: vec![
                build_page_summary(Provider::Mal, "1", false, None),
                build_page_summary(Provider::Kitsu, "2", false, None),
            ],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id: anime_f3_id,
                            ..RefreshAnimeInput::default()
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
    ensure!(f3_out.final_outcome == RefreshOutcome::Succeeded);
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
        guard.pages = EntityPages {
            pages: vec![EntityPageSummary {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "1:5")
                    .expect("valid page key"),
                is_partial_source: false,
                fetched_at_epoch_seconds: None,
                is_dead: false,
                fetch_failed_at_epoch_seconds: None,
                fetch_failures: 0,
            }],
            entity_merge_version: Some(1),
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
            == vec![(EntityType::Episode, ep_cancel_id, RefreshOutcome::Failed, 7)]
    );
    Ok(())
}

#[tokio::test]
async fn refresh_workflow_records_activity_priority_and_fairness_weight_in_history()
-> anyhow::Result<()> {
    let fake_ports = FakePorts::default();
    fake_ports.state.lock().expect("lock").pages = EntityPages {
        pages: vec![build_page_summary(Provider::AniList, "1", false, None)],
        entity_merge_version: Some(1),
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
                ensure!(refresh_outcome.final_outcome == RefreshOutcome::Succeeded);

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
        guard.pages = EntityPages {
            pages: vec![build_page_summary(Provider::AniList, "1", false, None)],
            entity_merge_version: Some(1),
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
                        &RefreshAnimeInput {
                            anime_id,
                            trigger: RefreshTrigger::Sweep,
                            ..RefreshAnimeInput::default()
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
            ensure!(outcome.final_outcome == RefreshOutcome::Succeeded);
            Ok(())
        },
    )
    .await?;

    let fake_state = fake_ports.state.lock().expect("lock");
    let episode_batch = fake_state
        .started_batches
        .iter()
        .find(|batch| batch.created_episode_ids.contains(&created_episode_id))
        .expect("episode fan-out batch dispatched");
    assert_eq!(episode_batch.trigger, RefreshTrigger::Sweep);
    assert_eq!(episode_batch.priority, NonZeroU32::new(3));
    Ok(())
}
