//! `FetchBudgetedPagesWorkflow` against `temporal-test-server` with automatic time skipping, so
//! pauses of days and hourly checks execute in milliseconds.

#![expect(
    clippy::expect_used,
    reason = "tests unwrap setup locks and fixture page keys"
)]

mod support;

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use anyhow::{Context as _, ensure};
use echora_domain::{EntityType, PageKey, Provider};
use futures::future::{BoxFuture, LocalBoxFuture};
use support::ensure_tracing_enabled;
use temporal_workflows::testing::start_time_skipping_environment;
use temporal_workflows::{
    BUDGETED_FETCH_BATCH_SIZE, BUDGETED_FETCH_CHECK_INTERVAL, BudgetedPage, BulkRefreshSettings,
    CatalogueDataPort, CountedRuns, DEFAULT_ANIDB_DAILY_BUDGET, DueEntitiesRequest, DueEntity,
    EpisodeAiring, EpisodeTrackingSettings, FIRST_PROVIDER_PAUSE, FetchBudgetedPagesInput,
    FetchBudgetedPagesWorkflow, MergeAttemptOutcome, PortError, ProviderActivities,
    RecordRefreshInput, RefreshPageOutput, RefreshSettings, RefreshState, RefreshTarget,
    RefreshTrigger, StartEntityWorkflowsInput, UPDATE_SERVICE_TASK_QUEUE, UpcomingEpisode,
    UpdateServicePorts, UpdateServiceWorkerConfig, WorkerQueueSpec, WorkflowStarterPort,
    build_budgeted_fetch_workflow_id, build_update_service_worker_options, build_worker_options,
};
use temporalio_client::{
    Client, NamespacedClient as _, WorkflowCancelOptions, WorkflowDescribeOptions,
    WorkflowExecutionInfo, WorkflowFetchHistoryOptions, WorkflowGetResultOptions, WorkflowHandle,
    WorkflowSignalOptions, WorkflowStartOptions, WorkflowTerminateOptions,
};
use temporalio_common::protos::temporal::api::history::v1::HistoryEvent;
use temporalio_common::protos::temporal::api::history::v1::history_event::Attributes;
use temporalio_common::worker::WorkerDeploymentVersion;
use temporalio_sdk::Worker;
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use tokio::sync::{Notify, watch};
use uuid::Uuid;

const TEST_WAIT: Duration = Duration::from_secs(30);
const HOUR: Duration = Duration::from_hours(1);

#[derive(Debug, Clone, Copy)]
enum ScriptedFetch {
    Changed,
    Unchanged,
    Blocked,
    Unreachable,
    ErrorResponse,
    NotFound,
    InternalServiceDown,
    ServiceDown,
    Refused,
}

#[derive(Default)]
struct FakeState {
    due_pages: Vec<BudgetedPage>,
    due_requests: Vec<(Provider, Duration, u32)>,
    is_due_listing_refused: bool,
    fetch_scripts: BTreeMap<String, VecDeque<ScriptedFetch>>,
    fetch_calls: Vec<(String, Duration)>,
    fetch_gate: Option<Arc<Notify>>,
    recorded_failures: Vec<String>,
    is_failure_record_refused: bool,
    started_batches: Vec<StartEntityWorkflowsInput>,
    is_start_refused: bool,
}

#[derive(Clone, Default)]
struct FakePorts {
    state: Arc<Mutex<FakeState>>,
}

impl FakePorts {
    fn with_due_pages(addresses: &[&str]) -> Self {
        let fake = Self::default();
        fake.state.lock().expect("lock").due_pages = addresses
            .iter()
            .map(|address| build_budgeted_page(address))
            .collect();
        fake
    }

    fn script_fetches(&self, address: &str, fetches: impl IntoIterator<Item = ScriptedFetch>) {
        self.state
            .lock()
            .expect("lock")
            .fetch_scripts
            .insert(address.to_owned(), fetches.into_iter().collect());
    }

    fn list_fetched_addresses(&self) -> Vec<String> {
        let state = self.state.lock().expect("lock");
        state
            .fetch_calls
            .iter()
            .map(|(address, _)| address.clone())
            .collect()
    }

    fn list_merge_requests(&self) -> Vec<(RefreshTarget, RefreshTrigger)> {
        let state = self.state.lock().expect("lock");
        state
            .started_batches
            .iter()
            .flat_map(|batch| {
                batch
                    .merge_requests
                    .iter()
                    .map(|target| (*target, batch.trigger))
            })
            .collect()
    }

    async fn wait_until(&self, is_reached: impl Fn(&FakeState) -> bool) -> anyhow::Result<()> {
        tokio::time::timeout(TEST_WAIT, async {
            while !is_reached(&self.state.lock().expect("lock")) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .context("the fetcher did not reach the expected state in time")
    }

    async fn wait_for_fetches(&self, fetch_count: usize) -> anyhow::Result<()> {
        self.wait_until(|state| state.fetch_calls.len() >= fetch_count)
            .await
    }
}

fn unused<T: Send + 'static>() -> BoxFuture<'static, Result<T, PortError>> {
    Box::pin(async {
        Err(PortError::non_retryable(
            "the budgeted fetcher never calls this",
        ))
    })
}

impl CatalogueDataPort for FakePorts {
    fn load_refresh_state(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>> {
        unused()
    }

    fn fetch_and_store_page(
        &self,
        page_key: PageKey,
        max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        Box::pin(async move {
            let address = page_key.address().as_str().to_owned();
            let (scripted_fetch, fetch_gate) = {
                let mut state = self.state.lock().expect("lock");
                state.fetch_calls.push((address.clone(), max_age));
                let scripted_fetch = state
                    .fetch_scripts
                    .get_mut(&address)
                    .and_then(VecDeque::pop_front)
                    .unwrap_or(ScriptedFetch::Unchanged);
                (scripted_fetch, state.fetch_gate.clone())
            };
            if let Some(gate) = fetch_gate {
                gate.notified().await;
            }
            let (has_changed, has_stored_responses) = match scripted_fetch {
                ScriptedFetch::Changed => (true, true),
                ScriptedFetch::Unchanged => (false, true),
                ScriptedFetch::NotFound => (false, false),
                ScriptedFetch::Blocked => {
                    return Err(PortError::provider_blocked("AniDB returned HTTP 555 ban"));
                }
                ScriptedFetch::Unreachable => {
                    return Err(PortError::provider_unreachable("AniDB did not answer"));
                }
                ScriptedFetch::ErrorResponse => {
                    return Err(PortError::provider_error_response(
                        "AniDB error response: client version missing or invalid",
                    ));
                }
                ScriptedFetch::InternalServiceDown => {
                    return Err(PortError::internal_service_unreachable(
                        "enrichment service refused the connection",
                    ));
                }
                ScriptedFetch::ServiceDown => {
                    return Err(PortError::retryable("enrichment service is down"));
                }
                ScriptedFetch::Refused => {
                    return Err(PortError::non_retryable("address must be numeric"));
                }
            };
            self.state
                .lock()
                .expect("lock")
                .due_pages
                .retain(|due_page| due_page.page_key != page_key);
            Ok(RefreshPageOutput {
                page_key,
                has_changed,
                has_failed: false,
                has_stored_responses,
            })
        })
    }

    fn record_page_failure(
        &self,
        page_key: PageKey,
        _failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        let mut state = self.state.lock().expect("lock");
        state
            .recorded_failures
            .push(page_key.address().as_str().to_owned());
        state
            .due_pages
            .retain(|due_page| due_page.page_key != page_key);
        let is_refused = state.is_failure_record_refused;
        Box::pin(async move {
            if is_refused {
                return Err(PortError::non_retryable("page is not stored"));
            }
            Ok(())
        })
    }

    fn merge_entity_attempt(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
        _merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>> {
        unused()
    }

    fn record_refresh(&self, _input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>> {
        unused()
    }

    fn list_due_entities(
        &self,
        _request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>> {
        unused()
    }

    fn list_requested_merges(
        &self,
        _entity_type: EntityType,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        unused()
    }

    fn list_due_pages(
        &self,
        provider: Provider,
        refresh_after: Duration,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<BudgetedPage>, PortError>> {
        let mut state = self.state.lock().expect("lock");
        state.due_requests.push((provider, refresh_after, limit));
        if state.is_due_listing_refused {
            return Box::pin(async {
                Err(PortError::non_retryable("refresh_after must be provided"))
            });
        }
        let page_limit = usize::try_from(limit).expect("limit fits usize");
        let due_pages = state.due_pages.iter().take(page_limit).cloned().collect();
        Box::pin(async move { Ok(due_pages) })
    }

    fn list_upcoming_episodes(
        &self,
        _window_days: u16,
        _retry_days: u16,
    ) -> BoxFuture<'_, Result<Vec<UpcomingEpisode>, PortError>> {
        unused()
    }

    fn get_episode_airing(
        &self,
        _anime_id: Uuid,
        _episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>> {
        unused()
    }

    fn mark_episode_aired(&self, _episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>> {
        unused()
    }
}

impl WorkflowStarterPort for FakePorts {
    fn start_entity_workflows(
        &self,
        input: StartEntityWorkflowsInput,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let mut state = self.state.lock().expect("lock");
        let target_count = input.target_count();
        state.started_batches.push(input);
        let is_refused = state.is_start_refused;
        Box::pin(async move {
            if is_refused {
                return Err(PortError::non_retryable("workflow input is too large"));
            }
            Ok(target_count)
        })
    }

    fn count_open_bulk_runs(
        &self,
        _trigger: RefreshTrigger,
        _counted_runs: CountedRuns,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        unused()
    }
}

fn build_budgeted_page(address: &str) -> BudgetedPage {
    BudgetedPage {
        page_key: PageKey::new(Provider::AniDb, EntityType::Anime, address)
            .expect("valid page key"),
        anime_id: Uuid::from_u128(address.parse().expect("numeric address")),
    }
}

fn build_merge_request(address: &str) -> (RefreshTarget, RefreshTrigger) {
    (
        RefreshTarget::new(EntityType::Anime, build_budgeted_page(address).anime_id),
        RefreshTrigger::Review,
    )
}

fn with_fetcher_workers<'a, F, Fut, T>(
    fake: FakePorts,
    refresh_settings: RefreshSettings,
    body: F,
) -> LocalBoxFuture<'a, anyhow::Result<T>>
where
    F: FnOnce(Client) -> Fut + 'a,
    Fut: std::future::Future<Output = anyhow::Result<T>> + 'a,
    T: 'a,
{
    ensure_tracing_enabled();
    Box::pin(async move {
        let environment = start_time_skipping_environment()
            .await
            .map_err(|err| anyhow::anyhow!(err))?;
        let client = environment.client().clone();
        let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;
        let deployment_version = WorkerDeploymentVersion::builder()
            .deployment_name("update-service".to_owned())
            .build_id("budgeted-fetch-test".to_owned())
            .build();
        let ports = UpdateServicePorts::new(fake.clone(), fake);
        let config = UpdateServiceWorkerConfig {
            deployment_version: deployment_version.clone(),
            versioning_behavior: None,
            graceful_shutdown_period: Some(Duration::from_secs(2)),
            ports: ports.clone(),
            refresh_settings,
            bulk_refresh_settings: BulkRefreshSettings::default(),
            episode_tracking_settings: EpisodeTrackingSettings::default(),
            anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
        };
        let update_worker = Worker::new(
            &runtime,
            client.clone(),
            build_update_service_worker_options(WorkerQueueSpec::UpdateService, &config)?,
        )?;
        // Without the queue's rate limit, which would hold real time to one fetch every 7 minutes.
        let provider_worker = Worker::new(
            &runtime,
            client.clone(),
            build_worker_options(
                WorkerQueueSpec::Provider(Provider::AniDb),
                deployment_version,
                None,
            )
            .graceful_shutdown_period(Duration::from_secs(2))
            .register_activities(ProviderActivities::new(ports))
            .build(),
        )?;

        let (stop_tx, stop_rx) = watch::channel(false);
        let mut stop_update = stop_rx.clone();
        let mut stop_provider = stop_rx;
        let run_update = update_worker.run_until(async move {
            let _ = stop_update.wait_for(|stopping| *stopping).await;
        });
        let run_provider = provider_worker.run_until(async move {
            let _ = stop_provider.wait_for(|stopping| *stopping).await;
        });
        let test_body = async {
            environment
                .unlock_time_skipping()
                .await
                .map_err(|err| anyhow::anyhow!(err))?;
            let output = body(client).await;
            stop_tx.send_replace(true);
            output
        };
        let (update_result, provider_result, body_result) =
            tokio::join!(run_update, run_provider, test_body);
        let shutdown_result = environment
            .shutdown()
            .await
            .map_err(|err| anyhow::anyhow!(err));
        update_result?;
        provider_result?;
        shutdown_result?;
        body_result
    })
}

type FetcherHandle = WorkflowHandle<Client, FetchBudgetedPagesWorkflow>;

async fn start_fetcher(
    client: &Client,
    input: FetchBudgetedPagesInput,
) -> anyhow::Result<FetcherHandle> {
    let workflow_id = build_budgeted_fetch_workflow_id(input.provider);
    client
        .start_workflow(
            FetchBudgetedPagesWorkflow::run,
            input,
            WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id.clone()).build(),
        )
        .await?;
    // A handle without a run ID follows the fetcher through its continue-as-new chain.
    Ok(client.get_workflow_handle::<FetchBudgetedPagesWorkflow>(workflow_id))
}

async fn stop_fetcher(handle: &FetcherHandle) -> anyhow::Result<()> {
    handle
        .terminate(WorkflowTerminateOptions::default())
        .await?;
    Ok(())
}

/// Lists the virtual times page fetches were scheduled at, across the fetcher's runs.
async fn read_fetch_times(
    client: &Client,
    first_run_id: String,
    fetch_count: usize,
) -> anyhow::Result<Vec<SystemTime>> {
    let mut fetch_times = Vec::new();
    let mut next_run_id = Some(first_run_id);
    while let Some(run_id) = next_run_id.take() {
        for event in read_run_events(client, run_id).await? {
            match event.attributes {
                Some(Attributes::ActivityTaskScheduledEventAttributes(activity))
                    if activity
                        .activity_type
                        .as_ref()
                        .is_some_and(|activity_type| {
                            activity_type.name.contains("refresh_page")
                        }) =>
                {
                    let scheduled_at = event.event_time.context("event without a time")?;
                    fetch_times.push(SystemTime::try_from(scheduled_at)?);
                }
                Some(Attributes::WorkflowExecutionContinuedAsNewEventAttributes(continued)) => {
                    next_run_id = Some(continued.new_execution_run_id);
                }
                _ => {}
            }
        }
        if fetch_times.len() >= fetch_count {
            break;
        }
    }
    Ok(fetch_times)
}

async fn read_run_events(client: &Client, run_id: String) -> anyhow::Result<Vec<HistoryEvent>> {
    let run_handle = WorkflowExecutionInfo::builder()
        .namespace(client.namespace())
        .workflow_id(build_budgeted_fetch_workflow_id(Provider::AniDb))
        .run_id(run_id)
        .build()
        .bind_untyped(client.clone());
    Ok(run_handle
        .fetch_history(WorkflowFetchHistoryOptions::default())
        .into_events()
        .await?)
}

async fn read_first_run_id(handle: &FetcherHandle) -> anyhow::Result<String> {
    let description = handle.describe(WorkflowDescribeOptions::default()).await?;
    description
        .raw_description
        .workflow_execution_info
        .map(|execution| execution.first_run_id)
        .filter(|run_id| !run_id.is_empty())
        .context("the fetcher has no first run ID")
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_fetches_every_due_page_once_and_merges_changed_works()
-> anyhow::Result<()> {
    let addresses: Vec<String> = (0..=BUDGETED_FETCH_BATCH_SIZE)
        .map(|index| (100 + index).to_string())
        .collect();
    let fake = FakePorts::with_due_pages(&addresses.iter().map(String::as_str).collect::<Vec<_>>());
    fake.script_fetches(&addresses[0], [ScriptedFetch::Changed]);
    fake.script_fetches(&addresses[20], [ScriptedFetch::Changed]);

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        fake.wait_until(|state| state.started_batches.len() >= 2)
            .await?;
        stop_fetcher(&handle).await?;

        ensure!(fake.list_fetched_addresses() == addresses);
        ensure!(
            fake.list_merge_requests()
                == [
                    build_merge_request(&addresses[0]),
                    build_merge_request(&addresses[20])
                ]
        );
        let state = fake.state.lock().expect("lock");
        let seven_days = RefreshSettings::default().refresh_after();
        ensure!(
            state.due_requests[..2]
                == [(Provider::AniDb, seven_days, BUDGETED_FETCH_BATCH_SIZE); 2]
        );
        ensure!(
            state
                .fetch_calls
                .iter()
                .all(|(_, max_age)| *max_age == seven_days)
        );
        ensure!(state.recorded_failures.is_empty());
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_requested_pages_go_first_and_are_fetched_once()
-> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1", "2", "3"]);
    let fetch_gate = Arc::new(Notify::new());
    fake.state.lock().expect("lock").fetch_gate = Some(fetch_gate.clone());

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        fake.wait_for_fetches(1).await?;
        let mal_page = BudgetedPage {
            page_key: PageKey::new(Provider::Mal, EntityType::Anime, "8")?,
            ..build_budgeted_page("8")
        };
        let mut requested_pages = vec![mal_page];
        requested_pages.extend(["9", "3", "9", "1"].map(build_budgeted_page));
        for requested_page in requested_pages {
            handle
                .signal(
                    FetchBudgetedPagesWorkflow::page_requested,
                    requested_page,
                    WorkflowSignalOptions::default(),
                )
                .await?;
        }
        fake.state.lock().expect("lock").fetch_gate = None;
        fetch_gate.notify_one();
        fake.wait_for_fetches(4).await?;
        fake.wait_until(|state| state.due_requests.len() >= 3)
            .await?;
        stop_fetcher(&handle).await?;

        ensure!(
            fake.list_fetched_addresses() == ["1", "9", "3", "2"],
            "fetched {:?}",
            fake.list_fetched_addresses()
        );
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_blocked_provider_waits_a_day_then_two_and_keeps_pages()
-> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1"]);
    fake.script_fetches(
        "7",
        [
            ScriptedFetch::Blocked,
            ScriptedFetch::Blocked,
            ScriptedFetch::Changed,
            ScriptedFetch::Blocked,
        ],
    );

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let input = FetchBudgetedPagesInput {
            requested_pages: vec![build_budgeted_page("7"), build_budgeted_page("8")],
            ..FetchBudgetedPagesInput::new(Provider::AniDb)
        };
        let handle = start_fetcher(&client, input).await?;
        let first_run_id = read_first_run_id(&handle).await?;
        fake.wait_for_fetches(5).await?;
        stop_fetcher(&handle).await?;

        ensure!(
            fake.list_fetched_addresses() == ["7", "7", "7", "8", "1"],
            "fetched {:?}",
            fake.list_fetched_addresses()
        );
        ensure!(
            fake.state
                .lock()
                .expect("lock")
                .recorded_failures
                .is_empty()
        );
        let fetch_times = read_fetch_times(&client, first_run_id, 5).await?;
        let first_wait = fetch_times[1].duration_since(fetch_times[0])?;
        let second_wait = fetch_times[2].duration_since(fetch_times[1])?;
        ensure!(first_wait >= FIRST_PROVIDER_PAUSE && first_wait < FIRST_PROVIDER_PAUSE + HOUR);
        ensure!(
            second_wait >= FIRST_PROVIDER_PAUSE * 2
                && second_wait < FIRST_PROVIDER_PAUSE * 2 + HOUR
        );
        ensure!(fetch_times[3].duration_since(fetch_times[2])? < HOUR);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_three_unanswered_fetches_pause_but_service_errors_do_not()
-> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1", "2", "3", "4", "5", "6", "7", "8"]);
    fake.script_fetches("1", [ScriptedFetch::ServiceDown]);
    fake.script_fetches("2", [ScriptedFetch::Refused]);
    fake.script_fetches("3", [ScriptedFetch::ServiceDown]);
    for address in ["4", "5", "6", "7"] {
        fake.script_fetches(address, [ScriptedFetch::Unreachable]);
    }

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        let first_run_id = read_first_run_id(&handle).await?;
        fake.wait_for_fetches(8).await?;
        stop_fetcher(&handle).await?;

        ensure!(
            fake.list_fetched_addresses() == ["1", "2", "3", "4", "5", "6", "7", "8"],
            "fetched {:?}",
            fake.list_fetched_addresses()
        );
        ensure!(
            fake.state.lock().expect("lock").recorded_failures
                == ["1", "2", "3", "4", "5", "6", "7"]
        );
        let fetch_times = read_fetch_times(&client, first_run_id, 8).await?;
        ensure!(fetch_times[5].duration_since(fetch_times[0])? < HOUR);
        let first_wait = fetch_times[6].duration_since(fetch_times[5])?;
        let second_wait = fetch_times[7].duration_since(fetch_times[6])?;
        ensure!(first_wait >= FIRST_PROVIDER_PAUSE && first_wait < FIRST_PROVIDER_PAUSE + HOUR);
        ensure!(second_wait >= FIRST_PROVIDER_PAUSE * 2);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_error_answers_count_with_unanswered_fetches_toward_pause()
-> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1", "2", "3", "4"]);
    fake.script_fetches("1", [ScriptedFetch::ErrorResponse]);
    fake.script_fetches("2", [ScriptedFetch::Unreachable]);
    fake.script_fetches("3", [ScriptedFetch::ErrorResponse]);

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        let first_run_id = read_first_run_id(&handle).await?;
        fake.wait_for_fetches(4).await?;
        stop_fetcher(&handle).await?;

        ensure!(fake.list_fetched_addresses() == ["1", "2", "3", "4"]);
        ensure!(fake.state.lock().expect("lock").recorded_failures == ["1", "2", "3"]);
        let fetch_times = read_fetch_times(&client, first_run_id, 4).await?;
        let pause = fetch_times[3].duration_since(fetch_times[2])?;
        ensure!(pause >= FIRST_PROVIDER_PAUSE && pause < FIRST_PROVIDER_PAUSE + HOUR);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_not_found_answer_resets_count_without_failure_or_merge()
-> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1", "2", "3", "4", "5", "6"]);
    fake.script_fetches("1", [ScriptedFetch::Unreachable]);
    fake.script_fetches("2", [ScriptedFetch::ErrorResponse]);
    fake.script_fetches("3", [ScriptedFetch::NotFound]);
    fake.script_fetches("4", [ScriptedFetch::Unreachable]);
    fake.script_fetches("5", [ScriptedFetch::ErrorResponse]);

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        let first_run_id = read_first_run_id(&handle).await?;
        fake.wait_for_fetches(6).await?;
        stop_fetcher(&handle).await?;

        ensure!(fake.list_fetched_addresses() == ["1", "2", "3", "4", "5", "6"]);
        ensure!(fake.state.lock().expect("lock").recorded_failures == ["1", "2", "4", "5"]);
        ensure!(fake.list_merge_requests().is_empty());
        let fetch_times = read_fetch_times(&client, first_run_id, 6).await?;
        ensure!(fetch_times[5].duration_since(fetch_times[0])? < HOUR);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_unreachable_internal_service_retries_same_page_without_failure()
-> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1", "2"]);
    fake.script_fetches(
        "1",
        [
            ScriptedFetch::InternalServiceDown,
            ScriptedFetch::InternalServiceDown,
            ScriptedFetch::InternalServiceDown,
            ScriptedFetch::InternalServiceDown,
            ScriptedFetch::Changed,
        ],
    );

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        let first_run_id = read_first_run_id(&handle).await?;
        fake.wait_for_fetches(6).await?;
        stop_fetcher(&handle).await?;

        ensure!(fake.list_fetched_addresses() == ["1", "1", "1", "1", "1", "2"]);
        ensure!(
            fake.state
                .lock()
                .expect("lock")
                .recorded_failures
                .is_empty()
        );
        ensure!(fake.list_merge_requests() == [build_merge_request("1")]);
        let fetch_times = read_fetch_times(&client, first_run_id, 6).await?;
        for retry in fetch_times[..5].windows(2) {
            let wait = retry[1].duration_since(retry[0])?;
            ensure!(
                wait >= Duration::from_mins(1) && wait < HOUR,
                "waited {wait:?}"
            );
        }
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_refused_merge_or_failure_record_continues_with_next_page()
-> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1", "2", "3"]);
    fake.script_fetches("1", [ScriptedFetch::Changed]);
    fake.script_fetches("2", [ScriptedFetch::Refused]);
    {
        let mut state = fake.state.lock().expect("lock");
        state.is_start_refused = true;
        state.is_failure_record_refused = true;
    }

    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        fake.wait_for_fetches(3).await?;
        stop_fetcher(&handle).await?;
        ensure!(fake.list_fetched_addresses() == ["1", "2", "3"]);
        ensure!(fake.list_merge_requests() == [build_merge_request("1")]);
        ensure!(fake.state.lock().expect("lock").recorded_failures == ["2"]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_nothing_due_lists_again_hourly_and_wakes_on_request()
-> anyhow::Result<()> {
    let fake = FakePorts::default();
    let shared_fake = fake.clone();
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let fake = shared_fake;
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        let first_run_id = read_first_run_id(&handle).await?;
        fake.wait_until(|state| state.due_requests.len() >= 3)
            .await?;
        handle
            .signal(
                FetchBudgetedPagesWorkflow::page_requested,
                build_budgeted_page("5"),
                WorkflowSignalOptions::default(),
            )
            .await?;
        fake.wait_for_fetches(1).await?;
        stop_fetcher(&handle).await?;

        ensure!(fake.list_fetched_addresses() == ["5"]);
        let started_timers: Vec<Duration> = read_run_events(&client, first_run_id)
            .await?
            .into_iter()
            .filter_map(|event| match event.attributes {
                Some(Attributes::TimerStartedEventAttributes(timer)) => timer.start_to_fire_timeout,
                _ => None,
            })
            .map(Duration::try_from)
            .collect::<Result<_, _>>()?;
        ensure!(started_timers == [BUDGETED_FETCH_CHECK_INTERVAL]);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_ends_when_provider_is_not_budgeted() -> anyhow::Result<()> {
    let fake = FakePorts::with_due_pages(&["1"]);
    let settings = RefreshSettings::default().with_budgeted_providers([]);
    let shared_fake = fake.clone();
    with_fetcher_workers(fake, settings, |client| async move {
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        tokio::time::timeout(
            TEST_WAIT,
            handle.get_result(WorkflowGetResultOptions::default()),
        )
        .await??;
        let state = shared_fake.state.lock().expect("lock");
        ensure!(state.due_requests.is_empty() && state.fetch_calls.is_empty());
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_refused_listing_fails_with_reason() -> anyhow::Result<()> {
    let fake = FakePorts::default();
    fake.state.lock().expect("lock").is_due_listing_refused = true;
    with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
        let handle = start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
        let failure = tokio::time::timeout(
            TEST_WAIT,
            handle.get_result(WorkflowGetResultOptions::default()),
        )
        .await?
        .expect_err("a refused listing must fail the fetcher");
        let failure_chain = format!("{:?}", anyhow::Error::from(failure));
        ensure!(
            failure_chain.contains("refresh_after must be provided"),
            "{failure_chain}"
        );
        Ok(())
    })
    .await
}

#[tokio::test]
async fn fetch_budgeted_pages_workflow_cancelled_during_fetch_or_wait_ends_cancelled()
-> anyhow::Result<()> {
    for due_addresses in [&["1"][..], &[]] {
        let fake = FakePorts::with_due_pages(due_addresses);
        fake.state.lock().expect("lock").fetch_gate = Some(Arc::new(Notify::new()));
        let shared_fake = fake.clone();
        with_fetcher_workers(fake, RefreshSettings::default(), |client| async move {
            let handle =
                start_fetcher(&client, FetchBudgetedPagesInput::new(Provider::AniDb)).await?;
            if due_addresses.is_empty() {
                shared_fake
                    .wait_until(|state| !state.due_requests.is_empty())
                    .await?;
            } else {
                shared_fake.wait_for_fetches(1).await?;
            }
            handle.cancel(WorkflowCancelOptions::default()).await?;
            let cancellation = tokio::time::timeout(
                TEST_WAIT,
                handle.get_result(WorkflowGetResultOptions::default()),
            )
            .await?
            .expect_err("a cancelled fetcher has no result");
            ensure!(
                format!("{cancellation:?}")
                    .to_lowercase()
                    .contains("cancel"),
                "{cancellation:?}"
            );
            let state = shared_fake.state.lock().expect("lock");
            ensure!(state.recorded_failures.is_empty());
            Ok(())
        })
        .await?;
    }
    Ok(())
}
