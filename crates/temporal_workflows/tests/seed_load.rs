//! Local-server tests of `LoadSeedReleaseWorkflow` against an in-memory catalogue and seed store.

#![expect(
    clippy::expect_used,
    reason = "tests unwrap setup locks and fixture parsing"
)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use echora_domain::{EntityType, PageKey, Provider};
use futures::future::{BoxFuture, join_all};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{ObjectStore, ObjectStoreExt as _};
use temporal_workflows::testing::start_local_environment_with_dynamic_config;
use temporal_workflows::{
    AnimePageOwner, ApplySeedLoadItemsInput, BULK_CAPACITY_CHECK_INTERVAL, BudgetedPage,
    BulkRefreshSettings, CatalogueDataPort, CountedRuns, DEFAULT_ANIDB_DAILY_BUDGET,
    DEFAULT_MAX_PENDING_BULK_REFRESHES, DeleteAnimeAttempt, DueEntitiesRequest, DueEntity,
    EpisodeAiring, EpisodeTrackingSettings, LoadSeedReleaseInput, LoadSeedReleaseOutcome,
    LoadSeedReleaseWorkflow, MergeAttemptOutcome, NewAnime, PageMove, PageRename,
    PlanSeedLoadInput, PortError, RecordRefreshInput, RefreshPageOutput, RefreshSettings,
    RefreshState, RefreshTrigger, SEED_LOAD_PLAN_KEY, SEED_LOAD_WORKFLOW_ID, SeedLoadDataPort,
    SeedLoadPlanItem, StartEntityWorkflowsInput, UPDATE_SERVICE_TASK_QUEUE, UpcomingEpisode,
    UpdateServiceActivities, UpdateServicePorts, UpdateServiceWorkerConfig, WorkerQueueSpec,
    WorkflowStarterPort, build_open_agent_runs_query, build_open_bulk_runs_query,
    build_update_service_worker_options, compute_sha256_hex, write_plan_lines,
};
use temporalio_client::{
    Client, WorkflowGetResultOptions, WorkflowIdConflictPolicy, WorkflowStartOptions,
};
use temporalio_common::worker::WorkerDeploymentVersion;
use temporalio_sdk::Worker;
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use temporalio_sdk::testing::{ActivityEnvironment, ActivityEnvironmentError};
use tokio::sync::watch;
use uuid::Uuid;

const TEST_WAIT: Duration = Duration::from_secs(60);

/// Names of the log events emitted while the tests run.
static EMITTED_EVENT_NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Subscriber recording each event's name, so tests can check what the load logs.
struct EventNameRecorder;

impl tracing::Subscriber for EventNameRecorder {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        EMITTED_EVENT_NAMES
            .lock()
            .expect("lock")
            .push(event.metadata().name().to_owned());
    }

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
}

fn record_event_names() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let _ = tracing::subscriber::set_global_default(EventNameRecorder);
    });
}

#[derive(Debug, Clone, Copy)]
struct StoredWork {
    version: i64,
    merged_into_anime_id: Option<Uuid>,
}

#[derive(Default)]
struct CatalogueState {
    works: BTreeMap<Uuid, StoredWork>,
    source_owners: BTreeMap<PageKey, Uuid>,
    partial_links: BTreeSet<(Uuid, PageKey)>,
    missing_or_dead_pages: BTreeSet<PageKey>,
    empty_source_creates_seen: usize,
    started_batches: Vec<StartEntityWorkflowsInput>,
    delete_conflicts_left: usize,
    open_agent_run_counts: VecDeque<usize>,
    agent_run_count_calls: usize,
    running_refresh_counts: VecDeque<usize>,
}

impl CatalogueState {
    fn bump_version(&mut self, anime_id: Uuid) {
        if let Some(stored_work) = self.works.get_mut(&anime_id) {
            stored_work.version += 1;
        }
    }

    fn apply_source_move(&mut self, page_move: &PageMove) -> Result<bool, PortError> {
        let current_owner = self.source_owners.get(&page_move.page_key).copied();
        if current_owner == Some(page_move.to_anime_id) {
            return Ok(false);
        }
        match (current_owner, page_move.from_anime_id) {
            (Some(owner_id), Some(from_id)) if owner_id == from_id => self.bump_version(owner_id),
            (None, Some(from_id)) => {
                if !self
                    .partial_links
                    .remove(&(from_id, page_move.page_key.clone()))
                {
                    return Err(PortError::non_retryable(format!(
                        "page {} is not linked to {from_id}",
                        page_move.page_key
                    )));
                }
                self.bump_version(from_id);
            }
            (None, None) => {}
            (Some(owner_id), _) => {
                return Err(PortError::non_retryable(format!(
                    "page {} belongs to {owner_id}",
                    page_move.page_key
                )));
            }
        }
        self.partial_links
            .remove(&(page_move.to_anime_id, page_move.page_key.clone()));
        self.source_owners
            .insert(page_move.page_key.clone(), page_move.to_anime_id);
        self.bump_version(page_move.to_anime_id);
        Ok(true)
    }

    fn apply_partial_move(&mut self, page_move: &PageMove) -> Result<bool, PortError> {
        let current_owner = self.source_owners.get(&page_move.page_key).copied();
        if current_owner.is_some() && current_owner == page_move.from_anime_id {
            self.source_owners.remove(&page_move.page_key);
            self.partial_links
                .insert((page_move.to_anime_id, page_move.page_key.clone()));
            self.bump_version(page_move.to_anime_id);
            return Ok(true);
        }
        if current_owner == Some(page_move.to_anime_id) {
            return Err(PortError::non_retryable(format!(
                "page {} is already a source of {}",
                page_move.page_key, page_move.to_anime_id
            )));
        }
        if let Some(from_id) = page_move.from_anime_id
            && from_id != page_move.to_anime_id
        {
            self.partial_links
                .remove(&(from_id, page_move.page_key.clone()));
        }
        let is_new_link = self
            .partial_links
            .insert((page_move.to_anime_id, page_move.page_key.clone()));
        if is_new_link {
            self.bump_version(page_move.to_anime_id);
        }
        Ok(is_new_link)
    }

    fn apply_rename(&mut self, page_rename: &PageRename) -> Result<Vec<Uuid>, PortError> {
        let old_owner = self.source_owners.get(&page_rename.old_page_key).copied();
        let new_owner = self.source_owners.get(&page_rename.new_page_key).copied();
        if old_owner.is_some() && new_owner.is_some() {
            return Err(PortError::non_retryable("both pages are sources"));
        }
        let mut renamed_works: Vec<Uuid> = Vec::new();
        if let Some(owner_id) = old_owner {
            self.source_owners.remove(&page_rename.old_page_key);
            self.source_owners
                .insert(page_rename.new_page_key.clone(), owner_id);
            renamed_works.push(owner_id);
        }
        let partial_holders: Vec<Uuid> = self
            .partial_links
            .iter()
            .filter(|(_, page_key)| *page_key == page_rename.old_page_key)
            .map(|(anime_id, _)| *anime_id)
            .collect();
        for anime_id in partial_holders {
            self.partial_links
                .remove(&(anime_id, page_rename.old_page_key.clone()));
            self.partial_links
                .insert((anime_id, page_rename.new_page_key.clone()));
            renamed_works.push(anime_id);
        }
        for &anime_id in &renamed_works {
            self.bump_version(anime_id);
        }
        Ok(renamed_works)
    }

    fn check_one_source_per_provider(&self) -> Result<(), PortError> {
        let mut providers_by_work = BTreeSet::new();
        for (page_key, anime_id) in &self.source_owners {
            if !providers_by_work.insert((*anime_id, page_key.provider())) {
                return Err(PortError::non_retryable(format!(
                    "work {anime_id} holds two {} source pages",
                    page_key.provider()
                )));
            }
        }
        Ok(())
    }

    fn list_works(&self) -> BTreeSet<(BTreeSet<String>, BTreeSet<String>)> {
        self.works
            .iter()
            .filter(|(_, stored_work)| stored_work.merged_into_anime_id.is_none())
            .map(|(&anime_id, _)| {
                let source_pages = self
                    .source_owners
                    .iter()
                    .filter(|(_, owner_id)| **owner_id == anime_id)
                    .map(|(page_key, _)| page_key.to_string())
                    .collect();
                let partial_pages = self
                    .partial_links
                    .iter()
                    .filter(|(holder_id, _)| *holder_id == anime_id)
                    .map(|(_, page_key)| page_key.to_string())
                    .collect();
                (source_pages, partial_pages)
            })
            .collect()
    }
}

#[derive(Clone, Default)]
struct FakeCatalogue {
    state: Arc<Mutex<CatalogueState>>,
}

fn build_port_reply<T: Send + 'static>(
    outcome: Result<T, PortError>,
) -> BoxFuture<'static, Result<T, PortError>> {
    Box::pin(async move { outcome })
}

fn build_refused_reply<T: Send + 'static>() -> BoxFuture<'static, Result<T, PortError>> {
    build_port_reply(Err(PortError::non_retryable(
        "the seed load never calls the refresh ports",
    )))
}

impl SeedLoadDataPort for FakeCatalogue {
    fn find_anime_page_owners(
        &self,
        page_keys: Vec<PageKey>,
    ) -> BoxFuture<'_, Result<Vec<AnimePageOwner>, PortError>> {
        let state = self.state.lock().expect("lock");
        let mut page_owners = Vec::new();
        for page_key in page_keys {
            if let Some(&anime_id) = state.source_owners.get(&page_key) {
                page_owners.push(AnimePageOwner {
                    is_missing_or_dead: state.missing_or_dead_pages.contains(&page_key),
                    page_key: page_key.clone(),
                    anime_id,
                    is_partial_source: false,
                });
            }
            page_owners.extend(
                state
                    .partial_links
                    .iter()
                    .filter(|(_, linked_page)| *linked_page == page_key)
                    .map(|(anime_id, _)| AnimePageOwner {
                        page_key: page_key.clone(),
                        anime_id: *anime_id,
                        is_partial_source: true,
                        is_missing_or_dead: false,
                    }),
            );
        }
        build_port_reply(Ok(page_owners))
    }

    fn list_anime_source_pages(
        &self,
        anime_ids: Vec<Uuid>,
    ) -> BoxFuture<'_, Result<Vec<AnimePageOwner>, PortError>> {
        let state = self.state.lock().expect("lock");
        build_port_reply(Ok(state
            .source_owners
            .iter()
            .filter(|(_, owner_id)| anime_ids.contains(owner_id))
            .map(|(page_key, owner_id)| AnimePageOwner {
                is_missing_or_dead: state.missing_or_dead_pages.contains(page_key),
                page_key: page_key.clone(),
                anime_id: *owner_id,
                is_partial_source: false,
            })
            .collect()))
    }

    fn create_anime(
        &self,
        new_works: Vec<NewAnime>,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        let mut state = self.state.lock().expect("lock");
        let mut created_ids = Vec::new();
        for new_work in new_works {
            if new_work.source_pages.is_empty() {
                state.empty_source_creates_seen += 1;
            }
            if state.works.contains_key(&new_work.anime_id) {
                continue;
            }
            if let Some(page_key) = new_work
                .source_pages
                .iter()
                .find(|page_key| state.source_owners.contains_key(*page_key))
            {
                return build_port_reply(Err(PortError::non_retryable(format!(
                    "page {page_key} already has a work"
                ))));
            }
            state.works.insert(
                new_work.anime_id,
                StoredWork {
                    version: 1,
                    merged_into_anime_id: None,
                },
            );
            for page_key in new_work.source_pages {
                state.source_owners.insert(page_key, new_work.anime_id);
            }
            for page_key in new_work.partial_source_pages {
                state.partial_links.insert((new_work.anime_id, page_key));
            }
            created_ids.push(new_work.anime_id);
        }
        build_port_reply(Ok(created_ids))
    }

    fn relink_pages(
        &self,
        page_moves: Vec<PageMove>,
        page_renames: Vec<PageRename>,
        create_anime_ids: Vec<Uuid>,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        let mut state = self.state.lock().expect("lock");
        let outcome = (|| {
            for anime_id in create_anime_ids {
                state.works.entry(anime_id).or_insert(StoredWork {
                    version: 1,
                    merged_into_anime_id: None,
                });
            }
            let mut affected_ids = BTreeSet::new();
            for page_move in page_moves.iter().filter(|entry| !entry.is_partial_source) {
                if state.apply_source_move(page_move)? {
                    affected_ids.insert(page_move.to_anime_id);
                    affected_ids.extend(page_move.from_anime_id);
                }
            }
            for page_move in page_moves.iter().filter(|entry| entry.is_partial_source) {
                if state.apply_partial_move(page_move)? {
                    affected_ids.insert(page_move.to_anime_id);
                }
            }
            for page_rename in &page_renames {
                affected_ids.extend(state.apply_rename(page_rename)?);
            }
            state.check_one_source_per_provider()?;
            Ok(affected_ids.into_iter().collect())
        })();
        build_port_reply(outcome)
    }

    fn load_anime_version(&self, anime_id: Uuid) -> BoxFuture<'_, Result<Option<i64>, PortError>> {
        let state = self.state.lock().expect("lock");
        build_port_reply(Ok(state
            .works
            .get(&anime_id)
            .filter(|stored_work| stored_work.merged_into_anime_id.is_none())
            .map(|stored_work| stored_work.version)))
    }

    fn delete_anime(
        &self,
        anime_id: Uuid,
        expected_version: i64,
        merged_into_anime_id: Uuid,
    ) -> BoxFuture<'_, Result<DeleteAnimeAttempt, PortError>> {
        let mut state = self.state.lock().expect("lock");
        if state.delete_conflicts_left > 0 {
            state.delete_conflicts_left -= 1;
            return build_port_reply(Ok(DeleteAnimeAttempt::VersionConflict));
        }
        let Some(stored_work) = state.works.get_mut(&anime_id) else {
            return build_port_reply(Err(PortError::non_retryable("missing work")));
        };
        if stored_work.version != expected_version {
            return build_port_reply(Ok(DeleteAnimeAttempt::VersionConflict));
        }
        stored_work.version += 1;
        stored_work.merged_into_anime_id = Some(merged_into_anime_id);
        state
            .source_owners
            .retain(|_, owner_id| *owner_id != anime_id);
        state
            .partial_links
            .retain(|(holder_id, _)| *holder_id != anime_id);
        build_port_reply(Ok(DeleteAnimeAttempt::Deleted))
    }
}

impl WorkflowStarterPort for FakeCatalogue {
    fn start_entity_workflows(
        &self,
        input: StartEntityWorkflowsInput,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let started_count = input.target_count();
        self.state.lock().expect("lock").started_batches.push(input);
        build_port_reply(Ok(started_count))
    }

    fn count_open_bulk_runs(
        &self,
        _trigger: RefreshTrigger,
        counted_runs: CountedRuns,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let mut state = self.state.lock().expect("lock");
        let open_count = match counted_runs {
            CountedRuns::AgentRuns => {
                state.agent_run_count_calls += 1;
                state.open_agent_run_counts.pop_front().unwrap_or(0)
            }
            CountedRuns::Refreshes => state.running_refresh_counts.pop_front().unwrap_or(0),
        };
        build_port_reply(Ok(open_count))
    }
}

impl CatalogueDataPort for FakeCatalogue {
    fn load_refresh_state(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>> {
        build_refused_reply()
    }

    fn fetch_and_store_page(
        &self,
        _page_key: PageKey,
        _max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        build_refused_reply()
    }

    fn record_page_failure(
        &self,
        _page_key: PageKey,
        _failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        build_refused_reply()
    }

    fn merge_entity_attempt(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
        _merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>> {
        build_refused_reply()
    }

    fn record_refresh(&self, _input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>> {
        build_refused_reply()
    }

    fn list_due_entities(
        &self,
        _request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>> {
        build_refused_reply()
    }

    fn list_requested_merges(
        &self,
        _entity_type: EntityType,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        build_refused_reply()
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
        build_refused_reply()
    }

    fn get_episode_airing(
        &self,
        _anime_id: Uuid,
        _episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>> {
        build_refused_reply()
    }

    fn mark_episode_aired(&self, _episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>> {
        build_refused_reply()
    }
}

fn parse_page_key(text: &str) -> PageKey {
    text.parse().expect("valid test page key")
}

fn store_work(catalogue: &FakeCatalogue, anime_id: Uuid, source_pages: &[&str]) {
    let mut state = catalogue.state.lock().expect("lock");
    state.works.insert(
        anime_id,
        StoredWork {
            version: 1,
            merged_into_anime_id: None,
        },
    );
    for page_text in source_pages {
        state
            .source_owners
            .insert(parse_page_key(page_text), anime_id);
    }
}

fn build_seed_line_text(source_pages: &[&str], partial_source_pages: &[&str]) -> String {
    serde_json::json!({
        "source_pages": source_pages,
        "partial_source_pages": partial_source_pages,
    })
    .to_string()
}

fn build_expected_work(
    source_pages: &[&str],
    partial_pages: &[&str],
) -> (BTreeSet<String>, BTreeSet<String>) {
    (
        source_pages.iter().map(|text| (*text).to_owned()).collect(),
        partial_pages
            .iter()
            .map(|text| (*text).to_owned())
            .collect(),
    )
}

async fn write_seed(seed_store: &InMemory, seed_text: &str) -> String {
    seed_store
        .put(
            &StorePath::from("cleaned_seed.jsonl"),
            seed_text.as_bytes().to_vec().into(),
        )
        .await
        .expect("write seed");
    compute_sha256_hex(seed_text.as_bytes())
}

async fn run_seed_load(
    client: &Client,
    seed_sha256: String,
) -> anyhow::Result<LoadSeedReleaseOutcome> {
    let handle = client
        .start_workflow(
            LoadSeedReleaseWorkflow::run,
            LoadSeedReleaseInput {
                seed_key: "cleaned_seed.jsonl".to_owned(),
                seed_sha256,
                plan: None,
                next_item: 0,
                next_byte_offset: 0,
                refreshes_started: 0,
            },
            WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, SEED_LOAD_WORKFLOW_ID)
                .id_conflict_policy(WorkflowIdConflictPolicy::Fail)
                .build(),
        )
        .await?;
    tokio::time::timeout(
        TEST_WAIT,
        handle.get_result(WorkflowGetResultOptions::default()),
    )
    .await?
    .map_err(|err| anyhow::anyhow!("seed load failed: {err:?}"))
}

async fn run_with_seed_load_worker<T, F, Fut>(
    catalogue: FakeCatalogue,
    seed_store: Arc<InMemory>,
    body: F,
) -> anyhow::Result<T>
where
    F: FnOnce(Client) -> Fut,
    Fut: Future<Output = anyhow::Result<T>>,
{
    run_with_configured_seed_load_worker(catalogue, seed_store, &[], body).await
}

async fn run_with_configured_seed_load_worker<T, F, Fut>(
    catalogue: FakeCatalogue,
    seed_store: Arc<InMemory>,
    dynamic_config_values: &[&str],
    body: F,
) -> anyhow::Result<T>
where
    F: FnOnce(Client) -> Fut,
    Fut: Future<Output = anyhow::Result<T>>,
{
    record_event_names();
    let environment =
        start_local_environment_with_dynamic_config(None, dynamic_config_values).await?;
    let client = environment.client().clone();
    let ports = UpdateServicePorts::new(catalogue.clone(), catalogue.clone())
        .with_seed_load(catalogue, seed_store as Arc<dyn ObjectStore>);
    let config = UpdateServiceWorkerConfig {
        deployment_version: WorkerDeploymentVersion::builder()
            .deployment_name("update-service".to_owned())
            .build_id("seed-load-test".to_owned())
            .build(),
        versioning_behavior: None,
        graceful_shutdown_period: Some(Duration::from_secs(2)),
        ports,
        refresh_settings: RefreshSettings::default(),
        bulk_refresh_settings: BulkRefreshSettings::default(),
        episode_tracking_settings: EpisodeTrackingSettings::default(),
        anidb_daily_budget: DEFAULT_ANIDB_DAILY_BUDGET,
    };
    let runtime = Runtime::from_current_tokio(RuntimeOptions::default())?;
    let worker = Worker::new(
        &runtime,
        client.clone(),
        build_update_service_worker_options(WorkerQueueSpec::UpdateService, &config)?,
    )?;

    let (stop_tx, mut stop_rx) = watch::channel(false);
    let worker_run = worker.run_until(async move {
        let _ = stop_rx.wait_for(|stopping| *stopping).await;
    });
    let test_run = async {
        let output = body(client).await;
        stop_tx.send_replace(true);
        output
    };
    let (test_outcome, worker_results) = tokio::join!(test_run, join_all([worker_run]));
    for worker_result in worker_results {
        worker_result?;
    }
    let output = test_outcome?;
    environment.shutdown().await?;
    Ok(output)
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one load covers a rename, a join, a split, a new work and an unchanged work"
)]
async fn load_seed_release_workflow_matches_catalogue_to_seed_and_repeat_load_changes_nothing()
-> anyhow::Result<()> {
    let catalogue = FakeCatalogue::default();
    let renamed_work = Uuid::now_v7();
    let joining_work = Uuid::now_v7();
    let joined_work = Uuid::now_v7();
    let split_work = Uuid::now_v7();
    let unchanged_work = Uuid::now_v7();
    store_work(
        &catalogue,
        renamed_work,
        &[
            "mal:anime:1",
            "kitsu:anime:1",
            "anime_planet:anime:old-slug",
        ],
    );
    catalogue
        .state
        .lock()
        .expect("lock")
        .missing_or_dead_pages
        .insert(parse_page_key("anime_planet:anime:old-slug"));
    store_work(
        &catalogue,
        joining_work,
        &["mal:anime:2", "anilist:anime:2"],
    );
    store_work(&catalogue, joined_work, &["kitsu:anime:2"]);
    store_work(
        &catalogue,
        split_work,
        &["mal:anime:3", "anilist:anime:3", "kitsu:anime:3"],
    );
    let pure_split_work = Uuid::now_v7();
    store_work(
        &catalogue,
        pure_split_work,
        &["mal:anime:4", "anilist:anime:4", "kitsu:anime:4"],
    );
    let live_unlisted_work = Uuid::now_v7();
    store_work(
        &catalogue,
        live_unlisted_work,
        &["mal:anime:6", "anime_planet:anime:live-old"],
    );
    store_work(&catalogue, unchanged_work, &["mal:anime:5"]);

    let seed_text = [
        build_seed_line_text(
            &[
                "mal:anime:1",
                "kitsu:anime:1",
                "anime_planet:anime:new-slug",
            ],
            &[],
        ),
        build_seed_line_text(&["mal:anime:2", "anilist:anime:2", "kitsu:anime:2"], &[]),
        build_seed_line_text(&["mal:anime:3", "anilist:anime:3"], &[]),
        build_seed_line_text(&["kitsu:anime:3", "anidb:anime:3"], &[]),
        build_seed_line_text(&["mal:anime:4", "anilist:anime:4"], &[]),
        build_seed_line_text(&["kitsu:anime:4"], &[]),
        build_seed_line_text(&["mal:anime:6", "anime_planet:anime:live-new"], &[]),
        build_seed_line_text(&["mal:anime:999", "anilist:anime:999"], &["mal:anime:1"]),
        build_seed_line_text(&["mal:anime:5"], &[]),
    ]
    .join("\n");
    let seed_store = Arc::new(InMemory::new());
    let seed_sha256 = write_seed(&seed_store, &seed_text).await;

    let (first_outcome, repeat_outcome) = run_with_seed_load_worker(
        catalogue.clone(),
        Arc::clone(&seed_store),
        |client| async move {
            let first_outcome = run_seed_load(&client, seed_sha256.clone()).await?;
            let repeat_outcome = run_seed_load(&client, seed_sha256).await?;
            Ok((first_outcome, repeat_outcome))
        },
    )
    .await?;

    let plan_bytes = seed_store
        .get(&StorePath::from(SEED_LOAD_PLAN_KEY))
        .await?
        .bytes()
        .await?;
    assert_eq!(
        compute_sha256_hex(&plan_bytes),
        repeat_outcome.plan.plan_sha256
    );
    let state = catalogue.state.lock().expect("lock");
    assert_eq!(
        state.list_works(),
        BTreeSet::from([
            build_expected_work(
                &[
                    "mal:anime:1",
                    "kitsu:anime:1",
                    "anime_planet:anime:new-slug"
                ],
                &[],
            ),
            build_expected_work(&["mal:anime:2", "anilist:anime:2", "kitsu:anime:2"], &[]),
            build_expected_work(&["mal:anime:3", "anilist:anime:3"], &[]),
            build_expected_work(&["kitsu:anime:3", "anidb:anime:3"], &[]),
            build_expected_work(&["mal:anime:4", "anilist:anime:4"], &[]),
            build_expected_work(&["kitsu:anime:4"], &[]),
            build_expected_work(
                &["mal:anime:6", "anime_planet:anime:live-new"],
                &["anime_planet:anime:live-old"],
            ),
            build_expected_work(&["mal:anime:999", "anilist:anime:999"], &["mal:anime:1"]),
            build_expected_work(&["mal:anime:5"], &[]),
        ])
    );
    assert_eq!(
        state.empty_source_creates_seen, 0,
        "pure split work must be created atomically in relink_pages, never with empty source_pages"
    );
    assert_eq!(
        state.works[&joined_work].merged_into_anime_id,
        Some(joining_work)
    );
    assert_eq!(state.works[&unchanged_work].version, 1);

    assert_eq!(first_outcome.plan.create_count, 2);
    assert_eq!(first_outcome.plan.delete_count, 1);
    assert_eq!(first_outcome.refreshes_started, 8);
    let stored_merges: BTreeSet<Uuid> = state
        .started_batches
        .iter()
        .flat_map(|batch| batch.merge_requests.iter().map(|target| target.entity_id))
        .collect();
    assert_eq!(
        stored_merges,
        BTreeSet::from([
            renamed_work,
            joining_work,
            split_work,
            pure_split_work,
            live_unlisted_work,
        ])
    );
    let new_work_starts: usize = state
        .started_batches
        .iter()
        .map(|batch| batch.refresh_starts.len())
        .sum();
    assert_eq!(new_work_starts, 3);
    assert!(
        state
            .started_batches
            .iter()
            .all(|batch| batch.trigger == RefreshTrigger::Seed)
    );

    assert_eq!(repeat_outcome.plan.count_items(), 0);
    assert!(
        EMITTED_EVENT_NAMES
            .lock()
            .expect("lock")
            .iter()
            .any(|event_name| event_name == "update_service.seed_load.plan_written")
    );
    assert_eq!(repeat_outcome.refreshes_started, 0);
    assert_eq!(state.started_batches.len(), 1);
    Ok(())
}

#[tokio::test]
async fn load_seed_release_workflow_changed_seed_fails_naming_both_hashes() -> anyhow::Result<()> {
    let catalogue = FakeCatalogue::default();
    let seed_store = Arc::new(InMemory::new());
    let seed_sha256 = write_seed(&seed_store, &build_seed_line_text(&["mal:anime:1"], &[])).await;
    write_seed(&seed_store, &build_seed_line_text(&["mal:anime:2"], &[])).await;

    let load_error =
        run_with_seed_load_worker(catalogue.clone(), seed_store, |client| async move {
            Ok(run_seed_load(&client, seed_sha256.clone())
                .await
                .expect_err("changed seed refused"))
        })
        .await?;

    let error_chain = format!("{load_error:#}");
    assert!(
        error_chain.contains("cleaned_seed.jsonl has SHA-256"),
        "unexpected error: {error_chain}"
    );
    assert!(catalogue.state.lock().expect("lock").works.is_empty());
    Ok(())
}

fn build_activity_environment(
    catalogue: &FakeCatalogue,
    seed_store: Option<Arc<InMemory>>,
) -> ActivityEnvironment {
    let ports = UpdateServicePorts::new(catalogue.clone(), catalogue.clone());
    let ports = match seed_store {
        Some(seed_store) => {
            ports.with_seed_load(catalogue.clone(), seed_store as Arc<dyn ObjectStore>)
        }
        None => ports,
    };
    ActivityEnvironment::builder()
        .register_activities(UpdateServiceActivities::new(ports))
        .build()
}

fn read_failure_text(activity_error: &ActivityEnvironmentError) -> String {
    format!("{activity_error:?}")
}

async fn write_plan(
    seed_store: &InMemory,
    plan_items: &[SeedLoadPlanItem],
) -> (String, Option<String>) {
    let plan_bytes = write_plan_lines(plan_items).expect("written plan");
    let plan_sha256 = compute_sha256_hex(&plan_bytes);
    let put_result = seed_store
        .put(&StorePath::from(SEED_LOAD_PLAN_KEY), plan_bytes.into())
        .await
        .expect("write plan");
    (plan_sha256, put_result.e_tag)
}

fn build_item_run(
    plan_sha256: String,
    plan_etag: Option<String>,
    first_item: u64,
    byte_offset: u64,
    item_count: u32,
) -> ApplySeedLoadItemsInput {
    ApplySeedLoadItemsInput {
        plan_key: SEED_LOAD_PLAN_KEY.to_owned(),
        plan_sha256,
        plan_etag,
        first_item,
        byte_offset,
        item_count,
    }
}

#[tokio::test]
async fn plan_seed_load_unreadable_seed_files_refused_naming_file() {
    let catalogue = FakeCatalogue::default();
    let seed_store = Arc::new(InMemory::new());
    seed_store
        .put(&StorePath::from("binary.jsonl"), vec![0xff, 0xfe].into())
        .await
        .expect("write binary seed");
    let env = build_activity_environment(&catalogue, Some(Arc::clone(&seed_store)));

    let missing_error = env
        .run(
            UpdateServiceActivities::plan_seed_load,
            PlanSeedLoadInput {
                seed_key: "missing.jsonl".to_owned(),
                seed_sha256: compute_sha256_hex(b""),
            },
        )
        .await
        .expect_err("missing seed refused");
    assert!(
        read_failure_text(&missing_error).contains(
            "the seed store has no missing.jsonl; check the key the load was started with"
        )
    );

    let binary_error = env
        .run(
            UpdateServiceActivities::plan_seed_load,
            PlanSeedLoadInput {
                seed_key: "binary.jsonl".to_owned(),
                seed_sha256: compute_sha256_hex(&[0xff, 0xfe]),
            },
        )
        .await
        .expect_err("binary seed refused");
    assert!(read_failure_text(&binary_error).contains("binary.jsonl is not UTF-8 text"));

    let malformed_sha256 = write_seed(&seed_store, "{\"source_pages\":[\"mal:21\"]}").await;
    let malformed_error = env
        .run(
            UpdateServiceActivities::plan_seed_load,
            PlanSeedLoadInput {
                seed_key: "cleaned_seed.jsonl".to_owned(),
                seed_sha256: malformed_sha256,
            },
        )
        .await
        .expect_err("malformed seed refused");
    assert!(read_failure_text(&malformed_error).contains("cleaned_seed.jsonl line 1"));
}

#[tokio::test]
async fn seed_load_activities_worker_without_seed_store_refused() {
    let env = build_activity_environment(&FakeCatalogue::default(), None);
    let missing_store_error = env
        .run(
            UpdateServiceActivities::plan_seed_load,
            PlanSeedLoadInput {
                seed_key: "cleaned_seed.jsonl".to_owned(),
                seed_sha256: compute_sha256_hex(b""),
            },
        )
        .await
        .expect_err("worker without seed store refused");
    assert!(
        read_failure_text(&missing_store_error)
            .contains("this worker has no seed store or seed-load port")
    );
    let noop_count_error = UpdateServicePorts::noop()
        .starter()
        .count_open_bulk_runs(RefreshTrigger::Seed, CountedRuns::AgentRuns)
        .await
        .expect_err("noop starter refuses");
    assert_eq!(
        noop_count_error.to_string(),
        "WorkflowStarterPort is not configured"
    );
}

#[tokio::test]
async fn seed_load_item_runs_changed_plan_and_wrong_step_refused() {
    let catalogue = FakeCatalogue::default();
    let seed_store = Arc::new(InMemory::new());
    let (plan_sha256, plan_etag) = write_plan(
        &seed_store,
        &[SeedLoadPlanItem::Refresh {
            anime_id: Uuid::now_v7(),
            is_new_work: true,
        }],
    )
    .await;
    let env = build_activity_environment(&catalogue, Some(Arc::clone(&seed_store)));

    // Both full-file hash fallback (plan_etag = None) and conditional range read (stale ETag)
    // refuse a changed plan naming both SHA-256 hashes without duplicating the message in cause.
    let changed_plan_error = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(compute_sha256_hex(b"another plan"), None, 0, 0, 1),
        )
        .await
        .expect_err("changed plan refused");
    let changed_plan_text = read_failure_text(&changed_plan_error);
    assert!(changed_plan_text.contains(&format!(
        "seed_load_plan.jsonl now has SHA-256 {plan_sha256} and changed since the load wrote it \
         with SHA-256 {}; start the load again, which writes a new plan",
        compute_sha256_hex(b"another plan")
    )));
    assert!(!changed_plan_text.contains("current hash"));
    assert_eq!(
        changed_plan_text
            .matches("seed_load_plan.jsonl now has SHA-256")
            .count(),
        1,
        "non-retryable file refusal must not duplicate its message in a nested source: {changed_plan_text}"
    );

    let stale_etag_error = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(
                compute_sha256_hex(b"another plan"),
                Some("\"stale-etag\"".to_owned()),
                0,
                0,
                1,
            ),
        )
        .await
        .expect_err("stale etag refused non-retryably");
    let stale_etag_text = read_failure_text(&stale_etag_error);
    assert!(stale_etag_text.contains(&format!(
        "seed_load_plan.jsonl now has SHA-256 {plan_sha256} and changed since the load wrote it"
    )));
    assert!(stale_etag_text.contains("start the load again, which writes a new plan"));

    let refresh_in_apply_error = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(plan_sha256.clone(), plan_etag.clone(), 0, 0, 1),
        )
        .await
        .expect_err("refresh item in an apply run refused");
    assert!(
        read_failure_text(&refresh_in_apply_error).contains("refreshes start in their own runs")
    );

    let (create_sha256, create_etag) = write_plan(
        &seed_store,
        &[SeedLoadPlanItem::Create(NewAnime {
            anime_id: Uuid::now_v7(),
            source_pages: vec![parse_page_key("mal:anime:1")],
            partial_source_pages: Vec::new(),
        })],
    )
    .await;
    let create_in_refresh_error = env
        .run(
            UpdateServiceActivities::start_seed_load_refreshes,
            build_item_run(create_sha256, create_etag, 0, 0, 1),
        )
        .await
        .expect_err("create item in a refresh run refused");
    assert!(
        read_failure_text(&create_in_refresh_error)
            .contains("is not a refresh, but this run starts refreshes only")
    );
    assert_eq!(
        catalogue.state.lock().expect("lock").started_batches.len(),
        0
    );
}

#[tokio::test]
async fn apply_seed_load_items_delete_retries_conflicts_and_counts_gone_work_done() {
    let catalogue = FakeCatalogue::default();
    let deleted_work = Uuid::now_v7();
    let receiving_work = Uuid::now_v7();
    store_work(&catalogue, deleted_work, &[]);
    store_work(&catalogue, receiving_work, &["mal:anime:1"]);
    catalogue.state.lock().expect("lock").delete_conflicts_left = 2;
    let seed_store = Arc::new(InMemory::new());
    let delete_items = [
        SeedLoadPlanItem::Delete {
            anime_id: deleted_work,
            merged_into_anime_id: receiving_work,
        },
        SeedLoadPlanItem::Delete {
            anime_id: Uuid::now_v7(),
            merged_into_anime_id: receiving_work,
        },
    ];
    let (plan_sha256, plan_etag) = write_plan(&seed_store, &delete_items).await;
    let env = build_activity_environment(&catalogue, Some(Arc::clone(&seed_store)));

    // Apply sequentially across two 1-item batches using next_byte_offset to verify O(N) range scan.
    let first_output = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(plan_sha256.clone(), plan_etag.clone(), 0, 0, 1),
        )
        .await
        .expect("first delete applied");
    assert_eq!(first_output.items_applied, 1);
    assert!(first_output.next_byte_offset > 0);
    let second_output = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(
                plan_sha256.clone(),
                plan_etag,
                1,
                first_output.next_byte_offset,
                1,
            ),
        )
        .await
        .expect("second delete applied");
    assert_eq!(second_output.items_applied, 1);
    assert!(second_output.next_byte_offset > first_output.next_byte_offset);
    assert_eq!(
        catalogue.state.lock().expect("lock").works[&deleted_work].merged_into_anime_id,
        Some(receiving_work)
    );

    let conflicted_work = Uuid::now_v7();
    store_work(&catalogue, conflicted_work, &[]);
    catalogue.state.lock().expect("lock").delete_conflicts_left = 100;
    let (conflicted_sha256, conflicted_etag) = write_plan(
        &seed_store,
        &[SeedLoadPlanItem::Delete {
            anime_id: conflicted_work,
            merged_into_anime_id: receiving_work,
        }],
    )
    .await;
    let conflicts_error = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(conflicted_sha256, conflicted_etag, 0, 0, 1),
        )
        .await
        .expect_err("endless conflicts retried by Temporal");
    let conflicts_text = read_failure_text(&conflicts_error);
    assert!(conflicts_text.contains(&format!(
        "work {conflicted_work} changed version 10 times while being deleted into {receiving_work}"
    )));
}

#[test]
fn build_open_agent_runs_query_counts_open_agent_runs_of_trigger() {
    assert_eq!(
        build_open_agent_runs_query(RefreshTrigger::Seed),
        "RefreshTrigger = 'seed' AND ExecutionStatus = 'Running' \
         AND WorkflowType = 'RunAgentBranchWorkflow'"
    );
    assert_eq!(
        build_open_bulk_runs_query(RefreshTrigger::Seed, CountedRuns::AgentRuns),
        build_open_agent_runs_query(RefreshTrigger::Seed)
    );
}

#[tokio::test]
async fn apply_seed_load_items_reads_multi_chunk_range_across_batches() {
    let catalogue = FakeCatalogue::default();
    let seed_store = Arc::new(InMemory::new());
    // Build a plan larger than the 256 KiB range chunk so conditional range reads cross
    // multiple chunk boundaries and advance byte_offset cleanly across consecutive batches.
    let mut create_items = Vec::with_capacity(2_600);
    for idx in 1..=2_600u32 {
        create_items.push(SeedLoadPlanItem::Create(NewAnime {
            anime_id: Uuid::now_v7(),
            source_pages: vec![
                format!("mal:anime:{idx}").parse().expect("valid page key"),
                format!(
                    "anime_planet:anime:very-long-anime-planet-slug-for-chunk-boundary-test-{idx:05}"
                )
                .parse()
                .expect("valid page key"),
            ],
            partial_source_pages: Vec::new(),
        }));
    }
    let plan_bytes = write_plan_lines(&create_items).expect("serialize large plan");
    assert!(
        plan_bytes.len() > 262_144,
        "test plan must exceed 256 KiB range chunk size, got {} bytes",
        plan_bytes.len()
    );
    let (plan_sha256, plan_etag) = write_plan(&seed_store, &create_items).await;
    assert!(plan_etag.is_some());

    let env = build_activity_environment(&catalogue, Some(Arc::clone(&seed_store)));
    let mut offset = 0u64;
    let mut first_item = 0u64;
    let total = u64::try_from(create_items.len()).expect("len fits u64");
    while first_item < total {
        let count = u32::try_from((total - first_item).min(500)).expect("batch fits u32");
        let output = env
            .run(
                UpdateServiceActivities::apply_seed_load_items,
                build_item_run(
                    plan_sha256.clone(),
                    plan_etag.clone(),
                    first_item,
                    offset,
                    count,
                ),
            )
            .await
            .expect("multi-chunk range batch applied");
        assert_eq!(output.items_applied, count);
        assert!(output.next_byte_offset > offset);
        first_item += u64::from(count);
        offset = output.next_byte_offset;
    }
    assert_eq!(
        offset,
        u64::try_from(plan_bytes.len()).expect("plan len fits u64")
    );
    assert_eq!(catalogue.state.lock().expect("lock").works.len(), 2_600);
}

#[tokio::test]
async fn apply_seed_load_items_without_etag_continues_from_returned_offset_and_refuses_changes() {
    let catalogue = FakeCatalogue::default();
    let seed_store = Arc::new(InMemory::new());
    let env = build_activity_environment(&catalogue, Some(Arc::clone(&seed_store)));
    let fallback_items: Vec<SeedLoadPlanItem> = ["mal:anime:999998", "mal:anime:999999"]
        .into_iter()
        .map(|page_text| {
            SeedLoadPlanItem::Create(NewAnime {
                anime_id: Uuid::now_v7(),
                source_pages: vec![page_text.parse().expect("valid page key")],
                partial_source_pages: Vec::new(),
            })
        })
        .collect();
    let fallback_bytes = write_plan_lines(&fallback_items).expect("fallback plan bytes");
    let first_line_len = fallback_bytes
        .iter()
        .position(|&byte| byte == b'\n')
        .expect("first plan line")
        + 1;
    let (fallback_sha256, _) = write_plan(&seed_store, &fallback_items).await;
    let fallback_output = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(fallback_sha256.clone(), None, 0, 0, 1),
        )
        .await
        .expect("fallback SHA-256 read succeeds when ETag is absent");
    assert_eq!(fallback_output.items_applied, 1);
    assert_eq!(
        fallback_output.next_byte_offset,
        u64::try_from(first_line_len).expect("line len fits u64")
    );
    let second_fallback_output = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(
                fallback_sha256.clone(),
                None,
                1,
                fallback_output.next_byte_offset,
                1,
            ),
        )
        .await
        .expect("fallback read continues from the returned byte offset");
    assert_eq!(second_fallback_output.items_applied, 1);
    assert_eq!(
        second_fallback_output.next_byte_offset,
        u64::try_from(fallback_bytes.len()).expect("plan len fits u64")
    );

    // Overwriting the plan causes the no-ETag fallback to refuse with both hashes.
    let _ = write_plan(&seed_store, &[]).await;
    let mismatch_error = env
        .run(
            UpdateServiceActivities::apply_seed_load_items,
            build_item_run(fallback_sha256.clone(), None, 0, 0, 1),
        )
        .await
        .expect_err("modified plan refused without ETag");
    assert!(read_failure_text(&mismatch_error).contains(&fallback_sha256));
}

#[tokio::test]
async fn apply_seed_load_items_missing_unreadable_and_short_plans_name_the_plan() {
    let catalogue = FakeCatalogue::default();
    let seed_store = Arc::new(InMemory::new());
    let env = build_activity_environment(&catalogue, Some(Arc::clone(&seed_store)));
    let apply_items = |item_run| env.run(UpdateServiceActivities::apply_seed_load_items, item_run);

    let empty_run = apply_items(build_item_run(String::new(), None, 0, 7, 0))
        .await
        .expect("a run of no items reads nothing");
    assert_eq!(empty_run.items_applied, 0);
    assert_eq!(empty_run.next_byte_offset, 7);

    let missing_error = apply_items(build_item_run(
        String::new(),
        Some("no-such-etag".to_owned()),
        0,
        0,
        1,
    ))
    .await
    .expect_err("a missing plan is refused");
    assert!(read_failure_text(&missing_error).contains("the seed store has no"));

    let (empty_sha256, _) = write_plan(&seed_store, &[]).await;
    let short_error = apply_items(build_item_run(empty_sha256, None, 0, 10_000, 1))
        .await
        .expect_err("an offset past the plan is refused");
    assert!(read_failure_text(&short_error).contains("continues from byte 10000"));

    let binary_plan = vec![0xff, 0xfe, b'\n'];
    let binary_sha256 = compute_sha256_hex(&binary_plan);
    let binary_etag = seed_store
        .put(&StorePath::from(SEED_LOAD_PLAN_KEY), binary_plan.into())
        .await
        .expect("write a binary plan")
        .e_tag;
    let encoding_error = apply_items(build_item_run(binary_sha256, binary_etag, 0, 0, 1))
        .await
        .expect_err("a plan that is not text is refused");
    assert!(read_failure_text(&encoding_error).contains("is not UTF-8 text"));
}

#[tokio::test]
async fn load_seed_release_workflow_second_start_refused_while_running() -> anyhow::Result<()> {
    let catalogue = FakeCatalogue::default();
    let full_cap = usize::try_from(DEFAULT_MAX_PENDING_BULK_REFRESHES).expect("cap fits usize");
    // Hold the first load open on its capacity wait while a second start arrives.
    catalogue.state.lock().expect("lock").open_agent_run_counts = VecDeque::from([full_cap]);
    let seed_store = Arc::new(InMemory::new());
    let seed_sha256 = write_seed(&seed_store, &build_seed_line_text(&["mal:anime:1"], &[])).await;

    run_with_seed_load_worker(catalogue, seed_store, |client| async move {
        let first_handle = client
            .start_workflow(
                LoadSeedReleaseWorkflow::run,
                LoadSeedReleaseInput {
                    seed_key: "cleaned_seed.jsonl".to_owned(),
                    seed_sha256: seed_sha256.clone(),
                    plan: None,
                    next_item: 0,
                    next_byte_offset: 0,
                    refreshes_started: 0,
                },
                WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, SEED_LOAD_WORKFLOW_ID)
                    .id_conflict_policy(WorkflowIdConflictPolicy::Fail)
                    .build(),
            )
            .await?;
        let duplicate_error = client
            .start_workflow(
                LoadSeedReleaseWorkflow::run,
                LoadSeedReleaseInput {
                    seed_key: "other.jsonl".to_owned(),
                    seed_sha256: "11".to_owned(),
                    plan: None,
                    next_item: 0,
                    next_byte_offset: 0,
                    refreshes_started: 0,
                },
                WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, SEED_LOAD_WORKFLOW_ID)
                    .id_conflict_policy(WorkflowIdConflictPolicy::Fail)
                    .build(),
            )
            .await
            .err()
            .expect("second concurrent seed load must be refused");
        assert!(
            format!("{duplicate_error:?}").contains("AlreadyExists")
                || format!("{duplicate_error:#}").contains("already"),
            "unexpected duplicate-start error: {duplicate_error:?}"
        );
        let outcome = tokio::time::timeout(
            BULK_CAPACITY_CHECK_INTERVAL + TEST_WAIT,
            first_handle.get_result(WorkflowGetResultOptions::default()),
        )
        .await??;
        assert_eq!(outcome.refreshes_started, 1);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn load_seed_release_workflow_waits_while_agent_runs_fill_cap() -> anyhow::Result<()> {
    let catalogue = FakeCatalogue::default();
    catalogue.state.lock().expect("lock").open_agent_run_counts = VecDeque::from([
        usize::try_from(DEFAULT_MAX_PENDING_BULK_REFRESHES).expect("cap fits usize"),
    ]);
    let seed_store = Arc::new(InMemory::new());
    let seed_sha256 = write_seed(&seed_store, &build_seed_line_text(&["mal:anime:1"], &[])).await;

    let started_at = std::time::Instant::now();
    let outcome = run_with_seed_load_worker(catalogue.clone(), seed_store, |client| async move {
        run_seed_load(&client, seed_sha256).await
    })
    .await?;

    assert_eq!(outcome.refreshes_started, 1);
    assert!(started_at.elapsed() >= BULK_CAPACITY_CHECK_INTERVAL);
    let state = catalogue.state.lock().expect("lock");
    assert_eq!(state.agent_run_count_calls, 2);
    assert_eq!(state.started_batches.len(), 1);
    Ok(())
}

#[tokio::test]
async fn load_seed_release_workflow_continues_as_new_when_suggested_during_capacity_waits()
-> anyhow::Result<()> {
    let catalogue = FakeCatalogue::default();
    let full_cap = usize::try_from(DEFAULT_MAX_PENDING_BULK_REFRESHES).expect("cap fits usize");
    {
        let mut state = catalogue.state.lock().expect("lock");
        state.running_refresh_counts = VecDeque::from([full_cap]);
        state.open_agent_run_counts = VecDeque::from([full_cap]);
    }
    let seed_store = Arc::new(InMemory::new());
    let seed_sha256 = write_seed(&seed_store, &build_seed_line_text(&["mal:anime:1"], &[])).await;

    let outcome = run_with_configured_seed_load_worker(
        catalogue.clone(),
        seed_store,
        &["limit.historyCount.suggestContinueAsNew=4"],
        |client| async move {
            let started_at = std::time::Instant::now();
            let outcome = run_seed_load(&client, seed_sha256).await?;
            anyhow::ensure!(
                started_at.elapsed() < BULK_CAPACITY_CHECK_INTERVAL,
                "a suggested continue-as-new must replace both timer waits"
            );
            Ok(outcome)
        },
    )
    .await?;

    assert_eq!(outcome.refreshes_started, 1);
    let state = catalogue.state.lock().expect("lock");
    assert!(state.agent_run_count_calls >= 2);
    assert_eq!(state.started_batches.len(), 1);
    Ok(())
}

#[tokio::test]
async fn plan_seed_load_unreadable_seed_and_unwritable_plan_fail_retryably() {
    use std::os::unix::fs::PermissionsExt as _;

    let seed_folder = std::env::temp_dir().join(format!("echora-seed-load-{}", Uuid::now_v7()));
    std::fs::create_dir_all(&seed_folder).expect("create seed folder");
    let seed_text = build_seed_line_text(&["mal:anime:1"], &[]);
    let seed_path = seed_folder.join("cleaned_seed.jsonl");
    std::fs::write(&seed_path, &seed_text).expect("write seed");
    let seed_store: Arc<dyn ObjectStore> = Arc::new(
        object_store::local::LocalFileSystem::new_with_prefix(&seed_folder).expect("folder store"),
    );
    let catalogue = FakeCatalogue::default();
    let env = ActivityEnvironment::builder()
        .register_activities(UpdateServiceActivities::new(
            UpdateServicePorts::new(catalogue.clone(), catalogue.clone())
                .with_seed_load(catalogue.clone(), seed_store),
        ))
        .build();
    let plan_input = PlanSeedLoadInput {
        seed_key: "cleaned_seed.jsonl".to_owned(),
        seed_sha256: compute_sha256_hex(seed_text.as_bytes()),
    };

    std::fs::set_permissions(&seed_path, std::fs::Permissions::from_mode(0o000))
        .expect("make seed unreadable");
    let unreadable_error = env
        .run(UpdateServiceActivities::plan_seed_load, plan_input.clone())
        .await
        .expect_err("unreadable seed fails");
    let unreadable_text = read_failure_text(&unreadable_error);
    assert!(unreadable_text.contains("kind: Retryable"));
    assert!(unreadable_text.contains("the seed store cannot read cleaned_seed.jsonl"));
    assert!(unreadable_text.contains("Permission denied"));

    std::fs::set_permissions(&seed_path, std::fs::Permissions::from_mode(0o644))
        .expect("make seed readable");
    std::fs::set_permissions(&seed_folder, std::fs::Permissions::from_mode(0o555))
        .expect("make folder read-only");
    let unwritable_error = env
        .run(UpdateServiceActivities::plan_seed_load, plan_input)
        .await
        .expect_err("unwritable plan fails");
    let unwritable_text = read_failure_text(&unwritable_error);
    assert!(unwritable_text.contains("kind: Retryable"));
    assert!(unwritable_text.contains("the seed store cannot write seed_load_plan.jsonl"));
    std::fs::set_permissions(&seed_folder, std::fs::Permissions::from_mode(0o755))
        .expect("restore folder");
    std::fs::remove_dir_all(&seed_folder).expect("remove seed folder");
}
