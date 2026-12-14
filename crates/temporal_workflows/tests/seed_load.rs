//! Local-server tests of `LoadSeedReleaseWorkflow` against an in-memory catalogue and seed store.

#![expect(
    clippy::expect_used,
    reason = "tests unwrap setup locks and fixture parsing"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use echora_domain::{EntityType, PageKey};
use futures::future::{BoxFuture, join_all};
use object_store::memory::InMemory;
use object_store::path::Path as StorePath;
use object_store::{ObjectStore, ObjectStoreExt as _};
use temporal_workflows::testing::start_local_environment;
use temporal_workflows::{
    AnimePageOwner, BulkRefreshSettings, CatalogueDataPort, DEFAULT_ANIDB_DAILY_BUDGET,
    DeleteAnimeAttempt, DueEntitiesRequest, DueEntity, LoadSeedReleaseInput,
    LoadSeedReleaseOutcome, LoadSeedReleaseWorkflow, MergeAttemptOutcome, NewAnime, PageMove,
    PageRename, PortError, RecordRefreshInput, RefreshPageOutput, RefreshSettings, RefreshState,
    RefreshTrigger, SEED_LOAD_PLAN_KEY, SEED_LOAD_WORKFLOW_ID, SeedLoadDataPort,
    StartEntityWorkflowsInput, UPDATE_SERVICE_TASK_QUEUE, UpdateServicePorts,
    UpdateServiceWorkerConfig, WorkerQueueSpec, WorkflowStarterPort,
    build_update_service_worker_options, compute_sha256_hex,
};
use temporalio_client::{Client, WorkflowGetResultOptions, WorkflowStartOptions};
use temporalio_common::worker::WorkerDeploymentVersion;
use temporalio_sdk::Worker;
use temporalio_sdk::runtime::{Runtime, RuntimeOptions};
use tokio::sync::watch;
use uuid::Uuid;

const TEST_WAIT: Duration = Duration::from_secs(60);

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
    started_batches: Vec<StartEntityWorkflowsInput>,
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
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        let mut state = self.state.lock().expect("lock");
        let outcome = (|| {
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

    fn count_open_agent_runs(
        &self,
        _trigger: RefreshTrigger,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        build_port_reply(Ok(0))
    }

    fn count_running_refreshes(
        &self,
        _trigger: RefreshTrigger,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        build_port_reply(Ok(0))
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
                refreshes_started: 0,
            },
            WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, SEED_LOAD_WORKFLOW_ID).build(),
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
    let environment = start_local_environment(None).await?;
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
            build_expected_work(&["mal:anime:999", "anilist:anime:999"], &["mal:anime:1"]),
            build_expected_work(&["mal:anime:5"], &[]),
        ])
    );
    assert_eq!(
        state.works[&joined_work].merged_into_anime_id,
        Some(joining_work)
    );
    assert_eq!(state.works[&unchanged_work].version, 1);

    assert_eq!(first_outcome.plan.create_count, 2);
    assert_eq!(first_outcome.plan.delete_count, 1);
    assert_eq!(first_outcome.refreshes_started, 5);
    let stored_merges: BTreeSet<Uuid> = state
        .started_batches
        .iter()
        .flat_map(|batch| batch.merge_requests.iter().map(|target| target.entity_id))
        .collect();
    assert_eq!(
        stored_merges,
        BTreeSet::from([renamed_work, joining_work, split_work])
    );
    let new_work_starts: usize = state
        .started_batches
        .iter()
        .map(|batch| batch.refresh_starts.len())
        .sum();
    assert_eq!(new_work_starts, 2);
    assert!(
        state
            .started_batches
            .iter()
            .all(|batch| batch.trigger == RefreshTrigger::Seed)
    );

    assert_eq!(repeat_outcome.plan.count_items(), 0);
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
