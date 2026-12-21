//! Temporal activity implementations for `update-service` and `provider-<slug>` queues.

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod definitions {
    use std::future::Future;
    use std::sync::Arc;
    use std::time::{Duration, SystemTime};

    use echora_domain::{EntityType, PageKey, Provider};
    use temporalio_macros::activities;
    use temporalio_sdk::activities::{ActivityContext, ActivityError};
    use tracing::{Level, event};
    use uuid::Uuid;

    use crate::budgeted_fetch_types::{BUDGETED_FETCH_BATCH_SIZE, BudgetedPageBatch};
    use crate::episode_tracking_types::{
        EpisodeTrackingSettings, GetEpisodeAiringInput, GetEpisodeAiringOutput, TrackEpisodeInput,
    };
    use crate::ports::{MergeAttemptOutcome, PortError, UpdateServicePorts};
    use crate::refresh_types::{
        LoadRefreshStateInput, LoadRefreshStateOutput, MergeEntityOutput, RecordRefreshInput,
        RefreshPageInput, RefreshPageOutput, RefreshSettings, RefreshTrigger,
        StartEntityWorkflowsInput,
    };
    use crate::refresh_workflow::build_refresh_targets;
    use crate::seed_load_steps;
    use crate::seed_load_types::{
        ApplySeedLoadItemsInput, ApplySeedLoadItemsOutput, PlanSeedLoadInput, SeedLoadPlan,
        StartSeedLoadRefreshesOutput,
    };
    use crate::sweep_types::{
        BulkRefreshSettings, CountBulkCapacityInput, DueEntitiesRequest,
        SignalRequestedMergesInput, StartDueRefreshesInput, StartDueRefreshesOutput,
    };

    /// Maximum `Load*` -> `Merge*` -> `Save*` retries inside one merge activity attempt.
    ///
    /// Matches `docs/architecture/update_service.md`: optimistic concurrency conflicts resolve
    /// quickly and should not consume the Temporal retry policy's 5-attempt budget.
    pub const MAX_ABORTED_RETRIES_PER_ATTEMPT: usize = 10;

    /// Interval between activity heartbeats while long-running RPCs execute.
    ///
    /// Set to one third of the 60-second heartbeat timeout so a healthy fetch always delivers
    /// multiple heartbeats while a crashed worker is detected within a minute.
    pub const REFRESH_PAGE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(20);

    /// Shared dependencies wrapped by both core and provider activity bundles.
    #[derive(Debug, Clone)]
    struct ActivityDependencies {
        ports: UpdateServicePorts,
        settings: RefreshSettings,
        bulk_settings: BulkRefreshSettings,
        episode_tracking_settings: EpisodeTrackingSettings,
        heartbeat_interval: Duration,
    }

    impl ActivityDependencies {
        fn new(
            ports: UpdateServicePorts,
            settings: RefreshSettings,
            bulk_settings: BulkRefreshSettings,
            episode_tracking_settings: EpisodeTrackingSettings,
        ) -> Self {
            Self {
                ports,
                settings,
                bulk_settings,
                episode_tracking_settings,
                heartbeat_interval: REFRESH_PAGE_HEARTBEAT_INTERVAL,
            }
        }
    }

    /// Core Update Service activities running on the `update-service` task queue.
    #[derive(Debug, Clone)]
    pub struct UpdateServiceActivities {
        deps: ActivityDependencies,
    }

    impl UpdateServiceActivities {
        /// Creates core Update Service activities backed by `ports` and default settings.
        #[must_use]
        pub fn new(ports: UpdateServicePorts) -> Self {
            Self::with_settings(
                ports,
                RefreshSettings::default(),
                BulkRefreshSettings::default(),
                EpisodeTrackingSettings::default(),
            )
        }

        /// Creates core Update Service activities with explicit worker settings.
        #[must_use]
        pub fn with_settings(
            ports: UpdateServicePorts,
            settings: RefreshSettings,
            bulk_settings: BulkRefreshSettings,
            episode_tracking_settings: EpisodeTrackingSettings,
        ) -> Self {
            Self {
                deps: ActivityDependencies::new(
                    ports,
                    settings,
                    bulk_settings,
                    episode_tracking_settings,
                ),
            }
        }

        /// Overrides the heartbeat interval for fast tests.
        #[cfg(feature = "test-util")]
        #[must_use]
        pub fn with_heartbeat_interval(mut self, interval: Duration) -> Self {
            self.deps.heartbeat_interval = interval;
            self
        }
    }

    /// Provider page-fetch activities running on each `provider-<slug>` task queue.
    #[derive(Debug, Clone)]
    pub struct ProviderActivities {
        deps: ActivityDependencies,
    }

    impl ProviderActivities {
        /// Creates provider activities backed by `ports` with the 20-second heartbeat.
        #[must_use]
        pub fn new(ports: UpdateServicePorts) -> Self {
            Self {
                deps: ActivityDependencies::new(
                    ports,
                    RefreshSettings::default(),
                    BulkRefreshSettings::default(),
                    EpisodeTrackingSettings::default(),
                ),
            }
        }

        /// Overrides the heartbeat interval for fast tests.
        #[cfg(feature = "test-util")]
        #[must_use]
        pub fn with_heartbeat_interval(mut self, interval: Duration) -> Self {
            self.deps.heartbeat_interval = interval;
            self
        }
    }

    /// Drives the future returned by `start_operation` while heartbeating and watching cancellation.
    ///
    /// Returns [`ActivityError::Cancelled`] before calling `start_operation` if the context is
    /// already cancelled, so cancelled retries never start a new RPC.
    async fn run_with_heartbeats<T, F>(
        ctx: &ActivityContext,
        heartbeat_interval: Duration,
        build_heartbeat_detail: impl Fn() -> String,
        start_operation: impl FnOnce() -> F,
    ) -> Result<T, ActivityError>
    where
        F: Future<Output = Result<T, PortError>>,
    {
        if ctx.is_cancelled() {
            return Err(ActivityError::cancelled());
        }

        let mut heartbeat_ticker = tokio::time::interval(heartbeat_interval);
        heartbeat_ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        // Consume the immediate first tick so heartbeats fire at each interval.
        heartbeat_ticker.tick().await;

        let operation = start_operation();
        tokio::pin!(operation);

        loop {
            tokio::select! {
                biased;
                () = ctx.cancelled() => {
                    return Err(ActivityError::cancelled());
                }
                outcome = &mut operation => {
                    return outcome.map_err(PortError::into_activity_error);
                }
                _ = heartbeat_ticker.tick() => {
                    let heartbeat_detail = build_heartbeat_detail();
                    if let Err(err) = ctx.record_heartbeat(heartbeat_detail.clone()).await {
                        event!(
                            name: "update_service.activity.heartbeat_failed",
                            Level::DEBUG,
                            heartbeat.detail = %heartbeat_detail,
                            error.message = %err,
                            "failed to encode activity heartbeat {{heartbeat.detail}}: {{error.message}}",
                        );
                    }
                }
            }
        }
    }

    /// Starts the batch's refreshes, skipping the Temporal call for an empty batch.
    async fn start_refreshes(
        deps: &ActivityDependencies,
        input: StartEntityWorkflowsInput,
    ) -> Result<usize, PortError> {
        if input.target_count() == 0 {
            return Ok(0);
        }
        deps.ports.starter().start_entity_workflows(input).await
    }

    /// Runs `merge_entity_attempt` up to `MAX_ABORTED_RETRIES_PER_ATTEMPT` times with heartbeats.
    async fn execute_merge_with_heartbeats(
        ctx: &ActivityContext,
        deps: &ActivityDependencies,
        entity_type: EntityType,
        entity_id: Uuid,
    ) -> Result<MergeEntityOutput, ActivityError> {
        let merge_version = deps.settings.merge_version();
        for attempt in 1..=MAX_ABORTED_RETRIES_PER_ATTEMPT {
            match run_with_heartbeats(
                ctx,
                deps.heartbeat_interval,
                || format!("merge:{entity_type}:{entity_id}:{attempt}"),
                || {
                    deps.ports.catalogue().merge_entity_attempt(
                        entity_type,
                        entity_id,
                        merge_version,
                    )
                },
            )
            .await?
            {
                MergeAttemptOutcome::Saved(output) => return Ok(output),
                MergeAttemptOutcome::VersionConflict(reason) => {
                    event!(
                        name: "update_service.merge.version_conflict",
                        Level::DEBUG,
                        entity.type = %entity_type,
                        entity.id = %entity_id,
                        merge.attempt = attempt,
                        conflict.reason = %reason,
                        "retrying merge_{{entity.type}} for {{entity.id}} after ABORTED attempt {{merge.attempt}}: {{conflict.reason}}",
                    );
                }
            }
        }
        Err(PortError::retryable(format!(
            "merge_{entity_type} exceeded {MAX_ABORTED_RETRIES_PER_ATTEMPT} ABORTED retries for {entity_id}"
        ))
        .into_activity_error())
    }

    #[activities]
    impl UpdateServiceActivities {
        /// Loads where a refresh starts, with the worker's refresh settings.
        ///
        /// The refresh state holds the entity's linked pages, stored `merge_version` and version.
        /// It is `None` when the entity does not exist or is deleted, which happens when the
        /// entity is deleted after the sweep or the requested-merge pass listed it; the
        /// refresh then ends without recording anything.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] on invalid arguments or malformed stored
        /// pages, or a retryable [`ActivityError`] on transient transport/server failures.
        #[activity]
        pub async fn load_refresh_state(
            self: Arc<Self>,
            _ctx: ActivityContext,
            input: LoadRefreshStateInput,
        ) -> Result<LoadRefreshStateOutput, ActivityError> {
            let refresh_state = self
                .deps
                .ports
                .catalogue()
                .load_refresh_state(input.entity_type, input.entity_id)
                .await
                .map_err(PortError::into_activity_error)?;
            Ok(LoadRefreshStateOutput {
                refresh_state,
                refresh_settings: self.deps.settings.clone(),
            })
        }

        /// Records a failed page fetch via `PostgresService.StorePage` with empty responses.
        ///
        /// Called by refresh workflows after `refresh_page` fails for any non-cancellation
        /// reason (provider block, permanent error, exhausted retries, or activity timeout).
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] on invalid arguments, or a retryable
        /// [`ActivityError`] on transient `PostgresService` failures.
        #[activity]
        pub async fn record_page_failure(
            self: Arc<Self>,
            _ctx: ActivityContext,
            page_key: PageKey,
        ) -> Result<(), ActivityError> {
            self.deps
                .ports
                .catalogue()
                .record_page_failure(page_key, SystemTime::now())
                .await
                .map_err(PortError::into_activity_error)
        }

        /// Loads, merges, and saves an anime, retrying `ABORTED` conflicts up to 10 times.
        ///
        /// Emits heartbeats every 20 seconds and watches `ctx.cancelled()` across all retry
        /// attempts so workflow cancellations and graceful worker shutdowns stop promptly.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] when Temporal cancels the activity, a retryable
        /// [`ActivityError`] after 10 consecutive version conflicts or on transient gRPC failures,
        /// or a non-retryable error on permanent gRPC statuses.
        #[activity]
        pub async fn merge_anime(
            self: Arc<Self>,
            ctx: ActivityContext,
            anime_id: Uuid,
        ) -> Result<MergeEntityOutput, ActivityError> {
            execute_merge_with_heartbeats(&ctx, &self.deps, EntityType::Anime, anime_id).await
        }

        /// Loads, merges, and saves an episode, retrying `ABORTED` conflicts up to 10 times.
        ///
        /// Emits heartbeats every 20 seconds and watches `ctx.cancelled()` across all retry
        /// attempts so workflow cancellations and graceful worker shutdowns stop promptly.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] when Temporal cancels the activity, a retryable
        /// [`ActivityError`] after 10 consecutive version conflicts or on transient gRPC failures,
        /// or a non-retryable error on permanent gRPC statuses.
        #[activity]
        pub async fn merge_episode(
            self: Arc<Self>,
            ctx: ActivityContext,
            episode_id: Uuid,
        ) -> Result<MergeEntityOutput, ActivityError> {
            execute_merge_with_heartbeats(&ctx, &self.deps, EntityType::Episode, episode_id).await
        }

        /// Loads, merges, and saves a character, retrying `ABORTED` conflicts up to 10 times.
        ///
        /// Emits heartbeats every 20 seconds and watches `ctx.cancelled()` across all retry
        /// attempts so workflow cancellations and graceful worker shutdowns stop promptly.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] when Temporal cancels the activity, a retryable
        /// [`ActivityError`] after 10 consecutive version conflicts or on transient gRPC failures,
        /// or a non-retryable error on permanent gRPC statuses.
        #[activity]
        pub async fn merge_character(
            self: Arc<Self>,
            ctx: ActivityContext,
            character_id: Uuid,
        ) -> Result<MergeEntityOutput, ActivityError> {
            execute_merge_with_heartbeats(&ctx, &self.deps, EntityType::Character, character_id)
                .await
        }

        /// Starts top-level episode, character, and synopsis workflows.
        ///
        /// Starts `RefreshEpisodeWorkflow`, `RefreshCharacterWorkflow`, and `WriteSynopsisWorkflow`
        /// while heartbeating every 20 seconds and watching `ctx.cancelled()`.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] on cancellation, or an [`ActivityError`] if the
        /// Temporal client fails to start any workflow.
        #[activity]
        pub async fn start_entity_workflows(
            self: Arc<Self>,
            ctx: ActivityContext,
            input: StartEntityWorkflowsInput,
        ) -> Result<usize, ActivityError> {
            let target_count = input.target_count();
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || format!("start:{target_count}"),
                || self.deps.ports.starter().start_entity_workflows(input),
            )
            .await
        }

        /// Records the final refresh outcome via `PostgresService.RecordRefresh`.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] when the entity is missing or arguments
        /// are invalid, or a retryable [`ActivityError`] on transient failures.
        #[activity]
        pub async fn record_refresh(
            self: Arc<Self>,
            _ctx: ActivityContext,
            input: RecordRefreshInput,
        ) -> Result<(), ActivityError> {
            self.deps
                .ports
                .catalogue()
                .record_refresh(input)
                .await
                .map_err(PortError::into_activity_error)
        }

        /// Lists one page of due entities and starts a refresh for each, tagged `sweep`.
        ///
        /// The page comes from `PostgresService.ListDueEntities` with the worker's page size,
        /// on-demand age and merge version. Listing and starting run in one activity, so the
        /// entity IDs never enter workflow history; a retry lists the same page again from the
        /// same cursor, and `USE_EXISTING` makes the repeated starts join running refreshes.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] on cancellation, or an [`ActivityError`] if the
        /// page cannot be listed or any refresh cannot be started.
        #[activity]
        pub async fn start_due_refreshes(
            self: Arc<Self>,
            ctx: ActivityContext,
            input: StartDueRefreshesInput,
        ) -> Result<StartDueRefreshesOutput, ActivityError> {
            let entity_type = input.entity_type;
            let page_size = self
                .deps
                .bulk_settings
                .page_size()
                .min(input.remaining_capacity);
            let request = DueEntitiesRequest {
                entity_type,
                due_before: input.due_before,
                on_demand_refresh_age_years: self.deps.bulk_settings.on_demand_refresh_age_years(),
                page_size,
                previous_page_cursor: input.previous_page_cursor,
                merge_version: self.deps.settings.merge_version(),
            };
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || format!("sweep:{entity_type}"),
                || async {
                    let due_entities = self
                        .deps
                        .ports
                        .catalogue()
                        .list_due_entities(request)
                        .await?;
                    let is_full_page = u32::try_from(due_entities.len())
                        .is_ok_and(|entity_count| entity_count >= page_size);
                    let next_page_cursor = due_entities
                        .last()
                        .filter(|_| is_full_page)
                        .map(|due_entity| due_entity.to_cursor());
                    let refresh_starts = build_refresh_targets(
                        entity_type,
                        due_entities.iter().map(|due_entity| due_entity.entity_id),
                    );
                    let refreshes_started = start_refreshes(
                        &self.deps,
                        StartEntityWorkflowsInput {
                            refresh_starts,
                            trigger: RefreshTrigger::Sweep,
                            ..StartEntityWorkflowsInput::default()
                        },
                    )
                    .await?;
                    Ok(StartDueRefreshesOutput {
                        refreshes_started,
                        next_page_cursor,
                    })
                },
            )
            .await
        }

        /// Sends `merge_requested` to the refresh of each entity with a requested merge.
        ///
        /// Lists up to `min(SWEEP_PAGE_SIZE, remaining_capacity)` entities of `entity_type` whose
        /// `merge_requested_at` is set (`PostgresService.ListRequestedMerges`) and signals each
        /// refresh with signal-with-start under the `review` trigger (priority 2, fairness key
        /// `review`). Entities beyond the limit keep their mark and are signalled by the next pass.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] on cancellation, or an [`ActivityError`] if the
        /// entities cannot be listed or any refresh cannot be signalled.
        #[activity]
        pub async fn signal_requested_merges(
            self: Arc<Self>,
            ctx: ActivityContext,
            input: SignalRequestedMergesInput,
        ) -> Result<usize, ActivityError> {
            let limit = self
                .deps
                .bulk_settings
                .page_size()
                .min(input.remaining_capacity);
            if limit == 0 {
                return Ok(0);
            }
            let entity_type = input.entity_type;
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || format!("requested-merges:{entity_type}"),
                || async {
                    let entity_ids = self
                        .deps
                        .ports
                        .catalogue()
                        .list_requested_merges(entity_type, limit)
                        .await?;
                    let merge_requests = build_refresh_targets(entity_type, entity_ids);
                    start_refreshes(
                        &self.deps,
                        StartEntityWorkflowsInput {
                            merge_requests,
                            trigger: RefreshTrigger::Review,
                            ..StartEntityWorkflowsInput::default()
                        },
                    )
                    .await
                },
            )
            .await
        }

        /// Lists the next pages of a budgeted provider's fetcher, or `None` to end the fetcher.
        ///
        /// `None` means `provider` is not in this worker's `BUDGETED_PROVIDERS`, so refreshes
        /// fetch its pages themselves.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] on a refused request or a malformed
        /// response, or a retryable [`ActivityError`] on transient `PostgresService` failures.
        #[activity]
        pub async fn list_budgeted_pages(
            self: Arc<Self>,
            _ctx: ActivityContext,
            provider: Provider,
        ) -> Result<Option<BudgetedPageBatch>, ActivityError> {
            let settings = &self.deps.settings;
            if !settings.budgeted_providers().contains(&provider) {
                return Ok(None);
            }
            let refresh_after = settings.refresh_after();
            let due_pages = self
                .deps
                .ports
                .catalogue()
                .list_due_pages(provider, refresh_after, BUDGETED_FETCH_BATCH_SIZE)
                .await
                .map_err(PortError::into_activity_error)?;
            Ok(Some(BudgetedPageBatch {
                due_pages,
                refresh_after,
            }))
        }

        /// Returns how many more open runs of `counted_runs` under `trigger` may start below
        /// `MAX_PENDING_BULK_REFRESHES`.
        ///
        /// `0` when the cap is reached. The count comes from Temporal's visibility store, which
        /// lags slightly behind new starts, so the cap is approximate.
        ///
        /// # Errors
        ///
        /// Returns a retryable [`ActivityError`] if Temporal's visibility store cannot be queried.
        #[activity]
        pub async fn count_remaining_bulk_capacity(
            self: Arc<Self>,
            _ctx: ActivityContext,
            input: CountBulkCapacityInput,
        ) -> Result<u32, ActivityError> {
            let open_runs = self
                .deps
                .ports
                .starter()
                .count_open_bulk_runs(input.trigger, input.counted_runs)
                .await
                .map_err(PortError::into_activity_error)?;
            let open_count = u32::try_from(open_runs).unwrap_or(u32::MAX);
            Ok(self
                .deps
                .bulk_settings
                .max_pending_bulk_refreshes()
                .saturating_sub(open_count))
        }

        /// Reads the cleaned seed, decides the seed load's plan and writes it to the seed store.
        ///
        /// Checks the seed's SHA-256 against the one the load was started with, looks up the
        /// stored owner of every page it lists, and returns only the plan's key, hash and item
        /// counts, since the plan itself is far past Temporal's payload limit.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] for a missing, changed or malformed seed,
        /// or a retryable one when PostgreSQL or the seed store cannot be reached.
        #[activity]
        pub async fn plan_seed_load(
            self: Arc<Self>,
            ctx: ActivityContext,
            input: PlanSeedLoadInput,
        ) -> Result<SeedLoadPlan, ActivityError> {
            let heartbeat_detail = format!("seed-plan:{}", input.seed_key);
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || heartbeat_detail.clone(),
                || seed_load_steps::plan_seed_load(&self.deps.ports, input),
            )
            .await
        }

        /// Applies a run of the plan's create, relink or delete items.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] for a changed plan or an ownership
        /// conflict, or a retryable one when PostgreSQL or the seed store cannot be reached.
        #[activity]
        pub async fn apply_seed_load_items(
            self: Arc<Self>,
            ctx: ActivityContext,
            input: ApplySeedLoadItemsInput,
        ) -> Result<ApplySeedLoadItemsOutput, ActivityError> {
            let heartbeat_detail = format!("seed-apply:{}", input.first_item);
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || heartbeat_detail.clone(),
                || seed_load_steps::apply_seed_load_items(&self.deps.ports, input),
            )
            .await
        }

        /// Starts the refreshes of a run of the plan's refresh items under the `seed` trigger.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] for a changed plan, or a retryable one
        /// when Temporal or the seed store cannot be reached.
        #[activity]
        pub async fn start_seed_load_refreshes(
            self: Arc<Self>,
            ctx: ActivityContext,
            input: ApplySeedLoadItemsInput,
        ) -> Result<StartSeedLoadRefreshesOutput, ActivityError> {
            let heartbeat_detail = format!("seed-refresh:{}", input.first_item);
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || heartbeat_detail.clone(),
                || seed_load_steps::start_seed_load_refreshes(&self.deps.ports, input),
            )
            .await
        }

        /// Lists upcoming episodes and starts one `TrackEpisodeWorkflow` per episode, returning
        /// only the count so episode lists never enter `TrackEpisodesWorkflow`'s history.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] on cancellation, or an [`ActivityError`] when
        /// listing upcoming episodes or starting trackers fails.
        #[activity]
        pub async fn start_upcoming_episode_trackers(
            self: Arc<Self>,
            ctx: ActivityContext,
        ) -> Result<usize, ActivityError> {
            let window_days = self.deps.episode_tracking_settings.get_window_days();
            let retry_days = self.deps.episode_tracking_settings.get_retry_days();
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || format!("track-episodes:{window_days}:{retry_days}"),
                || async {
                    let upcoming = self
                        .deps
                        .ports
                        .catalogue()
                        .list_upcoming_episodes(window_days, retry_days)
                        .await?;
                    let episode_tracking_starts: Vec<TrackEpisodeInput> = upcoming
                        .into_iter()
                        .map(|episode| TrackEpisodeInput {
                            anime_id: episode.anime_id,
                            episode_number: episode.episode_number,
                            expected_air_at: episode.expected_air_at,
                        })
                        .collect();
                    start_refreshes(
                        &self.deps,
                        StartEntityWorkflowsInput {
                            episode_tracking_starts,
                            trigger: RefreshTrigger::Episode,
                            ..StartEntityWorkflowsInput::default()
                        },
                    )
                    .await
                },
            )
            .await
        }

        /// Reads one episode's current airing state along with active worker tracking settings.
        ///
        /// Returns `Ok(None)` when the owning work is deleted or unmerged (`NOT_FOUND`).
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] on invalid arguments or malformed responses,
        /// or a retryable [`ActivityError`] on transient `PostgresService` failures.
        #[activity]
        pub async fn get_episode_airing(
            self: Arc<Self>,
            _ctx: ActivityContext,
            input: GetEpisodeAiringInput,
        ) -> Result<Option<GetEpisodeAiringOutput>, ActivityError> {
            let airing = self
                .deps
                .ports
                .catalogue()
                .get_episode_airing(input.anime_id, input.episode_number)
                .await
                .map_err(PortError::into_activity_error)?;
            Ok(airing.map(|airing| GetEpisodeAiringOutput {
                airing,
                settings: self.deps.episode_tracking_settings.clone(),
            }))
        }

        /// Marks an episode as aired and emits `notification.episode.aired` once.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] when the episode is missing or invalid, or
        /// a retryable [`ActivityError`] on transient `PostgresService` failures.
        #[activity]
        pub async fn mark_episode_aired(
            self: Arc<Self>,
            _ctx: ActivityContext,
            episode_id: Uuid,
        ) -> Result<bool, ActivityError> {
            self.deps
                .ports
                .catalogue()
                .mark_episode_aired(episode_id)
                .await
                .map_err(PortError::into_activity_error)
        }
    }

    #[activities]
    impl ProviderActivities {
        /// Fetches and stores one provider page while heartbeating every 20 seconds.
        ///
        /// Transient fetch failures are returned to Temporal for exponential retry up to the
        /// policy's maximum attempts. Provider blocks and permanent gRPC errors return
        /// non-retryable failures immediately; refresh workflows record every terminal page
        /// failure uniformly through `UpdateServiceActivities::record_page_failure`.
        ///
        /// # Errors
        ///
        /// Returns [`ActivityError::Cancelled`] when Temporal cancels the activity, a
        /// non-retryable [`ActivityError`] on provider blocks or permanent gRPC statuses, or a
        /// retryable [`ActivityError`] on transient upstream failures.
        #[activity]
        pub async fn refresh_page(
            self: Arc<Self>,
            ctx: ActivityContext,
            input: RefreshPageInput,
        ) -> Result<RefreshPageOutput, ActivityError> {
            let page_key = input.page_key;
            let provider = page_key.provider();
            let address = page_key.address().as_str().to_owned();
            run_with_heartbeats(
                &ctx,
                self.deps.heartbeat_interval,
                || format!("{provider}:{address}"),
                || {
                    self.deps
                        .ports
                        .catalogue()
                        .fetch_and_store_page(page_key, input.max_age)
                },
            )
            .await
        }
    }
}

#[doc(inline)]
pub use definitions::{
    MAX_ABORTED_RETRIES_PER_ATTEMPT, ProviderActivities, REFRESH_PAGE_HEARTBEAT_INTERVAL,
    UpdateServiceActivities,
};
