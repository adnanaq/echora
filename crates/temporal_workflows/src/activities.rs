//! Temporal activity implementations for `update-service` and `provider-<slug>` queues.

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod definitions {
    use std::future::Future;
    use std::sync::Arc;
    use std::time::{Duration, SystemTime};

    use echora_domain::{EntityType, PageKey};
    use temporalio_macros::activities;
    use temporalio_sdk::activities::{ActivityContext, ActivityError};
    use tracing::{Level, event};
    use uuid::Uuid;

    use crate::ports::{MergeAttemptOutcome, PortError, UpdateServicePorts};
    use crate::refresh_types::{
        LoadRefreshStateInput, LoadRefreshStateOutput, MergeEntityOutput, RecordRefreshInput,
        RefreshPageInput, RefreshPageOutput, RefreshSettings, StartEntityWorkflowsInput,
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
        heartbeat_interval: Duration,
    }

    impl ActivityDependencies {
        fn new(ports: UpdateServicePorts, settings: RefreshSettings) -> Self {
            Self {
                ports,
                settings,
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
            Self::with_settings(ports, RefreshSettings::default())
        }

        /// Creates core Update Service activities with explicit worker `settings`.
        #[must_use]
        pub fn with_settings(ports: UpdateServicePorts, settings: RefreshSettings) -> Self {
            Self {
                deps: ActivityDependencies::new(ports, settings),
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
                deps: ActivityDependencies::new(ports, RefreshSettings::default()),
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
        /// The refresh state holds the entity's linked pages and stored `merge_version`.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable [`ActivityError`] on invalid arguments or missing entities,
        /// or a retryable [`ActivityError`] on transient transport/server failures.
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
                refresh_settings: self.deps.settings,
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
                .record_refresh(
                    input.entity_type,
                    input.entity_id,
                    input.outcome,
                    self.deps.settings.refresh_after_days(),
                )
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
