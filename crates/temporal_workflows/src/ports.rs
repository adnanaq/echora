//! Service port traits decoupling Temporal activities from gRPC and Temporal client I/O.

use std::backtrace::Backtrace;
use std::error::Error as StdError;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use echora_domain::{EntityType, KeyError, PageKey, Provider};
use futures::future::BoxFuture;
use object_store::ObjectStore;
use temporalio_sdk::ApplicationFailure;
use temporalio_sdk::activities::ActivityError;
use uuid::Uuid;

use crate::budgeted_fetch_types::BudgetedPage;
use crate::episode_tracking_types::{EpisodeAiring, UpcomingEpisode};
use crate::refresh_types::{
    MergeEntityOutput, RecordRefreshInput, RefreshPageOutput, RefreshState, RefreshTrigger,
    StartEntityWorkflowsInput,
};
use crate::seed_load_types::{AnimePageOwner, DeleteAnimeAttempt, NewAnime, PageMove, PageRename};
use crate::sweep_types::{CountedRuns, DueEntitiesRequest, DueEntity};

/// Result of one `Load*` -> `Merge*` -> `Save*` attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MergeAttemptOutcome {
    /// Merge and save succeeded (or no fields changed).
    Saved(MergeEntityOutput),
    /// `Save*` returned `ABORTED` due to an optimistic concurrency conflict.
    VersionConflict(String),
}

/// Application failure type of a `refresh_page` whose provider blocked the client.
///
/// Workflows only see the failure Temporal recorded, so the type name carries the classification.
pub(crate) const PROVIDER_BLOCKED_FAILURE_TYPE: &str = "ProviderBlocked";

/// Application failure type of a `refresh_page` whose provider did not answer.
pub(crate) const PROVIDER_UNREACHABLE_FAILURE_TYPE: &str = "ProviderUnreachable";

/// Application failure type of a `refresh_page` whose provider answered with an error.
pub(crate) const PROVIDER_ERROR_RESPONSE_FAILURE_TYPE: &str = "ProviderErrorResponse";

/// Application failure type of an activity whose Echora service refused the connection.
pub(crate) const INTERNAL_SERVICE_UNREACHABLE_FAILURE_TYPE: &str = "InternalServiceUnreachable";

/// Internal classification driving Temporal retry behavior for [`PortError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PortErrorKind {
    /// Permanent error (`INVALID_ARGUMENT`, `NOT_FOUND`, `FAILED_PRECONDITION`, etc.).
    NonRetryable,
    /// Transient error (`UNAVAILABLE`, `DEADLINE_EXCEEDED`, `INTERNAL`, transport).
    Retryable,
    /// Provider rejected requests with a block/ban; fail fast and record page failure.
    ProviderBlocked,
    /// Provider did not answer, which an outage of our own services never reports.
    ProviderUnreachable,
    /// Provider answered with an error in place of the page.
    ProviderErrorResponse,
    /// An Echora service, such as the Enrichment or PostgreSQL Service, refused the connection.
    InternalServiceUnreachable,
}

/// Canonical error returned by [`CatalogueDataPort`] or [`WorkflowStarterPort`].
///
/// Carries a retry classification, contextual message, optional upstream cause, and
/// captured backtrace so activities convert directly into [`ActivityError`].
pub struct PortError {
    kind: PortErrorKind,
    message: String,
    source: Option<Box<dyn StdError + Send + Sync>>,
    backtrace: Backtrace,
}

impl PortError {
    /// Creates a permanent error converted into `ApplicationFailure::non_retryable`.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::PortError;
    ///
    /// let error = PortError::non_retryable("invalid anime UUID");
    /// assert!(error.is_non_retryable());
    /// assert!(!error.is_retryable());
    /// ```
    #[must_use]
    pub fn non_retryable(message: impl Into<String>) -> Self {
        Self::new(PortErrorKind::NonRetryable, message)
    }

    /// Creates a transient error converted into a retryable `ApplicationFailure`.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::PortError;
    ///
    /// let error = PortError::retryable("upstream unavailable");
    /// assert!(error.is_retryable());
    /// assert!(!error.is_non_retryable());
    /// ```
    #[must_use]
    pub fn retryable(message: impl Into<String>) -> Self {
        Self::new(PortErrorKind::Retryable, message)
    }

    /// Creates a provider-block error signaling `refresh_page` to fail fast without retries.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::PortError;
    ///
    /// let error = PortError::provider_blocked("anisearch returned HTTP 423");
    /// assert!(error.is_provider_blocked());
    /// ```
    #[must_use]
    pub fn provider_blocked(message: impl Into<String>) -> Self {
        Self::new(PortErrorKind::ProviderBlocked, message)
    }

    /// Creates a transient error for a provider that did not answer a page fetch.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::PortError;
    ///
    /// let error = PortError::provider_unreachable("anidb did not answer within 30s");
    /// assert!(error.is_provider_unreachable());
    /// assert!(error.is_retryable());
    /// ```
    #[must_use]
    pub fn provider_unreachable(message: impl Into<String>) -> Self {
        Self::new(PortErrorKind::ProviderUnreachable, message)
    }

    /// Creates a transient error for a provider that answered a page fetch with an error.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::PortError;
    ///
    /// let error = PortError::provider_error_response("anidb answered error 302");
    /// assert!(error.is_provider_error_response());
    /// assert!(error.is_retryable());
    /// ```
    #[must_use]
    pub fn provider_error_response(message: impl Into<String>) -> Self {
        Self::new(PortErrorKind::ProviderErrorResponse, message)
    }

    /// Creates a transient error for an Echora service that refused the connection.
    ///
    /// # Examples
    ///
    /// ```
    /// use temporal_workflows::PortError;
    ///
    /// let error = PortError::internal_service_unreachable("connection refused");
    /// assert!(error.is_internal_service_unreachable());
    /// assert!(error.is_retryable());
    /// ```
    #[must_use]
    pub fn internal_service_unreachable(message: impl Into<String>) -> Self {
        Self::new(PortErrorKind::InternalServiceUnreachable, message)
    }

    fn new(kind: PortErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            source: None,
            backtrace: Backtrace::capture(),
        }
    }

    /// Attaches an upstream error as [`std::error::Error::source`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::error::Error as _;
    /// use std::io;
    ///
    /// use temporal_workflows::PortError;
    ///
    /// let io_err = io::Error::other("connection reset");
    /// let error = PortError::retryable("rpc failed").with_source(io_err);
    /// assert!(error.source().is_some());
    /// ```
    #[must_use]
    pub fn with_source(mut self, source: impl StdError + Send + Sync + 'static) -> Self {
        self.source = Some(Box::new(source));
        self
    }

    /// Returns `true` when Temporal must not retry this failure.
    #[must_use]
    pub const fn is_non_retryable(&self) -> bool {
        matches!(self.kind, PortErrorKind::NonRetryable)
    }

    /// Returns `true` when this failure is transient and safe for Temporal to retry.
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(
            self.kind,
            PortErrorKind::Retryable
                | PortErrorKind::ProviderUnreachable
                | PortErrorKind::ProviderErrorResponse
                | PortErrorKind::InternalServiceUnreachable
        )
    }

    /// Returns `true` when the upstream provider blocked the request.
    #[must_use]
    pub const fn is_provider_blocked(&self) -> bool {
        matches!(self.kind, PortErrorKind::ProviderBlocked)
    }

    /// Returns `true` when the upstream provider did not answer.
    #[must_use]
    pub const fn is_provider_unreachable(&self) -> bool {
        matches!(self.kind, PortErrorKind::ProviderUnreachable)
    }

    /// Returns `true` when the upstream provider answered with an error.
    #[must_use]
    pub const fn is_provider_error_response(&self) -> bool {
        matches!(self.kind, PortErrorKind::ProviderErrorResponse)
    }

    /// Returns `true` when an Echora service refused the connection.
    #[must_use]
    pub const fn is_internal_service_unreachable(&self) -> bool {
        matches!(self.kind, PortErrorKind::InternalServiceUnreachable)
    }

    /// Converts this error into an [`ActivityError`] preserving its retry classification.
    ///
    /// Prefer this over `?` in activities: Temporal's blanket `From<E: Into<anyhow::Error>>`
    /// implementation for [`ActivityError`] turns arbitrary `StdError` types into retryable
    /// failures, dropping non-retryable and provider-blocked classifications.
    #[must_use]
    pub fn into_activity_error(self) -> ActivityError {
        ActivityError::application(ApplicationFailure::from(self))
    }
}

impl fmt::Debug for PortError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PortError")
            .field("kind", &self.kind)
            .field("message", &self.message)
            .field("has_source", &self.source.is_some())
            .finish_non_exhaustive()
    }
}

impl fmt::Display for PortError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)?;
        if self.backtrace.status() == std::backtrace::BacktraceStatus::Captured {
            write!(f, "\n{}", self.backtrace)?;
        }
        Ok(())
    }
}

/// Treats a refused provider, entity type or page address as a permanent failure.
///
/// A malformed page key fails the same way on every retry, so Temporal must not retry it.
impl From<KeyError> for PortError {
    fn from(err: KeyError) -> Self {
        Self::non_retryable(format!("invalid page key: {err}")).with_source(err)
    }
}

impl StdError for PortError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source
            .as_deref()
            .map(|err| err as &(dyn StdError + 'static))
    }
}

impl From<PortError> for ApplicationFailure {
    fn from(error: PortError) -> Self {
        match error.kind {
            PortErrorKind::NonRetryable => Self::non_retryable(error),
            PortErrorKind::Retryable => Self::new(error),
            PortErrorKind::ProviderBlocked => Self::builder(error)
                .type_name(PROVIDER_BLOCKED_FAILURE_TYPE.to_owned())
                .non_retryable(true)
                .build(),
            PortErrorKind::ProviderUnreachable => Self::builder(error)
                .type_name(PROVIDER_UNREACHABLE_FAILURE_TYPE.to_owned())
                .build(),
            PortErrorKind::ProviderErrorResponse => Self::builder(error)
                .type_name(PROVIDER_ERROR_RESPONSE_FAILURE_TYPE.to_owned())
                .build(),
            PortErrorKind::InternalServiceUnreachable => Self::builder(error)
                .type_name(INTERNAL_SERVICE_UNREACHABLE_FAILURE_TYPE.to_owned())
                .build(),
        }
    }
}

/// Port wrapping `PostgresService` and `EnrichmentService` gRPC calls used by activities.
pub trait CatalogueDataPort: Send + Sync {
    /// Loads where a refresh of an entity starts: its linked pages, stored `merge_version` and
    /// version, or `None` when the entity does not exist or is deleted.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] if the stored page metadata cannot be decoded or
    /// the request is invalid, or a retryable [`PortError`] on transient RPC errors.
    fn load_refresh_state(
        &self,
        entity_type: EntityType,
        entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>>;

    /// Fetches a page via `EnrichmentService.FetchPage` and stores it via `PostgresService.StorePage`.
    ///
    /// # Errors
    ///
    /// Returns [`PortError::provider_blocked`] when the provider is blocked, a non-retryable
    /// [`PortError`] on permanent gRPC statuses or malformed responses, or a retryable
    /// [`PortError`] on transient upstream failures.
    fn fetch_and_store_page(
        &self,
        page_key: PageKey,
        max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>>;

    /// Records a failed page fetch via `PostgresService.StorePage` with empty responses.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or missing targets, or a
    /// retryable [`PortError`] on transient `PostgresService` failures.
    fn record_page_failure(
        &self,
        page_key: PageKey,
        failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>>;

    /// Runs one `Load*` -> `Merge*` -> `Save*` attempt for `entity_type`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on permanent validation or missing-entity errors,
    /// or a retryable [`PortError`] on transient `PostgresService` or `EnrichmentService` errors.
    fn merge_entity_attempt(
        &self,
        entity_type: EntityType,
        entity_id: Uuid,
        merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>>;

    /// Records the final refresh outcome via `PostgresService.RecordRefresh`.
    ///
    /// `input.refresh_after` is how long until the entity is next due, `input.loaded_version`
    /// the version [`Self::load_refresh_state`] returned, and `input.has_nothing_to_merge`
    /// clears a merge request the entity still holds at that version. A `Failed` outcome
    /// ignores `refresh_after` and `has_nothing_to_merge`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] when the entity is missing or arguments are
    /// invalid, or a retryable [`PortError`] on transient `PostgresService` failures.
    fn record_refresh(&self, input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>>;

    /// Lists one page of due entities via `PostgresService.ListDueEntities`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or a malformed response, or
    /// a retryable [`PortError`] on transient `PostgresService` failures.
    fn list_due_entities(
        &self,
        request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>>;

    /// Lists up to `limit` entities with a requested merge via `PostgresService.ListRequestedMerges`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or a malformed response, or
    /// a retryable [`PortError`] on transient `PostgresService` failures.
    fn list_requested_merges(
        &self,
        entity_type: EntityType,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>>;

    /// Lists up to `limit` of `provider`'s due work pages via `PostgresService.ListDuePages`.
    ///
    /// A page is due when it was never stored, or its last stored fetch is `refresh_after` old.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or a malformed response, or
    /// a retryable [`PortError`] on transient `PostgresService` failures.
    fn list_due_pages(
        &self,
        provider: Provider,
        refresh_after: Duration,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<BudgetedPage>, PortError>>;

    /// Lists upcoming episodes of ongoing/upcoming works via `PostgresService.ListUpcomingEpisodes`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or a malformed response, or
    /// a retryable [`PortError`] on transient `PostgresService` failures.
    fn list_upcoming_episodes(
        &self,
        window_days: u16,
        retry_days: u16,
    ) -> BoxFuture<'_, Result<Vec<UpcomingEpisode>, PortError>>;

    /// Reads one episode's airing state via `PostgresService.GetEpisodeAiring`.
    ///
    /// Returns `Ok(None)` when the owning work is deleted or unmerged (`NOT_FOUND`).
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or a malformed response, or
    /// a retryable [`PortError`] on transient `PostgresService` failures.
    fn get_episode_airing(
        &self,
        anime_id: Uuid,
        episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>>;

    /// Marks an episode as aired and emits `notification.episode.aired` once via
    /// `PostgresService.MarkEpisodeAired`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] when the episode is missing or invalid, or a
    /// retryable [`PortError`] on transient `PostgresService` failures.
    fn mark_episode_aired(&self, episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>>;
}

/// Port wrapping top-level Temporal workflow starts and the count of refreshes still running.
pub trait WorkflowStarterPort: Send + Sync {
    /// Starts or signals top-level refresh workflows and the synopsis workflow with `USE_EXISTING`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] if workflow input serialization fails, or a
    /// retryable [`PortError`] if Temporal rejects or fails to accept any start request.
    fn start_entity_workflows(
        &self,
        input: StartEntityWorkflowsInput,
    ) -> BoxFuture<'_, Result<usize, PortError>>;

    /// Counts open workflow executions of `counted_runs` carrying `RefreshTrigger = trigger`.
    ///
    /// Queries Temporal's visibility store so bulk starters (`SweepCatalogueWorkflow`,
    /// `LoadSeedReleaseWorkflow`, and `RequestedMergesWorkflow`) stay within
    /// `MAX_PENDING_BULK_REFRESHES`.
    ///
    /// # Errors
    ///
    /// Returns a retryable [`PortError`] if Temporal's visibility store cannot be queried.
    fn count_open_bulk_runs(
        &self,
        trigger: RefreshTrigger,
        counted_runs: CountedRuns,
    ) -> BoxFuture<'_, Result<usize, PortError>>;
}

/// Port wrapping the `PostgresService` calls of the seed load.
pub trait SeedLoadDataPort: Send + Sync {
    /// Finds the undeleted works holding each work page, via `FindEntitiesByPages`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or a malformed response, or
    /// a retryable [`PortError`] on transient `PostgresService` failures.
    fn find_anime_page_owners(
        &self,
        page_keys: Vec<PageKey>,
    ) -> BoxFuture<'_, Result<Vec<AnimePageOwner>, PortError>>;

    /// Lists every source page of up to 1,000 undeleted works via `ListAnimeSourcePages`.
    ///
    /// Each returned owner has `is_partial_source` unset.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments or a malformed response, or
    /// a retryable [`PortError`] on transient `PostgresService` failures.
    fn list_anime_source_pages(
        &self,
        anime_ids: Vec<Uuid>,
    ) -> BoxFuture<'_, Result<Vec<AnimePageOwner>, PortError>>;

    /// Creates unmerged works with their page links via `CreateAnime`, skipping stored ones.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] when a source page already belongs to another
    /// work or an argument is invalid, or a retryable one on transient failures.
    fn create_anime(&self, new_works: Vec<NewAnime>)
    -> BoxFuture<'_, Result<Vec<Uuid>, PortError>>;

    /// Links, moves, renames pages, and optionally creates split works in one `RelinkPages` call.
    ///
    /// Returns the works that gained, lost, or renamed a page, including newly created split works.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] when stored ownership conflicts with a move or an
    /// argument is invalid, or a retryable one on transient failures.
    fn relink_pages(
        &self,
        page_moves: Vec<PageMove>,
        page_renames: Vec<PageRename>,
        create_anime_ids: Vec<Uuid>,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>>;

    /// Reads a work's current version via `LoadAnime`; `None` when it is missing or deleted.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] on invalid arguments, or a retryable one on
    /// transient failures.
    fn load_anime_version(&self, anime_id: Uuid) -> BoxFuture<'_, Result<Option<i64>, PortError>>;

    /// Soft-deletes a work merged into another via `DeleteAnime` at `expected_version`.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] when the merge target is invalid or the work was
    /// deleted into another work, or a retryable one on transient failures.
    fn delete_anime(
        &self,
        anime_id: Uuid,
        expected_version: i64,
        merged_into_anime_id: Uuid,
    ) -> BoxFuture<'_, Result<DeleteAnimeAttempt, PortError>>;
}

/// The seed load's PostgreSQL calls and the store its files live in.
#[derive(Clone)]
struct SeedLoadPorts {
    data: Arc<dyn SeedLoadDataPort>,
    store: Arc<dyn ObjectStore>,
}

/// Bundle of external service and Temporal starter ports injected into worker activities.
#[derive(Clone)]
pub struct UpdateServicePorts {
    catalogue: Arc<dyn CatalogueDataPort>,
    starter: Arc<dyn WorkflowStarterPort>,
    seed_load: Option<SeedLoadPorts>,
}

impl UpdateServicePorts {
    /// Creates a port bundle from concrete `catalogue` and `starter` implementations.
    #[must_use]
    pub fn new(
        catalogue: impl CatalogueDataPort + 'static,
        starter: impl WorkflowStarterPort + 'static,
    ) -> Self {
        Self {
            catalogue: Arc::new(catalogue),
            starter: Arc::new(starter),
            seed_load: None,
        }
    }

    /// Adds the seed load's PostgreSQL port and the seed store its files are read from.
    ///
    /// A worker without them refuses the seed load's activities with a non-retryable error.
    #[must_use]
    pub fn with_seed_load(
        mut self,
        data: impl SeedLoadDataPort + 'static,
        store: Arc<dyn ObjectStore>,
    ) -> Self {
        self.seed_load = Some(SeedLoadPorts {
            data: Arc::new(data),
            store,
        });
        self
    }

    /// Returns the seed load's PostgreSQL port and seed store.
    ///
    /// # Errors
    ///
    /// Returns a non-retryable [`PortError`] when the worker was built without them.
    pub fn seed_load(&self) -> Result<(&dyn SeedLoadDataPort, &dyn ObjectStore), PortError> {
        self.seed_load
            .as_ref()
            .map(|seed_load| (seed_load.data.as_ref(), seed_load.store.as_ref()))
            .ok_or_else(|| {
                PortError::non_retryable(
                    "this worker has no seed store or seed-load port; build its ports with \
                     UpdateServicePorts::with_seed_load",
                )
            })
    }

    /// Returns the catalogue data port.
    #[must_use]
    pub fn catalogue(&self) -> &dyn CatalogueDataPort {
        self.catalogue.as_ref()
    }

    /// Returns the workflow starter port.
    #[must_use]
    pub fn starter(&self) -> &dyn WorkflowStarterPort {
        self.starter.as_ref()
    }

    /// Creates a placeholder port bundle for tests that only inspect worker registration.
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn noop() -> Self {
        Self::new(NoopPort, NoopPort)
    }
}

impl fmt::Debug for UpdateServicePorts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpdateServicePorts").finish_non_exhaustive()
    }
}

#[cfg(feature = "test-util")]
struct NoopPort;

#[cfg(feature = "test-util")]
fn not_configured<T: Send + 'static>(
    port_name: &'static str,
) -> BoxFuture<'static, Result<T, PortError>> {
    Box::pin(async move {
        Err(PortError::non_retryable(format!(
            "{port_name} is not configured"
        )))
    })
}

#[cfg(feature = "test-util")]
impl CatalogueDataPort for NoopPort {
    fn load_refresh_state(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn fetch_and_store_page(
        &self,
        _page_key: PageKey,
        _max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn record_page_failure(
        &self,
        _page_key: PageKey,
        _failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn merge_entity_attempt(
        &self,
        _entity_type: EntityType,
        _entity_id: Uuid,
        _merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn record_refresh(&self, _input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn list_due_entities(
        &self,
        _request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn list_requested_merges(
        &self,
        _entity_type: EntityType,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn list_due_pages(
        &self,
        _provider: Provider,
        _refresh_after: Duration,
        _limit: u32,
    ) -> BoxFuture<'_, Result<Vec<BudgetedPage>, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn list_upcoming_episodes(
        &self,
        _window_days: u16,
        _retry_days: u16,
    ) -> BoxFuture<'_, Result<Vec<UpcomingEpisode>, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn get_episode_airing(
        &self,
        _anime_id: Uuid,
        _episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>> {
        not_configured("CatalogueDataPort")
    }

    fn mark_episode_aired(&self, _episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>> {
        not_configured("CatalogueDataPort")
    }
}

#[cfg(feature = "test-util")]
impl WorkflowStarterPort for NoopPort {
    fn start_entity_workflows(
        &self,
        _input: StartEntityWorkflowsInput,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        not_configured("WorkflowStarterPort")
    }

    fn count_open_bulk_runs(
        &self,
        _trigger: RefreshTrigger,
        _counted_runs: CountedRuns,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        not_configured("WorkflowStarterPort")
    }
}
