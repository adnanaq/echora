//! gRPC service clients (`64 MiB` + gzip) and Temporal workflow starter adapters.

use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use echora_domain::{EntityType, PageKey, Provider};
use echora_protos::enrichment_service_proto::v1::enrichment_service_client::EnrichmentServiceClient;
use echora_protos::enrichment_service_proto::v1::{
    FetchPageRequest, MergeAnimeRequest, MergeCharacterRequest, MergeEpisodeRequest,
};
use echora_protos::postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
use echora_protos::postgres_service_proto::v1::{
    CreateAnimeRequest, DeleteAnimeRequest, DueCursor as ProtoDueCursor,
    FindEntitiesByPagesRequest, GetEpisodeAiringRequest, ListAnimeSourcePagesRequest,
    ListDueEntitiesRequest, ListDuePagesRequest, ListRequestedMergesRequest,
    ListUpcomingEpisodesRequest, LoadAnimeRequest, LoadCharacterRequest, LoadEpisodeRequest,
    LoadRefreshStateRequest, MarkEpisodeAiredRequest, NewAnime as ProtoNewAnime,
    PageMove as ProtoPageMove, PageRename as ProtoPageRename, RecordRefreshRequest,
    RefreshOutcome as ProtoRefreshOutcome, RelinkPagesRequest, SaveAnimeRequest,
    SaveCharacterRequest, SaveEpisodeRequest, StorePageRequest,
};
use echora_protos::shared_proto::v1::{
    EntityType as ProtoEntityType, PageKey as ProtoPageKey, StoredPage,
};
use futures::future::BoxFuture;
use futures::stream::{self, TryStreamExt as _};
use opentelemetry::global;
use opentelemetry::metrics::Gauge;
use prost::Message;
use temporal_workflows::{
    AnimePageOwner, BudgetedPage, CatalogueDataPort, CountedRuns, DeleteAnimeAttempt, DueCursor,
    DueEntitiesRequest, DueEntity, EPISODE_TRACKING_TASK_QUEUE, EntityFetchTarget,
    EntityPageSummary, EpisodeAiring, FetchBudgetedPagesInput, FetchBudgetedPagesWorkflow,
    FetchRequestedUpdate, MergeAttemptOutcome, MergeEntityOutput, NewAnime, PageMove, PageRename,
    PortError, REFRESH_TRIGGER_SEARCH_ATTRIBUTE, RecordRefreshInput, RefreshAnimeWorkflow,
    RefreshCharacterWorkflow, RefreshEntityInput, RefreshEpisodeWorkflow, RefreshOutcome,
    RefreshPageOutput, RefreshState, RefreshTarget, RefreshTrigger, SECONDS_PER_DAY,
    SeedLoadDataPort, StartEntityWorkflowsInput, SynopsisWorkflowInput, TrackEpisodeInput,
    TrackEpisodeWorkflow, UPDATE_SERVICE_TASK_QUEUE, UpcomingEpisode, WorkflowStarterPort,
    WriteSynopsisWorkflow, build_budgeted_fetch_workflow_id, build_open_bulk_runs_query,
    build_priority, build_refresh_entity_workflow_id, build_track_episode_workflow_id,
    build_write_synopsis_workflow_id, encode_workflow_input, merge_priority,
};
use temporalio_client::errors::{
    WorkflowStartError, WorkflowUpdateError, WorkflowUpdateWithStartError,
};
use temporalio_client::{
    Client, NamespacedClient as _, WorkflowCountOptions, WorkflowIdConflictPolicy,
    WorkflowStartOptions, WorkflowUpdateWithStartOptions,
};
use temporalio_common::data_converters::RawValue;
use temporalio_common::search_attributes::{SearchAttributeKey, SearchAttributes};
use temporalio_common::{HasWorkflowDefinition, Priority, SignalDefinition, UpdateDefinition};
use tonic::Code;
use tonic::codec::CompressionEncoding;
use tonic::transport::Channel;
use uuid::Uuid;

/// Maximum gRPC message size (64 MiB) configured on Update Service clients.
///
/// Matches `postgres_service` and `enrichment_service` limits in
/// `docs/architecture/update_service.md` so large multi-megabyte provider pages pass cleanly.
pub const MAX_GRPC_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// Trailing gRPC metadata key set by `EnrichmentService.FetchPage` on provider-specific errors.
///
/// Must stay in sync with `FETCH_ERROR_METADATA_KEY` in
/// `apps/enrichment_service/src/enrichment_service/routes/fetch_page.py`.
pub const FETCH_ERROR_METADATA_KEY: &str = "x-echora-fetch-error";

/// Metadata value indicating `polite_http` rejected the fetch because the provider is blocked.
///
/// Must stay in sync with `FETCH_ERROR_PROVIDER_BLOCKED` in
/// `apps/enrichment_service/src/enrichment_service/routes/fetch_page.py`.
pub const FETCH_ERROR_PROVIDER_BLOCKED: &str = "provider_blocked";

/// Metadata value indicating the provider did not answer the fetch.
///
/// Must stay in sync with `FETCH_ERROR_PROVIDER_UNREACHABLE` in
/// `apps/enrichment_service/src/enrichment_service/routes/fetch_page.py`.
pub const FETCH_ERROR_PROVIDER_UNREACHABLE: &str = "provider_unreachable";

/// Metadata value indicating the provider answered the fetch with an error.
///
/// Must stay in sync with `FETCH_ERROR_PROVIDER_ERROR_RESPONSE` in
/// `apps/enrichment_service/src/enrichment_service/routes/fetch_page.py`.
pub const FETCH_ERROR_PROVIDER_ERROR_RESPONSE: &str = "provider_error_response";

/// Maximum concurrent `start_workflow` RPCs issued inside one `start_entity_workflows` batch.
///
/// Bounds pressure on the Temporal frontend while letting 1,100+ episode series (such as
/// One Piece) complete well within the 60-second activity timeout.
const MAX_CONCURRENT_WORKFLOW_STARTS: usize = 16;

/// Upper bound (100 years) for protobuf `Duration` fields sent to Python's `datetime.timedelta`.
///
/// Python's `timedelta` overflows above `999_999_999` days (~`8.64e13` seconds); clamping cache
/// `max_age` at 100 years prevents `FetchPage` `INVALID_ARGUMENT` overflows on huge durations.
const MAX_PROTO_DURATION_SECONDS: u64 = 100 * 365 * (SECONDS_PER_DAY as u64);

/// Builds a `PostgresServiceClient` configured with gzip compression and 64 MiB limits.
///
/// # Examples
///
/// ```no_run
/// # use tonic::transport::Channel;
/// # async fn example() -> Result<(), tonic::transport::Error> {
/// let channel = Channel::from_static("http://localhost:8004").connect_lazy();
/// let _client = update_service::build_postgres_client(channel);
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn build_postgres_client(channel: Channel) -> PostgresServiceClient<Channel> {
    PostgresServiceClient::new(channel)
        .send_compressed(CompressionEncoding::Gzip)
        .accept_compressed(CompressionEncoding::Gzip)
        .max_decoding_message_size(MAX_GRPC_MESSAGE_BYTES)
        .max_encoding_message_size(MAX_GRPC_MESSAGE_BYTES)
}

/// Builds an `EnrichmentServiceClient` configured with gzip compression and 64 MiB limits.
///
/// # Examples
///
/// ```no_run
/// # use tonic::transport::Channel;
/// # async fn example() -> Result<(), tonic::transport::Error> {
/// let channel = Channel::from_static("http://localhost:8002").connect_lazy();
/// let _client = update_service::build_enrichment_client(channel);
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn build_enrichment_client(channel: Channel) -> EnrichmentServiceClient<Channel> {
    EnrichmentServiceClient::new(channel)
        .send_compressed(CompressionEncoding::Gzip)
        .accept_compressed(CompressionEncoding::Gzip)
        .max_decoding_message_size(MAX_GRPC_MESSAGE_BYTES)
        .max_encoding_message_size(MAX_GRPC_MESSAGE_BYTES)
}

/// Maps a `tonic::Status` into a [`PortError`] preserving it as the error source.
///
/// Permanent codes (`INVALID_ARGUMENT`, `NOT_FOUND`, `PERMISSION_DENIED`,
/// `RESOURCE_EXHAUSTED`, `FAILED_PRECONDITION`, `UNIMPLEMENTED`, `DATA_LOSS`) map to
/// [`PortError::non_retryable`]. `UNAVAILABLE` with trailing metadata
/// `x-echora-fetch-error: provider_blocked` maps to [`PortError::provider_blocked`].
/// All other statuses remain retryable.
///
/// # Examples
///
/// ```
/// use std::error::Error as _;
///
/// use tonic::Status;
/// use update_service::map_grpc_status;
///
/// let err = map_grpc_status(Status::not_found("missing"));
/// assert!(err.is_non_retryable());
/// assert!(err.source().is_some());
/// assert!(map_grpc_status(Status::unavailable("busy")).is_retryable());
/// ```
#[must_use]
pub fn map_grpc_status(status: tonic::Status) -> PortError {
    let message = status.to_string();
    if status.code() == Code::Unavailable && has_connect_error_source(&status) {
        return PortError::internal_service_unreachable(message).with_source(status);
    }
    if status.code() == Code::Unavailable {
        let fetch_error = status
            .metadata()
            .get(FETCH_ERROR_METADATA_KEY)
            .and_then(|value| value.to_str().ok());
        match fetch_error {
            Some(FETCH_ERROR_PROVIDER_BLOCKED) => {
                return PortError::provider_blocked(message).with_source(status);
            }
            Some(FETCH_ERROR_PROVIDER_UNREACHABLE) => {
                return PortError::provider_unreachable(message).with_source(status);
            }
            Some(FETCH_ERROR_PROVIDER_ERROR_RESPONSE) => {
                return PortError::provider_error_response(message).with_source(status);
            }
            Some(_) | None => {}
        }
    }

    match status.code() {
        Code::InvalidArgument
        | Code::NotFound
        | Code::PermissionDenied
        | Code::ResourceExhausted
        | Code::FailedPrecondition
        | Code::Unimplemented
        | Code::DataLoss => PortError::non_retryable(message).with_source(status),
        Code::Ok
        | Code::Cancelled
        | Code::Unknown
        | Code::DeadlineExceeded
        | Code::AlreadyExists
        | Code::Aborted
        | Code::OutOfRange
        | Code::Internal
        | Code::Unavailable
        | Code::Unauthenticated => PortError::retryable(message).with_source(status),
    }
}

/// Returns whether `status` was raised because the connection to the service was refused.
///
/// tonic wraps a failed connection in [`tonic::ConnectError`] and keeps it in the status's source
/// chain, so this tells an Echora service being down from an `UNAVAILABLE` the service sent.
fn has_connect_error_source(status: &tonic::Status) -> bool {
    std::iter::successors(std::error::Error::source(status), |error| error.source())
        .any(<dyn std::error::Error>::is::<tonic::ConnectError>)
}

/// Maps a Temporal [`WorkflowStartError`] into a [`PortError`], classifying permanent failures.
///
/// Payload conversion errors and `AlreadyStarted` map to [`PortError::non_retryable`];
/// RPC errors delegate to [`map_grpc_status`]; all other errors stay retryable.
///
/// # Examples
///
/// ```
/// use temporalio_client::errors::WorkflowStartError;
/// use tonic::Status;
/// use update_service::map_workflow_start_error;
///
/// let err = map_workflow_start_error(WorkflowStartError::Rpc(Status::invalid_argument("bad")));
/// assert!(err.is_non_retryable());
/// ```
#[must_use]
pub fn map_workflow_start_error(err: WorkflowStartError) -> PortError {
    match err {
        WorkflowStartError::PayloadConversion(conversion_err) => {
            PortError::non_retryable(conversion_err.to_string()).with_source(conversion_err)
        }
        WorkflowStartError::AlreadyStarted { source, .. } => {
            PortError::non_retryable(source.to_string()).with_source(source)
        }
        WorkflowStartError::Rpc(status) => map_grpc_status(status),
        other => PortError::retryable(other.to_string()).with_source(other),
    }
}

/// Maps a Temporal [`WorkflowUpdateWithStartError`] into a [`PortError`].
///
/// Payload conversion failures and rejected/failed updates map to [`PortError::non_retryable`];
/// start and RPC errors delegate to [`map_workflow_start_error`] and [`map_grpc_status`]; all
/// other errors stay retryable.
///
/// # Examples
///
/// ```
/// use temporalio_client::errors::WorkflowUpdateWithStartError;
/// use tonic::Status;
/// use update_service::map_workflow_update_with_start_error;
///
/// let err = map_workflow_update_with_start_error(WorkflowUpdateWithStartError::Rpc(
///     Status::unavailable("busy"),
/// ));
/// assert!(err.is_retryable());
/// ```
#[must_use]
pub fn map_workflow_update_with_start_error(err: WorkflowUpdateWithStartError) -> PortError {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "WorkflowUpdateWithStartError is #[non_exhaustive]"
    )]
    match err {
        WorkflowUpdateWithStartError::Start(start_err) => map_workflow_start_error(start_err),
        WorkflowUpdateWithStartError::PayloadConversion(conversion_err) => {
            PortError::non_retryable(conversion_err.to_string()).with_source(conversion_err)
        }
        WorkflowUpdateWithStartError::Rpc(status) => map_grpc_status(status),
        WorkflowUpdateWithStartError::Update(update_err) => map_workflow_update_error(update_err),
        other => PortError::retryable(other.to_string()).with_source(other),
    }
}

/// Maps a Temporal [`WorkflowUpdateError`] into a [`PortError`].
fn map_workflow_update_error(err: WorkflowUpdateError) -> PortError {
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "WorkflowUpdateError is #[non_exhaustive]"
    )]
    match err {
        WorkflowUpdateError::NotFound(status) | WorkflowUpdateError::Rpc(status) => {
            map_grpc_status(status)
        }
        WorkflowUpdateError::PayloadConversion(conversion_err) => {
            PortError::non_retryable(conversion_err.to_string()).with_source(conversion_err)
        }
        WorkflowUpdateError::Failed(_) => {
            PortError::non_retryable(err.to_string()).with_source(err)
        }
        other => PortError::retryable(other.to_string()).with_source(other),
    }
}

/// gRPC-backed [`CatalogueDataPort`] talking to `postgres_service` and `enrichment_service`.
///
/// Supports either one shared Enrichment endpoint ([`Self::new`]) or separate fetch and merge
/// endpoints ([`Self::with_split_enrichment`]) so single-process fetch pacing stays isolated
/// from horizontally scaled merge deployments.
#[derive(Clone)]
pub struct GrpcCatalogueAdapter {
    postgres: PostgresServiceClient<Channel>,
    fetch_enrichment: EnrichmentServiceClient<Channel>,
    merge_enrichment: EnrichmentServiceClient<Channel>,
    max_message_bytes_seen: Arc<AtomicU64>,
    max_message_gauge: Gauge<u64>,
}

impl GrpcCatalogueAdapter {
    /// Creates an adapter using one shared `enrichment` client for both fetches and merges.
    #[must_use]
    pub fn new(
        postgres: PostgresServiceClient<Channel>,
        enrichment: EnrichmentServiceClient<Channel>,
    ) -> Self {
        Self::with_split_enrichment(postgres, enrichment.clone(), enrichment)
    }

    /// Creates an adapter with independent `fetch_enrichment` and `merge_enrichment` clients.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use tonic::transport::Channel;
    /// # use update_service::{
    /// #     GrpcCatalogueAdapter, build_enrichment_client, build_postgres_client,
    /// # };
    /// # async fn example() -> Result<(), tonic::transport::Error> {
    /// let postgres_channel = Channel::from_static("http://localhost:8004").connect_lazy();
    /// let fetch_channel = Channel::from_static("http://enrichment-fetch:8002").connect_lazy();
    /// let merge_channel = Channel::from_static("http://enrichment-merge:8002").connect_lazy();
    /// let _adapter = GrpcCatalogueAdapter::with_split_enrichment(
    ///     build_postgres_client(postgres_channel),
    ///     build_enrichment_client(fetch_channel),
    ///     build_enrichment_client(merge_channel),
    /// );
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn with_split_enrichment(
        postgres: PostgresServiceClient<Channel>,
        fetch_enrichment: EnrichmentServiceClient<Channel>,
        merge_enrichment: EnrichmentServiceClient<Channel>,
    ) -> Self {
        let meter = global::meter(crate::SERVICE_NAME);
        let max_message_gauge = meter
            .u64_gauge("update_service.grpc.max_message_bytes")
            .with_description("Largest encoded gRPC message carrying page bodies, in bytes")
            .build();
        Self {
            postgres,
            fetch_enrichment,
            merge_enrichment,
            max_message_bytes_seen: Arc::new(AtomicU64::new(0)),
            max_message_gauge,
        }
    }

    /// Returns the largest encoded gRPC payload size observed by this adapter in bytes.
    #[must_use]
    pub fn max_message_bytes_seen(&self) -> u64 {
        self.max_message_bytes_seen.load(Ordering::Relaxed)
    }

    /// Records the largest encoded message size seen by this client as an OpenTelemetry gauge.
    fn record_message_size(&self, bytes: usize) {
        let size = u64::try_from(bytes).unwrap_or(u64::MAX);
        let previous = self
            .max_message_bytes_seen
            .fetch_max(size, Ordering::Relaxed);
        self.max_message_gauge.record(previous.max(size), &[]);
    }

    /// Unwraps a gRPC response, mapping errors via [`map_grpc_status`] and recording payload size.
    fn unwrap_and_record<T: Message>(
        &self,
        response: Result<tonic::Response<T>, tonic::Status>,
    ) -> Result<T, PortError> {
        let inner = response.map_err(map_grpc_status)?.into_inner();
        self.record_message_size(inner.encoded_len());
        Ok(inner)
    }
}

impl fmt::Debug for GrpcCatalogueAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrpcCatalogueAdapter")
            .field("max_message_bytes_seen", &self.max_message_bytes_seen())
            .finish_non_exhaustive()
    }
}

/// Converts a `std::time::Duration` into a proto `Duration`, clamped to a Python-safe bound.
fn to_proto_duration(duration: Duration) -> prost_types::Duration {
    let clamped = duration.min(Duration::from_secs(MAX_PROTO_DURATION_SECONDS));
    prost_types::Duration::try_from(clamped).unwrap_or(prost_types::Duration {
        seconds: i64::try_from(MAX_PROTO_DURATION_SECONDS).unwrap_or(i64::MAX),
        nanos: 0,
    })
}

/// Parses one UUID string returned by `PostgresService`.
fn parse_uuid(field_name: &str, raw_id: &str) -> Result<Uuid, PortError> {
    Uuid::parse_str(raw_id).map_err(|err| {
        PortError::non_retryable(format!("invalid UUID in {field_name} ({raw_id:?}): {err}"))
            .with_source(err)
    })
}

/// Parses a list of UUID strings returned by `PostgresService`.
fn parse_uuid_list(field_name: &str, raw_ids: &[String]) -> Result<Vec<Uuid>, PortError> {
    raw_ids
        .iter()
        .map(|raw_id| parse_uuid(field_name, raw_id))
        .collect()
}

/// Converts a gRPC `Save*` result into [`MergeAttemptOutcome`].
fn map_save_result<T>(
    save_result: Result<tonic::Response<T>, tonic::Status>,
    map_saved: impl FnOnce(T) -> Result<MergeEntityOutput, PortError>,
) -> Result<MergeAttemptOutcome, PortError> {
    match save_result {
        Ok(response) => Ok(MergeAttemptOutcome::Saved(map_saved(
            response.into_inner(),
        )?)),
        Err(status) if status.code() == Code::Aborted => {
            Ok(MergeAttemptOutcome::VersionConflict(status.to_string()))
        }
        Err(status) => Err(map_grpc_status(status)),
    }
}

/// Builds a [`MergeEntityOutput`] carrying only `has_changed` for episode and character saves.
fn build_simple_merge_output(has_changed: bool) -> MergeEntityOutput {
    MergeEntityOutput {
        has_changed,
        ..MergeEntityOutput::default()
    }
}

/// Executes one `LoadAnime` -> `MergeAnime` -> `SaveAnime` attempt.
async fn merge_anime_rpc(
    adapter: &GrpcCatalogueAdapter,
    mut postgres: PostgresServiceClient<Channel>,
    mut enrichment: EnrichmentServiceClient<Channel>,
    anime_id: Uuid,
    merge_version: i32,
) -> Result<MergeAttemptOutcome, PortError> {
    let anime_id_text = anime_id.to_string();
    let loaded = adapter.unwrap_and_record(
        postgres
            .load_anime(LoadAnimeRequest {
                anime_id: anime_id_text.clone(),
            })
            .await,
    )?;

    let merged = adapter.unwrap_and_record(
        enrichment
            .merge_anime(MergeAnimeRequest {
                anime_id: anime_id_text.clone(),
                source_pages: loaded.source_pages,
                partial_source_pages: loaded.partial_source_pages,
                corrections: loaded.corrections,
                known_episodes: loaded.known_episodes,
            })
            .await,
    )?;

    let save_request = SaveAnimeRequest {
        anime_id: anime_id_text,
        expected_version: loaded.version,
        anime: merged.anime,
        merge_version,
        relation_claims: merged.relation_claims,
        episodes: merged.episodes,
        page_sources: merged.page_sources,
    };
    adapter.record_message_size(save_request.encoded_len());

    map_save_result(postgres.save_anime(save_request).await, |saved| {
        Ok(MergeEntityOutput {
            has_changed: saved.has_changed,
            created_episode_ids: parse_uuid_list(
                "created_episode_ids",
                &saved.created_episode_ids,
            )?,
            updated_episode_ids: parse_uuid_list(
                "updated_episode_ids",
                &saved.updated_episode_ids,
            )?,
            // TODO(ECHO-165): remove with `provider_synopses_hash`, once every refresh
            // starts the agent run and the run decides what is due.
            has_changed_synopses: false,
        })
    })
}

/// Executes one `LoadEpisode` -> `MergeEpisode` -> `SaveEpisode` attempt.
async fn merge_episode_rpc(
    adapter: &GrpcCatalogueAdapter,
    mut postgres: PostgresServiceClient<Channel>,
    mut enrichment: EnrichmentServiceClient<Channel>,
    episode_id: Uuid,
    merge_version: i32,
) -> Result<MergeAttemptOutcome, PortError> {
    let episode_id_text = episode_id.to_string();
    let loaded = adapter.unwrap_and_record(
        postgres
            .load_episode(LoadEpisodeRequest {
                episode_id: episode_id_text.clone(),
            })
            .await,
    )?;

    let merged = adapter.unwrap_and_record(
        enrichment
            .merge_episode(MergeEpisodeRequest {
                episode_id: episode_id_text.clone(),
                anime_id: loaded.anime_id,
                source_pages: loaded.source_pages,
                corrections: loaded.corrections,
                list_entries: loaded.list_entries,
                episode_number: loaded.episode_number,
            })
            .await,
    )?;

    let save_request = SaveEpisodeRequest {
        episode_id: episode_id_text,
        expected_version: loaded.version,
        episode: merged.episode,
        merge_version,
        page_sources: merged.page_sources,
    };
    adapter.record_message_size(save_request.encoded_len());

    map_save_result(postgres.save_episode(save_request).await, |saved| {
        Ok(build_simple_merge_output(saved.has_changed))
    })
}

/// Executes one `LoadCharacter` -> `MergeCharacter` -> `SaveCharacter` attempt.
async fn merge_character_rpc(
    adapter: &GrpcCatalogueAdapter,
    mut postgres: PostgresServiceClient<Channel>,
    mut enrichment: EnrichmentServiceClient<Channel>,
    character_id: Uuid,
    merge_version: i32,
) -> Result<MergeAttemptOutcome, PortError> {
    let character_id_text = character_id.to_string();
    let loaded = adapter.unwrap_and_record(
        postgres
            .load_character(LoadCharacterRequest {
                character_id: character_id_text.clone(),
            })
            .await,
    )?;

    let merged = adapter.unwrap_and_record(
        enrichment
            .merge_character(MergeCharacterRequest {
                character_id: character_id_text.clone(),
                source_pages: loaded.source_pages,
                corrections: loaded.corrections,
            })
            .await,
    )?;

    let save_request = SaveCharacterRequest {
        character_id: character_id_text,
        expected_version: loaded.version,
        character: merged.character,
        merge_version,
        page_sources: merged.page_sources,
    };
    adapter.record_message_size(save_request.encoded_len());

    map_save_result(postgres.save_character(save_request).await, |saved| {
        Ok(build_simple_merge_output(saved.has_changed))
    })
}

impl CatalogueDataPort for GrpcCatalogueAdapter {
    fn load_refresh_state(
        &self,
        entity_type: EntityType,
        entity_id: Uuid,
    ) -> BoxFuture<'_, Result<Option<RefreshState>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = match postgres
                .load_refresh_state(LoadRefreshStateRequest {
                    entity_type: ProtoEntityType::from(entity_type).into(),
                    entity_id: entity_id.to_string(),
                })
                .await
            {
                Ok(response) => response.into_inner(),
                Err(status) if status.code() == Code::NotFound => return Ok(None),
                Err(status) => return Err(map_grpc_status(status)),
            };

            let pages = response
                .pages
                .into_iter()
                .map(|page| {
                    let raw_key = page.page_key.ok_or_else(|| {
                        PortError::non_retryable("LoadRefreshState response item missing page_key")
                    })?;
                    Ok(EntityPageSummary {
                        page_key: PageKey::try_from(raw_key)?,
                        is_partial_source: page.is_partial_source,
                        fetched_at_epoch_seconds: page.fetched_at.map(|ts| ts.seconds),
                        is_dead: page.is_dead,
                        fetch_failed_at_epoch_seconds: page.fetch_failed_at.map(|ts| ts.seconds),
                        fetch_failures: page.fetch_failures,
                        missing_last_at_epoch_seconds: page.missing_last_at.map(|ts| ts.seconds),
                    })
                })
                .collect::<Result<Vec<_>, PortError>>()?;

            Ok(Some(RefreshState {
                pages,
                merge_version: response.merge_version,
                version: response.version,
                is_merge_requested: response.is_merge_requested,
            }))
        })
    }

    fn fetch_and_store_page(
        &self,
        page_key: PageKey,
        max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        let mut enrichment = self.fetch_enrichment.clone();
        let mut postgres = self.postgres.clone();
        let adapter = self.clone();
        Box::pin(async move {
            let proto_key = ProtoPageKey::from(&page_key);
            let fetched_page = enrichment
                .fetch_page(FetchPageRequest {
                    page_key: Some(proto_key),
                    max_age: Some(to_proto_duration(max_age)),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner()
                .page
                .ok_or_else(|| PortError::non_retryable("FetchPage response missing page"))?;

            adapter.record_message_size(fetched_page.encoded_len());
            let has_stored_responses = !fetched_page.responses.is_empty();
            let has_failed = !has_stored_responses && !fetched_page.is_not_found;
            let store_response = postgres
                .store_page(StorePageRequest {
                    page: Some(fetched_page),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();

            Ok(RefreshPageOutput {
                page_key,
                has_changed: store_response.has_changed,
                has_failed,
                has_stored_responses,
            })
        })
    }

    fn record_page_failure(
        &self,
        page_key: PageKey,
        failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            postgres
                .store_page(StorePageRequest {
                    page: Some(StoredPage {
                        page_key: Some(ProtoPageKey::from(page_key)),
                        fetched_at: Some(prost_types::Timestamp::from(failed_at)),
                        is_not_found: false,
                        is_dead: false,
                        responses: Vec::new(),
                    }),
                })
                .await
                .map_err(map_grpc_status)?;
            Ok(())
        })
    }

    fn merge_entity_attempt(
        &self,
        entity_type: EntityType,
        entity_id: Uuid,
        merge_version: i32,
    ) -> BoxFuture<'_, Result<MergeAttemptOutcome, PortError>> {
        let postgres = self.postgres.clone();
        let enrichment = self.merge_enrichment.clone();
        let adapter = self.clone();
        Box::pin(async move {
            match entity_type {
                EntityType::Anime => {
                    merge_anime_rpc(&adapter, postgres, enrichment, entity_id, merge_version).await
                }
                EntityType::Episode => {
                    merge_episode_rpc(&adapter, postgres, enrichment, entity_id, merge_version)
                        .await
                }
                EntityType::Character => {
                    merge_character_rpc(&adapter, postgres, enrichment, entity_id, merge_version)
                        .await
                }
            }
        })
    }

    fn record_refresh(&self, input: RecordRefreshInput) -> BoxFuture<'_, Result<(), PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let proto_outcome = match input.outcome {
                RefreshOutcome::Succeeded => ProtoRefreshOutcome::Succeeded,
                RefreshOutcome::PagesFailed => ProtoRefreshOutcome::PagesFailed,
                RefreshOutcome::Failed => ProtoRefreshOutcome::Failed,
            };
            postgres
                .record_refresh(RecordRefreshRequest {
                    entity_type: ProtoEntityType::from(input.entity_type).into(),
                    entity_id: input.entity_id.to_string(),
                    outcome: proto_outcome.into(),
                    refresh_after: Some(to_proto_duration(input.refresh_after)),
                    loaded_version: input.loaded_version,
                    has_nothing_to_merge: input.has_nothing_to_merge,
                })
                .await
                .map_err(map_grpc_status)?;
            Ok(())
        })
    }

    fn list_due_entities(
        &self,
        request: DueEntitiesRequest,
    ) -> BoxFuture<'_, Result<Vec<DueEntity>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .list_due_entities(build_list_due_entities_request(request)?)
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            response
                .entities
                .into_iter()
                .map(|due_entity| {
                    Ok(DueEntity {
                        entity_id: parse_uuid("ListDueEntities entity_id", &due_entity.entity_id)?,
                        next_refresh_at: due_entity
                            .next_refresh_at
                            .map(|timestamp| {
                                parse_proto_timestamp("ListDueEntities next_refresh_at", timestamp)
                            })
                            .transpose()?,
                    })
                })
                .collect()
        })
    }

    fn list_requested_merges(
        &self,
        entity_type: EntityType,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .list_requested_merges(ListRequestedMergesRequest {
                    entity_type: ProtoEntityType::from(entity_type).into(),
                    limit: to_proto_count("limit", limit)?,
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            parse_uuid_list("ListRequestedMerges entity_ids", &response.entity_ids)
        })
    }

    fn list_due_pages(
        &self,
        provider: Provider,
        refresh_after: Duration,
        limit: u32,
    ) -> BoxFuture<'_, Result<Vec<BudgetedPage>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .list_due_pages(ListDuePagesRequest {
                    provider: provider.as_str().to_owned(),
                    page_size: to_proto_count("page_size", limit)?,
                    refresh_after: Some(to_proto_duration(refresh_after)),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            response
                .pages
                .into_iter()
                .map(|due_page| {
                    let raw_key = due_page.page_key.ok_or_else(|| {
                        PortError::non_retryable(format!(
                            "ListDuePages returned an entry of provider {provider} and work {} without its page_key",
                            due_page.anime_id
                        ))
                    })?;
                    Ok(BudgetedPage {
                        page_key: PageKey::try_from(raw_key)?,
                        anime_id: parse_uuid("ListDuePages anime_id", &due_page.anime_id)?,
                    })
                })
                .collect()
        })
    }

    fn list_upcoming_episodes(
        &self,
        window_days: u16,
        retry_days: u16,
    ) -> BoxFuture<'_, Result<Vec<UpcomingEpisode>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .list_upcoming_episodes(ListUpcomingEpisodesRequest {
                    window_days: i32::from(window_days),
                    retry_days: i32::from(retry_days),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            response
                .episodes
                .into_iter()
                .map(|ep| {
                    let anime_id = parse_uuid("ListUpcomingEpisodes anime_id", &ep.anime_id)?;
                    let episode_id = ep
                        .episode_id
                        .as_deref()
                        .map(|raw_id| parse_uuid("ListUpcomingEpisodes episode_id", raw_id))
                        .transpose()?;
                    let episode_number = u32::try_from(ep.episode_number).map_err(|_| {
                        PortError::non_retryable(format!(
                            "ListUpcomingEpisodes returned negative episode_number {} for anime {anime_id}",
                            ep.episode_number
                        ))
                    })?;
                    let expected_air_at = parse_proto_timestamp(
                        "ListUpcomingEpisodes expected_air_at",
                        ep.expected_air_at.ok_or_else(|| {
                            PortError::non_retryable(format!(
                                "ListUpcomingEpisodes omitted expected_air_at for anime {anime_id} episode {episode_number}"
                            ))
                        })?,
                    )?;
                    Ok(UpcomingEpisode {
                        anime_id,
                        episode_id,
                        episode_number,
                        expected_air_at,
                    })
                })
                .collect()
        })
    }

    fn get_episode_airing(
        &self,
        anime_id: Uuid,
        episode_number: u32,
    ) -> BoxFuture<'_, Result<Option<EpisodeAiring>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let episode_number_i32 = i32::try_from(episode_number).map_err(|_| {
                PortError::non_retryable(format!(
                    "GetEpisodeAiring episode_number {episode_number} for anime {anime_id} exceeds i32::MAX"
                ))
            })?;
            let response = match postgres
                .get_episode_airing(GetEpisodeAiringRequest {
                    anime_id: anime_id.to_string(),
                    episode_number: episode_number_i32,
                })
                .await
            {
                Ok(resp) => resp.into_inner(),
                Err(status) if status.code() == Code::NotFound => return Ok(None),
                Err(status) => return Err(map_grpc_status(status)),
            };

            let episode_id = response
                .episode_id
                .as_deref()
                .map(|raw_id| parse_uuid("GetEpisodeAiring episode_id", raw_id))
                .transpose()?;
            let aired_at = response
                .aired_at
                .map(|ts| parse_proto_timestamp("GetEpisodeAiring aired_at", ts))
                .transpose()?;
            let expected_air_at = response
                .expected_air_at
                .map(|ts| parse_proto_timestamp("GetEpisodeAiring expected_air_at", ts))
                .transpose()?;
            let work_refreshed_at = response
                .work_refreshed_at
                .map(|ts| parse_proto_timestamp("GetEpisodeAiring work_refreshed_at", ts))
                .transpose()?;
            let checked_at = parse_proto_timestamp(
                "GetEpisodeAiring checked_at",
                response.checked_at.ok_or_else(|| {
                    PortError::non_retryable(format!(
                        "GetEpisodeAiring omitted checked_at for anime {anime_id} episode {episode_number}"
                    ))
                })?,
            )?;
            Ok(Some(EpisodeAiring {
                episode_id,
                aired_at,
                expected_air_at,
                has_aired_notification: response.has_aired_notification,
                is_on_hiatus: response.is_on_hiatus,
                work_refreshed_at,
                has_broadcast_advanced: response.has_broadcast_advanced,
                checked_at,
            }))
        })
    }

    fn mark_episode_aired(&self, episode_id: Uuid) -> BoxFuture<'_, Result<bool, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let mark_result = postgres
                .mark_episode_aired(MarkEpisodeAiredRequest {
                    episode_id: episode_id.to_string(),
                })
                .await;
            match mark_result {
                Ok(response) => Ok(response.into_inner().has_notified),
                // The episode was deleted after the tracker read it, so nothing was notified.
                Err(status) if status.code() == Code::NotFound => Ok(false),
                Err(status) => Err(map_grpc_status(status)),
            }
        })
    }
}

impl SeedLoadDataPort for GrpcCatalogueAdapter {
    fn find_anime_page_owners(
        &self,
        page_keys: Vec<PageKey>,
    ) -> BoxFuture<'_, Result<Vec<AnimePageOwner>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .find_entities_by_pages(FindEntitiesByPagesRequest {
                    page_keys: page_keys.into_iter().map(ProtoPageKey::from).collect(),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            response
                .page_owners
                .into_iter()
                .map(|page_owner| {
                    let raw_page_key = page_owner.page_key.ok_or_else(|| {
                        PortError::non_retryable(format!(
                            "FindEntitiesByPages returned owner {} without its page_key",
                            page_owner.entity_id
                        ))
                    })?;
                    Ok(AnimePageOwner {
                        page_key: PageKey::try_from(raw_page_key)?,
                        anime_id: parse_uuid(
                            "FindEntitiesByPages entity_id",
                            &page_owner.entity_id,
                        )?,
                        is_partial_source: page_owner.is_partial_source,
                        is_missing_or_dead: false,
                    })
                })
                .collect()
        })
    }

    fn list_anime_source_pages(
        &self,
        anime_ids: Vec<Uuid>,
    ) -> BoxFuture<'_, Result<Vec<AnimePageOwner>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .list_anime_source_pages(ListAnimeSourcePagesRequest {
                    anime_ids: anime_ids.iter().map(Uuid::to_string).collect(),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            response
                .source_pages
                .into_iter()
                .map(|source_page| {
                    let raw_page_key = source_page.page_key.ok_or_else(|| {
                        PortError::non_retryable(format!(
                            "ListAnimeSourcePages returned a page of work {} without its page_key",
                            source_page.anime_id
                        ))
                    })?;
                    Ok(AnimePageOwner {
                        page_key: PageKey::try_from(raw_page_key)?,
                        anime_id: parse_uuid(
                            "ListAnimeSourcePages anime_id",
                            &source_page.anime_id,
                        )?,
                        is_partial_source: false,
                        is_missing_or_dead: source_page.is_missing_or_dead,
                    })
                })
                .collect()
        })
    }

    fn create_anime(
        &self,
        new_works: Vec<NewAnime>,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .create_anime(CreateAnimeRequest {
                    new_works: new_works
                        .into_iter()
                        .map(|new_work| ProtoNewAnime {
                            anime_id: new_work.anime_id.to_string(),
                            source_pages: new_work
                                .source_pages
                                .into_iter()
                                .map(ProtoPageKey::from)
                                .collect(),
                            partial_source_pages: new_work
                                .partial_source_pages
                                .into_iter()
                                .map(ProtoPageKey::from)
                                .collect(),
                        })
                        .collect(),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            parse_uuid_list("CreateAnime created_anime_ids", &response.created_anime_ids)
        })
    }

    fn relink_pages(
        &self,
        page_moves: Vec<PageMove>,
        page_renames: Vec<PageRename>,
        create_anime_ids: Vec<Uuid>,
    ) -> BoxFuture<'_, Result<Vec<Uuid>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .relink_pages(RelinkPagesRequest {
                    page_moves: page_moves
                        .into_iter()
                        .map(|page_move| ProtoPageMove {
                            page_key: Some(ProtoPageKey::from(page_move.page_key)),
                            from_anime_id: page_move
                                .from_anime_id
                                .map(|anime_id| anime_id.to_string())
                                .unwrap_or_default(),
                            to_anime_id: page_move.to_anime_id.to_string(),
                            is_partial_source: page_move.is_partial_source,
                        })
                        .collect(),
                    page_renames: page_renames
                        .into_iter()
                        .map(|page_rename| ProtoPageRename {
                            old_page_key: Some(ProtoPageKey::from(page_rename.old_page_key)),
                            new_page_key: Some(ProtoPageKey::from(page_rename.new_page_key)),
                        })
                        .collect(),
                    create_anime_ids: create_anime_ids.iter().map(Uuid::to_string).collect(),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();
            parse_uuid_list(
                "RelinkPages affected_anime_ids",
                &response.affected_anime_ids,
            )
        })
    }

    fn load_anime_version(&self, anime_id: Uuid) -> BoxFuture<'_, Result<Option<i64>, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            // LoadRefreshState reads only metadata + version without stored page response bodies.
            match postgres
                .load_refresh_state(LoadRefreshStateRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    entity_id: anime_id.to_string(),
                })
                .await
            {
                Ok(response) => Ok(Some(response.into_inner().version)),
                // LoadRefreshState skips deleted works, so a work already deleted reads as missing.
                Err(status) if status.code() == Code::NotFound => Ok(None),
                Err(status) => Err(map_grpc_status(status)),
            }
        })
    }

    fn delete_anime(
        &self,
        anime_id: Uuid,
        expected_version: i64,
        merged_into_anime_id: Uuid,
    ) -> BoxFuture<'_, Result<DeleteAnimeAttempt, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            match postgres
                .delete_anime(DeleteAnimeRequest {
                    anime_id: anime_id.to_string(),
                    expected_version,
                    merged_into_anime_id: Some(merged_into_anime_id.to_string()),
                })
                .await
            {
                Ok(_) => Ok(DeleteAnimeAttempt::Deleted),
                Err(status) if status.code() == Code::Aborted => {
                    Ok(DeleteAnimeAttempt::VersionConflict)
                }
                Err(status) => Err(map_grpc_status(status)),
            }
        })
    }
}

/// Builds the `ListDueEntities` request for one page of `request`.
fn build_list_due_entities_request(
    request: DueEntitiesRequest,
) -> Result<ListDueEntitiesRequest, PortError> {
    Ok(ListDueEntitiesRequest {
        entity_type: ProtoEntityType::from(request.entity_type).into(),
        due_before: Some(prost_types::Timestamp::from(request.due_before)),
        on_demand_refresh_age_years: to_proto_count(
            "on_demand_refresh_age_years",
            request.on_demand_refresh_age_years,
        )?,
        page_size: to_proto_count("page_size", request.page_size)?,
        previous_page_cursor: request.previous_page_cursor.map(build_proto_due_cursor),
        merge_version: request.merge_version,
    })
}

/// Converts a [`DueCursor`] into its proto message.
fn build_proto_due_cursor(cursor: DueCursor) -> ProtoDueCursor {
    ProtoDueCursor {
        next_refresh_at: cursor.next_refresh_at.map(prost_types::Timestamp::from),
        entity_id: cursor.entity_id.to_string(),
    }
}

/// Converts a proto timestamp named `field_name` into a [`SystemTime`], refusing a malformed one.
fn parse_proto_timestamp(
    field_name: &str,
    timestamp: prost_types::Timestamp,
) -> Result<SystemTime, PortError> {
    SystemTime::try_from(timestamp).map_err(|err| {
        PortError::non_retryable(format!("{field_name} is not a valid timestamp: {err}"))
            .with_source(err)
    })
}

/// Converts a count setting into the proto's `int32`, refusing a value that does not fit.
fn to_proto_count(field_name: &str, count: u32) -> Result<i32, PortError> {
    i32::try_from(count).map_err(|err| {
        PortError::non_retryable(format!("{field_name} {count} does not fit an int32: {err}"))
            .with_source(err)
    })
}

/// Temporal-client-backed [`WorkflowStarterPort`] starting top-level downstream workflows.
#[derive(Clone)]
pub struct TemporalWorkflowStarter {
    client: Client,
}

impl TemporalWorkflowStarter {
    /// Creates a workflow starter backed by a connected Temporal `client`.
    #[must_use]
    pub fn new(client: Client) -> Self {
        Self { client }
    }
}

impl fmt::Debug for TemporalWorkflowStarter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TemporalWorkflowStarter")
            .field("namespace", &self.client.options().namespace)
            .finish_non_exhaustive()
    }
}

/// Shared metadata attached to every workflow started in one `start_entity_workflows` batch.
struct StartDispatchContext {
    trigger: RefreshTrigger,
    priority_key: Option<NonZeroU32>,
    priority: Priority,
    search_attributes: SearchAttributes,
}

impl StartDispatchContext {
    fn build_start_options(&self, workflow_id: String) -> WorkflowStartOptions {
        self.build_start_options_for_queue(UPDATE_SERVICE_TASK_QUEUE, workflow_id)
    }

    fn build_start_options_for_queue(
        &self,
        task_queue: &str,
        workflow_id: String,
    ) -> WorkflowStartOptions {
        WorkflowStartOptions::new(task_queue, workflow_id)
            .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
            .priority(self.priority.clone())
            .search_attributes(self.search_attributes.clone())
            .build()
    }

    fn build_update_with_start_options(
        &self,
        workflow_id: String,
    ) -> WorkflowUpdateWithStartOptions {
        WorkflowUpdateWithStartOptions::new(
            UPDATE_SERVICE_TASK_QUEUE,
            workflow_id,
            WorkflowIdConflictPolicy::UseExisting,
        )
        .priority(self.priority.clone())
        .search_attributes(self.search_attributes.clone())
        .build()
    }

    fn build_entity_input(&self, entity_id: Uuid) -> RefreshEntityInput {
        RefreshEntityInput {
            entity_id,
            trigger: self.trigger,
            priority: self.priority_key,
            pages_relinked: false,
        }
    }

    fn encode_entity_input(&self, client: &Client, entity_id: Uuid) -> Result<RawValue, PortError> {
        let converter = client.data_converter().payload_converter();
        encode_workflow_input(converter, &self.build_entity_input(entity_id))
            .map_err(|err| PortError::non_retryable(err.to_string()).with_source(err))
    }

    /// Executes one downstream workflow start, signal-with-start, or update-with-start.
    async fn execute(&self, client: &Client, action: WorkflowStartAction) -> Result<(), PortError> {
        match action {
            WorkflowStartAction::Refresh {
                target,
                needs_merge,
            } => {
                self.dispatch_refresh_target(client, target, needs_merge)
                    .await
            }
            WorkflowStartAction::UpdateFetch(fetch_target) => {
                self.dispatch_fetch_target(client, fetch_target).await
            }
            WorkflowStartAction::StartEpisodeTracking(track_input) => {
                let workflow_id = build_track_episode_workflow_id(
                    track_input.anime_id,
                    track_input.episode_number,
                );
                client
                    .start_workflow(
                        TrackEpisodeWorkflow::run,
                        track_input,
                        self.build_start_options_for_queue(
                            EPISODE_TRACKING_TASK_QUEUE,
                            workflow_id,
                        ),
                    )
                    .await
                    .map_err(map_workflow_start_error)?;
                Ok(())
            }
            WorkflowStartAction::RequestPage(requested_page) => {
                let provider = requested_page.page_key.provider();
                client
                    .signal_with_start_workflow(
                        FetchBudgetedPagesWorkflow::run,
                        FetchBudgetedPagesInput::new(provider),
                        FetchBudgetedPagesWorkflow::page_requested,
                        requested_page,
                        build_budgeted_fetch_start_options(provider),
                    )
                    .await
                    .map_err(map_workflow_start_error)?;
                Ok(())
            }
            WorkflowStartAction::StartSynopsis(anime_id) => {
                client
                    .start_workflow(
                        WriteSynopsisWorkflow,
                        SynopsisWorkflowInput {
                            anime_id,
                            trigger: self.trigger,
                            priority: self.priority_key,
                        },
                        self.build_start_options(build_write_synopsis_workflow_id(anime_id)),
                    )
                    .await
                    .map_err(map_workflow_start_error)?;
                Ok(())
            }
        }
    }

    async fn dispatch_refresh_target(
        &self,
        client: &Client,
        target: RefreshTarget,
        needs_merge: bool,
    ) -> Result<(), PortError> {
        let raw_input = self.encode_entity_input(client, target.entity_id)?;
        let options = self.build_start_options(build_refresh_entity_workflow_id(
            target.entity_type,
            target.entity_id,
        ));
        match target.entity_type {
            EntityType::Anime => {
                dispatch_refresh(
                    client,
                    RefreshAnimeWorkflow::run,
                    RefreshAnimeWorkflow::merge_requested,
                    raw_input,
                    needs_merge,
                    options,
                )
                .await
            }
            EntityType::Episode => {
                dispatch_refresh(
                    client,
                    RefreshEpisodeWorkflow::run,
                    RefreshEpisodeWorkflow::merge_requested,
                    raw_input,
                    needs_merge,
                    options,
                )
                .await
            }
            EntityType::Character => {
                dispatch_refresh(
                    client,
                    RefreshCharacterWorkflow::run,
                    RefreshCharacterWorkflow::merge_requested,
                    raw_input,
                    needs_merge,
                    options,
                )
                .await
            }
        }
    }

    async fn dispatch_fetch_target(
        &self,
        client: &Client,
        fetch_target: temporal_workflows::EntityFetchTarget,
    ) -> Result<(), PortError> {
        let raw_input = self.encode_entity_input(client, fetch_target.target.entity_id)?;
        let options = self.build_update_with_start_options(build_refresh_entity_workflow_id(
            fetch_target.target.entity_type,
            fetch_target.target.entity_id,
        ));
        match fetch_target.target.entity_type {
            EntityType::Anime => {
                dispatch_fetch_update(
                    client,
                    RefreshAnimeWorkflow::run,
                    RefreshAnimeWorkflow::fetch_requested,
                    raw_input,
                    fetch_target.fetch,
                    options,
                )
                .await
            }
            EntityType::Episode => {
                dispatch_fetch_update(
                    client,
                    RefreshEpisodeWorkflow::run,
                    RefreshEpisodeWorkflow::fetch_requested,
                    raw_input,
                    fetch_target.fetch,
                    options,
                )
                .await
            }
            EntityType::Character => {
                dispatch_fetch_update(
                    client,
                    RefreshCharacterWorkflow::run,
                    RefreshCharacterWorkflow::fetch_requested,
                    raw_input,
                    fetch_target.fetch,
                    options,
                )
                .await
            }
        }
    }
}

/// Builds the start options of a provider's budgeted fetcher, whose running copy is joined.
///
/// The fetcher outlives whatever started it, so it takes neither a trigger nor a priority from
/// its starter.
pub(crate) fn build_budgeted_fetch_start_options(provider: Provider) -> WorkflowStartOptions {
    WorkflowStartOptions::new(
        UPDATE_SERVICE_TASK_QUEUE,
        build_budgeted_fetch_workflow_id(provider),
    )
    .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
    .build()
}

/// Starts a refresh, or signals `merge_requested` with signal-with-start when `needs_merge`.
///
/// One function serves the work, episode and character refreshes, which differ only in their
/// workflow and signal definitions.
async fn dispatch_refresh<W, S>(
    client: &Client,
    workflow: W,
    merge_signal: S,
    raw_input: RawValue,
    needs_merge: bool,
    options: WorkflowStartOptions,
) -> Result<(), PortError>
where
    W: HasWorkflowDefinition<Input = RawValue>,
    S: SignalDefinition<Workflow = W::Run, Input = ()>,
{
    if needs_merge {
        client
            .signal_with_start_workflow(workflow, raw_input, merge_signal, (), options)
            .await
            .map_err(map_workflow_start_error)?;
    } else {
        client
            .start_workflow(workflow, raw_input, options)
            .await
            .map_err(map_workflow_start_error)?;
    }
    Ok(())
}

/// Sends a `fetch_requested` update-with-start to any entity's refresh workflow.
async fn dispatch_fetch_update<W, U>(
    client: &Client,
    workflow: W,
    fetch_update: U,
    raw_input: RawValue,
    fetch: FetchRequestedUpdate,
    options: WorkflowUpdateWithStartOptions,
) -> Result<(), PortError>
where
    W: HasWorkflowDefinition<Input = RawValue>,
    U: UpdateDefinition<Workflow = W::Run, Input = FetchRequestedUpdate>,
{
    client
        .execute_update_with_start_workflow(workflow, raw_input, fetch_update, fetch, options)
        .await
        .map_err(map_workflow_update_with_start_error)?;
    Ok(())
}

/// One downstream workflow start, signal-with-start, or update-with-start action.
enum WorkflowStartAction {
    /// Starts the target's refresh, or signals `merge_requested` when `needs_merge`.
    Refresh {
        target: RefreshTarget,
        needs_merge: bool,
    },
    UpdateFetch(EntityFetchTarget),
    StartEpisodeTracking(TrackEpisodeInput),
    /// Sends `page_requested` to the fetcher of the page's provider, starting it when none runs.
    RequestPage(BudgetedPage),
    StartSynopsis(Uuid),
}

/// Merges two `fetch_requested` payloads targeting the same entity into one request.
fn merge_fetch_requests(existing: &mut FetchRequestedUpdate, incoming: FetchRequestedUpdate) {
    if existing.providers.is_empty() || incoming.providers.is_empty() {
        existing.providers.clear();
    } else {
        for provider in incoming.providers {
            if !existing.providers.contains(&provider) {
                existing.providers.push(provider);
            }
        }
    }
    existing.max_age = existing.max_age.min(incoming.max_age);
    existing.priority = merge_priority(existing.priority, incoming.priority);
}

/// Deduplicates downstream workflow dispatch actions so conflicting IDs run once.
///
/// Each item reads `<overlap>: <action sent>`.
///
/// - A target in both `refresh_starts` and `merge_requests`: one signal-with-start of
///   `merge_requested`, since a plain start could join a running refresh without the merge.
/// - A target in `refresh_starts` and `fetch_requests`: one update-with-start, which starts
///   the refresh when none runs.
/// - A target in `merge_requests` and `fetch_requests`: both, since a fetch only merges when
///   a page changed.
/// - Repeated fetch requests for one target: one request with the union of providers, the
///   smallest `max_age` and the highest priority.
/// - Repeated episode tracking starts for the same `(anime_id, episode_number)`: one start
///   keeping the earliest `expected_air_at`.
fn build_deduplicated_actions(input: StartEntityWorkflowsInput) -> Vec<WorkflowStartAction> {
    let mut merge_needed_by_target: BTreeMap<RefreshTarget, bool> = BTreeMap::new();
    for target in input.refresh_starts {
        merge_needed_by_target.entry(target).or_insert(false);
    }
    for target in input.merge_requests {
        merge_needed_by_target.insert(target, true);
    }

    let mut entity_fetches: BTreeMap<RefreshTarget, FetchRequestedUpdate> = BTreeMap::new();
    for fetch_target in input.fetch_requests {
        entity_fetches
            .entry(fetch_target.target)
            .and_modify(|existing| merge_fetch_requests(existing, fetch_target.fetch.clone()))
            .or_insert(fetch_target.fetch);
    }

    let mut tracking_starts: BTreeMap<(Uuid, u32), TrackEpisodeInput> = BTreeMap::new();
    for track_input in input.episode_tracking_starts {
        tracking_starts
            .entry((track_input.anime_id, track_input.episode_number))
            .and_modify(|existing| {
                existing.expected_air_at =
                    existing.expected_air_at.min(track_input.expected_air_at);
            })
            .or_insert(track_input);
    }

    let mut actions = Vec::with_capacity(
        merge_needed_by_target.len()
            + entity_fetches.len()
            + tracking_starts.len()
            + input.page_requests.len()
            + usize::from(input.synopsis_anime_id.is_some()),
    );
    for (target, needs_merge) in merge_needed_by_target {
        let is_covered_by_fetch = !needs_merge && entity_fetches.contains_key(&target);
        if !is_covered_by_fetch {
            actions.push(WorkflowStartAction::Refresh {
                target,
                needs_merge,
            });
        }
    }
    for (target, fetch) in entity_fetches {
        actions.push(WorkflowStartAction::UpdateFetch(EntityFetchTarget {
            target,
            fetch,
        }));
    }
    for track_input in tracking_starts.into_values() {
        actions.push(WorkflowStartAction::StartEpisodeTracking(track_input));
    }
    for requested_page in input.page_requests {
        actions.push(WorkflowStartAction::RequestPage(requested_page));
    }
    if let Some(anime_id) = input.synopsis_anime_id {
        actions.push(WorkflowStartAction::StartSynopsis(anime_id));
    }
    actions
}

impl WorkflowStarterPort for TemporalWorkflowStarter {
    fn start_entity_workflows(
        &self,
        input: StartEntityWorkflowsInput,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let client = self.client.clone();
        Box::pin(async move {
            let trigger_key = SearchAttributeKey::keyword(REFRESH_TRIGGER_SEARCH_ATTRIBUTE);
            let dispatch = StartDispatchContext {
                trigger: input.trigger,
                priority_key: input.priority,
                priority: build_priority(input.priority, input.trigger),
                search_attributes: SearchAttributes::new([
                    trigger_key.value_set(input.trigger.as_str().to_owned())
                ]),
            };

            let actions = build_deduplicated_actions(input);
            let dispatched_count = actions.len();
            stream::iter(actions.into_iter().map(Ok))
                .try_for_each_concurrent(MAX_CONCURRENT_WORKFLOW_STARTS, |action| {
                    dispatch.execute(&client, action)
                })
                .await?;

            Ok(dispatched_count)
        })
    }

    fn count_open_bulk_runs(
        &self,
        trigger: RefreshTrigger,
        counted_runs: CountedRuns,
    ) -> BoxFuture<'_, Result<usize, PortError>> {
        let client = self.client.clone();
        Box::pin(async move {
            let open_count = client
                .count_workflows(
                    build_open_bulk_runs_query(trigger, counted_runs),
                    WorkflowCountOptions::default(),
                )
                .await
                .map_err(|err| PortError::retryable(err.to_string()).with_source(err))?
                .count();
            Ok(open_count)
        })
    }
}

// Compile-time check ensuring primary adapters stay Send + Sync across async tasks.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GrpcCatalogueAdapter>();
    assert_send_sync::<TemporalWorkflowStarter>();
};
