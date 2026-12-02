//! gRPC service clients (`64 MiB` + gzip) and Temporal workflow starter adapters.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use echora_domain::{EntityType, PageKey};
use echora_protos::enrichment_service_proto::v1::enrichment_service_client::EnrichmentServiceClient;
use echora_protos::enrichment_service_proto::v1::{
    FetchPageRequest, MergeAnimeRequest, MergeCharacterRequest, MergeEpisodeRequest,
};
use echora_protos::postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
use echora_protos::postgres_service_proto::v1::{
    ListEntityPagesRequest, LoadAnimeRequest, LoadCharacterRequest, LoadEpisodeRequest,
    RecordRefreshRequest, RefreshOutcome as ProtoRefreshOutcome, SaveAnimeRequest,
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
    CatalogueDataPort, CharacterFetchTarget, EntityPageSummary, EntityPages, FetchRequestedUpdate,
    MergeAttemptOutcome, MergeEntityOutput, PortError, REFRESH_TRIGGER_SEARCH_ATTRIBUTE,
    RefreshCharacterWorkflow, RefreshEntityInput, RefreshEpisodeWorkflow, RefreshOutcome,
    RefreshPageOutput, RefreshTrigger, SECONDS_PER_DAY, StartEntityWorkflowsInput,
    SynopsisWorkflowInput, UPDATE_SERVICE_TASK_QUEUE, WorkflowStarterPort, WriteSynopsisWorkflow,
    build_priority, build_refresh_character_workflow_id, build_refresh_episode_workflow_id,
    build_write_synopsis_workflow_id, encode_workflow_input, merge_priority,
};
use temporalio_client::errors::{
    WorkflowStartError, WorkflowUpdateError, WorkflowUpdateWithStartError,
};
use temporalio_client::{
    Client, NamespacedClient as _, WorkflowIdConflictPolicy, WorkflowStartOptions,
    WorkflowUpdateWithStartOptions,
};
use temporalio_common::Priority;
use temporalio_common::data_converters::RawValue;
use temporalio_common::search_attributes::{SearchAttributeKey, SearchAttributes};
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
/// `RESOURCE_EXHAUSTED`, `FAILED_PRECONDITION`, `UNIMPLEMENTED`) map to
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
    if status.code() == Code::Unavailable
        && status
            .metadata()
            .get(FETCH_ERROR_METADATA_KEY)
            .and_then(|value| value.to_str().ok())
            == Some(FETCH_ERROR_PROVIDER_BLOCKED)
    {
        return PortError::provider_blocked(message).with_source(status);
    }

    match status.code() {
        Code::InvalidArgument
        | Code::NotFound
        | Code::PermissionDenied
        | Code::ResourceExhausted
        | Code::FailedPrecondition
        | Code::Unimplemented => PortError::non_retryable(message).with_source(status),
        Code::Ok
        | Code::Cancelled
        | Code::Unknown
        | Code::DeadlineExceeded
        | Code::AlreadyExists
        | Code::Aborted
        | Code::OutOfRange
        | Code::Internal
        | Code::Unavailable
        | Code::DataLoss
        | Code::Unauthenticated => PortError::retryable(message).with_source(status),
    }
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
        let meter = global::meter("update-service");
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

/// Parses a list of UUID strings returned by `PostgresService`.
fn parse_uuid_list(field_name: &str, raw_ids: Vec<String>) -> Result<Vec<Uuid>, PortError> {
    raw_ids
        .into_iter()
        .map(|raw_id| {
            Uuid::parse_str(&raw_id).map_err(|err| {
                PortError::non_retryable(format!(
                    "invalid UUID in {field_name} ({raw_id:?}): {err}"
                ))
            })
        })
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
                generated_texts: Vec::new(),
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
            created_episode_ids: parse_uuid_list("created_episode_ids", saved.created_episode_ids)?,
            updated_episode_ids: parse_uuid_list("updated_episode_ids", saved.updated_episode_ids)?,
            // TODO(ECHO-115): compare `merged.provider_synopses_hash` against the
            // stored synopsis input hash once `LoadAnimeResponse.generated_texts` lands.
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
                pages: loaded.pages,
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
                pages: loaded.pages,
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
    fn list_entity_pages(
        &self,
        entity_type: EntityType,
        entity_id: Uuid,
    ) -> BoxFuture<'_, Result<EntityPages, PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let response = postgres
                .list_entity_pages(ListEntityPagesRequest {
                    entity_type: ProtoEntityType::from(entity_type).into(),
                    entity_id: entity_id.to_string(),
                })
                .await
                .map_err(map_grpc_status)?
                .into_inner();

            let pages = response
                .pages
                .into_iter()
                .map(|page| {
                    let raw_key = page.page_key.ok_or_else(|| {
                        PortError::non_retryable("ListEntityPages response item missing page_key")
                    })?;
                    Ok(EntityPageSummary {
                        page_key: PageKey::try_from(raw_key)?,
                        is_partial_source: page.is_partial_source,
                        fetched_at_epoch_seconds: page.fetched_at.map(|ts| ts.seconds),
                        is_dead: page.is_dead,
                        fetch_failed_at_epoch_seconds: page.fetch_failed_at.map(|ts| ts.seconds),
                        fetch_failures: page.fetch_failures,
                    })
                })
                .collect::<Result<Vec<_>, PortError>>()?;

            Ok(EntityPages {
                pages,
                entity_merge_version: response.merge_version,
            })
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

    fn record_refresh(
        &self,
        entity_type: EntityType,
        entity_id: Uuid,
        outcome: RefreshOutcome,
        refresh_after_days: i64,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            let proto_outcome = match outcome {
                RefreshOutcome::Succeeded => ProtoRefreshOutcome::Succeeded,
                RefreshOutcome::PagesFailed => ProtoRefreshOutcome::PagesFailed,
                RefreshOutcome::Failed => ProtoRefreshOutcome::Failed,
            };
            let refresh_seconds = refresh_after_days.max(1).saturating_mul(SECONDS_PER_DAY);
            postgres
                .record_refresh(RecordRefreshRequest {
                    entity_type: ProtoEntityType::from(entity_type).into(),
                    entity_id: entity_id.to_string(),
                    outcome: proto_outcome.into(),
                    refresh_after: Some(prost_types::Duration {
                        seconds: refresh_seconds,
                        nanos: 0,
                    }),
                })
                .await
                .map_err(map_grpc_status)?;
            Ok(())
        })
    }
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
        WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id)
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
            WorkflowStartAction::StartEpisode(episode_id) => {
                let raw_input = self.encode_entity_input(client, episode_id)?;
                client
                    .start_workflow(
                        RefreshEpisodeWorkflow::run,
                        raw_input,
                        self.build_start_options(build_refresh_episode_workflow_id(episode_id)),
                    )
                    .await
                    .map_err(map_workflow_start_error)?;
            }
            WorkflowStartAction::SignalMergeEpisode(episode_id) => {
                let raw_input = self.encode_entity_input(client, episode_id)?;
                client
                    .signal_with_start_workflow(
                        RefreshEpisodeWorkflow::run,
                        raw_input,
                        RefreshEpisodeWorkflow::merge_requested,
                        (),
                        self.build_start_options(build_refresh_episode_workflow_id(episode_id)),
                    )
                    .await
                    .map_err(map_workflow_start_error)?;
            }
            WorkflowStartAction::StartCharacter(character_id) => {
                let raw_input = self.encode_entity_input(client, character_id)?;
                client
                    .start_workflow(
                        RefreshCharacterWorkflow::run,
                        raw_input,
                        self.build_start_options(build_refresh_character_workflow_id(character_id)),
                    )
                    .await
                    .map_err(map_workflow_start_error)?;
            }
            WorkflowStartAction::UpdateFetchCharacter(target) => {
                let raw_input = self.encode_entity_input(client, target.character_id)?;
                client
                    .execute_update_with_start_workflow(
                        RefreshCharacterWorkflow::run,
                        raw_input,
                        RefreshCharacterWorkflow::fetch_requested,
                        target.fetch,
                        self.build_update_with_start_options(build_refresh_character_workflow_id(
                            target.character_id,
                        )),
                    )
                    .await
                    .map_err(map_workflow_update_with_start_error)?;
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
            }
        }
        Ok(())
    }
}

/// One downstream workflow start, signal-with-start, or update-with-start action.
enum WorkflowStartAction {
    StartEpisode(Uuid),
    SignalMergeEpisode(Uuid),
    StartCharacter(Uuid),
    UpdateFetchCharacter(CharacterFetchTarget),
    StartSynopsis(Uuid),
}

/// Merges two `fetch_requested` payloads targeting the same character into one request.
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
/// If an episode appears in both `created_episode_ids` and `updated_episode_ids`,
/// `SignalMergeEpisode` wins. If a character appears in both `character_ids` and
/// `character_fetch_requests`, `UpdateFetchCharacter` wins.
fn build_deduplicated_actions(input: StartEntityWorkflowsInput) -> Vec<WorkflowStartAction> {
    let mut episode_needs_merge: BTreeMap<Uuid, bool> = BTreeMap::new();
    for episode_id in input.created_episode_ids {
        episode_needs_merge.entry(episode_id).or_insert(false);
    }
    for episode_id in input.updated_episode_ids {
        episode_needs_merge.insert(episode_id, true);
    }

    let mut character_fetches: BTreeMap<Uuid, FetchRequestedUpdate> = BTreeMap::new();
    for target in input.character_fetch_requests {
        character_fetches
            .entry(target.character_id)
            .and_modify(|existing| merge_fetch_requests(existing, target.fetch.clone()))
            .or_insert(target.fetch);
    }

    let mut plain_characters: BTreeSet<Uuid> = BTreeSet::new();
    for character_id in input.character_ids {
        if !character_fetches.contains_key(&character_id) {
            plain_characters.insert(character_id);
        }
    }

    let mut actions = Vec::with_capacity(
        episode_needs_merge.len()
            + plain_characters.len()
            + character_fetches.len()
            + usize::from(input.synopsis_anime_id.is_some()),
    );
    for (episode_id, needs_merge) in episode_needs_merge {
        if needs_merge {
            actions.push(WorkflowStartAction::SignalMergeEpisode(episode_id));
        } else {
            actions.push(WorkflowStartAction::StartEpisode(episode_id));
        }
    }
    for character_id in plain_characters {
        actions.push(WorkflowStartAction::StartCharacter(character_id));
    }
    for (character_id, fetch) in character_fetches {
        actions.push(WorkflowStartAction::UpdateFetchCharacter(
            CharacterFetchTarget {
                character_id,
                fetch,
            },
        ));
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
}

// Compile-time check ensuring primary adapters stay Send + Sync across async tasks.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GrpcCatalogueAdapter>();
    assert_send_sync::<TemporalWorkflowStarter>();
};
