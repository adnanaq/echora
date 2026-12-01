//! gRPC service clients (`64 MiB` + gzip) and Temporal workflow starter adapters.

use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

pub use echora_protos::{enrichment_service_proto, postgres_service_proto, shared_proto};
use enrichment_service_proto::v1::enrichment_service_client::EnrichmentServiceClient;
use enrichment_service_proto::v1::{
    FetchPageRequest, MergeAnimeRequest, MergeCharacterRequest, MergeEpisodeRequest,
};
use futures::future::BoxFuture;
use futures::stream::{self, TryStreamExt as _};
use opentelemetry::global;
use opentelemetry::metrics::Gauge;
use postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
use postgres_service_proto::v1::{
    ListEntityPagesRequest, LoadAnimeRequest, LoadCharacterRequest, LoadEpisodeRequest,
    RecordRefreshRequest, RefreshOutcome as ProtoRefreshOutcome, SaveAnimeRequest,
    SaveCharacterRequest, SaveEpisodeRequest, StorePageRequest,
};
use prost::Message as _;
use serde::{Deserialize, Serialize};
use shared_proto::v1::{EntityType as ProtoEntityType, PageKey as ProtoPageKey, StoredPage};
use temporal_workflows::{
    CatalogueDataPort, CharacterFetchTarget, EntityPageSummary, EntityPages, EntityType,
    MergeAttemptOutcome, MergeEntityOutput, PortError, Provider, REFRESH_TRIGGER_SEARCH_ATTRIBUTE,
    RefreshCharacterWorkflow, RefreshEntityInput, RefreshEpisodeWorkflow, RefreshOutcome,
    RefreshPageKey, RefreshPageOutput, RefreshTrigger, SECONDS_PER_DAY, StartEntityWorkflowsInput,
    UPDATE_SERVICE_TASK_QUEUE, WorkflowStarterPort, build_priority,
    build_refresh_character_workflow_id, build_refresh_episode_workflow_id,
    build_write_synopsis_workflow_id,
};
use temporalio_client::{Client, WorkflowIdConflictPolicy, WorkflowStartOptions};
use temporalio_common::search_attributes::{SearchAttributeKey, SearchAttributes};
use temporalio_common::{HasWorkflowDefinition, Priority, WorkflowDefinition};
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

/// gRPC-backed [`CatalogueDataPort`] talking to `postgres_service` and `enrichment_service`.
#[derive(Clone)]
pub struct GrpcCatalogueAdapter {
    postgres: PostgresServiceClient<Channel>,
    enrichment: EnrichmentServiceClient<Channel>,
    max_message_bytes_seen: Arc<AtomicU64>,
    max_message_gauge: Gauge<u64>,
}

impl GrpcCatalogueAdapter {
    /// Creates an adapter from pre-configured `postgres` and `enrichment` gRPC clients.
    #[must_use]
    pub fn new(
        postgres: PostgresServiceClient<Channel>,
        enrichment: EnrichmentServiceClient<Channel>,
    ) -> Self {
        let meter = global::meter("update-service");
        let max_message_gauge = meter
            .u64_gauge("update_service.grpc.max_message_bytes")
            .with_description("Largest encoded gRPC message carrying page bodies, in bytes")
            .build();
        Self {
            postgres,
            enrichment,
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
}

impl fmt::Debug for GrpcCatalogueAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrpcCatalogueAdapter")
            .field("max_message_bytes_seen", &self.max_message_bytes_seen())
            .finish_non_exhaustive()
    }
}

/// Converts an [`EntityType`] into a proto `EntityType` discriminator.
fn to_proto_entity_type(entity_type: EntityType) -> i32 {
    match entity_type {
        EntityType::Anime => i32::from(ProtoEntityType::Anime),
        EntityType::Character => i32::from(ProtoEntityType::Character),
        EntityType::Episode => i32::from(ProtoEntityType::Episode),
    }
}

/// Converts a `std::time::Duration` into a proto `Duration`, saturating on `i64::MAX` overflow.
fn to_proto_duration(duration: Duration) -> prost_types::Duration {
    prost_types::Duration::try_from(duration).unwrap_or(prost_types::Duration {
        seconds: i64::MAX,
        nanos: 999_999_999,
    })
}

/// Converts a [`RefreshPageKey`] into a proto `PageKey`.
fn to_proto_page_key(key: &RefreshPageKey) -> ProtoPageKey {
    ProtoPageKey {
        provider: key.provider.slug().to_owned(),
        entity_type: to_proto_entity_type(key.entity_type),
        address: key.address.clone(),
    }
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

/// Executes one `LoadAnime` -> `MergeAnime` -> `SaveAnime` attempt.
async fn merge_anime_rpc(
    adapter: &GrpcCatalogueAdapter,
    mut postgres: PostgresServiceClient<Channel>,
    mut enrichment: EnrichmentServiceClient<Channel>,
    anime_id: Uuid,
    merge_version: i32,
) -> Result<MergeAttemptOutcome, PortError> {
    let anime_id_text = anime_id.to_string();
    let loaded = postgres
        .load_anime(LoadAnimeRequest {
            anime_id: anime_id_text.clone(),
        })
        .await
        .map_err(map_grpc_status)?
        .into_inner();
    adapter.record_message_size(loaded.encoded_len());

    let merged = enrichment
        .merge_anime(MergeAnimeRequest {
            anime_id: anime_id_text.clone(),
            source_pages: loaded.source_pages,
            partial_source_pages: loaded.partial_source_pages,
            corrections: loaded.corrections,
            generated_texts: Vec::new(),
            known_episodes: loaded.known_episodes,
        })
        .await
        .map_err(map_grpc_status)?
        .into_inner();
    adapter.record_message_size(merged.encoded_len());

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
    let loaded = postgres
        .load_episode(LoadEpisodeRequest {
            episode_id: episode_id_text.clone(),
        })
        .await
        .map_err(map_grpc_status)?
        .into_inner();
    adapter.record_message_size(loaded.encoded_len());

    let merged = enrichment
        .merge_episode(MergeEpisodeRequest {
            episode_id: episode_id_text.clone(),
            anime_id: loaded.anime_id,
            pages: loaded.pages,
            corrections: loaded.corrections,
            list_entries: loaded.list_entries,
            episode_number: loaded.episode_number,
        })
        .await
        .map_err(map_grpc_status)?
        .into_inner();
    adapter.record_message_size(merged.encoded_len());

    let save_request = SaveEpisodeRequest {
        episode_id: episode_id_text,
        expected_version: loaded.version,
        episode: merged.episode,
        merge_version,
        page_sources: merged.page_sources,
    };
    adapter.record_message_size(save_request.encoded_len());

    map_save_result(postgres.save_episode(save_request).await, |saved| {
        Ok(MergeEntityOutput {
            has_changed: saved.has_changed,
            ..MergeEntityOutput::default()
        })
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
    let loaded = postgres
        .load_character(LoadCharacterRequest {
            character_id: character_id_text.clone(),
        })
        .await
        .map_err(map_grpc_status)?
        .into_inner();
    adapter.record_message_size(loaded.encoded_len());

    let merged = enrichment
        .merge_character(MergeCharacterRequest {
            character_id: character_id_text.clone(),
            pages: loaded.pages,
            corrections: loaded.corrections,
        })
        .await
        .map_err(map_grpc_status)?
        .into_inner();
    adapter.record_message_size(merged.encoded_len());

    let save_request = SaveCharacterRequest {
        character_id: character_id_text,
        expected_version: loaded.version,
        character: merged.character,
        merge_version,
        page_sources: merged.page_sources,
    };
    adapter.record_message_size(save_request.encoded_len());

    map_save_result(postgres.save_character(save_request).await, |saved| {
        Ok(MergeEntityOutput {
            has_changed: saved.has_changed,
            ..MergeEntityOutput::default()
        })
    })
}

/// Converts a proto `PageKey` into a strongly typed [`RefreshPageKey`].
fn from_proto_page_key(key: ProtoPageKey) -> Result<RefreshPageKey, PortError> {
    let provider: Provider = key
        .provider
        .parse()
        .map_err(|err| PortError::non_retryable(format!("{err} in PageKey")))?;
    let entity_type = match ProtoEntityType::try_from(key.entity_type) {
        Ok(ProtoEntityType::Anime) => EntityType::Anime,
        Ok(ProtoEntityType::Character) => EntityType::Character,
        Ok(ProtoEntityType::Episode) => EntityType::Episode,
        Ok(ProtoEntityType::Unspecified) | Err(_) => {
            return Err(PortError::non_retryable(format!(
                "invalid entity_type in PageKey: {}",
                key.entity_type
            )));
        }
    };
    Ok(RefreshPageKey {
        provider,
        entity_type,
        address: key.address,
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
                    entity_type: to_proto_entity_type(entity_type),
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
                        page_key: from_proto_page_key(raw_key)?,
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
        page_key: RefreshPageKey,
        max_age: Duration,
    ) -> BoxFuture<'_, Result<RefreshPageOutput, PortError>> {
        let mut enrichment = self.enrichment.clone();
        let mut postgres = self.postgres.clone();
        let adapter = self.clone();
        Box::pin(async move {
            let proto_key = to_proto_page_key(&page_key);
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
            let has_failed = fetched_page.responses.is_empty() && !fetched_page.is_not_found;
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
            })
        })
    }

    fn record_page_failure(
        &self,
        page_key: RefreshPageKey,
        failed_at: SystemTime,
    ) -> BoxFuture<'_, Result<(), PortError>> {
        let mut postgres = self.postgres.clone();
        Box::pin(async move {
            postgres
                .store_page(StorePageRequest {
                    page: Some(StoredPage {
                        page_key: Some(to_proto_page_key(&page_key)),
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
        let enrichment = self.enrichment.clone();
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
            let outcome = match outcome {
                RefreshOutcome::Succeeded => i32::from(ProtoRefreshOutcome::Succeeded),
                RefreshOutcome::PagesFailed => i32::from(ProtoRefreshOutcome::PagesFailed),
                RefreshOutcome::Failed => i32::from(ProtoRefreshOutcome::Failed),
            };
            let refresh_seconds = refresh_after_days
                .max(1)
                .unsigned_abs()
                .saturating_mul(SECONDS_PER_DAY.unsigned_abs());
            let refresh_after = to_proto_duration(Duration::from_secs(refresh_seconds));
            postgres
                .record_refresh(RecordRefreshRequest {
                    entity_type: to_proto_entity_type(entity_type),
                    entity_id: entity_id.to_string(),
                    outcome,
                    refresh_after: Some(refresh_after),
                })
                .await
                .map_err(map_grpc_status)?;
            Ok(())
        })
    }
}

/// Top-level Temporal workflow starter using `USE_EXISTING` and inherited `RefreshTrigger`.
#[derive(Clone)]
pub struct TemporalWorkflowStarter {
    client: Client,
}

impl TemporalWorkflowStarter {
    /// Creates a starter backed by a connected Temporal `client`.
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

#[derive(Deserialize, Serialize)]
struct SynopsisWorkflowInput {
    anime_id: Uuid,
    trigger: RefreshTrigger,
    priority: Option<NonZeroU32>,
}

/// Typed marker for the external `WriteSynopsisWorkflow` defined in ECHO-115.
struct WriteSynopsisWorkflow;

impl WorkflowDefinition for WriteSynopsisWorkflow {
    type Input = SynopsisWorkflowInput;
    type Output = ();

    fn name(&self) -> &'static str {
        "WriteSynopsisWorkflow"
    }
}

impl HasWorkflowDefinition for WriteSynopsisWorkflow {
    type Run = Self;
}

/// Shared metadata attached to every workflow started in one `start_entity_workflows` batch.
struct StartDispatchContext {
    trigger: RefreshTrigger,
    priority_key: Option<NonZeroU32>,
    priority: Priority,
    search_attributes: SearchAttributes,
}

impl StartDispatchContext {
    fn start_options(&self, workflow_id: String) -> WorkflowStartOptions {
        WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id)
            .id_conflict_policy(WorkflowIdConflictPolicy::UseExisting)
            .priority(self.priority.clone())
            .search_attributes(self.search_attributes.clone())
            .build()
    }

    fn entity_input(&self, entity_id: Uuid) -> RefreshEntityInput {
        RefreshEntityInput {
            entity_id,
            trigger: self.trigger,
            priority: self.priority_key,
            pages_relinked: false,
        }
    }

    /// Executes one downstream workflow start or signal-with-start against Temporal.
    async fn execute(&self, client: &Client, action: WorkflowStartAction) -> Result<(), PortError> {
        match action {
            WorkflowStartAction::StartEpisode(episode_id) => {
                client
                    .start_workflow(
                        RefreshEpisodeWorkflow::run,
                        self.entity_input(episode_id),
                        self.start_options(build_refresh_episode_workflow_id(episode_id)),
                    )
                    .await
                    .map_err(|err| PortError::retryable(err.to_string()).with_source(err))?;
            }
            WorkflowStartAction::SignalMergeEpisode(episode_id) => {
                client
                    .signal_with_start_workflow(
                        RefreshEpisodeWorkflow::run,
                        self.entity_input(episode_id),
                        RefreshEpisodeWorkflow::merge_requested,
                        (),
                        self.start_options(build_refresh_episode_workflow_id(episode_id)),
                    )
                    .await
                    .map_err(|err| PortError::retryable(err.to_string()).with_source(err))?;
            }
            WorkflowStartAction::StartCharacter(character_id) => {
                client
                    .start_workflow(
                        RefreshCharacterWorkflow::run,
                        self.entity_input(character_id),
                        self.start_options(build_refresh_character_workflow_id(character_id)),
                    )
                    .await
                    .map_err(|err| PortError::retryable(err.to_string()).with_source(err))?;
            }
            WorkflowStartAction::SignalFetchCharacter(target) => {
                client
                    .signal_with_start_workflow(
                        RefreshCharacterWorkflow::run,
                        self.entity_input(target.character_id),
                        RefreshCharacterWorkflow::fetch_requested,
                        target.fetch,
                        self.start_options(build_refresh_character_workflow_id(
                            target.character_id,
                        )),
                    )
                    .await
                    .map_err(|err| PortError::retryable(err.to_string()).with_source(err))?;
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
                        self.start_options(build_write_synopsis_workflow_id(anime_id)),
                    )
                    .await
                    .map_err(|err| PortError::retryable(err.to_string()).with_source(err))?;
            }
        }
        Ok(())
    }
}

/// One downstream workflow start or signal-with-start action executed in a bounded batch.
enum WorkflowStartAction {
    StartEpisode(Uuid),
    SignalMergeEpisode(Uuid),
    StartCharacter(Uuid),
    SignalFetchCharacter(CharacterFetchTarget),
    StartSynopsis(Uuid),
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

            let mut actions = Vec::with_capacity(input.target_count());
            actions.extend(
                input
                    .created_episode_ids
                    .into_iter()
                    .map(WorkflowStartAction::StartEpisode),
            );
            actions.extend(
                input
                    .updated_episode_ids
                    .into_iter()
                    .map(WorkflowStartAction::SignalMergeEpisode),
            );
            actions.extend(
                input
                    .character_ids
                    .into_iter()
                    .map(WorkflowStartAction::StartCharacter),
            );
            actions.extend(
                input
                    .character_fetch_requests
                    .into_iter()
                    .map(WorkflowStartAction::SignalFetchCharacter),
            );
            if let Some(anime_id) = input.synopsis_anime_id {
                actions.push(WorkflowStartAction::StartSynopsis(anime_id));
            }

            let started = actions.len();
            stream::iter(actions.into_iter().map(Ok))
                .try_for_each_concurrent(MAX_CONCURRENT_WORKFLOW_STARTS, |action| {
                    dispatch.execute(&client, action)
                })
                .await?;

            Ok(started)
        })
    }
}
