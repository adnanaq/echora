//! gRPC service handlers and error mapping for `postgres_service`.

use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::Duration as ChronoDuration;
use echora_domain::{
    EntityType, KeyError, LookupValueError, PageKey, Provider, build_proto_entity_type_choices,
};
use opentelemetry::global;
use opentelemetry::metrics::Gauge;
use postgres_db::{
    ApprovalDecision, DecideApprovalInput, DueCursor, DueEntitiesQuery, EpisodeListEntry,
    FetchOutcome, FieldCorrectionRecord, LoadedSourcePage, PageObservation, PageResponse,
    PageSource, RefreshOutcome, create_anime, decide_approval, delete_anime,
    find_entities_by_pages, list_anime_source_pages, list_due_entities, list_due_pages,
    list_entity_versions, list_requested_merges, list_upcoming_episodes, list_visible_episodes,
    load_anime, load_character, load_episode, load_refresh_state, mark_episode_aired,
    read_episode_airing, read_visible_anime, read_visible_character, read_visible_episode,
    record_page_observation, record_refresh, relink_pages, save_anime, save_character,
    save_episode,
};
use prost::Message as _;
use sqlx::PgPool;
use tonic::{Code, Request, Response, Status};
use tracing::Level;
use url::Url;
use uuid::Uuid;

use crate::anime_links_mapping::{
    build_create_anime_response, build_delete_anime_response, build_find_entities_response,
    build_list_anime_source_pages_response, build_relink_pages_response,
    parse_create_anime_request, parse_delete_anime_request, parse_find_entities_request,
    parse_list_anime_source_pages_request, parse_relink_pages_request,
};
use crate::anime_mapping::{build_save_anime_input, parse_proto_timestamp, to_proto_timestamp};
use crate::character_mapping::build_save_character_input;
use crate::episode_mapping::{build_save_episode_input, to_proto_episode_reference};
use crate::event_encoder::ProtoEventEncoder;
use crate::read_mapping::{build_visible_anime, build_visible_character, build_visible_episode};

pub use echora_protos::{postgres_service_proto, shared_proto};

use postgres_service_proto::v1::postgres_service_server::PostgresService;
use postgres_service_proto::v1::{
    ApprovalDecision as ProtoApprovalDecision, CreateAnimeRequest, CreateAnimeResponse,
    DecideApprovalRequest, DecideApprovalResponse, DeleteAnimeRequest, DeleteAnimeResponse,
    DueCursor as ProtoDueCursor, DueEntity as ProtoDueEntity, DuePage as ProtoDuePage,
    EntityPage as ProtoEntityPage, EntityVersion as ProtoEntityVersion, FindEntitiesByPagesRequest,
    FindEntitiesByPagesResponse, GetAnimeRequest, GetAnimeResponse, GetCharacterRequest,
    GetCharacterResponse, GetEpisodeAiringRequest, GetEpisodeAiringResponse, GetEpisodeRequest,
    GetEpisodeResponse, ListAnimeSourcePagesRequest, ListAnimeSourcePagesResponse,
    ListDueEntitiesRequest, ListDueEntitiesResponse, ListDuePagesRequest, ListDuePagesResponse,
    ListEntityVersionsRequest, ListEntityVersionsResponse, ListEpisodesRequest,
    ListEpisodesResponse, ListRequestedMergesRequest, ListRequestedMergesResponse,
    ListUpcomingEpisodesRequest, ListUpcomingEpisodesResponse, LoadAnimeRequest, LoadAnimeResponse,
    LoadCharacterRequest, LoadCharacterResponse, LoadEpisodeRequest, LoadEpisodeResponse,
    LoadRefreshStateRequest, LoadRefreshStateResponse, MarkEpisodeAiredRequest,
    MarkEpisodeAiredResponse, RecordRefreshRequest, RecordRefreshResponse,
    RefreshOutcome as ProtoRefreshOutcome, RelinkPagesRequest, RelinkPagesResponse,
    SaveAnimeRequest, SaveAnimeResponse, SaveCharacterRequest, SaveCharacterResponse,
    SaveEpisodeRequest, SaveEpisodeResponse, StorePageRequest, StorePageResponse,
    UpcomingEpisode as ProtoUpcomingEpisode,
};
use shared_proto::v1::{
    EntityType as ProtoEntityType, EpisodeListEntry as ProtoEpisodeListEntry,
    FieldCorrection as ProtoFieldCorrection, PageKey as ProtoPageKey,
    PageResponse as ProtoPageResponse, PageSource as ProtoPageSource,
    StoredPage as ProtoStoredPage,
};

/// Maximum gRPC message size (64 MiB) for RPCs carrying raw provider page bodies.
pub const MAX_PAGE_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

/// Message of every `INTERNAL` status that [`map_db_error`] returns.
const INTERNAL_ERROR_MESSAGE: &str = "internal database error";

/// Maps a `postgres_db::Error` into a `tonic::Status` in one place.
///
/// A rule violation is the caller's to fix, so it never maps to `INTERNAL`, which callers retry.
/// - A version conflict is `ABORTED`, so the merge loads, merges and saves again.
/// - A unique violation is `FAILED_PRECONDITION`, since stored rows already hold the key,
///   such as an undeleted episode with the same number.
/// - A foreign-key violation is `INVALID_ARGUMENT`, since the request names a value the
///   lookup tables do not have.
///
/// These statuses keep the error's message, without its backtrace. Every other error is the
/// service's own failure, logged here in full.
/// - Corrupt stored data is `DATA_LOSS`, which callers do not retry, since reading the row again
///   fails the same way. The message names the entity and field, so the row can be repaired.
/// - Anything else is `INTERNAL` with a fixed message, so database details stay on the server.
#[must_use]
pub fn map_db_error(err: &postgres_db::Error) -> Status {
    let code = if err.is_version_conflict() {
        Code::Aborted
    } else if err.is_not_found() {
        Code::NotFound
    } else if err.is_invalid_argument() || err.is_foreign_key_violation() {
        Code::InvalidArgument
    } else if err.is_unique_violation() || err.is_precondition_failed() {
        Code::FailedPrecondition
    } else if err.is_corrupt_data() {
        tracing::event!(
            name: "postgres_service.stored_data.corrupt",
            Level::ERROR,
            error.message = %err,
            "stored data cannot be read: {{error.message}}",
        );
        Code::DataLoss
    } else {
        tracing::event!(
            name: "postgres_service.database.failed",
            Level::ERROR,
            error.message = %err,
            "a database operation failed: {{error.message}}",
        );
        return Status::internal(INTERNAL_ERROR_MESSAGE);
    };
    Status::new(code, err.format_without_backtrace())
}

/// Implements `PostgresService` gRPC RPCs backed by `postgres_db`.
#[derive(Debug)]
pub struct PostgresGrpcService {
    pool: PgPool,
    providers_without_review: HashSet<Provider>,
    max_message_bytes_seen: AtomicU64,
    max_message_gauge: Gauge<u64>,
}

impl PostgresGrpcService {
    /// Creates a service backed by `pool`.
    ///
    /// Missing pages of `providers_without_review` are marked dead without review, once two
    /// "not found" answers a day apart reach the threshold.
    #[must_use]
    pub fn new(pool: PgPool, providers_without_review: HashSet<Provider>) -> Self {
        let meter = global::meter(crate::SERVICE_NAME);
        let max_message_gauge = meter
            .u64_gauge("postgres_service.grpc.max_message_bytes")
            .with_description("Largest encoded gRPC message carrying page bodies, in bytes")
            .build();
        Self {
            pool,
            providers_without_review,
            max_message_bytes_seen: AtomicU64::new(0),
            max_message_gauge,
        }
    }

    /// Records the largest message size this service has handled as a metric.
    fn record_message_size(&self, bytes: u64) {
        let prev = self
            .max_message_bytes_seen
            .fetch_max(bytes, Ordering::Relaxed);
        let max_seen = prev.max(bytes);
        self.max_message_gauge.record(max_seen, &[]);
    }
}

#[tonic::async_trait]
impl PostgresService for PostgresGrpcService {
    /// Stores a fetched page through `StorePage`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for a page the request does not describe correctly, or the
    /// mapped status of a database error.
    async fn store_page(
        &self,
        request: Request<StorePageRequest>,
    ) -> Result<Response<StorePageResponse>, Status> {
        let req = request.into_inner();
        self.record_message_size(req.encoded_len() as u64);

        let page = req
            .page
            .ok_or_else(|| Status::invalid_argument("page must be provided"))?;
        let observation = build_page_observation(page, &self.providers_without_review)?;

        let record_outcome = record_page_observation(&self.pool, observation)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(StorePageResponse {
            has_changed: record_outcome.has_changed,
        }))
    }

    /// Loads a work's merge inputs through `LoadAnime`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid work ID, `NOT_FOUND` for a missing or deleted
    /// work, or the mapped status of a database error.
    async fn load_anime(
        &self,
        request: Request<LoadAnimeRequest>,
    ) -> Result<Response<LoadAnimeResponse>, Status> {
        let anime_id = parse_uuid_arg(&request.into_inner().anime_id, "anime_id")?;

        let outcome = load_anime(&self.pool, anime_id)
            .await
            .map_err(|err| map_db_error(&err))?;

        let source_pages = to_proto_stored_pages(outcome.source_pages);

        let partial_source_pages = outcome
            .partial_source_pages
            .into_iter()
            .map(ProtoPageKey::from)
            .collect();

        let corrections = to_proto_corrections(outcome.corrections);
        let known_episodes = outcome
            .known_episodes
            .into_iter()
            .map(to_proto_episode_reference)
            .collect();

        let response = LoadAnimeResponse {
            version: outcome.version,
            source_pages,
            partial_source_pages,
            corrections,
            known_episodes,
        };
        self.record_message_size(response.encoded_len() as u64);

        Ok(Response::new(response))
    }

    /// Saves a merged work through `SaveAnime`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid request, `ABORTED` for a stale version,
    /// `NOT_FOUND` for a missing work, or the mapped status of a database error.
    async fn save_anime(
        &self,
        request: Request<SaveAnimeRequest>,
    ) -> Result<Response<SaveAnimeResponse>, Status> {
        let traceparent = extract_traceparent(&request);
        let input = build_save_anime_input(request.into_inner(), traceparent)?;

        let outcome = save_anime(&self.pool, &input, &ProtoEventEncoder)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(SaveAnimeResponse {
            has_changed: outcome.has_changed,
            version: outcome.version,
            created_episode_ids: outcome
                .created_episode_ids
                .into_iter()
                .map(|id| id.to_string())
                .collect(),
            updated_episode_ids: outcome
                .updated_episode_ids
                .into_iter()
                .map(|id| id.to_string())
                .collect(),
        }))
    }

    /// Loads an episode's merge inputs through `LoadEpisode`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid episode ID, `NOT_FOUND` for a missing or deleted
    /// episode, or the mapped status of a database error.
    async fn load_episode(
        &self,
        request: Request<LoadEpisodeRequest>,
    ) -> Result<Response<LoadEpisodeResponse>, Status> {
        let episode_id = parse_uuid_arg(&request.into_inner().episode_id, "episode_id")?;

        let outcome = load_episode(&self.pool, episode_id)
            .await
            .map_err(|err| map_db_error(&err))?;

        let response = LoadEpisodeResponse {
            version: outcome.version,
            anime_id: outcome.anime_id.to_string(),
            episode_number: outcome.episode_number,
            source_pages: to_proto_stored_pages(outcome.source_pages),
            corrections: to_proto_corrections(outcome.corrections),
            list_entries: outcome
                .list_entries
                .into_iter()
                .map(to_proto_episode_list_entry)
                .collect(),
        };
        self.record_message_size(response.encoded_len() as u64);

        Ok(Response::new(response))
    }

    /// Saves a merged episode through `SaveEpisode`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid request, `ABORTED` for a stale version,
    /// `NOT_FOUND` for a missing episode, or the mapped status of a database error.
    async fn save_episode(
        &self,
        request: Request<SaveEpisodeRequest>,
    ) -> Result<Response<SaveEpisodeResponse>, Status> {
        let traceparent = extract_traceparent(&request);
        let input = build_save_episode_input(request.into_inner(), traceparent)?;

        let outcome = save_episode(&self.pool, &input, &ProtoEventEncoder)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(SaveEpisodeResponse {
            has_changed: outcome.has_changed,
            version: outcome.version,
        }))
    }

    /// Writes an episode's aired notification once through `MarkEpisodeAired`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid episode ID, `NOT_FOUND` for a missing or deleted
    /// episode, or the mapped status of a database error.
    async fn mark_episode_aired(
        &self,
        request: Request<MarkEpisodeAiredRequest>,
    ) -> Result<Response<MarkEpisodeAiredResponse>, Status> {
        let traceparent = extract_traceparent(&request);
        let episode_id = parse_uuid_arg(&request.into_inner().episode_id, "episode_id")?;

        let outcome = mark_episode_aired(
            &self.pool,
            episode_id,
            traceparent.as_deref(),
            &ProtoEventEncoder,
        )
        .await
        .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(MarkEpisodeAiredResponse {
            has_notified: outcome.has_notified,
        }))
    }

    /// Loads a character's merge inputs through `LoadCharacter`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid character ID, `NOT_FOUND` for a missing or
    /// deleted character, or the mapped status of a database error.
    async fn load_character(
        &self,
        request: Request<LoadCharacterRequest>,
    ) -> Result<Response<LoadCharacterResponse>, Status> {
        let character_id = parse_uuid_arg(&request.into_inner().character_id, "character_id")?;

        let outcome = load_character(&self.pool, character_id)
            .await
            .map_err(|err| map_db_error(&err))?;

        let response = LoadCharacterResponse {
            version: outcome.version,
            source_pages: to_proto_stored_pages(outcome.source_pages),
            corrections: to_proto_corrections(outcome.corrections),
        };
        self.record_message_size(response.encoded_len() as u64);
        Ok(Response::new(response))
    }

    /// Saves a merged character through `SaveCharacter`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid request, `ABORTED` for a stale version,
    /// `NOT_FOUND` for a missing character, or the mapped status of a database error.
    async fn save_character(
        &self,
        request: Request<SaveCharacterRequest>,
    ) -> Result<Response<SaveCharacterResponse>, Status> {
        let traceparent = extract_traceparent(&request);
        let input = build_save_character_input(request.into_inner(), traceparent)?;

        let outcome = save_character(&self.pool, &input, &ProtoEventEncoder)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(SaveCharacterResponse {
            has_changed: outcome.has_changed,
            version: outcome.version,
        }))
    }

    /// Looks up undeleted entity owners and versions for the requested provider pages.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid page key, or the mapped status of a database
    /// error.
    async fn find_entities_by_pages(
        &self,
        request: Request<FindEntitiesByPagesRequest>,
    ) -> Result<Response<FindEntitiesByPagesResponse>, Status> {
        let page_keys = parse_find_entities_request(request.into_inner())?;
        let page_owners = find_entities_by_pages(&self.pool, &page_keys)
            .await
            .map_err(|database_error| map_db_error(&database_error))?;
        Ok(Response::new(build_find_entities_response(page_owners)))
    }

    /// Lists every source page of up to 1,000 undeleted works.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for a malformed work ID or more than 1,000 works, or the
    /// mapped status of a database error.
    async fn list_anime_source_pages(
        &self,
        request: Request<ListAnimeSourcePagesRequest>,
    ) -> Result<Response<ListAnimeSourcePagesResponse>, Status> {
        let anime_ids = parse_list_anime_source_pages_request(request.into_inner())?;
        let source_pages = list_anime_source_pages(&self.pool, &anime_ids)
            .await
            .map_err(|database_error| map_db_error(&database_error))?;
        Ok(Response::new(build_list_anime_source_pages_response(
            source_pages,
        )))
    }

    /// Creates unmerged works with caller-assigned IDs and page links, skipping existing works.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for invalid IDs or page keys, `FAILED_PRECONDITION` when a
    /// source page is already owned by another work, or the mapped status of a database error.
    async fn create_anime(
        &self,
        request: Request<CreateAnimeRequest>,
    ) -> Result<Response<CreateAnimeResponse>, Status> {
        let traceparent = extract_traceparent(&request);
        let new_works = parse_create_anime_request(request.into_inner())?;
        let created_anime_ids = create_anime(
            &self.pool,
            &new_works,
            traceparent.as_deref(),
            &ProtoEventEncoder,
        )
        .await
        .map_err(|database_error| map_db_error(&database_error))?;
        Ok(Response::new(build_create_anime_response(
            created_anime_ids,
        )))
    }

    /// Links or moves provider pages between works and returns affected work IDs to merge again.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for malformed inputs, `NOT_FOUND` for missing works,
    /// `FAILED_PRECONDITION` for ownership or uniqueness conflicts, or the mapped status of a
    /// database error.
    async fn relink_pages(
        &self,
        request: Request<RelinkPagesRequest>,
    ) -> Result<Response<RelinkPagesResponse>, Status> {
        let traceparent = extract_traceparent(&request);
        let parsed_request = parse_relink_pages_request(request.into_inner())?;
        let affected_anime_ids = relink_pages(
            &self.pool,
            &parsed_request.page_moves,
            &parsed_request.page_renames,
            &parsed_request.create_anime_ids,
            traceparent.as_deref(),
            &ProtoEventEncoder,
        )
        .await
        .map_err(|database_error| map_db_error(&database_error))?;
        Ok(Response::new(build_relink_pages_response(
            affected_anime_ids,
        )))
    }

    /// Soft-deletes a work with version checking, cleans its links and edges, and emits `anime.deleted`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for malformed UUIDs or invalid `merged_into_anime_id`,
    /// `NOT_FOUND` when the work does not exist, `ABORTED` on version mismatch,
    /// `FAILED_PRECONDITION` if already deleted with a different merge target, or the mapped
    /// status of a database error.
    async fn delete_anime(
        &self,
        request: Request<DeleteAnimeRequest>,
    ) -> Result<Response<DeleteAnimeResponse>, Status> {
        let traceparent = extract_traceparent(&request);
        let delete_input = parse_delete_anime_request(request.into_inner())?;
        let delete_outcome = delete_anime(
            &self.pool,
            &delete_input,
            traceparent.as_deref(),
            &ProtoEventEncoder,
        )
        .await
        .map_err(|database_error| map_db_error(&database_error))?;
        Ok(Response::new(build_delete_anime_response(delete_outcome)))
    }

    /// Loads where a refresh of an entity starts: its linked pages and stored merge version.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unknown entity type or invalid UUID, `NOT_FOUND`
    /// when the entity does not exist or is deleted, or the mapped status of a database error.
    async fn load_refresh_state(
        &self,
        request: Request<LoadRefreshStateRequest>,
    ) -> Result<Response<LoadRefreshStateResponse>, Status> {
        let req = request.into_inner();
        let entity_type = map_entity_type(req.entity_type, "entity_type")?;
        let entity_id = parse_uuid_arg(&req.entity_id, "entity_id")?;
        let refresh_state = load_refresh_state(&self.pool, entity_type, entity_id)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(LoadRefreshStateResponse {
            pages: refresh_state
                .pages
                .into_iter()
                .map(|page| ProtoEntityPage {
                    page_key: Some(ProtoPageKey::from(page.page_key)),
                    is_partial_source: page.is_partial_source,
                    fetched_at: page.fetched_at.map(to_proto_timestamp),
                    is_dead: page.is_dead,
                    fetch_failed_at: page.fetch_failed_at.map(to_proto_timestamp),
                    fetch_failures: page.fetch_failures,
                    missing_last_at: page.missing_last_at.map(to_proto_timestamp),
                })
                .collect(),
            merge_version: refresh_state.merge_version,
            version: refresh_state.version,
            is_merge_requested: refresh_state.is_merge_requested,
        }))
    }

    /// Records the outcome of an entity refresh and updates `next_refresh_at`.
    ///
    /// Stores `loaded_version` as the entity's `refreshed_version`, and a finished refresh with
    /// `has_nothing_to_merge` clears a merge request the entity still holds at that version.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unknown entity type, invalid UUID, unspecified
    /// outcome, or missing/negative duration; `NOT_FOUND` when the entity is missing; or
    /// the mapped status of a database error.
    async fn record_refresh(
        &self,
        request: Request<RecordRefreshRequest>,
    ) -> Result<Response<RecordRefreshResponse>, Status> {
        let req = request.into_inner();
        let entity_type = map_entity_type(req.entity_type, "entity_type")?;
        let entity_id = parse_uuid_arg(&req.entity_id, "entity_id")?;
        let outcome = map_refresh_outcome(req.outcome)?;
        let refresh_after = parse_proto_duration(req.refresh_after)?;

        record_refresh(
            &self.pool,
            entity_type,
            entity_id,
            outcome,
            refresh_after,
            req.loaded_version,
            req.has_nothing_to_merge,
        )
        .await
        .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(RecordRefreshResponse {}))
    }

    /// Pages through one entity type's entities due for refresh.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unknown entity type, a missing `due_before`, a
    /// `page_size` outside 1 to `MAX_PAGE_SIZE`, an `on_demand_refresh_age_years` out of range,
    /// or an invalid cursor, or the mapped status of a database error.
    async fn list_due_entities(
        &self,
        request: Request<ListDueEntitiesRequest>,
    ) -> Result<Response<ListDueEntitiesResponse>, Status> {
        let req = request.into_inner();
        let entity_type = map_entity_type(req.entity_type, "entity_type")?;
        let query = parse_due_query(&req)?;
        let due = list_due_entities(&self.pool, entity_type, &query)
            .await
            .map_err(|err| map_db_error(&err))?;
        Ok(Response::new(ListDueEntitiesResponse {
            entities: build_due_entities(due),
        }))
    }

    /// Lists episodes of ongoing and upcoming works airing within `window_days` and up to
    /// `retry_days` in the past.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` when `window_days` or `retry_days` is outside
    /// `0..=MAX_WINDOW_DAYS`, or the mapped status of a database error.
    async fn list_upcoming_episodes(
        &self,
        request: Request<ListUpcomingEpisodesRequest>,
    ) -> Result<Response<ListUpcomingEpisodesResponse>, Status> {
        let req = request.into_inner();
        let episodes = list_upcoming_episodes(&self.pool, req.window_days, req.retry_days)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(ListUpcomingEpisodesResponse {
            episodes: episodes
                .into_iter()
                .map(|ep| ProtoUpcomingEpisode {
                    anime_id: ep.anime_id.to_string(),
                    episode_id: ep.episode_id.map(|id| id.to_string()),
                    episode_number: ep.episode_number,
                    expected_air_at: Some(to_proto_timestamp(ep.expected_air_at)),
                })
                .collect(),
        }))
    }

    /// Reads one episode's airing state, its work's hiatus, and its verified refresh time.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` when `anime_id` is not a valid UUID or `episode_number < 0`,
    /// `NOT_FOUND` when the work is deleted or unmerged, or the mapped status of a database error.
    async fn get_episode_airing(
        &self,
        request: Request<GetEpisodeAiringRequest>,
    ) -> Result<Response<GetEpisodeAiringResponse>, Status> {
        let req = request.into_inner();
        let anime_id = parse_uuid_arg(&req.anime_id, "anime_id")?;
        let airing = read_episode_airing(&self.pool, anime_id, req.episode_number)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(GetEpisodeAiringResponse {
            episode_id: airing.episode_id.map(|id| id.to_string()),
            aired_at: airing.aired_at.map(to_proto_timestamp),
            expected_air_at: airing.expected_air_at.map(to_proto_timestamp),
            has_aired_notification: airing.has_aired_notification,
            is_on_hiatus: airing.is_on_hiatus,
            work_refreshed_at: airing.work_refreshed_at.map(to_proto_timestamp),
            has_broadcast_advanced: airing.has_broadcast_advanced,
            checked_at: Some(to_proto_timestamp(airing.checked_at)),
        }))
    }

    /// Lists entities whose `merge_requested_at` timestamp is set.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unknown entity type or a `limit` outside 1 to
    /// `MAX_PAGE_SIZE`, or the mapped status of a database error.
    async fn list_requested_merges(
        &self,
        request: Request<ListRequestedMergesRequest>,
    ) -> Result<Response<ListRequestedMergesResponse>, Status> {
        let req = request.into_inner();
        let entity_type = map_entity_type(req.entity_type, "entity_type")?;
        let ids = list_requested_merges(&self.pool, entity_type, req.limit)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(ListRequestedMergesResponse {
            entity_ids: ids.into_iter().map(|id| id.to_string()).collect(),
        }))
    }

    /// Reads a merged, undeleted work from `anime_visible`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid UUID, `NOT_FOUND` when unmerged, deleted,
    /// or missing, or the mapped status of a database error.
    async fn get_anime(
        &self,
        request: Request<GetAnimeRequest>,
    ) -> Result<Response<GetAnimeResponse>, Status> {
        let anime_id = parse_uuid_arg(&request.into_inner().anime_id, "anime_id")?;
        let record = read_visible_anime(&self.pool, anime_id)
            .await
            .map_err(|err| map_db_error(&err))?;
        Ok(Response::new(GetAnimeResponse {
            visible_anime: Some(build_visible_anime(record)),
        }))
    }

    /// Reads a merged, undeleted episode from `episode_visible`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid UUID, `NOT_FOUND` when unmerged, deleted,
    /// or missing, or the mapped status of a database error.
    async fn get_episode(
        &self,
        request: Request<GetEpisodeRequest>,
    ) -> Result<Response<GetEpisodeResponse>, Status> {
        let episode_id = parse_uuid_arg(&request.into_inner().episode_id, "episode_id")?;
        let record = read_visible_episode(&self.pool, episode_id)
            .await
            .map_err(|err| map_db_error(&err))?;
        Ok(Response::new(GetEpisodeResponse {
            visible_episode: Some(build_visible_episode(record)),
        }))
    }

    /// Lists all merged, undeleted episodes of a work from `episode_visible`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid UUID, or the mapped status of a database error.
    async fn list_episodes(
        &self,
        request: Request<ListEpisodesRequest>,
    ) -> Result<Response<ListEpisodesResponse>, Status> {
        let anime_id = parse_uuid_arg(&request.into_inner().anime_id, "anime_id")?;
        let records = list_visible_episodes(&self.pool, anime_id)
            .await
            .map_err(|err| map_db_error(&err))?;
        Ok(Response::new(ListEpisodesResponse {
            episodes: records.into_iter().map(build_visible_episode).collect(),
        }))
    }

    /// Reads a merged, undeleted character from `character_visible`.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an invalid UUID, `NOT_FOUND` when unmerged, deleted,
    /// or missing, or the mapped status of a database error.
    async fn get_character(
        &self,
        request: Request<GetCharacterRequest>,
    ) -> Result<Response<GetCharacterResponse>, Status> {
        let character_id = parse_uuid_arg(&request.into_inner().character_id, "character_id")?;
        let record = read_visible_character(&self.pool, character_id)
            .await
            .map_err(|err| map_db_error(&err))?;
        Ok(Response::new(GetCharacterResponse {
            visible_character: Some(build_visible_character(record)),
        }))
    }

    /// Pages through visible entity versions for vector comparison.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unknown entity type, a `page_size` outside 1 to
    /// `MAX_PAGE_SIZE`, or an invalid cursor UUID, or the mapped status of a database error.
    async fn list_entity_versions(
        &self,
        request: Request<ListEntityVersionsRequest>,
    ) -> Result<Response<ListEntityVersionsResponse>, Status> {
        let req = request.into_inner();
        let entity_type = map_entity_type(req.entity_type, "entity_type")?;
        let after_id = req
            .after_id
            .as_deref()
            .map(|id| parse_uuid_arg(id, "after_id"))
            .transpose()?;
        let versions = list_entity_versions(&self.pool, entity_type, req.page_size, after_id)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(ListEntityVersionsResponse {
            entities: versions
                .into_iter()
                .map(|entry| ProtoEntityVersion {
                    entity_id: entry.entity_id.to_string(),
                    version: entry.version,
                })
                .collect(),
        }))
    }

    /// Lists one provider's due source pages in due order, for the budgeted fetcher.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unknown provider, a missing or negative
    /// `refresh_after` or a `page_size` outside 1 to `MAX_PAGE_SIZE`, or the mapped status of a
    /// database error.
    async fn list_due_pages(
        &self,
        request: Request<ListDuePagesRequest>,
    ) -> Result<Response<ListDuePagesResponse>, Status> {
        let req = request.into_inner();
        let provider = parse_provider(&req.provider, "provider")?;
        let refresh_after = parse_proto_duration(req.refresh_after)?;
        let pages = list_due_pages(&self.pool, provider, refresh_after, req.page_size)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(ListDuePagesResponse {
            pages: pages
                .into_iter()
                .map(|entry| ProtoDuePage {
                    page_key: Some(ProtoPageKey::from(entry.page_key)),
                    anime_id: entry.anime_id.to_string(),
                })
                .collect(),
        }))
    }

    /// Records a reviewer's decision on an approval request and applies it.
    ///
    /// # Errors
    ///
    /// Returns `INVALID_ARGUMENT` for an unspecified decision or a blank `decided_by`,
    /// `NOT_FOUND` for an unknown request, `FAILED_PRECONDITION` for a request that is not open
    /// or of a kind this method does not decide, or the mapped status of a database error.
    async fn decide_approval(
        &self,
        request: Request<DecideApprovalRequest>,
    ) -> Result<Response<DecideApprovalResponse>, Status> {
        let DecideApprovalRequest {
            approval_request_id,
            decision,
            decided_by,
            decision_message,
        } = request.into_inner();
        let input = DecideApprovalInput {
            approval_request_id,
            decision: map_approval_decision(decision)?,
            decided_by,
            decision_message,
        };
        let outcome = decide_approval(&self.pool, &input)
            .await
            .map_err(|err| map_db_error(&err))?;

        Ok(Response::new(DecideApprovalResponse {
            entity_type: ProtoEntityType::from(outcome.entity_type).into(),
            entity_ids: outcome
                .entity_ids
                .into_iter()
                .map(|entity_id| entity_id.to_string())
                .collect(),
        }))
    }
}

/// Parses the UUID text of the request field `field_name`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` naming the field and the refused text.
pub(crate) fn parse_uuid_arg(uuid_text: &str, field_name: &str) -> Result<Uuid, Status> {
    Uuid::parse_str(uuid_text).map_err(|err| {
        Status::invalid_argument(format!("invalid {field_name} UUID {uuid_text:?}: {err}"))
    })
}

/// Maps a proto `RefreshOutcome` enum value to `postgres_db::RefreshOutcome`.
fn map_refresh_outcome(raw: i32) -> Result<RefreshOutcome, Status> {
    match ProtoRefreshOutcome::try_from(raw) {
        Ok(ProtoRefreshOutcome::Succeeded) => Ok(RefreshOutcome::Succeeded),
        Ok(ProtoRefreshOutcome::PagesFailed) => Ok(RefreshOutcome::PagesFailed),
        Ok(ProtoRefreshOutcome::Failed) => Ok(RefreshOutcome::Failed),
        Ok(ProtoRefreshOutcome::Unspecified) | Err(_) => Err(Status::invalid_argument(
            "outcome must be SUCCEEDED, PAGES_FAILED, or FAILED",
        )),
    }
}

/// Maps a proto `ApprovalDecision` enum value to `postgres_db::ApprovalDecision`.
fn map_approval_decision(raw: i32) -> Result<ApprovalDecision, Status> {
    match ProtoApprovalDecision::try_from(raw) {
        Ok(ProtoApprovalDecision::Approved) => Ok(ApprovalDecision::Approved),
        Ok(ProtoApprovalDecision::Rejected) => Ok(ApprovalDecision::Rejected),
        Ok(ProtoApprovalDecision::Unspecified) | Err(_) => Err(Status::invalid_argument(format!(
            "decision {raw} must be APPROVAL_DECISION_APPROVED (1) or \
             APPROVAL_DECISION_REJECTED (2)"
        ))),
    }
}

/// Converts the optional `refresh_after` duration to a `chrono::Duration`.
///
/// The request value is untrusted, so the conversion never panics. `prost_types` normalizes
/// the seconds and nanoseconds and refuses a negative duration, and `chrono` refuses one
/// longer than it can hold.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when the duration is missing, negative or too long.
fn parse_proto_duration(duration: Option<prost_types::Duration>) -> Result<ChronoDuration, Status> {
    let duration =
        duration.ok_or_else(|| Status::invalid_argument("refresh_after must be provided"))?;
    let std_duration = std::time::Duration::try_from(duration).map_err(|err| {
        Status::invalid_argument(format!("refresh_after must not be negative: {err}"))
    })?;
    ChronoDuration::from_std(std_duration)
        .map_err(|err| Status::invalid_argument(format!("refresh_after is too long: {err}")))
}

/// Parses a `ListDueEntities` request into [`DueEntitiesQuery`].
///
/// `due_before` is required, since it is the sweep's fixed cutoff. A previous page cursor, when
/// present, must name a valid entity ID; its time is unset when that row was due now.
fn parse_due_query(req: &ListDueEntitiesRequest) -> Result<DueEntitiesQuery, Status> {
    let due_before = req
        .due_before
        .ok_or_else(|| Status::invalid_argument("due_before must be provided"))?;
    let due_before = parse_proto_timestamp("due_before", due_before)?;
    let previous_page_cursor = req
        .previous_page_cursor
        .as_ref()
        .map(parse_due_cursor)
        .transpose()?;

    Ok(DueEntitiesQuery {
        due_before,
        on_demand_refresh_age_years: req.on_demand_refresh_age_years,
        page_size: req.page_size,
        previous_page_cursor,
        merge_version: req.merge_version,
    })
}

/// Parses a `DueCursor` into the last row of the previous due page.
fn parse_due_cursor(cursor: &ProtoDueCursor) -> Result<DueCursor, Status> {
    Ok(DueCursor {
        next_refresh_at: cursor
            .next_refresh_at
            .map(|timestamp| {
                parse_proto_timestamp("previous_page_cursor.next_refresh_at", timestamp)
            })
            .transpose()?,
        entity_id: parse_uuid_arg(&cursor.entity_id, "previous_page_cursor.entity_id")?,
    })
}

/// Converts due-entity records into the entities a `ListDueEntities` response holds.
fn build_due_entities(records: Vec<postgres_db::DueEntityRecord>) -> Vec<ProtoDueEntity> {
    records
        .into_iter()
        .map(|entry| ProtoDueEntity {
            entity_id: entry.entity_id.to_string(),
            next_refresh_at: entry.next_refresh_at.map(to_proto_timestamp),
        })
        .collect()
}

/// Reads the W3C `traceparent` header of a request, when it is present as text.
fn extract_traceparent<T>(request: &Request<T>) -> Option<String> {
    request
        .metadata()
        .get(crate::TRACEPARENT_HEADER)
        .and_then(|val| val.to_str().ok())
        .map(str::to_owned)
}

/// Converts loaded pages into proto stored pages.
fn to_proto_stored_pages(pages: Vec<LoadedSourcePage>) -> Vec<ProtoStoredPage> {
    pages
        .into_iter()
        .map(|page| ProtoStoredPage {
            page_key: Some(ProtoPageKey::from(page.page_key)),
            fetched_at: Some(to_proto_timestamp(page.fetched_at)),
            is_dead: page.is_dead,
            responses: page
                .responses
                .into_iter()
                .map(|resp| ProtoPageResponse {
                    request_name: resp.request_name,
                    content_type: resp.content_type,
                    body: resp.body,
                })
                .collect(),
            is_not_found: page.is_not_found,
        })
        .collect()
}

/// Converts loaded corrections into proto field corrections.
fn to_proto_corrections(corrections: Vec<FieldCorrectionRecord>) -> Vec<ProtoFieldCorrection> {
    corrections
        .into_iter()
        .map(|corr| ProtoFieldCorrection {
            field_name: corr.field_name,
            value: Some(prost_types::Any {
                type_url: corr.value_message,
                value: corr.value,
            }),
            approved_by: corr.approved_by,
            approved_at: Some(to_proto_timestamp(corr.approved_at)),
        })
        .collect()
}

/// Converts an episode list entry into its proto message.
pub(crate) fn to_proto_episode_list_entry(entry: EpisodeListEntry) -> ProtoEpisodeListEntry {
    ProtoEpisodeListEntry {
        provider: entry.provider.as_str().to_owned(),
        title: entry.title,
        aired_at: entry.aired_at.map(to_proto_timestamp),
        duration_seconds: entry.duration_seconds,
        is_filler: entry.is_filler,
        is_recap: entry.is_recap,
    }
}

/// Maps the refused value of the request field `field_name` to `INVALID_ARGUMENT`.
///
/// An unspecified entity type means the caller left the field out, so its message says the field
/// must be specified.
fn map_key_error(err: &KeyError, field_name: fmt::Arguments<'_>) -> Status {
    if err.is_unspecified_entity_type() {
        Status::invalid_argument(format!(
            "{field_name} must be specified; expected {}",
            build_proto_entity_type_choices()
        ))
    } else {
        Status::invalid_argument(format!("{field_name}: {err}"))
    }
}

/// Converts the `shared_proto.v1.EntityType` number of the request field `field_name`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value, listing the values that are
/// accepted.
pub(crate) fn map_entity_type(enum_number: i32, field_name: &str) -> Result<EntityType, Status> {
    EntityType::try_from(enum_number)
        .map_err(|err| map_key_error(&err, format_args!("{field_name}")))
}

/// Converts the lookup enum number of the request field `field_name`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value, naming the field and listing
/// the values that are accepted.
pub(crate) fn map_enum_number<E>(enum_number: i32, field_name: &str) -> Result<E, Status>
where
    E: TryFrom<i32, Error = LookupValueError>,
{
    E::try_from(enum_number).map_err(|err| map_lookup_value_error(&err, field_name))
}

/// Maps the refused lookup value of the request field `field_name` to `INVALID_ARGUMENT`.
fn map_lookup_value_error(err: &LookupValueError, field_name: &str) -> Status {
    Status::invalid_argument(format!("{field_name}: {err}"))
}

/// Converts the lookup enum number of a request field that may be left unspecified.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unknown value, as [`map_enum_number`] does.
pub(crate) fn map_optional_enum_number<E>(
    enum_number: i32,
    field_name: &str,
) -> Result<Option<E>, Status>
where
    E: TryFrom<i32, Error = LookupValueError>,
{
    match E::try_from(enum_number) {
        Ok(lookup_value) => Ok(Some(lookup_value)),
        Err(err) if err.is_unspecified() => Ok(None),
        Err(err) => Err(map_lookup_value_error(&err, field_name)),
    }
}

/// Parses a provider name such as `mal` from the request field `field_name`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unknown provider, naming the field and listing the ones that
/// are accepted.
pub(crate) fn parse_provider(provider_name: &str, field_name: &str) -> Result<Provider, Status> {
    provider_name
        .parse()
        .map_err(|err| map_key_error(&err, format_args!("{field_name}")))
}

/// Converts a fetched page from a `StorePage` request into a page observation.
///
/// A fetch reports what the provider answered, so the request decides the outcome this way:
/// - `is_dead` is refused, since only a reviewer's approval, or two "not found" answers a
///   day apart once the provider's review is turned off, may mark a page dead.
/// - `is_not_found` records a "not found" answer, which may not carry responses.
/// - A page with no responses records a failed fetch.
/// - A page with responses records a successful fetch.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when the page key, entity type or fetch time is missing or
/// invalid, when `is_dead` is set, or when a "not found" answer carries responses.
fn build_page_observation(
    page: ProtoStoredPage,
    providers_without_review: &HashSet<Provider>,
) -> Result<PageObservation, Status> {
    let ProtoStoredPage {
        page_key,
        fetched_at,
        is_dead,
        responses,
        is_not_found,
    } = page;
    if is_dead {
        return Err(Status::invalid_argument(
            "page.is_dead cannot be stored from a fetch; a dead page is confirmed by review",
        ));
    }
    let page_key = parse_page_key(
        page_key.ok_or_else(|| Status::invalid_argument("page.page_key must be provided"))?,
        "page.page_key",
    )?;
    let observed_at = parse_proto_timestamp(
        "page.fetched_at",
        fetched_at.ok_or_else(|| Status::invalid_argument("page.fetched_at must be provided"))?,
    )?;

    let outcome = if is_not_found {
        if !responses.is_empty() {
            return Err(Status::invalid_argument(
                "page.is_not_found cannot be combined with responses",
            ));
        }
        FetchOutcome::NotFound {
            require_review: !providers_without_review.contains(&page_key.provider()),
        }
    } else if responses.is_empty() {
        FetchOutcome::Failed
    } else {
        FetchOutcome::Success {
            responses: responses
                .into_iter()
                .map(|response| PageResponse {
                    request_name: response.request_name,
                    content_type: response.content_type,
                    body: response.body,
                })
                .collect(),
        }
    };

    Ok(PageObservation {
        page_key,
        observed_at,
        outcome,
    })
}

/// Converts the proto page key of the request field `field_name` into a validated [`PageKey`].
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unknown provider, an unspecified or unknown entity type,
/// or an address the provider's pattern does not allow. The message for a provider or entity
/// type lists the values that are accepted.
pub(crate) fn parse_page_key(proto_key: ProtoPageKey, field_name: &str) -> Result<PageKey, Status> {
    PageKey::try_from(proto_key).map_err(|err| {
        let refused_part = if err.is_unknown_provider() {
            "provider"
        } else if err.is_invalid_address() {
            "address"
        } else {
            "entity_type"
        };
        map_key_error(&err, format_args!("{field_name}.{refused_part}"))
    })
}

/// Refuses a save whose entity carries an ID other than the request's.
///
/// An entity's ID is assigned once and never changes, and a save writes the request's ID. An
/// empty `body_id` is accepted, since the merge may leave the entity's own ID unset.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when `body_id`, named `field_name`, is set and is not a UUID or
/// differs from `request_id`.
pub(crate) fn validate_body_entity_id(
    field_name: &str,
    body_id: &str,
    request_id: Uuid,
) -> Result<(), Status> {
    if body_id.is_empty() || parse_uuid_arg(body_id, field_name)? == request_id {
        Ok(())
    } else {
        Err(Status::invalid_argument(format!(
            "{field_name} {body_id} differs from the request's ID {request_id}"
        )))
    }
}

/// Validates that a save request carries a positive `merge_version`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when `merge_version` is zero or negative.
pub(crate) fn validate_merge_version(merge_version: i32) -> Result<i32, Status> {
    if merge_version <= 0 {
        return Err(Status::invalid_argument("merge_version must be positive"));
    }
    Ok(merge_version)
}

/// Converts the page URLs of the request field `field_name` into validated [`PageSource`]s.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when a page source has no page key or an invalid one.
pub(crate) fn parse_page_sources(
    proto_page_sources: Vec<ProtoPageSource>,
    field_name: &str,
) -> Result<Vec<PageSource>, Status> {
    let key_field_name = format!("{field_name}.page_key");
    proto_page_sources
        .into_iter()
        .map(|proto_page_source| {
            let proto_key = proto_page_source.page_key.ok_or_else(|| {
                Status::invalid_argument(format!("{key_field_name} must be provided"))
            })?;
            Ok(PageSource {
                page_key: parse_page_key(proto_key, &key_field_name)?,
                source: parse_page_url(&proto_page_source.source)?,
                title: parse_page_title(&proto_page_source.title),
            })
        })
        .collect()
}

/// Reads a page title from its proto text, where an empty text means no title is known.
pub(crate) fn parse_page_title(page_title: &str) -> Option<String> {
    (!page_title.is_empty()).then(|| page_title.to_owned())
}

/// Parses a page URL from its proto text, empty meaning no URL.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when the text is not a URL.
pub(crate) fn parse_page_url(source: &str) -> Result<Option<Url>, Status> {
    if source.is_empty() {
        return Ok(None);
    }
    Url::parse(source).map(Some).map_err(|err| {
        Status::invalid_argument(format!("page source {source:?} is not a URL: {err}"))
    })
}

/// Reads which providers' missing pages are marked dead without review.
///
/// Each provider has the setting `DEAD_PAGE_REVIEW_<PROVIDER>`, such as `DEAD_PAGE_REVIEW_MAL`.
/// Review stays on unless the setting is `0`, `false` or `no`, and it is turned off for a
/// provider once reviews of its dead pages keep being confirmed. `read_setting` returns a
/// setting's value, so the caller decides where settings come from.
pub fn read_providers_without_review(
    read_setting: impl Fn(&str) -> Option<String>,
) -> HashSet<Provider> {
    Provider::ALL
        .into_iter()
        .filter(|provider| {
            let setting_name = format!(
                "DEAD_PAGE_REVIEW_{}",
                provider.as_str().to_ascii_uppercase()
            );
            read_setting(&setting_name).is_some_and(|setting_value| {
                matches!(
                    setting_value.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no"
                )
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use echora_domain::EntityType;
    use echora_protos::events_proto::v1::CatalogueEvent;
    use tracing_test::traced_test;

    use super::*;
    use crate::service::shared_proto::v1::{
        Anime, AnimeStatus, AnimeType, Character, CharacterRole, Ography,
    };

    const WORK_PAGE_ADDRESS: &str = "21";

    fn build_service(pool: PgPool) -> PostgresGrpcService {
        PostgresGrpcService::new(pool, HashSet::new())
    }

    fn build_page_key(entity_type: ProtoEntityType, address: &str) -> ProtoPageKey {
        ProtoPageKey {
            provider: "mal".to_owned(),
            entity_type: entity_type as i32,
            address: address.to_owned(),
        }
    }

    fn build_anime_save_request(anime_id: Uuid, expected_version: i64) -> SaveAnimeRequest {
        SaveAnimeRequest {
            anime_id: anime_id.to_string(),
            expected_version,
            anime: Some(Anime {
                title: "Placeholder Work".to_owned(),
                r#type: AnimeType::Tv as i32,
                status: AnimeStatus::Finished as i32,
                ..Anime::default()
            }),
            merge_version: 1,
            relation_claims: Vec::new(),
            episodes: Vec::new(),
            page_sources: Vec::new(),
        }
    }

    async fn insert_character_with_page(pool: &PgPool, address: &str) -> Uuid {
        let character_id = Uuid::now_v7();
        sqlx::query("INSERT INTO character (id, name) VALUES ($1, 'Monkey D. Luffy')")
            .bind(character_id)
            .execute(pool)
            .await
            .expect("insert placeholder character");
        sqlx::query(
            "INSERT INTO provider_page (provider, entity_type, address)
             VALUES ('mal', 'character', $1) ON CONFLICT DO NOTHING",
        )
        .bind(address)
        .execute(pool)
        .await
        .expect("store the character page");
        sqlx::query(
            "INSERT INTO character_source (character_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'character', $2)",
        )
        .bind(character_id)
        .bind(address)
        .execute(pool)
        .await
        .expect("link the character page");
        character_id
    }

    fn build_character_save_request(character_id: Uuid) -> SaveCharacterRequest {
        SaveCharacterRequest {
            character_id: character_id.to_string(),
            expected_version: 1,
            character: Some(Character {
                name: "Monkey D. Luffy".to_owned(),
                animeography: vec![Ography {
                    title: "One Piece".to_owned(),
                    role: CharacterRole::Main as i32,
                    sources: vec![format!("https://myanimelist.net/anime/{WORK_PAGE_ADDRESS}")],
                }],
                ..Character::default()
            }),
            merge_version: 1,
            page_sources: Vec::new(),
        }
    }

    #[test]
    fn map_db_error_maps_error_kinds_to_expected_grpc_codes() {
        assert_eq!(
            map_db_error(&postgres_db::Error::version_conflict("stale")).code(),
            tonic::Code::Aborted
        );
        assert_eq!(
            map_db_error(&postgres_db::Error::not_found()).code(),
            tonic::Code::NotFound
        );
        assert_eq!(
            map_db_error(&postgres_db::Error::invalid_argument("bad address")).code(),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            map_db_error(&postgres_db::Error::from(sqlx::Error::PoolTimedOut)).code(),
            tonic::Code::Internal
        );
        assert_eq!(
            map_db_error(&postgres_db::Error::corrupt_data("status of anime 1")).code(),
            tonic::Code::DataLoss
        );
    }

    #[traced_test]
    #[test]
    fn map_db_error_corrupt_data_logs_error_and_names_stored_value() {
        let status = map_db_error(&postgres_db::Error::corrupt_data(
            "status \"AIRING\" of anime 1 has no proto value",
        ));

        let expected_message =
            "corrupt stored data: status \"AIRING\" of anime 1 has no proto value";
        assert_eq!(status.message(), expected_message);
        logs_assert(|log_lines: &[&str]| match log_lines {
            [error_line] if error_line.contains("ERROR") && error_line.contains("of anime 1") => {
                Ok(())
            }
            _ => Err(format!(
                "expected one error naming the value, found {log_lines:?}"
            )),
        });
    }

    #[traced_test]
    #[test]
    fn map_db_error_database_failure_logs_error_and_returns_fixed_message() {
        let database_failure = postgres_db::Error::from(sqlx::Error::PoolTimedOut);

        let status = map_db_error(&database_failure);

        assert_eq!(status.code(), tonic::Code::Internal);
        assert_eq!(status.message(), "internal database error");
        logs_assert(|log_lines: &[&str]| {
            let [error_line] = log_lines else {
                return Err(format!("expected one log line, found {log_lines:?}"));
            };
            if error_line.contains("ERROR")
                && error_line.contains(&sqlx::Error::PoolTimedOut.to_string())
            {
                Ok(())
            } else {
                Err(format!("the log line misses the real error: {error_line}"))
            }
        });
    }

    #[traced_test]
    #[test]
    fn map_db_error_caller_mistakes_keep_message_and_log_nothing() {
        for (caller_mistake, expected_message) in [
            (
                postgres_db::Error::version_conflict("stale"),
                "version conflict: stale",
            ),
            (postgres_db::Error::not_found(), "record not found"),
            (
                postgres_db::Error::invalid_argument("bad address"),
                "invalid argument: bad address",
            ),
            (
                postgres_db::Error::foreign_key_violation("unknown provider"),
                "foreign key constraint violation: unknown provider",
            ),
            (
                postgres_db::Error::unique_violation("episode_number_uniq"),
                "unique constraint violation: episode_number_uniq",
            ),
            (
                postgres_db::Error::precondition_failed("page already owned"),
                "precondition failed: page already owned",
            ),
        ] {
            assert_eq!(map_db_error(&caller_mistake).message(), expected_message);
        }
        logs_assert(|log_lines: &[&str]| {
            if log_lines.is_empty() {
                Ok(())
            } else {
                Err(format!("expected no log lines, found {log_lines:?}"))
            }
        });
    }

    #[test]
    fn map_db_error_unique_violation_returns_failed_precondition() {
        let unique_violation = postgres_db::Error::unique_violation(
            "duplicate key value violates episode_number_uniq",
        );

        let status = map_db_error(&unique_violation);

        assert_eq!(status.code(), tonic::Code::FailedPrecondition);
        assert!(status.message().contains("episode_number_uniq"));
    }

    #[test]
    fn map_db_error_foreign_key_violation_returns_invalid_argument() {
        let foreign_key_violation = postgres_db::Error::foreign_key_violation(
            "insert or update on table \"episode_list_entry\" violates foreign key constraint",
        );

        let status = map_db_error(&foreign_key_violation);

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }

    fn build_stored_page(responses: Vec<ProtoPageResponse>) -> ProtoStoredPage {
        ProtoStoredPage {
            page_key: Some(ProtoPageKey {
                provider: "mal".to_owned(),
                entity_type: ProtoEntityType::Anime as i32,
                address: "21".to_owned(),
            }),
            fetched_at: Some(prost_types::Timestamp {
                seconds: 1_700_000_000,
                nanos: 0,
            }),
            is_dead: false,
            responses,
            is_not_found: false,
        }
    }

    fn build_main_response() -> ProtoPageResponse {
        ProtoPageResponse {
            request_name: "main".to_owned(),
            content_type: "application/json".to_owned(),
            body: br#"{"id":21}"#.to_vec(),
        }
    }

    #[test]
    fn build_page_observation_dead_page_returns_invalid_argument() {
        let dead_page = ProtoStoredPage {
            is_dead: true,
            ..build_stored_page(Vec::new())
        };

        let status = (build_page_observation(dead_page, &HashSet::new()))
            .expect_err("a fetch must not mark a page dead");

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
    }

    #[test]
    fn build_page_observation_responses_returns_success() {
        let observation = build_page_observation(
            build_stored_page(vec![build_main_response()]),
            &HashSet::new(),
        )
        .expect("fetched page maps");
        let character_observation = build_page_observation(
            ProtoStoredPage {
                page_key: Some(build_page_key(ProtoEntityType::Character, "40")),
                ..build_stored_page(vec![build_main_response()])
            },
            &HashSet::new(),
        )
        .expect("fetched character page maps");
        assert_eq!(
            character_observation.page_key.entity_type(),
            EntityType::Character
        );

        assert_eq!(observation.page_key.address().as_str(), "21");
        assert_eq!(observation.observed_at.timestamp(), 1_700_000_000);
        assert_eq!(
            observation.outcome,
            FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"id":21}"#.to_vec(),
                }],
            }
        );
    }

    #[test]
    fn build_page_observation_no_responses_returns_failed() {
        let observation = build_page_observation(build_stored_page(Vec::new()), &HashSet::new())
            .expect("failed fetch maps");

        assert_eq!(observation.outcome, FetchOutcome::Failed);
    }

    #[test]
    fn build_page_observation_not_found_returns_reviewed_not_found() {
        let missing_page = ProtoStoredPage {
            is_not_found: true,
            ..build_stored_page(Vec::new())
        };

        let observation =
            build_page_observation(missing_page, &HashSet::new()).expect("not-found answer maps");

        assert_eq!(
            observation.outcome,
            FetchOutcome::NotFound {
                require_review: true
            }
        );
    }

    #[test]
    fn build_page_observation_not_found_without_review_returns_unreviewed_not_found() {
        let missing_page = ProtoStoredPage {
            is_not_found: true,
            ..build_stored_page(Vec::new())
        };
        let providers_without_review = HashSet::from([Provider::Mal]);

        let observation = build_page_observation(missing_page, &providers_without_review)
            .expect("not-found answer maps");

        assert_eq!(
            observation.outcome,
            FetchOutcome::NotFound {
                require_review: false
            }
        );
    }

    #[test]
    fn build_page_observation_incomplete_page_returns_invalid_argument() {
        let mut missing_key = build_stored_page(Vec::new());
        missing_key.page_key = None;
        let mut unspecified_kind = build_stored_page(Vec::new());
        unspecified_kind.page_key = Some(ProtoPageKey {
            provider: "mal".to_owned(),
            entity_type: ProtoEntityType::Unspecified as i32,
            address: "21".to_owned(),
        });
        let mut missing_fetch_time = build_stored_page(Vec::new());
        missing_fetch_time.fetched_at = None;
        let mut negative_nanos = build_stored_page(Vec::new());
        negative_nanos.fetched_at = Some(prost_types::Timestamp {
            seconds: 0,
            nanos: -1,
        });
        let mut unknown_provider = build_stored_page(Vec::new());
        unknown_provider.page_key = Some(ProtoPageKey {
            provider: "not_a_provider".to_owned(),
            entity_type: ProtoEntityType::Anime as i32,
            address: "21".to_owned(),
        });
        let mut invalid_address = build_stored_page(Vec::new());
        invalid_address.page_key = Some(build_page_key(ProtoEntityType::Anime, "not-numeric"));
        let mut out_of_range_time = build_stored_page(Vec::new());
        out_of_range_time.fetched_at = Some(prost_types::Timestamp {
            seconds: i64::MAX,
            nanos: 0,
        });
        let not_found_with_responses = ProtoStoredPage {
            is_not_found: true,
            ..build_stored_page(vec![build_main_response()])
        };

        for incomplete_page in [
            missing_key,
            unspecified_kind,
            missing_fetch_time,
            negative_nanos,
            unknown_provider,
            invalid_address,
            out_of_range_time,
            not_found_with_responses,
        ] {
            let status = (build_page_observation(incomplete_page, &HashSet::new()))
                .expect_err("incomplete page must be refused");
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
        }
    }

    #[test]
    fn build_page_observation_unset_or_unknown_key_value_lists_accepted_values() {
        let refused_message = |entity_type: i32, provider: &str| {
            let mut stored_page = build_stored_page(Vec::new());
            stored_page.page_key = Some(ProtoPageKey {
                provider: provider.to_owned(),
                entity_type,
                address: "21".to_owned(),
            });
            let status = build_page_observation(stored_page, &HashSet::new())
                .expect_err("invalid page key must be refused");
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            status
                .message()
                .lines()
                .next()
                .unwrap_or_default()
                .to_owned()
        };

        assert_eq!(
            refused_message(ProtoEntityType::Unspecified as i32, "mal"),
            "page.page_key.entity_type must be specified; expected ENTITY_TYPE_ANIME (1), \
             ENTITY_TYPE_CHARACTER (2) or ENTITY_TYPE_EPISODE (3)"
        );
        assert_eq!(
            refused_message(99, "mal"),
            "page.page_key.entity_type: unknown EntityType number 99; \
             expected ENTITY_TYPE_ANIME (1), \
             ENTITY_TYPE_CHARACTER (2) or ENTITY_TYPE_EPISODE (3)"
        );
        assert_eq!(
            refused_message(ProtoEntityType::Anime as i32, "myanimelist"),
            "page.page_key.provider: unknown provider \"myanimelist\"; expected mal, anilist, kitsu, \
             anidb, anime_planet, anisearch, animeschedule, syoboi, ann, livechart, simkl or \
             animecountdown"
        );
    }

    #[test]
    fn parse_page_sources_refused_page_key_names_request_field() {
        for field_name in ["page_sources", "episodes.page_sources"] {
            let refused_message = |page_key| {
                let page_source = ProtoPageSource {
                    page_key,
                    ..ProtoPageSource::default()
                };
                let status = parse_page_sources(vec![page_source], field_name)
                    .expect_err("a page source needs a page key with an entity type");
                assert_eq!(status.code(), tonic::Code::InvalidArgument);
                status.message().to_owned()
            };

            assert_eq!(
                refused_message(None),
                format!("{field_name}.page_key must be provided")
            );
            let untyped_message =
                refused_message(Some(build_page_key(ProtoEntityType::Unspecified, "21")));
            assert!(
                untyped_message.starts_with(&format!(
                    "{field_name}.page_key.entity_type must be specified; expected "
                )),
                "{untyped_message}"
            );
        }
    }

    #[test]
    fn parse_page_key_refused_part_names_request_field() {
        for (provider, entity_type, address, expected_start) in [
            (
                "myanimelist",
                ProtoEntityType::Anime as i32,
                "21",
                "page_keys.provider: unknown provider \"myanimelist\"; expected mal, ",
            ),
            (
                "mal",
                99,
                "21",
                "page_keys.entity_type: unknown EntityType number 99; expected ",
            ),
            (
                "mal",
                ProtoEntityType::Anime as i32,
                "cowboy-bebop",
                "page_keys.address: ",
            ),
        ] {
            let proto_key = ProtoPageKey {
                provider: provider.to_owned(),
                entity_type,
                address: address.to_owned(),
            };
            let status = parse_page_key(proto_key, "page_keys").expect_err(expected_start);

            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert!(status.message().starts_with(expected_start), "{status}");
        }
    }

    #[test]
    fn map_entity_type_proto_numbers_return_entity_types() {
        assert_eq!(
            map_entity_type(ProtoEntityType::Anime as i32, "entity_type").ok(),
            Some(EntityType::Anime)
        );
        assert_eq!(
            map_entity_type(ProtoEntityType::Episode as i32, "entity_type").ok(),
            Some(EntityType::Episode)
        );
        assert_eq!(
            map_entity_type(ProtoEntityType::Character as i32, "entity_type").ok(),
            Some(EntityType::Character)
        );
        let accepted_entity_types =
            "ENTITY_TYPE_ANIME (1), ENTITY_TYPE_CHARACTER (2) or ENTITY_TYPE_EPISODE (3)";
        assert_eq!(
            map_entity_type(ProtoEntityType::Unspecified as i32, "entity_type")
                .unwrap_err()
                .message(),
            format!("entity_type must be specified; expected {accepted_entity_types}")
        );
        assert_eq!(
            map_entity_type(99, "entity_type").unwrap_err().message(),
            format!("entity_type: unknown EntityType number 99; expected {accepted_entity_types}")
        );
    }

    #[test]
    fn parse_proto_duration_out_of_range_values_return_invalid_argument() {
        assert_eq!(
            parse_proto_duration(Some(prost_types::Duration {
                seconds: 90,
                nanos: 500_000_000,
            }))
            .unwrap(),
            ChronoDuration::milliseconds(90_500)
        );
        for refresh_after in [
            prost_types::Duration {
                seconds: i64::MAX,
                nanos: 0,
            },
            prost_types::Duration {
                seconds: 1,
                nanos: -1_000_000_001,
            },
            prost_types::Duration {
                seconds: -1,
                nanos: 0,
            },
        ] {
            assert_eq!(
                parse_proto_duration(Some(refresh_after))
                    .expect_err("out-of-range refresh_after")
                    .code(),
                tonic::Code::InvalidArgument,
                "{refresh_after:?}"
            );
        }
    }

    #[test]
    fn parse_page_url_empty_text_gives_none_and_malformed_url_returns_invalid_argument() {
        assert_eq!(parse_page_url("").unwrap(), None);
        assert_eq!(parse_page_title(""), None);
        assert_eq!(parse_page_title("One Piece"), Some("One Piece".to_owned()));
        assert_eq!(
            parse_page_url("https://myanimelist.net/anime/21/One_Piece")
                .unwrap()
                .as_ref()
                .map(Url::as_str),
            Some("https://myanimelist.net/anime/21/One_Piece")
        );
        assert_eq!(
            parse_page_url("not a url").unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    }

    #[test]
    fn map_db_error_maps_precondition_failed_to_failed_precondition() {
        let precondition_status = map_db_error(&postgres_db::Error::precondition_failed(
            "page already owned by another work",
        ));
        assert_eq!(precondition_status.code(), tonic::Code::FailedPrecondition);
        assert!(
            precondition_status
                .message()
                .contains("page already owned by another work")
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn anime_links_end_to_end_grpc_and_nats_outbox_lifecycle(pool: PgPool) {
        use std::net::SocketAddr;

        use event_bus::EventStream;
        use postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
        use postgres_service_proto::v1::postgres_service_server::PostgresServiceServer;
        use shared_proto::v1::{AnimeRelationType, CharacterRole, Ography, RelationClaim};
        use tokio::net::TcpListener;
        use tokio::sync::oneshot;
        use tonic::transport::{Endpoint, Server};

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral gRPC test port");
        let server_addr: SocketAddr = listener.local_addr().expect("read bound address");
        let incoming = tonic::transport::server::TcpIncoming::from(listener);
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        let grpc_service = build_service(pool.clone());
        let server_task = tokio::spawn(async move {
            Server::builder()
                .add_service(PostgresServiceServer::new(grpc_service))
                .serve_with_incoming_shutdown(incoming, async {
                    let _ = shutdown_rx.await;
                })
                .await
                .expect("run test gRPC server");
        });

        let endpoint = format!("http://{server_addr}");
        let channel = Endpoint::from_shared(endpoint)
            .expect("valid gRPC endpoint")
            .connect()
            .await
            .expect("connect gRPC channel");
        let mut client = PostgresServiceClient::new(channel);

        let first_work_id = Uuid::now_v7();
        let second_work_id = Uuid::now_v7();
        let relating_work_id = Uuid::now_v7();
        let moved_page = build_page_key(ProtoEntityType::Anime, "3101");
        let partial_page = build_page_key(ProtoEntityType::Anime, "3102");

        // 1. CreateAnime + idempotent retry.
        let create_response = client
            .create_anime(CreateAnimeRequest {
                new_works: vec![
                    postgres_service_proto::v1::NewAnime {
                        anime_id: first_work_id.to_string(),
                        source_pages: vec![moved_page.clone()],
                        partial_source_pages: vec![partial_page.clone()],
                    },
                    postgres_service_proto::v1::NewAnime {
                        anime_id: second_work_id.to_string(),
                        source_pages: Vec::new(),
                        partial_source_pages: vec![partial_page.clone()],
                    },
                    postgres_service_proto::v1::NewAnime {
                        anime_id: relating_work_id.to_string(),
                        source_pages: Vec::new(),
                        partial_source_pages: Vec::new(),
                    },
                ],
            })
            .await
            .expect("CreateAnime succeeds")
            .into_inner();
        assert_eq!(
            create_response.created_anime_ids,
            vec![
                first_work_id.to_string(),
                second_work_id.to_string(),
                relating_work_id.to_string(),
            ]
        );
        let retry_create = client
            .create_anime(CreateAnimeRequest {
                new_works: vec![postgres_service_proto::v1::NewAnime {
                    anime_id: first_work_id.to_string(),
                    source_pages: vec![moved_page.clone()],
                    partial_source_pages: Vec::new(),
                }],
            })
            .await
            .expect("CreateAnime retry succeeds")
            .into_inner();
        assert_eq!(retry_create.created_anime_ids, Vec::<String>::new());

        // 2. FindEntitiesByPages returns owners, roles, and versions.
        let found_owners = client
            .find_entities_by_pages(FindEntitiesByPagesRequest {
                page_keys: vec![moved_page.clone(), partial_page.clone()],
            })
            .await
            .expect("FindEntitiesByPages succeeds")
            .into_inner()
            .page_owners;
        assert_eq!(found_owners.len(), 3);
        assert!(found_owners.iter().any(|owner| {
            owner.entity_id == first_work_id.to_string()
                && !owner.is_partial_source
                && owner.version == 1
        }));
        assert!(found_owners.iter().any(|owner| {
            owner.entity_id == second_work_id.to_string()
                && owner.is_partial_source
                && owner.version == 1
        }));
        let listed_source_pages = client
            .list_anime_source_pages(ListAnimeSourcePagesRequest {
                anime_ids: vec![first_work_id.to_string()],
            })
            .await
            .expect("ListAnimeSourcePages succeeds")
            .into_inner()
            .source_pages;
        assert!(
            listed_source_pages
                .iter()
                .all(|source_page| { source_page.anime_id == first_work_id.to_string() })
        );
        assert!(
            listed_source_pages
                .iter()
                .any(|source_page| source_page.page_key.as_ref() == Some(&moved_page))
        );
        let malformed_list_status = client
            .list_anime_source_pages(ListAnimeSourcePagesRequest {
                anime_ids: vec!["not-a-uuid".to_owned()],
            })
            .await
            .expect_err("malformed work ID refused");
        assert_eq!(malformed_list_status.code(), tonic::Code::InvalidArgument);
        let too_many_status = client
            .list_anime_source_pages(ListAnimeSourcePagesRequest {
                anime_ids: vec![first_work_id.to_string(); 1_001],
            })
            .await
            .expect_err("more than 1,000 works refused");
        assert_eq!(too_many_status.code(), tonic::Code::InvalidArgument);

        // 3. Save a relating work and a character referencing the moved page.
        let mut relating_save = build_anime_save_request(relating_work_id, 1);
        relating_save.anime = Some(Anime {
            title: "Relating Work".to_owned(),
            r#type: AnimeType::Tv as i32,
            status: AnimeStatus::Finished as i32,
            ..Anime::default()
        });
        relating_save.relation_claims = vec![RelationClaim {
            provider: "mal".to_owned(),
            relation_type: AnimeRelationType::Sequel as i32,
            target_page: Some(build_page_key(ProtoEntityType::Anime, "3101")),
            source: "https://myanimelist.net/anime/3101".to_owned(),
            title: "Target Work".to_owned(),
        }];
        client
            .save_anime(relating_save)
            .await
            .expect("SaveAnime for relating work");

        let character_id = insert_character_with_page(&pool, "3101").await;
        let mut character_save = build_character_save_request(character_id);
        character_save.character = Some(Character {
            name: "E2E Hero".to_owned(),
            animeography: vec![Ography {
                title: "Target Work".to_owned(),
                role: CharacterRole::Main as i32,
                sources: vec!["https://myanimelist.net/anime/3101".to_owned()],
            }],
            ..Character::default()
        });
        client
            .save_character(character_save)
            .await
            .expect("SaveCharacter");

        // 4. RelinkPages moves moved_page from first_work -> second_work.
        let relink_response = client
            .relink_pages(RelinkPagesRequest {
                page_moves: vec![postgres_service_proto::v1::PageMove {
                    page_key: Some(moved_page.clone()),
                    from_anime_id: first_work_id.to_string(),
                    to_anime_id: second_work_id.to_string(),
                    is_partial_source: false,
                }],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            })
            .await
            .expect("RelinkPages succeeds")
            .into_inner();
        assert_eq!(relink_response.affected_anime_ids.len(), 2);
        assert!(
            relink_response
                .affected_anime_ids
                .contains(&first_work_id.to_string())
        );
        assert!(
            relink_response
                .affected_anime_ids
                .contains(&second_work_id.to_string())
        );

        // 5. DeleteAnime removes the emptied work (version bumped to 2 by RelinkPages) and merges into second_work.
        let delete_response = client
            .delete_anime(DeleteAnimeRequest {
                anime_id: first_work_id.to_string(),
                expected_version: 2,
                merged_into_anime_id: Some(second_work_id.to_string()),
            })
            .await
            .expect("DeleteAnime succeeds")
            .into_inner();
        assert!(delete_response.has_changed);
        assert_eq!(delete_response.version, 3);

        let retry_delete = client
            .delete_anime(DeleteAnimeRequest {
                anime_id: first_work_id.to_string(),
                expected_version: 2,
                merged_into_anime_id: Some(second_work_id.to_string()),
            })
            .await
            .expect("DeleteAnime idempotent retry succeeds")
            .into_inner();
        assert!(!retry_delete.has_changed);
        assert_eq!(retry_delete.version, 3);

        assert_eq!(
            client
                .get_anime(GetAnimeRequest {
                    anime_id: first_work_id.to_string(),
                })
                .await
                .expect_err("deleted work not visible")
                .code(),
            tonic::Code::NotFound
        );

        // 6. Relay outbox rows to NATS JetStream and confirm events are published and readable.
        let (jetstream, _stream_guard) =
            crate::test_nats::connect_test_jetstream("postgres-service-e2e").await;
        let start_sequence =
            crate::test_nats::read_next_stream_sequence(&jetstream, EventStream::AnimeEvents).await;

        let relay_meter = global::meter("postgres-service-e2e");
        let outbox_relay =
            crate::outbox_relay::OutboxRelay::new(pool.clone(), jetstream.clone(), &relay_meter);
        let published_count = outbox_relay
            .relay_batch()
            .await
            .expect("relay outbox batch to NATS");
        assert!(published_count >= 5);

        let mut deleted_event_seen = false;
        let mut relating_update_seen = false;
        let mut character_update_seen = false;

        let messages = crate::test_nats::fetch_stream_messages_since(
            &jetstream,
            EventStream::AnimeEvents,
            start_sequence,
            None,
        )
        .await;
        for message in messages {
            if let Ok(event) = CatalogueEvent::decode(message.payload.as_ref()) {
                if message.subject.as_str() == "anime.deleted"
                    && event.entity_id == first_work_id.to_string()
                    && event.version == 3
                {
                    deleted_event_seen = true;
                }
                if message.subject.as_str() == "anime.updated"
                    && event.entity_id == relating_work_id.to_string()
                    && event.version == 3
                {
                    relating_update_seen = true;
                }
                if message.subject.as_str() == "character.updated"
                    && event.entity_id == character_id.to_string()
                    && event.version == 3
                {
                    character_update_seen = true;
                }
            }
        }
        assert!(deleted_event_seen, "anime.deleted published to NATS");
        assert!(relating_update_seen, "anime.updated published to NATS");
        assert!(character_update_seen, "character.updated published to NATS");

        let _ = shutdown_tx.send(());
        server_task
            .await
            .expect("gRPC test server shut down cleanly");
    }
}
