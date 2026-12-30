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
    use chrono::Utc;
    use std::collections::HashMap;

    use tonic::metadata::MetadataValue;
    use tracing_test::traced_test;

    use echora_domain::{AnimeRelationType, EntityType};

    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    use echora_protos::enrichment_service_proto::v1::MergeAnimeResponse;
    use echora_protos::events_proto::v1::{
        AnimeStatusChangedNotification, CatalogueEvent, EpisodeAiredNotification,
    };

    use crate::service::shared_proto::v1::{
        Anime, AnimeHiatus, AnimeStatus, AnimeType, Character, CharacterRole, Episode,
        EpisodeListEntry, EpisodeReference, Ography,
    };

    const WORK_PAGE_ADDRESS: &str = "21";
    const EPISODE_PAGE_ADDRESS: &str = "21:1";

    fn build_service(pool: PgPool) -> PostgresGrpcService {
        PostgresGrpcService::new(pool, HashSet::new())
    }

    async fn insert_unmerged_anime(pool: &PgPool) -> Uuid {
        let anime_id = Uuid::now_v7();
        sqlx::query("INSERT INTO anime (id) VALUES ($1)")
            .bind(anime_id)
            .execute(pool)
            .await
            .expect("insert placeholder work");
        anime_id
    }

    fn build_page_key(entity_type: ProtoEntityType, address: &str) -> ProtoPageKey {
        ProtoPageKey {
            provider: "mal".to_owned(),
            entity_type: entity_type as i32,
            address: address.to_owned(),
        }
    }

    fn build_store_page_request(page_key: ProtoPageKey) -> Request<StorePageRequest> {
        Request::new(StorePageRequest {
            page: Some(ProtoStoredPage {
                page_key: Some(page_key),
                ..build_stored_page(vec![build_main_response()])
            }),
        })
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

    /// Builds the first save of a work whose sequel is the work on `WORK_PAGE_ADDRESS`.
    fn build_relating_save_request(anime_id: Uuid) -> SaveAnimeRequest {
        let mut relating_save = build_anime_save_request(anime_id, 1);
        relating_save.relation_claims = vec![shared_proto::v1::RelationClaim {
            provider: "mal".to_owned(),
            relation_type: shared_proto::v1::AnimeRelationType::Sequel as i32,
            target_page: Some(build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS)),
            source: format!("https://myanimelist.net/anime/{WORK_PAGE_ADDRESS}"),
            title: "Placeholder Work".to_owned(),
        }];
        relating_save
    }

    fn build_listed_episode(episode_id: Uuid) -> EpisodeReference {
        EpisodeReference {
            episode_id: episode_id.to_string(),
            episode_number: 1,
            title: "Placeholder episode 1".to_owned(),
            page_sources: vec![ProtoPageSource {
                page_key: Some(build_page_key(
                    ProtoEntityType::Episode,
                    EPISODE_PAGE_ADDRESS,
                )),
                source: String::new(),
                title: String::new(),
            }],
            list_entries: vec![EpisodeListEntry {
                provider: "mal".to_owned(),
                title: Some("Placeholder episode 1".to_owned()),
                aired_at: Some(prost_types::Timestamp {
                    seconds: 1_600_000_000,
                    nanos: 0,
                }),
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        }
    }

    async fn create_listed_episode(service: &PostgresGrpcService, pool: &PgPool) -> (Uuid, Uuid) {
        let anime_id = insert_unmerged_anime(pool).await;
        let episode_id = Uuid::now_v7();
        let mut anime_save = build_anime_save_request(anime_id, 1);
        anime_save.episodes = vec![build_listed_episode(episode_id)];
        service
            .save_anime(Request::new(anime_save))
            .await
            .expect("work save creates the episode");
        (anime_id, episode_id)
    }

    fn build_episode_save_request(episode_id: Uuid, aired_seconds: i64) -> SaveEpisodeRequest {
        SaveEpisodeRequest {
            episode_id: episode_id.to_string(),
            expected_version: 1,
            episode: Some(Episode {
                episode_number: 1,
                title: "Placeholder episode 1".to_owned(),
                aired_at: Some(prost_types::Timestamp {
                    seconds: aired_seconds,
                    nanos: 0,
                }),
                ..Episode::default()
            }),
            merge_version: 1,
            page_sources: Vec::new(),
        }
    }

    async fn count_outbox_events(pool: &PgPool, entity_id: Uuid) -> i64 {
        sqlx::query_scalar("SELECT count(*) FROM outbox WHERE entity_id = $1")
            .bind(entity_id)
            .fetch_one(pool)
            .await
            .expect("count the outbox rows")
    }

    /// One outbox row as a save stored it.
    #[derive(Debug, sqlx::FromRow)]
    struct StoredEvent {
        id: Uuid,
        subject: String,
        entity_id: Uuid,
        version: i64,
        payload: Vec<u8>,
        traceparent: Option<String>,
        created_at: chrono::DateTime<Utc>,
    }

    impl StoredEvent {
        /// Builds the transaction time of the save, which its event repeats as `saved_at`.
        fn build_saved_at(&self) -> prost_types::Timestamp {
            prost_types::Timestamp {
                seconds: self.created_at.timestamp(),
                nanos: i32::try_from(self.created_at.timestamp_subsec_nanos())
                    .expect("nanoseconds of one second fit i32"),
            }
        }
    }

    async fn read_stored_events(pool: &PgPool) -> Vec<StoredEvent> {
        sqlx::query_as(
            "SELECT id, subject, entity_id, version, payload, traceparent, created_at
             FROM outbox ORDER BY id",
        )
        .fetch_all(pool)
        .await
        .expect("read the outbox rows")
    }

    /// Compares every stored event with its `(subject, entity ID, version, work ID, trace number)`.
    async fn assert_catalogue_events(
        pool: &PgPool,
        expected_events: &[(&str, Uuid, i64, Option<Uuid>, u8)],
    ) {
        let stored_events = read_stored_events(pool).await;
        let stored_subjects: Vec<&str> = stored_events
            .iter()
            .map(|stored_event| stored_event.subject.as_str())
            .collect();
        let expected_subjects: Vec<&str> = expected_events
            .iter()
            .map(|&(subject, ..)| subject)
            .collect();
        assert_eq!(
            stored_subjects, expected_subjects,
            "events keep their order"
        );
        for (stored_event, &(subject, entity_id, version, anime_id, trace_number)) in
            stored_events.iter().zip(expected_events)
        {
            assert_eq!(stored_event.entity_id, entity_id, "{subject}");
            assert_eq!(stored_event.version, version, "{subject}");
            assert_eq!(
                stored_event.traceparent,
                Some(build_traceparent(trace_number)),
                "{subject}"
            );
            assert_eq!(
                CatalogueEvent::decode(stored_event.payload.as_slice()).expect("decode the event"),
                CatalogueEvent {
                    event_id: stored_event.id.to_string(),
                    saved_at: Some(stored_event.build_saved_at()),
                    entity_id: entity_id.to_string(),
                    version,
                    anime_id: anime_id.map(|id| id.to_string()),
                },
                "{subject}"
            );
        }
    }

    fn build_traceparent(trace_number: u8) -> String {
        format!("00-0af7651916cd43dd8448eb211c80319c-{trace_number:016x}-01")
    }

    fn build_traced_request<T>(message: T, trace_number: u8) -> Request<T> {
        let mut request = Request::new(message);
        request.metadata_mut().insert(
            crate::TRACEPARENT_HEADER,
            MetadataValue::try_from(build_traceparent(trace_number)).expect("ASCII header"),
        );
        request
    }

    async fn insert_correction(pool: &PgPool, table: &str, owner_column: &str, owner_id: Uuid) {
        sqlx::query(sqlx::AssertSqlSafe(format!(
            "INSERT INTO {table} ({owner_column}, field_name, value_message, value, approved_by)
             VALUES ($1, 'title', 'google.protobuf.StringValue', $2, 'reviewer')"
        )))
        .bind(owner_id)
        .bind(b"\x0a\x0bPlaceholder".as_slice())
        .execute(pool)
        .await
        .expect("insert correction");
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

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn store_page_repeated_fetch_reports_change_once(pool: PgPool) {
        let service = build_service(pool);
        let page_key = build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS);

        let first_store = service
            .store_page(build_store_page_request(page_key.clone()))
            .await
            .expect("first store");
        let repeated_store = service
            .store_page(build_store_page_request(page_key))
            .await
            .expect("repeated store");

        assert!(first_store.into_inner().has_changed);
        assert!(!repeated_store.into_inner().has_changed);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn store_page_invalid_page_returns_invalid_argument(pool: PgPool) {
        let service = build_service(pool);
        let repeated_request_name = ProtoStoredPage {
            page_key: Some(build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS)),
            ..build_stored_page(vec![build_main_response(), build_main_response()])
        };

        let missing_status = service
            .store_page(Request::new(StorePageRequest { page: None }))
            .await
            .expect_err("missing page must be refused");
        let repeated_status = service
            .store_page(Request::new(StorePageRequest {
                page: Some(repeated_request_name),
            }))
            .await
            .expect_err("repeated request name must be refused");

        assert_eq!(missing_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(repeated_status.code(), tonic::Code::InvalidArgument);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn decide_approval_returns_changed_entities_and_refuses_repeated_decision(pool: PgPool) {
        let service = build_service(pool.clone());
        let work_page = build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS);
        let anime_id = Uuid::now_v7().to_string();
        service
            .create_anime(Request::new(CreateAnimeRequest {
                new_works: vec![postgres_service_proto::v1::NewAnime {
                    anime_id: anime_id.clone(),
                    source_pages: vec![work_page.clone()],
                    partial_source_pages: Vec::new(),
                }],
            }))
            .await
            .expect("create the work");
        for days_ago in [3, 1] {
            service
                .store_page(Request::new(StorePageRequest {
                    page: Some(ProtoStoredPage {
                        page_key: Some(work_page.clone()),
                        fetched_at: Some(to_proto_timestamp(
                            Utc::now() - ChronoDuration::days(days_ago),
                        )),
                        is_not_found: true,
                        ..build_stored_page(Vec::new())
                    }),
                }))
                .await
                .expect("store the not-found answer");
        }
        let approval_request_id: i64 = sqlx::query_scalar("SELECT id FROM approval_request")
            .fetch_one(&pool)
            .await
            .expect("read the opened request");
        let build_request = |decision: i32| {
            Request::new(DecideApprovalRequest {
                approval_request_id,
                decision,
                decided_by: "reviewer".to_owned(),
                decision_message: Some("removed by MAL".to_owned()),
            })
        };

        for unusable_decision in [ProtoApprovalDecision::Unspecified as i32, 99] {
            let status = service
                .decide_approval(build_request(unusable_decision))
                .await
                .expect_err("a decision must be given");
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert!(status.message().contains(&unusable_decision.to_string()));
        }
        let approved = service
            .decide_approval(build_request(ProtoApprovalDecision::Approved as i32))
            .await
            .expect("approve the request")
            .into_inner();
        let repeated_status = service
            .decide_approval(build_request(ProtoApprovalDecision::Rejected as i32))
            .await
            .expect_err("a decided request is refused");

        assert_eq!(
            approved,
            DecideApprovalResponse {
                entity_type: ProtoEntityType::Anime as i32,
                entity_ids: vec![anime_id],
            }
        );
        assert_eq!(repeated_status.code(), tonic::Code::FailedPrecondition);
        let stored_decision: (String, String, String) = sqlx::query_as(
            "SELECT status, decided_by, decision_message FROM approval_request WHERE id = $1",
        )
        .bind(approval_request_id)
        .fetch_one(&pool)
        .await
        .expect("read the decided request");
        assert_eq!(
            stored_decision,
            (
                "approved".to_owned(),
                "reviewer".to_owned(),
                "removed by MAL".to_owned()
            )
        );
    }

    #[test]
    fn proto_page_key_from_keeps_every_entity_type() {
        for (entity_type, proto_entity_type, address) in [
            (EntityType::Anime, ProtoEntityType::Anime, "40"),
            (EntityType::Episode, ProtoEntityType::Episode, "40:1"),
            (EntityType::Character, ProtoEntityType::Character, "40"),
        ] {
            let page_key =
                PageKey::new(Provider::Mal, entity_type, address).expect("valid page key");

            let proto_page_key = ProtoPageKey::from(&page_key);

            assert_eq!(proto_page_key, build_page_key(proto_entity_type, address));
        }
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_changed_list_entry_returns_updated_episode(pool: PgPool) {
        let service = build_service(pool.clone());
        let (anime_id, episode_id) = create_listed_episode(&service, &pool).await;
        let mut changed_episode = build_listed_episode(episode_id);
        changed_episode.list_entries[0].duration_seconds = Some(1500);
        let mut anime_save = build_anime_save_request(anime_id, 2);
        anime_save.episodes = vec![changed_episode];

        let save_response = service
            .save_anime(Request::new(anime_save))
            .await
            .expect("work save updates the episode")
            .into_inner();

        assert_eq!(save_response.created_episode_ids, Vec::<String>::new());
        assert_eq!(
            save_response.updated_episode_ids,
            vec![episode_id.to_string()]
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn load_anime_invalid_or_missing_anime_returns_error_status(pool: PgPool) {
        let service = build_service(pool);

        let invalid_status = service
            .load_anime(Request::new(LoadAnimeRequest {
                anime_id: "not-a-uuid".to_owned(),
            }))
            .await
            .expect_err("invalid ID must be refused");
        let missing_status = service
            .load_anime(Request::new(LoadAnimeRequest {
                anime_id: Uuid::now_v7().to_string(),
            }))
            .await
            .expect_err("missing work must be refused");

        assert_eq!(invalid_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(missing_status.code(), tonic::Code::NotFound);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn read_rpcs_unreadable_stored_value_returns_data_loss_naming_entity(pool: PgPool) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        let episode_id = Uuid::now_v7();
        let mut anime_save = build_anime_save_request(anime_id, 1);
        anime_save.episodes = vec![build_listed_episode(episode_id)];
        service
            .save_anime(Request::new(anime_save))
            .await
            .expect("save the work");
        let character_id = insert_character_with_page(&pool, "40").await;
        service
            .save_character(Request::new(build_character_save_request(character_id)))
            .await
            .expect("save the character");
        service
            .save_episode(Request::new(build_episode_save_request(
                episode_id,
                1_600_000_000,
            )))
            .await
            .expect("save the episode");
        for damage in [
            "INSERT INTO anime_status VALUES ('AIRING')",
            "UPDATE anime SET status = 'AIRING'",
            "INSERT INTO character_role (value, rank) VALUES ('HERO', 99)",
            "UPDATE character_animeography SET role = 'HERO'",
            "INSERT INTO provider_page (provider, entity_type, address)
             VALUES ('mal', 'character', '40') ON CONFLICT DO NOTHING",
            "INSERT INTO episode_character
                 (episode_id, character_page_provider, character_page_address, role)
             SELECT id, 'mal', '40', 'HERO' FROM episode",
            "UPDATE provider_page SET source = 'not a url' WHERE entity_type = 'episode'",
        ] {
            sqlx::query(damage)
                .execute(&pool)
                .await
                .expect("damage the stored values");
        }

        let anime_id_text = anime_id.to_string();
        let episode_field = format!("character role of episode {episode_id}");
        let refused_reads = [
            (
                service
                    .get_anime(Request::new(GetAnimeRequest {
                        anime_id: anime_id_text.clone(),
                    }))
                    .await
                    .err(),
                format!("anime {anime_id}: unknown anime_status \"AIRING\"; expected FINISHED, "),
            ),
            (
                service
                    .get_episode(Request::new(GetEpisodeRequest {
                        episode_id: episode_id.to_string(),
                    }))
                    .await
                    .err(),
                episode_field.clone(),
            ),
            (
                service
                    .list_episodes(Request::new(ListEpisodesRequest {
                        anime_id: anime_id_text.clone(),
                    }))
                    .await
                    .err(),
                episode_field,
            ),
            (
                service
                    .get_character(Request::new(GetCharacterRequest {
                        character_id: character_id.to_string(),
                    }))
                    .await
                    .err(),
                format!("character role of character {character_id}"),
            ),
            (
                service
                    .load_anime(Request::new(LoadAnimeRequest {
                        anime_id: anime_id_text,
                    }))
                    .await
                    .err(),
                format!("of page mal:episode:{EPISODE_PAGE_ADDRESS}"),
            ),
        ];
        for (refused_status, expected_field) in refused_reads {
            let status = refused_status.expect("the stored value is unreadable");
            assert_eq!(status.code(), tonic::Code::DataLoss, "{status}");
            assert!(status.message().starts_with("corrupt stored data: "));
            assert!(status.message().contains(&expected_field), "{status}");
        }
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn typed_query_rpcs_unknown_provider_returns_data_loss_without_driver_text(pool: PgPool) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        for statement in [
            "INSERT INTO provider VALUES ('crunchyroll')",
            "INSERT INTO provider_page (provider, entity_type, address)
             VALUES ('crunchyroll', 'anime', '21')",
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             SELECT id, 'crunchyroll', 'anime', '21' FROM anime",
        ] {
            sqlx::query(statement)
                .execute(&pool)
                .await
                .expect("link a page of a provider the code does not know");
        }
        let provider_reason = "crunchyroll"
            .parse::<Provider>()
            .expect_err("unknown provider");

        let refresh_status = service
            .load_refresh_state(Request::new(LoadRefreshStateRequest {
                entity_type: ProtoEntityType::Anime as i32,
                entity_id: anime_id.to_string(),
            }))
            .await
            .expect_err("the stored provider is unknown");
        let listed_status = service
            .list_anime_source_pages(Request::new(ListAnimeSourcePagesRequest {
                anime_ids: vec![anime_id.to_string()],
            }))
            .await
            .expect_err("the stored provider is unknown");

        for (status, stored_value) in [
            (
                refresh_status,
                format!("provider or entity type of a page of anime {anime_id}"),
            ),
            (listed_status, format!("source page of anime {anime_id}")),
        ] {
            assert_eq!(status.code(), tonic::Code::DataLoss, "{status}");
            assert_eq!(
                status.message(),
                format!("corrupt stored data: {stored_value}: {provider_reason}")
            );
        }
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn load_anime_returns_pages_corrections_and_known_episodes(pool: PgPool) {
        let service = build_service(pool.clone());
        let (anime_id, episode_id) = create_listed_episode(&service, &pool).await;
        service
            .store_page(build_store_page_request(build_page_key(
                ProtoEntityType::Anime,
                WORK_PAGE_ADDRESS,
            )))
            .await
            .expect("store the work page");
        sqlx::query(
            "INSERT INTO provider_page (provider, entity_type, address) VALUES ('anilist', 'anime', '5')",
        )
        .execute(&pool)
        .await
        .expect("insert partial page");
        sqlx::query(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', $2)",
        )
        .bind(anime_id)
        .bind(WORK_PAGE_ADDRESS)
        .execute(&pool)
        .await
        .expect("link the source page");
        sqlx::query(
            "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'anilist', 'anime', '5')",
        )
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("link the partial source page");
        insert_correction(&pool, "anime_field_correction", "anime_id", anime_id).await;

        let loaded_anime = service
            .load_anime(Request::new(LoadAnimeRequest {
                anime_id: anime_id.to_string(),
            }))
            .await
            .expect("load the work")
            .into_inner();

        assert_eq!(loaded_anime.version, 2);
        assert_eq!(loaded_anime.source_pages.len(), 1);
        assert_eq!(
            loaded_anime.source_pages[0].responses[0].request_name,
            "main"
        );
        assert_eq!(
            loaded_anime.partial_source_pages,
            vec![ProtoPageKey {
                provider: "anilist".to_owned(),
                entity_type: ProtoEntityType::Anime as i32,
                address: "5".to_owned(),
            }]
        );
        assert_eq!(loaded_anime.corrections[0].field_name, "title");
        assert_eq!(
            loaded_anime.known_episodes,
            vec![build_listed_episode(episode_id)]
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_invalid_requests_return_error_status(pool: PgPool) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        let mut missing_anime = build_anime_save_request(anime_id, 1);
        missing_anime.anime = None;

        let missing_status = service
            .save_anime(Request::new(missing_anime))
            .await
            .expect_err("missing work payload must be refused");
        let stale_status = service
            .save_anime(Request::new(build_anime_save_request(anime_id, 7)))
            .await
            .expect_err("stale version must be refused");
        let mut related_anime_set = build_anime_save_request(anime_id, 1);
        if let Some(anime) = related_anime_set.anime.as_mut() {
            anime.related_anime = std::collections::BTreeMap::from([(
                "SEQUEL".to_owned(),
                shared_proto::v1::RelatedAnimeList::default(),
            )]);
        }
        let related_anime_status = service
            .save_anime(Request::new(related_anime_set))
            .await
            .expect_err("related_anime is built by the read, not saved");

        assert_eq!(missing_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(stale_status.code(), tonic::Code::Aborted);
        assert_eq!(related_anime_status.code(), tonic::Code::InvalidArgument);
        assert!(
            related_anime_status
                .message()
                .contains("send each provider's related links as relation_claims"),
            "{related_anime_status:?}"
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_relation_claims_store_target_page_url_and_title(pool: PgPool) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        let mut save_request = build_anime_save_request(anime_id, 1);
        save_request.relation_claims = vec![
            shared_proto::v1::RelationClaim {
                provider: "mal".to_owned(),
                relation_type: shared_proto::v1::AnimeRelationType::Sequel as i32,
                target_page: Some(build_page_key(ProtoEntityType::Anime, "3201")),
                source: "https://myanimelist.net/anime/3201/Sequel".to_owned(),
                title: "Sequel Work".to_owned(),
            },
            shared_proto::v1::RelationClaim {
                provider: "mal".to_owned(),
                relation_type: shared_proto::v1::AnimeRelationType::Other as i32,
                target_page: Some(build_page_key(ProtoEntityType::Anime, "3202")),
                source: String::new(),
                title: String::new(),
            },
        ];

        service
            .save_anime(Request::new(save_request))
            .await
            .expect("save the work with its relation claims");

        let stored_pages: Vec<(String, Option<String>, Option<String>)> = sqlx::query_as(
            "SELECT address, source, title FROM provider_page
             WHERE provider = 'mal' AND entity_type = 'anime' AND address IN ('3201', '3202')
             ORDER BY address",
        )
        .fetch_all(&pool)
        .await
        .expect("read the target pages");
        assert_eq!(
            stored_pages,
            vec![(
                "3201".to_owned(),
                Some("https://myanimelist.net/anime/3201/Sequel".to_owned()),
                Some("Sequel Work".to_owned())
            )],
            "a page named with neither URL nor title gets no page row"
        );
        let stored_relations: Vec<(String, String, String)> = sqlx::query_as(
            "SELECT provider, relation_type, to_page_address FROM anime_related_anime
             WHERE from_anime_id = $1 ORDER BY to_page_address",
        )
        .bind(anime_id)
        .fetch_all(&pool)
        .await
        .expect("read the stored relations");
        assert_eq!(
            stored_relations,
            vec![
                ("mal".to_owned(), "SEQUEL".to_owned(), "3201".to_owned()),
                ("mal".to_owned(), "OTHER".to_owned(), "3202".to_owned()),
            ]
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_invalid_address_skips_related_link_and_refuses_own_page(pool: PgPool) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        let build_schedule_page = |address: &str| ProtoPageKey {
            provider: "animeschedule".to_owned(),
            entity_type: ProtoEntityType::Anime as i32,
            address: address.to_owned(),
        };
        let mut save_request = build_anime_save_request(anime_id, 1);
        save_request.relation_claims = ["free%e2%80%93the-final-stroke", "free-the-final-stroke"]
            .map(|address| shared_proto::v1::RelationClaim {
                provider: "animeschedule".to_owned(),
                relation_type: shared_proto::v1::AnimeRelationType::Sequel as i32,
                target_page: Some(build_schedule_page(address)),
                source: format!("https://animeschedule.net/anime/{address}"),
                title: "Free! the Final Stroke".to_owned(),
            })
            .to_vec();
        let mut own_page_request = save_request.clone();
        own_page_request.page_sources = vec![ProtoPageSource {
            page_key: Some(build_schedule_page("free%e2%80%93eternal-summer")),
            source: String::new(),
            title: String::new(),
        }];

        let own_page_status = service
            .save_anime(Request::new(own_page_request))
            .await
            .expect_err("a work's own page must have a valid address");
        assert_eq!(own_page_status.code(), tonic::Code::InvalidArgument);
        assert!(
            own_page_status
                .message()
                .contains("free%e2%80%93eternal-summer"),
            "{own_page_status:?}"
        );

        let saved_version = service
            .save_anime(Request::new(save_request.clone()))
            .await
            .expect("a mistyped related link does not stop the save")
            .into_inner()
            .version;
        let stored_addresses: Vec<String> = sqlx::query_scalar(
            "SELECT to_page_address FROM anime_related_anime WHERE from_anime_id = $1",
        )
        .bind(anime_id)
        .fetch_all(&pool)
        .await
        .expect("read the stored relations");
        assert_eq!(stored_addresses, ["free-the-final-stroke"]);
        let mut corrected_request = save_request;
        corrected_request.expected_version = saved_version;
        corrected_request.relation_claims.remove(0);
        let corrected_outcome = service
            .save_anime(Request::new(corrected_request))
            .await
            .expect("save the work without the mistyped link")
            .into_inner();
        assert!(
            !corrected_outcome.has_changed,
            "a link the save leaves out is not part of the record hash"
        );
        let has_mistyped_page: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM provider_page WHERE strpos(address, '%') > 0)",
        )
        .fetch_one(&pool)
        .await
        .expect("look for a mistyped page");
        assert!(!has_mistyped_page);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn load_episode_returns_pages_list_entries_and_corrections(pool: PgPool) {
        let service = build_service(pool.clone());
        let (anime_id, episode_id) = create_listed_episode(&service, &pool).await;
        service
            .store_page(build_store_page_request(build_page_key(
                ProtoEntityType::Episode,
                EPISODE_PAGE_ADDRESS,
            )))
            .await
            .expect("store the episode page");
        insert_correction(&pool, "episode_field_correction", "episode_id", episode_id).await;

        let loaded_episode = service
            .load_episode(Request::new(LoadEpisodeRequest {
                episode_id: episode_id.to_string(),
            }))
            .await
            .expect("load the episode")
            .into_inner();

        assert_eq!(loaded_episode.anime_id, anime_id.to_string());
        assert_eq!(loaded_episode.version, 2);
        assert_eq!(loaded_episode.source_pages.len(), 1);
        assert_eq!(loaded_episode.corrections[0].field_name, "title");
        assert_eq!(
            loaded_episode.list_entries,
            build_listed_episode(episode_id).list_entries
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn load_episode_invalid_or_missing_episode_returns_error_status(pool: PgPool) {
        let service = build_service(pool);

        let invalid_status = service
            .load_episode(Request::new(LoadEpisodeRequest {
                episode_id: "not-a-uuid".to_owned(),
            }))
            .await
            .expect_err("invalid ID must be refused");
        let missing_status = service
            .load_episode(Request::new(LoadEpisodeRequest {
                episode_id: Uuid::now_v7().to_string(),
            }))
            .await
            .expect_err("missing episode must be refused");

        assert_eq!(invalid_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(missing_status.code(), tonic::Code::NotFound);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_episode_first_merge_returns_changed_and_keeps_traceparent(pool: PgPool) {
        let service = build_service(pool.clone());
        let (_, episode_id) = create_listed_episode(&service, &pool).await;
        let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
        let mut episode_save = Request::new(build_episode_save_request(episode_id, 1_600_000_000));
        episode_save.metadata_mut().insert(
            crate::TRACEPARENT_HEADER,
            MetadataValue::from_static(traceparent),
        );

        let save_response = service
            .save_episode(episode_save)
            .await
            .expect("first merge saves")
            .into_inner();

        assert!(save_response.has_changed);
        assert_eq!(save_response.version, 2);
        let mut repeated_request = build_episode_save_request(episode_id, 1_600_000_000);
        repeated_request.expected_version = save_response.version;
        let repeated_save = service
            .save_episode(Request::new(repeated_request))
            .await
            .expect("the same episode saves again")
            .into_inner();
        assert!(!repeated_save.has_changed);
        assert_eq!(repeated_save.version, save_response.version);
        assert_eq!(count_outbox_events(&pool, episode_id).await, 1);
        let stored_traceparent: Option<String> = sqlx::query_scalar(
            "SELECT traceparent FROM outbox WHERE entity_id = $1 AND subject = 'episode.created'",
        )
        .bind(episode_id)
        .fetch_one(&pool)
        .await
        .expect("read the outbox row");
        assert_eq!(stored_traceparent.as_deref(), Some(traceparent));
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_episode_invalid_requests_return_error_status(pool: PgPool) {
        let service = build_service(pool.clone());
        let (_, episode_id) = create_listed_episode(&service, &pool).await;
        let mut missing_episode = build_episode_save_request(episode_id, 0);
        missing_episode.episode = None;

        let missing_status = service
            .save_episode(Request::new(missing_episode))
            .await
            .expect_err("missing episode payload must be refused");
        let unknown_status = service
            .save_episode(Request::new(build_episode_save_request(Uuid::now_v7(), 0)))
            .await
            .expect_err("unknown episode must be refused");

        assert_eq!(missing_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(unknown_status.code(), tonic::Code::NotFound);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn load_character_returns_pages_corrections_and_version(pool: PgPool) {
        let service = build_service(pool.clone());
        service
            .store_page(build_store_page_request(build_page_key(
                ProtoEntityType::Character,
                "40",
            )))
            .await
            .expect("store the character page");
        let character_id = insert_character_with_page(&pool, "40").await;
        insert_correction(
            &pool,
            "character_field_correction",
            "character_id",
            character_id,
        )
        .await;

        let loaded_character = service
            .load_character(Request::new(LoadCharacterRequest {
                character_id: character_id.to_string(),
            }))
            .await
            .expect("load the character")
            .into_inner();

        assert_eq!(loaded_character.version, 1);
        assert_eq!(
            loaded_character
                .source_pages
                .iter()
                .map(|page| page
                    .page_key
                    .as_ref()
                    .map(|page_key| page_key.address.as_str()))
                .collect::<Vec<_>>(),
            vec![Some("40")]
        );
        assert_eq!(loaded_character.corrections[0].field_name, "title");
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn load_character_invalid_or_missing_character_returns_error_status(pool: PgPool) {
        let service = build_service(pool);

        let invalid_status = service
            .load_character(Request::new(LoadCharacterRequest {
                character_id: "not-a-uuid".to_owned(),
            }))
            .await
            .expect_err("invalid ID must be refused");
        let missing_status = service
            .load_character(Request::new(LoadCharacterRequest {
                character_id: Uuid::now_v7().to_string(),
            }))
            .await
            .expect_err("missing character must be refused");

        assert_eq!(invalid_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(missing_status.code(), tonic::Code::NotFound);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_character_first_merge_stores_anime_page_and_keeps_traceparent(pool: PgPool) {
        let service = build_service(pool.clone());
        let character_id = insert_character_with_page(&pool, "40").await;
        let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
        let mut character_save = Request::new(build_character_save_request(character_id));
        character_save.metadata_mut().insert(
            crate::TRACEPARENT_HEADER,
            MetadataValue::from_static(traceparent),
        );

        let save_response = service
            .save_character(character_save)
            .await
            .expect("first merge saves")
            .into_inner();

        assert!(save_response.has_changed);
        assert_eq!(save_response.version, 2);
        let mut repeated_request = build_character_save_request(character_id);
        repeated_request.expected_version = save_response.version;
        let repeated_save = service
            .save_character(Request::new(repeated_request))
            .await
            .expect("the same character saves again")
            .into_inner();
        assert!(!repeated_save.has_changed);
        assert_eq!(repeated_save.version, save_response.version);
        assert_eq!(count_outbox_events(&pool, character_id).await, 1);
        let stored_appearance: (String, String, String) = sqlx::query_as(
            "SELECT anime_page_provider, anime_page_address, role
             FROM character_animeography WHERE character_id = $1",
        )
        .bind(character_id)
        .fetch_one(&pool)
        .await
        .expect("read the appearance");
        assert_eq!(
            stored_appearance,
            (
                "mal".to_owned(),
                WORK_PAGE_ADDRESS.to_owned(),
                "MAIN".to_owned()
            )
        );
        let stored_traceparent: Option<String> = sqlx::query_scalar(
            "SELECT traceparent FROM outbox
             WHERE entity_id = $1 AND subject = 'character.created'",
        )
        .bind(character_id)
        .fetch_one(&pool)
        .await
        .expect("read the outbox row");
        assert_eq!(stored_traceparent.as_deref(), Some(traceparent));
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_character_invalid_requests_return_error_status(pool: PgPool) {
        let service = build_service(pool.clone());
        let character_id = insert_character_with_page(&pool, "40").await;
        let mut missing_character = build_character_save_request(character_id);
        missing_character.character = None;
        let mut stale_version = build_character_save_request(character_id);
        stale_version.expected_version = 7;

        let missing_status = service
            .save_character(Request::new(missing_character))
            .await
            .expect_err("missing character payload must be refused");
        let invalid_id_status = service
            .save_character(Request::new(SaveCharacterRequest {
                character_id: "not-a-uuid".to_owned(),
                ..build_character_save_request(character_id)
            }))
            .await
            .expect_err("invalid ID must be refused");
        let unknown_status = service
            .save_character(Request::new(build_character_save_request(Uuid::now_v7())))
            .await
            .expect_err("unknown character must be refused");
        let stale_status = service
            .save_character(Request::new(stale_version))
            .await
            .expect_err("stale version must be refused");

        assert_eq!(missing_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(invalid_id_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(unknown_status.code(), tonic::Code::NotFound);
        assert_eq!(stale_status.code(), tonic::Code::Aborted);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn mark_episode_aired_aired_episode_notifies_once(pool: PgPool) {
        let service = build_service(pool.clone());
        let (_, episode_id) = create_listed_episode(&service, &pool).await;
        service
            .save_episode(Request::new(build_episode_save_request(
                episode_id,
                1_600_000_000,
            )))
            .await
            .expect("merge the aired episode");
        let mark_request = || {
            Request::new(MarkEpisodeAiredRequest {
                episode_id: episode_id.to_string(),
            })
        };

        let first_mark = service
            .mark_episode_aired(mark_request())
            .await
            .expect("first mark");
        let repeated_mark = service
            .mark_episode_aired(mark_request())
            .await
            .expect("second mark");

        assert!(first_mark.into_inner().has_notified);
        assert!(!repeated_mark.into_inner().has_notified);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_and_delete_rpcs_store_every_catalogue_event_field_in_order(pool: PgPool) {
        let service = build_service(pool.clone());
        let deleted_work_id = Uuid::now_v7();
        let relating_work_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();
        service
            .create_anime(build_traced_request(
                CreateAnimeRequest {
                    new_works: vec![
                        postgres_service_proto::v1::NewAnime {
                            anime_id: deleted_work_id.to_string(),
                            source_pages: vec![build_page_key(
                                ProtoEntityType::Anime,
                                WORK_PAGE_ADDRESS,
                            )],
                            partial_source_pages: Vec::new(),
                        },
                        postgres_service_proto::v1::NewAnime {
                            anime_id: relating_work_id.to_string(),
                            source_pages: Vec::new(),
                            partial_source_pages: Vec::new(),
                        },
                    ],
                },
                1,
            ))
            .await
            .expect("create both works");
        assert!(
            read_stored_events(&pool).await.is_empty(),
            "unmerged works get no event"
        );

        let mut first_save = build_anime_save_request(deleted_work_id, 1);
        first_save.episodes = vec![build_listed_episode(episode_id)];
        let mut second_save = build_anime_save_request(deleted_work_id, 2);
        second_save.episodes = vec![build_listed_episode(episode_id)];
        second_save.anime.as_mut().expect("work is set").title = "Renamed Work".to_owned();
        let relating_save = build_relating_save_request(relating_work_id);
        for (anime_save, trace_number) in [(first_save, 2), (second_save, 3), (relating_save, 4)] {
            service
                .save_anime(build_traced_request(anime_save, trace_number))
                .await
                .expect("save the work");
        }

        let mut updated_episode = build_episode_save_request(episode_id, 1_600_000_000);
        updated_episode.expected_version = 2;
        updated_episode
            .episode
            .as_mut()
            .expect("episode is set")
            .title = "Renamed episode".to_owned();
        for (episode_save, trace_number) in [
            (build_episode_save_request(episode_id, 1_600_000_000), 5),
            (updated_episode, 6),
        ] {
            service
                .save_episode(build_traced_request(episode_save, trace_number))
                .await
                .expect("save the episode");
        }
        let character_id = insert_character_with_page(&pool, "40").await;
        service
            .save_character(build_traced_request(
                build_character_save_request(character_id),
                7,
            ))
            .await
            .expect("save the character");
        service
            .delete_anime(build_traced_request(
                DeleteAnimeRequest {
                    anime_id: deleted_work_id.to_string(),
                    expected_version: 3,
                    merged_into_anime_id: None,
                },
                8,
            ))
            .await
            .expect("delete the work");

        let expected_events = [
            ("anime.created", deleted_work_id, 2, None, 2),
            ("anime.updated", deleted_work_id, 3, None, 3),
            ("anime.created", relating_work_id, 2, None, 4),
            ("episode.created", episode_id, 2, Some(deleted_work_id), 5),
            ("episode.updated", episode_id, 3, Some(deleted_work_id), 6),
            ("character.created", character_id, 2, None, 7),
            ("episode.deleted", episode_id, 4, Some(deleted_work_id), 8),
            ("anime.updated", relating_work_id, 3, None, 8),
            ("character.updated", character_id, 3, None, 8),
            ("anime.deleted", deleted_work_id, 4, None, 8),
        ];
        assert_catalogue_events(&pool, &expected_events).await;
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_character_create_and_relink_rpcs_store_every_field_of_dependent_events(
        pool: PgPool,
    ) {
        let service = build_service(pool.clone());
        let relating_work_id = insert_unmerged_anime(&pool).await;
        let character_id = insert_character_with_page(&pool, "40").await;
        service
            .save_anime(build_traced_request(
                build_relating_save_request(relating_work_id),
                1,
            ))
            .await
            .expect("save the relating work");
        let mut renamed_character = build_character_save_request(character_id);
        renamed_character.expected_version = 2;
        renamed_character
            .character
            .as_mut()
            .expect("character is set")
            .name = "Renamed Character".to_owned();
        for (character_save, trace_number) in [
            (build_character_save_request(character_id), 2),
            (renamed_character, 3),
        ] {
            service
                .save_character(build_traced_request(character_save, trace_number))
                .await
                .expect("save the character");
        }

        let first_owner_id = Uuid::now_v7();
        let second_owner_id = Uuid::now_v7();
        let work_page = build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS);
        service
            .create_anime(build_traced_request(
                CreateAnimeRequest {
                    new_works: vec![postgres_service_proto::v1::NewAnime {
                        anime_id: first_owner_id.to_string(),
                        source_pages: vec![work_page.clone()],
                        partial_source_pages: Vec::new(),
                    }],
                },
                4,
            ))
            .await
            .expect("create the work that owns the named page");
        service
            .relink_pages(build_traced_request(
                RelinkPagesRequest {
                    page_moves: vec![postgres_service_proto::v1::PageMove {
                        page_key: Some(work_page),
                        from_anime_id: first_owner_id.to_string(),
                        to_anime_id: second_owner_id.to_string(),
                        is_partial_source: false,
                    }],
                    page_renames: Vec::new(),
                    create_anime_ids: vec![second_owner_id.to_string()],
                },
                5,
            ))
            .await
            .expect("move the named page to a new work");

        assert_catalogue_events(
            &pool,
            &[
                ("anime.created", relating_work_id, 2, None, 1),
                ("character.created", character_id, 2, None, 2),
                ("character.updated", character_id, 3, None, 3),
                ("anime.updated", relating_work_id, 3, None, 4),
                ("character.updated", character_id, 4, None, 4),
                ("anime.updated", relating_work_id, 4, None, 5),
                ("character.updated", character_id, 5, None, 5),
            ],
        )
        .await;
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_changed_status_stores_every_notification_field_after_catalogue_event(
        pool: PgPool,
    ) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        let mut first_save = build_anime_save_request(anime_id, 1);
        first_save.anime.as_mut().expect("work is set").status = AnimeStatus::Ongoing as i32;
        let mut renamed_save = first_save.clone();
        renamed_save.expected_version = 2;
        renamed_save.anime.as_mut().expect("work is set").title = "Renamed Work".to_owned();
        let mut finished_save = renamed_save.clone();
        finished_save.expected_version = 3;
        finished_save.anime.as_mut().expect("work is set").status = AnimeStatus::Finished as i32;
        for (anime_save, trace_number) in [(first_save, 1), (renamed_save, 2), (finished_save, 3)] {
            service
                .save_anime(build_traced_request(anime_save, trace_number))
                .await
                .expect("save the work");
        }

        let stored_events = read_stored_events(&pool).await;
        let stored_subjects: Vec<&str> = stored_events
            .iter()
            .map(|stored_event| stored_event.subject.as_str())
            .collect();
        assert_eq!(
            stored_subjects,
            [
                "anime.created",
                "anime.updated",
                "anime.updated",
                "notification.anime.status.changed"
            ],
            "only a changed status is notified"
        );
        let statement_count: i64 =
            sqlx::query_scalar("SELECT COUNT(DISTINCT cmin::text) FROM outbox WHERE version = 4")
                .fetch_one(&pool)
                .await
                .expect("count insert statements");
        assert_eq!(statement_count, 1, "one insert writes both events");
        let stored_notification = &stored_events[3];
        assert_eq!(stored_notification.entity_id, anime_id);
        assert_eq!(stored_notification.version, 4);
        assert_eq!(stored_notification.traceparent, Some(build_traceparent(3)));
        assert_eq!(
            AnimeStatusChangedNotification::decode(stored_notification.payload.as_slice())
                .expect("decode the notification"),
            AnimeStatusChangedNotification {
                event_id: stored_notification.id.to_string(),
                saved_at: Some(stored_notification.build_saved_at()),
                anime_id: anime_id.to_string(),
                anime_title: "Renamed Work".to_owned(),
                previous_status: AnimeStatus::Ongoing as i32,
                current_status: AnimeStatus::Finished as i32,
            }
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn mark_episode_aired_stores_every_notification_field(pool: PgPool) {
        let service = build_service(pool.clone());
        let (anime_id, episode_id) = create_listed_episode(&service, &pool).await;
        service
            .save_episode(Request::new(build_episode_save_request(
                episode_id,
                1_600_000_000,
            )))
            .await
            .expect("merge the aired episode");

        service
            .mark_episode_aired(build_traced_request(
                MarkEpisodeAiredRequest {
                    episode_id: episode_id.to_string(),
                },
                9,
            ))
            .await
            .expect("mark the episode aired");

        let stored_events = read_stored_events(&pool).await;
        let stored_notification = stored_events.last().expect("the notification is stored");
        assert_eq!(stored_notification.subject, "notification.episode.aired");
        assert_eq!(stored_notification.entity_id, episode_id);
        assert_eq!(
            stored_notification.version, 2,
            "an airing raises no version"
        );
        assert_eq!(stored_notification.traceparent, Some(build_traceparent(9)));
        assert_eq!(
            EpisodeAiredNotification::decode(stored_notification.payload.as_slice())
                .expect("decode the notification"),
            EpisodeAiredNotification {
                event_id: stored_notification.id.to_string(),
                saved_at: Some(stored_notification.build_saved_at()),
                anime_id: anime_id.to_string(),
                anime_title: "Placeholder Work".to_owned(),
                episode_id: episode_id.to_string(),
                episode_number: 1,
                aired_at: Some(prost_types::Timestamp {
                    seconds: 1_600_000_000,
                    nanos: 0,
                }),
            }
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn mark_episode_aired_invalid_or_missing_episode_returns_error_status(pool: PgPool) {
        let service = build_service(pool);

        let invalid_status = service
            .mark_episode_aired(Request::new(MarkEpisodeAiredRequest {
                episode_id: "not-a-uuid".to_owned(),
            }))
            .await
            .expect_err("invalid ID must be refused");
        let missing_status = service
            .mark_episode_aired(Request::new(MarkEpisodeAiredRequest {
                episode_id: Uuid::now_v7().to_string(),
            }))
            .await
            .expect_err("missing episode must be refused");

        assert_eq!(invalid_status.code(), tonic::Code::InvalidArgument);
        assert_eq!(missing_status.code(), tonic::Code::NotFound);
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
    fn read_providers_without_review_turned_off_settings_returns_their_providers() {
        let settings = HashMap::from([
            ("DEAD_PAGE_REVIEW_MAL", " False "),
            ("DEAD_PAGE_REVIEW_KITSU", "no"),
            ("DEAD_PAGE_REVIEW_ANIDB", "0"),
            ("DEAD_PAGE_REVIEW_ANILIST", "true"),
            ("DEAD_PAGE_REVIEW_ANIME_PLANET", "yes"),
        ]);

        let providers_without_review = read_providers_without_review(|setting_name| {
            settings.get(setting_name).map(|value| (*value).to_owned())
        });

        assert_eq!(
            providers_without_review,
            HashSet::from([Provider::Mal, Provider::Kitsu, Provider::AniDb])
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

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn entity_type_rpcs_unspecified_entity_type_names_request_field(pool: PgPool) {
        let service = build_service(pool);
        let refused_statuses = [
            service
                .load_refresh_state(Request::new(LoadRefreshStateRequest::default()))
                .await
                .expect_err("load_refresh_state"),
            service
                .record_refresh(Request::new(RecordRefreshRequest::default()))
                .await
                .expect_err("record_refresh"),
            service
                .list_due_entities(Request::new(ListDueEntitiesRequest::default()))
                .await
                .expect_err("list_due_entities"),
            service
                .list_requested_merges(Request::new(ListRequestedMergesRequest::default()))
                .await
                .expect_err("list_requested_merges"),
            service
                .list_entity_versions(Request::new(ListEntityVersionsRequest::default()))
                .await
                .expect_err("list_entity_versions"),
        ];

        for status in refused_statuses {
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
            assert!(
                status
                    .message()
                    .starts_with("entity_type must be specified; expected "),
                "{status:?}"
            );
        }
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn scheduling_and_read_rpcs_cover_success_and_error_paths(pool: PgPool) {
        let service = PostgresGrpcService::new(pool.clone(), HashSet::new());
        let anime_id = insert_unmerged_anime(&pool).await;

        // Store and link a page so SaveAnime & LoadRefreshState & ListDuePages work
        service
            .store_page(Request::new(StorePageRequest {
                page: Some(build_stored_page(vec![build_main_response()])),
            }))
            .await
            .expect("store page");
        sqlx::query(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', '21')",
        )
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("link anime page");

        // Get* before merge -> NotFound
        let not_found_anime = service
            .get_anime(Request::new(GetAnimeRequest {
                anime_id: anime_id.to_string(),
            }))
            .await
            .expect_err("unmerged anime must be NotFound");
        assert_eq!(not_found_anime.code(), tonic::Code::NotFound);

        let missing_id = Uuid::now_v7().to_string();
        assert_eq!(
            service
                .get_episode(Request::new(GetEpisodeRequest {
                    episode_id: missing_id.clone(),
                }))
                .await
                .expect_err("missing episode")
                .code(),
            tonic::Code::NotFound
        );
        assert_eq!(
            service
                .get_character(Request::new(GetCharacterRequest {
                    character_id: missing_id,
                }))
                .await
                .expect_err("missing character")
                .code(),
            tonic::Code::NotFound
        );

        // Save anime + 1 episode
        let episode_id = Uuid::now_v7();
        let mut save_req = build_anime_save_request(anime_id, 1);
        if let Some(ref mut anime) = save_req.anime {
            anime.status = shared_proto::v1::AnimeStatus::Ongoing as i32;
        }
        save_req.episodes = vec![shared_proto::v1::EpisodeReference {
            episode_id: episode_id.to_string(),
            episode_number: 1,
            title: "Ep 1".to_owned(),
            page_sources: Vec::new(),
            list_entries: Vec::new(),
        }];
        service
            .save_anime(Request::new(save_req))
            .await
            .expect("save anime");
        service
            .save_episode(Request::new(build_episode_save_request(
                episode_id,
                1_700_000_000,
            )))
            .await
            .expect("save episode");

        // Save character
        let character_id = insert_character_with_page(&pool, "1").await;
        service
            .save_character(Request::new(build_character_save_request(character_id)))
            .await
            .expect("save character");

        // LoadRefreshState
        let pages_resp = service
            .load_refresh_state(Request::new(LoadRefreshStateRequest {
                entity_type: ProtoEntityType::Anime as i32,
                entity_id: anime_id.to_string(),
            }))
            .await
            .expect("load_refresh_state")
            .into_inner();
        assert_eq!(pages_resp.pages.len(), 1);
        assert_eq!(pages_resp.merge_version, Some(1));
        assert_eq!(pages_resp.pages[0].missing_last_at, None);

        // RecordRefresh (Failed, PagesFailed, Succeeded)
        for (outcome, loaded_version) in [
            (ProtoRefreshOutcome::Failed as i32, None),
            (ProtoRefreshOutcome::PagesFailed as i32, None),
            (
                ProtoRefreshOutcome::Succeeded as i32,
                Some(pages_resp.version),
            ),
        ] {
            service
                .record_refresh(Request::new(RecordRefreshRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    entity_id: anime_id.to_string(),
                    outcome,
                    refresh_after: Some(prost_types::Duration {
                        seconds: 7 * 86_400,
                        nanos: 0,
                    }),
                    loaded_version,
                    has_nothing_to_merge: loaded_version.is_some(),
                }))
                .await
                .expect("record_refresh");
        }

        // ListDueEntities, one page of one row at a time through the previous page's cursor
        let future_ts = prost_types::Timestamp {
            seconds: Utc::now().timestamp() + 3600,
            nanos: 0,
        };
        for (entity_type, expected_id) in [
            (ProtoEntityType::Anime, anime_id),
            (ProtoEntityType::Episode, episode_id),
            (ProtoEntityType::Character, character_id),
        ] {
            let mut due_ids = Vec::new();
            let mut previous_page_cursor = None;
            loop {
                let due_page = service
                    .list_due_entities(Request::new(ListDueEntitiesRequest {
                        entity_type: entity_type as i32,
                        due_before: Some(future_ts),
                        on_demand_refresh_age_years: 30,
                        page_size: 1,
                        previous_page_cursor: previous_page_cursor.take(),
                        merge_version: 2,
                    }))
                    .await
                    .expect("list_due_entities")
                    .into_inner();
                let Some(last_row) = due_page.entities.last() else {
                    break;
                };
                previous_page_cursor = Some(ProtoDueCursor {
                    next_refresh_at: last_row.next_refresh_at,
                    entity_id: last_row.entity_id.clone(),
                });
                due_ids.extend(due_page.entities.into_iter().map(|row| row.entity_id));
            }
            assert_eq!(due_ids, vec![expected_id.to_string()], "{entity_type:?}");
        }

        // ListUpcomingEpisodes (with broadcast next episode), ListRequestedMerges
        let now = Utc::now();
        sqlx::query(
            "INSERT INTO anime_broadcast (anime_id, next_episode_at, next_episode_number)
             VALUES ($1, $2, 2)",
        )
        .bind(anime_id)
        .bind(now + chrono::Duration::days(1))
        .execute(&pool)
        .await
        .expect("insert broadcast");
        sqlx::query(
            "UPDATE anime SET version = version + 1, merge_requested_at = $2 WHERE id = $1",
        )
        .bind(anime_id)
        .bind(now)
        .execute(&pool)
        .await
        .expect("request a merge");

        let upcoming = service
            .list_upcoming_episodes(Request::new(ListUpcomingEpisodesRequest {
                window_days: 7,
                retry_days: 3,
            }))
            .await
            .expect("list_upcoming_episodes")
            .into_inner();
        assert_eq!(upcoming.episodes.len(), 1);

        let malformed_id_status = service
            .get_episode_airing(Request::new(GetEpisodeAiringRequest {
                anime_id: "not-a-uuid".to_owned(),
                episode_number: 1,
            }))
            .await
            .expect_err("a malformed work ID is refused");
        assert_eq!(malformed_id_status.code(), tonic::Code::InvalidArgument);
        assert!(
            malformed_id_status
                .message()
                .starts_with("invalid anime_id UUID \"not-a-uuid\": "),
            "{malformed_id_status:?}"
        );

        let airing = service
            .get_episode_airing(Request::new(GetEpisodeAiringRequest {
                anime_id: anime_id.to_string(),
                episode_number: 2,
            }))
            .await
            .expect("get_episode_airing")
            .into_inner();
        assert!(airing.episode_id.is_none());
        assert!(airing.expected_air_at.is_some());
        assert!(!airing.has_aired_notification);
        assert!(!airing.is_on_hiatus);
        assert!(!airing.has_broadcast_advanced);
        assert!(airing.checked_at.is_some());

        let merges = service
            .list_requested_merges(Request::new(ListRequestedMergesRequest {
                entity_type: ProtoEntityType::Anime as i32,
                limit: 10,
            }))
            .await
            .expect("list_requested_merges")
            .into_inner();
        assert_eq!(merges.entity_ids, vec![anime_id.to_string()]);

        // GetAnime, GetEpisode, ListEpisodes, GetCharacter
        let got_anime = service
            .get_anime(Request::new(GetAnimeRequest {
                anime_id: anime_id.to_string(),
            }))
            .await
            .expect("get_anime")
            .into_inner();
        assert_eq!(
            got_anime
                .visible_anime
                .and_then(|visible_anime| visible_anime.anime)
                .expect("anime")
                .id,
            anime_id.to_string()
        );

        let got_ep = service
            .get_episode(Request::new(GetEpisodeRequest {
                episode_id: episode_id.to_string(),
            }))
            .await
            .expect("get_episode")
            .into_inner();
        assert_eq!(
            got_ep
                .visible_episode
                .and_then(|visible_episode| visible_episode.episode)
                .expect("episode")
                .episode_number,
            1
        );

        let listed_eps = service
            .list_episodes(Request::new(ListEpisodesRequest {
                anime_id: anime_id.to_string(),
            }))
            .await
            .expect("list_episodes")
            .into_inner();
        assert_eq!(listed_eps.episodes.len(), 1);

        let got_char = service
            .get_character(Request::new(GetCharacterRequest {
                character_id: character_id.to_string(),
            }))
            .await
            .expect("get_character")
            .into_inner();
        assert_eq!(
            got_char
                .visible_character
                .and_then(|visible_character| visible_character.character)
                .expect("character")
                .name,
            "Monkey D. Luffy"
        );

        // ListEntityVersions & ListDuePages
        let versions = service
            .list_entity_versions(Request::new(ListEntityVersionsRequest {
                entity_type: ProtoEntityType::Anime as i32,
                page_size: 10,
                after_id: None,
            }))
            .await
            .expect("list_entity_versions")
            .into_inner();
        assert_eq!(versions.entities.len(), 1);

        let due_pages = service
            .list_due_pages(Request::new(ListDuePagesRequest {
                provider: "mal".to_owned(),
                page_size: 10,
                refresh_after: Some(prost_types::Duration::default()),
            }))
            .await
            .expect("list_due_pages")
            .into_inner();
        assert_eq!(due_pages.pages.len(), 1);

        // Invalid argument checks
        assert_eq!(
            service
                .get_anime(Request::new(GetAnimeRequest {
                    anime_id: "bad-uuid".to_owned(),
                }))
                .await
                .expect_err("bad uuid")
                .code(),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            service
                .record_refresh(Request::new(RecordRefreshRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    entity_id: anime_id.to_string(),
                    outcome: ProtoRefreshOutcome::Unspecified as i32,
                    refresh_after: None,
                    loaded_version: None,
                    has_nothing_to_merge: false,
                }))
                .await
                .expect_err("unspecified outcome")
                .code(),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            service
                .record_refresh(Request::new(RecordRefreshRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    entity_id: anime_id.to_string(),
                    outcome: ProtoRefreshOutcome::Succeeded as i32,
                    refresh_after: None,
                    loaded_version: None,
                    has_nothing_to_merge: false,
                }))
                .await
                .expect_err("missing refresh_after")
                .code(),
            tonic::Code::InvalidArgument
        );
        assert_eq!(
            service
                .list_due_entities(Request::new(ListDueEntitiesRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    due_before: Some(future_ts),
                    on_demand_refresh_age_years: 30,
                    page_size: 10,
                    previous_page_cursor: Some(ProtoDueCursor {
                        next_refresh_at: Some(prost_types::Timestamp {
                            seconds: Utc::now().timestamp() + 365 * 86_400,
                            nanos: 0,
                        }),
                        entity_id: Uuid::nil().to_string(),
                    }),
                    merge_version: 2,
                }))
                .await
                .expect("due anime with cursor")
                .into_inner()
                .entities
                .len(),
            0
        );
        assert_eq!(
            service
                .list_due_entities(Request::new(ListDueEntitiesRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    due_before: None,
                    on_demand_refresh_age_years: 30,
                    page_size: 10,
                    previous_page_cursor: None,
                    merge_version: 1,
                }))
                .await
                .expect_err("missing due_before")
                .code(),
            tonic::Code::InvalidArgument
        );
        let unknown_provider = service
            .list_due_pages(Request::new(ListDuePagesRequest {
                provider: "unknown".to_owned(),
                page_size: 10,
                refresh_after: Some(prost_types::Duration::default()),
            }))
            .await
            .expect_err("unknown provider");
        assert_eq!(unknown_provider.code(), tonic::Code::InvalidArgument);
        assert!(
            unknown_provider
                .message()
                .starts_with("provider: unknown provider \"unknown\"; expected mal, "),
            "{unknown_provider}"
        );
        let missing_refresh_after = service
            .list_due_pages(Request::new(ListDuePagesRequest {
                provider: "mal".to_owned(),
                page_size: 10,
                refresh_after: None,
            }))
            .await
            .expect_err("missing refresh_after");
        assert_eq!(missing_refresh_after.code(), tonic::Code::InvalidArgument);
        assert_eq!(
            missing_refresh_after.message(),
            "refresh_after must be provided"
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_page_sources_store_urls_and_refuse_missing_page_key(pool: PgPool) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        service
            .store_page(Request::new(StorePageRequest {
                page: Some(build_stored_page(vec![build_main_response()])),
            }))
            .await
            .expect("store page");
        sqlx::query(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', $2)",
        )
        .bind(anime_id)
        .bind(WORK_PAGE_ADDRESS)
        .execute(&pool)
        .await
        .expect("link anime page");

        let mut missing_key_request = build_anime_save_request(anime_id, 1);
        missing_key_request.page_sources = vec![ProtoPageSource {
            page_key: None,
            source: "https://myanimelist.net/anime/21/One_Piece".to_owned(),
            title: String::new(),
        }];
        let missing_key_status = service
            .save_anime(Request::new(missing_key_request))
            .await
            .expect_err("a page source without a page key must be refused");
        assert_eq!(missing_key_status.code(), tonic::Code::InvalidArgument);

        let mut save_request = build_anime_save_request(anime_id, 1);
        save_request.page_sources = vec![ProtoPageSource {
            page_key: Some(ProtoPageKey {
                provider: "mal".to_owned(),
                entity_type: ProtoEntityType::Anime as i32,
                address: WORK_PAGE_ADDRESS.to_owned(),
            }),
            source: "https://myanimelist.net/anime/21/One_Piece".to_owned(),
            title: String::new(),
        }];
        service
            .save_anime(Request::new(save_request))
            .await
            .expect("save anime");
        let anime = service
            .get_anime(Request::new(GetAnimeRequest {
                anime_id: anime_id.to_string(),
            }))
            .await
            .expect("get anime")
            .into_inner()
            .visible_anime
            .and_then(|visible_anime| visible_anime.anime)
            .expect("anime");
        assert_eq!(
            anime.sources,
            vec!["https://myanimelist.net/anime/21/One_Piece"]
        );
        assert_eq!(anime.r#type, AnimeType::Tv as i32);
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_removed_hiatus_moves_to_past_and_stops_episode_hiatus(pool: PgPool) {
        let service = build_service(pool.clone());
        let anime_id = insert_unmerged_anime(&pool).await;
        let open_hiatus = AnimeHiatus {
            reason: Some("Delayed".to_owned()),
            hiatus_from: Some("2025-02-10".to_owned()),
            hiatus_until: None,
        };

        for (expected_version, hiatus, expected_past) in [
            (1, Some(open_hiatus.clone()), vec![]),
            (2, None, vec![open_hiatus]),
        ] {
            let mut save_request = build_anime_save_request(anime_id, expected_version);
            save_request.anime.as_mut().expect("anime").hiatus = hiatus.clone();
            let saved = service
                .save_anime(Request::new(save_request))
                .await
                .expect("save anime")
                .into_inner();
            assert!(saved.has_changed);

            let visible_anime = service
                .get_anime(Request::new(GetAnimeRequest {
                    anime_id: anime_id.to_string(),
                }))
                .await
                .expect("get anime")
                .into_inner()
                .visible_anime
                .expect("visible anime");
            assert_eq!(visible_anime.past_hiatuses, expected_past);
            assert_eq!(visible_anime.anime.expect("anime").hiatus, hiatus);

            let airing = service
                .get_episode_airing(Request::new(GetEpisodeAiringRequest {
                    anime_id: anime_id.to_string(),
                    episode_number: 1,
                }))
                .await
                .expect("get episode airing")
                .into_inner();
            assert_eq!(airing.is_on_hiatus, hiatus.is_some());
        }
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn every_rpc_database_failure_returns_internal(_pool: PgPool) {
        let unreachable_pool = sqlx::postgres::PgPoolOptions::new()
            .acquire_timeout(std::time::Duration::from_millis(200))
            .connect_lazy("postgres://echora@127.0.0.1:1/echora")
            .expect("build lazy pool");
        let service = build_service(unreachable_pool);
        let entity_id = Uuid::now_v7().to_string();
        let due_request = |entity_type: ProtoEntityType| ListDueEntitiesRequest {
            entity_type: entity_type as i32,
            due_before: Some(to_proto_timestamp(Utc::now())),
            on_demand_refresh_age_years: 30,
            page_size: 10,
            previous_page_cursor: Some(ProtoDueCursor {
                next_refresh_at: Some(to_proto_timestamp(Utc::now())),
                entity_id: Uuid::now_v7().to_string(),
            }),
            merge_version: 1,
        };
        let statuses = vec![
            service
                .decide_approval(Request::new(DecideApprovalRequest {
                    approval_request_id: 1,
                    decision: ProtoApprovalDecision::Approved as i32,
                    decided_by: "reviewer".to_owned(),
                    decision_message: None,
                }))
                .await
                .map(|_| ()),
            service
                .store_page(Request::new(StorePageRequest {
                    page: Some(build_stored_page(vec![build_main_response()])),
                }))
                .await
                .map(|_| ()),
            service
                .load_anime(Request::new(LoadAnimeRequest {
                    anime_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .save_anime(Request::new(build_anime_save_request(Uuid::now_v7(), 1)))
                .await
                .map(|_| ()),
            service
                .load_episode(Request::new(LoadEpisodeRequest {
                    episode_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .save_episode(Request::new(build_episode_save_request(
                    Uuid::now_v7(),
                    1_700_000_000,
                )))
                .await
                .map(|_| ()),
            service
                .mark_episode_aired(Request::new(MarkEpisodeAiredRequest {
                    episode_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .load_character(Request::new(LoadCharacterRequest {
                    character_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .save_character(Request::new(build_character_save_request(Uuid::now_v7())))
                .await
                .map(|_| ()),
            service
                .load_refresh_state(Request::new(LoadRefreshStateRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    entity_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .record_refresh(Request::new(RecordRefreshRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    entity_id: entity_id.clone(),
                    outcome: ProtoRefreshOutcome::Succeeded as i32,
                    refresh_after: Some(prost_types::Duration {
                        seconds: 60,
                        nanos: 0,
                    }),
                    loaded_version: None,
                    has_nothing_to_merge: false,
                }))
                .await
                .map(|_| ()),
            service
                .list_due_entities(Request::new(due_request(ProtoEntityType::Anime)))
                .await
                .map(|_| ()),
            service
                .list_due_entities(Request::new(due_request(ProtoEntityType::Episode)))
                .await
                .map(|_| ()),
            service
                .list_due_entities(Request::new(due_request(ProtoEntityType::Character)))
                .await
                .map(|_| ()),
            service
                .list_upcoming_episodes(Request::new(ListUpcomingEpisodesRequest {
                    window_days: 7,
                    retry_days: 3,
                }))
                .await
                .map(|_| ()),
            service
                .get_episode_airing(Request::new(GetEpisodeAiringRequest {
                    anime_id: entity_id.clone(),
                    episode_number: 1,
                }))
                .await
                .map(|_| ()),
            service
                .list_requested_merges(Request::new(ListRequestedMergesRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    limit: 10,
                }))
                .await
                .map(|_| ()),
            service
                .get_anime(Request::new(GetAnimeRequest {
                    anime_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .get_episode(Request::new(GetEpisodeRequest {
                    episode_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .list_episodes(Request::new(ListEpisodesRequest {
                    anime_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .get_character(Request::new(GetCharacterRequest {
                    character_id: entity_id.clone(),
                }))
                .await
                .map(|_| ()),
            service
                .list_entity_versions(Request::new(ListEntityVersionsRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    page_size: 10,
                    after_id: Some(Uuid::now_v7().to_string()),
                }))
                .await
                .map(|_| ()),
            service
                .list_due_pages(Request::new(ListDuePagesRequest {
                    provider: "anidb".to_owned(),
                    page_size: 10,
                    refresh_after: Some(prost_types::Duration::default()),
                }))
                .await
                .map(|_| ()),
            service
                .find_entities_by_pages(Request::new(FindEntitiesByPagesRequest {
                    page_keys: vec![build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS)],
                }))
                .await
                .map(|_| ()),
            service
                .list_anime_source_pages(Request::new(ListAnimeSourcePagesRequest {
                    anime_ids: vec![entity_id.clone()],
                }))
                .await
                .map(|_| ()),
            service
                .create_anime(Request::new(CreateAnimeRequest {
                    new_works: vec![postgres_service_proto::v1::NewAnime {
                        anime_id: entity_id.clone(),
                        source_pages: vec![build_page_key(
                            ProtoEntityType::Anime,
                            WORK_PAGE_ADDRESS,
                        )],
                        partial_source_pages: Vec::new(),
                    }],
                }))
                .await
                .map(|_| ()),
            service
                .relink_pages(Request::new(RelinkPagesRequest {
                    page_moves: vec![postgres_service_proto::v1::PageMove {
                        page_key: Some(build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS)),
                        from_anime_id: String::new(),
                        to_anime_id: entity_id.clone(),
                        is_partial_source: false,
                    }],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                }))
                .await
                .map(|_| ()),
            service
                .delete_anime(Request::new(DeleteAnimeRequest {
                    anime_id: entity_id,
                    expected_version: 1,
                    merged_into_anime_id: None,
                }))
                .await
                .map(|_| ()),
        ];
        let status_codes: Vec<tonic::Code> = statuses
            .into_iter()
            .map(|rpc_result| rpc_result.map_or_else(|status| status.code(), |()| tonic::Code::Ok))
            .collect();
        assert_eq!(status_codes, vec![tonic::Code::Internal; 28]);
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

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn list_due_entities_page_size_one_returns_sub_second_cursor_times(pool: PgPool) {
        let first_work = Uuid::now_v7();
        let second_work = Uuid::now_v7();
        for (anime_id, next_refresh_at) in [
            (first_work, "2026-01-01 00:00:00.250+00"),
            (second_work, "2026-01-01 00:00:00.750+00"),
        ] {
            sqlx::query(
                "INSERT INTO anime (id, merge_version, next_refresh_at)
                 VALUES ($1, 1, $2::timestamptz)",
            )
            .bind(anime_id)
            .bind(next_refresh_at)
            .execute(&pool)
            .await
            .expect("insert due work");
        }
        let service = build_service(pool);
        let mut listed_rows = Vec::new();
        let mut previous_page_cursor = None;
        loop {
            let due_page = service
                .list_due_entities(Request::new(ListDueEntitiesRequest {
                    entity_type: ProtoEntityType::Anime as i32,
                    due_before: Some(to_proto_timestamp(Utc::now())),
                    on_demand_refresh_age_years: 30,
                    page_size: 1,
                    previous_page_cursor: previous_page_cursor.take(),
                    merge_version: 1,
                }))
                .await
                .expect("list_due_entities")
                .into_inner();
            let Some(last_row) = due_page.entities.last() else {
                break;
            };
            previous_page_cursor = Some(ProtoDueCursor {
                next_refresh_at: last_row.next_refresh_at,
                entity_id: last_row.entity_id.clone(),
            });
            listed_rows.extend(due_page.entities.into_iter().map(|row| {
                (
                    row.entity_id,
                    row.next_refresh_at.map(|timestamp| timestamp.nanos),
                )
            }));
        }
        assert_eq!(
            listed_rows,
            vec![
                (first_work.to_string(), Some(250_000_000)),
                (second_work.to_string(), Some(750_000_000)),
            ]
        );
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn list_due_entities_invalid_request_returns_invalid_argument(pool: PgPool) {
        let service = build_service(pool);
        let valid_request = ListDueEntitiesRequest {
            entity_type: ProtoEntityType::Anime as i32,
            due_before: Some(to_proto_timestamp(Utc::now())),
            on_demand_refresh_age_years: 30,
            page_size: 10,
            previous_page_cursor: None,
            merge_version: 1,
        };
        let valid_cursor = ProtoDueCursor {
            next_refresh_at: None,
            entity_id: Uuid::now_v7().to_string(),
        };
        for invalid_request in [
            ListDueEntitiesRequest {
                entity_type: ProtoEntityType::Unspecified as i32,
                ..valid_request.clone()
            },
            ListDueEntitiesRequest {
                due_before: None,
                ..valid_request.clone()
            },
            ListDueEntitiesRequest {
                previous_page_cursor: Some(ProtoDueCursor {
                    next_refresh_at: Some(prost_types::Timestamp {
                        seconds: 0,
                        nanos: -1,
                    }),
                    ..valid_cursor.clone()
                }),
                ..valid_request.clone()
            },
            ListDueEntitiesRequest {
                previous_page_cursor: Some(ProtoDueCursor {
                    entity_id: "not-a-uuid".to_owned(),
                    ..valid_cursor.clone()
                }),
                ..valid_request.clone()
            },
            ListDueEntitiesRequest {
                previous_page_cursor: Some(ProtoDueCursor {
                    entity_id: String::new(),
                    ..valid_cursor
                }),
                ..valid_request.clone()
            },
            ListDueEntitiesRequest {
                page_size: i32::from(echora_domain::MAX_PAGE_SIZE) + 1,
                ..valid_request
            },
        ] {
            let status = service
                .list_due_entities(Request::new(invalid_request))
                .await
                .expect_err("invalid request");
            assert_eq!(
                status.code(),
                tonic::Code::InvalidArgument,
                "{}",
                status.message()
            );
        }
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
    async fn anime_links_rpcs_reject_invalid_proto_arguments(pool: PgPool) {
        let service = build_service(pool);
        let valid_uuid = Uuid::now_v7().to_string();
        let valid_page = build_page_key(ProtoEntityType::Anime, "21");
        let invalid_page = ProtoPageKey {
            provider: "mal".to_owned(),
            entity_type: ProtoEntityType::Anime as i32,
            address: "not-numeric".to_owned(),
        };

        assert_eq!(
            service
                .find_entities_by_pages(Request::new(FindEntitiesByPagesRequest {
                    page_keys: vec![invalid_page.clone()],
                }))
                .await
                .expect_err("invalid page key in find")
                .code(),
            tonic::Code::InvalidArgument
        );

        for invalid_create in [
            CreateAnimeRequest {
                new_works: vec![postgres_service_proto::v1::NewAnime {
                    anime_id: "bad-uuid".to_owned(),
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                }],
            },
            CreateAnimeRequest {
                new_works: vec![postgres_service_proto::v1::NewAnime {
                    anime_id: Uuid::nil().to_string(),
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                }],
            },
            CreateAnimeRequest {
                new_works: vec![postgres_service_proto::v1::NewAnime {
                    anime_id: "550e8400-e29b-41d4-a716-446655440000".to_owned(),
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                }],
            },
            CreateAnimeRequest {
                new_works: vec![postgres_service_proto::v1::NewAnime {
                    anime_id: valid_uuid.clone(),
                    source_pages: vec![invalid_page.clone()],
                    partial_source_pages: Vec::new(),
                }],
            },
            CreateAnimeRequest {
                new_works: vec![postgres_service_proto::v1::NewAnime {
                    anime_id: valid_uuid.clone(),
                    source_pages: Vec::new(),
                    partial_source_pages: vec![invalid_page.clone()],
                }],
            },
        ] {
            assert_eq!(
                service
                    .create_anime(Request::new(invalid_create))
                    .await
                    .expect_err("invalid create request")
                    .code(),
                tonic::Code::InvalidArgument
            );
        }

        for invalid_relink in [
            RelinkPagesRequest {
                page_moves: vec![postgres_service_proto::v1::PageMove {
                    page_key: None,
                    from_anime_id: String::new(),
                    to_anime_id: valid_uuid.clone(),
                    is_partial_source: false,
                }],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            },
            RelinkPagesRequest {
                page_moves: vec![postgres_service_proto::v1::PageMove {
                    page_key: Some(invalid_page),
                    from_anime_id: String::new(),
                    to_anime_id: valid_uuid.clone(),
                    is_partial_source: false,
                }],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            },
            RelinkPagesRequest {
                page_moves: vec![postgres_service_proto::v1::PageMove {
                    page_key: Some(valid_page.clone()),
                    from_anime_id: "bad-from".to_owned(),
                    to_anime_id: valid_uuid.clone(),
                    is_partial_source: false,
                }],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            },
            RelinkPagesRequest {
                page_moves: vec![postgres_service_proto::v1::PageMove {
                    page_key: Some(valid_page),
                    from_anime_id: valid_uuid.clone(),
                    to_anime_id: "bad-to".to_owned(),
                    is_partial_source: false,
                }],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            },
            RelinkPagesRequest {
                page_moves: Vec::new(),
                page_renames: Vec::new(),
                create_anime_ids: vec!["bad-create".to_owned()],
            },
        ] {
            assert_eq!(
                service
                    .relink_pages(Request::new(invalid_relink))
                    .await
                    .expect_err("invalid relink request")
                    .code(),
                tonic::Code::InvalidArgument
            );
        }

        for invalid_delete in [
            DeleteAnimeRequest {
                anime_id: "bad-id".to_owned(),
                expected_version: 1,
                merged_into_anime_id: None,
            },
            DeleteAnimeRequest {
                anime_id: valid_uuid,
                expected_version: 1,
                merged_into_anime_id: Some("bad-target".to_owned()),
            },
        ] {
            assert_eq!(
                service
                    .delete_anime(Request::new(invalid_delete))
                    .await
                    .expect_err("invalid delete request")
                    .code(),
                tonic::Code::InvalidArgument
            );
        }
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

    /// A merge result the Enrichment Service produced from saved MAL and aniSearch pages of
    /// One Piece, with its new episodes' IDs left empty.
    ///
    /// `test_merge_anime_pages_real_mal_and_anisearch_one_piece_matches_recorded_merge` in
    /// `tests/libs/enrichment/unit/pipeline/test_anime_merge.py` fails when the merge's output
    /// changes. Record the file again with plain `pytest --regen-all` on that test, not
    /// Pants, which writes into a copy of the tree. The test also writes
    /// `merged_one_piece.txtpb`, the same message in protobuf text format, so a pull request
    /// shows what changed in the recording.
    const RECORDED_ONE_PIECE_MERGE: &[u8] =
        include_bytes!("../tests/fixtures/merged_one_piece.binpb");

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn save_anime_recorded_merge_of_real_pages_reads_back_as_merged(pool: PgPool) {
        let merged = MergeAnimeResponse::decode(RECORDED_ONE_PIECE_MERGE)
            .expect("the recorded merge result decodes");
        let merged_anime = merged.anime.clone().expect("the merge result holds a work");
        let anime_id = Uuid::parse_str(&merged_anime.id).expect("the recorded work ID is a UUID");
        sqlx::query("INSERT INTO anime (id) VALUES ($1)")
            .bind(anime_id)
            .execute(&pool)
            .await
            .expect("insert the work");
        for page_source in &merged.page_sources {
            let page_key = parse_page_key(
                page_source.page_key.clone().expect("a page key"),
                "page_sources.page_key",
            )
            .expect("a valid page key");
            postgres_db::link_anime_source_page(&pool, anime_id, &page_key, &ProtoEventEncoder)
                .await
                .expect("link the work's source page");
        }
        let mut episodes = merged.episodes.clone();
        for episode in &mut episodes {
            episode.episode_id = Uuid::now_v7().to_string();
        }
        let service = build_service(pool.clone());
        let loaded = service
            .load_anime(Request::new(LoadAnimeRequest {
                anime_id: anime_id.to_string(),
            }))
            .await
            .expect("the work loads")
            .into_inner();

        let save_request = SaveAnimeRequest {
            anime_id: anime_id.to_string(),
            expected_version: loaded.version,
            anime: Some(merged_anime.clone()),
            merge_version: 1,
            relation_claims: merged.relation_claims.clone(),
            episodes: episodes.clone(),
            page_sources: merged.page_sources.clone(),
        };
        let saved = service
            .save_anime(Request::new(save_request.clone()))
            .await
            .expect("the recorded merge result saves")
            .into_inner();
        let visible_anime = service
            .get_anime(Request::new(GetAnimeRequest {
                anime_id: anime_id.to_string(),
            }))
            .await
            .expect("the saved work reads back")
            .into_inner()
            .visible_anime
            .and_then(|visible| visible.anime)
            .expect("the read holds the work");

        let claimed_relations: BTreeSet<(String, String)> = merged
            .relation_claims
            .iter()
            .map(|claim| {
                let relation_type = AnimeRelationType::try_from(claim.relation_type)
                    .expect("a known relation type");
                (relation_type.to_string(), claim.source.clone())
            })
            .collect();
        let read_relations: BTreeSet<(String, String)> = visible_anime
            .related_anime
            .iter()
            .flat_map(|(relation_type, related)| {
                related.items.iter().flat_map(move |item| {
                    item.sources
                        .iter()
                        .map(move |source| (relation_type.clone(), source.clone()))
                })
            })
            .collect();

        assert!(saved.has_changed);
        assert_eq!(saved.created_episode_ids.len(), episodes.len());
        assert_eq!(read_relations, claimed_relations);
        assert_eq!(visible_anime.companies, merged_anime.companies);
        assert_eq!(
            visible_anime.related_source_material,
            merged_anime.related_source_material
        );
        assert_eq!(visible_anime.opening_themes, merged_anime.opening_themes);
        assert_eq!(visible_anime.ending_themes, merged_anime.ending_themes);
        assert_eq!(
            visible_anime.external_sources,
            merged_anime.external_sources
        );
        assert_eq!(
            visible_anime.streaming_sources,
            merged_anime.streaming_sources
        );
        assert_eq!(
            Anime {
                related_anime: BTreeMap::new(),
                ..visible_anime
            },
            merged_anime
        );

        let event_count = count_outbox_events(&pool, anime_id).await;
        let mut reordered_request = save_request;
        reordered_request.expected_version = saved.version;
        reordered_request.relation_claims.reverse();
        reordered_request.episodes.reverse();
        let repeated_save = service
            .save_anime(Request::new(reordered_request.clone()))
            .await
            .expect("the same work saves again")
            .into_inner();
        assert!(!repeated_save.has_changed);
        assert_eq!(repeated_save.version, saved.version);
        assert_eq!(count_outbox_events(&pool, anime_id).await, event_count);

        sqlx::query("UPDATE anime SET merged_record_hash = '5:older-format' WHERE id = $1")
            .bind(anime_id)
            .execute(&pool)
            .await
            .expect("store a hash of an older format");
        for has_changed in [true, false] {
            let format_save = service
                .save_anime(Request::new(reordered_request.clone()))
                .await
                .expect("the work saves over an older hash format")
                .into_inner();
            assert_eq!(format_save.has_changed, has_changed);
            reordered_request.expected_version = format_save.version;
        }
    }
}
