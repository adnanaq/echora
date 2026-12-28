//! Shared test doubles and helpers for `update_service` integration tests.

#![expect(
    clippy::expect_used,
    clippy::struct_excessive_bools,
    reason = "integration test mock flags and state locks"
)]
#![expect(
    dead_code,
    reason = "each integration test binary uses a subset of the shared mock helpers"
)]

use std::net::TcpListener;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context as _, ensure};
use echora_protos::enrichment_service_proto::v1::enrichment_service_server::{
    EnrichmentService, EnrichmentServiceServer,
};
use echora_protos::enrichment_service_proto::v1::{
    FetchPageRequest, FetchPageResponse, GetSeedCleaningStatusRequest,
    GetSeedCleaningStatusResponse, HealthRequest, HealthResponse, MergeAnimeRequest,
    MergeAnimeResponse, MergeCharacterRequest, MergeCharacterResponse, MergeEpisodeRequest,
    MergeEpisodeResponse, RunPipelineRequest, RunPipelineResponse, StartSeedCleaningRequest,
    StartSeedCleaningResponse,
};
use echora_protos::postgres_service_proto::v1::postgres_service_server::{
    PostgresService, PostgresServiceServer,
};
use echora_protos::postgres_service_proto::v1::{
    AnimeSourcePage, CreateAnimeRequest, CreateAnimeResponse, DecideApprovalRequest,
    DecideApprovalResponse, DeleteAnimeRequest, DeleteAnimeResponse, DueEntity,
    DuePage as ProtoDuePage, EntityPage, FindEntitiesByPagesRequest, FindEntitiesByPagesResponse,
    GetAnimeRequest, GetAnimeResponse, GetCharacterRequest, GetCharacterResponse,
    GetEpisodeAiringRequest, GetEpisodeAiringResponse, GetEpisodeRequest, GetEpisodeResponse,
    ListAnimeSourcePagesRequest, ListAnimeSourcePagesResponse, ListDueEntitiesRequest,
    ListDueEntitiesResponse, ListDuePagesRequest, ListDuePagesResponse, ListEntityVersionsRequest,
    ListEntityVersionsResponse, ListEpisodesRequest, ListEpisodesResponse,
    ListRequestedMergesRequest, ListRequestedMergesResponse, ListUpcomingEpisodesRequest,
    ListUpcomingEpisodesResponse, LoadAnimeRequest, LoadAnimeResponse, LoadCharacterRequest,
    LoadCharacterResponse, LoadEpisodeRequest, LoadEpisodeResponse, LoadRefreshStateRequest,
    LoadRefreshStateResponse, MarkEpisodeAiredRequest, MarkEpisodeAiredResponse, PageOwner,
    RecordRefreshRequest, RecordRefreshResponse, RelinkPagesRequest, RelinkPagesResponse,
    SaveAnimeRequest, SaveAnimeResponse, SaveCharacterRequest, SaveCharacterResponse,
    SaveEpisodeRequest, SaveEpisodeResponse, StorePageRequest, StorePageResponse,
    UpcomingEpisode as ProtoUpcomingEpisode,
};
use echora_protos::shared_proto::v1::{
    EntityType as ProtoEntityType, PageKey, PageResponse, PageSource, StoredPage,
};
use temporal_workflows::testing::start_local_environment;
use temporal_workflows::{
    RefreshAnimeOutcome, RefreshAnimeWorkflow, RefreshEntityInput, RefreshOutcome, RefreshTrigger,
    UPDATE_SERVICE_TASK_QUEUE, build_refresh_anime_workflow_id, encode_workflow_input,
};
use temporalio_client::{
    Client, NamespacedClient as _, WorkflowGetResultOptions, WorkflowStartOptions,
};
use temporalio_sdk::testing::{LocalServer, WorkflowEnvironment};
use tonic::metadata::MetadataValue;
use tonic::{Code, Request, Response, Status};
use update_service::{FETCH_ERROR_METADATA_KEY, FETCH_ERROR_PROVIDER_BLOCKED};
use uuid::Uuid;

/// Answers and recorded requests of the seed-load methods.
#[derive(Default)]
pub struct SeedLoadMockState {
    pub page_owners: Vec<PageOwner>,
    pub source_pages: Vec<AnimeSourcePage>,
    pub created_anime_ids: Vec<String>,
    pub affected_anime_ids: Vec<String>,
    pub delete_failure: Option<Code>,
    pub load_anime_calls: usize,
    pub load_refresh_state_requests: Vec<LoadRefreshStateRequest>,
    pub find_requests: Vec<FindEntitiesByPagesRequest>,
    pub list_requests: Vec<ListAnimeSourcePagesRequest>,
    pub create_requests: Vec<CreateAnimeRequest>,
    pub relink_requests: Vec<RelinkPagesRequest>,
    pub delete_requests: Vec<DeleteAnimeRequest>,
}

pub struct MockCatalogueState {
    pub seed_load: SeedLoadMockState,
    pub pages: Vec<EntityPage>,
    pub merge_version: Option<i32>,
    pub aborted_save: bool,
    pub fail_save_invalid: bool,
    pub fail_fetch_page_transient: bool,
    pub fail_fetch_page_blocked: bool,
    pub empty_fetch_page: bool,
    pub fail_postgres_not_found: bool,
    pub fail_enrichment_invalid: bool,
    pub invalid_page_provider: bool,
    pub invalid_page_entity_type: bool,
    pub missing_page_key: bool,
    pub invalid_created_episode_id: bool,
    pub created_episode_ids: Vec<Uuid>,
    pub updated_episode_ids: Vec<Uuid>,
    pub episode_number: i32,
    pub merged_episode_numbers: Vec<i32>,
    pub saved_page_sources: Vec<PageSource>,
    pub saved_episode_page_sources: Vec<PageSource>,
    pub saved_character_page_sources: Vec<PageSource>,
    pub saved_merge_versions: Vec<i32>,
    pub stored_pages: Vec<StoredPage>,
    pub recorded: Vec<(i32, String, i32)>,
    pub recorded_refresh_after_seconds: Vec<i64>,
    pub recorded_refresh_versions: Vec<(Option<i64>, bool)>,
    pub is_merge_requested: bool,
    pub fail_load_refresh_state_unavailable: bool,
    pub due_entities: Vec<DueEntity>,
    pub due_requests: Vec<ListDueEntitiesRequest>,
    pub due_pages: Vec<ProtoDuePage>,
    pub due_page_requests: Vec<ListDuePagesRequest>,
    pub requested_merge_ids: Vec<String>,
    pub requested_merge_requests: Vec<ListRequestedMergesRequest>,
    pub upcoming_episodes: Vec<ProtoUpcomingEpisode>,
    pub upcoming_episode_requests: Vec<ListUpcomingEpisodesRequest>,
    pub episode_airing_response: Option<GetEpisodeAiringResponse>,
    pub marked_episode_ids: Vec<String>,
    pub fetch_page_calls: usize,
    pub merge_calls: usize,
}

impl Default for MockCatalogueState {
    fn default() -> Self {
        Self {
            seed_load: SeedLoadMockState::default(),
            pages: Vec::new(),
            merge_version: Some(1),
            aborted_save: false,
            fail_save_invalid: false,
            fail_fetch_page_transient: false,
            fail_fetch_page_blocked: false,
            empty_fetch_page: false,
            fail_postgres_not_found: false,
            fail_enrichment_invalid: false,
            invalid_page_provider: false,
            invalid_page_entity_type: false,
            missing_page_key: false,
            invalid_created_episode_id: false,
            created_episode_ids: Vec::new(),
            updated_episode_ids: Vec::new(),
            episode_number: 5,
            merged_episode_numbers: Vec::new(),
            saved_page_sources: Vec::new(),
            saved_episode_page_sources: Vec::new(),
            saved_character_page_sources: Vec::new(),
            saved_merge_versions: Vec::new(),
            stored_pages: Vec::new(),
            recorded: Vec::new(),
            recorded_refresh_after_seconds: Vec::new(),
            recorded_refresh_versions: Vec::new(),
            is_merge_requested: false,
            fail_load_refresh_state_unavailable: false,
            due_entities: Vec::new(),
            due_requests: Vec::new(),
            due_pages: Vec::new(),
            due_page_requests: Vec::new(),
            requested_merge_ids: Vec::new(),
            requested_merge_requests: Vec::new(),
            upcoming_episodes: Vec::new(),
            upcoming_episode_requests: Vec::new(),
            episode_airing_response: None,
            marked_episode_ids: Vec::new(),
            fetch_page_calls: 0,
            merge_calls: 0,
        }
    }
}

#[derive(Clone, Default)]
struct ConfigurableCatalogueMock {
    state: Arc<Mutex<MockCatalogueState>>,
}

#[tonic::async_trait]
impl PostgresService for ConfigurableCatalogueMock {
    async fn load_refresh_state(
        &self,
        request: Request<LoadRefreshStateRequest>,
    ) -> Result<Response<LoadRefreshStateResponse>, Status> {
        {
            let mut guard = self.state.lock().expect("lock");
            guard
                .seed_load
                .load_refresh_state_requests
                .push(request.into_inner());
            if guard.fail_load_refresh_state_unavailable {
                return Err(Status::unavailable("postgres restarting"));
            }
        }
        let (
            fail_not_found,
            invalid_provider,
            invalid_entity_type,
            missing_key,
            mut pages,
            merge_version,
            is_merge_requested,
        ) = {
            let guard = self.state.lock().expect("lock");
            (
                guard.fail_postgres_not_found,
                guard.invalid_page_provider,
                guard.invalid_page_entity_type,
                guard.missing_page_key,
                guard.pages.clone(),
                guard.merge_version,
                guard.is_merge_requested,
            )
        };
        if fail_not_found {
            return Err(Status::not_found("missing anime"));
        }
        if missing_key && let Some(first) = pages.first_mut() {
            first.page_key = None;
        }
        if invalid_provider
            && let Some(first) = pages.first_mut()
            && let Some(key) = first.page_key.as_mut()
        {
            "unknown".clone_into(&mut key.provider);
        }
        if invalid_entity_type
            && let Some(first) = pages.first_mut()
            && let Some(key) = first.page_key.as_mut()
        {
            key.entity_type = ProtoEntityType::Unspecified as i32;
        }
        Ok(Response::new(LoadRefreshStateResponse {
            pages,
            merge_version,
            version: 1,
            is_merge_requested,
        }))
    }

    async fn load_anime(
        &self,
        _request: Request<LoadAnimeRequest>,
    ) -> Result<Response<LoadAnimeResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.seed_load.load_anime_calls += 1;
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing anime"));
        }
        drop(guard);
        Ok(Response::new(LoadAnimeResponse {
            version: 1,
            source_pages: vec![StoredPage {
                page_key: Some(PageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Anime as i32,
                    address: "1".to_owned(),
                }),
                fetched_at: None,
                is_not_found: false,
                is_dead: false,
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "text/html".to_owned(),
                    body: b"<html>anime</html>".to_vec(),
                }],
            }],
            partial_source_pages: Vec::new(),
            corrections: Vec::new(),
            known_episodes: Vec::new(),
        }))
    }

    async fn store_page(
        &self,
        request: Request<StorePageRequest>,
    ) -> Result<Response<StorePageResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing page"));
        }
        if let Some(page) = request.into_inner().page {
            guard.stored_pages.push(page);
        }
        Ok(Response::new(StorePageResponse { has_changed: true }))
    }

    async fn save_anime(
        &self,
        request: Request<SaveAnimeRequest>,
    ) -> Result<Response<SaveAnimeResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing save target"));
        }
        if guard.aborted_save {
            return Err(Status::aborted("version conflict"));
        }
        if guard.fail_save_invalid {
            return Err(Status::invalid_argument("invalid merge_version"));
        }
        let inner = request.into_inner();
        guard.saved_merge_versions.push(inner.merge_version);
        guard.saved_page_sources = inner.page_sources;
        let created_episode_ids = if guard.invalid_created_episode_id {
            vec!["not-a-uuid".to_owned()]
        } else {
            guard
                .created_episode_ids
                .iter()
                .map(Uuid::to_string)
                .collect()
        };
        let updated_episode_ids = guard
            .updated_episode_ids
            .iter()
            .map(Uuid::to_string)
            .collect();
        Ok(Response::new(SaveAnimeResponse {
            has_changed: true,
            version: 2,
            created_episode_ids,
            updated_episode_ids,
        }))
    }

    async fn record_refresh(
        &self,
        request: Request<RecordRefreshRequest>,
    ) -> Result<Response<RecordRefreshResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing entity"));
        }
        let req = request.into_inner();
        guard.recorded_refresh_after_seconds.push(
            req.refresh_after
                .map_or(-1, |refresh_after| refresh_after.seconds),
        );
        guard
            .recorded_refresh_versions
            .push((req.loaded_version, req.has_nothing_to_merge));
        guard
            .recorded
            .push((req.entity_type, req.entity_id, req.outcome));
        Ok(Response::new(RecordRefreshResponse::default()))
    }

    async fn load_episode(
        &self,
        _request: Request<LoadEpisodeRequest>,
    ) -> Result<Response<LoadEpisodeResponse>, Status> {
        let guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing episode"));
        }
        Ok(Response::new(LoadEpisodeResponse {
            version: 1,
            anime_id: Uuid::nil().to_string(),
            source_pages: Vec::new(),
            corrections: Vec::new(),
            list_entries: Vec::new(),
            episode_number: guard.episode_number,
        }))
    }

    async fn save_episode(
        &self,
        request: Request<SaveEpisodeRequest>,
    ) -> Result<Response<SaveEpisodeResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing episode save target"));
        }
        if guard.aborted_save {
            return Err(Status::aborted("episode version conflict"));
        }
        if guard.fail_save_invalid {
            return Err(Status::invalid_argument("invalid merge_version"));
        }
        let inner = request.into_inner();
        guard.saved_merge_versions.push(inner.merge_version);
        guard.saved_episode_page_sources = inner.page_sources;
        Ok(Response::new(SaveEpisodeResponse {
            has_changed: true,
            version: 2,
        }))
    }

    async fn mark_episode_aired(
        &self,
        request: Request<MarkEpisodeAiredRequest>,
    ) -> Result<Response<MarkEpisodeAiredResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing episode"));
        }
        guard
            .marked_episode_ids
            .push(request.into_inner().episode_id);
        Ok(Response::new(MarkEpisodeAiredResponse {
            has_notified: true,
        }))
    }

    async fn load_character(
        &self,
        _request: Request<LoadCharacterRequest>,
    ) -> Result<Response<LoadCharacterResponse>, Status> {
        if self.state.lock().expect("lock").fail_postgres_not_found {
            return Err(Status::not_found("missing character"));
        }
        Ok(Response::new(LoadCharacterResponse {
            version: 1,
            source_pages: Vec::new(),
            corrections: Vec::new(),
        }))
    }

    async fn save_character(
        &self,
        request: Request<SaveCharacterRequest>,
    ) -> Result<Response<SaveCharacterResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("missing character save target"));
        }
        if guard.aborted_save {
            return Err(Status::aborted("character version conflict"));
        }
        if guard.fail_save_invalid {
            return Err(Status::invalid_argument("invalid merge_version"));
        }
        let inner = request.into_inner();
        guard.saved_merge_versions.push(inner.merge_version);
        guard.saved_character_page_sources = inner.page_sources;
        Ok(Response::new(SaveCharacterResponse {
            has_changed: true,
            version: 2,
        }))
    }

    async fn list_due_entities(
        &self,
        request: Request<ListDueEntitiesRequest>,
    ) -> Result<Response<ListDueEntitiesResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::invalid_argument("invalid due query"));
        }
        guard.due_requests.push(request.into_inner());
        Ok(Response::new(ListDueEntitiesResponse {
            entities: guard.due_entities.clone(),
        }))
    }

    async fn list_upcoming_episodes(
        &self,
        request: Request<ListUpcomingEpisodesRequest>,
    ) -> Result<Response<ListUpcomingEpisodesResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::invalid_argument("invalid upcoming window"));
        }
        guard.upcoming_episode_requests.push(request.into_inner());
        Ok(Response::new(ListUpcomingEpisodesResponse {
            episodes: guard.upcoming_episodes.clone(),
        }))
    }

    async fn get_episode_airing(
        &self,
        _request: Request<GetEpisodeAiringRequest>,
    ) -> Result<Response<GetEpisodeAiringResponse>, Status> {
        let guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::not_found("work is deleted or unmerged"));
        }
        let Some(response) = guard.episode_airing_response.clone() else {
            return Err(Status::not_found("no airing state configured in mock"));
        };
        Ok(Response::new(response))
    }

    async fn list_requested_merges(
        &self,
        request: Request<ListRequestedMergesRequest>,
    ) -> Result<Response<ListRequestedMergesResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        if guard.fail_postgres_not_found {
            return Err(Status::invalid_argument("invalid limit"));
        }
        guard.requested_merge_requests.push(request.into_inner());
        Ok(Response::new(ListRequestedMergesResponse {
            entity_ids: guard.requested_merge_ids.clone(),
        }))
    }

    async fn get_anime(
        &self,
        _request: Request<GetAnimeRequest>,
    ) -> Result<Response<GetAnimeResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_episode(
        &self,
        _request: Request<GetEpisodeRequest>,
    ) -> Result<Response<GetEpisodeResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn list_episodes(
        &self,
        _request: Request<ListEpisodesRequest>,
    ) -> Result<Response<ListEpisodesResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_character(
        &self,
        _request: Request<GetCharacterRequest>,
    ) -> Result<Response<GetCharacterResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn list_entity_versions(
        &self,
        _request: Request<ListEntityVersionsRequest>,
    ) -> Result<Response<ListEntityVersionsResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn list_due_pages(
        &self,
        request: Request<ListDuePagesRequest>,
    ) -> Result<Response<ListDuePagesResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.due_page_requests.push(request.into_inner());
        Ok(Response::new(ListDuePagesResponse {
            pages: guard.due_pages.clone(),
        }))
    }

    async fn decide_approval(
        &self,
        _request: Request<DecideApprovalRequest>,
    ) -> Result<Response<DecideApprovalResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn find_entities_by_pages(
        &self,
        request: Request<FindEntitiesByPagesRequest>,
    ) -> Result<Response<FindEntitiesByPagesResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.seed_load.find_requests.push(request.into_inner());
        Ok(Response::new(FindEntitiesByPagesResponse {
            page_owners: guard.seed_load.page_owners.clone(),
        }))
    }

    async fn list_anime_source_pages(
        &self,
        request: Request<ListAnimeSourcePagesRequest>,
    ) -> Result<Response<ListAnimeSourcePagesResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.seed_load.list_requests.push(request.into_inner());
        Ok(Response::new(ListAnimeSourcePagesResponse {
            source_pages: guard.seed_load.source_pages.clone(),
        }))
    }

    async fn create_anime(
        &self,
        request: Request<CreateAnimeRequest>,
    ) -> Result<Response<CreateAnimeResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.seed_load.create_requests.push(request.into_inner());
        Ok(Response::new(CreateAnimeResponse {
            created_anime_ids: guard.seed_load.created_anime_ids.clone(),
        }))
    }

    async fn relink_pages(
        &self,
        request: Request<RelinkPagesRequest>,
    ) -> Result<Response<RelinkPagesResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.seed_load.relink_requests.push(request.into_inner());
        Ok(Response::new(RelinkPagesResponse {
            affected_anime_ids: guard.seed_load.affected_anime_ids.clone(),
        }))
    }

    async fn delete_anime(
        &self,
        request: Request<DeleteAnimeRequest>,
    ) -> Result<Response<DeleteAnimeResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.seed_load.delete_requests.push(request.into_inner());
        match guard.seed_load.delete_failure {
            Some(code) => Err(Status::new(code, "delete refused by the mock")),
            None => Ok(Response::new(DeleteAnimeResponse {
                has_changed: true,
                version: 2,
            })),
        }
    }
}

#[tonic::async_trait]
impl EnrichmentService for ConfigurableCatalogueMock {
    async fn fetch_page(
        &self,
        _request: Request<FetchPageRequest>,
    ) -> Result<Response<FetchPageResponse>, Status> {
        let (fail_transient, fail_blocked, empty_fetch_page) = {
            let mut guard = self.state.lock().expect("lock");
            guard.fetch_page_calls += 1;
            (
                guard.fail_fetch_page_transient,
                guard.fail_fetch_page_blocked,
                guard.empty_fetch_page,
            )
        };
        if fail_blocked {
            let mut status = Status::unavailable("blocked by WAF");
            status.metadata_mut().insert(
                FETCH_ERROR_METADATA_KEY,
                MetadataValue::from_static(FETCH_ERROR_PROVIDER_BLOCKED),
            );
            return Err(status);
        }
        if fail_transient {
            return Err(Status::unavailable("provider timeout"));
        }
        if empty_fetch_page {
            return Ok(Response::new(FetchPageResponse { page: None }));
        }
        Ok(Response::new(FetchPageResponse {
            page: Some(StoredPage {
                page_key: Some(PageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Anime as i32,
                    address: "1".to_owned(),
                }),
                fetched_at: None,
                is_not_found: false,
                is_dead: false,
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "text/html".to_owned(),
                    body: b"<html>fetched</html>".to_vec(),
                }],
            }),
        }))
    }

    async fn merge_anime(
        &self,
        _request: Request<MergeAnimeRequest>,
    ) -> Result<Response<MergeAnimeResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.merge_calls += 1;
        if guard.fail_enrichment_invalid {
            return Err(Status::invalid_argument("bad merge"));
        }
        drop(guard);
        Ok(Response::new(MergeAnimeResponse {
            anime: None,
            episodes: Vec::new(),
            relation_claims: Vec::new(),
            provider_synopses_hash: "syn-hash".to_owned(),
            page_sources: vec![PageSource {
                page_key: Some(PageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Anime as i32,
                    address: "1".to_owned(),
                }),
                source: "https://myanimelist.net/anime/1/Cowboy_Bebop".to_owned(),
                title: "Cowboy Bebop".to_owned(),
            }],
        }))
    }

    async fn health(
        &self,
        _request: Request<HealthRequest>,
    ) -> Result<Response<HealthResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn run_pipeline(
        &self,
        _request: Request<RunPipelineRequest>,
    ) -> Result<Response<RunPipelineResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn merge_episode(
        &self,
        request: Request<MergeEpisodeRequest>,
    ) -> Result<Response<MergeEpisodeResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.merge_calls += 1;
        if guard.fail_enrichment_invalid {
            return Err(Status::invalid_argument("bad episode merge"));
        }
        guard
            .merged_episode_numbers
            .push(request.into_inner().episode_number);
        Ok(Response::new(MergeEpisodeResponse {
            episode: None,
            page_sources: vec![PageSource {
                page_key: Some(PageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Episode as i32,
                    address: "1:5".to_owned(),
                }),
                source: "https://myanimelist.net/anime/1/episode/5".to_owned(),
                title: "Ballad of Fallen Angels".to_owned(),
            }],
        }))
    }

    async fn merge_character(
        &self,
        _request: Request<MergeCharacterRequest>,
    ) -> Result<Response<MergeCharacterResponse>, Status> {
        let mut guard = self.state.lock().expect("lock");
        guard.merge_calls += 1;
        if guard.fail_enrichment_invalid {
            return Err(Status::invalid_argument("bad character merge"));
        }
        drop(guard);
        Ok(Response::new(MergeCharacterResponse {
            character: None,
            page_sources: vec![PageSource {
                page_key: Some(PageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Character as i32,
                    address: "1".to_owned(),
                }),
                source: "https://myanimelist.net/character/1/Spike_Spiegel".to_owned(),
                title: "Spike Spiegel".to_owned(),
            }],
        }))
    }

    async fn start_seed_cleaning(
        &self,
        _request: Request<StartSeedCleaningRequest>,
    ) -> Result<Response<StartSeedCleaningResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }

    async fn get_seed_cleaning_status(
        &self,
        _request: Request<GetSeedCleaningStatusRequest>,
    ) -> Result<Response<GetSeedCleaningStatusResponse>, Status> {
        Err(Status::unimplemented("unused"))
    }
}

/// Finds an unused ephemeral TCP port on loopback.
pub fn find_free_port() -> anyhow::Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

/// Starts a configurable in-process gzip gRPC server backed by `state`.
pub async fn start_configurable_mock_grpc_server(
    state: Arc<Mutex<MockCatalogueState>>,
) -> anyhow::Result<String> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let mock = ConfigurableCatalogueMock { state };
    let incoming = futures::stream::unfold(listener, |listener| async move {
        let accepted = listener.accept().await.map(|(stream, _addr)| stream);
        Some((accepted, listener))
    });
    tokio::spawn(async move {
        let _ = tonic::transport::Server::builder()
            .add_service(
                PostgresServiceServer::new(mock.clone())
                    .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
                    .send_compressed(tonic::codec::CompressionEncoding::Gzip),
            )
            .add_service(
                EnrichmentServiceServer::new(mock)
                    .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
                    .send_compressed(tonic::codec::CompressionEncoding::Gzip),
            )
            .serve_with_incoming(incoming)
            .await;
    });
    Ok(format!("http://{addr}"))
}

/// Starts an in-process gzip gRPC server answering `LoadRefreshState` and `RecordRefresh`.
pub async fn start_mock_grpc_server() -> anyhow::Result<String> {
    start_configurable_mock_grpc_server(Arc::new(Mutex::new(MockCatalogueState::default()))).await
}

/// Starts a no-op `RefreshAnimeWorkflow` against the minimal mock and asserts `Succeeded`.
pub async fn complete_refresh_workflow(
    client: &Client,
    anime_id: Uuid,
    timeout: Duration,
) -> anyhow::Result<()> {
    let workflow_id = build_refresh_anime_workflow_id(anime_id);
    let raw_input = encode_workflow_input(
        client.data_converter().payload_converter(),
        &RefreshEntityInput {
            entity_id: anime_id,
            trigger: RefreshTrigger::User,
            priority: NonZeroU32::new(1),
            pages_relinked: false,
        },
    )?;
    let outcome: RefreshAnimeOutcome = tokio::time::timeout(timeout, async {
        let handle = client
            .start_workflow(
                RefreshAnimeWorkflow::run,
                raw_input,
                WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, workflow_id).build(),
            )
            .await?;
        handle
            .get_result(WorkflowGetResultOptions::default())
            .await
            .map_err(anyhow::Error::from)
    })
    .await
    .context("workers never completed RefreshAnimeWorkflow")??;
    ensure!(outcome.anime_id == anime_id);
    ensure!(outcome.final_outcome == Some(RefreshOutcome::Succeeded));
    Ok(())
}

const MAX_PORT_BIND_ATTEMPTS: usize = 3;

/// Starts a local Temporal dev server on a free port and returns it with its address.
pub async fn start_local_environment_on_free_port()
-> anyhow::Result<(WorkflowEnvironment<LocalServer>, String)> {
    retry_on_free_port(async |port| Ok(start_local_environment(Some(port)).await?)).await
}

/// Starts a dev server with `start_environment` on a free port and returns it with its address.
///
/// Retries with another port, since a parallel test can take the chosen port before Temporal
/// binds it.
pub async fn retry_on_free_port(
    start_environment: impl AsyncFn(u16) -> anyhow::Result<WorkflowEnvironment<LocalServer>>,
) -> anyhow::Result<(WorkflowEnvironment<LocalServer>, String)> {
    let mut last_error = None;
    for _ in 0..MAX_PORT_BIND_ATTEMPTS {
        let port = find_free_port()?;
        match start_environment(port).await {
            Ok(environment) => return Ok((environment, format!("127.0.0.1:{port}"))),
            Err(error) => last_error = Some(error),
        }
    }
    Err(anyhow::anyhow!(
        "failed to start local Temporal dev server after {MAX_PORT_BIND_ATTEMPTS} attempts: \
         {last_error:?}"
    ))
}
