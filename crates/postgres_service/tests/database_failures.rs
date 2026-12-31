//! Integration tests for unreadable stored data and a database that does not answer.

mod support;

use chrono::Utc;
use echora_domain::Provider;
use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    ApprovalDecision as ProtoApprovalDecision, CreateAnimeRequest, DecideApprovalRequest,
    DeleteAnimeRequest, DueCursor as ProtoDueCursor, FindEntitiesByPagesRequest, GetAnimeRequest,
    GetCharacterRequest, GetEpisodeAiringRequest, GetEpisodeRequest, ListAnimeSourcePagesRequest,
    ListDueEntitiesRequest, ListDuePagesRequest, ListEntityVersionsRequest, ListEpisodesRequest,
    ListRequestedMergesRequest, ListUpcomingEpisodesRequest, LoadAnimeRequest,
    LoadCharacterRequest, LoadEpisodeRequest, LoadRefreshStateRequest, MarkEpisodeAiredRequest,
    NewAnime, PageMove, RecordRefreshRequest, RefreshOutcome as ProtoRefreshOutcome,
    RelinkPagesRequest, StorePageRequest,
};
use echora_protos::shared_proto::v1::EntityType as ProtoEntityType;
use postgres_db::{MAX_PAGE_BODY_BYTES, compress_page_body};
use sqlx::PgPool;
use tonic::{Code, Request, Status};
use uuid::Uuid;

use crate::support::{
    EPISODE_PAGE_ADDRESS, WORK_PAGE_ADDRESS, build_anime_save_request,
    build_character_save_request, build_episode_save_request, build_listed_episode,
    build_main_response, build_page_key, build_proto_timestamp, build_service,
    build_store_page_request, build_stored_page, create_anime_with_pages, create_listed_episode,
    insert_character_with_page, insert_unmerged_anime,
};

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
        assert_eq!(status.code(), Code::DataLoss, "{status}");
        assert!(status.message().starts_with("corrupt stored data: "));
        assert!(status.message().contains(&expected_field), "{status}");
    }
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn load_rpcs_unreadable_body_returns_data_loss_naming_page(pool: PgPool) {
    let service = build_service(pool.clone());
    let anime_id = Uuid::now_v7();
    let anime_page = build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS);
    create_anime_with_pages(&service, anime_id, vec![anime_page.clone()]).await;
    let (_, episode_id) = create_listed_episode(&service, &pool).await;
    let character_id = insert_character_with_page(&pool, "40").await;
    for page_key in [
        anime_page,
        build_page_key(ProtoEntityType::Episode, EPISODE_PAGE_ADDRESS),
        build_page_key(ProtoEntityType::Character, "40"),
    ] {
        service
            .store_page(build_store_page_request(page_key))
            .await
            .expect("store the page");
    }

    for (unreadable_body, expected_reason) in [
        (b"not gzip".to_vec(), "unexpected end of file"),
        (
            compress_page_body(&vec![0; MAX_PAGE_BODY_BYTES + 1]),
            "decompresses to more than 67108864 bytes",
        ),
    ] {
        sqlx::query("UPDATE provider_page_response SET body = $1")
            .bind(unreadable_body)
            .execute(&pool)
            .await
            .expect("damage the stored bodies");

        let refused_loads = [
            (
                service
                    .load_anime(Request::new(LoadAnimeRequest {
                        anime_id: anime_id.to_string(),
                    }))
                    .await
                    .err(),
                format!("mal:anime:{WORK_PAGE_ADDRESS}"),
            ),
            (
                service
                    .load_episode(Request::new(LoadEpisodeRequest {
                        episode_id: episode_id.to_string(),
                    }))
                    .await
                    .err(),
                format!("mal:episode:{EPISODE_PAGE_ADDRESS}"),
            ),
            (
                service
                    .load_character(Request::new(LoadCharacterRequest {
                        character_id: character_id.to_string(),
                    }))
                    .await
                    .err(),
                "mal:character:40".to_owned(),
            ),
        ];
        for (refused_status, page_text) in refused_loads {
            let status = refused_status.expect("the stored body is unreadable");
            assert_eq!(status.code(), Code::DataLoss, "{status}");
            assert_eq!(
                status.message(),
                format!(
                    "corrupt stored data: body of response \"main\" of page {page_text}: \
                     {expected_reason}"
                )
            );
        }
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
        assert_eq!(status.code(), Code::DataLoss, "{status}");
        assert_eq!(
            status.message(),
            format!("corrupt stored data: {stored_value}: {provider_reason}")
        );
    }
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn every_rpc_unreachable_database_returns_unavailable(_pool: PgPool) {
    let unreachable_pool = sqlx::postgres::PgPoolOptions::new()
        .acquire_timeout(std::time::Duration::from_millis(200))
        .connect_lazy("postgres://echora@127.0.0.1:1/echora")
        .expect("build lazy pool");
    let service = build_service(unreachable_pool);
    let entity_id = Uuid::now_v7().to_string();
    let due_request = |entity_type: ProtoEntityType| ListDueEntitiesRequest {
        entity_type: entity_type as i32,
        due_before: Some(build_proto_timestamp(Utc::now())),
        on_demand_refresh_age_years: 30,
        page_size: 10,
        previous_page_cursor: Some(ProtoDueCursor {
            next_refresh_at: Some(build_proto_timestamp(Utc::now())),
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
                new_works: vec![NewAnime {
                    anime_id: entity_id.clone(),
                    source_pages: vec![build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS)],
                    partial_source_pages: Vec::new(),
                }],
            }))
            .await
            .map(|_| ()),
        service
            .relink_pages(Request::new(RelinkPagesRequest {
                page_moves: vec![PageMove {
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
    for rpc_result in &statuses {
        let status = rpc_result.as_ref().expect_err("no database answers");
        assert_eq!(
            status.message(),
            "no database connection became free in time"
        );
    }
    let status_codes: Vec<Code> = statuses
        .into_iter()
        .map(|rpc_result| rpc_result.map_or_else(|status| status.code(), |()| Code::Ok))
        .collect();
    assert_eq!(status_codes, vec![Code::Unavailable; 28]);
}

/// Loads a work while another transaction holds its table, on connections that set `limit_name`
/// to 200 ms.
#[expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]
async fn load_locked_anime(pool: &PgPool, limit_name: &str) -> Status {
    let anime_id = insert_unmerged_anime(pool).await;
    let connect_options = pool.connect_options().as_ref().clone();
    let limited_pool = sqlx::postgres::PgPoolOptions::new()
        .connect_with(connect_options.options([(limit_name, "200")]))
        .await
        .expect("connect the limited pool");
    let mut lock_holder = pool.begin().await.expect("begin");
    sqlx::query("LOCK TABLE anime IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *lock_holder)
        .await
        .expect("lock the table");

    build_service(limited_pool)
        .load_anime(Request::new(LoadAnimeRequest {
            anime_id: anime_id.to_string(),
        }))
        .await
        .expect_err("the table stays locked")
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn load_anime_lock_timeout_returns_unavailable_naming_lock(pool: PgPool) {
    let status = load_locked_anime(&pool, "lock_timeout").await;

    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(
        status.message(),
        "database row or lock is held by another operation and was not released in time"
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn load_anime_statement_timeout_returns_deadline_exceeded(pool: PgPool) {
    let status = load_locked_anime(&pool, "statement_timeout").await;

    assert_eq!(status.code(), Code::DeadlineExceeded);
    assert_eq!(
        status.message(),
        "database query was canceled before it finished, usually because it passed its time limit"
    );
}
