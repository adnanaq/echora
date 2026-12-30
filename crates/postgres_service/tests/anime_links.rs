//! Integration tests for the methods that create, relink, find and delete works.

mod support;

use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    CreateAnimeRequest, DeleteAnimeRequest, FindEntitiesByPagesRequest, NewAnime, PageMove,
    RelinkPagesRequest,
};
use echora_protos::shared_proto::v1::{EntityType as ProtoEntityType, PageKey as ProtoPageKey};
use sqlx::PgPool;
use tonic::{Code, Request};
use uuid::Uuid;

use crate::support::{build_page_key, build_service};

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
        Code::InvalidArgument
    );

    for invalid_create in [
        CreateAnimeRequest {
            new_works: vec![NewAnime {
                anime_id: "bad-uuid".to_owned(),
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            }],
        },
        CreateAnimeRequest {
            new_works: vec![NewAnime {
                anime_id: Uuid::nil().to_string(),
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            }],
        },
        CreateAnimeRequest {
            new_works: vec![NewAnime {
                anime_id: "550e8400-e29b-41d4-a716-446655440000".to_owned(),
                source_pages: Vec::new(),
                partial_source_pages: Vec::new(),
            }],
        },
        CreateAnimeRequest {
            new_works: vec![NewAnime {
                anime_id: valid_uuid.clone(),
                source_pages: vec![invalid_page.clone()],
                partial_source_pages: Vec::new(),
            }],
        },
        CreateAnimeRequest {
            new_works: vec![NewAnime {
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
            Code::InvalidArgument
        );
    }

    for invalid_relink in [
        RelinkPagesRequest {
            page_moves: vec![PageMove {
                page_key: None,
                from_anime_id: String::new(),
                to_anime_id: valid_uuid.clone(),
                is_partial_source: false,
            }],
            page_renames: Vec::new(),
            create_anime_ids: Vec::new(),
        },
        RelinkPagesRequest {
            page_moves: vec![PageMove {
                page_key: Some(invalid_page),
                from_anime_id: String::new(),
                to_anime_id: valid_uuid.clone(),
                is_partial_source: false,
            }],
            page_renames: Vec::new(),
            create_anime_ids: Vec::new(),
        },
        RelinkPagesRequest {
            page_moves: vec![PageMove {
                page_key: Some(valid_page.clone()),
                from_anime_id: "bad-from".to_owned(),
                to_anime_id: valid_uuid.clone(),
                is_partial_source: false,
            }],
            page_renames: Vec::new(),
            create_anime_ids: Vec::new(),
        },
        RelinkPagesRequest {
            page_moves: vec![PageMove {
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
            Code::InvalidArgument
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
            Code::InvalidArgument
        );
    }
}
