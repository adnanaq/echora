//! Integration tests for stored pages, dead-page reviews and their settings.

mod support;

use std::collections::{HashMap, HashSet};

use chrono::{Duration, Utc};
use echora_domain::{EntityType, PageKey, Provider};
use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    ApprovalDecision as ProtoApprovalDecision, CreateAnimeRequest, DecideApprovalRequest,
    DecideApprovalResponse, NewAnime, StorePageRequest,
};
use echora_protos::shared_proto::v1::{
    EntityType as ProtoEntityType, PageKey as ProtoPageKey, StoredPage as ProtoStoredPage,
};
use postgres_service::read_providers_without_review;
use sqlx::PgPool;
use tonic::{Code, Request};
use uuid::Uuid;

use crate::support::{
    WORK_PAGE_ADDRESS, build_main_response, build_page_key, build_service,
    build_store_page_request, build_stored_page, to_proto_timestamp,
};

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

    assert_eq!(missing_status.code(), Code::InvalidArgument);
    assert_eq!(repeated_status.code(), Code::InvalidArgument);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn decide_approval_returns_changed_entities_and_refuses_repeated_decision(pool: PgPool) {
    let service = build_service(pool.clone());
    let work_page = build_page_key(ProtoEntityType::Anime, WORK_PAGE_ADDRESS);
    let anime_id = Uuid::now_v7().to_string();
    service
        .create_anime(Request::new(CreateAnimeRequest {
            new_works: vec![NewAnime {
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
                    fetched_at: Some(to_proto_timestamp(Utc::now() - Duration::days(days_ago))),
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
        assert_eq!(status.code(), Code::InvalidArgument);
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
    assert_eq!(repeated_status.code(), Code::FailedPrecondition);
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
        let page_key = PageKey::new(Provider::Mal, entity_type, address).expect("valid page key");

        let proto_page_key = ProtoPageKey::from(&page_key);

        assert_eq!(proto_page_key, build_page_key(proto_entity_type, address));
    }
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
