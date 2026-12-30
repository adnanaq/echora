//! Integration tests for the methods that load, save and read a character.

mod support;

use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    GetCharacterRequest, LoadCharacterRequest, SaveCharacterRequest,
};
use echora_protos::shared_proto::v1::EntityType as ProtoEntityType;
use sqlx::PgPool;
use tonic::metadata::MetadataValue;
use tonic::{Code, Request};
use uuid::Uuid;

use crate::support::{
    TRACEPARENT_HEADER, WORK_PAGE_ADDRESS, build_character_save_request, build_page_key,
    build_service, build_store_page_request, count_outbox_events, insert_character_with_page,
    insert_correction,
};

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

    assert_eq!(invalid_status.code(), Code::InvalidArgument);
    assert_eq!(missing_status.code(), Code::NotFound);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn save_character_first_merge_stores_anime_page_and_keeps_traceparent(pool: PgPool) {
    let service = build_service(pool.clone());
    let character_id = insert_character_with_page(&pool, "40").await;
    let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    let mut character_save = Request::new(build_character_save_request(character_id));
    character_save
        .metadata_mut()
        .insert(TRACEPARENT_HEADER, MetadataValue::from_static(traceparent));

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

    assert_eq!(missing_status.code(), Code::InvalidArgument);
    assert_eq!(invalid_id_status.code(), Code::InvalidArgument);
    assert_eq!(unknown_status.code(), Code::NotFound);
    assert_eq!(stale_status.code(), Code::Aborted);
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_character_saved_character_returns_character(pool: PgPool) {
    let service = build_service(pool.clone());
    let character_id = insert_character_with_page(&pool, "1").await;
    service
        .save_character(Request::new(build_character_save_request(character_id)))
        .await
        .expect("save character");

    let got_character = service
        .get_character(Request::new(GetCharacterRequest {
            character_id: character_id.to_string(),
        }))
        .await
        .expect("get_character")
        .into_inner();

    assert_eq!(
        got_character
            .visible_character
            .and_then(|visible_character| visible_character.character)
            .expect("character")
            .name,
        "Monkey D. Luffy"
    );
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_character_missing_character_returns_not_found(pool: PgPool) {
    let service = build_service(pool);

    let status = service
        .get_character(Request::new(GetCharacterRequest {
            character_id: Uuid::now_v7().to_string(),
        }))
        .await
        .expect_err("missing character");

    assert_eq!(status.code(), Code::NotFound);
}
