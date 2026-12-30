//! Integration tests for the methods that create, relink, find and delete works.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;
#[path = "../src/test_nats.rs"]
#[expect(dead_code, reason = "only the relay's own tests need empty streams")]
mod test_nats;

use std::net::SocketAddr;
use std::time::Duration;

use echora_protos::events_proto::v1::CatalogueEvent;
use echora_protos::postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
use echora_protos::postgres_service_proto::v1::postgres_service_server::{
    PostgresService as _, PostgresServiceServer,
};
use echora_protos::postgres_service_proto::v1::{
    CreateAnimeRequest, DeleteAnimeRequest, FindEntitiesByPagesRequest, GetAnimeRequest,
    ListAnimeSourcePagesRequest, NewAnime, PageMove, RelinkPagesRequest,
};
use echora_protos::shared_proto::v1::{
    Anime, AnimeRelationType, AnimeStatus, AnimeType, Character, CharacterRole,
    EntityType as ProtoEntityType, Ography, PageKey as ProtoPageKey, RelationClaim,
};
use event_bus::EventStream;
use opentelemetry::global;
use postgres_service::OutboxRelay;
use prost::Message as _;
use sqlx::PgPool;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tonic::transport::server::TcpIncoming;
use tonic::transport::{Endpoint, Server};
use tonic::{Code, Request};
use uuid::Uuid;

use crate::support::{
    build_anime_save_request, build_character_save_request, build_page_key, build_service,
    insert_character_with_page,
};
use crate::test_nats::{
    connect_test_jetstream, fetch_stream_messages_since, read_next_stream_sequence,
};

/// Waits until the relay has published every outbox row, and returns how many it published.
async fn wait_until_outbox_is_published(pool: &PgPool) -> i64 {
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let (published_count, waiting_count): (i64, i64) = sqlx::query_as(
                "SELECT count(published_at), count(*) - count(published_at) FROM outbox",
            )
            .fetch_one(pool)
            .await
            .expect("count the outbox rows");
            if waiting_count == 0 {
                return published_count;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the relay publishes every outbox row")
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

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn anime_links_end_to_end_grpc_and_nats_outbox_lifecycle(pool: PgPool) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral gRPC test port");
    let server_addr: SocketAddr = listener.local_addr().expect("read bound address");
    let incoming = TcpIncoming::from(listener);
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
                NewAnime {
                    anime_id: first_work_id.to_string(),
                    source_pages: vec![moved_page.clone()],
                    partial_source_pages: vec![partial_page.clone()],
                },
                NewAnime {
                    anime_id: second_work_id.to_string(),
                    source_pages: Vec::new(),
                    partial_source_pages: vec![partial_page.clone()],
                },
                NewAnime {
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
            new_works: vec![NewAnime {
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
    assert_eq!(malformed_list_status.code(), Code::InvalidArgument);
    let too_many_status = client
        .list_anime_source_pages(ListAnimeSourcePagesRequest {
            anime_ids: vec![first_work_id.to_string(); 1_001],
        })
        .await
        .expect_err("more than 1,000 works refused");
    assert_eq!(too_many_status.code(), Code::InvalidArgument);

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
            page_moves: vec![PageMove {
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
        Code::NotFound
    );

    // 6. Relay outbox rows to NATS JetStream and confirm events are published and readable.
    let (jetstream, _stream_guard) = connect_test_jetstream("postgres-service-e2e").await;
    let start_sequence = read_next_stream_sequence(&jetstream, EventStream::AnimeEvents).await;

    let relay_meter = global::meter("postgres-service-e2e");
    let outbox_relay = OutboxRelay::new(pool.clone(), jetstream.clone(), &relay_meter);
    let relay_task = tokio::spawn(outbox_relay.run());
    let published_count = wait_until_outbox_is_published(&pool).await;
    relay_task.abort();
    assert!(published_count >= 5);

    let mut deleted_event_seen = false;
    let mut relating_update_seen = false;
    let mut character_update_seen = false;

    let messages =
        fetch_stream_messages_since(&jetstream, EventStream::AnimeEvents, start_sequence, None)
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
