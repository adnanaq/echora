//! Integration tests for the methods that load, save and read a work.

mod support;

use std::collections::{BTreeMap, BTreeSet};

use echora_domain::AnimeRelationType;
use echora_protos::enrichment_service_proto::v1::MergeAnimeResponse;
use echora_protos::postgres_service_proto::v1::postgres_service_server::PostgresService as _;
use echora_protos::postgres_service_proto::v1::{
    GetAnimeRequest, GetEpisodeAiringRequest, LoadAnimeRequest, SaveAnimeRequest, StorePageRequest,
};
use echora_protos::shared_proto::v1::{
    Anime, AnimeHiatus, AnimeRelationType as ProtoAnimeRelationType, AnimeType,
    EntityType as ProtoEntityType, PageKey as ProtoPageKey, PageSource as ProtoPageSource,
    RelatedAnimeList, RelationClaim,
};
use prost::Message as _;
use sqlx::PgPool;
use tonic::{Code, Request};
use uuid::Uuid;

use crate::support::{
    WORK_PAGE_ADDRESS, build_anime_save_request, build_listed_episode, build_main_response,
    build_page_key, build_service, build_store_page_request, build_stored_page,
    count_outbox_events, create_anime_with_pages, create_listed_episode, insert_correction,
    insert_unmerged_anime,
};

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

    assert_eq!(invalid_status.code(), Code::InvalidArgument);
    assert_eq!(missing_status.code(), Code::NotFound);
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
        anime.related_anime =
            std::collections::BTreeMap::from([("SEQUEL".to_owned(), RelatedAnimeList::default())]);
    }
    let related_anime_status = service
        .save_anime(Request::new(related_anime_set))
        .await
        .expect_err("related_anime is built by the read, not saved");

    assert_eq!(missing_status.code(), Code::InvalidArgument);
    assert_eq!(stale_status.code(), Code::Aborted);
    assert_eq!(related_anime_status.code(), Code::InvalidArgument);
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
        RelationClaim {
            provider: "mal".to_owned(),
            relation_type: ProtoAnimeRelationType::Sequel as i32,
            target_page: Some(build_page_key(ProtoEntityType::Anime, "3201")),
            source: "https://myanimelist.net/anime/3201/Sequel".to_owned(),
            title: "Sequel Work".to_owned(),
        },
        RelationClaim {
            provider: "mal".to_owned(),
            relation_type: ProtoAnimeRelationType::Other as i32,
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
        .map(|address| RelationClaim {
            provider: "animeschedule".to_owned(),
            relation_type: ProtoAnimeRelationType::Sequel as i32,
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
    assert_eq!(own_page_status.code(), Code::InvalidArgument);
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
    assert_eq!(missing_key_status.code(), Code::InvalidArgument);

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

/// A merge result the Enrichment Service produced from saved MAL and aniSearch pages of
/// One Piece, with its new episodes' IDs left empty.
///
/// `test_merge_anime_pages_real_mal_and_anisearch_one_piece_matches_recorded_merge` in
/// `tests/libs/enrichment/unit/pipeline/test_anime_merge.py` fails when the merge's output
/// changes. Record the file again with plain `pytest --regen-all` on that test, not
/// Pants, which writes into a copy of the tree. The test also writes
/// `merged_one_piece.txtpb`, the same message in protobuf text format, so a pull request
/// shows what changed in the recording.
const RECORDED_ONE_PIECE_MERGE: &[u8] = include_bytes!("fixtures/merged_one_piece.binpb");

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn save_anime_recorded_merge_of_real_pages_reads_back_as_merged(pool: PgPool) {
    let merged = MergeAnimeResponse::decode(RECORDED_ONE_PIECE_MERGE)
        .expect("the recorded merge result decodes");
    let merged_anime = merged.anime.clone().expect("the merge result holds a work");
    let anime_id = Uuid::parse_str(&merged_anime.id).expect("the recorded work ID is a UUID");
    let service = build_service(pool.clone());
    let source_pages = merged
        .page_sources
        .iter()
        .map(|page_source| page_source.page_key.clone().expect("a page key"))
        .collect();
    create_anime_with_pages(&service, anime_id, source_pages).await;
    let mut episodes = merged.episodes.clone();
    for episode in &mut episodes {
        episode.episode_id = Uuid::now_v7().to_string();
    }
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
            let relation_type =
                AnimeRelationType::try_from(claim.relation_type).expect("a known relation type");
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

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_anime_merged_anime_returns_anime(pool: PgPool) {
    let service = build_service(pool.clone());
    let (anime_id, _) = create_listed_episode(&service, &pool).await;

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
}

#[sqlx::test(migrations = "../postgres_db/migrations")]
async fn get_anime_unmerged_or_malformed_id_returns_error_status(pool: PgPool) {
    let service = build_service(pool.clone());
    let anime_id = insert_unmerged_anime(&pool).await;

    let unmerged_status = service
        .get_anime(Request::new(GetAnimeRequest {
            anime_id: anime_id.to_string(),
        }))
        .await
        .expect_err("unmerged anime must be NotFound");
    let malformed_status = service
        .get_anime(Request::new(GetAnimeRequest {
            anime_id: "bad-uuid".to_owned(),
        }))
        .await
        .expect_err("bad uuid");

    assert_eq!(unmerged_status.code(), Code::NotFound);
    assert_eq!(malformed_status.code(), Code::InvalidArgument);
}
