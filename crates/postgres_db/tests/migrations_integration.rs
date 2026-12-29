//! Integration tests verifying `postgres_db` migrations, page observations, and saves.

mod support;

use std::collections::BTreeSet;

use chrono::{DateTime, Duration, NaiveDate, NaiveTime, Utc};
use echora_domain::{
    AnimeImageType, AnimeRating, AnimeRelationType, AnimeSeason, AnimeStatus, AnimeType,
    ApprovalKind, CharacterRole, CompanyRole, EntityType, PageKey, Provider,
    SourceMaterialRelationType, SourceMaterialType,
};
use echora_protos::shared_proto::v1::StringList;
use postgres_db::{
    AnimeBroadcastInput, AnimeCompanyInput, AnimeContextualRankInput, AnimeDetailsInput,
    AnimeExternalSourceInput, AnimeHiatusInput, AnimeImageInput, AnimeRelationInput,
    AnimeRelationsAndGraphInput, AnimeScheduleAndStatsInput, AnimeSourceMaterialInput,
    AnimeStatisticsInput, AnimeStreamingSourceInput, AnimeThemeInput, AnimeThemeSongInput,
    AnimeTitleInput, AnimeTrailerInput, CompanyXrefInput, EpisodeRangeInput, Error, FetchOutcome,
    PageObservation, PageResponse, PageSource, SaveAnimeInput, SourceMaterialXrefInput,
    connect_pool, link_anime_source_page, load_anime, record_page_observation, run_migrations,
    save_anime,
};
use prost::Message as _;
use sqlx::{AssertSqlSafe, ConnectOptions as _, PgPool};
use url::Url;
use uuid::Uuid;

use crate::support::{TestEventEncoder, build_defined_term};

#[sqlx::test(migrations = false)]
async fn lookup_and_name_tables_migrate_and_seed_expected_rows(pool: PgPool) -> Result<(), Error> {
    let database_url = pool.connect_options().to_url_lossy();
    run_migrations(database_url.as_str()).await?;
    run_migrations(database_url.as_str()).await?;

    let provider_count = sqlx::query_scalar!("SELECT COUNT(*) FROM provider")
        .fetch_one(&pool)
        .await?;
    assert_eq!(provider_count, Some(12));

    let extra_providers = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM provider WHERE value IN ('ann', 'livechart', 'simkl', 'animecountdown')"
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(extra_providers, Some(4));

    let stored_providers: BTreeSet<Provider> = sqlx::query_scalar("SELECT value FROM provider")
        .fetch_all(&pool)
        .await?
        .into_iter()
        .collect();
    assert_eq!(stored_providers, BTreeSet::from(Provider::ALL));
    let stored_entity_types: BTreeSet<EntityType> =
        sqlx::query_scalar("SELECT value FROM entity_type")
            .fetch_all(&pool)
            .await?
            .into_iter()
            .collect();
    assert_eq!(stored_entity_types, BTreeSet::from(EntityType::ALL));

    let stored_approval_kinds: BTreeSet<ApprovalKind> =
        sqlx::query_scalar("SELECT value FROM approval_kind")
            .fetch_all(&pool)
            .await?
            .into_iter()
            .collect();
    assert_eq!(stored_approval_kinds, BTreeSet::from(ApprovalKind::ALL));

    let graph_edge_shape_count = sqlx::query_scalar!("SELECT COUNT(*) FROM graph_edge_shape")
        .fetch_one(&pool)
        .await?;
    assert_eq!(graph_edge_shape_count, Some(27));

    let shared_name_table_count = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM information_schema.tables
         WHERE table_schema = 'public'
           AND table_name IN ('genre', 'tag', 'demographic', 'content_warning', 'trait', 'atmosphere', 'mood')"
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(shared_name_table_count, Some(7));

    let code_table_count = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM information_schema.tables
         WHERE table_schema = 'public' AND table_name IN ('language', 'country')"
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(code_table_count, Some(0));

    let feel_types = sqlx::query_scalar!("SELECT value FROM feel_type ORDER BY value")
        .fetch_all(&pool)
        .await?;
    assert_eq!(feel_types, vec!["atmosphere", "mood"]);

    let feel_and_spoiler_table_count = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM information_schema.tables
         WHERE table_schema = 'public'
           AND table_name IN (
               'anime_atmosphere',
               'anime_mood',
               'anime_feel_proposal',
               'feel_proposed_term_review',
               'character_spoiler_attribute'
           )"
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(feel_and_spoiler_table_count, Some(5));

    let character_roles_by_strength =
        sqlx::query_scalar!("SELECT value FROM character_role ORDER BY rank")
            .fetch_all(&pool)
            .await?;
    assert_eq!(
        character_roles_by_strength,
        vec!["MAIN", "SUPPORTING", "BACKGROUND", "UNKNOWN"]
    );

    let duplicate_sqlx_err = sqlx::query("INSERT INTO anime_type VALUES ('TV')")
        .execute(&pool)
        .await
        .expect_err("duplicate lookup insert must fail");
    let duplicate_err = Error::from(duplicate_sqlx_err);
    assert!(duplicate_err.is_unique_violation());

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn lookup_enums_hold_exactly_the_values_of_their_tables(pool: PgPool) -> Result<(), Error> {
    let lookup_enums: [(&str, Vec<&str>); 10] = [
        ("anime_type", AnimeType::ALL.map(Into::into).to_vec()),
        ("anime_status", AnimeStatus::ALL.map(Into::into).to_vec()),
        ("anime_rating", AnimeRating::ALL.map(Into::into).to_vec()),
        ("anime_season", AnimeSeason::ALL.map(Into::into).to_vec()),
        (
            "source_material_type",
            SourceMaterialType::ALL.map(Into::into).to_vec(),
        ),
        (
            "character_role",
            CharacterRole::ALL.map(Into::into).to_vec(),
        ),
        ("company_role", CompanyRole::ALL.map(Into::into).to_vec()),
        (
            "anime_relation_type",
            AnimeRelationType::ALL.map(Into::into).to_vec(),
        ),
        (
            "source_material_relation_type",
            SourceMaterialRelationType::ALL.map(Into::into).to_vec(),
        ),
        (
            "anime_image_type",
            AnimeImageType::ALL.map(Into::into).to_vec(),
        ),
    ];
    for (lookup_table, mut lookup_texts) in lookup_enums {
        let stored_texts: Vec<String> = sqlx::query_scalar(AssertSqlSafe(format!(
            "SELECT value FROM {lookup_table} ORDER BY value COLLATE \"C\""
        )))
        .fetch_all(&pool)
        .await?;
        lookup_texts.sort_unstable();
        assert_eq!(stored_texts, lookup_texts, "{lookup_table}");
    }
    Ok(())
}

/// Every language code the canonical model produced from the providers' cached pages,
/// plus the tag shapes BCP 47 allows beyond them: variants, extensions and private use.
const STANDARDIZED_LANGUAGE_CODES: [&str; 72] = [
    "af",
    "ar",
    "bg",
    "bn",
    "ca",
    "cs",
    "da",
    "de",
    "de-1996",
    "el",
    "en",
    "en-u-ca-gregory",
    "eo",
    "es",
    "es-419",
    "et",
    "fa",
    "fi",
    "fil",
    "fr",
    "gl",
    "he",
    "he-Latn",
    "hi",
    "hr",
    "hu",
    "id",
    "is",
    "it",
    "ja",
    "ja-JP-u-ca-japanese",
    "ja-Latn",
    "ko",
    "ko-Latn",
    "kr",
    "lt",
    "lv",
    "mis",
    "mn",
    "ms",
    "nan",
    "nl",
    "no",
    "pl",
    "pt",
    "pt-BR",
    "ro",
    "ru",
    "sk",
    "sl",
    "sl-biske-rozaj",
    "sq",
    "sr",
    "sv",
    "ta",
    "te",
    "th",
    "th-Latn",
    "tr",
    "tt",
    "uk",
    "und",
    "ur",
    "vi",
    "x-jat",
    "x-klingon",
    "xh",
    "zh",
    "zh-Hans",
    "zh-Hant",
    "zh-Hant-TW",
    "zh-Latn",
];

/// Language codes no canonical tag takes: provider spellings, wrong case, extended
/// language subtags and broken separators.
const NON_CANONICAL_LANGUAGE_CODES: [&str; 13] = [
    "", "Japanese", "JP", "ja_JP", "ja-jp", "zh-hant", "EN", "zh-nan", "en-", "en--US", "x", " ja",
    "ja ",
];

async fn cast_to_domain(pool: &PgPool, domain: &str, code: &str) -> Result<String, Error> {
    let cast_statement = format!("SELECT $1::text::{domain}::text");
    Ok(sqlx::query_scalar(AssertSqlSafe(cast_statement.as_str()))
        .bind(code)
        .fetch_one(pool)
        .await?)
}

#[sqlx::test(migrations = "./migrations")]
async fn language_and_country_domains_accept_standard_codes_and_refuse_others(pool: PgPool) {
    for language_code in STANDARDIZED_LANGUAGE_CODES {
        assert_eq!(
            cast_to_domain(&pool, "language_code", language_code)
                .await
                .unwrap_or_else(|cast_error| panic!(
                    "{language_code:?} should be a language_code: {cast_error}"
                )),
            language_code
        );
    }
    for language_code in NON_CANONICAL_LANGUAGE_CODES {
        let cast_error = cast_to_domain(&pool, "language_code", language_code)
            .await
            .expect_err(&format!("{language_code:?} should not be a language_code"));
        assert!(
            cast_error.is_invalid_argument(),
            "{language_code:?}: {cast_error}"
        );
        assert!(
            cast_error.to_string().contains("language_code"),
            "{language_code:?}: {cast_error}"
        );
    }

    for country_code in ["JP", "CN", "KR", "TW", "GB"] {
        assert_eq!(
            cast_to_domain(&pool, "country_code", country_code)
                .await
                .expect("an upper-case ISO 3166-1 alpha-2 code is a country_code"),
            country_code
        );
    }
    for country_code in ["", "jp", "Jp", "JPN", "J1", "419", " JP"] {
        let cast_error = cast_to_domain(&pool, "country_code", country_code)
            .await
            .expect_err(&format!("{country_code:?} should not be a country_code"));
        assert!(
            cast_error.is_invalid_argument(),
            "{country_code:?}: {cast_error}"
        );
    }
}

#[tokio::test]
async fn connect_pool_rejects_invalid_database_url() {
    let err =
        (connect_pool("not-a-postgres-url", 1).await).expect_err("invalid database URL must fail");
    assert!(err.is_database());
}

#[sqlx::test(migrations = "./migrations")]
async fn store_page_updates_hashes_and_ignores_stale_fetches(pool: PgPool) -> Result<(), Error> {
    let test_address = "999999001";

    // Fetch times may not lie ahead of the database clock, so each timeline starts a week back.
    let t0 = Utc::now() - Duration::days(7);
    let page_key =
        PageKey::new(Provider::Mal, EntityType::Anime, test_address).expect("valid page key");
    let response = PageResponse {
        request_name: "main".to_owned(),
        content_type: "application/json".to_owned(),
        body: br#"{"id":999999001}"#.to_vec(),
    };

    let first = record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0,
            outcome: FetchOutcome::Success {
                responses: vec![response.clone()],
            },
        },
    )
    .await?;
    assert!(first.has_changed);

    let same = record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::minutes(5),
            outcome: FetchOutcome::Success {
                responses: vec![response.clone()],
            },
        },
    )
    .await?;
    assert!(!same.has_changed);

    let older = record_page_observation(
        &pool,
        PageObservation {
            page_key,
            observed_at: t0 - Duration::minutes(5),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    body: b"older".to_vec(),
                    ..response
                }],
            },
        },
    )
    .await?;
    assert!(!older.has_changed);

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn store_page_tracks_failures_and_dead_page_reviews(pool: PgPool) -> Result<(), Error> {
    let test_address = "999999002";
    // Fetch times may not lie ahead of the database clock, so each timeline starts a week back.
    let t0 = Utc::now() - Duration::days(7);
    let page_key =
        PageKey::new(Provider::Mal, EntityType::Anime, test_address).expect("valid page key");

    let failed = record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0,
            outcome: FetchOutcome::Failed,
        },
    )
    .await?;
    assert!(!failed.has_changed);

    let failures = sqlx::query_scalar!(
        "SELECT fetch_failures FROM provider_page WHERE provider = 'mal' AND entity_type = 'anime' AND address = $1",
        test_address
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(failures, 1);

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::minutes(20),
            outcome: FetchOutcome::NotFound {
                require_review: true,
            },
        },
    )
    .await?;
    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::days(2),
            outcome: FetchOutcome::NotFound {
                require_review: true,
            },
        },
    )
    .await?;
    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::days(2) + Duration::hours(1),
            outcome: FetchOutcome::NotFound {
                require_review: true,
            },
        },
    )
    .await?;

    let approval_count = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM approval_request request
         JOIN dead_page_review review ON review.approval_request_id = request.id
         WHERE request.kind = 'dead_page' AND request.status = 'open' AND review.approval_status = 'open'
           AND review.provider = 'mal' AND review.entity_type = 'anime' AND review.address = $1",
        test_address
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(approval_count, Some(1));
    assert_eq!(
        read_dead_page_review_states(&pool).await?,
        [("open".to_owned(), "open".to_owned())]
    );

    let direct = record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::days(3),
            outcome: FetchOutcome::NotFound {
                require_review: false,
            },
        },
    )
    .await?;
    assert!(direct.has_changed);

    let is_dead = sqlx::query_scalar!(
        "SELECT is_dead FROM provider_page WHERE provider = 'mal' AND entity_type = 'anime' AND address = $1",
        test_address
    )
    .fetch_one(&pool)
    .await?;
    assert!(is_dead);
    assert_eq!(
        read_dead_page_review_states(&pool).await?,
        [("approved".to_owned(), "approved".to_owned())]
    );

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn store_page_closes_open_dead_page_approval_on_recovery(pool: PgPool) -> Result<(), Error> {
    let test_address = "999999004";
    // Fetch times may not lie ahead of the database clock, so each timeline starts a week back.
    let t0 = Utc::now() - Duration::days(7);
    let page_key =
        PageKey::new(Provider::Mal, EntityType::Anime, test_address).expect("valid page key");

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0,
            outcome: FetchOutcome::NotFound {
                require_review: true,
            },
        },
    )
    .await?;
    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::days(2),
            outcome: FetchOutcome::NotFound {
                require_review: true,
            },
        },
    )
    .await?;

    let recovered = record_page_observation(
        &pool,
        PageObservation {
            page_key,
            observed_at: t0 + Duration::days(3),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"id":999999004}"#.to_vec(),
                }],
            },
        },
    )
    .await?;
    assert!(recovered.has_changed);

    let open_approvals_after_recovery = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM approval_request request
         JOIN dead_page_review review ON review.approval_request_id = request.id
         WHERE request.kind = 'dead_page' AND request.status = 'open' AND review.approval_status = 'open'
           AND review.provider = 'mal' AND review.entity_type = 'anime' AND review.address = $1",
        test_address
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(open_approvals_after_recovery, Some(0));
    assert_eq!(
        read_dead_page_review_states(&pool).await?,
        [("rejected".to_owned(), "rejected".to_owned())]
    );

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn store_page_ignores_stale_success_after_not_found(pool: PgPool) -> Result<(), Error> {
    let test_address = "999999003";

    // Fetch times may not lie ahead of the database clock, so each timeline starts a week back.
    let t0 = Utc::now() - Duration::days(7);
    let page_key =
        PageKey::new(Provider::Mal, EntityType::Anime, test_address).expect("valid page key");

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0,
            outcome: FetchOutcome::NotFound {
                require_review: false,
            },
        },
    )
    .await?;

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::days(2),
            outcome: FetchOutcome::NotFound {
                require_review: false,
            },
        },
    )
    .await?;

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0 + Duration::days(2),
            outcome: FetchOutcome::NotFound {
                require_review: false,
            },
        },
    )
    .await?;

    let stale_fetch_outcome = record_page_observation(
        &pool,
        PageObservation {
            page_key,
            observed_at: t0 + Duration::days(1),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"id":999999003}"#.to_vec(),
                }],
            },
        },
    )
    .await?;
    assert!(!stale_fetch_outcome.has_changed);

    let missing_answers = sqlx::query_scalar!(
        "SELECT missing_answers FROM provider_page WHERE provider = 'mal' AND entity_type = 'anime' AND address = $1",
        test_address
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(missing_answers, 2);

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn load_and_save_anime_enforce_versions_hashes_visibility_and_outbox(
    pool: PgPool,
) -> Result<(), Error> {
    let anime_id = Uuid::now_v7();
    let source_address = "999999010";
    let partial_address = "999999011";

    record_page_observation(
        &pool,
        PageObservation {
            page_key: PageKey::new(Provider::Mal, EntityType::Anime, source_address)
                .expect("valid page key"),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"mal_id":999999010}"#.to_vec(),
                }],
            },
        },
    )
    .await?;

    record_page_observation(
        &pool,
        PageObservation {
            page_key: PageKey::new(Provider::AniList, EntityType::Anime, partial_address)
                .expect("valid page key"),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Failed,
        },
    )
    .await?;

    sqlx::query!(
        "INSERT INTO anime (id, merge_requested_at) VALUES ($1, now())",
        anime_id
    )
    .execute(&pool)
    .await?;

    let visible_before = sqlx::query_scalar!(
        "SELECT EXISTS(SELECT 1 FROM anime_visible WHERE id = $1)",
        anime_id
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(visible_before, Some(false));

    sqlx::query!(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', $2)",
        anime_id,
        source_address,
    )
    .execute(&pool)
    .await?;
    sqlx::query!(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'anilist', 'anime', $2)",
        anime_id,
        partial_address,
    )
    .execute(&pool)
    .await?;

    sqlx::query!(
        "INSERT INTO anime_field_correction (anime_id, field_name, value_message, value, approved_by)
         VALUES ($1, 'episode_count', 'type.googleapis.com/google.protobuf.Int32Value', $2, 'reviewer')",
        anime_id,
        &b"\x08\x4a"[..],
    )
    .execute(&pool)
    .await?;

    let loaded_anime = load_anime(&pool, anime_id).await?;
    assert_eq!(loaded_anime.version, 1);
    assert_eq!(loaded_anime.source_pages.len(), 1);
    assert_eq!(
        loaded_anime.source_pages[0].responses[0].body,
        br#"{"mal_id":999999010}"#
    );
    assert_eq!(loaded_anime.partial_source_pages.len(), 1);
    assert_eq!(
        loaded_anime.partial_source_pages[0].address().as_str(),
        partial_address
    );
    assert_eq!(loaded_anime.corrections.len(), 1);
    assert_eq!(loaded_anime.corrections[0].field_name, "episode_count");

    let first_input = SaveAnimeInput {
        anime_id,
        expected_version: 1,
        title: "Monster".to_owned(),
        title_english: Some("Monster".to_owned()),
        title_japanese: Some("モンスター".to_owned()),
        anime_type: AnimeType::Tv,
        status: AnimeStatus::Ongoing,
        rating: AnimeRating::R,
        season: Some(AnimeSeason::Spring),
        source_material: Some(SourceMaterialType::Manga),
        year: Some(2004),
        month: Some(4),
        episode_count: 74,
        duration_seconds: Some(1440),
        is_nsfw: Some(false),
        country_of_origin: Some("JP".to_owned()),
        aired_from: None,
        aired_to: None,
        score_weighted: Some(8.88),
        score_mean: Some(8.80),
        score_median: Some(9.00),
        merged_record_hash: "hash-v1".to_owned(),
        merge_version: 1,
        traceparent: Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_owned()),
        page_sources: Vec::new(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput::default(),
        schedule_and_stats: AnimeScheduleAndStatsInput::default(),
        relations_and_graph: AnimeRelationsAndGraphInput::default(),
        episodes: Vec::new(),
    };

    let first_save = save_anime(&pool, &first_input, &TestEventEncoder).await?;
    assert!(first_save.has_changed);
    assert_eq!(first_save.version, 2);

    let visible_after = sqlx::query_scalar!(
        "SELECT EXISTS(SELECT 1 FROM anime_visible WHERE id = $1)",
        anime_id
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(visible_after, Some(true));

    let merge_requested = sqlx::query_scalar!(
        "SELECT merge_requested_at FROM anime WHERE id = $1",
        anime_id
    )
    .fetch_one(&pool)
    .await?;
    assert!(merge_requested.is_none());

    let created_subjects: Vec<String> = sqlx::query_scalar!(
        "SELECT subject FROM outbox WHERE entity_id = $1 ORDER BY created_at",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(created_subjects, vec!["anime.created"]);

    sqlx::query!(
        "UPDATE anime SET merge_requested_at = now() WHERE id = $1",
        anime_id
    )
    .execute(&pool)
    .await?;

    let noop_input = SaveAnimeInput {
        expected_version: 2,
        ..first_input.clone()
    };
    let noop_save = save_anime(&pool, &noop_input, &TestEventEncoder).await?;
    assert!(!noop_save.has_changed);
    assert_eq!(noop_save.version, 2);

    let merge_requested_after_noop = sqlx::query_scalar!(
        "SELECT merge_requested_at FROM anime WHERE id = $1",
        anime_id
    )
    .fetch_one(&pool)
    .await?;
    assert!(merge_requested_after_noop.is_none());

    let conflict_err = save_anime(&pool, &first_input, &TestEventEncoder)
        .await
        .expect_err("stale expected_version must fail");
    assert!(conflict_err.is_version_conflict());

    let status_change_input = SaveAnimeInput {
        expected_version: 2,
        status: AnimeStatus::Finished,
        merged_record_hash: "hash-v2".to_owned(),
        ..first_input
    };
    let second_save = save_anime(&pool, &status_change_input, &TestEventEncoder).await?;
    assert!(second_save.has_changed);
    assert_eq!(second_save.version, 3);

    let all_subjects: Vec<String> = sqlx::query_scalar!(
        "SELECT subject FROM outbox WHERE entity_id = $1 ORDER BY id",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(
        all_subjects,
        vec![
            "anime.created",
            "anime.updated",
            "notification.anime.status.changed"
        ]
    );

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn store_page_bumps_linked_anime_version_and_blocks_stale_save(
    pool: PgPool,
) -> Result<(), Error> {
    let anime_id = Uuid::now_v7();
    let page_address = "999999012";
    let page_key =
        PageKey::new(Provider::Mal, EntityType::Anime, page_address).expect("valid page key");
    // Fetch times may not lie ahead of the database clock, so each timeline starts a week back.
    let t0 = Utc::now() - Duration::days(7);

    record_page_observation(
        &pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: t0,
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"mal_id":999999012,"title":"V1"}"#.to_vec(),
                }],
            },
        },
    )
    .await?;

    sqlx::query!("INSERT INTO anime (id) VALUES ($1)", anime_id)
        .execute(&pool)
        .await?;
    sqlx::query!(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', $2)",
        anime_id,
        page_address
    )
    .execute(&pool)
    .await?;

    let loaded_anime = load_anime(&pool, anime_id).await?;
    assert_eq!(loaded_anime.version, 1);

    let updated_page = record_page_observation(
        &pool,
        PageObservation {
            page_key,
            observed_at: t0 + Duration::minutes(5),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"mal_id":999999012,"title":"V2"}"#.to_vec(),
                }],
            },
        },
    )
    .await?;
    assert!(updated_page.has_changed);

    let (bumped_version, merge_requested_at): (i64, Option<chrono::DateTime<Utc>>) =
        sqlx::query_as("SELECT version, merge_requested_at FROM anime WHERE id = $1")
            .bind(anime_id)
            .fetch_one(&pool)
            .await?;
    assert_eq!(bumped_version, 2);
    assert!(merge_requested_at.is_some());

    let stale_err = save_anime(
        &pool,
        &SaveAnimeInput {
            anime_id,
            expected_version: loaded_anime.version,
            title: "V1".to_owned(),
            title_english: None,
            title_japanese: None,
            anime_type: AnimeType::Tv,
            status: AnimeStatus::Finished,
            rating: AnimeRating::Unknown,
            season: None,
            year: None,
            month: None,
            episode_count: 1,
            duration_seconds: None,
            source_material: None,
            country_of_origin: None,
            is_nsfw: Some(false),
            aired_from: None,
            aired_to: None,
            score_weighted: None,
            score_mean: None,
            score_median: None,
            merged_record_hash: "hash-v1".to_owned(),
            merge_version: 1,
            traceparent: None,
            page_sources: Vec::new(),
            partial_page_sources: Vec::new(),
            details: AnimeDetailsInput::default(),
            schedule_and_stats: AnimeScheduleAndStatsInput::default(),
            relations_and_graph: AnimeRelationsAndGraphInput::default(),
            episodes: Vec::new(),
        },
        &TestEventEncoder,
    )
    .await
    .expect_err("stale save after concurrent store_page must fail");
    assert!(stale_err.is_version_conflict());

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_replaces_names_classification_themes_and_images(
    pool: PgPool,
) -> Result<(), Error> {
    let anime_id = Uuid::now_v7();
    sqlx::query!(
        "INSERT INTO anime (id, title, type, status, merged_at, merged_record_hash)
         VALUES ($1, 'Monster', 'TV', 'FINISHED', now(), '1:details-v1')",
        anime_id
    )
    .execute(&pool)
    .await?;

    let first_input = SaveAnimeInput {
        anime_id,
        expected_version: 1,
        title: "Monster".to_owned(),
        title_english: None,
        title_japanese: None,
        anime_type: AnimeType::Tv,
        status: AnimeStatus::Finished,
        rating: AnimeRating::R,
        season: None,
        source_material: None,
        year: Some(2004),
        month: Some(4),
        episode_count: 74,
        duration_seconds: Some(1440),
        is_nsfw: Some(false),
        country_of_origin: Some("JP".to_owned()),
        aired_from: None,
        aired_to: None,
        score_weighted: None,
        score_mean: None,
        score_median: None,
        merged_record_hash: "5:details-v1".to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput {
            titles: vec![
                AnimeTitleInput {
                    language: "de".to_owned(),
                    title: "Monster DE".to_owned(),
                },
                AnimeTitleInput {
                    language: "fr".to_owned(),
                    title: "Monster FR".to_owned(),
                },
            ],
            synonyms: vec!["MONSTER".to_owned(), "MONSTER".to_owned()],
            genres: vec![
                build_defined_term("thriller", "Thriller", 1),
                build_defined_term("drama", "Drama", 1),
                build_defined_term("drama", "drama", 103),
            ],
            tags: vec![build_defined_term("crime", "Crime", 2)],
            demographics: vec![build_defined_term("seinen", "Seinen", 1)],
            content_warnings: vec![build_defined_term("violence", "Violence", 2)],
            themes: vec![AnimeThemeInput {
                defined_term: build_defined_term("psychological", "Psychological", 1),
                description: Some("Cat and mouse".to_owned()),
            }],
            images: vec![
                AnimeImageInput {
                    image_type: AnimeImageType::Cover,
                    url: "https://example.com/cover.jpg".to_owned(),
                },
                AnimeImageInput {
                    image_type: AnimeImageType::Poster,
                    url: "https://example.com/poster.jpg".to_owned(),
                },
            ],
        },
        schedule_and_stats: AnimeScheduleAndStatsInput::default(),
        relations_and_graph: AnimeRelationsAndGraphInput::default(),
        episodes: Vec::new(),
    };

    let first_save = save_anime(&pool, &first_input, &TestEventEncoder).await?;
    assert!(first_save.has_changed);
    assert_eq!(first_save.version, 2);

    let genre_matches: Vec<Uuid> = sqlx::query_scalar!(
        "SELECT anime_id FROM anime_genre WHERE genre_key = 'drama' AND anime_id = $1",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(genre_matches, vec![anime_id]);

    let tag_matches: Vec<Uuid> = sqlx::query_scalar!(
        "SELECT anime_id FROM anime_tag WHERE tag_key = 'crime' AND anime_id = $1",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(tag_matches, vec![anime_id]);

    let demographic_matches: Vec<Uuid> = sqlx::query_scalar!(
        "SELECT anime_id FROM anime_demographic WHERE demographic_key = 'seinen' AND anime_id = $1",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(demographic_matches, vec![anime_id]);

    let warning_matches: Vec<Uuid> = sqlx::query_scalar!(
        "SELECT anime_id FROM anime_content_warning WHERE content_warning_key = 'violence' AND anime_id = $1",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(warning_matches, vec![anime_id]);

    let second_input = SaveAnimeInput {
        expected_version: 2,
        merged_record_hash: "details-v2".to_owned(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput {
            titles: vec![AnimeTitleInput {
                language: "es".to_owned(),
                title: "Monster ES".to_owned(),
            }],
            synonyms: vec!["Dr. Tenma".to_owned()],
            genres: vec![build_defined_term("mystery", "Mystery", 1)],
            tags: vec![build_defined_term("police", "Police", 2)],
            demographics: Vec::new(),
            content_warnings: Vec::new(),
            themes: vec![AnimeThemeInput {
                defined_term: build_defined_term("medical", "Medical", 1),
                description: None,
            }],
            images: vec![AnimeImageInput {
                image_type: AnimeImageType::Banner,
                url: "https://example.com/banner.jpg".to_owned(),
            }],
        },
        ..first_input
    };

    let second_save = save_anime(&pool, &second_input, &TestEventEncoder).await?;
    assert!(second_save.has_changed);
    assert_eq!(second_save.version, 3);

    let title_langs: Vec<String> = sqlx::query_scalar!(
        "SELECT language FROM anime_title WHERE anime_id = $1 ORDER BY language",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(title_langs, vec!["es"]);

    let synonyms: Vec<String> = sqlx::query_scalar!(
        "SELECT synonym FROM anime_synonym WHERE anime_id = $1 ORDER BY synonym",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(synonyms, vec!["Dr. Tenma"]);

    let genres: Vec<String> = sqlx::query_scalar!(
        "SELECT genre_key FROM anime_genre WHERE anime_id = $1 ORDER BY genre_key",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(genres, vec!["mystery"]);

    let tags: Vec<String> = sqlx::query_scalar!(
        "SELECT tag_key FROM anime_tag WHERE anime_id = $1 ORDER BY tag_key",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(tags, vec!["police"]);

    let demographics_count: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM anime_demographic WHERE anime_id = $1",
        anime_id
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(demographics_count, 0);

    let warnings_count: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM anime_content_warning WHERE anime_id = $1",
        anime_id
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(warnings_count, 0);

    let theme_keys: Vec<String> = sqlx::query_scalar!(
        "SELECT theme_key FROM anime_theme WHERE anime_id = $1 ORDER BY theme_key",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(theme_keys, vec!["medical"]);

    let image_types: Vec<String> = sqlx::query_scalar!(
        "SELECT image_type FROM anime_image WHERE anime_id = $1 ORDER BY image_type",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(image_types, vec!["banner"]);

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_stores_songs_links_streaming_stats_broadcast_and_hiatus(
    pool: PgPool,
) -> Result<(), Error> {
    let anime_id = Uuid::now_v7();
    sqlx::query!("INSERT INTO anime (id) VALUES ($1)", anime_id)
        .execute(&pool)
        .await?;

    let hiatus_start = NaiveDate::from_ymd_opt(2024, 5, 1).expect("valid hiatus_start date");
    let hiatus_end = NaiveDate::from_ymd_opt(2024, 5, 15).expect("valid hiatus_end date");
    let jp_time = NaiveTime::from_hms_opt(0, 30, 0).expect("valid jp_time");

    let first_input = SaveAnimeInput {
        anime_id,
        expected_version: 1,
        title: "Monster".to_owned(),
        title_english: None,
        title_japanese: None,
        anime_type: AnimeType::Tv,
        status: AnimeStatus::Ongoing,
        rating: AnimeRating::R,
        season: Some(AnimeSeason::Spring),
        source_material: Some(SourceMaterialType::Manga),
        year: Some(2004),
        month: Some(4),
        episode_count: 74,
        duration_seconds: Some(1440),
        is_nsfw: Some(false),
        country_of_origin: Some("JP".to_owned()),
        aired_from: None,
        aired_to: None,
        score_weighted: None,
        score_mean: None,
        score_median: None,
        merged_record_hash: "extended-v1".to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput::default(),
        schedule_and_stats: AnimeScheduleAndStatsInput {
            opening_themes: vec![AnimeThemeSongInput {
                title: "Grain".to_owned(),
                artist: Some("Kuniaki Haishima".to_owned()),
                episode_ranges: vec![EpisodeRangeInput {
                    range_start: 1,
                    range_end: Some(74),
                }],
            }],
            ending_themes: Vec::new(),
            trailers: vec![AnimeTrailerInput {
                source: "https://youtube.com/watch?v=1".to_owned(),
                title: Some("PV 1".to_owned()),
                thumbnail_source: None,
            }],
            external_sources: vec![AnimeExternalSourceInput {
                source: "https://official.example.com".to_owned(),
                platform: "Official Site".to_owned(),
                label: Some("JP".to_owned()),
                language: Some("ja".to_owned()),
            }],
            streaming_sources: vec![AnimeStreamingSourceInput {
                platform: "Netflix".to_owned(),
                source: "https://netflix.com/title/1".to_owned(),
                region: Some("US".to_owned()),
                is_free: Some(false),
                is_premium_required: Some(true),
                has_dub: Some(true),
                subtitle_languages: vec!["en".to_owned(), "es".to_owned()],
            }],
            statistics: vec![AnimeStatisticsInput {
                provider: Provider::Mal,
                score: Some(8.88),
                scored_by: Some(400_000),
                members: Some(1_100_000),
                favorites: Some(50_000),
                rank: Some(25),
                popularity: Some(120),
                contextual_ranks: vec![AnimeContextualRankInput {
                    context: "highest rated".to_owned(),
                    rank: 1,
                    is_all_time: Some(true),
                    format: Some("TV".to_owned()),
                    season: Some(AnimeSeason::Spring),
                    year: Some(2004),
                }],
            }],
            broadcast: Some(AnimeBroadcastInput {
                weekday: Some(3),
                timezone: Some("Asia/Tokyo".to_owned()),
                jp_time: Some(jp_time),
                sub_time: None,
                dub_time: None,
                sub_delay_days: Some(0),
                dub_delay_days: None,
                premiere_jp: None,
                premiere_sub: None,
                premiere_dub: None,
                next_episode_at: None,
                next_episode_number: Some(2),
            }),
            hiatus: Some(AnimeHiatusInput {
                reason: Some("Golden Week".to_owned()),
                hiatus_from: Some(hiatus_start),
                hiatus_until: None,
            }),
        },
        relations_and_graph: AnimeRelationsAndGraphInput::default(),
        episodes: Vec::new(),
    };

    let first_save = save_anime(&pool, &first_input, &TestEventEncoder).await?;
    assert!(first_save.has_changed);
    assert_eq!(first_save.version, 2);

    let second_input = SaveAnimeInput {
        expected_version: 2,
        merged_record_hash: "extended-v2".to_owned(),
        ..first_input.clone()
    };
    let second_save = save_anime(&pool, &second_input, &TestEventEncoder).await?;
    assert_eq!(second_save.version, 3);

    let hiatus_count_after_same: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM anime_hiatus WHERE anime_id = $1",
        anime_id
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(hiatus_count_after_same, 1);

    let mut third_schedule = first_input.schedule_and_stats.clone();
    third_schedule.hiatus = Some(AnimeHiatusInput {
        reason: Some("Golden Week".to_owned()),
        hiatus_from: Some(hiatus_start),
        hiatus_until: Some(hiatus_end),
    });
    third_schedule.broadcast = None;
    let third_input = SaveAnimeInput {
        expected_version: 3,
        merged_record_hash: "extended-v3".to_owned(),
        schedule_and_stats: third_schedule,
        ..first_input
    };
    let third_save = save_anime(&pool, &third_input, &TestEventEncoder).await?;
    assert_eq!(third_save.version, 4);

    let hiatus_count_after_change: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM anime_hiatus WHERE anime_id = $1",
        anime_id
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(hiatus_count_after_change, 1);

    let broadcast_count: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM anime_broadcast WHERE anime_id = $1",
        anime_id
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(broadcast_count, 0);

    let subtitle_langs: Vec<String> = sqlx::query_scalar!(
        "SELECT s.language
         FROM anime_streaming_source_subtitle_language s
         JOIN anime_streaming_source st ON st.id = s.streaming_source_id
         WHERE st.anime_id = $1
         ORDER BY s.language",
        anime_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(subtitle_langs, vec!["en", "es"]);

    let range_end: Option<i32> = sqlx::query_scalar!(
        "SELECT upper(episodes) - 1 FROM anime_theme_song
         WHERE anime_id = $1 AND song_kind = 'opening'",
        anime_id
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(range_end, Some(74));

    let contextual_rank: i32 = sqlx::query_scalar!(
        "SELECT rank FROM anime_statistics_contextual_rank WHERE anime_id = $1 AND provider = 'mal'",
        anime_id
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(contextual_rank, 1);

    for season in [None, Some("SPRING")] {
        sqlx::query!(
            "INSERT INTO anime_statistics_contextual_rank
                 (anime_id, provider, context, rank, format, year, season)
             VALUES ($1, 'mal', 'most popular', 3, NULL, 2004, $2)",
            anime_id,
            season,
        )
        .execute(&pool)
        .await?;
    }
    assert_unique_violation(
        sqlx::query!(
            "INSERT INTO anime_statistics_contextual_rank
                 (anime_id, provider, context, rank, format, year, season)
             VALUES ($1, 'mal', 'most popular', 5, NULL, 2004, NULL)",
            anime_id,
        )
        .execute(&pool)
        .await,
        "second ranking with the same context, format, year and an absent season",
    );

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_and_link_page_persist_relations_xrefs_and_graph_edges(
    pool: PgPool,
) -> Result<(), Error> {
    let anime_a = Uuid::now_v7();
    let anime_b = Uuid::now_v7();
    let unique_num = anime_a.as_u128() % 1_000_000_000;
    let target_address = format!("9{unique_num:09}");
    let manga_id_ext = format!("8{unique_num:09}");
    let company_url = format!("https://myanimelist.net/anime/producer/{target_address}/Madhouse");

    record_page_observation(
        &pool,
        PageObservation {
            page_key: PageKey::new(Provider::Mal, EntityType::Anime, target_address.clone())
                .expect("valid page key"),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"mal_id":999999020}"#.to_vec(),
                }],
            },
        },
    )
    .await?;

    sqlx::query!("INSERT INTO anime (id) VALUES ($1), ($2)", anime_a, anime_b)
        .execute(&pool)
        .await?;

    let first_anime_input = SaveAnimeInput {
        anime_id: anime_a,
        expected_version: 1,
        title: "Work A".to_owned(),
        title_english: None,
        title_japanese: None,
        anime_type: AnimeType::Tv,
        status: AnimeStatus::Finished,
        rating: AnimeRating::Unknown,
        season: None,
        source_material: Some(SourceMaterialType::Manga),
        year: Some(2004),
        month: Some(4),
        episode_count: 12,
        duration_seconds: None,
        is_nsfw: Some(false),
        country_of_origin: Some("JP".to_owned()),
        aired_from: None,
        aired_to: None,
        score_weighted: None,
        score_mean: None,
        score_median: None,
        merged_record_hash: "rel-a-v1".to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput::default(),
        schedule_and_stats: AnimeScheduleAndStatsInput::default(),
        relations_and_graph: AnimeRelationsAndGraphInput {
            relations: vec![AnimeRelationInput {
                provider: Provider::Mal,
                relation_type: AnimeRelationType::SpinOff,
                target_page_source: PageSource {
                    page_key: PageKey::new(
                        Provider::Mal,
                        EntityType::Anime,
                        target_address.clone(),
                    )
                    .expect("valid page key"),
                    source: Some(
                        Url::parse(&format!("https://myanimelist.net/anime/{target_address}"))
                            .expect("valid URL"),
                    ),
                    title: None,
                },
            }],
            source_materials: vec![AnimeSourceMaterialInput {
                relation_type: SourceMaterialRelationType::Adaptation,
                title: "Source Manga".to_owned(),
                title_english: None,
                title_japanese: None,
                source_material_type: SourceMaterialType::Manga,
                status: Some(AnimeStatus::Finished),
                score: Some(8.5),
                chapters: Some(100),
                volumes: Some(10),
                images: vec!["https://example.com/manga.jpg".to_owned()],
                xrefs: vec![SourceMaterialXrefInput {
                    provider: Provider::Mal,
                    external_id: manga_id_ext.clone(),
                    url: format!("https://myanimelist.net/manga/{manga_id_ext}"),
                    title: None,
                }],
            }],
            companies: vec![AnimeCompanyInput {
                name: "Madhouse".to_owned(),
                description: None,
                roles: vec![CompanyRole::Studio, CompanyRole::Producer],
                xrefs: vec![CompanyXrefInput {
                    provider: Provider::Mal,
                    url: company_url.clone(),
                }],
            }],
        },
        episodes: Vec::new(),
    };
    save_anime(&pool, &first_anime_input, &TestEventEncoder).await?;

    let target_before_link: Option<Uuid> = sqlx::query_scalar!(
        "SELECT target.anime_id
         FROM anime_related_anime relation
         JOIN anime_source target
           ON target.provider = relation.to_page_provider
          AND target.address = relation.to_page_address
         WHERE relation.from_anime_id = $1",
        anime_a
    )
    .fetch_optional(&pool)
    .await?;
    assert!(target_before_link.is_none());

    let resolved_count = link_anime_source_page(
        &pool,
        anime_b,
        &PageKey::new(Provider::Mal, EntityType::Anime, target_address.clone())
            .expect("valid page key"),
        &TestEventEncoder,
    )
    .await?;
    assert_eq!(resolved_count, 1);

    let ab_edge: String = sqlx::query_scalar!(
        "SELECT edge_type FROM graph_edge WHERE from_id = $1 AND to_id = $2",
        anime_a,
        anime_b
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(ab_edge, "SPIN_OFF");

    let ba_edge: String = sqlx::query_scalar!(
        "SELECT edge_type FROM graph_edge WHERE from_id = $1 AND to_id = $2",
        anime_b,
        anime_a
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(ba_edge, "PARENT_STORY");

    let company_reverse_edges: Vec<String> = sqlx::query_scalar!(
        "SELECT edge_type
         FROM graph_edge
         WHERE from_node_type = 'company' AND to_id = $1
         ORDER BY edge_type",
        anime_a
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(company_reverse_edges, vec!["PRODUCER", "STUDIO"]);

    let source_edge_count: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM graph_edge WHERE from_id = $1 AND to_node_type = 'source_material' AND edge_type = 'ADAPTED_FROM'",
        anime_a
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(source_edge_count, 1);

    let second_anime_input = SaveAnimeInput {
        anime_id: anime_b,
        expected_version: 2,
        title: "Work B".to_owned(),
        merged_record_hash: "rel-b-v1".to_owned(),
        relations_and_graph: AnimeRelationsAndGraphInput {
            relations: Vec::new(),
            source_materials: Vec::new(),
            companies: vec![AnimeCompanyInput {
                name: "Madhouse".to_owned(),
                description: None,
                roles: vec![CompanyRole::Studio],
                xrefs: vec![CompanyXrefInput {
                    provider: Provider::Mal,
                    url: company_url.clone(),
                }],
            }],
        },
        ..first_anime_input
    };
    save_anime(&pool, &second_anime_input, &TestEventEncoder).await?;

    let matching_companies: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM company_xref WHERE provider = 'mal' AND source = $1",
        company_url
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(matching_companies, 1);

    let first_anime_company_id: Uuid = sqlx::query_scalar!(
        "SELECT company_id FROM anime_company WHERE anime_id = $1 AND role = 'STUDIO'",
        anime_a
    )
    .fetch_one(&pool)
    .await?;
    let second_anime_company_id: Uuid = sqlx::query_scalar!(
        "SELECT company_id FROM anime_company WHERE anime_id = $1 AND role = 'STUDIO'",
        anime_b
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(first_anime_company_id, second_anime_company_id);

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_and_episode_lifecycle_load_save_mark_aired_and_delete(
    pool: PgPool,
) -> Result<(), Box<dyn std::error::Error>> {
    use postgres_db::{
        EpisodeCharacterInput, EpisodeListEntry, EpisodeReference, EpisodeStreamingInput,
        EpisodeTitleInput, SaveEpisodeInput, delete_episode, load_episode, mark_episode_aired,
        save_episode,
    };

    let anime_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    let suffix = anime_id.as_u128() % 1_000_000_000;
    let episode_address = format!("7{suffix:09}:1");

    sqlx::query!("INSERT INTO anime (id) VALUES ($1)", anime_id)
        .execute(&pool)
        .await?;

    let episode_page_key =
        PageKey::new(Provider::Mal, EntityType::Episode, episode_address.clone())
            .expect("valid page key");
    let initial_aired_at =
        DateTime::parse_from_rfc3339("2020-01-01T00:00:00Z")?.with_timezone(&Utc);

    let first_anime_save = SaveAnimeInput {
        anime_id,
        expected_version: 1,
        title: "Monster".to_owned(),
        title_english: None,
        title_japanese: None,
        anime_type: AnimeType::Tv,
        status: AnimeStatus::Finished,
        rating: AnimeRating::R,
        season: None,
        source_material: None,
        year: Some(2004),
        month: Some(4),
        episode_count: 74,
        duration_seconds: Some(1440),
        is_nsfw: Some(false),
        country_of_origin: Some("JP".to_owned()),
        aired_from: None,
        aired_to: None,
        score_weighted: None,
        score_mean: None,
        score_median: None,
        merged_record_hash: "ep-work-v1".to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput::default(),
        schedule_and_stats: AnimeScheduleAndStatsInput::default(),
        relations_and_graph: AnimeRelationsAndGraphInput::default(),
        episodes: vec![EpisodeReference {
            episode_id,
            episode_number: 1,
            title: "Herr Dr. Tenma".to_owned(),
            page_sources: vec![PageSource {
                page_key: episode_page_key.clone(),
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Herr Dr. Tenma".to_owned()),
                aired_at: Some(initial_aired_at),
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        }],
    };
    let created_outcome = save_anime(&pool, &first_anime_save, &TestEventEncoder).await?;
    assert_eq!(created_outcome.created_episode_ids, vec![episode_id]);
    assert_eq!(created_outcome.updated_episode_ids, Vec::<Uuid>::new());

    let visible_before_merge: Option<Uuid> = sqlx::query_scalar!(
        r#"SELECT id AS "id!" FROM episode_visible WHERE id = $1"#,
        episode_id
    )
    .fetch_optional(&pool)
    .await?;
    assert!(visible_before_merge.is_none());

    sqlx::query!(
        "UPDATE episode SET next_refresh_at = now() + interval '1 day' WHERE id = $1",
        episode_id
    )
    .execute(&pool)
    .await?;

    let second_anime_save = SaveAnimeInput {
        expected_version: 2,
        merged_record_hash: "ep-work-v2".to_owned(),
        episodes: vec![EpisodeReference {
            episode_id,
            episode_number: 1,
            title: "Herr Dr. Tenma".to_owned(),
            page_sources: vec![PageSource {
                page_key: episode_page_key.clone(),
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Herr Dr. Tenma (Revised)".to_owned()),
                aired_at: Some(initial_aired_at),
                duration_seconds: Some(1445),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        }],
        ..first_anime_save
    };
    let changed_outcome = save_anime(&pool, &second_anime_save, &TestEventEncoder).await?;
    assert_eq!(changed_outcome.created_episode_ids, Vec::<Uuid>::new());
    assert_eq!(changed_outcome.updated_episode_ids, vec![episode_id]);

    let next_refresh_after_change: Option<DateTime<Utc>> = sqlx::query_scalar!(
        "SELECT next_refresh_at FROM episode WHERE id = $1",
        episode_id
    )
    .fetch_one(&pool)
    .await?;
    assert!(next_refresh_after_change.is_none());

    record_page_observation(
        &pool,
        PageObservation {
            page_key: episode_page_key.clone(),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "episode".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: br#"{"title":"Herr Dr. Tenma"}"#.to_vec(),
                }],
            },
        },
    )
    .await?;

    let loaded_episode = load_episode(&pool, episode_id).await?;
    assert_eq!(loaded_episode.version, 3);
    assert_eq!(loaded_episode.anime_id, anime_id);
    assert_eq!(loaded_episode.source_pages.len(), 1);
    assert_eq!(loaded_episode.list_entries.len(), 1);
    assert_eq!(
        loaded_episode.list_entries[0].title.as_deref(),
        Some("Herr Dr. Tenma (Revised)")
    );

    let episode_input = SaveEpisodeInput {
        episode_id,
        expected_version: 3,
        episode_number: 1,
        season_number: Some(1),
        title: "Herr Dr. Tenma".to_owned(),
        title_japanese: Some("テンマ先生".to_owned()),
        title_romaji: None,
        aired_at: Some(initial_aired_at),
        duration_seconds: Some(1445),
        is_filler: false,
        is_recap: false,
        score: Some(8.75),
        titles: vec![EpisodeTitleInput {
            language: "en".to_owned(),
            title: "Herr Dr. Tenma".to_owned(),
        }],
        images: vec!["https://example.com/ep1.jpg".to_owned()],
        streaming: vec![EpisodeStreamingInput {
            platform: "crunchyroll".to_owned(),
            source: "https://crunchyroll.com/watch/1".to_owned(),
        }],
        characters: vec![EpisodeCharacterInput {
            character_page_source: PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Character, "42")
                    .expect("valid page key"),
                source: Some(
                    Url::parse("https://myanimelist.net/character/42").expect("valid URL"),
                ),
                title: None,
            },
            role: CharacterRole::Main,
        }],
        merged_record_hash: "ep-hash-1".to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
    };

    let overflow_score_result = save_episode(
        &pool,
        &SaveEpisodeInput {
            score: Some(1000.0),
            ..episode_input.clone()
        },
        &TestEventEncoder,
    )
    .await;
    assert!(matches!(overflow_score_result, Err(err) if err.is_invalid_argument()));

    let stale_result = save_episode(
        &pool,
        &SaveEpisodeInput {
            expected_version: 2,
            ..episode_input.clone()
        },
        &TestEventEncoder,
    )
    .await;
    assert!(matches!(stale_result, Err(err) if err.is_version_conflict()));

    let first_ep_save = save_episode(&pool, &episode_input, &TestEventEncoder).await?;
    assert!(first_ep_save.has_changed);
    assert_eq!(first_ep_save.version, 4);

    let visible_after_merge: Option<Uuid> = sqlx::query_scalar!(
        r#"SELECT id AS "id!" FROM episode_visible WHERE id = $1"#,
        episode_id
    )
    .fetch_optional(&pool)
    .await?;
    assert_eq!(visible_after_merge, Some(episode_id));

    let unchanged_ep_save = save_episode(
        &pool,
        &SaveEpisodeInput {
            expected_version: 4,
            ..episode_input.clone()
        },
        &TestEventEncoder,
    )
    .await?;
    assert!(!unchanged_ep_save.has_changed);
    assert_eq!(unchanged_ep_save.version, 4);

    let updated_ep_save = save_episode(
        &pool,
        &SaveEpisodeInput {
            expected_version: 4,
            merged_record_hash: "ep-hash-2".to_owned(),
            duration_seconds: Some(1500),
            ..episode_input
        },
        &TestEventEncoder,
    )
    .await?;
    assert!(updated_ep_save.has_changed);
    assert_eq!(updated_ep_save.version, 5);

    let first_aired = mark_episode_aired(&pool, episode_id, None, &TestEventEncoder).await?;
    assert!(first_aired.has_notified);
    let second_aired = mark_episode_aired(&pool, episode_id, None, &TestEventEncoder).await?;
    assert!(!second_aired.has_notified);

    let outbox_subjects: Vec<String> = sqlx::query_scalar!(
        "SELECT subject FROM outbox WHERE entity_id = $1 ORDER BY created_at, id",
        episode_id
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(
        outbox_subjects,
        vec![
            "episode.created".to_owned(),
            "episode.updated".to_owned(),
            "notification.episode.aired".to_owned(),
        ]
    );

    let deleted_version = delete_episode(&pool, episode_id, 5, None, &TestEventEncoder).await?;
    assert_eq!(deleted_version, 6);

    let remaining_page_links: i64 = sqlx::query_scalar!(
        "SELECT COUNT(*) FROM episode_source WHERE episode_id = $1",
        episode_id
    )
    .fetch_one(&pool)
    .await?
    .unwrap_or_default();
    assert_eq!(remaining_page_links, 0);

    let replacement_episode_id = Uuid::now_v7();
    sqlx::query!(
        "INSERT INTO episode (id, anime_id, episode_number, title) VALUES ($1, $2, 1, 'Replacement')",
        replacement_episode_id,
        anime_id
    )
    .execute(&pool)
    .await?;

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn sync_anime_episodes_validates_page_ownership_replacement_and_timestamp_precision(
    pool: PgPool,
) -> Result<(), Box<dyn std::error::Error>> {
    use chrono::Timelike as _;
    use postgres_db::{EpisodeListEntry, EpisodeReference};

    let anime_id = Uuid::now_v7();
    let first_episode_id = Uuid::now_v7();
    let second_episode_id = Uuid::now_v7();
    let suffix = anime_id.as_u128() % 1_000_000_000;
    let first_address = format!("6{suffix:09}:1");
    let second_address = format!("5{suffix:09}:1");

    sqlx::query!("INSERT INTO anime (id) VALUES ($1)", anime_id)
        .execute(&pool)
        .await?;

    let aired_with_nanos = DateTime::parse_from_rfc3339("2021-02-03T04:05:06Z")?
        .with_timezone(&Utc)
        .with_nanosecond(123_456_789);

    let base_save = SaveAnimeInput {
        anime_id,
        expected_version: 1,
        title: "Precision Work".to_owned(),
        title_english: None,
        title_japanese: None,
        anime_type: AnimeType::Tv,
        status: AnimeStatus::Finished,
        rating: AnimeRating::Pg13,
        season: None,
        source_material: None,
        year: Some(2021),
        month: Some(2),
        episode_count: 1,
        duration_seconds: Some(1440),
        is_nsfw: Some(false),
        country_of_origin: Some("JP".to_owned()),
        aired_from: None,
        aired_to: None,
        score_weighted: None,
        score_mean: None,
        score_median: None,
        merged_record_hash: "prec-v1".to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
        partial_page_sources: Vec::new(),
        details: AnimeDetailsInput::default(),
        schedule_and_stats: AnimeScheduleAndStatsInput::default(),
        relations_and_graph: AnimeRelationsAndGraphInput::default(),
        episodes: vec![EpisodeReference {
            episode_id: first_episode_id,
            episode_number: 1,
            title: "Ep 1".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, first_address.clone())
                    .expect("valid page key"),
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Ep 1".to_owned()),
                aired_at: aired_with_nanos,
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        }],
    };
    save_anime(&pool, &base_save, &TestEventEncoder).await?;

    let replace_page_save = SaveAnimeInput {
        expected_version: 2,
        merged_record_hash: "prec-v2".to_owned(),
        episodes: vec![EpisodeReference {
            episode_id: first_episode_id,
            episode_number: 1,
            title: "Ep 1".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, second_address.clone())
                    .expect("valid page key"),
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Ep 1".to_owned()),
                aired_at: aired_with_nanos,
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        }],
        ..base_save.clone()
    };
    let replace_outcome = save_anime(&pool, &replace_page_save, &TestEventEncoder).await?;
    assert_eq!(replace_outcome.updated_episode_ids, Vec::<Uuid>::new());

    let replaced_episode_state = sqlx::query!(
        "SELECT version, merge_requested_at FROM episode WHERE id = $1",
        first_episode_id
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(replaced_episode_state.version, 2);
    assert!(replaced_episode_state.merge_requested_at.is_some());

    let conflict_save = SaveAnimeInput {
        expected_version: 3,
        merged_record_hash: "prec-v3".to_owned(),
        episodes: vec![
            replace_page_save.episodes[0].clone(),
            EpisodeReference {
                episode_id: second_episode_id,
                episode_number: 2,
                title: "Ep 2".to_owned(),
                page_sources: vec![PageSource {
                    page_key: PageKey::new(
                        Provider::Mal,
                        EntityType::Episode,
                        second_address.clone(),
                    )
                    .expect("valid page key"),
                    source: None,
                    title: None,
                }],
                list_entries: Vec::new(),
            },
        ],
        ..base_save
    };
    let conflict_result = save_anime(&pool, &conflict_save, &TestEventEncoder).await;
    assert!(matches!(conflict_result, Err(err) if err.is_invalid_argument()));

    Ok(())
}

/// PostgreSQL silently truncates identifiers to 63 bytes, so a name at that length was cut.
#[sqlx::test(migrations = "./migrations")]
async fn migrations_every_identifier_fits_without_truncation(
    pool: sqlx::PgPool,
) -> Result<(), Error> {
    let truncated_names: Vec<String> = sqlx::query_scalar!(
        r#"SELECT relname::text AS "name!" FROM pg_class
           WHERE relnamespace = 'public'::regnamespace AND octet_length(relname::text) >= 63
           UNION ALL
           SELECT conname::text FROM pg_constraint
           WHERE connamespace = 'public'::regnamespace AND octet_length(conname::text) >= 63
           UNION ALL
           SELECT proname::text FROM pg_proc
           WHERE pronamespace = 'public'::regnamespace AND octet_length(proname::text) >= 63
           UNION ALL
           SELECT tgname::text FROM pg_trigger
           JOIN pg_class ON pg_class.oid = tgrelid
           WHERE relnamespace = 'public'::regnamespace AND NOT tgisinternal
             AND octet_length(tgname::text) >= 63"#
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(truncated_names, Vec::<String>::new());
    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn get_ai_only_field_names_every_name_is_stored_column_or_entity_table(
    pool: sqlx::PgPool,
) -> Result<(), Error> {
    let mut unstored_field_names = Vec::new();
    for entity_type in EntityType::ALL {
        for field_name in entity_type.get_ai_only_field_names() {
            let is_stored: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                     SELECT 1 FROM information_schema.columns
                     WHERE table_schema = 'public' AND table_name = $1 AND column_name = $2
                 ) OR EXISTS (
                     SELECT 1 FROM information_schema.tables
                     WHERE table_schema = 'public' AND table_name = $1 || '_' || $2
                 )",
            )
            .bind(entity_type.as_str())
            .bind(field_name)
            .fetch_one(&pool)
            .await?;
            if !is_stored {
                unstored_field_names.push(format!("{entity_type}.{field_name}"));
            }
        }
    }
    assert_eq!(unstored_field_names, Vec::<String>::new());
    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn feel_tables_enforce_foreign_keys_and_cascade_deletes(
    pool: sqlx::PgPool,
) -> Result<(), Error> {
    let anime_id = Uuid::now_v7();
    sqlx::query("INSERT INTO anime (id) VALUES ($1)")
        .bind(anime_id)
        .execute(&pool)
        .await?;

    let missing_atmosphere_err = sqlx::query(
        "INSERT INTO anime_atmosphere (anime_id, atmosphere) VALUES ($1, 'unlisted-atmo')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect_err("unlisted atmosphere term must fail FK");
    assert!(Error::from(missing_atmosphere_err).is_foreign_key_violation());

    let missing_mood_err =
        sqlx::query("INSERT INTO anime_mood (anime_id, mood) VALUES ($1, 'unlisted-mood')")
            .bind(anime_id)
            .execute(&pool)
            .await
            .expect_err("unlisted mood term must fail FK");
    assert!(Error::from(missing_mood_err).is_foreign_key_violation());

    let bad_proposal_feel_type = sqlx::query(
        "INSERT INTO anime_feel_proposal (anime_id, feel_type, proposed_term)
         VALUES ($1, 'tone', 'brooding')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect_err("unknown feel_type on anime_feel_proposal must fail FK");
    assert!(Error::from(bad_proposal_feel_type).is_foreign_key_violation());

    let approval_id: i64 = sqlx::query_scalar(
        "INSERT INTO approval_request (kind, proposal_message, proposal, created_by)
         VALUES ('suggested_edit', 'test', '\\x00'::bytea, 'test')
         RETURNING id",
    )
    .fetch_one(&pool)
    .await?;

    let bad_review_feel_type = sqlx::query(
        "INSERT INTO feel_proposed_term_review (feel_type, proposed_term, approval_request_id)
         VALUES ('tone', 'brooding', $1)",
    )
    .bind(approval_id)
    .execute(&pool)
    .await
    .expect_err("unknown feel_type on feel_proposed_term_review must fail FK");
    assert!(Error::from(bad_review_feel_type).is_foreign_key_violation());

    sqlx::query("INSERT INTO atmosphere (name) VALUES ('rain-soaked neon')")
        .execute(&pool)
        .await?;
    sqlx::query("INSERT INTO mood (name) VALUES ('melancholic')")
        .execute(&pool)
        .await?;
    sqlx::query(
        "INSERT INTO anime_atmosphere (anime_id, atmosphere) VALUES ($1, 'rain-soaked neon')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await?;
    sqlx::query("INSERT INTO anime_mood (anime_id, mood) VALUES ($1, 'melancholic')")
        .bind(anime_id)
        .execute(&pool)
        .await?;
    sqlx::query(
        "INSERT INTO anime_feel_proposal (anime_id, feel_type, proposed_term)
         VALUES ($1, 'atmosphere', 'neon drizzle')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await?;
    sqlx::query(
        "INSERT INTO feel_proposed_term_review (feel_type, proposed_term, approval_request_id)
         VALUES ('atmosphere', 'neon drizzle', $1)",
    )
    .bind(approval_id)
    .execute(&pool)
    .await?;

    let has_review_approval_index: bool = sqlx::query_scalar(
        "SELECT EXISTS(
             SELECT 1 FROM pg_indexes
             WHERE schemaname = 'public'
               AND tablename = 'feel_proposed_term_review'
               AND indexname = 'feel_proposed_term_review_approval_idx'
         )",
    )
    .fetch_one(&pool)
    .await?;
    assert!(has_review_approval_index);

    sqlx::query("DELETE FROM anime WHERE id = $1")
        .bind(anime_id)
        .execute(&pool)
        .await?;
    let remaining_anime_feel_rows: (i64, i64, i64) = sqlx::query_as(
        "SELECT
             (SELECT COUNT(*) FROM anime_atmosphere WHERE anime_id = $1),
             (SELECT COUNT(*) FROM anime_mood WHERE anime_id = $1),
             (SELECT COUNT(*) FROM anime_feel_proposal WHERE anime_id = $1)",
    )
    .bind(anime_id)
    .fetch_one(&pool)
    .await?;
    assert_eq!(remaining_anime_feel_rows, (0, 0, 0));

    sqlx::query("DELETE FROM approval_request WHERE id = $1")
        .bind(approval_id)
        .execute(&pool)
        .await?;
    let remaining_review_rows: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM feel_proposed_term_review WHERE approval_request_id = $1",
    )
    .bind(approval_id)
    .fetch_one(&pool)
    .await?;
    assert_eq!(remaining_review_rows, 0);

    Ok(())
}

struct EntityAiTables {
    entity_table: &'static str,
    entity_id_column: &'static str,
    value_table: &'static str,
    source_table: &'static str,
    draft_table: &'static str,
    attempt_table: &'static str,
    value_approval_index: &'static str,
    draft_field_index: &'static str,
}

impl EntityAiTables {
    fn build_insert_value_sql(&self) -> String {
        format!(
            "INSERT INTO {} ({}, field_name, value_message, value, model_name, prompt_version, approval_request_id)
             VALUES ($1, $2, $3, $4, 'qwen/test-v1', 'sha256:v1', $5)
             RETURNING id",
            self.value_table, self.entity_id_column
        )
    }

    fn build_insert_source_sql(&self) -> String {
        format!(
            "INSERT INTO {} (ai_value_id, url) VALUES ($1, $2)",
            self.source_table
        )
    }

    fn build_insert_draft_sql(&self) -> String {
        format!(
            "INSERT INTO {} (approval_request_id, {}, field_name) VALUES ($1, $2, $3)",
            self.draft_table, self.entity_id_column
        )
    }

    fn build_insert_attempt_sql(&self) -> String {
        format!(
            "INSERT INTO {} ({}, field_name, attempted_at, anime_status_at_attempt)
             VALUES ($1, $2, $3, $4)",
            self.attempt_table, self.entity_id_column
        )
    }
}

const ANIME_AI_TABLES: EntityAiTables = EntityAiTables {
    entity_table: "anime",
    entity_id_column: "anime_id",
    value_table: "anime_field_ai_value",
    source_table: "anime_field_ai_value_source",
    draft_table: "anime_field_ai_draft",
    attempt_table: "anime_field_ai_value_attempt",
    value_approval_index: "anime_field_ai_value_approval_idx",
    draft_field_index: "anime_field_ai_draft_field_idx",
};

const EPISODE_AI_TABLES: EntityAiTables = EntityAiTables {
    entity_table: "episode",
    entity_id_column: "episode_id",
    value_table: "episode_field_ai_value",
    source_table: "episode_field_ai_value_source",
    draft_table: "episode_field_ai_draft",
    attempt_table: "episode_field_ai_value_attempt",
    value_approval_index: "episode_field_ai_value_approval_idx",
    draft_field_index: "episode_field_ai_draft_field_idx",
};

const CHARACTER_AI_TABLES: EntityAiTables = EntityAiTables {
    entity_table: "character",
    entity_id_column: "character_id",
    value_table: "character_field_ai_value",
    source_table: "character_field_ai_value_source",
    draft_table: "character_field_ai_draft",
    attempt_table: "character_field_ai_value_attempt",
    value_approval_index: "character_field_ai_value_approval_idx",
    draft_field_index: "character_field_ai_draft_field_idx",
};

fn assert_foreign_key_violation<T>(query_result: Result<T, sqlx::Error>, context: &str) {
    match query_result {
        Ok(_) => panic!("{context}: expected foreign key violation, got Ok"),
        Err(sqlx_error) => {
            let db_error = Error::from(sqlx_error);
            assert!(
                db_error.is_foreign_key_violation(),
                "{context}: expected foreign key violation, got {db_error}"
            );
        }
    }
}

fn assert_unique_violation<T>(query_result: Result<T, sqlx::Error>, context: &str) {
    match query_result {
        Ok(_) => panic!("{context}: expected unique violation, got Ok"),
        Err(sqlx_error) => {
            let db_error = Error::from(sqlx_error);
            assert!(
                db_error.is_unique_violation(),
                "{context}: expected unique violation, got {db_error}"
            );
        }
    }
}

fn assert_check_violation<T>(query_result: Result<T, sqlx::Error>, context: &str) {
    match query_result {
        Ok(_) => panic!("{context}: expected check violation, got Ok"),
        Err(sqlx::Error::Database(db_error)) => {
            assert!(
                db_error.is_check_violation(),
                "{context}: expected check violation, got {db_error}"
            );
        }
        Err(other_error) => {
            panic!("{context}: expected check violation, got {other_error}");
        }
    }
}

async fn insert_test_approval_request(
    pool: &sqlx::PgPool,
    kind: ApprovalKind,
) -> Result<i64, Error> {
    let (proposal_message, proposal) = if kind == ApprovalKind::DeadPage {
        (None, None)
    } else {
        (Some("shared_proto.v1.AiDraftProposal"), Some(b"\x00"))
    };
    let approval_request_id: i64 = sqlx::query_scalar(
        "INSERT INTO approval_request (kind, proposal_message, proposal, created_by)
         VALUES ($1, $2, $3, 'agent_service')
         RETURNING id",
    )
    .bind(kind.as_str())
    .bind(proposal_message)
    .bind(proposal.map(<[u8; 1]>::as_slice))
    .fetch_one(pool)
    .await?;
    Ok(approval_request_id)
}

/// Reads every dead-page request's status beside its review's copy, oldest first.
async fn read_dead_page_review_states(pool: &PgPool) -> Result<Vec<(String, String)>, Error> {
    let review_states = sqlx::query_as(
        "SELECT request.status, review.approval_status
         FROM approval_request request
         JOIN dead_page_review review ON review.approval_request_id = request.id
         ORDER BY request.id",
    )
    .fetch_all(pool)
    .await?;
    Ok(review_states)
}

/// Adds an open review of a MAL work page, without the page's advisory lock.
async fn insert_test_dead_page_review(
    pool: &PgPool,
    approval_request_id: i64,
    address: &str,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "INSERT INTO dead_page_review (approval_request_id, approval_status, provider, entity_type, address)
         VALUES ($1, 'open', 'mal', 'anime', $2)",
    )
    .bind(approval_request_id)
    .bind(address)
    .execute(pool)
    .await?;
    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn dead_page_review_second_open_review_without_lock_refused(
    pool: PgPool,
) -> Result<(), Error> {
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('mal', 'anime', '21'), ('mal', 'anime', '22'), ('mal', 'character', '21'),
                ('anilist', 'anime', '21')",
    )
    .execute(&pool)
    .await?;
    assert_index_exists(&pool, "dead_page_review", "dead_page_review_open_page_key").await?;
    assert_index_exists(&pool, "dead_page_review", "dead_page_review_page_idx").await?;
    let first_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    let second_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    let character_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    let anilist_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;

    insert_test_dead_page_review(&pool, first_request_id, "21").await?;
    assert_unique_violation(
        insert_test_dead_page_review(&pool, second_request_id, "21").await,
        "second open review of one page",
    );
    insert_test_dead_page_review(&pool, second_request_id, "22").await?;
    sqlx::query(
        "INSERT INTO dead_page_review (approval_request_id, approval_status, provider, entity_type, address)
         VALUES ($1, 'open', 'mal', 'character', '21'), ($2, 'open', 'anilist', 'anime', '21')",
    )
    .bind(character_request_id)
    .bind(anilist_request_id)
    .execute(&pool)
    .await?;

    for decided_status in ["rejected", "approved"] {
        sqlx::query(
            "UPDATE approval_request SET status = $1
             WHERE id = (SELECT approval_request_id FROM dead_page_review
                         WHERE provider = 'mal' AND entity_type = 'anime' AND address = '21'
                           AND approval_status = 'open')",
        )
        .bind(decided_status)
        .execute(&pool)
        .await?;
        let next_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
        insert_test_dead_page_review(&pool, next_request_id, "21").await?;
    }
    let page_review_statuses: Vec<String> = sqlx::query_scalar(
        "SELECT approval_status FROM dead_page_review
         WHERE provider = 'mal' AND entity_type = 'anime' AND address = '21'
         ORDER BY approval_request_id",
    )
    .fetch_all(&pool)
    .await?;
    assert_eq!(page_review_statuses, ["rejected", "approved", "open"]);

    assert_unique_violation(
        sqlx::query("UPDATE approval_request SET status = 'open' WHERE id = $1")
            .bind(first_request_id)
            .execute(&pool)
            .await,
        "reopening a decided request beside an open one",
    );
    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn dead_page_review_row_not_matching_request_or_page_refused(
    pool: PgPool,
) -> Result<(), Error> {
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', '21')",
    )
    .execute(&pool)
    .await?;
    let dead_page_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    let ai_draft_id = insert_test_approval_request(&pool, ApprovalKind::AiDraft).await?;

    assert_foreign_key_violation(
        insert_test_dead_page_review(&pool, dead_page_id, "404").await,
        "review of a page that is not stored",
    );
    assert_foreign_key_violation(
        insert_test_dead_page_review(&pool, i64::MAX, "21").await,
        "review of an unknown request",
    );
    assert_foreign_key_violation(
        insert_test_dead_page_review(&pool, ai_draft_id, "21").await,
        "review of a request of another kind",
    );
    assert_check_violation(
        sqlx::query(
            "INSERT INTO dead_page_review
                 (approval_request_id, approval_kind, approval_status, provider, entity_type, address)
             VALUES ($1, 'ai_draft', 'open', 'mal', 'anime', '21')",
        )
        .bind(ai_draft_id)
        .execute(&pool)
        .await,
        "review naming another kind",
    );
    assert_foreign_key_violation(
        sqlx::query(
            "INSERT INTO dead_page_review (approval_request_id, approval_status, provider, entity_type, address)
             VALUES ($1, 'approved', 'mal', 'anime', '21')",
        )
        .bind(dead_page_id)
        .execute(&pool)
        .await,
        "review status that differs from its open request",
    );

    insert_test_dead_page_review(&pool, dead_page_id, "21").await?;
    assert_foreign_key_violation(
        sqlx::query("UPDATE dead_page_review SET approval_status = 'rejected'")
            .execute(&pool)
            .await,
        "review status changed without its request",
    );
    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn dead_page_review_deleted_with_its_request(pool: PgPool) -> Result<(), Error> {
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('mal', 'anime', '21'), ('mal', 'anime', '22')",
    )
    .execute(&pool)
    .await?;
    let deleted_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    let kept_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    insert_test_dead_page_review(&pool, deleted_request_id, "21").await?;
    insert_test_dead_page_review(&pool, kept_request_id, "22").await?;

    sqlx::query("DELETE FROM approval_request WHERE id = $1")
        .bind(deleted_request_id)
        .execute(&pool)
        .await?;
    let remaining_addresses: Vec<String> =
        sqlx::query_scalar("SELECT address FROM dead_page_review")
            .fetch_all(&pool)
            .await?;
    assert_eq!(remaining_addresses, ["22"]);
    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn provider_page_delete_refused_until_its_approval_requests_are_deleted(
    pool: PgPool,
) -> Result<(), Error> {
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('mal', 'anime', '21'), ('mal', 'anime', '22'), ('mal', 'anime', '23')",
    )
    .execute(&pool)
    .await?;
    let decided_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    insert_test_dead_page_review(&pool, decided_request_id, "21").await?;
    sqlx::query("UPDATE approval_request SET status = 'rejected' WHERE id = $1")
        .bind(decided_request_id)
        .execute(&pool)
        .await?;
    let open_request_id = insert_test_approval_request(&pool, ApprovalKind::DeadPage).await?;
    insert_test_dead_page_review(&pool, open_request_id, "21").await?;
    let review_states = read_dead_page_review_states(&pool).await?;
    let delete_page = "DELETE FROM provider_page WHERE address = '21'";

    let refusal = sqlx::query(delete_page).execute(&pool).await.unwrap_err();
    let refusal = refusal.as_database_error().unwrap();
    assert_eq!(
        refusal.message(),
        format!(
            "cannot delete provider page mal:anime:21 while approval requests are about it: \
             {decided_request_id}, {open_request_id}"
        )
    );
    assert_eq!(refusal.code().as_deref(), Some("23001"));
    assert_eq!(refusal.constraint(), Some("dead_page_review_page_fkey"));
    assert_eq!(
        refusal
            .downcast_ref::<sqlx::postgres::PgDatabaseError>()
            .hint(),
        Some("Delete these rows of approval_request first.")
    );
    assert_eq!(read_dead_page_review_states(&pool).await?, review_states);

    let unreviewed_delete = sqlx::query("DELETE FROM provider_page WHERE address = '22'")
        .execute(&pool)
        .await?;
    assert_eq!(unreviewed_delete.rows_affected(), 1);

    let mut transaction = pool.begin().await?;
    sqlx::query("SET LOCAL search_path = ''")
        .execute(&mut *transaction)
        .await?;
    let delete_without_search_path =
        sqlx::query("DELETE FROM public.provider_page WHERE address = '23'")
            .execute(&mut *transaction)
            .await?;
    assert_eq!(delete_without_search_path.rows_affected(), 1);
    transaction.rollback().await?;

    // The foreign key refuses the delete by itself when the trigger did not see the review.
    let mut transaction = pool.begin().await?;
    sqlx::query("ALTER TABLE provider_page DISABLE TRIGGER provider_page_refuse_reviewed_delete")
        .execute(&mut *transaction)
        .await?;
    let foreign_key_refusal = sqlx::query(delete_page)
        .execute(&mut *transaction)
        .await
        .unwrap_err();
    let foreign_key_refusal = foreign_key_refusal.as_database_error().unwrap();
    assert_eq!(foreign_key_refusal.code(), refusal.code());
    assert_eq!(foreign_key_refusal.constraint(), refusal.constraint());
    transaction.rollback().await?;

    sqlx::query("DELETE FROM approval_request WHERE id = ANY($1)")
        .bind([decided_request_id, open_request_id])
        .execute(&pool)
        .await?;
    let page_delete = sqlx::query(delete_page).execute(&pool).await?;
    assert_eq!(page_delete.rows_affected(), 1);
    assert_eq!(read_dead_page_review_states(&pool).await?, []);
    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn approval_request_proposal_required_for_every_kind_but_dead_page(
    pool: PgPool,
) -> Result<(), Error> {
    for kind in ApprovalKind::ALL {
        for (proposal_message, proposal) in [
            (None, None),
            (Some("shared_proto.v1.PageKey"), Some(b"\x00".as_slice())),
            (Some("shared_proto.v1.PageKey"), Some(b"".as_slice())),
            (Some("shared_proto.v1.PageKey"), None),
            (None, Some(b"\x00".as_slice())),
        ] {
            let has_proposal = proposal_message.is_some() && proposal.is_some();
            let has_no_proposal = proposal_message.is_none() && proposal.is_none();
            let is_allowed = if kind == ApprovalKind::DeadPage {
                has_no_proposal
            } else {
                has_proposal
            };
            let inserted_request = sqlx::query(
                "INSERT INTO approval_request (kind, proposal_message, proposal, created_by)
                 VALUES ($1, $2, $3, 'test')",
            )
            .bind(kind.as_str())
            .bind(proposal_message)
            .bind(proposal)
            .execute(&pool)
            .await;
            if is_allowed {
                inserted_request?;
            } else {
                assert_check_violation(
                    inserted_request,
                    &format!("{kind} with {proposal_message:?} and {proposal:?}"),
                );
            }
        }
    }
    Ok(())
}

async fn assert_index_exists(
    pool: &sqlx::PgPool,
    table_name: &str,
    index_name: &str,
) -> Result<(), Error> {
    let has_index: bool = sqlx::query_scalar(
        "SELECT EXISTS(
             SELECT 1 FROM pg_indexes
             WHERE schemaname = 'public'
               AND tablename = $1
               AND indexname = $2
         )",
    )
    .bind(table_name)
    .bind(index_name)
    .fetch_one(pool)
    .await?;
    assert!(
        has_index,
        "expected index {index_name} on table {table_name}"
    );
    Ok(())
}

async fn assert_entity_ai_foreign_keys(
    pool: &sqlx::PgPool,
    tables: &EntityAiTables,
    entity_id: Uuid,
    ai_draft_approval_id: i64,
    dead_page_approval_id: i64,
    attempted_at: DateTime<Utc>,
) -> Result<(), Error> {
    let missing_entity_id = Uuid::now_v7();
    let insert_value_sql = tables.build_insert_value_sql();
    let insert_source_sql = tables.build_insert_source_sql();
    let insert_draft_sql = tables.build_insert_draft_sql();
    let insert_attempt_sql = tables.build_insert_attempt_sql();

    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_value_sql.as_str()))
            .bind(missing_entity_id)
            .bind("spoilers")
            .bind("google.protobuf.StringValue")
            .bind(b"draft".as_slice())
            .bind(Option::<i64>::None)
            .execute(pool)
            .await,
        "missing entity FK on AI value table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_value_sql.as_str()))
            .bind(entity_id)
            .bind("spoilers")
            .bind("google.protobuf.StringValue")
            .bind(b"draft".as_slice())
            .bind(Some(999_999_i64))
            .execute(pool)
            .await,
        "missing approval_request FK on AI value table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_value_sql.as_str()))
            .bind(entity_id)
            .bind("spoilers")
            .bind("google.protobuf.StringValue")
            .bind(b"draft".as_slice())
            .bind(Some(dead_page_approval_id))
            .execute(pool)
            .await,
        "non-ai_draft approval_request FK on AI value table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_source_sql.as_str()))
            .bind(999_999_i64)
            .bind("https://example.invalid/source")
            .execute(pool)
            .await,
        "missing ai_value FK on source table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_draft_sql.as_str()))
            .bind(999_999_i64)
            .bind(entity_id)
            .bind("spoilers")
            .execute(pool)
            .await,
        "missing approval_request FK on draft table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_draft_sql.as_str()))
            .bind(dead_page_approval_id)
            .bind(entity_id)
            .bind("spoilers")
            .execute(pool)
            .await,
        "non-ai_draft approval_request FK on draft table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_draft_sql.as_str()))
            .bind(ai_draft_approval_id)
            .bind(missing_entity_id)
            .bind("spoilers")
            .execute(pool)
            .await,
        "missing entity FK on draft table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_attempt_sql.as_str()))
            .bind(missing_entity_id)
            .bind("spoilers")
            .bind(attempted_at)
            .bind("FINISHED")
            .execute(pool)
            .await,
        "missing entity FK on attempt table",
    );
    assert_foreign_key_violation(
        sqlx::query(AssertSqlSafe(insert_attempt_sql.as_str()))
            .bind(entity_id)
            .bind("spoilers")
            .bind(attempted_at)
            .bind("INVALID_STATUS")
            .execute(pool)
            .await,
        "unknown anime_status FK on attempt table",
    );
    Ok(())
}

async fn assert_entity_ai_check_constraints(
    pool: &sqlx::PgPool,
    tables: &EntityAiTables,
    entity_id: Uuid,
    ai_value_id: i64,
    ai_draft_approval_id: i64,
    dead_page_approval_id: i64,
    attempted_at: DateTime<Utc>,
) {
    let insert_value_sql = format!(
        "INSERT INTO {} ({}, field_name, value_message, value, model_name, prompt_version)
         VALUES ($1, $2, $3, $4, $5, $6)",
        tables.value_table, tables.entity_id_column
    );
    for (label, field_name, value_message, model_name, prompt_version) in [
        (
            "empty field_name",
            "",
            "google.protobuf.StringValue",
            "m",
            "p",
        ),
        ("empty value_message", "check_field", "", "m", "p"),
        (
            "empty model_name",
            "check_field",
            "google.protobuf.StringValue",
            "",
            "p",
        ),
        (
            "empty prompt_version",
            "check_field",
            "google.protobuf.StringValue",
            "m",
            "",
        ),
    ] {
        assert_check_violation(
            sqlx::query(AssertSqlSafe(insert_value_sql.as_str()))
                .bind(entity_id)
                .bind(field_name)
                .bind(value_message)
                .bind(b"v".as_slice())
                .bind(model_name)
                .bind(prompt_version)
                .execute(pool)
                .await,
            label,
        );
    }

    let insert_value_with_kind_sql = format!(
        "INSERT INTO {} ({}, field_name, value_message, value, model_name, prompt_version, approval_request_id, approval_kind)
         VALUES ($1, 'wrong_kind_field', 'google.protobuf.StringValue', $2, 'm', 'p', $3, $4)",
        tables.value_table, tables.entity_id_column
    );
    assert_check_violation(
        sqlx::query(AssertSqlSafe(insert_value_with_kind_sql.as_str()))
            .bind(entity_id)
            .bind(b"v".as_slice())
            .bind(dead_page_approval_id)
            .bind(ApprovalKind::DeadPage.as_str())
            .execute(pool)
            .await,
        "non-ai_draft approval_kind on AI value table",
    );

    let insert_draft_with_kind_sql = format!(
        "INSERT INTO {} (approval_request_id, approval_kind, {}, field_name)
         VALUES ($1, $2, $3, 'spoilers')",
        tables.draft_table, tables.entity_id_column
    );
    assert_check_violation(
        sqlx::query(AssertSqlSafe(insert_draft_with_kind_sql.as_str()))
            .bind(dead_page_approval_id)
            .bind(ApprovalKind::DeadPage.as_str())
            .bind(entity_id)
            .execute(pool)
            .await,
        "non-ai_draft approval_kind on draft table",
    );

    assert_check_violation(
        sqlx::query(AssertSqlSafe(tables.build_insert_source_sql()))
            .bind(ai_value_id)
            .bind("")
            .execute(pool)
            .await,
        "empty source url",
    );
    assert_check_violation(
        sqlx::query(AssertSqlSafe(tables.build_insert_draft_sql()))
            .bind(ai_draft_approval_id)
            .bind(entity_id)
            .bind("")
            .execute(pool)
            .await,
        "empty draft field_name",
    );
    assert_check_violation(
        sqlx::query(AssertSqlSafe(tables.build_insert_attempt_sql()))
            .bind(entity_id)
            .bind("")
            .bind(attempted_at)
            .bind("FINISHED")
            .execute(pool)
            .await,
        "empty attempt field_name",
    );
}

struct SeededAiValueIds {
    primary_field: i64,
    distinct_field: i64,
    second_entity: i64,
}

async fn seed_ai_values_and_sources(
    pool: &sqlx::PgPool,
    tables: &EntityAiTables,
    first_entity_id: Uuid,
    second_entity_id: Uuid,
    approval_request_id: i64,
) -> Result<SeededAiValueIds, Error> {
    let insert_value_sql = tables.build_insert_value_sql();
    let insert_source_sql = tables.build_insert_source_sql();

    let primary_field: i64 = sqlx::query_scalar(AssertSqlSafe(insert_value_sql.as_str()))
        .bind(first_entity_id)
        .bind("spoilers")
        .bind("google.protobuf.StringValue")
        .bind(b"first value".as_slice())
        .bind(Some(approval_request_id))
        .fetch_one(pool)
        .await?;
    assert_unique_violation(
        sqlx::query(AssertSqlSafe(insert_value_sql.as_str()))
            .bind(first_entity_id)
            .bind("spoilers")
            .bind("google.protobuf.StringValue")
            .bind(b"second value".as_slice())
            .bind(Option::<i64>::None)
            .execute(pool)
            .await,
        "second AI value for the same entity and field",
    );

    let distinct_field: i64 = sqlx::query_scalar(AssertSqlSafe(insert_value_sql.as_str()))
        .bind(first_entity_id)
        .bind("other_field")
        .bind("google.protobuf.StringValue")
        .bind(b"other value".as_slice())
        .bind(Option::<i64>::None)
        .fetch_one(pool)
        .await?;
    let second_entity: i64 = sqlx::query_scalar(AssertSqlSafe(insert_value_sql.as_str()))
        .bind(second_entity_id)
        .bind("spoilers")
        .bind("google.protobuf.StringValue")
        .bind(b"second entity value".as_slice())
        .bind(Option::<i64>::None)
        .fetch_one(pool)
        .await?;

    for (ai_value_id, url) in [
        (primary_field, "https://example.invalid/page-1"),
        (distinct_field, "https://example.invalid/page-2"),
        (second_entity, "https://example.invalid/page-3"),
    ] {
        sqlx::query(AssertSqlSafe(insert_source_sql.as_str()))
            .bind(ai_value_id)
            .bind(url)
            .execute(pool)
            .await?;
    }
    assert_unique_violation(
        sqlx::query(AssertSqlSafe(insert_source_sql.as_str()))
            .bind(primary_field)
            .bind("https://example.invalid/page-1")
            .execute(pool)
            .await,
        "duplicate AI value source PK",
    );

    Ok(SeededAiValueIds {
        primary_field,
        distinct_field,
        second_entity,
    })
}

async fn seed_ai_drafts_and_attempts(
    pool: &sqlx::PgPool,
    tables: &EntityAiTables,
    first_entity_id: Uuid,
    second_entity_id: Uuid,
    approval_ids: [i64; 3],
    attempted_at: DateTime<Utc>,
) -> Result<(), Error> {
    let insert_draft_sql = tables.build_insert_draft_sql();
    let insert_attempt_sql = tables.build_insert_attempt_sql();

    for (approval_id, entity_id) in [
        (approval_ids[0], first_entity_id),
        (approval_ids[1], first_entity_id),
        (approval_ids[2], second_entity_id),
    ] {
        sqlx::query(AssertSqlSafe(insert_draft_sql.as_str()))
            .bind(approval_id)
            .bind(entity_id)
            .bind("spoilers")
            .execute(pool)
            .await?;
    }
    assert_unique_violation(
        sqlx::query(AssertSqlSafe(insert_draft_sql.as_str()))
            .bind(approval_ids[0])
            .bind(first_entity_id)
            .bind("other_field")
            .execute(pool)
            .await,
        "duplicate approval_request_id on draft table",
    );

    for (entity_id, status) in [(first_entity_id, "ONGOING"), (second_entity_id, "UPCOMING")] {
        sqlx::query(AssertSqlSafe(insert_attempt_sql.as_str()))
            .bind(entity_id)
            .bind("blank_field")
            .bind(attempted_at)
            .bind(status)
            .execute(pool)
            .await?;
    }
    assert_unique_violation(
        sqlx::query(AssertSqlSafe(insert_attempt_sql.as_str()))
            .bind(first_entity_id)
            .bind("blank_field")
            .bind(attempted_at)
            .bind("FINISHED")
            .execute(pool)
            .await,
        "duplicate attempt for the same entity and field",
    );
    Ok(())
}

async fn count_entity_ai_rows(
    pool: &sqlx::PgPool,
    tables: &EntityAiTables,
    entity_id: Uuid,
    ai_value_id: i64,
) -> Result<(i64, i64, i64, i64), Error> {
    let counts = sqlx::query_as(AssertSqlSafe(format!(
        "SELECT
             (SELECT COUNT(*) FROM {} WHERE {} = $1),
             (SELECT COUNT(*) FROM {} WHERE ai_value_id = $2),
             (SELECT COUNT(*) FROM {} WHERE {} = $1),
             (SELECT COUNT(*) FROM {} WHERE {} = $1)",
        tables.value_table,
        tables.entity_id_column,
        tables.source_table,
        tables.draft_table,
        tables.entity_id_column,
        tables.attempt_table,
        tables.entity_id_column,
    )))
    .bind(entity_id)
    .bind(ai_value_id)
    .fetch_one(pool)
    .await?;
    Ok(counts)
}

async fn assert_entity_ai_tables_enforce_constraints(
    pool: &sqlx::PgPool,
    tables: &EntityAiTables,
    first_entity_id: Uuid,
    second_entity_id: Uuid,
) -> Result<i64, Error> {
    assert_index_exists(pool, tables.value_table, tables.value_approval_index).await?;
    assert_index_exists(pool, tables.draft_table, tables.draft_field_index).await?;

    let approval_ids = [
        insert_test_approval_request(pool, ApprovalKind::AiDraft).await?,
        insert_test_approval_request(pool, ApprovalKind::AiDraft).await?,
        insert_test_approval_request(pool, ApprovalKind::AiDraft).await?,
    ];
    let extra_ai_draft_id = insert_test_approval_request(pool, ApprovalKind::AiDraft).await?;
    let dead_page_approval_id = insert_test_approval_request(pool, ApprovalKind::DeadPage).await?;
    let attempted_at = Utc::now();

    assert_entity_ai_foreign_keys(
        pool,
        tables,
        first_entity_id,
        approval_ids[0],
        dead_page_approval_id,
        attempted_at,
    )
    .await?;
    let seeded = seed_ai_values_and_sources(
        pool,
        tables,
        first_entity_id,
        second_entity_id,
        approval_ids[0],
    )
    .await?;
    assert_entity_ai_check_constraints(
        pool,
        tables,
        first_entity_id,
        seeded.primary_field,
        extra_ai_draft_id,
        dead_page_approval_id,
        attempted_at,
    )
    .await;
    seed_ai_drafts_and_attempts(
        pool,
        tables,
        first_entity_id,
        second_entity_id,
        approval_ids,
        attempted_at,
    )
    .await?;

    sqlx::query("DELETE FROM approval_request WHERE id = $1")
        .bind(approval_ids[0])
        .execute(pool)
        .await?;
    let (cleared_approval_id, preserved_kind): (Option<i64>, ApprovalKind) =
        sqlx::query_as(AssertSqlSafe(format!(
            "SELECT approval_request_id, approval_kind FROM {} WHERE id = $1",
            tables.value_table
        )))
        .bind(seeded.primary_field)
        .fetch_one(pool)
        .await?;
    assert_eq!(cleared_approval_id, None);
    assert_eq!(preserved_kind, ApprovalKind::AiDraft);
    let deleted_draft_count: i64 = sqlx::query_scalar(AssertSqlSafe(format!(
        "SELECT COUNT(*) FROM {} WHERE approval_request_id = $1",
        tables.draft_table
    )))
    .bind(approval_ids[0])
    .fetch_one(pool)
    .await?;
    assert_eq!(deleted_draft_count, 0);

    let delete_value_sql = format!("DELETE FROM {} WHERE id = $1", tables.value_table);
    sqlx::query(AssertSqlSafe(delete_value_sql))
        .bind(seeded.distinct_field)
        .execute(pool)
        .await?;
    let deleted_value_source_count: i64 = sqlx::query_scalar(AssertSqlSafe(format!(
        "SELECT COUNT(*) FROM {} WHERE ai_value_id = $1",
        tables.source_table
    )))
    .bind(seeded.distinct_field)
    .fetch_one(pool)
    .await?;
    assert_eq!(deleted_value_source_count, 0);

    sqlx::query(AssertSqlSafe(format!(
        "DELETE FROM {} WHERE id = $1",
        tables.entity_table
    )))
    .bind(first_entity_id)
    .execute(pool)
    .await?;
    assert_eq!(
        count_entity_ai_rows(pool, tables, first_entity_id, seeded.primary_field).await?,
        (0, 0, 0, 0)
    );
    assert_eq!(
        count_entity_ai_rows(pool, tables, second_entity_id, seeded.second_entity).await?,
        (1, 1, 1, 1)
    );

    Ok(seeded.second_entity)
}

#[sqlx::test(migrations = "./migrations")]
async fn ai_value_tables_enforce_keys_constraints_and_cascades(
    pool: sqlx::PgPool,
) -> Result<(), Error> {
    let ai_value_table_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM information_schema.tables
         WHERE table_schema = 'public'
           AND table_name IN (
               'anime_field_ai_value',
               'anime_field_ai_value_source',
               'anime_field_ai_draft',
               'anime_field_ai_value_attempt',
               'episode_field_ai_value',
               'episode_field_ai_value_source',
               'episode_field_ai_draft',
               'episode_field_ai_value_attempt',
               'character_field_ai_value',
               'character_field_ai_value_source',
               'character_field_ai_draft',
               'character_field_ai_value_attempt'
           )",
    )
    .fetch_one(&pool)
    .await?;
    assert_eq!(ai_value_table_count, 12);

    let first_anime_id = Uuid::now_v7();
    let second_anime_id = Uuid::now_v7();
    let parent_anime_id = Uuid::now_v7();
    for anime_id in [first_anime_id, second_anime_id, parent_anime_id] {
        sqlx::query("INSERT INTO anime (id) VALUES ($1)")
            .bind(anime_id)
            .execute(&pool)
            .await?;
    }

    let first_episode_id = Uuid::now_v7();
    let second_episode_id = Uuid::now_v7();
    for (episode_id, episode_number) in [(first_episode_id, 1_i32), (second_episode_id, 2_i32)] {
        sqlx::query("INSERT INTO episode (id, anime_id, episode_number) VALUES ($1, $2, $3)")
            .bind(episode_id)
            .bind(parent_anime_id)
            .bind(episode_number)
            .execute(&pool)
            .await?;
    }

    let first_character_id = Uuid::now_v7();
    let second_character_id = Uuid::now_v7();
    for (character_id, character_name) in [
        (first_character_id, "Spike Spiegel"),
        (second_character_id, "Faye Valentine"),
    ] {
        sqlx::query("INSERT INTO character (id, name) VALUES ($1, $2)")
            .bind(character_id)
            .bind(character_name)
            .execute(&pool)
            .await?;
    }

    assert_entity_ai_tables_enforce_constraints(
        &pool,
        &ANIME_AI_TABLES,
        first_anime_id,
        second_anime_id,
    )
    .await?;
    let surviving_episode_ai_value_id = assert_entity_ai_tables_enforce_constraints(
        &pool,
        &EPISODE_AI_TABLES,
        first_episode_id,
        second_episode_id,
    )
    .await?;
    assert_entity_ai_tables_enforce_constraints(
        &pool,
        &CHARACTER_AI_TABLES,
        first_character_id,
        second_character_id,
    )
    .await?;

    sqlx::query("DELETE FROM anime WHERE id = $1")
        .bind(parent_anime_id)
        .execute(&pool)
        .await?;
    assert_eq!(
        count_entity_ai_rows(
            &pool,
            &EPISODE_AI_TABLES,
            second_episode_id,
            surviving_episode_ai_value_id,
        )
        .await?,
        (0, 0, 0, 0)
    );

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn ai_value_tables_store_string_list_and_approval_kinds(
    pool: sqlx::PgPool,
) -> Result<(), Error> {
    for kind in [
        ApprovalKind::AiDraft,
        ApprovalKind::ProposedAtmosphere,
        ApprovalKind::ProposedMood,
    ] {
        let approval_request_id = insert_test_approval_request(&pool, kind).await?;
        let stored_kind: ApprovalKind =
            sqlx::query_scalar("SELECT kind FROM approval_request WHERE id = $1")
                .bind(approval_request_id)
                .fetch_one(&pool)
                .await?;
        assert_eq!(stored_kind, kind);
    }

    let unknown_kind_err = sqlx::query(
        "INSERT INTO approval_request (kind, proposal_message, proposal, created_by)
         VALUES ('unknown_ai_kind', 'test', '\\x00'::bytea, 'agent_service')",
    )
    .execute(&pool)
    .await
    .expect_err("unknown approval_kind must fail FK");
    assert!(Error::from(unknown_kind_err).is_foreign_key_violation());

    let anime_id = Uuid::now_v7();
    sqlx::query("INSERT INTO anime (id) VALUES ($1)")
        .bind(anime_id)
        .execute(&pool)
        .await?;

    for (field_name, expected_terms) in [
        ("atmosphere", vec!["rain-soaked neon", "quiet solitude"]),
        ("mood", vec!["melancholic", "bittersweet"]),
        ("empty_terms", vec![]),
    ] {
        let feel_terms = StringList {
            values: expected_terms
                .iter()
                .map(|term| (*term).to_owned())
                .collect(),
        };
        let encoded_terms = feel_terms.encode_to_vec();
        if expected_terms.is_empty() {
            assert_eq!(encoded_terms, Vec::<u8>::new());
        }

        sqlx::query(
            "INSERT INTO anime_field_ai_value
                 (anime_id, field_name, value_message, value, model_name, prompt_version)
             VALUES ($1, $2, 'shared_proto.v1.StringList', $3, 'qwen/test-v1', 'sha256:v1')",
        )
        .bind(anime_id)
        .bind(field_name)
        .bind(encoded_terms.as_slice())
        .execute(&pool)
        .await?;

        let (stored_message, stored_bytes): (String, Vec<u8>) = sqlx::query_as(
            "SELECT value_message, value
             FROM anime_field_ai_value
             WHERE anime_id = $1 AND field_name = $2",
        )
        .bind(anime_id)
        .bind(field_name)
        .fetch_one(&pool)
        .await?;
        assert_eq!(stored_message, "shared_proto.v1.StringList");

        let decoded_terms = StringList::decode(stored_bytes.as_slice())
            .expect("stored StringList bytes must decode");
        assert_eq!(decoded_terms, feel_terms);
    }

    Ok(())
}

#[sqlx::test(migrations = "./migrations")]
async fn approval_kind_decode_rejects_unknown_stored_value(
    pool: sqlx::PgPool,
) -> Result<(), Error> {
    let unknown_decode_err =
        sqlx::query_scalar::<_, ApprovalKind>("SELECT 'unknown_future_kind'::text")
            .fetch_one(&pool)
            .await
            .expect_err("unknown stored approval_kind must fail ColumnDecode");
    assert!(
        matches!(unknown_decode_err, sqlx::Error::ColumnDecode { .. }),
        "expected ColumnDecode, got {unknown_decode_err}"
    );
    assert!(
        unknown_decode_err
            .to_string()
            .contains("unknown approval kind"),
        "expected meaningful ApprovalKindError message, got {unknown_decode_err}"
    );
    assert!(Error::from(unknown_decode_err).is_database());
    Ok(())
}
