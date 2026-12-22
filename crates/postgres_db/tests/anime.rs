//! Integration tests for work loads against PostgreSQL.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use std::collections::BTreeSet;

use echora_domain::{EntityType, PageKey, Provider};
use postgres_db::{
    AnimeRelationInput, AnimeRelationsAndGraphInput, EpisodeListEntry, EpisodeReference,
    PageSource, SaveAnimeInput, delete_episode, load_anime, save_anime,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::support::{
    build_anime_save, build_full_anime_details, build_full_company, build_full_schedule_and_stats,
    build_full_source_material, insert_unmerged_anime, link_mal_anime_pages, read_row_versions,
};

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_returns_undeleted_then_deleted_known_episodes(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let listed_episode = EpisodeReference {
        episode_id: Uuid::now_v7(),
        episode_number: 1,
        title: "Placeholder episode 1".to_owned(),
        page_sources: vec![PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:1").expect("valid key"),
            source: None,
            title: None,
        }],
        list_entries: vec![EpisodeListEntry {
            provider: Provider::Mal,
            title: Some("Placeholder episode 1".to_owned()),
            aired_at: None,
            duration_seconds: Some(1440),
            is_filler: Some(false),
            is_recap: Some(false),
        }],
    };
    let removed_episode = EpisodeReference {
        episode_id: Uuid::now_v7(),
        episode_number: 2,
        title: "Placeholder episode 2".to_owned(),
        page_sources: Vec::new(),
        list_entries: Vec::new(),
    };
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            1,
            "work-v1",
            vec![listed_episode.clone(), removed_episode.clone()],
        ),
    )
    .await
    .expect("work save creates both episodes");
    delete_episode(&pool, removed_episode.episode_id, 1, None)
        .await
        .expect("delete episode 2");

    let loaded_anime = load_anime(&pool, anime_id).await.expect("load the work");

    assert_eq!(
        loaded_anime.known_episodes,
        vec![listed_episode, removed_episode]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_never_fetched_source_page_returns_no_source_pages(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', '21')",
    )
    .execute(&pool)
    .await
    .expect("insert never-fetched page");
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', '21')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link the page");

    let loaded_anime = load_anime(&pool, anime_id).await.expect("load the work");

    assert_eq!(loaded_anime.source_pages, Vec::new());
}

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_stored_invalid_episode_address_returns_invalid_argument(pool: PgPool) {
    let anime_id = Uuid::now_v7();
    let episode_id = Uuid::now_v7();
    sqlx::query("INSERT INTO anime (id) VALUES ($1)")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("insert placeholder work");
    sqlx::query("INSERT INTO episode (id, anime_id, episode_number) VALUES ($1, $2, 1)")
        .bind(episode_id)
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("insert placeholder episode");
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'episode', 'not-numeric')",
    )
    .execute(&pool)
    .await
    .expect("insert page with an invalid address");
    sqlx::query(
        "INSERT INTO episode_source (episode_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'episode', 'not-numeric')",
    )
    .bind(episode_id)
    .execute(&pool)
    .await
    .expect("link the page");

    let load_error = load_anime(&pool, anime_id)
        .await
        .expect_err("an invalid stored address must be refused");

    assert!(load_error.is_invalid_argument());
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_timestamps_share_transaction_time(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let new_episode = EpisodeReference {
        episode_id: Uuid::now_v7(),
        episode_number: 1,
        title: "Placeholder episode 1".to_owned(),
        page_sources: Vec::new(),
        list_entries: Vec::new(),
    };
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", vec![new_episode.clone()]),
    )
    .await
    .expect("the work saves");

    let (anime_updated_at, anime_merged_at, episode_created_at, event_created_at): (
        chrono::DateTime<chrono::Utc>,
        Option<chrono::DateTime<chrono::Utc>>,
        chrono::DateTime<chrono::Utc>,
        chrono::DateTime<chrono::Utc>,
    ) = sqlx::query_as(
        "SELECT a.updated_at, a.merged_at, e.created_at, o.created_at
         FROM anime a
         JOIN episode e ON e.id = $2
         JOIN outbox o ON o.entity_id = a.id AND o.subject = 'anime.created'
         WHERE a.id = $1",
    )
    .bind(anime_id)
    .bind(new_episode.episode_id)
    .fetch_one(&pool)
    .await
    .expect("read the save's timestamps");

    assert_eq!(anime_merged_at, Some(anime_updated_at));
    assert_eq!(episode_created_at, anime_updated_at);
    assert_eq!(event_created_at, anime_updated_at);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_unchanged_hash_from_newer_merge_records_merge_version(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    save_anime(&pool, &build_anime_save(anime_id, 1, "work-v1", Vec::new()))
        .await
        .expect("the first merge saves");
    let mut newer_merge_save = build_anime_save(anime_id, 2, "work-v1", Vec::new());
    newer_merge_save.merge_version = 2;

    let save_outcome = save_anime(&pool, &newer_merge_save)
        .await
        .expect("the unchanged save succeeds");
    let (stored_version, stored_merge_version, event_count): (i64, Option<i32>, i64) =
        sqlx::query_as(
            "SELECT a.version, a.merge_version,
                    (SELECT COUNT(*) FROM outbox o WHERE o.entity_id = a.id)
             FROM anime a WHERE a.id = $1",
        )
        .bind(anime_id)
        .fetch_one(&pool)
        .await
        .expect("read the work");

    assert!(!save_outcome.has_changed);
    assert_eq!(stored_version, 2);
    assert_eq!(stored_merge_version, Some(2));
    assert_eq!(event_count, 1);
}

fn build_mal_episode(episode_number: i32, page_address: Option<&str>) -> EpisodeReference {
    let page_sources: Vec<PageSource> = page_address
        .map(|address| PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Episode, address).expect("valid key"),
            source: None,
            title: None,
        })
        .into_iter()
        .collect();
    let list_entries = page_sources
        .iter()
        .map(|_| EpisodeListEntry {
            provider: Provider::Mal,
            title: None,
            aired_at: None,
            duration_seconds: Some(1440),
            is_filler: None,
            is_recap: None,
        })
        .collect();
    EpisodeReference {
        episode_id: Uuid::now_v7(),
        episode_number,
        title: format!("Episode {episode_number}"),
        page_sources,
        list_entries,
    }
}

async fn read_is_deleted(pool: &PgPool, episode_id: Uuid) -> bool {
    sqlx::query_scalar("SELECT deleted_at IS NOT NULL FROM episode WHERE id = $1")
        .bind(episode_id)
        .fetch_one(pool)
        .await
        .expect("read episode deletion")
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_removes_only_unlisted_episodes_without_pages_entries_or_corrections(
    pool: PgPool,
) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let listed_episode = build_mal_episode(1, Some("21:1"));
    let empty_episode = build_mal_episode(2, None);
    let corrected_episode = build_mal_episode(3, None);
    let paged_episode = build_mal_episode(4, Some("21:4"));
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            1,
            "work-v1",
            vec![
                listed_episode.clone(),
                empty_episode.clone(),
                corrected_episode.clone(),
                paged_episode.clone(),
            ],
        ),
    )
    .await
    .expect("save all four episodes");
    sqlx::query(
        "INSERT INTO episode_field_correction (episode_id, field_name, value_message, value, approved_by)
         VALUES ($1, 'title', 'google.protobuf.StringValue', '\\x00'::bytea, 'operator')",
    )
    .bind(corrected_episode.episode_id)
    .execute(&pool)
    .await
    .expect("insert a correction");

    save_anime(
        &pool,
        &build_anime_save(anime_id, 2, "work-v2", vec![listed_episode.clone()]),
    )
    .await
    .expect("save only the first episode");

    assert!(read_is_deleted(&pool, empty_episode.episode_id).await);
    assert!(!read_is_deleted(&pool, corrected_episode.episode_id).await);
    assert!(!read_is_deleted(&pool, paged_episode.episode_id).await);
    assert!(!read_is_deleted(&pool, listed_episode.episode_id).await);
    let deleted_subjects: Vec<String> = sqlx::query_scalar(
        "SELECT subject FROM outbox WHERE subject = 'episode.deleted' ORDER BY id",
    )
    .fetch_all(&pool)
    .await
    .expect("read deletion events");
    assert_eq!(deleted_subjects, vec!["episode.deleted".to_owned()]);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_lists_deleted_episode_again_brings_it_back(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let removed_episode = build_mal_episode(1, Some("21:1"));
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", vec![removed_episode.clone()]),
    )
    .await
    .expect("save the episode");
    delete_episode(&pool, removed_episode.episode_id, 1, None)
        .await
        .expect("delete the episode");

    let restored_outcome = save_anime(
        &pool,
        &build_anime_save(anime_id, 2, "work-v2", vec![removed_episode.clone()]),
    )
    .await
    .expect("list the deleted episode again");

    assert_eq!(
        restored_outcome.created_episode_ids,
        vec![removed_episode.episode_id]
    );
    assert!(!read_is_deleted(&pool, removed_episode.episode_id).await);
    let restored_version: i64 = sqlx::query_scalar("SELECT version FROM episode WHERE id = $1")
        .bind(removed_episode.episode_id)
        .fetch_one(&pool)
        .await
        .expect("read the episode version");
    assert_eq!(restored_version, 3);
}

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_lists_deleted_episodes_after_undeleted_ones_and_refuses_number_clash(
    pool: PgPool,
) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let first_episode = build_mal_episode(1, Some("21:1"));
    let unlisted_episode = build_mal_episode(3, None);
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            1,
            "work-v1",
            vec![first_episode.clone(), unlisted_episode.clone()],
        ),
    )
    .await
    .expect("save both episodes");
    save_anime(
        &pool,
        &build_anime_save(anime_id, 2, "work-v2", vec![first_episode.clone()]),
    )
    .await
    .expect("stop listing the third episode");
    let replacing_episode = build_mal_episode(3, Some("21:3"));
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            3,
            "work-v3",
            vec![first_episode.clone(), replacing_episode.clone()],
        ),
    )
    .await
    .expect("list a new third episode");

    let known_episodes = load_anime(&pool, anime_id)
        .await
        .expect("load the work")
        .known_episodes;

    assert_eq!(
        known_episodes
            .iter()
            .map(|episode| (episode.episode_id, episode.episode_number))
            .collect::<Vec<_>>(),
        vec![
            (first_episode.episode_id, 1),
            (replacing_episode.episode_id, 3),
            (unlisted_episode.episode_id, 3),
        ]
    );
    let clash_error = save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            4,
            "work-v4",
            vec![first_episode, replacing_episode, unlisted_episode],
        ),
    )
    .await
    .expect_err("two undeleted episodes cannot share a number");
    assert!(clash_error.is_unique_violation());
}

/// Every table a work's save writes, including the shared rows and graph edges it reaches.
const WORK_SAVE_TABLES: [&str; 28] = [
    "anime_title",
    "anime_synonym",
    "anime_genre",
    "anime_tag",
    "anime_demographic",
    "anime_content_warning",
    "anime_theme",
    "anime_image",
    "anime_theme_song",
    "anime_trailer",
    "anime_external_source",
    "anime_streaming_source",
    "anime_streaming_source_subtitle_language",
    "anime_statistics",
    "anime_statistics_contextual_rank",
    "anime_broadcast",
    "anime_related_anime",
    "anime_related_source_material",
    "anime_company",
    "source_material",
    "source_material_xref",
    "source_material_image",
    "company",
    "company_xref",
    "graph_edge",
    "theme",
    "trailer",
    "external_source",
];

fn build_mal_relation(relation_type: &str, address: &str) -> AnimeRelationInput {
    AnimeRelationInput {
        provider: Provider::Mal,
        relation_type: relation_type.to_owned(),
        target_page_source: PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Anime, address).expect("valid key"),
            source: None,
            title: None,
        },
    }
}

async fn save_work_with_every_detail(pool: &PgPool) -> SaveAnimeInput {
    let sequel_id = insert_unmerged_anime(pool).await;
    link_mal_anime_pages(pool, sequel_id, &["2"]).await;
    let anime_id = insert_unmerged_anime(pool).await;
    link_mal_anime_pages(pool, anime_id, &["1"]).await;

    let mut anime_save = build_anime_save(anime_id, 1, "every-detail-v1", Vec::new());
    anime_save.details = build_full_anime_details();
    anime_save.details.genres.push("Comedy".to_owned());
    anime_save.schedule_and_stats = build_full_schedule_and_stats();
    anime_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![
            build_mal_relation("SEQUEL", "2"),
            build_mal_relation("SIDE_STORY", "3"),
        ],
        source_materials: vec![build_full_source_material()],
        companies: vec![build_full_company()],
    };
    save_anime(pool, &anime_save).await.expect("the work saves");
    anime_save.expected_version += 1;
    anime_save
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_changed_member_count_rewrites_only_its_statistics_row(pool: PgPool) {
    let mut anime_save = save_work_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &WORK_SAVE_TABLES).await;
    for (table, row_versions) in &before {
        assert!(
            !row_versions.is_empty(),
            "{table} holds a row before the save"
        );
    }

    "every-detail-v2".clone_into(&mut anime_save.merged_record_hash);
    anime_save.schedule_and_stats.statistics[0].members = Some(5001);
    let outcome = save_anime(&pool, &anime_save)
        .await
        .expect("the changed work saves");
    assert!(outcome.has_changed);

    let after = read_row_versions(&pool, &WORK_SAVE_TABLES).await;
    for table in WORK_SAVE_TABLES {
        let rewritten_rows = before[table].difference(&after[table]).count();
        let expected_rewrites = usize::from(table == "anime_statistics");
        assert_eq!(rewritten_rows, expected_rewrites, "{table}");
        assert_eq!(before[table].len(), after[table].len(), "{table}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_removed_entries_delete_only_their_rows(pool: PgPool) {
    let mut anime_save = save_work_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &WORK_SAVE_TABLES).await;

    "every-detail-v2".clone_into(&mut anime_save.merged_record_hash);
    anime_save.details.genres.retain(|genre| genre != "Comedy");
    anime_save
        .relations_and_graph
        .relations
        .retain(|relation| relation.relation_type != "SIDE_STORY");
    anime_save
        .schedule_and_stats
        .streaming_sources
        .retain(|streaming| streaming.platform != "Netflix");
    save_anime(&pool, &anime_save)
        .await
        .expect("the changed work saves");

    let after = read_row_versions(&pool, &WORK_SAVE_TABLES).await;
    for table in WORK_SAVE_TABLES {
        let kept_rows: BTreeSet<&String> = after[table].iter().collect();
        assert!(
            after[table].is_subset(&before[table]),
            "{table} rewrote or added a row: {kept_rows:?}"
        );
        let removed_rows = before[table].len() - after[table].len();
        let expected_removals = usize::from(matches!(
            table,
            "anime_genre" | "anime_related_anime" | "anime_streaming_source"
        ));
        assert_eq!(removed_rows, expected_removals, "{table}");
    }
}
