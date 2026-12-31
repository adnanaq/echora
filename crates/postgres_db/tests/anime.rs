//! Integration tests for work loads against PostgreSQL.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use std::collections::{BTreeMap, BTreeSet};

use chrono::{DateTime, Utc};
use echora_domain::{AnimeRelationType, EntityType, PageKey, Provider};
use postgres_db::{
    AnimeRelationsAndGraphInput, EpisodeListEntry, EpisodeReference, PageSource, SaveAnimeInput,
    delete_episode, load_anime, read_visible_anime, save_anime,
};
use sqlx::PgPool;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, build_defined_term, build_full_anime_details,
    build_full_company, build_full_schedule_and_stats, build_full_source_material,
    build_mal_page_key, build_mal_relation, count_outbox_events, insert_unmerged_anime,
    link_mal_anime_pages, read_row_versions, read_scan_counts, refuse_commits_after_update,
    store_page_body,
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
        &TestEventEncoder,
    )
    .await
    .expect("work save creates both episodes");
    delete_episode(
        &pool,
        removed_episode.episode_id,
        1,
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete episode 2");

    let loaded_anime = load_anime(&pool, anime_id).await.expect("load the work");

    assert_eq!(
        loaded_anime.known_episodes,
        vec![listed_episode, removed_episode]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_and_save_anime_read_only_episodes_of_their_work(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    // One connection, since PostgreSQL reports a session's own scans only once it flushes them.
    let pool = pool_options
        .max_connections(1)
        .connect_with(connect_options)
        .await
        .expect("connect one session");
    let anime_id = insert_unmerged_anime(&pool).await;
    let listed_episode = build_mal_episode(1, Some("21:1"));
    let deleted_episode = build_mal_episode(2, None);
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            1,
            "work-v1",
            vec![listed_episode.clone(), deleted_episode.clone()],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("work save creates both episodes");
    delete_episode(
        &pool,
        deleted_episode.episode_id,
        1,
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete episode 2");
    for fill_statement in [
        "INSERT INTO anime (id) SELECT uuidv7() FROM generate_series(1, 2000)",
        "INSERT INTO episode (id, anime_id, episode_number)
         SELECT uuidv7(), work.id, number FROM anime work, generate_series(3, 12) AS number
         WHERE work.merged_at IS NULL",
        "ANALYZE",
    ] {
        sqlx::query(fill_statement)
            .execute(&pool)
            .await
            .expect("fill the catalogue");
    }
    let counts_before_load = read_scan_counts(&pool, "episode").await;

    let loaded_anime = load_anime(&pool, anime_id).await.expect("load the work");

    let counts_after_load = read_scan_counts(&pool, "episode").await;
    assert_eq!(
        loaded_anime.known_episodes,
        vec![listed_episode.clone(), deleted_episode]
    );

    let new_episode = build_mal_episode(3, None);
    save_anime(
        &pool,
        &build_anime_save(
            anime_id,
            loaded_anime.version,
            "work-v2",
            vec![listed_episode, new_episode.clone()],
        ),
        &TestEventEncoder,
    )
    .await
    .expect("second save adds episode 3");

    let counts_after_save = read_scan_counts(&pool, "episode").await;
    assert!(!read_is_deleted(&pool, new_episode.episode_id).await);
    for (operation, counts_before, counts_after) in [
        ("load", counts_before_load, counts_after_load),
        ("save", counts_after_load, counts_after_save),
    ] {
        assert_eq!(
            counts_after.0, counts_before.0,
            "{operation} scanned episode"
        );
        // Several statements read the work's two or three episodes, out of 20,000 rows.
        assert!(
            counts_after.1 - counts_before.1 <= 50,
            "{operation} read {} episode rows",
            counts_after.1 - counts_before.1
        );
    }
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
async fn load_anime_stored_invalid_episode_address_returns_corrupt_data(pool: PgPool) {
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

    assert!(load_error.is_corrupt_data());
    assert!(
        load_error
            .to_string()
            .contains(&format!("source page of episode {episode_id}"))
    );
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
        &TestEventEncoder,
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
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("the first merge saves");
    let mut newer_merge_save = build_anime_save(anime_id, 2, "work-v1", Vec::new());
    newer_merge_save.merge_version = 2;

    let save_outcome = save_anime(&pool, &newer_merge_save, &TestEventEncoder)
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
        &TestEventEncoder,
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
        &TestEventEncoder,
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
        &TestEventEncoder,
    )
    .await
    .expect("save the episode");
    delete_episode(
        &pool,
        removed_episode.episode_id,
        1,
        None,
        &TestEventEncoder,
    )
    .await
    .expect("delete the episode");

    let restored_outcome = save_anime(
        &pool,
        &build_anime_save(anime_id, 2, "work-v2", vec![removed_episode.clone()]),
        &TestEventEncoder,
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
        &TestEventEncoder,
    )
    .await
    .expect("save both episodes");
    save_anime(
        &pool,
        &build_anime_save(anime_id, 2, "work-v2", vec![first_episode.clone()]),
        &TestEventEncoder,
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
        &TestEventEncoder,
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
        &TestEventEncoder,
    )
    .await
    .expect_err("two undeleted episodes cannot share a number");
    assert!(clash_error.is_unique_violation());
}

/// Every table a work's save writes, including the shared rows, graph edges and episodes it
/// reaches.
const WORK_SAVE_TABLES: [&str; 36] = [
    "anime",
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
    "provider_page_statistics_history",
    "anime_score_history",
    "anime_broadcast",
    "anime_hiatus",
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
    "episode",
    "episode_source",
    "episode_list_entry",
    "outbox",
];

/// Counts the rows of `table` that a save removed or rewrote, and the rows it added or rewrote.
fn count_row_changes(
    before: &BTreeMap<&str, BTreeSet<String>>,
    after: &BTreeMap<&str, BTreeSet<String>>,
    table: &str,
) -> (usize, usize) {
    (
        before[table].difference(&after[table]).count(),
        after[table].difference(&before[table]).count(),
    )
}

/// Stores a fetch of a work's MAL page, and returns the version the fetch leaves the work at.
async fn store_work_page(pool: &PgPool, anime_id: Uuid, address: &str, body: &str) -> i64 {
    store_page_body(
        pool,
        &build_mal_page_key(EntityType::Anime, address),
        body.as_bytes().to_vec(),
    )
    .await;
    sqlx::query_scalar("SELECT version FROM anime WHERE id = $1")
        .bind(anime_id)
        .fetch_one(pool)
        .await
        .expect("read the version")
}

async fn save_work_with_every_detail(pool: &PgPool) -> SaveAnimeInput {
    let sequel_id = insert_unmerged_anime(pool).await;
    link_mal_anime_pages(pool, sequel_id, &["2"]).await;
    let anime_id = insert_unmerged_anime(pool).await;
    link_mal_anime_pages(pool, anime_id, &["1"]).await;
    let expected_version = store_work_page(pool, anime_id, "1", "first fetch").await;

    let mut episode = build_mal_episode(1, Some("1:1"));
    episode.list_entries.push(EpisodeListEntry {
        provider: Provider::AniList,
        title: Some("Asteroid Blues".to_owned()),
        aired_at: None,
        duration_seconds: Some(1440),
        is_filler: Some(false),
        is_recap: Some(false),
    });
    let mut anime_save =
        build_anime_save(anime_id, expected_version, "every-detail-v1", vec![episode]);
    anime_save.score_weighted = Some(8.75);
    anime_save.details = build_full_anime_details();
    anime_save
        .details
        .genres
        .push(build_defined_term("comedy", "Comedy", 1));
    anime_save.schedule_and_stats = build_full_schedule_and_stats();
    anime_save.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![
            build_mal_relation(AnimeRelationType::Sequel, "2", None, None),
            build_mal_relation(AnimeRelationType::SideStory, "3", None, None),
        ],
        source_materials: vec![build_full_source_material()],
        companies: vec![build_full_company()],
    };
    save_anime(pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");
    anime_save.expected_version += 1;
    anime_save
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_changed_member_count_rewrites_only_its_statistics_row(pool: PgPool) {
    let mut anime_save = save_work_with_every_detail(&pool).await;
    anime_save.expected_version =
        store_work_page(&pool, anime_save.anime_id, "1", "second fetch").await;
    let before = read_row_versions(&pool, &WORK_SAVE_TABLES).await;
    for (table, row_versions) in &before {
        assert!(
            !row_versions.is_empty(),
            "{table} holds a row before the save"
        );
    }

    "every-detail-v2".clone_into(&mut anime_save.merged_record_hash);
    anime_save.schedule_and_stats.statistics[0].members = Some(5001);
    let outcome = save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the changed work saves");
    assert!(outcome.has_changed);

    let after = read_row_versions(&pool, &WORK_SAVE_TABLES).await;
    for table in WORK_SAVE_TABLES {
        let expected_changes = match table {
            "anime" | "anime_statistics" => (1, 1),
            "provider_page_statistics_history" | "outbox" => (0, 1),
            _ => (0, 0),
        };
        assert_eq!(
            count_row_changes(&before, &after, table),
            expected_changes,
            "{table}"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_changed_values_rewrite_only_their_rows_and_read_back(pool: PgPool) {
    let mut anime_save = save_work_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &WORK_SAVE_TABLES).await;

    "every-detail-v2".clone_into(&mut anime_save.merged_record_hash);
    let details = &mut anime_save.details;
    "Cowboy Bebop (TV)".clone_into(&mut details.titles[0].title);
    anime_save.score_mean = Some(8.6);
    let schedule = &mut anime_save.schedule_and_stats;
    schedule.external_sources[0].label = Some("Official Website".to_owned());
    schedule.streaming_sources[1].has_dub = Some(false);
    schedule.statistics[0].contextual_ranks[0].rank = 3;
    schedule.statistics[0].contextual_ranks[1].is_all_time = Some(true);
    let broadcast = schedule
        .broadcast
        .as_mut()
        .expect("the work has a broadcast");
    broadcast.next_episode_number = Some(2);
    let relations = &mut anime_save.relations_and_graph;
    relations.companies[0].description = Some("Animation studio".to_owned());
    relations.source_materials[0].chapters = Some(21);
    "https://myanimelist.net/manga/100/Cowboy_Bebop"
        .clone_into(&mut relations.source_materials[0].xrefs[1].url);
    anime_save.episodes[0].list_entries[0].duration_seconds = Some(1441);
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the changed work saves");

    let after = read_row_versions(&pool, &WORK_SAVE_TABLES).await;
    for table in WORK_SAVE_TABLES {
        let expected_changes = match table {
            "anime"
            | "anime_title"
            | "anime_external_source"
            | "anime_streaming_source"
            | "anime_broadcast"
            | "company"
            | "source_material"
            | "source_material_xref"
            | "episode"
            | "episode_list_entry" => (1, 1),
            "anime_statistics_contextual_rank" => (2, 2),
            "anime_score_history" | "outbox" => (0, 1),
            _ => (0, 0),
        };
        assert_eq!(
            count_row_changes(&before, &after, table),
            expected_changes,
            "{table}"
        );
    }

    let visible_anime = read_visible_anime(&pool, anime_save.anime_id)
        .await
        .expect("read the changed work");
    assert_eq!(visible_anime.titles, anime_save.details.titles);
    let saved_schedule = &anime_save.schedule_and_stats;
    assert!(
        visible_anime
            .external_sources
            .contains(&saved_schedule.external_sources[0])
    );
    assert!(
        visible_anime
            .streaming_sources
            .contains(&saved_schedule.streaming_sources[1])
    );
    for saved_rank in &saved_schedule.statistics[0].contextual_ranks {
        assert!(
            visible_anime.statistics[0]
                .contextual_ranks
                .contains(saved_rank)
        );
    }
    assert_eq!(visible_anime.broadcast, saved_schedule.broadcast);
    let saved_relations = &anime_save.relations_and_graph;
    assert_eq!(visible_anime.companies, saved_relations.companies);
    assert_eq!(visible_anime.related_source_material[0].chapters, Some(21));
    assert!(
        visible_anime.related_source_material[0]
            .xrefs
            .contains(&saved_relations.source_materials[0].xrefs[1])
    );
    let stored_duration: Option<i32> = sqlx::query_scalar(
        "SELECT duration_seconds FROM episode_list_entry WHERE episode_id = $1 AND provider = 'mal'",
    )
    .bind(anime_save.episodes[0].episode_id)
    .fetch_one(&pool)
    .await
    .expect("read the list entry");
    assert_eq!(stored_duration, Some(1441));
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_removed_entries_delete_only_their_rows(pool: PgPool) {
    let mut anime_save = save_work_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &WORK_SAVE_TABLES).await;

    "every-detail-v2".clone_into(&mut anime_save.merged_record_hash);
    anime_save
        .details
        .genres
        .retain(|genre| genre.key != "comedy");
    anime_save
        .relations_and_graph
        .relations
        .retain(|relation| relation.relation_type != AnimeRelationType::SideStory);
    anime_save
        .schedule_and_stats
        .streaming_sources
        .retain(|streaming| streaming.platform != "Netflix");
    anime_save.relations_and_graph.source_materials.clear();
    anime_save.relations_and_graph.companies.clear();
    anime_save.episodes[0]
        .list_entries
        .retain(|entry| entry.provider != Provider::AniList);
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the changed work saves");

    let after = read_row_versions(&pool, &WORK_SAVE_TABLES).await;
    for table in WORK_SAVE_TABLES {
        let expected_changes = match table {
            "anime" | "episode" => (1, 1),
            "anime_genre"
            | "anime_related_anime"
            | "anime_streaming_source"
            | "anime_related_source_material"
            | "episode_list_entry" => (1, 0),
            "anime_company" => (2, 0),
            "graph_edge" => (6, 0),
            "outbox" => (0, 1),
            _ => (0, 0),
        };
        assert_eq!(
            count_row_changes(&before, &after, table),
            expected_changes,
            "{table}"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_failed_commit_leaves_no_outbox_event(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    refuse_commits_after_update(&pool, "anime").await;

    let save_error = save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect_err("the commit fails");

    assert!(
        save_error.to_string().contains("refused at commit"),
        "{save_error}"
    );
    assert_eq!(count_outbox_events(&pool, anime_id).await, 0);
}

/// One `anime_score_history` row: its save's time, then the weighted, mean and median score.
type ScoreHistoryRow = (DateTime<Utc>, Option<f64>, Option<f64>, Option<f64>);

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_changed_own_score_adds_score_history_row(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let saved_scores = [
        (None, None, None),
        (Some(8.61), Some(8.58), Some(8.6)),
        (Some(8.61), Some(8.58), Some(8.6)),
        (Some(8.612), Some(8.58), Some(8.6)),
        (Some(8.63), Some(8.58), Some(8.6)),
        (Some(8.63), Some(8.59), Some(8.6)),
        (Some(8.63), Some(8.59), Some(8.65)),
        (None, Some(8.59), Some(8.65)),
        (None, None, None),
    ];
    let mut stored_version = 1;
    let mut updated_times = Vec::with_capacity(saved_scores.len());
    for (score_weighted, score_mean, score_median) in saved_scores {
        let anime_save = SaveAnimeInput {
            score_weighted,
            score_mean,
            score_median,
            ..build_anime_save(
                anime_id,
                stored_version,
                &format!("work-v{stored_version}"),
                Vec::new(),
            )
        };
        stored_version = save_anime(&pool, &anime_save, &TestEventEncoder)
            .await
            .expect("the score saves")
            .version;
        let updated_at: DateTime<Utc> =
            sqlx::query_scalar("SELECT updated_at FROM anime WHERE id = $1")
                .bind(anime_id)
                .fetch_one(&pool)
                .await
                .expect("read the save time");
        updated_times.push(updated_at);
    }

    let score_history: Vec<ScoreHistoryRow> = sqlx::query_as(
        "SELECT recorded_at, score_weighted::float8, score_mean::float8, score_median::float8
             FROM anime_score_history WHERE anime_id = $1 ORDER BY recorded_at",
    )
    .bind(anime_id)
    .fetch_all(&pool)
    .await
    .expect("read the score history");
    assert_eq!(
        score_history,
        vec![
            (updated_times[1], Some(8.61), Some(8.58), Some(8.6)),
            (updated_times[4], Some(8.63), Some(8.58), Some(8.6)),
            (updated_times[5], Some(8.63), Some(8.59), Some(8.6)),
            (updated_times[6], Some(8.63), Some(8.59), Some(8.65)),
            (updated_times[7], None, Some(8.59), Some(8.65)),
            (updated_times[8], None, None, None),
        ]
    );
}
