//! Integration tests for visible work reads (`read_visible_anime`).

mod support;

use chrono::{Duration, NaiveDate, Utc};
use echora_domain::{
    AnimeRating, AnimeRelationType, AnimeSeason, AnimeStatus, AnimeType, EntityType, PageKey,
    Provider, SourceMaterialType,
};
use postgres_db::{
    AnimeHiatusInput, AnimeRelationInput, AnimeRelationsAndGraphInput, PageSource,
    RelatedAnimeSummary, VisibleAnimeRelation, link_anime_source_page, read_visible_anime,
    save_anime,
};
use sqlx::PgPool;
use url::Url;
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, build_full_anime_details, build_full_company,
    build_full_schedule_and_stats, build_full_source_material, build_mal_page_source,
    insert_unmerged_anime, link_mal_anime_pages,
};

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_returns_every_saved_field(pool: PgPool) {
    let now = Utc::now();
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;

    let details = build_full_anime_details();
    let source_material = build_full_source_material();
    let company = build_full_company();
    let mut save_input = build_anime_save(anime_id, 1, "cb-v1", Vec::new());
    save_input.title = "Cowboy Bebop".to_owned();
    save_input.title_english = Some("Cowboy Bebop".to_owned());
    save_input.anime_type = AnimeType::TvSpecial;
    save_input.status = AnimeStatus::Finished;
    save_input.rating = AnimeRating::Pg13;
    save_input.season = Some(AnimeSeason::Spring);
    save_input.source_material = Some(SourceMaterialType::Original);
    save_input.year = Some(1998);
    save_input.month = Some(4);
    save_input.episode_count = 26;
    save_input.aired_from = Some(now - Duration::days(100));
    save_input.score_weighted = Some(8.75);
    save_input.details = details.clone();
    save_input.schedule_and_stats = build_full_schedule_and_stats();
    save_input.relations_and_graph = AnimeRelationsAndGraphInput {
        source_materials: vec![source_material.clone()],
        companies: vec![company.clone()],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_input.page_sources = vec![build_mal_page_source(
        EntityType::Anime,
        "1",
        "https://myanimelist.net/anime/1/Cowboy_Bebop",
    )];
    save_anime(&pool, &save_input, &TestEventEncoder)
        .await
        .expect("save anime");
    sqlx::query("UPDATE anime SET plot = $1, setting = $2, spoilers = $3 WHERE id = $4")
        .bind("Episodic bounties tighten into a syndicate reckoning.")
        .bind("2071 solar system frontier.")
        .bind("Spike confronts Vicious on the syndicate tower.")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("set anime AI text fields");
    sqlx::query(
        "INSERT INTO anime_hiatus (anime_id, reason, hiatus_from, hiatus_until, ended_at)
         VALUES ($1, 'Broadcast break', '1998-05-01', '1998-05-08', now())",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("insert past hiatus");
    sqlx::query("INSERT INTO atmosphere (name) VALUES ('jazz noir'), ('dusty frontier')")
        .execute(&pool)
        .await
        .expect("insert atmosphere terms");
    sqlx::query("INSERT INTO mood (name) VALUES ('melancholic'), ('bittersweet')")
        .execute(&pool)
        .await
        .expect("insert mood terms");
    sqlx::query(
        "INSERT INTO anime_atmosphere (anime_id, atmosphere) VALUES ($1, 'jazz noir'), ($1, 'dusty frontier')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("attach atmosphere terms");
    sqlx::query(
        "INSERT INTO anime_mood (anime_id, mood) VALUES ($1, 'melancholic'), ($1, 'bittersweet')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("attach mood terms");

    let visible_anime = read_visible_anime(&pool, anime_id)
        .await
        .expect("read visible anime");
    assert_eq!(visible_anime.anime_type, AnimeType::TvSpecial);
    assert_eq!(visible_anime.rating, AnimeRating::Pg13);
    assert_eq!(
        visible_anime.plot.as_deref(),
        Some("Episodic bounties tighten into a syndicate reckoning.")
    );
    assert_eq!(
        visible_anime.setting.as_deref(),
        Some("2071 solar system frontier.")
    );
    assert_eq!(
        visible_anime.spoilers.as_deref(),
        Some("Spike confronts Vicious on the syndicate tower.")
    );
    assert_eq!(
        visible_anime.atmosphere,
        vec!["dusty frontier", "jazz noir"]
    );
    assert_eq!(visible_anime.mood, vec!["bittersweet", "melancholic"]);
    assert_eq!(visible_anime.score_weighted, Some(8.75));
    assert_eq!(visible_anime.titles, details.titles);
    assert_eq!(visible_anime.themes, details.themes);
    assert_eq!(visible_anime.images, details.images);
    assert_eq!(
        visible_anime.sources,
        vec!["https://myanimelist.net/anime/1/Cowboy_Bebop"]
    );
    assert_eq!(visible_anime.partial_sources, Vec::<String>::new());
    let saved_schedule = build_full_schedule_and_stats();
    let mut merge_ordered_streaming = saved_schedule.streaming_sources.clone();
    merge_ordered_streaming.reverse();
    let mut merge_ordered_openings = saved_schedule.opening_themes.clone();
    merge_ordered_openings.reverse();
    assert_eq!(visible_anime.opening_themes, merge_ordered_openings);
    assert_eq!(visible_anime.ending_themes, saved_schedule.ending_themes);
    let merge_ordered_trailers = vec![
        saved_schedule.trailers[0].clone(),
        saved_schedule.trailers[2].clone(),
        saved_schedule.trailers[1].clone(),
    ];
    assert_eq!(visible_anime.trailers, merge_ordered_trailers);
    let mut merge_ordered_links = saved_schedule.external_sources.clone();
    merge_ordered_links.rotate_right(1);
    assert_eq!(visible_anime.external_sources, merge_ordered_links);
    assert_eq!(visible_anime.streaming_sources, merge_ordered_streaming);
    let mut merge_ordered_statistics = saved_schedule.statistics.clone();
    let saved_ranks = &saved_schedule.statistics[0].contextual_ranks;
    merge_ordered_statistics[0].contextual_ranks = vec![
        saved_ranks[1].clone(),
        saved_ranks[2].clone(),
        saved_ranks[0].clone(),
    ];
    assert_eq!(visible_anime.statistics, merge_ordered_statistics);
    assert_eq!(visible_anime.broadcast, saved_schedule.broadcast);
    assert_eq!(visible_anime.hiatus, saved_schedule.hiatus);
    assert_eq!(
        visible_anime.past_hiatuses,
        [AnimeHiatusInput {
            reason: Some("Broadcast break".to_owned()),
            hiatus_from: NaiveDate::from_ymd_opt(1998, 5, 1),
            hiatus_until: NaiveDate::from_ymd_opt(1998, 5, 8),
        }]
    );
    assert_eq!(visible_anime.related_source_material, vec![source_material]);
    assert_eq!(visible_anime.companies, vec![company]);

    save_input.expected_version = 2;
    save_input.merged_record_hash = "anime-full-v2".to_owned();
    save_input.title = "Cowboy Bebop (Updated)".to_owned();
    let second_save = save_anime(&pool, &save_input, &TestEventEncoder)
        .await
        .expect("second save succeeds");
    assert!(second_save.has_changed);
    let visible_after_save = read_visible_anime(&pool, anime_id)
        .await
        .expect("read visible anime after second save");
    assert_eq!(visible_after_save.title, "Cowboy Bebop (Updated)");
    assert_eq!(visible_after_save.plot, visible_anime.plot);
    assert_eq!(visible_after_save.setting, visible_anime.setting);
    assert_eq!(visible_after_save.spoilers, visible_anime.spoilers);
    assert_eq!(visible_after_save.atmosphere, visible_anime.atmosphere);
    assert_eq!(visible_after_save.mood, visible_anime.mood);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_unmerged_or_deleted_returns_not_found(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    assert!(
        read_visible_anime(&pool, anime_id)
            .await
            .expect_err("unmerged work")
            .is_not_found()
    );
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("save anime");
    sqlx::query("UPDATE anime SET deleted_at = now() WHERE id = $1")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("delete work");
    assert!(
        read_visible_anime(&pool, anime_id)
            .await
            .expect_err("deleted work")
            .is_not_found()
    );
    assert!(
        read_visible_anime(&pool, Uuid::now_v7())
            .await
            .expect_err("missing work")
            .is_not_found()
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_relations_resolve_only_other_visible_works(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let sequel_id = insert_unmerged_anime(&pool).await;
    let unmerged_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;
    link_mal_anime_pages(&pool, sequel_id, &["2"]).await;
    link_mal_anime_pages(&pool, unmerged_id, &["3"]).await;
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('mal', 'anime', '4'), ('mal', 'anime', '5'), ('anilist', 'anime', '22')",
    )
    .execute(&pool)
    .await
    .expect("insert unowned pages");
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'anilist', 'anime', '22')",
    )
    .bind(sequel_id)
    .execute(&pool)
    .await
    .expect("link second sequel page");

    let mut sequel_save = build_anime_save(sequel_id, 1, "sequel-v1", Vec::new());
    sequel_save.title = "Sequel".to_owned();
    sequel_save.anime_type = AnimeType::Movie;
    sequel_save.status = AnimeStatus::Upcoming;
    sequel_save.year = Some(2027);
    sequel_save.episode_count = 1;
    sequel_save.page_sources = vec![
        build_mal_page_source(
            EntityType::Anime,
            "2",
            "https://myanimelist.net/anime/2/Sequel",
        ),
        PageSource {
            page_key: PageKey::new(Provider::AniList, EntityType::Anime, "22")
                .expect("valid page key"),
            source: Some(Url::parse("https://anilist.co/anime/22").expect("valid URL")),
            title: None,
        },
    ];
    save_anime(&pool, &sequel_save, &TestEventEncoder)
        .await
        .expect("save sequel");

    let relation = |relation_type: AnimeRelationType, address: &str| AnimeRelationInput {
        provider: Provider::Mal,
        relation_type,
        target_page_source: PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Anime, address)
                .expect("valid page key"),
            source: Some(
                Url::parse(&format!("https://myanimelist.net/anime/{address}")).expect("valid URL"),
            ),
            title: Some(format!("Work {address}")),
        },
    };
    let anilist_relation = AnimeRelationInput {
        provider: Provider::AniList,
        relation_type: AnimeRelationType::SideStory,
        target_page_source: PageSource {
            page_key: PageKey::new(Provider::AniList, EntityType::Anime, "22")
                .expect("valid page key"),
            source: Some(Url::parse("https://anilist.co/anime/22").expect("valid URL")),
            title: None,
        },
    };
    let mut save_input = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    save_input.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![
            relation(AnimeRelationType::Sequel, "2"),
            anilist_relation,
            relation(AnimeRelationType::SideStory, "3"),
            relation(AnimeRelationType::SpinOff, "4"),
            relation(AnimeRelationType::SpinOff, "5"),
            relation(AnimeRelationType::Summary, "1"),
        ],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &save_input, &TestEventEncoder)
        .await
        .expect("save work");

    let visible_anime = read_visible_anime(&pool, anime_id)
        .await
        .expect("read work");
    assert_eq!(
        visible_anime.related_anime,
        vec![
            VisibleAnimeRelation {
                relation_type: AnimeRelationType::Sequel,
                target_page_sources: vec![
                    "https://anilist.co/anime/22".to_owned(),
                    "https://myanimelist.net/anime/2/Sequel".to_owned(),
                ],
                target_page_title: Some("Work 2".to_owned()),
                target_anime: Some(RelatedAnimeSummary {
                    anime_id: sequel_id,
                    title: "Sequel".to_owned(),
                    anime_type: AnimeType::Movie,
                    status: AnimeStatus::Upcoming,
                    year: Some(2027),
                    episode_count: 1,
                }),
            },
            VisibleAnimeRelation {
                relation_type: AnimeRelationType::SideStory,
                target_page_sources: vec!["https://myanimelist.net/anime/3".to_owned()],
                target_page_title: Some("Work 3".to_owned()),
                target_anime: None,
            },
            VisibleAnimeRelation {
                relation_type: AnimeRelationType::SpinOff,
                target_page_sources: vec!["https://myanimelist.net/anime/4".to_owned()],
                target_page_title: Some("Work 4".to_owned()),
                target_anime: None,
            },
            VisibleAnimeRelation {
                relation_type: AnimeRelationType::SpinOff,
                target_page_sources: vec!["https://myanimelist.net/anime/5".to_owned()],
                target_page_title: Some("Work 5".to_owned()),
                target_anime: None,
            },
            VisibleAnimeRelation {
                relation_type: AnimeRelationType::Summary,
                target_page_sources: vec!["https://myanimelist.net/anime/1".to_owned()],
                target_page_title: Some("Work 1".to_owned()),
                target_anime: None,
            },
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_unheld_target_pages_join_once_a_work_holds_them(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;
    let target_page = |provider: Provider, title: &str| PageSource {
        page_key: PageKey::new(provider, EntityType::Anime, "7").expect("valid page key"),
        source: Some(Url::parse(&format!("https://{provider}.test/anime/7")).expect("valid URL")),
        title: Some(title.to_owned()),
    };
    let mut save_input = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    save_input.relations_and_graph = AnimeRelationsAndGraphInput {
        relations: vec![
            AnimeRelationInput {
                provider: Provider::AniList,
                relation_type: AnimeRelationType::SideStory,
                target_page_source: target_page(Provider::AniList, "AniList Movie"),
            },
            AnimeRelationInput {
                provider: Provider::Mal,
                relation_type: AnimeRelationType::Sequel,
                target_page_source: target_page(Provider::Mal, "MAL Movie"),
            },
            AnimeRelationInput {
                provider: Provider::AniDb,
                relation_type: AnimeRelationType::Other,
                target_page_source: target_page(Provider::Mal, "MAL Movie"),
            },
            AnimeRelationInput {
                provider: Provider::AnimeSchedule,
                relation_type: AnimeRelationType::SpinOff,
                target_page_source: target_page(Provider::Mal, "MAL Movie"),
            },
        ],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &save_input, &TestEventEncoder)
        .await
        .expect("save work");

    let unheld_relations = read_visible_anime(&pool, anime_id)
        .await
        .expect("read work")
        .related_anime;
    assert_eq!(
        unheld_relations,
        vec![
            VisibleAnimeRelation {
                relation_type: AnimeRelationType::Sequel,
                target_page_sources: vec!["https://mal.test/anime/7".to_owned()],
                target_page_title: Some("MAL Movie".to_owned()),
                target_anime: None,
            },
            VisibleAnimeRelation {
                relation_type: AnimeRelationType::SideStory,
                target_page_sources: vec!["https://anilist.test/anime/7".to_owned()],
                target_page_title: Some("AniList Movie".to_owned()),
                target_anime: None,
            },
        ]
    );

    let movie_id = insert_unmerged_anime(&pool).await;
    for provider in [Provider::Mal, Provider::AniList] {
        link_anime_source_page(
            &pool,
            movie_id,
            &PageKey::new(provider, EntityType::Anime, "7").expect("valid page key"),
            &TestEventEncoder,
        )
        .await
        .expect("link the movie's page");
    }
    let mut movie_save = build_anime_save(movie_id, 3, "movie-v1", Vec::new());
    movie_save.title = "The Movie".to_owned();
    movie_save.anime_type = AnimeType::Movie;
    save_anime(&pool, &movie_save, &TestEventEncoder)
        .await
        .expect("save the movie");

    let held_relations = read_visible_anime(&pool, anime_id)
        .await
        .expect("read work again")
        .related_anime;
    assert_eq!(held_relations.len(), 1, "{held_relations:?}");
    assert_eq!(held_relations[0].relation_type, AnimeRelationType::Sequel);
    assert_eq!(
        held_relations[0].target_page_sources,
        vec![
            "https://anilist.test/anime/7".to_owned(),
            "https://mal.test/anime/7".to_owned(),
        ]
    );
    assert_eq!(
        held_relations[0]
            .target_anime
            .as_ref()
            .map(|summary| (summary.anime_id, summary.title.as_str())),
        Some((movie_id, "The Movie"))
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_related_types_match_graph_edges_from_both_works(pool: PgPool) {
    let stay_night_id = insert_unmerged_anime(&pool).await;
    let prototype_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, stay_night_id, &["1"]).await;
    link_mal_anime_pages(&pool, prototype_id, &["2"]).await;
    let relation =
        |provider: Provider, relation_type: AnimeRelationType, address: &str| AnimeRelationInput {
            provider,
            relation_type,
            target_page_source: build_mal_page_source(
                EntityType::Anime,
                address,
                &format!("https://myanimelist.net/anime/{address}"),
            ),
        };
    let read_types = async || {
        let mut shown_types = Vec::new();
        for anime_id in [stay_night_id, prototype_id] {
            let related_anime = read_visible_anime(&pool, anime_id)
                .await
                .expect("read work")
                .related_anime;
            shown_types.push(
                related_anime
                    .into_iter()
                    .map(|related| related.relation_type.to_string())
                    .collect::<Vec<_>>(),
            );
        }
        let edge_types: Vec<Vec<String>> = sqlx::query_scalar(
            "SELECT ARRAY(SELECT edge_type FROM graph_edge WHERE from_id = work.id)
             FROM UNNEST($1::uuid[]) WITH ORDINALITY AS work(id, position)
             ORDER BY work.position",
        )
        .bind(vec![stay_night_id, prototype_id])
        .fetch_all(&pool)
        .await
        .expect("read graph edges");
        (shown_types, edge_types)
    };

    let mut stay_night_save = build_anime_save(stay_night_id, 1, "stay-night-v1", Vec::new());
    stay_night_save.relations_and_graph.relations = vec![
        relation(Provider::Mal, AnimeRelationType::Other, "2"),
        relation(
            Provider::AniList,
            AnimeRelationType::AlternativeVersion,
            "2",
        ),
    ];
    save_anime(&pool, &stay_night_save, &TestEventEncoder)
        .await
        .expect("save the first work");
    save_anime(
        &pool,
        &build_anime_save(prototype_id, 1, "prototype-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("save the second work without relations");
    let alternative_version = vec!["ALTERNATIVE_VERSION".to_owned()];
    assert_eq!(
        read_types().await,
        (
            vec![alternative_version.clone(), Vec::new()],
            vec![alternative_version.clone(), alternative_version]
        ),
        "a work whose pages link nothing lists nothing, but the graph has its edge"
    );

    let mut prototype_save = build_anime_save(prototype_id, 2, "prototype-v2", Vec::new());
    prototype_save.relations_and_graph.relations =
        vec![relation(Provider::Mal, AnimeRelationType::Prequel, "1")];
    save_anime(&pool, &prototype_save, &TestEventEncoder)
        .await
        .expect("save the second work's relation");
    let opposite_types = vec![vec!["SEQUEL".to_owned()], vec!["PREQUEL".to_owned()]];
    assert_eq!(
        read_types().await,
        (opposite_types.clone(), opposite_types),
        "the second work's MAL page decides the type both works show"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_partial_source_url_prefers_owner_save_over_partial_save(pool: PgPool) {
    let owner_id = insert_unmerged_anime(&pool).await;
    let part_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, owner_id, &["10"]).await;
    link_mal_anime_pages(&pool, part_id, &["11"]).await;
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', '12')",
    )
    .execute(&pool)
    .await
    .expect("insert unheld page");
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', '10'), ($1, 'mal', 'anime', '12')",
    )
    .bind(part_id)
    .execute(&pool)
    .await
    .expect("link partial sources");

    let mut part_save = build_anime_save(part_id, 1, "part-v1", Vec::new());
    part_save.page_sources = vec![
        build_mal_page_source(
            EntityType::Anime,
            "11",
            "https://myanimelist.net/anime/11/Part",
        ),
        build_mal_page_source(EntityType::Anime, "10", "https://example.org/not-the-owner"),
    ];
    part_save.partial_page_sources = vec![
        build_mal_page_source(EntityType::Anime, "10", "https://myanimelist.net/anime/10"),
        build_mal_page_source(
            EntityType::Anime,
            "12",
            "https://myanimelist.net/anime/12/Unheld_Part",
        ),
    ];
    save_anime(&pool, &part_save, &TestEventEncoder)
        .await
        .expect("save part");
    let part_before_owner = read_visible_anime(&pool, part_id).await.expect("read part");
    assert_eq!(
        part_before_owner.sources,
        vec!["https://myanimelist.net/anime/11/Part"]
    );
    assert_eq!(
        part_before_owner.partial_sources,
        vec![
            "https://myanimelist.net/anime/10",
            "https://myanimelist.net/anime/12/Unheld_Part",
        ]
    );

    let mut owner_save = build_anime_save(owner_id, 1, "owner-v1", Vec::new());
    owner_save.page_sources = vec![build_mal_page_source(
        EntityType::Anime,
        "10",
        "https://myanimelist.net/anime/10/Whole_Work",
    )];
    save_anime(&pool, &owner_save, &TestEventEncoder)
        .await
        .expect("save owner");
    let part_after_owner = read_visible_anime(&pool, part_id).await.expect("read part");
    assert_eq!(
        part_after_owner.partial_sources,
        vec![
            "https://myanimelist.net/anime/10/Whole_Work",
            "https://myanimelist.net/anime/12/Unheld_Part",
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_omits_dead_source_pages_from_sources(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["1"]).await;
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address, source, is_dead)
         VALUES ('anidb', 'anime', '69', 'https://anidb.net/anime/69', true)",
    )
    .execute(&pool)
    .await
    .expect("insert dead page");
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'anidb', 'anime', '69')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link dead source page");

    let mut save_input = build_anime_save(anime_id, 1, "cb-dead-v1", Vec::new());
    save_input.page_sources = vec![build_mal_page_source(
        EntityType::Anime,
        "1",
        "https://myanimelist.net/anime/1/Cowboy_Bebop",
    )];
    save_anime(&pool, &save_input, &TestEventEncoder)
        .await
        .expect("save anime");

    let visible_anime = read_visible_anime(&pool, anime_id)
        .await
        .expect("read visible anime");
    assert_eq!(
        visible_anime.sources,
        vec!["https://myanimelist.net/anime/1/Cowboy_Bebop"]
    );
}
