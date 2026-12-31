//! Integration tests for work songs, streaming and statistics against PostgreSQL.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use chrono::{DateTime, Duration, NaiveDate, Utc};
use echora_domain::{AnimeImageType, EntityType, Provider};
use postgres_db::{
    AnimeContextualRank, AnimeDetailsInput, AnimeExternalSource, AnimeHiatus, AnimeImage,
    AnimeScheduleAndStatsInput, AnimeStatistics, AnimeStreamingSource, AnimeTheme, AnimeThemeSong,
    AnimeTitle, AnimeTrailer, EpisodeRange, FetchOutcome, PageMoveInput, PageObservation,
    PageRenameInput, PageResponse, SaveAnimeInput, read_visible_anime, record_page_observation,
    relink_pages, save_anime,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, build_defined_term, build_full_schedule_and_stats,
    build_mal_page_key, insert_unmerged_anime, link_mal_anime_pages, read_row_versions,
    read_scan_counts, refuse_commits_after_update,
};

async fn count_rows(pool: &PgPool, table: &str) -> i64 {
    sqlx::query_scalar(sqlx::AssertSqlSafe(format!("SELECT COUNT(*) FROM {table}")))
        .fetch_one(pool)
        .await
        .unwrap_or(-1)
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_entries_without_child_lists_store_no_child_rows(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    anime_save.schedule_and_stats = AnimeScheduleAndStatsInput {
        opening_themes: vec![AnimeThemeSong {
            title: "Opening".to_owned(),
            artist: None,
            episode_ranges: Vec::new(),
        }],
        streaming_sources: vec![AnimeStreamingSource {
            platform: "Crunchyroll".to_owned(),
            source: "https://example.com/watch".to_owned(),
            region: None,
            is_free: None,
            is_premium_required: None,
            has_dub: None,
            subtitle_languages: Vec::new(),
        }],
        statistics: vec![AnimeStatistics {
            provider: Provider::Mal,
            score: Some(8.5),
            scored_by: None,
            members: None,
            favorites: None,
            rank: None,
            popularity: None,
            contextual_ranks: Vec::new(),
        }],
        ..AnimeScheduleAndStatsInput::default()
    };

    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");

    for (table, expected_rows) in [
        ("anime_theme_song", 1),
        ("anime_streaming_source", 1),
        ("anime_streaming_source_subtitle_language", 0),
        ("anime_statistics", 1),
        ("anime_statistics_contextual_rank", 0),
    ] {
        assert_eq!(count_rows(&pool, table).await, expected_rows, "{table}");
    }
}

const SHARED_LINK: &str = "https://official.example.com";
const SHARED_TRAILER: &str = "https://youtube.com/watch?v=shared";
const SHARED_STREAM: &str = "https://crunchyroll.com/series/shared";

fn build_shared_details_save(
    anime_id: Uuid,
    expected_version: i64,
    merged_record_hash: &str,
    link_label: &str,
) -> SaveAnimeInput {
    let mut anime_save =
        build_anime_save(anime_id, expected_version, merged_record_hash, Vec::new());
    anime_save.details = AnimeDetailsInput {
        titles: vec![AnimeTitle {
            language: "de".to_owned(),
            title: "Ein Stück".to_owned(),
        }],
        themes: vec![AnimeTheme {
            defined_term: build_defined_term("timetravel", "Time Travel", 1),
            description: Some("Characters move through time.".to_owned()),
        }],
        ..AnimeDetailsInput::default()
    };
    anime_save.schedule_and_stats = AnimeScheduleAndStatsInput {
        trailers: vec![AnimeTrailer {
            source: SHARED_TRAILER.to_owned(),
            title: Some("Franchise PV".to_owned()),
            thumbnail_source: Some("https://img.example.com/pv.jpg".to_owned()),
        }],
        external_sources: vec![AnimeExternalSource {
            source: SHARED_LINK.to_owned(),
            platform: "Official Site".to_owned(),
            label: Some(link_label.to_owned()),
            language: Some("ja".to_owned()),
        }],
        streaming_sources: vec![AnimeStreamingSource {
            platform: "Crunchyroll".to_owned(),
            source: SHARED_STREAM.to_owned(),
            region: None,
            is_free: None,
            is_premium_required: None,
            has_dub: None,
            subtitle_languages: vec!["en".to_owned(), "pt-BR".to_owned()],
        }],
        ..AnimeScheduleAndStatsInput::default()
    };
    anime_save
}

async fn read_text_rows(pool: &PgPool, query: &str) -> Result<Vec<String>, sqlx::Error> {
    sqlx::query_scalar(sqlx::AssertSqlSafe(query))
        .fetch_all(pool)
        .await
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_details_shared_by_two_anime_stored_once_with_labels_per_anime(pool: PgPool) {
    let first_anime_id = insert_unmerged_anime(&pool).await;
    let second_anime_id = insert_unmerged_anime(&pool).await;

    save_anime(
        &pool,
        &build_shared_details_save(first_anime_id, 1, "first-v1", "Official"),
        &TestEventEncoder,
    )
    .await
    .expect("the first work saves");
    save_anime(
        &pool,
        &build_shared_details_save(second_anime_id, 1, "second-v1", "Site"),
        &TestEventEncoder,
    )
    .await
    .expect("the second work saves");

    assert_eq!(
        read_text_rows(&pool, "SELECT source || ' ' || platform || ' ' || coalesce(language, '-') FROM external_source ORDER BY source")
            .await
            .expect("read the rows"),
        vec![
            format!("{SHARED_STREAM} Crunchyroll -"),
            format!("{SHARED_LINK} Official Site ja"),
        ]
    );
    assert_eq!(
        read_text_rows(
            &pool,
            "SELECT label FROM anime_external_source ORDER BY label"
        )
        .await
        .expect("read the rows"),
        vec!["Official", "Site"]
    );
    assert_eq!(
        read_text_rows(&pool, "SELECT source FROM trailer")
            .await
            .expect("read the rows"),
        vec![SHARED_TRAILER]
    );
    assert_eq!(count_rows(&pool, "anime_trailer").await, 2);
    assert_eq!(
        read_text_rows(&pool, "SELECT name FROM theme")
            .await
            .expect("read the rows"),
        vec!["Time Travel"]
    );
    assert_eq!(count_rows(&pool, "anime_theme").await, 2);
    assert_eq!(
        read_text_rows(
            &pool,
            "SELECT language FROM anime_title
             UNION SELECT language FROM external_source WHERE language IS NOT NULL
             UNION SELECT language FROM anime_streaming_source_subtitle_language
             ORDER BY 1"
        )
        .await
        .expect("read the rows"),
        vec!["de", "en", "ja", "pt-BR"]
    );
    assert_eq!(
        read_text_rows(&pool, "SELECT DISTINCT country_of_origin FROM anime")
            .await
            .expect("read the rows"),
        vec!["JP"]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_later_save_without_shared_detail_keeps_stored_value(pool: PgPool) {
    let first_anime_id = insert_unmerged_anime(&pool).await;
    let second_anime_id = insert_unmerged_anime(&pool).await;
    save_anime(
        &pool,
        &build_shared_details_save(first_anime_id, 1, "first-v1", "Official"),
        &TestEventEncoder,
    )
    .await
    .expect("the first work saves");

    let mut sparse_save = build_shared_details_save(second_anime_id, 1, "second-v1", "Site");
    sparse_save.details.themes[0].description = None;
    sparse_save.schedule_and_stats.trailers[0].title = None;
    sparse_save.schedule_and_stats.trailers[0].thumbnail_source = None;
    sparse_save.schedule_and_stats.external_sources[0].language = None;
    sparse_save.schedule_and_stats.external_sources[0].platform = "Official".to_owned();
    save_anime(&pool, &sparse_save, &TestEventEncoder)
        .await
        .expect("the second work saves without the shared details");

    assert_eq!(
        read_text_rows(&pool, "SELECT description FROM theme")
            .await
            .expect("read the rows"),
        vec!["Characters move through time."]
    );
    assert_eq!(
        read_text_rows(
            &pool,
            "SELECT title || ' ' || thumbnail_source FROM trailer"
        )
        .await
        .expect("read the rows"),
        vec!["Franchise PV https://img.example.com/pv.jpg"]
    );
    assert_eq!(
        read_text_rows(&pool, &format!("SELECT platform || ' ' || language FROM external_source WHERE source = '{SHARED_LINK}'"))
            .await
            .expect("read the rows"),
        vec!["Official ja"]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_later_save_with_new_shared_detail_replaces_stored_value(pool: PgPool) {
    let first_anime_id = insert_unmerged_anime(&pool).await;
    let second_anime_id = insert_unmerged_anime(&pool).await;
    save_anime(
        &pool,
        &build_shared_details_save(first_anime_id, 1, "first-v1", "Official"),
        &TestEventEncoder,
    )
    .await
    .expect("the first work saves");

    let mut corrected_save = build_shared_details_save(second_anime_id, 1, "second-v1", "Site");
    corrected_save.details.themes[0].description = Some("Stories of time loops.".to_owned());
    corrected_save.schedule_and_stats.trailers[0].title = Some("Franchise PV 2".to_owned());
    corrected_save.schedule_and_stats.external_sources[0].language = Some("en".to_owned());
    corrected_save.schedule_and_stats.external_sources[0].platform = "Official".to_owned();
    save_anime(&pool, &corrected_save, &TestEventEncoder)
        .await
        .expect("the second work saves with new shared details");

    assert_eq!(
        read_text_rows(&pool, "SELECT description FROM theme")
            .await
            .expect("read the rows"),
        vec!["Stories of time loops."]
    );
    assert_eq!(
        read_text_rows(&pool, "SELECT title FROM trailer")
            .await
            .expect("read the rows"),
        vec!["Franchise PV 2"]
    );
    assert_eq!(
        read_text_rows(&pool, &format!("SELECT platform || ' ' || language FROM external_source WHERE source = '{SHARED_LINK}'"))
            .await
            .expect("read the rows"),
        vec!["Official en"]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_one_url_given_two_platforms_returns_invalid_argument(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut conflicting_save = build_shared_details_save(anime_id, 1, "conflict-v1", "Official");
    conflicting_save.schedule_and_stats.streaming_sources[0].source = SHARED_LINK.to_owned();

    let save_error = save_anime(&pool, &conflicting_save, &TestEventEncoder)
        .await
        .expect_err("one URL with two platforms must be refused");

    assert!(save_error.is_invalid_argument());
    assert_eq!(count_rows(&pool, "external_source").await, 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_songs_stored_as_one_row_per_song_with_their_ranges(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let build_song = |title: &str, ranges: &[(i32, Option<i32>)]| AnimeThemeSong {
        title: title.to_owned(),
        artist: None,
        episode_ranges: ranges
            .iter()
            .map(|&(range_start, range_end)| EpisodeRange {
                range_start,
                range_end,
            })
            .collect(),
    };
    let mut anime_save = build_anime_save(anime_id, 1, "songs-v1", Vec::new());
    anime_save.schedule_and_stats = AnimeScheduleAndStatsInput {
        opening_themes: vec![
            build_song("We Are!", &[(1, Some(115)), (279, None)]),
            build_song("Believe", &[]),
        ],
        ending_themes: vec![
            build_song("Memories", &[(1, Some(30))]),
            build_song("We Are!", &[(116, Some(116))]),
        ],
        ..AnimeScheduleAndStatsInput::default()
    };

    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");

    assert_eq!(
        read_text_rows(
            &pool,
            "SELECT song_kind || '|' || title || '|' || episodes::text
             FROM anime_theme_song ORDER BY song_kind, title"
        )
        .await
        .expect("read the rows"),
        vec![
            "ending|Memories|{[1,31)}",
            "ending|We Are!|{[116,117)}",
            "opening|Believe|{}",
            "opening|We Are!|{[1,116),[279,)}",
        ]
    );
}

fn build_many_shared_links_save(anime_id: Uuid, reverse_order: bool) -> SaveAnimeInput {
    let mut anime_save = build_anime_save(anime_id, 1, "many-links-v1", Vec::new());
    let mut link_numbers: Vec<u32> = (0..40).collect();
    if reverse_order {
        link_numbers.reverse();
    }
    anime_save.details.themes = link_numbers
        .iter()
        .map(|link_number| AnimeTheme {
            defined_term: build_defined_term(
                &format!("theme{link_number}"),
                &format!("Theme {link_number}"),
                if reverse_order { 1 } else { 2 },
            ),
            description: Some(format!("Description {link_number}")),
        })
        .collect();
    anime_save.schedule_and_stats = AnimeScheduleAndStatsInput {
        trailers: link_numbers
            .iter()
            .map(|link_number| AnimeTrailer {
                source: format!("https://youtube.com/watch?v={link_number}"),
                title: Some(format!("PV {link_number}")),
                thumbnail_source: None,
            })
            .collect(),
        external_sources: link_numbers
            .iter()
            .map(|link_number| AnimeExternalSource {
                source: format!("https://example.com/link/{link_number}"),
                platform: "Wiki".to_owned(),
                label: None,
                language: Some(if link_number % 2 == 0 { "ja" } else { "en" }.to_owned()),
            })
            .collect(),
        ..AnimeScheduleAndStatsInput::default()
    };
    anime_save
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_two_anime_sharing_rows_saved_at_once_both_succeed(pool: PgPool) {
    for attempt in 0..5 {
        let first_anime_id = insert_unmerged_anime(&pool).await;
        let second_anime_id = insert_unmerged_anime(&pool).await;
        let first_save = build_many_shared_links_save(first_anime_id, false);
        let second_save = build_many_shared_links_save(second_anime_id, true);

        let (first_outcome, second_outcome) = tokio::join!(
            save_anime(&pool, &first_save, &TestEventEncoder),
            save_anime(&pool, &second_save, &TestEventEncoder)
        );

        first_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: first save: {error}"));
        second_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: second save: {error}"));
    }
    assert_eq!(count_rows(&pool, "external_source").await, 40);
    assert_eq!(count_rows(&pool, "trailer").await, 40);
    assert_eq!(count_rows(&pool, "theme").await, 40);
    assert_eq!(count_rows(&pool, "anime_external_source").await, 400);
}

fn build_crossed_languages_save(
    anime_id: Uuid,
    title_language: &str,
    link_language: &str,
) -> SaveAnimeInput {
    let mut anime_save = build_anime_save(anime_id, 1, "languages-v1", Vec::new());
    anime_save.details.titles = vec![AnimeTitle {
        language: title_language.to_owned(),
        title: format!("Title in {title_language}"),
    }];
    anime_save.schedule_and_stats.external_sources = vec![AnimeExternalSource {
        source: format!("https://example.com/{anime_id}"),
        platform: "Official Site".to_owned(),
        label: None,
        language: Some(link_language.to_owned()),
    }];
    anime_save
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_new_languages_in_crossed_order_saved_at_once_both_succeed(pool: PgPool) {
    for attempt in 0..20 {
        let first_language = format!("x-first{attempt}");
        let second_language = format!("x-second{attempt}");
        let first_anime_id = insert_unmerged_anime(&pool).await;
        let second_anime_id = insert_unmerged_anime(&pool).await;
        let first_save =
            build_crossed_languages_save(first_anime_id, &first_language, &second_language);
        let second_save =
            build_crossed_languages_save(second_anime_id, &second_language, &first_language);

        let (first_outcome, second_outcome) = tokio::join!(
            save_anime(&pool, &first_save, &TestEventEncoder),
            save_anime(&pool, &second_save, &TestEventEncoder)
        );

        first_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: first save: {error}"));
        second_outcome.unwrap_or_else(|error| panic!("attempt {attempt}: second save: {error}"));
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_changed_added_and_removed_songs_write_only_their_rows(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "songs-v1", Vec::new());
    anime_save.schedule_and_stats = build_full_schedule_and_stats();
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");
    let before = read_row_versions(&pool, &["anime_theme_song"]).await["anime_theme_song"].clone();

    anime_save.expected_version = 2;
    "songs-v2".clone_into(&mut anime_save.merged_record_hash);
    let opening_themes = &mut anime_save.schedule_and_stats.opening_themes;
    opening_themes[0].episode_ranges = vec![EpisodeRange {
        range_start: 1,
        range_end: Some(3),
    }];
    opening_themes.pop();
    anime_save
        .schedule_and_stats
        .ending_themes
        .push(AnimeThemeSong {
            title: "Blue".to_owned(),
            artist: Some("The Seatbelts".to_owned()),
            episode_ranges: vec![EpisodeRange {
                range_start: 26,
                range_end: Some(26),
            }],
        });
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the changed work saves");

    let after = read_row_versions(&pool, &["anime_theme_song"]).await["anime_theme_song"].clone();
    assert_eq!(before.difference(&after).count(), 2);
    assert_eq!(after.difference(&before).count(), 2);
    assert_eq!(before.len(), after.len());
    assert_eq!(
        read_text_rows(
            &pool,
            "SELECT song_kind || '|' || title || '|' || episodes::text
             FROM anime_theme_song ORDER BY song_kind, title"
        )
        .await
        .expect("read the rows"),
        vec![
            "ending|Blue|{[26,27)}",
            "ending|The Real Folk Blues|{[1,)}",
            "opening|Tank! (TV edit)|{[1,4)}",
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_language_code_not_in_canonical_form_is_refused_and_writes_nothing(
    pool: PgPool,
) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let valid_save = build_shared_details_save(anime_id, 1, "work-v1", "Official");
    let mut bad_title = valid_save.clone();
    bad_title.details.titles[0].language = "de_DE".to_owned();
    let mut bad_link = valid_save.clone();
    bad_link.schedule_and_stats.external_sources[0].language = Some("Japanese".to_owned());
    let mut bad_subtitle = valid_save.clone();
    bad_subtitle.schedule_and_stats.streaming_sources[0].subtitle_languages =
        vec!["en".to_owned(), "pt-br".to_owned()];

    for (column, anime_save) in [
        ("anime_title.language", bad_title),
        ("external_source.language", bad_link),
        ("subtitle language", bad_subtitle),
    ] {
        let save_error = save_anime(&pool, &anime_save, &TestEventEncoder)
            .await
            .expect_err(&format!("a non-canonical {column} must be refused"));

        assert!(save_error.is_invalid_argument(), "{column}: {save_error}");
        assert!(
            save_error.to_string().contains("language_code"),
            "{column}: {save_error}"
        );
        for child_table in [
            "anime_title",
            "anime_external_source",
            "anime_streaming_source",
            "external_source",
        ] {
            assert_eq!(
                count_rows(&pool, child_table).await,
                0,
                "{column} left rows in {child_table}"
            );
        }
    }

    save_anime(&pool, &valid_save, &TestEventEncoder)
        .await
        .expect("the same save with canonical codes is stored");
    assert_eq!(count_rows(&pool, "anime_title").await, 1);
}

async fn read_tag_labels(
    pool: &PgPool,
    anime_id: Uuid,
) -> Result<Vec<(String, String)>, postgres_db::Error> {
    Ok(read_visible_anime(pool, anime_id)
        .await?
        .tags
        .into_iter()
        .map(|tag| (tag.key, tag.name))
        .collect())
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_text_lists_sort_by_code_point(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    anime_save.details.synonyms = vec!["OneP".to_owned(), "OP".to_owned()];
    anime_save.details.tags = vec![
        build_defined_term("café", "Café", 1),
        build_defined_term("cafz", "Cafz", 1),
    ];
    anime_save.details.themes = [
        build_defined_term("supernatural", "Supernatural", 1),
        build_defined_term("superpower", "Super Power", 1),
    ]
    .map(|defined_term| AnimeTheme {
        defined_term,
        description: None,
    })
    .into();
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");

    let visible_anime = read_visible_anime(&pool, anime_id)
        .await
        .expect("the work reads back");

    assert_eq!(visible_anime.synonyms, ["OP", "OneP"]);
    assert_eq!(
        visible_anime
            .tags
            .iter()
            .map(|tag| tag.key.as_str())
            .collect::<Vec<_>>(),
        ["cafz", "café"]
    );
    assert_eq!(
        visible_anime
            .themes
            .iter()
            .map(|theme| theme.defined_term.key.as_str())
            .collect::<Vec<_>>(),
        ["supernatural", "superpower"]
    );
}

async fn read_stored_images(
    pool: &PgPool,
    anime_id: Uuid,
) -> Result<Vec<(String, String, i16)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT image_type, source, position FROM anime_image
         WHERE anime_id = $1 ORDER BY image_type, position",
    )
    .bind(anime_id)
    .fetch_all(pool)
    .await
}

fn build_images(images: &[(AnimeImageType, &str)]) -> Vec<AnimeImage> {
    images
        .iter()
        .map(|(image_type, url)| AnimeImage {
            image_type: *image_type,
            url: (*url).to_owned(),
        })
        .collect()
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_images_read_back_in_listed_order_after_every_save(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    for (expected_version, listed_images, stored_images) in [
        (
            1,
            build_images(&[
                (AnimeImageType::Cover, "z.jpg"),
                (AnimeImageType::Poster, "a.jpg"),
                (AnimeImageType::Cover, "a.jpg"),
                (AnimeImageType::Cover, "z.jpg"),
                (AnimeImageType::Cover, "m.jpg"),
            ]),
            vec![
                ("cover", "z.jpg", 1),
                ("cover", "a.jpg", 2),
                ("cover", "m.jpg", 3),
                ("poster", "a.jpg", 1),
            ],
        ),
        (
            2,
            build_images(&[
                (AnimeImageType::Cover, "m.jpg"),
                (AnimeImageType::Cover, "a.jpg"),
                (AnimeImageType::Cover, "z.jpg"),
                (AnimeImageType::Poster, "a.jpg"),
            ]),
            vec![
                ("cover", "m.jpg", 1),
                ("cover", "a.jpg", 2),
                ("cover", "z.jpg", 3),
                ("poster", "a.jpg", 1),
            ],
        ),
        (
            3,
            build_images(&[
                (AnimeImageType::Cover, "new.jpg"),
                (AnimeImageType::Cover, "z.jpg"),
            ]),
            vec![("cover", "new.jpg", 1), ("cover", "z.jpg", 2)],
        ),
        (4, Vec::new(), Vec::new()),
    ] {
        let mut anime_save = build_anime_save(
            anime_id,
            expected_version,
            &format!("images-v{expected_version}"),
            Vec::new(),
        );
        anime_save.details.images = listed_images;
        save_anime(&pool, &anime_save, &TestEventEncoder)
            .await
            .expect("the work saves");

        let expected_rows: Vec<(String, String, i16)> = stored_images
            .iter()
            .map(|(image_type, source, position)| {
                ((*image_type).to_owned(), (*source).to_owned(), *position)
            })
            .collect();
        assert_eq!(
            read_stored_images(&pool, anime_id)
                .await
                .expect("read the images"),
            expected_rows
        );
        let read_images: Vec<(String, String)> = read_visible_anime(&pool, anime_id)
            .await
            .expect("the work reads back")
            .images
            .into_iter()
            .map(|image| (image.image_type.to_string(), image.url))
            .collect();
        assert_eq!(
            read_images,
            expected_rows
                .into_iter()
                .map(|(image_type, source, _)| (image_type, source))
                .collect::<Vec<_>>()
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_unmoved_images_are_not_rewritten(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "images-v1", Vec::new());
    anime_save.details.images = build_images(&[
        (AnimeImageType::Cover, "a.jpg"),
        (AnimeImageType::Cover, "b.jpg"),
        (AnimeImageType::Cover, "c.jpg"),
    ]);
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");
    let read_row_ids = || async {
        read_text_rows(
            &pool,
            "SELECT source || ' ' || xmin::text FROM anime_image ORDER BY source",
        )
        .await
        .expect("read the row versions")
    };
    let first_rows = read_row_ids().await;

    anime_save.expected_version = 2;
    "images-v2".clone_into(&mut anime_save.merged_record_hash);
    anime_save.details.images.swap(1, 2);
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the reordered work saves");
    let second_rows = read_row_ids().await;

    assert_eq!(first_rows[0], second_rows[0]);
    assert_ne!(first_rows[1], second_rows[1]);
    assert_ne!(first_rows[2], second_rows[2]);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_theme_shared_by_works_keeps_best_name_and_known_description(pool: PgPool) {
    for (name, provider_rank, description, stored_theme) in [
        ("virus", 103, None, "viru|virus|103|-"),
        (
            "Viruses",
            7,
            Some("Outbreaks."),
            "viru|Viruses|7|Outbreaks.",
        ),
        ("Virus", 9, None, "viru|Viruses|7|Outbreaks."),
        ("Virus", 7, Some("Epidemics."), "viru|Viruses|7|Epidemics."),
        ("Virus", 1, None, "viru|Virus|1|Epidemics."),
    ] {
        let anime_id = insert_unmerged_anime(&pool).await;
        let mut anime_save = build_anime_save(anime_id, 1, "theme-v1", Vec::new());
        anime_save.details.themes = vec![AnimeTheme {
            defined_term: build_defined_term("viru", name, provider_rank),
            description: description.map(str::to_owned),
        }];
        save_anime(&pool, &anime_save, &TestEventEncoder)
            .await
            .expect("the work saves");

        assert_eq!(
            read_text_rows(
                &pool,
                "SELECT key || '|' || name || '|' || provider_rank || '|' ||
                        coalesce(description, '-') FROM theme"
            )
            .await
            .expect("read the themes"),
            [stored_theme],
            "after saving {name:?} with rank {provider_rank}"
        );
    }
    assert_eq!(count_rows(&pool, "anime_theme").await, 5);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_two_works_improving_stored_themes_at_once_keep_both_improvements(pool: PgPool) {
    for attempt in 0..20 {
        let theme_keys: Vec<String> = (0..30)
            .map(|theme_number| format!("theme-{attempt}-{theme_number}"))
            .collect();
        let build_themes = |provider_rank: i16, description: Option<&str>| -> Vec<_> {
            theme_keys
                .iter()
                .map(|theme_key| AnimeTheme {
                    defined_term: build_defined_term(
                        theme_key,
                        &format!("rank {provider_rank}"),
                        provider_rank,
                    ),
                    description: description.map(str::to_owned),
                })
                .collect()
        };
        let seeding_anime_id = insert_unmerged_anime(&pool).await;
        let mut seeding_save = build_anime_save(seeding_anime_id, 1, "seed-v1", Vec::new());
        seeding_save.details.themes = build_themes(50, None);
        save_anime(&pool, &seeding_save, &TestEventEncoder)
            .await
            .expect("the seeding work saves");

        let naming_anime_id = insert_unmerged_anime(&pool).await;
        let describing_anime_id = insert_unmerged_anime(&pool).await;
        let mut naming_save = build_anime_save(naming_anime_id, 1, "naming-v1", Vec::new());
        naming_save.details.themes = build_themes(2, None);
        let mut describing_save =
            build_anime_save(describing_anime_id, 1, "describing-v1", Vec::new());
        describing_save.details.themes = build_themes(9, Some("Described."))
            .into_iter()
            .rev()
            .collect();

        let (naming_outcome, describing_outcome) = tokio::join!(
            save_anime(&pool, &naming_save, &TestEventEncoder),
            save_anime(&pool, &describing_save, &TestEventEncoder),
        );
        naming_outcome.expect("the save with the better name succeeds");
        describing_outcome.expect("the save with the description succeeds");

        let stored_themes: Vec<(String, i16, Option<String>)> = sqlx::query_as(
            "SELECT name, provider_rank, description FROM theme WHERE key = ANY($1)",
        )
        .bind(&theme_keys)
        .fetch_all(&pool)
        .await
        .expect("read the themes");
        assert_eq!(
            stored_themes,
            vec![("rank 2".to_owned(), 2, Some("Described.".to_owned())); 30],
            "attempt {attempt}"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_theme_listed_twice_keeps_best_name_and_first_description(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "theme-v1", Vec::new());
    anime_save.details.themes = [
        ("virus", 103, None),
        ("Viruses", 7, Some("Outbreaks.")),
        ("Virus", 2, Some("Epidemics.")),
    ]
    .map(|(name, provider_rank, description)| AnimeTheme {
        defined_term: build_defined_term("viru", name, provider_rank),
        description: description.map(str::to_owned),
    })
    .into();
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");

    assert_eq!(
        read_visible_anime(&pool, anime_id)
            .await
            .expect("the work reads back")
            .themes,
        [AnimeTheme {
            defined_term: build_defined_term("viru", "Virus", 2),
            description: Some("Outbreaks.".to_owned()),
        }]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_term_shared_by_two_works_reads_one_label_from_lowest_rank(pool: PgPool) {
    let first_anime_id = insert_unmerged_anime(&pool).await;
    let second_anime_id = insert_unmerged_anime(&pool).await;
    let mut first_save = build_anime_save(first_anime_id, 1, "first-v1", Vec::new());
    first_save.details.tags = vec![
        build_defined_term("alien", "alien", 103),
        build_defined_term("superpower", "Superpower", 6),
    ];
    save_anime(&pool, &first_save, &TestEventEncoder)
        .await
        .expect("the first work saves");
    let mut second_save = build_anime_save(second_anime_id, 1, "second-v1", Vec::new());
    second_save.details.tags = vec![
        build_defined_term("alien", "Aliens", 2),
        build_defined_term("superpower", "Superpowers", 2),
    ];
    save_anime(&pool, &second_save, &TestEventEncoder)
        .await
        .expect("the second work saves");

    let shared_labels = vec![
        ("alien".to_owned(), "Aliens".to_owned()),
        ("superpower".to_owned(), "Superpowers".to_owned()),
    ];
    assert_eq!(
        read_tag_labels(&pool, first_anime_id)
            .await
            .expect("the first work reads back"),
        shared_labels
    );
    assert_eq!(
        read_tag_labels(&pool, second_anime_id)
            .await
            .expect("the second work reads back"),
        shared_labels
    );
    assert_eq!(count_rows(&pool, "tag").await, 2);

    first_save.expected_version = 2;
    "first-v2".clone_into(&mut first_save.merged_record_hash);
    first_save.details.tags[1] = build_defined_term("superpower", "Super Power", 1);
    save_anime(&pool, &first_save, &TestEventEncoder)
        .await
        .expect("the first work saves a better-ranked spelling");

    let relabeled_labels = vec![
        ("alien".to_owned(), "Aliens".to_owned()),
        ("superpower".to_owned(), "Super Power".to_owned()),
    ];
    assert_eq!(
        read_tag_labels(&pool, first_anime_id)
            .await
            .expect("the first work reads back"),
        relabeled_labels
    );
    assert_eq!(
        read_tag_labels(&pool, second_anime_id)
            .await
            .expect("the second work reads back"),
        relabeled_labels
    );
    assert_eq!(count_rows(&pool, "tag").await, 2);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_two_works_relabeling_crossed_terms_at_once_both_succeed(pool: PgPool) {
    for attempt in 0..20 {
        let term_keys: Vec<String> = (0..30)
            .map(|term_number| format!("term-{attempt}-{term_number}"))
            .collect();
        let build_tags = |provider_rank: i16| -> Vec<_> {
            term_keys
                .iter()
                .map(|term_key| {
                    build_defined_term(
                        term_key,
                        &format!("{term_key} rank {provider_rank}"),
                        provider_rank,
                    )
                })
                .collect()
        };
        let seeding_anime_id = insert_unmerged_anime(&pool).await;
        let mut seeding_save = build_anime_save(seeding_anime_id, 1, "seed-v1", Vec::new());
        seeding_save.details.tags = build_tags(50);
        save_anime(&pool, &seeding_save, &TestEventEncoder)
            .await
            .expect("the seeding work saves");

        let first_anime_id = insert_unmerged_anime(&pool).await;
        let second_anime_id = insert_unmerged_anime(&pool).await;
        let mut first_save = build_anime_save(first_anime_id, 1, "first-v1", Vec::new());
        first_save.details.tags = build_tags(3);
        let mut second_save = build_anime_save(second_anime_id, 1, "second-v1", Vec::new());
        second_save.details.tags = build_tags(2).into_iter().rev().collect();

        let (first_outcome, second_outcome) = tokio::join!(
            save_anime(&pool, &first_save, &TestEventEncoder),
            save_anime(&pool, &second_save, &TestEventEncoder),
        );
        first_outcome.expect("the first relabeling save succeeds");
        second_outcome.expect("the second relabeling save succeeds");

        let stored_labels: Vec<(String, i16)> =
            sqlx::query_as("SELECT name, provider_rank FROM tag WHERE key = ANY($1) ORDER BY key")
                .bind(&term_keys)
                .fetch_all(&pool)
                .await
                .expect("read the labels");
        assert_eq!(stored_labels.len(), 30, "attempt {attempt}");
        assert!(
            stored_labels
                .iter()
                .all(|(name, provider_rank)| *provider_rank == 2 && name.ends_with("rank 2")),
            "attempt {attempt}: {stored_labels:?}"
        );
    }
}

fn build_hiatus(
    reason: &str,
    hiatus_from: Option<NaiveDate>,
    hiatus_until: Option<NaiveDate>,
) -> AnimeHiatus {
    AnimeHiatus {
        reason: Some(reason.to_owned()),
        hiatus_from,
        hiatus_until,
    }
}

/// Saves `anime_save` as a new merge with `hiatus`, and returns its current and past hiatuses.
async fn save_hiatus(
    pool: &PgPool,
    anime_save: &mut SaveAnimeInput,
    hiatus: Option<&AnimeHiatus>,
) -> Result<(Option<AnimeHiatus>, Vec<AnimeHiatus>), postgres_db::Error> {
    anime_save.merged_record_hash = format!("work-v{}", anime_save.expected_version);
    anime_save.schedule_and_stats.hiatus = hiatus.cloned();
    anime_save.expected_version = save_anime(pool, anime_save, &TestEventEncoder)
        .await?
        .version;
    let visible_anime = read_visible_anime(pool, anime_save.anime_id).await?;
    Ok((visible_anime.hiatus, visible_anime.past_hiatuses))
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_removed_changed_and_returned_hiatus_keep_one_row_each(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    let first_start = NaiveDate::from_ymd_opt(2025, 2, 10);
    let second_start = NaiveDate::from_ymd_opt(2025, 6, 1);
    let open_hiatus = build_hiatus("Delayed", first_start, None);
    let production_hiatus = build_hiatus("Production", first_start, None);
    let dated_hiatus = build_hiatus(
        "Production",
        first_start,
        NaiveDate::from_ymd_opt(2025, 3, 3),
    );
    let later_hiatus = build_hiatus("Delayed", second_start, None);

    for (hiatus, expected_past, expected_row_count) in [
        (None, vec![], 0),
        (None, vec![], 0),
        (Some(&open_hiatus), vec![], 1),
        (Some(&production_hiatus), vec![], 1),
        (Some(&dated_hiatus), vec![], 1),
        (Some(&production_hiatus), vec![], 1),
        (Some(&dated_hiatus), vec![], 1),
        (None, vec![&dated_hiatus], 1),
        (None, vec![&dated_hiatus], 1),
        (Some(&dated_hiatus), vec![], 1),
        (Some(&later_hiatus), vec![&dated_hiatus], 2),
        (None, vec![&later_hiatus, &dated_hiatus], 2),
        // An earlier start date is another hiatus as well, and here it is a stored one.
        (Some(&later_hiatus), vec![&dated_hiatus], 2),
        (Some(&open_hiatus), vec![&later_hiatus], 2),
    ] {
        let (current_hiatus, past_hiatuses) = save_hiatus(&pool, &mut anime_save, hiatus)
            .await
            .expect("the hiatus saves");
        assert_eq!(current_hiatus.as_ref(), hiatus);
        assert_eq!(
            past_hiatuses.iter().collect::<Vec<_>>(),
            expected_past,
            "past hiatuses at version {}",
            anime_save.expected_version
        );
        assert_eq!(count_rows(&pool, "anime_hiatus").await, expected_row_count);
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_unchanged_hiatuses_are_not_rewritten(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    let ended_hiatus = build_hiatus("Delayed", NaiveDate::from_ymd_opt(2025, 2, 10), None);
    let undated_hiatus = build_hiatus("Production", None, None);
    save_hiatus(&pool, &mut anime_save, Some(&ended_hiatus))
        .await
        .expect("the hiatus saves");

    for hiatus in [Some(&undated_hiatus), None] {
        save_hiatus(&pool, &mut anime_save, hiatus)
            .await
            .expect("the hiatus saves");
        let saved_row_versions = read_row_versions(&pool, &["anime_hiatus"]).await;
        save_hiatus(&pool, &mut anime_save, hiatus)
            .await
            .expect("the hiatus saves");
        assert_eq!(
            read_row_versions(&pool, &["anime_hiatus"]).await,
            saved_row_versions
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_hiatus_removed_before_start_is_not_past(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    save_anime(
        &pool,
        &build_anime_save(anime_id, 1, "work-v1", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect("save anime");
    sqlx::query(
        "INSERT INTO anime_hiatus (anime_id, reason, hiatus_from, ended_at)
         SELECT $1, reason, hiatus_from, '2025-03-10 23:30:00+00'
         FROM (VALUES ('undated', NULL),
                      ('day before', date '2025-03-09'),
                      ('same day', date '2025-03-10'),
                      ('day after', date '2025-03-11')) AS hiatus(reason, hiatus_from)",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("insert ended hiatuses");

    let visible_anime = read_visible_anime(&pool, anime_id)
        .await
        .expect("read anime");

    assert_eq!(visible_anime.hiatus, None);
    assert_eq!(
        visible_anime.past_hiatuses,
        [
            build_hiatus("same day", NaiveDate::from_ymd_opt(2025, 3, 10), None),
            build_hiatus("day before", NaiveDate::from_ymd_opt(2025, 3, 9), None),
            build_hiatus("undated", None, None),
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn anime_hiatus_second_current_or_repeated_start_is_refused(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    sqlx::query("INSERT INTO anime_hiatus (anime_id) VALUES ($1)")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("insert the current hiatus");

    for (hiatus_from, is_ended, expected_constraint) in [
        (
            NaiveDate::from_ymd_opt(2025, 2, 10),
            false,
            "anime_hiatus_current_key",
        ),
        (None, true, "anime_hiatus_start_key"),
    ] {
        let refusal = sqlx::query(
            "INSERT INTO anime_hiatus (anime_id, hiatus_from, ended_at)
             VALUES ($1, $2, CASE WHEN $3 THEN now() END)",
        )
        .bind(anime_id)
        .bind(hiatus_from)
        .bind(is_ended)
        .execute(&pool)
        .await
        .expect_err("the second row is refused");
        assert_eq!(
            refusal
                .as_database_error()
                .and_then(|error| error.constraint()),
            Some(expected_constraint)
        );
    }
}

/// One `provider_page_statistics_history` row: its page's address, the days from the first fetch,
/// then the score, scorers, members, favorites, rank and popularity.
type StatisticsHistoryRow = (
    String,
    i32,
    Option<f64>,
    Option<i32>,
    Option<i32>,
    Option<i32>,
    Option<i32>,
    Option<i32>,
);

fn compute_fetch_time(days_after_first_fetch: i64) -> DateTime<Utc> {
    NaiveDate::from_ymd_opt(2026, 1, 1)
        .and_then(|first_day| first_day.and_hms_micro_opt(3, 4, 5, 678_901))
        .expect("valid fetch time")
        .and_utc()
        + Duration::days(days_after_first_fetch)
}

async fn store_mal_fetch(pool: &PgPool, address: &str, days_after_first_fetch: i64) {
    record_page_observation(
        pool,
        PageObservation {
            page_key: build_mal_page_key(EntityType::Anime, address),
            observed_at: compute_fetch_time(days_after_first_fetch),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: format!("{address} on day {days_after_first_fetch}").into_bytes(),
                }],
            },
        },
    )
    .await
    .expect("store the fetch");
}

fn build_statistics(
    provider: Provider,
    score: Option<f64>,
    members: Option<i32>,
) -> AnimeStatistics {
    AnimeStatistics {
        provider,
        score,
        scored_by: None,
        members,
        favorites: None,
        rank: None,
        popularity: None,
        contextual_ranks: Vec::new(),
    }
}

/// Builds a save at the work's stored version, with a hash no earlier save used.
async fn build_next_save(pool: &PgPool, anime_id: Uuid) -> SaveAnimeInput {
    let stored_version: i64 = sqlx::query_scalar("SELECT version FROM anime WHERE id = $1")
        .bind(anime_id)
        .fetch_one(pool)
        .await
        .expect("read the version");
    build_anime_save(
        anime_id,
        stored_version,
        &format!("work-v{stored_version}"),
        Vec::new(),
    )
}

async fn save_statistics(pool: &PgPool, anime_id: Uuid, statistics: Vec<AnimeStatistics>) {
    let mut anime_save = build_next_save(pool, anime_id).await;
    anime_save.schedule_and_stats.statistics = statistics;
    let outcome = save_anime(pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the statistics save");
    assert!(outcome.has_changed);
}

async fn read_statistics_history(pool: &PgPool) -> Vec<StatisticsHistoryRow> {
    sqlx::query_as(
        "SELECT address, extract(day FROM fetched_at - $1)::int4, score::float8, scored_by,
                members, favorites, rank, popularity
         FROM provider_page_statistics_history
         ORDER BY address, fetched_at",
    )
    .bind(compute_fetch_time(0))
    .fetch_all(pool)
    .await
    .expect("read the statistics history")
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_each_changed_number_adds_one_history_row_per_fetch(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let mut mal_statistics = AnimeStatistics {
        provider: Provider::Mal,
        score: Some(8.75),
        scored_by: Some(1000),
        members: Some(5000),
        favorites: Some(500),
        rank: Some(40),
        popularity: Some(45),
        contextual_ranks: Vec::new(),
    };
    let number_changes: [fn(&mut AnimeStatistics); 9] = [
        |_| {},
        |_| {},
        |statistics| statistics.score = Some(8.76),
        |statistics| statistics.scored_by = Some(1001),
        |statistics| statistics.members = Some(4999),
        |statistics| statistics.favorites = Some(501),
        |statistics| statistics.rank = Some(39),
        |statistics| statistics.popularity = Some(44),
        |statistics| statistics.rank = None,
    ];

    for (fetch_day, change_number) in (0..).zip(number_changes) {
        store_mal_fetch(&pool, "21", fetch_day).await;
        change_number(&mut mal_statistics);
        save_statistics(&pool, anime_id, vec![mal_statistics.clone()]).await;
    }

    let build_row = |fetch_day, score, scored_by, members, favorites, rank, popularity| {
        (
            "21".to_owned(),
            fetch_day,
            Some(score),
            Some(scored_by),
            Some(members),
            Some(favorites),
            rank,
            Some(popularity),
        )
    };
    assert_eq!(
        read_statistics_history(&pool).await,
        vec![
            build_row(0, 8.75, 1000, 5000, 500, Some(40), 45),
            build_row(2, 8.76, 1000, 5000, 500, Some(40), 45),
            build_row(3, 8.76, 1001, 5000, 500, Some(40), 45),
            build_row(4, 8.76, 1001, 4999, 500, Some(40), 45),
            build_row(5, 8.76, 1001, 4999, 501, Some(40), 45),
            build_row(6, 8.76, 1001, 4999, 501, Some(39), 45),
            build_row(7, 8.76, 1001, 4999, 501, Some(39), 44),
            build_row(8, 8.76, 1001, 4999, 501, None, 44),
        ],
        "day 1 changed nothing, so it adds no row"
    );
    let stored_fetch_time: DateTime<Utc> = sqlx::query_scalar(
        "SELECT min(fetched_at) FROM provider_page_statistics_history WHERE address = '21'",
    )
    .fetch_one(&pool)
    .await
    .expect("read the first fetch time");
    assert_eq!(stored_fetch_time, compute_fetch_time(0));
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_second_merge_of_one_fetch_keeps_its_history_row(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    store_mal_fetch(&pool, "21", 0).await;

    for score in [8.1, 8.2] {
        save_statistics(
            &pool,
            anime_id,
            vec![build_statistics(Provider::Mal, Some(score), None)],
        )
        .await;
    }

    assert_eq!(
        read_statistics_history(&pool).await,
        vec![("21".to_owned(), 0, Some(8.1), None, None, None, None, None)]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_score_change_lost_to_rounding_adds_no_history_row(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;

    for (fetch_day, score) in (0..).zip([8.123, 8.121]) {
        store_mal_fetch(&pool, "21", fetch_day).await;
        save_statistics(
            &pool,
            anime_id,
            vec![build_statistics(Provider::Mal, Some(score), None)],
        )
        .await;
    }

    assert_eq!(
        read_statistics_history(&pool).await,
        vec![("21".to_owned(), 0, Some(8.12), None, None, None, None, None)]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_provider_without_numbers_adds_history_row_once_they_vanish(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let mut ranked_only = build_statistics(Provider::Mal, None, None);
    ranked_only.contextual_ranks = vec![AnimeContextualRank {
        context: "highest rated".to_owned(),
        rank: 4,
        is_all_time: None,
        format: None,
        season: None,
        year: None,
    }];
    let scored = build_statistics(Provider::Mal, Some(8.1), None);
    let statistics_by_fetch = [
        vec![ranked_only.clone()],
        vec![scored.clone()],
        vec![ranked_only],
        vec![scored],
        Vec::new(),
        Vec::new(),
    ];

    for (fetch_day, statistics) in (0..).zip(statistics_by_fetch) {
        store_mal_fetch(&pool, "21", fetch_day).await;
        save_statistics(&pool, anime_id, statistics).await;
    }

    let build_row = |fetch_day, score| {
        (
            "21".to_owned(),
            fetch_day,
            score,
            None,
            None,
            None,
            None,
            None,
        )
    };
    assert_eq!(
        read_statistics_history(&pool).await,
        vec![
            build_row(1, Some(8.1)),
            build_row(2, None),
            build_row(3, Some(8.1)),
            build_row(4, None),
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_changed_provider_adds_history_row_for_that_provider_only(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    sqlx::raw_sql(
        "INSERT INTO provider_page (provider, entity_type, address, fetched_at, responses_hash)
         VALUES ('anilist', 'anime', '30', now(), 'hash')",
    )
    .execute(&pool)
    .await
    .expect("insert the AniList page");
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, address) VALUES ($1, 'anilist', '30')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link the AniList page");

    for (fetch_day, members) in (0..).zip([10, 11]) {
        store_mal_fetch(&pool, "21", fetch_day).await;
        sqlx::query("UPDATE provider_page SET fetched_at = now() WHERE provider = 'anilist'")
            .execute(&pool)
            .await
            .expect("fetch the AniList page again");
        save_statistics(
            &pool,
            anime_id,
            vec![
                build_statistics(Provider::Mal, Some(8.1), Some(members)),
                build_statistics(Provider::AniList, Some(7.9), Some(20)),
            ],
        )
        .await;
    }

    let rows_by_provider: Vec<(String, i64)> = sqlx::query_as(
        "SELECT provider, count(*) FROM provider_page_statistics_history
         GROUP BY provider ORDER BY provider",
    )
    .fetch_all(&pool)
    .await
    .expect("count the history rows");
    assert_eq!(
        rows_by_provider,
        vec![("anilist".to_owned(), 1), ("mal".to_owned(), 2)]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_numbers_lost_with_dead_or_unfetched_page_add_no_history_row(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let mal_statistics = vec![build_statistics(Provider::Mal, Some(8.1), None)];
    store_mal_fetch(&pool, "21", 0).await;
    save_statistics(&pool, anime_id, mal_statistics.clone()).await;
    let first_history = read_statistics_history(&pool).await;
    assert_eq!(first_history.len(), 1);

    sqlx::query(
        "UPDATE provider_page SET is_dead = true, fetched_at = fetched_at + interval '1 day'",
    )
    .execute(&pool)
    .await
    .expect("mark the page dead");
    save_statistics(&pool, anime_id, Vec::new()).await;
    assert_eq!(read_statistics_history(&pool).await, first_history);

    sqlx::query(
        "UPDATE provider_page SET is_dead = false, fetched_at = NULL, responses_hash = NULL",
    )
    .execute(&pool)
    .await
    .expect("make the page unfetched");
    save_statistics(&pool, anime_id, mal_statistics).await;
    save_statistics(&pool, anime_id, Vec::new()).await;
    assert_eq!(read_statistics_history(&pool).await, first_history);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_page_moved_to_other_work_continues_its_history(pool: PgPool) {
    let losing_anime_id = insert_unmerged_anime(&pool).await;
    let gaining_anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, losing_anime_id, &["21"]).await;
    let mal_statistics = vec![build_statistics(Provider::Mal, Some(8.1), Some(10))];
    store_mal_fetch(&pool, "21", 0).await;
    save_statistics(&pool, losing_anime_id, mal_statistics.clone()).await;

    relink_pages(
        &pool,
        &[PageMoveInput {
            page_key: build_mal_page_key(EntityType::Anime, "21"),
            from_anime_id: Some(losing_anime_id),
            to_anime_id: gaining_anime_id,
            is_partial_source: false,
        }],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("move the page");
    save_statistics(&pool, losing_anime_id, Vec::new()).await;
    save_statistics(&pool, gaining_anime_id, mal_statistics).await;

    let build_row = |fetch_day, members| {
        (
            "21".to_owned(),
            fetch_day,
            Some(8.1),
            None,
            Some(members),
            None,
            None,
            None,
        )
    };
    assert_eq!(
        read_statistics_history(&pool).await,
        vec![build_row(0, 10)],
        "the move brings no new fetch"
    );

    store_mal_fetch(&pool, "21", 1).await;
    save_statistics(
        &pool,
        gaining_anime_id,
        vec![build_statistics(Provider::Mal, Some(8.1), Some(12))],
    )
    .await;
    assert_eq!(
        read_statistics_history(&pool).await,
        vec![build_row(0, 10), build_row(1, 12)]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_failed_commit_leaves_no_history_row(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    store_mal_fetch(&pool, "21", 0).await;
    let mut anime_save = build_next_save(&pool, anime_id).await;
    anime_save.score_weighted = Some(8.0);
    anime_save.schedule_and_stats.statistics =
        vec![build_statistics(Provider::Mal, Some(8.1), None)];
    refuse_commits_after_update(&pool, "anime").await;

    let save_error = save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect_err("the commit fails");

    assert!(
        save_error.to_string().contains("refused at commit"),
        "{save_error}"
    );
    for table in ["provider_page_statistics_history", "anime_score_history"] {
        assert_eq!(count_rows(&pool, table).await, 0, "{table}");
    }

    sqlx::raw_sql("DROP TRIGGER refuse_commit ON anime")
        .execute(&pool)
        .await
        .expect("allow commits");
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the retry saves");
    for table in ["provider_page_statistics_history", "anime_score_history"] {
        assert_eq!(count_rows(&pool, table).await, 1, "{table}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_and_page_rename_read_no_other_page_or_history_row(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    store_mal_fetch(&pool, "21", 0).await;
    let mut fill_connection = pool.acquire().await.expect("take a connection");
    for fill_statement in [
        "INSERT INTO anime (id) SELECT uuidv7() FROM generate_series(1, 20000)",
        "INSERT INTO provider_page (provider, entity_type, address, fetched_at, responses_hash)
         SELECT 'mal', 'anime', number::text, now(), 'hash'
         FROM generate_series(100001, 120000) AS number",
        "INSERT INTO anime_source (anime_id, provider, address)
         SELECT work.id, 'mal', (100000 + row_number() OVER ())::text
         FROM anime work WHERE NOT EXISTS (SELECT 1 FROM anime_source link WHERE link.anime_id = work.id)",
        "INSERT INTO anime_statistics (anime_id, provider, members)
         SELECT anime_id, provider, 1 FROM anime_source WHERE address <> '21'",
        "INSERT INTO provider_page_statistics_history (provider, entity_type, address, fetched_at, members)
         SELECT provider, entity_type, address, fetched_at, 1 FROM provider_page WHERE address <> '21'",
        "ANALYZE",
        "SELECT pg_stat_force_next_flush()",
    ] {
        sqlx::query(fill_statement)
            .execute(&mut *fill_connection)
            .await
            .expect("fill the catalogue");
    }
    drop(fill_connection);
    let read_tables = [
        "provider_page",
        "anime_source",
        "anime_statistics",
        "provider_page_statistics_history",
    ];
    let mut counts_before = Vec::with_capacity(read_tables.len());
    for table in read_tables {
        counts_before.push(read_scan_counts(&pool, table).await);
    }

    let mut anime_save = build_next_save(&pool, anime_id).await;
    anime_save.schedule_and_stats.statistics =
        vec![build_statistics(Provider::Mal, Some(8.1), None)];
    save_anime(&pool, &anime_save, &TestEventEncoder)
        .await
        .expect("the work saves");
    relink_pages(
        &pool,
        &[],
        &[PageRenameInput {
            old_page_key: build_mal_page_key(EntityType::Anime, "21"),
            new_page_key: build_mal_page_key(EntityType::Anime, "22"),
        }],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("rename the page");

    let mut counts_after = Vec::with_capacity(read_tables.len());
    for table in read_tables {
        counts_after.push(read_scan_counts(&pool, table).await);
    }
    for ((table, before), after) in read_tables.into_iter().zip(counts_before).zip(counts_after) {
        assert_eq!(after.0, before.0, "{table} was scanned");
        assert!(
            after.1 - before.1 <= 50,
            "{table}: {} rows read",
            after.1 - before.1
        );
    }
    let moved_history: Vec<String> = sqlx::query_scalar(
        "SELECT address FROM provider_page_statistics_history WHERE fetched_at = $1",
    )
    .bind(compute_fetch_time(0))
    .fetch_all(&pool)
    .await
    .expect("read the moved history");
    assert_eq!(moved_history, vec!["22".to_owned()]);
}
