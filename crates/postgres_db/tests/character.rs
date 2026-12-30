//! Integration tests for character loads, saves and the works a character appears in.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use std::collections::BTreeMap;

use chrono::{Duration, Utc};
use echora_domain::{
    CharacterRole, EntityType, PageKey, Provider, SourceMaterialRelationType, SourceMaterialType,
};
use postgres_db::{
    AnimeRelationsAndGraphInput, AnimeSourceMaterial, CharacterAnime, CharacterAppearanceInput,
    CharacterMangaographyInput, FetchOutcome, MangaographyPage, PageObservation, PageResponse,
    PageSource, SaveCharacterInput, SaveCharacterOutcome, SourceMaterialXref,
    link_anime_source_page, list_character_anime, load_character, record_page_observation,
    save_anime, save_character,
};
use sqlx::PgPool;
use url::Url;
use uuid::Uuid;

use crate::support::event_encoder::UncalledEventEncoder;
use crate::support::{
    TestEventEncoder, build_anime_save, build_defined_term, count_outbox_events,
    insert_unmerged_anime, insert_unmerged_character, link_character_page, link_mal_anime_pages,
    read_row_versions, refuse_commits_after_update, wait_until_save_awaits_page_lock,
};

fn build_character_save(
    character_id: Uuid,
    expected_version: i64,
    merged_record_hash: &str,
) -> SaveCharacterInput {
    SaveCharacterInput {
        character_id,
        expected_version,
        name: "Monkey D. Luffy".to_owned(),
        name_native: None,
        favorites: None,
        name_variations: Vec::new(),
        nicknames: Vec::new(),
        traits: Vec::new(),
        images: Vec::new(),
        attributes: BTreeMap::new(),
        spoiler_attributes: BTreeMap::new(),
        animeography: Vec::new(),
        mangaography: Vec::new(),
        merged_record_hash: merged_record_hash.to_owned(),
        merge_version: 1,
        traceparent: None,
        page_sources: Vec::new(),
    }
}

fn build_appearance(
    provider: Provider,
    address: &str,
    role: CharacterRole,
) -> CharacterAppearanceInput {
    CharacterAppearanceInput {
        anime_page_source: PageSource {
            page_key: PageKey::new(provider, EntityType::Anime, address).expect("valid page key"),
            source: Some(
                Url::parse(&format!("https://{provider}.test/anime/{address}")).expect("valid URL"),
            ),
            title: None,
        },
        role,
    }
}

fn build_mangaography_entry(
    role: CharacterRole,
    pages: &[(Provider, &str)],
) -> CharacterMangaographyInput {
    CharacterMangaographyInput {
        role,
        pages: pages
            .iter()
            .map(|&(provider, external_id)| MangaographyPage {
                xref: SourceMaterialXref {
                    provider,
                    external_id: external_id.to_owned(),
                    url: format!("https://{provider}.test/manga/{external_id}"),
                },
                title: None,
            })
            .collect(),
    }
}

async fn insert_anime_with_source_page(
    pool: &PgPool,
    provider: Provider,
    address: &str,
) -> Result<Uuid, postgres_db::Error> {
    let anime_id = insert_unmerged_anime(pool).await;
    let page_key = PageKey::new(provider, EntityType::Anime, address).expect("valid page key");
    link_anime_source_page(pool, anime_id, &page_key, &TestEventEncoder).await?;
    Ok(anime_id)
}

async fn read_character_state(
    pool: &PgPool,
    character_id: Uuid,
) -> Result<(i64, bool, bool), sqlx::Error> {
    sqlx::query_as(
        "SELECT version, merged_at IS NOT NULL, merge_requested_at IS NOT NULL
         FROM character WHERE id = $1",
    )
    .bind(character_id)
    .fetch_one(pool)
    .await
}

async fn read_outbox_subjects(
    pool: &PgPool,
    character_id: Uuid,
) -> Result<Vec<(String, i64)>, sqlx::Error> {
    sqlx::query_as("SELECT subject, version FROM outbox WHERE entity_id = $1 ORDER BY id")
        .bind(character_id)
        .fetch_all(pool)
        .await
}

async fn read_character_edges(
    pool: &PgPool,
    character_id: Uuid,
) -> Result<Vec<(Uuid, Uuid, String)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT from_id, to_id, edge_type FROM graph_edge
         WHERE from_id = $1 OR to_id = $1
         ORDER BY edge_type, from_id, to_id",
    )
    .bind(character_id)
    .fetch_all(pool)
    .await
}

#[sqlx::test(migrations = "./migrations")]
async fn load_character_returns_version_fetched_pages_and_corrections(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Monkey D. Luffy").await;
    let fetched_page =
        PageKey::new(Provider::Mal, EntityType::Character, "40").expect("valid page key");
    record_page_observation(
        &pool,
        PageObservation {
            page_key: fetched_page.clone(),
            observed_at: Utc::now() - Duration::hours(1),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "text/html".to_owned(),
                    body: b"<h1>Luffy</h1>".to_vec(),
                }],
            },
        },
    )
    .await
    .expect("store the fetched page");
    link_character_page(&pool, character_id, "mal", "40").await;
    link_character_page(&pool, character_id, "anilist", "40").await;
    sqlx::query(
        "INSERT INTO character_field_correction
             (character_id, field_name, value_message, value, approved_by)
         VALUES ($1, 'name', 'google.protobuf.StringValue', '\\x0a024c75', 'reviewer')",
    )
    .bind(character_id)
    .execute(&pool)
    .await
    .expect("store a correction");
    for ai_only_field_name in EntityType::Character.get_ai_only_field_names() {
        sqlx::query(
            "INSERT INTO character_field_correction
                 (character_id, field_name, value_message, value, approved_by)
             VALUES ($1, $2, 'google.protobuf.StringValue', '\\x0a024c75', 'reviewer')",
        )
        .bind(character_id)
        .bind(ai_only_field_name)
        .execute(&pool)
        .await
        .expect("store an AI-only field correction");
    }

    let loaded = load_character(&pool, character_id)
        .await
        .expect("load the character");

    assert_eq!(loaded.version, 1);
    assert_eq!(
        loaded
            .source_pages
            .iter()
            .map(|page| (page.page_key.clone(), page.responses.len()))
            .collect::<Vec<_>>(),
        vec![(fetched_page, 1)]
    );
    assert_eq!(
        loaded.source_pages[0].responses[0].body,
        b"<h1>Luffy</h1>".to_vec()
    );
    assert_eq!(
        loaded
            .corrections
            .iter()
            .map(|correction| (correction.field_name.as_str(), correction.value.as_slice()))
            .collect::<Vec<_>>(),
        vec![("name", b"\x0a\x02Lu".as_slice())]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_character_missing_or_deleted_character_returns_not_found(pool: PgPool) {
    let deleted_character_id = insert_unmerged_character(&pool, "Deleted").await;
    sqlx::query("UPDATE character SET deleted_at = now() WHERE id = $1")
        .bind(deleted_character_id)
        .execute(&pool)
        .await
        .expect("delete the character");

    let missing_error = load_character(&pool, Uuid::now_v7())
        .await
        .expect_err("an unknown character is not found");
    let deleted_error = load_character(&pool, deleted_character_id)
        .await
        .expect_err("a deleted character is not found");

    assert!(missing_error.is_not_found());
    assert!(deleted_error.is_not_found());
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_first_save_stores_every_field_and_sends_created(pool: PgPool) {
    let anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "21")
        .await
        .expect("store the work with its source page");
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut input = build_character_save(character_id, 1, "first-hash");
    input.name_native = Some("モンキー・D・ルフィ".to_owned());
    input.favorites = Some(150_000);
    input.name_variations = vec!["Luffy".to_owned(), "Luffy".to_owned()];
    input.nicknames = vec!["Straw Hat".to_owned()];
    input.traits = vec![
        build_defined_term("rubber", "Rubber", 1),
        build_defined_term("captain", "Captain", 2),
    ];
    input.images = vec!["https://cdn.example/luffy.jpg".to_owned()];
    input.attributes = BTreeMap::from([("Age".to_owned(), "19".to_owned())]);
    input.spoiler_attributes = BTreeMap::from([
        ("bounty".to_owned(), "3,000,000,000".to_owned()),
        ("Age".to_owned(), "20".to_owned()),
    ]);
    input.animeography = vec![build_appearance(Provider::Mal, "21", CharacterRole::Main)];

    let saved = save_character(&pool, &input, &TestEventEncoder)
        .await
        .expect("save the character");

    assert_eq!(
        saved,
        SaveCharacterOutcome {
            has_changed: true,
            version: 2,
        }
    );
    let stored_row: (
        String,
        Option<String>,
        Option<String>,
        Option<i32>,
        Option<String>,
        i32,
    ) = sqlx::query_as(
        "SELECT name, name_native, description, favorites, merged_record_hash, merge_version
             FROM character WHERE id = $1",
    )
    .bind(character_id)
    .fetch_one(&pool)
    .await
    .expect("read the character row");
    assert_eq!(
        stored_row,
        (
            "Monkey D. Luffy".to_owned(),
            Some("モンキー・D・ルフィ".to_owned()),
            None,
            Some(150_000),
            Some("first-hash".to_owned()),
            1,
        )
    );
    let stored_details: (Vec<String>, Vec<String>, Vec<String>, Vec<String>) = sqlx::query_as(
        "SELECT
             ARRAY(SELECT name_variation FROM character_name_variation WHERE character_id = $1 ORDER BY 1),
             ARRAY(SELECT nickname FROM character_nickname WHERE character_id = $1 ORDER BY 1),
             ARRAY(SELECT trait_key FROM character_trait WHERE character_id = $1 ORDER BY 1),
             ARRAY(SELECT source FROM character_image WHERE character_id = $1 ORDER BY 1)",
    )
    .bind(character_id)
    .fetch_one(&pool)
    .await
    .expect("read the character's lists");
    assert_eq!(
        stored_details,
        (
            vec!["Luffy".to_owned()],
            vec!["Straw Hat".to_owned()],
            vec!["captain".to_owned(), "rubber".to_owned()],
            vec!["https://cdn.example/luffy.jpg".to_owned()],
        )
    );
    let stored_maps: (Vec<String>, Vec<String>) = sqlx::query_as(
        "SELECT
             ARRAY(SELECT attribute_name || '=' || attribute_value FROM character_attribute
                   WHERE character_id = $1 ORDER BY 1),
             ARRAY(SELECT spoiler_name || '=' || spoiler_value FROM character_spoiler_attribute
                   WHERE character_id = $1 ORDER BY 1)",
    )
    .bind(character_id)
    .fetch_one(&pool)
    .await
    .expect("read the character's maps");
    assert_eq!(
        stored_maps,
        (
            vec!["Age=19".to_owned()],
            vec!["Age=20".to_owned(), "bounty=3,000,000,000".to_owned()],
        )
    );
    assert_eq!(
        read_character_state(&pool, character_id)
            .await
            .expect("read the state"),
        (2, true, false)
    );
    assert_eq!(
        read_outbox_subjects(&pool, character_id)
            .await
            .expect("read the outbox"),
        vec![("character.created".to_owned(), 2)]
    );
    assert_eq!(
        list_character_anime(&pool, character_id)
            .await
            .expect("list the works"),
        vec![CharacterAnime {
            anime_id,
            role: CharacterRole::Main,
        }]
    );
    assert_eq!(
        read_character_edges(&pool, character_id)
            .await
            .expect("read the edges"),
        vec![
            (character_id, anime_id, "APPEARS_IN".to_owned()),
            (anime_id, character_id, "FEATURES".to_owned()),
        ]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_unchanged_hash_writes_nothing_and_clears_merge_request(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let first_input = build_character_save(character_id, 1, "same-hash");
    save_character(&pool, &first_input, &TestEventEncoder)
        .await
        .expect("first save");
    sqlx::query("UPDATE character SET merge_requested_at = now() WHERE id = $1")
        .bind(character_id)
        .execute(&pool)
        .await
        .expect("request a merge");

    let mut repeated_input = build_character_save(character_id, 2, "same-hash");
    repeated_input.name = "Changed name with the same hash".to_owned();
    repeated_input.merge_version = 2;
    let repeated = save_character(&pool, &repeated_input, &UncalledEventEncoder)
        .await
        .expect("repeated save");

    assert_eq!(
        repeated,
        SaveCharacterOutcome {
            has_changed: false,
            version: 2,
        }
    );
    let stored: (String, i32) =
        sqlx::query_as("SELECT name, merge_version FROM character WHERE id = $1")
            .bind(character_id)
            .fetch_one(&pool)
            .await
            .expect("read the character");
    assert_eq!(stored, ("Monkey D. Luffy".to_owned(), 2));
    assert_eq!(
        read_character_state(&pool, character_id)
            .await
            .expect("read the state"),
        (2, true, false)
    );
    assert_eq!(
        read_outbox_subjects(&pool, character_id)
            .await
            .expect("read the outbox"),
        vec![("character.created".to_owned(), 2)]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_changed_save_replaces_details_and_sends_updated(pool: PgPool) {
    let first_anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "21")
        .await
        .expect("store the work with its source page");
    let second_anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "459")
        .await
        .expect("store the work with its source page");
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut first_input = build_character_save(character_id, 1, "first-hash");
    first_input.traits = vec![build_defined_term("rubber", "Rubber", 1)];
    first_input.nicknames = vec!["Straw Hat".to_owned()];
    first_input.animeography = vec![build_appearance(Provider::Mal, "21", CharacterRole::Main)];
    save_character(&pool, &first_input, &TestEventEncoder)
        .await
        .expect("first save");
    sqlx::query("UPDATE character SET description = $1, spoilers = $2 WHERE id = $3")
        .bind("Captain of the Straw Hats.")
        .bind("Awakens Gear 5 on Onigashima.")
        .bind(character_id)
        .execute(&pool)
        .await
        .expect("set character AI-only fields");

    let mut second_input = build_character_save(character_id, 2, "second-hash");
    second_input.traits = vec![build_defined_term("captain", "Captain", 2)];
    second_input.animeography = vec![build_appearance(
        Provider::Mal,
        "459",
        CharacterRole::Supporting,
    )];
    let second = save_character(&pool, &second_input, &TestEventEncoder)
        .await
        .expect("second save");

    assert_eq!(
        second,
        SaveCharacterOutcome {
            has_changed: true,
            version: 3,
        }
    );
    let stored_lists: (Vec<String>, Vec<String>) = sqlx::query_as(
        "SELECT
             ARRAY(SELECT trait_key FROM character_trait WHERE character_id = $1),
             ARRAY(SELECT nickname FROM character_nickname WHERE character_id = $1)",
    )
    .bind(character_id)
    .fetch_one(&pool)
    .await
    .expect("read the lists");
    assert_eq!(stored_lists, (vec!["captain".to_owned()], Vec::new()));
    assert_eq!(
        list_character_anime(&pool, character_id)
            .await
            .expect("list the works"),
        vec![CharacterAnime {
            anime_id: second_anime_id,
            role: CharacterRole::Supporting,
        }]
    );
    assert_eq!(
        read_character_edges(&pool, character_id)
            .await
            .expect("read the edges"),
        vec![
            (character_id, second_anime_id, "APPEARS_IN".to_owned()),
            (second_anime_id, character_id, "FEATURES".to_owned()),
        ]
    );
    assert_ne!(first_anime_id, second_anime_id);
    assert_eq!(
        read_outbox_subjects(&pool, character_id)
            .await
            .expect("read the outbox"),
        vec![
            ("character.created".to_owned(), 2),
            ("character.updated".to_owned(), 3),
        ]
    );
    let visible_character = postgres_db::read_visible_character(&pool, character_id)
        .await
        .expect("read visible character after second save");
    assert_eq!(
        visible_character.description.as_deref(),
        Some("Captain of the Straw Hats.")
    );
    assert_eq!(
        visible_character.spoilers.as_deref(),
        Some("Awakens Gear 5 on Onigashima.")
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_stale_version_missing_or_deleted_character_is_refused(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let deleted_character_id = insert_unmerged_character(&pool, "Deleted").await;
    sqlx::query("UPDATE character SET deleted_at = now() WHERE id = $1")
        .bind(deleted_character_id)
        .execute(&pool)
        .await
        .expect("delete the character");

    let stale_error = save_character(
        &pool,
        &build_character_save(character_id, 5, "hash"),
        &TestEventEncoder,
    )
    .await
    .expect_err("a stale version is refused");
    let missing_error = save_character(
        &pool,
        &build_character_save(Uuid::now_v7(), 1, "hash"),
        &TestEventEncoder,
    )
    .await
    .expect_err("an unknown character is refused");
    let deleted_error = save_character(
        &pool,
        &build_character_save(deleted_character_id, 1, "hash"),
        &TestEventEncoder,
    )
    .await
    .expect_err("a deleted character is refused");

    assert!(stale_error.is_version_conflict());
    assert!(missing_error.is_not_found());
    assert!(deleted_error.is_not_found());
    assert_eq!(
        read_character_state(&pool, character_id)
            .await
            .expect("read the state"),
        (1, false, false)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_invalid_fields_return_invalid_argument(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let valid_input = build_character_save(character_id, 1, "hash");
    let invalid_inputs: Vec<(&str, SaveCharacterInput)> = vec![
        (
            "blank name",
            SaveCharacterInput {
                name: " ".to_owned(),
                ..valid_input.clone()
            },
        ),
        (
            "negative favorites",
            SaveCharacterInput {
                favorites: Some(-1),
                ..valid_input.clone()
            },
        ),
        (
            "empty hash",
            SaveCharacterInput {
                merged_record_hash: String::new(),
                ..valid_input.clone()
            },
        ),
        (
            "negative merge version",
            SaveCharacterInput {
                merge_version: -1,
                ..valid_input.clone()
            },
        ),
        (
            "blank nickname",
            SaveCharacterInput {
                nicknames: vec![String::new()],
                ..valid_input.clone()
            },
        ),
        (
            "blank trait",
            SaveCharacterInput {
                traits: vec![build_defined_term("rubber", " ", 1)],
                ..valid_input.clone()
            },
        ),
        (
            "blank attribute value",
            SaveCharacterInput {
                attributes: BTreeMap::from([("Age".to_owned(), " ".to_owned())]),
                ..valid_input.clone()
            },
        ),
        (
            "blank spoiler name",
            SaveCharacterInput {
                spoiler_attributes: BTreeMap::from([(String::new(), "hidden".to_owned())]),
                ..valid_input.clone()
            },
        ),
        (
            "appearance naming a character page",
            SaveCharacterInput {
                animeography: vec![CharacterAppearanceInput {
                    anime_page_source: PageSource {
                        page_key: PageKey::new(Provider::Mal, EntityType::Character, "21")
                            .expect("valid page key"),
                        source: Some(
                            Url::parse("https://myanimelist.net/character/21").expect("valid URL"),
                        ),
                        title: None,
                    },
                    role: CharacterRole::Main,
                }],
                ..valid_input.clone()
            },
        ),
        (
            "blank mangaography external id",
            SaveCharacterInput {
                mangaography: vec![build_mangaography_entry(
                    CharacterRole::Main,
                    &[(Provider::Mal, "")],
                )],
                ..valid_input.clone()
            },
        ),
        (
            "blank mangaography URL",
            SaveCharacterInput {
                mangaography: vec![CharacterMangaographyInput {
                    role: CharacterRole::Main,
                    pages: vec![MangaographyPage {
                        xref: SourceMaterialXref {
                            provider: Provider::Mal,
                            external_id: "13".to_owned(),
                            url: " ".to_owned(),
                        },
                        title: None,
                    }],
                }],
                ..valid_input.clone()
            },
        ),
    ];

    for (case_name, invalid_input) in invalid_inputs {
        let save_error = save_character(&pool, &invalid_input, &TestEventEncoder)
            .await
            .expect_err(case_name);
        assert!(
            save_error.is_invalid_argument(),
            "{case_name}: {save_error}"
        );
    }
    let nul_byte_error = save_character(
        &pool,
        &SaveCharacterInput {
            name_native: Some("before\0after".to_owned()),
            ..valid_input.clone()
        },
        &TestEventEncoder,
    )
    .await
    .expect_err("text PostgreSQL cannot store is refused");
    assert!(nul_byte_error.is_invalid_argument(), "{nul_byte_error}");
    assert_eq!(
        read_character_state(&pool, character_id)
            .await
            .expect("read the state"),
        (1, false, false)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_two_pages_of_one_anime_show_strongest_role_and_one_edge_pair(pool: PgPool) {
    let anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "21")
        .await
        .expect("store the work with its source page");
    let anilist_page =
        PageKey::new(Provider::AniList, EntityType::Anime, "21").expect("valid page key");
    link_anime_source_page(&pool, anime_id, &anilist_page, &TestEventEncoder)
        .await
        .expect("link the work's AniList page");
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut input = build_character_save(character_id, 1, "hash");
    input.animeography = vec![
        build_appearance(Provider::AniList, "21", CharacterRole::Supporting),
        build_appearance(Provider::Mal, "21", CharacterRole::Background),
        build_appearance(Provider::Mal, "21", CharacterRole::Main),
        build_appearance(Provider::Mal, "21", CharacterRole::Unknown),
    ];

    save_character(&pool, &input, &TestEventEncoder)
        .await
        .expect("save the character");

    let stored_appearances: Vec<(String, String)> = sqlx::query_as(
        "SELECT anime_page_provider, role FROM character_animeography
         WHERE character_id = $1 ORDER BY anime_page_provider",
    )
    .bind(character_id)
    .fetch_all(&pool)
    .await
    .expect("read the appearances");
    assert_eq!(
        stored_appearances,
        vec![
            ("anilist".to_owned(), "SUPPORTING".to_owned()),
            ("mal".to_owned(), "MAIN".to_owned()),
        ]
    );
    assert_eq!(
        list_character_anime(&pool, character_id)
            .await
            .expect("list the works"),
        vec![CharacterAnime {
            anime_id,
            role: CharacterRole::Main,
        }]
    );
    assert_eq!(
        read_character_edges(&pool, character_id)
            .await
            .expect("read the edges")
            .len(),
        2
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn list_character_anime_orders_by_role_then_id_and_skips_deleted_anime(pool: PgPool) {
    let main_anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "21")
        .await
        .expect("store the work with its source page");
    let background_anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "22")
        .await
        .expect("store the work with its source page");
    let deleted_anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "23")
        .await
        .expect("store the work with its source page");
    sqlx::query("UPDATE anime SET deleted_at = now() WHERE id = $1")
        .bind(deleted_anime_id)
        .execute(&pool)
        .await
        .expect("delete the work");
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut input = build_character_save(character_id, 1, "hash");
    input.animeography = vec![
        build_appearance(Provider::Mal, "22", CharacterRole::Background),
        build_appearance(Provider::Mal, "23", CharacterRole::Main),
        build_appearance(Provider::Mal, "21", CharacterRole::Main),
        build_appearance(Provider::Mal, "999", CharacterRole::Main),
    ];

    save_character(&pool, &input, &TestEventEncoder)
        .await
        .expect("save the character");

    assert_eq!(
        list_character_anime(&pool, character_id)
            .await
            .expect("list the works"),
        vec![
            CharacterAnime {
                anime_id: main_anime_id,
                role: CharacterRole::Main,
            },
            CharacterAnime {
                anime_id: background_anime_id,
                role: CharacterRole::Background,
            },
        ]
    );
    assert_eq!(
        read_character_edges(&pool, character_id)
            .await
            .expect("read the edges")
            .len(),
        4
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn link_anime_source_page_named_by_characters_updates_them_and_their_edges(pool: PgPool) {
    let merged_character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut merged_input = build_character_save(merged_character_id, 1, "hash");
    merged_input.animeography = vec![build_appearance(
        Provider::Mal,
        "52991",
        CharacterRole::Main,
    )];
    save_character(&pool, &merged_input, &TestEventEncoder)
        .await
        .expect("save the merged character");
    let unmerged_character_id = insert_unmerged_character(&pool, "Zoro").await;
    sqlx::query(
        "INSERT INTO character_animeography
             (character_id, anime_page_provider, anime_page_address, role)
         VALUES ($1, 'mal', '52991', 'SUPPORTING')",
    )
    .bind(unmerged_character_id)
    .execute(&pool)
    .await
    .expect("store the unmerged character's appearance");
    assert_eq!(
        list_character_anime(&pool, merged_character_id)
            .await
            .expect("list before the link"),
        Vec::new()
    );

    let anime_id = insert_anime_with_source_page(&pool, Provider::Mal, "52991")
        .await
        .expect("store the work with its source page");

    assert_eq!(
        list_character_anime(&pool, merged_character_id)
            .await
            .expect("list after the link"),
        vec![CharacterAnime {
            anime_id,
            role: CharacterRole::Main,
        }]
    );
    assert_eq!(
        read_character_edges(&pool, merged_character_id)
            .await
            .expect("read the merged character's edges"),
        vec![
            (merged_character_id, anime_id, "APPEARS_IN".to_owned()),
            (anime_id, merged_character_id, "FEATURES".to_owned()),
        ]
    );
    assert_eq!(
        read_character_edges(&pool, unmerged_character_id)
            .await
            .expect("read the unmerged character's edges")
            .len(),
        2
    );
    assert_eq!(
        read_character_state(&pool, merged_character_id)
            .await
            .expect("read the merged state"),
        (3, true, false)
    );
    assert_eq!(
        read_character_state(&pool, unmerged_character_id)
            .await
            .expect("read the unmerged state"),
        (2, false, false)
    );
    assert_eq!(
        read_outbox_subjects(&pool, merged_character_id)
            .await
            .expect("read the merged outbox"),
        vec![
            ("character.created".to_owned(), 2),
            ("character.updated".to_owned(), 3),
        ]
    );
    assert_eq!(
        read_outbox_subjects(&pool, unmerged_character_id)
            .await
            .expect("read the unmerged outbox"),
        Vec::new()
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_mangaography_before_source_material_stored_reaches_it_through_identifiers(
    pool: PgPool,
) {
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut input = build_character_save(character_id, 1, "hash");
    input.mangaography = vec![
        build_mangaography_entry(CharacterRole::Supporting, &[(Provider::AniList, "30013")]),
        build_mangaography_entry(CharacterRole::Background, &[(Provider::Mal, "13")]),
        build_mangaography_entry(CharacterRole::Main, &[(Provider::Mal, "13")]),
        build_mangaography_entry(CharacterRole::Unknown, &[(Provider::Mal, "999999")]),
    ];

    save_character(&pool, &input, &TestEventEncoder)
        .await
        .expect("save the character");

    let stored_mangaography: Vec<(String, String, String)> = sqlx::query_as(
        "SELECT source_material_provider, source_material_external_id, role
         FROM character_mangaography WHERE character_id = $1
         ORDER BY source_material_provider, source_material_external_id",
    )
    .bind(character_id)
    .fetch_all(&pool)
    .await
    .expect("read the mangaography");
    assert_eq!(
        stored_mangaography,
        vec![
            (
                "anilist".to_owned(),
                "30013".to_owned(),
                "SUPPORTING".to_owned()
            ),
            ("mal".to_owned(), "13".to_owned(), "MAIN".to_owned()),
            ("mal".to_owned(), "999999".to_owned(), "UNKNOWN".to_owned()),
        ]
    );

    let source_material_id = Uuid::now_v7();
    sqlx::query("INSERT INTO source_material (id, title, type) VALUES ($1, 'One Piece', 'MANGA')")
        .bind(source_material_id)
        .execute(&pool)
        .await
        .expect("store the source material");
    sqlx::query(
        "UPDATE source_material_xref SET source_material_id = $1
         WHERE (provider, external_id) IN (('mal', '13'), ('anilist', '30013'))",
    )
    .bind(source_material_id)
    .execute(&pool)
    .await
    .expect("attach the recorded pages");

    let reached_source_material: Vec<(Uuid, String)> = sqlx::query_as(
        "SELECT DISTINCT ON (xref.source_material_id) xref.source_material_id, entry.role
         FROM character_mangaography entry
         JOIN source_material_xref xref
           ON xref.provider = entry.source_material_provider
          AND xref.external_id = entry.source_material_external_id
         JOIN character_role role_order ON role_order.value = entry.role
         WHERE entry.character_id = $1 AND xref.source_material_id IS NOT NULL
         ORDER BY xref.source_material_id, role_order.rank",
    )
    .bind(character_id)
    .fetch_all(&pool)
    .await
    .expect("read the source material through the join");
    assert_eq!(
        reached_source_material,
        vec![(source_material_id, "MAIN".to_owned())]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_and_link_page_at_once_both_succeed(pool: PgPool) {
    for attempt in 0..20 {
        let page_address = format!("70{attempt}");
        let character_id = insert_unmerged_character(&pool, "Luffy").await;
        let anime_id = insert_unmerged_anime(&pool).await;
        let page_key =
            PageKey::new(Provider::Mal, EntityType::Anime, &page_address).expect("valid page key");
        let mut input = build_character_save(character_id, 1, "hash");
        input.animeography = vec![build_appearance(
            Provider::Mal,
            &page_address,
            CharacterRole::Main,
        )];

        let (save_outcome, link_outcome) = tokio::join!(
            save_character(&pool, &input, &TestEventEncoder),
            link_anime_source_page(&pool, anime_id, &page_key, &TestEventEncoder),
        );

        save_outcome.expect("the character save succeeds");
        link_outcome.expect("the page link succeeds");
        assert_eq!(
            list_character_anime(&pool, character_id)
                .await
                .expect("list the works"),
            vec![CharacterAnime {
                anime_id,
                role: CharacterRole::Main,
            }],
            "attempt {attempt}"
        );
        assert_eq!(
            read_character_edges(&pool, character_id)
                .await
                .expect("read the edges")
                .len(),
            2,
            "attempt {attempt}"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_two_characters_adding_crossed_new_traits_at_once_both_succeed(
    pool: PgPool,
) {
    for attempt in 0..20 {
        let first_character_id = insert_unmerged_character(&pool, "Luffy").await;
        let second_character_id = insert_unmerged_character(&pool, "Zoro").await;
        let shared_traits: Vec<_> = (0..30)
            .map(|trait_number| {
                let trait_key = format!("trait-{attempt}-{trait_number}");
                build_defined_term(&trait_key, &trait_key, 1)
            })
            .collect();
        let mut first_input = build_character_save(first_character_id, 1, "hash");
        first_input.traits = shared_traits.clone();
        let mut second_input = build_character_save(second_character_id, 1, "hash");
        second_input.traits = shared_traits.into_iter().rev().collect();

        let (first_outcome, second_outcome) = tokio::join!(
            save_character(&pool, &first_input, &TestEventEncoder),
            save_character(&pool, &second_input, &TestEventEncoder),
        );

        first_outcome.expect("the first save succeeds");
        second_outcome.expect("the second save succeeds");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_named_page_shared_by_other_save_does_not_wait(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut input = build_character_save(character_id, 1, "hash");
    input.animeography = vec![build_appearance(Provider::Mal, "21", CharacterRole::Main)];
    let mut other_save = pool.begin().await.expect("begin the other save");
    sqlx::query("SELECT pg_advisory_xact_lock_shared(hashtextextended('mal:anime:21', 0))")
        .execute(&mut *other_save)
        .await
        .expect("hold the page as another save does");

    let saved = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        save_character(&pool, &input, &TestEventEncoder),
    )
    .await;

    other_save.rollback().await.expect("end the other save");
    assert_eq!(
        saved
            .expect("the save does not wait for another save of the page")
            .map(|outcome| outcome.has_changed)
            .ok(),
        Some(true)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_named_page_being_linked_waits_for_link(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut input = build_character_save(character_id, 1, "hash");
    input.animeography = vec![build_appearance(Provider::Mal, "21", CharacterRole::Main)];
    let mut page_link = pool.begin().await.expect("begin the page link");
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended('mal:anime:21', 0))")
        .execute(&mut *page_link)
        .await
        .expect("hold the page as a link does");

    let save_task = tokio::spawn({
        let pool = pool.clone();
        async move { save_character(&pool, &input, &TestEventEncoder).await }
    });
    wait_until_save_awaits_page_lock(&pool, &save_task).await;
    let was_waiting = !save_task.is_finished();
    page_link.rollback().await.expect("end the page link");
    let saved = save_task
        .await
        .expect("join the save")
        .expect("the save finishes after the link");

    assert!(
        was_waiting,
        "the save must wait while the page is being linked"
    );
    assert!(saved.has_changed);
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_mangaography_records_pages_a_work_save_attaches(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    let mut input = build_character_save(character_id, 1, "hash");
    input.mangaography = vec![
        build_mangaography_entry(CharacterRole::Main, &[(Provider::AniList, "30881")]),
        build_mangaography_entry(CharacterRole::Main, &[(Provider::Mal, "881")]),
    ];
    input.mangaography[0].pages[0].title = Some("CROSS EPOCH".to_owned());
    save_character(&pool, &input, &TestEventEncoder)
        .await
        .expect("save the character");

    let recorded_pages: Vec<(String, Option<Uuid>, String, Option<String>)> = sqlx::query_as(
        "SELECT provider || ':' || external_id, source_material_id, source, title
         FROM source_material_xref ORDER BY provider, external_id",
    )
    .fetch_all(&pool)
    .await
    .expect("read the recorded pages");
    assert_eq!(
        recorded_pages,
        vec![
            (
                "anilist:30881".to_owned(),
                None,
                "https://anilist.test/manga/30881".to_owned(),
                Some("CROSS EPOCH".to_owned()),
            ),
            (
                "mal:881".to_owned(),
                None,
                "https://mal.test/manga/881".to_owned(),
                None,
            ),
        ]
    );

    let anime_id = insert_unmerged_anime(&pool).await;
    let mut work_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    work_save.relations_and_graph = AnimeRelationsAndGraphInput {
        source_materials: vec![AnimeSourceMaterial {
            relation_type: SourceMaterialRelationType::Other,
            title: "Cross Epoch".to_owned(),
            title_english: None,
            title_japanese: None,
            source_material_type: SourceMaterialType::OneShot,
            status: None,
            score: None,
            chapters: None,
            volumes: None,
            images: Vec::new(),
            xrefs: vec![
                SourceMaterialXref {
                    provider: Provider::AniList,
                    external_id: "30881".to_owned(),
                    url: "https://anilist.co/manga/30881".to_owned(),
                },
                SourceMaterialXref {
                    provider: Provider::Mal,
                    external_id: "881".to_owned(),
                    url: "https://myanimelist.net/manga/881/Cross_Epoch".to_owned(),
                },
            ],
        }],
        ..AnimeRelationsAndGraphInput::default()
    };
    save_anime(&pool, &work_save, &TestEventEncoder)
        .await
        .expect("the work's save attaches the recorded pages");

    let attached_pages: Vec<(String, String, String, Option<String>)> = sqlx::query_as(
        "SELECT xref.provider || ':' || xref.external_id, material.title, xref.source,
                xref.title
         FROM source_material_xref xref
         JOIN source_material material ON material.id = xref.source_material_id
         ORDER BY xref.provider, xref.external_id",
    )
    .fetch_all(&pool)
    .await
    .expect("read the attached pages");
    assert_eq!(
        attached_pages,
        vec![
            (
                "anilist:30881".to_owned(),
                "Cross Epoch".to_owned(),
                "https://anilist.co/manga/30881".to_owned(),
                Some("CROSS EPOCH".to_owned()),
            ),
            (
                "mal:881".to_owned(),
                "Cross Epoch".to_owned(),
                "https://myanimelist.net/manga/881/Cross_Epoch".to_owned(),
                None,
            ),
        ]
    );
}

/// Every table a character's save writes, including its graph edges.
const CHARACTER_SAVE_TABLES: [&str; 9] = [
    "character_name_variation",
    "character_nickname",
    "character_trait",
    "character_image",
    "character_attribute",
    "character_spoiler_attribute",
    "character_animeography",
    "character_mangaography",
    "graph_edge",
];

async fn save_character_with_every_detail(pool: &PgPool) -> SaveCharacterInput {
    for address in ["1", "5"] {
        let anime_id = insert_unmerged_anime(pool).await;
        link_mal_anime_pages(pool, anime_id, &[address]).await;
    }
    let character_id = insert_unmerged_character(pool, "Spike Spiegel").await;
    let mut character_save = build_character_save(character_id, 1, "1:spike-v1");
    character_save.name_variations = vec!["Spike".to_owned(), "Spiegel".to_owned()];
    character_save.nicknames = vec!["Swimming Bird".to_owned(), "Cowboy".to_owned()];
    character_save.traits = vec![
        build_defined_term("bountyhunter", "Bounty Hunter", 1),
        build_defined_term("martialartist", "Martial Artist", 2),
    ];
    character_save.images = vec![
        "https://cdn.example/spike-a.jpg".to_owned(),
        "https://cdn.example/spike-b.jpg".to_owned(),
    ];
    character_save.attributes = BTreeMap::from([
        ("Height".to_owned(), "185 cm".to_owned()),
        ("Age".to_owned(), "27".to_owned()),
    ]);
    character_save.spoiler_attributes = BTreeMap::from([("Fate".to_owned(), "Unknown".to_owned())]);
    character_save.animeography = vec![
        build_appearance(Provider::Mal, "1", CharacterRole::Main),
        build_appearance(Provider::Mal, "5", CharacterRole::Supporting),
    ];
    character_save.mangaography = vec![
        build_mangaography_entry(CharacterRole::Main, &[(Provider::Mal, "100")]),
        build_mangaography_entry(CharacterRole::Supporting, &[(Provider::Mal, "101")]),
    ];
    save_character(pool, &character_save, &TestEventEncoder)
        .await
        .expect("the character saves");
    character_save.expected_version += 1;
    "1:spike-v2".clone_into(&mut character_save.merged_record_hash);
    character_save
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_changed_attribute_and_role_rewrite_only_their_rows(pool: PgPool) {
    let mut character_save = save_character_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &CHARACTER_SAVE_TABLES).await;
    for (table, row_versions) in &before {
        assert!(
            !row_versions.is_empty(),
            "{table} holds a row before the save"
        );
    }

    character_save
        .attributes
        .insert("Height".to_owned(), "186 cm".to_owned());
    character_save.animeography[1].role = CharacterRole::Main;
    character_save.mangaography[1].role = CharacterRole::Main;
    save_character(&pool, &character_save, &TestEventEncoder)
        .await
        .expect("the changed character saves");

    let after = read_row_versions(&pool, &CHARACTER_SAVE_TABLES).await;
    for table in CHARACTER_SAVE_TABLES {
        let rewritten_rows = before[table].difference(&after[table]).count();
        let expected_rewrites = usize::from(matches!(
            table,
            "character_attribute" | "character_animeography" | "character_mangaography"
        ));
        assert_eq!(rewritten_rows, expected_rewrites, "{table}");
        assert_eq!(before[table].len(), after[table].len(), "{table}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_removed_entries_delete_only_their_rows(pool: PgPool) {
    let mut character_save = save_character_with_every_detail(&pool).await;
    let before = read_row_versions(&pool, &CHARACTER_SAVE_TABLES).await;

    character_save.name_variations.pop();
    character_save.nicknames.pop();
    character_save.traits.pop();
    character_save.images.pop();
    character_save.attributes.remove("Age");
    character_save.spoiler_attributes.clear();
    character_save.animeography.pop();
    character_save.mangaography.pop();
    save_character(&pool, &character_save, &TestEventEncoder)
        .await
        .expect("the changed character saves");

    let after = read_row_versions(&pool, &CHARACTER_SAVE_TABLES).await;
    for table in CHARACTER_SAVE_TABLES {
        assert!(
            after[table].is_subset(&before[table]),
            "{table} rewrote or added a row"
        );
        let removed_rows = before[table].len() - after[table].len();
        let expected_removals = if table == "graph_edge" { 2 } else { 1 };
        assert_eq!(removed_rows, expected_removals, "{table}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_trait_shared_by_two_characters_reads_one_label(pool: PgPool) {
    let first_character_id = insert_unmerged_character(&pool, "Alucard").await;
    let second_character_id = insert_unmerged_character(&pool, "Seras").await;
    let mut first_input = build_character_save(first_character_id, 1, "first-hash");
    first_input.traits = vec![build_defined_term("vampire", "vampire", 103)];
    save_character(&pool, &first_input, &TestEventEncoder)
        .await
        .expect("the first character saves");
    let mut second_input = build_character_save(second_character_id, 1, "second-hash");
    second_input.traits = vec![build_defined_term("vampire", "Vampire", 5)];
    save_character(&pool, &second_input, &TestEventEncoder)
        .await
        .expect("the second character saves");

    for character_id in [first_character_id, second_character_id] {
        let traits: Vec<(String, String)> =
            postgres_db::read_visible_character(&pool, character_id)
                .await
                .expect("the saved character reads back")
                .traits
                .into_iter()
                .map(|character_trait| (character_trait.key, character_trait.name))
                .collect();
        assert_eq!(traits, vec![("vampire".to_owned(), "Vampire".to_owned())]);
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_character_failed_commit_leaves_no_outbox_event(pool: PgPool) {
    let character_id = insert_unmerged_character(&pool, "Monkey D. Luffy").await;
    refuse_commits_after_update(&pool, "character").await;

    let save_error = save_character(
        &pool,
        &build_character_save(character_id, 1, "luffy-v1"),
        &TestEventEncoder,
    )
    .await
    .expect_err("the commit fails");

    assert!(
        save_error.to_string().contains("refused at commit"),
        "{save_error}"
    );
    assert_eq!(count_outbox_events(&pool, character_id).await, 0);
}
