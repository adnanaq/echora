//! Integration tests for how each read reports a stored value it cannot read.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use chrono::Utc;
use echora_domain::{EntityType, PageKey, Provider};
use postgres_db::{
    ApprovalDecision, DecideApprovalInput, DeleteAnimeInput, Error, FetchOutcome, PageMoveInput,
    PageObservation, PageResponse, decide_approval, delete_anime, find_entities_by_pages,
    list_anime_source_pages, load_anime, load_character, load_episode, load_refresh_state,
    read_visible_anime, record_page_observation, relink_pages, save_anime,
};
use sqlx::PgPool;
use uuid::Uuid;

use crate::support::{
    build_anime_save, build_mal_relation, build_relations, insert_episode_with_mal_page,
    insert_unmerged_anime, insert_unmerged_character, link_character_page, link_mal_anime_pages,
};

fn build_mal_page_key(entity_type: EntityType, address: &str) -> PageKey {
    PageKey::new(Provider::Mal, entity_type, address).expect("valid page key")
}

fn assert_corrupt_data(read_error: &Error, expected_texts: &[&str]) {
    assert!(read_error.is_corrupt_data(), "{read_error}");
    for expected_text in expected_texts {
        assert!(
            read_error.to_string().contains(expected_text),
            "expected {expected_text:?} in {read_error}"
        );
    }
}

async fn store_page_body(pool: &PgPool, page_key: &PageKey) {
    record_page_observation(
        pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at: Utc::now(),
            outcome: FetchOutcome::Success {
                responses: vec![PageResponse {
                    request_name: "main".to_owned(),
                    content_type: "application/json".to_owned(),
                    body: b"{}".to_vec(),
                }],
            },
        },
    )
    .await
    .expect("store the page");
}

/// Links a page of a provider the lookup table lists and the code does not know.
async fn link_unknown_provider_page(pool: &PgPool, anime_id: Uuid) {
    for statement in [
        "INSERT INTO provider VALUES ('crunchyroll')",
        "INSERT INTO provider_page (provider, entity_type, address)
         VALUES ('crunchyroll', 'anime', '21')",
    ] {
        sqlx::query(statement)
            .execute(pool)
            .await
            .expect("add the unknown provider's page");
    }
    sqlx::query(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'crunchyroll', 'anime', '21')",
    )
    .bind(anime_id)
    .execute(pool)
    .await
    .expect("link the unknown provider's page");
}

#[sqlx::test(migrations = "./migrations")]
async fn load_entity_body_not_gzip_returns_corrupt_data_naming_page(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "21:1").await;
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    link_character_page(&pool, character_id, "mal", "40").await;
    for (entity_type, address) in [
        (EntityType::Anime, "21"),
        (EntityType::Episode, "21:1"),
        (EntityType::Character, "40"),
    ] {
        store_page_body(&pool, &build_mal_page_key(entity_type, address)).await;
    }
    sqlx::query("UPDATE provider_page_response SET body = 'not gzip'")
        .execute(&pool)
        .await
        .expect("damage the stored bodies");

    let anime_error = load_anime(&pool, anime_id).await.expect_err("bad body");
    assert_corrupt_data(&anime_error, &["\"main\"", "mal:anime:21"]);
    let episode_error = load_episode(&pool, episode_id).await.expect_err("bad body");
    assert_corrupt_data(&episode_error, &["\"main\"", "mal:episode:21:1"]);
    let character_error = load_character(&pool, character_id)
        .await
        .expect_err("bad body");
    assert_corrupt_data(&character_error, &["\"main\"", "mal:character:40"]);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_source_page_invalid_address_returns_corrupt_data_naming_entity(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["bad"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "bad").await;
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    link_character_page(&pool, character_id, "mal", "bad").await;
    sqlx::query("UPDATE provider_page SET fetched_at = now(), responses_hash = 'hash'")
        .execute(&pool)
        .await
        .expect("mark the pages fetched");

    let anime_error = load_anime(&pool, anime_id).await.expect_err("bad address");
    assert_corrupt_data(&anime_error, &[&format!("source page of anime {anime_id}")]);
    let listed_error = list_anime_source_pages(&pool, &[anime_id])
        .await
        .expect_err("bad address");
    assert_corrupt_data(
        &listed_error,
        &[&format!("source page of anime {anime_id}")],
    );
    let episode_error = load_episode(&pool, episode_id)
        .await
        .expect_err("bad address");
    assert_corrupt_data(
        &episode_error,
        &[&format!("source page of episode {episode_id}")],
    );
    let character_error = load_character(&pool, character_id)
        .await
        .expect_err("bad address");
    assert_corrupt_data(
        &character_error,
        &[&format!("source page of character {character_id}")],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_anime_invalid_partial_page_address_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    sqlx::query(
        "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', 'bad')",
    )
    .execute(&pool)
    .await
    .expect("insert the page");
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', 'bad')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("link the page");

    let load_error = load_anime(&pool, anime_id).await.expect_err("bad address");

    assert_corrupt_data(
        &load_error,
        &[&format!("partial-source page of anime {anime_id}")],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_list_entries_unknown_provider_returns_corrupt_data_naming_episode(pool: PgPool) {
    let (anime_id, episode_id) = insert_episode_with_mal_page(&pool, 1, "21:1").await;
    sqlx::query("INSERT INTO provider VALUES ('crunchyroll')")
        .execute(&pool)
        .await
        .expect("add a provider the code does not know");
    sqlx::query("INSERT INTO episode_list_entry (episode_id, provider) VALUES ($1, 'crunchyroll')")
        .bind(episode_id)
        .execute(&pool)
        .await
        .expect("insert the list entry");
    let expected_field = format!("provider of a list entry of episode {episode_id}");

    let anime_error = load_anime(&pool, anime_id).await.expect_err("bad provider");
    assert_corrupt_data(&anime_error, &[&expected_field, "\"crunchyroll\""]);
    let episode_error = load_episode(&pool, episode_id)
        .await
        .expect_err("bad provider");
    assert_corrupt_data(&episode_error, &[&expected_field, "\"crunchyroll\""]);
}

#[sqlx::test(migrations = "./migrations")]
async fn read_linked_pages_unknown_provider_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_unknown_provider_page(&pool, anime_id).await;

    let refresh_error = load_refresh_state(&pool, EntityType::Anime, anime_id)
        .await
        .expect_err("bad provider");
    assert_corrupt_data(
        &refresh_error,
        &[&format!("page of anime {anime_id}"), "crunchyroll"],
    );
    let readable_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, readable_id, &["21"]).await;
    let listed_error = list_anime_source_pages(&pool, &[readable_id, anime_id])
        .await
        .expect_err("bad provider");
    assert_corrupt_data(
        &listed_error,
        &[&format!("source page of anime {anime_id}"), "crunchyroll"],
    );
    let delete_error = delete_anime(
        &pool,
        &DeleteAnimeInput {
            anime_id,
            expected_version: 1,
            merged_into_anime_id: None,
        },
        None,
    )
    .await
    .expect_err("bad provider");
    assert_corrupt_data(
        &delete_error,
        &[&format!("source page of anime {anime_id}"), "crunchyroll"],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_refresh_state_unexpected_null_returns_database_error(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    for statement in [
        "ALTER TABLE provider_page ALTER COLUMN fetch_failures DROP NOT NULL",
        "UPDATE provider_page SET fetch_failures = NULL",
    ] {
        sqlx::query(statement)
            .execute(&pool)
            .await
            .expect("break the column the query expects");
    }

    let refresh_error = load_refresh_state(&pool, EntityType::Anime, anime_id)
        .await
        .expect_err("unexpected null");

    assert!(refresh_error.is_database(), "{refresh_error}");
    assert!(!refresh_error.is_corrupt_data());
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_unknown_song_kind_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    save_anime(&pool, &build_anime_save(anime_id, 1, "work-v1", Vec::new()))
        .await
        .expect("save the work");
    sqlx::query("INSERT INTO theme_song_kind VALUES ('insert_song')")
        .execute(&pool)
        .await
        .expect("add a song kind the code does not know");
    sqlx::query(
        "INSERT INTO anime_theme_song (anime_id, song_kind, title)
         VALUES ($1, 'insert_song', 'Binks no Sake')",
    )
    .bind(anime_id)
    .execute(&pool)
    .await
    .expect("insert the song");

    let read_error = read_visible_anime(&pool, anime_id)
        .await
        .expect_err("bad song kind");

    assert_corrupt_data(
        &read_error,
        &[&format!("song kind \"insert_song\" of anime {anime_id}")],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn read_visible_anime_unknown_relation_provider_returns_corrupt_data(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(anime_id, 1, "work-v1", Vec::new());
    anime_save.relations_and_graph =
        build_relations(vec![build_mal_relation("SEQUEL", "22", None, None)]);
    save_anime(&pool, &anime_save).await.expect("save the work");
    sqlx::query("INSERT INTO provider VALUES ('crunchyroll')")
        .execute(&pool)
        .await
        .expect("add a provider the code does not know");
    sqlx::query("UPDATE anime_related_anime SET provider = 'crunchyroll'")
        .execute(&pool)
        .await
        .expect("damage the relation");

    let read_error = read_visible_anime(&pool, anime_id)
        .await
        .expect_err("bad provider");

    assert_corrupt_data(
        &read_error,
        &[
            &format!("provider of a relation of anime {anime_id}"),
            "crunchyroll",
        ],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn relink_pages_unreadable_relation_returns_corrupt_data(pool: PgPool) {
    let relating_id = insert_unmerged_anime(&pool).await;
    let mut anime_save = build_anime_save(relating_id, 1, "work-v1", Vec::new());
    anime_save.relations_and_graph =
        build_relations(vec![build_mal_relation("SEQUEL", "22", None, None)]);
    save_anime(&pool, &anime_save).await.expect("save the work");
    let target_id = insert_unmerged_anime(&pool).await;
    let page_move = PageMoveInput {
        page_key: build_mal_page_key(EntityType::Anime, "22"),
        from_anime_id: None,
        to_anime_id: target_id,
        is_partial_source: false,
    };

    for (lookup_insert, damage, expected_text) in [
        (
            "INSERT INTO anime_relation_type VALUES ('REMAKE')",
            "UPDATE anime_related_anime SET relation_type = 'REMAKE'",
            "unknown anime_relation_type \"REMAKE\"",
        ),
        (
            "INSERT INTO provider VALUES ('crunchyroll')",
            "UPDATE anime_related_anime SET provider = 'crunchyroll'",
            "provider of a relation between anime",
        ),
    ] {
        for statement in [lookup_insert, damage] {
            sqlx::query(statement)
                .execute(&pool)
                .await
                .expect("damage the relation");
        }
        let relink_error = relink_pages(&pool, std::slice::from_ref(&page_move), &[], &[], None)
            .await
            .expect_err("unreadable relation");
        assert_corrupt_data(
            &relink_error,
            &[
                expected_text,
                &relating_id.to_string(),
                &target_id.to_string(),
            ],
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn save_anime_unknown_status_blames_stored_or_requested_value(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    save_anime(&pool, &build_anime_save(anime_id, 1, "work-v1", Vec::new()))
        .await
        .expect("first merge");
    let unknown_statuses = ["UNSPECIFIED", "finished", "BOGUS", ""];
    for unknown_status in unknown_statuses {
        sqlx::query("INSERT INTO anime_status VALUES ($1)")
            .bind(unknown_status)
            .execute(&pool)
            .await
            .expect("add a status the code does not know");
    }

    for unknown_status in unknown_statuses {
        let mut unknown_request = build_anime_save(anime_id, 2, "work-v2", Vec::new());
        unknown_request.status = unknown_status.to_owned();
        let request_error = save_anime(&pool, &unknown_request)
            .await
            .expect_err(unknown_status);
        assert!(request_error.is_invalid_argument(), "{request_error}");
        assert!(
            request_error
                .to_string()
                .contains(&format!("{unknown_status:?}")),
            "{request_error}"
        );
    }

    for unknown_status in unknown_statuses {
        sqlx::query("UPDATE anime SET status = $1")
            .bind(unknown_status)
            .execute(&pool)
            .await
            .expect("damage the stored status");
        let stored_error = save_anime(&pool, &build_anime_save(anime_id, 2, "work-v2", Vec::new()))
            .await
            .expect_err(unknown_status);
        assert_corrupt_data(
            &stored_error,
            &[&format!("status {unknown_status:?} of anime {anime_id}")],
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_unknown_kind_returns_corrupt_data_naming_request(pool: PgPool) {
    sqlx::query("INSERT INTO approval_kind VALUES ('page_split')")
        .execute(&pool)
        .await
        .expect("add a kind the code does not know");
    let approval_request_id: i64 = sqlx::query_scalar(
        "INSERT INTO approval_request (kind, proposal_message, proposal, created_by)
         VALUES ('page_split', 'shared_proto.v1.PageKey', '', 'test') RETURNING id",
    )
    .fetch_one(&pool)
    .await
    .expect("insert the request");

    let decision_error = decide_approval(
        &pool,
        &DecideApprovalInput {
            approval_request_id,
            decision: ApprovalDecision::Approved,
            decided_by: "reviewer".to_owned(),
            decision_message: None,
        },
    )
    .await
    .expect_err("bad kind");

    assert_corrupt_data(
        &decision_error,
        &[
            &format!("kind of approval request {approval_request_id}"),
            "page_split",
        ],
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn load_refresh_state_every_page_malformed_returns_no_pages(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["bad"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(&pool, 1, "bad").await;
    let character_id = insert_unmerged_character(&pool, "Luffy").await;
    link_character_page(&pool, character_id, "mal", "bad").await;

    for (entity_type, entity_id) in [
        (EntityType::Anime, anime_id),
        (EntityType::Episode, episode_id),
        (EntityType::Character, character_id),
    ] {
        let refresh_state = load_refresh_state(&pool, entity_type, entity_id)
            .await
            .expect("a malformed page does not fail the refresh");
        assert_eq!(refresh_state.pages, Vec::new(), "{entity_type}");
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn find_entities_by_pages_unrelated_corrupt_page_is_not_read(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let corrupt_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, corrupt_id, &["bad"]).await;

    let page_owners = find_entities_by_pages(&pool, &[build_mal_page_key(EntityType::Anime, "21")])
        .await
        .expect("only the asked page is read");

    assert_eq!(page_owners.len(), 1);
    assert_eq!(page_owners[0].entity_id, anime_id);
}

#[sqlx::test(migrations = "./migrations")]
async fn find_entities_by_pages_returns_each_owner_under_requested_page(pool: PgPool) {
    let first_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, first_id, &["21"]).await;
    let second_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, second_id, &["23"]).await;
    sqlx::query(
        "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
         VALUES ($1, 'mal', 'anime', '21')",
    )
    .bind(second_id)
    .execute(&pool)
    .await
    .expect("link the partial source");
    let [first_page, unowned_page, second_page] =
        ["21", "22", "23"].map(|address| build_mal_page_key(EntityType::Anime, address));

    let page_owners = find_entities_by_pages(
        &pool,
        &[
            second_page.clone(),
            unowned_page,
            first_page.clone(),
            second_page.clone(),
        ],
    )
    .await
    .expect("find the owners");

    assert_eq!(
        page_owners
            .into_iter()
            .map(|owner| (owner.page_key, owner.entity_id, owner.is_partial_source))
            .collect::<Vec<_>>(),
        [
            (first_page.clone(), first_id, false),
            (first_page, second_id, true),
            (second_page, second_id, false),
        ]
    );
}
