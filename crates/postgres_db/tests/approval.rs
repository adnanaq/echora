//! Integration tests for approval decisions against PostgreSQL.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

mod support;

use chrono::{DateTime, Duration, Utc};
use echora_domain::{EntityType, PageKey, Provider};
use postgres_db::{
    ApprovalDecision, DecideApprovalInput, DecideApprovalOutcome, Error, FetchOutcome,
    PageMoveInput, PageObservation, PageResponse, decide_approval, list_due_pages,
    record_page_observation, relink_pages, save_anime,
};
use sqlx::PgPool;
use tracing_test::traced_test;
use uuid::Uuid;

use crate::support::{
    TestEventEncoder, build_anime_save, build_mal_page_source, insert_episode_with_mal_page,
    insert_unmerged_anime, insert_unmerged_character, link_character_page, link_mal_anime_pages,
};

/// A stored page's `is_dead`, `missing_since` and `missing_answers`.
type MissingState = (bool, Option<DateTime<Utc>>, i32);

/// A refused decision, the check its error passes, and text its message holds.
type RefusedDecision = (DecideApprovalInput, fn(&Error) -> bool, &'static str);

fn build_mal_page_key(entity_type: EntityType, address: &str) -> PageKey {
    PageKey::new(Provider::Mal, entity_type, address).expect("valid page key")
}

fn build_decision(approval_request_id: i64, decision: ApprovalDecision) -> DecideApprovalInput {
    DecideApprovalInput {
        approval_request_id,
        decision,
        decided_by: "reviewer".to_owned(),
        decision_message: Some("checked on the provider's site".to_owned()),
    }
}

fn build_page_move(page_key: &PageKey, from_anime_id: Uuid, to_anime_id: Uuid) -> PageMoveInput {
    PageMoveInput {
        page_key: page_key.clone(),
        from_anime_id: Some(from_anime_id),
        to_anime_id,
        is_partial_source: false,
    }
}

async fn record_fetch(
    pool: &PgPool,
    page_key: &PageKey,
    observed_at: DateTime<Utc>,
    outcome: FetchOutcome,
) {
    record_page_observation(
        pool,
        PageObservation {
            page_key: page_key.clone(),
            observed_at,
            outcome,
        },
    )
    .await
    .expect("record the fetch");
}

async fn record_not_found(pool: &PgPool, page_key: &PageKey, observed_at: DateTime<Utc>) {
    let outcome = FetchOutcome::NotFound {
        require_review: true,
    };
    record_fetch(pool, page_key, observed_at, outcome).await;
}

async fn record_found(pool: &PgPool, page_key: &PageKey, observed_at: DateTime<Utc>) {
    let outcome = FetchOutcome::Success {
        responses: vec![PageResponse {
            request_name: "main".to_owned(),
            content_type: "application/json".to_owned(),
            body: br#"{"id":21}"#.to_vec(),
        }],
    };
    record_fetch(pool, page_key, observed_at, outcome).await;
}

/// Records two "not found" answers, 10 and 8 days ago, and returns the request they open.
async fn open_dead_page_request(pool: &PgPool, page_key: &PageKey) -> i64 {
    for days_ago in [10, 8] {
        record_not_found(pool, page_key, Utc::now() - Duration::days(days_ago)).await;
    }
    read_open_request_ids(pool)
        .await
        .pop()
        .expect("two answers a day apart open a request")
}

/// Inserts a work, an episode and a character, each holding one MAL page.
///
/// Returns each one's type, page address and ID.
async fn insert_entity_of_every_type(pool: &PgPool) -> [(EntityType, &'static str, Uuid); 3] {
    let anime_id = insert_unmerged_anime(pool).await;
    link_mal_anime_pages(pool, anime_id, &["21"]).await;
    let (_, episode_id) = insert_episode_with_mal_page(pool, 7, "30:7").await;
    let character_id = insert_unmerged_character(pool, "Monkey D. Luffy").await;
    link_character_page(pool, character_id, "mal", "40").await;
    [
        (EntityType::Anime, "21", anime_id),
        (EntityType::Episode, "30:7", episode_id),
        (EntityType::Character, "40", character_id),
    ]
}

async fn read_open_request_ids(pool: &PgPool) -> Vec<i64> {
    sqlx::query_scalar("SELECT id FROM approval_request WHERE status = 'open' ORDER BY id")
        .fetch_all(pool)
        .await
        .expect("read the open requests")
}

async fn read_request_status(pool: &PgPool, approval_request_id: i64) -> String {
    sqlx::query_scalar("SELECT status FROM approval_request WHERE id = $1")
        .bind(approval_request_id)
        .fetch_one(pool)
        .await
        .expect("read the request")
}

async fn read_missing_state(pool: &PgPool, page_key: &PageKey) -> MissingState {
    sqlx::query_as(
        "SELECT is_dead, missing_since, missing_answers FROM provider_page
         WHERE provider = $1 AND entity_type = $2 AND address = $3",
    )
    .bind(page_key.provider().as_str())
    .bind(page_key.entity_type().as_str())
    .bind(page_key.address().as_str())
    .fetch_one(pool)
    .await
    .expect("read the page")
}

async fn read_merge_state(pool: &PgPool, entity_type: EntityType, entity_id: Uuid) -> (i64, bool) {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT version, merge_requested_at IS NOT NULL FROM {entity_type} WHERE id = $1"
    )))
    .bind(entity_id)
    .fetch_one(pool)
    .await
    .expect("read the entity")
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_approved_marks_page_dead_and_requests_owner_merge(pool: PgPool) {
    for (entity_type, address, entity_id) in insert_entity_of_every_type(&pool).await {
        let page_key = build_mal_page_key(entity_type, address);
        let approval_request_id = open_dead_page_request(&pool, &page_key).await;

        let outcome = decide_approval(
            &pool,
            &build_decision(approval_request_id, ApprovalDecision::Approved),
        )
        .await
        .expect("approve the request");

        assert_eq!(
            outcome,
            DecideApprovalOutcome {
                entity_type,
                entity_ids: vec![entity_id],
            }
        );
        assert!(read_missing_state(&pool, &page_key).await.0);
        assert_eq!(
            read_merge_state(&pool, entity_type, entity_id).await,
            (2, true)
        );
    }
    let queued_anime_count: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM anime WHERE version > 1 OR merge_requested_at IS NOT NULL",
    )
    .fetch_one(&pool)
    .await
    .expect("count the queued works");
    assert_eq!(queued_anime_count, 1, "the episode's work is not queued");
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_records_decision_on_request(pool: PgPool) {
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;

    let outcome = decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect("approve a page no entity holds");

    assert_eq!(outcome.entity_ids, Vec::<Uuid>::new());
    let stored_decision: (String, String, bool, String, Option<Vec<u8>>) = sqlx::query_as(
        "SELECT status, decided_by, decided_at > created_at, decision_message, decision
         FROM approval_request WHERE id = $1",
    )
    .bind(approval_request_id)
    .fetch_one(&pool)
    .await
    .expect("read the request");
    assert_eq!(
        stored_decision,
        (
            "approved".to_owned(),
            "reviewer".to_owned(),
            true,
            "checked on the provider's site".to_owned(),
            None,
        )
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_without_decision_message_stores_none(pool: PgPool) {
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;

    decide_approval(
        &pool,
        &DecideApprovalInput {
            decision_message: None,
            ..build_decision(approval_request_id, ApprovalDecision::Rejected)
        },
    )
    .await
    .expect("reject without a reason");

    let decision_message: Option<String> =
        sqlx::query_scalar("SELECT decision_message FROM approval_request WHERE id = $1")
            .bind(approval_request_id)
            .fetch_one(&pool)
            .await
            .expect("read the request");
    assert_eq!(decision_message, None);
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_approved_refuses_save_of_merge_loaded_before(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    let (loaded_version, _) = read_merge_state(&pool, EntityType::Anime, anime_id).await;

    decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect("approve the request");

    let stale_save = save_anime(
        &pool,
        &build_anime_save(anime_id, loaded_version, "1:stale", Vec::new()),
        &TestEventEncoder,
    )
    .await
    .expect_err("the merge loaded the page while it was alive");
    assert!(stale_save.is_version_conflict());
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_approved_page_leaves_due_pages(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;

    let undecided_pages = list_due_pages(&pool, Provider::Mal, Duration::zero(), 10)
        .await
        .expect("list due pages while undecided");
    assert_eq!(undecided_pages.len(), 1);

    decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect("approve the request");

    let remaining_pages = list_due_pages(&pool, Provider::Mal, Duration::zero(), 10)
        .await
        .expect("list due pages after approval");
    assert_eq!(remaining_pages.len(), 0);
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_moved_page_requests_merge_of_current_owner(pool: PgPool) {
    let previous_anime_id = insert_unmerged_anime(&pool).await;
    let current_anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, previous_anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    relink_pages(
        &pool,
        &[build_page_move(
            &page_key,
            previous_anime_id,
            current_anime_id,
        )],
        &[],
        &[],
        None,
        &TestEventEncoder,
    )
    .await
    .expect("move the page");
    let previous_owner_state = read_merge_state(&pool, EntityType::Anime, previous_anime_id).await;

    let outcome = decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect("approve the request");

    assert_eq!(outcome.entity_ids, vec![current_anime_id]);
    assert_eq!(
        read_merge_state(&pool, EntityType::Anime, previous_anime_id).await,
        previous_owner_state
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_approved_page_stays_dead_until_found(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect("approve the request");

    record_not_found(&pool, &page_key, Utc::now() - Duration::days(2)).await;
    assert!(read_missing_state(&pool, &page_key).await.0);
    assert_eq!(read_open_request_ids(&pool).await, Vec::<i64>::new());

    record_found(&pool, &page_key, Utc::now()).await;
    assert_eq!(read_missing_state(&pool, &page_key).await, (false, None, 0));
    assert_eq!(
        read_merge_state(&pool, EntityType::Anime, anime_id).await,
        (3, true)
    );
    assert_eq!(
        read_request_status(&pool, approval_request_id).await,
        "approved"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_repeated_not_found_while_open_keeps_one_request(pool: PgPool) {
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;

    record_not_found(&pool, &page_key, Utc::now() - Duration::days(1)).await;
    assert_eq!(
        read_open_request_ids(&pool).await,
        vec![approval_request_id]
    );

    decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Rejected),
    )
    .await
    .expect("reject the request");
    assert_eq!(read_missing_state(&pool, &page_key).await, (false, None, 0));
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_failed_page_update_leaves_request_open(pool: PgPool) {
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    sqlx::query("ALTER TABLE provider_page ADD CONSTRAINT no_dead_page CHECK (NOT is_dead)")
        .execute(&pool)
        .await
        .expect("make marking a page dead fail");

    decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect_err("the page update fails");

    assert_eq!(
        read_open_request_ids(&pool).await,
        vec![approval_request_id]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_approved_page_of_deleted_anime_requests_no_merge(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    sqlx::query("UPDATE anime SET deleted_at = now() WHERE id = $1")
        .bind(anime_id)
        .execute(&pool)
        .await
        .expect("delete the work");

    let outcome = decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect("approve the request");

    assert_eq!(outcome.entity_ids, Vec::<Uuid>::new());
    assert!(read_missing_state(&pool, &page_key).await.0);
    assert_eq!(
        read_merge_state(&pool, EntityType::Anime, anime_id).await,
        (1, false)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_rejected_restarts_missing_count_and_changes_no_entity(pool: PgPool) {
    for (entity_type, address, entity_id) in insert_entity_of_every_type(&pool).await {
        let page_key = build_mal_page_key(entity_type, address);
        let approval_request_id = open_dead_page_request(&pool, &page_key).await;

        let outcome = decide_approval(
            &pool,
            &build_decision(approval_request_id, ApprovalDecision::Rejected),
        )
        .await
        .expect("reject the request");

        assert_eq!(
            outcome,
            DecideApprovalOutcome {
                entity_type,
                entity_ids: Vec::new(),
            }
        );
        assert_eq!(
            read_request_status(&pool, approval_request_id).await,
            "rejected"
        );
        assert_eq!(read_missing_state(&pool, &page_key).await, (false, None, 0));
        assert_eq!(
            read_merge_state(&pool, entity_type, entity_id).await,
            (1, false)
        );

        record_not_found(&pool, &page_key, Utc::now() - Duration::days(9)).await;
        assert_eq!(
            read_missing_state(&pool, &page_key).await,
            (false, None, 0),
            "a late retry of an answer already counted stays ignored"
        );
        record_not_found(&pool, &page_key, Utc::now() - Duration::days(3)).await;
        assert_eq!(read_open_request_ids(&pool).await, Vec::<i64>::new());
        record_not_found(&pool, &page_key, Utc::now() - Duration::days(1)).await;
        assert_eq!(read_open_request_ids(&pool).await.len(), 1);
        record_found(&pool, &page_key, Utc::now()).await;
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_page_marked_dead_without_review_returns_precondition_failed(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    open_dead_page_request(&pool, &build_mal_page_key(EntityType::Anime, "22")).await;
    let other_request_ids: Vec<i64> = read_open_request_ids(&pool)
        .await
        .into_iter()
        .filter(|&open_id| open_id != approval_request_id)
        .collect();

    record_fetch(
        &pool,
        &page_key,
        Utc::now() - Duration::days(1),
        FetchOutcome::NotFound {
            require_review: false,
        },
    )
    .await;

    assert_eq!(read_open_request_ids(&pool).await, other_request_ids);
    for decision in [ApprovalDecision::Rejected, ApprovalDecision::Approved] {
        let refused = decide_approval(&pool, &build_decision(approval_request_id, decision))
            .await
            .expect_err("the fetch already settled the request");
        assert!(refused.is_precondition_failed());
        assert!(
            refused
                .to_string()
                .contains("it was already approved by postgres_service"),
            "{refused}"
        );
    }
    let (is_dead, missing_since, missing_answers) = read_missing_state(&pool, &page_key).await;
    assert!(is_dead);
    assert!(missing_since.is_some());
    assert_eq!(missing_answers, 3);
    assert_eq!(
        read_merge_state(&pool, EntityType::Anime, anime_id).await,
        (2, true),
        "the work is queued once, by the fetch"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_page_found_again_returns_precondition_failed(pool: PgPool) {
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    record_found(&pool, &page_key, Utc::now()).await;

    let refused = decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Approved),
    )
    .await
    .expect_err("a request the fetch closed is refused");

    assert!(refused.is_precondition_failed());
    assert!(
        refused
            .to_string()
            .contains("cannot be approved; it was already rejected by postgres_service"),
        "{refused}"
    );
    assert_eq!(read_missing_state(&pool, &page_key).await, (false, None, 0));
    assert_eq!(
        read_request_status(&pool, approval_request_id).await,
        "rejected"
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_invalid_request_returns_error(pool: PgPool) {
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    let [
        other_kind_id,
        malformed_id,
        unknown_provider_id,
        missing_review_id,
    ]: [i64; 4] = sqlx::query_scalar(
        "INSERT INTO approval_request (kind, proposal_message, proposal, created_by)
         VALUES ('link_check', 'shared_proto.v1.PageKey', '\\x00', 'test'),
                ('dead_page', NULL, NULL, 'test'),
                ('dead_page', NULL, NULL, 'test'),
                ('dead_page', NULL, NULL, 'test')
         RETURNING id",
    )
    .fetch_all(&pool)
    .await
    .expect("insert the requests")
    .try_into()
    .expect("four requests");
    sqlx::query("INSERT INTO provider (value) VALUES ('crunchyroll')")
        .execute(&pool)
        .await
        .expect("add a provider the code does not know");
    for (unreadable_id, provider, address) in [
        (malformed_id, "mal", "bad"),
        (unknown_provider_id, "crunchyroll", "21"),
    ] {
        sqlx::query(
            "WITH page AS (
                 INSERT INTO provider_page (provider, entity_type, address)
                 VALUES ($2, 'anime', $3)
             )
             INSERT INTO dead_page_review
                 (approval_request_id, approval_status, provider, entity_type, address)
             VALUES ($1, 'open', $2, 'anime', $3)",
        )
        .bind(unreadable_id)
        .bind(provider)
        .bind(address)
        .execute(&pool)
        .await
        .expect("insert the review of an unreadable page");
    }
    let blank_reviewer = DecideApprovalInput {
        decided_by: "  ".to_owned(),
        ..build_decision(approval_request_id, ApprovalDecision::Approved)
    };

    let unstorable_reviewer = DecideApprovalInput {
        decided_by: "review\0er".to_owned(),
        ..build_decision(approval_request_id, ApprovalDecision::Approved)
    };

    let refused_decisions: [RefusedDecision; 7] = [
        (unstorable_reviewer, Error::is_invalid_argument, ""),
        (blank_reviewer, Error::is_invalid_argument, "decided_by"),
        (
            build_decision(i64::MAX, ApprovalDecision::Approved),
            Error::is_not_found,
            "does not exist",
        ),
        (
            build_decision(other_kind_id, ApprovalDecision::Approved),
            Error::is_precondition_failed,
            "is a link_check; only a dead_page can be decided",
        ),
        (
            build_decision(malformed_id, ApprovalDecision::Approved),
            Error::is_corrupt_data,
            "page mal:anime:bad of approval request",
        ),
        (
            build_decision(unknown_provider_id, ApprovalDecision::Approved),
            Error::is_corrupt_data,
            "unknown provider",
        ),
        (
            build_decision(missing_review_id, ApprovalDecision::Approved),
            Error::is_corrupt_data,
            "has no dead_page_review row",
        ),
    ];
    for (input, is_expected_kind, expected_message) in refused_decisions {
        let refused = decide_approval(&pool, &input)
            .await
            .expect_err("the decision is refused");
        assert!(is_expected_kind(&refused), "{input:?}: {refused}");
        assert!(
            refused.to_string().contains(expected_message),
            "{input:?}: {refused}"
        );
    }
    assert_eq!(
        read_open_request_ids(&pool).await,
        vec![
            approval_request_id,
            other_kind_id,
            malformed_id,
            unknown_provider_id,
            missing_review_id
        ]
    );
    assert!(!read_missing_state(&pool, &page_key).await.0);
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_concurrent_opposite_decisions_apply_one(pool: PgPool) {
    for attempt in 1..=10 {
        let page_key = build_mal_page_key(EntityType::Anime, &attempt.to_string());
        let approval_request_id = open_dead_page_request(&pool, &page_key).await;
        let approval = build_decision(approval_request_id, ApprovalDecision::Approved);
        let rejection = build_decision(approval_request_id, ApprovalDecision::Rejected);

        let (approve_outcome, reject_outcome) = tokio::join!(
            decide_approval(&pool, &approval),
            decide_approval(&pool, &rejection)
        );

        assert_ne!(
            approve_outcome.is_ok(),
            reject_outcome.is_ok(),
            "attempt {attempt}"
        );
        let expected_status = if approve_outcome.is_ok() {
            "approved"
        } else {
            "rejected"
        };
        assert_eq!(
            read_request_status(&pool, approval_request_id).await,
            expected_status
        );
        assert_eq!(
            read_missing_state(&pool, &page_key).await.0,
            approve_outcome.is_ok()
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_changes_only_request_of_its_page(pool: PgPool) {
    let work_page = build_mal_page_key(EntityType::Anime, "40");
    let character_page = build_mal_page_key(EntityType::Character, "40");
    let other_work_page = build_mal_page_key(EntityType::Anime, "41");
    let [anilist_work_page, anilist_character_page] = [EntityType::Anime, EntityType::Character]
        .map(|entity_type| {
            PageKey::new(Provider::AniList, entity_type, "40").expect("valid page key")
        });
    for page_key in [
        &work_page,
        &character_page,
        &other_work_page,
        &anilist_work_page,
        &anilist_character_page,
    ] {
        open_dead_page_request(&pool, page_key).await;
    }
    let [
        work_id,
        character_id,
        other_work_id,
        anilist_work_id,
        anilist_character_id,
    ]: [i64; 5] = read_open_request_ids(&pool)
        .await
        .try_into()
        .expect("one request per page");

    decide_approval(&pool, &build_decision(work_id, ApprovalDecision::Approved))
        .await
        .expect("approve the work page's request");
    assert_eq!(
        read_open_request_ids(&pool).await,
        [
            character_id,
            other_work_id,
            anilist_work_id,
            anilist_character_id
        ]
    );
    assert!(read_missing_state(&pool, &work_page).await.0);
    assert!(!read_missing_state(&pool, &character_page).await.0);
    assert!(!read_missing_state(&pool, &other_work_page).await.0);
    assert!(!read_missing_state(&pool, &anilist_work_page).await.0);

    record_found(&pool, &character_page, Utc::now()).await;
    assert_eq!(
        read_open_request_ids(&pool).await,
        [other_work_id, anilist_work_id, anilist_character_id]
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn record_page_observation_concurrent_not_found_answers_open_one_request(pool: PgPool) {
    for attempt in 1..=10 {
        let page_key = build_mal_page_key(EntityType::Anime, &attempt.to_string());
        record_not_found(&pool, &page_key, Utc::now() - Duration::days(10)).await;

        tokio::join!(
            record_not_found(&pool, &page_key, Utc::now() - Duration::days(8)),
            record_not_found(&pool, &page_key, Utc::now() - Duration::days(7)),
            record_not_found(&pool, &page_key, Utc::now() - Duration::days(6))
        );

        assert_eq!(
            read_open_request_ids(&pool).await.len(),
            1,
            "attempt {attempt}"
        );
        record_found(&pool, &page_key, Utc::now()).await;
        assert_eq!(read_open_request_ids(&pool).await, Vec::<i64>::new());
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_concurrent_with_save_never_deadlocks(pool: PgPool) {
    for attempt in 1..=10 {
        let anime_id = insert_unmerged_anime(&pool).await;
        let address = attempt.to_string();
        link_mal_anime_pages(&pool, anime_id, &[&address]).await;
        let page_key = build_mal_page_key(EntityType::Anime, &address);
        let approval_request_id = open_dead_page_request(&pool, &page_key).await;
        let approval = build_decision(approval_request_id, ApprovalDecision::Approved);
        let mut anime_save = build_anime_save(anime_id, 1, "1:saved", Vec::new());
        anime_save.page_sources = vec![build_mal_page_source(
            EntityType::Anime,
            &address,
            "https://myanimelist.net/anime/21",
        )];

        let (decide_outcome, save_outcome) = tokio::join!(
            decide_approval(&pool, &approval),
            save_anime(&pool, &anime_save, &TestEventEncoder)
        );

        assert_eq!(
            decide_outcome.expect("approve the request").entity_ids,
            vec![anime_id]
        );
        assert!(
            save_outcome
                .as_ref()
                .err()
                .is_none_or(Error::is_version_conflict),
            "attempt {attempt}: {save_outcome:?}"
        );
        assert!(
            read_merge_state(&pool, EntityType::Anime, anime_id).await.1,
            "attempt {attempt}: the merge request outlives a save made before it"
        );
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_concurrent_with_page_move_requests_merge_of_one_owner(pool: PgPool) {
    for attempt in 1..=10 {
        let source_anime_id = insert_unmerged_anime(&pool).await;
        let target_anime_id = insert_unmerged_anime(&pool).await;
        let address = attempt.to_string();
        link_mal_anime_pages(&pool, source_anime_id, &[&address]).await;
        let page_key = build_mal_page_key(EntityType::Anime, &address);
        let approval_request_id = open_dead_page_request(&pool, &page_key).await;
        let approval = build_decision(approval_request_id, ApprovalDecision::Approved);
        let page_moves = [build_page_move(&page_key, source_anime_id, target_anime_id)];

        let (decide_outcome, move_outcome) = tokio::join!(
            decide_approval(&pool, &approval),
            relink_pages(&pool, &page_moves, &[], &[], None, &TestEventEncoder)
        );

        move_outcome.expect("move the page");
        let merged_again = decide_outcome.expect("approve the request").entity_ids;
        assert!(
            merged_again == [source_anime_id] || merged_again == [target_anime_id],
            "attempt {attempt}: {merged_again:?}"
        );
        assert!(read_missing_state(&pool, &page_key).await.0);
    }
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_concurrent_decisions_apply_once(pool: PgPool) {
    let anime_id = insert_unmerged_anime(&pool).await;
    link_mal_anime_pages(&pool, anime_id, &["21"]).await;
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;
    let approval = build_decision(approval_request_id, ApprovalDecision::Approved);

    let (first_outcome, second_outcome) = tokio::join!(
        decide_approval(&pool, &approval),
        decide_approval(&pool, &approval)
    );

    let refusals: Vec<Error> = [first_outcome, second_outcome]
        .into_iter()
        .filter_map(Result::err)
        .collect();
    assert_eq!(refusals.len(), 1);
    assert!(refusals.iter().all(Error::is_precondition_failed));
    assert_eq!(
        read_merge_state(&pool, EntityType::Anime, anime_id).await,
        (2, true)
    );
}

#[sqlx::test(migrations = "./migrations")]
async fn decide_approval_concurrent_with_successful_fetch_leaves_page_alive(pool: PgPool) {
    for attempt in 1..=10 {
        let page_key = build_mal_page_key(EntityType::Anime, &attempt.to_string());
        let approval_request_id = open_dead_page_request(&pool, &page_key).await;
        let approval = build_decision(approval_request_id, ApprovalDecision::Approved);

        let (decide_outcome, ()) = tokio::join!(
            decide_approval(&pool, &approval),
            record_found(&pool, &page_key, Utc::now())
        );

        let expected_status = match decide_outcome {
            Ok(_) => "approved",
            Err(err) => {
                assert!(err.is_precondition_failed(), "attempt {attempt}: {err}");
                "rejected"
            }
        };
        assert_eq!(
            read_request_status(&pool, approval_request_id).await,
            expected_status
        );
        assert_eq!(read_missing_state(&pool, &page_key).await, (false, None, 0));
    }
}

#[sqlx::test(migrations = "./migrations")]
#[traced_test]
async fn decide_approval_logs_decided_event_without_decided_by(pool: PgPool) {
    let page_key = build_mal_page_key(EntityType::Anime, "21");
    let approval_request_id = open_dead_page_request(&pool, &page_key).await;

    decide_approval(
        &pool,
        &build_decision(approval_request_id, ApprovalDecision::Rejected),
    )
    .await
    .expect("reject the request");

    logs_assert(|log_lines: &[&str]| {
        log_lines
            .iter()
            .find(|log_line| {
                log_line.contains("approval.decision=\"rejected\"")
                    && log_line.contains("page.address=21")
                    && !log_line.contains("reviewer")
            })
            .map(|_| ())
            .ok_or_else(|| "no decided line for mal page 21".to_owned())
    });
}
