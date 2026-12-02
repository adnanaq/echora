//! Work creation, provider page lookups, page relinking, and version-checked soft deletion.
//!
//! Every write in this module obeys the crate's global lock order so concurrent merges,
//! page observations, and link changes cannot deadlock:
//!
//! 1. Exclusive advisory locks on every touched anime page in sorted `(provider, address)` order.
//! 2. Entity row locks in ascending UUID order (`anime`, then `character`).
//! 3. Pairwise `graph_edge` advisory locks in ascending 64-bit hash order.

// Rust guideline compliant 2026-10-09

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use chrono::{DateTime, Utc};
use echora_domain::{EntityType, PageKey, Provider};
use event_bus::{CatalogueChange, catalogue_subject};
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;
use uuid::Uuid;

use crate::anime_relations::{lock_anime_pages_exclusive, read_graph_neighbor_anime_ids};
use crate::character::notify_characters_naming_anime_pages;
use crate::graph_projection::recompute_anime_pair_graph_edges;
use crate::outbox::insert_catalogue_outbox_event;
use crate::{Error, begin_read_snapshot, read_transaction_time};

/// One link between a provider page and an undeleted entity, returned by [`find_entities_by_pages`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageOwnerRecord {
    /// Provider page key linked to the entity.
    pub page_key: PageKey,
    /// UUID of the undeleted entity holding the page.
    pub entity_id: Uuid,
    /// Whether the page is linked as a partial source (`anime_partial_source`).
    pub is_partial_source: bool,
    /// Current optimistic-locking version of the entity.
    pub version: i64,
}

/// Caller-assigned work ID and initial page links passed to [`create_anime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewAnimeInput {
    /// Caller-assigned `UUIDv7` for the new work.
    pub anime_id: Uuid,
    /// Source pages merged into this work (`anime_source`).
    pub source_pages: Vec<PageKey>,
    /// Partial-source pages linked for reference (`anime_partial_source`).
    pub partial_source_pages: Vec<PageKey>,
}

/// One page link or move between works passed to [`relink_pages`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageMoveInput {
    /// Provider page key to link or move (must have [`EntityType::Anime`]).
    pub page_key: PageKey,
    /// Owning work to move the page from, or `None` when linking an unowned page.
    pub from_anime_id: Option<Uuid>,
    /// Destination work receiving the page link.
    pub to_anime_id: Uuid,
    /// Whether the destination link belongs in `anime_partial_source` instead of `anime_source`.
    pub is_partial_source: bool,
}

/// Result returned by [`delete_anime`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeleteAnimeOutcome {
    /// Whether this call performed the deletion (`false` on an idempotent retry).
    pub has_changed: bool,
    /// Work version after the deletion.
    pub version: i64,
}

/// Previous and next `anime_source` owners for a single page whose ownership changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SourceOwnerChange {
    previous_owner_id: Option<Uuid>,
    next_owner_id: Option<Uuid>,
}

/// Map from `(provider, address)` to its `anime_source` owner transition.
type SourceOwnerChanges<'a> = BTreeMap<(&'a str, &'a str), SourceOwnerChange>;

/// Validated, deduplicated representation of one new work to insert in [`create_anime`].
struct ValidatedNewWork<'a> {
    anime_id: Uuid,
    source_pages: Vec<&'a PageKey>,
    partial_source_pages: Vec<&'a PageKey>,
}

/// Planned database mutations computed from a batch of [`PageMoveInput`] values.
#[derive(Default)]
struct RelinkMutationPlan<'a> {
    removed_source_pages: Vec<(&'a str, &'a str)>,
    added_source_links: Vec<(Uuid, &'a str, &'a str)>,
    removed_partial_links: Vec<(Uuid, &'a str, &'a str)>,
    added_partial_links: Vec<(Uuid, &'a str, &'a str)>,
    affected_anime_ids: BTreeSet<Uuid>,
    source_owner_changes: SourceOwnerChanges<'a>,
}

/// Locked row fields read before soft-deleting a work.
struct LockedAnimeRow {
    id: Uuid,
    version: i64,
    deleted_at: Option<DateTime<Utc>>,
    merged_into_anime_id: Option<Uuid>,
}

/// Finds which of `page_keys` already belong to undeleted entities, with each entity's version.
///
/// Looks up anime source and partial-source links as well as episode and character source links
/// in one read-only snapshot query. Pages with no undeleted owner are omitted. A page linked as
/// a source of one work and a partial source of others appears once per owning entity.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::find_entities_by_pages;
/// # async fn example(pool: &PgPool) -> Result<(), postgres_db::Error> {
/// let mal_page = PageKey::new(Provider::Mal, EntityType::Anime, "21")?;
/// let page_owners = find_entities_by_pages(pool, &[mal_page]).await?;
/// for page_owner in page_owners {
///     assert!(page_owner.version >= 1);
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a database error when the snapshot transaction or lookup query fails, or an
/// invalid-argument error if a stored page key fails domain validation.
pub async fn find_entities_by_pages(
    pool: &PgPool,
    page_keys: &[PageKey],
) -> Result<Vec<PageOwnerRecord>, Error> {
    if page_keys.is_empty() {
        return Ok(Vec::new());
    }

    let unique_page_keys: BTreeSet<&PageKey> = page_keys.iter().collect();
    let mut provider_names = Vec::with_capacity(unique_page_keys.len());
    let mut entity_types = Vec::with_capacity(unique_page_keys.len());
    let mut page_addresses = Vec::with_capacity(unique_page_keys.len());
    for page_key in unique_page_keys {
        provider_names.push(page_key.provider().as_str());
        entity_types.push(page_key.entity_type().as_str());
        page_addresses.push(page_key.address().as_str());
    }

    let mut transaction = begin_read_snapshot(pool).await?;
    let page_owners = query_page_owner_records(
        &mut transaction,
        &provider_names,
        &entity_types,
        &page_addresses,
    )
    .await?;
    transaction.commit().await?;
    Ok(page_owners)
}

/// Runs the batched `UNION ALL` ownership lookup across anime, episode, and character links.
async fn query_page_owner_records(
    transaction: &mut Transaction<'_, Postgres>,
    provider_names: &[&str],
    entity_types: &[&str],
    page_addresses: &[&str],
) -> Result<Vec<PageOwnerRecord>, Error> {
    let owner_rows = sqlx::query!(
        r#"
        WITH requested_pages AS (
            SELECT provider, entity_type, address
            FROM UNNEST($1::text[], $2::text[], $3::text[])
                 AS requested(provider, entity_type, address)
        ),
        matched_owners AS (
            SELECT
                link.provider, link.entity_type, link.address,
                link.anime_id AS entity_id, false AS is_partial_source, work.version
            FROM anime_source link
            JOIN requested_pages requested
              ON requested.provider = link.provider
             AND requested.entity_type = link.entity_type
             AND requested.address = link.address
            JOIN anime work ON work.id = link.anime_id AND work.deleted_at IS NULL
            UNION ALL
            SELECT
                link.provider, link.entity_type, link.address,
                link.anime_id AS entity_id, true AS is_partial_source, work.version
            FROM anime_partial_source link
            JOIN requested_pages requested
              ON requested.provider = link.provider
             AND requested.entity_type = link.entity_type
             AND requested.address = link.address
            JOIN anime work ON work.id = link.anime_id AND work.deleted_at IS NULL
            UNION ALL
            SELECT
                link.provider, link.entity_type, link.address,
                link.episode_id AS entity_id, false AS is_partial_source, episode.version
            FROM episode_source link
            JOIN requested_pages requested
              ON requested.provider = link.provider
             AND requested.entity_type = link.entity_type
             AND requested.address = link.address
            JOIN episode ON episode.id = link.episode_id AND episode.deleted_at IS NULL
            JOIN anime work ON work.id = episode.anime_id AND work.deleted_at IS NULL
            UNION ALL
            SELECT
                link.provider, link.entity_type, link.address,
                link.character_id AS entity_id, false AS is_partial_source, character.version
            FROM character_source link
            JOIN requested_pages requested
              ON requested.provider = link.provider
             AND requested.entity_type = link.entity_type
             AND requested.address = link.address
            JOIN character ON character.id = link.character_id AND character.deleted_at IS NULL
        )
        SELECT
            provider AS "provider!: Provider",
            entity_type AS "entity_type!: EntityType",
            address AS "address!",
            entity_id AS "entity_id!",
            is_partial_source AS "is_partial_source!",
            version AS "version!"
        FROM matched_owners
        ORDER BY provider, entity_type, address, is_partial_source, entity_id
        "#,
        provider_names as &[&str],
        entity_types as &[&str],
        page_addresses as &[&str],
    )
    .fetch_all(&mut **transaction)
    .await?;

    let mut page_owners = Vec::with_capacity(owner_rows.len());
    for owner_row in owner_rows {
        let page_key = PageKey::new(owner_row.provider, owner_row.entity_type, owner_row.address)?;
        page_owners.push(PageOwnerRecord {
            page_key,
            entity_id: owner_row.entity_id,
            is_partial_source: owner_row.is_partial_source,
            version: owner_row.version,
        });
    }
    Ok(page_owners)
}

/// Creates unmerged works with caller-assigned IDs and initial page links in one transaction.
///
/// Works whose `anime_id` already exists in `anime` are skipped and omitted from the returned
/// list, making retried calls idempotent. Newly created works start at `version = 1` with
/// `merged_at = NULL` and `merge_requested_at = now()`, and unfetched pages are inserted into
/// `provider_page`. In the same transaction, existing works whose relations target a newly linked
/// source page and characters whose appearances name it have their versions, graph edges, and
/// outbox events updated.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::{NewAnimeInput, create_anime};
/// # async fn example(pool: &PgPool) -> Result<(), postgres_db::Error> {
/// let new_work = NewAnimeInput {
///     anime_id: Uuid::now_v7(),
///     source_pages: vec![PageKey::new(Provider::Mal, EntityType::Anime, "21")?],
///     partial_source_pages: Vec::new(),
/// };
/// let created_ids = create_anime(pool, &[new_work.clone()], None).await?;
/// assert_eq!(created_ids, vec![new_work.anime_id]);
///
/// // Retrying the same creation skips already-created works.
/// let retried_ids = create_anime(pool, &[new_work], None).await?;
/// assert!(retried_ids.is_empty());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] for non-anime page keys, duplicate work IDs, duplicate
/// source providers on one work, or two works claiming the same source page in one request;
/// [`Error::is_precondition_failed`] if a source page already belongs to another stored work; or
/// a database error when any query fails.
pub async fn create_anime(
    pool: &PgPool,
    new_works: &[NewAnimeInput],
    traceparent: Option<&str>,
) -> Result<Vec<Uuid>, Error> {
    if new_works.is_empty() {
        return Ok(Vec::new());
    }

    let validated_works = validate_new_works(new_works)?;
    let mut transaction = pool.begin().await?;
    let transaction_time = read_transaction_time(&mut transaction).await?;

    let all_pages = collect_new_work_pages(&validated_works);
    lock_anime_pages_exclusive(&mut transaction, &all_pages).await?;

    let sorted_anime_ids: Vec<Uuid> = validated_works
        .iter()
        .map(|validated_work| validated_work.anime_id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let inserted_anime_ids: Vec<Uuid> = sqlx::query_scalar!(
        "INSERT INTO anime (id, merge_requested_at, created_at, updated_at)
         SELECT anime_id, $2, $2, $2
         FROM UNNEST($1::uuid[]) AS entry(anime_id)
         ON CONFLICT (id) DO NOTHING
         RETURNING id",
        &sorted_anime_ids,
        transaction_time,
    )
    .fetch_all(&mut *transaction)
    .await?;

    if inserted_anime_ids.is_empty() {
        transaction.commit().await?;
        return Ok(Vec::new());
    }

    let inserted_id_set: HashSet<Uuid> = inserted_anime_ids.into_iter().collect();
    let created_works: Vec<&ValidatedNewWork<'_>> = validated_works
        .iter()
        .filter(|validated_work| inserted_id_set.contains(&validated_work.anime_id))
        .collect();

    let created_pages = collect_created_work_pages(&created_works);
    ensure_anime_provider_pages(&mut transaction, &created_pages).await?;

    let source_owner_changes = insert_created_work_links(&mut transaction, &created_works).await?;
    propagate_source_owner_changes(
        &mut transaction,
        &source_owner_changes,
        &BTreeSet::new(),
        transaction_time,
        traceparent,
    )
    .await?;

    transaction.commit().await?;

    let created_anime_ids: Vec<Uuid> = created_works
        .iter()
        .map(|created_work| created_work.anime_id)
        .collect();
    tracing::event!(
        name: "postgres_db.anime.created",
        Level::INFO,
        anime.created_count = created_anime_ids.len(),
        "created {{anime.created_count}} unmerged works",
    );
    Ok(created_anime_ids)
}

/// Links or moves provider pages between works and returns the work IDs needing a fresh merge.
///
/// Each move runs inside one transaction:
/// - Source pages write to `anime_source` (at most one work per page, one page per provider);
///   partial-source pages write to `anime_partial_source` (any number of works per page).
/// - Linking a page that the destination work already holds as a partial source promotes it to
///   `anime_source` in the same transaction.
/// - Moving a source page updates both gaining and losing works' versions and `merge_requested_at`,
///   recomputes `graph_edge` rows for every touched anime pair, updates every work whose relation
///   target changed, and updates every character naming the page.
/// - Repeated calls whose destination work already holds the page in the requested role are
///   idempotent no-ops.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::{PageMoveInput, relink_pages};
/// # async fn example(pool: &PgPool, from_id: Uuid, to_id: Uuid) -> Result<(), postgres_db::Error> {
/// let page_move = PageMoveInput {
///     page_key: PageKey::new(Provider::Mal, EntityType::Anime, "21")?,
///     from_anime_id: Some(from_id),
///     to_anime_id: to_id,
///     is_partial_source: false,
/// };
/// let affected_ids = relink_pages(pool, &[page_move], None).await?;
/// assert!(affected_ids.contains(&from_id));
/// assert!(affected_ids.contains(&to_id));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] for non-anime page keys or conflicting moves in the same
/// batch; [`Error::is_not_found`] when a referenced work does not exist;
/// [`Error::is_precondition_failed`] or [`Error::is_unique_violation`] when stored ownership or
/// per-provider uniqueness conflicts with a move; or a database error when any query fails.
pub async fn relink_pages(
    pool: &PgPool,
    page_moves: &[PageMoveInput],
    traceparent: Option<&str>,
) -> Result<Vec<Uuid>, Error> {
    if page_moves.is_empty() {
        return Ok(Vec::new());
    }

    validate_page_moves(page_moves)?;

    let mut transaction = pool.begin().await?;
    let transaction_time = read_transaction_time(&mut transaction).await?;

    let touched_pages: BTreeSet<(&str, &str)> = page_moves
        .iter()
        .map(|page_move| {
            (
                page_move.page_key.provider().as_str(),
                page_move.page_key.address().as_str(),
            )
        })
        .collect();
    lock_anime_pages_exclusive(&mut transaction, &touched_pages).await?;

    let referenced_anime_ids = collect_move_anime_ids(page_moves);
    lock_active_anime_rows(&mut transaction, &referenced_anime_ids).await?;

    ensure_anime_provider_pages(&mut transaction, &touched_pages).await?;

    let current_source_owners =
        read_current_source_owners(&mut transaction, &touched_pages).await?;
    let current_partial_links =
        read_current_partial_links(&mut transaction, &touched_pages).await?;

    let mutation_plan =
        build_relink_mutation_plan(page_moves, &current_source_owners, &current_partial_links)?;

    if mutation_plan.affected_anime_ids.is_empty() {
        transaction.commit().await?;
        return Ok(Vec::new());
    }

    delete_relinked_rows(&mut transaction, &mutation_plan).await?;
    insert_relinked_rows(&mut transaction, &mutation_plan).await?;
    propagate_source_owner_changes(
        &mut transaction,
        &mutation_plan.source_owner_changes,
        &mutation_plan.affected_anime_ids,
        transaction_time,
        traceparent,
    )
    .await?;

    transaction.commit().await?;

    let affected_anime_ids: Vec<Uuid> = mutation_plan.affected_anime_ids.into_iter().collect();
    tracing::event!(
        name: "postgres_db.anime.pages_relinked",
        Level::INFO,
        anime.affected_count = affected_anime_ids.len(),
        "relinked pages affecting {{anime.affected_count}} works",
    );
    Ok(affected_anime_ids)
}

/// Soft-deletes a work when `expected_version` matches, cleans its links and graph edges, and emits `anime.deleted`.
///
/// In the same transaction, removes the work's `anime_source` and `anime_partial_source` links so
/// a surviving work can claim them, deletes its own `anime_related_anime` and claim rows, removes
/// every `graph_edge` row from or to it, and updates every other work whose relations or character
/// whose appearances named its source pages.
///
/// Retrying a delete whose response was lost (matching `merged_into_anime_id` and
/// `stored_version == expected_version + 1`) returns `Ok(DeleteAnimeOutcome { has_changed: false, version })`
/// without writing a duplicate outbox event.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::{DeleteAnimeOutcome, delete_anime};
/// # async fn example(pool: &PgPool, removed_id: Uuid, survivor_id: Uuid) -> Result<(), postgres_db::Error> {
/// let first_delete = delete_anime(pool, removed_id, 1, Some(survivor_id), None).await?;
/// assert_eq!(first_delete, DeleteAnimeOutcome { has_changed: true, version: 2 });
///
/// // Retrying the exact same delete is an idempotent no-op.
/// let retried_delete = delete_anime(pool, removed_id, 1, Some(survivor_id), None).await?;
/// assert_eq!(retried_delete, DeleteAnimeOutcome { has_changed: false, version: 2 });
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] when `merged_into_anime_id` equals `anime_id`, does not
/// exist, or is already deleted; [`Error::is_not_found`] when `anime_id` does not exist;
/// [`Error::is_version_conflict`] when `expected_version` does not match;
/// [`Error::is_precondition_failed`] when `anime_id` was already deleted with a different
/// `merged_into_anime_id`; or a database error when any query fails.
pub async fn delete_anime(
    pool: &PgPool,
    anime_id: Uuid,
    expected_version: i64,
    merged_into_anime_id: Option<Uuid>,
    traceparent: Option<&str>,
) -> Result<DeleteAnimeOutcome, Error> {
    if merged_into_anime_id == Some(anime_id) {
        return Err(Error::invalid_argument(format!(
            "anime {anime_id} cannot be merged into itself"
        )));
    }

    let mut transaction = pool.begin().await?;

    // Lock the work's source pages before locking the anime row to preserve global lock order.
    let owned_source_pages = read_anime_source_pages(&mut transaction, anime_id).await?;
    let owned_page_refs: BTreeSet<(&str, &str)> = owned_source_pages
        .iter()
        .map(|(provider_name, page_address)| (provider_name.as_str(), page_address.as_str()))
        .collect();
    lock_anime_pages_exclusive(&mut transaction, &owned_page_refs).await?;

    let locked_by_id =
        lock_anime_for_delete(&mut transaction, anime_id, merged_into_anime_id).await?;
    let Some(next_version) = validate_delete_state(
        &locked_by_id,
        anime_id,
        expected_version,
        merged_into_anime_id,
    )?
    else {
        let existing_version = locked_by_id[&anime_id].version;
        transaction.commit().await?;
        return Ok(DeleteAnimeOutcome {
            has_changed: false,
            version: existing_version,
        });
    };

    let transaction_time = read_transaction_time(&mut transaction).await?;
    execute_anime_soft_delete(
        &mut transaction,
        anime_id,
        merged_into_anime_id,
        next_version,
        &owned_page_refs,
        transaction_time,
        traceparent,
    )
    .await?;

    transaction.commit().await?;

    tracing::event!(
        name: "postgres_db.anime.deleted",
        Level::INFO,
        anime.id = %anime_id,
        anime.version = next_version,
        "deleted anime {{anime.id}} at version {{anime.version}}",
    );

    Ok(DeleteAnimeOutcome {
        has_changed: true,
        version: next_version,
    })
}

/// Locks `anime_id` (and optional `merged_into_anime_id`) in ascending ID order `FOR UPDATE`.
async fn lock_anime_for_delete(
    transaction: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    merged_into_anime_id: Option<Uuid>,
) -> Result<HashMap<Uuid, LockedAnimeRow>, Error> {
    let mut ids_to_lock = BTreeSet::from([anime_id]);
    if let Some(target_id) = merged_into_anime_id {
        ids_to_lock.insert(target_id);
    }
    let ordered_lock_ids: Vec<Uuid> = ids_to_lock.into_iter().collect();
    let locked_rows = sqlx::query_as!(
        LockedAnimeRow,
        r#"
        SELECT id, version, deleted_at, merged_into_anime_id
        FROM anime
        WHERE id = ANY($1)
        ORDER BY id
        FOR UPDATE
        "#,
        &ordered_lock_ids,
    )
    .fetch_all(&mut **transaction)
    .await?;

    Ok(locked_rows
        .into_iter()
        .map(|anime_row| (anime_row.id, anime_row))
        .collect())
}

/// Checks whether `anime_id` can be deleted, returning `Ok(Some(next_version))` or `Ok(None)` on retry.
fn validate_delete_state(
    locked_by_id: &HashMap<Uuid, LockedAnimeRow>,
    anime_id: Uuid,
    expected_version: i64,
    merged_into_anime_id: Option<Uuid>,
) -> Result<Option<i64>, Error> {
    let Some(target_row) = locked_by_id.get(&anime_id) else {
        return Err(Error::not_found_with_message(format!(
            "anime {anime_id} not found"
        )));
    };

    if target_row.deleted_at.is_some() {
        if target_row.merged_into_anime_id != merged_into_anime_id {
            return Err(Error::precondition_failed(format!(
                "anime {anime_id} is already deleted with merged_into_anime_id {:?}, cannot delete with {:?}",
                target_row.merged_into_anime_id, merged_into_anime_id
            )));
        }
        if target_row.version == expected_version.saturating_add(1) {
            return Ok(None);
        }
        return Err(Error::version_conflict(format!(
            "anime {anime_id} is already deleted at version {}, expected version {expected_version}",
            target_row.version
        )));
    }

    if target_row.version != expected_version {
        return Err(Error::version_conflict(format!(
            "version conflict for anime {anime_id}: expected version {expected_version}, stored version {}",
            target_row.version
        )));
    }

    if let Some(survivor_id) = merged_into_anime_id {
        let Some(survivor_row) = locked_by_id.get(&survivor_id) else {
            return Err(Error::invalid_argument(format!(
                "merged_into_anime_id {survivor_id} does not exist"
            )));
        };
        if survivor_row.deleted_at.is_some() {
            return Err(Error::invalid_argument(format!(
                "merged_into_anime_id {survivor_id} is already deleted"
            )));
        }
    }

    Ok(Some(target_row.version + 1))
}

/// Applies the soft-delete mutations, removes links and edges, notifies dependents, and emits `anime.deleted`.
async fn execute_anime_soft_delete(
    transaction: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    merged_into_anime_id: Option<Uuid>,
    next_version: i64,
    owned_page_refs: &BTreeSet<(&str, &str)>,
    transaction_time: DateTime<Utc>,
    traceparent: Option<&str>,
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        UPDATE anime
        SET deleted_at = $2,
            merged_into_anime_id = $3,
            version = $4,
            merge_requested_at = NULL,
            updated_at = $2
        WHERE id = $1
        "#,
        anime_id,
        transaction_time,
        merged_into_anime_id,
        next_version,
    )
    .execute(&mut **transaction)
    .await?;

    let existing_graph_neighbors = read_graph_neighbor_anime_ids(transaction, anime_id).await?;

    sqlx::query!("DELETE FROM anime_source WHERE anime_id = $1", anime_id)
        .execute(&mut **transaction)
        .await?;
    sqlx::query!(
        "DELETE FROM anime_partial_source WHERE anime_id = $1",
        anime_id
    )
    .execute(&mut **transaction)
    .await?;
    sqlx::query!(
        "DELETE FROM anime_related_anime WHERE from_anime_id = $1",
        anime_id
    )
    .execute(&mut **transaction)
    .await?;
    sqlx::query!(
        "DELETE FROM anime_related_anime_claim WHERE from_anime_id = $1",
        anime_id
    )
    .execute(&mut **transaction)
    .await?;

    let source_owner_changes: SourceOwnerChanges<'_> = owned_page_refs
        .iter()
        .map(|&page_pair| {
            (
                page_pair,
                SourceOwnerChange {
                    previous_owner_id: Some(anime_id),
                    next_owner_id: None,
                },
            )
        })
        .collect();
    let mut affected_pairs: BTreeSet<(Uuid, Uuid)> = existing_graph_neighbors
        .into_iter()
        .map(|neighbor_id| (anime_id, neighbor_id))
        .collect();
    let relating_pairs = propagate_source_owner_changes_with_extra_pairs(
        transaction,
        &source_owner_changes,
        &BTreeSet::new(),
        &mut affected_pairs,
        transaction_time,
        traceparent,
    )
    .await?;
    if !relating_pairs.is_empty() {
        recompute_anime_pair_graph_edges(transaction, relating_pairs).await?;
    }

    sqlx::query!(
        "DELETE FROM graph_edge WHERE from_id = $1 OR to_id = $1",
        anime_id
    )
    .execute(&mut **transaction)
    .await?;

    insert_catalogue_outbox_event(
        transaction,
        catalogue_subject(EntityType::Anime, CatalogueChange::Deleted),
        anime_id,
        next_version,
        None,
        transaction_time,
        traceparent,
    )
    .await
}

/// Validates a batch of new works before opening a transaction.
///
/// Rejects non-anime page keys, duplicate work IDs, duplicate source providers within a work,
/// and source pages claimed by multiple works in the same batch. A page listed as both a source
/// and partial source on the same work is kept only as a source.
fn validate_new_works(new_works: &[NewAnimeInput]) -> Result<Vec<ValidatedNewWork<'_>>, Error> {
    let mut seen_anime_ids = HashSet::with_capacity(new_works.len());
    let mut claimed_source_pages: HashMap<&PageKey, Uuid> = HashMap::new();
    let mut validated_works = Vec::with_capacity(new_works.len());

    for new_work in new_works {
        if !seen_anime_ids.insert(new_work.anime_id) {
            return Err(Error::invalid_argument(format!(
                "duplicate anime_id {} in create_anime request",
                new_work.anime_id
            )));
        }

        let mut source_by_provider: HashMap<Provider, &PageKey> =
            HashMap::with_capacity(new_work.source_pages.len());
        let mut deduplicated_sources: BTreeSet<&PageKey> = BTreeSet::new();
        for source_page in &new_work.source_pages {
            if source_page.entity_type() != EntityType::Anime {
                return Err(Error::invalid_argument(format!(
                    "source page {source_page} for anime {} must have EntityType::Anime",
                    new_work.anime_id
                )));
            }
            if let Some(&existing_for_provider) = source_by_provider.get(&source_page.provider())
                && existing_for_provider != source_page
            {
                return Err(Error::invalid_argument(format!(
                    "anime {} lists multiple source pages for provider {}: {} and {}",
                    new_work.anime_id,
                    source_page.provider(),
                    existing_for_provider,
                    source_page
                )));
            }
            source_by_provider.insert(source_page.provider(), source_page);

            if let Some(&other_anime_id) = claimed_source_pages.get(source_page)
                && other_anime_id != new_work.anime_id
            {
                return Err(Error::invalid_argument(format!(
                    "source page {source_page} is claimed by both anime {other_anime_id} and {}",
                    new_work.anime_id
                )));
            }
            claimed_source_pages.insert(source_page, new_work.anime_id);
            deduplicated_sources.insert(source_page);
        }

        let mut deduplicated_partials: BTreeSet<&PageKey> = BTreeSet::new();
        for partial_page in &new_work.partial_source_pages {
            if partial_page.entity_type() != EntityType::Anime {
                return Err(Error::invalid_argument(format!(
                    "partial source page {partial_page} for anime {} must have EntityType::Anime",
                    new_work.anime_id
                )));
            }
            if !deduplicated_sources.contains(partial_page) {
                deduplicated_partials.insert(partial_page);
            }
        }

        validated_works.push(ValidatedNewWork {
            anime_id: new_work.anime_id,
            source_pages: deduplicated_sources.into_iter().collect(),
            partial_source_pages: deduplicated_partials.into_iter().collect(),
        });
    }

    Ok(validated_works)
}

/// Validates a batch of page moves before opening a transaction.
fn validate_page_moves(page_moves: &[PageMoveInput]) -> Result<(), Error> {
    let mut source_move_targets: HashMap<&PageKey, Uuid> = HashMap::new();
    let mut partial_move_destinations: HashSet<(&PageKey, Uuid)> = HashSet::new();

    for page_move in page_moves {
        if page_move.page_key.entity_type() != EntityType::Anime {
            return Err(Error::invalid_argument(format!(
                "page move key {} must have EntityType::Anime",
                page_move.page_key
            )));
        }
        if page_move.is_partial_source {
            if !partial_move_destinations.insert((&page_move.page_key, page_move.to_anime_id)) {
                return Err(Error::invalid_argument(format!(
                    "duplicate partial-source move for page {} to anime {}",
                    page_move.page_key, page_move.to_anime_id
                )));
            }
        } else if let Some(previous_target) =
            source_move_targets.insert(&page_move.page_key, page_move.to_anime_id)
        {
            return Err(Error::invalid_argument(format!(
                "duplicate source move for page {} (targets {previous_target} and {})",
                page_move.page_key, page_move.to_anime_id
            )));
        }
    }

    for &(partial_page, destination_id) in &partial_move_destinations {
        if source_move_targets.get(partial_page) == Some(&destination_id) {
            return Err(Error::invalid_argument(format!(
                "page {partial_page} cannot be moved as both source and partial source of anime {destination_id}"
            )));
        }
    }

    Ok(())
}

/// Collects every `(provider, address)` referenced by `validated_works` in sorted order.
fn collect_new_work_pages<'a>(
    validated_works: &[ValidatedNewWork<'a>],
) -> BTreeSet<(&'a str, &'a str)> {
    validated_works
        .iter()
        .flat_map(|validated_work| {
            validated_work
                .source_pages
                .iter()
                .chain(&validated_work.partial_source_pages)
        })
        .map(|page_key| (page_key.provider().as_str(), page_key.address().as_str()))
        .collect()
}

/// Collects every `(provider, address)` referenced by the newly inserted works in sorted order.
fn collect_created_work_pages<'a>(
    created_works: &[&ValidatedNewWork<'a>],
) -> BTreeSet<(&'a str, &'a str)> {
    created_works
        .iter()
        .flat_map(|created_work| {
            created_work
                .source_pages
                .iter()
                .chain(&created_work.partial_source_pages)
        })
        .map(|page_key| (page_key.provider().as_str(), page_key.address().as_str()))
        .collect()
}

/// Collects every work UUID referenced by `page_moves` in sorted order.
fn collect_move_anime_ids(page_moves: &[PageMoveInput]) -> Vec<Uuid> {
    let mut anime_ids = BTreeSet::new();
    for page_move in page_moves {
        if let Some(from_id) = page_move.from_anime_id {
            anime_ids.insert(from_id);
        }
        anime_ids.insert(page_move.to_anime_id);
    }
    anime_ids.into_iter().collect()
}

/// Ensures every `(provider, address)` anime page exists in `provider_page`.
async fn ensure_anime_provider_pages(
    transaction: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(&str, &str)>,
) -> Result<(), Error> {
    if anime_pages.is_empty() {
        return Ok(());
    }
    let provider_names: Vec<&str> = anime_pages
        .iter()
        .map(|(provider_name, _)| *provider_name)
        .collect();
    let page_addresses: Vec<&str> = anime_pages
        .iter()
        .map(|(_, page_address)| *page_address)
        .collect();
    sqlx::query!(
        "INSERT INTO provider_page (provider, entity_type, address)
         SELECT provider_name, 'anime', page_address
         FROM UNNEST($1::text[], $2::text[]) AS entry(provider_name, page_address)
         ON CONFLICT (provider, entity_type, address) DO NOTHING",
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;
    Ok(())
}

/// Inserts `anime_source` and `anime_partial_source` links for newly created works.
async fn insert_created_work_links<'a>(
    transaction: &mut Transaction<'_, Postgres>,
    created_works: &[&ValidatedNewWork<'a>],
) -> Result<SourceOwnerChanges<'a>, Error> {
    let mut source_anime_ids = Vec::new();
    let mut source_providers: Vec<&'a str> = Vec::new();
    let mut source_addresses: Vec<&'a str> = Vec::new();
    let mut source_owner_changes: SourceOwnerChanges<'a> = BTreeMap::new();

    let mut partial_anime_ids = Vec::new();
    let mut partial_providers: Vec<&'a str> = Vec::new();
    let mut partial_addresses: Vec<&'a str> = Vec::new();

    for created_work in created_works {
        for source_page in &created_work.source_pages {
            let provider_name = source_page.provider().as_str();
            let page_address = source_page.address().as_str();
            source_anime_ids.push(created_work.anime_id);
            source_providers.push(provider_name);
            source_addresses.push(page_address);
            source_owner_changes.insert(
                (provider_name, page_address),
                SourceOwnerChange {
                    previous_owner_id: None,
                    next_owner_id: Some(created_work.anime_id),
                },
            );
        }
        for partial_page in &created_work.partial_source_pages {
            partial_anime_ids.push(created_work.anime_id);
            partial_providers.push(partial_page.provider().as_str());
            partial_addresses.push(partial_page.address().as_str());
        }
    }

    if !source_anime_ids.is_empty() {
        let existing_conflict = sqlx::query!(
            r#"
            SELECT existing.anime_id, existing.provider, existing.address
            FROM anime_source existing
            JOIN UNNEST($1::text[], $2::text[]) AS incoming(provider, address)
              ON existing.provider = incoming.provider
             AND existing.entity_type = 'anime'
             AND existing.address = incoming.address
            ORDER BY existing.provider, existing.address
            LIMIT 1
            "#,
            &source_providers as &[&str],
            &source_addresses as &[&str],
        )
        .fetch_optional(&mut **transaction)
        .await?;
        if let Some(conflict_row) = existing_conflict {
            return Err(Error::precondition_failed(format!(
                "source page {}:anime:{} is already owned by anime {}",
                conflict_row.provider, conflict_row.address, conflict_row.anime_id
            )));
        }

        sqlx::query!(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             SELECT anime_id, provider_name, 'anime', page_address
             FROM UNNEST($1::uuid[], $2::text[], $3::text[])
                  AS entry(anime_id, provider_name, page_address)",
            &source_anime_ids,
            &source_providers as &[&str],
            &source_addresses as &[&str],
        )
        .execute(&mut **transaction)
        .await?;
    }

    if !partial_anime_ids.is_empty() {
        sqlx::query!(
            "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
             SELECT anime_id, provider_name, 'anime', page_address
             FROM UNNEST($1::uuid[], $2::text[], $3::text[])
                  AS entry(anime_id, provider_name, page_address)
             ON CONFLICT (anime_id, provider, entity_type, address) DO NOTHING",
            &partial_anime_ids,
            &partial_providers as &[&str],
            &partial_addresses as &[&str],
        )
        .execute(&mut **transaction)
        .await?;
    }

    Ok(source_owner_changes)
}

/// Locks every work in `sorted_anime_ids` in ascending ID order and verifies each exists and is active.
async fn lock_active_anime_rows(
    transaction: &mut Transaction<'_, Postgres>,
    sorted_anime_ids: &[Uuid],
) -> Result<(), Error> {
    let locked_rows = sqlx::query!(
        "SELECT id, deleted_at
         FROM anime
         WHERE id = ANY($1)
         ORDER BY id
         FOR NO KEY UPDATE",
        sorted_anime_ids,
    )
    .fetch_all(&mut **transaction)
    .await?;

    let status_by_id: HashMap<Uuid, Option<DateTime<Utc>>> = locked_rows
        .into_iter()
        .map(|anime_row| (anime_row.id, anime_row.deleted_at))
        .collect();

    for &anime_id in sorted_anime_ids {
        match status_by_id.get(&anime_id) {
            None => {
                return Err(Error::not_found_with_message(format!(
                    "anime {anime_id} not found"
                )));
            }
            Some(Some(_)) => {
                return Err(Error::precondition_failed(format!(
                    "anime {anime_id} is already deleted"
                )));
            }
            Some(None) => {}
        }
    }
    Ok(())
}

/// Reads the current `anime_source` owner of each page in `anime_pages`.
async fn read_current_source_owners(
    transaction: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(&str, &str)>,
) -> Result<HashMap<(String, String), Uuid>, Error> {
    let provider_names: Vec<&str> = anime_pages
        .iter()
        .map(|(provider_name, _)| *provider_name)
        .collect();
    let page_addresses: Vec<&str> = anime_pages
        .iter()
        .map(|(_, page_address)| *page_address)
        .collect();
    let source_rows = sqlx::query!(
        "SELECT link.provider, link.address, link.anime_id
         FROM anime_source link
         JOIN UNNEST($1::text[], $2::text[]) AS target(provider, address)
           ON link.provider = target.provider
          AND link.entity_type = 'anime'
          AND link.address = target.address",
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .fetch_all(&mut **transaction)
    .await?;

    Ok(source_rows
        .into_iter()
        .map(|source_row| {
            (
                (source_row.provider, source_row.address),
                source_row.anime_id,
            )
        })
        .collect())
}

/// Reads all current `anime_partial_source` `(anime_id, provider, address)` links for `anime_pages`.
async fn read_current_partial_links(
    transaction: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(&str, &str)>,
) -> Result<HashSet<(Uuid, String, String)>, Error> {
    let provider_names: Vec<&str> = anime_pages
        .iter()
        .map(|(provider_name, _)| *provider_name)
        .collect();
    let page_addresses: Vec<&str> = anime_pages
        .iter()
        .map(|(_, page_address)| *page_address)
        .collect();
    let partial_rows = sqlx::query!(
        "SELECT link.anime_id, link.provider, link.address
         FROM anime_partial_source link
         JOIN UNNEST($1::text[], $2::text[]) AS target(provider, address)
           ON link.provider = target.provider
          AND link.entity_type = 'anime'
          AND link.address = target.address",
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .fetch_all(&mut **transaction)
    .await?;

    Ok(partial_rows
        .into_iter()
        .map(|partial_row| {
            (
                partial_row.anime_id,
                partial_row.provider,
                partial_row.address,
            )
        })
        .collect())
}

/// Computes the exact source and partial-source mutations for `page_moves`.
fn build_relink_mutation_plan<'a>(
    page_moves: &'a [PageMoveInput],
    current_source_owners: &HashMap<(String, String), Uuid>,
    current_partial_links: &HashSet<(Uuid, String, String)>,
) -> Result<RelinkMutationPlan<'a>, Error> {
    let mut mutation_plan = RelinkMutationPlan::default();
    let mut post_batch_source_owners: HashMap<(&'a str, &'a str), Option<Uuid>> = HashMap::new();

    plan_source_moves(
        page_moves,
        current_source_owners,
        current_partial_links,
        &mut mutation_plan,
        &mut post_batch_source_owners,
    )?;
    plan_partial_moves(
        page_moves,
        current_source_owners,
        current_partial_links,
        &mut mutation_plan,
        &mut post_batch_source_owners,
    )?;

    Ok(mutation_plan)
}

/// Plans every source-page link, move, or partial-to-source promotion in `page_moves`.
fn plan_source_moves<'a>(
    page_moves: &'a [PageMoveInput],
    current_source_owners: &HashMap<(String, String), Uuid>,
    current_partial_links: &HashSet<(Uuid, String, String)>,
    mutation_plan: &mut RelinkMutationPlan<'a>,
    post_batch_source_owners: &mut HashMap<(&'a str, &'a str), Option<Uuid>>,
) -> Result<(), Error> {
    for page_move in page_moves.iter().filter(|entry| !entry.is_partial_source) {
        let provider_name = page_move.page_key.provider().as_str();
        let page_address = page_move.page_key.address().as_str();
        let lookup_key = (provider_name.to_owned(), page_address.to_owned());
        let current_owner = current_source_owners.get(&lookup_key).copied();
        let destination_holds_partial = current_partial_links.contains(&(
            page_move.to_anime_id,
            provider_name.to_owned(),
            page_address.to_owned(),
        ));

        match current_owner {
            Some(owner_id) if owner_id == page_move.to_anime_id => {
                post_batch_source_owners.insert((provider_name, page_address), Some(owner_id));
                continue;
            }
            Some(actual_owner) => {
                if page_move.from_anime_id != Some(actual_owner) {
                    let expected_description = page_move.from_anime_id.map_or_else(
                        || "unowned".to_owned(),
                        |from_id| format!("anime {from_id}"),
                    );
                    return Err(Error::precondition_failed(format!(
                        "source page {} is owned by anime {actual_owner}, expected {expected_description}",
                        page_move.page_key
                    )));
                }
                mutation_plan
                    .removed_source_pages
                    .push((provider_name, page_address));
                mutation_plan.affected_anime_ids.insert(actual_owner);
            }
            None => {
                if let Some(from_id) = page_move.from_anime_id
                    && from_id != page_move.to_anime_id
                {
                    let source_holds_partial = current_partial_links.contains(&(
                        from_id,
                        provider_name.to_owned(),
                        page_address.to_owned(),
                    ));
                    if !source_holds_partial {
                        return Err(Error::precondition_failed(format!(
                            "page {} is not linked to anime {from_id}",
                            page_move.page_key
                        )));
                    }
                    mutation_plan.removed_partial_links.push((
                        from_id,
                        provider_name,
                        page_address,
                    ));
                    mutation_plan.affected_anime_ids.insert(from_id);
                }
            }
        }

        if destination_holds_partial {
            mutation_plan.removed_partial_links.push((
                page_move.to_anime_id,
                provider_name,
                page_address,
            ));
        }
        mutation_plan
            .added_source_links
            .push((page_move.to_anime_id, provider_name, page_address));
        mutation_plan
            .affected_anime_ids
            .insert(page_move.to_anime_id);
        mutation_plan.source_owner_changes.insert(
            (provider_name, page_address),
            SourceOwnerChange {
                previous_owner_id: current_owner,
                next_owner_id: Some(page_move.to_anime_id),
            },
        );
        post_batch_source_owners.insert((provider_name, page_address), Some(page_move.to_anime_id));
    }
    Ok(())
}

/// Plans every partial-source link, move, or source-to-partial demotion in `page_moves`.
fn plan_partial_moves<'a>(
    page_moves: &'a [PageMoveInput],
    current_source_owners: &HashMap<(String, String), Uuid>,
    current_partial_links: &HashSet<(Uuid, String, String)>,
    mutation_plan: &mut RelinkMutationPlan<'a>,
    post_batch_source_owners: &mut HashMap<(&'a str, &'a str), Option<Uuid>>,
) -> Result<(), Error> {
    for page_move in page_moves.iter().filter(|entry| entry.is_partial_source) {
        let provider_name = page_move.page_key.provider().as_str();
        let page_address = page_move.page_key.address().as_str();
        let lookup_key = (provider_name.to_owned(), page_address.to_owned());
        let current_owner = current_source_owners.get(&lookup_key).copied();
        let planned_owner = post_batch_source_owners
            .get(&(provider_name, page_address))
            .copied()
            .unwrap_or(current_owner);
        let destination_holds_partial = current_partial_links.contains(&(
            page_move.to_anime_id,
            provider_name.to_owned(),
            page_address.to_owned(),
        ));

        let is_demoting_source = page_move.from_anime_id.is_some()
            && page_move.from_anime_id == current_owner
            && !post_batch_source_owners.contains_key(&(provider_name, page_address));

        if is_demoting_source {
            let demoted_from_id = current_owner.unwrap_or(page_move.to_anime_id);
            mutation_plan
                .removed_source_pages
                .push((provider_name, page_address));
            mutation_plan.source_owner_changes.insert(
                (provider_name, page_address),
                SourceOwnerChange {
                    previous_owner_id: Some(demoted_from_id),
                    next_owner_id: None,
                },
            );
            post_batch_source_owners.insert((provider_name, page_address), None);
            mutation_plan.affected_anime_ids.insert(demoted_from_id);
            if !destination_holds_partial {
                mutation_plan.added_partial_links.push((
                    page_move.to_anime_id,
                    provider_name,
                    page_address,
                ));
                mutation_plan
                    .affected_anime_ids
                    .insert(page_move.to_anime_id);
            }
            continue;
        }

        if planned_owner == Some(page_move.to_anime_id) {
            return Err(Error::precondition_failed(format!(
                "page {} is already a source page of anime {} and cannot also be its partial source",
                page_move.page_key, page_move.to_anime_id
            )));
        }

        if let Some(from_id) = page_move.from_anime_id
            && from_id != page_move.to_anime_id
        {
            let source_holds_partial = current_partial_links.contains(&(
                from_id,
                provider_name.to_owned(),
                page_address.to_owned(),
            ));
            if source_holds_partial {
                mutation_plan
                    .removed_partial_links
                    .push((from_id, provider_name, page_address));
                mutation_plan.affected_anime_ids.insert(from_id);
            } else if destination_holds_partial {
                continue;
            } else {
                return Err(Error::precondition_failed(format!(
                    "partial-source page {} is not linked to anime {from_id}",
                    page_move.page_key
                )));
            }
        }

        if !destination_holds_partial {
            mutation_plan.added_partial_links.push((
                page_move.to_anime_id,
                provider_name,
                page_address,
            ));
            mutation_plan
                .affected_anime_ids
                .insert(page_move.to_anime_id);
        }
    }
    Ok(())
}

/// Deletes outgoing source and partial-source rows before inserts so same-provider swaps succeed.
async fn delete_relinked_rows(
    transaction: &mut Transaction<'_, Postgres>,
    mutation_plan: &RelinkMutationPlan<'_>,
) -> Result<(), Error> {
    if !mutation_plan.removed_source_pages.is_empty() {
        let provider_names: Vec<&str> = mutation_plan
            .removed_source_pages
            .iter()
            .map(|(provider_name, _)| *provider_name)
            .collect();
        let page_addresses: Vec<&str> = mutation_plan
            .removed_source_pages
            .iter()
            .map(|(_, page_address)| *page_address)
            .collect();
        sqlx::query!(
            "DELETE FROM anime_source link
             USING UNNEST($1::text[], $2::text[]) AS target(provider, address)
             WHERE link.provider = target.provider
               AND link.entity_type = 'anime'
               AND link.address = target.address",
            &provider_names as &[&str],
            &page_addresses as &[&str],
        )
        .execute(&mut **transaction)
        .await?;
    }

    if !mutation_plan.removed_partial_links.is_empty() {
        let anime_ids: Vec<Uuid> = mutation_plan
            .removed_partial_links
            .iter()
            .map(|(anime_id, _, _)| *anime_id)
            .collect();
        let provider_names: Vec<&str> = mutation_plan
            .removed_partial_links
            .iter()
            .map(|(_, provider_name, _)| *provider_name)
            .collect();
        let page_addresses: Vec<&str> = mutation_plan
            .removed_partial_links
            .iter()
            .map(|(_, _, page_address)| *page_address)
            .collect();
        sqlx::query!(
            "DELETE FROM anime_partial_source link
             USING UNNEST($1::uuid[], $2::text[], $3::text[])
                   AS target(anime_id, provider, address)
             WHERE link.anime_id = target.anime_id
               AND link.provider = target.provider
               AND link.entity_type = 'anime'
               AND link.address = target.address",
            &anime_ids,
            &provider_names as &[&str],
            &page_addresses as &[&str],
        )
        .execute(&mut **transaction)
        .await?;
    }

    Ok(())
}

/// Inserts incoming source and partial-source rows after outgoing deletes completed.
async fn insert_relinked_rows(
    transaction: &mut Transaction<'_, Postgres>,
    mutation_plan: &RelinkMutationPlan<'_>,
) -> Result<(), Error> {
    if !mutation_plan.added_source_links.is_empty() {
        let anime_ids: Vec<Uuid> = mutation_plan
            .added_source_links
            .iter()
            .map(|(anime_id, _, _)| *anime_id)
            .collect();
        let provider_names: Vec<&str> = mutation_plan
            .added_source_links
            .iter()
            .map(|(_, provider_name, _)| *provider_name)
            .collect();
        let page_addresses: Vec<&str> = mutation_plan
            .added_source_links
            .iter()
            .map(|(_, _, page_address)| *page_address)
            .collect();
        sqlx::query!(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             SELECT anime_id, provider_name, 'anime', page_address
             FROM UNNEST($1::uuid[], $2::text[], $3::text[])
                  AS entry(anime_id, provider_name, page_address)",
            &anime_ids,
            &provider_names as &[&str],
            &page_addresses as &[&str],
        )
        .execute(&mut **transaction)
        .await?;
    }

    if !mutation_plan.added_partial_links.is_empty() {
        let anime_ids: Vec<Uuid> = mutation_plan
            .added_partial_links
            .iter()
            .map(|(anime_id, _, _)| *anime_id)
            .collect();
        let provider_names: Vec<&str> = mutation_plan
            .added_partial_links
            .iter()
            .map(|(_, provider_name, _)| *provider_name)
            .collect();
        let page_addresses: Vec<&str> = mutation_plan
            .added_partial_links
            .iter()
            .map(|(_, _, page_address)| *page_address)
            .collect();
        sqlx::query!(
            "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
             SELECT anime_id, provider_name, 'anime', page_address
             FROM UNNEST($1::uuid[], $2::text[], $3::text[])
                  AS entry(anime_id, provider_name, page_address)
             ON CONFLICT (anime_id, provider, entity_type, address) DO NOTHING",
            &anime_ids,
            &provider_names as &[&str],
            &page_addresses as &[&str],
        )
        .execute(&mut **transaction)
        .await?;
    }

    Ok(())
}

/// Propagates source-page ownership changes to works, characters, outbox events, and `graph_edge`.
async fn propagate_source_owner_changes(
    transaction: &mut Transaction<'_, Postgres>,
    source_owner_changes: &SourceOwnerChanges<'_>,
    page_affected_anime_ids: &BTreeSet<Uuid>,
    transaction_time: DateTime<Utc>,
    traceparent: Option<&str>,
) -> Result<(), Error> {
    let mut affected_pairs = BTreeSet::new();
    let pairs_to_recompute = propagate_source_owner_changes_with_extra_pairs(
        transaction,
        source_owner_changes,
        page_affected_anime_ids,
        &mut affected_pairs,
        transaction_time,
        traceparent,
    )
    .await?;
    if !pairs_to_recompute.is_empty() {
        recompute_anime_pair_graph_edges(transaction, pairs_to_recompute).await?;
    }
    Ok(())
}

/// Updates versions, outbox events, and character edges for changed source pages, returning touched anime pairs.
async fn propagate_source_owner_changes_with_extra_pairs(
    transaction: &mut Transaction<'_, Postgres>,
    source_owner_changes: &SourceOwnerChanges<'_>,
    page_affected_anime_ids: &BTreeSet<Uuid>,
    extra_pairs: &mut BTreeSet<(Uuid, Uuid)>,
    transaction_time: DateTime<Utc>,
    traceparent: Option<&str>,
) -> Result<BTreeSet<(Uuid, Uuid)>, Error> {
    let mut relating_anime_ids = BTreeSet::new();
    let mut affected_pairs = std::mem::take(extra_pairs);

    if !source_owner_changes.is_empty() {
        let provider_names: Vec<&str> = source_owner_changes
            .keys()
            .map(|(provider_name, _)| *provider_name)
            .collect();
        let page_addresses: Vec<&str> = source_owner_changes
            .keys()
            .map(|(_, page_address)| *page_address)
            .collect();

        let relating_rows = sqlx::query!(
            "SELECT DISTINCT relation.from_anime_id, relation.to_page_provider, relation.to_page_address
             FROM anime_related_anime relation
             JOIN UNNEST($1::text[], $2::text[]) AS changed(provider, address)
               ON relation.to_page_provider = changed.provider
              AND relation.to_page_address = changed.address
             JOIN anime work
               ON work.id = relation.from_anime_id
              AND work.deleted_at IS NULL",
            &provider_names as &[&str],
            &page_addresses as &[&str],
        )
        .fetch_all(&mut **transaction)
        .await?;

        for relating_row in relating_rows {
            if let Some(&owner_change) = source_owner_changes.get(&(
                relating_row.to_page_provider.as_str(),
                relating_row.to_page_address.as_str(),
            )) {
                let old_target = owner_change
                    .previous_owner_id
                    .filter(|&owner_id| owner_id != relating_row.from_anime_id);
                let new_target = owner_change
                    .next_owner_id
                    .filter(|&owner_id| owner_id != relating_row.from_anime_id);
                if old_target != new_target {
                    relating_anime_ids.insert(relating_row.from_anime_id);
                    if let Some(old_target_id) = old_target {
                        affected_pairs.insert((relating_row.from_anime_id, old_target_id));
                    }
                    if let Some(new_target_id) = new_target {
                        affected_pairs.insert((relating_row.from_anime_id, new_target_id));
                    }
                }
            }
        }
    }

    let anime_ids_to_bump: Vec<Uuid> = page_affected_anime_ids
        .union(&relating_anime_ids)
        .copied()
        .collect();

    if !anime_ids_to_bump.is_empty() {
        // Lock every work row to bump in ascending ID order so concurrent updates cannot deadlock.
        let locked_ids: Vec<Uuid> = sqlx::query_scalar!(
            "SELECT id
             FROM anime
             WHERE id = ANY($1)
               AND deleted_at IS NULL
             ORDER BY id
             FOR NO KEY UPDATE",
            &anime_ids_to_bump,
        )
        .fetch_all(&mut **transaction)
        .await?;

        let updated_anime_rows = sqlx::query!(
            r#"
            UPDATE anime
            SET version = version + 1,
                merge_requested_at = COALESCE(merge_requested_at, $2)
            WHERE id = ANY($1)
            RETURNING id, version, merged_at IS NOT NULL AS "is_merged!"
            "#,
            &locked_ids,
            transaction_time,
        )
        .fetch_all(&mut **transaction)
        .await?;

        for updated_anime_row in updated_anime_rows {
            if updated_anime_row.is_merged && relating_anime_ids.contains(&updated_anime_row.id) {
                insert_catalogue_outbox_event(
                    transaction,
                    catalogue_subject(EntityType::Anime, CatalogueChange::Updated),
                    updated_anime_row.id,
                    updated_anime_row.version,
                    None,
                    transaction_time,
                    traceparent,
                )
                .await?;
            }
        }
    }

    let changed_source_pages: BTreeSet<(&str, &str)> =
        source_owner_changes.keys().copied().collect();
    notify_characters_naming_anime_pages(transaction, &changed_source_pages, traceparent).await?;

    Ok(affected_pairs)
}

/// Reads all `(provider, address)` source pages currently held by `anime_id` in sorted order.
async fn read_anime_source_pages(
    transaction: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<(String, String)>, Error> {
    let source_rows = sqlx::query!(
        "SELECT provider, address
         FROM anime_source
         WHERE anime_id = $1
         ORDER BY provider, address",
        anime_id,
    )
    .fetch_all(&mut **transaction)
    .await?;
    Ok(source_rows
        .into_iter()
        .map(|source_row| (source_row.provider, source_row.address))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_page_key(provider: Provider, entity_type: EntityType, address: &str) -> PageKey {
        PageKey::new(provider, entity_type, address).expect("valid test page key")
    }

    #[test]
    fn validate_new_works_rejects_duplicate_ids_and_invalid_pages() {
        let first_id = Uuid::now_v7();
        let second_id = Uuid::now_v7();
        let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "21");
        let second_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "22");
        let episode_page = build_page_key(Provider::Mal, EntityType::Episode, "21:1");

        let duplicate_id_error = validate_new_works(&[
            NewAnimeInput {
                anime_id: first_id,
                source_pages: vec![mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: first_id,
                source_pages: vec![second_mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
        ])
        .err()
        .expect("duplicate anime_id rejected");
        assert!(duplicate_id_error.is_invalid_argument());
        assert!(
            duplicate_id_error
                .to_string()
                .contains("duplicate anime_id")
        );

        let wrong_source_type = validate_new_works(&[NewAnimeInput {
            anime_id: first_id,
            source_pages: vec![episode_page.clone()],
            partial_source_pages: Vec::new(),
        }])
        .err()
        .expect("non-anime source page rejected");
        assert!(wrong_source_type.is_invalid_argument());

        let wrong_partial_type = validate_new_works(&[NewAnimeInput {
            anime_id: first_id,
            source_pages: Vec::new(),
            partial_source_pages: vec![episode_page],
        }])
        .err()
        .expect("non-anime partial page rejected");
        assert!(wrong_partial_type.is_invalid_argument());

        let duplicate_provider_error = validate_new_works(&[NewAnimeInput {
            anime_id: first_id,
            source_pages: vec![mal_page.clone(), second_mal_page],
            partial_source_pages: Vec::new(),
        }])
        .err()
        .expect("two source pages for one provider rejected");
        assert!(duplicate_provider_error.is_invalid_argument());
        assert!(
            duplicate_provider_error
                .to_string()
                .contains("multiple source pages for provider mal")
        );

        let shared_source_error = validate_new_works(&[
            NewAnimeInput {
                anime_id: first_id,
                source_pages: vec![mal_page.clone()],
                partial_source_pages: Vec::new(),
            },
            NewAnimeInput {
                anime_id: second_id,
                source_pages: vec![mal_page],
                partial_source_pages: Vec::new(),
            },
        ])
        .err()
        .expect("source page claimed by two works rejected");
        assert!(shared_source_error.is_invalid_argument());
        assert!(shared_source_error.to_string().contains("claimed by both"));
    }

    #[test]
    fn validate_new_works_deduplicates_and_prefers_source_over_partial() {
        let work_id = Uuid::now_v7();
        let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "21");
        let anilist_page = build_page_key(Provider::AniList, EntityType::Anime, "21");

        let new_work_batch = [NewAnimeInput {
            anime_id: work_id,
            source_pages: vec![mal_page.clone(), mal_page.clone()],
            partial_source_pages: vec![
                mal_page.clone(),
                anilist_page.clone(),
                anilist_page.clone(),
            ],
        }];
        let validated = validate_new_works(&new_work_batch).expect("valid new work");

        assert_eq!(validated.len(), 1);
        assert_eq!(validated[0].source_pages, vec![&mal_page]);
        assert_eq!(validated[0].partial_source_pages, vec![&anilist_page]);
    }

    #[test]
    fn validate_page_moves_rejects_non_anime_and_conflicting_duplicates() {
        let first_id = Uuid::now_v7();
        let second_id = Uuid::now_v7();
        let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "21");
        let character_page = build_page_key(Provider::Mal, EntityType::Character, "40");

        let wrong_entity_error = validate_page_moves(&[PageMoveInput {
            page_key: character_page,
            from_anime_id: None,
            to_anime_id: first_id,
            is_partial_source: false,
        }])
        .unwrap_err();
        assert!(wrong_entity_error.is_invalid_argument());

        let duplicate_source_error = validate_page_moves(&[
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: None,
                to_anime_id: second_id,
                is_partial_source: false,
            },
        ])
        .unwrap_err();
        assert!(duplicate_source_error.is_invalid_argument());

        let duplicate_partial_error = validate_page_moves(&[
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: true,
            },
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: true,
            },
        ])
        .unwrap_err();
        assert!(duplicate_partial_error.is_invalid_argument());

        let mixed_role_same_work = validate_page_moves(&[
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: mal_page,
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: true,
            },
        ])
        .unwrap_err();
        assert!(mixed_role_same_work.is_invalid_argument());
    }
}
