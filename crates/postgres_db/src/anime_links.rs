//! Work creation, provider page lookups, page relinking, and version-checked soft deletion.
//!
//! Every write in this module obeys the crate's global lock order so concurrent merges,
//! page observations, and link changes cannot deadlock:
//!
//! 1. Exclusive advisory locks on every touched anime page in ascending hashed lock-key order.
//! 2. The `provider_page` rows of those pages, since a save locks its pages before its work.
//! 3. Entity row locks in ascending UUID order (`anime`, then `episode`, then `character`).
//! 4. Pairwise `graph_edge` advisory locks in ascending 64-bit hash order.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use chrono::{DateTime, Utc};
use echora_domain::{CatalogueChange, EntityType, MAX_PAGE_SIZE, PageKey, Provider};
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;
use uuid::{Uuid, Version};

use crate::advisory_locks::LockMode;
use crate::anime_relations::{
    RelatingAnimePage, bump_anime_versions_and_notify, ensure_anime_provider_pages,
    lock_anime_pages, read_graph_neighbor_anime_ids, read_relating_anime_for_pages,
};
use crate::character::notify_characters_naming_anime_pages;
use crate::episode::soft_delete_episodes;
use crate::episode_sync::release_lost_source_episodes;
use crate::error::ErrorKind;
use crate::graph_projection::recompute_anime_pair_graph_edges;
use crate::outbox::{EventEncoder, OutboxEvent, insert_outbox_event};
use crate::provider_page::parse_page_key;
use crate::{Error, begin_snapshot_transaction, read_transaction_time};

/// Maximum retry attempts when a work's source pages change concurrently before delete locks settle.
const MAX_DELETE_LOCK_ATTEMPTS: usize = 3;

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

/// One source page of an undeleted work, returned by [`list_anime_source_pages`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeSourcePageRecord {
    /// The work holding the page.
    pub anime_id: Uuid,
    /// The work's source page.
    pub page_key: PageKey,
    /// Whether the provider has reported the page missing or dead (`is_dead` or `missing_since`).
    pub is_missing_or_dead: bool,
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

/// One provider page whose address changed, passed to [`relink_pages`].
///
/// A provider such as Anime-Planet can change a page's slug and drop the old address. Both
/// keys name a work page of the same provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageRenameInput {
    /// The address the provider no longer uses.
    pub old_page_key: PageKey,
    /// The address the provider uses now.
    pub new_page_key: PageKey,
}

/// The work to soft-delete, passed to [`delete_anime`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeleteAnimeInput {
    /// The work to soft-delete.
    pub anime_id: Uuid,
    /// The version the caller read; a different stored version is a conflict.
    pub expected_version: i64,
    /// The work this one was merged into, or `None` when it was not merged.
    pub merged_into_anime_id: Option<Uuid>,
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
type SourceOwnerChanges<'a> = BTreeMap<(Provider, &'a str), SourceOwnerChange>;

/// Lookup table from `Provider` and page address to its current `anime_source` owner.
type SourceOwnerMap = HashMap<Provider, HashMap<String, Uuid>>;

/// Lookup table from `(anime_id, Provider)` to its current `anime_partial_source` page addresses.
type PartialLinkMap = HashMap<(Uuid, Provider), HashSet<String>>;

/// Validated, deduplicated representation of one new work to insert in [`create_anime`].
struct ValidatedNewWork<'a> {
    anime_id: Uuid,
    source_pages: Vec<&'a PageKey>,
    partial_source_pages: Vec<&'a PageKey>,
}

/// Planned database mutations computed from a batch of [`PageMoveInput`] values.
struct RelinkMutationPlan<'a> {
    removed_source_pages: Vec<(Provider, &'a str)>,
    added_source_links: Vec<(Uuid, Provider, &'a str)>,
    removed_partial_links: Vec<(Uuid, Provider, &'a str)>,
    added_partial_links: Vec<(Uuid, Provider, &'a str)>,
    affected_anime_ids: BTreeSet<Uuid>,
    source_owner_changes: SourceOwnerChanges<'a>,
}

impl RelinkMutationPlan<'_> {
    /// Allocates mutation buffers sized for `move_count` page moves.
    fn with_capacity(move_count: usize) -> Self {
        Self {
            removed_source_pages: Vec::with_capacity(move_count),
            added_source_links: Vec::with_capacity(move_count),
            removed_partial_links: Vec::with_capacity(move_count),
            added_partial_links: Vec::with_capacity(move_count),
            affected_anime_ids: BTreeSet::new(),
            source_owner_changes: BTreeMap::new(),
        }
    }
}

/// Page renames to apply, and the works whose links they change.
struct PageRenamePlan<'a> {
    /// Renames with a page left to rename; one already applied is left out.
    pending_renames: Vec<&'a PageRenameInput>,
    /// Works holding a renamed page as a source or partial source.
    affected_anime_ids: BTreeSet<Uuid>,
}

/// Locked row fields read before soft-deleting a work.
struct LockedAnimeRow {
    id: Uuid,
    version: i64,
    deleted_at: Option<DateTime<Utc>>,
    merged_into_anime_id: Option<Uuid>,
}

/// Outcome of checking whether a locked anime row should be deleted or treated as a retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeleteDecision {
    Proceed { next_version: i64 },
    AlreadyDeleted { version: i64 },
}

/// Inputs required to propagate source-page ownership transitions within an open transaction.
struct SourceChangeNotification<'a> {
    source_owner_changes: &'a SourceOwnerChanges<'a>,
    relating_rows: &'a [RelatingAnimePage],
    active_locked_anime_ids: &'a HashSet<Uuid>,
    page_affected_anime_ids: &'a BTreeSet<Uuid>,
    extra_graph_pairs: BTreeSet<(Uuid, Uuid)>,
    transaction_time: DateTime<Utc>,
    traceparent: Option<&'a str>,
}

/// Finds which of `page_keys` already belong to undeleted entities, with each entity's version.
///
/// Looks up anime source and partial-source links as well as episode and character source links
/// in one read-only snapshot query. Pages with no undeleted owner are omitted. A page linked as
/// a source of one work and a partial source of others appears once per owning entity. Owners
/// are ordered by the provider, entity type and address text of their page.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::find_entities_by_pages;
/// # async fn example(pool: &PgPool) -> Result<(), Box<dyn std::error::Error>> {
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
/// Returns a database error when the snapshot transaction or lookup query fails.
pub async fn find_entities_by_pages(
    pool: &PgPool,
    page_keys: &[PageKey],
) -> Result<Vec<PageOwnerRecord>, Error> {
    if page_keys.is_empty() {
        return Ok(Vec::new());
    }

    let mut transaction = begin_snapshot_transaction(pool).await?;
    let page_owners = query_page_owner_records(&mut transaction, page_keys).await?;
    transaction.commit().await?;
    Ok(page_owners)
}

/// Lists every source page of the given undeleted works, ordered by work then page.
///
/// The seed load asks this of every stored work a seed touches, so it sees the pages a release
/// no longer lists and whether their providers reported them missing or dead: a work holds one
/// source page per provider, an unlisted page is renamed only once confirmed missing or dead,
/// and a work left with no source page is deleted. One request takes at most [`MAX_PAGE_SIZE`]
/// works, so no call reads the whole catalogue. A deleted or unknown work has no rows.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::list_anime_source_pages;
/// # async fn example(pool: &PgPool, anime_id: Uuid) -> Result<(), postgres_db::Error> {
/// for source_page in list_anime_source_pages(pool, &[anime_id]).await? {
///     assert_eq!(source_page.anime_id, anime_id);
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error when `anime_ids` names more than [`MAX_PAGE_SIZE`] works,
/// a corrupt-data error when a stored page key no longer passes validation, or a database error
/// when the query fails.
pub async fn list_anime_source_pages(
    pool: &PgPool,
    anime_ids: &[Uuid],
) -> Result<Vec<AnimeSourcePageRecord>, Error> {
    if anime_ids.is_empty() {
        return Ok(Vec::new());
    }
    if anime_ids.len() > usize::from(MAX_PAGE_SIZE) {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "anime_ids names {} works, but one request lists the source pages of at most \
             {MAX_PAGE_SIZE}; split the works into batches",
            anime_ids.len()
        ))));
    }
    let mut transaction = begin_snapshot_transaction(pool).await?;
    let source_rows = sqlx::query!(
        r#"
        SELECT link.anime_id,
               link.provider,
               link.entity_type,
               link.address,
               (page.is_dead OR page.missing_since IS NOT NULL) AS "is_missing_or_dead!"
        FROM anime_source link
        JOIN anime work ON work.id = link.anime_id AND work.deleted_at IS NULL
        JOIN provider_page page USING (provider, entity_type, address)
        WHERE link.anime_id = ANY($1)
          AND link.entity_type = 'anime'
        ORDER BY link.anime_id, link.provider, link.address
        "#,
        anime_ids,
    )
    .fetch_all(&mut *transaction)
    .await?;
    transaction.commit().await?;
    source_rows
        .into_iter()
        .map(|source_row| {
            let anime_id = source_row.anime_id;
            let page_key = parse_page_key(
                &source_row.provider,
                &source_row.entity_type,
                &source_row.address,
            )
            .map_err(|err| {
                Error::corrupt_data_with_source(format!("source page of anime {anime_id}"), err)
            })?;
            Ok(AnimeSourcePageRecord {
                anime_id,
                page_key,
                is_missing_or_dead: source_row.is_missing_or_dead,
            })
        })
        .collect()
}

/// Runs the batched `UNION ALL` ownership lookup across anime, episode, and character links.
async fn query_page_owner_records(
    transaction: &mut Transaction<'_, Postgres>,
    page_keys: &[PageKey],
) -> Result<Vec<PageOwnerRecord>, Error> {
    let pages_by_text: BTreeMap<(&str, &str, &str), &PageKey> = page_keys
        .iter()
        .map(|page_key| {
            let page_text = (
                page_key.provider().as_str(),
                page_key.entity_type().as_str(),
                page_key.address().as_str(),
            );
            (page_text, page_key)
        })
        .collect();
    let (provider_names, entity_types, page_addresses): (Vec<&str>, Vec<&str>, Vec<&str>) =
        pages_by_text.keys().copied().collect();

    let owner_rows = sqlx::query!(
        r#"
        WITH requested_pages AS (
            SELECT provider, entity_type, address, page_position
            FROM UNNEST($1::text[], $2::text[], $3::text[]) WITH ORDINALITY
                 AS requested(provider, entity_type, address, page_position)
        ),
        matched_owners AS (
            SELECT
                requested.page_position,
                link.anime_id AS entity_id, false AS is_partial_source, work.version
            FROM anime_source link
            JOIN requested_pages requested
              ON requested.entity_type = 'anime'
             AND requested.provider = link.provider
             AND requested.address = link.address
            JOIN anime work ON work.id = link.anime_id AND work.deleted_at IS NULL
            WHERE link.entity_type = 'anime'
            UNION ALL
            SELECT
                requested.page_position,
                link.anime_id AS entity_id, true AS is_partial_source, work.version
            FROM anime_partial_source link
            JOIN requested_pages requested
              ON requested.entity_type = 'anime'
             AND requested.provider = link.provider
             AND requested.address = link.address
            JOIN anime work ON work.id = link.anime_id AND work.deleted_at IS NULL
            WHERE link.entity_type = 'anime'
            UNION ALL
            SELECT
                requested.page_position,
                link.episode_id AS entity_id, false AS is_partial_source, episode.version
            FROM episode_source link
            JOIN requested_pages requested
              ON requested.entity_type = 'episode'
             AND requested.provider = link.provider
             AND requested.address = link.address
            JOIN episode ON episode.id = link.episode_id AND episode.deleted_at IS NULL
            JOIN anime work ON work.id = episode.anime_id AND work.deleted_at IS NULL
            WHERE link.entity_type = 'episode'
            UNION ALL
            SELECT
                requested.page_position,
                link.character_id AS entity_id, false AS is_partial_source, character.version
            FROM character_source link
            JOIN requested_pages requested
              ON requested.entity_type = 'character'
             AND requested.provider = link.provider
             AND requested.address = link.address
            JOIN character ON character.id = link.character_id AND character.deleted_at IS NULL
            WHERE link.entity_type = 'character'
        )
        SELECT
            page_position AS "page_position!",
            entity_id AS "entity_id!",
            is_partial_source AS "is_partial_source!",
            version AS "version!"
        FROM matched_owners
        ORDER BY page_position, is_partial_source, entity_id
        "#,
        &provider_names as &[&str],
        &entity_types as &[&str],
        &page_addresses as &[&str],
    )
    .fetch_all(&mut **transaction)
    .await?;

    let mut page_owners = Vec::with_capacity(owner_rows.len());
    let mut owner_rows = owner_rows.into_iter().peekable();
    for (page_position, &page_key) in (1_i64..).zip(pages_by_text.values()) {
        while let Some(owner_row) =
            owner_rows.next_if(|owner_row| owner_row.page_position == page_position)
        {
            page_owners.push(PageOwnerRecord {
                page_key: page_key.clone(),
                entity_id: owner_row.entity_id,
                is_partial_source: owner_row.is_partial_source,
                version: owner_row.version,
            });
        }
    }
    Ok(page_owners)
}

/// Creates unmerged works with caller-assigned IDs and initial page links in one transaction.
///
/// Works whose `anime_id` already exists in `anime` are skipped and omitted from the returned
/// list, making retried calls idempotent. Newly created works start at `version = 1` with
/// `merged_at = NULL`, `next_refresh_at = NULL`, and `merge_requested_at = NULL` (so the seed
/// load and daily sweep refresh them under their bounded priority-3 queues rather than the
/// 15-minute priority-2 requested-merge pass), and unfetched pages are inserted into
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
/// # use postgres_db::{EventEncoder, NewAnimeInput, create_anime};
/// # async fn example(pool: &PgPool, event_encoder: &impl EventEncoder) -> Result<(), Box<dyn std::error::Error>> {
/// let new_work = NewAnimeInput {
///     anime_id: Uuid::now_v7(),
///     source_pages: vec![PageKey::new(Provider::Mal, EntityType::Anime, "21")?],
///     partial_source_pages: Vec::new(),
/// };
/// let created_ids = create_anime(pool, &[new_work.clone()], None, event_encoder).await?;
/// assert_eq!(created_ids, vec![new_work.anime_id]);
///
/// // Retrying the same creation skips already-created works.
/// let retried_ids = create_anime(pool, &[new_work], None, event_encoder).await?;
/// assert!(retried_ids.is_empty());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] for non-`UUIDv7` work IDs, non-anime page keys,
/// duplicate work IDs, duplicate source providers on one work, or two works claiming the same
/// source page in one request; [`Error::is_precondition_failed`] if a source page already belongs
/// to another stored work; or a database error when any query fails.
pub async fn create_anime(
    pool: &PgPool,
    new_works: &[NewAnimeInput],
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<Vec<Uuid>, Error> {
    if new_works.is_empty() {
        return Ok(Vec::new());
    }

    let validated_works = validate_new_works(new_works)?;
    let mut transaction = pool.begin().await?;
    let transaction_time = read_transaction_time(&mut transaction).await?;

    let all_pages = collect_work_pages(&validated_works);
    lock_anime_pages(&mut transaction, &all_pages, LockMode::Exclusive).await?;
    let relating_rows = read_relating_anime_for_pages(&mut transaction, &all_pages).await?;

    let sorted_anime_ids: Vec<Uuid> = validated_works
        .iter()
        .map(|validated_work| validated_work.anime_id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let inserted_anime_ids =
        insert_unmerged_anime_rows(&mut transaction, &sorted_anime_ids, transaction_time).await?;

    if inserted_anime_ids.is_empty() {
        transaction.commit().await?;
        return Ok(Vec::new());
    }

    let inserted_id_set: HashSet<Uuid> = inserted_anime_ids.into_iter().collect();
    let created_works: Vec<&ValidatedNewWork<'_>> = validated_works
        .iter()
        .filter(|validated_work| inserted_id_set.contains(&validated_work.anime_id))
        .collect();

    let created_pages = collect_work_pages(&created_works);
    ensure_anime_provider_pages(&mut transaction, &created_pages).await?;

    let source_owner_changes = insert_created_work_links(&mut transaction, &created_works).await?;
    let relating_lock_ids: Vec<Uuid> = relating_rows
        .iter()
        .map(|row| row.from_anime_id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let active_locked_anime_ids =
        lock_active_existing_anime_rows(&mut transaction, &relating_lock_ids).await?;

    apply_source_owner_changes(
        &mut transaction,
        SourceChangeNotification {
            source_owner_changes: &source_owner_changes,
            relating_rows: &relating_rows,
            active_locked_anime_ids: &active_locked_anime_ids,
            page_affected_anime_ids: &BTreeSet::new(),
            extra_graph_pairs: BTreeSet::new(),
            transaction_time,
            traceparent,
        },
        event_encoder,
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

/// Links, moves, or renames provider pages between works, optionally creating split destination
/// works in the same transaction, and returns the work IDs needing a fresh merge.
///
/// Each move runs inside one transaction:
/// - Source pages write to `anime_source` (at most one work per page, one page per provider);
///   partial-source pages write to `anime_partial_source` (any number of works per page).
/// - Every `UUIDv7` in `create_anime_ids` is created unmerged (`version = 1`,
///   `merge_requested_at = NULL`) in the same transaction before moves run, skipping works that
///   already exist on retry, and must receive at least one source page move so no empty work is
///   ever committed.
/// - Linking a page that the destination work already holds as a partial source promotes it to
///   `anime_source` in the same transaction.
/// - Moving a source page updates both gaining and losing existing works' versions and
///   `merge_requested_at`, recomputes `graph_edge` rows for every touched anime pair, updates
///   every work whose relation target changed, and updates every character naming the page.
/// - Repeated calls whose destination work already holds the page in the requested role are
///   idempotent no-ops.
///
/// Each rename in `page_renames` moves every row naming the old page key to the new key in the
/// same transaction: the source link (`anime_source`), the partial-source links
/// (`anime_partial_source`), the relations other works store by the page
/// (`anime_related_anime`) and the appearances characters store by
/// it (`character_animeography`). A row already naming the new key is kept once. The old
/// `provider_page` row stays, holding no work. Each work holding the page gets a new version
/// and a merge request and is returned, since its new page has never been fetched. Relations
/// and appearances still reach the same work, so no other entity changes. A rename whose old
/// page no work holds while the new one is already held by a work was already applied and is a
/// no-op; a rename where neither page belongs to any work is refused.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::{EventEncoder, PageMoveInput, relink_pages};
/// # async fn example(pool: &PgPool, from_id: Uuid, to_id: Uuid, event_encoder: &impl EventEncoder) -> Result<(), Box<dyn std::error::Error>> {
/// let page_move = PageMoveInput {
///     page_key: PageKey::new(Provider::Mal, EntityType::Anime, "21")?,
///     from_anime_id: Some(from_id),
///     to_anime_id: to_id,
///     is_partial_source: false,
/// };
/// let affected_ids = relink_pages(pool, &[page_move], &[], &[], None, event_encoder).await?;
/// assert!(affected_ids.contains(&from_id));
/// assert!(affected_ids.contains(&to_id));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] for non-anime page keys, conflicting moves in the same
/// batch, a rename that changes provider or names one page twice, a page named by more than one
/// move or rename, or a `create_anime_ids` entry that is not a unique `UUIDv7` receiving a source
/// move; [`Error::is_not_found`] when a referenced work does not exist;
/// [`Error::is_precondition_failed`] or [`Error::is_unique_violation`] when stored ownership or
/// per-provider uniqueness conflicts with a move, when both pages of a rename are source pages of
/// works, or when neither page of a rename belongs to any work; [`Error::is_corrupt_data`] when a
/// stored relation of an affected work cannot be read; or a database error when any query fails.
pub async fn relink_pages(
    pool: &PgPool,
    page_moves: &[PageMoveInput],
    page_renames: &[PageRenameInput],
    create_anime_ids: &[Uuid],
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<Vec<Uuid>, Error> {
    if page_moves.is_empty() && page_renames.is_empty() && create_anime_ids.is_empty() {
        return Ok(Vec::new());
    }

    validate_page_moves(page_moves)?;
    validate_page_renames(page_renames, page_moves)?;
    let sorted_create_ids = validate_relink_create_anime_ids(create_anime_ids, page_moves)?;

    let mut transaction = pool.begin().await?;
    let transaction_time = read_transaction_time(&mut transaction).await?;

    let moved_pages: BTreeSet<(Provider, &str)> = page_moves
        .iter()
        .map(|page_move| {
            (
                page_move.page_key.provider(),
                page_move.page_key.address().as_str(),
            )
        })
        .collect();
    let mut touched_pages = moved_pages.clone();
    touched_pages.extend(collect_rename_pages(page_renames));
    lock_anime_pages(&mut transaction, &touched_pages, LockMode::Exclusive).await?;
    // A save locks its pages before its work, so the page rows come first here too.
    ensure_anime_provider_pages(&mut transaction, &touched_pages).await?;
    // A rename keeps every relation reaching the same work, so only moved pages' relating
    // works can change and need locking.
    let relating_rows = read_relating_anime_for_pages(&mut transaction, &moved_pages).await?;
    let rename_plan = plan_page_renames(&mut transaction, page_renames).await?;

    let newly_created_ids: HashSet<Uuid> =
        insert_unmerged_anime_rows(&mut transaction, &sorted_create_ids, transaction_time)
            .await?
            .into_iter()
            .collect();

    let mut referenced_anime_ids: BTreeSet<Uuid> =
        collect_move_anime_ids(page_moves).into_iter().collect();
    referenced_anime_ids.extend(&rename_plan.affected_anime_ids);
    let referenced_anime_ids: Vec<Uuid> = referenced_anime_ids.into_iter().collect();
    let active_locked_anime_ids =
        lock_anime_rows_for_relink(&mut transaction, &referenced_anime_ids, &relating_rows).await?;

    let current_source_owners = read_current_source_owners(&mut transaction, &moved_pages).await?;
    let current_partial_links = read_current_partial_links(&mut transaction, &moved_pages).await?;

    let mut mutation_plan =
        build_relink_mutation_plan(page_moves, &current_source_owners, &current_partial_links)?;
    mutation_plan
        .affected_anime_ids
        .extend(&rename_plan.affected_anime_ids);

    if mutation_plan.affected_anime_ids.is_empty() && rename_plan.pending_renames.is_empty() {
        transaction.commit().await?;
        return Ok(Vec::new());
    }

    delete_relinked_rows(&mut transaction, &mutation_plan).await?;
    insert_relinked_rows(&mut transaction, &mutation_plan).await?;
    apply_page_renames(&mut transaction, &rename_plan.pending_renames).await?;
    // Newly created split works start at version 1 with merge_requested_at = NULL (like
    // CreateAnime); only pre-existing works get bumped and marked merge_requested_at.
    let bumped_affected_anime_ids: BTreeSet<Uuid> = mutation_plan
        .affected_anime_ids
        .iter()
        .copied()
        .filter(|anime_id| !newly_created_ids.contains(anime_id))
        .collect();
    apply_source_owner_changes(
        &mut transaction,
        SourceChangeNotification {
            source_owner_changes: &mutation_plan.source_owner_changes,
            relating_rows: &relating_rows,
            active_locked_anime_ids: &active_locked_anime_ids,
            page_affected_anime_ids: &bumped_affected_anime_ids,
            extra_graph_pairs: BTreeSet::new(),
            transaction_time,
            traceparent,
        },
        event_encoder,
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

/// Soft-deletes a work, clears its links, child episodes, and edges, and emits delete events.
///
/// In the same transaction, soft-deletes every undeleted child episode (clearing its
/// `episode_source` and `graph_edge` rows and writing `episode.deleted`), removes the work's
/// `anime_source` and `anime_partial_source` links so a surviving work can claim them, deletes its
/// own `anime_related_anime` rows, removes every `graph_edge` row touching it, and
/// updates every other work whose relations or character whose appearances named its source pages.
///
/// Retrying a delete whose response was lost (matching `merged_into_anime_id` and
/// `stored_version == expected_version + 1`) returns
/// `Ok(DeleteAnimeOutcome { has_changed: false, version })` without writing duplicate events.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::{DeleteAnimeInput, DeleteAnimeOutcome, EventEncoder, delete_anime};
/// # async fn example(pool: &PgPool, removed_id: Uuid, survivor_id: Uuid, event_encoder: &impl EventEncoder) -> Result<(), postgres_db::Error> {
/// let input = DeleteAnimeInput {
///     anime_id: removed_id,
///     expected_version: 1,
///     merged_into_anime_id: Some(survivor_id),
/// };
/// let first_delete = delete_anime(pool, &input, None, event_encoder).await?;
/// assert_eq!(first_delete, DeleteAnimeOutcome { has_changed: true, version: 2 });
///
/// // Retrying the exact same delete is an idempotent no-op.
/// let retried_delete = delete_anime(pool, &input, None, event_encoder).await?;
/// assert_eq!(retried_delete, DeleteAnimeOutcome { has_changed: false, version: 2 });
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] when `merged_into_anime_id` equals `anime_id`, does not
/// exist, or is already deleted; [`Error::is_not_found`] when `anime_id` does not exist;
/// [`Error::is_version_conflict`] when `expected_version` does not match or source pages changed
/// concurrently; [`Error::is_precondition_failed`] when `anime_id` was already deleted with a
/// different `merged_into_anime_id`; [`Error::is_corrupt_data`] when a source page's stored
/// provider is unknown; or a database error when any query fails.
pub async fn delete_anime(
    pool: &PgPool,
    input: &DeleteAnimeInput,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<DeleteAnimeOutcome, Error> {
    let DeleteAnimeInput {
        anime_id,
        expected_version,
        merged_into_anime_id,
    } = *input;
    if merged_into_anime_id == Some(anime_id) {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "anime {anime_id} cannot be merged into itself"
        ))));
    }

    for _attempt in 0..MAX_DELETE_LOCK_ATTEMPTS {
        let mut transaction = pool.begin().await?;

        // Lock source pages and discover relating works before locking any anime row.
        let owned_source_pages = read_anime_source_pages(&mut transaction, anime_id).await?;
        let owned_page_refs: BTreeSet<(Provider, &str)> = owned_source_pages
            .iter()
            .map(|(provider, address)| (*provider, address.as_str()))
            .collect();
        lock_anime_pages(&mut transaction, &owned_page_refs, LockMode::Exclusive).await?;
        let relating_rows =
            read_relating_anime_for_pages(&mut transaction, &owned_page_refs).await?;

        let locked_by_id = lock_anime_for_delete(
            &mut transaction,
            anime_id,
            merged_into_anime_id,
            &relating_rows,
        )
        .await?;

        let next_version = match validate_delete_state(
            &locked_by_id,
            anime_id,
            expected_version,
            merged_into_anime_id,
        )? {
            DeleteDecision::AlreadyDeleted { version } => {
                transaction.commit().await?;
                return Ok(DeleteAnimeOutcome {
                    has_changed: false,
                    version,
                });
            }
            DeleteDecision::Proceed { next_version } => next_version,
        };

        // Re-verify anime_source under the anime row lock so no page was added or moved mid-lock.
        let verified_source_pages = read_anime_source_pages(&mut transaction, anime_id).await?;
        if verified_source_pages != owned_source_pages {
            transaction.rollback().await?;
            continue;
        }

        let active_locked_anime_ids: HashSet<Uuid> = locked_by_id
            .values()
            .filter(|row| row.deleted_at.is_none() && row.id != anime_id)
            .map(|row| row.id)
            .collect();
        let transaction_time = read_transaction_time(&mut transaction).await?;
        execute_anime_soft_delete(
            &mut transaction,
            anime_id,
            merged_into_anime_id,
            next_version,
            &owned_page_refs,
            &relating_rows,
            &active_locked_anime_ids,
            transaction_time,
            traceparent,
            event_encoder,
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

        return Ok(DeleteAnimeOutcome {
            has_changed: true,
            version: next_version,
        });
    }

    Err(Error::new(ErrorKind::VersionConflict(format!(
        "source pages of anime {anime_id} changed concurrently during delete"
    ))))
}

/// Locks `anime_id`, optional `merged_into_anime_id`, and all relating works in ascending ID order.
async fn lock_anime_for_delete(
    transaction: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    merged_into_anime_id: Option<Uuid>,
    relating_rows: &[RelatingAnimePage],
) -> Result<HashMap<Uuid, LockedAnimeRow>, Error> {
    let mut ids_to_lock = BTreeSet::from([anime_id]);
    if let Some(target_id) = merged_into_anime_id {
        ids_to_lock.insert(target_id);
    }
    for relating_row in relating_rows {
        ids_to_lock.insert(relating_row.from_anime_id);
    }
    let ordered_lock_ids: Vec<Uuid> = ids_to_lock.into_iter().collect();
    let locked_rows = sqlx::query_as!(
        LockedAnimeRow,
        r#"
        SELECT id, version, deleted_at, merged_into_anime_id
        FROM anime
        WHERE id = ANY($1)
        ORDER BY id
        FOR NO KEY UPDATE
        "#,
        &ordered_lock_ids,
    )
    .fetch_all(&mut **transaction)
    .await?;

    let mut locked_by_id = HashMap::with_capacity(locked_rows.len());
    for anime_row in locked_rows {
        locked_by_id.insert(anime_row.id, anime_row);
    }
    Ok(locked_by_id)
}

/// Checks whether `anime_id` can be deleted or matches an idempotent retry.
fn validate_delete_state(
    locked_by_id: &HashMap<Uuid, LockedAnimeRow>,
    anime_id: Uuid,
    expected_version: i64,
    merged_into_anime_id: Option<Uuid>,
) -> Result<DeleteDecision, Error> {
    let Some(target_row) = locked_by_id.get(&anime_id) else {
        return Err(Error::new(ErrorKind::NotFound(Some(format!(
            "anime {anime_id} not found"
        )))));
    };

    if target_row.deleted_at.is_some() {
        if target_row.merged_into_anime_id != merged_into_anime_id {
            return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                "anime {anime_id} is already deleted with merged_into_anime_id {:?}, cannot delete with {:?}",
                target_row.merged_into_anime_id, merged_into_anime_id
            ))));
        }
        if expected_version.checked_add(1) == Some(target_row.version) {
            return Ok(DeleteDecision::AlreadyDeleted {
                version: target_row.version,
            });
        }
        return Err(Error::new(ErrorKind::VersionConflict(format!(
            "anime {anime_id} is already deleted at version {}, expected version {expected_version}",
            target_row.version
        ))));
    }

    if target_row.version != expected_version {
        return Err(Error::new(ErrorKind::VersionConflict(format!(
            "version conflict for anime {anime_id}: expected version {expected_version}, stored version {}",
            target_row.version
        ))));
    }

    if let Some(survivor_id) = merged_into_anime_id {
        let Some(survivor_row) = locked_by_id.get(&survivor_id) else {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "merged_into_anime_id {survivor_id} does not exist"
            ))));
        };
        if survivor_row.deleted_at.is_some() {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "merged_into_anime_id {survivor_id} is already deleted"
            ))));
        }
    }

    let next_version = target_row.version.checked_add(1).ok_or_else(|| {
        Error::new(ErrorKind::InvalidArgument(format!(
            "anime {anime_id} version {} cannot be incremented",
            target_row.version
        )))
    })?;
    Ok(DeleteDecision::Proceed { next_version })
}

/// Applies the soft-delete mutations, removes child episodes, links, and edges, and emits delete events.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper passing transaction, locked state, and audit metadata without an extra wrapper struct"
)]
async fn execute_anime_soft_delete(
    transaction: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    merged_into_anime_id: Option<Uuid>,
    next_version: i64,
    owned_page_refs: &BTreeSet<(Provider, &str)>,
    relating_rows: &[RelatingAnimePage],
    active_locked_anime_ids: &HashSet<Uuid>,
    transaction_time: DateTime<Utc>,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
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

    soft_delete_child_episodes(
        transaction,
        anime_id,
        transaction_time,
        traceparent,
        event_encoder,
    )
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
    let extra_graph_pairs: BTreeSet<(Uuid, Uuid)> = existing_graph_neighbors
        .into_iter()
        .map(|neighbor_id| (anime_id, neighbor_id))
        .collect();
    apply_source_owner_changes(
        transaction,
        SourceChangeNotification {
            source_owner_changes: &source_owner_changes,
            relating_rows,
            active_locked_anime_ids,
            page_affected_anime_ids: &BTreeSet::new(),
            extra_graph_pairs,
            transaction_time,
            traceparent,
        },
        event_encoder,
    )
    .await?;

    sqlx::query!(
        "DELETE FROM graph_edge WHERE from_id = $1 OR to_id = $1",
        anime_id
    )
    .execute(&mut **transaction)
    .await?;

    insert_outbox_event(
        transaction,
        OutboxEvent::EntityChanged {
            entity_type: EntityType::Anime,
            catalogue_change: CatalogueChange::Deleted,
            entity_id: anime_id,
            version: next_version,
            anime_id: None,
        },
        transaction_time,
        traceparent,
        event_encoder,
    )
    .await?;
    Ok(())
}

/// Soft-deletes every undeleted child episode of `anime_id`, frees its `episode_source` rows, and writes `episode.deleted`.
async fn soft_delete_child_episodes(
    transaction: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    transaction_time: DateTime<Utc>,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<(), Error> {
    let locked_episode_ids: Vec<Uuid> = sqlx::query_scalar!(
        "SELECT id
         FROM episode
         WHERE anime_id = $1 AND deleted_at IS NULL
         ORDER BY id
         FOR NO KEY UPDATE",
        anime_id,
    )
    .fetch_all(&mut **transaction)
    .await?;

    soft_delete_episodes(
        transaction,
        anime_id,
        &locked_episode_ids,
        transaction_time,
        traceparent,
        event_encoder,
    )
    .await?;
    Ok(())
}

/// Validates a batch of new works before opening a transaction.
///
/// Rejects non-`UUIDv7` work IDs, non-anime page keys, duplicate work IDs, duplicate source
/// providers within a work, and source pages claimed by multiple works in the same batch. A page
/// listed as both a source and partial source on the same work is kept only as a source.
fn validate_new_works(new_works: &[NewAnimeInput]) -> Result<Vec<ValidatedNewWork<'_>>, Error> {
    let mut seen_anime_ids = HashSet::with_capacity(new_works.len());
    let total_source_pages: usize = new_works.iter().map(|work| work.source_pages.len()).sum();
    let mut claimed_source_pages: HashMap<&PageKey, Uuid> =
        HashMap::with_capacity(total_source_pages);
    let mut validated_works = Vec::with_capacity(new_works.len());

    for new_work in new_works {
        if new_work.anime_id.get_version() != Some(Version::SortRand) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "anime_id {} must be a UUIDv7",
                new_work.anime_id
            ))));
        }
        if !seen_anime_ids.insert(new_work.anime_id) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "duplicate anime_id {} in create_anime request",
                new_work.anime_id
            ))));
        }

        let mut source_by_provider: HashMap<Provider, &PageKey> =
            HashMap::with_capacity(new_work.source_pages.len());
        let mut deduplicated_sources: BTreeSet<&PageKey> = BTreeSet::new();
        for source_page in &new_work.source_pages {
            if source_page.entity_type() != EntityType::Anime {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "source page {source_page} for anime {} must have EntityType::Anime",
                    new_work.anime_id
                ))));
            }
            if let Some(&existing_for_provider) = source_by_provider.get(&source_page.provider())
                && existing_for_provider != source_page
            {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "anime {} lists multiple source pages for provider {}: {} and {}",
                    new_work.anime_id,
                    source_page.provider(),
                    existing_for_provider,
                    source_page
                ))));
            }
            source_by_provider.insert(source_page.provider(), source_page);

            if let Some(&other_anime_id) = claimed_source_pages.get(source_page)
                && other_anime_id != new_work.anime_id
            {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "source page {source_page} is claimed by both anime {other_anime_id} and {}",
                    new_work.anime_id
                ))));
            }
            claimed_source_pages.insert(source_page, new_work.anime_id);
            deduplicated_sources.insert(source_page);
        }

        let mut deduplicated_partials: BTreeSet<&PageKey> = BTreeSet::new();
        for partial_page in &new_work.partial_source_pages {
            if partial_page.entity_type() != EntityType::Anime {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "partial source page {partial_page} for anime {} must have EntityType::Anime",
                    new_work.anime_id
                ))));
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
    let mut source_move_targets: HashMap<&PageKey, Uuid> = HashMap::with_capacity(page_moves.len());
    let mut source_target_providers: HashMap<(Uuid, Provider), &PageKey> =
        HashMap::with_capacity(page_moves.len());
    let mut partial_move_destinations: HashSet<(&PageKey, Uuid)> =
        HashSet::with_capacity(page_moves.len());
    let mut claimed_outgoing_links: HashSet<(&PageKey, Uuid)> =
        HashSet::with_capacity(page_moves.len());

    for page_move in page_moves {
        if page_move.page_key.entity_type() != EntityType::Anime {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "page move key {} must have EntityType::Anime",
                page_move.page_key
            ))));
        }
        if let Some(from_id) = page_move.from_anime_id
            && !claimed_outgoing_links.insert((&page_move.page_key, from_id))
        {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "duplicate outgoing move for page {} from anime {from_id}",
                page_move.page_key
            ))));
        }
        if page_move.is_partial_source {
            if !partial_move_destinations.insert((&page_move.page_key, page_move.to_anime_id)) {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "duplicate partial-source move for page {} to anime {}",
                    page_move.page_key, page_move.to_anime_id
                ))));
            }
        } else {
            if let Some(previous_target) =
                source_move_targets.insert(&page_move.page_key, page_move.to_anime_id)
            {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "duplicate source move for page {} (targets {previous_target} and {})",
                    page_move.page_key, page_move.to_anime_id
                ))));
            }
            if let Some(previous_page) = source_target_providers.insert(
                (page_move.to_anime_id, page_move.page_key.provider()),
                &page_move.page_key,
            ) {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "anime {} cannot receive multiple source pages for provider {}: {previous_page} and {}",
                    page_move.to_anime_id,
                    page_move.page_key.provider(),
                    page_move.page_key
                ))));
            }
        }
    }

    for &(partial_page, destination_id) in &partial_move_destinations {
        if source_move_targets.get(partial_page) == Some(&destination_id) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "page {partial_page} cannot be moved as both source and partial source of anime {destination_id}"
            ))));
        }
    }

    Ok(())
}

/// Checks each rename names two work pages of one provider, and no page twice in the batch.
///
/// A page named by two renames, or by a rename and a move, has no single place to end up,
/// and a chain such as `a -> b` with `b -> c` would depend on the order of the renames.
fn validate_page_renames(
    page_renames: &[PageRenameInput],
    page_moves: &[PageMoveInput],
) -> Result<(), Error> {
    let mut named_pages: HashSet<&PageKey> = page_moves
        .iter()
        .map(|page_move| &page_move.page_key)
        .collect();
    for page_rename in page_renames {
        let PageRenameInput {
            old_page_key,
            new_page_key,
        } = page_rename;
        for page_key in [old_page_key, new_page_key] {
            if page_key.entity_type() != EntityType::Anime {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "page rename {old_page_key} -> {new_page_key} names {page_key}, \
                     but renames take only work pages (entity type anime)"
                ))));
            }
        }
        if old_page_key.provider() != new_page_key.provider() {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "page rename {old_page_key} -> {new_page_key} changes provider from {} to {}; \
                 a rename keeps its provider, a page of another provider is linked with a move",
                old_page_key.provider(),
                new_page_key.provider()
            ))));
        }
        if old_page_key == new_page_key {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "page rename {old_page_key} -> {new_page_key} names the same page twice"
            ))));
        }
        for page_key in [old_page_key, new_page_key] {
            if !named_pages.insert(page_key) {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "page {page_key} is named by page rename {old_page_key} -> {new_page_key} \
                     and by another move or rename in the same request; each page may be \
                     named once"
                ))));
            }
        }
    }
    Ok(())
}

/// Collects the old and new page of every rename as `(provider, address)`.
fn collect_rename_pages(page_renames: &[PageRenameInput]) -> BTreeSet<(Provider, &str)> {
    page_renames
        .iter()
        .flat_map(|page_rename| [&page_rename.old_page_key, &page_rename.new_page_key])
        .map(|page_key| (page_key.provider(), page_key.address().as_str()))
        .collect()
}

/// Checks whether `page_rename` is valid against current owners and returns its affected works.
///
/// Returns `Ok(None)` when the rename was already applied (old page unlinked and new page
/// already linked to at least one work as a source or partial source).
///
/// # Errors
///
/// Returns a precondition-failed error when the old and new page are both source pages of works
/// or neither page belongs to any work.
fn check_page_rename_ownership(
    page_rename: &PageRenameInput,
    source_owners: &SourceOwnerMap,
    partial_holders: &HashMap<(Provider, &str), Vec<Uuid>>,
) -> Result<Option<Vec<Uuid>>, Error> {
    let PageRenameInput {
        old_page_key,
        new_page_key,
    } = page_rename;
    let old_owner_id = find_source_owner(
        source_owners,
        old_page_key.provider(),
        old_page_key.address().as_str(),
    );
    let new_owner_id = find_source_owner(
        source_owners,
        new_page_key.provider(),
        new_page_key.address().as_str(),
    );
    if let (Some(old_owner_id), Some(new_owner_id)) = (old_owner_id, new_owner_id) {
        return Err(Error::new(ErrorKind::PreconditionFailed(format!(
            "page {old_page_key} of work {old_owner_id} cannot be renamed to \
             {new_page_key}, since {new_page_key} is already the source page of work \
             {new_owner_id}; move one of the pages first"
        ))));
    }
    let old_partials = partial_holders
        .get(&(old_page_key.provider(), old_page_key.address().as_str()))
        .map_or(&[][..], Vec::as_slice);
    let new_partials = partial_holders
        .get(&(new_page_key.provider(), new_page_key.address().as_str()))
        .map_or(&[][..], Vec::as_slice);
    if old_owner_id.is_none() && old_partials.is_empty() {
        if new_owner_id.is_some() || !new_partials.is_empty() {
            return Ok(None);
        }
        return Err(Error::new(ErrorKind::PreconditionFailed(format!(
            "page {old_page_key} cannot be renamed to {new_page_key}, since neither page \
             belongs to any work"
        ))));
    }
    Ok(Some(
        old_owner_id
            .into_iter()
            .chain(old_partials.iter().copied())
            .collect(),
    ))
}

/// Checks each rename against the current links and skips renames already applied.
///
/// # Errors
///
/// Returns a precondition-failed error when the old and new page of a rename are both source
/// pages of works or neither page belongs to any work, or a database error when a query fails.
async fn plan_page_renames<'a>(
    transaction: &mut Transaction<'_, Postgres>,
    page_renames: &'a [PageRenameInput],
) -> Result<PageRenamePlan<'a>, Error> {
    let mut rename_plan = PageRenamePlan {
        pending_renames: Vec::with_capacity(page_renames.len()),
        affected_anime_ids: BTreeSet::new(),
    };
    if page_renames.is_empty() {
        return Ok(rename_plan);
    }
    let rename_pages = collect_rename_pages(page_renames);
    let source_owners = read_current_source_owners(transaction, &rename_pages).await?;
    let partial_holders = read_partial_holders_by_page(transaction, &rename_pages).await?;

    for page_rename in page_renames {
        if let Some(affected_ids) =
            check_page_rename_ownership(page_rename, &source_owners, &partial_holders)?
        {
            rename_plan.affected_anime_ids.extend(affected_ids);
            rename_plan.pending_renames.push(page_rename);
        }
    }
    Ok(rename_plan)
}

/// Validates `create_anime_ids` for [`relink_pages`] and returns them in sorted order.
///
/// Every ID must be a unique `UUIDv7` that receives at least one non-partial source page move
/// in `page_moves` and is not named as a `from_anime_id`, so a relink can never commit a work
/// with no source pages.
fn validate_relink_create_anime_ids(
    create_anime_ids: &[Uuid],
    page_moves: &[PageMoveInput],
) -> Result<Vec<Uuid>, Error> {
    if create_anime_ids.is_empty() {
        return Ok(Vec::new());
    }
    let source_receivers: HashSet<Uuid> = page_moves
        .iter()
        .filter(|page_move| !page_move.is_partial_source)
        .map(|page_move| page_move.to_anime_id)
        .collect();
    let outgoing_works: HashSet<Uuid> = page_moves
        .iter()
        .filter_map(|page_move| page_move.from_anime_id)
        .collect();
    let mut sorted_ids = BTreeSet::new();
    for &anime_id in create_anime_ids {
        if anime_id.get_version() != Some(Version::SortRand) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "create_anime_ids entry {anime_id} must be a UUIDv7"
            ))));
        }
        if !sorted_ids.insert(anime_id) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "duplicate anime_id {anime_id} in relink_pages create_anime_ids"
            ))));
        }
        if !source_receivers.contains(&anime_id) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "create_anime_ids entry {anime_id} must receive at least one source page move"
            ))));
        }
        if outgoing_works.contains(&anime_id) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "create_anime_ids entry {anime_id} cannot also be a from_anime_id"
            ))));
        }
    }
    Ok(sorted_ids.into_iter().collect())
}

/// Inserts unmerged work rows for `sorted_anime_ids`, skipping works that already exist.
async fn insert_unmerged_anime_rows(
    transaction: &mut Transaction<'_, Postgres>,
    sorted_anime_ids: &[Uuid],
    transaction_time: DateTime<Utc>,
) -> Result<Vec<Uuid>, Error> {
    if sorted_anime_ids.is_empty() {
        return Ok(Vec::new());
    }
    let inserted_anime_ids: Vec<Uuid> = sqlx::query_scalar!(
        "INSERT INTO anime (id, created_at, updated_at)
         SELECT anime_id, $2, $2
         FROM UNNEST($1::uuid[]) AS entry(anime_id)
         ON CONFLICT (id) DO NOTHING
         RETURNING id",
        sorted_anime_ids,
        transaction_time,
    )
    .fetch_all(&mut **transaction)
    .await?;
    Ok(inserted_anime_ids)
}

/// Reads the works holding each page as a partial source, keyed by `(provider, address)`.
async fn read_partial_holders_by_page<'a>(
    transaction: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &'a str)>,
) -> Result<HashMap<(Provider, &'a str), Vec<Uuid>>, Error> {
    let partial_links = read_current_partial_links(transaction, anime_pages).await?;
    let mut holders_by_page: HashMap<(Provider, &'a str), Vec<Uuid>> = HashMap::new();
    for &(provider, address) in anime_pages {
        for (&(anime_id, link_provider), addresses) in &partial_links {
            if link_provider == provider && addresses.contains(address) {
                holders_by_page
                    .entry((provider, address))
                    .or_default()
                    .push(anime_id);
            }
        }
    }
    Ok(holders_by_page)
}

/// Moves every row naming each rename's old page key to its new key.
///
/// Runs one statement per table over all renames. Where an entity already holds a row naming
/// the new key, the old row is deleted instead, so the entity keeps one row; a work's partial
/// link to the new page is dropped once the new page is its source. Every rename keeps its
/// provider, so only the address column changes.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn apply_page_renames(
    transaction: &mut Transaction<'_, Postgres>,
    pending_renames: &[&PageRenameInput],
) -> Result<(), Error> {
    if pending_renames.is_empty() {
        return Ok(());
    }
    let mut provider_names = Vec::with_capacity(pending_renames.len());
    let mut old_addresses = Vec::with_capacity(pending_renames.len());
    let mut new_addresses = Vec::with_capacity(pending_renames.len());
    for page_rename in pending_renames {
        provider_names.push(page_rename.old_page_key.provider().as_str());
        old_addresses.push(page_rename.old_page_key.address().as_str());
        new_addresses.push(page_rename.new_page_key.address().as_str());
    }
    let provider_names = provider_names.as_slice();
    let old_addresses = old_addresses.as_slice();
    let new_addresses = new_addresses.as_slice();

    sqlx::query!(
        "UPDATE anime_source link
         SET address = renamed.new_address
         FROM UNNEST($1::text[], $2::text[], $3::text[])
              AS renamed(provider, old_address, new_address)
         WHERE link.provider = renamed.provider
           AND link.entity_type = 'anime'
           AND link.address = renamed.old_address",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;

    // Clears the partial links the rename would duplicate, before the update below moves
    // the rest. The first branch drops a work's link to the old page when the work already
    // links the new page as a partial source, so the work keeps one link. The second drops a
    // work's partial link to either page once the new page is that work's source, as the
    // source update above has just made it, since a work never holds one page in both roles.
    sqlx::query!(
        "DELETE FROM anime_partial_source link
         USING UNNEST($1::text[], $2::text[], $3::text[])
               AS renamed(provider, old_address, new_address)
         WHERE link.provider = renamed.provider
           AND link.entity_type = 'anime'
           AND (
               (link.address = renamed.old_address
                AND EXISTS (
                    SELECT 1 FROM anime_partial_source kept
                    WHERE kept.anime_id = link.anime_id
                      AND kept.provider = renamed.provider
                      AND kept.entity_type = 'anime'
                      AND kept.address = renamed.new_address
                ))
               OR (link.address IN (renamed.old_address, renamed.new_address)
                   AND EXISTS (
                       SELECT 1 FROM anime_source source
                       WHERE source.anime_id = link.anime_id
                         AND source.provider = renamed.provider
                         AND source.entity_type = 'anime'
                         AND source.address = renamed.new_address
                   ))
           )",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;
    sqlx::query!(
        "UPDATE anime_partial_source link
         SET address = renamed.new_address
         FROM UNNEST($1::text[], $2::text[], $3::text[])
              AS renamed(provider, old_address, new_address)
         WHERE link.provider = renamed.provider
           AND link.entity_type = 'anime'
           AND link.address = renamed.old_address",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;

    rename_statistics_history(transaction, provider_names, old_addresses, new_addresses).await?;
    rename_relation_targets(transaction, provider_names, old_addresses, new_addresses).await?;
    rename_character_appearances(transaction, provider_names, old_addresses, new_addresses).await
}

/// Moves the statistics history of each old page to its new page.
///
/// A fetch time the new page already has a row for keeps that row.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn rename_statistics_history(
    transaction: &mut Transaction<'_, Postgres>,
    provider_names: &[&str],
    old_addresses: &[&str],
    new_addresses: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "WITH moved AS (
             DELETE FROM provider_page_statistics_history history
             USING UNNEST($1::text[], $2::text[], $3::text[])
                   AS renamed(provider, old_address, new_address)
             WHERE history.provider = renamed.provider
               AND history.entity_type = 'anime'
               AND history.address = renamed.old_address
             RETURNING history.*, renamed.new_address
         )
         INSERT INTO provider_page_statistics_history (
             provider, entity_type, address, fetched_at, score, scored_by, members, favorites,
             rank, popularity
         )
         SELECT provider, entity_type, new_address, fetched_at, score, scored_by, members,
                favorites, rank, popularity
         FROM moved
         ON CONFLICT (provider, entity_type, address, fetched_at) DO NOTHING",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;
    Ok(())
}

/// Moves relations naming each old page to its new page.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn rename_relation_targets(
    transaction: &mut Transaction<'_, Postgres>,
    provider_names: &[&str],
    old_addresses: &[&str],
    new_addresses: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "DELETE FROM anime_related_anime relation
         USING UNNEST($1::text[], $2::text[], $3::text[])
               AS renamed(provider, old_address, new_address)
         WHERE relation.to_page_provider = renamed.provider
           AND relation.to_page_address = renamed.old_address
           AND EXISTS (
               SELECT 1 FROM anime_related_anime kept
               WHERE kept.from_anime_id = relation.from_anime_id
                 AND kept.provider = relation.provider
                 AND kept.relation_type = relation.relation_type
                 AND kept.to_page_provider = renamed.provider
                 AND kept.to_page_address = renamed.new_address
           )",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;
    sqlx::query!(
        "UPDATE anime_related_anime relation
         SET to_page_address = renamed.new_address
         FROM UNNEST($1::text[], $2::text[], $3::text[])
              AS renamed(provider, old_address, new_address)
         WHERE relation.to_page_provider = renamed.provider
           AND relation.to_page_address = renamed.old_address",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;
    Ok(())
}

/// Moves character appearances naming each old page to its new page.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn rename_character_appearances(
    transaction: &mut Transaction<'_, Postgres>,
    provider_names: &[&str],
    old_addresses: &[&str],
    new_addresses: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "DELETE FROM character_animeography appearance
         USING UNNEST($1::text[], $2::text[], $3::text[])
               AS renamed(provider, old_address, new_address)
         WHERE appearance.anime_page_provider = renamed.provider
           AND appearance.anime_page_address = renamed.old_address
           AND EXISTS (
               SELECT 1 FROM character_animeography kept
               WHERE kept.character_id = appearance.character_id
                 AND kept.anime_page_provider = renamed.provider
                 AND kept.anime_page_address = renamed.new_address
           )",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;
    sqlx::query!(
        "UPDATE character_animeography appearance
         SET anime_page_address = renamed.new_address
         FROM UNNEST($1::text[], $2::text[], $3::text[])
              AS renamed(provider, old_address, new_address)
         WHERE appearance.anime_page_provider = renamed.provider
           AND appearance.anime_page_address = renamed.old_address",
        provider_names as &[&str],
        old_addresses as &[&str],
        new_addresses as &[&str],
    )
    .execute(&mut **transaction)
    .await?;
    Ok(())
}

/// Collects every `(provider, address)` referenced by `works` in sorted order.
fn collect_work_pages<'a, W: Borrow<ValidatedNewWork<'a>>>(
    works: &[W],
) -> BTreeSet<(Provider, &'a str)> {
    works
        .iter()
        .map(Borrow::borrow)
        .flat_map(|validated_work| {
            validated_work
                .source_pages
                .iter()
                .chain(&validated_work.partial_source_pages)
        })
        .map(|page_key| (page_key.provider(), page_key.address().as_str()))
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

/// Splits `(anime_id, provider, address)` triples into three parallel vectors in a single pass.
fn unzip_anime_page_links<'a>(
    page_links: &[(Uuid, Provider, &'a str)],
) -> (Vec<Uuid>, Vec<&'static str>, Vec<&'a str>) {
    let mut anime_ids = Vec::with_capacity(page_links.len());
    let mut provider_names = Vec::with_capacity(page_links.len());
    let mut page_addresses = Vec::with_capacity(page_links.len());
    for &(anime_id, provider, address) in page_links {
        anime_ids.push(anime_id);
        provider_names.push(provider.as_str());
        page_addresses.push(address);
    }
    (anime_ids, provider_names, page_addresses)
}

/// Inserts batched `anime_source` rows from `(anime_id, provider, address)` triples.
async fn insert_anime_source_links(
    transaction: &mut Transaction<'_, Postgres>,
    source_links: &[(Uuid, Provider, &str)],
) -> Result<(), Error> {
    if source_links.is_empty() {
        return Ok(());
    }
    let (anime_ids, provider_names, page_addresses) = unzip_anime_page_links(source_links);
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
    Ok(())
}

/// Inserts batched `anime_partial_source` rows, ignoring links that already exist.
async fn insert_anime_partial_source_links(
    transaction: &mut Transaction<'_, Postgres>,
    partial_links: &[(Uuid, Provider, &str)],
) -> Result<(), Error> {
    if partial_links.is_empty() {
        return Ok(());
    }
    let (anime_ids, provider_names, page_addresses) = unzip_anime_page_links(partial_links);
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
    Ok(())
}

/// Inserts `anime_source` and `anime_partial_source` links for newly created works.
async fn insert_created_work_links<'a>(
    transaction: &mut Transaction<'_, Postgres>,
    created_works: &[&ValidatedNewWork<'a>],
) -> Result<SourceOwnerChanges<'a>, Error> {
    let source_capacity: usize = created_works
        .iter()
        .map(|work| work.source_pages.len())
        .sum();
    let partial_capacity: usize = created_works
        .iter()
        .map(|work| work.partial_source_pages.len())
        .sum();
    let mut source_links = Vec::with_capacity(source_capacity);
    let mut partial_links = Vec::with_capacity(partial_capacity);
    let mut source_owner_changes: SourceOwnerChanges<'a> = BTreeMap::new();

    for created_work in created_works {
        for source_page in &created_work.source_pages {
            let provider = source_page.provider();
            let page_address = source_page.address().as_str();
            source_links.push((created_work.anime_id, provider, page_address));
            source_owner_changes.insert(
                (provider, page_address),
                SourceOwnerChange {
                    previous_owner_id: None,
                    next_owner_id: Some(created_work.anime_id),
                },
            );
        }
        for partial_page in &created_work.partial_source_pages {
            partial_links.push((
                created_work.anime_id,
                partial_page.provider(),
                partial_page.address().as_str(),
            ));
        }
    }

    if !source_links.is_empty() {
        let (source_providers, source_addresses): (Vec<&str>, Vec<&str>) = source_links
            .iter()
            .map(|&(_, provider, address)| (provider.as_str(), address))
            .unzip();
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
            return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                "source page {}:anime:{} is already owned by anime {}",
                conflict_row.provider, conflict_row.address, conflict_row.anime_id
            ))));
        }
        insert_anime_source_links(transaction, &source_links).await?;
    }

    insert_anime_partial_source_links(transaction, &partial_links).await?;

    Ok(source_owner_changes)
}

/// Locks existing undeleted works in `sorted_anime_ids` in ascending ID order.
async fn lock_active_existing_anime_rows(
    transaction: &mut Transaction<'_, Postgres>,
    sorted_anime_ids: &[Uuid],
) -> Result<HashSet<Uuid>, Error> {
    if sorted_anime_ids.is_empty() {
        return Ok(HashSet::new());
    }
    let locked_ids = sqlx::query_scalar!(
        "SELECT id
         FROM anime
         WHERE id = ANY($1)
           AND deleted_at IS NULL
         ORDER BY id
         FOR NO KEY UPDATE",
        sorted_anime_ids,
    )
    .fetch_all(&mut **transaction)
    .await?;
    Ok(locked_ids.into_iter().collect())
}

/// Locks referenced and relating works together in ascending ID order and verifies referenced works are active.
async fn lock_anime_rows_for_relink(
    transaction: &mut Transaction<'_, Postgres>,
    referenced_anime_ids: &[Uuid],
    relating_rows: &[RelatingAnimePage],
) -> Result<HashSet<Uuid>, Error> {
    let mut ids_to_lock: BTreeSet<Uuid> = referenced_anime_ids.iter().copied().collect();
    for relating_row in relating_rows {
        ids_to_lock.insert(relating_row.from_anime_id);
    }
    let ordered_lock_ids: Vec<Uuid> = ids_to_lock.into_iter().collect();
    let locked_rows = sqlx::query!(
        "SELECT id, deleted_at
         FROM anime
         WHERE id = ANY($1)
         ORDER BY id
         FOR NO KEY UPDATE",
        &ordered_lock_ids,
    )
    .fetch_all(&mut **transaction)
    .await?;

    let mut status_by_id = HashMap::with_capacity(locked_rows.len());
    let mut active_locked_ids = HashSet::with_capacity(locked_rows.len());
    for anime_row in locked_rows {
        if anime_row.deleted_at.is_none() {
            active_locked_ids.insert(anime_row.id);
        }
        status_by_id.insert(anime_row.id, anime_row.deleted_at);
    }

    for &anime_id in referenced_anime_ids {
        match status_by_id.get(&anime_id) {
            None => {
                return Err(Error::new(ErrorKind::NotFound(Some(format!(
                    "anime {anime_id} not found"
                )))));
            }
            Some(Some(_)) => {
                return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                    "anime {anime_id} is already deleted"
                ))));
            }
            Some(None) => {}
        }
    }
    Ok(active_locked_ids)
}

/// Reads the current `anime_source` owner of each page in `anime_pages`.
async fn read_current_source_owners(
    transaction: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &str)>,
) -> Result<SourceOwnerMap, Error> {
    let (provider_names, page_addresses): (Vec<&str>, Vec<&str>) = anime_pages
        .iter()
        .map(|(provider, address)| (provider.as_str(), *address))
        .unzip();
    let source_rows = sqlx::query!(
        r#"
        SELECT link.provider AS "provider!: Provider", link.address, link.anime_id
        FROM anime_source link
        JOIN UNNEST($1::text[], $2::text[]) AS target(provider, address)
          ON link.provider = target.provider
         AND link.entity_type = 'anime'
         AND link.address = target.address
        "#,
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .fetch_all(&mut **transaction)
    .await?;

    let mut owners_by_provider: SourceOwnerMap = HashMap::new();
    for source_row in source_rows {
        owners_by_provider
            .entry(source_row.provider)
            .or_default()
            .insert(source_row.address, source_row.anime_id);
    }
    Ok(owners_by_provider)
}

/// Reads all current `anime_partial_source` links for `anime_pages`.
async fn read_current_partial_links(
    transaction: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &str)>,
) -> Result<PartialLinkMap, Error> {
    let (provider_names, page_addresses): (Vec<&str>, Vec<&str>) = anime_pages
        .iter()
        .map(|(provider, address)| (provider.as_str(), *address))
        .unzip();
    let partial_rows = sqlx::query!(
        r#"
        SELECT link.anime_id, link.provider AS "provider!: Provider", link.address
        FROM anime_partial_source link
        JOIN UNNEST($1::text[], $2::text[]) AS target(provider, address)
          ON link.provider = target.provider
         AND link.entity_type = 'anime'
         AND link.address = target.address
        "#,
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .fetch_all(&mut **transaction)
    .await?;

    let mut links_by_work: PartialLinkMap = HashMap::new();
    for partial_row in partial_rows {
        links_by_work
            .entry((partial_row.anime_id, partial_row.provider))
            .or_default()
            .insert(partial_row.address);
    }
    Ok(links_by_work)
}

/// Looks up the current `anime_source` owner without allocating.
fn find_source_owner(
    current_source_owners: &SourceOwnerMap,
    provider: Provider,
    address: &str,
) -> Option<Uuid> {
    current_source_owners
        .get(&provider)
        .and_then(|by_address| by_address.get(address))
        .copied()
}

/// Checks whether `anime_id` holds `(provider, address)` as a partial source without allocating.
fn has_partial_link(
    current_partial_links: &PartialLinkMap,
    anime_id: Uuid,
    provider: Provider,
    address: &str,
) -> bool {
    current_partial_links
        .get(&(anime_id, provider))
        .is_some_and(|addresses| addresses.contains(address))
}

/// Computes the exact source and partial-source mutations for `page_moves`.
fn build_relink_mutation_plan<'a>(
    page_moves: &'a [PageMoveInput],
    current_source_owners: &SourceOwnerMap,
    current_partial_links: &PartialLinkMap,
) -> Result<RelinkMutationPlan<'a>, Error> {
    let mut mutation_plan = RelinkMutationPlan::with_capacity(page_moves.len());
    let mut post_batch_source_owners: HashMap<(Provider, &'a str), Option<Uuid>> =
        HashMap::with_capacity(page_moves.len());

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
    current_source_owners: &SourceOwnerMap,
    current_partial_links: &PartialLinkMap,
    mutation_plan: &mut RelinkMutationPlan<'a>,
    post_batch_source_owners: &mut HashMap<(Provider, &'a str), Option<Uuid>>,
) -> Result<(), Error> {
    for page_move in page_moves.iter().filter(|entry| !entry.is_partial_source) {
        let provider = page_move.page_key.provider();
        let page_address = page_move.page_key.address().as_str();
        let current_owner = find_source_owner(current_source_owners, provider, page_address);
        let destination_holds_partial = has_partial_link(
            current_partial_links,
            page_move.to_anime_id,
            provider,
            page_address,
        );
        let mut destination_partial_already_removed = false;

        match current_owner {
            Some(owner_id) if owner_id == page_move.to_anime_id => {
                post_batch_source_owners.insert((provider, page_address), Some(owner_id));
                continue;
            }
            Some(actual_owner) => {
                if page_move.from_anime_id != Some(actual_owner) {
                    let expected_description = page_move.from_anime_id.map_or_else(
                        || "unowned".to_owned(),
                        |from_id| format!("anime {from_id}"),
                    );
                    return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                        "source page {} is owned by anime {actual_owner}, expected {expected_description}",
                        page_move.page_key
                    ))));
                }
                mutation_plan
                    .removed_source_pages
                    .push((provider, page_address));
                mutation_plan.affected_anime_ids.insert(actual_owner);
            }
            None => {
                if let Some(from_id) = page_move.from_anime_id {
                    let source_holds_partial =
                        has_partial_link(current_partial_links, from_id, provider, page_address);
                    if !source_holds_partial {
                        return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                            "page {} is not linked to anime {from_id}",
                            page_move.page_key
                        ))));
                    }
                    mutation_plan
                        .removed_partial_links
                        .push((from_id, provider, page_address));
                    mutation_plan.affected_anime_ids.insert(from_id);
                    if from_id == page_move.to_anime_id {
                        destination_partial_already_removed = true;
                    }
                }
            }
        }

        if destination_holds_partial && !destination_partial_already_removed {
            mutation_plan.removed_partial_links.push((
                page_move.to_anime_id,
                provider,
                page_address,
            ));
        }
        mutation_plan
            .added_source_links
            .push((page_move.to_anime_id, provider, page_address));
        mutation_plan
            .affected_anime_ids
            .insert(page_move.to_anime_id);
        mutation_plan.source_owner_changes.insert(
            (provider, page_address),
            SourceOwnerChange {
                previous_owner_id: current_owner,
                next_owner_id: Some(page_move.to_anime_id),
            },
        );
        post_batch_source_owners.insert((provider, page_address), Some(page_move.to_anime_id));
    }
    Ok(())
}

/// Plans every partial-source link, move, or source-to-partial demotion in `page_moves`.
fn plan_partial_moves<'a>(
    page_moves: &'a [PageMoveInput],
    current_source_owners: &SourceOwnerMap,
    current_partial_links: &PartialLinkMap,
    mutation_plan: &mut RelinkMutationPlan<'a>,
    post_batch_source_owners: &mut HashMap<(Provider, &'a str), Option<Uuid>>,
) -> Result<(), Error> {
    for page_move in page_moves.iter().filter(|entry| entry.is_partial_source) {
        let provider = page_move.page_key.provider();
        let page_address = page_move.page_key.address().as_str();
        let current_owner = find_source_owner(current_source_owners, provider, page_address);
        let planned_owner = post_batch_source_owners
            .get(&(provider, page_address))
            .copied()
            .unwrap_or(current_owner);
        let destination_holds_partial = has_partial_link(
            current_partial_links,
            page_move.to_anime_id,
            provider,
            page_address,
        );

        if let Some(demoted_from_id) = current_owner
            && page_move.from_anime_id == Some(demoted_from_id)
            && !post_batch_source_owners.contains_key(&(provider, page_address))
        {
            mutation_plan
                .removed_source_pages
                .push((provider, page_address));
            mutation_plan.source_owner_changes.insert(
                (provider, page_address),
                SourceOwnerChange {
                    previous_owner_id: Some(demoted_from_id),
                    next_owner_id: None,
                },
            );
            post_batch_source_owners.insert((provider, page_address), None);
            mutation_plan.affected_anime_ids.insert(demoted_from_id);
            if !destination_holds_partial {
                mutation_plan.added_partial_links.push((
                    page_move.to_anime_id,
                    provider,
                    page_address,
                ));
                mutation_plan
                    .affected_anime_ids
                    .insert(page_move.to_anime_id);
            }
            continue;
        }

        if planned_owner == Some(page_move.to_anime_id) {
            return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                "page {} is already a source page of anime {} and cannot also be its partial source",
                page_move.page_key, page_move.to_anime_id
            ))));
        }

        if let Some(from_id) = page_move.from_anime_id {
            if from_id == page_move.to_anime_id {
                if destination_holds_partial {
                    continue;
                }
                return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                    "page {} is not linked to anime {from_id}",
                    page_move.page_key
                ))));
            }
            let source_holds_partial =
                has_partial_link(current_partial_links, from_id, provider, page_address);
            if source_holds_partial {
                mutation_plan
                    .removed_partial_links
                    .push((from_id, provider, page_address));
                mutation_plan.affected_anime_ids.insert(from_id);
            } else if destination_holds_partial {
                continue;
            } else {
                return Err(Error::new(ErrorKind::PreconditionFailed(format!(
                    "partial-source page {} is not linked to anime {from_id}",
                    page_move.page_key
                ))));
            }
        }

        if !destination_holds_partial {
            mutation_plan
                .added_partial_links
                .push((page_move.to_anime_id, provider, page_address));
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
        let (provider_names, page_addresses): (Vec<&str>, Vec<&str>) = mutation_plan
            .removed_source_pages
            .iter()
            .map(|&(provider, address)| (provider.as_str(), address))
            .unzip();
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
        let (anime_ids, provider_names, page_addresses) =
            unzip_anime_page_links(&mutation_plan.removed_partial_links);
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
    insert_anime_source_links(transaction, &mutation_plan.added_source_links).await?;
    insert_anime_partial_source_links(transaction, &mutation_plan.added_partial_links).await
}

/// Updates versions, outbox events, character edges, and anime graph pairs for source-page changes.
///
/// A work losing a source page also loses the episode pages and list entries its episodes
/// held from that page, so the gaining work can link them ([`release_lost_source_episodes`]).
async fn apply_source_owner_changes(
    transaction: &mut Transaction<'_, Postgres>,
    notification: SourceChangeNotification<'_>,
    event_encoder: &impl EventEncoder,
) -> Result<(), Error> {
    let mut relating_anime_ids = BTreeSet::new();
    let mut affected_pairs = notification.extra_graph_pairs;

    for relating_row in notification.relating_rows {
        if !notification
            .active_locked_anime_ids
            .contains(&relating_row.from_anime_id)
        {
            continue;
        }
        if let Some(&owner_change) = notification.source_owner_changes.get(&(
            relating_row.to_page_provider,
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

    let lost_sources: Vec<(Uuid, Provider)> = notification
        .source_owner_changes
        .iter()
        .filter_map(|(&(provider, _), owner_change)| {
            owner_change
                .previous_owner_id
                .map(|previous_owner_id| (previous_owner_id, provider))
        })
        .collect();
    release_lost_source_episodes(transaction, &lost_sources).await?;

    let anime_ids_to_bump: Vec<Uuid> = notification
        .page_affected_anime_ids
        .union(&relating_anime_ids)
        .copied()
        .collect();
    bump_anime_versions_and_notify(
        transaction,
        &anime_ids_to_bump,
        &relating_anime_ids,
        notification.transaction_time,
        notification.traceparent,
        event_encoder,
    )
    .await?;

    let changed_source_pages: BTreeSet<(Provider, &str)> =
        notification.source_owner_changes.keys().copied().collect();
    notify_characters_naming_anime_pages(
        transaction,
        &changed_source_pages,
        notification.transaction_time,
        notification.traceparent,
        event_encoder,
    )
    .await?;

    if !affected_pairs.is_empty() {
        recompute_anime_pair_graph_edges(transaction, affected_pairs).await?;
    }

    Ok(())
}

/// Reads all `(provider, address)` source pages currently held by `anime_id` in sorted order.
async fn read_anime_source_pages(
    transaction: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<(Provider, String)>, Error> {
    let source_rows = sqlx::query!(
        r#"
        SELECT provider AS "provider!: Provider", address
        FROM anime_source
        WHERE anime_id = $1
        ORDER BY provider, address
        "#,
        anime_id,
    )
    .fetch_all(&mut **transaction)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("provider of a source page of anime {anime_id}"),
        )
    })?;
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
    fn validate_new_works_rejects_invalid_ids_and_pages() {
        let first_id = Uuid::now_v7();
        let second_id = Uuid::now_v7();
        let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "21");
        let second_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "22");
        let episode_page = build_page_key(Provider::Mal, EntityType::Episode, "21:1");

        let random_uuid =
            Uuid::parse_str("550e8400-e29b-41d4-a716-446655440000").expect("valid UUID");
        for invalid_id in [Uuid::nil(), random_uuid] {
            let uuid_version_error = validate_new_works(&[NewAnimeInput {
                anime_id: invalid_id,
                source_pages: vec![mal_page.clone()],
                partial_source_pages: Vec::new(),
            }])
            .err()
            .expect("non-UUIDv7 anime_id rejected");
            assert!(uuid_version_error.is_invalid_argument());
            assert!(uuid_version_error.to_string().contains("UUIDv7"));
        }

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
    fn validate_page_moves_rejects_non_anime_and_duplicate_targets() {
        let first_id = Uuid::now_v7();
        let second_id = Uuid::now_v7();
        let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "21");
        let second_mal_page = build_page_key(Provider::Mal, EntityType::Anime, "22");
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

        let duplicate_provider_target_error = validate_page_moves(&[
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: false,
            },
            PageMoveInput {
                page_key: second_mal_page,
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: false,
            },
        ])
        .unwrap_err();
        assert!(duplicate_provider_target_error.is_invalid_argument());
        assert!(
            duplicate_provider_target_error
                .to_string()
                .contains("multiple source pages for provider mal")
        );

        let duplicate_partial_error = validate_page_moves(&[
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: true,
            },
            PageMoveInput {
                page_key: mal_page,
                from_anime_id: None,
                to_anime_id: first_id,
                is_partial_source: true,
            },
        ])
        .unwrap_err();
        assert!(duplicate_partial_error.is_invalid_argument());
    }

    #[test]
    fn validate_page_moves_rejects_duplicate_outgoing_and_mixed_roles() {
        let first_id = Uuid::now_v7();
        let second_id = Uuid::now_v7();
        let third_id = Uuid::now_v7();
        let mal_page = build_page_key(Provider::Mal, EntityType::Anime, "21");

        let duplicate_outgoing_partial_error = validate_page_moves(&[
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: Some(first_id),
                to_anime_id: second_id,
                is_partial_source: true,
            },
            PageMoveInput {
                page_key: mal_page.clone(),
                from_anime_id: Some(first_id),
                to_anime_id: third_id,
                is_partial_source: true,
            },
        ])
        .unwrap_err();
        assert!(duplicate_outgoing_partial_error.is_invalid_argument());
        assert!(
            duplicate_outgoing_partial_error
                .to_string()
                .contains("duplicate outgoing move")
        );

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

    #[test]
    fn validate_delete_state_handles_version_overflow_and_decisions() {
        let anime_id = Uuid::now_v7();
        let active_max_rows = HashMap::from([(
            anime_id,
            LockedAnimeRow {
                id: anime_id,
                version: i64::MAX,
                deleted_at: None,
                merged_into_anime_id: None,
            },
        )]);
        let overflow_error = validate_delete_state(&active_max_rows, anime_id, i64::MAX, None)
            .expect_err("i64::MAX version cannot be incremented");
        assert!(overflow_error.is_invalid_argument());
        assert!(overflow_error.to_string().contains("cannot be incremented"));

        let deleted_max_rows = HashMap::from([(
            anime_id,
            LockedAnimeRow {
                id: anime_id,
                version: i64::MAX,
                deleted_at: Some(Utc::now()),
                merged_into_anime_id: None,
            },
        )]);
        let retry_conflict = validate_delete_state(&deleted_max_rows, anime_id, i64::MAX, None)
            .expect_err("expected_version i64::MAX must not saturate to match stored i64::MAX");
        assert!(retry_conflict.is_version_conflict());
    }
}
