//! Persistence helpers for work relations, source material, and companies.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use chrono::{DateTime, Utc};
use echora_domain::{EntityType, PageKey, Provider};
use event_bus::{CatalogueChange, catalogue_subject};
use sqlx::{PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::anime_relation_type::invert_anime_relation_type;
use crate::error::Error;
use crate::graph_projection::{
    recompute_anime_pair_graph_edges, sync_company_graph_edges, sync_source_material_graph_edges,
};
use crate::provider_page::PageSource;

/// One provider's statement that a work relates to a target page, stored in
/// `anime_related_anime`.
///
/// The statement is kept as the provider made it. The target work is the one holding the page
/// when the relation is read, and `graph_edge` holds the one type picked for the two works, so
/// this records the type the provider gave, not a type chosen across providers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeRelationInput {
    /// The provider whose page states the relation.
    pub provider: Provider,
    /// Canonical `anime_relation_type` lookup value the provider gives.
    pub relation_type: String,
    /// The target work's page, with the URL and title the provider gives for it.
    ///
    /// The page keeps that URL and title until a work holds the page.
    pub target_page_source: PageSource,
}

/// External cross-reference identifying a `source_material` row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceMaterialXrefInput {
    /// Canonical `provider` lookup value.
    pub provider: String,
    /// Provider-local identifier for the source material.
    pub external_id: String,
    /// Canonical provider URL for the source material.
    pub url: String,
    /// The title the provider's page gives, when the save knows it.
    ///
    /// A character's mangaography gives it, so a page no work has related yet reads with a
    /// title; a work's save leaves it out, since its source material holds the title.
    pub title: Option<String>,
}

/// Related source material entry and its link to the anime.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimeSourceMaterialInput {
    /// Canonical `source_material_relation_type` lookup value.
    pub relation_type: String,
    /// Primary title.
    pub title: String,
    /// English title, if known.
    pub title_english: Option<String>,
    /// Japanese title, if known.
    pub title_japanese: Option<String>,
    /// Canonical `source_material_type` lookup value.
    pub source_material_type: String,
    /// Publication status (`anime_status` lookup value), if known.
    pub status: Option<String>,
    /// Score (`0.0..=10.0`), if known.
    pub score: Option<f64>,
    /// Chapter count (`>= 0`), if known.
    pub chapters: Option<i32>,
    /// Volume count (`>= 0`), if known.
    pub volumes: Option<i32>,
    /// Image URLs stored in `source_material_image`.
    pub images: Vec<String>,
    /// Cross-references used to match or create the `source_material` row.
    pub xrefs: Vec<SourceMaterialXrefInput>,
}

/// External cross-reference identifying a `company` row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompanyXrefInput {
    /// Canonical `provider` lookup value.
    pub provider: String,
    /// Canonical company page URL on `provider`.
    pub url: String,
}

/// Company entry and its roles on an anime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeCompanyInput {
    /// Company display name.
    pub name: String,
    /// Optional company description.
    pub description: Option<String>,
    /// Canonical `company_role` lookup values held on this work.
    pub roles: Vec<String>,
    /// Cross-references used to match or create the `company` row.
    pub xrefs: Vec<CompanyXrefInput>,
}

/// Relations, source material, and companies saved with a work.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimeRelationsAndGraphInput {
    /// Each provider's statements that the work relates to another work's page.
    pub relations: Vec<AnimeRelationInput>,
    /// Linked source materials.
    pub source_materials: Vec<AnimeSourceMaterialInput>,
    /// Linked companies.
    pub companies: Vec<AnimeCompanyInput>,
}

/// Validates relations, source materials, and companies.
///
/// # Errors
///
/// Returns an invalid-argument error when relation types, scores, counts, or
/// cross-references are invalid.
pub(crate) fn validate_relations_and_graph(
    input: &AnimeRelationsAndGraphInput,
) -> Result<(), Error> {
    for relation in &input.relations {
        invert_anime_relation_type(&relation.relation_type)?;
        let target_page_key = &relation.target_page_source.page_key;
        if target_page_key.entity_type() != EntityType::Anime {
            return Err(Error::invalid_argument(format!(
                "relation from {} targets {target_page_key}, which is not a work page",
                relation.provider
            )));
        }
    }

    validate_source_materials(&input.source_materials)?;
    validate_companies(&input.companies)?;
    Ok(())
}

/// Checks the related source material of a work save.
///
/// # Errors
///
/// Returns an invalid-argument error for a blank title, type or relation type, a score outside
/// 0 to 10, a negative count, or no valid cross-reference.
fn validate_source_materials(source_materials: &[AnimeSourceMaterialInput]) -> Result<(), Error> {
    for material in source_materials {
        if material.title.trim().is_empty()
            || material.source_material_type.trim().is_empty()
            || material.relation_type.trim().is_empty()
        {
            return Err(Error::invalid_argument(
                "source_material requires non-empty title, type, and relation_type",
            ));
        }
        if let Some(score) = material.score
            && (!(0.0..=10.0).contains(&score) || score.is_nan())
        {
            return Err(Error::invalid_argument(
                "source_material score must be between 0 and 10",
            ));
        }
        if [material.chapters, material.volumes]
            .into_iter()
            .flatten()
            .any(|count| count < 0)
        {
            return Err(Error::invalid_argument(
                "source_material chapters and volumes must be >= 0",
            ));
        }
        if material.xrefs.is_empty()
            || material.xrefs.iter().any(|xref| {
                xref.provider.trim().is_empty()
                    || xref.external_id.trim().is_empty()
                    || xref.url.trim().is_empty()
            })
        {
            return Err(Error::invalid_argument(
                "source_material requires at least one valid cross-reference",
            ));
        }
    }
    Ok(())
}

/// Checks the companies of a work save.
///
/// # Errors
///
/// Returns an invalid-argument error for a blank name, no role, or no valid cross-reference.
fn validate_companies(companies: &[AnimeCompanyInput]) -> Result<(), Error> {
    for company in companies {
        if company.name.trim().is_empty() || company.roles.is_empty() {
            return Err(Error::invalid_argument(
                "company requires non-empty name and at least one role",
            ));
        }
        if company.xrefs.is_empty()
            || company
                .xrefs
                .iter()
                .any(|xref| xref.provider.trim().is_empty() || xref.url.trim().is_empty())
        {
            return Err(Error::invalid_argument(
                "company requires at least one valid cross-reference",
            ));
        }
    }
    Ok(())
}

/// Links a source page to a work, so relations pointing at the page reach the work.
///
/// A page that was never fetched is linked too, and becomes due for its first fetch.
/// Relations store only their target page, so none is rewritten. The works whose
/// relations now reach this work get a new version and a merge request, and the affected
/// `graph_edge` pairs are recomputed. The result counts those works.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::link_anime_source_page;
/// # async fn example(pool: &PgPool, anime_id: Uuid) -> Result<(), postgres_db::Error> {
/// // One other work already lists MAL page 21 as its sequel.
/// let key = PageKey::new(Provider::Mal, EntityType::Anime, "21")?;
/// let relating_anime_count = link_anime_source_page(pool, anime_id, &key).await?;
/// assert_eq!(relating_anime_count, 1, "that work's relation now reaches this one");
///
/// // Linking the same page again changes nothing.
/// assert_eq!(link_anime_source_page(pool, anime_id, &key).await?, 0);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::invalid_argument`] if `page_key.entity_type` is not
/// [`EntityType::Anime`], or a database error when any query fails.
pub async fn link_anime_source_page(
    pool: &PgPool,
    anime_id: Uuid,
    page_key: &PageKey,
) -> Result<u64, Error> {
    if page_key.entity_type() != EntityType::Anime {
        return Err(Error::invalid_argument(
            "link_anime_source_page requires EntityType::Anime",
        ));
    }

    let mut tx = pool.begin().await?;
    let resolved_count = link_anime_source_page_in_tx(&mut tx, anime_id, page_key).await?;
    tx.commit().await?;
    Ok(resolved_count)
}

/// One undeleted work whose `anime_related_anime` row targets a tracked anime page.
pub(crate) struct RelatingAnimePage {
    pub(crate) from_anime_id: Uuid,
    pub(crate) to_page_provider: Provider,
    pub(crate) to_page_address: String,
}

/// Ensures every `(provider, address)` anime page exists in `provider_page`.
///
/// The insert waits for a save that is changing a stored page. Callers run it before they lock
/// any stored work, so they take page rows before work rows, the order a save uses.
///
/// # Errors
///
/// Returns a database error when the upsert query fails.
pub(crate) async fn ensure_anime_provider_pages(
    tx: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &str)>,
) -> Result<(), Error> {
    if anime_pages.is_empty() {
        return Ok(());
    }
    let (provider_names, page_addresses): (Vec<&str>, Vec<&str>) = anime_pages
        .iter()
        .map(|(provider, address)| (provider.as_str(), *address))
        .unzip();
    sqlx::query!(
        "INSERT INTO provider_page (provider, entity_type, address)
         SELECT provider_name, 'anime', page_address
         FROM UNNEST($1::text[], $2::text[]) AS entry(provider_name, page_address)
         ON CONFLICT (provider, entity_type, address) DO NOTHING",
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Reads every undeleted work whose `anime_related_anime` targets any page in `anime_pages`.
///
/// Callers must hold exclusive advisory locks on `anime_pages` and call this before locking any
/// `anime` rows so all affected works can be locked together in ascending UUID order.
///
/// # Errors
///
/// Returns a database error when the query fails.
pub(crate) async fn read_relating_anime_for_pages(
    tx: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &str)>,
) -> Result<Vec<RelatingAnimePage>, Error> {
    if anime_pages.is_empty() {
        return Ok(Vec::new());
    }
    let (provider_names, page_addresses): (Vec<&str>, Vec<&str>) = anime_pages
        .iter()
        .map(|(provider, address)| (provider.as_str(), *address))
        .unzip();
    let relating_rows = sqlx::query!(
        r#"
        SELECT DISTINCT
            relation.from_anime_id,
            relation.to_page_provider AS "to_page_provider!: Provider",
            relation.to_page_address
        FROM anime_related_anime relation
        JOIN UNNEST($1::text[], $2::text[]) AS target(provider, address)
          ON relation.to_page_provider = target.provider
         AND relation.to_page_address = target.address
        JOIN anime work
          ON work.id = relation.from_anime_id
         AND work.deleted_at IS NULL
        "#,
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .fetch_all(&mut **tx)
    .await?;
    Ok(relating_rows
        .into_iter()
        .map(|row| RelatingAnimePage {
            from_anime_id: row.from_anime_id,
            to_page_provider: row.to_page_provider,
            to_page_address: row.to_page_address,
        })
        .collect())
}

/// Bumps `version` and `merge_requested_at` on already-locked works and emits `anime.updated` for merged targets.
///
/// Every ID in `anime_ids_to_bump` must already be locked `FOR NO KEY UPDATE` in ascending UUID
/// order within `tx`. Merged works present in `outbox_anime_ids` receive an `anime.updated`
/// outbox event carrying `traceparent`.
///
/// # Errors
///
/// Returns a database error when the update or outbox insert fails.
pub(crate) async fn bump_anime_versions_and_notify(
    tx: &mut Transaction<'_, Postgres>,
    anime_ids_to_bump: &[Uuid],
    outbox_anime_ids: &BTreeSet<Uuid>,
    transaction_time: DateTime<Utc>,
    traceparent: Option<&str>,
) -> Result<(), Error> {
    if anime_ids_to_bump.is_empty() {
        return Ok(());
    }
    let updated_anime_rows = sqlx::query!(
        r#"
        UPDATE anime
        SET version = version + 1,
            merge_requested_at = COALESCE(merge_requested_at, $2)
        WHERE id = ANY($1)
          AND deleted_at IS NULL
        RETURNING id, version, merged_at IS NOT NULL AS "is_merged!"
        "#,
        anime_ids_to_bump,
        transaction_time,
    )
    .fetch_all(&mut **tx)
    .await?;

    let mut outbox_events: Vec<(Uuid, i64)> = updated_anime_rows
        .into_iter()
        .filter(|row| row.is_merged && outbox_anime_ids.contains(&row.id))
        .map(|row| (row.id, row.version))
        .collect();
    outbox_events.sort_unstable_by_key(|(anime_id, _)| *anime_id);

    for (anime_id, version) in outbox_events {
        crate::outbox::insert_catalogue_outbox_event(
            tx,
            catalogue_subject(EntityType::Anime, CatalogueChange::Updated),
            anime_id,
            version,
            None,
            transaction_time,
            traceparent,
        )
        .await?;
    }
    Ok(())
}

/// Links `page_key` to a work as a source page, so relations pointing at the page now reach the work.
///
/// - A page the work already holds as a partial source becomes its source.
/// - A new link raises the work's version and requests its merge.
/// - Every other work with a relation to the page gets a new version and a merge request,
///   and a merged one an `anime.updated` event, since the relation it shows now reaches a
///   work. The graph edges of each such pair are recomputed.
/// - Every character whose appearances name the page gets a new version, its graph edges
///   recomputed, and a merged one a `character.updated` event, since it now reaches the work.
///
/// The result counts the works whose relations now reach the linked work.
///
/// # Errors
///
/// Returns a not-found error for a missing or deleted work, an invalid-argument error when
/// the page is already another work's source page, or a database error when a query fails.
pub(crate) async fn link_anime_source_page_in_tx(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    page_key: &PageKey,
) -> Result<u64, Error> {
    let locked_pages = BTreeSet::from([(page_key.provider(), page_key.address().as_str())]);
    // Lock the page, store its row and discover relating works before locking any anime row,
    // since a save locks its pages before its work.
    lock_anime_pages_exclusive(tx, &locked_pages).await?;
    ensure_anime_provider_pages(tx, &locked_pages).await?;
    let relating_rows = read_relating_anime_for_pages(tx, &locked_pages).await?;

    let mut anime_ids_to_lock = BTreeSet::from([anime_id]);
    for relating_row in &relating_rows {
        anime_ids_to_lock.insert(relating_row.from_anime_id);
    }
    let ordered_lock_ids: Vec<Uuid> = anime_ids_to_lock.into_iter().collect();
    let locked_active_ids: HashSet<Uuid> = sqlx::query_scalar!(
        "SELECT id
         FROM anime
         WHERE id = ANY($1)
           AND deleted_at IS NULL
         ORDER BY id
         FOR NO KEY UPDATE",
        &ordered_lock_ids,
    )
    .fetch_all(&mut **tx)
    .await?
    .into_iter()
    .collect();
    if !locked_active_ids.contains(&anime_id) {
        return Err(Error::not_found());
    }

    let source_owner_id: Option<Uuid> = sqlx::query_scalar!(
        "SELECT anime_id
         FROM anime_source
         WHERE provider = $1 AND entity_type = $2 AND address = $3",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .fetch_optional(&mut **tx)
    .await?;
    match source_owner_id {
        Some(owner_id) if owner_id != anime_id => {
            return Err(Error::invalid_argument(format!(
                "source page {}:{} is already linked to another work",
                page_key.provider(),
                page_key.address()
            )));
        }
        Some(_) => return Ok(0),
        None => {}
    }

    sqlx::query!(
        "DELETE FROM anime_partial_source
         WHERE anime_id = $1 AND provider = $2 AND entity_type = $3 AND address = $4",
        anime_id,
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .execute(&mut **tx)
    .await?;
    sqlx::query!(
        "INSERT INTO anime_source (anime_id, provider, entity_type, address)
         VALUES ($1, $2, $3, $4)",
        anime_id,
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .execute(&mut **tx)
    .await?;

    let relating_anime_ids: BTreeSet<Uuid> = relating_rows
        .into_iter()
        .map(|row| row.from_anime_id)
        .filter(|&from_id| from_id != anime_id && locked_active_ids.contains(&from_id))
        .collect();
    let mut anime_ids_to_bump = Vec::with_capacity(relating_anime_ids.len() + 1);
    anime_ids_to_bump.push(anime_id);
    anime_ids_to_bump.extend(relating_anime_ids.iter().copied());
    let transaction_time = crate::read_transaction_time(tx).await?;
    bump_anime_versions_and_notify(
        tx,
        &anime_ids_to_bump,
        &relating_anime_ids,
        transaction_time,
        None,
    )
    .await?;

    crate::character::notify_characters_naming_anime_pages(tx, &locked_pages, None).await?;
    let relating_count = u64::try_from(relating_anime_ids.len()).unwrap_or(u64::MAX);
    let affected_pairs: BTreeSet<(Uuid, Uuid)> = relating_anime_ids
        .into_iter()
        .map(|from_anime_id| (from_anime_id, anime_id))
        .collect();
    if !affected_pairs.is_empty() {
        recompute_anime_pair_graph_edges(tx, affected_pairs).await?;
    }

    Ok(relating_count)
}

/// Syncs a work's relations, source material and companies in place, with their graph edges.
///
/// # Errors
///
/// Returns an invalid-argument error for an unknown relation type, or a database error
/// when a query fails.
pub(crate) async fn sync_relations_and_graph(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    input: &AnimeRelationsAndGraphInput,
) -> Result<(), Error> {
    let affected_pairs = sync_anime_relations(tx, anime_id, &input.relations).await?;
    recompute_anime_pair_graph_edges(tx, affected_pairs).await?;

    let linked_source_ids =
        sync_anime_source_materials(tx, anime_id, &input.source_materials).await?;
    sync_source_material_graph_edges(tx, anime_id, &linked_source_ids).await?;

    let company_roles = sync_anime_companies(tx, anime_id, &input.companies).await?;
    sync_company_graph_edges(tx, anime_id, &company_roles).await?;

    Ok(())
}

/// Takes a shared lock on the target page of every relation in `relations`, in sorted order.
///
/// Linking a page as a source takes the same lock exclusively, so a link and a save naming
/// the page run one after the other and neither misses the other's rows, while saves
/// naming the page run side by side. Every path takes page locks before any work's row
/// lock, so a save, which locks its own row, takes these first. Linking a page then waits
/// for the save instead of holding the page while the save holds the row both need.
///
/// # Errors
///
/// Returns a database error when a lock query fails.
pub(crate) async fn lock_relation_target_pages(
    tx: &mut Transaction<'_, Postgres>,
    relations: &[AnimeRelationInput],
) -> Result<(), Error> {
    let target_pages: BTreeSet<(Provider, &str)> = relations
        .iter()
        .map(|relation| {
            let target_page_key = &relation.target_page_source.page_key;
            (
                target_page_key.provider(),
                target_page_key.address().as_str(),
            )
        })
        .collect();
    lock_anime_pages_shared(tx, &target_pages).await
}

/// Locks work pages, given as `(provider, address)`, exclusively in ascending hash order.
///
/// Linking a work page takes this lock, which waits for every save holding the page shared
/// through [`lock_anime_pages_shared`], and makes later ones wait. Acquiring locks in one batched
/// query sorted by ascending hashed lock key avoids per-page round-trips and prevents deadlocks.
///
/// # Errors
///
/// Returns a database error when a lock query fails.
pub(crate) async fn lock_anime_pages_exclusive(
    tx: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &str)>,
) -> Result<(), Error> {
    if anime_pages.is_empty() {
        return Ok(());
    }
    let (provider_names, page_addresses): (Vec<&str>, Vec<&str>) = anime_pages
        .iter()
        .map(|(provider, address)| (provider.as_str(), *address))
        .unzip();
    sqlx::query!(
        "WITH ordered_locks AS MATERIALIZED (
             SELECT DISTINCT hashtextextended(page.provider || ':anime:' || page.address, 0) AS lock_key
             FROM UNNEST($1::text[], $2::text[]) AS page(provider, address)
             ORDER BY lock_key
         )
         SELECT pg_advisory_xact_lock(lock_key)
         FROM ordered_locks",
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Locks work pages, given as `(provider, address)`, shared in ascending hash order.
///
/// A save that names work pages takes this lock. Saves naming the same page do not wait for
/// each other, since none of them changes which work holds it, but they wait for a link of
/// the page, which takes the lock exclusively through [`lock_anime_pages_exclusive`]. Both lock
/// modes sort by the same ascending hashed lock key so concurrent transactions cannot deadlock.
///
/// # Errors
///
/// Returns a database error when a lock query fails.
pub(crate) async fn lock_anime_pages_shared(
    tx: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &str)>,
) -> Result<(), Error> {
    if anime_pages.is_empty() {
        return Ok(());
    }
    let (provider_names, page_addresses): (Vec<&str>, Vec<&str>) = anime_pages
        .iter()
        .map(|(provider, address)| (provider.as_str(), *address))
        .unzip();
    sqlx::query!(
        "WITH ordered_locks AS MATERIALIZED (
             SELECT DISTINCT hashtextextended(page.provider || ':anime:' || page.address, 0) AS lock_key
             FROM UNNEST($1::text[], $2::text[]) AS page(provider, address)
             ORDER BY lock_key
         )
         SELECT pg_advisory_xact_lock_shared(lock_key)
         FROM ordered_locks",
        &provider_names as &[&str],
        &page_addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs the relations a work's providers state in place, each stored by its target page.
///
/// A statement repeated with the same provider, type and page is stored once. The caller holds
/// the target pages' locks from [`lock_relation_target_pages`].
///
/// The result holds every work pair whose graph edges must be recomputed.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn sync_anime_relations(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    relations: &[AnimeRelationInput],
) -> Result<BTreeSet<(Uuid, Uuid)>, Error> {
    let deduplicated_relations: BTreeSet<(Provider, &str, &PageKey)> = relations
        .iter()
        .map(|relation| {
            (
                relation.provider,
                relation.relation_type.as_str(),
                &relation.target_page_source.page_key,
            )
        })
        .collect();

    // The save already holds the target pages' locks; see lock_relation_target_pages.
    // The works the graph links this one to today, which include the old owner of a page
    // that has moved since the last save, so that pair's stale edges are cleared too.
    let mut affected_pairs: BTreeSet<(Uuid, Uuid)> = read_relation_target_ids(tx, anime_id)
        .await?
        .into_iter()
        .chain(read_graph_neighbor_anime_ids(tx, anime_id).await?)
        .map(|target_id| (anime_id, target_id))
        .collect();

    let relation_count = deduplicated_relations.len();
    let mut providers = Vec::with_capacity(relation_count);
    let mut relation_types = Vec::with_capacity(relation_count);
    let mut to_page_providers = Vec::with_capacity(relation_count);
    let mut to_page_addresses = Vec::with_capacity(relation_count);
    for (provider, relation_type, target_page_key) in deduplicated_relations {
        providers.push(provider.as_str());
        relation_types.push(relation_type);
        to_page_providers.push(target_page_key.provider().as_str());
        to_page_addresses.push(target_page_key.address().as_str());
    }
    sqlx::query!(
        "WITH listed AS (
             SELECT * FROM UNNEST($2::text[], $3::text[], $4::text[], $5::text[])
               AS entry(provider, relation_type, to_page_provider, to_page_address)
         ),
         removed AS (
             DELETE FROM anime_related_anime stored
             WHERE stored.from_anime_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.provider = stored.provider
                     AND listed.relation_type = stored.relation_type
                     AND listed.to_page_provider = stored.to_page_provider
                     AND listed.to_page_address = stored.to_page_address
               )
         )
         INSERT INTO anime_related_anime (
             from_anime_id, provider, relation_type, to_page_provider, to_page_address
         )
         SELECT $1, provider, relation_type, to_page_provider, to_page_address FROM listed
         ON CONFLICT DO NOTHING",
        anime_id,
        &providers as &[&str],
        &relation_types as &[&str],
        &to_page_providers as &[&str],
        &to_page_addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;

    affected_pairs.extend(
        read_relation_target_ids(tx, anime_id)
            .await?
            .into_iter()
            .map(|target_id| (anime_id, target_id)),
    );
    Ok(affected_pairs)
}

/// Reads every anime connected to `anime_id` by an outbound or inbound `graph_edge` row.
///
/// # Errors
///
/// Returns a database error when the query fails.
pub(crate) async fn read_graph_neighbor_anime_ids(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<Uuid>, Error> {
    let neighbor_ids = sqlx::query_scalar!(
        r#"
        SELECT to_id AS "neighbor_id!"
        FROM graph_edge
        WHERE from_id = $1 AND from_node_type = 'anime' AND to_node_type = 'anime' AND to_id <> $1
        UNION
        SELECT from_id AS "neighbor_id!"
        FROM graph_edge
        WHERE to_id = $1 AND from_node_type = 'anime' AND to_node_type = 'anime' AND from_id <> $1
        "#,
        anime_id,
    )
    .fetch_all(&mut **tx)
    .await?;
    Ok(neighbor_ids)
}

/// Reads the works a work's relations reach, by joining each target page to its source work.
///
/// A relation whose page no work holds as a source reaches no work, and a relation to the
/// work's own page is left out.
///
/// # Errors
///
/// Returns a database error when the query fails.
async fn read_relation_target_ids(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<Uuid>, Error> {
    let target_ids = sqlx::query_scalar!(
        "SELECT DISTINCT target.anime_id
         FROM anime_related_anime relation
         JOIN anime_source target
           ON target.provider = relation.to_page_provider
          AND target.entity_type = 'anime'
          AND target.address = relation.to_page_address
         WHERE relation.from_anime_id = $1 AND target.anime_id <> $1",
        anime_id,
    )
    .fetch_all(&mut **tx)
    .await?;
    Ok(target_ids)
}

/// Whether saves can hold a lock on the same page side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PageLockMode {
    /// Held by a save that only names the page, together with other such saves.
    Shared,
    /// Held by a save that decides which entity the page belongs to, and by no other.
    Exclusive,
}

/// Locks source material pages for this transaction, in ascending hash order.
///
/// Every save takes this lock before it writes the pages' `source_material_xref` rows, so no save
/// holds one page's row while it waits for another's. A work's save takes it
/// [`PageLockMode::Exclusive`], and a character's save [`PageLockMode::Shared`].
///
/// # Errors
///
/// Returns a database error when the lock query fails.
pub(crate) async fn lock_source_material_xrefs<'a>(
    tx: &mut Transaction<'_, Postgres>,
    xrefs: impl IntoIterator<Item = &'a SourceMaterialXrefInput>,
    lock_mode: PageLockMode,
) -> Result<(), Error> {
    let (providers, external_ids): (Vec<&str>, Vec<&str>) = xrefs
        .into_iter()
        .map(|xref| (xref.provider.as_str(), xref.external_id.as_str()))
        .unzip();
    if providers.is_empty() {
        return Ok(());
    }
    sqlx::query!(
        "WITH ordered_locks AS MATERIALIZED (
             SELECT DISTINCT hashtextextended(
                 'source_material_xref:' || xref.provider || ':' || xref.external_id, 0
             ) AS lock_key
             FROM UNNEST($1::text[], $2::text[]) AS xref(provider, external_id)
             ORDER BY lock_key
         )
         SELECT CASE WHEN $3 THEN pg_advisory_xact_lock_shared(lock_key)
                     ELSE pg_advisory_xact_lock(lock_key) END
         FROM ordered_locks",
        &providers as &[&str],
        &external_ids as &[&str],
        lock_mode == PageLockMode::Shared,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's source material links in place, creating or updating the shared rows only where they differ.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn sync_anime_source_materials(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    materials: &[AnimeSourceMaterialInput],
) -> Result<Vec<Uuid>, Error> {
    // The pages are locked before their rows are read, so two saves cannot both find a page
    // missing and create its source material twice.
    lock_source_material_xrefs(
        tx,
        materials.iter().flat_map(|material| material.xrefs.iter()),
        PageLockMode::Exclusive,
    )
    .await?;

    let mut ordered_materials: Vec<&AnimeSourceMaterialInput> = materials.iter().collect();
    ordered_materials.sort_by_key(|material| {
        material
            .xrefs
            .iter()
            .map(|xref| (xref.provider.as_str(), xref.external_id.as_str()))
            .min()
    });

    // Resolve canonical IDs for every material first, rejecting conflicting owners.
    let mut resolved_materials: Vec<(Option<Uuid>, &AnimeSourceMaterialInput)> =
        Vec::with_capacity(ordered_materials.len());
    let mut existing_ids: BTreeSet<Uuid> = BTreeSet::new();
    for material in ordered_materials {
        let existing_id = resolve_existing_source_material_id(tx, &material.xrefs).await?;
        if let Some(id) = existing_id {
            existing_ids.insert(id);
        }
        resolved_materials.push((existing_id, material));
    }

    // Lock existing source_material rows in ascending UUID order to prevent deadlocks
    // when two concurrent saves touch the same entities via different xref aliases.
    if !existing_ids.is_empty() {
        let locked_ids: Vec<Uuid> = existing_ids.into_iter().collect();
        sqlx::query_scalar!(
            "SELECT id FROM source_material WHERE id = ANY($1) ORDER BY id FOR NO KEY UPDATE",
            &locked_ids,
        )
        .fetch_all(&mut **tx)
        .await?;
    }

    let mut linked_source_ids = Vec::with_capacity(resolved_materials.len());
    let mut material_links: BTreeSet<(Uuid, &str)> = BTreeSet::new();

    for (existing_id, material) in resolved_materials {
        // A material listed twice in one save finds the row its first entry just created.
        let existing_id = match existing_id {
            Some(found_id) => Some(found_id),
            None => resolve_existing_source_material_id(tx, &material.xrefs).await?,
        };
        let source_material_id = upsert_source_material_by_xref(tx, existing_id, material).await?;
        linked_source_ids.push(source_material_id);
        material_links.insert((source_material_id, material.relation_type.as_str()));
    }

    let (source_material_ids, relation_types): (Vec<Uuid>, Vec<&str>) =
        material_links.into_iter().unzip();
    sqlx::query!(
        "WITH listed AS (
             SELECT * FROM UNNEST($2::uuid[], $3::text[]) AS entry(source_material_id, relation_type)
         ),
         removed AS (
             DELETE FROM anime_related_source_material stored
             WHERE stored.anime_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.source_material_id = stored.source_material_id
                     AND listed.relation_type = stored.relation_type
               )
         )
         INSERT INTO anime_related_source_material (anime_id, source_material_id, relation_type)
         SELECT $1, source_material_id, relation_type FROM listed
         ON CONFLICT DO NOTHING",
        anime_id,
        &source_material_ids,
        &relation_types as &[&str],
    )
    .execute(&mut **tx)
    .await?;

    Ok(linked_source_ids)
}

/// Finds the stored source material that any of `xrefs` already identifies.
///
/// A page a character's mangaography recorded before any work related it belongs to no source
/// material, so it identifies none.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn resolve_existing_source_material_id(
    tx: &mut Transaction<'_, Postgres>,
    xrefs: &[SourceMaterialXrefInput],
) -> Result<Option<Uuid>, Error> {
    let mut resolved_ids: BTreeSet<Uuid> = BTreeSet::new();
    for xref in xrefs {
        if let Some(found_id) = sqlx::query_scalar!(
            r#"SELECT source_material_id AS "source_material_id!"
               FROM source_material_xref
               WHERE provider = $1 AND external_id = $2 AND source_material_id IS NOT NULL"#,
            xref.provider,
            xref.external_id,
        )
        .fetch_optional(&mut **tx)
        .await?
        {
            resolved_ids.insert(found_id);
        }
    }
    if resolved_ids.len() > 1 {
        return Err(Error::invalid_argument(
            "source_material xrefs resolve to conflicting source_material rows",
        ));
    }
    Ok(resolved_ids.into_iter().next())
}

/// Creates or updates a source material row and its cross-references.
///
/// A cross-reference a character's mangaography recorded without a source material is
/// attached to this one.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn upsert_source_material_by_xref(
    tx: &mut Transaction<'_, Postgres>,
    existing_id: Option<Uuid>,
    material: &AnimeSourceMaterialInput,
) -> Result<Uuid, Error> {
    let mut sorted_xrefs: Vec<&SourceMaterialXrefInput> = material.xrefs.iter().collect();
    sorted_xrefs.sort_by(|left, right| {
        (&left.provider, &left.external_id).cmp(&(&right.provider, &right.external_id))
    });

    let source_material_id = if let Some(found_id) = existing_id {
        sqlx::query!(
            "UPDATE source_material
             SET title = $2,
                 title_english = $3,
                 title_japanese = $4,
                 type = $5,
                 status = $6,
                 score = ROUND($7::float8::numeric, 2),
                 chapters = $8,
                 volumes = $9,
                 updated_at = now()
             WHERE id = $1
               AND (title, title_english, title_japanese, type, status, score, chapters, volumes)
                   IS DISTINCT FROM ($2, $3, $4, $5, $6, ROUND($7::float8::numeric, 2), $8, $9)",
            found_id,
            material.title,
            material.title_english,
            material.title_japanese,
            material.source_material_type,
            material.status,
            material.score,
            material.chapters,
            material.volumes,
        )
        .execute(&mut **tx)
        .await?;
        found_id
    } else {
        sqlx::query_scalar!(
            "INSERT INTO source_material (
                 title, title_english, title_japanese, type, status, score, chapters, volumes
             )
             VALUES ($1, $2, $3, $4, $5, ROUND($6::float8::numeric, 2), $7, $8)
             RETURNING id",
            material.title,
            material.title_english,
            material.title_japanese,
            material.source_material_type,
            material.status,
            material.score,
            material.chapters,
            material.volumes,
        )
        .fetch_one(&mut **tx)
        .await?
    };

    let mut canonical_id = source_material_id;
    for xref in sorted_xrefs {
        // RETURNING skips a row the WHERE leaves unchanged, so the stored row's ID is read then.
        // The save holds the xref's advisory lock, so no other save can write it in between.
        canonical_id = sqlx::query_scalar!(
            r#"WITH upserted AS (
                   INSERT INTO source_material_xref AS stored
                       (provider, external_id, source_material_id, source)
                   VALUES ($1, $2, $3, $4)
                   ON CONFLICT (provider, external_id) DO UPDATE
                     SET source = excluded.source,
                         source_material_id = coalesce(
                             stored.source_material_id, excluded.source_material_id
                         )
                     WHERE (stored.source, stored.source_material_id)
                           IS DISTINCT FROM (excluded.source, coalesce(
                               stored.source_material_id, excluded.source_material_id
                           ))
                   RETURNING source_material_id
               )
               SELECT source_material_id AS "source_material_id!" FROM upserted
               UNION ALL
               SELECT source_material_id FROM source_material_xref
               WHERE provider = $1 AND external_id = $2
                 AND NOT EXISTS (SELECT 1 FROM upserted)"#,
            xref.provider,
            xref.external_id,
            canonical_id,
            xref.url,
        )
        .fetch_one(&mut **tx)
        .await?;
    }

    sync_source_material_images(tx, canonical_id, &material.images).await?;
    Ok(canonical_id)
}

/// Syncs a source material's images in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_source_material_images(
    tx: &mut Transaction<'_, Postgres>,
    source_material_id: Uuid,
    images: &[String],
) -> Result<(), Error> {
    let unique_urls: Vec<&str> = images
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM source_material_image
             WHERE source_material_id = $1 AND source <> ALL($2::text[])
         )
         INSERT INTO source_material_image (source_material_id, source)
         SELECT $1, source FROM UNNEST($2::text[]) AS entry(source)
         ON CONFLICT DO NOTHING",
        source_material_id,
        &unique_urls as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's company links in place, creating or updating the shared company rows only where they differ.
///
/// The result holds each linked company with its role, for the graph edges.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn sync_anime_companies(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    companies: &[AnimeCompanyInput],
) -> Result<Vec<(Uuid, String)>, Error> {
    // Lock all company xref keys in sorted order before touching shared rows so
    // concurrent saves cannot deadlock or create duplicate company rows.
    let mut xref_locks: BTreeSet<(&str, &str)> = BTreeSet::new();
    for company in companies {
        for xref in &company.xrefs {
            xref_locks.insert((xref.provider.as_str(), xref.url.as_str()));
        }
    }
    for (provider, url) in xref_locks {
        sqlx::query!(
            "SELECT pg_advisory_xact_lock(hashtextextended('company_xref:' || $1 || ':' || $2, 0))",
            provider,
            url,
        )
        .execute(&mut **tx)
        .await?;
    }

    let mut ordered_companies: Vec<&AnimeCompanyInput> = companies.iter().collect();
    ordered_companies.sort_by_key(|company| {
        company
            .xrefs
            .iter()
            .map(|xref| (xref.provider.as_str(), xref.url.as_str()))
            .min()
    });

    // Resolve canonical company IDs first, rejecting conflicting owners.
    let mut resolved_companies: Vec<(Option<Uuid>, &AnimeCompanyInput)> =
        Vec::with_capacity(ordered_companies.len());
    let mut existing_ids: BTreeSet<Uuid> = BTreeSet::new();
    for company in ordered_companies {
        let existing_id = resolve_existing_company_id(tx, &company.xrefs).await?;
        if let Some(id) = existing_id {
            existing_ids.insert(id);
        }
        resolved_companies.push((existing_id, company));
    }

    // Lock existing company rows in ascending UUID order before updating metadata.
    if !existing_ids.is_empty() {
        let locked_ids: Vec<Uuid> = existing_ids.into_iter().collect();
        sqlx::query_scalar!(
            "SELECT id FROM company WHERE id = ANY($1) ORDER BY id FOR NO KEY UPDATE",
            &locked_ids,
        )
        .fetch_all(&mut **tx)
        .await?;
    }

    let mut unique_links: BTreeSet<(Uuid, String)> = BTreeSet::new();
    for (existing_id, company) in resolved_companies {
        // A company listed twice in one save finds the row its first entry just created.
        let existing_id = match existing_id {
            Some(found_id) => Some(found_id),
            None => resolve_existing_company_id(tx, &company.xrefs).await?,
        };
        let company_id = upsert_company_by_xref(tx, existing_id, company).await?;
        for role in &company.roles {
            unique_links.insert((company_id, role.clone()));
        }
    }

    let company_roles: Vec<(Uuid, String)> = unique_links.into_iter().collect();
    let company_ids: Vec<Uuid> = company_roles.iter().map(|(id, _)| *id).collect();
    let roles: Vec<&str> = company_roles
        .iter()
        .map(|(_, role)| role.as_str())
        .collect();
    sqlx::query!(
        "WITH listed AS (
             SELECT * FROM UNNEST($2::uuid[], $3::text[]) AS entry(company_id, role)
         ),
         removed AS (
             DELETE FROM anime_company stored
             WHERE stored.anime_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.company_id = stored.company_id AND listed.role = stored.role
               )
         )
         INSERT INTO anime_company (anime_id, company_id, role)
         SELECT $1, company_id, role FROM listed
         ON CONFLICT DO NOTHING",
        anime_id,
        &company_ids,
        &roles as &[&str],
    )
    .execute(&mut **tx)
    .await?;

    Ok(company_roles)
}

/// Finds the stored company that any of `xrefs` already identifies.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn resolve_existing_company_id(
    tx: &mut Transaction<'_, Postgres>,
    xrefs: &[CompanyXrefInput],
) -> Result<Option<Uuid>, Error> {
    let mut resolved_ids: BTreeSet<Uuid> = BTreeSet::new();
    for xref in xrefs {
        if let Some(found_id) = sqlx::query_scalar!(
            "SELECT company_id FROM company_xref WHERE provider = $1 AND source = $2",
            xref.provider,
            xref.url,
        )
        .fetch_optional(&mut **tx)
        .await?
        {
            resolved_ids.insert(found_id);
        }
    }
    if resolved_ids.len() > 1 {
        return Err(Error::invalid_argument(
            "company xrefs resolve to conflicting company rows",
        ));
    }
    Ok(resolved_ids.into_iter().next())
}

/// Creates or updates a company row and its cross-references.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn upsert_company_by_xref(
    tx: &mut Transaction<'_, Postgres>,
    existing_id: Option<Uuid>,
    company: &AnimeCompanyInput,
) -> Result<Uuid, Error> {
    let mut sorted_xrefs: Vec<&CompanyXrefInput> = company.xrefs.iter().collect();
    sorted_xrefs
        .sort_by(|left, right| (&left.provider, &left.url).cmp(&(&right.provider, &right.url)));

    let company_id = if let Some(found_id) = existing_id {
        sqlx::query!(
            "UPDATE company SET name = $2, description = $3
             WHERE id = $1 AND (name, description) IS DISTINCT FROM ($2, $3)",
            found_id,
            company.name,
            company.description,
        )
        .execute(&mut **tx)
        .await?;
        found_id
    } else {
        sqlx::query_scalar!(
            "INSERT INTO company (name, description) VALUES ($1, $2) RETURNING id",
            company.name,
            company.description,
        )
        .fetch_one(&mut **tx)
        .await?
    };

    let mut xrefs_by_provider: BTreeMap<&str, &str> = BTreeMap::new();
    for xref in sorted_xrefs {
        xrefs_by_provider.insert(xref.provider.as_str(), xref.url.as_str());
    }

    let mut canonical_id = company_id;
    for (provider, url) in xrefs_by_provider {
        canonical_id = sqlx::query_scalar!(
            "INSERT INTO company_xref (provider, source, company_id)
             VALUES ($1, $2, $3)
             ON CONFLICT (provider, source) DO SELECT
             RETURNING company_id",
            provider,
            url,
            canonical_id,
        )
        .fetch_one(&mut **tx)
        .await?;
    }

    Ok(canonical_id)
}

#[cfg(test)]
mod tests {
    use url::Url;

    use super::*;

    fn build_valid_relations() -> AnimeRelationsAndGraphInput {
        AnimeRelationsAndGraphInput {
            relations: vec![AnimeRelationInput {
                provider: Provider::Mal,
                relation_type: "SEQUEL".to_owned(),
                target_page_source: PageSource {
                    page_key: PageKey::new(Provider::Mal, EntityType::Anime, "2")
                        .expect("valid page key"),
                    source: Some(Url::parse("https://myanimelist.net/anime/2").expect("valid URL")),
                    title: None,
                },
            }],
            source_materials: vec![AnimeSourceMaterialInput {
                relation_type: "ADAPTATION".to_owned(),
                title: "Source Manga".to_owned(),
                title_english: None,
                title_japanese: None,
                source_material_type: "MANGA".to_owned(),
                status: None,
                score: Some(8.0),
                chapters: Some(10),
                volumes: Some(2),
                images: Vec::new(),
                xrefs: vec![SourceMaterialXrefInput {
                    provider: "mal".to_owned(),
                    external_id: "13".to_owned(),
                    url: "https://myanimelist.net/manga/13".to_owned(),
                    title: None,
                }],
            }],
            companies: vec![AnimeCompanyInput {
                name: "Studio X".to_owned(),
                description: None,
                roles: vec!["STUDIO".to_owned()],
                xrefs: vec![CompanyXrefInput {
                    provider: "mal".to_owned(),
                    url: "https://myanimelist.net/anime/producer/1".to_owned(),
                }],
            }],
        }
    }

    #[test]
    fn validate_relations_and_graph_broken_rule_returns_invalid_argument() {
        let valid_relations = build_valid_relations();
        assert!(validate_relations_and_graph(&valid_relations).is_ok());

        let breaking_changes: Vec<fn(&mut AnimeRelationsAndGraphInput)> = vec![
            |input| input.relations[0].relation_type = "NOT_A_TYPE".to_owned(),
            |input| {
                input.relations[0].target_page_source.page_key =
                    PageKey::new(Provider::Mal, EntityType::Character, "2").unwrap();
            },
            |input| {
                input.relations[0].target_page_source.page_key =
                    PageKey::new(Provider::Mal, EntityType::Episode, "21:2").unwrap();
            },
            |input| input.source_materials[0].title = " ".to_owned(),
            |input| input.source_materials[0].source_material_type = String::new(),
            |input| input.source_materials[0].relation_type = String::new(),
            |input| input.source_materials[0].score = Some(10.5),
            |input| input.source_materials[0].score = Some(f64::NAN),
            |input| input.source_materials[0].chapters = Some(-1),
            |input| input.source_materials[0].volumes = Some(-1),
            |input| input.source_materials[0].xrefs.clear(),
            |input| input.source_materials[0].xrefs[0].provider = String::new(),
            |input| input.source_materials[0].xrefs[0].external_id = " ".to_owned(),
            |input| input.source_materials[0].xrefs[0].url = String::new(),
            |input| input.companies[0].name = String::new(),
            |input| input.companies[0].roles.clear(),
            |input| input.companies[0].xrefs.clear(),
            |input| input.companies[0].xrefs[0].provider = " ".to_owned(),
            |input| input.companies[0].xrefs[0].url = String::new(),
        ];
        for break_rule in breaking_changes {
            let mut broken_relations = valid_relations.clone();
            break_rule(&mut broken_relations);

            let validation_error = validate_relations_and_graph(&broken_relations)
                .expect_err("a broken rule must be refused");

            assert!(validation_error.is_invalid_argument());
        }
    }
}
