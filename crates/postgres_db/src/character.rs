//! Character loading, version-checked saving, and the works a character appears in.
//!
//! A character's own pages list the works it appears in and its role in each. A save stores
//! each such work by its page in `character_animeography`, and the work is found by joining
//! that page to `anime_source`, the way a relation finds its target. A work stored after the
//! character, or a page that moves between works, therefore needs no change to the
//! character's rows: linking the page reaches the character through
//! [`notify_characters_naming_anime_pages`].
//!
//! The graph keeps one `FEATURES` edge from each work to the character and one `APPEARS_IN`
//! edge back, recomputed from that join whenever either side changes.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use chrono::{DateTime, Utc};
use echora_domain::{EntityType, PageKey, Provider};
use event_bus::{CatalogueChange, catalogue_subject};
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;
use uuid::Uuid;

use crate::anime::{FieldCorrectionRecord, LoadedSourcePage, decompress_body};
use crate::anime_relations::{
    PageLockMode, SourceMaterialXrefInput, lock_anime_pages_shared, lock_source_material_xrefs,
};
use crate::begin_read_snapshot;
use crate::defined_term::{DefinedTermInput, build_defined_term_columns, validate_defined_terms};
use crate::outbox::insert_catalogue_outbox_event;
use crate::provider_page::{
    NamedPageDetails, collect_named_page_details, record_page_sources,
    record_referenced_page_sources,
};
use crate::{Error, PageResponse, PageSource};

/// A work a character's pages name, by the work's page, with the character's role there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterAppearanceInput {
    /// The work's page, with the URL the merge reported for it.
    ///
    /// The page keeps that URL until a work holds the page.
    pub anime_page_source: PageSource,
    /// Canonical `character_role` lookup value (for example `"MAIN"`).
    pub role: String,
}

/// A manga or novel a character's pages name, with the character's role there.
///
/// The entry is named by the manga's provider pages. A page no work has related yet is
/// recorded with its URL and no source material, so a read shows its URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterMangaographyInput {
    /// Canonical `character_role` lookup value (for example `"MAIN"`).
    pub role: String,
    /// The manga's or novel's provider pages, with their URLs.
    pub xrefs: Vec<SourceMaterialXrefInput>,
}

/// One anime a character appears in, with the strongest role its pages give there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterAnime {
    /// The work's ID.
    pub anime_id: Uuid,
    /// Canonical `character_role` lookup value (for example `"MAIN"`).
    pub role: String,
}

/// Merge inputs returned by [`load_character`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadCharacterOutcome {
    /// Current optimistic-locking version of the character.
    pub version: i64,
    /// Linked character pages that were fetched, with their raw responses.
    pub source_pages: Vec<LoadedSourcePage>,
    /// Approved per-field corrections to apply after merging.
    pub corrections: Vec<FieldCorrectionRecord>,
}

/// Canonical character fields and merge metadata passed to [`save_character`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveCharacterInput {
    /// UUID of the existing character row to update.
    pub character_id: Uuid,
    /// Optimistic concurrency version expected in PostgreSQL.
    pub expected_version: i64,
    /// Display name.
    pub name: String,
    /// Name in the character's native script, if known.
    pub name_native: Option<String>,
    /// Favorites count (`>= 0`), if known.
    pub favorites: Option<i32>,
    /// Other spellings of the name.
    pub name_variations: Vec<String>,
    /// Nicknames.
    pub nicknames: Vec<String>,
    /// Traits, each linked by key to its row in the shared `trait` table.
    pub traits: Vec<DefinedTermInput>,
    /// Image URLs.
    pub images: Vec<String>,
    /// Biographical attributes by name (for example `"Age"`).
    pub attributes: BTreeMap<String, String>,
    /// Structured spoiler attribute facts by name (for example `"bounty"`).
    pub spoiler_attributes: BTreeMap<String, String>,
    /// The works the character's pages name, each by the work's page.
    pub animeography: Vec<CharacterAppearanceInput>,
    /// The manga and novels the character's pages name.
    pub mangaography: Vec<CharacterMangaographyInput>,
    /// Version-prefixed canonical hash of the merged character record.
    pub merged_record_hash: String,
    /// Version of the mapping and merge code that produced this save.
    pub merge_version: i32,
    /// Optional W3C `traceparent` header propagated into outbox rows.
    pub traceparent: Option<String>,
    /// URL the merge chose for each page the entity holds as a source.
    pub page_sources: Vec<PageSource>,
}

/// Result returned by [`save_character`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SaveCharacterOutcome {
    /// Whether the canonical hash differed and database state was updated.
    pub has_changed: bool,
    /// Character version after the save attempt.
    pub version: i64,
}

/// Loads a character's version, fetched pages, and approved corrections for merging.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::load_character;
/// # async fn example(pool: &PgPool, character_id: Uuid) -> Result<(), postgres_db::Error> {
/// // A character the character load just created, before its own first merge.
/// let outcome = load_character(pool, character_id).await?;
/// assert_eq!(outcome.version, 1);
/// assert_eq!(outcome.source_pages, Vec::new(), "its pages are linked but not fetched yet");
/// assert_eq!(outcome.corrections, Vec::new());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_not_found`] when `character_id` does not exist or is deleted, or a
/// database error when a query or a body's decompression fails.
pub async fn load_character(
    pool: &PgPool,
    character_id: Uuid,
) -> Result<LoadCharacterOutcome, Error> {
    let mut tx = begin_read_snapshot(pool).await?;

    let version = sqlx::query_scalar!(
        "SELECT version FROM character WHERE id = $1 AND deleted_at IS NULL",
        character_id
    )
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(Error::not_found)?;

    let source_pages = load_character_pages(&mut tx, character_id).await?;
    let corrections = load_character_corrections(&mut tx, character_id).await?;
    tx.commit().await?;

    Ok(LoadCharacterOutcome {
        version,
        source_pages,
        corrections,
    })
}

/// Loads a character's fetched pages with their responses.
///
/// A linked page that was never fetched is left out, since the merge has nothing to read.
///
/// # Errors
///
/// Returns a database error when a query fails or a body cannot be decompressed, or an
/// invalid-argument error when a stored page key no longer passes validation.
async fn load_character_pages(
    tx: &mut Transaction<'_, Postgres>,
    character_id: Uuid,
) -> Result<Vec<LoadedSourcePage>, Error> {
    let linked_rows = sqlx::query!(
        r#"
        SELECT
            source.provider,
            source.entity_type,
            source.address,
            pp.fetched_at,
            pp.is_dead,
            pp.missing_since
        FROM character_source source
        JOIN provider_page pp
          ON pp.provider = source.provider
         AND pp.entity_type = source.entity_type
         AND pp.address = source.address
        WHERE source.character_id = $1
        ORDER BY source.provider, source.address
        "#,
        character_id
    )
    .fetch_all(&mut **tx)
    .await?;

    let mut responses_by_page = load_character_responses_by_page(tx, character_id).await?;
    let mut pages = Vec::with_capacity(linked_rows.len());
    for row in linked_rows {
        let Some(fetched_at) = row.fetched_at else {
            continue;
        };
        let provider: Provider = row.provider.parse()?;
        let entity_type: EntityType = row.entity_type.parse()?;
        let page_key = PageKey::new(provider, entity_type, &row.address)?;
        let responses = responses_by_page
            .remove(&(row.provider, row.address))
            .unwrap_or_default();
        pages.push(LoadedSourcePage {
            page_key,
            fetched_at,
            is_dead: row.is_dead,
            is_not_found: row.missing_since.is_some(),
            responses,
        });
    }
    Ok(pages)
}

/// Loads the decompressed responses of a character's pages, grouped by page.
///
/// # Errors
///
/// Returns a database error when the query fails or a stored body cannot be decompressed.
async fn load_character_responses_by_page(
    tx: &mut Transaction<'_, Postgres>,
    character_id: Uuid,
) -> Result<HashMap<(String, String), Vec<PageResponse>>, Error> {
    let response_rows = sqlx::query!(
        r#"
        SELECT
            ppr.provider,
            ppr.address,
            ppr.request_name,
            ppr.content_type,
            ppr.body
        FROM character_source source
        JOIN provider_page_response ppr
          ON ppr.provider = source.provider
         AND ppr.entity_type = source.entity_type
         AND ppr.address = source.address
        WHERE source.character_id = $1
        ORDER BY ppr.provider, ppr.address, ppr.request_name
        "#,
        character_id
    )
    .fetch_all(&mut **tx)
    .await?;

    let mut responses_by_page: HashMap<(String, String), Vec<PageResponse>> = HashMap::new();
    for row in response_rows {
        let body = decompress_body(&row.body)?;
        responses_by_page
            .entry((row.provider, row.address))
            .or_default()
            .push(PageResponse {
                request_name: row.request_name,
                content_type: row.content_type,
                body,
            });
    }
    Ok(responses_by_page)
}

/// Loads a character's approved field corrections in field-name order.
///
/// Corrections of AI-only fields are left out, since the merge never writes those fields.
///
/// # Errors
///
/// Returns a database error when the query fails.
async fn load_character_corrections(
    tx: &mut Transaction<'_, Postgres>,
    character_id: Uuid,
) -> Result<Vec<FieldCorrectionRecord>, Error> {
    let rows = sqlx::query!(
        r#"
        SELECT field_name, value_message, value, approved_by, approved_at
        FROM character_field_correction
        WHERE character_id = $1 AND field_name <> ALL($2)
        ORDER BY field_name
        "#,
        character_id,
        EntityType::Character.get_ai_only_field_names() as &[&str]
    )
    .fetch_all(&mut **tx)
    .await?;

    Ok(rows
        .into_iter()
        .map(|row| FieldCorrectionRecord {
            field_name: row.field_name,
            value_message: row.value_message,
            value: row.value,
            approved_by: row.approved_by,
            approved_at: row.approved_at,
        })
        .collect())
}

/// Takes a character save's page locks and records its page URLs, before any row lock.
///
/// The work pages the character appears in are locked shared, so a page link waits for the
/// save. Then the URLs of the character's own pages, and of the work pages its appearances
/// name, are recorded.
///
/// # Errors
///
/// Returns an invalid-argument error for an invalid page URL, or a database error when a lock
/// or a write fails.
async fn record_character_save_pages(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveCharacterInput,
) -> Result<(), Error> {
    let anime_pages: BTreeSet<(Provider, &str)> = input
        .animeography
        .iter()
        .map(|appearance| {
            let anime_page_key = &appearance.anime_page_source.page_key;
            (anime_page_key.provider(), anime_page_key.address().as_str())
        })
        .collect();
    lock_anime_pages_shared(tx, &anime_pages).await?;
    record_page_sources(
        tx,
        EntityType::Character,
        input.character_id,
        &input.page_sources,
    )
    .await?;
    record_referenced_page_sources(
        tx,
        input
            .animeography
            .iter()
            .map(|appearance| &appearance.anime_page_source),
    )
    .await
}

/// Validates and persists a merged character when its canonical hash changed.
///
/// The save stores every field, replaces the works the character appears in, recomputes
/// the character's graph edges, and writes `character.created` on the first merge or
/// `character.updated` after it, all in one transaction. An unchanged hash clears
/// `merge_requested_at` and records `merge_version`, and writes nothing else.
///
/// It takes the locks in the order every save does: a shared lock on each work page it
/// names, so it waits for a link of the page but not for other saves, then the shared
/// `trait` rows, then a shared lock on each manga page it names, so it waits for a work's save
/// of the page but not for other characters, then the character's own row.
///
/// # Examples
///
/// ```no_run
/// # use std::collections::BTreeMap;
/// # use sqlx::PgPool;
/// # use url::Url;
/// # use uuid::Uuid;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::{
/// #     CharacterAppearanceInput, PageSource, SaveCharacterInput,
/// #     SaveCharacterOutcome, DefinedTermInput, save_character,
/// # };
/// # async fn example(pool: &PgPool, character_id: Uuid) -> Result<(), Box<dyn std::error::Error>> {
/// let input = SaveCharacterInput {
///     character_id,
///     expected_version: 1,
///     name: "Monkey D. Luffy".to_owned(),
///     name_native: Some("モンキー・D・ルフィ".to_owned()),
///     favorites: Some(150_000),
///     name_variations: vec!["Luffy".to_owned()],
///     nicknames: vec!["Straw Hat".to_owned()],
///     traits: vec![DefinedTermInput {
///         key: "rubber".to_owned(),
///         name: "Rubber".to_owned(),
///         provider_rank: 1,
///     }],
///     images: Vec::new(),
///     attributes: BTreeMap::from([("Age".to_owned(), "19".to_owned())]),
///     spoiler_attributes: BTreeMap::new(),
///     animeography: vec![CharacterAppearanceInput {
///         anime_page_source: PageSource {
///             page_key: PageKey::new(Provider::Mal, EntityType::Anime, "21")?,
///             source: Some(Url::parse("https://myanimelist.net/anime/21/One_Piece")?),
///             title: Some("One Piece".to_owned()),
///         },
///         role: "MAIN".to_owned(),
///     }],
///     mangaography: Vec::new(),
///     merged_record_hash: "1:hash-value".to_owned(),
///     merge_version: 1,
///     traceparent: None,
///     page_sources: Vec::new(),
/// };
/// let first_save = save_character(pool, &input).await?;
/// assert_eq!(first_save, SaveCharacterOutcome { has_changed: true, version: 2 });
///
/// // The same merged record saved again writes nothing and keeps the version.
/// let repeated_input = SaveCharacterInput { expected_version: 2, ..input };
/// let repeated_save = save_character(pool, &repeated_input).await?;
/// assert_eq!(repeated_save, SaveCharacterOutcome { has_changed: false, version: 2 });
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] for an empty or out-of-range field,
/// [`Error::is_not_found`] when `character_id` does not exist or is deleted,
/// [`Error::is_version_conflict`] when `expected_version` does not match, or a database
/// error when persistence fails, such as a foreign-key error for an unknown role.
pub async fn save_character(
    pool: &PgPool,
    input: &SaveCharacterInput,
) -> Result<SaveCharacterOutcome, Error> {
    validate_save_character_input(input)?;

    let mut tx = pool.begin().await?;
    record_character_save_pages(&mut tx, input).await?;
    upsert_traits(&mut tx, &input.traits).await?;
    record_mangaography_pages(&mut tx, &input.mangaography).await?;

    let existing = sqlx::query!(
        r#"
        SELECT version, merged_record_hash, merged_at
        FROM character
        WHERE id = $1 AND deleted_at IS NULL
        FOR UPDATE
        "#,
        input.character_id
    )
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(Error::not_found)?;

    if existing.version != input.expected_version {
        return Err(Error::version_conflict(format!(
            "expected version {}, stored version {}",
            input.expected_version, existing.version
        )));
    }

    if existing.merged_record_hash.as_deref() == Some(input.merged_record_hash.as_str()) {
        sqlx::query!(
            r#"
            UPDATE character
            SET merge_requested_at = NULL,
                merge_version = $2
            WHERE id = $1
              AND (merge_requested_at IS NOT NULL OR merge_version IS DISTINCT FROM $2)
            "#,
            input.character_id,
            input.merge_version
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        return Ok(SaveCharacterOutcome {
            has_changed: false,
            version: existing.version,
        });
    }

    let next_version = existing.version + 1;
    let now = crate::read_transaction_time(&mut tx).await?;
    update_character_row(&mut tx, input, next_version, now).await?;
    sync_character_names(&mut tx, input).await?;
    sync_character_traits_and_images(&mut tx, input).await?;
    sync_character_attribute_maps(&mut tx, input).await?;
    sync_character_animeography(&mut tx, input.character_id, &input.animeography).await?;
    sync_character_mangaography(&mut tx, input.character_id, &input.mangaography).await?;
    recompute_character_graph_edges(&mut tx, input.character_id).await?;

    let catalogue_change = if existing.merged_at.is_none() {
        CatalogueChange::Created
    } else {
        CatalogueChange::Updated
    };
    let subject = catalogue_subject(EntityType::Character, catalogue_change);
    insert_catalogue_outbox_event(
        &mut tx,
        subject,
        input.character_id,
        next_version,
        None,
        now,
        input.traceparent.as_deref(),
    )
    .await?;
    tx.commit().await?;

    tracing::event!(
        name: "postgres_db.character.saved",
        Level::INFO,
        character.id = %input.character_id,
        character.version = next_version,
        outbox.subject = subject,
        "saved character {{character.id}} at version {{character.version}} with {{outbox.subject}}",
    );
    Ok(SaveCharacterOutcome {
        has_changed: true,
        version: next_version,
    })
}

/// Checks a character save's fields and child lists before any write.
///
/// # Errors
///
/// Returns an invalid-argument error naming the first field that is out of range or empty.
fn validate_save_character_input(input: &SaveCharacterInput) -> Result<(), Error> {
    if input.name.trim().is_empty() {
        return Err(Error::invalid_argument("character name must not be empty"));
    }
    if input.favorites.is_some_and(|favorites| favorites < 0) {
        return Err(Error::invalid_argument("favorites must be >= 0"));
    }
    if input.merged_record_hash.is_empty() {
        return Err(Error::invalid_argument(
            "merged_record_hash must not be empty",
        ));
    }
    if input.merge_version < 0 {
        return Err(Error::invalid_argument("merge_version must be >= 0"));
    }
    validate_defined_terms(&input.traits, "trait")?;
    for (field_name, values) in [
        ("name_variations", &input.name_variations),
        ("nicknames", &input.nicknames),
        ("images", &input.images),
    ] {
        if values.iter().any(|value| value.trim().is_empty()) {
            return Err(Error::invalid_argument(format!(
                "character {field_name} must not hold an empty value"
            )));
        }
    }
    for (field_name, entries) in [
        ("attributes", &input.attributes),
        ("spoiler_attributes", &input.spoiler_attributes),
    ] {
        if entries
            .iter()
            .any(|(name, value)| name.trim().is_empty() || value.trim().is_empty())
        {
            return Err(Error::invalid_argument(format!(
                "character {field_name} names and values must not be empty"
            )));
        }
    }
    if input.animeography.iter().any(|appearance| {
        appearance.anime_page_source.page_key.entity_type() != EntityType::Anime
            || appearance.role.trim().is_empty()
    }) {
        return Err(Error::invalid_argument(
            "character_animeography must name an anime page with a role",
        ));
    }
    if input.mangaography.iter().any(|entry| {
        entry.role.trim().is_empty()
            || entry.xrefs.iter().any(|xref| {
                xref.provider.trim().is_empty()
                    || xref.external_id.trim().is_empty()
                    || xref.url.trim().is_empty()
            })
    }) {
        return Err(Error::invalid_argument(
            "character_mangaography provider, external ID, URL and role must not be empty",
        ));
    }
    Ok(())
}

/// Records each manga or novel page a character's mangaography names, with its URL and title.
///
/// A page no work has related yet is added to `source_material_xref` with its URL, its title
/// and no source material, so a read shows the entry's URL and title. A work's save that later
/// relates the source material attaches the page to it. Several entries naming one page give
/// the longest URL and the first title.
///
/// The pages are locked shared first, so this save waits for a work's save of the same pages but
/// not for other characters. The rows are then written in page key order:
///
/// - Only missing rows are inserted. `ON CONFLICT DO NOTHING` alone would wait for a recorded row
///   another character's save has just given a title.
/// - A recorded row keeps its URL, which the work relating the page owns, and gets the title
///   only while its title is empty. The fill takes rows locked with `SKIP LOCKED`, since another
///   character's save holding the row is giving it a title too.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn record_mangaography_pages(
    tx: &mut Transaction<'_, Postgres>,
    mangaography: &[CharacterMangaographyInput],
) -> Result<(), Error> {
    lock_source_material_xrefs(
        tx,
        mangaography.iter().flat_map(|entry| entry.xrefs.iter()),
        PageLockMode::Shared,
    )
    .await?;
    let details_by_page = collect_named_page_details(
        mangaography
            .iter()
            .flat_map(|entry| entry.xrefs.iter())
            .map(|xref| {
                (
                    (xref.provider.as_str(), xref.external_id.as_str()),
                    NamedPageDetails {
                        source: Some(xref.url.as_str()),
                        title: xref.title.as_deref(),
                    },
                )
            }),
    );
    if details_by_page.is_empty() {
        return Ok(());
    }
    let mut providers = Vec::with_capacity(details_by_page.len());
    let mut external_ids = Vec::with_capacity(details_by_page.len());
    let mut sources = Vec::with_capacity(details_by_page.len());
    let mut titles = Vec::with_capacity(details_by_page.len());
    for ((provider, external_id), page_details) in details_by_page {
        providers.push(provider);
        external_ids.push(external_id);
        sources.push(page_details.source);
        titles.push(page_details.title);
    }
    sqlx::query!(
        r#"
        WITH named AS (
            SELECT provider, external_id, source, title
            FROM UNNEST($1::text[], $2::text[], $3::text[], $4::text[])
                 AS page(provider, external_id, source, title)
        ),
        added AS (
            INSERT INTO source_material_xref (provider, external_id, source, title)
            SELECT named.provider, named.external_id, named.source, named.title
            FROM named
            WHERE NOT EXISTS (
                SELECT 1 FROM source_material_xref stored_xref
                WHERE stored_xref.provider = named.provider
                  AND stored_xref.external_id = named.external_id
            )
            ORDER BY named.provider, named.external_id
            ON CONFLICT (provider, external_id) DO NOTHING
        ),
        untitled AS (
            SELECT xref.provider, xref.external_id
            FROM source_material_xref xref
            JOIN named USING (provider, external_id)
            WHERE xref.title IS NULL AND named.title IS NOT NULL
            ORDER BY xref.provider, xref.external_id
            FOR NO KEY UPDATE OF xref SKIP LOCKED
        )
        UPDATE source_material_xref xref
        SET title = named.title
        FROM named
        JOIN untitled USING (provider, external_id)
        WHERE xref.provider = named.provider
          AND xref.external_id = named.external_id
        "#,
        &providers as &[&str],
        &external_ids as &[&str],
        &sources as &[Option<&str>],
        &titles as &[Option<&str>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Adds new traits to the shared `trait` table and relabels stored ones a lower-ranked spelling beats.
///
/// Traits are written in key order and the rows to relabel are locked in key order, so two
/// saves at once take their row locks in the same order. A trait a concurrent save adds
/// after this statement starts keeps that save's spelling until a later save brings a
/// lower-ranked one.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn upsert_traits(
    tx: &mut Transaction<'_, Postgres>,
    traits: &[DefinedTermInput],
) -> Result<(), Error> {
    let terms = build_defined_term_columns(traits);
    if terms.is_empty() {
        return Ok(());
    }
    sqlx::query!(
        "WITH proposed AS (
             SELECT * FROM UNNEST($1::text[], $2::text[], $3::int2[])
                 AS entry(key, name, provider_rank)
         ),
         inserted AS (
             INSERT INTO trait (key, name, provider_rank)
             SELECT key, name, provider_rank FROM proposed ORDER BY key
             ON CONFLICT (key) DO NOTHING
         ),
         outranked AS (
             SELECT trait.key FROM trait JOIN proposed ON proposed.key = trait.key
             WHERE proposed.provider_rank < trait.provider_rank
             ORDER BY trait.key
             FOR NO KEY UPDATE OF trait
         )
         UPDATE trait SET name = proposed.name, provider_rank = proposed.provider_rank
         FROM proposed JOIN outranked ON outranked.key = proposed.key
         WHERE trait.key = proposed.key AND proposed.provider_rank < trait.provider_rank",
        &terms.keys,
        &terms.names,
        &terms.provider_ranks,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Writes the character's own columns, its new version and its merge metadata.
///
/// The first merge also sets `merged_at`.
///
/// # Errors
///
/// Returns a database error when the update fails.
async fn update_character_row(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveCharacterInput,
    next_version: i64,
    now: DateTime<Utc>,
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        UPDATE character
        SET
            name = $2,
            name_native = $3,
            favorites = $4,
            version = $5,
            merged_record_hash = $6,
            merge_version = $7,
            merge_requested_at = NULL,
            merged_at = COALESCE(merged_at, $8),
            updated_at = $8
        WHERE id = $1
        "#,
        input.character_id,
        input.name,
        input.name_native,
        input.favorites,
        next_version,
        input.merged_record_hash,
        input.merge_version,
        now,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a character's name variations and nicknames in place.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn sync_character_names(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveCharacterInput,
) -> Result<(), Error> {
    let name_variations = sort_unique(&input.name_variations);
    let nicknames = sort_unique(&input.nicknames);
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM character_name_variation
             WHERE character_id = $1 AND name_variation <> ALL($2::text[])
         )
         INSERT INTO character_name_variation (character_id, name_variation)
         SELECT $1, name_variation FROM UNNEST($2::text[]) AS entry(name_variation)
         ON CONFLICT DO NOTHING",
        input.character_id,
        &name_variations,
    )
    .execute(&mut **tx)
    .await?;
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM character_nickname WHERE character_id = $1 AND nickname <> ALL($2::text[])
         )
         INSERT INTO character_nickname (character_id, nickname)
         SELECT $1, nickname FROM UNNEST($2::text[]) AS entry(nickname)
         ON CONFLICT DO NOTHING",
        input.character_id,
        &nicknames,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a character's traits and images in place.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn sync_character_traits_and_images(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveCharacterInput,
) -> Result<(), Error> {
    let trait_keys = build_defined_term_columns(&input.traits).keys;
    let images = sort_unique(&input.images);
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM character_trait
             WHERE character_id = $1 AND trait_key <> ALL($2::text[])
         )
         INSERT INTO character_trait (character_id, trait_key)
         SELECT $1, key FROM UNNEST($2::text[]) AS entry(key)
         ON CONFLICT DO NOTHING",
        input.character_id,
        &trait_keys,
    )
    .execute(&mut **tx)
    .await?;
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM character_image WHERE character_id = $1 AND source <> ALL($2::text[])
         )
         INSERT INTO character_image (character_id, source)
         SELECT $1, source FROM UNNEST($2::text[]) AS entry(source)
         ON CONFLICT DO NOTHING",
        input.character_id,
        &images,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a character's attributes and structured spoiler attributes in place.
///
/// Each map is keyed by its attribute name, so a value changes only on the row whose value
/// differs.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn sync_character_attribute_maps(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveCharacterInput,
) -> Result<(), Error> {
    let (attribute_names, attribute_values): (Vec<&str>, Vec<&str>) = input
        .attributes
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .unzip();
    let (spoiler_names, spoiler_values): (Vec<&str>, Vec<&str>) = input
        .spoiler_attributes
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .unzip();
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM character_attribute
             WHERE character_id = $1 AND attribute_name <> ALL($2::text[])
         )
         INSERT INTO character_attribute AS stored (character_id, attribute_name, attribute_value)
         SELECT $1, attribute_name, attribute_value
         FROM UNNEST($2::text[], $3::text[]) AS entry(attribute_name, attribute_value)
         ON CONFLICT (character_id, attribute_name) DO UPDATE
           SET attribute_value = excluded.attribute_value
           WHERE stored.attribute_value IS DISTINCT FROM excluded.attribute_value",
        input.character_id,
        &attribute_names as &[&str],
        &attribute_values as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM character_spoiler_attribute
             WHERE character_id = $1 AND spoiler_name <> ALL($2::text[])
         )
         INSERT INTO character_spoiler_attribute AS stored (character_id, spoiler_name, spoiler_value)
         SELECT $1, spoiler_name, spoiler_value
         FROM UNNEST($2::text[], $3::text[]) AS entry(spoiler_name, spoiler_value)
         ON CONFLICT (character_id, spoiler_name) DO UPDATE
           SET spoiler_value = excluded.spoiler_value
           WHERE stored.spoiler_value IS DISTINCT FROM excluded.spoiler_value",
        input.character_id,
        &spoiler_names as &[&str],
        &spoiler_values as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs the works a character appears in, in place, each held by the work's page.
///
/// A page given twice keeps its strongest role, by the `character_role` rank. One statement
/// deletes the pages the merge no longer lists, inserts new ones and updates a role only when
/// it differs.
///
/// # Errors
///
/// Returns a database error when the statement fails, such as a foreign-key error for an
/// unknown role.
async fn sync_character_animeography(
    tx: &mut Transaction<'_, Postgres>,
    character_id: Uuid,
    animeography: &[CharacterAppearanceInput],
) -> Result<(), Error> {
    let providers: Vec<&str> = animeography
        .iter()
        .map(|appearance| appearance.anime_page_source.page_key.provider().as_str())
        .collect();
    let addresses: Vec<&str> = animeography
        .iter()
        .map(|appearance| appearance.anime_page_source.page_key.address().as_str())
        .collect();
    let roles: Vec<&str> = animeography
        .iter()
        .map(|appearance| appearance.role.as_str())
        .collect();
    sqlx::query!(
        "WITH listed AS (
             SELECT DISTINCT ON (entry.provider, entry.address)
                    entry.provider, entry.address, entry.role
             FROM UNNEST($2::text[], $3::text[], $4::text[]) AS entry(provider, address, role)
             LEFT JOIN character_role role_order ON role_order.value = entry.role
             ORDER BY entry.provider, entry.address, role_order.rank
         ),
         removed AS (
             DELETE FROM character_animeography stored
             WHERE stored.character_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.provider = stored.anime_page_provider
                     AND listed.address = stored.anime_page_address
               )
         )
         INSERT INTO character_animeography AS stored (
             character_id, anime_page_provider, anime_page_address, role
         )
         SELECT $1, provider, address, role FROM listed
         ON CONFLICT (character_id, anime_page_provider, anime_page_address) DO UPDATE
           SET role = excluded.role
           WHERE stored.role IS DISTINCT FROM excluded.role",
        character_id,
        &providers as &[&str],
        &addresses as &[&str],
        &roles as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs the manga and novels a character appears in, in place, each held by its provider identifier.
///
/// The source material is found by joining the identifier to `source_material_xref`, so
/// source material stored after the character still reaches it. An identifier given twice
/// keeps its strongest role, by the `character_role` rank, and a role changes only when it
/// differs.
///
/// # Errors
///
/// Returns a database error when the statement fails, such as a foreign-key error for an
/// unknown role.
async fn sync_character_mangaography(
    tx: &mut Transaction<'_, Postgres>,
    character_id: Uuid,
    mangaography: &[CharacterMangaographyInput],
) -> Result<(), Error> {
    let page_count: usize = mangaography.iter().map(|entry| entry.xrefs.len()).sum();
    let mut providers: Vec<&str> = Vec::with_capacity(page_count);
    let mut external_ids: Vec<&str> = Vec::with_capacity(page_count);
    let mut roles: Vec<&str> = Vec::with_capacity(page_count);
    for entry in mangaography {
        for xref in &entry.xrefs {
            providers.push(&xref.provider);
            external_ids.push(&xref.external_id);
            roles.push(&entry.role);
        }
    }
    sqlx::query!(
        "WITH listed AS (
             SELECT DISTINCT ON (entry.provider, entry.external_id)
                    entry.provider, entry.external_id, entry.role
             FROM UNNEST($2::text[], $3::text[], $4::text[]) AS entry(provider, external_id, role)
             LEFT JOIN character_role role_order ON role_order.value = entry.role
             ORDER BY entry.provider, entry.external_id, role_order.rank
         ),
         removed AS (
             DELETE FROM character_mangaography stored
             WHERE stored.character_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.provider = stored.source_material_provider
                     AND listed.external_id = stored.source_material_external_id
               )
         )
         INSERT INTO character_mangaography AS stored (
             character_id, source_material_provider, source_material_external_id, role
         )
         SELECT $1, provider, external_id, role FROM listed
         ON CONFLICT (character_id, source_material_provider, source_material_external_id)
           DO UPDATE SET role = excluded.role
           WHERE stored.role IS DISTINCT FROM excluded.role",
        character_id,
        &providers as &[&str],
        &external_ids as &[&str],
        &roles as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Recomputes `FEATURES` and `APPEARS_IN` edges for one or more characters in one pass.
///
/// A work is reached when one of a character's `character_animeography` pages is that
/// undeleted work's source page. Each `(character, anime)` pair gets one edge each way,
/// however many of the work's pages the character names.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn recompute_characters_graph_edges(
    tx: &mut Transaction<'_, Postgres>,
    character_ids: &[Uuid],
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        -- reached_anime holds every (character, anime) pair the characters reach, once each.
        WITH reached_anime AS (
            SELECT DISTINCT appearance.character_id, anime_page.anime_id
            FROM character_animeography appearance
            JOIN anime_source anime_page
              ON anime_page.provider = appearance.anime_page_provider
             AND anime_page.address = appearance.anime_page_address
            JOIN anime ON anime.id = anime_page.anime_id AND anime.deleted_at IS NULL
            WHERE appearance.character_id = ANY($1)
        ),
        wanted AS (
            SELECT anime_id AS from_id, 'anime' AS from_node_type, character_id AS to_id,
                   'character' AS to_node_type, 'FEATURES' AS edge_type
            FROM reached_anime
            UNION ALL
            SELECT character_id, 'character', anime_id, 'anime', 'APPEARS_IN' FROM reached_anime
        ),
        -- Only the edges no reached pair wants are deleted, so an unchanged edge keeps its row.
        removed AS (
            DELETE FROM graph_edge stored
            WHERE ((stored.from_id = ANY($1) AND stored.from_node_type = 'character'
                    AND stored.edge_type = 'APPEARS_IN')
                OR (stored.to_id = ANY($1) AND stored.to_node_type = 'character'
                    AND stored.edge_type = 'FEATURES'))
              AND NOT EXISTS (
                  SELECT 1 FROM wanted
                  WHERE wanted.from_id = stored.from_id
                    AND wanted.to_id = stored.to_id
                    AND wanted.edge_type = stored.edge_type
              )
        )
        INSERT INTO graph_edge (from_id, from_node_type, to_id, to_node_type, edge_type)
        SELECT from_id, from_node_type, to_id, to_node_type, edge_type FROM wanted
        ON CONFLICT DO NOTHING
        "#,
        character_ids
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Recomputes a single character's `FEATURES` and `APPEARS_IN` edges.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn recompute_character_graph_edges(
    tx: &mut Transaction<'_, Postgres>,
    character_id: Uuid,
) -> Result<(), Error> {
    recompute_characters_graph_edges(tx, &[character_id]).await
}

/// Updates every character whose appearances name any work page in `anime_pages`.
///
/// Each affected undeleted character is locked once in ascending ID order, gets a single
/// version bump, has its `FEATURES`/`APPEARS_IN` graph edges recomputed, and—once merged—gets
/// one `character.updated` outbox event carrying `traceparent`. The caller must hold exclusive
/// advisory locks on every page in `anime_pages`.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn notify_characters_naming_anime_pages(
    tx: &mut Transaction<'_, Postgres>,
    anime_pages: &BTreeSet<(Provider, &str)>,
    traceparent: Option<&str>,
) -> Result<u64, Error> {
    if anime_pages.is_empty() {
        return Ok(0);
    }
    let (providers, addresses): (Vec<&str>, Vec<&str>) = anime_pages
        .iter()
        .map(|(provider, address)| (provider.as_str(), *address))
        .unzip();

    // An UPDATE locks rows in no set order, so the rows are locked in ID order first.
    let character_ids: Vec<Uuid> = sqlx::query_scalar!(
        "SELECT id
         FROM character
         WHERE id IN (
             SELECT appearance.character_id
             FROM character_animeography appearance
             JOIN UNNEST($1::text[], $2::text[]) AS page(provider, address)
               ON appearance.anime_page_provider = page.provider
              AND appearance.anime_page_address = page.address
         )
           AND deleted_at IS NULL
         ORDER BY id
         FOR NO KEY UPDATE",
        &providers as &[&str],
        &addresses as &[&str],
    )
    .fetch_all(&mut **tx)
    .await?;
    if character_ids.is_empty() {
        return Ok(0);
    }

    let updated_characters = sqlx::query!(
        r#"
        UPDATE character
        SET version = version + 1
        WHERE id = ANY($1)
        RETURNING id, version, merged_at IS NOT NULL AS "is_merged!"
        "#,
        &character_ids,
    )
    .fetch_all(&mut **tx)
    .await?;

    recompute_characters_graph_edges(tx, &character_ids).await?;

    let transaction_time = crate::read_transaction_time(tx).await?;
    for updated_character in &updated_characters {
        if updated_character.is_merged {
            insert_catalogue_outbox_event(
                tx,
                catalogue_subject(EntityType::Character, CatalogueChange::Updated),
                updated_character.id,
                updated_character.version,
                None,
                transaction_time,
                traceparent,
            )
            .await?;
        }
    }
    Ok(u64::try_from(updated_characters.len()).unwrap_or(u64::MAX))
}

/// Lists the works a character appears in, each with its strongest role.
///
/// The result holds several anime, one [`CharacterAnime`] per anime the character reaches.
///
/// A work is listed when one of the character's pages for it is that undeleted work's
/// source page. The works are in role order, then by ID: `MAIN`, then `SUPPORTING`,
/// `BACKGROUND` and `UNKNOWN`.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::{CharacterAnime, list_character_anime};
/// # async fn example(
/// #     pool: &PgPool,
/// #     character_id: Uuid,
/// #     anime_id: Uuid,
/// # ) -> Result<(), postgres_db::Error> {
/// // The character's MAL and AniList pages both name the stored work, as MAIN and SUPPORTING.
/// let works = list_character_anime(pool, character_id).await?;
/// assert_eq!(works, vec![CharacterAnime { anime_id, role: "MAIN".to_owned() }]);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a database error when the query fails.
pub async fn list_character_anime(
    pool: &PgPool,
    character_id: Uuid,
) -> Result<Vec<CharacterAnime>, Error> {
    let rows = sqlx::query!(
        r#"
        SELECT
            anime_page.anime_id AS "anime_id!",
            (array_agg(appearance.role ORDER BY role_order.rank))[1] AS "role!"
        FROM character_animeography appearance
        JOIN character_role role_order ON role_order.value = appearance.role
        JOIN anime_source anime_page
          ON anime_page.provider = appearance.anime_page_provider
         AND anime_page.address = appearance.anime_page_address
        JOIN anime ON anime.id = anime_page.anime_id AND anime.deleted_at IS NULL
        WHERE appearance.character_id = $1
        GROUP BY anime_page.anime_id
        ORDER BY min(role_order.rank), anime_page.anime_id
        "#,
        character_id
    )
    .fetch_all(pool)
    .await?;
    Ok(rows
        .into_iter()
        .map(|row| CharacterAnime {
            anime_id: row.anime_id,
            role: row.role,
        })
        .collect())
}

/// Returns `values` sorted with repeats removed, ready for an `UNNEST` insert.
fn sort_unique(values: &[String]) -> Vec<String> {
    values
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_unique_returns_sorted_values_once() {
        let values = vec!["b".to_owned(), "a".to_owned(), "b".to_owned()];
        assert_eq!(sort_unique(&values), vec!["a".to_owned(), "b".to_owned()]);
    }
}
