//! Work loading and version-checked saving, with the save's outbox events.

use std::collections::HashMap;
use std::fmt;
use std::io::Read as _;
use std::time::SystemTime;

use chrono::{DateTime, Utc};
use echora_domain::{
    AnimeRating, AnimeSeason, AnimeStatus, AnimeType, EntityType, PageKey, Provider,
    SourceMaterialType,
};
use echora_protos::events_proto::v1::AnimeStatusChangedNotification;
use echora_protos::shared_proto::v1::AnimeStatus as ProtoAnimeStatus;
use event_bus::{ANIME_STATUS_CHANGED_SUBJECT, CatalogueChange, catalogue_subject};
use flate2::read::GzDecoder;
use prost::Message as _;
use prost_types::Timestamp;
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;
use uuid::Uuid;

use crate::anime_details::{sync_anime_details, validate_anime_details};
use crate::anime_relations::{sync_relations_and_graph, validate_relations_and_graph};
use crate::anime_schedule_and_stats::{sync_schedule_and_stats, validate_schedule_and_stats};
use crate::episode_sync::{
    load_known_episodes, sync_anime_episodes, validate_anime_episode_references,
};
use crate::outbox::{OutboxRow, insert_catalogue_outbox_events, insert_outbox_rows};
use crate::provider_page::{record_page_sources, record_referenced_page_sources};
use crate::{
    AnimeDetailsInput, AnimeRelationsAndGraphInput, AnimeScheduleAndStatsInput, EpisodeReference,
    Error, PageResponse, PageSource,
};
use crate::{begin_read_snapshot, read_transaction_time};

/// Minimum valid release year stored in `anime.year`.
pub(crate) const MIN_ANIME_YEAR: i16 = 1900;

/// Minimum valid calendar month (`1` = January).
const MIN_MONTH: i16 = 1;

/// Maximum valid calendar month (`12` = December).
const MAX_MONTH: i16 = 12;

/// Minimum valid rating score on the 10-point scale.
const MIN_SCORE: f64 = 0.0;

/// Maximum valid rating score on the 10-point scale.
const MAX_SCORE: f64 = 10.0;

/// Stored provider page with its decompressed responses returned by [`load_anime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSourcePage {
    /// Page identifier (`provider`, `entity_type`, `address`).
    pub page_key: PageKey,
    /// When the provider page was last fetched.
    pub fetched_at: DateTime<Utc>,
    /// Whether the page is confirmed dead.
    pub is_dead: bool,
    /// Whether the most recent fetch saw a provider not-found status.
    pub is_not_found: bool,
    /// Decompressed raw responses in deterministic `request_name` order.
    pub responses: Vec<PageResponse>,
}

/// Approved per-field override returned by [`load_anime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldCorrectionRecord {
    /// Dot-separated field name on the entity (for example `"episode_count"` or `"broadcast.jp_time"`).
    pub field_name: String,
    /// Protobuf message type name stored in `google.protobuf.Any.type_url`.
    pub value_message: String,
    /// Serialized protobuf value bytes.
    pub value: Vec<u8>,
    /// Reviewer or service that approved the correction.
    pub approved_by: String,
    /// When the correction was approved.
    pub approved_at: DateTime<Utc>,
}

/// Merge inputs returned by [`load_anime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadAnimeOutcome {
    /// Current optimistic-locking version of the work.
    pub version: i64,
    /// Linked source pages with their raw responses.
    pub source_pages: Vec<LoadedSourcePage>,
    /// Linked partial-source page keys (never fetched for this work).
    pub partial_source_pages: Vec<PageKey>,
    /// Approved per-field corrections to apply after merging.
    pub corrections: Vec<FieldCorrectionRecord>,
    /// Episodes the work already lists, then its soft-deleted ones, so the merge keeps their IDs
    /// and brings a deleted one back when a provider lists its number again.
    pub known_episodes: Vec<EpisodeReference>,
}

/// Canonical work columns and merge metadata passed to [`save_anime`].
#[derive(Debug, Clone, PartialEq)]
pub struct SaveAnimeInput {
    /// UUID of the existing work row to update.
    pub anime_id: Uuid,
    /// Optimistic concurrency version expected in PostgreSQL.
    pub expected_version: i64,
    /// Primary display title.
    pub title: String,
    /// English title, if known.
    pub title_english: Option<String>,
    /// Japanese title, if known.
    pub title_japanese: Option<String>,
    /// Format of the work.
    pub anime_type: AnimeType,
    /// Airing status.
    pub status: AnimeStatus,
    /// Age rating.
    pub rating: AnimeRating,
    /// Premiere season, if known.
    pub season: Option<AnimeSeason>,
    /// Format of the material the work is based on, if known.
    pub source_material: Option<SourceMaterialType>,
    /// Release year (`>= 1900`), if known.
    pub year: Option<i16>,
    /// Premiere month (`1..=12`), if known.
    pub month: Option<i16>,
    /// Total episode count (`>= 0`).
    pub episode_count: i32,
    /// Episode duration in seconds (`>= 0`), if known.
    pub duration_seconds: Option<i32>,
    /// Explicit NSFW flag, if known.
    pub is_nsfw: Option<bool>,
    /// ISO 3166-1 alpha-2 country code, if known.
    pub country_of_origin: Option<String>,
    /// Premiere timestamp, if known.
    pub aired_from: Option<DateTime<Utc>>,
    /// Finale timestamp, if known.
    pub aired_to: Option<DateTime<Utc>>,
    /// Confidence-weighted score (`MIN_SCORE..=MAX_SCORE`), if known.
    pub score_weighted: Option<f64>,
    /// Arithmetic mean score (`MIN_SCORE..=MAX_SCORE`), if known.
    pub score_mean: Option<f64>,
    /// Median score (`MIN_SCORE..=MAX_SCORE`), if known.
    pub score_median: Option<f64>,
    /// Version-prefixed canonical hash of the merged record.
    pub merged_record_hash: String,
    /// Version of the mapping and merge code that produced this save.
    pub merge_version: i32,
    /// Optional W3C `traceparent` header propagated into outbox rows.
    pub traceparent: Option<String>,
    /// URL the merge chose for each page the entity holds as a source.
    pub page_sources: Vec<PageSource>,
    /// URL of each page the work holds as a partial source.
    ///
    /// The work holding the page as a source owns its URL, so the save fills a URL only while
    /// none is stored. A partial-source page no work holds as a source gets its URL this way.
    pub partial_page_sources: Vec<PageSource>,
    /// Work names, classification lists, themes, and images.
    pub details: AnimeDetailsInput,
    /// Theme songs, trailers, links, streaming, statistics, broadcast, and hiatus.
    pub schedule_and_stats: AnimeScheduleAndStatsInput,
    /// Relations, source material, and companies.
    pub relations_and_graph: AnimeRelationsAndGraphInput,
    /// Episodes listed by the work's merge.
    pub episodes: Vec<EpisodeReference>,
}

/// Result returned by [`save_anime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveAnimeOutcome {
    /// Whether the canonical hash differed and database state was updated.
    pub has_changed: bool,
    /// Work version after the save attempt.
    pub version: i64,
    /// Created or brought-back episode IDs to refresh next.
    pub created_episode_ids: Vec<Uuid>,
    /// Existing episode IDs whose list entries changed.
    pub updated_episode_ids: Vec<Uuid>,
}

/// Loads a work's version, linked pages, and approved corrections for merging.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::load_anime;
/// # async fn example(pool: &PgPool, anime_id: Uuid) -> Result<(), Box<dyn std::error::Error>> {
/// // A work the seed load just created: its MAL page is linked but not fetched yet, and
/// // an AniDB page listing the larger work it is part of is linked as a partial source.
/// let loaded = load_anime(pool, anime_id).await?;
/// assert_eq!(loaded.version, 1);
/// assert_eq!(loaded.source_pages, Vec::new(), "a page never fetched has nothing to merge");
/// assert_eq!(
///     loaded.partial_source_pages,
///     vec![PageKey::new(Provider::AniDb, EntityType::Anime, "69")?]
/// );
/// assert_eq!(loaded.corrections, Vec::new());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_not_found`] when `anime_id` does not exist or is deleted,
/// [`Error::is_corrupt_data`] when a stored page key, URL or body cannot be read, or a database
/// error when a query fails.
pub async fn load_anime(pool: &PgPool, anime_id: Uuid) -> Result<LoadAnimeOutcome, Error> {
    // Read version, linked page metadata, response bodies, and corrections from
    // one consistent snapshot so concurrent store_page calls cannot mix fields.
    let mut tx = begin_read_snapshot(pool).await?;

    let version = sqlx::query_scalar!(
        r#"
        SELECT version
        FROM anime
        WHERE id = $1 AND deleted_at IS NULL
        "#,
        anime_id
    )
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(Error::not_found)?;

    let (source_pages, partial_source_pages) = load_linked_pages(&mut tx, anime_id).await?;
    let corrections = load_anime_corrections(&mut tx, anime_id).await?;
    let known_episodes = load_known_episodes(&mut tx, anime_id).await?;
    tx.commit().await?;

    Ok(LoadAnimeOutcome {
        version,
        source_pages,
        partial_source_pages,
        corrections,
        known_episodes,
    })
}

/// Loads a work's fetched source pages and its partial-source page keys.
///
/// A source page that was never fetched is left out, since the merge has nothing to read.
///
/// # Errors
///
/// Returns a database error when a query fails, or a corrupt-data error when a stored page key
/// no longer passes validation or a stored body cannot be decompressed.
async fn load_linked_pages(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<(Vec<LoadedSourcePage>, Vec<PageKey>), Error> {
    let source_rows = sqlx::query!(
        r#"
        SELECT
            source.provider AS "provider!: Provider",
            source.entity_type AS "entity_type!: EntityType",
            source.address,
            pp.fetched_at,
            pp.is_dead,
            pp.missing_since
        FROM anime_source source
        JOIN provider_page pp
          ON pp.provider = source.provider
         AND pp.entity_type = source.entity_type
         AND pp.address = source.address
        WHERE source.anime_id = $1
        ORDER BY source.provider, source.address
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| Error::from_typed_query(err, format_args!("source page of anime {anime_id}")))?;

    let mut responses_by_page = load_source_responses_by_page(tx, anime_id).await?;
    let mut source_pages = Vec::new();
    for row in source_rows {
        let Some(fetched_at) = row.fetched_at else {
            continue;
        };
        let page_key =
            PageKey::new(row.provider, row.entity_type, row.address.as_str()).map_err(|err| {
                Error::corrupt_data_with_source(format!("source page of anime {anime_id}"), err)
            })?;
        let responses = responses_by_page
            .remove(&(row.provider, row.entity_type, row.address))
            .unwrap_or_default();
        source_pages.push(LoadedSourcePage {
            page_key,
            fetched_at,
            is_dead: row.is_dead,
            is_not_found: row.missing_since.is_some(),
            responses,
        });
    }

    let partial_source_rows = sqlx::query!(
        r#"
        SELECT
            provider AS "provider!: Provider",
            entity_type AS "entity_type!: EntityType",
            address
        FROM anime_partial_source
        WHERE anime_id = $1
        ORDER BY provider, address
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(err, format_args!("partial-source page of anime {anime_id}"))
    })?;

    let mut partial_source_pages = Vec::with_capacity(partial_source_rows.len());
    for row in partial_source_rows {
        let page_key = PageKey::new(row.provider, row.entity_type, row.address).map_err(|err| {
            Error::corrupt_data_with_source(format!("partial-source page of anime {anime_id}"), err)
        })?;
        partial_source_pages.push(page_key);
    }

    Ok((source_pages, partial_source_pages))
}

/// Loads the decompressed responses of a work's source pages, grouped by page.
///
/// # Errors
///
/// Returns a database error when the query fails, or a corrupt-data error when a stored page's
/// provider or entity type is unknown or a stored body cannot be decompressed.
async fn load_source_responses_by_page(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<HashMap<(Provider, EntityType, String), Vec<PageResponse>>, Error> {
    let response_rows = sqlx::query!(
        r#"
        SELECT
            ppr.provider AS "provider!: Provider",
            ppr.entity_type AS "entity_type!: EntityType",
            ppr.address,
            ppr.request_name,
            ppr.content_type,
            ppr.body
        FROM anime_source source
        JOIN provider_page_response ppr
          ON ppr.provider = source.provider
         AND ppr.entity_type = source.entity_type
         AND ppr.address = source.address
        WHERE source.anime_id = $1
        ORDER BY ppr.provider, ppr.address, ppr.request_name
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("source page response of anime {anime_id}"),
        )
    })?;

    let mut responses_by_page: HashMap<(Provider, EntityType, String), Vec<PageResponse>> =
        HashMap::new();
    for row in response_rows {
        let body = decompress_body(
            &row.body,
            &row.request_name,
            format_args!("{}:anime:{}", row.provider, row.address),
        )?;
        responses_by_page
            .entry((row.provider, row.entity_type, row.address))
            .or_default()
            .push(PageResponse {
                request_name: row.request_name,
                content_type: row.content_type,
                body,
            });
    }
    Ok(responses_by_page)
}

/// Loads a work's approved field corrections in field-name order.
///
/// Corrections of AI-only fields are left out, since the merge never writes those fields.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn load_anime_corrections(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<FieldCorrectionRecord>, Error> {
    let correction_rows = sqlx::query!(
        r#"
        SELECT field_name, value_message, value, approved_by, approved_at
        FROM anime_field_correction
        WHERE anime_id = $1 AND field_name <> ALL($2)
        ORDER BY field_name
        "#,
        anime_id,
        EntityType::Anime.get_ai_only_field_names() as &[&str]
    )
    .fetch_all(&mut **tx)
    .await?;

    Ok(correction_rows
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

/// Saves a merged work if `expected_version` matches and its hash changed.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::{save_anime, SaveAnimeInput, SaveAnimeOutcome};
/// # async fn example(
/// #     pool: &PgPool,
/// #     input: &SaveAnimeInput,
/// #     new_episode_id: Uuid,
/// # ) -> Result<(), postgres_db::Error> {
/// // The work's first merge, at the version its load returned, listing one new episode.
/// let first_save = save_anime(pool, input).await?;
/// assert_eq!(
///     first_save,
///     SaveAnimeOutcome {
///         has_changed: true,
///         version: input.expected_version + 1,
///         created_episode_ids: vec![new_episode_id],
///         updated_episode_ids: Vec::new(),
///     }
/// );
///
/// // The same merged record saved again writes nothing and keeps the version.
/// let mut repeated_input = input.clone();
/// repeated_input.expected_version = first_save.version;
/// let repeated_save = save_anime(pool, &repeated_input).await?;
/// assert_eq!(
///     repeated_save,
///     SaveAnimeOutcome {
///         has_changed: false,
///         version: first_save.version,
///         created_episode_ids: Vec::new(),
///         updated_episode_ids: Vec::new(),
///     }
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] for out-of-range fields,
/// [`Error::is_not_found`] when the work does not exist or is deleted,
/// [`Error::is_version_conflict`] when the stored version differs from
/// `expected_version`, or [`Error::is_corrupt_data`] when the stored status or a stored
/// relation cannot be read.
pub async fn save_anime(pool: &PgPool, input: &SaveAnimeInput) -> Result<SaveAnimeOutcome, Error> {
    validate_save_input(input)?;

    let mut tx = pool.begin().await?;
    let outcome = save_anime_in_tx(&mut tx, input).await?;
    tx.commit().await?;

    tracing::event!(
        name: "postgres_db.anime.saved",
        Level::INFO,
        anime.id = %input.anime_id,
        anime.version = outcome.version,
        anime.has_changed = outcome.has_changed,
        "saved anime {{anime.id}} at version {{anime.version}}",
    );

    Ok(outcome)
}

/// Saves a merged work inside `tx` when its version matches and its hash changed.
///
/// An unchanged hash clears `merge_requested_at` and records `merge_version`, so the
/// entity stops being due for a merge-code upgrade, and writes nothing else.
///
/// # Errors
///
/// Returns a not-found error for a missing or deleted work, a version conflict when
/// `expected_version` is stale, an invalid-argument error for invalid child rows, a
/// corrupt-data error when the stored status or a stored relation cannot be read, or a
/// database error when a query fails.
async fn save_anime_in_tx(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveAnimeInput,
) -> Result<SaveAnimeOutcome, Error> {
    // Every path takes the locks of the work pages it names, then shared rows, then entity rows,
    // so two writers always lock in the same order; see lock_relation_target_pages. The manga and
    // episode pages are locked after the work's row, each before its own rows are written.
    crate::anime_relations::lock_relation_target_pages(tx, &input.relations_and_graph.relations)
        .await?;
    record_page_sources(tx, EntityType::Anime, input.anime_id, &input.page_sources).await?;
    record_referenced_page_sources(
        tx,
        input
            .relations_and_graph
            .relations
            .iter()
            .map(|relation| &relation.target_page_source)
            .chain(&input.partial_page_sources),
    )
    .await?;
    upsert_anime_shared_rows(tx, input).await?;
    let existing_anime = sqlx::query!(
        r#"
        SELECT
            version,
            status,
            merged_at,
            merged_record_hash
        FROM anime
        WHERE id = $1 AND deleted_at IS NULL
        FOR NO KEY UPDATE
        "#,
        input.anime_id
    )
    .fetch_optional(&mut **tx)
    .await?
    .ok_or_else(Error::not_found)?;

    if existing_anime.version != input.expected_version {
        return Err(Error::version_conflict(format!(
            "expected version {}, stored version {}",
            input.expected_version, existing_anime.version
        )));
    }

    let episode_page_sources = input
        .episodes
        .iter()
        .flat_map(|episode| episode.page_sources.iter());
    if existing_anime.merged_record_hash.as_deref() == Some(input.merged_record_hash.as_str()) {
        record_referenced_page_sources(tx, episode_page_sources).await?;
        sqlx::query!(
            r#"
            UPDATE anime
            SET merge_requested_at = NULL,
                merge_version = $2
            WHERE id = $1
              AND (merge_requested_at IS NOT NULL OR merge_version IS DISTINCT FROM $2)
            "#,
            input.anime_id,
            input.merge_version
        )
        .execute(&mut **tx)
        .await?;

        return Ok(SaveAnimeOutcome {
            has_changed: false,
            version: existing_anime.version,
            created_episode_ids: Vec::new(),
            updated_episode_ids: Vec::new(),
        });
    }

    let next_version = existing_anime.version + 1;
    let now = read_transaction_time(tx).await?;
    let is_first_merge = existing_anime.merged_at.is_none();

    update_anime_row(tx, input, next_version, now).await?;
    sync_anime_details(tx, input.anime_id, &input.details).await?;
    sync_schedule_and_stats(tx, input.anime_id, &input.schedule_and_stats).await?;
    sync_relations_and_graph(tx, input.anime_id, &input.relations_and_graph).await?;
    let synced_episodes = sync_anime_episodes(
        tx,
        input.anime_id,
        &input.episodes,
        now,
        input.traceparent.as_deref(),
    )
    .await?;
    // The sync locks the pages it links. Filling a page's URL earlier would hold its row while
    // waiting for that lock, against a fetch of the page, which takes the lock and then the row.
    record_referenced_page_sources(tx, episode_page_sources).await?;
    emit_anime_outbox_events(
        tx,
        input,
        next_version,
        now,
        is_first_merge,
        existing_anime.status.as_deref(),
    )
    .await?;

    Ok(SaveAnimeOutcome {
        has_changed: true,
        version: next_version,
        created_episode_ids: synced_episodes.created_episode_ids,
        updated_episode_ids: synced_episodes.updated_episode_ids,
    })
}

/// Adds or updates every shared row a work's save references, before the work's row is locked.
///
/// The tables are written in one fixed order, each in sorted key order: the shared names
/// and themes, then external sources and trailers. An episode's save writes its external
/// sources in the same order before it locks the episode's row. Every writer therefore
/// takes these locks in one order and before any entity row, so no two saves can each
/// hold what the other waits for.
///
/// # Errors
///
/// Returns a database error when an insert or upsert fails.
async fn upsert_anime_shared_rows(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveAnimeInput,
) -> Result<(), Error> {
    crate::anime_details::upsert_shared_detail_rows(tx, &input.details).await?;
    crate::anime_schedule_and_stats::upsert_shared_schedule_rows(tx, &input.schedule_and_stats)
        .await
}

/// Writes the work's own columns, its new version and its merge metadata.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn update_anime_row(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveAnimeInput,
    next_version: i64,
    now: DateTime<Utc>,
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        UPDATE anime
        SET
            title = $2,
            title_english = $3,
            title_japanese = $4,
            type = $5,
            status = $6,
            rating = $7,
            season = $8,
            source_material = $9,
            year = $10,
            month = $11,
            episode_count = $12,
            duration_seconds = $13,
            is_nsfw = $14,
            -- sqlx maps no domain parameter; the column's country_code still checks it
            country_of_origin = $15::text,
            aired_from = $16,
            aired_to = $17,
            score_weighted = $18::float8::numeric(4, 2),
            score_mean = $19::float8::numeric(4, 2),
            score_median = $20::float8::numeric(4, 2),
            version = $21,
            merged_record_hash = $22,
            merge_version = $23,
            merge_requested_at = NULL,
            merged_at = COALESCE(merged_at, $24),
            updated_at = $24
        WHERE id = $1
        "#,
        input.anime_id,
        input.title,
        input.title_english,
        input.title_japanese,
        input.anime_type.as_str(),
        input.status.as_str(),
        input.rating.as_str(),
        input.season.map(AnimeSeason::as_str),
        input.source_material.map(SourceMaterialType::as_str),
        input.year,
        input.month,
        input.episode_count,
        input.duration_seconds,
        input.is_nsfw,
        input.country_of_origin,
        input.aired_from,
        input.aired_to,
        input.score_weighted,
        input.score_mean,
        input.score_median,
        next_version,
        input.merged_record_hash,
        input.merge_version,
        now,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Writes the work's catalogue event, and its status notification when the status changed.
///
/// The first merge writes `anime.created`, and later merges write `anime.updated`.
///
/// # Errors
///
/// Returns a corrupt-data error for an unknown stored previous status, or a database error when
/// an insert fails.
async fn emit_anime_outbox_events(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveAnimeInput,
    next_version: i64,
    now: DateTime<Utc>,
    is_first_merge: bool,
    previous_status: Option<&str>,
) -> Result<(), Error> {
    let catalogue_change = if is_first_merge {
        CatalogueChange::Created
    } else {
        CatalogueChange::Updated
    };
    insert_catalogue_outbox_events(
        tx,
        catalogue_subject(EntityType::Anime, catalogue_change),
        &[(input.anime_id, next_version)],
        None,
        now,
        input.traceparent.as_deref(),
    )
    .await?;

    if !is_first_merge
        && let Some(stored_status) = previous_status
        && stored_status != input.status.as_str()
    {
        let previous_status: AnimeStatus = stored_status.parse().map_err(|err| {
            Error::corrupt_data_with_source(format!("status of anime {}", input.anime_id), err)
        })?;
        let notif_event_id = Uuid::now_v7();
        let notification = AnimeStatusChangedNotification {
            event_id: notif_event_id.to_string(),
            saved_at: Some(to_proto_timestamp(now)),
            anime_id: input.anime_id.to_string(),
            anime_title: input.title.clone(),
            previous_status: ProtoAnimeStatus::from(previous_status).into(),
            current_status: ProtoAnimeStatus::from(input.status).into(),
        };
        let outbox_row = OutboxRow {
            event_id: notif_event_id,
            entity_id: input.anime_id,
            version: next_version,
            payload: notification.encode_to_vec(),
        };
        insert_outbox_rows(
            tx,
            ANIME_STATUS_CHANGED_SUBJECT,
            &[outbox_row],
            input.traceparent.as_deref(),
        )
        .await?;
    }
    Ok(())
}

/// Checks that `country` is an ISO 3166-1 alpha-2 code.
///
/// A code is two uppercase ASCII letters, such as `JP`.
fn is_country_code(country: &str) -> bool {
    country.len() == 2 && country.bytes().all(|byte| byte.is_ascii_uppercase())
}

/// Checks a work save's own fields and every child list before any write.
///
/// # Errors
///
/// Returns an invalid-argument error naming the first field that is out of range or empty.
fn validate_save_input(input: &SaveAnimeInput) -> Result<(), Error> {
    if input.title.trim().is_empty() {
        return Err(Error::invalid_argument("anime title must not be empty"));
    }
    if let Some(year) = input.year
        && year < MIN_ANIME_YEAR
    {
        return Err(Error::invalid_argument(format!(
            "year {year} must be >= {MIN_ANIME_YEAR}"
        )));
    }
    if let Some(month) = input.month
        && !(MIN_MONTH..=MAX_MONTH).contains(&month)
    {
        return Err(Error::invalid_argument(format!(
            "month {month} must be between 1 and 12"
        )));
    }
    if input.episode_count < 0 {
        return Err(Error::invalid_argument("episode_count must be >= 0"));
    }
    if let Some(duration) = input.duration_seconds
        && duration < 0
    {
        return Err(Error::invalid_argument("duration_seconds must be >= 0"));
    }
    if let Some(country) = input.country_of_origin.as_deref()
        && !is_country_code(country)
    {
        return Err(Error::invalid_argument(
            "country_of_origin must be an ISO 3166-1 alpha-2 code of two uppercase letters",
        ));
    }
    for (name, score) in [
        ("score_weighted", input.score_weighted),
        ("score_mean", input.score_mean),
        ("score_median", input.score_median),
    ] {
        if let Some(val) = score
            && !(MIN_SCORE..=MAX_SCORE).contains(&val)
        {
            return Err(Error::invalid_argument(format!(
                "{name} must be between 0 and 10"
            )));
        }
    }
    validate_anime_details(&input.details)?;
    validate_schedule_and_stats(&input.schedule_and_stats)?;
    validate_relations_and_graph(&input.relations_and_graph)?;
    validate_anime_episode_references(&input.episodes)?;
    Ok(())
}

/// Decompresses the stored gzip body of response `request_name` of page `page_key`.
///
/// # Errors
///
/// Returns a corrupt-data error naming the response and the page when the body is not valid
/// gzip.
pub(crate) fn decompress_body(
    compressed: &[u8],
    request_name: &str,
    page_key: impl fmt::Display,
) -> Result<Vec<u8>, Error> {
    let mut body = Vec::new();
    GzDecoder::new(compressed)
        .read_to_end(&mut body)
        .map_err(|err| {
            Error::corrupt_data_with_source(
                format!("body of response {request_name:?} of page {page_key}"),
                err,
            )
        })?;
    Ok(body)
}

/// Converts a UTC timestamp into a protobuf `Timestamp`.
///
/// Uses prost's own conversion from `SystemTime`, which keeps nanoseconds and handles
/// times before 1970.
///
/// # Examples
///
/// ```
/// use chrono::DateTime;
///
/// let saved_at = DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
/// let proto_timestamp = postgres_db::to_proto_timestamp(saved_at);
/// assert_eq!((proto_timestamp.seconds, proto_timestamp.nanos), (1_700_000_000, 123_456_789));
/// ```
#[must_use]
pub fn to_proto_timestamp(timestamp: DateTime<Utc>) -> Timestamp {
    Timestamp::from(SystemTime::from(timestamp))
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;

    use super::*;
    use crate::provider_page::{
        FetchOutcome, PageObservation, PageResponse, record_page_observation,
    };
    use crate::{AnimeImageInput, AnimeThemeInput, AnimeTitleInput};
    use echora_domain::AnimeImageType;
    use echora_protos::events_proto::v1::CatalogueEvent;
    use flate2::Compression;
    use flate2::write::GzEncoder;

    fn sample_save_input(anime_id: Uuid, expected_version: i64) -> SaveAnimeInput {
        SaveAnimeInput {
            anime_id,
            expected_version,
            title: "Monster".to_owned(),
            title_english: Some("Monster".to_owned()),
            title_japanese: Some("モンスター".to_owned()),
            anime_type: AnimeType::Tv,
            status: AnimeStatus::Finished,
            rating: AnimeRating::R,
            season: Some(AnimeSeason::Spring),
            source_material: Some(SourceMaterialType::Manga),
            year: Some(2004),
            month: Some(4),
            episode_count: 74,
            duration_seconds: Some(1440),
            is_nsfw: Some(false),
            country_of_origin: Some("JP".to_owned()),
            aired_from: None,
            aired_to: None,
            score_weighted: Some(8.88),
            score_mean: Some(8.85),
            score_median: Some(9.0),
            episodes: Vec::new(),
            merged_record_hash: "5:hash_v1".to_owned(),
            merge_version: 1,
            traceparent: Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_owned()),
            page_sources: Vec::new(),
            partial_page_sources: Vec::new(),
            details: AnimeDetailsInput {
                titles: vec![AnimeTitleInput {
                    language: "en".to_owned(),
                    title: "Monster".to_owned(),
                }],
                synonyms: vec!["MONSTER".to_owned()],
                genres: vec![
                    crate::defined_term::build_test_defined_term("mystery", "Mystery", 1),
                    crate::defined_term::build_test_defined_term("thriller", "Thriller", 1),
                ],
                tags: vec![crate::defined_term::build_test_defined_term(
                    "psychological",
                    "Psychological",
                    2,
                )],
                demographics: vec![crate::defined_term::build_test_defined_term(
                    "seinen", "Seinen", 1,
                )],
                content_warnings: vec![crate::defined_term::build_test_defined_term(
                    "violence", "Violence", 2,
                )],
                themes: vec![AnimeThemeInput {
                    defined_term: crate::defined_term::build_test_defined_term(
                        "psychological",
                        "Psychological",
                        1,
                    ),
                    description: None,
                }],
                images: vec![AnimeImageInput {
                    image_type: AnimeImageType::Cover,
                    url: "https://example.com/monster.jpg".to_owned(),
                }],
            },
            schedule_and_stats: AnimeScheduleAndStatsInput::default(),
            relations_and_graph: AnimeRelationsAndGraphInput::default(),
        }
    }

    #[test]
    fn validate_save_input_checks_all_bounds() {
        let base = sample_save_input(Uuid::now_v7(), 1);
        assert!(validate_save_input(&base).is_ok());

        let mut empty_title = base.clone();
        empty_title.title = "   ".to_owned();
        assert!(matches!(validate_save_input(&empty_title), Err(e) if e.is_invalid_argument()));

        let mut bad_year = base.clone();
        bad_year.year = Some(1899);
        assert!(matches!(validate_save_input(&bad_year), Err(e) if e.is_invalid_argument()));

        let mut low_month = base.clone();
        low_month.month = Some(0);
        assert!(matches!(validate_save_input(&low_month), Err(e) if e.is_invalid_argument()));

        let mut high_month = base.clone();
        high_month.month = Some(13);
        assert!(matches!(validate_save_input(&high_month), Err(e) if e.is_invalid_argument()));

        let mut negative_episodes = base.clone();
        negative_episodes.episode_count = -1;
        assert!(matches!(
            validate_save_input(&negative_episodes),
            Err(e) if e.is_invalid_argument()
        ));

        let mut negative_duration = base.clone();
        negative_duration.duration_seconds = Some(-10);
        assert!(matches!(
            validate_save_input(&negative_duration),
            Err(e) if e.is_invalid_argument()
        ));

        let mut long_country = base.clone();
        long_country.country_of_origin = Some("JPN".to_owned());
        assert!(matches!(validate_save_input(&long_country), Err(e) if e.is_invalid_argument()));

        let mut lowercase_country = base.clone();
        lowercase_country.country_of_origin = Some("jp".to_owned());
        assert!(matches!(
            validate_save_input(&lowercase_country),
            Err(e) if e.is_invalid_argument()
        ));

        let mut nan_score = base.clone();
        nan_score.score_weighted = Some(f64::NAN);
        assert!(matches!(validate_save_input(&nan_score), Err(e) if e.is_invalid_argument()));

        let mut negative_score = base.clone();
        negative_score.score_mean = Some(-0.1);
        assert!(matches!(validate_save_input(&negative_score), Err(e) if e.is_invalid_argument()));

        let mut high_score = base;
        high_score.score_median = Some(10.1);
        assert!(matches!(validate_save_input(&high_score), Err(e) if e.is_invalid_argument()));
    }

    #[test]
    fn stored_entity_type_and_status_text_unknown_value_is_refused() {
        assert_eq!("anime".parse::<EntityType>().ok(), Some(EntityType::Anime));
        assert_eq!(
            "episode".parse::<EntityType>().ok(),
            Some(EntityType::Episode)
        );
        assert_eq!(
            "character".parse::<EntityType>().ok(),
            Some(EntityType::Character)
        );
        assert!("unknown".parse::<EntityType>().is_err());

        for (stored_status, proto_status) in [
            ("FINISHED", ProtoAnimeStatus::Finished),
            ("UPCOMING", ProtoAnimeStatus::Upcoming),
            ("ONGOING", ProtoAnimeStatus::Ongoing),
            ("UNKNOWN", ProtoAnimeStatus::Unknown),
            ("CANCELLED", ProtoAnimeStatus::Cancelled),
        ] {
            assert_eq!(
                stored_status
                    .parse::<AnimeStatus>()
                    .map(ProtoAnimeStatus::from),
                Ok(proto_status)
            );
        }
        for unknown_status in ["UNSPECIFIED", "finished", "BOGUS", ""] {
            assert!(
                unknown_status.parse::<AnimeStatus>().is_err(),
                "{unknown_status:?}"
            );
        }
    }

    #[test]
    fn decompress_body_damaged_gzip_returns_corrupt_data_keeping_decoder_error() {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder
            .write_all(b"{\"mal_id\":21}")
            .expect("compress the body");
        let compressed = encoder.finish().expect("finish the body");
        assert_eq!(
            decompress_body(&compressed, "main", "mal:anime:21")
                .ok()
                .as_deref(),
            Some(b"{\"mal_id\":21}".as_slice())
        );

        let truncated = &compressed[..compressed.len() - 1];
        let mut wrong_checksum = compressed.clone();
        let checksum_start = wrong_checksum.len() - 8;
        wrong_checksum[checksum_start] ^= 0xff;
        for damaged_body in [b"not-gzip".as_slice(), b"", truncated, &wrong_checksum] {
            let decode_error = decompress_body(damaged_body, "main", "mal:anime:21")
                .expect_err("the body is damaged");
            assert!(decode_error.is_corrupt_data(), "{damaged_body:?}");
            assert!(decode_error.to_string().starts_with(
                "corrupt stored data: body of response \"main\" of page mal:anime:21: "
            ));
            assert!(
                std::error::Error::source(&decode_error)
                    .is_some_and(<dyn std::error::Error>::is::<std::io::Error>)
            );
        }
    }

    /// `CatalogueEvent` bytes written to the outbox by the encoder this crate used before
    /// it switched to the generated types.
    const STORED_CATALOGUE_EVENT: [u8; 129] = [
        10, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51, 100, 52, 45, 55, 101, 53, 102, 45, 56,
        97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102, 52, 97, 53, 98, 18, 11, 8, 128, 226,
        207, 170, 6, 16, 149, 154, 239, 58, 26, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51,
        100, 52, 45, 55, 101, 53, 102, 45, 56, 97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102,
        52, 97, 53, 99, 32, 7, 42, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51, 100, 52, 45, 55,
        101, 53, 102, 45, 56, 97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102, 52, 97, 53, 100,
    ];

    /// `AnimeStatusChangedNotification` bytes written by the same earlier encoder.
    const STORED_STATUS_CHANGED_NOTIFICATION: [u8; 32] = [
        10, 1, 101, 18, 11, 8, 128, 226, 207, 170, 6, 16, 149, 154, 239, 58, 26, 1, 97, 34, 7, 77,
        111, 110, 115, 116, 101, 114, 40, 3, 48, 1,
    ];

    #[test]
    fn generated_event_types_read_and_write_stored_outbox_bytes() {
        let saved_at = DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
        let expected_catalogue_event = CatalogueEvent {
            event_id: "0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5b".to_owned(),
            saved_at: Some(to_proto_timestamp(saved_at)),
            entity_id: "0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5c".to_owned(),
            version: 7,
            anime_id: Some("0190a1b2-c3d4-7e5f-8a9b-0c1d2e3f4a5d".to_owned()),
        };
        assert_eq!(
            CatalogueEvent::decode(STORED_CATALOGUE_EVENT.as_slice()).unwrap(),
            expected_catalogue_event
        );
        assert_eq!(
            expected_catalogue_event.encode_to_vec(),
            STORED_CATALOGUE_EVENT
        );

        let expected_notification = AnimeStatusChangedNotification {
            event_id: "e".to_owned(),
            saved_at: Some(to_proto_timestamp(saved_at)),
            anime_id: "a".to_owned(),
            anime_title: "Monster".to_owned(),
            previous_status: ProtoAnimeStatus::Ongoing.into(),
            current_status: ProtoAnimeStatus::Finished.into(),
        };
        assert_eq!(
            expected_notification.encode_to_vec(),
            STORED_STATUS_CHANGED_NOTIFICATION
        );
        let stored_notification =
            AnimeStatusChangedNotification::decode(STORED_STATUS_CHANGED_NOTIFICATION.as_slice())
                .unwrap();
        assert_eq!(
            stored_notification.saved_at,
            Some(to_proto_timestamp(saved_at))
        );
        assert_eq!(stored_notification.anime_title, "Monster");
        assert_eq!(
            stored_notification.previous_status(),
            ProtoAnimeStatus::Ongoing
        );
        assert_eq!(
            stored_notification.current_status(),
            ProtoAnimeStatus::Finished
        );
    }

    #[test]
    fn to_proto_timestamp_keeps_seconds_and_nanos_before_and_after_epoch() {
        let after_epoch = DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
        let before_epoch = DateTime::from_timestamp(-86_400, 500_000_000).unwrap();

        assert_eq!(
            to_proto_timestamp(after_epoch),
            Timestamp {
                seconds: 1_700_000_000,
                nanos: 123_456_789
            }
        );
        assert_eq!(
            to_proto_timestamp(before_epoch),
            Timestamp {
                seconds: -86_400,
                nanos: 500_000_000
            }
        );
    }

    #[sqlx::test]
    async fn load_and_save_anime_full_lifecycle(pool: PgPool) {
        let missing_id = Uuid::now_v7();
        assert!(matches!(load_anime(&pool, missing_id).await, Err(e) if e.is_not_found()));
        assert!(matches!(
            save_anime(&pool, &sample_save_input(missing_id, 1)).await,
            Err(e) if e.is_not_found()
        ));

        let anime_id = Uuid::now_v7();
        sqlx::query!(
            "INSERT INTO anime (id, title, type, status, rating, version, merge_requested_at)
             VALUES ($1, 'Placeholder', 'TV', 'ONGOING', 'PG-13 - Teens 13 or older', 1, now())",
            anime_id,
        )
        .execute(&pool)
        .await
        .unwrap();

        let mal_key = PageKey::new(Provider::Mal, EntityType::Anime, "19").unwrap();
        record_page_observation(
            &pool,
            PageObservation {
                page_key: mal_key.clone(),
                observed_at: Utc::now(),
                outcome: FetchOutcome::Success {
                    responses: vec![
                        PageResponse {
                            request_name: "zeta".to_owned(),
                            content_type: "application/json".to_owned(),
                            body: br#"{"z":1}"#.to_vec(),
                        },
                        PageResponse {
                            request_name: "alpha".to_owned(),
                            content_type: "application/json".to_owned(),
                            body: br#"{"a":2}"#.to_vec(),
                        },
                    ],
                },
            },
        )
        .await
        .unwrap();

        sqlx::query!(
            "INSERT INTO provider_page (provider, entity_type, address) VALUES ('anilist', 'anime', '19')"
        )
        .execute(&pool)
        .await
        .unwrap();

        sqlx::query!(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', '19')",
            anime_id,
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO anime_partial_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'anilist', 'anime', '19')",
            anime_id,
        )
        .execute(&pool)
        .await
        .unwrap();

        sqlx::query!(
            "INSERT INTO anime_field_correction (anime_id, field_name, value_message, value, approved_by)
             VALUES ($1, 'episode_count', 'google.protobuf.Int32Value', $2, 'admin')",
            anime_id,
            b"\x08\x4a".as_slice(),
        )
        .execute(&pool)
        .await
        .unwrap();
        for ai_only_field_name in EntityType::Anime.get_ai_only_field_names() {
            sqlx::query(
                "INSERT INTO anime_field_correction (anime_id, field_name, value_message, value, approved_by)
                 VALUES ($1, $2, 'google.protobuf.StringValue', $3, 'admin')",
            )
            .bind(anime_id)
            .bind(ai_only_field_name)
            .bind(b"\x0a\x02ok".as_slice())
            .execute(&pool)
            .await
            .unwrap();
        }

        let loaded = load_anime(&pool, anime_id).await.unwrap();
        assert_eq!(loaded.version, 1);
        assert_eq!(loaded.source_pages.len(), 1);
        assert_eq!(loaded.source_pages[0].responses[0].request_name, "alpha");
        assert_eq!(loaded.source_pages[0].responses[0].body, br#"{"a":2}"#);
        assert_eq!(loaded.source_pages[0].responses[1].request_name, "zeta");
        assert_eq!(loaded.partial_source_pages.len(), 1);
        assert_eq!(loaded.corrections.len(), 1);
        assert_eq!(loaded.corrections[0].field_name, "episode_count");

        let conflict = save_anime(&pool, &sample_save_input(anime_id, 99)).await;
        assert!(matches!(conflict, Err(e) if e.is_version_conflict()));

        let first_input = sample_save_input(anime_id, 1);
        let first_save = save_anime(&pool, &first_input).await.unwrap();
        assert!(first_save.has_changed);
        assert_eq!(first_save.version, 2);

        let subjects: Vec<String> = sqlx::query_scalar!(
            "SELECT subject FROM outbox WHERE entity_id = $1 ORDER BY subject",
            anime_id,
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(subjects, vec!["anime.created".to_owned()]);
        let (created_row_id, created_payload): (Uuid, Vec<u8>) =
            sqlx::query_as("SELECT id, payload FROM outbox WHERE entity_id = $1")
                .bind(anime_id)
                .fetch_one(&pool)
                .await
                .unwrap();
        let created_event = CatalogueEvent::decode(created_payload.as_slice()).unwrap();
        assert_eq!(created_event.event_id, created_row_id.to_string());
        assert_eq!(created_event.entity_id, anime_id.to_string());
        assert_eq!(created_event.version, 2);
        assert_eq!(created_event.anime_id, None);
        assert!(created_event.saved_at.is_some());

        sqlx::query!(
            "UPDATE anime SET merge_requested_at = now() WHERE id = $1",
            anime_id,
        )
        .execute(&pool)
        .await
        .unwrap();

        let unchanged_input = sample_save_input(anime_id, 2);
        let unchanged_save = save_anime(&pool, &unchanged_input).await.unwrap();
        assert!(!unchanged_save.has_changed);
        assert_eq!(unchanged_save.version, 2);

        let merge_req: Option<DateTime<Utc>> = sqlx::query_scalar!(
            "SELECT merge_requested_at FROM anime WHERE id = $1",
            anime_id,
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert!(merge_req.is_none());

        sqlx::query(
            "UPDATE anime SET synopsis = 'AI synopsis', plot = 'AI plot', setting = 'AI setting',
                 spoilers = 'AI spoilers'
             WHERE id = $1",
        )
        .bind(anime_id)
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query("INSERT INTO atmosphere (name) VALUES ('bleak noir')")
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO mood (name) VALUES ('unsettling')")
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query(
            "INSERT INTO anime_atmosphere (anime_id, atmosphere) VALUES ($1, 'bleak noir')",
        )
        .bind(anime_id)
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query("INSERT INTO anime_mood (anime_id, mood) VALUES ($1, 'unsettling')")
            .bind(anime_id)
            .execute(&pool)
            .await
            .unwrap();

        let mut second_input = sample_save_input(anime_id, 2);
        second_input.merged_record_hash = "hash_v2".to_owned();
        second_input.status = AnimeStatus::Cancelled;
        let second_save = save_anime(&pool, &second_input).await.unwrap();
        assert!(second_save.has_changed);
        assert_eq!(second_save.version, 3);

        let visible_anime = crate::read_visible_anime(&pool, anime_id).await.unwrap();
        assert_eq!(visible_anime.synopsis.as_deref(), Some("AI synopsis"));
        assert_eq!(visible_anime.plot.as_deref(), Some("AI plot"));
        assert_eq!(visible_anime.setting.as_deref(), Some("AI setting"));
        assert_eq!(visible_anime.spoilers.as_deref(), Some("AI spoilers"));
        assert_eq!(visible_anime.atmosphere, vec!["bleak noir".to_owned()]);
        assert_eq!(visible_anime.mood, vec!["unsettling".to_owned()]);

        let all_subjects: Vec<String> = sqlx::query_scalar!(
            "SELECT subject FROM outbox WHERE entity_id = $1 ORDER BY subject",
            anime_id,
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(
            all_subjects,
            vec![
                "anime.created".to_owned(),
                "anime.updated".to_owned(),
                "notification.anime.status.changed".to_owned(),
            ]
        );
        let (notification_row_id, notification_payload): (Uuid, Vec<u8>) = sqlx::query_as(
            "SELECT id, payload FROM outbox
             WHERE entity_id = $1 AND subject = 'notification.anime.status.changed'",
        )
        .bind(anime_id)
        .fetch_one(&pool)
        .await
        .unwrap();
        let status_notification =
            AnimeStatusChangedNotification::decode(notification_payload.as_slice()).unwrap();
        assert_eq!(
            status_notification.event_id,
            notification_row_id.to_string()
        );
        assert_eq!(status_notification.anime_id, anime_id.to_string());
        assert_eq!(status_notification.anime_title, "Monster");
        assert_eq!(
            status_notification.previous_status(),
            ProtoAnimeStatus::Finished
        );
        assert_eq!(
            status_notification.current_status(),
            ProtoAnimeStatus::Cancelled
        );
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn load_source_responses_by_page_unknown_provider_returns_corrupt_data(pool: PgPool) {
        let anime_id = Uuid::now_v7();
        for damage in [
            "INSERT INTO provider VALUES ('crunchyroll')".to_owned(),
            format!("INSERT INTO anime (id) VALUES ('{anime_id}')"),
            "INSERT INTO provider_page (provider, entity_type, address)
             VALUES ('crunchyroll', 'anime', '21')"
                .to_owned(),
            "INSERT INTO provider_page_response
                 (provider, entity_type, address, request_name, content_type, body)
             VALUES ('crunchyroll', 'anime', '21', 'page', 'text/html', '')"
                .to_owned(),
            format!(
                "INSERT INTO anime_source (anime_id, provider, entity_type, address)
                 VALUES ('{anime_id}', 'crunchyroll', 'anime', '21')"
            ),
        ] {
            sqlx::query(sqlx::AssertSqlSafe(damage))
                .execute(&pool)
                .await
                .expect("store a page of a provider the code does not know");
        }

        let mut tx = pool.begin().await.expect("begin");
        let load_error = load_source_responses_by_page(&mut tx, anime_id)
            .await
            .expect_err("unknown provider");

        assert!(load_error.is_corrupt_data(), "{load_error}");
        assert!(
            load_error.to_string().starts_with(&format!(
                "corrupt stored data: source page response of anime {anime_id}: \
                 unknown provider \"crunchyroll\"; expected mal, "
            )),
            "{load_error}"
        );
    }
}
