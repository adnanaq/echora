//! Episode loading, version-checked saving, aired notifications, and work-list sync.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use chrono::{DateTime, Utc};
use echora_domain::{CatalogueChange, CharacterRole, EntityType, PageKey, Provider};
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;
use uuid::Uuid;

use crate::anime::{FieldCorrectionRecord, LoadedSourcePage, decompress_body};
use crate::anime_details::sort_unique_strings;
use crate::error::ErrorKind;
use crate::outbox::{EventEncoder, OutboxEvent, insert_outbox_event, insert_outbox_events};
use crate::provider_page::{record_page_sources, record_referenced_page_sources};
use crate::{Error, PageResponse, PageSource};
use crate::{begin_snapshot_transaction, read_transaction_time};

/// Lowest episode score that `episode.score numeric(5, 2)` cannot store.
///
/// PostgreSQL rounds the score to two decimals, and 999.995 rounds to 1000.00, which needs
/// a fourth integer digit. A score at or above this value fails the save with a numeric
/// overflow, so the save refuses it first. Changing the column's precision changes this value.
const EPISODE_SCORE_OVERFLOW: f64 = 999.995;

/// One provider's facts about an episode, sliced out of a work's page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeListEntry {
    /// Provider whose work page lists the episode.
    pub provider: Provider,
    /// Episode title reported by the provider, if any.
    pub title: Option<String>,
    /// Air timestamp reported by the provider, if known.
    pub aired_at: Option<DateTime<Utc>>,
    /// Episode duration in seconds (`>= 0`), if known.
    pub duration_seconds: Option<i32>,
    /// Filler flag reported by the provider, if known.
    pub is_filler: Option<bool>,
    /// Recap flag reported by the provider, if known.
    pub is_recap: Option<bool>,
}

/// Episode reference passed from `SaveAnime` to create or update episode list state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeReference {
    /// Episode UUID assigned by the work merge (existing or newly generated `UUIDv7`).
    pub episode_id: Uuid,
    /// Episode number within the work (`>= 0`).
    pub episode_number: i32,
    /// Display title from the work's episode list.
    pub title: String,
    /// The episode's provider pages, each with the URL the work's episode list links it by.
    ///
    /// `SaveAnime` stores a URL on its page while the page has none; a known episode's page
    /// whose URL is not stored has no URL.
    pub page_sources: Vec<PageSource>,
    /// Per-provider episode list entries from the work's pages.
    pub list_entries: Vec<EpisodeListEntry>,
}

/// Localized episode title stored in `episode_title`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeTitle {
    /// BCP 47 language code (primary key component).
    pub language: String,
    /// Localized title text.
    pub title: String,
}

/// Episode streaming link stored in `episode_streaming`, with its platform in
/// `external_source`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeStreaming {
    /// Streaming platform name, the key of `Episode.streaming`.
    pub platform: String,
    /// Direct episode URL on `platform`.
    pub source: String,
}

/// Character appearance in an episode stored in `episode_character`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeCharacterInput {
    /// The character's page, with the URL the merge reported for it.
    ///
    /// The page keeps that URL until a character holds the page.
    pub character_page_source: PageSource,
    /// The character's role in the episode.
    pub role: CharacterRole,
}

/// Merge inputs returned by [`load_episode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadEpisodeOutcome {
    /// Current optimistic-locking version of the episode.
    pub version: i64,
    /// Owning work UUID.
    pub anime_id: Uuid,
    /// Episode number the work's episode list assigned, which the merge keeps.
    pub episode_number: i32,
    /// Linked episode pages that were fetched, with their raw responses.
    pub source_pages: Vec<LoadedSourcePage>,
    /// Approved per-field corrections to apply after merging.
    pub corrections: Vec<FieldCorrectionRecord>,
    /// Per-provider episode list entries from the work's merge.
    pub list_entries: Vec<EpisodeListEntry>,
}

/// Canonical episode columns and merge metadata passed to [`save_episode`].
#[derive(Debug, Clone, PartialEq)]
pub struct SaveEpisodeInput {
    /// UUID of the existing episode row to update.
    pub episode_id: Uuid,
    /// Optimistic concurrency version expected in PostgreSQL.
    pub expected_version: i64,
    /// Episode number the work's episode list assigned.
    ///
    /// The work's save owns the number, so a save whose number differs from the stored one
    /// is refused instead of renumbering the episode.
    pub episode_number: i32,
    /// Season number (`> 0`), if known.
    pub season_number: Option<i32>,
    /// Primary display title, blank while no provider has one; stored as NULL then.
    pub title: String,
    /// Japanese title, if known.
    pub title_japanese: Option<String>,
    /// Romaji title, if known.
    pub title_romaji: Option<String>,
    /// Air timestamp, if known.
    pub aired_at: Option<DateTime<Utc>>,
    /// Duration in seconds (`>= 0`), if known.
    pub duration_seconds: Option<i32>,
    /// Whether the episode is filler.
    pub is_filler: bool,
    /// Whether the episode is a recap.
    pub is_recap: bool,
    /// Episode score (`>= 0`), if known.
    pub score: Option<f64>,
    /// Localized titles.
    pub titles: Vec<EpisodeTitle>,
    /// Episode image URLs.
    pub images: Vec<String>,
    /// Episode streaming links.
    pub streaming: Vec<EpisodeStreaming>,
    /// Character appearances in this episode.
    pub characters: Vec<EpisodeCharacterInput>,
    /// Version-prefixed canonical hash of the merged episode record.
    pub merged_record_hash: String,
    /// Version of the mapping and merge code that produced this save.
    pub merge_version: i32,
    /// Optional W3C `traceparent` header propagated into outbox rows.
    pub traceparent: Option<String>,
    /// URL the merge chose for each page the entity holds as a source.
    pub page_sources: Vec<PageSource>,
}

/// Result returned by [`save_episode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SaveEpisodeOutcome {
    /// Whether the canonical hash differed and database state was updated.
    pub has_changed: bool,
    /// Episode version after the save attempt.
    pub version: i64,
}

/// Result returned by [`mark_episode_aired`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkEpisodeAiredOutcome {
    /// Whether `notification.episode.aired` was written by this call.
    pub has_notified: bool,
}

/// Loads an episode's version, linked pages, list entries, and approved corrections.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::load_episode;
/// # async fn example(
/// #     pool: &PgPool,
/// #     episode_id: Uuid,
/// #     anime_id: Uuid,
/// # ) -> Result<(), postgres_db::Error> {
/// // An episode its work's save just created, before the episode's own first merge.
/// let outcome = load_episode(pool, episode_id).await?;
/// assert_eq!(outcome.version, 1);
/// assert_eq!(outcome.anime_id, anime_id);
/// assert_eq!(outcome.source_pages, Vec::new(), "its pages are linked but not fetched yet");
/// # Ok(())
/// # }
/// ```
/// # Errors
///
/// Returns [`Error::is_not_found`] when `episode_id` does not exist or is deleted,
/// [`Error::is_corrupt_data`] when a stored page key, provider or body cannot be read, or a
/// database error when a query fails.
pub async fn load_episode(pool: &PgPool, episode_id: Uuid) -> Result<LoadEpisodeOutcome, Error> {
    let mut tx = begin_snapshot_transaction(pool).await?;

    let episode_row = sqlx::query!(
        r#"
        SELECT version, anime_id, episode_number
        FROM episode
        WHERE id = $1 AND deleted_at IS NULL
        "#,
        episode_id
    )
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| Error::new(ErrorKind::NotFound(None)))?;

    let source_pages = load_episode_pages(&mut tx, episode_id).await?;
    let corrections = load_episode_corrections(&mut tx, episode_id).await?;
    let list_entries = load_episode_list_entries(&mut tx, episode_id).await?;
    tx.commit().await?;

    Ok(LoadEpisodeOutcome {
        version: episode_row.version,
        anime_id: episode_row.anime_id,
        episode_number: episode_row.episode_number,
        source_pages,
        corrections,
        list_entries,
    })
}

/// Loads an episode's fetched pages with their responses.
///
/// A linked page that was never fetched is left out, since the merge has nothing to read.
///
/// # Errors
///
/// Returns a database error when a query fails, or a corrupt-data error when a stored page
/// key or body cannot be read.
async fn load_episode_pages(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
) -> Result<Vec<LoadedSourcePage>, Error> {
    let linked_rows = sqlx::query!(
        r#"
        SELECT
            source.provider AS "provider!: Provider",
            source.entity_type AS "entity_type!: EntityType",
            source.address,
            pp.fetched_at,
            pp.is_dead,
            pp.missing_since
        FROM episode_source source
        JOIN provider_page pp
          ON pp.provider = source.provider
         AND pp.entity_type = source.entity_type
         AND pp.address = source.address
        WHERE source.episode_id = $1
        ORDER BY source.provider, source.address
        "#,
        episode_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(err, format_args!("source page of episode {episode_id}"))
    })?;

    let mut responses_by_page = load_episode_responses_by_page(tx, episode_id).await?;
    let mut pages = Vec::with_capacity(linked_rows.len());

    for row in linked_rows {
        let Some(fetched_at) = row.fetched_at else {
            continue;
        };
        let page_key =
            PageKey::new(row.provider, row.entity_type, row.address.as_str()).map_err(|err| {
                Error::corrupt_data_with_source(format!("source page of episode {episode_id}"), err)
            })?;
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

/// Loads the decompressed responses of an episode's pages, grouped by page.
///
/// # Errors
///
/// Returns a database error when the query fails, or a corrupt-data error when a stored page's
/// provider or entity type is unknown or a stored body cannot be decompressed.
async fn load_episode_responses_by_page(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
) -> Result<HashMap<(Provider, String), Vec<PageResponse>>, Error> {
    let response_rows = sqlx::query!(
        r#"
        SELECT
            ppr.provider AS "provider!: Provider",
            ppr.address,
            ppr.request_name,
            ppr.content_type,
            ppr.body
        FROM episode_source source
        JOIN provider_page_response ppr
          ON ppr.provider = source.provider
         AND ppr.entity_type = source.entity_type
         AND ppr.address = source.address
        WHERE source.episode_id = $1
        ORDER BY ppr.provider, ppr.address, ppr.request_name
        "#,
        episode_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("source page response of episode {episode_id}"),
        )
    })?;

    let mut responses_by_page: HashMap<(Provider, String), Vec<PageResponse>> = HashMap::new();
    for row in response_rows {
        let body = decompress_body(
            &row.body,
            &row.request_name,
            format_args!("{}:episode:{}", row.provider, row.address),
        )?;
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

/// Loads an episode's approved field corrections in field-name order.
///
/// Corrections of AI-only fields are left out, since the merge never writes those fields.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn load_episode_corrections(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
) -> Result<Vec<FieldCorrectionRecord>, Error> {
    let rows = sqlx::query!(
        r#"
        SELECT
            field_name,
            value_message,
            value,
            approved_by,
            approved_at
        FROM episode_field_correction
        WHERE episode_id = $1 AND field_name <> ALL($2)
        ORDER BY field_name
        "#,
        episode_id,
        EntityType::Episode.get_ai_only_field_names() as &[&str]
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

/// Loads what each provider's work page says about an episode.
///
/// # Errors
///
/// Returns a database error when the query fails, or a corrupt-data error for a stored
/// provider that is not a known provider.
async fn load_episode_list_entries(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
) -> Result<Vec<EpisodeListEntry>, Error> {
    sqlx::query_as!(
        EpisodeListEntry,
        r#"
        SELECT
            provider AS "provider!: Provider",
            title,
            aired_at,
            duration_seconds,
            is_filler,
            is_recap
        FROM episode_list_entry
        WHERE episode_id = $1
        ORDER BY provider
        "#,
        episode_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("provider of a list entry of episode {episode_id}"),
        )
    })
}

/// Records an episode save's page URLs, before any row lock.
///
/// The URLs of the episode's own pages come first, then those of the character pages its
/// characters name.
///
/// # Errors
///
/// Returns an invalid-argument error for an invalid page URL, or a database error when a
/// write fails.
async fn record_episode_save_pages(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveEpisodeInput,
) -> Result<(), Error> {
    record_page_sources(
        tx,
        EntityType::Episode,
        input.episode_id,
        &input.page_sources,
    )
    .await?;
    record_referenced_page_sources(
        tx,
        input
            .characters
            .iter()
            .map(|character_entry| &character_entry.character_page_source),
    )
    .await
}

/// Validates and persists a merged episode when its canonical hash changed.
///
/// An unchanged hash clears `merge_requested_at` and records `merge_version`, so the
/// episode stops being due for a merge-code upgrade, and writes nothing else.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::{EventEncoder, SaveEpisodeInput, SaveEpisodeOutcome, save_episode};
/// # async fn example(pool: &PgPool, episode_id: Uuid, event_encoder: &impl EventEncoder) -> Result<(), postgres_db::Error> {
/// let input = SaveEpisodeInput {
///     episode_id,
///     expected_version: 1,
///     episode_number: 1,
///     season_number: Some(1),
///     title: "Asteroid Blues".to_owned(),
///     title_japanese: None,
///     title_romaji: None,
///     aired_at: None,
///     duration_seconds: Some(1440),
///     is_filler: false,
///     is_recap: false,
///     score: Some(8.75),
///     titles: Vec::new(),
///     images: Vec::new(),
///     streaming: Vec::new(),
///     characters: Vec::new(),
///     merged_record_hash: "1:hash-value".to_owned(),
///     merge_version: 1,
///     traceparent: None,
///     page_sources: Vec::new(),
/// };
/// let first_save = save_episode(pool, &input, event_encoder).await?;
/// assert_eq!(first_save, SaveEpisodeOutcome { has_changed: true, version: 2 });
///
/// // The same merged record saved again writes nothing and keeps the version.
/// let repeated_input = SaveEpisodeInput { expected_version: 2, ..input };
/// let repeated_save = save_episode(pool, &repeated_input, event_encoder).await?;
/// assert_eq!(repeated_save, SaveEpisodeOutcome { has_changed: false, version: 2 });
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_invalid_argument`] for out-of-range fields,
/// [`Error::is_not_found`] when `episode_id` does not exist or is deleted,
/// [`Error::is_version_conflict`] when `expected_version` does not match, or a
/// database error if persistence fails.
pub async fn save_episode(
    pool: &PgPool,
    input: &SaveEpisodeInput,
    event_encoder: &impl EventEncoder,
) -> Result<SaveEpisodeOutcome, Error> {
    validate_save_episode_input(input)?;

    let mut tx = pool.begin().await?;
    // Page rows, then shared rows, come before the episode's row lock, in the order a work's
    // save writes them.
    record_episode_save_pages(&mut tx, input).await?;
    upsert_episode_shared_rows(&mut tx, input).await?;
    let existing = sqlx::query!(
        r#"
        SELECT
            anime_id,
            episode_number,
            version,
            merged_record_hash,
            merged_at
        FROM episode
        WHERE id = $1 AND deleted_at IS NULL
        FOR UPDATE
        "#,
        input.episode_id
    )
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| Error::new(ErrorKind::NotFound(None)))?;

    if existing.version != input.expected_version {
        return Err(Error::new(ErrorKind::VersionConflict(format!(
            "expected version {}, stored version {}",
            input.expected_version, existing.version
        ))));
    }
    if existing.episode_number != input.episode_number {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "episode_number {} differs from {}, the number the work's episode list assigned",
            input.episode_number, existing.episode_number
        ))));
    }

    if existing.merged_record_hash.as_deref() == Some(input.merged_record_hash.as_str()) {
        sqlx::query!(
            r#"
            UPDATE episode
            SET merge_requested_at = NULL,
                merge_version = $2
            WHERE id = $1
              AND (merge_requested_at IS NOT NULL OR merge_version IS DISTINCT FROM $2)
            "#,
            input.episode_id,
            input.merge_version
        )
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;

        return Ok(SaveEpisodeOutcome {
            has_changed: false,
            version: existing.version,
        });
    }

    let next_version = existing.version + 1;
    let now = read_transaction_time(&mut tx).await?;
    let is_first_merge = existing.merged_at.is_none();

    update_episode_row(&mut tx, input, next_version, now).await?;
    sync_episode_titles(&mut tx, input.episode_id, &input.titles).await?;
    sync_episode_images(&mut tx, input.episode_id, &input.images).await?;
    sync_episode_streaming(&mut tx, input.episode_id, &input.streaming).await?;
    sync_episode_characters(&mut tx, input.episode_id, &input.characters).await?;

    let catalogue_change = if is_first_merge {
        CatalogueChange::Created
    } else {
        CatalogueChange::Updated
    };
    let subject = insert_outbox_event(
        &mut tx,
        OutboxEvent::EntityChanged {
            entity_type: EntityType::Episode,
            catalogue_change,
            entity_id: input.episode_id,
            version: next_version,
            anime_id: Some(existing.anime_id),
        },
        now,
        input.traceparent.as_deref(),
        event_encoder,
    )
    .await?;

    tx.commit().await?;
    tracing::event!(
        name: "postgres_db.episode.saved",
        Level::INFO,
        episode.id = %input.episode_id,
        episode.version = next_version,
        outbox.subject = subject,
        "saved episode {{episode.id}} at version {{episode.version}} with {{outbox.subject}}",
    );

    Ok(SaveEpisodeOutcome {
        has_changed: true,
        version: next_version,
    })
}

/// Checks an episode save's fields and child lists before any write.
///
/// # Errors
///
/// Returns an invalid-argument error naming the first field that is out of range or empty.
fn validate_save_episode_input(input: &SaveEpisodeInput) -> Result<(), Error> {
    if input.episode_number < 0 {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "episode_number must be >= 0".to_owned(),
        )));
    }
    if input
        .season_number
        .is_some_and(|season_number| season_number <= 0)
    {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "season_number must be > 0".to_owned(),
        )));
    }
    if input.duration_seconds.is_some_and(|seconds| seconds < 0) {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "duration_seconds must be >= 0".to_owned(),
        )));
    }
    if let Some(score) = input.score
        && !(0.0..EPISODE_SCORE_OVERFLOW).contains(&score)
    {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "episode score must be at least 0 and below {EPISODE_SCORE_OVERFLOW}, got {score}"
        ))));
    }
    if input.merged_record_hash.is_empty() {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "merged_record_hash must not be empty".to_owned(),
        )));
    }
    if input.merge_version < 0 {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "merge_version must be >= 0".to_owned(),
        )));
    }
    for title_entry in &input.titles {
        if title_entry.language.trim().is_empty() || title_entry.title.trim().is_empty() {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "episode_title language and title must not be empty".to_owned(),
            )));
        }
    }
    for url in &input.images {
        if url.trim().is_empty() {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "episode_image url must not be empty".to_owned(),
            )));
        }
    }
    let mut source_by_platform: BTreeMap<&str, &str> = BTreeMap::new();
    let mut platform_by_source: BTreeMap<&str, &str> = BTreeMap::new();
    for streaming_entry in &input.streaming {
        let platform = streaming_entry.platform.as_str();
        let source = streaming_entry.source.as_str();
        if platform.trim().is_empty() || source.trim().is_empty() {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "episode_streaming platform and source must not be empty".to_owned(),
            )));
        }
        if source_by_platform
            .insert(platform, source)
            .is_some_and(|known_source| known_source != source)
        {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "episode_streaming platform {platform:?} is given two sources"
            ))));
        }
        if platform_by_source
            .insert(source, platform)
            .is_some_and(|known_platform| known_platform != platform)
        {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "episode_streaming source {source:?} is given two platforms"
            ))));
        }
    }
    for character_entry in &input.characters {
        let character_page_key = &character_entry.character_page_source.page_key;
        if character_page_key.entity_type() != EntityType::Character {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "episode_character must name a character page, not {character_page_key}"
            ))));
        }
    }
    Ok(())
}

/// Writes the episode's own columns, its new version and its merge metadata.
///
/// The first merge also sets `merged_at`.
///
/// An air time that moves to more than a day after the aired notification clears
/// `aired_notified_at`, so the episode is tracked and notified at its new time. The
/// notification was then for another episode, whose number and page this one took over, or it
/// was sent too early. A smaller move keeps it, since a provider that first gave only the day
/// may add the hour later, and the same episode would be notified twice.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn update_episode_row(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveEpisodeInput,
    next_version: i64,
    now: DateTime<Utc>,
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        UPDATE episode
        SET
            season_number = $2,
            title = $3,
            title_japanese = $4,
            title_romaji = $5,
            aired_at = $6,
            aired_notified_at = CASE
                WHEN $6 > aired_notified_at + interval '1 day' THEN NULL
                ELSE aired_notified_at
            END,
            duration_seconds = $7,
            is_filler = $8,
            is_recap = $9,
            score = $10::float8::numeric(5, 2),
            version = $11,
            merged_record_hash = $12,
            merge_version = $13,
            merge_requested_at = NULL,
            merged_at = COALESCE(merged_at, $14),
            updated_at = $14
        WHERE id = $1
        "#,
        input.episode_id,
        input.season_number,
        (!input.title.trim().is_empty()).then_some(input.title.as_str()),
        input.title_japanese,
        input.title_romaji,
        input.aired_at,
        input.duration_seconds,
        input.is_filler,
        input.is_recap,
        input.score,
        next_version,
        input.merged_record_hash,
        input.merge_version,
        now,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs an episode's localized titles in place.
///
/// One statement deletes the languages the merge no longer lists, inserts new ones and updates a
/// title only when it differs.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_episode_titles(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
    titles: &[EpisodeTitle],
) -> Result<(), Error> {
    let titles_by_language: BTreeMap<&str, &str> = titles
        .iter()
        .map(|entry| (entry.language.as_str(), entry.title.as_str()))
        .collect();
    let languages: Vec<&str> = titles_by_language.keys().copied().collect();
    let title_values: Vec<&str> = titles_by_language.values().copied().collect();
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM episode_title WHERE episode_id = $1 AND language <> ALL($2::text[])
         )
         INSERT INTO episode_title AS stored (episode_id, language, title)
         SELECT $1, language, title FROM UNNEST($2::text[], $3::text[]) AS entry(language, title)
         ON CONFLICT (episode_id, language) DO UPDATE SET title = excluded.title
           WHERE stored.title IS DISTINCT FROM excluded.title",
        episode_id,
        &languages as &[&str],
        &title_values as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs an episode's images in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_episode_images(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
    images: &[String],
) -> Result<(), Error> {
    let urls = sort_unique_strings(images);
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM episode_image WHERE episode_id = $1 AND source <> ALL($2::text[])
         )
         INSERT INTO episode_image (episode_id, source)
         SELECT $1, source FROM UNNEST($2::text[]) AS entry(source)
         ON CONFLICT DO NOTHING",
        episode_id,
        &urls as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Adds the streaming URLs an episode's save references, before its row is locked.
///
/// A work's save writes external sources too, in the same sorted order, before it locks
/// any entity row. Two saves at once, such as a work's and one of its episodes', therefore
/// cannot each hold a new shared row the other waits for.
///
/// # Errors
///
/// Returns a database error when an insert or upsert fails.
async fn upsert_episode_shared_rows(
    tx: &mut Transaction<'_, Postgres>,
    input: &SaveEpisodeInput,
) -> Result<(), Error> {
    let url_details: BTreeMap<&str, (&str, Option<&str>)> = input
        .streaming
        .iter()
        .map(|entry| (entry.source.as_str(), (entry.platform.as_str(), None)))
        .collect();
    crate::anime_schedule_and_stats::upsert_external_sources(tx, url_details).await
}

/// Syncs an episode's streaming links in place; the save has already stored each URL's platform.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_episode_streaming(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
    streaming: &[EpisodeStreaming],
) -> Result<(), Error> {
    let sources: Vec<&str> = streaming
        .iter()
        .map(|entry| entry.source.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM episode_streaming WHERE episode_id = $1 AND source <> ALL($2::text[])
         )
         INSERT INTO episode_streaming (episode_id, source)
         SELECT $1, source FROM UNNEST($2::text[]) AS entry(source)
         ON CONFLICT DO NOTHING",
        episode_id,
        &sources as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs the characters that appear in an episode in place.
///
/// An appearance is keyed by the character's page, so one statement deletes the pages the merge
/// no longer lists, inserts new ones and updates a role only when it differs.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_episode_characters(
    tx: &mut Transaction<'_, Postgres>,
    episode_id: Uuid,
    characters: &[EpisodeCharacterInput],
) -> Result<(), Error> {
    let roles_by_page: BTreeMap<(&str, &str), &str> = characters
        .iter()
        .map(|entry| {
            let character_page_key = &entry.character_page_source.page_key;
            (
                (
                    character_page_key.provider().as_str(),
                    character_page_key.address().as_str(),
                ),
                entry.role.as_str(),
            )
        })
        .collect();
    let providers: Vec<&str> = roles_by_page
        .keys()
        .map(|(provider, _)| *provider)
        .collect();
    let addresses: Vec<&str> = roles_by_page.keys().map(|(_, address)| *address).collect();
    let roles: Vec<&str> = roles_by_page.values().copied().collect();
    sqlx::query!(
        "WITH listed AS (
             SELECT * FROM UNNEST($2::text[], $3::text[], $4::text[]) AS entry(provider, address, role)
         ),
         removed AS (
             DELETE FROM episode_character stored
             WHERE stored.episode_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.provider = stored.character_page_provider
                     AND listed.address = stored.character_page_address
               )
         )
         INSERT INTO episode_character AS stored (
             episode_id, character_page_provider, character_page_address, role
         )
         SELECT $1, provider, address, role FROM listed
         ON CONFLICT (episode_id, character_page_provider, character_page_address) DO UPDATE
           SET role = excluded.role
           WHERE stored.role IS DISTINCT FROM excluded.role",
        episode_id,
        &providers as &[&str],
        &addresses as &[&str],
        &roles as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Writes `notification.episode.aired` once when `aired_at` has passed and `aired_notified_at` is unset.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::{EventEncoder, mark_episode_aired, MarkEpisodeAiredOutcome};
/// # async fn example(pool: &PgPool, episode_id: Uuid, event_encoder: &impl EventEncoder) -> Result<(), postgres_db::Error> {
/// // The episode aired an hour ago, and no notification was written yet.
/// let first_call = mark_episode_aired(pool, episode_id, None, event_encoder).await?;
/// assert_eq!(first_call, MarkEpisodeAiredOutcome { has_notified: true });
///
/// // The notification is written once, however often episode tracking asks.
/// let repeated_call = mark_episode_aired(pool, episode_id, None, event_encoder).await?;
/// assert_eq!(repeated_call, MarkEpisodeAiredOutcome { has_notified: false });
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_not_found`] when `episode_id` (or its parent work) does
/// not exist or is deleted, or a database error when the transaction fails.
pub async fn mark_episode_aired(
    pool: &PgPool,
    episode_id: Uuid,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<MarkEpisodeAiredOutcome, Error> {
    let mut tx = pool.begin().await?;
    let now = read_transaction_time(&mut tx).await?;

    let notified_row = sqlx::query!(
        r#"
        UPDATE episode e
        SET aired_notified_at = $2
        FROM anime a
        WHERE e.id = $1
          AND e.deleted_at IS NULL
          AND a.id = e.anime_id
          AND a.deleted_at IS NULL
          AND e.aired_at IS NOT NULL
          AND e.aired_at <= $2
          AND e.aired_notified_at IS NULL
        RETURNING e.anime_id, a.title AS anime_title, e.episode_number, e.aired_at AS "aired_at!", e.version
        "#,
        episode_id,
        now,
    )
    .fetch_optional(&mut *tx)
    .await?;

    let Some(row) = notified_row else {
        let exists = sqlx::query_scalar!(
            r#"
            SELECT EXISTS(
                SELECT 1
                FROM episode e
                JOIN anime a ON a.id = e.anime_id
                WHERE e.id = $1
                  AND e.deleted_at IS NULL
                  AND a.deleted_at IS NULL
            )
            "#,
            episode_id
        )
        .fetch_one(&mut *tx)
        .await?
        .unwrap_or(false);
        if !exists {
            return Err(Error::new(ErrorKind::NotFound(None)));
        }
        tx.commit().await?;
        return Ok(MarkEpisodeAiredOutcome {
            has_notified: false,
        });
    };

    let anime_title = row.anime_title.unwrap_or_default();
    insert_outbox_event(
        &mut tx,
        OutboxEvent::EpisodeAired {
            episode_id,
            version: row.version,
            anime_id: row.anime_id,
            anime_title: &anime_title,
            episode_number: row.episode_number,
            aired_at: row.aired_at,
        },
        now,
        traceparent,
        event_encoder,
    )
    .await?;

    tx.commit().await?;
    Ok(MarkEpisodeAiredOutcome { has_notified: true })
}

/// Soft-deletes an episode, removes its page links, and writes `episode.deleted`.
///
/// The episode's work is locked before the episode, the order [`relink_pages`],
/// [`delete_anime`] and a work's save use, so a delete running beside one of them waits
/// instead of deadlocking.
///
/// [`delete_anime`]: crate::delete_anime
/// [`relink_pages`]: crate::relink_pages
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use uuid::Uuid;
/// # use postgres_db::{EventEncoder, delete_episode};
/// # async fn example(pool: &PgPool, episode_id: Uuid, event_encoder: &impl EventEncoder) -> Result<(), postgres_db::Error> {
/// // The episode is at version 1; the delete raises it once more for `episode.deleted`.
/// let new_version = delete_episode(pool, episode_id, 1, None, event_encoder).await?;
/// assert_eq!(new_version, 2);
///
/// // A deleted episode cannot be deleted again.
/// let repeated_delete = delete_episode(pool, episode_id, new_version, None, event_encoder).await;
/// assert!(repeated_delete.is_err_and(|error| error.is_not_found()));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_not_found`] when `episode_id` does not exist or is
/// already deleted, [`Error::is_version_conflict`] when `expected_version`
/// does not match, or a database error when persistence fails.
#[cfg(feature = "test-util")]
pub async fn delete_episode(
    pool: &PgPool,
    episode_id: Uuid,
    expected_version: i64,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<i64, Error> {
    let mut tx = pool.begin().await?;
    let anime_id = sqlx::query_scalar!(
        "SELECT id
         FROM anime
         WHERE id = (SELECT anime_id FROM episode WHERE id = $1)
         FOR NO KEY UPDATE",
        episode_id,
    )
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| Error::new(ErrorKind::NotFound(None)))?;
    let stored_version = sqlx::query_scalar!(
        "SELECT version
         FROM episode
         WHERE id = $1 AND deleted_at IS NULL
         FOR UPDATE",
        episode_id,
    )
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| Error::new(ErrorKind::NotFound(None)))?;

    if stored_version != expected_version {
        return Err(Error::new(ErrorKind::VersionConflict(format!(
            "expected version {expected_version}, stored version {stored_version}"
        ))));
    }

    let now = read_transaction_time(&mut tx).await?;
    soft_delete_episodes(
        &mut tx,
        anime_id,
        &[episode_id],
        now,
        traceparent,
        event_encoder,
    )
    .await?;

    tx.commit().await?;
    Ok(stored_version + 1)
}

/// Soft-deletes locked episodes of `anime_id` and writes `episode.deleted` for each.
///
/// Every episode gets `deleted_at` and a new version and loses its page links, so another
/// episode can claim its pages. Episodes are not graph nodes, so no edge names one. The row
/// stays with its corrections, list entries and AI values, so the episode comes back with
/// them when its work's merge lists its number again. The result holds each deleted
/// episode's ID and new version, in ID order. The caller locks `episode_ids` first.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn soft_delete_episodes(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    episode_ids: &[Uuid],
    now: DateTime<Utc>,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<Vec<(Uuid, i64)>, Error> {
    if episode_ids.is_empty() {
        return Ok(Vec::new());
    }

    let mut deleted_episodes: Vec<(Uuid, i64)> = sqlx::query!(
        r#"
        UPDATE episode
        SET deleted_at = $2,
            version = version + 1,
            merge_requested_at = NULL,
            updated_at = $2
        WHERE id = ANY($1) AND deleted_at IS NULL
        RETURNING id, version
        "#,
        episode_ids,
        now,
    )
    .fetch_all(&mut **tx)
    .await?
    .into_iter()
    .map(|row| (row.id, row.version))
    .collect();
    deleted_episodes.sort_unstable();

    sqlx::query!(
        "DELETE FROM episode_source WHERE episode_id = ANY($1)",
        episode_ids,
    )
    .execute(&mut **tx)
    .await?;

    let events: Vec<OutboxEvent<'_>> = deleted_episodes
        .iter()
        .map(|&(episode_id, version)| OutboxEvent::EntityChanged {
            entity_type: EntityType::Episode,
            catalogue_change: CatalogueChange::Deleted,
            entity_id: episode_id,
            version,
            anime_id: Some(anime_id),
        })
        .collect();
    insert_outbox_events(tx, &events, now, traceparent, event_encoder).await?;
    Ok(deleted_episodes)
}

#[cfg(test)]
mod tests {
    use chrono::TimeDelta;
    use echora_domain::PageKey;
    use echora_protos::events_proto::v1::EpisodeAiredNotification;
    use prost::Message as _;
    use sqlx::PgPool;
    use url::Url;
    use uuid::Uuid;

    use super::*;
    use crate::episode_sync::{sync_anime_episodes, validate_anime_episode_references};
    use crate::provider_page::{FetchOutcome, PageObservation, record_page_observation};
    use crate::test_event_encoder::{TestEventEncoder, UncalledEventEncoder};

    fn sample_save_episode_input(episode_id: Uuid, expected_version: i64) -> SaveEpisodeInput {
        SaveEpisodeInput {
            episode_id,
            expected_version,
            episode_number: 1,
            season_number: Some(1),
            title: "Asteroid Blues".to_owned(),
            title_japanese: Some("アステロイド・ブルース".to_owned()),
            title_romaji: Some("Asteroid Blues".to_owned()),
            aired_at: Some(Utc::now() - TimeDelta::days(30)),
            duration_seconds: Some(1440),
            is_filler: false,
            is_recap: false,
            score: Some(8.75),
            titles: vec![
                EpisodeTitle {
                    language: "ja".to_owned(),
                    title: "アステロイド・ブルース".to_owned(),
                },
                EpisodeTitle {
                    language: "en".to_owned(),
                    title: "Asteroid Blues".to_owned(),
                },
            ],
            images: vec![
                "https://cdn.example.com/ep1-a.jpg".to_owned(),
                "https://cdn.example.com/ep1-a.jpg".to_owned(),
                "https://cdn.example.com/ep1-b.jpg".to_owned(),
            ],
            streaming: vec![EpisodeStreaming {
                platform: "crunchyroll".to_owned(),
                source: "https://crunchyroll.com/watch/1".to_owned(),
            }],
            characters: vec![EpisodeCharacterInput {
                character_page_source: PageSource {
                    page_key: PageKey::new(Provider::Mal, EntityType::Character, "1")
                        .expect("valid page key"),
                    source: Some(
                        Url::parse("https://myanimelist.net/character/1").expect("valid URL"),
                    ),
                    title: None,
                },
                role: CharacterRole::Main,
            }],
            merged_record_hash: "1:hash-v1".to_owned(),
            merge_version: 1,
            traceparent: Some("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_owned()),
            page_sources: Vec::new(),
        }
    }

    async fn seed_anime_and_episode(
        pool: &PgPool,
        aired_at: Option<DateTime<Utc>>,
    ) -> (Uuid, Uuid) {
        let anime_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();

        sqlx::query!(
            r#"
            INSERT INTO anime (id, title, type)
            VALUES ($1, 'Cowboy Bebop', 'TV')
            "#,
            anime_id
        )
        .execute(pool)
        .await
        .expect("insert seed anime");

        sqlx::query!(
            r#"
            INSERT INTO episode (id, anime_id, episode_number, title, aired_at)
            VALUES ($1, $2, 1, 'Asteroid Blues', $3)
            "#,
            episode_id,
            anime_id,
            aired_at
        )
        .execute(pool)
        .await
        .expect("insert seed episode");

        (anime_id, episode_id)
    }

    #[test]
    fn validate_save_episode_input_rejects_invalid_fields() {
        let id = Uuid::now_v7();

        let mut neg_ep = sample_save_episode_input(id, 0);
        neg_ep.episode_number = -1;
        assert!(
            validate_save_episode_input(&neg_ep)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut zero_season = sample_save_episode_input(id, 0);
        zero_season.season_number = Some(0);
        assert!(
            validate_save_episode_input(&zero_season)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut neg_duration = sample_save_episode_input(id, 0);
        neg_duration.duration_seconds = Some(-5);
        assert!(
            validate_save_episode_input(&neg_duration)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut highest_stored_score = sample_save_episode_input(id, 0);
        highest_stored_score.score = Some(999.994);
        assert!(validate_save_episode_input(&highest_stored_score).is_ok());

        for bad_score in [-0.1, 999.995, 999.996, 1000.0, f64::NAN, f64::INFINITY] {
            let mut bad = sample_save_episode_input(id, 0);
            bad.score = Some(bad_score);
            assert!(
                validate_save_episode_input(&bad)
                    .unwrap_err()
                    .is_invalid_argument()
            );
        }

        let mut empty_hash = sample_save_episode_input(id, 0);
        empty_hash.merged_record_hash.clear();
        assert!(
            validate_save_episode_input(&empty_hash)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut neg_merge_ver = sample_save_episode_input(id, 0);
        neg_merge_ver.merge_version = -1;
        assert!(
            validate_save_episode_input(&neg_merge_ver)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut bad_title = sample_save_episode_input(id, 0);
        bad_title.titles.push(EpisodeTitle {
            language: String::new(),
            title: "Test".to_owned(),
        });
        assert!(
            validate_save_episode_input(&bad_title)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut bad_image = sample_save_episode_input(id, 0);
        bad_image.images.push("  ".to_owned());
        assert!(
            validate_save_episode_input(&bad_image)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut bad_stream = sample_save_episode_input(id, 0);
        bad_stream.streaming.push(EpisodeStreaming {
            platform: "netflix".to_owned(),
            source: String::new(),
        });
        assert!(
            validate_save_episode_input(&bad_stream)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut bad_char = sample_save_episode_input(id, 0);
        bad_char.characters.push(EpisodeCharacterInput {
            character_page_source: PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Anime, "21").unwrap(),
                source: None,
                title: None,
            },
            role: CharacterRole::Main,
        });
        assert!(
            validate_save_episode_input(&bad_char)
                .unwrap_err()
                .is_invalid_argument()
        );
    }

    #[test]
    fn validate_save_episode_input_conflicting_streaming_links_return_invalid_argument() {
        let id = Uuid::now_v7();
        let mut repeated_stream = sample_save_episode_input(id, 0);
        repeated_stream.streaming.push(EpisodeStreaming {
            platform: "crunchyroll".to_owned(),
            source: "https://crunchyroll.com/watch/1".to_owned(),
        });
        assert!(
            validate_save_episode_input(&repeated_stream).is_ok(),
            "the same platform and source twice is one link"
        );

        let mut two_sources_one_platform = sample_save_episode_input(id, 0);
        two_sources_one_platform.streaming.push(EpisodeStreaming {
            platform: "crunchyroll".to_owned(),
            source: "https://crunchyroll.com/watch/other".to_owned(),
        });
        assert!(
            validate_save_episode_input(&two_sources_one_platform)
                .unwrap_err()
                .is_invalid_argument()
        );

        let mut two_platforms_one_source = sample_save_episode_input(id, 0);
        two_platforms_one_source.streaming.push(EpisodeStreaming {
            platform: "funimation".to_owned(),
            source: "https://crunchyroll.com/watch/1".to_owned(),
        });
        assert!(
            validate_save_episode_input(&two_platforms_one_source)
                .unwrap_err()
                .is_invalid_argument()
        );
    }

    #[test]
    fn validate_anime_episode_references_enforces_invariants() {
        let valid_page = PageKey::new(Provider::Mal, EntityType::Episode, "21:1").unwrap();
        let wrong_kind_page = PageKey::new(Provider::Mal, EntityType::Anime, "1").unwrap();

        let neg_ep = EpisodeReference {
            episode_id: Uuid::now_v7(),
            episode_number: -1,
            title: "Ep -1".to_owned(),
            page_sources: vec![PageSource {
                page_key: valid_page.clone(),
                source: None,
                title: None,
            }],
            list_entries: Vec::new(),
        };
        assert!(
            validate_anime_episode_references(&[neg_ep])
                .unwrap_err()
                .is_invalid_argument()
        );

        let wrong_kind = EpisodeReference {
            episode_id: Uuid::now_v7(),
            episode_number: 0,
            title: "Special".to_owned(),
            page_sources: vec![PageSource {
                page_key: wrong_kind_page,
                source: None,
                title: None,
            }],
            list_entries: Vec::new(),
        };
        assert!(
            validate_anime_episode_references(&[wrong_kind])
                .unwrap_err()
                .is_invalid_argument()
        );

        let neg_entry_duration = EpisodeReference {
            episode_id: Uuid::now_v7(),
            episode_number: 1,
            title: "Ep 1".to_owned(),
            page_sources: vec![PageSource {
                page_key: valid_page,
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: None,
                aired_at: None,
                duration_seconds: Some(-10),
                is_filler: None,
                is_recap: None,
            }],
        };
        assert!(
            validate_anime_episode_references(&[neg_entry_duration])
                .unwrap_err()
                .is_invalid_argument()
        );
    }

    #[sqlx::test]
    async fn load_episode_returns_not_found_for_missing_or_deleted(pool: PgPool) {
        let missing_id = Uuid::now_v7();
        assert!(
            load_episode(&pool, missing_id)
                .await
                .unwrap_err()
                .is_not_found()
        );

        let (_, episode_id) = seed_anime_and_episode(&pool, None).await;
        delete_episode(&pool, episode_id, 1, None, &TestEventEncoder)
            .await
            .unwrap();
        assert!(
            load_episode(&pool, episode_id)
                .await
                .unwrap_err()
                .is_not_found()
        );
    }

    #[sqlx::test]
    async fn load_episode_hydrates_pages_list_entries_and_corrections(pool: PgPool) {
        let (anime_id, episode_id) = seed_anime_and_episode(&pool, None).await;
        let episode_page_key = PageKey::new(Provider::Mal, EntityType::Episode, "21:1").unwrap();
        let fetched_at = Utc::now();

        record_page_observation(
            &pool,
            PageObservation {
                page_key: episode_page_key.clone(),
                observed_at: fetched_at,
                outcome: FetchOutcome::Success {
                    responses: vec![PageResponse {
                        request_name: "episode_detail".to_owned(),
                        content_type: "application/json".to_owned(),
                        body: br#"{"mal_id":1}"#.to_vec(),
                    }],
                },
            },
        )
        .await
        .unwrap();

        sqlx::query!(
            "INSERT INTO episode_source (episode_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'episode', '21:1')",
            episode_id
        )
        .execute(&pool)
        .await
        .unwrap();

        sqlx::query!(
            "INSERT INTO episode_list_entry (episode_id, provider, title, duration_seconds, is_filler, is_recap)
             VALUES ($1, 'mal', 'Asteroid Blues', 1440, false, false)",
            episode_id
        )
        .execute(&pool)
        .await
        .unwrap();

        sqlx::query!(
            "INSERT INTO episode_field_correction (episode_id, field_name, value_message, value, approved_by)
             VALUES ($1, 'title', 'google.protobuf.StringValue', $2, 'mod_1')",
            episode_id,
            b"\x0a\x0eAsteroid Blues" as &[u8],
        )
        .execute(&pool)
        .await
        .unwrap();
        for ai_only_field_name in EntityType::Episode.get_ai_only_field_names() {
            sqlx::query(
                "INSERT INTO episode_field_correction (episode_id, field_name, value_message, value, approved_by)
                 VALUES ($1, $2, 'google.protobuf.StringValue', $3, 'mod_1')",
            )
            .bind(episode_id)
            .bind(ai_only_field_name)
            .bind(b"\x0a\x02ok".as_slice())
            .execute(&pool)
            .await
            .unwrap();
        }

        let loaded = load_episode(&pool, episode_id).await.unwrap();
        assert_eq!(loaded.anime_id, anime_id);
        assert_eq!(loaded.version, 1);
        assert_eq!(loaded.source_pages.len(), 1);
        assert_eq!(loaded.source_pages[0].page_key, episode_page_key);
        assert_eq!(loaded.source_pages[0].responses[0].body, br#"{"mal_id":1}"#);
        assert_eq!(loaded.list_entries.len(), 1);
        assert_eq!(loaded.list_entries[0].provider, Provider::Mal);
        assert_eq!(loaded.corrections.len(), 1);
        assert_eq!(loaded.corrections[0].field_name, "title");
    }

    #[sqlx::test]
    async fn save_episode_handles_create_noop_update_and_version_conflict(pool: PgPool) {
        let (anime_id, episode_id) = seed_anime_and_episode(&pool, None).await;
        let first_merge_input = sample_save_episode_input(episode_id, 1);

        let first_merge_outcome = save_episode(&pool, &first_merge_input, &TestEventEncoder)
            .await
            .unwrap();
        assert!(first_merge_outcome.has_changed);
        assert_eq!(first_merge_outcome.version, 2);

        let subjects: Vec<String> = sqlx::query_scalar!(
            "SELECT subject FROM outbox WHERE entity_id = $1 ORDER BY created_at",
            episode_id
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(subjects, vec!["episode.created".to_owned()]);
        let (created_row_id, created_payload): (Uuid, Vec<u8>) =
            sqlx::query_as("SELECT id, payload FROM outbox WHERE entity_id = $1")
                .bind(episode_id)
                .fetch_one(&pool)
                .await
                .unwrap();
        let created_event =
            echora_protos::events_proto::v1::CatalogueEvent::decode(created_payload.as_slice())
                .unwrap();
        assert_eq!(created_event.event_id, created_row_id.to_string());
        assert_eq!(created_event.entity_id, episode_id.to_string());
        assert_eq!(created_event.version, 2);
        assert_eq!(created_event.anime_id, Some(anime_id.to_string()));

        let image_count: i64 = sqlx::query_scalar!(
            "SELECT COUNT(*) FROM episode_image WHERE episode_id = $1",
            episode_id
        )
        .fetch_one(&pool)
        .await
        .unwrap()
        .unwrap_or(0);
        assert_eq!(image_count, 2);

        sqlx::query!(
            "UPDATE episode SET merge_requested_at = now() WHERE id = $1",
            episode_id
        )
        .execute(&pool)
        .await
        .unwrap();

        let mut unchanged_merge_input = first_merge_input.clone();
        unchanged_merge_input.expected_version = 2;
        let unchanged_outcome = save_episode(&pool, &unchanged_merge_input, &UncalledEventEncoder)
            .await
            .unwrap();
        assert!(!unchanged_outcome.has_changed);
        assert_eq!(unchanged_outcome.version, 2);

        let merge_requested_at = sqlx::query_scalar!(
            "SELECT merge_requested_at FROM episode WHERE id = $1",
            episode_id
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert!(merge_requested_at.is_none());

        assert!(
            save_episode(&pool, &first_merge_input, &TestEventEncoder)
                .await
                .unwrap_err()
                .is_version_conflict()
        );

        let mut changed_merge_input = unchanged_merge_input;
        changed_merge_input.merged_record_hash = "hash-v2".to_owned();
        changed_merge_input.title = "Asteroid Blues (Remastered)".to_owned();
        let changed_merge_outcome = save_episode(&pool, &changed_merge_input, &TestEventEncoder)
            .await
            .unwrap();
        assert!(changed_merge_outcome.has_changed);
        assert_eq!(changed_merge_outcome.version, 3);

        let subjects_after: Vec<String> = sqlx::query_scalar!(
            "SELECT subject FROM outbox WHERE entity_id = $1 ORDER BY created_at",
            episode_id
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(
            subjects_after,
            vec!["episode.created".to_owned(), "episode.updated".to_owned()]
        );
    }

    #[sqlx::test]
    async fn mark_episode_aired_notifies_once_and_ignores_future_or_unset(pool: PgPool) {
        let (_, future_episode_id) =
            seed_anime_and_episode(&pool, Some(Utc::now() + TimeDelta::hours(2))).await;
        let future_episode_outcome =
            mark_episode_aired(&pool, future_episode_id, None, &UncalledEventEncoder)
                .await
                .unwrap();
        assert!(!future_episode_outcome.has_notified);

        let (_, unaired_episode_id) = seed_anime_and_episode(&pool, None).await;
        let unaired_episode_outcome =
            mark_episode_aired(&pool, unaired_episode_id, None, &UncalledEventEncoder)
                .await
                .unwrap();
        assert!(!unaired_episode_outcome.has_notified);

        let (anime_id, aired_episode_id) =
            seed_anime_and_episode(&pool, Some(Utc::now() - TimeDelta::minutes(5))).await;
        let first = mark_episode_aired(
            &pool,
            aired_episode_id,
            Some("00-trace-01"),
            &TestEventEncoder,
        )
        .await
        .unwrap();
        assert!(first.has_notified);

        let second = mark_episode_aired(&pool, aired_episode_id, None, &UncalledEventEncoder)
            .await
            .unwrap();
        assert!(!second.has_notified);

        let outbox_rows = sqlx::query!(
            "SELECT subject, payload, traceparent FROM outbox WHERE entity_id = $1",
            aired_episode_id
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(outbox_rows.len(), 1);
        assert_eq!(outbox_rows[0].subject, "notification.episode.aired");
        assert_eq!(outbox_rows[0].traceparent.as_deref(), Some("00-trace-01"));

        let decoded = EpisodeAiredNotification::decode(outbox_rows[0].payload.as_slice()).unwrap();
        assert_eq!(decoded.anime_id, anime_id.to_string());
        assert_eq!(decoded.anime_title, "Cowboy Bebop");
        assert_eq!(decoded.episode_id, aired_episode_id.to_string());
        assert_eq!(decoded.episode_number, 1);

        let (untitled_anime_id, untitled_episode_id) =
            seed_anime_and_episode(&pool, Some(Utc::now() - TimeDelta::minutes(5))).await;
        sqlx::query("UPDATE anime SET title = NULL WHERE id = $1")
            .bind(untitled_anime_id)
            .execute(&pool)
            .await
            .unwrap();
        mark_episode_aired(&pool, untitled_episode_id, None, &TestEventEncoder)
            .await
            .unwrap();
        let untitled_payload: Vec<u8> =
            sqlx::query_scalar("SELECT payload FROM outbox WHERE entity_id = $1")
                .bind(untitled_episode_id)
                .fetch_one(&pool)
                .await
                .unwrap();
        let untitled_notification =
            EpisodeAiredNotification::decode(untitled_payload.as_slice()).unwrap();
        assert_eq!(untitled_notification.anime_title, "");
    }

    #[sqlx::test]
    async fn delete_episode_soft_deletes_cleans_links_and_writes_outbox(pool: PgPool) {
        let (_, episode_id) = seed_anime_and_episode(&pool, None).await;

        sqlx::query!(
            "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'episode', '21:10')"
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO episode_source (episode_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'episode', '21:10')",
            episode_id
        )
        .execute(&pool)
        .await
        .unwrap();

        assert!(
            delete_episode(&pool, Uuid::now_v7(), 1, None, &TestEventEncoder)
                .await
                .unwrap_err()
                .is_not_found()
        );
        assert!(
            delete_episode(&pool, episode_id, 99, None, &TestEventEncoder)
                .await
                .unwrap_err()
                .is_version_conflict()
        );

        let deleted_version = delete_episode(&pool, episode_id, 1, None, &TestEventEncoder)
            .await
            .unwrap();
        assert_eq!(deleted_version, 2);

        assert!(
            delete_episode(&pool, episode_id, 2, None, &TestEventEncoder)
                .await
                .unwrap_err()
                .is_not_found()
        );

        let link_count: i64 = sqlx::query_scalar!(
            "SELECT COUNT(*) FROM episode_source WHERE episode_id = $1",
            episode_id
        )
        .fetch_one(&pool)
        .await
        .unwrap()
        .unwrap_or(0);
        assert_eq!(link_count, 0);

        let subject = sqlx::query_scalar!(
            "SELECT subject FROM outbox WHERE entity_id = $1",
            episode_id
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(subject, "episode.deleted");
    }

    #[sqlx::test]
    async fn sync_anime_episodes_handles_create_idempotent_noop_page_swap_and_conflicts(
        pool: PgPool,
    ) {
        let (anime_id, _) = seed_anime_and_episode(&pool, None).await;
        let listed_episode_id = Uuid::now_v7();
        let aired_with_nanos = Utc::now();

        let listed_episode_reference = EpisodeReference {
            episode_id: listed_episode_id,
            episode_number: 2,
            title: "Stray Dog Strut".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:2").unwrap(),
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Stray Dog Strut".to_owned()),
                aired_at: Some(aired_with_nanos),
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        };

        let mut tx = pool.begin().await.unwrap();
        let created_outcome = sync_anime_episodes(
            &mut tx,
            anime_id,
            std::slice::from_ref(&listed_episode_reference),
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        assert_eq!(created_outcome.created_episode_ids, vec![listed_episode_id]);
        assert_eq!(created_outcome.updated_episode_ids, Vec::<Uuid>::new());

        let mut tx = pool.begin().await.unwrap();
        let unchanged_outcome = sync_anime_episodes(
            &mut tx,
            anime_id,
            std::slice::from_ref(&listed_episode_reference),
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        assert_eq!(unchanged_outcome.created_episode_ids, Vec::<Uuid>::new());
        assert_eq!(unchanged_outcome.updated_episode_ids, Vec::<Uuid>::new());

        let mut moved_page_reference = listed_episode_reference.clone();
        moved_page_reference.page_sources = vec![PageSource {
            page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:200").unwrap(),
            source: None,
            title: None,
        }];
        let mut tx = pool.begin().await.unwrap();
        let moved_page_outcome = sync_anime_episodes(
            &mut tx,
            anime_id,
            std::slice::from_ref(&moved_page_reference),
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        assert_eq!(moved_page_outcome.updated_episode_ids, Vec::<Uuid>::new());
        let swapped_episode = sqlx::query!(
            "SELECT version, merge_requested_at FROM episode WHERE id = $1",
            listed_episode_id
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(swapped_episode.version, 2);
        assert!(swapped_episode.merge_requested_at.is_some());

        let linked_addresses: Vec<String> = sqlx::query_scalar!(
            "SELECT address FROM episode_source WHERE episode_id = $1",
            listed_episode_id
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(linked_addresses, vec!["21:200".to_owned()]);

        let other_episode_id = Uuid::now_v7();
        let conflicting_page_ref = EpisodeReference {
            episode_id: other_episode_id,
            episode_number: 3,
            title: "Honky Tonk Women".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "21:200").unwrap(),
                source: None,
                title: None,
            }],
            list_entries: Vec::new(),
        };
        let mut tx = pool.begin().await.unwrap();
        let page_owner_error = sync_anime_episodes(
            &mut tx,
            anime_id,
            &[moved_page_reference.clone(), conflicting_page_ref],
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap_err();
        assert!(page_owner_error.is_invalid_argument());
        tx.rollback().await.unwrap();

        let other_anime_id = Uuid::now_v7();
        sqlx::query!(
            "INSERT INTO anime (id, title, type) VALUES ($1, 'Other Anime', 'TV')",
            other_anime_id
        )
        .execute(&pool)
        .await
        .unwrap();

        let mut tx = pool.begin().await.unwrap();
        let other_anime_error = sync_anime_episodes(
            &mut tx,
            other_anime_id,
            &[moved_page_reference],
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap_err();
        assert!(other_anime_error.is_invalid_argument());
        tx.rollback().await.unwrap();
    }

    #[sqlx::test]
    async fn sync_anime_episodes_bulk_diff_skips_locks_on_unchanged_and_handles_restore_and_conflicts(
        pool: PgPool,
    ) {
        let (anime_id, _) = seed_anime_and_episode(&pool, None).await;
        let unchanged_id = Uuid::now_v7();
        let changed_id = Uuid::now_v7();

        let unchanged_ref = EpisodeReference {
            episode_id: unchanged_id,
            episode_number: 2,
            title: "Ep 2".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "99:2").unwrap(),
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Ep 2".to_owned()),
                aired_at: None,
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        };
        let mut changed_ref = EpisodeReference {
            episode_id: changed_id,
            episode_number: 3,
            title: "Ep 3".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Mal, EntityType::Episode, "99:3").unwrap(),
                source: None,
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Ep 3".to_owned()),
                aired_at: None,
                duration_seconds: Some(1440),
                is_filler: Some(false),
                is_recap: Some(false),
            }],
        };

        let mut tx = pool.begin().await.unwrap();
        let first_outcome = sync_anime_episodes(
            &mut tx,
            anime_id,
            &[unchanged_ref.clone(), changed_ref.clone()],
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap();
        tx.commit().await.unwrap();
        assert_eq!(first_outcome.created_episode_ids.len(), 2);

        // Update only changed_ref; while tx is open, unchanged_id must remain unlocked.
        changed_ref.list_entries[0].title = Some("Ep 3 Updated".to_owned());
        let mut open_tx = pool.begin().await.unwrap();
        let diff_outcome = sync_anime_episodes(
            &mut open_tx,
            anime_id,
            &[unchanged_ref.clone(), changed_ref.clone()],
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap();
        assert_eq!(diff_outcome.created_episode_ids, Vec::<Uuid>::new());
        assert_eq!(diff_outcome.updated_episode_ids, vec![changed_id]);

        let mut observer_tx = pool.begin().await.unwrap();
        let unlocked_id = sqlx::query_scalar!(
            "SELECT id FROM episode WHERE id = $1 FOR UPDATE NOWAIT",
            unchanged_id
        )
        .fetch_one(&mut *observer_tx)
        .await
        .expect("unchanged episode must not be locked by sync_anime_episodes");
        assert_eq!(unlocked_id, unchanged_id);

        let locked_err = sqlx::query_scalar!(
            "SELECT id FROM episode WHERE id = $1 FOR UPDATE NOWAIT",
            changed_id
        )
        .fetch_one(&mut *observer_tx)
        .await
        .expect_err("changed episode must be locked by sync_anime_episodes");
        assert!(locked_err.as_database_error().is_some());
        observer_tx.rollback().await.unwrap();
        open_tx.commit().await.unwrap();

        let versions: (i64, i64) = (
            sqlx::query_scalar!("SELECT version FROM episode WHERE id = $1", unchanged_id)
                .fetch_one(&pool)
                .await
                .unwrap(),
            sqlx::query_scalar!("SELECT version FROM episode WHERE id = $1", changed_id)
                .fetch_one(&pool)
                .await
                .unwrap(),
        );
        assert_eq!(versions, (1, 2));

        // Soft-delete unchanged_id and restore it via sync_anime_episodes.
        delete_episode(&pool, unchanged_id, 1, None, &TestEventEncoder)
            .await
            .unwrap();
        let mut restore_tx = pool.begin().await.unwrap();
        let restore_outcome = sync_anime_episodes(
            &mut restore_tx,
            anime_id,
            &[unchanged_ref.clone(), changed_ref.clone()],
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap();
        restore_tx.commit().await.unwrap();
        assert_eq!(restore_outcome.created_episode_ids, vec![unchanged_id]);

        // Intra-batch conflict: two distinct new episodes claiming the same PageKey.
        let shared_key = PageKey::new(Provider::Mal, EntityType::Episode, "99:50").unwrap();
        let dup_a = EpisodeReference {
            episode_id: Uuid::now_v7(),
            episode_number: 50,
            title: "Dup A".to_owned(),
            page_sources: vec![PageSource {
                page_key: shared_key.clone(),
                source: None,
                title: None,
            }],
            list_entries: Vec::new(),
        };
        let dup_b = EpisodeReference {
            episode_id: Uuid::now_v7(),
            episode_number: 51,
            title: "Dup B".to_owned(),
            page_sources: vec![PageSource {
                page_key: shared_key,
                source: None,
                title: None,
            }],
            list_entries: Vec::new(),
        };
        let mut conflict_tx = pool.begin().await.unwrap();
        let conflict_err = sync_anime_episodes(
            &mut conflict_tx,
            anime_id,
            &[dup_a, dup_b],
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap_err();
        assert!(conflict_err.is_invalid_argument());
        conflict_tx.rollback().await.unwrap();
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn load_episode_responses_by_page_unknown_provider_returns_corrupt_data(pool: PgPool) {
        let anime_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();
        for damage in [
            "INSERT INTO provider VALUES ('crunchyroll')".to_owned(),
            format!("INSERT INTO anime (id) VALUES ('{anime_id}')"),
            format!(
                "INSERT INTO episode (id, anime_id, episode_number)
                 VALUES ('{episode_id}', '{anime_id}', 1)"
            ),
            "INSERT INTO provider_page (provider, entity_type, address)
             VALUES ('crunchyroll', 'episode', '21')"
                .to_owned(),
            "INSERT INTO provider_page_response
                 (provider, entity_type, address, request_name, content_type, body)
             VALUES ('crunchyroll', 'episode', '21', 'page', 'text/html', '')"
                .to_owned(),
            format!(
                "INSERT INTO episode_source (episode_id, provider, entity_type, address)
                 VALUES ('{episode_id}', 'crunchyroll', 'episode', '21')"
            ),
        ] {
            sqlx::query(sqlx::AssertSqlSafe(damage))
                .execute(&pool)
                .await
                .expect("store a page of a provider the code does not know");
        }

        let mut tx = pool.begin().await.expect("begin");
        let load_error = load_episode_responses_by_page(&mut tx, episode_id)
            .await
            .expect_err("unknown provider");

        assert!(load_error.is_corrupt_data(), "{load_error}");
        assert!(
            load_error.to_string().starts_with(&format!(
                "corrupt stored data: source page response of episode {episode_id}: \
                 unknown provider \"crunchyroll\"; expected mal, "
            )),
            "{load_error}"
        );
    }
}
