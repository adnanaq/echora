//! Read queries for merged, undeleted works (`anime_visible`) and their child tables.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;
use std::str::FromStr;

use chrono::{DateTime, Utc};
use echora_domain::{
    AnimeImageType, AnimeRating, AnimeRelationType, AnimeSeason, AnimeStatus, AnimeType,
    CompanyRole, LookupValueError, Provider, SourceMaterialRelationType, SourceMaterialType,
};
use sqlx::postgres::types::PgRange;
use sqlx::{PgPool, Postgres, Transaction};
use uuid::Uuid;

use crate::anime_relation_type::rank_provider_relation;
use crate::anime_schedule_and_stats::ThemeSongKind;
use crate::{
    AnimeBroadcastInput, AnimeCompanyInput, AnimeContextualRankInput, AnimeExternalSourceInput,
    AnimeHiatusInput, AnimeImageInput, AnimeSourceMaterialInput, AnimeStatisticsInput,
    AnimeStreamingSourceInput, AnimeThemeInput, AnimeThemeSongInput, AnimeTitleInput,
    AnimeTrailerInput, CompanyXrefInput, DefinedTermInput, EpisodeRangeInput, Error,
    SourceMaterialXrefInput, begin_read_snapshot,
};

/// A related work that a work's own pages list, with its target page URLs.
///
/// The relation rows that name pages of one visible work form one relation. A target page that
/// no visible work holds forms a relation of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibleAnimeRelation {
    /// How the target relates to the work.
    pub relation_type: AnimeRelationType,
    /// URLs of the target pages, where a merge of each page's owner chose one.
    pub target_page_sources: Vec<String>,
    /// The title a target page's provider gives, first in page key order, when one is stored.
    ///
    /// A relation whose target no visible work holds shows this title.
    pub target_page_title: Option<String>,
    /// The visible work that holds the target pages as sources, other than the work itself.
    pub target_anime: Option<RelatedAnimeSummary>,
}

/// The fields of a related work that a relation shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelatedAnimeSummary {
    /// Work UUID.
    pub anime_id: Uuid,
    /// Primary title.
    pub title: String,
    /// Work format.
    pub anime_type: AnimeType,
    /// Airing status.
    pub status: AnimeStatus,
    /// Release year.
    pub year: Option<i16>,
    /// Total episode count.
    pub episode_count: i32,
}

/// Visible work record and all child details returned by [`read_visible_anime`].
#[derive(Debug, Clone, PartialEq)]
pub struct VisibleAnimeRecord {
    /// Work UUID.
    pub anime_id: Uuid,
    /// Optimistic concurrency version.
    pub version: i64,
    /// Scheduled next refresh timestamp, or `None` when immediately due.
    pub next_refresh_at: Option<DateTime<Utc>>,
    /// Primary title.
    pub title: String,
    /// English title.
    pub title_english: Option<String>,
    /// Japanese title.
    pub title_japanese: Option<String>,
    /// Work format.
    pub anime_type: AnimeType,
    /// Airing status.
    pub status: AnimeStatus,
    /// Age rating.
    pub rating: AnimeRating,
    /// Release season.
    pub season: Option<AnimeSeason>,
    /// Format of the material the work is based on.
    pub source_material: Option<SourceMaterialType>,
    /// Release year.
    pub year: Option<i16>,
    /// Release month (`1..=12`).
    pub month: Option<i16>,
    /// Total episode count.
    pub episode_count: i32,
    /// Episode duration in seconds.
    pub duration_seconds: Option<i32>,
    /// NSFW flag.
    pub is_nsfw: Option<bool>,
    /// ISO 3166-1 alpha-2 country code.
    pub country_of_origin: Option<String>,
    /// Synopsis.
    pub synopsis: Option<String>,
    /// Plot progression beyond the premise.
    pub plot: Option<String>,
    /// World, era, and setting facts.
    pub setting: Option<String>,
    /// Spoiler prose covering twists and ending.
    pub spoilers: Option<String>,
    /// First aired timestamp.
    pub aired_from: Option<DateTime<Utc>>,
    /// Last aired timestamp.
    pub aired_to: Option<DateTime<Utc>>,
    /// Weighted aggregate score.
    pub score_weighted: Option<f64>,
    /// Mean aggregate score.
    pub score_mean: Option<f64>,
    /// Median aggregate score.
    pub score_median: Option<f64>,
    /// Localized titles by language code.
    pub titles: Vec<AnimeTitleInput>,
    /// Alternate titles.
    pub synonyms: Vec<String>,
    /// Genres, each with its one label.
    pub genres: Vec<DefinedTermInput>,
    /// Atmosphere feel terms.
    pub atmosphere: Vec<String>,
    /// Mood feel terms.
    pub mood: Vec<String>,
    /// Themes.
    pub themes: Vec<AnimeThemeInput>,
    /// Demographics, each with its one label.
    pub demographics: Vec<DefinedTermInput>,
    /// Content warnings, each with its one label.
    pub content_warnings: Vec<DefinedTermInput>,
    /// Descriptive tags, each with its one label.
    pub tags: Vec<DefinedTermInput>,
    /// URLs of the pages merged into this work, where a merge chose one.
    pub sources: Vec<String>,
    /// URLs of the partial-source pages, where the merge of each page's owner chose one.
    pub partial_sources: Vec<String>,
    /// Cover, poster and banner image links.
    pub images: Vec<AnimeImageInput>,
    /// Opening theme songs.
    pub opening_themes: Vec<AnimeThemeSongInput>,
    /// Ending theme songs.
    pub ending_themes: Vec<AnimeThemeSongInput>,
    /// Trailers.
    pub trailers: Vec<AnimeTrailerInput>,
    /// External links.
    pub external_sources: Vec<AnimeExternalSourceInput>,
    /// Streaming sources.
    pub streaming_sources: Vec<AnimeStreamingSourceInput>,
    /// Per-provider statistics with their contextual ranks.
    pub statistics: Vec<AnimeStatisticsInput>,
    /// Broadcast schedule, if present.
    pub broadcast: Option<AnimeBroadcastInput>,
    /// Current hiatus, if present.
    pub hiatus: Option<AnimeHiatusInput>,
    /// Ended hiatuses that had started, newest first.
    pub past_hiatuses: Vec<AnimeHiatusInput>,
    /// Related works.
    pub related_anime: Vec<VisibleAnimeRelation>,
    /// Related source material, with its cross-references and images.
    pub related_source_material: Vec<AnimeSourceMaterialInput>,
    /// Companies with their roles and cross-references.
    pub companies: Vec<AnimeCompanyInput>,
}

/// Reads one merged, undeleted work and all of its detail rows.
///
/// Every query runs in one read-only snapshot, so the work's row and its detail rows always
/// come from the same committed save.
///
/// # Examples
///
/// ```no_run
/// # use uuid::Uuid;
/// # async fn example(pool: &sqlx::PgPool, anime_id: Uuid) -> Result<(), postgres_db::Error> {
/// let work = postgres_db::read_visible_anime(pool, anime_id).await?;
/// assert_eq!(work.anime_id, anime_id);
/// assert!(work.version >= 1);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns [`Error::is_not_found`] when the work does not exist, is deleted, or has
/// not been merged yet, [`Error::is_corrupt_data`] when a stored value cannot be read, or a
/// database error if querying PostgreSQL fails.
pub async fn read_visible_anime(
    pool: &PgPool,
    anime_id: Uuid,
) -> Result<VisibleAnimeRecord, Error> {
    let mut tx = begin_read_snapshot(pool).await?;
    let work = sqlx::query!(
        r#"
        SELECT id AS "id!", version AS "version!", next_refresh_at,
               title AS "title!", title_english, title_japanese,
               type AS "anime_type!: AnimeType", status AS "status!: AnimeStatus",
               rating AS "rating!: AnimeRating", season AS "season: AnimeSeason",
               source_material AS "source_material: SourceMaterialType", year, month,
               episode_count AS "episode_count!",
               duration_seconds, is_nsfw, country_of_origin, synopsis,
               plot, setting, spoilers,
               aired_from, aired_to,
               score_weighted::float8 AS score_weighted,
               score_mean::float8 AS score_mean,
               score_median::float8 AS score_median
        FROM anime_visible
        WHERE id = $1
        "#,
        anime_id
    )
    .fetch_optional(&mut *tx)
    .await
    .map_err(|err| Error::from_typed_query(err, format_args!("anime {anime_id}")))?
    .ok_or_else(Error::not_found)?;

    let classification = read_anime_classification(&mut tx, anime_id).await?;
    let (atmosphere, mood) = read_anime_feel_terms(&mut tx, anime_id).await?;
    let (sources, partial_sources) = read_anime_page_sources(&mut tx, anime_id).await?;
    let (opening_themes, ending_themes) = read_theme_songs(&mut tx, anime_id).await?;
    let links = read_anime_links(&mut tx, anime_id).await?;
    let statistics = read_anime_statistics(&mut tx, anime_id).await?;
    let broadcast = read_anime_broadcast(&mut tx, anime_id).await?;
    let (hiatus, past_hiatuses) = read_anime_hiatuses(&mut tx, anime_id).await?;
    let related_anime = read_related_anime(&mut tx, anime_id).await?;
    let related_source_material = read_related_source_material(&mut tx, anime_id).await?;
    let companies = read_anime_companies(&mut tx, anime_id).await?;
    tx.commit().await?;

    Ok(VisibleAnimeRecord {
        anime_id: work.id,
        version: work.version,
        next_refresh_at: work.next_refresh_at,
        title: work.title,
        title_english: work.title_english,
        title_japanese: work.title_japanese,
        anime_type: work.anime_type,
        status: work.status,
        rating: work.rating,
        season: work.season,
        source_material: work.source_material,
        year: work.year,
        month: work.month,
        episode_count: work.episode_count,
        duration_seconds: work.duration_seconds,
        is_nsfw: work.is_nsfw,
        country_of_origin: work.country_of_origin,
        synopsis: work.synopsis,
        plot: work.plot,
        setting: work.setting,
        spoilers: work.spoilers,
        aired_from: work.aired_from,
        aired_to: work.aired_to,
        score_weighted: work.score_weighted,
        score_mean: work.score_mean,
        score_median: work.score_median,
        titles: classification.titles,
        synonyms: classification.synonyms,
        genres: classification.genres,
        atmosphere,
        mood,
        themes: classification.themes,
        demographics: classification.demographics,
        content_warnings: classification.content_warnings,
        tags: classification.tags,
        sources,
        partial_sources,
        images: classification.images,
        opening_themes,
        ending_themes,
        trailers: links.trailers,
        external_sources: links.external_sources,
        streaming_sources: links.streaming_sources,
        statistics,
        broadcast,
        hiatus,
        past_hiatuses,
        related_anime,
        related_source_material,
        companies,
    })
}

/// Titles, classification lists and images of one work.
struct AnimeClassification {
    titles: Vec<AnimeTitleInput>,
    synonyms: Vec<String>,
    genres: Vec<DefinedTermInput>,
    themes: Vec<AnimeThemeInput>,
    demographics: Vec<DefinedTermInput>,
    content_warnings: Vec<DefinedTermInput>,
    tags: Vec<DefinedTermInput>,
    images: Vec<AnimeImageInput>,
}

/// Trailers, external links and streaming sources of one work.
struct AnimeLinks {
    trailers: Vec<AnimeTrailerInput>,
    external_sources: Vec<AnimeExternalSourceInput>,
    streaming_sources: Vec<AnimeStreamingSourceInput>,
}

/// Reads localized titles, classification lists and images of a work.
async fn read_anime_classification(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<AnimeClassification, Error> {
    let titles = sqlx::query_as!(
        AnimeTitleInput,
        r#"SELECT language, title FROM anime_title WHERE anime_id = $1 ORDER BY language COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let synonyms = sqlx::query_scalar!(
        r#"SELECT synonym FROM anime_synonym WHERE anime_id = $1 ORDER BY synonym COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let genres = sqlx::query_as!(
        DefinedTermInput,
        r#"SELECT genre.key, genre.name, genre.provider_rank
         FROM anime_genre JOIN genre ON genre.key = anime_genre.genre_key
         WHERE anime_genre.anime_id = $1 ORDER BY genre.key COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let themes = sqlx::query!(
        r#"SELECT theme.key, theme.name, theme.provider_rank, theme.description
         FROM anime_theme JOIN theme ON theme.key = anime_theme.theme_key
         WHERE anime_theme.anime_id = $1 ORDER BY theme.key COLLATE "C""#,
        anime_id
    )
    .map(|theme_row| AnimeThemeInput {
        defined_term: DefinedTermInput {
            key: theme_row.key,
            name: theme_row.name,
            provider_rank: theme_row.provider_rank,
        },
        description: theme_row.description,
    })
    .fetch_all(&mut **tx)
    .await?;
    let demographics = sqlx::query_as!(
        DefinedTermInput,
        r#"SELECT demographic.key, demographic.name, demographic.provider_rank
         FROM anime_demographic JOIN demographic ON demographic.key = anime_demographic.demographic_key
         WHERE anime_demographic.anime_id = $1 ORDER BY demographic.key COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let content_warnings = sqlx::query_as!(
        DefinedTermInput,
        r#"SELECT content_warning.key, content_warning.name, content_warning.provider_rank
         FROM anime_content_warning JOIN content_warning ON content_warning.key = anime_content_warning.content_warning_key
         WHERE anime_content_warning.anime_id = $1 ORDER BY content_warning.key COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let tags = sqlx::query_as!(
        DefinedTermInput,
        r#"SELECT tag.key, tag.name, tag.provider_rank
         FROM anime_tag JOIN tag ON tag.key = anime_tag.tag_key
         WHERE anime_tag.anime_id = $1 ORDER BY tag.key COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let images = sqlx::query_as!(
        AnimeImageInput,
        r#"SELECT image_type AS "image_type!: AnimeImageType", source AS url FROM anime_image
           WHERE anime_id = $1 ORDER BY image_type COLLATE "C", position"#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| Error::from_typed_query(err, format_args!("image of anime {anime_id}")))?;
    Ok(AnimeClassification {
        titles,
        synonyms,
        genres,
        themes,
        demographics,
        content_warnings,
        tags,
        images,
    })
}

/// Reads a work's atmosphere and mood feel terms in sorted order.
async fn read_anime_feel_terms(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<(Vec<String>, Vec<String>), Error> {
    let atmosphere = sqlx::query_scalar!(
        r#"SELECT atmosphere FROM anime_atmosphere WHERE anime_id = $1 ORDER BY atmosphere COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let mood = sqlx::query_scalar!(
        r#"SELECT mood FROM anime_mood WHERE anime_id = $1 ORDER BY mood COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    Ok((atmosphere, mood))
}

/// Reads the URLs of a work's live source pages and partial-source pages.
///
/// A page whose URL no merge has chosen yet is left out until its owner's next save writes it.
async fn read_anime_page_sources(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<(Vec<String>, Vec<String>), Error> {
    let page_sources = sqlx::query!(
        r#"
        SELECT page.source COLLATE "C" AS "source!", false AS "is_partial_source!"
        FROM anime_source link
        JOIN provider_page page USING (provider, entity_type, address)
        WHERE link.anime_id = $1 AND NOT page.is_dead AND page.source IS NOT NULL
        UNION ALL
        SELECT page.source COLLATE "C" AS "source!", true AS "is_partial_source!"
        FROM anime_partial_source link
        JOIN provider_page page USING (provider, entity_type, address)
        WHERE link.anime_id = $1 AND page.source IS NOT NULL
        ORDER BY 1
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let (partial_page_sources, own_page_sources): (Vec<_>, Vec<_>) = page_sources
        .into_iter()
        .partition(|page_source| page_source.is_partial_source);
    Ok((
        own_page_sources
            .into_iter()
            .map(|page_source| page_source.source)
            .collect(),
        partial_page_sources
            .into_iter()
            .map(|page_source| page_source.source)
            .collect(),
    ))
}

/// Reads a work's opening and ending songs, each list in the order the merge sorts it.
///
/// The merge sorts a list by title, then artist, and an unset artist sorts first, so the songs
/// are read that way, with text compared by code point (`COLLATE "C"`) as Python does. A song's
/// ranges come back in ascending order, each with its exclusive end turned back into the last
/// episode, and an unbounded range has no last episode.
///
/// # Errors
///
/// Returns a database error when the query fails, or a corrupt-data error when a stored range
/// cannot be read or a song's kind is unknown.
async fn read_theme_songs(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<(Vec<AnimeThemeSongInput>, Vec<AnimeThemeSongInput>), Error> {
    let song_rows = sqlx::query!(
        r#"SELECT song_kind, title, artist,
                  ARRAY(SELECT unnest(episodes)) AS "episode_ranges!: Vec<PgRange<i32>>"
           FROM anime_theme_song
           WHERE anime_id = $1
           ORDER BY song_kind, title COLLATE "C", artist COLLATE "C" NULLS FIRST"#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;

    let mut opening_themes = Vec::new();
    let mut ending_themes = Vec::new();
    for song_row in song_rows {
        let song_label = format!(
            "{} song {:?} of anime {anime_id}",
            song_row.song_kind, song_row.title
        );
        let theme_song = AnimeThemeSongInput {
            episode_ranges: song_row
                .episode_ranges
                .iter()
                .map(|range| build_episode_range_input(range, &song_label))
                .collect::<Result<_, _>>()?,
            title: song_row.title,
            artist: song_row.artist,
        };
        match ThemeSongKind::find_by_lookup_text(&song_row.song_kind) {
            Some(ThemeSongKind::Opening) => opening_themes.push(theme_song),
            Some(ThemeSongKind::Ending) => ending_themes.push(theme_song),
            None => {
                return Err(Error::corrupt_data(format!(
                    "song kind {:?} of anime {anime_id} names no theme song list; \
                     expected {} or {}",
                    song_row.song_kind,
                    ThemeSongKind::Opening.as_lookup_text(),
                    ThemeSongKind::Ending.as_lookup_text()
                )));
            }
        }
    }
    Ok((opening_themes, ending_themes))
}

/// Converts one stored `int4range` back into an episode range.
///
/// PostgreSQL returns a discrete range in its canonical form, an inclusive start and an
/// exclusive end, so the last episode is the end minus one.
///
/// # Errors
///
/// Returns a corrupt-data error naming `song_label` and the range for a range without an inclusive
/// start or with an inclusive end, which the column's check and PostgreSQL's canonical form
/// rule out.
fn build_episode_range_input(
    range: &PgRange<i32>,
    song_label: &str,
) -> Result<EpisodeRangeInput, Error> {
    let undecodable_range = || {
        Error::corrupt_data(format!(
            "{song_label} has stored episode range {range:?}; expected an inclusive start and \
             an exclusive or no end, as [start,end) or [start,)"
        ))
    };
    let Bound::Included(range_start) = range.start else {
        return Err(undecodable_range());
    };
    let range_end = match range.end {
        Bound::Excluded(exclusive_end) => Some(exclusive_end - 1),
        Bound::Unbounded => None,
        Bound::Included(_) => return Err(undecodable_range()),
    };
    Ok(EpisodeRangeInput {
        range_start,
        range_end,
    })
}

/// Reads trailers, external links and streaming sources of a work.
async fn read_anime_links(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<AnimeLinks, Error> {
    let trailers = sqlx::query_as!(
        AnimeTrailerInput,
        r#"
        SELECT anime_trailer.source, trailer.title, trailer.thumbnail_source
        FROM anime_trailer
        JOIN trailer ON trailer.source = anime_trailer.source
        WHERE anime_trailer.anime_id = $1
        -- The merge sorts trailers by URL, comparing text by code point.
        ORDER BY anime_trailer.source COLLATE "C"
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let external_sources = sqlx::query_as!(
        AnimeExternalSourceInput,
        r#"
        SELECT link.source, external_source.platform, link.label, external_source.language
        FROM anime_external_source link
        JOIN external_source ON external_source.source = link.source
        WHERE link.anime_id = $1
        -- The merge sorts links by platform and URL, comparing text by code point. URL is
        -- unique, so label and language never decide the order.
        ORDER BY external_source.platform COLLATE "C", link.source COLLATE "C"
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let streaming_rows = sqlx::query!(
        r#"
        SELECT streaming.id, external_source.platform, streaming.source, streaming.region,
               streaming.is_free, streaming.is_premium_required, streaming.has_dub,
               -- sqlx maps no array of a domain, so the codes are read as text
               coalesce(
                   array_agg(subtitle.language::text ORDER BY subtitle.language COLLATE "C")
                       FILTER (WHERE subtitle.language IS NOT NULL),
                   '{}'
               ) AS "subtitle_languages!"
        FROM anime_streaming_source streaming
        JOIN external_source ON external_source.source = streaming.source
        LEFT JOIN anime_streaming_source_subtitle_language subtitle
          ON subtitle.streaming_source_id = streaming.id
        WHERE streaming.anime_id = $1
        GROUP BY streaming.id, external_source.platform
        -- The merge sorts streaming sources by platform, URL and region, comparing text by code
        -- point with an unset region first. URL and region are unique, so they fix the order.
        ORDER BY external_source.platform COLLATE "C", streaming.source COLLATE "C",
                 streaming.region COLLATE "C" NULLS FIRST
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let streaming_sources = streaming_rows
        .into_iter()
        .map(|streaming| AnimeStreamingSourceInput {
            platform: streaming.platform,
            source: streaming.source,
            region: streaming.region,
            is_free: streaming.is_free,
            is_premium_required: streaming.is_premium_required,
            has_dub: streaming.has_dub,
            subtitle_languages: streaming.subtitle_languages,
        })
        .collect();
    Ok(AnimeLinks {
        trailers,
        external_sources,
        streaming_sources,
    })
}

/// Reads per-provider statistics and contextual ranks of a work.
///
/// Each provider's ranks come back in the order the merge sorts them, by rank, context,
/// format, year, season and all-time flag, so a read lists them as the merged record does. An
/// absent value sorts first, as the merge's unset protobuf field does, and text compares by
/// code point (`COLLATE "C"`), as Python does.
async fn read_anime_statistics(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<AnimeStatisticsInput>, Error> {
    let rank_rows = sqlx::query!(
        r#"SELECT provider AS "provider!: Provider", context, rank, is_all_time, format,
                  season AS "season: AnimeSeason", year
           FROM anime_statistics_contextual_rank
           WHERE anime_id = $1
           ORDER BY provider, rank, context COLLATE "C", format COLLATE "C" NULLS FIRST,
                    year NULLS FIRST, season COLLATE "C" NULLS FIRST, is_all_time NULLS FIRST"#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(err, format_args!("contextual rank of anime {anime_id}"))
    })?;
    let mut ranks_by_provider: BTreeMap<Provider, Vec<AnimeContextualRankInput>> = BTreeMap::new();
    for rank_row in rank_rows {
        ranks_by_provider
            .entry(rank_row.provider)
            .or_default()
            .push(AnimeContextualRankInput {
                context: rank_row.context,
                rank: rank_row.rank,
                is_all_time: rank_row.is_all_time,
                format: rank_row.format,
                season: rank_row.season,
                year: rank_row.year,
            });
    }

    let statistics_rows = sqlx::query!(
        r#"SELECT provider AS "provider!: Provider", score::float8 AS score, scored_by, members,
                  favorites, rank, popularity
         FROM anime_statistics WHERE anime_id = $1 ORDER BY provider COLLATE "C""#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| Error::from_typed_query(err, format_args!("statistics of anime {anime_id}")))?;
    Ok(statistics_rows
        .into_iter()
        .map(|statistics_row| AnimeStatisticsInput {
            contextual_ranks: ranks_by_provider
                .remove(&statistics_row.provider)
                .unwrap_or_default(),
            provider: statistics_row.provider,
            score: statistics_row.score,
            scored_by: statistics_row.scored_by,
            members: statistics_row.members,
            favorites: statistics_row.favorites,
            rank: statistics_row.rank,
            popularity: statistics_row.popularity,
        })
        .collect())
}

/// Reads the broadcast schedule of a work.
async fn read_anime_broadcast(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Option<AnimeBroadcastInput>, Error> {
    let broadcast = sqlx::query_as!(
        AnimeBroadcastInput,
        "SELECT weekday, timezone, jp_time, sub_time, dub_time,
                sub_delay_days, dub_delay_days, premiere_jp, premiere_sub, premiere_dub,
                next_episode_at, next_episode_number
         FROM anime_broadcast WHERE anime_id = $1",
        anime_id
    )
    .fetch_optional(&mut **tx)
    .await?;
    Ok(broadcast)
}

/// Reads the current hiatus of a work, and its past ones newest first.
///
/// A hiatus that ended before its start date never happened, so it is left out.
async fn read_anime_hiatuses(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<(Option<AnimeHiatusInput>, Vec<AnimeHiatusInput>), Error> {
    let hiatus_rows = sqlx::query!(
        r#"SELECT reason, hiatus_from, hiatus_until, ended_at IS NULL AS "is_current!"
           FROM anime_hiatus
           WHERE anime_id = $1
             AND (ended_at IS NULL
                  OR hiatus_from IS NULL
                  OR hiatus_from <= (ended_at AT TIME ZONE 'UTC')::date)
           ORDER BY hiatus_from DESC NULLS LAST"#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;

    let mut current_hiatus = None;
    let mut past_hiatuses = Vec::new();
    for hiatus_row in hiatus_rows {
        let hiatus = AnimeHiatusInput {
            reason: hiatus_row.reason,
            hiatus_from: hiatus_row.hiatus_from,
            hiatus_until: hiatus_row.hiatus_until,
        };
        // The anime_hiatus_current_key index admits only one current row per work.
        if hiatus_row.is_current {
            current_hiatus = Some(hiatus);
        } else {
            past_hiatuses.push(hiatus);
        }
    }
    Ok((current_hiatus, past_hiatuses))
}

/// Reads the relations a work's own pages list, one per related visible work.
///
/// The target is whichever visible work holds a target page as a source when the read runs,
/// other than the work itself. Every provider's relation to pages of the same target forms
/// one relation, with every target page URL and the type of the `graph_edge` row between the two
/// works. A target page that no visible work holds stays a relation of its own, shown by its page
/// URL and title when they are stored, with the type
/// [`rank_provider_relation`] ranks first among this work's own relations.
async fn read_related_anime(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<VisibleAnimeRelation>, Error> {
    let relation_rows = sqlx::query!(
        r#"
        SELECT relation.provider AS "provider!: Provider",
               relation.relation_type AS "relation_type!: AnimeRelationType",
               relation.to_page_provider AS "to_page_provider!: Provider",
               relation.to_page_address AS "to_page_address!",
               target_page.source AS "target_page_source?",
               target_page.title AS "target_page_title?",
               target.id AS "target_anime_id?", target.title AS "target_title?",
               target.type AS "target_type?",
               target.status AS "target_status?",
               target.year AS "target_year?", target.episode_count AS "target_episode_count?",
               pair_edge.edge_type AS "pair_edge_type?: AnimeRelationType"
        FROM anime_related_anime relation
        LEFT JOIN provider_page target_page
          ON target_page.provider = relation.to_page_provider
         AND target_page.entity_type = 'anime'
         AND target_page.address = relation.to_page_address
        LEFT JOIN anime_source target_link
          ON target_link.provider = relation.to_page_provider
         AND target_link.entity_type = 'anime'
         AND target_link.address = relation.to_page_address
         AND target_link.anime_id <> relation.from_anime_id
        LEFT JOIN anime_visible target ON target.id = target_link.anime_id
        LEFT JOIN graph_edge pair_edge
          ON pair_edge.from_id = relation.from_anime_id
         AND pair_edge.from_node_type = 'anime'
         AND pair_edge.to_id = target.id
         AND pair_edge.to_node_type = 'anime'
        WHERE relation.from_anime_id = $1
        ORDER BY relation.to_page_provider COLLATE "C", relation.to_page_address COLLATE "C"
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| Error::from_typed_query(err, format_args!("relation of anime {anime_id}")))?;

    let mut relations_by_target: BTreeMap<RelationTarget, RelatedAnimeRelations> = BTreeMap::new();
    for row in relation_rows {
        let page_key = format!("{}:{}", row.to_page_provider, row.to_page_address);
        let target_anime = match (
            row.target_anime_id,
            row.target_title,
            row.target_type,
            row.target_status,
            row.target_episode_count,
        ) {
            (Some(anime_id), Some(title), Some(anime_type), Some(status), Some(episode_count)) => {
                Some(RelatedAnimeSummary {
                    anime_id,
                    title,
                    anime_type: parse_related_anime_value(&anime_type, anime_id)?,
                    status: parse_related_anime_value(&status, anime_id)?,
                    year: row.target_year,
                    episode_count,
                })
            }
            _ => None,
        };
        let target = target_anime.as_ref().map_or_else(
            || RelationTarget::Page(page_key.clone()),
            |summary| RelationTarget::Work(summary.anime_id),
        );
        let provider_relation = (row.provider, row.relation_type);
        match relations_by_target.entry(target) {
            Entry::Vacant(vacant) => {
                vacant.insert(RelatedAnimeRelations {
                    first_page_key: page_key,
                    target_anime,
                    pair_edge_type: row.pair_edge_type,
                    picked_relation: provider_relation,
                    page_sources: row.target_page_source.into_iter().collect(),
                    page_title: row.target_page_title,
                });
            }
            Entry::Occupied(mut occupied) => {
                let target_relations = occupied.get_mut();
                if rank_provider_relation(provider_relation)
                    < rank_provider_relation(target_relations.picked_relation)
                {
                    target_relations.picked_relation = provider_relation;
                }
                target_relations.page_sources.extend(row.target_page_source);
                if target_relations.page_title.is_none() {
                    target_relations.page_title = row.target_page_title;
                }
            }
        }
    }

    Ok(sort_related_anime(relations_by_target))
}

/// Reads the type or status stored for the related work `related_anime_id`.
///
/// The relations of one work are read with the rows of many others, so the value is parsed here
/// rather than by the query, whose error could not tell which work to repair.
///
/// # Errors
///
/// Returns [`Error::is_corrupt_data`], naming the related work, for a text no value has.
fn parse_related_anime_value<E>(stored_text: &str, related_anime_id: Uuid) -> Result<E, Error>
where
    E: FromStr<Err = LookupValueError>,
{
    stored_text
        .parse()
        .map_err(|err| Error::corrupt_data_with_source(format!("anime {related_anime_id}"), err))
}

/// Lists one relation per target, in the order [`order_related_anime`] gives.
fn sort_related_anime(
    relations_by_target: BTreeMap<RelationTarget, RelatedAnimeRelations>,
) -> Vec<VisibleAnimeRelation> {
    let mut related_anime: Vec<_> = relations_by_target
        .into_values()
        .map(RelatedAnimeRelations::into_relation)
        .collect();
    related_anime.sort_by(|left, right| order_related_anime(left).cmp(&order_related_anime(right)));
    related_anime
        .into_iter()
        .map(|(_, relation)| relation)
        .collect()
}

/// Orders related anime by type, then by the target work's title with untitled targets last,
/// then by the first target page.
fn order_related_anime(
    (first_page_key, relation): &(String, VisibleAnimeRelation),
) -> (&str, bool, Option<&str>, &str) {
    let target_title = relation
        .target_anime
        .as_ref()
        .map(|summary| summary.title.as_str());
    (
        relation.relation_type.as_str(),
        target_title.is_none(),
        target_title,
        first_page_key.as_str(),
    )
}

/// What a related anime is grouped by: the visible work holding its pages, or a page no visible
/// work holds.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum RelationTarget {
    /// A visible work holding at least one of the target pages.
    Work(Uuid),
    /// A target page, as `provider:address`, that no visible work holds.
    Page(String),
}

/// Every provider's relation to one target, gathered into the one relation shown for it.
#[derive(Debug)]
struct RelatedAnimeRelations {
    /// The first target page in page key order, which orders targets that share a type.
    first_page_key: String,
    /// The visible work holding the target pages, when one does.
    target_anime: Option<RelatedAnimeSummary>,
    /// The type of the graph edge to the visible work holding the target pages.
    pair_edge_type: Option<AnimeRelationType>,
    /// The provider and relation type picked so far among those this work's pages give.
    picked_relation: (Provider, AnimeRelationType),
    /// The URLs of the target pages that have one, in URL order.
    page_sources: BTreeSet<String>,
    /// The first stored title of a target page, in page key order.
    page_title: Option<String>,
}

impl RelatedAnimeRelations {
    /// Turns the gathered relations into the one relation shown, keyed by its first page.
    ///
    /// A target held by a visible work takes the type of its graph edge, which weighs both works'
    /// relations. A page no visible work holds has only this work's relations to go by.
    fn into_relation(self) -> (String, VisibleAnimeRelation) {
        let (_, picked_type) = self.picked_relation;
        (
            self.first_page_key,
            VisibleAnimeRelation {
                relation_type: self.pair_edge_type.unwrap_or(picked_type),
                target_page_sources: self.page_sources.into_iter().collect(),
                target_page_title: self.page_title,
                target_anime: self.target_anime,
            },
        )
    }
}

/// Reads a work's related source material with its images and cross-references.
async fn read_related_source_material(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<AnimeSourceMaterialInput>, Error> {
    let material_rows = sqlx::query!(
        r#"
        SELECT relation.relation_type AS "relation_type!: SourceMaterialRelationType",
               material.id, material.title, material.title_english,
               material.title_japanese,
               material.type AS "source_material_type!: SourceMaterialType",
               material.status AS "status: AnimeStatus",
               material.score::float8 AS score, material.chapters, material.volumes,
               coalesce((SELECT array_agg(image.source ORDER BY image.source COLLATE "C")
                         FROM source_material_image image
                         WHERE image.source_material_id = material.id), '{}') AS "images!",
               coalesce((SELECT array_agg(xref.provider ORDER BY xref.provider COLLATE "C")
                         FROM source_material_xref xref
                         WHERE xref.source_material_id = material.id), '{}')
                   AS "xref_providers!: Vec<Provider>",
               coalesce((SELECT array_agg(xref.external_id ORDER BY xref.provider COLLATE "C")
                         FROM source_material_xref xref
                         WHERE xref.source_material_id = material.id), '{}') AS "xref_external_ids!",
               coalesce((SELECT array_agg(xref.source ORDER BY xref.provider COLLATE "C")
                         FROM source_material_xref xref
                         WHERE xref.source_material_id = material.id), '{}') AS "xref_sources!"
        FROM anime_related_source_material relation
        JOIN source_material material ON material.id = relation.source_material_id
        WHERE relation.anime_id = $1
        ORDER BY relation.relation_type COLLATE "C", material.title COLLATE "C", material.id
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("related source material of anime {anime_id}"),
        )
    })?;
    Ok(material_rows
        .into_iter()
        .map(|material_row| AnimeSourceMaterialInput {
            relation_type: material_row.relation_type,
            title: material_row.title,
            title_english: material_row.title_english,
            title_japanese: material_row.title_japanese,
            source_material_type: material_row.source_material_type,
            status: material_row.status,
            score: material_row.score,
            chapters: material_row.chapters,
            volumes: material_row.volumes,
            images: material_row.images,
            xrefs: material_row
                .xref_providers
                .into_iter()
                .zip(material_row.xref_external_ids)
                .zip(material_row.xref_sources)
                .map(|((provider, external_id), url)| SourceMaterialXrefInput {
                    provider,
                    external_id,
                    url,
                    title: None,
                })
                .collect(),
        })
        .collect())
}

/// Reads a work's companies, each once with all of its roles and cross-references.
async fn read_anime_companies(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<AnimeCompanyInput>, Error> {
    let company_rows = sqlx::query!(
        r#"
        SELECT company.name, company.description,
               array_agg(credit.role ORDER BY credit.role COLLATE "C")
                   AS "roles!: Vec<CompanyRole>",
               coalesce((SELECT array_agg(xref.provider ORDER BY xref.provider COLLATE "C")
                         FROM company_xref xref
                         WHERE xref.company_id = company.id), '{}')
                   AS "xref_providers!: Vec<Provider>",
               coalesce((SELECT array_agg(xref.source ORDER BY xref.provider COLLATE "C")
                         FROM company_xref xref
                         WHERE xref.company_id = company.id), '{}') AS "xref_sources!"
        FROM anime_company credit
        JOIN company ON company.id = credit.company_id
        WHERE credit.anime_id = $1
        GROUP BY company.id
        ORDER BY company.name COLLATE "C", company.id
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| Error::from_typed_query(err, format_args!("company of anime {anime_id}")))?;
    Ok(company_rows
        .into_iter()
        .map(|company_row| AnimeCompanyInput {
            name: company_row.name,
            description: company_row.description,
            roles: company_row.roles,
            xrefs: company_row
                .xref_providers
                .into_iter()
                .zip(company_row.xref_sources)
                .map(|(provider, url)| CompanyXrefInput { provider, url })
                .collect(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_episode_range_input_stored_ranges_return_inclusive_episode_numbers() {
        let closed_range = PgRange {
            start: Bound::Included(1),
            end: Bound::Excluded(13),
        };
        let open_range = PgRange {
            start: Bound::Included(14),
            end: Bound::Unbounded,
        };

        assert_eq!(
            build_episode_range_input(&closed_range, "opening song \"Tank!\"")
                .expect("a canonical range decodes"),
            EpisodeRangeInput {
                range_start: 1,
                range_end: Some(12),
            }
        );
        assert_eq!(
            build_episode_range_input(&open_range, "opening song \"Tank!\"")
                .expect("an open range decodes"),
            EpisodeRangeInput {
                range_start: 14,
                range_end: None,
            }
        );
    }

    #[test]
    fn build_episode_range_input_non_canonical_range_returns_corrupt_data_naming_song() {
        let non_canonical_ranges = [
            PgRange {
                start: Bound::Unbounded,
                end: Bound::Excluded(13),
            },
            PgRange {
                start: Bound::Excluded(0),
                end: Bound::Excluded(13),
            },
            PgRange {
                start: Bound::Included(1),
                end: Bound::Included(12),
            },
        ];
        for range in non_canonical_ranges {
            let range_error = build_episode_range_input(&range, "opening song \"Tank!\"")
                .expect_err("a non-canonical range must be refused");
            assert!(range_error.is_corrupt_data());
            let decode_error = range_error.to_string();

            assert!(
                decode_error.contains("opening song \"Tank!\" has stored episode range"),
                "{decode_error}"
            );
            assert!(decode_error.contains("[start,end)"), "{decode_error}");
        }
    }
}
