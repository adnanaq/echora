//! Persistence helpers for opening and ending themes, trailers, external sources,
//! streaming sources, statistics, broadcast schedule, and hiatus history.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;

use chrono::{DateTime, NaiveDate, NaiveTime, Utc};
use echora_domain::{AnimeSeason, Provider};
use sqlx::postgres::types::PgRange;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use crate::anime::MIN_ANIME_YEAR;
use crate::error::{Error, ErrorKind};

/// Episode range (`[range_start, range_end]`) for a theme song.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpisodeRange {
    /// First episode number (`>= 0`).
    pub range_start: i32,
    /// Last episode number (`>= range_start`), or `None` while still in use.
    pub range_end: Option<i32>,
}

/// Opening or ending theme song, stored as one `anime_theme_song` row of its list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeThemeSong {
    /// Song title.
    pub title: String,
    /// Performing artist, if known.
    pub artist: Option<String>,
    /// Episode ranges where this theme song is used.
    pub episode_ranges: Vec<EpisodeRange>,
}

/// Trailer, linked to the work in `anime_trailer` and described once in `trailer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeTrailer {
    /// Trailer video URL.
    pub source: String,
    /// Optional trailer title.
    pub title: Option<String>,
    /// Optional thumbnail image URL.
    pub thumbnail_source: Option<String>,
}

/// External source, linked to the work in `anime_external_source` and described once in
/// `external_source`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeExternalSource {
    /// Destination URL.
    pub source: String,
    /// Canonical platform name from the URL's host.
    pub platform: String,
    /// The provider's own name for the link, kept per work.
    pub label: Option<String>,
    /// BCP 47 code of the linked page's language.
    pub language: Option<String>,
}

/// Streaming source stored in `anime_streaming_source`, with its platform in
/// `external_source`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeStreamingSource {
    /// Streaming platform name.
    pub platform: String,
    /// Watch URL.
    pub source: String,
    /// Region code, if region-specific.
    pub region: Option<String>,
    /// Whether free tier viewing is available.
    pub is_free: Option<bool>,
    /// Whether a paid subscription is required.
    pub is_premium_required: Option<bool>,
    /// Whether a dub is available.
    pub has_dub: Option<bool>,
    /// BCP 47 codes of the subtitle languages.
    pub subtitle_languages: Vec<String>,
}

/// Contextual ranking entry stored in `anime_statistics_contextual_rank`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeContextualRank {
    /// Ranking context description.
    pub context: String,
    /// Positive rank (`> 0`).
    pub rank: i32,
    /// Whether the rank is all-time.
    pub is_all_time: Option<bool>,
    /// Optional format scope.
    pub format: Option<String>,
    /// Season the ranking covers, if it is seasonal.
    pub season: Option<AnimeSeason>,
    /// Optional year (`>= 1900`).
    pub year: Option<i16>,
}

/// Per-provider statistics stored in `anime_statistics`.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimeStatistics {
    /// The provider that reports the statistics.
    pub provider: Provider,
    /// Provider score (`0.0..=10.0`).
    pub score: Option<f64>,
    /// Number of users who scored.
    pub scored_by: Option<i32>,
    /// Number of list members.
    pub members: Option<i32>,
    /// Number of favorites.
    pub favorites: Option<i32>,
    /// Overall rank (`> 0`).
    pub rank: Option<i32>,
    /// Popularity rank (`> 0`).
    pub popularity: Option<i32>,
    /// Contextual ranks reported by this provider.
    pub contextual_ranks: Vec<AnimeContextualRank>,
}

/// Broadcast schedule and premiere timestamps stored in `anime_broadcast`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeBroadcast {
    /// ISO weekday (`1..=7`), if known.
    pub weekday: Option<i16>,
    /// IANA timezone name (for example `"Asia/Tokyo"`).
    pub timezone: Option<String>,
    /// Japanese broadcast time of day.
    pub jp_time: Option<NaiveTime>,
    /// Subtitled release time of day.
    pub sub_time: Option<NaiveTime>,
    /// Dubbed release time of day.
    pub dub_time: Option<NaiveTime>,
    /// Subtitle delay in days.
    pub sub_delay_days: Option<i32>,
    /// Dub delay in days.
    pub dub_delay_days: Option<i32>,
    /// Japanese premiere timestamp.
    pub premiere_jp: Option<DateTime<Utc>>,
    /// Subtitled premiere timestamp.
    pub premiere_sub: Option<DateTime<Utc>>,
    /// Dubbed premiere timestamp.
    pub premiere_dub: Option<DateTime<Utc>>,
    /// Next scheduled episode timestamp.
    pub next_episode_at: Option<DateTime<Utc>>,
    /// Next scheduled episode number (`>= 0`).
    pub next_episode_number: Option<i32>,
}

/// One hiatus of a work, stored as one `anime_hiatus` row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeHiatus {
    /// Reason for the hiatus, if stated.
    pub reason: Option<String>,
    /// Hiatus start date, if known.
    pub hiatus_from: Option<NaiveDate>,
    /// Hiatus end date the provider gave, or `None` when it gave none.
    pub hiatus_until: Option<NaiveDate>,
}

/// Extended work tables (songs, links, streaming, statistics, broadcast, hiatus).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimeScheduleAndStatsInput {
    /// Opening theme songs.
    pub opening_themes: Vec<AnimeThemeSong>,
    /// Ending theme songs.
    pub ending_themes: Vec<AnimeThemeSong>,
    /// Trailers.
    pub trailers: Vec<AnimeTrailer>,
    /// External sources: official sites, social media and wikis.
    pub external_sources: Vec<AnimeExternalSource>,
    /// Streaming sources.
    pub streaming_sources: Vec<AnimeStreamingSource>,
    /// Per-provider statistics and contextual ranks.
    pub statistics: Vec<AnimeStatistics>,
    /// Broadcast slot and premiere dates.
    pub broadcast: Option<AnimeBroadcast>,
    /// Current hiatus, if any.
    pub hiatus: Option<AnimeHiatus>,
}

/// Checks a work's songs, links, streaming, statistics and broadcast before any write.
///
/// # Errors
///
/// Returns an invalid-argument error naming the first field that is out of range or empty.
pub(crate) fn validate_schedule_and_stats(input: &AnimeScheduleAndStatsInput) -> Result<(), Error> {
    validate_theme_songs(ThemeSongKind::Opening, &input.opening_themes)?;
    validate_theme_songs(ThemeSongKind::Ending, &input.ending_themes)?;
    validate_trailers_and_links(
        &input.trailers,
        &input.external_sources,
        &input.streaming_sources,
    )?;
    validate_statistics(&input.statistics)?;
    if let Some(broadcast) = input.broadcast.as_ref() {
        validate_broadcast(broadcast)?;
    }
    Ok(())
}

/// Checks the titles, artists and episode ranges of one of a work's song lists.
///
/// A song is stored once per list under its title and artist, so the merge joins one song's
/// entries into one before saving.
///
/// # Errors
///
/// Returns an invalid-argument error for a blank title, a song listed twice, or an invalid
/// episode range (see [`validate_episode_ranges`]).
fn validate_theme_songs(kind: ThemeSongKind, theme_songs: &[AnimeThemeSong]) -> Result<(), Error> {
    let mut seen_songs = BTreeSet::new();
    for song in theme_songs {
        if song.title.trim().is_empty() {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "{} song {} has title {:?}; expected a non-empty title",
                kind.as_lookup_text(),
                describe_song_artist(song.artist.as_deref()),
                song.title,
            ))));
        }
        if !seen_songs.insert((song.title.as_str(), song.artist.as_deref())) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "{} song {:?} {} is listed more than once; the merge joins one song's entries \
                 into one",
                kind.as_lookup_text(),
                song.title,
                describe_song_artist(song.artist.as_deref()),
            ))));
        }
        validate_episode_ranges(kind, song)?;
    }
    Ok(())
}

/// Names a song's artist for an error message, or says the song has none.
fn describe_song_artist(artist: Option<&str>) -> String {
    artist.map_or_else(
        || "with no artist".to_owned(),
        |artist| format!("by {artist:?}"),
    )
}

/// Checks that a song's episode ranges are in order and apart, as a multirange stores them.
///
/// A multirange joins ranges that touch or overlap, so ranges that do would read back as fewer
/// ranges than were saved. A range is stored with an exclusive end, `range_end + 1`, so the
/// largest `int4` cannot be an end.
///
/// # Errors
///
/// Returns an invalid-argument error for a negative start, an end before its start or at
/// `i32::MAX`, or a range that does not start after the previous range's end plus one.
fn validate_episode_ranges(kind: ThemeSongKind, song: &AnimeThemeSong) -> Result<(), Error> {
    let mut previous_end: Option<Option<i32>> = None;
    for range in &song.episode_ranges {
        let range_text = format!(
            "{} song {:?} range {}-{}",
            kind.as_lookup_text(),
            song.title,
            range.range_start,
            range
                .range_end
                .map_or_else(String::new, |range_end| range_end.to_string()),
        );
        if range.range_start < 0 {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "{range_text} must start at 0 or later"
            ))));
        }
        if let Some(range_end) = range.range_end
            && (range_end < range.range_start || range_end == i32::MAX)
        {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "{range_text} must end at or after its start and before {}",
                i32::MAX
            ))));
        }
        if let Some(previous) = previous_end
            && previous
                .is_none_or(|previous| i64::from(range.range_start) <= i64::from(previous) + 1)
        {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "{range_text} must start after the previous range ends plus one; the merge \
                 sorts a song's ranges and joins the ones that touch"
            ))));
        }
        previous_end = Some(range.range_end);
    }
    Ok(())
}

/// Checks trailer, external source and streaming source URLs, platforms and languages.
///
/// # Errors
///
/// Returns an invalid-argument error for a blank URL or platform, a blank language code, or
/// one URL given two different platforms.
fn validate_trailers_and_links(
    trailers: &[AnimeTrailer],
    external_sources: &[AnimeExternalSource],
    streaming_sources: &[AnimeStreamingSource],
) -> Result<(), Error> {
    if trailers
        .iter()
        .any(|trailer| trailer.source.trim().is_empty())
    {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "trailer source must be non-empty".to_owned(),
        )));
    }
    for link in external_sources {
        if link.source.trim().is_empty() || link.platform.trim().is_empty() {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "external source url and platform must be non-empty".to_owned(),
            )));
        }
        if link
            .language
            .as_deref()
            .is_some_and(|language| language.trim().is_empty())
        {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "external source language must be non-empty when set".to_owned(),
            )));
        }
    }
    for entry in streaming_sources {
        if entry.source.trim().is_empty() || entry.platform.trim().is_empty() {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "streaming source url and platform must be non-empty".to_owned(),
            )));
        }
        if entry
            .subtitle_languages
            .iter()
            .any(|language| language.trim().is_empty())
        {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "streaming subtitle_languages must be non-empty".to_owned(),
            )));
        }
    }
    let mut platform_by_source: BTreeMap<&str, &str> = BTreeMap::new();
    let all_sources = external_sources
        .iter()
        .map(|link| (link.source.as_str(), link.platform.as_str()))
        .chain(
            streaming_sources
                .iter()
                .map(|entry| (entry.source.as_str(), entry.platform.as_str())),
        );
    for (source, platform) in all_sources {
        if let Some(known_platform) = platform_by_source.insert(source, platform)
            && known_platform != platform
        {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "external source {source:?} is given two platforms, {known_platform:?} and {platform:?}"
            ))));
        }
    }
    Ok(())
}

/// Checks each provider's scores, counts and ranks.
///
/// # Errors
///
/// Returns an invalid-argument error for a score outside 0 to 10, a negative count, a rank or
/// popularity below 1, or an invalid contextual rank (see [`validate_contextual_ranks`]).
fn validate_statistics(statistics: &[AnimeStatistics]) -> Result<(), Error> {
    for stats in statistics {
        if let Some(score) = stats.score
            && (!(0.0..=10.0).contains(&score) || score.is_nan())
        {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "statistics score must be between 0 and 10".to_owned(),
            )));
        }
        if [stats.scored_by, stats.members, stats.favorites]
            .into_iter()
            .flatten()
            .any(|count| count < 0)
        {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "statistics counts must be >= 0".to_owned(),
            )));
        }
        if [stats.rank, stats.popularity]
            .into_iter()
            .flatten()
            .any(|rank| rank <= 0)
        {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "statistics rank and popularity must be > 0".to_owned(),
            )));
        }
        validate_contextual_ranks(stats)?;
    }
    Ok(())
}

/// Checks one provider's contextual ranks.
///
/// A ranking is identified by its context, format, year and season together, matching the
/// table's unique key, since a provider can give one context for a year and again for a season.
///
/// # Errors
///
/// Returns an invalid-argument error for a contextual rank with no context, a rank below 1 or
/// a year too early, or for two ranks with the same context, format, year and season.
fn validate_contextual_ranks(stats: &AnimeStatistics) -> Result<(), Error> {
    let mut seen_rankings = BTreeSet::new();
    for contextual in &stats.contextual_ranks {
        if contextual.context.trim().is_empty() || contextual.rank <= 0 {
            return Err(Error::new(ErrorKind::InvalidArgument(
                "contextual rank requires non-empty context and rank > 0".to_owned(),
            )));
        }
        if let Some(year) = contextual.year
            && year < MIN_ANIME_YEAR
        {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "contextual rank year {year} must be >= {MIN_ANIME_YEAR}"
            ))));
        }
        let ranking_key = (
            contextual.context.as_str(),
            contextual.format.as_deref(),
            contextual.year,
            contextual.season,
        );
        if !seen_rankings.insert(ranking_key) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "{provider} gives contextual rank {context:?} with format {format}, year {year} \
                 and season {season} more than once; each must differ in context, format, year \
                 or season",
                provider = stats.provider,
                context = contextual.context,
                format = contextual.format.as_deref().unwrap_or("none"),
                year = contextual
                    .year
                    .map_or_else(|| "none".to_owned(), |year| year.to_string()),
                season = contextual.season.map_or("none", AnimeSeason::as_str),
            ))));
        }
    }
    Ok(())
}

/// Checks the broadcast weekday and next episode number.
///
/// # Errors
///
/// Returns an invalid-argument error for a weekday outside 1 to 7 or a negative episode number.
fn validate_broadcast(broadcast: &AnimeBroadcast) -> Result<(), Error> {
    if let Some(weekday) = broadcast.weekday
        && !(1..=7).contains(&weekday)
    {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "broadcast weekday must be between 1 and 7".to_owned(),
        )));
    }
    if let Some(next_episode) = broadcast.next_episode_number
        && next_episode < 0
    {
        return Err(Error::new(ErrorKind::InvalidArgument(
            "broadcast next_episode_number must be >= 0".to_owned(),
        )));
    }
    Ok(())
}

/// Adds or updates the shared rows a work's links, streaming and trailers use.
///
/// External sources come first, then trailers, each in sorted key order. The save calls
/// this before it locks the work's row, so two saves at once take every lock in the same
/// order and cannot deadlock.
///
/// # Errors
///
/// Returns a database error when an upsert fails.
pub(crate) async fn upsert_shared_schedule_rows(
    tx: &mut Transaction<'_, Postgres>,
    input: &AnimeScheduleAndStatsInput,
) -> Result<(), Error> {
    upsert_external_sources(
        tx,
        collect_external_source_details(&input.external_sources, &input.streaming_sources),
    )
    .await?;
    upsert_trailers(tx, &input.trailers).await
}

/// Syncs a work's songs, trailers, links, streaming, statistics, broadcast and hiatus in place.
///
/// The save has already added every shared row these reference, with
/// [`upsert_shared_schedule_rows`].
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn sync_schedule_and_stats(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    input: &AnimeScheduleAndStatsInput,
) -> Result<(), Error> {
    sync_theme_songs(tx, anime_id, input).await?;
    sync_anime_trailers(tx, anime_id, &input.trailers).await?;
    sync_anime_external_sources(tx, anime_id, &input.external_sources).await?;
    sync_anime_streaming_sources(tx, anime_id, &input.streaming_sources).await?;
    sync_statistics(tx, anime_id, &input.statistics).await?;
    upsert_or_delete_broadcast(tx, anime_id, input.broadcast.as_ref()).await?;
    sync_hiatus(tx, anime_id, input.hiatus.as_ref()).await?;
    Ok(())
}

/// Which of a work's two theme song lists a song belongs to, stored as `theme_song_kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThemeSongKind {
    /// `Anime.opening_themes`.
    Opening,
    /// `Anime.ending_themes`.
    Ending,
}

impl ThemeSongKind {
    /// Returns the `theme_song_kind` value the database stores for this list.
    pub(crate) const fn as_lookup_text(self) -> &'static str {
        match self {
            Self::Opening => "opening",
            Self::Ending => "ending",
        }
    }

    /// Finds the list the database stores as `lookup_text`.
    pub(crate) fn find_by_lookup_text(lookup_text: &str) -> Option<Self> {
        [Self::Opening, Self::Ending]
            .into_iter()
            .find(|kind| kind.as_lookup_text() == lookup_text)
    }
}

/// Converts one episode range into the `int4range` it is stored as.
///
/// The end is stored exclusive, `range_end + 1`, the canonical form PostgreSQL gives a
/// discrete range, and a range still in use has no upper bound.
fn build_stored_episode_range(range: &EpisodeRange) -> PgRange<i32> {
    PgRange {
        start: Bound::Included(range.range_start),
        end: range
            .range_end
            .map_or(Bound::Unbounded, |range_end| Bound::Excluded(range_end + 1)),
    }
}

/// Syncs a work's opening and ending songs in place.
///
/// One statement deletes the songs no longer listed, inserts new songs and updates a listed
/// song's episodes only when they differ, so an unchanged song keeps its row. A song is keyed
/// by its list, title and artist, and its ranges become one multirange with `range_agg`.
/// Validation has already refused a song listed twice and ranges that touch.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_theme_songs(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    input: &AnimeScheduleAndStatsInput,
) -> Result<(), Error> {
    let listed_songs: Vec<(ThemeSongKind, &AnimeThemeSong)> = input
        .opening_themes
        .iter()
        .map(|song| (ThemeSongKind::Opening, song))
        .chain(
            input
                .ending_themes
                .iter()
                .map(|song| (ThemeSongKind::Ending, song)),
        )
        .collect();
    let song_kinds: Vec<&str> = listed_songs
        .iter()
        .map(|(kind, _)| kind.as_lookup_text())
        .collect();
    let titles: Vec<&str> = listed_songs
        .iter()
        .map(|(_, song)| song.title.as_str())
        .collect();
    let artists: Vec<Option<&str>> = listed_songs
        .iter()
        .map(|(_, song)| song.artist.as_deref())
        .collect();
    let (range_song_numbers, episode_ranges): (Vec<i64>, Vec<PgRange<i32>>) = listed_songs
        .iter()
        .zip(1_i64..)
        .flat_map(|((_, song), song_number)| {
            song.episode_ranges
                .iter()
                .map(move |range| (song_number, build_stored_episode_range(range)))
        })
        .unzip();

    sqlx::query!(
        r#"WITH listed AS (
               SELECT song.song_kind, song.title, song.artist, song.song_number
               FROM UNNEST($2::text[], $3::text[], $4::text[])
                    WITH ORDINALITY AS song(song_kind, title, artist, song_number)
           ),
           listed_episodes AS (
               SELECT episode.song_number, range_agg(episode.episode_range) AS episodes
               FROM UNNEST($5::int8[], $6::int4range[]) AS episode(song_number, episode_range)
               GROUP BY episode.song_number
           ),
           removed AS (
               DELETE FROM anime_theme_song stored
               WHERE stored.anime_id = $1
                 AND NOT EXISTS (
                     SELECT 1 FROM listed
                     WHERE listed.song_kind = stored.song_kind
                       AND listed.title = stored.title
                       AND listed.artist IS NOT DISTINCT FROM stored.artist
                 )
           )
           INSERT INTO anime_theme_song AS stored (anime_id, song_kind, title, artist, episodes)
           SELECT $1, listed.song_kind, listed.title, listed.artist,
                  coalesce(listed_episodes.episodes, '{}')
           FROM listed
           LEFT JOIN listed_episodes USING (song_number)
           ON CONFLICT (anime_id, song_kind, title, artist) DO UPDATE
             SET episodes = excluded.episodes
             WHERE stored.episodes IS DISTINCT FROM excluded.episodes"#,
        anime_id,
        &song_kinds as &[&str],
        &titles as &[&str],
        &artists as &[Option<&str>],
        &range_song_numbers,
        &episode_ranges as &[PgRange<i32>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Collects each URL of a work's links and streaming pages with its platform and language.
///
/// A link's platform and language win over a streaming entry for the same URL, since a
/// link names the page's language.
fn collect_external_source_details<'input>(
    external_sources: &'input [AnimeExternalSource],
    streaming_sources: &'input [AnimeStreamingSource],
) -> BTreeMap<&'input str, (&'input str, Option<&'input str>)> {
    let mut url_details: BTreeMap<&str, (&str, Option<&str>)> = streaming_sources
        .iter()
        .map(|entry| (entry.source.as_str(), (entry.platform.as_str(), None)))
        .collect();
    for link in external_sources {
        url_details.insert(
            link.source.as_str(),
            (link.platform.as_str(), link.language.as_deref()),
        );
    }
    url_details
}

/// Adds or updates shared `external_source` rows, one per URL with its platform and language.
///
/// A URL's platform and language describe the URL, so they are stored once. A stored
/// language is kept when a later save brings none, and a stored row is rewritten only when a
/// value actually differs. The map's sorted keys make two saves lock the rows in one order.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn upsert_external_sources(
    tx: &mut Transaction<'_, Postgres>,
    url_details: BTreeMap<&str, (&str, Option<&str>)>,
) -> Result<(), Error> {
    if url_details.is_empty() {
        return Ok(());
    }

    let mut sources = Vec::with_capacity(url_details.len());
    let mut platforms = Vec::with_capacity(url_details.len());
    let mut languages = Vec::with_capacity(url_details.len());
    for (source, (platform, language)) in url_details {
        sources.push(source.to_owned());
        platforms.push(platform.to_owned());
        languages.push(language.map(str::to_owned));
    }
    sqlx::query!(
        "INSERT INTO external_source (source, platform, language)
         SELECT source, platform, language
         FROM UNNEST($1::text[], $2::text[], $3::text[]) AS entry(source, platform, language)
         ON CONFLICT (source) DO UPDATE
           SET platform = EXCLUDED.platform,
               language = coalesce(EXCLUDED.language, external_source.language)
         WHERE external_source.platform IS DISTINCT FROM EXCLUDED.platform
            OR (EXCLUDED.language IS NOT NULL
                AND external_source.language IS DISTINCT FROM EXCLUDED.language)",
        &sources,
        &platforms,
        &languages as &[Option<String>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Adds or updates the shared `trailer` rows of a work's trailers.
///
/// A trailer's title and thumbnail describe the video, so they are stored once. A value a
/// later save leaves out is kept, and a stored row is rewritten only when a value differs.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn upsert_trailers(
    tx: &mut Transaction<'_, Postgres>,
    trailers: &[AnimeTrailer],
) -> Result<(), Error> {
    let deduplicated_trailers: BTreeMap<&str, &AnimeTrailer> = trailers
        .iter()
        .map(|trailer| (trailer.source.as_str(), trailer))
        .collect();
    if deduplicated_trailers.is_empty() {
        return Ok(());
    }

    let sources: Vec<String> = deduplicated_trailers
        .keys()
        .copied()
        .map(str::to_owned)
        .collect();
    let titles: Vec<Option<String>> = deduplicated_trailers
        .values()
        .map(|trailer| trailer.title.clone())
        .collect();
    let thumbnail_sources: Vec<Option<String>> = deduplicated_trailers
        .values()
        .map(|trailer| trailer.thumbnail_source.clone())
        .collect();
    sqlx::query!(
        "INSERT INTO trailer (source, title, thumbnail_source)
         SELECT source, title, thumbnail_source
         FROM UNNEST($1::text[], $2::text[], $3::text[]) AS entry(source, title, thumbnail_source)
         ON CONFLICT (source) DO UPDATE
           SET title = coalesce(EXCLUDED.title, trailer.title),
               thumbnail_source = coalesce(EXCLUDED.thumbnail_source, trailer.thumbnail_source)
         WHERE (EXCLUDED.title IS NOT NULL AND trailer.title IS DISTINCT FROM EXCLUDED.title)
            OR (EXCLUDED.thumbnail_source IS NOT NULL
                AND trailer.thumbnail_source IS DISTINCT FROM EXCLUDED.thumbnail_source)",
        &sources,
        &titles as &[Option<String>],
        &thumbnail_sources as &[Option<String>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs the trailers a work lists in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_trailers(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    trailers: &[AnimeTrailer],
) -> Result<(), Error> {
    let sources: Vec<&str> = trailers
        .iter()
        .map(|trailer| trailer.source.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_trailer WHERE anime_id = $1 AND source <> ALL($2::text[])
         )
         INSERT INTO anime_trailer (anime_id, source)
         SELECT $1, source FROM UNNEST($2::text[]) AS entry(source)
         ON CONFLICT DO NOTHING",
        anime_id,
        &sources as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs the external sources a work lists in place, with the provider's label for each.
///
/// A label changes only on the row whose label differs.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_external_sources(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    external_sources: &[AnimeExternalSource],
) -> Result<(), Error> {
    let labels_by_source: BTreeMap<&str, Option<&str>> = external_sources
        .iter()
        .map(|link| (link.source.as_str(), link.label.as_deref()))
        .collect();
    let sources: Vec<&str> = labels_by_source.keys().copied().collect();
    let labels: Vec<Option<&str>> = labels_by_source.values().copied().collect();
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_external_source
             WHERE anime_id = $1 AND source <> ALL($2::text[])
         )
         INSERT INTO anime_external_source AS stored (anime_id, source, label)
         SELECT $1, source, label FROM UNNEST($2::text[], $3::text[]) AS entry(source, label)
         ON CONFLICT (anime_id, source) DO UPDATE SET label = excluded.label
           WHERE stored.label IS DISTINCT FROM excluded.label",
        anime_id,
        &sources as &[&str],
        &labels as &[Option<&str>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's streaming sources and their subtitle languages in place.
///
/// A streaming source is its URL and region, `NULLS NOT DISTINCT`, so a source keeps its row and
/// ID while it stays listed. The first statement syncs the sources and updates their flags only
/// when they differ; the second syncs every subtitle language of the work's sources at once,
/// joined to its source by URL and region. A dropped source takes its languages with it by
/// cascade.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn sync_anime_streaming_sources(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    streaming_sources: &[AnimeStreamingSource],
) -> Result<(), Error> {
    let streaming_by_key: BTreeMap<(&str, Option<&str>), &AnimeStreamingSource> = streaming_sources
        .iter()
        .map(|entry| ((entry.source.as_str(), entry.region.as_deref()), entry))
        .collect();
    let sources: Vec<&str> = streaming_by_key.keys().map(|(source, _)| *source).collect();
    let regions: Vec<Option<&str>> = streaming_by_key.keys().map(|(_, region)| *region).collect();
    let free_flags: Vec<Option<bool>> = streaming_by_key
        .values()
        .map(|entry| entry.is_free)
        .collect();
    let premium_flags: Vec<Option<bool>> = streaming_by_key
        .values()
        .map(|entry| entry.is_premium_required)
        .collect();
    let dub_flags: Vec<Option<bool>> = streaming_by_key
        .values()
        .map(|entry| entry.has_dub)
        .collect();
    sqlx::query!(
        "WITH listed AS (
             SELECT * FROM UNNEST($2::text[], $3::text[], $4::bool[], $5::bool[], $6::bool[])
               AS entry(source, region, is_free, is_premium_required, has_dub)
         ),
         removed AS (
             DELETE FROM anime_streaming_source stored
             WHERE stored.anime_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.source = stored.source
                     AND listed.region IS NOT DISTINCT FROM stored.region
               )
         )
         INSERT INTO anime_streaming_source AS stored (
             anime_id, source, region, is_free, is_premium_required, has_dub
         )
         SELECT $1, source, region, is_free, is_premium_required, has_dub FROM listed
         ON CONFLICT (anime_id, source, region) DO UPDATE
           SET is_free = excluded.is_free,
               is_premium_required = excluded.is_premium_required,
               has_dub = excluded.has_dub
           WHERE (stored.is_free, stored.is_premium_required, stored.has_dub)
                 IS DISTINCT FROM (excluded.is_free, excluded.is_premium_required, excluded.has_dub)",
        anime_id,
        &sources as &[&str],
        &regions as &[Option<&str>],
        &free_flags as &[Option<bool>],
        &premium_flags as &[Option<bool>],
        &dub_flags as &[Option<bool>],
    )
    .execute(&mut **tx)
    .await?;

    let (language_keys, languages): (Vec<(&str, Option<&str>)>, Vec<&str>) = streaming_by_key
        .iter()
        .flat_map(|(streaming_key, entry)| {
            entry
                .subtitle_languages
                .iter()
                .map(String::as_str)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(move |language| (*streaming_key, language))
        })
        .unzip();
    let (language_sources, language_regions): (Vec<&str>, Vec<Option<&str>>) =
        language_keys.into_iter().unzip();
    sqlx::query!(
        "WITH listed AS (
             SELECT streaming.id AS streaming_source_id, entry.language
             FROM UNNEST($2::text[], $3::text[], $4::text[]) AS entry(source, region, language)
             JOIN anime_streaming_source streaming
               ON streaming.anime_id = $1
              AND streaming.source = entry.source
              AND streaming.region IS NOT DISTINCT FROM entry.region
         ),
         removed AS (
             DELETE FROM anime_streaming_source_subtitle_language stored
             USING anime_streaming_source streaming
             WHERE streaming.id = stored.streaming_source_id
               AND streaming.anime_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.streaming_source_id = stored.streaming_source_id
                     AND listed.language = stored.language
               )
         )
         INSERT INTO anime_streaming_source_subtitle_language (streaming_source_id, language)
         SELECT streaming_source_id, language FROM listed
         ON CONFLICT DO NOTHING",
        anime_id,
        &language_sources as &[&str],
        &language_regions as &[Option<&str>],
        &languages as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Column buffers for a batched `anime_statistics` sync.
#[derive(Default)]
struct StatisticsColumns<'input> {
    providers: Vec<&'input str>,
    scores: Vec<Option<f64>>,
    scored_by_counts: Vec<Option<i32>>,
    member_counts: Vec<Option<i32>>,
    favorite_counts: Vec<Option<i32>>,
    ranks: Vec<Option<i32>>,
    popularity_ranks: Vec<Option<i32>>,
}

impl<'input> StatisticsColumns<'input> {
    fn push_statistics(&mut self, stats: &'input AnimeStatistics) {
        self.providers.push(stats.provider.as_str());
        self.scores.push(stats.score);
        self.scored_by_counts.push(stats.scored_by);
        self.member_counts.push(stats.members);
        self.favorite_counts.push(stats.favorites);
        self.ranks.push(stats.rank);
        self.popularity_ranks.push(stats.popularity);
    }
}

/// Column buffers for a batched `anime_statistics_contextual_rank` sync.
#[derive(Default)]
struct ContextualRankColumns<'input> {
    providers: Vec<&'input str>,
    contexts: Vec<&'input str>,
    ranks: Vec<i32>,
    all_time_flags: Vec<Option<bool>>,
    formats: Vec<Option<&'input str>>,
    seasons: Vec<Option<&'input str>>,
    years: Vec<Option<i16>>,
}

impl<'input> ContextualRankColumns<'input> {
    fn push_contextual_rank(&mut self, provider: Provider, rank: &'input AnimeContextualRank) {
        self.providers.push(provider.as_str());
        self.contexts.push(&rank.context);
        self.ranks.push(rank.rank);
        self.all_time_flags.push(rank.is_all_time);
        self.formats.push(rank.format.as_deref());
        self.seasons.push(rank.season.map(AnimeSeason::as_str));
        self.years.push(rank.year);
    }
}

/// Syncs each provider's statistics for a work in place, with their contextual ranks.
///
/// The first statement deletes the providers the merge no longer lists, whose ranks go with
/// them by cascade, inserts new providers and updates a provider's numbers only when one
/// differs. The second syncs every provider's ranks at once (see [`sync_contextual_ranks`]).
///
/// The first statement also adds a `provider_page_statistics_history` row for each provider whose
/// numbers it changed, under the work's source page of that provider and the page's fetch time:
///
/// - A new provider with no numbers, only contextual ranks, adds none.
/// - A provider the merge no longer lists adds a row with every number empty.
/// - A dead or never fetched page adds none, since no fetch of it reported the change.
/// - A fetch that already has a row keeps it.
///
/// # Errors
///
/// Returns a database error when a statement fails.
async fn sync_statistics(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    statistics: &[AnimeStatistics],
) -> Result<(), Error> {
    let statistics_by_provider: BTreeMap<&str, &AnimeStatistics> = statistics
        .iter()
        .map(|stats| (stats.provider.as_str(), stats))
        .collect();
    let mut columns = StatisticsColumns::default();
    for stats in statistics_by_provider.values() {
        columns.push_statistics(stats);
    }
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_statistics WHERE anime_id = $1 AND provider <> ALL($2::text[])
             RETURNING provider
         ),
         written AS (
             INSERT INTO anime_statistics AS stored (
                 anime_id, provider, score, scored_by, members, favorites, rank, popularity
             )
             SELECT $1, provider, ROUND(score::numeric, 2), scored_by, members, favorites, rank,
                    popularity
             FROM UNNEST($2::text[], $3::float8[], $4::int4[], $5::int4[], $6::int4[], $7::int4[],
                         $8::int4[])
               AS entry(provider, score, scored_by, members, favorites, rank, popularity)
             ON CONFLICT (anime_id, provider) DO UPDATE
               SET score = excluded.score,
                   scored_by = excluded.scored_by,
                   members = excluded.members,
                   favorites = excluded.favorites,
                   rank = excluded.rank,
                   popularity = excluded.popularity
               WHERE (stored.score, stored.scored_by, stored.members, stored.favorites,
                      stored.rank, stored.popularity)
                     IS DISTINCT FROM (excluded.score, excluded.scored_by, excluded.members,
                                       excluded.favorites, excluded.rank, excluded.popularity)
             RETURNING new.provider, new.score, new.scored_by, new.members, new.favorites,
                       new.rank, new.popularity, old.provider IS NULL AS is_new_provider
         ),
         changed AS (
             SELECT provider, score, scored_by, members, favorites, rank, popularity
             FROM written
             WHERE NOT is_new_provider
                OR num_nonnulls(score, scored_by, members, favorites, rank, popularity) > 0
             UNION ALL
             SELECT provider, NULL, NULL, NULL, NULL, NULL, NULL FROM removed
         )
         INSERT INTO provider_page_statistics_history (
             provider, entity_type, address, fetched_at, score, scored_by, members, favorites,
             rank, popularity
         )
         SELECT page.provider, page.entity_type, page.address, page.fetched_at, changed.score,
                changed.scored_by, changed.members, changed.favorites, changed.rank,
                changed.popularity
         FROM changed
         JOIN anime_source link ON link.anime_id = $1 AND link.provider = changed.provider
         JOIN provider_page page
           ON page.provider = link.provider
          AND page.entity_type = link.entity_type
          AND page.address = link.address
         WHERE page.fetched_at IS NOT NULL AND NOT page.is_dead
         ON CONFLICT (provider, entity_type, address, fetched_at) DO NOTHING",
        anime_id,
        &columns.providers as &[&str],
        &columns.scores as &[Option<f64>],
        &columns.scored_by_counts as &[Option<i32>],
        &columns.member_counts as &[Option<i32>],
        &columns.favorite_counts as &[Option<i32>],
        &columns.ranks as &[Option<i32>],
        &columns.popularity_ranks as &[Option<i32>],
    )
    .execute(&mut **tx)
    .await?;

    sync_contextual_ranks(tx, anime_id, statistics_by_provider.into_values()).await
}

/// Syncs every provider's contextual ranks for a work in place.
///
/// A rank is keyed by its provider, context, format, year and season, `NULLS NOT DISTINCT`, so
/// one statement deletes the ranks the merge no longer lists, inserts new ones and updates a
/// rank's position or all-time flag only when it differs. Validation has already refused two
/// ranks with the same key.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_contextual_ranks<'input>(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    statistics: impl Iterator<Item = &'input AnimeStatistics>,
) -> Result<(), Error> {
    let mut columns = ContextualRankColumns::default();
    for stats in statistics {
        for rank in &stats.contextual_ranks {
            columns.push_contextual_rank(stats.provider, rank);
        }
    }
    sqlx::query!(
        "WITH listed AS (
             SELECT * FROM UNNEST($2::text[], $3::text[], $4::int4[], $5::bool[], $6::text[],
                                  $7::text[], $8::int2[])
               AS entry(provider, context, rank, is_all_time, format, season, year)
         ),
         removed AS (
             DELETE FROM anime_statistics_contextual_rank stored
             WHERE stored.anime_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.provider = stored.provider
                     AND listed.context = stored.context
                     AND listed.format IS NOT DISTINCT FROM stored.format
                     AND listed.year IS NOT DISTINCT FROM stored.year
                     AND listed.season IS NOT DISTINCT FROM stored.season
               )
         )
         INSERT INTO anime_statistics_contextual_rank AS stored (
             anime_id, provider, context, rank, is_all_time, format, season, year
         )
         SELECT $1, provider, context, rank, is_all_time, format, season, year FROM listed
         ON CONFLICT (anime_id, provider, context, format, year, season) DO UPDATE
           SET rank = excluded.rank, is_all_time = excluded.is_all_time
           WHERE (stored.rank, stored.is_all_time)
                 IS DISTINCT FROM (excluded.rank, excluded.is_all_time)",
        anime_id,
        &columns.providers as &[&str],
        &columns.contexts as &[&str],
        &columns.ranks,
        &columns.all_time_flags as &[Option<bool>],
        &columns.formats as &[Option<&str>],
        &columns.seasons as &[Option<&str>],
        &columns.years as &[Option<i16>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Stores a work's broadcast slot, or deletes it when the merge has none.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn upsert_or_delete_broadcast(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    broadcast: Option<&AnimeBroadcast>,
) -> Result<(), Error> {
    let Some(broadcast_row) = broadcast else {
        sqlx::query!("DELETE FROM anime_broadcast WHERE anime_id = $1", anime_id)
            .execute(&mut **tx)
            .await?;
        return Ok(());
    };

    sqlx::query!(
        "INSERT INTO anime_broadcast (
             anime_id, weekday, timezone, jp_time, sub_time, dub_time,
             sub_delay_days, dub_delay_days, premiere_jp, premiere_sub, premiere_dub,
             next_episode_at, next_episode_number
         )
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
         ON CONFLICT (anime_id) DO UPDATE SET
             weekday = EXCLUDED.weekday,
             timezone = EXCLUDED.timezone,
             jp_time = EXCLUDED.jp_time,
             sub_time = EXCLUDED.sub_time,
             dub_time = EXCLUDED.dub_time,
             sub_delay_days = EXCLUDED.sub_delay_days,
             dub_delay_days = EXCLUDED.dub_delay_days,
             premiere_jp = EXCLUDED.premiere_jp,
             premiere_sub = EXCLUDED.premiere_sub,
             premiere_dub = EXCLUDED.premiere_dub,
             next_episode_at = EXCLUDED.next_episode_at,
             next_episode_number = EXCLUDED.next_episode_number
         WHERE (anime_broadcast.weekday, anime_broadcast.timezone, anime_broadcast.jp_time,
                anime_broadcast.sub_time, anime_broadcast.dub_time,
                anime_broadcast.sub_delay_days, anime_broadcast.dub_delay_days,
                anime_broadcast.premiere_jp, anime_broadcast.premiere_sub,
                anime_broadcast.premiere_dub, anime_broadcast.next_episode_at,
                anime_broadcast.next_episode_number)
               IS DISTINCT FROM
               (EXCLUDED.weekday, EXCLUDED.timezone, EXCLUDED.jp_time, EXCLUDED.sub_time,
                EXCLUDED.dub_time, EXCLUDED.sub_delay_days, EXCLUDED.dub_delay_days,
                EXCLUDED.premiere_jp, EXCLUDED.premiere_sub, EXCLUDED.premiere_dub,
                EXCLUDED.next_episode_at, EXCLUDED.next_episode_number)",
        anime_id,
        broadcast_row.weekday,
        broadcast_row.timezone,
        broadcast_row.jp_time,
        broadcast_row.sub_time,
        broadcast_row.dub_time,
        broadcast_row.sub_delay_days,
        broadcast_row.dub_delay_days,
        broadcast_row.premiere_jp,
        broadcast_row.premiere_sub,
        broadcast_row.premiere_dub,
        broadcast_row.next_episode_at,
        broadcast_row.next_episode_number,
    )
    .execute(&mut **tx)
    .await?;

    Ok(())
}

/// Stores a work's current hiatus, and ends the stored one when it was removed or replaced.
///
/// A work has one row per hiatus, told apart by its start date:
///
/// - The same start date updates the current row.
/// - A different start date ends the current row and adds one.
/// - No hiatus ends the current row.
/// - The start date of an ended hiatus makes that row current again.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn sync_hiatus(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    hiatus: Option<&AnimeHiatus>,
) -> Result<(), Error> {
    sqlx::query!(
        "UPDATE anime_hiatus
         SET ended_at = now()
         WHERE anime_id = $1
           AND ended_at IS NULL
           AND ($2 OR hiatus_from IS DISTINCT FROM $3)",
        anime_id,
        hiatus.is_none(),
        hiatus.and_then(|current_hiatus| current_hiatus.hiatus_from),
    )
    .execute(&mut **tx)
    .await?;

    let Some(current_hiatus) = hiatus else {
        return Ok(());
    };
    sqlx::query!(
        "INSERT INTO anime_hiatus AS stored (anime_id, reason, hiatus_from, hiatus_until)
         VALUES ($1, $2, $3, $4)
         ON CONFLICT (anime_id, hiatus_from) DO UPDATE SET
             reason = excluded.reason,
             hiatus_until = excluded.hiatus_until,
             ended_at = NULL
         WHERE stored.ended_at IS NOT NULL
            OR (stored.reason, stored.hiatus_until)
               IS DISTINCT FROM (excluded.reason, excluded.hiatus_until)",
        anime_id,
        current_hiatus.reason,
        current_hiatus.hiatus_from,
        current_hiatus.hiatus_until,
    )
    .execute(&mut **tx)
    .await?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_valid_schedule_and_stats() -> AnimeScheduleAndStatsInput {
        AnimeScheduleAndStatsInput {
            opening_themes: vec![AnimeThemeSong {
                title: "Opening".to_owned(),
                artist: None,
                episode_ranges: vec![EpisodeRange {
                    range_start: 1,
                    range_end: Some(12),
                }],
            }],
            ending_themes: Vec::new(),
            trailers: vec![AnimeTrailer {
                source: "https://example.com/trailer".to_owned(),
                title: None,
                thumbnail_source: None,
            }],
            external_sources: vec![AnimeExternalSource {
                source: "https://example.com".to_owned(),
                platform: "Official".to_owned(),
                label: None,
                language: Some("ja".to_owned()),
            }],
            streaming_sources: vec![AnimeStreamingSource {
                platform: "Crunchyroll".to_owned(),
                source: "https://example.com/watch".to_owned(),
                region: None,
                is_free: None,
                is_premium_required: None,
                has_dub: None,
                subtitle_languages: vec!["en".to_owned()],
            }],
            statistics: vec![AnimeStatistics {
                provider: Provider::Mal,
                score: Some(8.5),
                scored_by: Some(10),
                members: Some(20),
                favorites: Some(3),
                rank: Some(1),
                popularity: Some(2),
                contextual_ranks: vec![AnimeContextualRank {
                    context: "highest rated all time".to_owned(),
                    rank: 1,
                    is_all_time: Some(true),
                    format: None,
                    season: None,
                    year: Some(2004),
                }],
            }],
            broadcast: Some(AnimeBroadcast {
                weekday: Some(7),
                timezone: None,
                jp_time: None,
                sub_time: None,
                dub_time: None,
                sub_delay_days: None,
                dub_delay_days: None,
                premiere_jp: None,
                premiere_sub: None,
                premiere_dub: None,
                next_episode_at: None,
                next_episode_number: Some(5),
            }),
            hiatus: None,
        }
    }

    #[test]
    fn validate_schedule_and_stats_broken_rule_returns_invalid_argument() {
        let valid_schedule = build_valid_schedule_and_stats();
        assert!(validate_schedule_and_stats(&valid_schedule).is_ok());

        let ranking_differences: Vec<fn(&mut AnimeContextualRank)> = vec![
            |rank| rank.season = Some(AnimeSeason::Fall),
            |rank| rank.format = Some("TV".to_owned()),
            |rank| rank.year = Some(2005),
        ];
        for change_ranking in ranking_differences {
            let mut two_rankings = valid_schedule.clone();
            let mut second_ranking = two_rankings.statistics[0].contextual_ranks[0].clone();
            change_ranking(&mut second_ranking);
            two_rankings.statistics[0]
                .contextual_ranks
                .push(second_ranking);
            assert!(validate_schedule_and_stats(&two_rankings).is_ok());
        }

        let breaking_changes: Vec<fn(&mut AnimeScheduleAndStatsInput)> = vec![
            |input| input.trailers[0].source = String::new(),
            |input| input.external_sources[0].source = " ".to_owned(),
            |input| input.external_sources[0].platform = String::new(),
            |input| input.external_sources[0].language = Some(" ".to_owned()),
            |input| input.streaming_sources[0].source = String::new(),
            |input| input.streaming_sources[0].platform = " ".to_owned(),
            |input| input.streaming_sources[0].subtitle_languages = vec![String::new()],
            |input| input.streaming_sources[0].source = input.external_sources[0].source.clone(),
            |input| input.statistics[0].score = Some(11.0),
            |input| input.statistics[0].score = Some(f64::NAN),
            |input| input.statistics[0].members = Some(-1),
            |input| input.statistics[0].rank = Some(0),
            |input| input.statistics[0].popularity = Some(-3),
            |input| input.statistics[0].contextual_ranks[0].context = " ".to_owned(),
            |input| input.statistics[0].contextual_ranks[0].rank = 0,
            |input| input.statistics[0].contextual_ranks[0].year = Some(1800),
            |input| {
                input.broadcast.as_mut().expect("valid broadcast").weekday = Some(8);
            },
            |input| {
                input
                    .broadcast
                    .as_mut()
                    .expect("valid broadcast")
                    .next_episode_number = Some(-1);
            },
        ];
        for break_rule in breaking_changes {
            let mut broken_schedule = valid_schedule.clone();
            break_rule(&mut broken_schedule);

            let validation_error = validate_schedule_and_stats(&broken_schedule)
                .expect_err("a broken rule must be refused");

            assert!(validation_error.is_invalid_argument());
        }

        let mut repeated_ranks = valid_schedule.clone();
        let mut repeated_rank = repeated_ranks.statistics[0].contextual_ranks[0].clone();
        repeated_rank.rank = 7;
        repeated_rank.is_all_time = Some(false);
        repeated_ranks.statistics[0]
            .contextual_ranks
            .push(repeated_rank);
        let repeated_error = validate_schedule_and_stats(&repeated_ranks)
            .expect_err("a repeated ranking must be refused")
            .to_string();
        assert!(
            repeated_error.contains(
                "mal gives contextual rank \"highest rated all time\" with format none, \
                 year 2004 and season none more than once"
            ),
            "{repeated_error}"
        );
    }

    #[test]
    fn validate_theme_songs_broken_rule_returns_invalid_argument() {
        let valid_schedule = build_valid_schedule_and_stats();
        let allowed_song_variations: Vec<fn(&mut AnimeScheduleAndStatsInput)> = vec![
            |input| input.ending_themes = input.opening_themes.clone(),
            |input| {
                let mut same_title_other_artist = input.opening_themes[0].clone();
                same_title_other_artist.artist = Some("Other Band".to_owned());
                input.opening_themes.push(same_title_other_artist);
            },
            |input| {
                input.opening_themes[0].episode_ranges.push(EpisodeRange {
                    range_start: 14,
                    range_end: None,
                });
            },
        ];
        for allow_variation in allowed_song_variations {
            let mut varied_songs = valid_schedule.clone();
            allow_variation(&mut varied_songs);
            assert!(validate_schedule_and_stats(&varied_songs).is_ok());
        }

        let breaking_changes: Vec<fn(&mut AnimeScheduleAndStatsInput)> = vec![
            |input| input.opening_themes[0].title = " ".to_owned(),
            |input| input.opening_themes[0].episode_ranges[0].range_start = -1,
            |input| input.opening_themes[0].episode_ranges[0].range_end = Some(0),
            |input| input.opening_themes[0].episode_ranges[0].range_end = Some(i32::MAX),
            |input| {
                let repeated_song = input.opening_themes[0].clone();
                input.opening_themes.push(repeated_song);
            },
            |input| {
                input.opening_themes[0].episode_ranges.push(EpisodeRange {
                    range_start: 5,
                    range_end: Some(6),
                });
            },
            |input| {
                input.opening_themes[0].episode_ranges[0].range_end = None;
                input.opening_themes[0].episode_ranges.push(EpisodeRange {
                    range_start: 20,
                    range_end: Some(25),
                });
            },
            |input| {
                let mut ending_theme = input.opening_themes[0].clone();
                ending_theme.title = String::new();
                input.ending_themes = vec![ending_theme];
            },
        ];
        for break_rule in breaking_changes {
            let mut broken_schedule = valid_schedule.clone();
            break_rule(&mut broken_schedule);

            let validation_error = validate_schedule_and_stats(&broken_schedule)
                .expect_err("a broken song rule must be refused");

            assert!(validation_error.is_invalid_argument());
        }

        let mut repeated_songs = valid_schedule.clone();
        repeated_songs
            .opening_themes
            .push(repeated_songs.opening_themes[0].clone());
        let mut repeated_artist_song = repeated_songs.opening_themes[0].clone();
        repeated_artist_song.artist = Some("The Seatbelts".to_owned());
        repeated_songs.ending_themes = vec![repeated_artist_song.clone(), repeated_artist_song];
        assert_eq!(
            validate_schedule_and_stats(&repeated_songs)
                .expect_err("a repeated song must be refused")
                .format_without_backtrace(),
            "invalid argument: opening song \"Opening\" with no artist is listed more than once; the merge joins \
             one song's entries into one"
        );
        repeated_songs.opening_themes.pop();
        assert_eq!(
            validate_schedule_and_stats(&repeated_songs)
                .expect_err("a repeated song must be refused")
                .format_without_backtrace(),
            "invalid argument: ending song \"Opening\" by \"The Seatbelts\" is listed more than once; the merge \
             joins one song's entries into one"
        );

        let mut touching_ranges = valid_schedule.clone();
        touching_ranges.opening_themes[0]
            .episode_ranges
            .push(EpisodeRange {
                range_start: 13,
                range_end: Some(20),
            });
        let touching_error = validate_schedule_and_stats(&touching_ranges)
            .expect_err("ranges that touch must be refused")
            .to_string();
        assert!(
            touching_error.contains(
                "opening song \"Opening\" range 13-20 must start after the previous range ends \
                 plus one"
            ),
            "{touching_error}"
        );
    }
}
