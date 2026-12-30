//! Protobuf-to-SQL mapping for opening and ending themes, trailers, external sources,
//! streaming sources, statistics, broadcast schedule, and hiatus.

use std::collections::BTreeMap;

use chrono::{DateTime, NaiveDate, NaiveTime};
use echora_domain::AnimeSeason;
use postgres_db::{
    AnimeBroadcast, AnimeContextualRank, AnimeExternalSource, AnimeHiatus,
    AnimeScheduleAndStatsInput, AnimeStatistics, AnimeStreamingSource, AnimeThemeSong,
    AnimeTrailer, EpisodeRange,
};
use tonic::Status;

use crate::anime_mapping::parse_proto_timestamp;
use crate::record_hash::{HashedRecord, RecordFields};
use crate::service::parse_provider;
use crate::service::shared_proto::v1::{
    AnimeHiatus as ProtoAnimeHiatus, Broadcast, ContextualRank, EpisodeRange as ProtoEpisodeRange,
    ExternalLink, Statistics, StreamingEntry, ThemeSong, TrailerEntry,
};

#[expect(
    clippy::too_many_arguments,
    reason = "Maps the eight ECHO-101 proto fields into AnimeScheduleAndStatsInput"
)]
/// Collects a work's songs, trailers, links, streaming, statistics, broadcast and hiatus.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an invalid season, weekday, time, date, timestamp or count.
pub(crate) fn build_schedule_and_stats(
    opening_themes: Vec<ThemeSong>,
    ending_themes: Vec<ThemeSong>,
    trailers: Vec<TrailerEntry>,
    external_sources: Vec<ExternalLink>,
    streaming_sources: Vec<StreamingEntry>,
    statistics: BTreeMap<String, Statistics>,
    broadcast: Option<Broadcast>,
    hiatus: Option<ProtoAnimeHiatus>,
) -> Result<AnimeScheduleAndStatsInput, Status> {
    let mapped_opening_themes = map_theme_songs(opening_themes);
    let mapped_ending_themes = map_theme_songs(ending_themes);
    let mapped_trailers = map_trailers(trailers);
    let mapped_external_sources = map_external_sources(external_sources);
    let mapped_streaming_sources = map_streaming_sources(streaming_sources);
    let mapped_statistics = map_statistics(statistics)?;
    let mapped_broadcast = broadcast.map(map_broadcast).transpose()?;
    let mapped_hiatus = hiatus.map(map_hiatus).transpose()?;

    Ok(AnimeScheduleAndStatsInput {
        opening_themes: mapped_opening_themes,
        ending_themes: mapped_ending_themes,
        trailers: mapped_trailers,
        external_sources: mapped_external_sources,
        streaming_sources: mapped_streaming_sources,
        statistics: mapped_statistics,
        broadcast: mapped_broadcast,
        hiatus: mapped_hiatus,
    })
}

/// Converts opening or ending songs into the theme songs a save stores.
fn map_theme_songs(songs: Vec<ThemeSong>) -> Vec<AnimeThemeSong> {
    songs
        .into_iter()
        .map(
            |ThemeSong {
                 title,
                 artist,
                 episodes,
             }| AnimeThemeSong {
                title,
                artist,
                episode_ranges: episodes
                    .into_iter()
                    .map(
                        |ProtoEpisodeRange {
                             range_start,
                             range_end,
                         }| EpisodeRange {
                            range_start,
                            range_end,
                        },
                    )
                    .collect(),
            },
        )
        .collect()
}

/// Converts trailer entries into the trailers a save stores.
fn map_trailers(trailers: Vec<TrailerEntry>) -> Vec<AnimeTrailer> {
    trailers
        .into_iter()
        .filter_map(
            |TrailerEntry {
                 source,
                 title,
                 thumbnail_source,
             }| {
                let source = source.filter(|value| !value.trim().is_empty())?;
                Some(AnimeTrailer {
                    source,
                    title,
                    thumbnail_source,
                })
            },
        )
        .collect()
}

/// Converts external links into the external sources a save stores.
fn map_external_sources(links: Vec<ExternalLink>) -> Vec<AnimeExternalSource> {
    links
        .into_iter()
        .map(
            |ExternalLink {
                 platform,
                 source,
                 label,
                 language,
             }| AnimeExternalSource {
                source,
                platform,
                label,
                language,
            },
        )
        .collect()
}

/// Converts streaming entries into streaming sources with their subtitle languages.
fn map_streaming_sources(entries: Vec<StreamingEntry>) -> Vec<AnimeStreamingSource> {
    entries
        .into_iter()
        .map(
            |StreamingEntry {
                 platform,
                 source,
                 region,
                 is_free,
                 is_premium_required,
                 has_dub,
                 subtitle_languages,
             }| AnimeStreamingSource {
                platform,
                source,
                region,
                is_free,
                is_premium_required,
                has_dub,
                subtitle_languages,
            },
        )
        .collect()
}

/// Converts each provider's statistics into stored statistics with contextual ranks.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unknown provider, a count that does not fit in an `i32`, or
/// a contextual rank with a year that does not fit in an `i16` or an unknown season.
fn map_statistics(
    statistics: BTreeMap<String, Statistics>,
) -> Result<Vec<AnimeStatistics>, Status> {
    statistics
        .into_iter()
        .map(
            |(
                provider,
                Statistics {
                    score,
                    scored_by,
                    rank,
                    popularity,
                    members,
                    favorites,
                    contextual_ranks,
                },
            )| {
                let mapped_ranks = contextual_ranks
                    .into_iter()
                    .map(map_contextual_rank)
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(AnimeStatistics {
                    provider: parse_provider(&provider, "anime.statistics")?,
                    score: score.map(f64::from),
                    scored_by: opt_i64_to_i32(scored_by, "statistics.scored_by")?,
                    members: opt_i64_to_i32(members, "statistics.members")?,
                    favorites: opt_i64_to_i32(favorites, "statistics.favorites")?,
                    rank: opt_i64_to_i32(rank, "statistics.rank")?,
                    popularity: opt_i64_to_i32(popularity, "statistics.popularity")?,
                    contextual_ranks: mapped_ranks,
                })
            },
        )
        .collect()
}

/// Converts one contextual rank into the rank a save stores.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for a year that does not fit in an `i16`, or an unknown season.
fn map_contextual_rank(rank_entry: ContextualRank) -> Result<AnimeContextualRank, Status> {
    let ContextualRank {
        rank,
        context,
        format,
        year,
        season,
        is_all_time,
    } = rank_entry;
    let rank_year = year
        .map(|value| {
            i16::try_from(value)
                .map_err(|_| Status::invalid_argument("contextual_rank.year overflows i16"))
        })
        .transpose()?;
    let rank_season = season.as_deref().map(parse_rank_season).transpose()?;

    Ok(AnimeContextualRank {
        context,
        rank,
        is_all_time,
        format,
        season: rank_season,
        year: rank_year,
    })
}

/// Reads a contextual rank's season name, in any case, with `AUTUMN` for `FALL`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for a name that is not a season, listing the ones that are
/// accepted.
fn parse_rank_season(season_text: &str) -> Result<AnimeSeason, Status> {
    match season_text.trim().to_ascii_uppercase().as_str() {
        "AUTUMN" => Ok(AnimeSeason::Fall),
        season_name => season_name.parse().map_err(|err| {
            Status::invalid_argument(format!("contextual_rank.season {season_text:?}: {err}"))
        }),
    }
}

/// Converts the broadcast slot into the one a save stores.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an invalid weekday, time or timestamp.
fn map_broadcast(broadcast: Broadcast) -> Result<AnimeBroadcast, Status> {
    let Broadcast {
        day,
        timezone,
        jp_time,
        sub_time,
        dub_time,
        sub_delay_days,
        dub_delay_days,
        premiere_jp,
        premiere_sub,
        premiere_dub,
        next_episode_at,
        next_episode_number,
    } = broadcast;

    Ok(AnimeBroadcast {
        weekday: day.map(validate_iso_weekday).transpose()?,
        timezone,
        jp_time: jp_time.as_deref().map(parse_time_of_day).transpose()?,
        sub_time: sub_time.as_deref().map(parse_time_of_day).transpose()?,
        dub_time: dub_time.as_deref().map(parse_time_of_day).transpose()?,
        sub_delay_days,
        dub_delay_days,
        premiere_jp: premiere_jp
            .map(|proto_timestamp| parse_proto_timestamp("broadcast.premiere_jp", proto_timestamp))
            .transpose()?,
        premiere_sub: premiere_sub
            .map(|proto_timestamp| parse_proto_timestamp("broadcast.premiere_sub", proto_timestamp))
            .transpose()?,
        premiere_dub: premiere_dub
            .map(|proto_timestamp| parse_proto_timestamp("broadcast.premiere_dub", proto_timestamp))
            .transpose()?,
        next_episode_at: next_episode_at
            .map(|proto_timestamp| {
                parse_proto_timestamp("broadcast.next_episode_at", proto_timestamp)
            })
            .transpose()?,
        next_episode_number,
    })
}

/// Converts the hiatus into the one a save stores.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for a date that is not ISO 8601.
fn map_hiatus(hiatus: ProtoAnimeHiatus) -> Result<AnimeHiatus, Status> {
    let ProtoAnimeHiatus {
        reason,
        hiatus_from,
        hiatus_until,
    } = hiatus;

    Ok(AnimeHiatus {
        reason,
        hiatus_from: hiatus_from
            .as_deref()
            .map(|value| parse_iso_date(value, "hiatus.hiatus_from"))
            .transpose()?,
        hiatus_until: hiatus_until
            .as_deref()
            .map(|value| parse_iso_date(value, "hiatus.hiatus_until"))
            .transpose()?,
    })
}

/// Validates that a weekday integer is in the ISO range 1..=7.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an integer outside 1..=7.
fn validate_iso_weekday(weekday: i32) -> Result<i16, Status> {
    i16::try_from(weekday)
        .ok()
        .filter(|value| (1..=7).contains(value))
        .ok_or_else(|| Status::invalid_argument(format!("unknown broadcast day {weekday}")))
}

/// Converts `HH:MM`, `HH:MM:SS` or RFC 3339 text into a time of day.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for text in none of those forms.
fn parse_time_of_day(time_text: &str) -> Result<NaiveTime, Status> {
    let trimmed = time_text.trim();
    if let Ok(clock_time) = NaiveTime::parse_from_str(trimmed, "%H:%M:%S")
        .or_else(|_| NaiveTime::parse_from_str(trimmed, "%H:%M"))
    {
        return Ok(clock_time);
    }
    if let Ok(fixed_dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(fixed_dt.time());
    }
    Err(Status::invalid_argument(format!(
        "invalid time {time_text:?}"
    )))
}

/// Converts `YYYY-MM-DD` text into a date.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` naming `field_name` for text that is not a date.
fn parse_iso_date(date_text: &str, field_name: &str) -> Result<NaiveDate, Status> {
    NaiveDate::parse_from_str(date_text.trim(), "%Y-%m-%d").map_err(|err| {
        Status::invalid_argument(format!("invalid {field_name} date {date_text:?}: {err}"))
    })
}

/// Converts an optional 64-bit count into a 32-bit one.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` naming `field_name` when the count does not fit.
fn opt_i64_to_i32(value: Option<i64>, field_name: &str) -> Result<Option<i32>, Status> {
    value
        .map(|number| {
            i32::try_from(number)
                .map_err(|_| Status::invalid_argument(format!("{field_name} overflows i32")))
        })
        .transpose()
}

impl HashedRecord for ThemeSong {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            title,
            artist,
            episodes,
        } = self;
        fields.add_text("title", title);
        fields.add_optional_text("artist", artist.as_deref());
        fields.add_ordered_records("episodes", episodes);
    }
}

impl HashedRecord for ProtoEpisodeRange {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            range_start,
            range_end,
        } = self;
        fields.add_number("range_start", *range_start);
        fields.add_optional_number("range_end", *range_end);
    }
}

impl HashedRecord for TrailerEntry {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            source,
            title,
            thumbnail_source,
        } = self;
        fields.add_optional_text("source", source.as_deref());
        fields.add_optional_text("title", title.as_deref());
        fields.add_optional_text("thumbnail_source", thumbnail_source.as_deref());
    }
}

impl HashedRecord for ExternalLink {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            platform,
            source,
            label,
            language,
        } = self;
        fields.add_text("platform", platform);
        fields.add_text("source", source);
        fields.add_optional_text("label", label.as_deref());
        fields.add_optional_text("language", language.as_deref());
    }
}

impl HashedRecord for StreamingEntry {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            platform,
            source,
            region,
            is_free,
            is_premium_required,
            has_dub,
            subtitle_languages,
        } = self;
        fields.add_text("platform", platform);
        fields.add_text("source", source);
        fields.add_optional_text("region", region.as_deref());
        fields.add_optional_flag("is_free", *is_free);
        fields.add_optional_flag("is_premium_required", *is_premium_required);
        fields.add_optional_flag("has_dub", *has_dub);
        fields.add_ordered_values("subtitle_languages", subtitle_languages);
    }
}

impl HashedRecord for Statistics {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            score,
            scored_by,
            rank,
            popularity,
            members,
            favorites,
            contextual_ranks,
        } = self;
        fields.add_optional_decimal("score", *score);
        fields.add_optional_number("scored_by", *scored_by);
        fields.add_optional_number("rank", *rank);
        fields.add_optional_number("popularity", *popularity);
        fields.add_optional_number("members", *members);
        fields.add_optional_number("favorites", *favorites);
        fields.add_ordered_records("contextual_ranks", contextual_ranks);
    }
}

impl HashedRecord for ContextualRank {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            rank,
            context,
            format,
            year,
            season,
            is_all_time,
        } = self;
        fields.add_number("rank", *rank);
        fields.add_text("context", context);
        fields.add_optional_text("format", format.as_deref());
        fields.add_optional_number("year", *year);
        fields.add_optional_text("season", season.as_deref());
        fields.add_optional_flag("is_all_time", *is_all_time);
    }
}

impl HashedRecord for Broadcast {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            day,
            timezone,
            jp_time,
            sub_time,
            dub_time,
            sub_delay_days,
            dub_delay_days,
            premiere_jp,
            premiere_sub,
            premiere_dub,
            next_episode_at,
            next_episode_number,
        } = self;
        fields.add_optional_number("day", *day);
        fields.add_optional_text("timezone", timezone.as_deref());
        fields.add_optional_text("jp_time", jp_time.as_deref());
        fields.add_optional_text("sub_time", sub_time.as_deref());
        fields.add_optional_text("dub_time", dub_time.as_deref());
        fields.add_optional_number("sub_delay_days", *sub_delay_days);
        fields.add_optional_number("dub_delay_days", *dub_delay_days);
        fields.add_optional_timestamp("premiere_jp", premiere_jp.as_ref());
        fields.add_optional_timestamp("premiere_sub", premiere_sub.as_ref());
        fields.add_optional_timestamp("premiere_dub", premiere_dub.as_ref());
        fields.add_optional_timestamp("next_episode_at", next_episode_at.as_ref());
        fields.add_optional_number("next_episode_number", *next_episode_number);
    }
}

impl HashedRecord for ProtoAnimeHiatus {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            reason,
            hiatus_from,
            hiatus_until,
        } = self;
        fields.add_optional_text("reason", reason.as_deref());
        fields.add_optional_text("hiatus_from", hiatus_from.as_deref());
        fields.add_optional_text("hiatus_until", hiatus_until.as_deref());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prost_types::Timestamp;

    #[test]
    fn build_schedule_and_stats_maps_all_extended_fields() {
        let mut stats = BTreeMap::new();
        stats.insert(
            "mal".to_owned(),
            Statistics {
                score: Some(8.75),
                scored_by: Some(12345),
                rank: Some(10),
                popularity: Some(50),
                members: Some(50000),
                favorites: Some(2000),
                contextual_ranks: vec![ContextualRank {
                    rank: 1,
                    context: "top".to_owned(),
                    format: Some("TV".to_owned()),
                    year: Some(2024),
                    season: Some("spring".to_owned()),
                    is_all_time: Some(false),
                }],
            },
        );

        let mapped = build_schedule_and_stats(
            vec![ThemeSong {
                title: "OP1".to_owned(),
                artist: Some("Artist".to_owned()),
                episodes: vec![ProtoEpisodeRange {
                    range_start: 1,
                    range_end: Some(12),
                }],
            }],
            Vec::new(),
            vec![
                TrailerEntry {
                    source: Some("https://youtube.com/watch?v=1".to_owned()),
                    title: Some("PV".to_owned()),
                    thumbnail_source: None,
                },
                TrailerEntry {
                    source: None,
                    title: Some("Incomplete".to_owned()),
                    thumbnail_source: Some("https://example.com/thumb.jpg".to_owned()),
                },
            ],
            vec![ExternalLink {
                platform: "Official".to_owned(),
                source: "https://example.com".to_owned(),
                label: None,
                language: Some("ja".to_owned()),
            }],
            vec![StreamingEntry {
                platform: "Crunchyroll".to_owned(),
                source: "https://crunchyroll.com/1".to_owned(),
                region: Some("US".to_owned()),
                is_free: Some(false),
                is_premium_required: Some(true),
                has_dub: Some(true),
                subtitle_languages: vec!["en".to_owned()],
            }],
            stats,
            Some(Broadcast {
                day: Some(3),
                timezone: Some("Asia/Tokyo".to_owned()),
                jp_time: Some("2026-11-18T23:15:00+09:00".to_owned()),
                sub_time: Some("01:30:00".to_owned()),
                dub_time: Some("2026-11-18T15:30:00Z".to_owned()),
                sub_delay_days: Some(0),
                premiere_jp: Some(build_timestamp(1_700_000_000)),
                premiere_sub: Some(build_timestamp(1_700_003_600)),
                premiere_dub: Some(build_timestamp(1_700_007_200)),
                next_episode_at: Some(build_timestamp(1_700_604_800)),
                next_episode_number: Some(5),
                ..build_broadcast()
            }),
            Some(ProtoAnimeHiatus {
                reason: Some("Break".to_owned()),
                hiatus_from: Some("2024-05-01".to_owned()),
                hiatus_until: Some("2024-05-15".to_owned()),
            }),
        )
        .expect("valid extended fields should map");

        assert_eq!(mapped.opening_themes.len(), 1);
        assert_eq!(mapped.ending_themes, Vec::new());
        assert_eq!(mapped.trailers.len(), 1);
        assert_eq!(mapped.external_sources.len(), 1);
        assert_eq!(mapped.streaming_sources.len(), 1);
        assert_eq!(
            mapped.statistics[0].contextual_ranks[0].season,
            Some(AnimeSeason::Spring)
        );
        let mapped_broadcast = mapped.broadcast.expect("broadcast maps");
        assert_eq!(mapped_broadcast.weekday, Some(3));
        assert_eq!(
            mapped_broadcast
                .next_episode_at
                .map(|aired_at| aired_at.timestamp()),
            Some(1_700_604_800)
        );
        assert!(mapped_broadcast.premiere_dub.is_some());
        let mapped_hiatus = mapped.hiatus.expect("hiatus maps");
        assert!(mapped_hiatus.hiatus_from.is_some());
        assert!(mapped_hiatus.hiatus_until.is_some());
    }

    #[test]
    fn map_streaming_sources_same_typed_fields_keep_their_own_values() {
        assert_eq!(
            map_streaming_sources(vec![StreamingEntry {
                platform: "Crunchyroll".to_owned(),
                source: "https://crunchyroll.com/1".to_owned(),
                region: Some("US".to_owned()),
                is_free: Some(false),
                is_premium_required: Some(true),
                has_dub: None,
                subtitle_languages: vec!["en".to_owned()],
            }]),
            vec![AnimeStreamingSource {
                platform: "Crunchyroll".to_owned(),
                source: "https://crunchyroll.com/1".to_owned(),
                region: Some("US".to_owned()),
                is_free: Some(false),
                is_premium_required: Some(true),
                has_dub: None,
                subtitle_languages: vec!["en".to_owned()],
            }]
        );
    }

    #[test]
    fn map_broadcast_same_typed_fields_keep_their_own_values() {
        let mapped_broadcast = map_broadcast(Broadcast {
            day: Some(3),
            timezone: Some("Asia/Tokyo".to_owned()),
            jp_time: Some("23:15".to_owned()),
            sub_time: Some("01:30:00".to_owned()),
            dub_time: Some("15:45:00".to_owned()),
            sub_delay_days: Some(1),
            dub_delay_days: Some(14),
            premiere_jp: Some(build_timestamp(1_700_000_000)),
            premiere_sub: Some(build_timestamp(1_700_003_600)),
            premiere_dub: Some(build_timestamp(1_700_007_200)),
            next_episode_at: Some(build_timestamp(1_700_604_800)),
            next_episode_number: Some(5),
        })
        .expect("a valid broadcast maps");

        assert_eq!(
            mapped_broadcast,
            AnimeBroadcast {
                weekday: Some(3),
                timezone: Some("Asia/Tokyo".to_owned()),
                jp_time: NaiveTime::from_hms_opt(23, 15, 0),
                sub_time: NaiveTime::from_hms_opt(1, 30, 0),
                dub_time: NaiveTime::from_hms_opt(15, 45, 0),
                sub_delay_days: Some(1),
                dub_delay_days: Some(14),
                premiere_jp: DateTime::from_timestamp(1_700_000_000, 0),
                premiere_sub: DateTime::from_timestamp(1_700_003_600, 0),
                premiere_dub: DateTime::from_timestamp(1_700_007_200, 0),
                next_episode_at: DateTime::from_timestamp(1_700_604_800, 0),
                next_episode_number: Some(5),
            }
        );
    }

    fn build_timestamp(seconds: i64) -> Timestamp {
        Timestamp { seconds, nanos: 0 }
    }

    fn build_broadcast() -> Broadcast {
        Broadcast {
            day: Some(7),
            timezone: None,
            jp_time: Some("00:30".to_owned()),
            sub_time: None,
            dub_time: None,
            sub_delay_days: None,
            dub_delay_days: None,
            premiere_jp: None,
            premiere_sub: None,
            premiere_dub: None,
            next_episode_at: None,
            next_episode_number: None,
        }
    }

    fn build_statistics(rank_year: Option<i32>, rank_season: Option<&str>) -> Statistics {
        Statistics {
            score: None,
            scored_by: None,
            rank: None,
            popularity: None,
            members: None,
            favorites: None,
            contextual_ranks: vec![ContextualRank {
                rank: 1,
                context: "top".to_owned(),
                format: None,
                year: rank_year,
                season: rank_season.map(str::to_owned),
                is_all_time: None,
            }],
        }
    }

    fn map_schedule_parts(
        statistics: Option<Statistics>,
        broadcast: Option<Broadcast>,
        hiatus: Option<ProtoAnimeHiatus>,
    ) -> Result<AnimeScheduleAndStatsInput, Status> {
        build_schedule_and_stats(
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            statistics
                .map(|provider_statistics| {
                    BTreeMap::from([("mal".to_owned(), provider_statistics)])
                })
                .unwrap_or_default(),
            broadcast,
            hiatus,
        )
    }

    #[test]
    fn build_schedule_and_stats_invalid_field_returns_invalid_argument() {
        let negative_nanos = Timestamp {
            seconds: 0,
            nanos: -1,
        };
        let mut overflowing_count = build_statistics(None, None);
        overflowing_count.scored_by = Some(i64::MAX);
        let invalid_cases = vec![
            map_schedule_parts(Some(build_statistics(Some(100_000), None)), None, None),
            map_schedule_parts(Some(build_statistics(None, Some("monsoon"))), None, None),
            map_schedule_parts(Some(overflowing_count), None, None),
            map_schedule_parts(
                None,
                Some(Broadcast {
                    day: Some(8),
                    ..build_broadcast()
                }),
                None,
            ),
            map_schedule_parts(
                None,
                Some(Broadcast {
                    jp_time: Some("half past noon".to_owned()),
                    ..build_broadcast()
                }),
                None,
            ),
            map_schedule_parts(
                None,
                Some(Broadcast {
                    premiere_jp: Some(negative_nanos),
                    ..build_broadcast()
                }),
                None,
            ),
            map_schedule_parts(
                None,
                Some(Broadcast {
                    premiere_sub: Some(negative_nanos),
                    ..build_broadcast()
                }),
                None,
            ),
            map_schedule_parts(
                None,
                Some(Broadcast {
                    premiere_dub: Some(negative_nanos),
                    ..build_broadcast()
                }),
                None,
            ),
            map_schedule_parts(
                None,
                Some(Broadcast {
                    next_episode_at: Some(build_timestamp(i64::MAX)),
                    ..build_broadcast()
                }),
                None,
            ),
            map_schedule_parts(
                None,
                None,
                Some(ProtoAnimeHiatus {
                    reason: None,
                    hiatus_from: Some("2024-13-01".to_owned()),
                    hiatus_until: None,
                }),
            ),
            map_schedule_parts(
                None,
                None,
                Some(ProtoAnimeHiatus {
                    reason: None,
                    hiatus_from: None,
                    hiatus_until: Some("soon".to_owned()),
                }),
            ),
        ];

        for mapping_result in invalid_cases {
            let status = mapping_result.expect_err("an invalid field must be refused");
            assert_eq!(status.code(), tonic::Code::InvalidArgument);
        }
    }

    #[test]
    fn validate_iso_weekday_accepts_one_through_seven() {
        for iso_weekday in 1..=7 {
            assert_eq!(
                validate_iso_weekday(iso_weekday).expect("1..=7 is valid"),
                i16::try_from(iso_weekday).expect("fits in i16")
            );
        }
        assert!(validate_iso_weekday(0).is_err());
        assert!(validate_iso_weekday(8).is_err());
    }

    #[test]
    fn parse_rank_season_accepts_spellings_and_names_refused_one() {
        for (season_name, season) in [
            ("spring", AnimeSeason::Spring),
            (" Summer ", AnimeSeason::Summer),
            ("fall", AnimeSeason::Fall),
            ("autumn", AnimeSeason::Fall),
            ("WINTER", AnimeSeason::Winter),
        ] {
            assert_eq!(parse_rank_season(season_name).expect(season_name), season);
        }
        let status = parse_rank_season("monsoon").expect_err("not a season");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert_eq!(
            status.message(),
            "contextual_rank.season \"monsoon\": unknown anime_season \"MONSOON\"; \
             expected SPRING, SUMMER, FALL or WINTER"
        );
    }

    #[test]
    fn map_statistics_unknown_provider_returns_invalid_argument_listing_choices() {
        let status = map_statistics(BTreeMap::from([(
            "myanimelist".to_owned(),
            build_statistics(None, None),
        )]))
        .expect_err("not a provider");

        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        assert!(
            status
                .message()
                .starts_with("anime.statistics: unknown provider \"myanimelist\"; expected mal, "),
            "{status:?}"
        );
    }
}
