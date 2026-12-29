//! SQL-to-protobuf mapping for visible entity reads (`GetAnime`, `GetEpisode`, `GetCharacter`).

use std::collections::BTreeMap;

use echora_domain::AnimeImageType;
use postgres_db::{
    AnimeBroadcastInput, AnimeCompanyInput, AnimeContextualRankInput, AnimeExternalSourceInput,
    AnimeHiatusInput, AnimeImageInput, AnimeSourceMaterialInput, AnimeStatisticsInput,
    AnimeStreamingSourceInput, AnimeThemeInput, AnimeThemeSongInput, AnimeTrailerInput,
    DefinedTermInput, VisibleAnimeRecord, VisibleAnimeRelation, VisibleCharacterRecord,
    VisibleEpisodeCharacter, VisibleEpisodeRecord, VisibleOgraphyEntry,
};

use crate::anime_mapping::to_proto_timestamp;
use crate::service::postgres_service_proto::v1::{VisibleAnime, VisibleCharacter, VisibleEpisode};
use crate::service::shared_proto::v1::{
    AiredDates, Anime, AnimeHiatus, AnimeImages, AnimeRating, AnimeSeason, AnimeStatus, AnimeType,
    Broadcast, Character, CharacterRole, CompanyEntry, CompanyRole, ContextualRank, DefinedTerm,
    EntityType as ProtoEntityType, Episode, EpisodeCharacter, EpisodeRange, ExternalLink, Ography,
    RelatedAnime, RelatedAnimeList, RelatedSourceMaterial, RelatedSourceMaterialList,
    ScoreCalculations, SourceMaterialType, Statistics, StreamingEntry, ThemeEntry, ThemeSong,
    TrailerEntry,
};

/// Converts stored defined terms to proto defined terms: the key, the word's one label and its rank.
pub(crate) fn build_defined_term_entries(defined_terms: Vec<DefinedTermInput>) -> Vec<DefinedTerm> {
    defined_terms
        .into_iter()
        .map(
            |DefinedTermInput {
                 key,
                 name,
                 provider_rank,
             }| DefinedTerm {
                name,
                key: Some(key),
                provider_rank: Some(i32::from(provider_rank)),
            },
        )
        .collect()
}

/// Converts stored themes into [`ThemeEntry`] messages, in the same order.
fn build_theme_entries(themes: Vec<AnimeThemeInput>) -> Vec<ThemeEntry> {
    themes
        .into_iter()
        .map(|theme| ThemeEntry {
            name: theme.defined_term.name,
            description: theme.description,
            key: Some(theme.defined_term.key),
            provider_rank: Some(i32::from(theme.defined_term.provider_rank)),
        })
        .collect()
}

/// Converts a stored work into the [`VisibleAnime`] reads return.
#[expect(
    clippy::cast_possible_truncation,
    reason = "proto score fields are f32, and stored scores hold two decimals between 0 and 10"
)]
pub(crate) fn build_visible_anime(record: VisibleAnimeRecord) -> VisibleAnime {
    let aired_dates =
        (record.aired_from.is_some() || record.aired_to.is_some()).then(|| AiredDates {
            aired_from: record.aired_from.map(to_proto_timestamp),
            aired_to: record.aired_to.map(to_proto_timestamp),
        });
    let score = (record.score_weighted.is_some()
        || record.score_mean.is_some()
        || record.score_median.is_some())
    .then(|| ScoreCalculations {
        weighted: record.score_weighted.map(|score| score as f32),
        mean: record.score_mean.map(|score| score as f32),
        median: record.score_median.map(|score| score as f32),
    });

    let anime = Anime {
        id: record.anime_id.to_string(),
        entity_type: ProtoEntityType::Anime as i32,
        title: record.title,
        title_english: record.title_english,
        title_japanese: record.title_japanese,
        r#type: AnimeType::from(record.anime_type).into(),
        status: AnimeStatus::from(record.status).into(),
        rating: Some(AnimeRating::from(record.rating).into()),
        season: record.season.map(|season| AnimeSeason::from(season).into()),
        source_material: record
            .source_material
            .map(|source_material| SourceMaterialType::from(source_material).into()),
        year: record.year.map(i32::from),
        month: record.month.map(i32::from),
        episode_count: record.episode_count,
        duration_seconds: record.duration_seconds,
        is_nsfw: record.is_nsfw,
        country_of_origin: record.country_of_origin,
        synopsis: record.synopsis,
        plot: record.plot,
        setting: record.setting,
        spoilers: record.spoilers,
        atmosphere: record.atmosphere,
        mood: record.mood,
        titles: record
            .titles
            .into_iter()
            .map(|title| (title.language, title.title))
            .collect(),
        synonyms: record.synonyms,
        genres: build_defined_term_entries(record.genres),
        themes: build_theme_entries(record.themes),
        demographics: build_defined_term_entries(record.demographics),
        content_warnings: build_defined_term_entries(record.content_warnings),
        tags: build_defined_term_entries(record.tags),
        sources: record.sources,
        partial_sources: record.partial_sources,
        images: Some(build_anime_images(record.images)),
        opening_themes: build_theme_songs(record.opening_themes),
        ending_themes: build_theme_songs(record.ending_themes),
        trailers: build_trailers(record.trailers),
        external_sources: build_external_links(record.external_sources),
        streaming_sources: build_streaming_entries(record.streaming_sources),
        statistics: build_statistics(record.statistics),
        broadcast: record.broadcast.map(build_broadcast),
        hiatus: record.hiatus.map(build_hiatus),
        aired_dates,
        score,
        related_anime: build_related_anime(record.related_anime),
        related_source_material: build_related_source_material(record.related_source_material),
        companies: build_company_entries(record.companies),
        production_staff: None,
    };

    VisibleAnime {
        anime: Some(anime),
        version: record.version,
        next_refresh_at: record.next_refresh_at.map(to_proto_timestamp),
        past_hiatuses: record.past_hiatuses.into_iter().map(build_hiatus).collect(),
    }
}

/// Converts a stored episode into the [`VisibleEpisode`] reads return.
#[expect(
    clippy::cast_possible_truncation,
    reason = "proto score fields are f32, and stored scores hold two decimals between 0 and 10"
)]
pub(crate) fn build_visible_episode(record: VisibleEpisodeRecord) -> VisibleEpisode {
    let characters = record
        .characters
        .into_iter()
        .map(build_episode_character)
        .collect();

    let episode = Episode {
        aired_at: record.aired_at.map(to_proto_timestamp),
        anime_id: Some(record.anime_id.to_string()),
        duration_seconds: record.duration_seconds,
        episode_number: record.episode_number,
        is_filler: record.is_filler,
        id: Some(record.episode_id.to_string()),
        entity_type: ProtoEntityType::Episode as i32,
        is_recap: record.is_recap,
        score: record.score.map(|score| score as f32),
        season_number: record.season_number,
        synopsis: record.synopsis,
        spoilers: record.spoilers,
        title: record.title,
        title_japanese: record.title_japanese,
        title_romaji: record.title_romaji,
        images: record.images,
        streaming: record
            .streaming
            .into_iter()
            .map(|streaming| (streaming.platform, streaming.source))
            .collect(),
        sources: record.sources,
        characters,
        staff: Vec::new(),
        titles: record
            .titles
            .into_iter()
            .map(|title| (title.language, title.title))
            .collect(),
    };

    VisibleEpisode {
        episode: Some(episode),
        version: record.version,
        next_refresh_at: record.next_refresh_at.map(to_proto_timestamp),
    }
}

/// Converts a stored character into the [`VisibleCharacter`] reads return.
///
/// `roles` lists each distinct role once, in the order of the character's most prominent role
/// per work, and `anime_ids` lists the visible works in the same order.
pub(crate) fn build_visible_character(record: VisibleCharacterRecord) -> VisibleCharacter {
    let mut roles = Vec::new();
    let mut anime_ids = Vec::with_capacity(record.anime.len());
    for character_anime in record.anime {
        let role = CharacterRole::from(character_anime.role).into();
        if !roles.contains(&role) {
            roles.push(role);
        }
        anime_ids.push(character_anime.anime_id.to_string());
    }

    let character = Character {
        description: record.description,
        favorites: record.favorites.map(i64::from),
        id: Some(record.character_id.to_string()),
        entity_type: ProtoEntityType::Character as i32,
        name: record.name,
        name_native: record.name_native,
        roles,
        anime_ids,
        animeography: build_ography(record.animeography),
        traits: build_defined_term_entries(record.traits),
        images: record.images,
        mangaography: build_ography(record.mangaography),
        name_variations: record.name_variations,
        nicknames: record.nicknames,
        sources: record.sources,
        voice_actors: Vec::new(),
        attributes: record.attributes,
        spoiler_attributes: record.spoiler_attributes,
        spoilers: record.spoilers,
    };

    VisibleCharacter {
        character: Some(character),
        version: record.version,
        next_refresh_at: record.next_refresh_at.map(to_proto_timestamp),
    }
}

/// Converts an episode's character appearance into an [`EpisodeCharacter`].
///
/// The name is the visible character's, or otherwise the name the character's page gives,
/// and is empty while neither is stored.
fn build_episode_character(episode_character: VisibleEpisodeCharacter) -> EpisodeCharacter {
    EpisodeCharacter {
        name: episode_character.name.unwrap_or_default(),
        role: CharacterRole::from(episode_character.role).into(),
        sources: episode_character.sources,
        voice_actors: Vec::new(),
    }
}

/// Converts animeography or mangaography entries into [`Ography`] messages.
///
/// The title is the visible work's or the stored source material's, or otherwise the title
/// the entry's page gives, and is empty while none is stored.
fn build_ography(ography_entries: Vec<VisibleOgraphyEntry>) -> Vec<Ography> {
    ography_entries
        .into_iter()
        .map(|ography_entry| Ography {
            title: ography_entry.title.unwrap_or_default(),
            role: CharacterRole::from(ography_entry.role).into(),
            sources: ography_entry.sources,
        })
        .collect()
}

/// Groups a work's images into cover, poster and banner lists.
fn build_anime_images(anime_images: Vec<AnimeImageInput>) -> AnimeImages {
    let mut images = AnimeImages::default();
    for AnimeImageInput { image_type, url } in anime_images {
        let image_list = match image_type {
            AnimeImageType::Cover => &mut images.covers,
            AnimeImageType::Poster => &mut images.posters,
            AnimeImageType::Banner => &mut images.banners,
        };
        image_list.push(url);
    }
    images
}

/// Converts stored opening or ending theme songs into protobuf [`ThemeSong`] entries.
fn build_theme_songs(songs: Vec<AnimeThemeSongInput>) -> Vec<ThemeSong> {
    songs
        .into_iter()
        .map(|song| ThemeSong {
            title: song.title,
            artist: song.artist,
            episodes: song
                .episode_ranges
                .into_iter()
                .map(|range| EpisodeRange {
                    range_start: range.range_start,
                    range_end: range.range_end,
                })
                .collect(),
        })
        .collect()
}

/// Converts stored trailer inputs into protobuf [`TrailerEntry`] messages.
fn build_trailers(trailers: Vec<AnimeTrailerInput>) -> Vec<TrailerEntry> {
    trailers
        .into_iter()
        .map(|trailer| TrailerEntry {
            title: trailer.title,
            thumbnail_source: trailer.thumbnail_source,
            source: Some(trailer.source),
        })
        .collect()
}

/// Converts stored external links into protobuf [`ExternalLink`] messages.
fn build_external_links(sources: Vec<AnimeExternalSourceInput>) -> Vec<ExternalLink> {
    sources
        .into_iter()
        .map(|source| ExternalLink {
            platform: source.platform,
            source: source.source,
            label: source.label,
            language: source.language,
        })
        .collect()
}

/// Converts stored streaming sources into protobuf [`StreamingEntry`] messages.
fn build_streaming_entries(sources: Vec<AnimeStreamingSourceInput>) -> Vec<StreamingEntry> {
    sources
        .into_iter()
        .map(|source| StreamingEntry {
            platform: source.platform,
            source: source.source,
            region: source.region,
            is_free: source.is_free,
            is_premium_required: source.is_premium_required,
            has_dub: source.has_dub,
            subtitle_languages: source.subtitle_languages,
        })
        .collect()
}

/// Converts per-provider statistics and contextual ranks keyed by provider slug.
#[expect(
    clippy::cast_possible_truncation,
    reason = "proto score fields are f32, and stored scores hold two decimals between 0 and 10"
)]
fn build_statistics(stats: Vec<AnimeStatisticsInput>) -> BTreeMap<String, Statistics> {
    stats
        .into_iter()
        .map(|stat| {
            let contextual_ranks = stat
                .contextual_ranks
                .into_iter()
                .map(build_contextual_rank)
                .collect();
            (
                stat.provider.as_str().to_owned(),
                Statistics {
                    score: stat.score.map(|val| val as f32),
                    scored_by: stat.scored_by.map(i64::from),
                    members: stat.members.map(i64::from),
                    favorites: stat.favorites.map(i64::from),
                    rank: stat.rank.map(i64::from),
                    popularity: stat.popularity.map(i64::from),
                    contextual_ranks,
                },
            )
        })
        .collect()
}

/// Converts a single contextual ranking entry into a protobuf [`ContextualRank`].
fn build_contextual_rank(rank: AnimeContextualRankInput) -> ContextualRank {
    ContextualRank {
        context: rank.context,
        rank: rank.rank,
        is_all_time: rank.is_all_time,
        format: rank.format,
        season: rank.season.map(|season| season.as_str().to_owned()),
        year: rank.year.map(i32::from),
    }
}

/// Converts a stored broadcast schedule into a protobuf [`Broadcast`].
fn build_broadcast(broadcast: AnimeBroadcastInput) -> Broadcast {
    Broadcast {
        day: broadcast.weekday.map(i32::from),
        timezone: broadcast.timezone,
        jp_time: broadcast
            .jp_time
            .map(|time| time.format("%H:%M:%S").to_string()),
        sub_time: broadcast
            .sub_time
            .map(|time| time.format("%H:%M:%S").to_string()),
        dub_time: broadcast
            .dub_time
            .map(|time| time.format("%H:%M:%S").to_string()),
        sub_delay_days: broadcast.sub_delay_days,
        dub_delay_days: broadcast.dub_delay_days,
        premiere_jp: broadcast.premiere_jp.map(to_proto_timestamp),
        premiere_sub: broadcast.premiere_sub.map(to_proto_timestamp),
        premiere_dub: broadcast.premiere_dub.map(to_proto_timestamp),
        next_episode_at: broadcast.next_episode_at.map(to_proto_timestamp),
        next_episode_number: broadcast.next_episode_number,
    }
}

/// Converts a stored hiatus into a protobuf [`AnimeHiatus`].
fn build_hiatus(hiatus: AnimeHiatusInput) -> AnimeHiatus {
    AnimeHiatus {
        reason: hiatus.reason,
        hiatus_from: hiatus
            .hiatus_from
            .map(|date| date.format("%Y-%m-%d").to_string()),
        hiatus_until: hiatus
            .hiatus_until
            .map(|date| date.format("%Y-%m-%d").to_string()),
    }
}

/// Groups a work's relations by relation type.
///
/// A relation whose target pages no visible work holds keeps their page URLs and title, when
/// stored, with an unspecified type.
fn build_related_anime(relations: Vec<VisibleAnimeRelation>) -> BTreeMap<String, RelatedAnimeList> {
    let mut related_anime: BTreeMap<String, RelatedAnimeList> = BTreeMap::new();
    for VisibleAnimeRelation {
        relation_type,
        target_page_sources,
        target_page_title,
        target_anime,
    } in relations
    {
        let related_entry = match target_anime {
            Some(target_anime) => RelatedAnime {
                title: target_anime.title,
                r#type: AnimeType::from(target_anime.anime_type).into(),
                sources: target_page_sources,
                status: Some(AnimeStatus::from(target_anime.status).into()),
                year: target_anime.year.map(i32::from),
                score: None,
                images: Vec::new(),
                episode_count: Some(target_anime.episode_count),
            },
            None => RelatedAnime {
                title: target_page_title.unwrap_or_default(),
                r#type: AnimeType::Unspecified.into(),
                sources: target_page_sources,
                status: None,
                year: None,
                score: None,
                images: Vec::new(),
                episode_count: None,
            },
        };
        related_anime
            .entry(relation_type.as_str().to_owned())
            .or_default()
            .items
            .push(related_entry);
    }
    related_anime
}

/// Groups a work's related source material by relation type.
#[expect(
    clippy::cast_possible_truncation,
    reason = "proto score fields are f32, and stored scores hold two decimals between 0 and 10"
)]
fn build_related_source_material(
    source_materials: Vec<AnimeSourceMaterialInput>,
) -> BTreeMap<String, RelatedSourceMaterialList> {
    let mut related_source_material: BTreeMap<String, RelatedSourceMaterialList> = BTreeMap::new();
    for source_material in source_materials {
        let related_entry = RelatedSourceMaterial {
            title: source_material.title,
            r#type: SourceMaterialType::from(source_material.source_material_type).into(),
            sources: sort_sources(source_material.xrefs.into_iter().map(|xref| xref.url)),
            status: source_material
                .status
                .map(|status| AnimeStatus::from(status).into()),
            score: source_material.score.map(|score| score as f32),
            images: source_material.images,
            chapters: source_material.chapters,
            volumes: source_material.volumes,
        };
        related_source_material
            .entry(source_material.relation_type.as_str().to_owned())
            .or_default()
            .items
            .push(related_entry);
    }
    related_source_material
}

/// Lists a shared entity's page URLs in the merge's order, by code point.
///
/// The merge sorts a source material's and a company's URLs this way, so a read lists them
/// as the merged record does. A `String` compares by its UTF-8 bytes, which orders by code
/// point.
fn sort_sources(urls: impl Iterator<Item = String>) -> Vec<String> {
    let mut sources: Vec<String> = urls.collect();
    sources.sort_unstable();
    sources
}

/// Converts a work's companies into [`CompanyEntry`] messages, one per company.
fn build_company_entries(companies: Vec<AnimeCompanyInput>) -> Vec<CompanyEntry> {
    companies
        .into_iter()
        .map(|company| CompanyEntry {
            name: company.name,
            description: company.description,
            sources: sort_sources(company.xrefs.into_iter().map(|xref| xref.url)),
            roles: company
                .roles
                .into_iter()
                .map(|role| CompanyRole::from(role).into())
                .collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use postgres_db::{
        CharacterAnime, CompanyXrefInput, EpisodeStreamingInput, RelatedAnimeSummary,
        SourceMaterialXrefInput,
    };

    use uuid::Uuid;

    use super::*;
    use crate::service::shared_proto::v1::{
        AnimeRating, AnimeSeason, AnimeStatus, AnimeType, CharacterRole, CompanyRole,
        SourceMaterialType,
    };

    fn build_anime_record(
        anime_type: echora_domain::AnimeType,
        rating: echora_domain::AnimeRating,
    ) -> VisibleAnimeRecord {
        VisibleAnimeRecord {
            anime_id: Uuid::now_v7(),
            version: 3,
            next_refresh_at: None,
            title: "Cowboy Bebop".to_owned(),
            title_english: None,
            title_japanese: None,
            anime_type,
            status: echora_domain::AnimeStatus::Finished,
            rating,
            season: Some(echora_domain::AnimeSeason::Spring),
            source_material: Some(echora_domain::SourceMaterialType::Koma4),
            year: Some(1998),
            month: Some(4),
            episode_count: 26,
            duration_seconds: None,
            is_nsfw: None,
            country_of_origin: None,
            synopsis: None,
            plot: Some("Episodic bounties tighten into a syndicate reckoning.".to_owned()),
            setting: Some("2071 solar system frontier.".to_owned()),
            spoilers: Some("Spike confronts Vicious on the syndicate tower.".to_owned()),
            aired_from: None,
            aired_to: None,
            score_weighted: None,
            score_mean: None,
            score_median: None,
            titles: Vec::new(),
            synonyms: Vec::new(),
            genres: Vec::new(),
            atmosphere: vec!["dusty frontier".to_owned(), "jazz noir".to_owned()],
            mood: vec!["bittersweet".to_owned(), "melancholic".to_owned()],
            themes: Vec::new(),
            demographics: Vec::new(),
            content_warnings: Vec::new(),
            tags: Vec::new(),
            sources: vec!["https://myanimelist.net/anime/1/Cowboy_Bebop".to_owned()],
            partial_sources: Vec::new(),
            images: vec![
                AnimeImageInput {
                    image_type: AnimeImageType::Cover,
                    url: "https://cdn.example/cover.jpg".to_owned(),
                },
                AnimeImageInput {
                    image_type: AnimeImageType::Banner,
                    url: "https://cdn.example/banner.jpg".to_owned(),
                },
            ],
            opening_themes: Vec::new(),
            ending_themes: Vec::new(),
            trailers: Vec::new(),
            external_sources: Vec::new(),
            streaming_sources: Vec::new(),
            statistics: Vec::new(),
            broadcast: None,
            hiatus: None,
            past_hiatuses: Vec::new(),
            related_anime: Vec::new(),
            related_source_material: Vec::new(),
            companies: Vec::new(),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one record covers every lookup field, relation, source material and company"
    )]
    fn build_visible_anime_stored_lookup_text_returns_proto_values() {
        let mut record = build_anime_record(
            echora_domain::AnimeType::TvSpecial,
            echora_domain::AnimeRating::Pg13,
        );
        let sequel_id = Uuid::now_v7();
        record.related_anime = vec![
            VisibleAnimeRelation {
                relation_type: echora_domain::AnimeRelationType::Sequel,
                target_page_sources: vec!["https://myanimelist.net/anime/2/Movie".to_owned()],
                target_page_title: None,
                target_anime: Some(RelatedAnimeSummary {
                    anime_id: sequel_id,
                    title: "Movie".to_owned(),
                    anime_type: echora_domain::AnimeType::Movie,
                    status: echora_domain::AnimeStatus::Upcoming,
                    year: Some(2001),
                    episode_count: 1,
                }),
            },
            VisibleAnimeRelation {
                relation_type: echora_domain::AnimeRelationType::Sequel,
                target_page_sources: vec!["https://anilist.co/anime/3".to_owned()],
                target_page_title: Some("Third".to_owned()),
                target_anime: None,
            },
        ];
        record.related_source_material = vec![AnimeSourceMaterialInput {
            relation_type: echora_domain::SourceMaterialRelationType::Adaptation,
            title: "Manga".to_owned(),
            title_english: None,
            title_japanese: None,
            source_material_type: echora_domain::SourceMaterialType::LightNovel,
            status: Some(echora_domain::AnimeStatus::Ongoing),
            score: Some(7.5),
            chapters: Some(10),
            volumes: None,
            images: vec!["https://cdn.example/manga.jpg".to_owned()],
            xrefs: vec![SourceMaterialXrefInput {
                provider: echora_domain::Provider::Mal,
                external_id: "100".to_owned(),
                url: "https://myanimelist.net/manga/100".to_owned(),
                title: None,
            }],
        }];
        record.companies = vec![AnimeCompanyInput {
            name: "Sunrise".to_owned(),
            description: Some("Studio".to_owned()),
            roles: vec![
                echora_domain::CompanyRole::Producer,
                echora_domain::CompanyRole::Studio,
            ],
            xrefs: vec![CompanyXrefInput {
                provider: echora_domain::Provider::Mal,
                url: "https://myanimelist.net/anime/producer/14".to_owned(),
            }],
        }];

        let anime = build_visible_anime(record).anime.expect("anime");
        assert_eq!(anime.r#type, AnimeType::TvSpecial as i32);
        assert_eq!(
            anime.plot.as_deref(),
            Some("Episodic bounties tighten into a syndicate reckoning.")
        );
        assert_eq!(
            anime.setting.as_deref(),
            Some("2071 solar system frontier.")
        );
        assert_eq!(
            anime.spoilers.as_deref(),
            Some("Spike confronts Vicious on the syndicate tower.")
        );
        assert_eq!(anime.atmosphere, vec!["dusty frontier", "jazz noir"]);
        assert_eq!(anime.mood, vec!["bittersweet", "melancholic"]);
        assert_eq!(anime.status, AnimeStatus::Finished as i32);
        assert_eq!(anime.rating, Some(AnimeRating::Pg13 as i32));
        assert_eq!(anime.season, Some(AnimeSeason::Spring as i32));
        assert_eq!(
            anime.source_material,
            Some(SourceMaterialType::Koma4 as i32)
        );
        assert_eq!(
            anime.sources,
            vec!["https://myanimelist.net/anime/1/Cowboy_Bebop"]
        );
        let images = anime.images.expect("images");
        assert_eq!(images.covers, vec!["https://cdn.example/cover.jpg"]);
        assert_eq!(images.banners, vec!["https://cdn.example/banner.jpg"]);
        assert_eq!(images.posters, Vec::<String>::new());
        assert_eq!(
            anime.related_anime["SEQUEL"].items,
            vec![
                RelatedAnime {
                    title: "Movie".to_owned(),
                    r#type: AnimeType::Movie as i32,
                    sources: vec!["https://myanimelist.net/anime/2/Movie".to_owned()],
                    status: Some(AnimeStatus::Upcoming as i32),
                    year: Some(2001),
                    score: None,
                    images: Vec::new(),
                    episode_count: Some(1),
                },
                RelatedAnime {
                    title: "Third".to_owned(),
                    sources: vec!["https://anilist.co/anime/3".to_owned()],
                    ..RelatedAnime::default()
                },
            ]
        );
        assert_eq!(
            anime.related_source_material["ADAPTATION"].items,
            vec![RelatedSourceMaterial {
                title: "Manga".to_owned(),
                r#type: SourceMaterialType::LightNovel as i32,
                sources: vec!["https://myanimelist.net/manga/100".to_owned()],
                status: Some(AnimeStatus::Ongoing as i32),
                score: Some(7.5),
                images: vec!["https://cdn.example/manga.jpg".to_owned()],
                chapters: Some(10),
                volumes: None,
            }]
        );
        assert_eq!(
            anime.companies,
            vec![CompanyEntry {
                name: "Sunrise".to_owned(),
                description: Some("Studio".to_owned()),
                sources: vec!["https://myanimelist.net/anime/producer/14".to_owned()],
                roles: vec![CompanyRole::Producer as i32, CompanyRole::Studio as i32],
            }]
        );
    }

    #[test]
    fn build_visible_episode_maps_characters_streaming_and_sources() {
        let episode = build_visible_episode(VisibleEpisodeRecord {
            episode_id: Uuid::now_v7(),
            anime_id: Uuid::now_v7(),
            version: 1,
            next_refresh_at: None,
            episode_number: 1,
            season_number: None,
            title: "Asteroid Blues".to_owned(),
            title_japanese: None,
            title_romaji: None,
            synopsis: None,
            spoilers: Some("Asimov and Katerina die escaping Tijuana.".to_owned()),
            aired_at: None,
            duration_seconds: None,
            is_filler: false,
            is_recap: false,
            score: None,
            titles: vec![postgres_db::EpisodeTitleInput {
                language: "en".to_owned(),
                title: "Asteroid Blues".to_owned(),
            }],
            images: Vec::new(),
            streaming: vec![EpisodeStreamingInput {
                platform: "Crunchyroll".to_owned(),
                source: "https://crunchyroll.com/cb/1".to_owned(),
            }],
            sources: vec!["https://myanimelist.net/anime/1/Cowboy_Bebop/episode/1".to_owned()],
            characters: vec![
                VisibleEpisodeCharacter {
                    name: Some("Spike Spiegel".to_owned()),
                    role: echora_domain::CharacterRole::Main,
                    sources: vec!["https://myanimelist.net/character/1".to_owned()],
                },
                VisibleEpisodeCharacter {
                    name: None,
                    role: echora_domain::CharacterRole::Background,
                    sources: Vec::new(),
                },
            ],
        })
        .episode
        .expect("episode");
        assert_eq!(
            episode.spoilers.as_deref(),
            Some("Asimov and Katerina die escaping Tijuana.")
        );
        assert_eq!(
            episode.titles,
            BTreeMap::from([("en".to_owned(), "Asteroid Blues".to_owned())])
        );
        assert_eq!(
            episode.streaming,
            BTreeMap::from([(
                "Crunchyroll".to_owned(),
                "https://crunchyroll.com/cb/1".to_owned()
            )])
        );
        assert_eq!(
            episode.characters,
            vec![
                EpisodeCharacter {
                    name: "Spike Spiegel".to_owned(),
                    role: CharacterRole::Main as i32,
                    sources: vec!["https://myanimelist.net/character/1".to_owned()],
                    voice_actors: Vec::new(),
                },
                EpisodeCharacter {
                    name: String::new(),
                    role: CharacterRole::Background as i32,
                    sources: Vec::new(),
                    voice_actors: Vec::new(),
                },
            ]
        );
    }

    #[test]
    fn build_visible_character_lists_each_role_once_in_prominence_order() {
        let first_anime_id = Uuid::now_v7();
        let second_anime_id = Uuid::now_v7();
        let third_anime_id = Uuid::now_v7();
        let character = build_visible_character(VisibleCharacterRecord {
            character_id: Uuid::now_v7(),
            version: 1,
            next_refresh_at: None,
            name: "Spike Spiegel".to_owned(),
            name_native: None,
            description: None,
            spoilers: Some("Collapses on the stairs after his final duel.".to_owned()),
            favorites: Some(10),
            name_variations: Vec::new(),
            nicknames: Vec::new(),
            traits: Vec::new(),
            images: Vec::new(),
            attributes: BTreeMap::new(),
            spoiler_attributes: BTreeMap::from([(
                "former_syndicate".to_owned(),
                "Red Dragon".to_owned(),
            )]),
            sources: vec!["https://myanimelist.net/character/1".to_owned()],
            anime: vec![
                CharacterAnime {
                    anime_id: first_anime_id,
                    role: echora_domain::CharacterRole::Main,
                },
                CharacterAnime {
                    anime_id: second_anime_id,
                    role: echora_domain::CharacterRole::Main,
                },
                CharacterAnime {
                    anime_id: third_anime_id,
                    role: echora_domain::CharacterRole::Supporting,
                },
            ],
            animeography: vec![VisibleOgraphyEntry {
                title: Some("Cowboy Bebop".to_owned()),
                role: echora_domain::CharacterRole::Main,
                sources: vec!["https://myanimelist.net/anime/1".to_owned()],
            }],
            mangaography: vec![VisibleOgraphyEntry {
                title: None,
                role: echora_domain::CharacterRole::Unknown,
                sources: Vec::new(),
            }],
        })
        .character
        .expect("character");
        assert_eq!(
            character.spoilers.as_deref(),
            Some("Collapses on the stairs after his final duel.")
        );
        assert_eq!(
            character.spoiler_attributes,
            BTreeMap::from([("former_syndicate".to_owned(), "Red Dragon".to_owned())])
        );
        assert_eq!(
            character.roles,
            vec![CharacterRole::Main as i32, CharacterRole::Supporting as i32]
        );
        assert_eq!(
            character.anime_ids,
            vec![
                first_anime_id.to_string(),
                second_anime_id.to_string(),
                third_anime_id.to_string()
            ]
        );
        assert_eq!(
            character.animeography,
            vec![Ography {
                title: "Cowboy Bebop".to_owned(),
                role: CharacterRole::Main as i32,
                sources: vec!["https://myanimelist.net/anime/1".to_owned()],
            }]
        );
        assert_eq!(
            character.mangaography,
            vec![Ography {
                title: String::new(),
                role: CharacterRole::Unknown as i32,
                sources: Vec::new(),
            }]
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one record fills every detail list and compares each mapped message"
    )]
    fn build_visible_anime_maps_every_detail_field() {
        let aired_from = chrono::Utc::now();
        let mut record = build_anime_record(
            echora_domain::AnimeType::Tv,
            echora_domain::AnimeRating::Unknown,
        );
        record.aired_from = Some(aired_from);
        record.score_weighted = Some(8.5);
        record.score_median = Some(9.0);
        record.titles = vec![postgres_db::AnimeTitleInput {
            language: "ja".to_owned(),
            title: "カウボーイビバップ".to_owned(),
        }];
        record.themes = vec![postgres_db::AnimeThemeInput {
            defined_term: DefinedTermInput {
                key: "space".to_owned(),
                name: "Space".to_owned(),
                provider_rank: 2,
            },
            description: Some("Outer space".to_owned()),
        }];
        record.images = vec![AnimeImageInput {
            image_type: AnimeImageType::Poster,
            url: "https://cdn.example/poster.jpg".to_owned(),
        }];
        record.opening_themes = vec![AnimeThemeSongInput {
            title: "Tank!".to_owned(),
            artist: Some("The Seatbelts".to_owned()),
            episode_ranges: vec![postgres_db::EpisodeRangeInput {
                range_start: 1,
                range_end: Some(26),
            }],
        }];
        record.trailers = vec![AnimeTrailerInput {
            source: "https://youtube.com/watch?v=1".to_owned(),
            title: Some("PV".to_owned()),
            thumbnail_source: Some("https://img.youtube.com/1.jpg".to_owned()),
        }];
        record.external_sources = vec![AnimeExternalSourceInput {
            source: "https://cowboy-bebop.net".to_owned(),
            platform: "Official".to_owned(),
            label: Some("Official Site".to_owned()),
            language: Some("ja".to_owned()),
        }];
        record.streaming_sources = vec![AnimeStreamingSourceInput {
            platform: "Crunchyroll".to_owned(),
            source: "https://crunchyroll.com/cb".to_owned(),
            region: Some("US".to_owned()),
            is_free: Some(false),
            is_premium_required: Some(true),
            has_dub: Some(true),
            subtitle_languages: vec!["en".to_owned()],
        }];
        record.statistics = vec![AnimeStatisticsInput {
            provider: echora_domain::Provider::Mal,
            score: Some(8.75),
            scored_by: Some(1000),
            members: Some(5000),
            favorites: Some(500),
            rank: Some(40),
            popularity: Some(45),
            contextual_ranks: vec![AnimeContextualRankInput {
                context: "SPRING 1998".to_owned(),
                rank: 1,
                is_all_time: Some(false),
                format: Some("TV".to_owned()),
                season: Some(echora_domain::AnimeSeason::Spring),
                year: Some(1998),
            }],
        }];
        record.broadcast = Some(AnimeBroadcastInput {
            weekday: Some(5),
            timezone: Some("Asia/Tokyo".to_owned()),
            jp_time: chrono::NaiveTime::from_hms_opt(1, 30, 0),
            sub_time: chrono::NaiveTime::from_hms_opt(2, 0, 0),
            dub_time: chrono::NaiveTime::from_hms_opt(3, 15, 30),
            sub_delay_days: Some(0),
            dub_delay_days: Some(7),
            premiere_jp: Some(aired_from),
            premiere_sub: None,
            premiere_dub: None,
            next_episode_at: Some(aired_from),
            next_episode_number: Some(2),
        });
        record.hiatus = Some(AnimeHiatusInput {
            reason: Some("Recap week".to_owned()),
            hiatus_from: chrono::NaiveDate::from_ymd_opt(1998, 6, 1),
            hiatus_until: chrono::NaiveDate::from_ymd_opt(1998, 6, 8),
        });
        record.past_hiatuses = vec![AnimeHiatusInput {
            reason: None,
            hiatus_from: chrono::NaiveDate::from_ymd_opt(1998, 4, 10),
            hiatus_until: None,
        }];

        let visible_anime = build_visible_anime(record);
        assert_eq!(
            visible_anime.past_hiatuses,
            vec![AnimeHiatus {
                reason: None,
                hiatus_from: Some("1998-04-10".to_owned()),
                hiatus_until: None,
            }]
        );
        let anime = visible_anime.anime.expect("anime");
        assert_eq!(
            anime.aired_dates,
            Some(AiredDates {
                aired_from: Some(to_proto_timestamp(aired_from)),
                aired_to: None,
            })
        );
        assert_eq!(
            anime.score,
            Some(ScoreCalculations {
                weighted: Some(8.5),
                mean: None,
                median: Some(9.0),
            })
        );
        assert_eq!(
            anime.titles,
            BTreeMap::from([("ja".to_owned(), "カウボーイビバップ".to_owned())])
        );
        assert_eq!(
            anime.themes,
            vec![ThemeEntry {
                name: "Space".to_owned(),
                description: Some("Outer space".to_owned()),
                key: Some("space".to_owned()),
                provider_rank: Some(2),
            }]
        );
        let images = anime.images.expect("images");
        assert_eq!(images.posters, vec!["https://cdn.example/poster.jpg"]);
        assert_eq!(images.covers, Vec::<String>::new());
        assert_eq!(
            anime.opening_themes,
            vec![ThemeSong {
                title: "Tank!".to_owned(),
                artist: Some("The Seatbelts".to_owned()),
                episodes: vec![EpisodeRange {
                    range_start: 1,
                    range_end: Some(26),
                }],
            }]
        );
        assert_eq!(anime.ending_themes, Vec::new());
        assert_eq!(
            anime.trailers,
            vec![TrailerEntry {
                title: Some("PV".to_owned()),
                thumbnail_source: Some("https://img.youtube.com/1.jpg".to_owned()),
                source: Some("https://youtube.com/watch?v=1".to_owned()),
            }]
        );
        assert_eq!(
            anime.external_sources,
            vec![ExternalLink {
                platform: "Official".to_owned(),
                source: "https://cowboy-bebop.net".to_owned(),
                label: Some("Official Site".to_owned()),
                language: Some("ja".to_owned()),
            }]
        );
        assert_eq!(
            anime.streaming_sources,
            vec![StreamingEntry {
                platform: "Crunchyroll".to_owned(),
                source: "https://crunchyroll.com/cb".to_owned(),
                region: Some("US".to_owned()),
                is_free: Some(false),
                is_premium_required: Some(true),
                has_dub: Some(true),
                subtitle_languages: vec!["en".to_owned()],
            }]
        );
        assert_eq!(
            anime.statistics,
            BTreeMap::from([(
                "mal".to_owned(),
                Statistics {
                    score: Some(8.75),
                    scored_by: Some(1000),
                    members: Some(5000),
                    favorites: Some(500),
                    rank: Some(40),
                    popularity: Some(45),
                    contextual_ranks: vec![ContextualRank {
                        context: "SPRING 1998".to_owned(),
                        rank: 1,
                        is_all_time: Some(false),
                        format: Some("TV".to_owned()),
                        season: Some("SPRING".to_owned()),
                        year: Some(1998),
                    }],
                }
            )])
        );
        assert_eq!(
            anime.broadcast,
            Some(Broadcast {
                day: Some(5),
                timezone: Some("Asia/Tokyo".to_owned()),
                jp_time: Some("01:30:00".to_owned()),
                sub_time: Some("02:00:00".to_owned()),
                dub_time: Some("03:15:30".to_owned()),
                sub_delay_days: Some(0),
                dub_delay_days: Some(7),
                premiere_jp: Some(to_proto_timestamp(aired_from)),
                premiere_sub: None,
                premiere_dub: None,
                next_episode_at: Some(to_proto_timestamp(aired_from)),
                next_episode_number: Some(2),
            })
        );
        assert_eq!(
            anime.hiatus,
            Some(AnimeHiatus {
                reason: Some("Recap week".to_owned()),
                hiatus_from: Some("1998-06-01".to_owned()),
                hiatus_until: Some("1998-06-08".to_owned()),
            })
        );
    }
}
