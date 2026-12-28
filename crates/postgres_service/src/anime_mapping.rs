//! Exhaustive protobuf-to-SQL mapping and canonical hashing for `Anime`.

use chrono::{DateTime, Utc};
use echora_domain::EntityType as DbEntityType;
use postgres_db::{
    AnimeDetailsInput, AnimeImageInput, AnimeThemeInput, AnimeTitleInput, DefinedTermInput,
    SaveAnimeInput,
};
use prost::Message as _;
use sha2::{Digest as _, Sha256};
use tonic::Status;

use crate::anime_relations_mapping::{
    build_page_source_from_url, build_relations_and_graph, map_relation_claims,
    parse_anime_target_from_url,
};
use crate::anime_schedule_and_stats_mapping::build_schedule_and_stats;
use crate::episode_mapping::build_episode_references;
use crate::service::postgres_service_proto::v1::SaveAnimeRequest;
use crate::service::shared_proto::v1::{
    Anime, AnimeImages, AnimeRating, AnimeSeason, AnimeStatus, AnimeType, DefinedTerm, EntityType,
    EpisodeReference, RelationClaim, SourceMaterialType, ThemeEntry,
};
use crate::service::{
    parse_page_sources, parse_uuid_arg, validate_body_entity_id, validate_merge_version,
};
use postgres_db::LookupText as _;

/// Current canonical hash format prefix embedded in `anime.merged_record_hash`.
///
/// Bumping this constant causes unchanged records to re-save once under the new format.
const ANIME_HASH_FORMAT: u16 = 5;

/// Maps a `shared_proto.v1.Anime` and save metadata into [`SaveAnimeInput`].
///
/// Computes `merged_record_hash` over the full canonical `Anime` message, while
/// persisting scalar `anime` columns plus work names, classification, themes,
/// and images. Destructures every field of [`Anime`] without `..` and matches
/// every proto enum exhaustively without `_` so proto changes fail compilation
/// until handled.
///
/// # Errors
///
/// Returns [`Status::invalid_argument`] when `anime_id` is not a valid UUID,
/// required enums are unspecified or unknown, or numeric bounds are invalid.
#[expect(
    clippy::too_many_lines,
    reason = "Exhaustive destructuring of every Anime proto field without '..' is required by ECHO-98"
)]
/// Maps a `SaveAnime` request into the work save of `postgres_db`.
///
/// The merged record hash covers the work, its relation claims and its episode list. The
/// AI-only fields are left out, since only the methods that decide them write them.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an invalid work ID, a missing work, an unknown enum value,
/// an invalid timestamp, an invalid episode reference, or an invalid page source.
pub fn build_save_anime_input(
    request: SaveAnimeRequest,
    traceparent: Option<String>,
) -> Result<SaveAnimeInput, Status> {
    let SaveAnimeRequest {
        anime_id: anime_id_text,
        expected_version,
        anime,
        merge_version,
        relation_claims,
        episodes,
        page_sources,
    } = request;
    let anime_id = parse_uuid_arg(&anime_id_text, "anime_id")?;
    let merge_version = validate_merge_version(merge_version)?;
    let anime = anime.ok_or_else(|| Status::invalid_argument("anime must be provided"))?;
    let page_sources = parse_page_sources(page_sources, "page_sources")?;

    let (relations, kept_claims) = map_relation_claims(anime_id, relation_claims)?;
    let merged_record_hash = compute_save_record_hash(&anime, &kept_claims, &episodes);
    let mapped_episodes = build_episode_references(episodes)?;

    let Anime {
        country_of_origin,
        duration_seconds,
        episode_count,
        id: body_anime_id,
        entity_type,
        month,
        is_nsfw,
        rating,
        season,
        source_material,
        status,
        synopsis: _,
        title,
        title_english,
        title_japanese,
        r#type,
        year,
        content_warnings,
        demographics,
        ending_themes,
        genres,
        opening_themes,
        related_anime,
        related_source_material,
        sources: _,
        streaming_sources,
        synonyms,
        tags,
        themes,
        trailers,
        aired_dates,
        broadcast,
        external_sources,
        images,
        score,
        production_staff: _,
        statistics,
        hiatus,
        titles,
        companies,
        partial_sources,
        plot: _,
        setting: _,
        spoilers: _,
        atmosphere: _,
        mood: _,
    } = anime;
    validate_body_entity_id("anime.id", &body_anime_id, anime_id)?;
    let partial_page_sources = partial_sources
        .iter()
        .filter_map(|source_url| {
            build_page_source_from_url(
                source_url,
                "",
                DbEntityType::Anime,
                parse_anime_target_from_url,
            )
        })
        .collect();

    validate_entity_type(entity_type)?;
    let anime_type = map_anime_type(r#type)?.to_owned();
    let anime_status = map_anime_status(status)?.to_owned();
    let anime_rating = match rating {
        Some(rating_number) => map_anime_rating(rating_number)?.to_owned(),
        None => "UNKNOWN".to_owned(),
    };
    let anime_season = season.map(map_anime_season).transpose()?.map(str::to_owned);
    let anime_source_material = source_material
        .map(map_source_material_type)
        .transpose()?
        .map(str::to_owned);

    let release_year = year
        .map(|val| {
            i16::try_from(val).map_err(|_| Status::invalid_argument("year out of smallint range"))
        })
        .transpose()?;
    let release_month = month
        .map(|val| {
            i16::try_from(val).map_err(|_| Status::invalid_argument("month out of smallint range"))
        })
        .transpose()?;

    let (aired_from, aired_to) = match aired_dates {
        Some(dates) => (
            dates
                .aired_from
                .map(|proto_timestamp| parse_proto_timestamp("aired_from", proto_timestamp))
                .transpose()?,
            dates
                .aired_to
                .map(|proto_timestamp| parse_proto_timestamp("aired_to", proto_timestamp))
                .transpose()?,
        ),
        None => (None, None),
    };

    let (score_weighted, score_mean, score_median) = match score {
        Some(scores) => (
            scores.weighted.map(f64::from),
            scores.mean.map(f64::from),
            scores.median.map(f64::from),
        ),
        None => (None, None, None),
    };

    let details = build_anime_details(
        titles,
        synonyms,
        build_defined_term_inputs("genre", genres)?,
        build_defined_term_inputs("tag", tags)?,
        build_defined_term_inputs("demographic", demographics)?,
        build_defined_term_inputs("content_warning", content_warnings)?,
        build_theme_inputs(themes)?,
        images,
    );

    let schedule_and_stats = build_schedule_and_stats(
        opening_themes,
        ending_themes,
        trailers,
        external_sources,
        streaming_sources,
        statistics,
        broadcast,
        hiatus,
    )?;
    if !related_anime.is_empty() {
        return Err(Status::invalid_argument(format!(
            "anime.related_anime holds {} relation types, but it is built when the work is read; \
             send each provider's related links as relation_claims",
            related_anime.len()
        )));
    }
    let relations_and_graph =
        build_relations_and_graph(relations, related_source_material, companies)?;

    Ok(SaveAnimeInput {
        anime_id,
        expected_version,
        title,
        title_english,
        title_japanese,
        anime_type,
        status: anime_status,
        rating: anime_rating,
        season: anime_season,
        source_material: anime_source_material,
        year: release_year,
        month: release_month,
        episode_count,
        duration_seconds,
        is_nsfw,
        country_of_origin,
        aired_from,
        aired_to,
        score_weighted,
        score_mean,
        score_median,
        merged_record_hash,
        merge_version,
        traceparent,
        page_sources,
        partial_page_sources,
        details,
        schedule_and_stats,
        relations_and_graph,
        episodes: mapped_episodes,
    })
}

/// Converts one list field's defined terms to save inputs.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for the first defined term [`build_defined_term_input`] refuses.
pub(crate) fn build_defined_term_inputs(
    field_name: &str,
    defined_terms: Vec<DefinedTerm>,
) -> Result<Vec<DefinedTermInput>, Status> {
    defined_terms
        .into_iter()
        .map(|defined_term| build_defined_term_input(field_name, defined_term))
        .collect()
}

/// Converts one defined term to its save input.
///
/// The merge gives every defined term a key and a rank, so one without them is refused rather
/// than stored under a made-up key.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` naming the field and the defined term when its key or rank is
/// missing, or its rank does not fit a `smallint`.
fn build_defined_term_input(
    field_name: &str,
    defined_term: DefinedTerm,
) -> Result<DefinedTermInput, Status> {
    let DefinedTerm {
        name,
        key,
        provider_rank,
    } = defined_term;
    let key = key
        .filter(|term_key| !term_key.trim().is_empty())
        .ok_or_else(|| {
            Status::invalid_argument(format!(
                "{field_name} {name:?} has no key; the merge sets one for every defined term"
            ))
        })?;
    let provider_rank = provider_rank.ok_or_else(|| {
        Status::invalid_argument(format!(
            "{field_name} {key:?} has no provider_rank; the merge sets one for every defined term"
        ))
    })?;
    let provider_rank = i16::try_from(provider_rank).map_err(|_| {
        Status::invalid_argument(format!(
            "{field_name} {key:?} has provider_rank {provider_rank}; it must be between 1 and {}",
            i16::MAX
        ))
    })?;
    Ok(DefinedTermInput {
        key,
        name,
        provider_rank,
    })
}

/// Converts a work's themes to save inputs, each a defined term with its description.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for the first theme [`build_defined_term_input`] refuses.
fn build_theme_inputs(themes: Vec<ThemeEntry>) -> Result<Vec<AnimeThemeInput>, Status> {
    themes
        .into_iter()
        .map(
            |ThemeEntry {
                 name,
                 description,
                 key,
                 provider_rank,
             }| {
                let defined_term = build_defined_term_input(
                    "theme",
                    DefinedTerm {
                        name,
                        key,
                        provider_rank,
                    },
                )?;
                Ok(AnimeThemeInput {
                    defined_term,
                    description,
                })
            },
        )
        .collect()
}

/// Builds a defined term as the merge sends it, for unit tests across the crate.
#[cfg(test)]
pub(crate) fn build_test_defined_term(key: &str, name: &str, provider_rank: i32) -> DefinedTerm {
    DefinedTerm {
        name: name.to_owned(),
        key: Some(key.to_owned()),
        provider_rank: Some(provider_rank),
    }
}

/// Sorts a list field's defined terms by key, then name, so the change hash ignores their order.
pub(crate) fn sort_defined_terms(defined_terms: &mut [DefinedTerm]) {
    defined_terms.sort_by(|left_term, right_term| {
        (&left_term.key, &left_term.name).cmp(&(&right_term.key, &right_term.name))
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Maps the eight ECHO-100 detail collections into AnimeDetailsInput"
)]
/// Collects a work's titles, names, classification, themes and images for the save.
fn build_anime_details(
    titles: std::collections::BTreeMap<String, String>,
    synonyms: Vec<String>,
    genres: Vec<DefinedTermInput>,
    tags: Vec<DefinedTermInput>,
    demographics: Vec<DefinedTermInput>,
    content_warnings: Vec<DefinedTermInput>,
    themes: Vec<AnimeThemeInput>,
    images: Option<AnimeImages>,
) -> AnimeDetailsInput {
    let mapped_titles = titles
        .into_iter()
        .map(|(language, title)| AnimeTitleInput { language, title })
        .collect();
    let mapped_images = match images {
        Some(AnimeImages {
            covers,
            posters,
            banners,
        }) => covers
            .into_iter()
            .map(|url| ("cover", url))
            .chain(posters.into_iter().map(|url| ("poster", url)))
            .chain(banners.into_iter().map(|url| ("banner", url)))
            .map(|(image_type, url)| AnimeImageInput {
                image_type: image_type.to_owned(),
                url,
            })
            .collect(),
        None => Vec::new(),
    };

    AnimeDetailsInput {
        titles: mapped_titles,
        synonyms,
        genres,
        tags,
        demographics,
        content_warnings,
        themes,
        images: mapped_images,
    }
}

/// Computes the change hash of a work save as a SHA-256 hex digest.
///
/// The hash covers the canonical [`Anime`], its sorted [`RelationClaim`] list and its sorted
/// episode list, so a save whose hash matches the stored one changes nothing. `relation_claims`
/// holds only the claims the save stores, without those [`map_relation_claims`] left out. A
/// claim's target page and an episode's pages count by their page keys alone: the save stores a
/// listed page's URL and title only while the page has none, so a changed URL or title changes
/// nothing stored. A claim also counts whether it gives a title at all, so the first title known
/// for a page that no work holds is still stored. The AI-only fields are cleared, since the save
/// never writes them.
#[must_use]
pub fn compute_save_record_hash(
    anime: &Anime,
    relation_claims: &[RelationClaim],
    episodes: &[EpisodeReference],
) -> String {
    let mut canonical_anime = anime.clone();
    canonical_anime.synopsis = None;
    canonical_anime.plot = None;
    canonical_anime.setting = None;
    canonical_anime.spoilers = None;
    canonical_anime.atmosphere.clear();
    canonical_anime.mood.clear();
    for terms in [
        &mut canonical_anime.content_warnings,
        &mut canonical_anime.demographics,
        &mut canonical_anime.genres,
        &mut canonical_anime.tags,
    ] {
        sort_defined_terms(terms);
    }
    canonical_anime
        .themes
        .sort_by(|left, right| (&left.key, &left.name).cmp(&(&right.key, &right.name)));
    canonical_anime.sources.sort();
    canonical_anime.partial_sources.sort();
    canonical_anime.synonyms.sort();

    let mut canonical_claims = relation_claims.to_vec();
    for claim in &mut canonical_claims {
        claim.source.clear();
        if !claim.title.is_empty() {
            "titled".clone_into(&mut claim.title);
        }
    }
    canonical_claims.sort_by(|left, right| {
        let left_target = left.target_page.as_ref().map(|page| {
            (
                page.provider.as_str(),
                page.entity_type,
                page.address.as_str(),
            )
        });
        let right_target = right.target_page.as_ref().map(|page| {
            (
                page.provider.as_str(),
                page.entity_type,
                page.address.as_str(),
            )
        });
        (&left.provider, left.relation_type, left_target).cmp(&(
            &right.provider,
            right.relation_type,
            right_target,
        ))
    });

    let mut hasher = Sha256::new();
    let anime_bytes = canonical_anime.encode_to_vec();
    hasher.update(anime_bytes.len().to_be_bytes());
    hasher.update(&anime_bytes);
    for claim in &canonical_claims {
        let claim_bytes = claim.encode_to_vec();
        hasher.update(claim_bytes.len().to_be_bytes());
        hasher.update(&claim_bytes);
    }

    let mut canonical_episodes = episodes.to_vec();
    for episode in &mut canonical_episodes {
        for page_source in &mut episode.page_sources {
            page_source.source.clear();
            page_source.title.clear();
        }
        episode.page_sources.sort_by(|left, right| {
            let left_key = left
                .page_key
                .as_ref()
                .map(|page_key| (&page_key.provider, page_key.entity_type, &page_key.address));
            let right_key = right
                .page_key
                .as_ref()
                .map(|page_key| (&page_key.provider, page_key.entity_type, &page_key.address));
            left_key.cmp(&right_key)
        });
        episode
            .list_entries
            .sort_by(|left, right| left.provider.cmp(&right.provider));
    }
    canonical_episodes.sort_by(|left, right| left.episode_id.cmp(&right.episode_id));
    for episode in &canonical_episodes {
        let episode_bytes = episode.encode_to_vec();
        hasher.update(episode_bytes.len().to_be_bytes());
        hasher.update(&episode_bytes);
    }
    format!("{ANIME_HASH_FORMAT}:{:x}", hasher.finalize())
}

/// Converts a protobuf `Timestamp` field into a UTC timestamp.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` naming `field_name` when the time is out of range.
pub(crate) fn parse_proto_timestamp(
    field_name: &str,
    proto_timestamp: prost_types::Timestamp,
) -> Result<DateTime<Utc>, Status> {
    let nanos = u32::try_from(proto_timestamp.nanos)
        .map_err(|_| Status::invalid_argument(format!("{field_name}.nanos is invalid")))?;
    DateTime::<Utc>::from_timestamp(proto_timestamp.seconds, nanos)
        .ok_or_else(|| Status::invalid_argument(format!("{field_name} is out of range")))
}

/// Checks that a work's entity type is `ANIME`.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for any other entity type.
fn validate_entity_type(enum_number: i32) -> Result<(), Status> {
    let Ok(entity_type) = EntityType::try_from(enum_number) else {
        return Err(Status::invalid_argument(format!(
            "unknown EntityType number {enum_number}"
        )));
    };
    match entity_type {
        EntityType::Unspecified | EntityType::Anime => Ok(()),
        EntityType::Character | EntityType::Episode => Err(Status::invalid_argument(
            "SaveAnime requires an ANIME entity_type",
        )),
    }
}

/// Converts an `AnimeType` enum number into its lookup text.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value.
fn map_anime_type(enum_number: i32) -> Result<&'static str, Status> {
    let Ok(anime_type) = AnimeType::try_from(enum_number) else {
        return Err(Status::invalid_argument(format!(
            "unknown AnimeType number {enum_number}"
        )));
    };
    anime_type
        .find_lookup_text()
        .ok_or_else(|| Status::invalid_argument("anime.type must be specified"))
}

/// Converts an `AnimeStatus` enum number into its lookup text.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value.
fn map_anime_status(enum_number: i32) -> Result<&'static str, Status> {
    let Ok(anime_status) = AnimeStatus::try_from(enum_number) else {
        return Err(Status::invalid_argument(format!(
            "unknown AnimeStatus number {enum_number}"
        )));
    };
    anime_status
        .find_lookup_text()
        .ok_or_else(|| Status::invalid_argument("anime.status must be specified"))
}

/// Converts an `AnimeRating` enum number into its lookup text.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value.
fn map_anime_rating(enum_number: i32) -> Result<&'static str, Status> {
    let Ok(anime_rating) = AnimeRating::try_from(enum_number) else {
        return Err(Status::invalid_argument(format!(
            "unknown AnimeRating number {enum_number}"
        )));
    };
    let known_rating = if anime_rating == AnimeRating::Unspecified {
        AnimeRating::Unknown
    } else {
        anime_rating
    };
    known_rating
        .find_lookup_text()
        .ok_or_else(|| Status::internal("AnimeRating::Unknown has no lookup text"))
}

/// Converts an `AnimeSeason` enum number into its lookup text.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value.
fn map_anime_season(enum_number: i32) -> Result<&'static str, Status> {
    let Ok(anime_season) = AnimeSeason::try_from(enum_number) else {
        return Err(Status::invalid_argument(format!(
            "unknown AnimeSeason number {enum_number}"
        )));
    };
    anime_season
        .find_lookup_text()
        .ok_or_else(|| Status::invalid_argument("anime.season must be specified when set"))
}

/// Converts a `SourceMaterialType` enum number into its lookup text.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value.
pub(crate) fn map_source_material_type(enum_number: i32) -> Result<&'static str, Status> {
    let Ok(source_material) = SourceMaterialType::try_from(enum_number) else {
        return Err(Status::invalid_argument(format!(
            "unknown SourceMaterialType number {enum_number}"
        )));
    };
    source_material
        .find_lookup_text()
        .ok_or_else(|| Status::invalid_argument("anime.source_material must be specified when set"))
}

#[cfg(test)]
mod tests {
    use echora_domain::{PageKey, Provider};
    use postgres_db::PageSource;
    use tonic::Code;
    use url::Url;

    use super::*;
    use uuid::Uuid;

    #[test]
    fn build_defined_term_inputs_defined_term_with_key_and_rank_maps_to_save_input() {
        assert_eq!(
            build_defined_term_inputs("genre", vec![build_test_defined_term("scifi", "Sci-Fi", 1)])
                .expect("a term with a key and a rank maps"),
            vec![DefinedTermInput {
                key: "scifi".to_owned(),
                name: "Sci-Fi".to_owned(),
                provider_rank: 1,
            }]
        );
    }

    #[test]
    fn build_defined_term_inputs_missing_key_or_rank_or_oversized_rank_is_refused() {
        for (term, expected_message) in [
            (
                DefinedTerm {
                    name: "Sci-Fi".to_owned(),
                    key: None,
                    provider_rank: Some(1),
                },
                "genre \"Sci-Fi\" has no key",
            ),
            (
                DefinedTerm {
                    name: "Sci-Fi".to_owned(),
                    key: Some("  ".to_owned()),
                    provider_rank: Some(1),
                },
                "genre \"Sci-Fi\" has no key",
            ),
            (
                DefinedTerm {
                    name: "Sci-Fi".to_owned(),
                    key: Some("scifi".to_owned()),
                    provider_rank: None,
                },
                "genre \"scifi\" has no provider_rank",
            ),
            (
                build_test_defined_term("scifi", "Sci-Fi", 40_000),
                "genre \"scifi\" has provider_rank 40000; it must be between 1 and 32767",
            ),
            (
                build_test_defined_term("scifi", "Sci-Fi", -40_000),
                "genre \"scifi\" has provider_rank -40000; it must be between 1 and 32767",
            ),
        ] {
            let status =
                build_defined_term_inputs("genre", vec![term]).expect_err("the term is refused");
            assert_eq!(status.code(), Code::InvalidArgument);
            assert!(
                status.message().contains(expected_message),
                "{} should contain {expected_message}",
                status.message()
            );
        }
    }

    #[test]
    fn build_theme_inputs_theme_without_key_is_refused() {
        let status = build_theme_inputs(vec![ThemeEntry {
            name: "Space".to_owned(),
            ..ThemeEntry::default()
        }])
        .expect_err("a theme without a key is refused");

        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains("theme \"Space\" has no key"));
    }

    #[test]
    fn compute_save_record_hash_reordered_images_change_hash() {
        let build_anime_with_covers = |covers: [&str; 2]| Anime {
            images: Some(AnimeImages {
                covers: covers.map(str::to_owned).into(),
                ..AnimeImages::default()
            }),
            ..build_valid_anime()
        };

        assert_ne!(
            compute_save_record_hash(&build_anime_with_covers(["a.jpg", "b.jpg"]), &[], &[]),
            compute_save_record_hash(&build_anime_with_covers(["b.jpg", "a.jpg"]), &[], &[])
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one test covers the order of every hashed list and the episode page URLs"
    )]
    fn compute_save_record_hash_list_order_and_episode_page_urls_keep_hash() {
        use crate::service::shared_proto::v1::{
            EntityType, EpisodeListEntry, PageKey, PageSource as ProtoPageSource,
        };

        let mut first_anime = Anime {
            title: "Monster".to_owned(),
            r#type: AnimeType::Tv as i32,
            status: AnimeStatus::Finished as i32,
            genres: vec![
                build_test_defined_term("thriller", "Thriller", 1),
                build_test_defined_term("drama", "Drama", 1),
            ],
            themes: ["travel", "school"]
                .map(|theme_key| ThemeEntry {
                    name: theme_key.to_owned(),
                    key: Some(theme_key.to_owned()),
                    provider_rank: Some(1),
                    description: None,
                })
                .into(),
            ..Anime::default()
        };
        let mut second_anime = first_anime.clone();
        second_anime.genres.reverse();
        second_anime.themes.reverse();

        let first_episodes = vec![EpisodeReference {
            episode_id: "01950000-0000-7000-8000-000000000001".to_owned(),
            episode_number: 1,
            title: "Ep 1".to_owned(),
            page_sources: vec![
                ProtoPageSource {
                    page_key: Some(PageKey {
                        provider: "mal".to_owned(),
                        entity_type: EntityType::Episode as i32,
                        address: "21:1".to_owned(),
                    }),
                    source: String::new(),
                    title: String::new(),
                },
                ProtoPageSource {
                    page_key: Some(PageKey {
                        provider: "anilist".to_owned(),
                        entity_type: EntityType::Episode as i32,
                        address: "2".to_owned(),
                    }),
                    source: String::new(),
                    title: String::new(),
                },
            ],
            list_entries: vec![
                EpisodeListEntry {
                    provider: "mal".to_owned(),
                    ..EpisodeListEntry::default()
                },
                EpisodeListEntry {
                    provider: "anilist".to_owned(),
                    ..EpisodeListEntry::default()
                },
            ],
        }];
        let mut second_episodes = first_episodes.clone();
        second_episodes[0].page_sources.reverse();
        second_episodes[0].list_entries.reverse();
        second_episodes[0].page_sources[0].source =
            "https://anilist.co/anime/21/episodes/2".to_owned();
        second_episodes[0].page_sources[1].title = "Renamed episode".to_owned();

        assert_eq!(
            compute_save_record_hash(&first_anime, &[], &first_episodes),
            compute_save_record_hash(&second_anime, &[], &second_episodes)
        );
        let mut anime_with_ai_fields = first_anime.clone();
        anime_with_ai_fields.synopsis = Some("A surgeon hunts the boy he saved.".to_owned());
        anime_with_ai_fields.plot = Some("Slow-burn thriller.".to_owned());
        anime_with_ai_fields.setting = Some("Post-reunification Germany.".to_owned());
        anime_with_ai_fields.spoilers = Some("Johan's hospital bed is empty.".to_owned());
        anime_with_ai_fields.atmosphere = vec!["bleak noir".to_owned()];
        anime_with_ai_fields.mood = vec!["unsettling".to_owned()];
        assert_eq!(
            compute_save_record_hash(&first_anime, &[], &first_episodes),
            compute_save_record_hash(&anime_with_ai_fields, &[], &first_episodes)
        );
        let relation_claims = vec![
            RelationClaim {
                provider: "mal".to_owned(),
                relation_type: 1,
                target_page: Some(PageKey {
                    provider: "mal".to_owned(),
                    entity_type: EntityType::Anime as i32,
                    address: "2".to_owned(),
                }),
                ..RelationClaim::default()
            },
            RelationClaim {
                provider: "anilist".to_owned(),
                relation_type: 2,
                ..RelationClaim::default()
            },
        ];
        let mut reversed_claims = relation_claims.clone();
        reversed_claims.reverse();
        assert_eq!(
            compute_save_record_hash(&first_anime, &relation_claims, &first_episodes),
            compute_save_record_hash(&first_anime, &reversed_claims, &first_episodes)
        );
        assert_ne!(
            compute_save_record_hash(&first_anime, &relation_claims, &first_episodes),
            compute_save_record_hash(&first_anime, &[], &first_episodes)
        );
        first_anime.title.push('!');
        assert_ne!(
            compute_save_record_hash(&first_anime, &[], &first_episodes),
            compute_save_record_hash(&second_anime, &[], &second_episodes)
        );
    }

    #[test]
    fn compute_save_record_hash_reworded_claim_title_or_url_keeps_hash() {
        let anime = build_valid_anime();
        let compute_claim_hash = |title: &str, source: &str| {
            let claim = RelationClaim {
                provider: "mal".to_owned(),
                relation_type: 1,
                title: title.to_owned(),
                source: source.to_owned(),
                ..RelationClaim::default()
            };
            compute_save_record_hash(&anime, &[claim], &[])
        };
        let titled_hash =
            compute_claim_hash("One Piece Film: Red", "https://myanimelist.net/anime/2");
        assert_eq!(
            titled_hash,
            compute_claim_hash("Film Red", "https://myanimelist.net/anime/2/Film_Red")
        );
        assert_ne!(
            titled_hash,
            compute_claim_hash("", "https://myanimelist.net/anime/2"),
            "the first title known for a page must reach the save"
        );
    }

    fn build_valid_anime() -> Anime {
        Anime {
            title: "Monster".to_owned(),
            r#type: AnimeType::Tv as i32,
            status: AnimeStatus::Finished as i32,
            ..Anime::default()
        }
    }

    #[test]
    fn build_save_anime_input_invalid_field_returns_invalid_argument() {
        use crate::service::shared_proto::v1::AiredDates;

        let invalid_id_status = build_save_anime_input(
            SaveAnimeRequest {
                anime_id: "not-a-uuid".to_owned(),
                expected_version: 1,
                anime: Some(build_valid_anime()),
                merge_version: 1,
                ..SaveAnimeRequest::default()
            },
            None,
        )
        .expect_err("an invalid work ID must be refused");
        assert_eq!(invalid_id_status.code(), Code::InvalidArgument);

        let breaking_changes: Vec<fn(&mut Anime)> = vec![
            |anime| anime.entity_type = 999,
            |anime| anime.entity_type = EntityType::Episode as i32,
            |anime| anime.r#type = 999,
            |anime| anime.r#type = AnimeType::Unspecified as i32,
            |anime| anime.status = 999,
            |anime| anime.status = AnimeStatus::Unspecified as i32,
            |anime| anime.rating = Some(999),
            |anime| anime.season = Some(999),
            |anime| anime.season = Some(AnimeSeason::Unspecified as i32),
            |anime| anime.source_material = Some(999),
            |anime| anime.source_material = Some(SourceMaterialType::Unspecified as i32),
            |anime| anime.year = Some(70_000),
            |anime| anime.month = Some(70_000),
            |anime| anime.id = Uuid::now_v7().to_string(),
            |anime| anime.id = "not-a-uuid".to_owned(),
            |anime| {
                anime.aired_dates = Some(AiredDates {
                    aired_from: Some(prost_types::Timestamp {
                        seconds: 0,
                        nanos: -1,
                    }),
                    aired_to: None,
                });
            },
            |anime| {
                anime.aired_dates = Some(AiredDates {
                    aired_from: None,
                    aired_to: Some(prost_types::Timestamp {
                        seconds: i64::MAX,
                        nanos: 0,
                    }),
                });
            },
        ];
        for break_rule in breaking_changes {
            let mut broken_anime = build_valid_anime();
            break_rule(&mut broken_anime);

            let status = build_save_anime_input(
                SaveAnimeRequest {
                    anime_id: Uuid::now_v7().to_string(),
                    expected_version: 1,
                    anime: Some(broken_anime),
                    merge_version: 1,
                    ..SaveAnimeRequest::default()
                },
                None,
            )
            .expect_err("an invalid work must be refused");

            assert_eq!(status.code(), Code::InvalidArgument);
        }

        let anime_id = Uuid::now_v7();
        let matching_id_input = build_save_anime_input(
            SaveAnimeRequest {
                anime_id: anime_id.to_string(),
                expected_version: 1,
                anime: Some(Anime {
                    id: anime_id.to_string(),
                    ..build_valid_anime()
                }),
                merge_version: 1,
                ..SaveAnimeRequest::default()
            },
            None,
        )
        .expect("a work whose ID matches the request is saved");
        assert_eq!(matching_id_input.anime_id, anime_id);
    }

    async fn assert_lookup_values_exist(
        pool: &sqlx::PgPool,
        lookup_table: &str,
        lookup_texts: Vec<&str>,
    ) {
        for lookup_text in lookup_texts {
            let is_stored: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
                "SELECT EXISTS(SELECT 1 FROM {lookup_table} WHERE value = $1)"
            )))
            .bind(lookup_text)
            .fetch_one(pool)
            .await
            .expect("query the lookup table");
            assert!(is_stored, "{lookup_table} lacks {lookup_text:?}");
        }
    }

    fn map_every_enum_number(
        map_enum_number: fn(i32) -> Result<&'static str, Status>,
    ) -> Vec<&'static str> {
        (0..64)
            .filter_map(|enum_number| map_enum_number(enum_number).ok())
            .collect()
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn lookup_text_every_proto_enum_value_exists_in_lookup_table(pool: sqlx::PgPool) {
        let type_texts = map_every_enum_number(map_anime_type);
        let status_texts = map_every_enum_number(map_anime_status);
        let rating_texts = map_every_enum_number(map_anime_rating);
        let season_texts = map_every_enum_number(map_anime_season);
        let source_material_texts = map_every_enum_number(map_source_material_type);

        assert_eq!(type_texts.len(), AnimeType::Other as usize);
        assert_eq!(status_texts.len(), AnimeStatus::Cancelled as usize);
        assert_eq!(season_texts.len(), AnimeSeason::Winter as usize);
        let accepted_entity_types = map_every_enum_number(|enum_number| {
            validate_entity_type(enum_number).map(|()| "ANIME")
        });
        assert_eq!(accepted_entity_types.len(), 2);
        assert_lookup_values_exist(&pool, "anime_type", type_texts).await;
        assert_lookup_values_exist(&pool, "anime_status", status_texts).await;
        assert_lookup_values_exist(&pool, "anime_rating", rating_texts).await;
        assert_lookup_values_exist(&pool, "anime_season", season_texts).await;
        assert_lookup_values_exist(&pool, "source_material_type", source_material_texts).await;
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one test maps every enum, date, score and detail list of a full work"
    )]
    fn build_save_anime_input_maps_all_enums_dates_and_scores() {
        use std::collections::BTreeMap;

        use crate::service::shared_proto::v1::{
            AiredDates, AnimeImages, ScoreCalculations, ThemeEntry,
        };

        let mut titles = BTreeMap::new();
        titles.insert("de".to_owned(), "Monster".to_owned());

        let anime = Anime {
            title: "Monster".to_owned(),
            r#type: AnimeType::Tv as i32,
            status: AnimeStatus::Ongoing as i32,
            rating: Some(AnimeRating::Pg13 as i32),
            season: Some(AnimeSeason::Spring as i32),
            source_material: Some(SourceMaterialType::Koma4 as i32),
            year: Some(2004),
            month: Some(4),
            episode_count: 74,
            duration_seconds: Some(1440),
            is_nsfw: Some(false),
            country_of_origin: Some("JP".to_owned()),
            titles,
            synonyms: vec!["MONSTER".to_owned()],
            genres: vec![
                build_test_defined_term("drama", "Drama", 1),
                build_test_defined_term("mystery", "Mystery", 2),
            ],
            tags: vec![build_test_defined_term("crime", "Crime", 103)],
            demographics: vec![build_test_defined_term("seinen", "Seinen", 1)],
            content_warnings: vec![build_test_defined_term("violence", "Violence", 7)],
            themes: vec![ThemeEntry {
                name: "Psychological".to_owned(),
                description: Some("Mind games".to_owned()),
                key: Some("psychological".to_owned()),
                provider_rank: Some(2),
            }],
            images: Some(AnimeImages {
                covers: vec!["https://example.com/cover.jpg".to_owned()],
                posters: vec!["https://example.com/poster.jpg".to_owned()],
                banners: vec!["https://example.com/banner.jpg".to_owned()],
            }),
            aired_dates: Some(AiredDates {
                aired_from: Some(prost_types::Timestamp {
                    seconds: 1_081_296_000,
                    nanos: 0,
                }),
                aired_to: None,
            }),
            score: Some(ScoreCalculations {
                weighted: Some(8.5),
                mean: Some(8.4),
                median: Some(9.0),
            }),
            partial_sources: vec![
                "https://myanimelist.net/anime/19/Monster".to_owned(),
                "https://myanimelist.net/manga/1".to_owned(),
            ],
            ..Anime::default()
        };
        let input = (build_save_anime_input(
            SaveAnimeRequest {
                anime_id: Uuid::now_v7().to_string(),
                expected_version: 2,
                anime: Some(anime),
                merge_version: 7,
                ..SaveAnimeRequest::default()
            },
            None,
        ))
        .expect("valid anime should map");
        assert_eq!(input.anime_type, "TV");
        assert_eq!(input.status, "ONGOING");
        assert_eq!(input.rating, "PG-13 - Teens 13 or older");
        assert_eq!(input.season.as_deref(), Some("SPRING"));
        assert_eq!(input.source_material.as_deref(), Some("4-KOMA"));
        assert_eq!(input.year, Some(2004));
        assert_eq!(input.month, Some(4));
        assert_eq!(input.score_weighted, Some(8.5));
        assert!(input.aired_from.is_some());
        assert_eq!(input.details.titles.len(), 1);
        assert_eq!(input.details.titles[0].language, "de");
        assert_eq!(input.details.synonyms, vec!["MONSTER"]);
        let list_keys_and_ranks = |defined_terms: &[DefinedTermInput]| -> Vec<(String, i16)> {
            defined_terms
                .iter()
                .map(|defined_term| (defined_term.key.clone(), defined_term.provider_rank))
                .collect()
        };
        assert_eq!(
            list_keys_and_ranks(&input.details.genres),
            vec![("drama".to_owned(), 1), ("mystery".to_owned(), 2)]
        );
        assert_eq!(
            list_keys_and_ranks(&input.details.tags),
            vec![("crime".to_owned(), 103)]
        );
        assert_eq!(
            list_keys_and_ranks(&input.details.demographics),
            vec![("seinen".to_owned(), 1)]
        );
        assert_eq!(
            list_keys_and_ranks(&input.details.content_warnings),
            vec![("violence".to_owned(), 7)]
        );
        assert_eq!(
            input.details.themes,
            [AnimeThemeInput {
                defined_term: DefinedTermInput {
                    key: "psychological".to_owned(),
                    name: "Psychological".to_owned(),
                    provider_rank: 2,
                },
                description: Some("Mind games".to_owned()),
            }]
        );
        assert_eq!(input.details.images.len(), 3);
        assert_eq!(input.details.images[0].image_type, "cover");
        assert_eq!(input.details.images[1].image_type, "poster");
        assert_eq!(input.details.images[2].image_type, "banner");
        assert_eq!(
            input.partial_page_sources,
            vec![PageSource {
                page_key: PageKey::new(Provider::Mal, DbEntityType::Anime, "19")
                    .expect("valid page key"),
                source: Some(
                    Url::parse("https://myanimelist.net/anime/19/Monster").expect("valid URL")
                ),
                title: None,
            }]
        );
    }

    #[test]
    fn build_save_anime_input_rejects_non_positive_merge_version() {
        for invalid_version in [0, -1] {
            let err = build_save_anime_input(
                SaveAnimeRequest {
                    anime_id: Uuid::now_v7().to_string(),
                    expected_version: 0,
                    anime: Some(Anime::default()),
                    merge_version: invalid_version,
                    ..SaveAnimeRequest::default()
                },
                None,
            )
            .expect_err("non-positive merge_version must fail");
            assert_eq!(err.code(), tonic::Code::InvalidArgument);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one record fills every hashed field of a work, its relations and its episodes"
    )]
    fn compute_save_record_hash_filled_work_keeps_fixed_hash() {
        use std::collections::BTreeMap;

        use crate::service::shared_proto::v1::{
            AiredDates, AnimeHiatus, AnimeRelationType, Broadcast, CompanyEntry, CompanyRole,
            ContextualRank, EpisodeListEntry, EpisodeRange, ExternalLink, PageKey as ProtoPageKey,
            PageSource as ProtoPageSource, ProductionStaff, RelatedAnime, RelatedAnimeList,
            RelatedSourceMaterial, RelatedSourceMaterialList, ScoreCalculations, StaffMember,
            StaffMemberList, Statistics, StreamingEntry, ThemeSong, TrailerEntry,
        };

        let premiere = prost_types::Timestamp {
            seconds: 1_081_267_200,
            nanos: 0,
        };
        let finale = prost_types::Timestamp {
            seconds: 1_127_836_800,
            nanos: 0,
        };
        let anime = Anime {
            country_of_origin: Some("JP".to_owned()),
            duration_seconds: Some(1440),
            episode_count: 74,
            id: "01950000-0000-7000-8000-000000000001".to_owned(),
            entity_type: EntityType::Anime as i32,
            month: Some(4),
            is_nsfw: Some(true),
            rating: Some(AnimeRating::Rplus as i32),
            season: Some(AnimeSeason::Spring as i32),
            source_material: Some(SourceMaterialType::Manga as i32),
            status: AnimeStatus::Finished as i32,
            synopsis: Some("A surgeon hunts a killer he once saved.".to_owned()),
            title: "Monster".to_owned(),
            title_english: Some("Naoki Urasawa's Monster".to_owned()),
            title_japanese: Some("モンスター".to_owned()),
            r#type: AnimeType::Tv as i32,
            year: Some(2004),
            content_warnings: vec![build_test_defined_term("violence", "Violence", 1)],
            demographics: vec![build_test_defined_term("seinen", "Seinen", 1)],
            ending_themes: vec![ThemeSong {
                title: "For the Love of Life".to_owned(),
                artist: Some("David Sylvian".to_owned()),
                episodes: vec![EpisodeRange {
                    range_start: 1,
                    range_end: Some(32),
                }],
            }],
            genres: vec![build_test_defined_term("drama", "Drama", 1)],
            opening_themes: vec![ThemeSong {
                title: "Grain".to_owned(),
                artist: Some("Kuniaki Haishima".to_owned()),
                episodes: vec![EpisodeRange {
                    range_start: 1,
                    range_end: Some(74),
                }],
            }],
            related_anime: BTreeMap::from([(
                "OTHER".to_owned(),
                RelatedAnimeList {
                    items: vec![RelatedAnime {
                        title: "Pluto".to_owned(),
                        r#type: AnimeType::Ona as i32,
                        sources: vec!["https://myanimelist.net/anime/35737".to_owned()],
                        status: Some(AnimeStatus::Finished as i32),
                        year: Some(2023),
                        score: Some(8.5),
                        images: vec!["https://example.com/pluto.jpg".to_owned()],
                        episode_count: Some(8),
                    }],
                },
            )]),
            related_source_material: BTreeMap::from([(
                "ADAPTATION".to_owned(),
                RelatedSourceMaterialList {
                    items: vec![RelatedSourceMaterial {
                        title: "Monster".to_owned(),
                        r#type: SourceMaterialType::Manga as i32,
                        sources: vec!["https://myanimelist.net/manga/1".to_owned()],
                        status: Some(AnimeStatus::Finished as i32),
                        score: Some(9.25),
                        images: vec!["https://example.com/manga.jpg".to_owned()],
                        chapters: Some(162),
                        volumes: Some(18),
                    }],
                },
            )]),
            sources: vec!["https://myanimelist.net/anime/19/Monster".to_owned()],
            streaming_sources: vec![StreamingEntry {
                platform: "netflix".to_owned(),
                source: "https://www.netflix.com/title/1".to_owned(),
                region: Some("US".to_owned()),
                is_free: Some(true),
                is_premium_required: Some(true),
                has_dub: Some(true),
                subtitle_languages: vec!["en".to_owned()],
            }],
            synonyms: vec!["MONSTER".to_owned()],
            tags: vec![build_test_defined_term("medicine", "Medicine", 1)],
            themes: vec![ThemeEntry {
                name: "Psychological".to_owned(),
                description: Some("Plays on the mind".to_owned()),
                key: Some("psychological".to_owned()),
                provider_rank: Some(2),
            }],
            trailers: vec![TrailerEntry {
                source: Some("https://www.youtube.com/watch?v=1".to_owned()),
                title: Some("Trailer".to_owned()),
                thumbnail_source: Some("https://example.com/trailer.jpg".to_owned()),
            }],
            aired_dates: Some(AiredDates {
                aired_from: Some(premiere),
                aired_to: Some(finale),
            }),
            broadcast: Some(Broadcast {
                day: Some(2),
                timezone: Some("Asia/Tokyo".to_owned()),
                jp_time: Some("00:26".to_owned()),
                sub_time: Some("01:00".to_owned()),
                dub_time: Some("02:00".to_owned()),
                sub_delay_days: Some(1),
                dub_delay_days: Some(14),
                premiere_jp: Some(premiere),
                premiere_sub: Some(premiere),
                premiere_dub: Some(premiere),
                next_episode_at: Some(finale),
                next_episode_number: Some(74),
            }),
            external_sources: vec![ExternalLink {
                platform: "official_site".to_owned(),
                source: "https://www.ntv.co.jp/monster/".to_owned(),
                label: Some("Official Site".to_owned()),
                language: Some("ja".to_owned()),
            }],
            images: Some(AnimeImages {
                covers: vec!["https://example.com/cover.jpg".to_owned()],
                posters: vec!["https://example.com/poster.jpg".to_owned()],
                banners: vec!["https://example.com/banner.jpg".to_owned()],
            }),
            score: Some(ScoreCalculations {
                weighted: Some(8.75),
                mean: Some(8.5),
                median: Some(8.25),
            }),
            production_staff: Some(ProductionStaff {
                roles: BTreeMap::from([(
                    "director".to_owned(),
                    StaffMemberList {
                        items: vec![StaffMember {
                            staff_ids: BTreeMap::from([("mal".to_owned(), 5112)]),
                            name: "Masayuki Kojima".to_owned(),
                            native_name: Some("小島 正幸".to_owned()),
                            role: "Director".to_owned(),
                            image: Some("https://example.com/kojima.jpg".to_owned()),
                            biography: Some("Director from Yamanashi".to_owned()),
                            birth_date: Some("1961-03-06".to_owned()),
                            hometown: Some("Yamanashi".to_owned()),
                            primary_occupations: vec!["Director".to_owned()],
                            years_active: vec![1986],
                            gender: Some("Male".to_owned()),
                            blood_type: Some("A".to_owned()),
                            community_favorites: Some(100),
                        }],
                    },
                )]),
            }),
            statistics: BTreeMap::from([(
                "mal".to_owned(),
                Statistics {
                    score: Some(8.75),
                    scored_by: Some(300_000),
                    rank: Some(25),
                    popularity: Some(130),
                    members: Some(1_000_000),
                    favorites: Some(50_000),
                    contextual_ranks: vec![ContextualRank {
                        rank: 3,
                        context: "highest rated".to_owned(),
                        format: Some("TV".to_owned()),
                        year: Some(2004),
                        season: Some("SPRING".to_owned()),
                        is_all_time: Some(true),
                    }],
                },
            )]),
            hiatus: Some(AnimeHiatus {
                reason: Some("Broadcast break".to_owned()),
                hiatus_from: Some("2004-08-01".to_owned()),
                hiatus_until: Some("2004-09-01".to_owned()),
            }),
            titles: BTreeMap::from([("de".to_owned(), "Monster".to_owned())]),
            companies: vec![CompanyEntry {
                name: "Madhouse".to_owned(),
                description: Some("Studio from Tokyo".to_owned()),
                sources: vec!["https://myanimelist.net/anime/producer/11".to_owned()],
                roles: vec![CompanyRole::Studio as i32],
            }],
            partial_sources: vec!["https://anidb.net/anime/1".to_owned()],
            plot: Some("Tenma follows Johan across Germany.".to_owned()),
            setting: Some("Germany after reunification".to_owned()),
            spoilers: Some("Johan has a twin sister.".to_owned()),
            atmosphere: vec!["tense".to_owned()],
            mood: vec!["dark".to_owned()],
        };
        let relation_claims = [RelationClaim {
            provider: "mal".to_owned(),
            relation_type: AnimeRelationType::Other as i32,
            target_page: Some(ProtoPageKey {
                provider: "mal".to_owned(),
                entity_type: EntityType::Anime as i32,
                address: "35737".to_owned(),
            }),
            source: "https://myanimelist.net/anime/35737/Pluto".to_owned(),
            title: "Pluto".to_owned(),
        }];
        let episodes = [EpisodeReference {
            episode_id: "01950000-0000-7000-8000-000000000002".to_owned(),
            episode_number: 1,
            title: "Herr Dr. Tenma".to_owned(),
            page_sources: vec![ProtoPageSource {
                page_key: Some(ProtoPageKey {
                    provider: "mal".to_owned(),
                    entity_type: EntityType::Episode as i32,
                    address: "19:1".to_owned(),
                }),
                source: "https://myanimelist.net/anime/19/Monster/episode/1".to_owned(),
                title: "Herr Dr. Tenma".to_owned(),
            }],
            list_entries: vec![EpisodeListEntry {
                provider: "mal".to_owned(),
                title: Some("Herr Dr. Tenma".to_owned()),
                aired_at: Some(premiere),
                duration_seconds: Some(1440),
                is_filler: Some(true),
                is_recap: Some(true),
            }],
        }];

        assert_eq!(
            compute_save_record_hash(&anime, &relation_claims, &episodes),
            "5:1be809a7ffef0be67f112571ddb9b68afb3270b6d0153b3114f839d4bd4d9a3a"
        );
    }
}
