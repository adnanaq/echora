//! Exhaustive protobuf-to-SQL mapping and canonical hashing for `Anime`.

use std::time::SystemTime;

use chrono::{DateTime, Utc};
use echora_domain::{
    AnimeImageType, AnimeRating, AnimeSeason, AnimeStatus, AnimeType, EntityType as DbEntityType,
    SourceMaterialType,
};
use postgres_db::{
    AnimeDetailsInput, AnimeImageInput, AnimeThemeInput, AnimeTitleInput, DefinedTermInput,
    SaveAnimeInput,
};
use tonic::Status;

use crate::anime_relations_mapping::{
    build_page_source_from_url, build_relations_and_graph, find_entity_type_text,
    map_relation_claims, parse_anime_target_from_url,
};
use crate::anime_schedule_and_stats_mapping::build_schedule_and_stats;
use crate::episode_mapping::build_episode_references;
use crate::record_hash::{HashedRecord, RecordFields, compute_record_hash};
use crate::service::postgres_service_proto::v1::SaveAnimeRequest;
use crate::service::shared_proto::v1::{
    AiredDates, Anime, AnimeImages, DefinedTerm, EpisodeReference, ProductionStaff, RelationClaim,
    ScoreCalculations, StaffMember, StaffMemberList, ThemeEntry,
};
use crate::service::{
    map_enum_number, map_optional_enum_number, parse_page_sources, parse_uuid_arg,
    validate_body_entity_id, validate_merge_version,
};

/// Current canonical hash format prefix embedded in `anime.merged_record_hash`.
///
/// Bumping this constant causes unchanged records to re-save once under the new format.
const ANIME_HASH_FORMAT: u16 = 6;

/// Maps a `SaveAnime` request into the work save of `postgres_db`.
///
/// The merged record hash covers the work, its relation claims and its episode list. The
/// AI-only fields are left out, since only the methods that decide them write them.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an invalid work ID, a missing work, an unknown enum value,
/// an invalid timestamp, an invalid episode reference, or an invalid page source.
#[expect(
    clippy::too_many_lines,
    reason = "every Anime field is destructured by name, so a new proto field fails the build"
)]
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
    let anime_type: AnimeType = map_enum_number(r#type, "anime.type")?;
    let anime_status: AnimeStatus = map_enum_number(status, "anime.status")?;
    let anime_rating = rating
        .map(|rating_number| map_optional_enum_number(rating_number, "anime.rating"))
        .transpose()?
        .flatten()
        .unwrap_or(AnimeRating::Unknown);
    let anime_season: Option<AnimeSeason> = season
        .map(|season_number| map_enum_number(season_number, "anime.season"))
        .transpose()?;
    let anime_source_material: Option<SourceMaterialType> = source_material
        .map(|material_number| map_enum_number(material_number, "anime.source_material"))
        .transpose()?;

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
            .map(|url| (AnimeImageType::Cover, url))
            .chain(posters.into_iter().map(|url| (AnimeImageType::Poster, url)))
            .chain(banners.into_iter().map(|url| (AnimeImageType::Banner, url)))
            .map(|(image_type, url)| AnimeImageInput { image_type, url })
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

/// Computes the change hash of a work save from its named fields.
///
/// The hash covers the [`Anime`], its [`RelationClaim`] list and its episode list, so a save whose
/// hash matches the stored one changes nothing. `relation_claims` holds only the claims the save
/// stores, without those [`map_relation_claims`] left out. The order of the claims and of the
/// episodes does not count.
#[must_use]
pub fn compute_save_record_hash(
    anime: &Anime,
    relation_claims: &[RelationClaim],
    episodes: &[EpisodeReference],
) -> String {
    compute_record_hash(ANIME_HASH_FORMAT, |fields| {
        fields.add_optional_record("anime", Some(anime));
        fields.add_unordered_records("relation_claims", relation_claims);
        fields.add_unordered_records("episodes", episodes);
    })
}

/// Leaves out the AI-only fields, which the save never writes, and `related_anime`, which the save
/// refuses when it is not empty.
impl HashedRecord for Anime {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            country_of_origin,
            duration_seconds,
            episode_count,
            id,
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
            related_anime: _,
            related_source_material,
            sources,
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
            production_staff,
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
        } = self;
        fields.add_optional_text("country_of_origin", country_of_origin.as_deref());
        fields.add_optional_number("duration_seconds", *duration_seconds);
        fields.add_number("episode_count", *episode_count);
        fields.add_text("id", id);
        fields.add_enum_text(
            "entity_type",
            *entity_type,
            find_entity_type_text(*entity_type),
        );
        fields.add_optional_number("month", *month);
        fields.add_optional_flag("is_nsfw", *is_nsfw);
        fields.add_optional_lookup_value::<AnimeRating>("rating", *rating);
        fields.add_optional_lookup_value::<AnimeSeason>("season", *season);
        fields.add_optional_lookup_value::<SourceMaterialType>("source_material", *source_material);
        fields.add_lookup_value::<AnimeStatus>("status", *status);
        fields.add_text("title", title);
        fields.add_optional_text("title_english", title_english.as_deref());
        fields.add_optional_text("title_japanese", title_japanese.as_deref());
        fields.add_lookup_value::<AnimeType>("type", *r#type);
        fields.add_optional_number("year", *year);
        fields.add_unordered_records("content_warnings", content_warnings);
        fields.add_unordered_records("demographics", demographics);
        fields.add_ordered_records("ending_themes", ending_themes);
        fields.add_unordered_records("genres", genres);
        fields.add_ordered_records("opening_themes", opening_themes);
        fields.add_record_map("related_source_material", related_source_material);
        fields.add_unordered_texts("sources", sources);
        fields.add_ordered_records("streaming_sources", streaming_sources);
        fields.add_unordered_texts("synonyms", synonyms);
        fields.add_unordered_records("tags", tags);
        fields.add_unordered_records("themes", themes);
        fields.add_ordered_records("trailers", trailers);
        fields.add_optional_record("aired_dates", aired_dates.as_ref());
        fields.add_optional_record("broadcast", broadcast.as_ref());
        fields.add_ordered_records("external_sources", external_sources);
        fields.add_optional_record("images", images.as_ref());
        fields.add_optional_record("score", score.as_ref());
        fields.add_optional_record("production_staff", production_staff.as_ref());
        fields.add_record_map("statistics", statistics);
        fields.add_optional_record("hiatus", hiatus.as_ref());
        fields.add_value_map("titles", titles);
        fields.add_ordered_records("companies", companies);
        fields.add_unordered_texts("partial_sources", partial_sources);
    }
}

impl HashedRecord for DefinedTerm {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            name,
            key,
            provider_rank,
        } = self;
        fields.add_text("name", name);
        fields.add_optional_text("key", key.as_deref());
        fields.add_optional_number("provider_rank", *provider_rank);
    }
}

impl HashedRecord for ThemeEntry {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            name,
            description,
            key,
            provider_rank,
        } = self;
        fields.add_text("name", name);
        fields.add_optional_text("description", description.as_deref());
        fields.add_optional_text("key", key.as_deref());
        fields.add_optional_number("provider_rank", *provider_rank);
    }
}

impl HashedRecord for AiredDates {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            aired_from,
            aired_to,
        } = self;
        fields.add_optional_timestamp("aired_from", aired_from.as_ref());
        fields.add_optional_timestamp("aired_to", aired_to.as_ref());
    }
}

/// Counts the order of each image list, since the first image is the one shown.
impl HashedRecord for AnimeImages {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            covers,
            posters,
            banners,
        } = self;
        fields.add_ordered_values("covers", covers);
        fields.add_ordered_values("posters", posters);
        fields.add_ordered_values("banners", banners);
    }
}

impl HashedRecord for ScoreCalculations {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            weighted,
            mean,
            median,
        } = self;
        fields.add_optional_decimal("weighted", *weighted);
        fields.add_optional_decimal("mean", *mean);
        fields.add_optional_decimal("median", *median);
    }
}

impl HashedRecord for ProductionStaff {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self { roles } = self;
        fields.add_record_map("roles", roles);
    }
}

impl HashedRecord for StaffMemberList {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self { items } = self;
        fields.add_ordered_records("items", items);
    }
}

impl HashedRecord for StaffMember {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            staff_ids,
            name,
            native_name,
            role,
            image,
            biography,
            birth_date,
            hometown,
            primary_occupations,
            years_active,
            gender,
            blood_type,
            community_favorites,
        } = self;
        fields.add_value_map("staff_ids", staff_ids);
        fields.add_text("name", name);
        fields.add_optional_text("native_name", native_name.as_deref());
        fields.add_text("role", role);
        fields.add_optional_text("image", image.as_deref());
        fields.add_optional_text("biography", biography.as_deref());
        fields.add_optional_text("birth_date", birth_date.as_deref());
        fields.add_optional_text("hometown", hometown.as_deref());
        fields.add_ordered_values("primary_occupations", primary_occupations);
        fields.add_ordered_values("years_active", years_active);
        fields.add_optional_text("gender", gender.as_deref());
        fields.add_optional_text("blood_type", blood_type.as_deref());
        fields.add_optional_number("community_favorites", *community_favorites);
    }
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

/// Converts a UTC timestamp into a protobuf `Timestamp`.
///
/// Uses prost's own conversion from `SystemTime`, which keeps nanoseconds and handles
/// times before 1970.
pub(crate) fn to_proto_timestamp(timestamp: DateTime<Utc>) -> prost_types::Timestamp {
    prost_types::Timestamp::from(SystemTime::from(timestamp))
}

/// Checks that a work's entity type is `ANIME` or left unset.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for any other entity type, naming the refused and accepted values.
fn validate_entity_type(enum_number: i32) -> Result<(), Status> {
    let refused_value = match DbEntityType::try_from(enum_number) {
        Ok(DbEntityType::Anime) => return Ok(()),
        Err(err) if err.is_unspecified_entity_type() => return Ok(()),
        Ok(other_type @ (DbEntityType::Character | DbEntityType::Episode)) => other_type.as_str(),
        Err(_) => "an unknown EntityType",
    };
    Err(Status::invalid_argument(format!(
        "anime.entity_type: SaveAnime accepts only ENTITY_TYPE_ANIME (1) or an unset value, \
         not {refused_value} ({enum_number})"
    )))
}

#[cfg(test)]
mod tests {
    use echora_domain::{PageKey, Provider};
    use postgres_db::PageSource;
    use tonic::Code;
    use url::Url;

    use super::*;
    use crate::record_hash::{assert_each_field_changes_hash, reset_field};
    use crate::service::shared_proto::v1::{
        AnimeRating, AnimeSeason, AnimeStatus, AnimeType, CharacterRole, EntityType,
        SourceMaterialType,
    };
    use crate::test_lookup::assert_lookup_values_exist;
    use uuid::Uuid;

    #[test]
    fn to_proto_timestamp_keeps_seconds_and_nanos_before_and_after_epoch() {
        let after_epoch = DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap();
        let before_epoch = DateTime::from_timestamp(-86_400, 500_000_000).unwrap();

        assert_eq!(
            to_proto_timestamp(after_epoch),
            prost_types::Timestamp {
                seconds: 1_700_000_000,
                nanos: 123_456_789
            }
        );
        assert_eq!(
            to_proto_timestamp(before_epoch),
            prost_types::Timestamp {
                seconds: -86_400,
                nanos: 500_000_000
            }
        );
    }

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
            EpisodeListEntry, PageKey, PageSource as ProtoPageSource, RelatedAnimeList,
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
        let mut anime_with_unsaved_fields = first_anime.clone();
        anime_with_unsaved_fields.synopsis = Some("A surgeon hunts the boy he saved.".to_owned());
        anime_with_unsaved_fields.plot = Some("Slow-burn thriller.".to_owned());
        anime_with_unsaved_fields.setting = Some("Post-reunification Germany.".to_owned());
        anime_with_unsaved_fields.spoilers = Some("Johan's hospital bed is empty.".to_owned());
        anime_with_unsaved_fields.atmosphere = vec!["bleak noir".to_owned()];
        anime_with_unsaved_fields.mood = vec!["unsettling".to_owned()];
        anime_with_unsaved_fields.related_anime =
            std::collections::BTreeMap::from([("OTHER".to_owned(), RelatedAnimeList::default())]);
        assert_eq!(
            compute_save_record_hash(&first_anime, &[], &first_episodes),
            compute_save_record_hash(&anime_with_unsaved_fields, &[], &first_episodes)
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

    fn list_proto_lookup_texts<E>() -> Vec<&'static str>
    where
        E: TryFrom<i32> + Into<&'static str>,
    {
        (0..64)
            .filter_map(|enum_number| E::try_from(enum_number).ok().map(Into::into))
            .collect()
    }

    #[sqlx::test(migrations = "../postgres_db/migrations")]
    async fn lookup_text_every_proto_enum_value_exists_in_lookup_table(pool: sqlx::PgPool) {
        let type_texts = list_proto_lookup_texts::<echora_domain::AnimeType>();
        let status_texts = list_proto_lookup_texts::<echora_domain::AnimeStatus>();
        let rating_texts = list_proto_lookup_texts::<echora_domain::AnimeRating>();
        let season_texts = list_proto_lookup_texts::<echora_domain::AnimeSeason>();
        let source_material_texts = list_proto_lookup_texts::<echora_domain::SourceMaterialType>();
        let character_role_texts = list_proto_lookup_texts::<echora_domain::CharacterRole>();

        assert_eq!(character_role_texts.len(), CharacterRole::Unknown as usize);
        assert_eq!(type_texts.len(), AnimeType::Other as usize);
        assert_eq!(status_texts.len(), AnimeStatus::Cancelled as usize);
        assert_eq!(season_texts.len(), AnimeSeason::Winter as usize);
        assert_eq!(rating_texts.len(), AnimeRating::Unknown as usize);
        assert_eq!(
            source_material_texts.len(),
            SourceMaterialType::ShortStory as usize
        );
        let accepted_entity_type_count = (0..64)
            .filter(|&enum_number| validate_entity_type(enum_number).is_ok())
            .count();
        assert_eq!(accepted_entity_type_count, 2);
        assert_lookup_values_exist(&pool, "anime_type", &type_texts).await;
        assert_lookup_values_exist(&pool, "anime_status", &status_texts).await;
        assert_lookup_values_exist(&pool, "anime_rating", &rating_texts).await;
        assert_lookup_values_exist(&pool, "anime_season", &season_texts).await;
        assert_lookup_values_exist(&pool, "source_material_type", &source_material_texts).await;
        assert_lookup_values_exist(&pool, "character_role", &character_role_texts).await;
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
        assert_eq!(input.anime_type, echora_domain::AnimeType::Tv);
        assert_eq!(input.status, echora_domain::AnimeStatus::Ongoing);
        assert_eq!(input.rating, echora_domain::AnimeRating::Pg13);
        assert_eq!(input.season, Some(echora_domain::AnimeSeason::Spring));
        assert_eq!(
            input.source_material,
            Some(echora_domain::SourceMaterialType::Koma4)
        );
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
        assert_eq!(input.details.images[0].image_type, AnimeImageType::Cover);
        assert_eq!(input.details.images[1].image_type, AnimeImageType::Poster);
        assert_eq!(input.details.images[2].image_type, AnimeImageType::Banner);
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

    fn map_test_anime(anime: Anime) -> Result<SaveAnimeInput, Status> {
        build_save_anime_input(
            SaveAnimeRequest {
                anime_id: Uuid::now_v7().to_string(),
                expected_version: 1,
                anime: Some(anime),
                merge_version: 1,
                ..SaveAnimeRequest::default()
            },
            None,
        )
    }

    #[test]
    fn build_save_anime_input_unset_or_unspecified_rating_maps_to_unknown() {
        for rating in [None, Some(AnimeRating::Unspecified as i32)] {
            let input = map_test_anime(Anime {
                rating,
                ..build_valid_anime()
            })
            .expect("a work may leave its rating out");
            assert_eq!(input.rating, echora_domain::AnimeRating::Unknown);
            assert_eq!(input.season, None);
            assert_eq!(input.source_material, None);
        }
    }

    #[test]
    fn build_save_anime_input_refused_entity_type_names_field_and_accepted_value() {
        for (entity_type, refused_value) in [
            (EntityType::Character as i32, "character (2)"),
            (EntityType::Episode as i32, "episode (3)"),
            (999, "an unknown EntityType (999)"),
        ] {
            let status = map_test_anime(Anime {
                entity_type,
                ..build_valid_anime()
            })
            .expect_err("only a work is saved as one");

            assert_eq!(status.code(), Code::InvalidArgument);
            assert_eq!(
                status.message(),
                format!(
                    "anime.entity_type: SaveAnime accepts only ENTITY_TYPE_ANIME (1) or an unset \
                     value, not {refused_value}"
                )
            );
        }
    }

    #[test]
    fn build_save_anime_input_refused_enum_number_names_field_and_choices() {
        type BreakRule = fn(&mut Anime);
        let refused_works: [(BreakRule, &str); 7] = [
            (
                |anime| anime.r#type = 0,
                "anime.type: AnimeType must be specified; expected ANIME_TYPE_MOVIE (1), ",
            ),
            (
                |anime| anime.r#type = 999,
                "anime.type: unknown AnimeType number 999; expected ANIME_TYPE_MOVIE (1), ",
            ),
            (
                |anime| anime.status = 0,
                "anime.status: AnimeStatus must be specified; expected ANIME_STATUS_FINISHED (1), ",
            ),
            (
                |anime| anime.rating = Some(999),
                "anime.rating: unknown AnimeRating number 999; expected ANIME_RATING_G (1), ",
            ),
            (
                |anime| anime.season = Some(0),
                "anime.season: AnimeSeason must be specified; expected ANIME_SEASON_SPRING (1), ",
            ),
            (
                |anime| anime.season = Some(-1),
                "anime.season: unknown AnimeSeason number -1; expected ANIME_SEASON_SPRING (1), ",
            ),
            (
                |anime| anime.source_material = Some(999),
                "anime.source_material: unknown SourceMaterialType number 999; \
                 expected SOURCE_MATERIAL_TYPE_ORIGINAL (1), ",
            ),
        ];
        for (break_rule, expected_start) in refused_works {
            let mut broken_anime = build_valid_anime();
            break_rule(&mut broken_anime);

            let status = map_test_anime(broken_anime).expect_err("an unusable enum number");

            assert_eq!(status.code(), Code::InvalidArgument);
            assert!(status.message().starts_with(expected_start), "{status:?}");
        }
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

    #[derive(Clone)]
    struct FilledWork {
        anime: Anime,
        relation_claims: [RelationClaim; 1],
        episodes: [EpisodeReference; 1],
    }

    fn compute_filled_work_hash(work: &FilledWork) -> String {
        compute_save_record_hash(&work.anime, &work.relation_claims, &work.episodes)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one record fills every hashed field of a work, its relations and its episodes"
    )]
    fn build_filled_work() -> FilledWork {
        use std::collections::BTreeMap;

        use crate::service::shared_proto::v1::{
            AiredDates, AnimeHiatus, AnimeRelationType, Broadcast, CompanyEntry, CompanyRole,
            ContextualRank, EpisodeListEntry, EpisodeRange, ExternalLink, PageKey as ProtoPageKey,
            PageSource as ProtoPageSource, ProductionStaff, RelatedSourceMaterial,
            RelatedSourceMaterialList, ScoreCalculations, StaffMember, StaffMemberList, Statistics,
            StreamingEntry, ThemeSong, TrailerEntry,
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
            related_anime: BTreeMap::new(),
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

        FilledWork {
            anime,
            relation_claims,
            episodes,
        }
    }

    #[test]
    fn compute_save_record_hash_filled_work_keeps_fixed_hash() {
        assert_eq!(
            compute_filled_work_hash(&build_filled_work()),
            "6:1be64d423cd3bbffd9217a1f05be4af0eedcaac0b8cdcbc1adc666e7c1ec3098"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one entry clears each hashed field of a work, its relations and its episodes"
    )]
    fn compute_save_record_hash_each_cleared_field_changes_hash() {
        assert_each_field_changes_hash(
            &build_filled_work(),
            compute_filled_work_hash,
            &[
                ("anime.country_of_origin", |work| {
                    reset_field(&mut work.anime.country_of_origin);
                }),
                ("anime.duration_seconds", |work| {
                    reset_field(&mut work.anime.duration_seconds);
                }),
                ("anime.episode_count", |work| {
                    reset_field(&mut work.anime.episode_count);
                }),
                ("anime.id", |work| reset_field(&mut work.anime.id)),
                ("anime.entity_type", |work| {
                    reset_field(&mut work.anime.entity_type);
                }),
                ("anime.month", |work| reset_field(&mut work.anime.month)),
                ("anime.is_nsfw", |work| reset_field(&mut work.anime.is_nsfw)),
                ("anime.rating", |work| reset_field(&mut work.anime.rating)),
                ("anime.season", |work| reset_field(&mut work.anime.season)),
                ("anime.source_material", |work| {
                    reset_field(&mut work.anime.source_material);
                }),
                ("anime.status", |work| reset_field(&mut work.anime.status)),
                ("anime.title", |work| reset_field(&mut work.anime.title)),
                ("anime.title_english", |work| {
                    reset_field(&mut work.anime.title_english);
                }),
                ("anime.title_japanese", |work| {
                    reset_field(&mut work.anime.title_japanese);
                }),
                ("anime.type", |work| reset_field(&mut work.anime.r#type)),
                ("anime.year", |work| reset_field(&mut work.anime.year)),
                ("anime.content_warnings", |work| {
                    reset_field(&mut work.anime.content_warnings);
                }),
                ("anime.demographics", |work| {
                    reset_field(&mut work.anime.demographics);
                }),
                ("anime.ending_themes", |work| {
                    reset_field(&mut work.anime.ending_themes);
                }),
                ("anime.genres", |work| reset_field(&mut work.anime.genres)),
                ("anime.opening_themes", |work| {
                    reset_field(&mut work.anime.opening_themes);
                }),
                ("anime.related_source_material", |work| {
                    reset_field(&mut work.anime.related_source_material);
                }),
                ("anime.sources", |work| reset_field(&mut work.anime.sources)),
                ("anime.streaming_sources", |work| {
                    reset_field(&mut work.anime.streaming_sources);
                }),
                ("anime.synonyms", |work| {
                    reset_field(&mut work.anime.synonyms);
                }),
                ("anime.tags", |work| reset_field(&mut work.anime.tags)),
                ("anime.themes", |work| reset_field(&mut work.anime.themes)),
                ("anime.trailers", |work| {
                    reset_field(&mut work.anime.trailers);
                }),
                ("anime.aired_dates", |work| {
                    reset_field(&mut work.anime.aired_dates);
                }),
                ("anime.broadcast", |work| {
                    reset_field(&mut work.anime.broadcast);
                }),
                ("anime.external_sources", |work| {
                    reset_field(&mut work.anime.external_sources);
                }),
                ("anime.images", |work| reset_field(&mut work.anime.images)),
                ("anime.score", |work| reset_field(&mut work.anime.score)),
                ("anime.production_staff", |work| {
                    reset_field(&mut work.anime.production_staff);
                }),
                ("anime.statistics", |work| {
                    reset_field(&mut work.anime.statistics);
                }),
                ("anime.hiatus", |work| reset_field(&mut work.anime.hiatus)),
                ("anime.titles", |work| reset_field(&mut work.anime.titles)),
                ("anime.companies", |work| {
                    reset_field(&mut work.anime.companies);
                }),
                ("anime.partial_sources", |work| {
                    reset_field(&mut work.anime.partial_sources);
                }),
                ("anime.content_warnings.name", |work| {
                    reset_field(&mut work.anime.content_warnings[0].name);
                }),
                ("anime.content_warnings.key", |work| {
                    reset_field(&mut work.anime.content_warnings[0].key);
                }),
                ("anime.content_warnings.provider_rank", |work| {
                    reset_field(&mut work.anime.content_warnings[0].provider_rank);
                }),
                ("anime.demographics.name", |work| {
                    reset_field(&mut work.anime.demographics[0].name);
                }),
                ("anime.demographics.key", |work| {
                    reset_field(&mut work.anime.demographics[0].key);
                }),
                ("anime.demographics.provider_rank", |work| {
                    reset_field(&mut work.anime.demographics[0].provider_rank);
                }),
                ("anime.genres.name", |work| {
                    reset_field(&mut work.anime.genres[0].name);
                }),
                ("anime.genres.key", |work| {
                    reset_field(&mut work.anime.genres[0].key);
                }),
                ("anime.genres.provider_rank", |work| {
                    reset_field(&mut work.anime.genres[0].provider_rank);
                }),
                ("anime.tags.name", |work| {
                    reset_field(&mut work.anime.tags[0].name);
                }),
                ("anime.tags.key", |work| {
                    reset_field(&mut work.anime.tags[0].key);
                }),
                ("anime.tags.provider_rank", |work| {
                    reset_field(&mut work.anime.tags[0].provider_rank);
                }),
                ("anime.themes.name", |work| {
                    reset_field(&mut work.anime.themes[0].name);
                }),
                ("anime.themes.description", |work| {
                    reset_field(&mut work.anime.themes[0].description);
                }),
                ("anime.themes.key", |work| {
                    reset_field(&mut work.anime.themes[0].key);
                }),
                ("anime.themes.provider_rank", |work| {
                    reset_field(&mut work.anime.themes[0].provider_rank);
                }),
                ("anime.ending_themes.title", |work| {
                    reset_field(&mut work.anime.ending_themes[0].title);
                }),
                ("anime.ending_themes.artist", |work| {
                    reset_field(&mut work.anime.ending_themes[0].artist);
                }),
                ("anime.ending_themes.episodes", |work| {
                    reset_field(&mut work.anime.ending_themes[0].episodes);
                }),
                ("anime.opening_themes.title", |work| {
                    reset_field(&mut work.anime.opening_themes[0].title);
                }),
                ("anime.opening_themes.artist", |work| {
                    reset_field(&mut work.anime.opening_themes[0].artist);
                }),
                ("anime.opening_themes.episodes", |work| {
                    reset_field(&mut work.anime.opening_themes[0].episodes);
                }),
                ("anime.opening_themes.episodes.range_start", |work| {
                    reset_field(&mut work.anime.opening_themes[0].episodes[0].range_start);
                }),
                ("anime.opening_themes.episodes.range_end", |work| {
                    reset_field(&mut work.anime.opening_themes[0].episodes[0].range_end);
                }),
                ("anime.related_source_material.items", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items,
                    );
                }),
                ("anime.related_source_material.items.title", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .title,
                    );
                }),
                ("anime.related_source_material.items.type", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .r#type,
                    );
                }),
                ("anime.related_source_material.items.sources", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .sources,
                    );
                }),
                ("anime.related_source_material.items.status", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .status,
                    );
                }),
                ("anime.related_source_material.items.score", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .score,
                    );
                }),
                ("anime.related_source_material.items.images", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .images,
                    );
                }),
                ("anime.related_source_material.items.chapters", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .chapters,
                    );
                }),
                ("anime.related_source_material.items.volumes", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .related_source_material
                            .get_mut("ADAPTATION")
                            .unwrap()
                            .items[0]
                            .volumes,
                    );
                }),
                ("anime.streaming_sources.platform", |work| {
                    reset_field(&mut work.anime.streaming_sources[0].platform);
                }),
                ("anime.streaming_sources.source", |work| {
                    reset_field(&mut work.anime.streaming_sources[0].source);
                }),
                ("anime.streaming_sources.region", |work| {
                    reset_field(&mut work.anime.streaming_sources[0].region);
                }),
                ("anime.streaming_sources.is_free", |work| {
                    reset_field(&mut work.anime.streaming_sources[0].is_free);
                }),
                ("anime.streaming_sources.is_premium_required", |work| {
                    reset_field(&mut work.anime.streaming_sources[0].is_premium_required);
                }),
                ("anime.streaming_sources.has_dub", |work| {
                    reset_field(&mut work.anime.streaming_sources[0].has_dub);
                }),
                ("anime.streaming_sources.subtitle_languages", |work| {
                    reset_field(&mut work.anime.streaming_sources[0].subtitle_languages);
                }),
                ("anime.trailers.source", |work| {
                    reset_field(&mut work.anime.trailers[0].source);
                }),
                ("anime.trailers.title", |work| {
                    reset_field(&mut work.anime.trailers[0].title);
                }),
                ("anime.trailers.thumbnail_source", |work| {
                    reset_field(&mut work.anime.trailers[0].thumbnail_source);
                }),
                ("anime.aired_dates.aired_from", |work| {
                    reset_field(&mut work.anime.aired_dates.as_mut().unwrap().aired_from);
                }),
                ("anime.aired_dates.aired_to", |work| {
                    reset_field(&mut work.anime.aired_dates.as_mut().unwrap().aired_to);
                }),
                ("anime.broadcast.day", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().day);
                }),
                ("anime.broadcast.timezone", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().timezone);
                }),
                ("anime.broadcast.jp_time", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().jp_time);
                }),
                ("anime.broadcast.sub_time", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().sub_time);
                }),
                ("anime.broadcast.dub_time", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().dub_time);
                }),
                ("anime.broadcast.sub_delay_days", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().sub_delay_days);
                }),
                ("anime.broadcast.dub_delay_days", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().dub_delay_days);
                }),
                ("anime.broadcast.premiere_jp", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().premiere_jp);
                }),
                ("anime.broadcast.premiere_sub", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().premiere_sub);
                }),
                ("anime.broadcast.premiere_dub", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().premiere_dub);
                }),
                ("anime.broadcast.next_episode_at", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().next_episode_at);
                }),
                ("anime.broadcast.next_episode_number", |work| {
                    reset_field(&mut work.anime.broadcast.as_mut().unwrap().next_episode_number);
                }),
                ("anime.external_sources.platform", |work| {
                    reset_field(&mut work.anime.external_sources[0].platform);
                }),
                ("anime.external_sources.source", |work| {
                    reset_field(&mut work.anime.external_sources[0].source);
                }),
                ("anime.external_sources.label", |work| {
                    reset_field(&mut work.anime.external_sources[0].label);
                }),
                ("anime.external_sources.language", |work| {
                    reset_field(&mut work.anime.external_sources[0].language);
                }),
                ("anime.images.covers", |work| {
                    reset_field(&mut work.anime.images.as_mut().unwrap().covers);
                }),
                ("anime.images.posters", |work| {
                    reset_field(&mut work.anime.images.as_mut().unwrap().posters);
                }),
                ("anime.images.banners", |work| {
                    reset_field(&mut work.anime.images.as_mut().unwrap().banners);
                }),
                ("anime.score.weighted", |work| {
                    reset_field(&mut work.anime.score.as_mut().unwrap().weighted);
                }),
                ("anime.score.mean", |work| {
                    reset_field(&mut work.anime.score.as_mut().unwrap().mean);
                }),
                ("anime.score.median", |work| {
                    reset_field(&mut work.anime.score.as_mut().unwrap().median);
                }),
                ("anime.production_staff.roles", |work| {
                    reset_field(&mut work.anime.production_staff.as_mut().unwrap().roles);
                }),
                ("anime.production_staff.roles.items", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items,
                    );
                }),
                ("anime.production_staff.roles.items.staff_ids", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .staff_ids,
                    );
                }),
                ("anime.production_staff.roles.items.name", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .name,
                    );
                }),
                ("anime.production_staff.roles.items.native_name", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .native_name,
                    );
                }),
                ("anime.production_staff.roles.items.role", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .role,
                    );
                }),
                ("anime.production_staff.roles.items.image", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .image,
                    );
                }),
                ("anime.production_staff.roles.items.biography", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .biography,
                    );
                }),
                ("anime.production_staff.roles.items.birth_date", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .birth_date,
                    );
                }),
                ("anime.production_staff.roles.items.hometown", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .hometown,
                    );
                }),
                (
                    "anime.production_staff.roles.items.primary_occupations",
                    |work| {
                        reset_field(
                            &mut work
                                .anime
                                .production_staff
                                .as_mut()
                                .unwrap()
                                .roles
                                .get_mut("director")
                                .unwrap()
                                .items[0]
                                .primary_occupations,
                        );
                    },
                ),
                ("anime.production_staff.roles.items.years_active", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .years_active,
                    );
                }),
                ("anime.production_staff.roles.items.gender", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .gender,
                    );
                }),
                ("anime.production_staff.roles.items.blood_type", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .production_staff
                            .as_mut()
                            .unwrap()
                            .roles
                            .get_mut("director")
                            .unwrap()
                            .items[0]
                            .blood_type,
                    );
                }),
                (
                    "anime.production_staff.roles.items.community_favorites",
                    |work| {
                        reset_field(
                            &mut work
                                .anime
                                .production_staff
                                .as_mut()
                                .unwrap()
                                .roles
                                .get_mut("director")
                                .unwrap()
                                .items[0]
                                .community_favorites,
                        );
                    },
                ),
                ("anime.statistics.score", |work| {
                    reset_field(&mut work.anime.statistics.get_mut("mal").unwrap().score);
                }),
                ("anime.statistics.scored_by", |work| {
                    reset_field(&mut work.anime.statistics.get_mut("mal").unwrap().scored_by);
                }),
                ("anime.statistics.rank", |work| {
                    reset_field(&mut work.anime.statistics.get_mut("mal").unwrap().rank);
                }),
                ("anime.statistics.popularity", |work| {
                    reset_field(&mut work.anime.statistics.get_mut("mal").unwrap().popularity);
                }),
                ("anime.statistics.members", |work| {
                    reset_field(&mut work.anime.statistics.get_mut("mal").unwrap().members);
                }),
                ("anime.statistics.favorites", |work| {
                    reset_field(&mut work.anime.statistics.get_mut("mal").unwrap().favorites);
                }),
                ("anime.statistics.contextual_ranks", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .statistics
                            .get_mut("mal")
                            .unwrap()
                            .contextual_ranks,
                    );
                }),
                ("anime.statistics.contextual_ranks.rank", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .statistics
                            .get_mut("mal")
                            .unwrap()
                            .contextual_ranks[0]
                            .rank,
                    );
                }),
                ("anime.statistics.contextual_ranks.context", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .statistics
                            .get_mut("mal")
                            .unwrap()
                            .contextual_ranks[0]
                            .context,
                    );
                }),
                ("anime.statistics.contextual_ranks.format", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .statistics
                            .get_mut("mal")
                            .unwrap()
                            .contextual_ranks[0]
                            .format,
                    );
                }),
                ("anime.statistics.contextual_ranks.year", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .statistics
                            .get_mut("mal")
                            .unwrap()
                            .contextual_ranks[0]
                            .year,
                    );
                }),
                ("anime.statistics.contextual_ranks.season", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .statistics
                            .get_mut("mal")
                            .unwrap()
                            .contextual_ranks[0]
                            .season,
                    );
                }),
                ("anime.statistics.contextual_ranks.is_all_time", |work| {
                    reset_field(
                        &mut work
                            .anime
                            .statistics
                            .get_mut("mal")
                            .unwrap()
                            .contextual_ranks[0]
                            .is_all_time,
                    );
                }),
                ("anime.hiatus.reason", |work| {
                    reset_field(&mut work.anime.hiatus.as_mut().unwrap().reason);
                }),
                ("anime.hiatus.hiatus_from", |work| {
                    reset_field(&mut work.anime.hiatus.as_mut().unwrap().hiatus_from);
                }),
                ("anime.hiatus.hiatus_until", |work| {
                    reset_field(&mut work.anime.hiatus.as_mut().unwrap().hiatus_until);
                }),
                ("anime.companies.name", |work| {
                    reset_field(&mut work.anime.companies[0].name);
                }),
                ("anime.companies.description", |work| {
                    reset_field(&mut work.anime.companies[0].description);
                }),
                ("anime.companies.sources", |work| {
                    reset_field(&mut work.anime.companies[0].sources);
                }),
                ("anime.companies.roles", |work| {
                    reset_field(&mut work.anime.companies[0].roles);
                }),
                ("relation_claims.provider", |work| {
                    reset_field(&mut work.relation_claims[0].provider);
                }),
                ("relation_claims.relation_type", |work| {
                    reset_field(&mut work.relation_claims[0].relation_type);
                }),
                ("relation_claims.target_page", |work| {
                    reset_field(&mut work.relation_claims[0].target_page);
                }),
                ("relation_claims.title", |work| {
                    reset_field(&mut work.relation_claims[0].title);
                }),
                ("relation_claims.target_page.provider", |work| {
                    reset_field(
                        &mut work.relation_claims[0]
                            .target_page
                            .as_mut()
                            .unwrap()
                            .provider,
                    );
                }),
                ("relation_claims.target_page.entity_type", |work| {
                    reset_field(
                        &mut work.relation_claims[0]
                            .target_page
                            .as_mut()
                            .unwrap()
                            .entity_type,
                    );
                }),
                ("relation_claims.target_page.address", |work| {
                    reset_field(
                        &mut work.relation_claims[0]
                            .target_page
                            .as_mut()
                            .unwrap()
                            .address,
                    );
                }),
                ("episodes.episode_id", |work| {
                    reset_field(&mut work.episodes[0].episode_id);
                }),
                ("episodes.episode_number", |work| {
                    reset_field(&mut work.episodes[0].episode_number);
                }),
                ("episodes.title", |work| {
                    reset_field(&mut work.episodes[0].title);
                }),
                ("episodes.page_sources", |work| {
                    reset_field(&mut work.episodes[0].page_sources);
                }),
                ("episodes.list_entries", |work| {
                    reset_field(&mut work.episodes[0].list_entries);
                }),
                ("episodes.page_sources.page_key", |work| {
                    reset_field(&mut work.episodes[0].page_sources[0].page_key);
                }),
                ("episodes.page_sources.page_key.provider", |work| {
                    reset_field(
                        &mut work.episodes[0].page_sources[0]
                            .page_key
                            .as_mut()
                            .unwrap()
                            .provider,
                    );
                }),
                ("episodes.page_sources.page_key.entity_type", |work| {
                    reset_field(
                        &mut work.episodes[0].page_sources[0]
                            .page_key
                            .as_mut()
                            .unwrap()
                            .entity_type,
                    );
                }),
                ("episodes.page_sources.page_key.address", |work| {
                    reset_field(
                        &mut work.episodes[0].page_sources[0]
                            .page_key
                            .as_mut()
                            .unwrap()
                            .address,
                    );
                }),
                ("episodes.list_entries.provider", |work| {
                    reset_field(&mut work.episodes[0].list_entries[0].provider);
                }),
                ("episodes.list_entries.title", |work| {
                    reset_field(&mut work.episodes[0].list_entries[0].title);
                }),
                ("episodes.list_entries.aired_at", |work| {
                    reset_field(&mut work.episodes[0].list_entries[0].aired_at);
                }),
                ("episodes.list_entries.duration_seconds", |work| {
                    reset_field(&mut work.episodes[0].list_entries[0].duration_seconds);
                }),
                ("episodes.list_entries.is_filler", |work| {
                    reset_field(&mut work.episodes[0].list_entries[0].is_filler);
                }),
                ("episodes.list_entries.is_recap", |work| {
                    reset_field(&mut work.episodes[0].list_entries[0].is_recap);
                }),
            ],
        );
    }

    #[test]
    fn compute_save_record_hash_swapped_terms_of_one_key_keep_hash() {
        let mut anime = build_valid_anime();
        anime.genres = vec![
            build_test_defined_term("drama", "Drama", 1),
            build_test_defined_term("drama", "Drama", 2),
        ];
        let mut swapped_anime = anime.clone();
        swapped_anime.genres.reverse();

        assert_eq!(
            compute_save_record_hash(&anime, &[], &[]),
            compute_save_record_hash(&swapped_anime, &[], &[])
        );
    }

    #[test]
    fn compute_save_record_hash_moved_character_between_titles_changes_hash() {
        let build_titled_anime = |title: &str, title_english: &str| Anime {
            title: title.to_owned(),
            title_english: Some(title_english.to_owned()),
            ..build_valid_anime()
        };

        assert_ne!(
            compute_save_record_hash(&build_titled_anime("ab", "c"), &[], &[]),
            compute_save_record_hash(&build_titled_anime("a", "bc"), &[], &[])
        );
    }
}
