//! Protobuf-to-SQL mapping and canonical hashing for `Episode` and `EpisodeReference`.

use echora_domain::EntityType as DbEntityType;
use postgres_db::{
    EpisodeCharacterInput, EpisodeListEntry, EpisodeReference, EpisodeStreamingInput,
    EpisodeTitleInput, PageSource, SaveEpisodeInput,
};
use prost::Message as _;
use sha2::{Digest as _, Sha256};
use tonic::Status;

use crate::anime_mapping::parse_proto_timestamp;
use crate::anime_relations_mapping::{build_page_source_from_url, parse_character_target_from_url};
use crate::service::postgres_service_proto::v1::SaveEpisodeRequest;
use crate::service::shared_proto::v1::{
    CharacterRole, Episode, EpisodeCharacter, EpisodeListEntry as ProtoEpisodeListEntry,
    EpisodeReference as ProtoEpisodeReference, PageKey as ProtoPageKey,
    PageSource as ProtoPageSource,
};
use crate::service::{
    parse_page_sources, parse_provider, parse_uuid_arg, to_proto_episode_list_entry,
    validate_body_entity_id, validate_merge_version,
};
use postgres_db::LookupText as _;

/// Current canonical hash format prefix embedded in `episode.merged_record_hash`.
const EPISODE_HASH_FORMAT: u16 = 1;

/// Maps repeated proto `EpisodeReference` messages into `postgres_db` [`EpisodeReference`]s.
///
/// # Errors
///
/// Returns [`Status::invalid_argument`] when an `episode_id` is not a valid
/// UUID, a provider is unknown, a `page_key` is not `EntityType::Episode`, or a timestamp
/// is invalid.
pub fn build_episode_references(
    episodes: Vec<ProtoEpisodeReference>,
) -> Result<Vec<EpisodeReference>, Status> {
    episodes
        .into_iter()
        .map(
            |ProtoEpisodeReference {
                 episode_id,
                 episode_number,
                 title,
                 page_sources,
                 list_entries,
             }| {
                let parsed_episode_id = parse_uuid_arg(&episode_id, "episode_id")?;

                let mapped_page_sources =
                    parse_page_sources(page_sources, "episodes.page_sources")?;
                if mapped_page_sources
                    .iter()
                    .any(|page_source| page_source.page_key.entity_type() != DbEntityType::Episode)
                {
                    return Err(Status::invalid_argument(
                        "EpisodeReference.page_sources must use EntityType::Episode",
                    ));
                }

                let mapped_list_entries = list_entries
                    .into_iter()
                    .map(
                        |ProtoEpisodeListEntry {
                             provider,
                             title: entry_title,
                             aired_at,
                             duration_seconds,
                             is_filler,
                             is_recap,
                         }| {
                            let parsed_aired_at = aired_at
                                .map(|proto_timestamp| {
                                    parse_proto_timestamp("list_entry.aired_at", proto_timestamp)
                                })
                                .transpose()?;
                            Ok(EpisodeListEntry {
                                provider: parse_provider(&provider)?,
                                title: entry_title,
                                aired_at: parsed_aired_at,
                                duration_seconds,
                                is_filler,
                                is_recap,
                            })
                        },
                    )
                    .collect::<Result<Vec<_>, Status>>()?;

                Ok(EpisodeReference {
                    episode_id: parsed_episode_id,
                    episode_number,
                    title,
                    page_sources: mapped_page_sources,
                    list_entries: mapped_list_entries,
                })
            },
        )
        .collect()
}

/// Converts a known episode of a work into its proto reference for `LoadAnime`.
///
/// The work's merge reads these to keep each episode's ID, matching by episode number or
/// page key, so the reference carries the episode's pages with their stored URLs and its
/// list entries.
pub fn to_proto_episode_reference(known_episode: EpisodeReference) -> ProtoEpisodeReference {
    let EpisodeReference {
        episode_id,
        episode_number,
        title,
        page_sources,
        list_entries,
    } = known_episode;
    ProtoEpisodeReference {
        episode_id: episode_id.to_string(),
        episode_number,
        title,
        page_sources: page_sources
            .into_iter()
            .map(
                |PageSource {
                     page_key,
                     source,
                     title,
                 }| ProtoPageSource {
                    page_key: Some(ProtoPageKey::from(page_key)),
                    source: source.map(String::from).unwrap_or_default(),
                    title: title.unwrap_or_default(),
                },
            )
            .collect(),
        list_entries: list_entries
            .into_iter()
            .map(to_proto_episode_list_entry)
            .collect(),
    }
}

/// Maps a [`SaveEpisodeRequest`] payload into [`SaveEpisodeInput`].
///
/// # Errors
///
/// Returns [`Status::invalid_argument`] if `episode_id` is not a valid UUID, `merge_version`
/// is not positive, the episode is missing, an enum or timestamp is invalid, or a page source
/// has no valid page key.
pub fn build_save_episode_input(
    request: SaveEpisodeRequest,
    traceparent: Option<String>,
) -> Result<SaveEpisodeInput, Status> {
    let SaveEpisodeRequest {
        episode_id: episode_id_text,
        expected_version,
        episode,
        merge_version,
        page_sources,
    } = request;
    let episode_id = parse_uuid_arg(&episode_id_text, "episode_id")?;
    let merge_version = validate_merge_version(merge_version)?;
    let episode = episode.ok_or_else(|| Status::invalid_argument("episode must be provided"))?;
    let page_sources = parse_page_sources(page_sources, "page_sources")?;

    let merged_record_hash = compute_save_episode_hash(&episode);

    let Episode {
        aired_at,
        anime_id: _,
        duration_seconds,
        episode_number,
        is_filler,
        id: body_episode_id,
        entity_type: _,
        is_recap,
        score,
        season_number,
        synopsis: _,
        title,
        title_japanese,
        title_romaji,
        images,
        streaming,
        sources: _,
        characters,
        staff: _,
        titles,
        spoilers: _,
    } = episode;
    validate_body_entity_id(
        "episode.id",
        body_episode_id.as_deref().unwrap_or_default(),
        episode_id,
    )?;

    let aired_at = aired_at
        .map(|proto_timestamp| parse_proto_timestamp("episode.aired_at", proto_timestamp))
        .transpose()?;

    let mapped_titles = titles
        .into_iter()
        .map(|(language, title_value)| EpisodeTitleInput {
            language,
            title: title_value,
        })
        .collect();

    let mapped_streaming = streaming
        .into_iter()
        .map(|(platform, source)| EpisodeStreamingInput { platform, source })
        .collect();

    let mapped_characters = map_episode_characters(characters)?;

    Ok(SaveEpisodeInput {
        episode_id,
        expected_version,
        episode_number,
        season_number,
        title,
        title_japanese,
        title_romaji,
        aired_at,
        duration_seconds,
        is_filler,
        is_recap,
        score: score.map(f64::from),
        titles: mapped_titles,
        images,
        streaming: mapped_streaming,
        characters: mapped_characters,
        merged_record_hash,
        merge_version,
        traceparent,
        page_sources,
    })
}

/// Converts an episode's characters into one appearance per character page they name.
///
/// A character whose sources name no character page is left out.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unknown character role.
fn map_episode_characters(
    characters: Vec<EpisodeCharacter>,
) -> Result<Vec<EpisodeCharacterInput>, Status> {
    let mut mapped_characters = Vec::new();
    for EpisodeCharacter {
        name,
        role,
        sources,
        voice_actors: _,
    } in characters
    {
        let mapped_role = map_character_role(role)?.to_owned();
        for source_url in sources {
            if let Some(character_page_source) = build_page_source_from_url(
                &source_url,
                &name,
                DbEntityType::Character,
                parse_character_target_from_url,
            ) {
                mapped_characters.push(EpisodeCharacterInput {
                    character_page_source,
                    role: mapped_role.clone(),
                });
            }
        }
    }
    Ok(mapped_characters)
}

/// Converts a `CharacterRole` enum number into its lookup text.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unspecified or unknown value.
pub(crate) fn map_character_role(enum_number: i32) -> Result<&'static str, Status> {
    let Ok(role) = CharacterRole::try_from(enum_number) else {
        return Err(Status::invalid_argument(format!(
            "unknown CharacterRole number {enum_number}"
        )));
    };
    role.find_lookup_text()
        .ok_or_else(|| Status::invalid_argument("CharacterRole must be specified"))
}

/// Computes a deterministic SHA-256 hex digest over a canonicalized [`Episode`].
///
/// The AI-only `synopsis` and `spoilers` are cleared, since the save never writes them.
#[must_use]
pub fn compute_save_episode_hash(episode: &Episode) -> String {
    let mut canonical_episode = episode.clone();
    canonical_episode.synopsis = None;
    canonical_episode.spoilers = None;
    canonical_episode.images.sort();
    canonical_episode.sources.sort();
    for character in &mut canonical_episode.characters {
        character.sources.sort();
    }
    canonical_episode.characters.sort_by(|left, right| {
        (&left.name, left.role, &left.sources).cmp(&(&right.name, right.role, &right.sources))
    });

    let mut hasher = Sha256::new();
    let encoded_bytes = canonical_episode.encode_to_vec();
    hasher.update(encoded_bytes.len().to_be_bytes());
    hasher.update(&encoded_bytes);
    format!("{EPISODE_HASH_FORMAT}:{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tonic::Code;

    use echora_domain::{PageKey, Provider};
    use url::Url;

    use super::*;
    use crate::service::shared_proto::v1::{EntityType, PageKey as ProtoPageKey};
    use uuid::Uuid;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one episode covers every mapped field in two orders"
    )]
    fn build_save_episode_input_maps_fields_and_is_order_independent() {
        let mut titles = BTreeMap::new();
        titles.insert("en".to_owned(), "Herr Dr. Tenma".to_owned());

        let mut streaming = BTreeMap::new();
        streaming.insert(
            "crunchyroll".to_owned(),
            "https://crunchyroll.com/watch/1".to_owned(),
        );

        let first_episode = Episode {
            episode_number: 1,
            season_number: Some(1),
            title: "Herr Dr. Tenma".to_owned(),
            duration_seconds: Some(1440),
            is_filler: false,
            is_recap: false,
            score: Some(8.6),
            images: vec![
                "https://example.com/a.jpg".to_owned(),
                "https://example.com/b.jpg".to_owned(),
            ],
            titles,
            streaming,
            characters: vec![
                EpisodeCharacter {
                    name: "Kenzo Tenma".to_owned(),
                    role: CharacterRole::Main as i32,
                    sources: vec!["https://myanimelist.net/character/42/Kenzo_Tenma".to_owned()],
                    voice_actors: Vec::new(),
                },
                EpisodeCharacter {
                    name: "Nina Fortner".to_owned(),
                    role: CharacterRole::Supporting as i32,
                    sources: vec!["https://myanimelist.net/character/43".to_owned()],
                    voice_actors: Vec::new(),
                },
                EpisodeCharacter {
                    name: "Passer-by".to_owned(),
                    role: CharacterRole::Background as i32,
                    sources: vec!["https://anilist.co/character/44".to_owned()],
                    voice_actors: Vec::new(),
                },
                EpisodeCharacter {
                    name: "Unnamed".to_owned(),
                    role: CharacterRole::Unknown as i32,
                    sources: vec!["https://example.com/not-a-character".to_owned()],
                    voice_actors: Vec::new(),
                },
            ],
            ..Episode::default()
        };
        let mut second_episode = first_episode.clone();
        second_episode.images.reverse();
        second_episode.characters.reverse();

        assert_eq!(
            compute_save_episode_hash(&first_episode),
            compute_save_episode_hash(&second_episode)
        );
        let mut episode_with_ai_fields = first_episode.clone();
        episode_with_ai_fields.synopsis = Some("Tenma operates on a shot boy.".to_owned());
        episode_with_ai_fields.spoilers = Some("Tenma chooses to save the boy.".to_owned());
        assert_eq!(
            compute_save_episode_hash(&first_episode),
            compute_save_episode_hash(&episode_with_ai_fields)
        );
        let mut renumbered_episode = first_episode.clone();
        renumbered_episode.episode_number += 1;
        let mut reseasoned_episode = first_episode.clone();
        reseasoned_episode.season_number = Some(2);
        assert_ne!(
            compute_save_episode_hash(&first_episode),
            compute_save_episode_hash(&renumbered_episode)
        );
        assert_ne!(
            compute_save_episode_hash(&first_episode),
            compute_save_episode_hash(&reseasoned_episode)
        );

        let input = build_save_episode_input(
            SaveEpisodeRequest {
                episode_id: Uuid::now_v7().to_string(),
                expected_version: 1,
                episode: Some(first_episode),
                merge_version: 1,
                page_sources: Vec::new(),
            },
            None,
        )
        .expect("valid episode should map");
        assert_eq!(input.episode_number, 1);
        assert_eq!(input.duration_seconds, Some(1440));
        assert!(!input.is_filler);
        assert!(!input.is_recap);
        assert_eq!(input.titles.len(), 1);
        assert_eq!(input.streaming.len(), 1);
        let character_pages: Vec<(&str, &str, &str, &str)> = input
            .characters
            .iter()
            .map(|character| {
                let page_source = &character.character_page_source;
                (
                    page_source.page_key.provider().as_str(),
                    page_source.page_key.address().as_str(),
                    page_source.source.as_ref().map_or("", Url::as_str),
                    character.role.as_str(),
                )
            })
            .collect();
        assert_eq!(
            character_pages,
            vec![
                (
                    "mal",
                    "42",
                    "https://myanimelist.net/character/42/Kenzo_Tenma",
                    "MAIN"
                ),
                (
                    "mal",
                    "43",
                    "https://myanimelist.net/character/43",
                    "SUPPORTING"
                ),
                (
                    "anilist",
                    "44",
                    "https://anilist.co/character/44",
                    "BACKGROUND"
                ),
            ]
        );
    }

    fn first_page_key(reference: &mut ProtoEpisodeReference) -> &mut ProtoPageKey {
        reference.page_sources[0]
            .page_key
            .as_mut()
            .expect("the valid reference names one page")
    }

    fn build_valid_reference() -> ProtoEpisodeReference {
        ProtoEpisodeReference {
            episode_id: Uuid::now_v7().to_string(),
            episode_number: 1,
            title: "Placeholder".to_owned(),
            page_sources: vec![ProtoPageSource {
                page_key: Some(ProtoPageKey {
                    provider: "mal".to_owned(),
                    entity_type: EntityType::Episode as i32,
                    address: "21:1".to_owned(),
                }),
                source: String::new(),
                title: String::new(),
            }],
            list_entries: vec![ProtoEpisodeListEntry {
                provider: "mal".to_owned(),
                ..ProtoEpisodeListEntry::default()
            }],
        }
    }

    #[test]
    fn build_episode_references_invalid_reference_returns_invalid_argument() {
        assert!(build_episode_references(vec![build_valid_reference()]).is_ok());

        let mut untyped_reference = build_valid_reference();
        first_page_key(&mut untyped_reference).entity_type = EntityType::Unspecified as i32;
        let untyped_status = build_episode_references(vec![untyped_reference])
            .expect_err("an episode's page needs an entity type");
        assert!(
            untyped_status
                .message()
                .starts_with("episodes.page_sources.page_key.entity_type must be specified; "),
            "{untyped_status:?}"
        );
        let breaking_changes: Vec<fn(&mut ProtoEpisodeReference)> = vec![
            |reference| reference.episode_id = "not-a-uuid".to_owned(),
            |reference| first_page_key(reference).provider = "not_a_provider".to_owned(),
            |reference| first_page_key(reference).entity_type = EntityType::Anime as i32,
            |reference| {
                let page_key = first_page_key(reference);
                page_key.entity_type = EntityType::Anime as i32;
                page_key.address = "21".to_owned();
            },
            |reference| first_page_key(reference).address = "not-numeric".to_owned(),
            |reference| reference.page_sources[0].page_key = None,
            |reference| reference.list_entries[0].provider = "not_a_provider".to_owned(),
            |reference| {
                reference.list_entries[0].aired_at = Some(prost_types::Timestamp {
                    seconds: i64::MAX,
                    nanos: 0,
                });
            },
        ];

        for break_rule in breaking_changes {
            let mut broken_reference = build_valid_reference();
            break_rule(&mut broken_reference);

            let status = build_episode_references(vec![broken_reference])
                .expect_err("an invalid reference must be refused");

            assert_eq!(status.code(), Code::InvalidArgument);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "One table of refused episodes, then the accepted matching ID"
    )]
    fn build_save_episode_input_invalid_input_returns_invalid_argument() {
        let valid_episode = Episode {
            episode_number: 1,
            title: "Placeholder".to_owned(),
            ..Episode::default()
        };
        let invalid_cases = vec![
            ("not-a-uuid".to_owned(), valid_episode.clone()),
            (
                Uuid::now_v7().to_string(),
                Episode {
                    aired_at: Some(prost_types::Timestamp {
                        seconds: i64::MAX,
                        nanos: 0,
                    }),
                    ..valid_episode.clone()
                },
            ),
            (
                Uuid::now_v7().to_string(),
                Episode {
                    characters: vec![EpisodeCharacter {
                        role: 99,
                        ..EpisodeCharacter::default()
                    }],
                    ..valid_episode.clone()
                },
            ),
            (
                Uuid::now_v7().to_string(),
                Episode {
                    characters: vec![EpisodeCharacter {
                        role: CharacterRole::Unspecified as i32,
                        ..EpisodeCharacter::default()
                    }],
                    ..valid_episode.clone()
                },
            ),
            (
                Uuid::now_v7().to_string(),
                Episode {
                    id: Some(Uuid::now_v7().to_string()),
                    ..valid_episode.clone()
                },
            ),
        ];

        for (episode_id, episode) in invalid_cases {
            let status = build_save_episode_input(
                SaveEpisodeRequest {
                    episode_id,
                    expected_version: 1,
                    episode: Some(episode),
                    merge_version: 1,
                    page_sources: Vec::new(),
                },
                None,
            )
            .expect_err("an invalid episode must be refused");
            assert_eq!(status.code(), Code::InvalidArgument);
        }
        let episode_id = Uuid::now_v7();
        let matching_id_input = build_save_episode_input(
            SaveEpisodeRequest {
                episode_id: episode_id.to_string(),
                expected_version: 1,
                episode: Some(Episode {
                    id: Some(episode_id.to_string()),
                    ..valid_episode
                }),
                merge_version: 1,
                page_sources: Vec::new(),
            },
            None,
        )
        .expect("an episode whose ID matches the request is saved");
        assert_eq!(matching_id_input.episode_id, episode_id);
        let missing_episode_status = build_save_episode_input(
            SaveEpisodeRequest {
                episode_id: Uuid::now_v7().to_string(),
                expected_version: 1,
                episode: None,
                merge_version: 1,
                page_sources: Vec::new(),
            },
            None,
        )
        .expect_err("a request without an episode is refused");
        assert_eq!(missing_episode_status.code(), Code::InvalidArgument);

        for invalid_version in [0, -1] {
            let status = build_save_episode_input(
                SaveEpisodeRequest {
                    episode_id: Uuid::now_v7().to_string(),
                    expected_version: 1,
                    episode: Some(Episode {
                        episode_number: 1,
                        title: "Placeholder".to_owned(),
                        ..Episode::default()
                    }),
                    merge_version: invalid_version,
                    page_sources: Vec::new(),
                },
                None,
            )
            .expect_err("non-positive merge_version must be refused");
            assert_eq!(status.code(), Code::InvalidArgument);
        }
    }

    #[test]
    fn to_proto_episode_reference_round_trips_through_build_episode_references() {
        let known_episode = EpisodeReference {
            episode_id: Uuid::now_v7(),
            episode_number: 3,
            title: "Placeholder episode 3".to_owned(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::AniDb, DbEntityType::Episode, "3").unwrap(),
                source: Some(Url::parse("https://anidb.net/episode/3").expect("valid URL")),
                title: None,
            }],
            list_entries: vec![EpisodeListEntry {
                provider: Provider::Mal,
                title: Some("Placeholder episode 3".to_owned()),
                aired_at: chrono::DateTime::from_timestamp(1_700_000_000, 0),
                duration_seconds: Some(1440),
                is_filler: Some(true),
                is_recap: None,
            }],
        };

        let proto_reference = to_proto_episode_reference(known_episode.clone());
        let mapped_references = build_episode_references(vec![proto_reference]).unwrap();

        assert_eq!(mapped_references, vec![known_episode]);
    }

    #[test]
    fn compute_save_episode_hash_filled_episode_keeps_fixed_hash() {
        use crate::service::shared_proto::v1::{EpisodeStaff, VoiceActor};

        let episode = Episode {
            aired_at: Some(prost_types::Timestamp {
                seconds: 1_081_267_200,
                nanos: 0,
            }),
            anime_id: Some("01950000-0000-7000-8000-000000000001".to_owned()),
            duration_seconds: Some(1440),
            episode_number: 1,
            is_filler: true,
            id: Some("01950000-0000-7000-8000-000000000002".to_owned()),
            entity_type: EntityType::Episode as i32,
            is_recap: true,
            score: Some(8.5),
            season_number: Some(1),
            synopsis: Some("Tenma operates on a shot boy.".to_owned()),
            title: "Herr Dr. Tenma".to_owned(),
            title_japanese: Some("ヘル・ドクター・テンマ".to_owned()),
            title_romaji: Some("Heru Dokutaa Tenma".to_owned()),
            images: vec!["https://example.com/a.jpg".to_owned()],
            streaming: BTreeMap::from([(
                "crunchyroll".to_owned(),
                "https://crunchyroll.com/watch/1".to_owned(),
            )]),
            sources: vec!["https://myanimelist.net/anime/19/Monster/episode/1".to_owned()],
            characters: vec![EpisodeCharacter {
                name: "Kenzo Tenma".to_owned(),
                role: CharacterRole::Main as i32,
                sources: vec!["https://myanimelist.net/character/42/Kenzo_Tenma".to_owned()],
                voice_actors: vec![VoiceActor {
                    name: "Hidenobu Kiuchi".to_owned(),
                    ..VoiceActor::default()
                }],
            }],
            staff: vec![EpisodeStaff {
                name: "Masayuki Kojima".to_owned(),
                role: "Director".to_owned(),
                sources: vec!["https://myanimelist.net/people/5112".to_owned()],
            }],
            titles: BTreeMap::from([("en".to_owned(), "Herr Dr. Tenma".to_owned())]),
            spoilers: Some("Tenma chooses to save the boy.".to_owned()),
        };

        assert_eq!(
            compute_save_episode_hash(&episode),
            "1:d61bec802169be93fd07cf0b4589dcc4e57338a5d650d44665e03f1ee981a628"
        );
    }
}
