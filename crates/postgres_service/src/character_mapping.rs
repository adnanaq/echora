//! Protobuf-to-SQL mapping and canonical hashing for `Character`.
//!
//! A character's `animeography` names each work by its page URLs. Each URL becomes a work
//! page key, which the database joins to the work that holds the page, so a work stored
//! after the character still reaches it. `mangaography` URLs become source material
//! identifiers in the same way, which the database joins to `source_material_xref`.

use echora_domain::{CharacterRole, EntityType as DbEntityType};
use postgres_db::{
    CharacterAppearanceInput, CharacterMangaographyInput, MangaographyPage, SaveCharacterInput,
};
use tonic::Status;

use crate::anime_mapping::build_defined_terms;
use crate::anime_relations_mapping::{
    build_page_source_from_url, build_source_material_xref_from_url, find_entity_type_text,
    parse_anime_target_from_url,
};
use crate::record_hash::{HashedRecord, RecordFields, compute_record_hash};
use crate::service::postgres_service_proto::v1::SaveCharacterRequest;
use crate::service::shared_proto::v1::{Character, Ography, VoiceActor};
use crate::service::{
    map_enum_number, parse_page_sources, parse_page_title, parse_uuid_arg, validate_body_entity_id,
    validate_merge_version,
};

/// Current canonical hash format prefix embedded in `character.merged_record_hash`.
const CHARACTER_HASH_FORMAT: u16 = 2;

/// Maps a `SaveCharacterRequest` payload into [`SaveCharacterInput`].
///
/// `roles` and `anime_ids` are read through the works the character's pages name, so the
/// save ignores them, and so does the change hash.
///
/// # Errors
///
/// Returns [`Status::invalid_argument`] when `character_id` is not a valid UUID,
/// `merge_version` is not positive, the character is missing, a role is unknown, `favorites`
/// does not fit the stored column, or a page source has no valid page key.
pub fn build_save_character_input(
    request: SaveCharacterRequest,
    traceparent: Option<String>,
) -> Result<SaveCharacterInput, Status> {
    let SaveCharacterRequest {
        character_id: character_id_text,
        expected_version,
        character,
        merge_version,
        page_sources,
    } = request;
    let character_id = parse_uuid_arg(&character_id_text, "character_id")?;
    let merge_version = validate_merge_version(merge_version)?;
    let character =
        character.ok_or_else(|| Status::invalid_argument("character must be provided"))?;
    let page_sources = parse_page_sources(page_sources, "page_sources")?;
    let merged_record_hash = compute_save_character_hash(&character);

    let Character {
        description: _,
        favorites,
        id: body_character_id,
        entity_type: _,
        name,
        name_native,
        roles: _,
        anime_ids: _,
        animeography,
        traits,
        images,
        mangaography,
        name_variations,
        nicknames,
        sources: _,
        voice_actors: _,
        attributes,
        spoiler_attributes,
        spoilers: _,
    } = character;
    validate_body_entity_id(
        "character.id",
        body_character_id.as_deref().unwrap_or_default(),
        character_id,
    )?;

    let favorites = favorites
        .map(i32::try_from)
        .transpose()
        .map_err(|_| Status::invalid_argument("favorites does not fit a 32-bit count"))?;

    Ok(SaveCharacterInput {
        character_id,
        expected_version,
        name,
        name_native,
        favorites,
        name_variations,
        nicknames,
        traits: build_defined_terms("trait", traits)?,
        images,
        attributes,
        spoiler_attributes,
        animeography: map_character_animeography(animeography)?,
        mangaography: map_character_mangaography(mangaography)?,
        merged_record_hash,
        merge_version,
        traceparent,
        page_sources,
    })
}

/// Converts the works a character appears in into one appearance per work page URL.
///
/// A URL that names no provider's anime page is left out, and so is an entry with none.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unknown character role.
fn map_character_animeography(
    animeography: Vec<Ography>,
) -> Result<Vec<CharacterAppearanceInput>, Status> {
    let mut appearances = Vec::new();
    for Ography {
        title,
        role,
        sources,
    } in animeography
    {
        let mapped_role: CharacterRole = map_enum_number(role, "character.animeography.role")?;
        for source_url in sources {
            if let Some(anime_page_source) = build_page_source_from_url(
                &source_url,
                &title,
                DbEntityType::Anime,
                parse_anime_target_from_url,
            ) {
                appearances.push(CharacterAppearanceInput {
                    anime_page_source,
                    role: mapped_role,
                });
            }
        }
    }
    Ok(appearances)
}

/// Converts the manga and novels a character appears in into mangaography entries.
///
/// Each entry keeps its role, and the URLs that name a provider's manga or novel page become
/// its cross-references, each with the title the character's pages give. Any other URL is left
/// out, and an entry with no such URL is dropped.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an unknown character role.
fn map_character_mangaography(
    mangaography: Vec<Ography>,
) -> Result<Vec<CharacterMangaographyInput>, Status> {
    let mut entries = Vec::new();
    for Ography {
        title,
        role,
        sources,
    } in mangaography
    {
        let mapped_role: CharacterRole = map_enum_number(role, "character.mangaography.role")?;
        let title = parse_page_title(&title);
        let pages: Vec<MangaographyPage> = sources
            .into_iter()
            .filter_map(build_source_material_xref_from_url)
            .map(|xref| MangaographyPage {
                xref,
                title: title.clone(),
            })
            .collect();
        if !pages.is_empty() {
            entries.push(CharacterMangaographyInput {
                role: mapped_role,
                pages,
            });
        }
    }
    Ok(entries)
}

/// Computes the change hash of a character save from its named fields.
#[must_use]
pub fn compute_save_character_hash(character: &Character) -> String {
    compute_record_hash(CHARACTER_HASH_FORMAT, |fields| {
        character.add_hashed_fields(fields);
    })
}

/// Leaves out `roles` and `anime_ids`, which are read from the works the character's pages name
/// and never stored, and the AI-only `description` and `spoilers`, which the save never writes.
impl HashedRecord for Character {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            description: _,
            favorites,
            id,
            entity_type,
            name,
            name_native,
            roles: _,
            anime_ids: _,
            animeography,
            traits,
            images,
            mangaography,
            name_variations,
            nicknames,
            sources,
            voice_actors,
            attributes,
            spoiler_attributes,
            spoilers: _,
        } = self;
        fields.add_optional_number("favorites", *favorites);
        fields.add_optional_text("id", id.as_deref());
        fields.add_enum_text(
            "entity_type",
            *entity_type,
            find_entity_type_text(*entity_type),
        );
        fields.add_text("name", name);
        fields.add_optional_text("name_native", name_native.as_deref());
        fields.add_unordered_records("animeography", animeography);
        fields.add_unordered_records("traits", traits);
        fields.add_unordered_texts("images", images);
        fields.add_unordered_records("mangaography", mangaography);
        fields.add_unordered_texts("name_variations", name_variations);
        fields.add_unordered_texts("nicknames", nicknames);
        fields.add_unordered_texts("sources", sources);
        fields.add_unordered_records("voice_actors", voice_actors);
        fields.add_value_map("attributes", attributes);
        fields.add_value_map("spoiler_attributes", spoiler_attributes);
    }
}

impl HashedRecord for Ography {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            title,
            role,
            sources,
        } = self;
        fields.add_text("title", title);
        fields.add_lookup_value::<CharacterRole>("role", *role);
        fields.add_unordered_texts("sources", sources);
    }
}

impl HashedRecord for VoiceActor {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self {
            name,
            native_name,
            id,
            language,
            image,
            biography,
            birth_date,
            blood_type,
            character_assignments,
            sources,
        } = self;
        fields.add_text("name", name);
        fields.add_optional_text("native_name", native_name.as_deref());
        fields.add_optional_text("id", id.as_deref());
        fields.add_optional_text("language", language.as_deref());
        fields.add_optional_text("image", image.as_deref());
        fields.add_optional_text("biography", biography.as_deref());
        fields.add_optional_text("birth_date", birth_date.as_deref());
        fields.add_optional_text("blood_type", blood_type.as_deref());
        fields.add_unordered_texts("character_assignments", character_assignments);
        fields.add_unordered_texts("sources", sources);
    }
}

#[cfg(test)]
mod tests {
    use tonic::Code;

    use std::collections::BTreeMap;

    use echora_domain::{PageKey, Provider};
    use postgres_db::PageSource;
    use url::Url;

    use postgres_db::SourceMaterialXref;

    use super::*;
    use crate::record_hash::{assert_each_field_changes_hash, reset_field};
    use crate::service::shared_proto::v1::CharacterRole;
    use uuid::Uuid;

    fn build_ography(title: &str, role: CharacterRole, sources: &[&str]) -> Ography {
        Ography {
            title: title.to_owned(),
            role: role as i32,
            sources: sources.iter().map(|source| (*source).to_owned()).collect(),
        }
    }

    fn build_character() -> Character {
        Character {
            description: Some("Captain of the Straw Hats".to_owned()),
            favorites: Some(150_000),
            id: None,
            entity_type: 0,
            name: "Monkey D. Luffy".to_owned(),
            name_native: Some("モンキー・D・ルフィ".to_owned()),
            roles: vec![CharacterRole::Main as i32],
            anime_ids: vec!["0190e4c2-0000-7000-8000-000000000001".to_owned()],
            animeography: vec![
                build_ography(
                    "One Piece",
                    CharacterRole::Main,
                    &[
                        "https://myanimelist.net/anime/21/One_Piece",
                        "https://anilist.co/anime/21",
                        "https://myanimelist.net/manga/13",
                    ],
                ),
                build_ography(
                    "No page",
                    CharacterRole::Supporting,
                    &["https://example.com/x"],
                ),
            ],
            traits: vec![
                crate::anime_mapping::build_test_defined_term("rubber", "Rubber", 1),
                crate::anime_mapping::build_test_defined_term("captain", "Captain", 2),
            ],
            images: vec!["https://cdn.example/luffy.jpg".to_owned()],
            mangaography: vec![
                build_ography(
                    "One Piece",
                    CharacterRole::Main,
                    &[
                        "https://myanimelist.net/manga/13/One_Piece",
                        "https://anilist.co/manga/30013",
                        "https://myanimelist.net/anime/21",
                    ],
                ),
                build_ography("No page", CharacterRole::Main, &["https://example.com/y"]),
            ],
            name_variations: vec!["Luffy".to_owned()],
            nicknames: vec!["Straw Hat".to_owned()],
            sources: vec!["https://myanimelist.net/character/40".to_owned()],
            voice_actors: Vec::new(),
            attributes: BTreeMap::from([("Age".to_owned(), "19".to_owned())]),
            spoiler_attributes: BTreeMap::from([("bounty".to_owned(), "3,000,000,000".to_owned())]),
            spoilers: None,
        }
    }

    #[test]
    fn compute_save_character_hash_empty_character_keeps_fixed_hash() {
        assert_eq!(
            compute_save_character_hash(&Character::default()),
            "2:fef322b1367028d118531953b6cf4828642a1c4d9219f5d996692abba204ad1e"
        );
    }

    #[test]
    fn build_save_character_input_maps_fields_anime_pages_and_source_material() {
        let character_id = Uuid::now_v7();

        let input = build_save_character_input(
            SaveCharacterRequest {
                character_id: character_id.to_string(),
                expected_version: 3,
                character: Some(build_character()),
                merge_version: 2,
                page_sources: Vec::new(),
            },
            Some("00-trace".to_owned()),
        )
        .expect("map the character");

        assert_eq!(input.character_id, character_id);
        assert_eq!((input.expected_version, input.merge_version), (3, 2));
        assert_eq!(input.favorites, Some(150_000));
        assert!(input.merged_record_hash.starts_with("2:"));
        assert_eq!(input.traceparent.as_deref(), Some("00-trace"));
        assert_eq!(
            input.attributes,
            BTreeMap::from([("Age".to_owned(), "19".to_owned())])
        );
        assert_eq!(
            input.spoiler_attributes,
            BTreeMap::from([("bounty".to_owned(), "3,000,000,000".to_owned())])
        );
        assert_eq!(
            input.animeography,
            vec![
                CharacterAppearanceInput {
                    anime_page_source: PageSource {
                        page_key: PageKey::new(Provider::Mal, DbEntityType::Anime, "21")
                            .expect("valid page key"),
                        source: Some(
                            Url::parse("https://myanimelist.net/anime/21/One_Piece")
                                .expect("valid URL")
                        ),
                        title: Some("One Piece".to_owned()),
                    },
                    role: echora_domain::CharacterRole::Main,
                },
                CharacterAppearanceInput {
                    anime_page_source: PageSource {
                        page_key: PageKey::new(Provider::AniList, DbEntityType::Anime, "21")
                            .expect("valid page key"),
                        source: Some(Url::parse("https://anilist.co/anime/21").expect("valid URL")),
                        title: Some("One Piece".to_owned()),
                    },
                    role: echora_domain::CharacterRole::Main,
                },
            ]
        );
        assert_eq!(
            input.mangaography,
            vec![CharacterMangaographyInput {
                role: echora_domain::CharacterRole::Main,
                pages: vec![
                    MangaographyPage {
                        xref: SourceMaterialXref {
                            provider: Provider::Mal,
                            external_id: "13".to_owned(),
                            url: "https://myanimelist.net/manga/13/One_Piece".to_owned(),
                        },
                        title: Some("One Piece".to_owned())
                    },
                    MangaographyPage {
                        xref: SourceMaterialXref {
                            provider: Provider::AniList,
                            external_id: "30013".to_owned(),
                            url: "https://anilist.co/manga/30013".to_owned(),
                        },
                        title: Some("One Piece".to_owned())
                    },
                ],
            },]
        );
    }

    #[test]
    fn map_character_mangaography_untitled_entry_keeps_page_without_title() {
        let entries = map_character_mangaography(vec![
            build_ography(
                "",
                CharacterRole::Main,
                &["https://myanimelist.net/manga/13/One_Piece"],
            ),
            build_ography(
                "Not a manga page",
                CharacterRole::Main,
                &["https://myanimelist.net/anime/21/One_Piece", "not a URL"],
            ),
        ])
        .expect("map the mangaography");

        assert_eq!(
            entries,
            vec![CharacterMangaographyInput {
                role: echora_domain::CharacterRole::Main,
                pages: vec![MangaographyPage {
                    xref: SourceMaterialXref {
                        provider: Provider::Mal,
                        external_id: "13".to_owned(),
                        url: "https://myanimelist.net/manga/13/One_Piece".to_owned(),
                    },
                    title: None,
                }],
            }]
        );
    }

    #[test]
    fn build_save_character_input_invalid_request_returns_invalid_argument() {
        let mut unspecified_role = build_character();
        unspecified_role.animeography[0].role = CharacterRole::Unspecified as i32;
        let mut unknown_manga_role = build_character();
        unknown_manga_role.mangaography[0].role = 99;
        let mut oversized_favorites = build_character();
        oversized_favorites.favorites = Some(i64::from(i32::MAX) + 1);
        let mut other_character_id = build_character();
        other_character_id.id = Some(Uuid::now_v7().to_string());
        let valid_id = Uuid::now_v7().to_string();

        for (character_id_text, character) in [
            ("not-a-uuid", build_character()),
            (valid_id.as_str(), oversized_favorites),
            (valid_id.as_str(), other_character_id),
        ] {
            let status = build_save_character_input(
                SaveCharacterRequest {
                    character_id: character_id_text.to_owned(),
                    expected_version: 1,
                    character: Some(character),
                    merge_version: 1,
                    page_sources: Vec::new(),
                },
                None,
            )
            .expect_err("the request is refused");
            assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        }
        for (character, expected_start) in [
            (
                unspecified_role,
                "character.animeography.role: CharacterRole must be specified; \
                 expected CHARACTER_ROLE_MAIN (1), ",
            ),
            (
                unknown_manga_role,
                "character.mangaography.role: unknown CharacterRole number 99; \
                 expected CHARACTER_ROLE_MAIN (1), ",
            ),
        ] {
            let status = build_save_character_input(
                SaveCharacterRequest {
                    character_id: valid_id.clone(),
                    expected_version: 1,
                    character: Some(character),
                    merge_version: 1,
                    page_sources: Vec::new(),
                },
                None,
            )
            .expect_err("the role is refused");
            assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
            assert!(status.message().starts_with(expected_start), "{status:?}");
        }
        let missing_character_status = build_save_character_input(
            SaveCharacterRequest {
                character_id: valid_id.clone(),
                expected_version: 1,
                character: None,
                merge_version: 1,
                page_sources: Vec::new(),
            },
            None,
        )
        .expect_err("a request without a character is refused");
        assert_eq!(missing_character_status.code(), Code::InvalidArgument);
        let mut matching_character_id = build_character();
        matching_character_id.id = Some(valid_id.clone());
        build_save_character_input(
            SaveCharacterRequest {
                character_id: valid_id.clone(),
                expected_version: 1,
                character: Some(matching_character_id),
                merge_version: 1,
                page_sources: Vec::new(),
            },
            None,
        )
        .expect("a character whose ID matches the request is saved");

        for invalid_version in [0, -1] {
            let status = build_save_character_input(
                SaveCharacterRequest {
                    character_id: valid_id.clone(),
                    expected_version: 1,
                    character: Some(build_character()),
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
    fn compute_save_character_hash_ignores_order_and_read_fields_and_tracks_content() {
        let character = build_character();
        let mut reordered_character = character.clone();
        reordered_character.traits.reverse();
        reordered_character.animeography.reverse();
        reordered_character.animeography[1].sources.reverse();
        reordered_character.mangaography.reverse();
        reordered_character.roles = vec![CharacterRole::Background as i32];
        reordered_character.anime_ids.clear();
        let mut renamed_character = character.clone();
        renamed_character.name = "Luffy".to_owned();
        let mut recast_character = character.clone();
        recast_character.animeography[0].role = CharacterRole::Supporting as i32;
        let mut character_with_ai_fields = character.clone();
        character_with_ai_fields.description = Some("Rubber-bodied pirate captain.".to_owned());
        character_with_ai_fields.spoilers = Some("Awakens Gear 5 on Onigashima.".to_owned());
        let mut changed_spoiler_attr_character = character.clone();
        changed_spoiler_attr_character
            .spoiler_attributes
            .insert("bounty".to_owned(), "4,000,000,000".to_owned());

        let character_hash = compute_save_character_hash(&character);

        assert!(character_hash.starts_with("2:"));
        assert_eq!(character_hash.len(), 66);
        assert_eq!(
            character_hash,
            compute_save_character_hash(&reordered_character)
        );
        assert_eq!(
            character_hash,
            compute_save_character_hash(&character_with_ai_fields)
        );
        assert_ne!(
            character_hash,
            compute_save_character_hash(&changed_spoiler_attr_character)
        );
        assert_ne!(
            character_hash,
            compute_save_character_hash(&renamed_character)
        );
        assert_ne!(
            character_hash,
            compute_save_character_hash(&recast_character)
        );
    }

    #[test]
    fn compute_save_character_hash_ignores_voice_actor_order_and_tracks_content() {
        use crate::service::shared_proto::v1::VoiceActor;

        let mut character = build_character();
        character.voice_actors = vec![
            VoiceActor {
                name: "Mayumi Tanaka".to_owned(),
                language: Some("ja".to_owned()),
                sources: vec![
                    "https://myanimelist.net/people/75".to_owned(),
                    "https://anilist.co/staff/95075".to_owned(),
                ],
                character_assignments: vec!["Monkey D. Luffy".to_owned(), "Krillin".to_owned()],
                ..VoiceActor::default()
            },
            VoiceActor {
                name: "Colleen Clinkenbeard".to_owned(),
                language: Some("en".to_owned()),
                sources: vec!["https://myanimelist.net/people/181".to_owned()],
                character_assignments: vec!["Monkey D. Luffy".to_owned()],
                ..VoiceActor::default()
            },
        ];
        let mut reordered = character.clone();
        reordered.voice_actors.reverse();
        reordered.voice_actors[1].sources.reverse();
        reordered.voice_actors[1].character_assignments.reverse();

        let mut edited = character.clone();
        edited.voice_actors[0].language = Some("jp".to_owned());

        assert_eq!(
            compute_save_character_hash(&character),
            compute_save_character_hash(&reordered)
        );
        assert_ne!(
            compute_save_character_hash(&character),
            compute_save_character_hash(&edited)
        );
    }

    fn build_filled_character() -> Character {
        use crate::service::shared_proto::v1::{EntityType, VoiceActor};

        Character {
            id: Some("0190e4c2-0000-7000-8000-000000000002".to_owned()),
            entity_type: EntityType::Character as i32,
            voice_actors: vec![VoiceActor {
                name: "Mayumi Tanaka".to_owned(),
                native_name: Some("田中 真弓".to_owned()),
                id: Some("0190e4c2-0000-7000-8000-000000000003".to_owned()),
                language: Some("ja".to_owned()),
                image: Some("https://cdn.example/tanaka.jpg".to_owned()),
                biography: Some("Voice actor from Tokyo".to_owned()),
                birth_date: Some("1955-01-15".to_owned()),
                blood_type: Some("B".to_owned()),
                character_assignments: vec!["Monkey D. Luffy".to_owned()],
                sources: vec!["https://myanimelist.net/people/75".to_owned()],
            }],
            spoilers: Some("Awakens Gear 5".to_owned()),
            ..build_character()
        }
    }

    #[test]
    fn compute_save_character_hash_filled_character_keeps_fixed_hash() {
        assert_eq!(
            compute_save_character_hash(&build_filled_character()),
            "2:fcfe8c67ab03f06e35cceea89be823048f325b5eca637814a0f6767f03024920"
        );
    }

    #[test]
    fn compute_save_character_hash_each_cleared_field_changes_hash() {
        assert_each_field_changes_hash(
            &build_filled_character(),
            compute_save_character_hash,
            &[
                ("favorites", |character| {
                    reset_field(&mut character.favorites);
                }),
                ("id", |character| reset_field(&mut character.id)),
                ("entity_type", |character| {
                    reset_field(&mut character.entity_type);
                }),
                ("name", |character| reset_field(&mut character.name)),
                ("name_native", |character| {
                    reset_field(&mut character.name_native);
                }),
                ("animeography", |character| {
                    reset_field(&mut character.animeography);
                }),
                ("traits", |character| reset_field(&mut character.traits)),
                ("images", |character| reset_field(&mut character.images)),
                ("mangaography", |character| {
                    reset_field(&mut character.mangaography);
                }),
                ("name_variations", |character| {
                    reset_field(&mut character.name_variations);
                }),
                ("nicknames", |character| {
                    reset_field(&mut character.nicknames);
                }),
                ("sources", |character| reset_field(&mut character.sources)),
                ("voice_actors", |character| {
                    reset_field(&mut character.voice_actors);
                }),
                ("attributes", |character| {
                    reset_field(&mut character.attributes);
                }),
                ("spoiler_attributes", |character| {
                    reset_field(&mut character.spoiler_attributes);
                }),
                ("animeography.title", |character| {
                    reset_field(&mut character.animeography[0].title);
                }),
                ("animeography.role", |character| {
                    reset_field(&mut character.animeography[0].role);
                }),
                ("animeography.sources", |character| {
                    reset_field(&mut character.animeography[0].sources);
                }),
                ("mangaography.title", |character| {
                    reset_field(&mut character.mangaography[0].title);
                }),
                ("mangaography.role", |character| {
                    reset_field(&mut character.mangaography[0].role);
                }),
                ("mangaography.sources", |character| {
                    reset_field(&mut character.mangaography[0].sources);
                }),
                ("traits.name", |character| {
                    reset_field(&mut character.traits[0].name);
                }),
                ("traits.key", |character| {
                    reset_field(&mut character.traits[0].key);
                }),
                ("traits.provider_rank", |character| {
                    reset_field(&mut character.traits[0].provider_rank);
                }),
                ("voice_actors.name", |character| {
                    reset_field(&mut character.voice_actors[0].name);
                }),
                ("voice_actors.native_name", |character| {
                    reset_field(&mut character.voice_actors[0].native_name);
                }),
                ("voice_actors.id", |character| {
                    reset_field(&mut character.voice_actors[0].id);
                }),
                ("voice_actors.language", |character| {
                    reset_field(&mut character.voice_actors[0].language);
                }),
                ("voice_actors.image", |character| {
                    reset_field(&mut character.voice_actors[0].image);
                }),
                ("voice_actors.biography", |character| {
                    reset_field(&mut character.voice_actors[0].biography);
                }),
                ("voice_actors.birth_date", |character| {
                    reset_field(&mut character.voice_actors[0].birth_date);
                }),
                ("voice_actors.blood_type", |character| {
                    reset_field(&mut character.voice_actors[0].blood_type);
                }),
                ("voice_actors.character_assignments", |character| {
                    reset_field(&mut character.voice_actors[0].character_assignments);
                }),
                ("voice_actors.sources", |character| {
                    reset_field(&mut character.voice_actors[0].sources);
                }),
            ],
        );
    }
}
