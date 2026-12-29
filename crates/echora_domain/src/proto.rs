//! Conversions between the domain types and the `shared_proto.v1` messages.
//!
//! Turning a domain value into a message cannot fail. Reading a message checks it the same
//! way the domain constructors do, in this order: the provider name, then the entity type,
//! then the address.

use std::fmt;
use std::sync::LazyLock;

use echora_protos::shared_proto::v1::{
    self as shared_proto, EntityType as ProtoEntityType, PageKey as ProtoPageKey,
};

use crate::error::write_choices;
use crate::lookup_enum::ProtoEnumChoice;
use crate::{
    AnimeRating, AnimeRelationType, AnimeSeason, AnimeStatus, AnimeType, CharacterRole,
    CompanyRole, EntityType, KeyError, LookupValueError, PageKey, Provider,
    SourceMaterialRelationType, SourceMaterialType,
};

/// Lists every `shared_proto.v1.EntityType` a request may name, with its number.
///
/// Services add it to an error about a missing or unknown entity type, so the caller sees the
/// accepted values. The list follows [`EntityType::ALL`].
///
/// # Examples
///
/// ```
/// assert_eq!(
///     echora_domain::build_proto_entity_type_choices(),
///     "ENTITY_TYPE_ANIME (1), ENTITY_TYPE_CHARACTER (2) or ENTITY_TYPE_EPISODE (3)"
/// );
/// ```
#[must_use]
pub fn build_proto_entity_type_choices() -> String {
    ProtoEntityTypeChoices.to_string()
}

/// Writes the proto entity type list that [`build_proto_entity_type_choices`] returns.
struct ProtoEntityTypeChoices;

impl fmt::Display for ProtoEntityTypeChoices {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let choices = EntityType::ALL.map(|entity_type| {
            let proto_entity_type = ProtoEntityType::from(entity_type);
            format!(
                "{} ({})",
                proto_entity_type.as_str_name(),
                i32::from(proto_entity_type)
            )
        });
        write_choices(formatter, &choices)
    }
}

impl From<EntityType> for ProtoEntityType {
    fn from(entity_type: EntityType) -> Self {
        match entity_type {
            EntityType::Anime => Self::Anime,
            EntityType::Character => Self::Character,
            EntityType::Episode => Self::Episode,
        }
    }
}

/// Reads a proto entity type, refusing `ENTITY_TYPE_UNSPECIFIED`.
impl TryFrom<ProtoEntityType> for EntityType {
    type Error = KeyError;

    fn try_from(proto_entity_type: ProtoEntityType) -> Result<Self, Self::Error> {
        match proto_entity_type {
            ProtoEntityType::Unspecified => Err(KeyError::unspecified_entity_type()),
            ProtoEntityType::Anime => Ok(Self::Anime),
            ProtoEntityType::Character => Ok(Self::Character),
            ProtoEntityType::Episode => Ok(Self::Episode),
        }
    }
}

/// Reads the enum number a proto message carries in its `entity_type` field.
///
/// A number the proto enum does not define is an unknown entity type, and `0` is
/// `ENTITY_TYPE_UNSPECIFIED`.
impl TryFrom<i32> for EntityType {
    type Error = KeyError;

    fn try_from(enum_number: i32) -> Result<Self, Self::Error> {
        ProtoEntityType::try_from(enum_number)
            .map_err(|_| KeyError::unknown_entity_type_number(enum_number))?
            .try_into()
    }
}

/// Lists the proto values `lookup_values` convert to, for an error about a refused one.
fn build_proto_choices<E, P>(
    lookup_values: &[E],
    get_value_name: fn(&P) -> &'static str,
) -> Vec<ProtoEnumChoice>
where
    E: Copy,
    P: From<E> + Into<i32>,
{
    lookup_values
        .iter()
        .map(|&lookup_value| {
            let proto_value = P::from(lookup_value);
            ProtoEnumChoice {
                value_name: get_value_name(&proto_value),
                enum_number: proto_value.into(),
            }
        })
        .collect()
}

/// Converts lookup enums to and from the `shared_proto.v1` enums of the same names.
///
/// Both directions name every value with no `_` arm, so a value added to either side fails the
/// build until the list holds it. The unspecified value and a number the proto does not define
/// are refused with their own errors.
macro_rules! impl_proto_conversions {
    ($($enum_name:ident { $($variant:ident),+ $(,)? })+) => {
        $(
            impl $enum_name {
                /// Lists the accepted proto values, built once for every error that shows them.
                fn list_proto_choices() -> &'static [ProtoEnumChoice] {
                    static PROTO_CHOICES: LazyLock<Vec<ProtoEnumChoice>> = LazyLock::new(|| {
                        build_proto_choices(
                            &$enum_name::ALL,
                            shared_proto::$enum_name::as_str_name,
                        )
                    });
                    &PROTO_CHOICES
                }
            }

            impl From<$enum_name> for shared_proto::$enum_name {
                fn from(lookup_value: $enum_name) -> Self {
                    match lookup_value {
                        $($enum_name::$variant => Self::$variant,)+
                    }
                }
            }

            impl TryFrom<shared_proto::$enum_name> for $enum_name {
                type Error = LookupValueError;

                fn try_from(proto_value: shared_proto::$enum_name) -> Result<Self, Self::Error> {
                    match proto_value {
                        shared_proto::$enum_name::Unspecified => {
                            Err(LookupValueError::new_unspecified(
                                stringify!($enum_name),
                                Self::list_proto_choices(),
                            ))
                        }
                        $(shared_proto::$enum_name::$variant => Ok(Self::$variant),)+
                    }
                }
            }

            impl TryFrom<i32> for $enum_name {
                type Error = LookupValueError;

                fn try_from(enum_number: i32) -> Result<Self, Self::Error> {
                    shared_proto::$enum_name::try_from(enum_number)
                        .map_err(|_| {
                            LookupValueError::new_unknown_number(
                                stringify!($enum_name),
                                enum_number,
                                Self::list_proto_choices(),
                            )
                        })?
                        .try_into()
                }
            }
        )+
    };
}

impl_proto_conversions! {
    AnimeType {
        Movie,
        Ona,
        Ova,
        Special,
        Tv,
        Unknown,
        Music,
        Pv,
        TvSpecial,
        TvShort,
        Cm,
        Other,
    }
    AnimeStatus {
        Finished,
        Upcoming,
        Ongoing,
        Unknown,
        Cancelled,
    }
    AnimeRating {
        G,
        Pg,
        Pg13,
        R,
        Rplus,
        Rx,
        Unknown,
    }
    AnimeSeason {
        Spring,
        Summer,
        Fall,
        Winter,
    }
    SourceMaterialType {
        Original,
        Manga,
        LightNovel,
        VisualNovel,
        Game,
        WebManga,
        WebNovel,
        Novel,
        OneShot,
        Doujinshi,
        Koma4,
        MixedMedia,
        Music,
        Radio,
        Book,
        PictureBook,
        CardGame,
        Other,
        Unknown,
        Manhwa,
        Manhua,
        Comic,
        LiveAction,
        Illustration,
        WesternMedia,
        Webtoon,
        FairyTale,
        ShortStory,
    }
    CharacterRole {
        Main,
        Supporting,
        Background,
        Unknown,
    }
    CompanyRole {
        Studio,
        Producer,
        Licensor,
        Unknown,
    }
    AnimeRelationType {
        Adaptation,
        AlternativeVersion,
        AlternativeSetting,
        Character,
        Crossover,
        FullStory,
        Other,
        ParentStory,
        Prequel,
        SameFranchise,
        SameSetting,
        Sequel,
        SideStory,
        SpinOff,
        Summary,
    }
    SourceMaterialRelationType {
        Adaptation,
        Source,
        SpinOff,
        Alternative,
        Other,
        Character,
        Sequel,
        Prequel,
        ParentStory,
        SideStory,
    }
}

impl From<&PageKey> for ProtoPageKey {
    fn from(page_key: &PageKey) -> Self {
        Self {
            provider: page_key.provider().as_str().to_owned(),
            entity_type: ProtoEntityType::from(page_key.entity_type()).into(),
            address: page_key.address().as_str().to_owned(),
        }
    }
}

/// Moves the page key's address into the message, where `From<&PageKey>` copies it.
impl From<PageKey> for ProtoPageKey {
    fn from(page_key: PageKey) -> Self {
        let (provider, entity_type, address) = page_key.into_parts();
        Self {
            provider: provider.as_str().to_owned(),
            entity_type: ProtoEntityType::from(entity_type).into(),
            address,
        }
    }
}

/// Reads a proto page key, checking its provider, entity type and address in that order.
impl TryFrom<ProtoPageKey> for PageKey {
    type Error = KeyError;

    fn try_from(proto_page_key: ProtoPageKey) -> Result<Self, Self::Error> {
        let provider: Provider = proto_page_key.provider.parse()?;
        let entity_type = EntityType::try_from(proto_page_key.entity_type)?;
        Self::new(provider, entity_type, proto_page_key.address)
    }
}

#[cfg(test)]
mod tests {
    use prost::Message as _;

    use super::*;

    #[test]
    fn proto_entity_type_numbers_match_entity_type_order() {
        for (position, entity_type) in EntityType::ALL.into_iter().enumerate() {
            let enum_number = ProtoEntityType::from(entity_type) as i32;
            assert_eq!(usize::try_from(enum_number).unwrap(), position + 1);
            assert_eq!(EntityType::try_from(enum_number).ok(), Some(entity_type));
        }
    }

    #[test]
    fn entity_type_try_from_unspecified_or_unknown_number_returns_distinct_errors() {
        let unspecified_error =
            EntityType::try_from(ProtoEntityType::Unspecified as i32).unwrap_err();
        assert!(unspecified_error.is_unspecified_entity_type());
        assert!(!unspecified_error.is_unknown_entity_type());
        assert_eq!(
            unspecified_error.to_string(),
            "entity type must be specified; expected ENTITY_TYPE_ANIME (1), \
             ENTITY_TYPE_CHARACTER (2) or ENTITY_TYPE_EPISODE (3)"
        );

        let unknown_error = EntityType::try_from(99).unwrap_err();
        assert!(unknown_error.is_unknown_entity_type());
        assert!(!unknown_error.is_unspecified_entity_type());
        assert_eq!(
            unknown_error.to_string(),
            "unknown EntityType number 99; expected ENTITY_TYPE_ANIME (1), \
             ENTITY_TYPE_CHARACTER (2) or ENTITY_TYPE_EPISODE (3)"
        );
    }

    fn assert_proto_numbers_round_trip<E, P>(lookup_values: &[E])
    where
        E: Copy + std::fmt::Debug + PartialEq + TryFrom<i32, Error = LookupValueError>,
        P: From<E> + Into<i32>,
    {
        for (position, &lookup_value) in lookup_values.iter().enumerate() {
            let enum_number: i32 = P::from(lookup_value).into();
            assert_eq!(usize::try_from(enum_number).unwrap(), position + 1);
            assert_eq!(E::try_from(enum_number), Ok(lookup_value));
        }
    }

    #[test]
    fn proto_enum_numbers_match_lookup_enum_order() {
        assert_proto_numbers_round_trip::<_, shared_proto::AnimeType>(&AnimeType::ALL);
        assert_proto_numbers_round_trip::<_, shared_proto::AnimeStatus>(&AnimeStatus::ALL);
        assert_proto_numbers_round_trip::<_, shared_proto::AnimeRating>(&AnimeRating::ALL);
        assert_proto_numbers_round_trip::<_, shared_proto::AnimeSeason>(&AnimeSeason::ALL);
        assert_proto_numbers_round_trip::<_, shared_proto::SourceMaterialType>(
            &SourceMaterialType::ALL,
        );
        assert_proto_numbers_round_trip::<_, shared_proto::CharacterRole>(&CharacterRole::ALL);
        assert_proto_numbers_round_trip::<_, shared_proto::CompanyRole>(&CompanyRole::ALL);
        assert_proto_numbers_round_trip::<_, shared_proto::AnimeRelationType>(
            &AnimeRelationType::ALL,
        );
        assert_proto_numbers_round_trip::<_, shared_proto::SourceMaterialRelationType>(
            &SourceMaterialRelationType::ALL,
        );
    }

    fn assert_unset_and_unknown_numbers_refused<E>(enum_name: &str)
    where
        E: std::fmt::Debug + TryFrom<i32, Error = LookupValueError>,
    {
        let unspecified_error = E::try_from(0).unwrap_err();
        assert!(unspecified_error.is_unspecified());
        assert!(
            unspecified_error
                .to_string()
                .starts_with(&format!("{enum_name} must be specified; expected ")),
            "{unspecified_error}"
        );

        let unknown_error = E::try_from(99).unwrap_err();
        assert!(!unknown_error.is_unspecified());
        assert!(
            unknown_error
                .to_string()
                .starts_with(&format!("unknown {enum_name} number 99; expected ")),
            "{unknown_error}"
        );
    }

    #[test]
    fn lookup_enum_try_from_refused_number_lists_accepted_proto_values() {
        let choices = "ANIME_SEASON_SPRING (1), ANIME_SEASON_SUMMER (2), ANIME_SEASON_FALL (3) \
                       or ANIME_SEASON_WINTER (4)";

        assert_eq!(
            AnimeSeason::try_from(0).unwrap_err().to_string(),
            format!("AnimeSeason must be specified; expected {choices}")
        );
        assert_eq!(
            AnimeSeason::try_from(-1).unwrap_err().to_string(),
            format!("unknown AnimeSeason number -1; expected {choices}")
        );
    }

    #[test]
    fn list_proto_choices_repeated_calls_share_one_list() {
        assert!(std::ptr::eq(
            AnimeSeason::list_proto_choices(),
            AnimeSeason::list_proto_choices()
        ));
    }

    #[test]
    fn lookup_enum_try_from_unspecified_or_unknown_number_returns_distinct_errors() {
        assert_unset_and_unknown_numbers_refused::<AnimeType>("AnimeType");
        assert_unset_and_unknown_numbers_refused::<AnimeStatus>("AnimeStatus");
        assert_unset_and_unknown_numbers_refused::<AnimeRating>("AnimeRating");
        assert_unset_and_unknown_numbers_refused::<AnimeSeason>("AnimeSeason");
        assert_unset_and_unknown_numbers_refused::<SourceMaterialType>("SourceMaterialType");
        assert_unset_and_unknown_numbers_refused::<CharacterRole>("CharacterRole");
        assert_unset_and_unknown_numbers_refused::<CompanyRole>("CompanyRole");
        assert_unset_and_unknown_numbers_refused::<AnimeRelationType>("AnimeRelationType");
        assert_unset_and_unknown_numbers_refused::<SourceMaterialRelationType>(
            "SourceMaterialRelationType",
        );
    }

    #[test]
    fn page_key_proto_round_trips_every_entity_type() {
        for (provider, entity_type, address, provider_name, entity_type_number) in [
            (Provider::Mal, EntityType::Anime, "40", "mal", 1),
            (Provider::Mal, EntityType::Character, "40", "mal", 2),
            (Provider::Mal, EntityType::Episode, "40:1", "mal", 3),
            (
                Provider::Kitsu,
                EntityType::Character,
                "cowboy-bebop",
                "kitsu",
                2,
            ),
            (
                Provider::Kitsu,
                EntityType::Episode,
                "cowboy-bebop",
                "kitsu",
                3,
            ),
        ] {
            let page_key = PageKey::new(provider, entity_type, address).unwrap();
            let proto_page_key = ProtoPageKey::from(&page_key);
            assert_eq!(proto_page_key.provider, provider_name);
            assert_eq!(proto_page_key.entity_type, entity_type_number);
            assert_eq!(proto_page_key.address, address);
            assert_eq!(ProtoPageKey::from(page_key.clone()), proto_page_key);
            assert_eq!(PageKey::try_from(proto_page_key).unwrap(), page_key);
        }
    }

    #[test]
    fn page_key_proto_keeps_wire_format() {
        let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "21").unwrap();
        let encoded_page_key = ProtoPageKey::from(&page_key).encode_to_vec();
        // provider "mal" (field 1), entity type ANIME = 1 (field 2), address "21" (field 3)
        assert_eq!(encoded_page_key, b"\x0a\x03mal\x10\x01\x1a\x0221");
        assert_eq!(
            ProtoPageKey::decode(encoded_page_key.as_slice()),
            Ok(ProtoPageKey {
                provider: "mal".to_owned(),
                entity_type: 1,
                address: "21".to_owned(),
            })
        );
    }

    #[test]
    fn page_key_try_from_invalid_proto_reports_first_invalid_field() {
        let valid_proto_page_key = ProtoPageKey {
            provider: "mal".to_owned(),
            entity_type: ProtoEntityType::Anime as i32,
            address: "21".to_owned(),
        };

        let unknown_provider_error = PageKey::try_from(ProtoPageKey {
            provider: "myanimelist".to_owned(),
            entity_type: ProtoEntityType::Unspecified as i32,
            address: "bad".to_owned(),
        })
        .unwrap_err();
        assert!(unknown_provider_error.is_unknown_provider());

        let unspecified_error = PageKey::try_from(ProtoPageKey {
            entity_type: ProtoEntityType::Unspecified as i32,
            address: "bad".to_owned(),
            ..valid_proto_page_key.clone()
        })
        .unwrap_err();
        assert!(unspecified_error.is_unspecified_entity_type());

        let invalid_address_error = PageKey::try_from(ProtoPageKey {
            address: "bad".to_owned(),
            ..valid_proto_page_key
        })
        .unwrap_err();
        assert!(invalid_address_error.is_invalid_address());
    }
}
