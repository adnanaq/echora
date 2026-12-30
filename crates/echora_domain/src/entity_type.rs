//! The kinds of catalogue entity: works, characters and episodes.

use std::fmt;
use std::str::FromStr;

use crate::KeyError;
use crate::correctable_field::{ANIME_FIELDS, CHARACTER_FIELDS, CorrectableField, EPISODE_FIELDS};

/// Type of catalogue entity, which is also what a provider page describes.
///
/// The variants follow the numbering of `shared_proto.v1.EntityType` (anime 1,
/// character 2, episode 3), and [`Ord`] sorts them in that order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize, serde::Serialize),
    serde(try_from = "String", into = "&'static str")
)]
pub enum EntityType {
    /// A work (anime).
    Anime,
    /// A character.
    Character,
    /// An episode of a work.
    Episode,
}

impl EntityType {
    /// Every entity type, in `shared_proto.v1.EntityType` number order.
    pub const ALL: [Self; 3] = [Self::Anime, Self::Character, Self::Episode];

    /// Returns the lookup table key for this entity type.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::EntityType;
    ///
    /// assert_eq!(EntityType::Anime.as_str(), "anime");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Anime => "anime",
            Self::Character => "character",
            Self::Episode => "episode",
        }
    }

    /// Returns the names of this entity type's fields that only the AI or a correction fills.
    ///
    /// No provider has a value for these fields, so the merge and the `Save*` methods never
    /// write them, and corrections of them never reach the merge. The visible field is written
    /// only by the methods that decide it: a direct AI save, an approval and the feel pass,
    /// each taking the correction when there is one and otherwise the AI value. The names are
    /// the `shared_proto.v1` field names, as corrections and AI values name them.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::EntityType;
    ///
    /// assert_eq!(
    ///     EntityType::Character.get_ai_only_field_names(),
    ///     ["description", "spoilers"]
    /// );
    /// ```
    #[must_use]
    pub const fn get_ai_only_field_names(self) -> &'static [&'static str] {
        match self {
            Self::Anime => &[
                "atmosphere",
                "mood",
                "plot",
                "setting",
                "spoilers",
                "synopsis",
            ],
            Self::Character => &["description", "spoilers"],
            Self::Episode => &["spoilers", "synopsis"],
        }
    }

    /// Returns this entity type's fields that an approved correction may override.
    ///
    /// The fields are sorted by name. The merge applies a correction only when its name is one
    /// of these, so nothing else should be stored or approved as a correction of a merged field.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::EntityType;
    ///
    /// let field_names: Vec<_> = EntityType::Character
    ///     .get_correctable_fields()
    ///     .iter()
    ///     .map(|field| field.get_field_name())
    ///     .collect();
    /// assert_eq!(field_names, ["name", "name_native"]);
    /// ```
    #[must_use]
    pub const fn get_correctable_fields(self) -> &'static [CorrectableField] {
        match self {
            Self::Anime => ANIME_FIELDS,
            Self::Character => CHARACTER_FIELDS,
            Self::Episode => EPISODE_FIELDS,
        }
    }

    /// Returns this entity type's correctable field named exactly `field_name`.
    ///
    /// `None` means the merge would refuse the correction. The name of a nested object, such as
    /// `aired_dates`, finds nothing, because only its parts can be corrected.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::{CorrectableFieldKind, CorrectionValueType, EntityType};
    ///
    /// let episode_count = EntityType::Anime
    ///     .find_correctable_field("episode_count")
    ///     .expect("an episode count can be corrected");
    /// assert_eq!(episode_count.get_value_type(), CorrectionValueType::Integer);
    /// assert_eq!(episode_count.get_field_kind(), CorrectableFieldKind::ReleaseSchedule);
    ///
    /// assert!(EntityType::Anime.find_correctable_field("aired_dates").is_none());
    /// ```
    #[must_use]
    pub fn find_correctable_field(self, field_name: impl AsRef<str>) -> Option<CorrectableField> {
        let field_name = field_name.as_ref();
        self.get_correctable_fields()
            .iter()
            .copied()
            .find(|field| field.get_field_name() == field_name)
    }
}

impl fmt::Display for EntityType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<EntityType> for &'static str {
    fn from(entity_type: EntityType) -> Self {
        entity_type.as_str()
    }
}

impl FromStr for EntityType {
    type Err = KeyError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|entity_type| entity_type.as_str() == raw)
            .ok_or_else(|| KeyError::unknown_entity_type(raw))
    }
}

impl TryFrom<String> for EntityType {
    type Error = KeyError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CorrectableFieldKind, CorrectionValueType};

    #[test]
    fn entity_type_from_str_round_trips_every_lookup_value() {
        for entity_type in EntityType::ALL {
            let name = entity_type.as_str();
            assert_eq!(name.parse::<EntityType>().ok(), Some(entity_type));
            assert_eq!(
                EntityType::try_from(name.to_owned()).ok(),
                Some(entity_type)
            );
            assert_eq!(<&'static str>::from(entity_type), name);
            assert_eq!(entity_type.to_string(), name);
        }
    }

    #[test]
    fn entity_type_all_sorted_by_declaration_order() {
        let mut sorted_entity_types = EntityType::ALL;
        sorted_entity_types.sort_unstable();
        assert_eq!(sorted_entity_types, EntityType::ALL);
    }

    #[test]
    fn get_ai_only_field_names_lists_every_agent_filled_field_per_entity_type() {
        assert_eq!(
            EntityType::Anime.get_ai_only_field_names(),
            [
                "atmosphere",
                "mood",
                "plot",
                "setting",
                "spoilers",
                "synopsis"
            ]
        );
        assert_eq!(
            EntityType::Episode.get_ai_only_field_names(),
            ["spoilers", "synopsis"]
        );
        assert_eq!(
            EntityType::Character.get_ai_only_field_names(),
            ["description", "spoilers"]
        );
    }

    #[test]
    fn get_correctable_fields_sorted_and_free_of_overlapping_names() {
        for entity_type in EntityType::ALL {
            let field_names: Vec<_> = entity_type
                .get_correctable_fields()
                .iter()
                .map(|field| field.get_field_name())
                .collect();
            assert!(
                field_names.is_sorted_by(|earlier, later| earlier < later),
                "{entity_type} fields are unsorted or repeated: {field_names:?}"
            );
            for field_name in &field_names {
                let parent_names = field_name
                    .match_indices('.')
                    .map(|(position, _)| &field_name[..position]);
                for parent_name in parent_names {
                    assert!(
                        !field_names.contains(&parent_name),
                        "{entity_type} lists both {parent_name} and {field_name}"
                    );
                }
            }
        }
    }

    #[test]
    fn find_correctable_field_every_listed_name_returns_its_field() {
        for entity_type in EntityType::ALL {
            for field in entity_type.get_correctable_fields() {
                assert_eq!(
                    entity_type.find_correctable_field(field.get_field_name()),
                    Some(*field)
                );
            }
        }
    }

    #[test]
    fn find_correctable_field_ai_only_name_returns_none() {
        for entity_type in EntityType::ALL {
            for field_name in entity_type.get_ai_only_field_names() {
                assert_eq!(entity_type.find_correctable_field(field_name), None);
            }
        }
    }

    #[test]
    fn find_correctable_field_name_outside_list_returns_none() {
        let refused_names = [
            (EntityType::Anime, "id"),
            (EntityType::Anime, "entity_type"),
            (EntityType::Anime, "genres"),
            (EntityType::Anime, "titles.en"),
            (EntityType::Anime, "score.mean"),
            (EntityType::Anime, "broadcast.next_episode_at"),
            (EntityType::Anime, "aired_dates"),
            (EntityType::Anime, "name"),
            (EntityType::Anime, ""),
            (EntityType::Anime, "year."),
            (EntityType::Anime, ".year"),
            (EntityType::Anime, "aired_dates..aired_to"),
            (EntityType::Anime, "Year"),
            (EntityType::Anime, " year"),
            (EntityType::Episode, "anime_id"),
            (EntityType::Episode, "episode_number"),
            (EntityType::Episode, "score"),
            (EntityType::Character, "favorites"),
            (EntityType::Character, "title"),
        ];
        for (entity_type, field_name) in refused_names {
            assert_eq!(
                entity_type.find_correctable_field(field_name),
                None,
                "{entity_type} accepts {field_name:?}"
            );
        }
    }

    #[test]
    fn find_correctable_field_same_name_follows_entity_type() {
        let hiatus_until = EntityType::Anime
            .find_correctable_field("hiatus.hiatus_until")
            .unwrap();
        assert_eq!(hiatus_until.get_value_type(), CorrectionValueType::Date);
        assert_eq!(
            hiatus_until.get_field_kind(),
            CorrectableFieldKind::ReleaseSchedule
        );

        for entity_type in [EntityType::Anime, EntityType::Episode] {
            let title = entity_type.find_correctable_field("title").unwrap();
            assert_eq!(title.get_value_type(), CorrectionValueType::Text);
            assert_eq!(title.get_field_kind(), CorrectableFieldKind::EntityDetail);
        }
    }

    #[test]
    fn get_correctable_fields_character_fields_are_entity_details() {
        for field in EntityType::Character.get_correctable_fields() {
            assert_eq!(
                field.get_field_kind(),
                CorrectableFieldKind::EntityDetail,
                "{} can go out of date",
                field.get_field_name()
            );
        }
    }

    #[test]
    fn entity_type_from_str_unknown_name_returns_unknown_entity_type() {
        let error = "manga".parse::<EntityType>().unwrap_err();
        assert!(error.is_unknown_entity_type());
        assert!(!error.is_unknown_provider());
        assert_eq!(
            error.to_string(),
            "unknown entity type: manga; expected anime, character or episode"
        );
    }
}
