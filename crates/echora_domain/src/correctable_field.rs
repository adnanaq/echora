//! The fields of an entity that an approved correction may override.
//!
//! Each list holds the fields of one entity type, by name. A field is on it when it holds one
//! value, that value comes from the providers, and a person can say what it should be:
//!
//! - Lists and maps are left out, since a correction replaces one value and never a whole list.
//! - A nested object is named by its smallest parts, such as `aired_dates.aired_to`, so two
//!   corrections can never cover the same value.
//! - Fields only the AI or a correction fills are left out, because the merge never writes them.
//!   They are listed by [`crate::EntityType::get_ai_only_field_names`].
//! - Scores, favorites and the next episode are left out, because each refresh replaces them.
//! - IDs, the entity type and an episode's number are left out, because they say which entity
//!   it is.
//!
//! The merge in the Enrichment Service applies only corrections of these fields.
//! `scripts/check_postgres_schema.py` reads this file and fails when the names differ from the
//! merge's own list or a value type differs from the model.

use CorrectableFieldKind::{EntityDetail, ReleaseSchedule};
use CorrectionValueType as ValueType;

/// What a correctable field describes, which decides whether its right value can still change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CorrectableFieldKind {
    /// What the entity is, such as its title, type or source material.
    ///
    /// The right value does not change.
    EntityDetail,
    /// When a work or episode is released and how much of it there is.
    ///
    /// Air dates, broadcast times, a hiatus, the status and the episode count are such fields.
    /// The right value can change until the work has finished, so a correction can go out of
    /// date.
    ReleaseSchedule,
}

/// What kind of value a correctable field holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CorrectionValueType {
    /// Free text.
    Text,
    /// A whole number.
    Integer,
    /// True or false.
    Boolean,
    /// A date and time with a time zone.
    Timestamp,
    /// A calendar date without a time.
    Date,
    /// A time of day without a date.
    TimeOfDay,
    /// One of the [`crate::AnimeType`] values.
    AnimeType,
    /// One of the [`crate::AnimeStatus`] values.
    AnimeStatus,
    /// One of the [`crate::AnimeRating`] values.
    AnimeRating,
    /// One of the [`crate::AnimeSeason`] values.
    AnimeSeason,
    /// One of the [`crate::SourceMaterialType`] values.
    SourceMaterialType,
}

/// One field that an approved correction may override.
///
/// [`crate::EntityType::get_correctable_fields`] lists the fields of an entity type, and
/// [`crate::EntityType::find_correctable_field`] looks one up by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CorrectableField {
    field_name: &'static str,
    value_type: CorrectionValueType,
    field_kind: CorrectableFieldKind,
}

impl CorrectableField {
    /// Creates the entry of one field.
    const fn new(
        field_name: &'static str,
        value_type: CorrectionValueType,
        field_kind: CorrectableFieldKind,
    ) -> Self {
        Self {
            field_name,
            value_type,
            field_kind,
        }
    }

    /// Returns the `shared_proto.v1` field name, dotted for a part of a nested object.
    #[must_use]
    pub const fn get_field_name(self) -> &'static str {
        self.field_name
    }

    /// Returns what kind of value the field holds.
    #[must_use]
    pub const fn get_value_type(self) -> CorrectionValueType {
        self.value_type
    }

    /// Returns whether the field describes the entity itself or its release schedule.
    #[must_use]
    pub const fn get_field_kind(self) -> CorrectableFieldKind {
        self.field_kind
    }
}

/// Correctable fields of a work, sorted by name.
pub(crate) const ANIME_FIELDS: &[CorrectableField] = &[
    CorrectableField::new(
        "aired_dates.aired_from",
        ValueType::Timestamp,
        ReleaseSchedule,
    ),
    CorrectableField::new(
        "aired_dates.aired_to",
        ValueType::Timestamp,
        ReleaseSchedule,
    ),
    CorrectableField::new("broadcast.day", ValueType::Integer, ReleaseSchedule),
    CorrectableField::new(
        "broadcast.dub_delay_days",
        ValueType::Integer,
        ReleaseSchedule,
    ),
    CorrectableField::new("broadcast.dub_time", ValueType::TimeOfDay, ReleaseSchedule),
    CorrectableField::new("broadcast.jp_time", ValueType::TimeOfDay, ReleaseSchedule),
    CorrectableField::new(
        "broadcast.premiere_dub",
        ValueType::Timestamp,
        ReleaseSchedule,
    ),
    CorrectableField::new(
        "broadcast.premiere_jp",
        ValueType::Timestamp,
        ReleaseSchedule,
    ),
    CorrectableField::new(
        "broadcast.premiere_sub",
        ValueType::Timestamp,
        ReleaseSchedule,
    ),
    CorrectableField::new(
        "broadcast.sub_delay_days",
        ValueType::Integer,
        ReleaseSchedule,
    ),
    CorrectableField::new("broadcast.sub_time", ValueType::TimeOfDay, ReleaseSchedule),
    CorrectableField::new("broadcast.timezone", ValueType::Text, ReleaseSchedule),
    CorrectableField::new("country_of_origin", ValueType::Text, EntityDetail),
    CorrectableField::new("duration_seconds", ValueType::Integer, EntityDetail),
    CorrectableField::new("episode_count", ValueType::Integer, ReleaseSchedule),
    CorrectableField::new("hiatus.hiatus_from", ValueType::Date, ReleaseSchedule),
    CorrectableField::new("hiatus.hiatus_until", ValueType::Date, ReleaseSchedule),
    CorrectableField::new("hiatus.reason", ValueType::Text, ReleaseSchedule),
    CorrectableField::new("is_nsfw", ValueType::Boolean, EntityDetail),
    CorrectableField::new("month", ValueType::Integer, ReleaseSchedule),
    CorrectableField::new("rating", ValueType::AnimeRating, EntityDetail),
    CorrectableField::new("season", ValueType::AnimeSeason, ReleaseSchedule),
    CorrectableField::new(
        "source_material",
        ValueType::SourceMaterialType,
        EntityDetail,
    ),
    CorrectableField::new("status", ValueType::AnimeStatus, ReleaseSchedule),
    CorrectableField::new("title", ValueType::Text, EntityDetail),
    CorrectableField::new("title_english", ValueType::Text, EntityDetail),
    CorrectableField::new("title_japanese", ValueType::Text, EntityDetail),
    CorrectableField::new("type", ValueType::AnimeType, EntityDetail),
    CorrectableField::new("year", ValueType::Integer, ReleaseSchedule),
];

/// Correctable fields of a character, sorted by name.
pub(crate) const CHARACTER_FIELDS: &[CorrectableField] = &[
    CorrectableField::new("name", ValueType::Text, EntityDetail),
    CorrectableField::new("name_native", ValueType::Text, EntityDetail),
];

/// Correctable fields of an episode, sorted by name.
pub(crate) const EPISODE_FIELDS: &[CorrectableField] = &[
    CorrectableField::new("aired_at", ValueType::Timestamp, ReleaseSchedule),
    CorrectableField::new("duration_seconds", ValueType::Integer, EntityDetail),
    CorrectableField::new("is_filler", ValueType::Boolean, EntityDetail),
    CorrectableField::new("is_recap", ValueType::Boolean, EntityDetail),
    CorrectableField::new("season_number", ValueType::Integer, EntityDetail),
    CorrectableField::new("title", ValueType::Text, EntityDetail),
    CorrectableField::new("title_japanese", ValueType::Text, EntityDetail),
    CorrectableField::new("title_romaji", ValueType::Text, EntityDetail),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_field_parts_are_returned_by_getters() {
        let year = CorrectableField::new("year", ValueType::Integer, ReleaseSchedule);

        assert_eq!(year.get_field_name(), "year");
        assert_eq!(year.get_value_type(), ValueType::Integer);
        assert_eq!(year.get_field_kind(), ReleaseSchedule);
    }
}
