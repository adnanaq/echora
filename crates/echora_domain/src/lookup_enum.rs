//! Closed lists of values the catalogue stores by lookup text.
//!
//! PostgreSQL keeps provider-facing words such as `TV SPECIAL` or `PG-13 - Teens 13 or older`,
//! which are neither the variant names nor the proto value names. Each enum here holds the
//! texts of one lookup table once, for writing and for reading.

use std::fmt;
use std::str::FromStr;

use crate::error::write_choices;

/// Defines an enum whose variants are the values of one lookup table.
///
/// Every variant is listed with its stored text, and gets that text in its documentation, in
/// `ALL`, in `as_str` and in `FromStr`. Two variants given the same text make the reading
/// `match` unreachable, which the workspace lints refuse.
macro_rules! define_lookup_enum {
    (
        $(#[$enum_attribute:meta])*
        pub enum $enum_name:ident in $lookup_table:literal {
            $($variant:ident => $lookup_text:literal,)+
        }
    ) => {
        $(#[$enum_attribute])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum $enum_name {
            $(
                #[doc = concat!("Stored as `", $lookup_text, "`.")]
                $variant,
            )+
        }

        impl $enum_name {
            /// Every value, in declaration order.
            pub const ALL: [Self; [$($lookup_text),+].len()] = [$(Self::$variant),+];

            #[doc = concat!("Returns the text the `", $lookup_table, "` lookup table stores.")]
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $lookup_text,)+
                }
            }
        }

        impl fmt::Display for $enum_name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }

        impl From<$enum_name> for &'static str {
            fn from(lookup_value: $enum_name) -> Self {
                lookup_value.as_str()
            }
        }

        impl FromStr for $enum_name {
            type Err = LookupValueError;

            fn from_str(raw: &str) -> Result<Self, Self::Err> {
                match raw {
                    $($lookup_text => Ok(Self::$variant),)+
                    unknown => Err(LookupValueError::new_unknown_text(
                        $lookup_table,
                        unknown,
                        &[$($lookup_text),+],
                    )),
                }
            }
        }
    };
}

define_lookup_enum! {
    /// Format of a work.
    pub enum AnimeType in "anime_type" {
        Movie => "MOVIE",
        Ona => "ONA",
        Ova => "OVA",
        Special => "SPECIAL",
        Tv => "TV",
        Unknown => "UNKNOWN",
        Music => "MUSIC",
        Pv => "PV",
        TvSpecial => "TV SPECIAL",
        TvShort => "TV SHORT",
        Cm => "CM",
        Other => "OTHER",
    }
}

define_lookup_enum! {
    /// Airing status of a work, or publication status of a source material.
    pub enum AnimeStatus in "anime_status" {
        Finished => "FINISHED",
        Upcoming => "UPCOMING",
        Ongoing => "ONGOING",
        Unknown => "UNKNOWN",
        Cancelled => "CANCELLED",
    }
}

define_lookup_enum! {
    /// Age rating of a work.
    pub enum AnimeRating in "anime_rating" {
        G => "G - All Ages",
        Pg => "PG - Children",
        Pg13 => "PG-13 - Teens 13 or older",
        R => "R - 17+ (violence & profanity)",
        Rplus => "R+ - Mild Nudity",
        Rx => "Rx - Hentai",
        Unknown => "UNKNOWN",
    }
}

define_lookup_enum! {
    /// Season a work premiered in, or a ranking covers.
    pub enum AnimeSeason in "anime_season" {
        Spring => "SPRING",
        Summer => "SUMMER",
        Fall => "FALL",
        Winter => "WINTER",
    }
}

define_lookup_enum! {
    /// Format of the material a work is based on.
    pub enum SourceMaterialType in "source_material_type" {
        Original => "ORIGINAL",
        Manga => "MANGA",
        LightNovel => "LIGHT NOVEL",
        VisualNovel => "VISUAL NOVEL",
        Game => "GAME",
        WebManga => "WEB MANGA",
        WebNovel => "WEB NOVEL",
        Novel => "NOVEL",
        OneShot => "ONE SHOT",
        Doujinshi => "DOUJINSHI",
        Koma4 => "4-KOMA",
        MixedMedia => "MIXED MEDIA",
        Music => "MUSIC",
        Radio => "RADIO",
        Book => "BOOK",
        PictureBook => "PICTURE BOOK",
        CardGame => "CARD GAME",
        Other => "OTHER",
        Unknown => "UNKNOWN",
        Manhwa => "MANHWA",
        Manhua => "MANHUA",
        Comic => "COMIC",
        LiveAction => "LIVE ACTION",
        Illustration => "ILLUSTRATION",
        WesternMedia => "WESTERN MEDIA",
        Webtoon => "WEBTOON",
        FairyTale => "FAIRY TALE",
        ShortStory => "SHORT STORY",
    }
}

define_lookup_enum! {
    /// How large a part a character plays in a work, episode or source material.
    pub enum CharacterRole in "character_role" {
        Main => "MAIN",
        Supporting => "SUPPORTING",
        Background => "BACKGROUND",
        Unknown => "UNKNOWN",
    }
}

define_lookup_enum! {
    /// What a company did on one work.
    pub enum CompanyRole in "company_role" {
        Studio => "STUDIO",
        Producer => "PRODUCER",
        Licensor => "LICENSOR",
        Unknown => "UNKNOWN",
    }
}

define_lookup_enum! {
    /// How one work relates to another, as a provider's page states it.
    pub enum AnimeRelationType in "anime_relation_type" {
        Adaptation => "ADAPTATION",
        AlternativeVersion => "ALTERNATIVE_VERSION",
        AlternativeSetting => "ALTERNATIVE_SETTING",
        Character => "CHARACTER",
        Crossover => "CROSSOVER",
        FullStory => "FULL_STORY",
        Other => "OTHER",
        ParentStory => "PARENT_STORY",
        Prequel => "PREQUEL",
        SameFranchise => "SAME_FRANCHISE",
        SameSetting => "SAME_SETTING",
        Sequel => "SEQUEL",
        SideStory => "SIDE_STORY",
        SpinOff => "SPIN_OFF",
        Summary => "SUMMARY",
    }
}

define_lookup_enum! {
    /// How a source material relates to a work.
    pub enum SourceMaterialRelationType in "source_material_relation_type" {
        Adaptation => "ADAPTATION",
        Source => "SOURCE",
        SpinOff => "SPIN_OFF",
        Alternative => "ALTERNATIVE",
        Other => "OTHER",
        Character => "CHARACTER",
        Sequel => "SEQUEL",
        Prequel => "PREQUEL",
        ParentStory => "PARENT_STORY",
        SideStory => "SIDE_STORY",
    }
}

define_lookup_enum! {
    /// Which of a work's image lists an image belongs to.
    pub enum AnimeImageType in "anime_image_type" {
        Cover => "cover",
        Poster => "poster",
        Banner => "banner",
    }
}

/// Reports a text or proto number that is not a value of a lookup enum.
///
/// `Display` names the list, the refused value and the accepted ones. Like [`crate::KeyError`],
/// this error carries no backtrace because services wrap it in their own error type, which
/// captures one.
///
/// # Examples
///
/// ```
/// use echora_domain::AnimeSeason;
///
/// let error = "AUTUMN".parse::<AnimeSeason>().unwrap_err();
/// assert_eq!(
///     error.to_string(),
///     "unknown anime_season \"AUTUMN\"; expected SPRING, SUMMER, FALL or WINTER"
/// );
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupValueError {
    kind: LookupValueErrorKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LookupValueErrorKind {
    UnknownText {
        lookup_table: &'static str,
        text: String,
        choices: &'static [&'static str],
    },
    #[cfg(feature = "proto")]
    UnknownNumber {
        proto_enum: &'static str,
        enum_number: i32,
        choices: &'static [ProtoEnumChoice],
    },
    #[cfg(feature = "proto")]
    Unspecified {
        proto_enum: &'static str,
        choices: &'static [ProtoEnumChoice],
    },
}

/// One value a proto enum accepts, written as `ANIME_SEASON_FALL (3)`.
#[cfg(feature = "proto")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProtoEnumChoice {
    pub(crate) value_name: &'static str,
    pub(crate) enum_number: i32,
}

#[cfg(feature = "proto")]
impl fmt::Display for ProtoEnumChoice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} ({})", self.value_name, self.enum_number)
    }
}

impl LookupValueError {
    /// Creates an error for a text `lookup_table` does not hold.
    fn new_unknown_text(
        lookup_table: &'static str,
        text: &str,
        choices: &'static [&'static str],
    ) -> Self {
        Self {
            kind: LookupValueErrorKind::UnknownText {
                lookup_table,
                text: text.to_owned(),
                choices,
            },
        }
    }

    /// Creates an error for a number `proto_enum` does not define.
    #[cfg(feature = "proto")]
    pub(crate) const fn new_unknown_number(
        proto_enum: &'static str,
        enum_number: i32,
        choices: &'static [ProtoEnumChoice],
    ) -> Self {
        Self {
            kind: LookupValueErrorKind::UnknownNumber {
                proto_enum,
                enum_number,
                choices,
            },
        }
    }

    /// Creates an error for the unspecified value of `proto_enum`, which names no value.
    #[cfg(feature = "proto")]
    pub(crate) const fn new_unspecified(
        proto_enum: &'static str,
        choices: &'static [ProtoEnumChoice],
    ) -> Self {
        Self {
            kind: LookupValueErrorKind::Unspecified {
                proto_enum,
                choices,
            },
        }
    }

    /// Returns whether a proto value was the unspecified one, so the caller left it unset.
    #[must_use]
    pub const fn is_unspecified(&self) -> bool {
        match self.kind {
            LookupValueErrorKind::UnknownText { .. } => false,
            #[cfg(feature = "proto")]
            LookupValueErrorKind::UnknownNumber { .. } => false,
            #[cfg(feature = "proto")]
            LookupValueErrorKind::Unspecified { .. } => true,
        }
    }
}

impl fmt::Display for LookupValueError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            LookupValueErrorKind::UnknownText {
                lookup_table,
                text,
                choices,
            } => {
                write!(formatter, "unknown {lookup_table} {text:?}; expected ")?;
                write_choices(formatter, choices)
            }
            #[cfg(feature = "proto")]
            LookupValueErrorKind::UnknownNumber {
                proto_enum,
                enum_number,
                choices,
            } => {
                write!(
                    formatter,
                    "unknown {proto_enum} number {enum_number}; expected "
                )?;
                write_choices(formatter, choices)
            }
            #[cfg(feature = "proto")]
            LookupValueErrorKind::Unspecified {
                proto_enum,
                choices,
            } => {
                write!(formatter, "{proto_enum} must be specified; expected ")?;
                write_choices(formatter, choices)
            }
        }
    }
}

impl std::error::Error for LookupValueError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_lookup_texts_round_trip<E>(lookup_values: &[E])
    where
        E: Copy + fmt::Debug + fmt::Display + FromStr<Err = LookupValueError> + PartialEq,
        &'static str: From<E>,
    {
        for &lookup_value in lookup_values {
            let lookup_text = <&'static str>::from(lookup_value);
            assert_eq!(lookup_text.parse::<E>().as_ref(), Ok(&lookup_value));
            assert_eq!(lookup_value.to_string(), lookup_text);
        }
    }

    #[test]
    fn lookup_enum_from_str_round_trips_every_value() {
        assert_lookup_texts_round_trip(&AnimeType::ALL);
        assert_lookup_texts_round_trip(&AnimeStatus::ALL);
        assert_lookup_texts_round_trip(&AnimeRating::ALL);
        assert_lookup_texts_round_trip(&AnimeSeason::ALL);
        assert_lookup_texts_round_trip(&SourceMaterialType::ALL);
        assert_lookup_texts_round_trip(&CharacterRole::ALL);
        assert_lookup_texts_round_trip(&CompanyRole::ALL);
        assert_lookup_texts_round_trip(&AnimeRelationType::ALL);
        assert_lookup_texts_round_trip(&SourceMaterialRelationType::ALL);
        assert_lookup_texts_round_trip(&AnimeImageType::ALL);
    }

    #[test]
    fn lookup_enum_from_str_other_spelling_is_refused() {
        assert!("ANIME_TYPE_TV".parse::<AnimeType>().is_err());
        assert!("finished".parse::<AnimeStatus>().is_err());
        assert!("TV_SPECIAL".parse::<AnimeType>().is_err());
        assert!(" TV".parse::<AnimeType>().is_err());
        assert!("PG_13".parse::<AnimeRating>().is_err());
        assert!("autumn".parse::<AnimeSeason>().is_err());
        assert!("COMIC BOOK".parse::<SourceMaterialType>().is_err());
        assert!("INVALID".parse::<AnimeRelationType>().is_err());
        assert!("SPIN-OFF".parse::<SourceMaterialRelationType>().is_err());
        assert!("thumbnail".parse::<AnimeImageType>().is_err());
        assert!("".parse::<CompanyRole>().is_err());
        assert!("".parse::<CharacterRole>().is_err());
    }

    #[test]
    fn lookup_enum_from_str_unknown_text_names_table_text_and_choices() {
        let error = "HERO".parse::<CharacterRole>().unwrap_err();

        assert!(!error.is_unspecified());
        assert_eq!(
            error.to_string(),
            "unknown character_role \"HERO\"; expected MAIN, SUPPORTING, BACKGROUND or UNKNOWN"
        );
    }
}
