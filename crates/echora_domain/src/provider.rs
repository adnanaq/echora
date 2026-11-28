//! External sites whose anime pages the catalogue stores.

use std::fmt;
use std::str::FromStr;

use crate::{EntityType, KeyError};

/// Supported external anime metadata providers.
///
/// The variant order is the order [`Ord`] sorts providers by. [`Provider::ALL`] lists them
/// in the order of the `provider` lookup table instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize, serde::Serialize),
    serde(try_from = "String", into = "&'static str")
)]
pub enum Provider {
    /// `MyAnimeList` (`"mal"`).
    Mal,
    /// `AniList` (`"anilist"`).
    AniList,
    /// `AniDB` (`"anidb"`).
    AniDb,
    /// aniSearch (`"anisearch"`).
    AniSearch,
    /// Anime News Network (`"ann"`).
    Ann,
    /// LiveChart.me (`"livechart"`).
    LiveChart,
    /// SIMKL (`"simkl"`).
    Simkl,
    /// `AnimeCountdown` (`"animecountdown"`).
    AnimeCountdown,
    /// Syoboi Calendar (`"syoboi"`).
    Syoboi,
    /// Kitsu (`"kitsu"`).
    Kitsu,
    /// Anime-Planet (`"anime_planet"`).
    AnimePlanet,
    /// AnimeSchedule.net (`"animeschedule"`).
    AnimeSchedule,
}

impl Provider {
    /// Every provider, in the order the `provider` lookup table lists them.
    pub const ALL: [Self; 12] = [
        Self::Mal,
        Self::AniList,
        Self::Kitsu,
        Self::AniDb,
        Self::AnimePlanet,
        Self::AniSearch,
        Self::AnimeSchedule,
        Self::Syoboi,
        Self::Ann,
        Self::LiveChart,
        Self::Simkl,
        Self::AnimeCountdown,
    ];

    /// Returns the canonical database key for this provider.
    ///
    /// The same name is used on the wire, in Temporal payloads and in task queue names.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::Provider;
    ///
    /// assert_eq!(Provider::Mal.as_str(), "mal");
    /// assert_eq!(Provider::AnimePlanet.as_str(), "anime_planet");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mal => "mal",
            Self::AniList => "anilist",
            Self::AniDb => "anidb",
            Self::AniSearch => "anisearch",
            Self::Ann => "ann",
            Self::LiveChart => "livechart",
            Self::Simkl => "simkl",
            Self::AnimeCountdown => "animecountdown",
            Self::Syoboi => "syoboi",
            Self::Kitsu => "kitsu",
            Self::AnimePlanet => "anime_planet",
            Self::AnimeSchedule => "animeschedule",
        }
    }

    /// Validates that `address` matches this provider's address format for `entity_type`.
    ///
    /// Each provider's rules are these:
    ///
    /// - MAL, `AniList`, `AniDB`, aniSearch, ANN, `LiveChart`, SIMKL, `AnimeCountdown` and Syoboi
    ///   addresses are ASCII digits with no leading zero, the way these providers write their
    ///   integer IDs, so `21` and `021` cannot name the same page twice. A provider whose IDs
    ///   keep zero padding would need a rule of its own.
    /// - A MAL episode page has no ID of its own, so its address is the work's ID and the
    ///   episode number joined by a colon, as in `21:1`, each written the same way.
    /// - Kitsu, Anime-Planet and `AnimeSchedule` addresses are slugs of lowercase ASCII letters,
    ///   digits and hyphens. Anything else, such as `/`, `..`, `%20`, whitespace or an invisible
    ///   character, would let two keys look alike or change a URL built from the address.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::{EntityType, Provider};
    ///
    /// assert!(Provider::Mal.validate_address(EntityType::Anime, "21").is_ok());
    /// assert!(Provider::Mal.validate_address(EntityType::Episode, "21:1").is_ok());
    /// assert!(Provider::Kitsu.validate_address(EntityType::Anime, "cowboy-bebop").is_ok());
    /// assert!(Provider::Mal.validate_address(EntityType::Anime, "not-numeric").is_err());
    /// assert!(Provider::Mal.validate_address(EntityType::Anime, "021").is_err());
    /// assert!(Provider::Kitsu.validate_address(EntityType::Anime, "Cowboy-Bebop").is_err());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an invalid-address error when `address` is empty or violates
    /// the provider's numeric or slug constraints.
    pub fn validate_address(
        self,
        entity_type: EntityType,
        address: impl AsRef<str>,
    ) -> Result<(), KeyError> {
        let address = address.as_ref();
        if address.is_empty() {
            return Err(KeyError::invalid_address("page address must not be empty"));
        }

        match self {
            Self::Mal if entity_type == EntityType::Episode => {
                let Some((work_address, episode_number)) =
                    address
                        .split_once(':')
                        .filter(|(work_address, episode_number)| {
                            is_digit_run(work_address) && is_digit_run(episode_number)
                        })
                else {
                    return Err(KeyError::invalid_address(format!(
                        "provider mal requires an episode address of the form \"<work id>:<episode number>\", got {address:?}"
                    )));
                };
                if has_leading_zero(work_address) || has_leading_zero(episode_number) {
                    Err(self.refuse_leading_zero(address))
                } else {
                    Ok(())
                }
            }
            Self::Mal
            | Self::AniList
            | Self::AniDb
            | Self::AniSearch
            | Self::Ann
            | Self::LiveChart
            | Self::Simkl
            | Self::AnimeCountdown
            | Self::Syoboi => {
                if !is_digit_run(address) {
                    Err(KeyError::invalid_address(format!(
                        "provider {} requires a numeric address, got {address:?}",
                        self.as_str()
                    )))
                } else if has_leading_zero(address) {
                    Err(self.refuse_leading_zero(address))
                } else {
                    Ok(())
                }
            }
            Self::Kitsu | Self::AnimePlanet | Self::AnimeSchedule => {
                if address
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
                {
                    Ok(())
                } else {
                    Err(KeyError::invalid_address(format!(
                        "provider {} address may hold only lowercase ASCII letters, digits and hyphens, got {address:?}",
                        self.as_str()
                    )))
                }
            }
        }
    }

    /// Builds the error for a numeric address written with a leading zero.
    fn refuse_leading_zero(self, address: &str) -> KeyError {
        KeyError::invalid_address(format!(
            "provider {} address may not have leading zeros, got {address:?}",
            self.as_str()
        ))
    }
}

/// Returns whether `address` is a non-empty run of ASCII digits.
fn is_digit_run(address: &str) -> bool {
    !address.is_empty() && address.bytes().all(|byte| byte.is_ascii_digit())
}

/// Returns whether a run of digits has a zero before other digits, as in `021`.
fn has_leading_zero(digit_run: &str) -> bool {
    digit_run.len() > 1 && digit_run.starts_with('0')
}

impl AsRef<str> for Provider {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<Provider> for &'static str {
    fn from(provider: Provider) -> Self {
        provider.as_str()
    }
}

impl FromStr for Provider {
    type Err = KeyError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|provider| provider.as_str() == value)
            .ok_or_else(|| KeyError::unknown_provider(value))
    }
}

impl TryFrom<String> for Provider {
    type Error = KeyError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn provider_validates_numeric_and_slug_address() {
        assert!(
            Provider::Mal
                .validate_address(EntityType::Anime, "21")
                .is_ok()
        );
        assert!(
            Provider::AniDb
                .validate_address(EntityType::Episode, "12345")
                .is_ok()
        );
        assert!(
            Provider::Mal
                .validate_address(EntityType::Anime, "21extra")
                .is_err()
        );
        assert!(
            Provider::Mal
                .validate_address(EntityType::Anime, "21:1")
                .is_err()
        );
        assert!(
            Provider::Mal
                .validate_address(EntityType::Episode, "21:1")
                .is_ok()
        );
        assert!(
            Provider::Mal
                .validate_address(EntityType::Episode, "21")
                .is_err()
        );
        assert!(
            Provider::Mal
                .validate_address(EntityType::Episode, "21:")
                .is_err()
        );
        assert!(
            Provider::Mal
                .validate_address(EntityType::Episode, ":1")
                .is_err()
        );
        assert!(
            Provider::Mal
                .validate_address(EntityType::Episode, "21:1:2")
                .is_err()
        );
        assert!(
            Provider::Kitsu
                .validate_address(EntityType::Anime, "cowboy-bebop")
                .is_ok()
        );
        assert!(
            Provider::Kitsu
                .validate_address(EntityType::Anime, "bad/slug")
                .is_err()
        );
        assert!(
            Provider::Kitsu
                .validate_address(EntityType::Anime, "")
                .is_err()
        );
        assert!("unknown_provider".parse::<Provider>().is_err());
    }

    #[test]
    fn provider_validate_address_slug_outside_lowercase_letters_digits_and_hyphens_returns_invalid_address()
     {
        for provider in [
            Provider::Kitsu,
            Provider::AnimePlanet,
            Provider::AnimeSchedule,
        ] {
            for accepted_address in ["cowboy-bebop", "shingeki-no-kyojin-3", "12"] {
                assert!(
                    provider
                        .validate_address(EntityType::Anime, accepted_address)
                        .is_ok()
                );
            }
            for refused_address in [
                "shingeki-no-kyojin-café",
                "Cowboy-Bebop",
                "cowboy_bebop",
                "cowboy\u{a0}bebop",
                "cowboy\u{3000}bebop",
                "cowboy\u{2028}bebop",
                "cowboy\u{200b}bebop",
                "cowboy\u{feff}bebop",
                "cowboy\u{202e}bebop",
                "cowboy\u{ad}bebop",
                "cowboy\u{b}bebop",
                "cowboy\u{c}bebop",
                "cowboy\u{0}bebop",
                "cowboy\u{7f}bebop",
                "cowboy bebop",
                "cowboy?bebop",
                "cowboy#bebop",
                "cowboy/bebop",
                "cowboy\\bebop",
                "cowboy%20bebop",
                ".",
                "..",
            ] {
                let error = provider
                    .validate_address(EntityType::Anime, refused_address)
                    .unwrap_err();
                assert!(error.is_invalid_address());
                assert_eq!(
                    error.to_string(),
                    format!(
                        "provider {} address may hold only lowercase ASCII letters, digits and hyphens, got {refused_address:?}",
                        provider.as_str()
                    )
                );
            }
        }
    }

    #[test]
    fn provider_validate_address_numeric_address_with_leading_zero_returns_invalid_address() {
        for provider in [
            Provider::Mal,
            Provider::AniList,
            Provider::AniDb,
            Provider::AniSearch,
            Provider::Ann,
            Provider::LiveChart,
            Provider::Simkl,
            Provider::AnimeCountdown,
            Provider::Syoboi,
        ] {
            assert!(provider.validate_address(EntityType::Anime, "0").is_ok());
            assert!(provider.validate_address(EntityType::Anime, "10").is_ok());
            for refused_address in ["021", "00", "007"] {
                let error = provider
                    .validate_address(EntityType::Anime, refused_address)
                    .unwrap_err();
                assert!(error.is_invalid_address());
                assert_eq!(
                    error.to_string(),
                    format!(
                        "provider {} address may not have leading zeros, got {refused_address:?}",
                        provider.as_str()
                    )
                );
            }
        }
        for accepted_episode_address in ["21:1", "21:10", "0:0"] {
            assert!(
                Provider::Mal
                    .validate_address(EntityType::Episode, accepted_episode_address)
                    .is_ok()
            );
        }
        for refused_episode_address in ["021:1", "21:01", "00021:01"] {
            assert_eq!(
                Provider::Mal
                    .validate_address(EntityType::Episode, refused_episode_address)
                    .unwrap_err()
                    .to_string(),
                format!(
                    "provider mal address may not have leading zeros, got {refused_episode_address:?}"
                )
            );
        }
    }

    #[test]
    fn provider_validate_address_numeric_provider_non_ascii_digits_or_empty_returns_invalid_address()
     {
        for provider in [
            Provider::Mal,
            Provider::AniList,
            Provider::AniDb,
            Provider::AniSearch,
            Provider::Ann,
            Provider::LiveChart,
            Provider::Simkl,
            Provider::AnimeCountdown,
            Provider::Syoboi,
        ] {
            assert!(provider.validate_address(EntityType::Anime, "21").is_ok());
            for refused_address in ["２１", "٢١", "21\u{a0}", "-21", "+21", ""] {
                assert!(
                    provider
                        .validate_address(EntityType::Anime, refused_address)
                        .unwrap_err()
                        .is_invalid_address()
                );
            }
        }
        assert!(
            Provider::Mal
                .validate_address(EntityType::Episode, "２１:1")
                .unwrap_err()
                .is_invalid_address()
        );
    }

    #[test]
    fn provider_from_str_round_trips_every_lookup_value() {
        for provider_name in [
            "mal",
            "anilist",
            "anidb",
            "anisearch",
            "ann",
            "livechart",
            "simkl",
            "animecountdown",
            "syoboi",
            "kitsu",
            "anime_planet",
            "animeschedule",
        ] {
            let provider: Provider = provider_name.parse().unwrap();
            assert_eq!(provider.as_str(), provider_name);
            assert_eq!(provider.to_string(), provider_name);
            assert_eq!(provider.as_ref(), provider_name);
            assert_eq!(<&'static str>::from(provider), provider_name);
            assert_eq!(
                Provider::try_from(provider_name.to_owned()).ok(),
                Some(provider)
            );
        }
    }

    #[test]
    fn provider_all_lists_every_provider_once() {
        let mut providers = Provider::ALL.to_vec();
        providers.sort_unstable();
        providers.dedup();
        assert_eq!(providers.len(), Provider::ALL.len());
        for provider in Provider::ALL {
            assert_eq!(provider.as_str().parse::<Provider>().ok(), Some(provider));
        }
    }

    #[test]
    fn provider_as_str_every_provider_distinct_lowercase_ascii() {
        let provider_names: HashSet<&str> =
            Provider::ALL.into_iter().map(Provider::as_str).collect();
        assert_eq!(provider_names.len(), Provider::ALL.len());
        for provider_name in provider_names {
            assert_ne!(provider_name, "");
            assert!(
                provider_name
                    .chars()
                    .all(|character| character.is_ascii_lowercase() || character == '_'),
                "provider name {provider_name:?} must be lowercase ASCII letters or underscores"
            );
        }
    }

    #[test]
    fn provider_from_str_unknown_name_returns_unknown_provider() {
        let error = "myanimelist".parse::<Provider>().unwrap_err();
        assert!(error.is_unknown_provider());
        assert!(!error.is_unknown_entity_type());
        assert!(!error.is_invalid_address());
        assert_eq!(
            error.to_string(),
            "unknown provider \"myanimelist\"; expected mal, anilist, kitsu, anidb, anime_planet, \
             anisearch, animeschedule, syoboi, ann, livechart, simkl or animecountdown"
        );
    }
}
