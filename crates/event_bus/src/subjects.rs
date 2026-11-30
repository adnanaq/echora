//! Subjects of the catalogue and notification events.
//!
//! A catalogue subject names the entity and the change, such as `anime.created`, so a
//! consumer filters one entity with `anime.*`. Every catalogue subject carries a
//! `CatalogueEvent`. Each notification subject carries its own message.

use echora_domain::EntityType;

/// First token of every notification subject, which `NOTIFICATION_EVENTS` captures.
pub(crate) const NOTIFICATION_SUBJECT_ROOT: &str = "notification";

/// Subject of the `AnimeStatusChangedNotification` sent when a work changes airing status.
pub const ANIME_STATUS_CHANGED_SUBJECT: &str = "notification.anime.status.changed";

/// Subject of the `EpisodeAiredNotification` sent when episode tracking confirms an airing.
pub const EPISODE_AIRED_SUBJECT: &str = "notification.episode.aired";

/// Every notification subject, in the order of the list above.
pub const NOTIFICATION_SUBJECTS: [&str; 2] = [ANIME_STATUS_CHANGED_SUBJECT, EPISODE_AIRED_SUBJECT];

/// Change a catalogue event reports about a work, an episode or a character.
///
/// # Examples
///
/// ```
/// use echora_domain::EntityType;
/// use event_bus::{CatalogueChange, catalogue_subject};
///
/// assert_eq!(
///     catalogue_subject(EntityType::Character, CatalogueChange::Updated),
///     "character.updated"
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CatalogueChange {
    /// The entity's first merge was saved.
    Created,
    /// An existing entity was saved with changes.
    Updated,
    /// The entity was removed, and its row keeps `deleted_at`.
    Deleted,
}

impl CatalogueChange {
    /// Every change kind, in the order the variants are declared.
    pub const ALL: [Self; 3] = [Self::Created, Self::Updated, Self::Deleted];
}

/// Returns the subject of the catalogue event for one change to one entity type.
///
/// # Examples
///
/// ```
/// use echora_domain::EntityType;
/// use event_bus::{CatalogueChange, catalogue_subject};
///
/// assert_eq!(catalogue_subject(EntityType::Anime, CatalogueChange::Created), "anime.created");
/// assert_eq!(catalogue_subject(EntityType::Episode, CatalogueChange::Deleted), "episode.deleted");
/// ```
#[must_use]
pub const fn catalogue_subject(
    entity_type: EntityType,
    catalogue_change: CatalogueChange,
) -> &'static str {
    match (entity_type, catalogue_change) {
        (EntityType::Anime, CatalogueChange::Created) => "anime.created",
        (EntityType::Anime, CatalogueChange::Updated) => "anime.updated",
        (EntityType::Anime, CatalogueChange::Deleted) => "anime.deleted",
        (EntityType::Character, CatalogueChange::Created) => "character.created",
        (EntityType::Character, CatalogueChange::Updated) => "character.updated",
        (EntityType::Character, CatalogueChange::Deleted) => "character.deleted",
        (EntityType::Episode, CatalogueChange::Created) => "episode.created",
        (EntityType::Episode, CatalogueChange::Updated) => "episode.updated",
        (EntityType::Episode, CatalogueChange::Deleted) => "episode.deleted",
    }
}

/// Returns every catalogue subject, one per entity type and change.
///
/// # Examples
///
/// ```
/// assert_eq!(event_bus::catalogue_subjects().count(), 9);
/// ```
pub fn catalogue_subjects() -> impl Iterator<Item = &'static str> {
    EntityType::ALL.into_iter().flat_map(|entity_type| {
        CatalogueChange::ALL
            .into_iter()
            .map(move |catalogue_change| catalogue_subject(entity_type, catalogue_change))
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn catalogue_subject_starts_with_entity_type_and_is_unique() {
        let mut seen_subjects = HashSet::new();
        for entity_type in EntityType::ALL {
            for catalogue_change in CatalogueChange::ALL {
                let subject = catalogue_subject(entity_type, catalogue_change);
                let (entity_token, change_token) = subject.split_once('.').expect("two tokens");
                assert_eq!(entity_token, entity_type.as_str());
                assert!(
                    !change_token.contains('.'),
                    "{subject} has one change token"
                );
                assert!(seen_subjects.insert(subject), "{subject} is listed twice");
            }
        }
        assert_eq!(seen_subjects, catalogue_subjects().collect::<HashSet<_>>());
    }

    #[test]
    fn notification_subjects_share_root_and_never_overlap_catalogue_subjects() {
        for subject in NOTIFICATION_SUBJECTS {
            let (root_token, _) = subject.split_once('.').expect("several tokens");
            assert_eq!(root_token, NOTIFICATION_SUBJECT_ROOT);
            assert!(catalogue_subjects().all(|catalogue| catalogue != subject));
        }
        assert!(
            EntityType::ALL
                .iter()
                .all(|entity_type| entity_type.as_str() != NOTIFICATION_SUBJECT_ROOT)
        );
    }
}
