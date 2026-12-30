//! The kinds of change a catalogue event reports.

/// Change a catalogue event reports about a work, an episode or a character.
///
/// # Examples
///
/// ```
/// use echora_domain::CatalogueChange;
///
/// assert_eq!(
///     CatalogueChange::ALL,
///     [CatalogueChange::Created, CatalogueChange::Updated, CatalogueChange::Deleted]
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
