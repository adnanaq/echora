//! The error returned when a provider, entity type or page address is refused.

use std::fmt;

use crate::{EntityType, Provider};

/// Reports a provider name, entity type or page address that is not valid.
///
/// The `is_*` methods tell the cases apart, so a caller can answer each with its own
/// message or status code. `Display` writes one sentence naming the refused value, which
/// callers use as the text of their own error, such as a gRPC `INVALID_ARGUMENT` message.
///
/// A key error carries no backtrace. Every crate turns it into its own error type, which
/// captures the backtrace at the point the key was refused. `temporal_workflows::PortError`
/// converts it through `From`, while `postgres_db::Error` needs the caller to say whether the
/// key was requested or stored. A second backtrace here would only repeat that one inside the
/// message.
#[derive(Debug)]
pub struct KeyError {
    kind: KeyErrorKind,
}

#[derive(Debug)]
enum KeyErrorKind {
    UnknownProvider(String),
    UnknownEntityType(String),
    #[cfg(feature = "proto")]
    UnknownEntityTypeNumber(i32),
    #[cfg(feature = "proto")]
    UnspecifiedEntityType,
    InvalidAddress(String),
    MalformedPageKey(String),
}

impl KeyError {
    /// Creates an error of `kind`.
    const fn from_kind(kind: KeyErrorKind) -> Self {
        Self { kind }
    }

    /// Creates an error for a provider name no [`crate::Provider`] has.
    pub(crate) fn unknown_provider(name: &str) -> Self {
        Self::from_kind(KeyErrorKind::UnknownProvider(name.to_owned()))
    }

    /// Creates an error for an entity type name no [`crate::EntityType`] has.
    pub(crate) fn unknown_entity_type(name: &str) -> Self {
        Self::from_kind(KeyErrorKind::UnknownEntityType(name.to_owned()))
    }

    /// Creates an error for a `shared_proto.v1.EntityType` number the enum does not define.
    #[cfg(feature = "proto")]
    pub(crate) fn unknown_entity_type_number(enum_number: i32) -> Self {
        Self::from_kind(KeyErrorKind::UnknownEntityTypeNumber(enum_number))
    }

    /// Creates an error for `ENTITY_TYPE_UNSPECIFIED`, which names no entity type.
    #[cfg(feature = "proto")]
    pub(crate) fn unspecified_entity_type() -> Self {
        Self::from_kind(KeyErrorKind::UnspecifiedEntityType)
    }

    /// Creates an error for a page address its provider's rules refuse.
    pub(crate) fn invalid_address(message: impl Into<String>) -> Self {
        Self::from_kind(KeyErrorKind::InvalidAddress(message.into()))
    }

    /// Creates an error for page key text that is not `provider:entity_type:address`.
    pub(crate) fn malformed_page_key(text: &str) -> Self {
        Self::from_kind(KeyErrorKind::MalformedPageKey(text.to_owned()))
    }

    /// Returns whether a provider name was not one of the known providers.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::Provider;
    ///
    /// let error = "myanimelist".parse::<Provider>().unwrap_err();
    /// assert!(error.is_unknown_provider());
    /// ```
    #[must_use]
    pub fn is_unknown_provider(&self) -> bool {
        matches!(self.kind, KeyErrorKind::UnknownProvider(_))
    }

    /// Returns whether an entity type name or proto enum number was not a known one.
    ///
    /// `ENTITY_TYPE_UNSPECIFIED` is reported by [`Self::is_unspecified_entity_type`] instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::EntityType;
    ///
    /// let error = "manga".parse::<EntityType>().unwrap_err();
    /// assert!(error.is_unknown_entity_type());
    /// ```
    #[must_use]
    pub fn is_unknown_entity_type(&self) -> bool {
        match self.kind {
            KeyErrorKind::UnknownEntityType(_) => true,
            #[cfg(feature = "proto")]
            KeyErrorKind::UnknownEntityTypeNumber(_) => true,
            #[cfg(feature = "proto")]
            KeyErrorKind::UnspecifiedEntityType => false,
            KeyErrorKind::UnknownProvider(_)
            | KeyErrorKind::InvalidAddress(_)
            | KeyErrorKind::MalformedPageKey(_) => false,
        }
    }

    /// Returns whether a proto entity type was `ENTITY_TYPE_UNSPECIFIED`.
    #[must_use]
    pub fn is_unspecified_entity_type(&self) -> bool {
        #[cfg(feature = "proto")]
        {
            matches!(self.kind, KeyErrorKind::UnspecifiedEntityType)
        }
        #[cfg(not(feature = "proto"))]
        {
            false
        }
    }

    /// Returns whether a page address broke its provider's address rules.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::{EntityType, PageKey, Provider};
    ///
    /// let error = PageKey::new(Provider::Mal, EntityType::Anime, "cowboy-bebop").unwrap_err();
    /// assert!(error.is_invalid_address());
    /// ```
    #[must_use]
    pub fn is_invalid_address(&self) -> bool {
        matches!(self.kind, KeyErrorKind::InvalidAddress(_))
    }

    /// Returns whether page key text lacked its `provider:entity_type:address` parts.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::PageKey;
    ///
    /// let error = "mal:21".parse::<PageKey>().unwrap_err();
    /// assert!(error.is_malformed_page_key());
    /// ```
    #[must_use]
    pub fn is_malformed_page_key(&self) -> bool {
        matches!(self.kind, KeyErrorKind::MalformedPageKey(_))
    }
}

/// Writes the message, ending with the values that would have been accepted.
///
/// A refused provider or entity type names the accepted values, so a caller can correct the
/// request without reading the proto. The lists come from [`Provider::ALL`] and
/// [`EntityType::ALL`], so a new value shows up in every message.
impl fmt::Display for KeyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            KeyErrorKind::UnknownProvider(name) => {
                write!(formatter, "unknown provider {name:?}; expected ")?;
                write_choices(formatter, &Provider::ALL.map(Provider::as_str))
            }
            KeyErrorKind::UnknownEntityType(name) => {
                write!(formatter, "unknown entity type: {name}; expected ")?;
                write_choices(formatter, &EntityType::ALL.map(EntityType::as_str))
            }
            #[cfg(feature = "proto")]
            KeyErrorKind::UnknownEntityTypeNumber(enum_number) => write!(
                formatter,
                "unknown EntityType number {enum_number}; expected {}",
                crate::build_proto_entity_type_choices()
            ),
            #[cfg(feature = "proto")]
            KeyErrorKind::UnspecifiedEntityType => write!(
                formatter,
                "entity type must be specified; expected {}",
                crate::build_proto_entity_type_choices()
            ),
            KeyErrorKind::InvalidAddress(message) => formatter.write_str(message),
            KeyErrorKind::MalformedPageKey(text) => write!(
                formatter,
                "page key {text:?} does not read provider:entity_type:address"
            ),
        }
    }
}

/// Writes `choices` as one list, as in `a, b or c`.
pub(crate) fn write_choices<T: fmt::Display>(
    formatter: &mut fmt::Formatter<'_>,
    choices: &[T],
) -> fmt::Result {
    let Some((last_choice, leading_choices)) = choices.split_last() else {
        return Ok(());
    };
    for (position, choice) in leading_choices.iter().enumerate() {
        if position > 0 {
            formatter.write_str(", ")?;
        }
        write!(formatter, "{choice}")?;
    }
    if !leading_choices.is_empty() {
        formatter.write_str(" or ")?;
    }
    write!(formatter, "{last_choice}")
}

impl std::error::Error for KeyError {}

#[cfg(test)]
mod tests {
    use std::fmt;

    use super::*;

    struct ChoiceList<'choices>(&'choices [&'choices str]);

    impl fmt::Display for ChoiceList<'_> {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write_choices(formatter, self.0)
        }
    }

    #[test]
    fn write_choices_joins_with_commas_and_or_before_last_choice() {
        assert_eq!(ChoiceList(&[]).to_string(), "");
        assert_eq!(ChoiceList(&["anime"]).to_string(), "anime");
        assert_eq!(
            ChoiceList(&["anime", "episode"]).to_string(),
            "anime or episode"
        );
        assert_eq!(
            ChoiceList(&["anime", "character", "episode"]).to_string(),
            "anime, character or episode"
        );
    }
}
