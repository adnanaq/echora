//! The kinds of items queued in the PostgreSQL approval workflow.

use std::fmt;
use std::str::FromStr;

use crate::error::write_choices;

/// Category of an approval request stored in PostgreSQL.
///
/// The variant order and [`ApprovalKind::ALL`] follow the `approval_kind` lookup table,
/// and [`Ord`] sorts kinds in that same order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Deserialize, serde::Serialize),
    serde(try_from = "String", into = "&'static str")
)]
pub enum ApprovalKind {
    /// A seed-cleaning review case waiting for a person (`"review_case"`).
    ReviewCase,
    /// A high-impact merge change held for review (`"risky_change"`).
    RiskyChange,
    /// A user-suggested field correction (`"suggested_edit"`).
    SuggestedEdit,
    /// A provider page that repeatedly answered not found (`"dead_page"`).
    DeadPage,
    /// An uncertain cross-provider character match (`"character_match"`).
    CharacterMatch,
    /// A franchise link flagged by the link check (`"link_check"`).
    LinkCheck,
    /// An AI-generated field value held for review or refused (`"ai_draft"`).
    AiDraft,
    /// A grouped candidate for a new atmosphere feel term (`"proposed_atmosphere"`).
    ProposedAtmosphere,
    /// A grouped candidate for a new mood feel term (`"proposed_mood"`).
    ProposedMood,
}

impl ApprovalKind {
    /// Every approval kind, in `approval_kind` lookup table order.
    pub const ALL: [Self; 9] = [
        Self::ReviewCase,
        Self::RiskyChange,
        Self::SuggestedEdit,
        Self::DeadPage,
        Self::CharacterMatch,
        Self::LinkCheck,
        Self::AiDraft,
        Self::ProposedAtmosphere,
        Self::ProposedMood,
    ];

    /// Returns the lookup table key for this approval kind.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::ApprovalKind;
    ///
    /// assert_eq!(ApprovalKind::AiDraft.as_str(), "ai_draft");
    /// assert_eq!(ApprovalKind::ProposedMood.as_str(), "proposed_mood");
    /// ```
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReviewCase => "review_case",
            Self::RiskyChange => "risky_change",
            Self::SuggestedEdit => "suggested_edit",
            Self::DeadPage => "dead_page",
            Self::CharacterMatch => "character_match",
            Self::LinkCheck => "link_check",
            Self::AiDraft => "ai_draft",
            Self::ProposedAtmosphere => "proposed_atmosphere",
            Self::ProposedMood => "proposed_mood",
        }
    }
}

impl fmt::Display for ApprovalKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl From<ApprovalKind> for &'static str {
    fn from(approval_kind: ApprovalKind) -> Self {
        approval_kind.as_str()
    }
}

impl FromStr for ApprovalKind {
    type Err = ApprovalKindError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|approval_kind| approval_kind.as_str() == raw)
            .ok_or_else(|| ApprovalKindError::new_unknown_kind(raw))
    }
}

impl TryFrom<String> for ApprovalKind {
    type Error = ApprovalKindError;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Reports an approval kind name that is not in [`ApprovalKind::ALL`].
///
/// `Display` names the refused value and lists every accepted approval kind from
/// [`ApprovalKind::ALL`]. Like [`crate::KeyError`], this error carries no backtrace
/// because services wrap it in their own error type at the boundary where bad input is
/// rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalKindError {
    unknown_kind: String,
}

impl ApprovalKindError {
    /// Creates an error for an unrecognized approval kind string.
    fn new_unknown_kind(name: &str) -> Self {
        Self {
            unknown_kind: name.to_owned(),
        }
    }

    /// Returns the unrecognized approval kind string that was rejected.
    ///
    /// # Examples
    ///
    /// ```
    /// use echora_domain::ApprovalKind;
    ///
    /// let error = "unknown_kind".parse::<ApprovalKind>().unwrap_err();
    /// assert_eq!(error.get_unknown_kind(), "unknown_kind");
    /// ```
    #[must_use]
    pub fn get_unknown_kind(&self) -> &str {
        &self.unknown_kind
    }
}

impl fmt::Display for ApprovalKindError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let raw_kind = &self.unknown_kind;
        write!(formatter, "unknown approval kind {raw_kind:?}; expected ")?;
        write_choices(formatter, &ApprovalKind::ALL.map(ApprovalKind::as_str))
    }
}

impl std::error::Error for ApprovalKindError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approval_kind_from_str_round_trips_every_lookup_value() {
        for approval_kind in ApprovalKind::ALL {
            let lookup_name = approval_kind.as_str();
            assert_eq!(
                lookup_name.parse::<ApprovalKind>().ok(),
                Some(approval_kind)
            );
            assert_eq!(
                ApprovalKind::try_from(lookup_name.to_owned()).ok(),
                Some(approval_kind)
            );
            assert_eq!(<&'static str>::from(approval_kind), lookup_name);
            assert_eq!(approval_kind.to_string(), lookup_name);
        }
    }

    #[test]
    fn approval_kind_all_sorted_by_declaration_order() {
        let mut sorted_kinds = ApprovalKind::ALL;
        sorted_kinds.sort_unstable();
        assert_eq!(sorted_kinds, ApprovalKind::ALL);
    }

    #[test]
    fn approval_kind_from_str_unknown_name_reports_choices() {
        let error = "legacy_review".parse::<ApprovalKind>().unwrap_err();
        assert_eq!(error.get_unknown_kind(), "legacy_review");
        assert_eq!(
            error.to_string(),
            "unknown approval kind \"legacy_review\"; expected review_case, risky_change, \
             suggested_edit, dead_page, character_match, link_check, ai_draft, \
             proposed_atmosphere or proposed_mood"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn approval_kind_serde_round_trips_and_rejects_unknown_value() {
        for approval_kind in ApprovalKind::ALL {
            let serialized = serde_json::to_string(&approval_kind).unwrap();
            assert_eq!(serialized, format!("\"{}\"", approval_kind.as_str()));
            let deserialized: ApprovalKind = serde_json::from_str(&serialized).unwrap();
            assert_eq!(deserialized, approval_kind);
        }

        let err = serde_json::from_str::<ApprovalKind>("\"not_a_kind\"").unwrap_err();
        assert!(err.to_string().contains("unknown approval kind"));
    }
}
