//! Genres, tags, demographics, content warnings and traits, each stored once per word.
//!
//! The Enrichment Service gives every spelling of a word one key and ranks the spelling it
//! kept, so the database never decides which spellings are one word. Each word is one row
//! of its table (`genre`, `tag`, `demographic`, `content_warning` or `trait`): the key, the
//! word's label and the rank the label came from. A save adds a word the first time it
//! appears and replaces its label only with a better-ranked spelling, so every entity shows
//! one spelling of each word. Entities link to the key.

use std::collections::BTreeMap;

use crate::error::Error;

/// A genre, tag, demographic, content warning or trait, as saved or as read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefinedTermInput {
    /// Key every spelling of the word shares, such as `superpower`.
    pub key: String,
    /// The spelling saved, or the word's label when read.
    pub name: String,
    /// Rank of the spelling, the lowest being the best; at least 1.
    pub provider_rank: i16,
}

/// One list of defined terms ready to bind as arrays: one entry per key, sorted by key.
///
/// Writing a table's rows in key order makes two saves lock shared rows in the same order,
/// so they cannot deadlock.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct DefinedTermColumns {
    /// Keys in ascending order.
    pub(crate) keys: Vec<String>,
    /// The best-ranked spelling of each key.
    pub(crate) names: Vec<String>,
    /// The rank of each spelling.
    pub(crate) provider_ranks: Vec<i16>,
}

impl DefinedTermColumns {
    /// Reports whether the list holds no defined term.
    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

/// Collects defined terms into columns, keeping the best-ranked spelling of each key.
///
/// The merge sends one entry per key, but an entity's list may still repeat a key, so a
/// repeat keeps the lower rank, then the lower spelling, the same choice the shared row
/// makes.
pub(crate) fn build_defined_term_columns(terms: &[DefinedTermInput]) -> DefinedTermColumns {
    let mut best_by_key: BTreeMap<&str, &DefinedTermInput> = BTreeMap::new();
    for term in terms {
        best_by_key
            .entry(term.key.as_str())
            .and_modify(|kept| {
                if (term.provider_rank, &term.name) < (kept.provider_rank, &kept.name) {
                    *kept = term;
                }
            })
            .or_insert(term);
    }
    let mut columns = DefinedTermColumns {
        keys: Vec::with_capacity(best_by_key.len()),
        names: Vec::with_capacity(best_by_key.len()),
        provider_ranks: Vec::with_capacity(best_by_key.len()),
    };
    for (key, term) in best_by_key {
        columns.keys.push(key.to_owned());
        columns.names.push(term.name.clone());
        columns.provider_ranks.push(term.provider_rank);
    }
    columns
}

/// Checks that every defined term has a key and a name, and a rank of at least 1.
///
/// # Errors
///
/// Returns an invalid-argument error naming `field_name` and the refused defined term.
pub(crate) fn validate_defined_terms(
    terms: &[DefinedTermInput],
    field_name: &str,
) -> Result<(), Error> {
    for term in terms {
        if term.key.trim().is_empty() || term.name.trim().is_empty() {
            return Err(Error::invalid_argument(format!(
                "{field_name} entries require a non-empty key and name, got key {:?} and name {:?}",
                term.key, term.name
            )));
        }
        if term.provider_rank < 1 {
            return Err(Error::invalid_argument(format!(
                "{field_name} {:?} has provider_rank {}; it must be at least 1",
                term.key, term.provider_rank
            )));
        }
    }
    Ok(())
}

/// Builds a term as the merge sends it, for unit tests across the crate.
#[cfg(test)]
pub(crate) fn build_test_defined_term(
    key: &str,
    name: &str,
    provider_rank: i16,
) -> DefinedTermInput {
    DefinedTermInput {
        key: key.to_owned(),
        name: name.to_owned(),
        provider_rank,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(key: &str, name: &str, provider_rank: i16) -> DefinedTermInput {
        build_test_defined_term(key, name, provider_rank)
    }

    #[test]
    fn build_term_columns_repeated_key_keeps_best_rank_sorted_by_key() {
        let columns = build_defined_term_columns(&[
            term("superpower", "superpower", 103),
            term("alien", "Aliens", 2),
            term("superpower", "Super Power", 1),
            term("alien", "Alien", 2),
        ]);

        assert_eq!(
            columns,
            DefinedTermColumns {
                keys: vec!["alien".to_owned(), "superpower".to_owned()],
                names: vec!["Alien".to_owned(), "Super Power".to_owned()],
                provider_ranks: vec![2, 1],
            }
        );
        assert!(!columns.is_empty());
        assert!(build_defined_term_columns(&[]).is_empty());
    }

    #[test]
    fn validate_terms_blank_key_or_name_or_rank_below_one_is_refused() {
        assert!(validate_defined_terms(&[term("alien", "Aliens", 1)], "tag").is_ok());

        for (refused, expected_message) in [
            (
                term(" ", "Aliens", 1),
                "tag entries require a non-empty key and name",
            ),
            (
                term("alien", "", 1),
                "tag entries require a non-empty key and name",
            ),
            (
                term("alien", "Aliens", 0),
                "tag \"alien\" has provider_rank 0",
            ),
        ] {
            let error = validate_defined_terms(&[refused], "tag").unwrap_err();
            assert!(error.is_invalid_argument());
            assert!(
                error.to_string().contains(expected_message),
                "{error} should contain {expected_message}"
            );
        }
    }
}
