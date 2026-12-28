//! Genres, tags, themes, demographics, content warnings and traits, each stored once per word.
//!
//! The Enrichment Service gives every spelling of a word one key and ranks the spelling it
//! kept, so the database never decides which spellings are one word. Each word is one row
//! of its table (`genre`, `tag`, `theme`, `demographic`, `content_warning` or `trait`): the
//! key, the word's label and the rank the label came from. A save adds a word the first time it
//! appears and replaces its label only with a better-ranked spelling, so every entity shows
//! one spelling of each word. Entities link to the key. A theme also has a description, so
//! `anime_details` writes its table.

use std::collections::BTreeMap;

use sqlx::{Postgres, Transaction};

use crate::error::Error;

/// A genre, tag, theme, demographic, content warning or trait, as saved or as read.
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
pub(crate) struct DefinedTermColumns<'defined_terms> {
    /// Keys in ascending order.
    pub(crate) keys: Vec<&'defined_terms str>,
    /// The best-ranked spelling of each key.
    pub(crate) names: Vec<&'defined_terms str>,
    /// The rank of each spelling.
    pub(crate) provider_ranks: Vec<i16>,
}

impl DefinedTermColumns<'_> {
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
pub(crate) fn build_defined_term_columns<'defined_terms>(
    defined_terms: impl IntoIterator<Item = &'defined_terms DefinedTermInput>,
) -> DefinedTermColumns<'defined_terms> {
    let mut best_by_key: BTreeMap<&str, &DefinedTermInput> = BTreeMap::new();
    for defined_term in defined_terms {
        best_by_key
            .entry(defined_term.key.as_str())
            .and_modify(|kept_term| {
                if (defined_term.provider_rank, &defined_term.name)
                    < (kept_term.provider_rank, &kept_term.name)
                {
                    *kept_term = defined_term;
                }
            })
            .or_insert(defined_term);
    }
    let mut term_columns = DefinedTermColumns {
        keys: Vec::with_capacity(best_by_key.len()),
        names: Vec::with_capacity(best_by_key.len()),
        provider_ranks: Vec::with_capacity(best_by_key.len()),
    };
    for (term_key, defined_term) in best_by_key {
        term_columns.keys.push(term_key);
        term_columns.names.push(&defined_term.name);
        term_columns.provider_ranks.push(defined_term.provider_rank);
    }
    term_columns
}

/// Checks that every defined term has a key and a name, and a rank of at least 1.
///
/// # Errors
///
/// Returns an invalid-argument error naming `field_name` and the refused defined term.
pub(crate) fn validate_defined_terms<'defined_terms>(
    defined_terms: impl IntoIterator<Item = &'defined_terms DefinedTermInput>,
    field_name: &str,
) -> Result<(), Error> {
    for defined_term in defined_terms {
        if defined_term.key.trim().is_empty() || defined_term.name.trim().is_empty() {
            return Err(Error::invalid_argument(format!(
                "{field_name} entries require a non-empty key and name, got key {:?} and name {:?}",
                defined_term.key, defined_term.name
            )));
        }
        if defined_term.provider_rank < 1 {
            return Err(Error::invalid_argument(format!(
                "{field_name} {:?} has provider_rank {}; it must be at least 1",
                defined_term.key, defined_term.provider_rank
            )));
        }
    }
    Ok(())
}

/// The table that stores one row per word of a defined-term field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DefinedTermTable {
    /// `genre`, for `Anime.genres`.
    Genre,
    /// `tag`, for `Anime.tags`.
    Tag,
    /// `demographic`, for `Anime.demographics`.
    Demographic,
    /// `content_warning`, for `Anime.content_warnings`.
    ContentWarning,
    /// `trait`, for `Character.traits`.
    Trait,
}

/// Runs the word upsert on the table named by the literal `$table_name`.
///
/// `sqlx::query!` checks a statement at compile time only when it is a string literal or
/// literals joined with `+`, so the table name cannot be a runtime value. The macro keeps
/// one copy of the statement while every table's query stays checked.
macro_rules! execute_defined_term_upsert {
    ($tx:expr, $table_name:literal, $term_columns:expr) => {
        sqlx::query!(
            "WITH proposed AS (
                 SELECT * FROM UNNEST($1::text[], $2::text[], $3::int2[])
                     AS entry(key, name, provider_rank)
             ),
             inserted AS (
                 INSERT INTO "
                + $table_name
                + " (key, name, provider_rank)
                 SELECT key, name, provider_rank FROM proposed ORDER BY key
                 ON CONFLICT (key) DO NOTHING
             ),
             outranked AS (
                 SELECT stored.key FROM "
                + $table_name
                + " AS stored JOIN proposed ON proposed.key = stored.key
                 WHERE proposed.provider_rank < stored.provider_rank
                 ORDER BY stored.key
                 FOR NO KEY UPDATE OF stored
             )
             UPDATE "
                + $table_name
                + " AS stored SET name = proposed.name, provider_rank = proposed.provider_rank
             FROM proposed JOIN outranked ON outranked.key = proposed.key
             WHERE stored.key = proposed.key AND proposed.provider_rank < stored.provider_rank",
            &$term_columns.keys as &[&str],
            &$term_columns.names as &[&str],
            &$term_columns.provider_ranks,
        )
        .execute(&mut **$tx)
        .await
    };
}

/// Adds new words to `term_table` and relabels stored ones a lower-ranked spelling beats.
///
/// New words are written in key order and the rows to relabel are locked in key order, so
/// two saves sharing words take their row locks in the same order and cannot deadlock. A
/// word a concurrent save adds after this statement starts keeps that save's spelling until
/// a later save brings a lower-ranked one.
///
/// # Errors
///
/// Returns a database error when the statement fails.
pub(crate) async fn upsert_defined_terms(
    tx: &mut Transaction<'_, Postgres>,
    term_table: DefinedTermTable,
    term_columns: &DefinedTermColumns<'_>,
) -> Result<(), Error> {
    if term_columns.is_empty() {
        return Ok(());
    }
    match term_table {
        DefinedTermTable::Genre => execute_defined_term_upsert!(tx, "genre", term_columns),
        DefinedTermTable::Tag => execute_defined_term_upsert!(tx, "tag", term_columns),
        DefinedTermTable::Demographic => {
            execute_defined_term_upsert!(tx, "demographic", term_columns)
        }
        DefinedTermTable::ContentWarning => {
            execute_defined_term_upsert!(tx, "content_warning", term_columns)
        }
        DefinedTermTable::Trait => execute_defined_term_upsert!(tx, "trait", term_columns),
    }?;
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

    #[test]
    fn build_defined_term_columns_repeated_key_keeps_best_rank_sorted_by_key() {
        let defined_terms = [
            build_test_defined_term("superpower", "superpower", 103),
            build_test_defined_term("alien", "Aliens", 2),
            build_test_defined_term("superpower", "Super Power", 1),
            build_test_defined_term("alien", "Alien", 2),
        ];
        let term_columns = build_defined_term_columns(&defined_terms);

        assert_eq!(
            term_columns,
            DefinedTermColumns {
                keys: vec!["alien", "superpower"],
                names: vec!["Alien", "Super Power"],
                provider_ranks: vec![2, 1],
            }
        );
        assert!(!term_columns.is_empty());
        assert!(build_defined_term_columns(&[]).is_empty());
    }

    #[test]
    fn validate_defined_terms_blank_key_or_name_or_rank_below_one_is_refused() {
        assert!(
            validate_defined_terms(&[build_test_defined_term("alien", "Aliens", 1)], "tag").is_ok()
        );

        for (refused_term, expected_message) in [
            (
                build_test_defined_term(" ", "Aliens", 1),
                "tag entries require a non-empty key and name",
            ),
            (
                build_test_defined_term("alien", "", 1),
                "tag entries require a non-empty key and name",
            ),
            (
                build_test_defined_term("alien", "Aliens", 0),
                "tag \"alien\" has provider_rank 0",
            ),
        ] {
            let validation_error = validate_defined_terms(&[refused_term], "tag").unwrap_err();
            assert!(validation_error.is_invalid_argument());
            assert!(
                validation_error.to_string().contains(expected_message),
                "{validation_error} should contain {expected_message}"
            );
        }
    }
}
