//! Hashing of merged records by named fields, which tells changed saves from unchanged ones.
//!
//! Each message lists its fields through [`HashedRecord`], in a fixed order and by name, so the
//! hash depends only on the values and names written there. Protobuf bytes are never hashed,
//! since the same message may encode differently after a library upgrade. `udigest` turns the
//! fields into bytes that keep every name and value apart, so `"ab", "c"` and `"a", "bc"` differ.
//!
//! A field that holds nothing is left out:
//!
//! - an unset optional field or message
//! - an empty list or map
//! - a plain field at its Protobuf default, which Protobuf cannot tell from an unset one
//!
//! A new field therefore changes the hash only of the records that fill it. An optional field set
//! to an empty value is written, so it differs from an unset one.
//!
//! Changing a name, an order or how a value is written changes the stored hashes, so it needs a
//! higher format number in the record's mapping module. The fixed hash tests there fail otherwise.

use std::collections::BTreeMap;

use sha2::{Digest as _, Sha256};
use udigest::Digestable;
use udigest::encoding::{BufferDigest, EncodeList, EncodeStruct, EncodeValue};

/// A message whose named fields count towards a record hash.
///
/// An implementation destructures the message without `..`, so a field added to the proto fails
/// the build until it is either added to the hash or left out by name.
pub(crate) trait HashedRecord {
    /// Adds every field that counts as a change to `fields`.
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>);
}

/// Computes a record hash as `<hash_format>:<SHA-256 hex digest>` over the fields added.
///
/// `hash_format` is stored with the hash, so raising it makes each record's next save count as
/// a change.
#[must_use]
pub(crate) fn compute_record_hash(
    hash_format: u16,
    add_fields: impl FnOnce(&mut RecordFields<'_, '_>),
) -> String {
    format!("{hash_format}:{:x}", digest_fields(add_fields))
}

/// Digests the fields that `add_fields` adds with SHA-256.
fn digest_fields(
    add_fields: impl FnOnce(&mut RecordFields<'_, '_>),
) -> sha2::digest::Output<Sha256> {
    let mut buffer = BufferDigest(Sha256::new());
    add_fields(&mut RecordFields {
        encoder: EncodeStruct::new(&mut buffer),
    });
    buffer.0.finalize()
}

/// The named fields of one message, hashed in the order they are added.
pub(crate) struct RecordFields<'buffer, 'tag> {
    encoder: EncodeStruct<'buffer, 'tag>,
}

impl RecordFields<'_, '_> {
    /// Adds a plain text field, unless it is empty.
    pub(crate) fn add_text(&mut self, name: &'static str, text: &str) {
        if !text.is_empty() {
            self.encoder.add_field(name).encode_leaf_value(text);
        }
    }

    /// Adds an optional text field when it is set, even to an empty text.
    pub(crate) fn add_optional_text(&mut self, name: &'static str, text: Option<&str>) {
        if let Some(text) = text {
            self.encoder.add_field(name).encode_leaf_value(text);
        }
    }

    /// Adds a plain number field, unless it is zero.
    pub(crate) fn add_number(&mut self, name: &'static str, number: impl Into<i64>) {
        let number = number.into();
        if number != 0 {
            self.add_optional_number(name, Some(number));
        }
    }

    /// Adds an optional number field when it is set, even to zero.
    pub(crate) fn add_optional_number(
        &mut self,
        name: &'static str,
        number: Option<impl Into<i64>>,
    ) {
        if let Some(number) = number {
            self.encoder.add_field(name).encode(&number.into());
        }
    }

    /// Adds an optional decimal field when it is set, with `-0` written as `0`.
    pub(crate) fn add_optional_decimal(&mut self, name: &'static str, decimal: Option<f32>) {
        if let Some(decimal) = decimal {
            // Adding zero turns `-0` into `0` and changes no other value.
            let decimal_bytes = (f64::from(decimal) + 0.0).to_be_bytes();
            self.encoder
                .add_field(name)
                .encode_leaf_value(decimal_bytes);
        }
    }

    /// Adds a plain yes or no field when it is true.
    pub(crate) fn add_flag(&mut self, name: &'static str, is_set: bool) {
        if is_set {
            self.add_optional_flag(name, Some(is_set));
        }
    }

    /// Adds an optional yes or no field when it is set, even to false.
    pub(crate) fn add_optional_flag(&mut self, name: &'static str, is_set: Option<bool>) {
        if let Some(is_set) = is_set {
            self.encoder.add_field(name).encode(&is_set);
        }
    }

    /// Adds an optional timestamp field when it is set.
    pub(crate) fn add_optional_timestamp(
        &mut self,
        name: &'static str,
        timestamp: Option<&prost_types::Timestamp>,
    ) {
        self.add_optional_record(name, timestamp);
    }

    /// Adds a plain enum field as its lookup text, unless it is unspecified.
    pub(crate) fn add_lookup_value<E>(&mut self, name: &'static str, enum_number: i32)
    where
        E: TryFrom<i32> + Into<&'static str>,
    {
        self.add_enum_text(name, enum_number, find_enum_lookup_text::<E>(enum_number));
    }

    /// Adds an optional enum field as its lookup text, even when set to unspecified.
    pub(crate) fn add_optional_lookup_value<E>(
        &mut self,
        name: &'static str,
        enum_number: Option<i32>,
    ) where
        E: TryFrom<i32> + Into<&'static str>,
    {
        if let Some(enum_number) = enum_number {
            match find_enum_lookup_text::<E>(enum_number) {
                Some(enum_text) => self.add_optional_text(name, Some(enum_text)),
                None => self.add_optional_number(name, Some(enum_number)),
            }
        }
    }

    /// Adds a plain enum field as `enum_text`, unless `enum_number` is unspecified.
    ///
    /// The text does not depend on how the proto numbers its values. A number with no text is
    /// one this build does not know, and is written as it is.
    pub(crate) fn add_enum_text(
        &mut self,
        name: &'static str,
        enum_number: i32,
        enum_text: Option<&str>,
    ) {
        match enum_text {
            Some(enum_text) => self.add_text(name, enum_text),
            None => self.add_number(name, enum_number),
        }
    }

    /// Adds a nested message when it is set, even to a message with no fields.
    pub(crate) fn add_optional_record(
        &mut self,
        name: &'static str,
        record: Option<&impl HashedRecord>,
    ) {
        if let Some(record) = record {
            encode_record(self.encoder.add_field(name), record);
        }
    }

    /// Adds a list of enum values whose order counts, as their lookup texts.
    ///
    /// Unspecified values are left out, since they are never stored. A number this build does
    /// not know is written as it is.
    pub(crate) fn add_ordered_lookup_values<E>(&mut self, name: &'static str, enum_numbers: &[i32])
    where
        E: TryFrom<i32> + Into<&'static str>,
    {
        let specified_numbers = enum_numbers.iter().filter(|enum_number| **enum_number != 0);
        self.add_list(
            name,
            specified_numbers,
            |encoder, enum_number| match find_enum_lookup_text::<E>(*enum_number) {
                Some(enum_text) => encoder.encode(&enum_text),
                None => encoder.encode(enum_number),
            },
        );
    }

    /// Adds a list of plain values whose order counts, unless it is empty.
    pub(crate) fn add_ordered_values(&mut self, name: &'static str, values: &[impl Digestable]) {
        if !values.is_empty() {
            self.encoder.add_field(name).encode(&values);
        }
    }

    /// Adds a list of texts whose order does not count, unless it is empty.
    pub(crate) fn add_unordered_texts(&mut self, name: &'static str, texts: &[String]) {
        let mut sorted_texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        sorted_texts.sort_unstable();
        self.add_ordered_values(name, &sorted_texts);
    }

    /// Adds a list of messages whose order counts, unless it is empty.
    pub(crate) fn add_ordered_records(
        &mut self,
        name: &'static str,
        records: &[impl HashedRecord],
    ) {
        self.add_list(name, records, encode_record);
    }

    /// Adds a list of messages whose order does not count, unless it is empty.
    ///
    /// Each message is digested on its own and the digests are sorted, so the order is ignored
    /// even between messages that differ in only one field.
    pub(crate) fn add_unordered_records(
        &mut self,
        name: &'static str,
        records: &[impl HashedRecord],
    ) {
        let mut record_digests: Vec<_> = records
            .iter()
            .map(|record| digest_fields(|fields| record.add_hashed_fields(fields)))
            .collect();
        record_digests.sort_unstable();
        self.add_list(name, record_digests, |encoder, record_digest| {
            encoder.encode_leaf_value(record_digest);
        });
    }

    /// Adds a map of plain values in key order, unless it is empty.
    pub(crate) fn add_value_map(
        &mut self,
        name: &'static str,
        values: &BTreeMap<String, impl Digestable>,
    ) {
        if !values.is_empty() {
            self.encoder.add_field(name).encode(values);
        }
    }

    /// Adds a map of messages in key order, unless it is empty.
    pub(crate) fn add_record_map(
        &mut self,
        name: &'static str,
        records: &BTreeMap<String, impl HashedRecord>,
    ) {
        self.add_list(name, records, |encoder, (key, record)| {
            let mut map_entry = encoder.encode_struct();
            map_entry.add_field("key").encode(key);
            encode_record(map_entry.add_field("value"), record);
        });
    }

    /// Adds a list whose entries `encode_entry` writes, unless it is empty.
    fn add_list<T>(
        &mut self,
        name: &'static str,
        entries: impl IntoIterator<Item = T>,
        encode_entry: impl Fn(EncodeValue<'_, '_>, T),
    ) {
        let mut entries = entries.into_iter().peekable();
        if entries.peek().is_none() {
            return;
        }
        let mut list: EncodeList<'_, '_> = self.encoder.add_field(name).encode_list();
        for entry in entries {
            encode_entry(list.add_item(), entry);
        }
    }
}

impl HashedRecord for prost_types::Timestamp {
    fn add_hashed_fields(&self, fields: &mut RecordFields<'_, '_>) {
        let Self { seconds, nanos } = self;
        fields.add_number("seconds", *seconds);
        fields.add_number("nanos", *nanos);
    }
}

/// Finds the lookup text of an enum number, unless it is unspecified or unknown.
fn find_enum_lookup_text<E>(enum_number: i32) -> Option<&'static str>
where
    E: TryFrom<i32> + Into<&'static str>,
{
    E::try_from(enum_number).ok().map(Into::into)
}

/// Writes a message as its named fields.
fn encode_record(encoder: EncodeValue<'_, '_>, record: &impl HashedRecord) {
    record.add_hashed_fields(&mut RecordFields {
        encoder: encoder.encode_struct(),
    });
}

/// A field's name and the function that clears it in a filled record.
#[cfg(test)]
pub(crate) type FieldClearer<R> = (&'static str, fn(&mut R));

/// Checks that resetting each named field alone gives a different hash.
#[cfg(test)]
pub(crate) fn assert_each_field_changes_hash<R: Clone>(
    filled_record: &R,
    compute_hash: impl Fn(&R) -> String,
    field_clearers: &[FieldClearer<R>],
) {
    let mut names_by_hash = BTreeMap::from([(compute_hash(filled_record), "nothing")]);
    for (field_name, clear_field) in field_clearers {
        let mut cleared_record = filled_record.clone();
        clear_field(&mut cleared_record);
        if let Some(other_name) = names_by_hash.insert(compute_hash(&cleared_record), field_name) {
            panic!("clearing {field_name} gives the same hash as clearing {other_name}");
        }
    }
}

/// Resets a field to its default, which a filled record never holds.
#[cfg(test)]
pub(crate) fn reset_field<T: Default>(field: &mut T) {
    *field = T::default();
}

#[cfg(test)]
mod tests {
    use echora_domain::AnimeRating;

    use super::*;
    use crate::service::shared_proto::v1::{AnimeRating as ProtoAnimeRating, DefinedTerm};

    fn hash_fields(add_fields: impl FnOnce(&mut RecordFields<'_, '_>)) -> String {
        compute_record_hash(1, add_fields)
    }

    fn assert_all_hashes_differ(hashes: &[String]) {
        let distinct_hashes: std::collections::BTreeSet<_> = hashes.iter().collect();
        assert_eq!(distinct_hashes.len(), hashes.len(), "{hashes:?}");
    }

    #[test]
    fn compute_record_hash_starts_with_format_and_padded_lowercase_hex() {
        let first_hash = compute_record_hash(1, |_| {});
        let second_hash = compute_record_hash(2, |_| {});

        let (hash_format, hex_digest) = first_hash.split_once(':').unwrap();
        assert_eq!(hash_format, "1");
        assert_eq!(hex_digest.len(), 64);
        assert!(
            hex_digest
                .chars()
                .all(|digit| matches!(digit, '0'..='9' | 'a'..='f'))
        );
        assert_eq!(second_hash, format!("2:{hex_digest}"));
    }

    #[test]
    fn record_fields_moved_boundary_changes_hash() {
        let hash_texts = |first: &str, second: &str| {
            hash_fields(|fields| {
                fields.add_text("first", first);
                fields.add_text("second", second);
            })
        };
        let hash_list =
            |texts: &[&str]| hash_fields(|fields| fields.add_ordered_values("list", texts));
        let hash_map = |key: &str, value: &str| {
            let texts = BTreeMap::from([(key.to_owned(), value.to_owned())]);
            hash_fields(|fields| fields.add_value_map("map", &texts))
        };

        assert_all_hashes_differ(&[
            hash_texts("ab", "c"),
            hash_texts("a", "bc"),
            hash_texts("abc", ""),
            hash_texts("", "abc"),
            hash_list(&["ab", "c"]),
            hash_list(&["a", "bc"]),
            hash_list(&["abc"]),
            hash_list(&["abc", ""]),
            hash_map("ab", "c"),
            hash_map("a", "bc"),
        ]);
    }

    #[test]
    fn record_fields_set_to_empty_value_differs_from_unset() {
        let empty_term = DefinedTerm::default();
        let unset_hash = hash_fields(|_| {});
        for empty_value_hash in [
            hash_fields(|fields| fields.add_optional_text("field", Some(""))),
            hash_fields(|fields| fields.add_optional_number("field", Some(0))),
            hash_fields(|fields| fields.add_optional_decimal("field", Some(0.0))),
            hash_fields(|fields| fields.add_optional_flag("field", Some(false))),
            hash_fields(|fields| fields.add_optional_record("field", Some(&empty_term))),
        ] {
            assert_ne!(empty_value_hash, unset_hash);
        }
        assert_ne!(
            hash_fields(|fields| {
                fields.add_optional_lookup_value::<AnimeRating>("field", Some(0));
            }),
            hash_fields(|fields| fields.add_optional_lookup_value::<AnimeRating>("field", None)),
            "an optional enum set to unspecified differs from an unset one"
        );
    }

    #[test]
    fn record_fields_unfilled_field_keeps_hash() {
        let unfilled_hash = hash_fields(|fields| {
            fields.add_text("text", "");
            fields.add_optional_text("optional_text", None);
            fields.add_number("number", 0);
            fields.add_optional_number("optional_number", None::<i32>);
            fields.add_optional_decimal("decimal", None);
            fields.add_flag("flag", false);
            fields.add_optional_flag("optional_flag", None);
            fields.add_optional_timestamp("timestamp", None);
            fields.add_lookup_value::<AnimeRating>("lookup", 0);
            fields.add_optional_record("record", None::<&DefinedTerm>);
            fields.add_ordered_values("texts", &[] as &[String]);
            fields.add_ordered_lookup_values::<AnimeRating>("lookups", &[0]);
            fields.add_unordered_texts("unordered_texts", &[]);
            fields.add_ordered_records("records", &[] as &[DefinedTerm]);
            fields.add_unordered_records("unordered_records", &[] as &[DefinedTerm]);
            fields.add_value_map("value_map", &BTreeMap::<_, String>::new());
            fields.add_record_map("record_map", &BTreeMap::<_, DefinedTerm>::new());
        });

        assert_eq!(unfilled_hash, hash_fields(|_| {}));
    }

    #[test]
    fn add_unordered_records_order_keeps_hash_and_repeat_changes_it() {
        let build_term = |provider_rank| DefinedTerm {
            name: "Drama".to_owned(),
            key: Some("drama".to_owned()),
            provider_rank: Some(provider_rank),
        };
        let hash_terms = |terms: &[DefinedTerm]| {
            hash_fields(|fields| fields.add_unordered_records("terms", terms))
        };
        let (first_term, second_term) = (build_term(1), build_term(2));

        let hash = hash_terms(&[first_term.clone(), second_term.clone()]);
        assert_eq!(hash, hash_terms(&[second_term.clone(), first_term.clone()]));
        assert_all_hashes_differ(&[
            hash,
            hash_terms(&[first_term.clone(), second_term.clone(), second_term]),
            hash_terms(&[first_term]),
        ]);
    }

    #[test]
    fn add_ordered_records_order_changes_hash() {
        let terms = ["drama", "action"].map(|name| DefinedTerm {
            name: name.to_owned(),
            ..DefinedTerm::default()
        });
        let mut reversed_terms = terms.clone();
        reversed_terms.reverse();

        assert_ne!(
            hash_fields(|fields| fields.add_ordered_records("terms", &terms)),
            hash_fields(|fields| fields.add_ordered_records("terms", &reversed_terms))
        );
    }

    #[test]
    fn add_value_lists_count_order_only_when_ordered() {
        let hash_years =
            |years: [i32; 2]| hash_fields(|fields| fields.add_ordered_values("years", &years));
        let hash_synonyms = |synonyms: &[&str]| {
            let synonyms: Vec<String> = synonyms.iter().copied().map(str::to_owned).collect();
            hash_fields(|fields| fields.add_unordered_texts("synonyms", &synonyms))
        };

        assert_ne!(hash_years([1986, 1987]), hash_years([1987, 1986]));
        assert_eq!(hash_synonyms(&["a", "b"]), hash_synonyms(&["b", "a"]));
        assert_ne!(hash_synonyms(&["a", "b"]), hash_synonyms(&["a", "b", "b"]));
    }

    #[test]
    fn add_optional_decimal_signs_of_zero_share_hash() {
        let hash_decimal =
            |decimal| hash_fields(|fields| fields.add_optional_decimal("score", Some(decimal)));

        assert_eq!(hash_decimal(0.0), hash_decimal(-0.0));
        assert_all_hashes_differ(&[
            hash_decimal(0.0),
            hash_decimal(8.5),
            hash_decimal(-8.5),
            hash_decimal(8.500_001),
        ]);
    }

    #[test]
    fn add_optional_timestamp_each_part_and_sign_changes_hash() {
        let hash_timestamp = |seconds, nanos| {
            let timestamp = prost_types::Timestamp { seconds, nanos };
            hash_fields(|fields| fields.add_optional_timestamp("aired_at", Some(&timestamp)))
        };

        assert_all_hashes_differ(&[
            hash_timestamp(0, 0),
            hash_timestamp(1, 0),
            hash_timestamp(-1, 0),
            hash_timestamp(0, 1),
        ]);
    }

    #[test]
    fn add_lookup_value_counts_stored_text_and_unknown_number() {
        let hash_rating =
            |number| hash_fields(|fields| fields.add_lookup_value::<AnimeRating>("rating", number));
        let hash_optional_rating = |number| {
            hash_fields(|fields| {
                fields.add_optional_lookup_value::<AnimeRating>("rating", Some(number));
            })
        };
        let rating_text = AnimeRating::Rplus.as_str();
        let text_hash = hash_fields(|fields| fields.add_text("rating", rating_text));

        assert_eq!(hash_rating(ProtoAnimeRating::Rplus as i32), text_hash);
        assert_eq!(
            hash_optional_rating(ProtoAnimeRating::Rplus as i32),
            text_hash
        );
        assert_eq!(hash_rating(998), hash_optional_rating(998));
        assert_all_hashes_differ(&[text_hash, hash_rating(998), hash_rating(999)]);
    }

    #[test]
    fn add_ordered_lookup_values_skips_unspecified_and_counts_unknown_numbers() {
        let hash_ratings = |numbers: &[i32]| {
            hash_fields(|fields| {
                fields.add_ordered_lookup_values::<AnimeRating>("ratings", numbers);
            })
        };
        let known_rating = ProtoAnimeRating::Rplus as i32;

        assert_eq!(
            hash_ratings(&[known_rating, 0]),
            hash_ratings(&[known_rating])
        );
        assert_all_hashes_differ(&[
            hash_ratings(&[known_rating]),
            hash_ratings(&[known_rating, 998]),
            hash_ratings(&[known_rating, 999]),
            hash_ratings(&[998, known_rating]),
        ]);
    }

    #[test]
    fn add_enum_text_renumbered_value_keeps_hash() {
        let hash_enum =
            |number| hash_fields(|fields| fields.add_enum_text("type", number, Some("SEQUEL")));

        assert_eq!(hash_enum(3), hash_enum(30));
    }

    #[test]
    fn add_optional_number_wider_type_keeps_hash() {
        assert_eq!(
            hash_fields(|fields| fields.add_optional_number("favorites", Some(5_i32))),
            hash_fields(|fields| fields.add_optional_number("favorites", Some(5_i64)))
        );
    }
}
