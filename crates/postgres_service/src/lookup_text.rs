//! Reads stored lookup text back into proto enum numbers for the gRPC responses.
//!
//! The tables themselves live in `postgres_db::LookupText`, shared with the database crate.

use postgres_db::{Error, LookupText};
use uuid::Uuid;

/// Converts the lookup text stored as `field_name` of `entity_id` into its proto enum number.
///
/// # Errors
///
/// Returns a corrupt-data error when the stored text has no proto value, since every stored
/// value came through the same table and a missing one means the table and the lookup rows
/// disagree. `field_name` ends with the entity type, as `type of anime` does, so the message
/// names the row to repair.
pub(crate) fn read_enum_number<E: LookupText>(
    lookup_text: &str,
    field_name: &str,
    entity_id: Uuid,
) -> Result<i32, Error> {
    E::find_by_lookup_text(lookup_text)
        .map(Into::into)
        .ok_or_else(|| {
            Error::corrupt_data(format!(
                "{field_name} {entity_id} is {lookup_text:?}, which has no proto value"
            ))
        })
}

#[cfg(test)]
mod tests {
    use crate::service::shared_proto::v1::AnimeType;

    use super::*;

    #[test]
    fn read_enum_number_stored_lookup_text_returns_proto_number() {
        assert_eq!(
            read_enum_number::<AnimeType>("TV SPECIAL", "type of anime", Uuid::nil()).ok(),
            Some(AnimeType::TvSpecial as i32)
        );
    }

    #[test]
    fn read_enum_number_unknown_lookup_text_returns_corrupt_data_naming_field() {
        let read_error = read_enum_number::<AnimeType>("SERIES", "type of anime", Uuid::nil())
            .expect_err("unknown text must be refused");
        assert!(read_error.is_corrupt_data());
        assert!(
            read_error
                .to_string()
                .contains("type of anime 00000000-0000-0000-0000-000000000000 is \"SERIES\"")
        );
    }

    #[test]
    fn read_enum_number_proto_value_name_returns_corrupt_data() {
        let read_error =
            read_enum_number::<AnimeType>("ANIME_TYPE_TV", "type of anime", Uuid::nil())
                .expect_err("a proto value name is not lookup text");
        assert!(read_error.is_corrupt_data());
    }
}
