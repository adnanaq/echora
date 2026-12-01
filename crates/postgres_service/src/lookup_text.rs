//! Reads stored lookup text back into proto enum numbers for the gRPC responses.
//!
//! The tables themselves live in `postgres_db::LookupText`, shared with the database crate.

use postgres_db::LookupText;
use tonic::Status;

/// Converts stored lookup text into its proto enum number.
///
/// # Errors
///
/// Returns `INTERNAL` when the stored text has no proto value, since every stored value came
/// through the same table and a missing one means the table and the lookup rows disagree.
pub(crate) fn read_enum_number<E: LookupText>(
    lookup_text: &str,
    field_name: &str,
) -> Result<i32, Status> {
    E::find_by_lookup_text(lookup_text)
        .map(Into::into)
        .ok_or_else(|| {
            Status::internal(format!(
                "stored {field_name} {lookup_text:?} has no proto value"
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
            read_enum_number::<AnimeType>("TV SPECIAL", "anime.type").ok(),
            Some(AnimeType::TvSpecial as i32)
        );
    }

    #[test]
    fn read_enum_number_unknown_lookup_text_returns_internal() {
        let status = read_enum_number::<AnimeType>("SERIES", "anime.type")
            .expect_err("unknown text must be refused");
        assert_eq!(status.code(), tonic::Code::Internal);
        assert!(status.message().contains("\"SERIES\""));
    }

    #[test]
    fn read_enum_number_proto_value_name_returns_internal() {
        let status = read_enum_number::<AnimeType>("ANIME_TYPE_TV", "anime.type")
            .expect_err("a proto value name is not lookup text");
        assert_eq!(status.code(), tonic::Code::Internal);
    }
}
