//! `sqlx` reading of lookup enums from PostgreSQL `text` lookup columns.
//!
//! Queries bind these values with `as_str()`, so only reading needs `sqlx` support. A stored
//! name the enum does not know fails the row with `sqlx::Error::ColumnDecode`.

use sqlx::error::BoxDynError;
use sqlx::postgres::{PgHasArrayType, PgTypeInfo, PgValueRef};
use sqlx::{Decode, Postgres, Type};

use crate::{
    AnimeImageType, AnimeRating, AnimeRelationType, AnimeSeason, AnimeStatus, AnimeType,
    ApprovalKind, CharacterRole, CompanyRole, EntityType, Provider, SourceMaterialRelationType,
    SourceMaterialType,
};

/// Reads lookup enums, and arrays of them, from the `text` their lookup rows hold.
///
/// Each value goes through its enum's `FromStr`.
macro_rules! impl_text_decoding {
    ($($enum_name:ident),+ $(,)?) => {
        $(
            impl Type<Postgres> for $enum_name {
                fn type_info() -> PgTypeInfo {
                    <&str as Type<Postgres>>::type_info()
                }

                fn compatible(column_type: &PgTypeInfo) -> bool {
                    <&str as Type<Postgres>>::compatible(column_type)
                }
            }

            impl PgHasArrayType for $enum_name {
                fn array_type_info() -> PgTypeInfo {
                    <&str as PgHasArrayType>::array_type_info()
                }

                fn array_compatible(column_type: &PgTypeInfo) -> bool {
                    <&str as PgHasArrayType>::array_compatible(column_type)
                }
            }

            impl<'row> Decode<'row, Postgres> for $enum_name {
                fn decode(value: PgValueRef<'row>) -> Result<Self, BoxDynError> {
                    Ok(<&str as Decode<Postgres>>::decode(value)?.parse()?)
                }
            }
        )+
    };
}

impl_text_decoding!(
    Provider,
    EntityType,
    ApprovalKind,
    AnimeType,
    AnimeStatus,
    AnimeRating,
    AnimeSeason,
    SourceMaterialType,
    CharacterRole,
    CompanyRole,
    AnimeRelationType,
    SourceMaterialRelationType,
    AnimeImageType,
);

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_reads_text<E: Type<Postgres> + PgHasArrayType>() {
        let text_type = <&str as Type<Postgres>>::type_info();
        let int_type = <i32 as Type<Postgres>>::type_info();
        assert_eq!(E::type_info(), text_type);
        assert!(E::compatible(&text_type));
        assert!(!E::compatible(&int_type));

        let text_array_type = <Vec<&str> as Type<Postgres>>::type_info();
        let int_array_type = <Vec<i32> as Type<Postgres>>::type_info();
        assert_eq!(E::array_type_info(), text_array_type);
        assert!(E::array_compatible(&text_array_type));
        assert!(!E::array_compatible(&int_array_type));
    }

    #[test]
    fn lookup_enums_report_postgres_text_type_compatibility() {
        assert_reads_text::<Provider>();
        assert_reads_text::<EntityType>();
        assert_reads_text::<ApprovalKind>();
        assert_reads_text::<AnimeType>();
        assert_reads_text::<AnimeStatus>();
        assert_reads_text::<AnimeRating>();
        assert_reads_text::<AnimeSeason>();
        assert_reads_text::<SourceMaterialType>();
        assert_reads_text::<CharacterRole>();
        assert_reads_text::<CompanyRole>();
        assert_reads_text::<AnimeRelationType>();
        assert_reads_text::<SourceMaterialRelationType>();
        assert_reads_text::<AnimeImageType>();
    }
}
