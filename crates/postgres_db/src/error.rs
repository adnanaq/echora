//! Error types for the `postgres_db` crate.

use std::backtrace::{Backtrace, BacktraceStatus};
use std::fmt;

use echora_domain::{ApprovalKindError, KeyError, LookupValueError};
use sqlx::error::BoxDynError;

/// Represents failures from PostgreSQL connections, queries, and migrations.
#[derive(Debug)]
pub struct Error {
    kind: ErrorKind,
    backtrace: Backtrace,
}

#[derive(Debug)]
enum ErrorKind {
    NotFound(Option<String>),
    InvalidArgument(String),
    CorruptData {
        message: String,
        source: Option<BoxDynError>,
    },
    PreconditionFailed(String),
    VersionConflict(String),
    UniqueViolation(String),
    ForeignKeyViolation(String),
    Migration(sqlx::migrate::MigrateError),
    Database(sqlx::Error),
}

impl Error {
    /// Creates an error of `kind`, capturing a backtrace when `RUST_BACKTRACE` asks for one.
    fn from_kind(kind: ErrorKind) -> Self {
        Self {
            kind,
            backtrace: Backtrace::capture(),
        }
    }

    /// Creates a not-found error.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::not_found();
    /// assert!(err.is_not_found());
    /// assert!(!err.is_version_conflict());
    /// assert!(err.to_string().starts_with("record not found"));
    /// ```
    #[must_use]
    pub fn not_found() -> Self {
        Self::from_kind(ErrorKind::NotFound(None))
    }

    /// Creates a not-found error carrying contextual `message`.
    #[must_use]
    pub(crate) fn not_found_with_message(message: impl Into<String>) -> Self {
        Self::from_kind(ErrorKind::NotFound(Some(message.into())))
    }

    /// Creates a precondition-failed error with `message` for internal crate callers.
    #[must_use]
    pub(crate) fn new_precondition_failed(message: impl Into<String>) -> Self {
        Self::from_kind(ErrorKind::PreconditionFailed(message.into()))
    }

    /// Creates a precondition-failed error with `message`, for callers' tests.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let ownership_error = Error::precondition_failed("page already owned by another work");
    /// assert!(ownership_error.is_precondition_failed());
    /// assert!(!ownership_error.is_invalid_argument());
    /// assert!(ownership_error.to_string().starts_with("precondition failed: page already owned by another work"));
    /// ```
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn precondition_failed(message: impl Into<String>) -> Self {
        Self::new_precondition_failed(message)
    }

    /// Creates an invalid-argument error with `message`.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::invalid_argument("title must not be empty");
    /// assert!(err.is_invalid_argument());
    /// assert!(!err.is_not_found());
    /// assert!(err.to_string().starts_with("invalid argument: title must not be empty"));
    /// ```
    #[must_use]
    pub fn invalid_argument(message: impl Into<String>) -> Self {
        Self::from_kind(ErrorKind::InvalidArgument(message.into()))
    }

    /// Creates an error for a stored value that cannot be read, named by `message`.
    ///
    /// The request was correct and reading the row again fails the same way, so this is neither
    /// the caller's mistake nor worth a retry. `message` names the entity and the field.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::corrupt_data("status \"AIRING\" of anime 21 has no proto value");
    /// assert!(err.is_corrupt_data());
    /// assert!(!err.is_invalid_argument());
    /// assert!(err.to_string().starts_with(
    ///     "corrupt stored data: status \"AIRING\" of anime 21 has no proto value"
    /// ));
    /// ```
    #[must_use]
    pub fn corrupt_data(message: impl Into<String>) -> Self {
        Self::from_kind(ErrorKind::CorruptData {
            message: message.into(),
            source: None,
        })
    }

    /// Creates a corrupt-data error with `message`, keeping why the value was refused.
    #[must_use]
    pub(crate) fn corrupt_data_with_source(
        message: impl Into<String>,
        source: impl Into<BoxDynError>,
    ) -> Self {
        Self::from_kind(ErrorKind::CorruptData {
            message: message.into(),
            source: Some(source.into()),
        })
    }

    /// Converts the error of a query that decodes `stored_value` into a domain type.
    ///
    /// Only a value the domain type itself refused is corrupt data. `sqlx` names its column by
    /// number, so `stored_value` names the field and the entity instead. Every other failure,
    /// such as an unexpected `NULL`, is a fault in the query and converts as it does through
    /// `From`.
    #[must_use]
    #[expect(
        clippy::wildcard_enum_match_arm,
        reason = "`From` lists every variant, and each other failure converts through it"
    )]
    pub(crate) fn from_typed_query(err: sqlx::Error, stored_value: impl fmt::Display) -> Self {
        match err {
            sqlx::Error::ColumnDecode { source, .. } | sqlx::Error::Decode(source)
                if source.is::<KeyError>()
                    || source.is::<LookupValueError>()
                    || source.is::<ApprovalKindError>() =>
            {
                Self::corrupt_data_with_source(stored_value.to_string(), source)
            }
            other => Self::from(other),
        }
    }

    /// Creates an optimistic concurrency or version conflict error with `message`.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::version_conflict("expected version 1, found 2");
    /// assert!(err.is_version_conflict());
    /// assert!(!err.is_invalid_argument());
    /// assert!(err.to_string().starts_with("version conflict: expected version 1, found 2"));
    /// ```
    #[must_use]
    pub fn version_conflict(message: impl Into<String>) -> Self {
        Self::from_kind(ErrorKind::VersionConflict(message.into()))
    }

    /// Creates a unique-constraint error with `message`, as PostgreSQL would report it.
    ///
    /// Only callers' tests need this, since real ones come from the database driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::unique_violation("duplicate key value violates episode_number_uniq");
    /// assert!(err.is_unique_violation());
    /// assert!(!err.is_foreign_key_violation());
    /// assert!(err.to_string().starts_with(
    ///     "unique constraint violation: duplicate key value violates episode_number_uniq"
    /// ));
    /// ```
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn unique_violation(message: impl Into<String>) -> Self {
        Self::from_kind(ErrorKind::UniqueViolation(message.into()))
    }

    /// Creates a foreign-key error with `message`, as PostgreSQL would report it.
    ///
    /// Only callers' tests need this, since real ones come from the database driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::foreign_key_violation("insert violates provider_page_provider_fkey");
    /// assert!(err.is_foreign_key_violation());
    /// assert!(!err.is_unique_violation());
    /// assert!(err.to_string().starts_with(
    ///     "foreign key constraint violation: insert violates provider_page_provider_fkey"
    /// ));
    /// ```
    #[cfg(feature = "test-util")]
    #[must_use]
    pub fn foreign_key_violation(message: impl Into<String>) -> Self {
        Self::from_kind(ErrorKind::ForeignKeyViolation(message.into()))
    }

    /// Returns `true` when a required row was not found.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let missing_row = Error::from(sqlx::Error::RowNotFound);
    /// assert!(missing_row.is_not_found());
    ///
    /// let stale_save = Error::version_conflict("stale row version");
    /// assert!(!stale_save.is_not_found());
    /// ```
    #[must_use]
    pub fn is_not_found(&self) -> bool {
        matches!(self.kind, ErrorKind::NotFound(_))
    }

    /// Returns `true` when stored state prevented the operation from proceeding.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let missing_row = Error::not_found();
    /// assert!(!missing_row.is_precondition_failed());
    ///
    /// let bad_input = Error::invalid_argument("bad input");
    /// assert!(!bad_input.is_precondition_failed());
    /// ```
    #[must_use]
    pub fn is_precondition_failed(&self) -> bool {
        matches!(self.kind, ErrorKind::PreconditionFailed(_))
    }

    /// Returns `true` when the caller passed an invalid argument.
    ///
    /// Text PostgreSQL cannot store, such as a NUL byte, counts too, since it never succeeds.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let bad_input = Error::invalid_argument("bad input");
    /// assert!(bad_input.is_invalid_argument());
    ///
    /// let missing_row = Error::not_found();
    /// assert!(!missing_row.is_invalid_argument());
    /// ```
    #[must_use]
    pub fn is_invalid_argument(&self) -> bool {
        matches!(self.kind, ErrorKind::InvalidArgument(_))
    }

    /// Returns `true` when a stored value cannot be read.
    ///
    /// The caller's request was correct, and the read keeps failing until the row is repaired.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let unreadable_row = Error::corrupt_data("status \"AIRING\" of anime 21");
    /// assert!(unreadable_row.is_corrupt_data());
    ///
    /// let bad_input = Error::invalid_argument("unknown provider");
    /// assert!(!bad_input.is_corrupt_data());
    /// ```
    #[must_use]
    pub fn is_corrupt_data(&self) -> bool {
        matches!(self.kind, ErrorKind::CorruptData { .. })
    }

    /// Returns `true` when an optimistic concurrency or serialization conflict occurred.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let stale_save = Error::version_conflict("stale row version");
    /// assert!(stale_save.is_version_conflict());
    ///
    /// let missing_row = Error::not_found();
    /// assert!(!missing_row.is_version_conflict());
    /// ```
    #[must_use]
    pub fn is_version_conflict(&self) -> bool {
        matches!(self.kind, ErrorKind::VersionConflict(_))
    }

    /// Returns `true` when a unique constraint was violated.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let missing_row = Error::not_found();
    /// assert!(!missing_row.is_unique_violation());
    ///
    /// let bad_input = Error::invalid_argument("duplicate episode number");
    /// assert!(!bad_input.is_unique_violation(), "only PostgreSQL's own check counts");
    /// ```
    #[must_use]
    pub fn is_unique_violation(&self) -> bool {
        matches!(self.kind, ErrorKind::UniqueViolation(_))
    }

    /// Returns `true` when a foreign key constraint was violated.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let missing_row = Error::not_found();
    /// assert!(!missing_row.is_foreign_key_violation());
    ///
    /// let bad_input = Error::invalid_argument("unknown provider");
    /// assert!(!bad_input.is_foreign_key_violation(), "only PostgreSQL's own check counts");
    /// ```
    #[must_use]
    pub fn is_foreign_key_violation(&self) -> bool {
        matches!(self.kind, ErrorKind::ForeignKeyViolation(_))
    }

    /// Returns `true` when running embedded `sqlx` migrations failed.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::from(sqlx::migrate::MigrateError::VersionMissing(1));
    /// assert!(err.is_migration());
    /// assert!(!err.is_database());
    /// assert!(err.to_string().starts_with("migration failed: "));
    /// ```
    #[must_use]
    pub fn is_migration(&self) -> bool {
        matches!(self.kind, ErrorKind::Migration(_))
    }

    /// Returns `true` when an unclassified database driver error occurred.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let err = Error::from(sqlx::Error::PoolTimedOut);
    /// assert!(err.is_database());
    /// assert!(!err.is_version_conflict());
    /// assert!(err.to_string().starts_with("database error: "));
    /// ```
    #[must_use]
    pub fn is_database(&self) -> bool {
        matches!(self.kind, ErrorKind::Database(_))
    }

    /// Returns the error's message without the backtrace [`Display`](fmt::Display) adds.
    ///
    /// Use it for text sent to a caller, who has no use for the server's stack.
    ///
    /// # Examples
    ///
    /// ```
    /// use postgres_db::Error;
    ///
    /// let stale_save = Error::version_conflict("expected version 1, found 2");
    /// assert_eq!(
    ///     stale_save.format_without_backtrace(),
    ///     "version conflict: expected version 1, found 2"
    /// );
    /// ```
    #[must_use]
    pub fn format_without_backtrace(&self) -> String {
        self.kind.to_string()
    }
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(None) => write!(formatter, "record not found"),
            Self::NotFound(Some(message)) => write!(formatter, "record not found: {message}"),
            Self::InvalidArgument(message) => write!(formatter, "invalid argument: {message}"),
            Self::CorruptData {
                message,
                source: None,
            } => write!(formatter, "corrupt stored data: {message}"),
            Self::CorruptData {
                message,
                source: Some(source),
            } => write!(formatter, "corrupt stored data: {message}: {source}"),
            Self::PreconditionFailed(message) => {
                write!(formatter, "precondition failed: {message}")
            }
            Self::VersionConflict(message) => write!(formatter, "version conflict: {message}"),
            Self::UniqueViolation(message) => {
                write!(formatter, "unique constraint violation: {message}")
            }
            Self::ForeignKeyViolation(message) => {
                write!(formatter, "foreign key constraint violation: {message}")
            }
            Self::Migration(err) => write!(formatter, "migration failed: {err}"),
            Self::Database(err) => write!(formatter, "database error: {err}"),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.kind)?;
        if self.backtrace.status() == BacktraceStatus::Captured {
            write!(formatter, "\n\nbacktrace:\n{}", self.backtrace)?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.kind {
            ErrorKind::Migration(err) => Some(err),
            ErrorKind::Database(err) => Some(err),
            ErrorKind::CorruptData {
                source: Some(source),
                ..
            } => Some(source.as_ref()),
            ErrorKind::NotFound(_)
            | ErrorKind::InvalidArgument(_)
            | ErrorKind::CorruptData { source: None, .. }
            | ErrorKind::PreconditionFailed(_)
            | ErrorKind::VersionConflict(_)
            | ErrorKind::UniqueViolation(_)
            | ErrorKind::ForeignKeyViolation(_) => None,
        }
    }
}

impl From<sqlx::Error> for Error {
    fn from(err: sqlx::Error) -> Self {
        match &err {
            sqlx::Error::RowNotFound => Self::from_kind(ErrorKind::NotFound(None)),
            sqlx::Error::Database(db_err) => {
                /// PostgreSQL SQLSTATE for `serialization_failure` (REPEATABLE READ / SERIALIZABLE).
                const PG_SERIALIZATION_FAILURE: &str = "40001";
                /// PostgreSQL SQLSTATE for `character_not_in_repertoire`, such as a NUL byte in
                /// text. The same input always fails, so it is the caller's to fix, not to retry.
                const PG_CHARACTER_NOT_IN_REPERTOIRE: &str = "22021";

                let kind = if db_err.is_unique_violation() {
                    ErrorKind::UniqueViolation(db_err.message().to_owned())
                } else if db_err.is_foreign_key_violation() {
                    ErrorKind::ForeignKeyViolation(db_err.message().to_owned())
                } else if db_err.is_check_violation() {
                    // A value a CHECK or domain refuses, such as a language code not in
                    // canonical form. The same value always fails, so it is the caller's
                    // to fix, not to retry.
                    ErrorKind::InvalidArgument(db_err.message().to_owned())
                } else {
                    match db_err.code().as_deref() {
                        Some(PG_SERIALIZATION_FAILURE) => {
                            ErrorKind::VersionConflict(db_err.message().to_owned())
                        }
                        Some(PG_CHARACTER_NOT_IN_REPERTOIRE) => {
                            ErrorKind::InvalidArgument(db_err.message().to_owned())
                        }
                        _ => ErrorKind::Database(err),
                    }
                };
                Self::from_kind(kind)
            }
            sqlx::Error::Configuration(_)
            | sqlx::Error::InvalidArgument(_)
            | sqlx::Error::Io(_)
            | sqlx::Error::Tls(_)
            | sqlx::Error::Protocol(_)
            | sqlx::Error::TypeNotFound { .. }
            | sqlx::Error::ColumnIndexOutOfBounds { .. }
            | sqlx::Error::ColumnNotFound(_)
            | sqlx::Error::ColumnDecode { .. }
            | sqlx::Error::Decode(_)
            | sqlx::Error::Encode(_)
            | sqlx::Error::AnyDriverError(_)
            | sqlx::Error::PoolTimedOut
            | sqlx::Error::PoolClosed
            | sqlx::Error::WorkerCrashed
            | sqlx::Error::Migrate(_)
            | sqlx::Error::InvalidSavePointStatement
            | sqlx::Error::BeginFailed
            | _ => Self::from_kind(ErrorKind::Database(err)),
        }
    }
}

impl From<sqlx::migrate::MigrateError> for Error {
    fn from(err: sqlx::migrate::MigrateError) -> Self {
        Self::from_kind(ErrorKind::Migration(err))
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[test]
    fn error_kind_predicates_match_variants() {
        let not_found = Error::from(sqlx::Error::RowNotFound);
        assert!(not_found.is_not_found());
        assert!(!not_found.is_version_conflict());
        assert!(not_found.source().is_none());
        assert_eq!(not_found.to_string(), "record not found");

        let not_found_detail = Error::not_found_with_message("anime missing");
        assert!(not_found_detail.is_not_found());
        assert_eq!(
            not_found_detail.to_string(),
            "record not found: anime missing"
        );
        assert!(not_found_detail.source().is_none());

        let precondition = Error::new_precondition_failed("already owned");
        assert!(precondition.is_precondition_failed());
        assert!(!precondition.is_not_found());
        assert_eq!(
            precondition.to_string(),
            "precondition failed: already owned"
        );
        assert!(precondition.source().is_none());

        let conflict = Error::version_conflict("expected version 2, found 3");
        assert!(conflict.is_version_conflict());
        assert!(!conflict.is_not_found());
        assert!(conflict.to_string().contains("version conflict"));
        assert!(conflict.source().is_none());

        let database = Error::from(sqlx::Error::PoolTimedOut);
        assert!(database.is_database());
        assert!(database.source().is_some());
        assert!(database.to_string().contains("database error"));

        let unknown_status = Error::corrupt_data("status \"AIRING\" of anime 21");
        assert!(unknown_status.is_corrupt_data());
        assert!(!unknown_status.is_invalid_argument());
        assert!(!unknown_status.is_database());
        assert!(unknown_status.source().is_none());
        assert_eq!(
            unknown_status.to_string(),
            "corrupt stored data: status \"AIRING\" of anime 21"
        );

        let unknown_provider = Error::corrupt_data_with_source(
            "list entry of episode 1",
            "myanimelist"
                .parse::<echora_domain::Provider>()
                .unwrap_err(),
        );
        assert!(unknown_provider.is_corrupt_data());
        assert!(
            unknown_provider
                .source()
                .is_some_and(<dyn std::error::Error>::is::<KeyError>)
        );
        assert!(unknown_provider.to_string().starts_with(
            "corrupt stored data: list entry of episode 1: unknown provider \"myanimelist\""
        ));

        let migration = Error::from(sqlx::migrate::MigrateError::VersionMissing(42));
        assert!(migration.is_migration());
        assert!(migration.source().is_some());
        assert!(migration.to_string().contains("migration failed"));
    }

    fn build_column_decode_error(source: impl Into<BoxDynError>) -> sqlx::Error {
        sqlx::Error::ColumnDecode {
            index: "0".to_owned(),
            source: source.into(),
        }
    }

    #[test]
    fn from_undecodable_value_returns_corrupt_data() {
        let build_status_error = || {
            "AIRING"
                .parse::<echora_domain::AnimeStatus>()
                .expect_err("unknown status")
        };
        for status_error in [
            sqlx::Error::Decode(build_status_error().into()),
            build_column_decode_error(build_status_error()),
        ] {
            let named_value = Error::from_typed_query(status_error, "anime 21");
            assert!(named_value.is_corrupt_data());
            assert_eq!(
                named_value.format_without_backtrace(),
                "corrupt stored data: anime 21: unknown anime_status \"AIRING\"; \
                 expected FINISHED, UPCOMING, ONGOING, UNKNOWN or CANCELLED"
            );
            assert!(
                named_value
                    .source()
                    .is_some_and(<dyn std::error::Error>::is::<LookupValueError>)
            );
        }

        let build_provider_error = || {
            "crunchyroll"
                .parse::<echora_domain::Provider>()
                .expect_err("unknown provider")
        };
        for provider_error in [
            sqlx::Error::Decode(build_provider_error().into()),
            build_column_decode_error(build_provider_error()),
        ] {
            let named_value = Error::from_typed_query(provider_error, "provider of anime 21");
            assert!(named_value.is_corrupt_data());
            assert_eq!(
                named_value.format_without_backtrace(),
                format!(
                    "corrupt stored data: provider of anime 21: {}",
                    build_provider_error()
                )
            );
            assert!(
                named_value
                    .source()
                    .is_some_and(<dyn std::error::Error>::is::<KeyError>)
            );
        }

        let build_kind_error = || {
            "page_split"
                .parse::<echora_domain::ApprovalKind>()
                .expect_err("unknown kind")
        };
        for kind_error in [
            sqlx::Error::Decode(build_kind_error().into()),
            build_column_decode_error(build_kind_error()),
        ] {
            let named_value = Error::from_typed_query(kind_error, "kind of approval request 5");
            assert!(named_value.is_corrupt_data());
            assert_eq!(
                named_value.format_without_backtrace(),
                format!(
                    "corrupt stored data: kind of approval request 5: {}",
                    build_kind_error()
                )
            );
            assert!(
                named_value
                    .source()
                    .is_some_and(<dyn std::error::Error>::is::<ApprovalKindError>)
            );
        }
    }

    #[test]
    fn from_undecodable_column_returns_database_error() {
        for build_decode_error in [
            || sqlx::Error::Decode("unexpected null".into()),
            || build_column_decode_error(sqlx::error::UnexpectedNullError),
        ] {
            for decode_error in [
                Error::from(build_decode_error()),
                Error::from_typed_query(build_decode_error(), "provider of anime 21"),
            ] {
                assert!(decode_error.is_database(), "{decode_error}");
                assert!(!decode_error.is_corrupt_data());
                assert!(decode_error.source().is_some());
            }
        }
    }

    #[test]
    fn from_typed_query_other_failure_keeps_class() {
        let closed_pool = Error::from_typed_query(sqlx::Error::PoolClosed, "provider of anime 21");
        assert!(closed_pool.is_database());

        let missing_row = Error::from_typed_query(sqlx::Error::RowNotFound, "provider of anime 21");
        assert!(missing_row.is_not_found());
    }

    async fn raise_database_error(pool: &sqlx::PgPool, sqlstate: &str) -> Error {
        let raise_statement = format!(
            "DO $$ BEGIN RAISE EXCEPTION 'raised by test' USING ERRCODE = '{sqlstate}'; END $$"
        );
        Error::from(
            sqlx::query(sqlx::AssertSqlSafe(raise_statement.as_str()))
                .execute(pool)
                .await
                .expect_err("the statement raises"),
        )
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn from_database_error_classifies_sqlstate(pool: sqlx::PgPool) {
        let unique = raise_database_error(&pool, "23505").await;
        assert!(unique.is_unique_violation());
        assert!(unique.to_string().contains("unique constraint violation"));
        assert!(unique.source().is_none());

        let foreign_key = raise_database_error(&pool, "23503").await;
        assert!(foreign_key.is_foreign_key_violation());
        assert!(
            foreign_key
                .to_string()
                .contains("foreign key constraint violation")
        );
        assert!(foreign_key.source().is_none());

        let serialization = raise_database_error(&pool, "40001").await;
        assert!(serialization.is_version_conflict());
        assert!(serialization.to_string().contains("version conflict"));

        let check = raise_database_error(&pool, "23514").await;
        assert!(check.is_invalid_argument());
        assert!(check.to_string().contains("raised by test"));

        let undefined_table = raise_database_error(&pool, "42P01").await;
        assert!(undefined_table.is_database());
        assert!(undefined_table.source().is_some());
    }

    #[test]
    fn display_captured_backtrace_follows_summary() {
        let traced_error = Error {
            kind: ErrorKind::NotFound(None),
            backtrace: Backtrace::force_capture(),
        };
        let untraced_error = Error {
            kind: ErrorKind::NotFound(None),
            backtrace: Backtrace::disabled(),
        };

        let traced_text = traced_error.to_string();

        assert!(traced_text.starts_with("record not found\n\nbacktrace:\n"));
        assert_eq!(untraced_error.to_string(), "record not found");
    }

    #[test]
    fn format_without_backtrace_captured_backtrace_returns_message_only() {
        let traced_error = Error {
            kind: ErrorKind::VersionConflict("expected version 1, found 2".to_owned()),
            backtrace: Backtrace::force_capture(),
        };

        assert_eq!(
            traced_error.format_without_backtrace(),
            "version conflict: expected version 1, found 2"
        );
    }
}
