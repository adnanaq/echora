//! Integration tests for how failures PostgreSQL really raises become `Error` classes.

use postgres_db::Error;
use sqlx::PgPool;

#[sqlx::test(migrations = false)]
async fn from_real_deadlock_returns_unavailable_and_not_version_conflict(
    pool: PgPool,
) -> Result<(), Error> {
    let mut first_save = pool.begin().await?;
    let mut second_save = pool.begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock(1)")
        .execute(&mut *first_save)
        .await?;
    sqlx::query("SELECT pg_advisory_xact_lock(2)")
        .execute(&mut *second_save)
        .await?;

    // PostgreSQL ends one of the two, and the other gets its lock once that one rolls back.
    let (first_wait, second_wait) = tokio::join!(
        async move {
            sqlx::query("SELECT pg_advisory_xact_lock(2)")
                .execute(&mut *first_save)
                .await
        },
        async move {
            sqlx::query("SELECT pg_advisory_xact_lock(1)")
                .execute(&mut *second_save)
                .await
        },
    );

    let deadlock_errors: Vec<Error> = [first_wait, second_wait]
        .into_iter()
        .filter_map(Result::err)
        .map(Error::from)
        .collect();
    let [deadlock_error] = deadlock_errors.as_slice() else {
        panic!("expected one ended save, found {deadlock_errors:?}");
    };
    assert!(deadlock_error.is_unavailable(), "{deadlock_error}");
    assert!(!deadlock_error.is_version_conflict());
    assert!(deadlock_error.to_string().contains("deadlock detected"));
    Ok(())
}

#[sqlx::test(migrations = false)]
async fn from_terminated_connection_returns_unavailable(pool: PgPool) {
    let terminated_connection = Error::from(
        sqlx::query("SELECT pg_terminate_backend(pg_backend_pid())")
            .execute(&pool)
            .await
            .unwrap_err(),
    );

    assert!(
        terminated_connection.is_unavailable(),
        "{terminated_connection}"
    );
    assert_eq!(
        terminated_connection.format_without_backtrace(),
        "database is shutting down or restarting"
    );
}
