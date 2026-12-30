//! Integration tests for how failures PostgreSQL really raises become `Error` classes.

use std::io::{Read as _, Write as _};
use std::net::TcpListener;

use postgres_db::Error;
use sqlx::postgres::{PgConnectOptions, PgSslMode};
use sqlx::{Connection as _, PgConnection, PgPool};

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

#[sqlx::test(migrations = false)]
async fn from_wrong_parameter_count_returns_database_error(pool: PgPool) {
    let service_fault = Error::from(
        sqlx::query("SELECT $1::int4 + $2::int4")
            .bind(1_i32)
            .execute(&pool)
            .await
            .unwrap_err(),
    );

    assert!(service_fault.is_database(), "{service_fault}");
    assert!(!service_fault.is_unavailable());
    assert!(
        service_fault
            .to_string()
            .contains("bind message supplies 1 parameters")
    );
}

#[tokio::test]
async fn from_pooler_closed_connection_returns_unavailable() -> std::io::Result<()> {
    const POOLER_TEXT: &str = "server login has been failing, cached error: too many connections";
    let pooler = TcpListener::bind("127.0.0.1:0")?;
    let pooler_port = pooler.local_addr()?.port();
    // PgBouncer sends only the severity, the SQLSTATE and the message.
    let pooler_thread = std::thread::spawn(move || -> std::io::Result<()> {
        let (mut client, _) = pooler.accept()?;
        let _startup_length = client.read(&mut [0; 1024])?;
        let error_fields = format!("SFATAL\0C08P01\0M{POOLER_TEXT}\0\0");
        let message_length =
            u32::try_from(error_fields.len() + 4).map_err(std::io::Error::other)?;
        client.write_all(b"E")?;
        client.write_all(&message_length.to_be_bytes())?;
        client.write_all(error_fields.as_bytes())
    });
    let connect_options = PgConnectOptions::new_without_pgpass()
        .host("127.0.0.1")
        .port(pooler_port)
        .username("echora")
        .ssl_mode(PgSslMode::Disable);

    let closed_connection = Error::from(
        PgConnection::connect_with(&connect_options)
            .await
            .unwrap_err(),
    );

    pooler_thread.join().unwrap()?;
    assert!(closed_connection.is_unavailable(), "{closed_connection}");
    assert!(!closed_connection.is_database());
    assert_eq!(
        closed_connection.format_without_backtrace(),
        "connection pooler closed the connection to the database"
    );
    assert!(closed_connection.to_string().contains(POOLER_TEXT));
    Ok(())
}
