//! Transaction-level advisory locks named by text keys.
//!
//! A lock key is text such as `mal:anime:21`, which PostgreSQL hashes to the number it locks.
//! Two keys with the same hash only make their holders wait for each other. A lock ends with
//! its transaction, whether that commits or rolls back.

use sqlx::{Postgres, Transaction};

use crate::error::Error;

/// Whether transactions can hold a lock on the same key side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LockMode {
    /// Held together with other shared holders, which only rely on the key's rows.
    Shared,
    /// Held by one transaction alone, which changes the key's rows.
    Exclusive,
}

/// Locks every key of `lock_keys` until the transaction ends.
///
/// One statement takes the locks in ascending hash order, whatever order the keys have, so two
/// transactions locking some of the same keys cannot deadlock. Repeated keys are locked once.
///
/// # Errors
///
/// Returns a database error when the query fails, such as when a lock is not free in time.
pub(crate) async fn lock_advisory_keys(
    tx: &mut Transaction<'_, Postgres>,
    lock_keys: &[String],
    lock_mode: LockMode,
) -> Result<(), Error> {
    if lock_keys.is_empty() {
        return Ok(());
    }
    sqlx::query!(
        "WITH ordered_locks AS MATERIALIZED (
             SELECT DISTINCT hashtextextended(lock_key, 0) AS key_hash
             FROM UNNEST($1::text[]) AS requested(lock_key)
             ORDER BY key_hash
         )
         SELECT CASE WHEN $2 THEN pg_advisory_xact_lock_shared(key_hash)
                     ELSE pg_advisory_xact_lock(key_hash) END
         FROM ordered_locks",
        lock_keys,
        lock_mode == LockMode::Shared,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use sqlx::PgPool;

    use super::*;

    /// Returns whether another transaction could take `lock_key` in `lock_mode` right now.
    async fn is_lock_free(pool: &PgPool, lock_key: &str, lock_mode: LockMode) -> bool {
        let lock_function = match lock_mode {
            LockMode::Shared => "pg_try_advisory_xact_lock_shared",
            LockMode::Exclusive => "pg_try_advisory_xact_lock",
        };
        sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT {lock_function}(hashtextextended($1, 0))"
        )))
        .bind(lock_key)
        .fetch_one(pool)
        .await
        .expect("try the lock")
    }

    async fn count_held_locks(tx: &mut Transaction<'_, Postgres>) -> i64 {
        sqlx::query_scalar(
            "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid()",
        )
        .fetch_one(&mut **tx)
        .await
        .expect("count the advisory locks held")
    }

    #[sqlx::test(migrations = false)]
    async fn lock_advisory_keys_holds_each_key_in_mode_until_transaction_ends(pool: PgPool) {
        let lock_keys = ["mal:anime:21", "mal:anime:20", "mal:anime:21"].map(str::to_owned);
        for (lock_mode, is_shared_free) in [(LockMode::Shared, true), (LockMode::Exclusive, false)]
        {
            let mut tx = pool.begin().await.expect("begin a transaction");
            lock_advisory_keys(&mut tx, &lock_keys, lock_mode)
                .await
                .expect("lock the keys");

            assert_eq!(count_held_locks(&mut tx).await, 2, "{lock_mode:?}");
            for lock_key in &lock_keys {
                assert!(!is_lock_free(&pool, lock_key, LockMode::Exclusive).await);
                assert_eq!(
                    is_lock_free(&pool, lock_key, LockMode::Shared).await,
                    is_shared_free,
                    "{lock_mode:?}"
                );
            }

            tx.rollback().await.expect("roll back");
            assert!(is_lock_free(&pool, "mal:anime:21", LockMode::Exclusive).await);
        }
    }

    #[sqlx::test(migrations = false)]
    async fn lock_advisory_keys_empty_list_takes_no_lock(pool: PgPool) {
        let mut tx = pool.begin().await.expect("begin a transaction");
        lock_advisory_keys(&mut tx, &[], LockMode::Exclusive)
            .await
            .expect("an empty list locks nothing");
        assert_eq!(count_held_locks(&mut tx).await, 0);
    }
}
