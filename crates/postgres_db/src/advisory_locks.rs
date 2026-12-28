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
pub(crate) mod tests {
    use std::time::Duration;

    use sqlx::PgPool;

    use super::*;

    /// Waits until a transaction in this test's database is blocked on an advisory lock.
    pub(crate) async fn wait_until_lock_is_awaited(pool: &PgPool) {
        for _ in 0..500 {
            let is_awaited: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                     SELECT 1 FROM pg_locks
                     WHERE locktype = 'advisory' AND NOT granted
                       AND database = (SELECT oid FROM pg_database
                                       WHERE datname = current_database())
                 )",
            )
            .fetch_one(pool)
            .await
            .expect("read the awaited locks");
            if is_awaited {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("no transaction waited for an advisory lock");
    }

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

    #[sqlx::test(migrations = false)]
    async fn lock_advisory_keys_locks_in_ascending_hash_order(pool: PgPool) {
        let keys_by_hash: Vec<String> = sqlx::query_scalar(
            "SELECT lock_key FROM UNNEST(ARRAY['mal:anime:20', 'mal:anime:21']) AS lock_key
             ORDER BY hashtextextended(lock_key, 0)",
        )
        .fetch_all(&pool)
        .await
        .expect("sort the keys by hash");
        let [lower_key, higher_key] = <[String; 2]>::try_from(keys_by_hash).expect("two keys");

        let mut holding_tx = pool.begin().await.expect("begin a transaction");
        lock_advisory_keys(
            &mut holding_tx,
            std::slice::from_ref(&lower_key),
            LockMode::Exclusive,
        )
        .await
        .expect("lock the lower key");

        let waiting_pool = pool.clone();
        let descending_keys = [higher_key.clone(), lower_key];
        let waiting_task = tokio::spawn(async move {
            let mut tx = waiting_pool.begin().await?;
            lock_advisory_keys(&mut tx, &descending_keys, LockMode::Exclusive).await?;
            tx.rollback().await?;
            Ok::<(), Error>(())
        });
        wait_until_lock_is_awaited(&pool).await;
        assert!(is_lock_free(&pool, &higher_key, LockMode::Exclusive).await);

        holding_tx.rollback().await.expect("roll back");
        waiting_task
            .await
            .expect("join the waiting task")
            .expect("lock both keys");
    }
}
