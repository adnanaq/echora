//! Shared test-only check of lookup texts against their database tables.

/// Asserts that `lookup_table` stores every one of `lookup_texts`.
pub(crate) async fn assert_lookup_values_exist(
    pool: &sqlx::PgPool,
    lookup_table: &str,
    lookup_texts: &[&str],
) {
    for lookup_text in lookup_texts {
        let is_stored: bool = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT EXISTS(SELECT 1 FROM {lookup_table} WHERE value = $1)"
        )))
        .bind(lookup_text)
        .fetch_one(pool)
        .await
        .expect("query the lookup table");
        assert!(is_stored, "{lookup_table} lacks {lookup_text:?}");
    }
}
