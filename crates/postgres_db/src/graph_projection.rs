//! Bidirectional `graph_edge` projection, recomputed under one advisory lock per work pair.

use std::collections::BTreeSet;

use echora_domain::Provider;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use crate::advisory_locks::{LockMode, lock_advisory_keys};
use crate::anime_relation_type::resolve_pair_relation_types;
use crate::error::Error;

/// Builds the advisory lock key of a work pair, the same whichever work comes first.
fn build_pair_lock_key(first_id: Uuid, second_id: Uuid) -> String {
    let (lower_id, higher_id) = (first_id.min(second_id), first_id.max(second_id));
    format!("anime_pair:{lower_id}:{higher_id}")
}

/// Recomputes bidirectional `graph_edge` rows for the given work pairs.
///
/// Every pair is locked before the first one is read, so of two related works saved together,
/// the second reads the first one's committed relations. A pair is recomputed once, whichever
/// work comes first in it, and a work paired with itself is left out.
///
/// # Errors
///
/// Returns a corrupt-data error when a stored relation names an unknown provider or relation
/// type, or a database error when any query fails.
pub(crate) async fn recompute_anime_pair_graph_edges(
    tx: &mut Transaction<'_, Postgres>,
    affected_pairs: BTreeSet<(Uuid, Uuid)>,
) -> Result<(), Error> {
    let unique_pairs: BTreeSet<(Uuid, Uuid)> = affected_pairs
        .into_iter()
        .filter(|(first_id, second_id)| first_id != second_id)
        .map(|(first_id, second_id)| (first_id.min(second_id), first_id.max(second_id)))
        .collect();
    let lock_keys: Vec<String> = unique_pairs
        .iter()
        .map(|(left_id, right_id)| build_pair_lock_key(*left_id, *right_id))
        .collect();
    lock_advisory_keys(tx, &lock_keys, LockMode::Exclusive).await?;

    for (left_id, right_id) in unique_pairs {
        recompute_single_anime_pair(tx, left_id, right_id).await?;
    }

    Ok(())
}

/// Recomputes the graph edges between two works from both works' relations.
///
/// Each work gets at most one edge towards the other, with the type
/// [`resolve_pair_relation_types`] gives it. A read of either work shows that same type.
///
/// # Errors
///
/// Returns a corrupt-data error for an unknown stored provider or relation type, or a database
/// error when a query fails.
async fn recompute_single_anime_pair(
    tx: &mut Transaction<'_, Postgres>,
    left_id: Uuid,
    right_id: Uuid,
) -> Result<(), Error> {
    // A relation reaches the work that holds its target page as a source page.
    let stored_relations = sqlx::query!(
        r#"SELECT relation.from_anime_id, target.anime_id AS to_anime_id,
                  relation.provider AS "provider: Provider", relation.relation_type
         FROM anime_related_anime relation
         JOIN anime_source target
           ON target.provider = relation.to_page_provider
          AND target.entity_type = 'anime'
          AND target.address = relation.to_page_address
         WHERE (relation.from_anime_id = $1 AND target.anime_id = $2)
            OR (relation.from_anime_id = $2 AND target.anime_id = $1)"#,
        left_id,
        right_id,
    )
    .fetch_all(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("provider of a relation between anime {left_id} and {right_id}"),
        )
    })?;

    let mut left_relations = BTreeSet::new();
    let mut right_relations = BTreeSet::new();
    for relation in stored_relations {
        let work_relations = if relation.from_anime_id == left_id {
            &mut left_relations
        } else {
            &mut right_relations
        };
        work_relations.insert((relation.provider, relation.relation_type));
    }
    let (left_to_right_type, right_to_left_type) =
        resolve_pair_relation_types(&left_relations, &right_relations).map_err(|err| {
            Error::corrupt_data_with_source(
                format!("relation between anime {left_id} and {right_id}"),
                err,
            )
        })?;

    let mut from_ids = Vec::with_capacity(2);
    let mut to_ids = Vec::with_capacity(2);
    let mut edge_types = Vec::with_capacity(2);
    for (from_id, to_id, resolved_type) in [
        (left_id, right_id, left_to_right_type),
        (right_id, left_id, right_to_left_type),
    ] {
        if let Some(edge_type) = resolved_type {
            from_ids.push(from_id);
            to_ids.push(to_id);
            edge_types.push(edge_type);
        }
    }
    // A pair holds at most one edge each way, so a direction no longer wanted is deleted and a
    // wanted one is inserted, or updated in place when only its type changed. The delete never
    // touches a direction the insert writes: a statement's parts run in no set order, so a
    // replaced row deleted and inserted again would collide with the pair key.
    sqlx::query!(
        "WITH wanted AS (
             SELECT * FROM UNNEST($3::uuid[], $4::uuid[], $5::text[]) AS edge(from_id, to_id, edge_type)
         ),
         removed AS (
             DELETE FROM graph_edge stored
             WHERE stored.from_node_type = 'anime'
               AND stored.to_node_type = 'anime'
               AND ((stored.from_id = $1 AND stored.to_id = $2)
                    OR (stored.from_id = $2 AND stored.to_id = $1))
               AND NOT EXISTS (
                   SELECT 1 FROM wanted
                   WHERE wanted.from_id = stored.from_id AND wanted.to_id = stored.to_id
               )
         )
         INSERT INTO graph_edge AS stored (from_id, from_node_type, to_id, to_node_type, edge_type)
         SELECT from_id, 'anime', to_id, 'anime', edge_type FROM wanted
         ON CONFLICT (from_id, to_id) WHERE from_node_type = 'anime' AND to_node_type = 'anime'
         DO UPDATE SET edge_type = excluded.edge_type
         WHERE stored.edge_type IS DISTINCT FROM excluded.edge_type",
        left_id,
        right_id,
        &from_ids,
        &to_ids,
        &edge_types,
    )
    .execute(&mut **tx)
    .await?;

    Ok(())
}

/// Syncs the `ADAPTED_FROM` and `WAS_ADAPTED_TO` edges between `anime_id` and its source materials.
///
/// # Errors
///
/// Returns a database error when the statement fails.
pub(crate) async fn sync_source_material_graph_edges(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    source_material_ids: &[Uuid],
) -> Result<(), Error> {
    let node_links: Vec<(Uuid, &str, &str)> = source_material_ids
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|source_material_id| (source_material_id, "ADAPTED_FROM", "WAS_ADAPTED_TO"))
        .collect();
    sync_anime_node_edges(tx, anime_id, "source_material", &node_links).await
}

/// Syncs the role edges between `anime_id` and its companies, one each way per role.
///
/// # Errors
///
/// Returns a database error when the statement fails.
pub(crate) async fn sync_company_graph_edges(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    company_roles: &[(Uuid, String)],
) -> Result<(), Error> {
    let node_links: Vec<(Uuid, &str, &str)> = company_roles
        .iter()
        .map(|(company_id, role)| (*company_id, role.as_str(), role.as_str()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    sync_anime_node_edges(tx, anime_id, "company", &node_links).await
}

/// Syncs the edges between `anime_id` and its nodes of one type, both ways, in place.
///
/// Each `(node_id, edge_type_from_anime, edge_type_to_anime)` link wants an edge from the work to
/// the node and one back. One statement deletes the work's edges to and from nodes of
/// `node_type` that no link wants and inserts the missing ones, so an unchanged edge keeps its
/// row.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_node_edges(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    node_type: &str,
    node_links: &[(Uuid, &str, &str)],
) -> Result<(), Error> {
    let node_ids: Vec<Uuid> = node_links.iter().map(|(node_id, _, _)| *node_id).collect();
    let edge_types_from_anime: Vec<&str> = node_links
        .iter()
        .map(|(_, edge_type, _)| *edge_type)
        .collect();
    let edge_types_to_anime: Vec<&str> = node_links
        .iter()
        .map(|(_, _, edge_type)| *edge_type)
        .collect();
    sqlx::query!(
        r#"WITH linked AS (
               SELECT * FROM UNNEST($3::uuid[], $4::text[], $5::text[])
                 AS link(node_id, edge_type_from_anime, edge_type_to_anime)
           ),
           wanted AS (
               SELECT $1::uuid AS from_id, 'anime' AS from_node_type, node_id AS to_id,
                      $2::text AS to_node_type, edge_type_from_anime AS edge_type
               FROM linked
               UNION ALL
               SELECT node_id, $2::text, $1::uuid, 'anime', edge_type_to_anime FROM linked
           ),
           removed AS (
               DELETE FROM graph_edge stored
               WHERE ((stored.from_id = $1 AND stored.from_node_type = 'anime'
                       AND stored.to_node_type = $2)
                   OR (stored.to_id = $1 AND stored.to_node_type = 'anime'
                       AND stored.from_node_type = $2))
                 AND NOT EXISTS (
                     SELECT 1 FROM wanted
                     WHERE wanted.from_id = stored.from_id
                       AND wanted.to_id = stored.to_id
                       AND wanted.edge_type = stored.edge_type
                 )
           )
           INSERT INTO graph_edge (from_id, from_node_type, to_id, to_node_type, edge_type)
           SELECT from_id, from_node_type, to_id, to_node_type, edge_type FROM wanted
           ON CONFLICT DO NOTHING"#,
        anime_id,
        node_type,
        &node_ids,
        &edge_types_from_anime as &[&str],
        &edge_types_to_anime as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::advisory_locks::tests::wait_until_lock_is_awaited;
    use sqlx::PgPool;

    #[test]
    fn build_pair_lock_key_is_symmetric() {
        let first_id = Uuid::from_u128(10);
        let second_id = Uuid::from_u128(20);
        assert_eq!(
            build_pair_lock_key(first_id, second_id),
            build_pair_lock_key(second_id, first_id)
        );
        assert_ne!(
            build_pair_lock_key(first_id, second_id),
            build_pair_lock_key(first_id, Uuid::from_u128(30))
        );
    }

    #[sqlx::test]
    async fn recompute_anime_pair_graph_edges_waits_only_for_locks_of_given_pairs(pool: PgPool) {
        let [lower_id, higher_id, unrelated_id] = [10, 20, 30].map(Uuid::from_u128);
        let mut holding_tx = pool.begin().await.unwrap();
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(format!("anime_pair:{lower_id}:{higher_id}"))
            .execute(&mut *holding_tx)
            .await
            .unwrap();

        for (work_pair, is_blocked) in [
            ((lower_id, higher_id), true),
            ((higher_id, lower_id), true),
            ((lower_id, unrelated_id), false),
        ] {
            let mut tx = pool.begin().await.unwrap();
            sqlx::query("SET LOCAL lock_timeout = '200ms'")
                .execute(&mut *tx)
                .await
                .unwrap();
            let outcome =
                recompute_anime_pair_graph_edges(&mut tx, BTreeSet::from([work_pair])).await;
            match outcome {
                Ok(()) => assert!(!is_blocked, "{work_pair:?} must wait for its lock"),
                Err(error) => {
                    assert!(is_blocked, "{work_pair:?}: {error}");
                    assert!(error.to_string().contains("lock timeout"), "{error}");
                }
            }
            tx.rollback().await.unwrap();
        }
        holding_tx.rollback().await.unwrap();
    }

    #[sqlx::test]
    async fn recompute_anime_pair_graph_edges_locks_every_pair_before_reading_first(pool: PgPool) {
        let [anime_id, first_related_id, last_related_id] = [10, 20, 30].map(Uuid::from_u128);
        for id in [anime_id, first_related_id, last_related_id] {
            sqlx::query(
                "INSERT INTO anime (id, title, type, status, rating)
                 VALUES ($1, 'Work', 'TV', 'FINISHED', 'PG-13 - Teens 13 or older')",
            )
            .bind(id)
            .execute(&pool)
            .await
            .unwrap();
        }
        sqlx::query(
            "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', '20')",
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', '20')",
        )
        .bind(first_related_id)
        .execute(&pool)
        .await
        .unwrap();

        let mut holding_tx = pool.begin().await.unwrap();
        lock_advisory_keys(
            &mut holding_tx,
            &[build_pair_lock_key(anime_id, last_related_id)],
            LockMode::Exclusive,
        )
        .await
        .unwrap();
        let waiting_pool = pool.clone();
        let waiting_task = tokio::spawn(async move {
            let mut tx = waiting_pool.begin().await?;
            let pairs = BTreeSet::from([(anime_id, first_related_id), (anime_id, last_related_id)]);
            recompute_anime_pair_graph_edges(&mut tx, pairs).await?;
            tx.commit().await?;
            Ok::<(), Error>(())
        });
        wait_until_lock_is_awaited(&pool).await;

        sqlx::query(
            "INSERT INTO anime_related_anime
                 (from_anime_id, provider, relation_type, to_page_provider, to_page_address)
             VALUES ($1, 'mal', 'SEQUEL', 'mal', '20')",
        )
        .bind(anime_id)
        .execute(&pool)
        .await
        .unwrap();
        holding_tx.rollback().await.unwrap();
        waiting_task.await.unwrap().unwrap();

        let edge_count: i64 = sqlx::query_scalar("SELECT count(*) FROM graph_edge")
            .fetch_one(&pool)
            .await
            .unwrap();
        assert_eq!(
            edge_count, 2,
            "a relation saved during the wait must be read"
        );
    }

    #[sqlx::test]
    async fn graph_projection_recomputes_picked_edge_and_its_inverse(pool: PgPool) {
        let anime_a = Uuid::now_v7();
        let anime_b = Uuid::now_v7();
        let unrelated_anime = Uuid::now_v7();
        for (id, title) in [
            (anime_a, "Work A"),
            (anime_b, "Work B"),
            (unrelated_anime, "Unrelated Work"),
        ] {
            sqlx::query!(
                "INSERT INTO anime (id, title, type, status, rating)
                 VALUES ($1, $2, 'TV', 'FINISHED', 'PG-13 - Teens 13 or older')",
                id,
                title,
            )
            .execute(&pool)
            .await
            .unwrap();
        }

        sqlx::query!(
            "INSERT INTO provider_page (provider, entity_type, address) VALUES ('mal', 'anime', '2')"
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO anime_source (anime_id, provider, entity_type, address)
             VALUES ($1, 'mal', 'anime', '2')",
            anime_b,
        )
        .execute(&pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO anime_related_anime (from_anime_id, provider, relation_type, to_page_provider, to_page_address)
             VALUES ($1, 'mal', 'SEQUEL', 'mal', '2'),
                    ($1, 'anilist', 'ADAPTATION', 'mal', '2')",
            anime_a,
        )
        .execute(&pool)
        .await
        .unwrap();

        let mut pairs = BTreeSet::new();
        pairs.insert((anime_a, anime_a));
        pairs.insert((anime_b, anime_a));
        pairs.insert((anime_a, unrelated_anime));

        let mut tx = pool.begin().await.unwrap();
        recompute_anime_pair_graph_edges(&mut tx, pairs)
            .await
            .unwrap();
        tx.commit().await.unwrap();

        let anime_edges: Vec<(Uuid, Uuid, String)> = sqlx::query!(
            "SELECT from_id, to_id, edge_type
             FROM graph_edge
             WHERE from_node_type = 'anime' AND to_node_type = 'anime'
             ORDER BY edge_type"
        )
        .fetch_all(&pool)
        .await
        .unwrap()
        .into_iter()
        .map(|r| (r.from_id, r.to_id, r.edge_type))
        .collect();
        assert_eq!(
            anime_edges,
            vec![
                (anime_b, anime_a, "PREQUEL".to_owned()),
                (anime_a, anime_b, "SEQUEL".to_owned()),
            ],
            "MAL's SEQUEL wins over AniList's ADAPTATION, so the pair gets one edge each way"
        );

        let source_id = sqlx::query_scalar!(
            "INSERT INTO source_material (title, type) VALUES ('Manga A', 'MANGA') RETURNING id"
        )
        .fetch_one(&pool)
        .await
        .unwrap();

        let mut tx = pool.begin().await.unwrap();
        sync_source_material_graph_edges(&mut tx, anime_a, &[source_id, source_id])
            .await
            .unwrap();
        tx.commit().await.unwrap();

        let sm_edges: Vec<String> = sqlx::query_scalar!(
            "SELECT edge_type
             FROM graph_edge
             WHERE from_node_type IN ('anime', 'source_material')
               AND to_node_type IN ('anime', 'source_material')
               AND (from_node_type = 'source_material' OR to_node_type = 'source_material')
             ORDER BY edge_type"
        )
        .fetch_all(&pool)
        .await
        .unwrap();
        assert_eq!(
            sm_edges,
            vec!["ADAPTED_FROM".to_owned(), "WAS_ADAPTED_TO".to_owned()]
        );

        let company_id =
            sqlx::query_scalar!("INSERT INTO company (name) VALUES ('Studio X') RETURNING id")
                .fetch_one(&pool)
                .await
                .unwrap();

        let mut tx = pool.begin().await.unwrap();
        sync_company_graph_edges(&mut tx, anime_a, &[(company_id, "STUDIO".to_owned())])
            .await
            .unwrap();
        tx.commit().await.unwrap();

        let company_edges = sqlx::query_scalar!(
            "SELECT COUNT(*)
             FROM graph_edge
             WHERE (from_id = $1 AND to_id = $2) OR (from_id = $2 AND to_id = $1)",
            anime_a,
            company_id,
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(company_edges, Some(2));
    }
}
