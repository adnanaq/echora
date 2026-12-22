//! Batched SQL writers and advisory-locked page-link helpers for episode sync.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use echora_domain::PageKey;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use crate::Error;
use crate::episode::{EpisodeReference, soft_delete_episodes};
use crate::episode_sync::{
    ChangedEpisode, SyncPlan, normalize_list_entries, select_desired_page_keys,
};

/// Locks the pages and episodes the plan writes, then applies its writes.
///
/// The pages are locked before the episodes, the order a page fetch takes them in, so a fetch of
/// a page that moves between episodes and this save cannot wait for each other.
///
/// The result holds the created and restored episode IDs, then the IDs of existing episodes to
/// refresh.
///
/// # Errors
///
/// Returns an invalid-argument error when a page belongs to another work's episode, a unique
/// violation when a new or returning episode takes a number an undeleted episode holds, a
/// version conflict when an episode was deleted or restored after the plan read it, or a
/// database error when a query fails.
pub(crate) async fn apply_episode_sync_plan(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    plan: &SyncPlan<'_>,
    now: DateTime<Utc>,
    traceparent: Option<&str>,
) -> Result<(Vec<Uuid>, Vec<Uuid>), Error> {
    let page_links = collect_batch_page_links(plan);
    lock_linked_pages(tx, &page_links).await?;
    lock_planned_episodes(tx, plan).await?;
    // Numbers are freed before any episode takes one.
    soft_delete_episodes(
        tx,
        anime_id,
        &plan.conflicting_unlisted_ids,
        now,
        traceparent,
    )
    .await?;
    renumber_episodes_batch(tx, &plan.changed_episodes).await?;
    insert_new_episodes_batch(tx, anime_id, &plan.created_episodes).await?;
    restore_deleted_episodes_batch(tx, &plan.restored_episodes).await?;
    bump_changed_episodes_batch(tx, plan).await?;

    link_episode_pages_batch(tx, anime_id, &page_links).await?;
    sync_episode_list_entries_batch(tx, plan).await?;

    let mut created_episode_ids: Vec<Uuid> = plan
        .created_episodes
        .iter()
        .chain(plan.restored_episodes.iter())
        .map(|episode| episode.episode_id)
        .collect();
    created_episode_ids.sort_unstable();
    let updated_episode_ids: Vec<Uuid> = plan
        .changed_episodes
        .iter()
        .filter(|changed| changed.is_refresh_due())
        .map(|changed| changed.episode.episode_id)
        .collect();
    Ok((created_episode_ids, updated_episode_ids))
}

/// Locks the undeleted episodes of `anime_id` that nothing ties to a provider any more.
///
/// An episode qualifies when the work's save does not list it and it has no page links, no
/// list entries and no corrections. The IDs come in ID order, the order every episode lock
/// is taken in.
///
/// # Errors
///
/// Returns a database error when the query fails.
pub(crate) async fn lock_unlisted_episodes(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    listed_episode_ids: &[Uuid],
) -> Result<Vec<Uuid>, Error> {
    let unlisted_episode_ids = sqlx::query_scalar!(
        r#"
        SELECT e.id
        FROM episode e
        WHERE e.anime_id = $1
          AND e.deleted_at IS NULL
          AND e.id <> ALL($2)
          AND NOT EXISTS (SELECT 1 FROM episode_source link WHERE link.episode_id = e.id)
          AND NOT EXISTS (SELECT 1 FROM episode_list_entry entry WHERE entry.episode_id = e.id)
          AND NOT EXISTS (
              SELECT 1 FROM episode_field_correction correction
              WHERE correction.episode_id = e.id
          )
        ORDER BY e.id
        FOR NO KEY UPDATE OF e
        "#,
        anime_id,
        listed_episode_ids,
    )
    .fetch_all(&mut **tx)
    .await?;
    Ok(unlisted_episode_ids)
}

/// Locks every stored episode the plan writes, in ID order, the order all saves lock them in.
///
/// The plan was read without locks, so an episode may have been deleted or restored since.
/// Writing it then would leave page links on a deleted episode.
///
/// # Errors
///
/// Returns a version conflict when an episode's deleted state is not the one the plan read, or
/// a database error when the query fails.
async fn lock_planned_episodes(
    tx: &mut Transaction<'_, Postgres>,
    plan: &SyncPlan<'_>,
) -> Result<(), Error> {
    let restored_ids = plan.restored_episodes.iter().map(|ep| ep.episode_id);
    let is_deleted_by_id: HashMap<Uuid, bool> = plan
        .changed_episodes
        .iter()
        .map(|changed| changed.episode.episode_id)
        .chain(plan.conflicting_unlisted_ids.iter().copied())
        .chain(plan.lost_page_episode_ids.iter().copied())
        .map(|episode_id| (episode_id, false))
        .chain(restored_ids.map(|episode_id| (episode_id, true)))
        .collect();
    if is_deleted_by_id.is_empty() {
        return Ok(());
    }
    let episode_ids: Vec<Uuid> = is_deleted_by_id.keys().copied().collect();

    let locked_rows = sqlx::query!(
        r#"
        SELECT id, deleted_at IS NOT NULL AS "is_deleted!"
        FROM episode
        WHERE id = ANY($1)
        ORDER BY id
        FOR UPDATE
        "#,
        &episode_ids,
    )
    .fetch_all(&mut **tx)
    .await?;
    for row in locked_rows {
        if is_deleted_by_id.get(&row.id) != Some(&row.is_deleted) {
            let change = if row.is_deleted {
                "deleted"
            } else {
                "restored"
            };
            return Err(Error::version_conflict(format!(
                "episode {} was {change} while its work was being saved",
                row.id
            )));
        }
    }
    Ok(())
}

/// Gives renumbered episodes the numbers their work lists them under.
///
/// The unique index on numbers is checked row by row, so episodes that swap or shift numbers
/// would collide halfway. The index leaves out deleted episodes, so the first statement takes
/// the episodes out of it and the second puts them back with their new numbers. No other
/// transaction sees the state between the two.
///
/// # Errors
///
/// Returns a unique violation when an undeleted episode keeps one of the numbers, or a
/// database error when a query fails.
async fn renumber_episodes_batch(
    tx: &mut Transaction<'_, Postgres>,
    changed_episodes: &[ChangedEpisode<'_>],
) -> Result<(), Error> {
    let (episode_ids, episode_numbers): (Vec<Uuid>, Vec<i32>) = changed_episodes
        .iter()
        .filter(|changed| changed.is_renumbered)
        .map(|changed| (changed.episode.episode_id, changed.episode.episode_number))
        .unzip();
    if episode_ids.is_empty() {
        return Ok(());
    }

    sqlx::query!(
        "UPDATE episode SET deleted_at = now() WHERE id = ANY($1)",
        &episode_ids,
    )
    .execute(&mut **tx)
    .await?;
    sqlx::query!(
        r#"
        UPDATE episode
        SET deleted_at = NULL,
            episode_number = renumbered.episode_number
        FROM UNNEST($1::uuid[], $2::int4[]) AS renumbered(episode_id, episode_number)
        WHERE episode.id = renumbered.episode_id
        "#,
        &episode_ids,
        &episode_numbers,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Inserts all newly listed episodes of `anime_id` in one batched statement.
async fn insert_new_episodes_batch(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    new_episodes: &[&EpisodeReference],
) -> Result<(), Error> {
    if new_episodes.is_empty() {
        return Ok(());
    }
    let episode_ids: Vec<Uuid> = new_episodes.iter().map(|ep| ep.episode_id).collect();
    let episode_numbers: Vec<i32> = new_episodes.iter().map(|ep| ep.episode_number).collect();
    let titles: Vec<Option<String>> = new_episodes
        .iter()
        .map(|ep| (!ep.title.trim().is_empty()).then(|| ep.title.clone()))
        .collect();

    sqlx::query!(
        r#"
        INSERT INTO episode (id, anime_id, episode_number, title)
        SELECT episode_id, $1, episode_number, title
        FROM UNNEST($2::uuid[], $3::int4[], $4::text[])
            AS new_episode(episode_id, episode_number, title)
        "#,
        anime_id,
        &episode_ids,
        &episode_numbers,
        &titles as &[Option<String>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Brings back soft-deleted episodes in one batched update, clearing merge state as if new.
async fn restore_deleted_episodes_batch(
    tx: &mut Transaction<'_, Postgres>,
    restored_episodes: &[&EpisodeReference],
) -> Result<(), Error> {
    if restored_episodes.is_empty() {
        return Ok(());
    }
    let episode_ids: Vec<Uuid> = restored_episodes.iter().map(|ep| ep.episode_id).collect();

    sqlx::query!(
        r#"
        UPDATE episode
        SET deleted_at = NULL,
            version = version + 1,
            merged_at = NULL,
            merged_record_hash = NULL,
            merge_version = NULL,
            merge_requested_at = now(),
            next_refresh_at = NULL,
            updated_at = now()
        WHERE id = ANY($1)
        "#,
        &episode_ids,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Raises versions and schedules merges for changed episodes and those that lost a page.
async fn bump_changed_episodes_batch(
    tx: &mut Transaction<'_, Postgres>,
    plan: &SyncPlan<'_>,
) -> Result<(), Error> {
    let (episode_ids, refresh_due_flags): (Vec<Uuid>, Vec<bool>) = plan
        .changed_episodes
        .iter()
        .map(|changed| (changed.episode.episode_id, changed.is_refresh_due()))
        .chain(
            plan.lost_page_episode_ids
                .iter()
                .map(|&episode_id| (episode_id, false)),
        )
        .unzip();
    if episode_ids.is_empty() {
        return Ok(());
    }

    sqlx::query!(
        r#"
        UPDATE episode
        SET version = episode.version + 1,
            merge_requested_at = COALESCE(episode.merge_requested_at, now()),
            next_refresh_at = CASE
                WHEN changed.is_refresh_due THEN NULL
                ELSE episode.next_refresh_at
            END,
            updated_at = now()
        FROM UNNEST($1::uuid[], $2::bool[]) AS changed(episode_id, is_refresh_due)
        WHERE episode.id = changed.episode_id
        "#,
        &episode_ids,
        &refresh_due_flags,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Gathers all `(episode_id, page_key)` links that need to be written across the plan.
fn collect_batch_page_links(plan: &SyncPlan<'_>) -> Vec<(Uuid, PageKey)> {
    let mut links = Vec::new();
    for episode in plan
        .created_episodes
        .iter()
        .chain(plan.restored_episodes.iter())
    {
        for page_key in select_desired_page_keys(&episode.page_sources).into_values() {
            links.push((episode.episode_id, page_key));
        }
    }
    for changed in &plan.changed_episodes {
        for page_key in &changed.new_page_keys {
            links.push((changed.episode.episode_id, page_key.clone()));
        }
    }
    links.sort_by(|left, right| {
        (
            left.1.provider().as_str(),
            left.1.address().as_str(),
            left.0,
        )
            .cmp(&(
                right.1.provider().as_str(),
                right.1.address().as_str(),
                right.0,
            ))
    });
    links.dedup();
    links
}

/// Links new episode pages, taking them from the work's other episodes when they hold them.
///
/// The caller holds the pages' locks from [`lock_linked_pages`].
///
/// # Errors
///
/// Returns an invalid-argument error when a page belongs to another work's episode, or a
/// database error when a query fails.
async fn link_episode_pages_batch(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    links: &[(Uuid, PageKey)],
) -> Result<(), Error> {
    if links.is_empty() {
        return Ok(());
    }
    let providers: Vec<&str> = links
        .iter()
        .map(|(_, key)| key.provider().as_str())
        .collect();
    let addresses: Vec<&str> = links
        .iter()
        .map(|(_, key)| key.address().as_str())
        .collect();
    let episode_ids: Vec<Uuid> = links.iter().map(|(episode_id, _)| *episode_id).collect();

    release_reassigned_pages(tx, anime_id, &providers, &addresses).await?;
    verify_batch_page_ownership(tx, links, &providers, &addresses).await?;
    upsert_episode_page_links(tx, &episode_ids, &providers, &addresses).await
}

/// Locks the episode pages in `links` for this transaction, in sorted `COLLATE "C"` order.
///
/// # Errors
///
/// Returns a database error when the lock query fails.
async fn lock_linked_pages(
    tx: &mut Transaction<'_, Postgres>,
    links: &[(Uuid, PageKey)],
) -> Result<(), Error> {
    if links.is_empty() {
        return Ok(());
    }
    let (providers, addresses): (Vec<&str>, Vec<&str>) = links
        .iter()
        .map(|(_, key)| (key.provider().as_str(), key.address().as_str()))
        .unzip();
    sqlx::query!(
        r#"
        SELECT pg_advisory_xact_lock(hashtextextended(page_key.provider || ':episode:' || page_key.address, 0))
        FROM (
            SELECT provider, address
            FROM UNNEST($1::text[], $2::text[]) AS raw_key(provider, address)
            ORDER BY provider COLLATE "C", address COLLATE "C"
        ) AS page_key
        "#,
        &providers as &[&str],
        &addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Replaces each episode's page links for the updated providers and ensures `provider_page` rows.
///
/// Only missing page rows are inserted, in key order. The save already holds episode rows here,
/// and `ON CONFLICT DO NOTHING` alone would wait for a stored page an episode's save is changing,
/// while that save waits for its episode row.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn upsert_episode_page_links(
    tx: &mut Transaction<'_, Postgres>,
    episode_ids: &[Uuid],
    providers: &[&str],
    addresses: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        DELETE FROM episode_source link
        USING UNNEST($1::uuid[], $2::text[]) AS target(episode_id, provider)
        WHERE link.episode_id = target.episode_id AND link.provider = target.provider
        "#,
        episode_ids,
        providers as &[&str],
    )
    .execute(&mut **tx)
    .await?;

    sqlx::query!(
        r#"
        INSERT INTO provider_page (provider, entity_type, address)
        SELECT DISTINCT page_key.provider, 'episode', page_key.address
        FROM UNNEST($1::text[], $2::text[]) AS page_key(provider, address)
        WHERE NOT EXISTS (
            SELECT 1 FROM provider_page stored_page
            WHERE stored_page.provider = page_key.provider
              AND stored_page.entity_type = 'episode'
              AND stored_page.address = page_key.address
        )
        ORDER BY page_key.provider, page_key.address
        ON CONFLICT (provider, entity_type, address) DO NOTHING
        "#,
        providers as &[&str],
        addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;

    sqlx::query!(
        r#"
        INSERT INTO episode_source (episode_id, provider, entity_type, address)
        SELECT link.episode_id, link.provider, 'episode', link.address
        FROM UNNEST($1::uuid[], $2::text[], $3::text[]) AS link(episode_id, provider, address)
        "#,
        episode_ids,
        providers as &[&str],
        addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Unlinks the given pages from the episodes of `anime_id` that hold them.
///
/// Every page in the batch is about to be linked to the episode that lists it now. Releasing
/// them all first lets pages shift along a work's episodes. Pages of other works stay.
///
/// # Errors
///
/// Returns a database error when the query fails.
async fn release_reassigned_pages(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    providers: &[&str],
    addresses: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        DELETE FROM episode_source link
        USING UNNEST($2::text[], $3::text[]) AS target(provider, address), episode owner
        WHERE link.provider = target.provider
          AND link.entity_type = 'episode'
          AND link.address = target.address
          AND owner.id = link.episode_id
          AND owner.anime_id = $1
        "#,
        anime_id,
        providers as &[&str],
        addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Checks stored `episode_source` owners for all pages in the batch and rejects foreign owners.
async fn verify_batch_page_ownership(
    tx: &mut Transaction<'_, Postgres>,
    links: &[(Uuid, PageKey)],
    providers: &[&str],
    addresses: &[&str],
) -> Result<(), Error> {
    let desired_owners: HashMap<(&str, &str), Uuid> = links
        .iter()
        .map(|(episode_id, key)| {
            (
                (key.provider().as_str(), key.address().as_str()),
                *episode_id,
            )
        })
        .collect();

    let existing_owners = sqlx::query!(
        r#"
        SELECT link.provider, link.address, link.episode_id
        FROM episode_source link
        JOIN UNNEST($1::text[], $2::text[]) AS target(provider, address)
          ON link.provider = target.provider
         AND link.entity_type = 'episode'
         AND link.address = target.address
        ORDER BY link.provider COLLATE "C", link.address COLLATE "C"
        FOR UPDATE OF link
        "#,
        providers as &[&str],
        addresses as &[&str],
    )
    .fetch_all(&mut **tx)
    .await?;

    for row in existing_owners {
        if let Some(&desired_episode_id) =
            desired_owners.get(&(row.provider.as_str(), row.address.as_str()))
            && row.episode_id != desired_episode_id
        {
            return Err(Error::invalid_argument(format!(
                "episode page {}:episode:{} already belongs to episode {} and cannot be linked to episode {desired_episode_id}",
                row.provider, row.address, row.episode_id
            )));
        }
    }
    Ok(())
}

/// Syncs the list entries of created, restored and changed episodes in one statement.
///
/// Entries are keyed by episode and provider. The statement deletes only the entries the merge
/// no longer lists, inserts new ones and updates only entries whose values differ, so an
/// unchanged entry keeps its row.
async fn sync_episode_list_entries_batch(
    tx: &mut Transaction<'_, Postgres>,
    plan: &SyncPlan<'_>,
) -> Result<(), Error> {
    let episodes_to_sync: Vec<&EpisodeReference> = plan
        .created_episodes
        .iter()
        .copied()
        .chain(plan.restored_episodes.iter().copied())
        .chain(
            plan.changed_episodes
                .iter()
                .filter(|changed| changed.entries_changed)
                .map(|changed| changed.episode),
        )
        .collect();
    if episodes_to_sync.is_empty() {
        return Ok(());
    }
    let synced_episode_ids: Vec<Uuid> = episodes_to_sync
        .iter()
        .map(|episode| episode.episode_id)
        .collect();
    let mut list_entry_columns = ListEntryBatchColumns::default();
    for episode in episodes_to_sync {
        for entry in normalize_list_entries(&episode.list_entries) {
            list_entry_columns.push_list_entry(episode.episode_id, entry);
        }
    }

    sqlx::query!(
        r#"
        WITH listed AS (
            SELECT *
            FROM UNNEST(
                $1::uuid[],
                $2::text[],
                $3::text[],
                $4::timestamptz[],
                $5::int4[],
                $6::bool[],
                $7::bool[]
            ) AS entry(
                episode_id, provider, title, aired_at, duration_seconds, is_filler, is_recap
            )
        ),
        removed AS (
            DELETE FROM episode_list_entry stored
            WHERE stored.episode_id = ANY($8)
              AND NOT EXISTS (
                  SELECT 1
                  FROM listed
                  WHERE listed.episode_id = stored.episode_id
                    AND listed.provider = stored.provider
              )
        )
        INSERT INTO episode_list_entry (
            episode_id, provider, title, aired_at, duration_seconds, is_filler, is_recap
        )
        SELECT episode_id, provider, title, aired_at, duration_seconds, is_filler, is_recap
        FROM listed
        ON CONFLICT (episode_id, provider) DO UPDATE
        SET title = EXCLUDED.title,
            aired_at = EXCLUDED.aired_at,
            duration_seconds = EXCLUDED.duration_seconds,
            is_filler = EXCLUDED.is_filler,
            is_recap = EXCLUDED.is_recap
        WHERE (
            episode_list_entry.title,
            episode_list_entry.aired_at,
            episode_list_entry.duration_seconds,
            episode_list_entry.is_filler,
            episode_list_entry.is_recap
        ) IS DISTINCT FROM (
            EXCLUDED.title,
            EXCLUDED.aired_at,
            EXCLUDED.duration_seconds,
            EXCLUDED.is_filler,
            EXCLUDED.is_recap
        )
        "#,
        &list_entry_columns.episode_ids,
        &list_entry_columns.providers,
        &list_entry_columns.titles as &[Option<String>],
        &list_entry_columns.aired_ats as &[Option<DateTime<Utc>>],
        &list_entry_columns.durations as &[Option<i32>],
        &list_entry_columns.fillers as &[Option<bool>],
        &list_entry_columns.recaps as &[Option<bool>],
        &synced_episode_ids,
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Column buffers for a batched `episode_list_entry` sync.
#[derive(Default)]
struct ListEntryBatchColumns {
    episode_ids: Vec<Uuid>,
    providers: Vec<String>,
    titles: Vec<Option<String>>,
    aired_ats: Vec<Option<DateTime<Utc>>>,
    durations: Vec<Option<i32>>,
    fillers: Vec<Option<bool>>,
    recaps: Vec<Option<bool>>,
}

impl ListEntryBatchColumns {
    fn push_list_entry(&mut self, episode_id: Uuid, entry: crate::episode::EpisodeListEntry) {
        self.episode_ids.push(episode_id);
        self.providers.push(entry.provider.as_str().to_owned());
        self.titles.push(entry.title);
        self.aired_ats.push(entry.aired_at);
        self.durations.push(entry.duration_seconds);
        self.fillers.push(entry.is_filler);
        self.recaps.push(entry.is_recap);
    }
}
