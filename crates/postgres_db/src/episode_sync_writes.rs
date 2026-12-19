//! Batched SQL writers and advisory-locked page-link helpers for episode sync.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use echora_domain::PageKey;
use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use crate::Error;
use crate::episode::EpisodeReference;
use crate::episode_sync::{
    ChangedEpisode, SyncPlan, normalize_list_entries, select_desired_page_keys,
};

/// Locks only restored and changed episodes and applies batched episode, page, and entry writes.
pub(crate) async fn apply_episode_sync_plan(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    plan: &SyncPlan<'_>,
) -> Result<(Vec<Uuid>, Vec<Uuid>), Error> {
    let mut ids_to_lock: Vec<Uuid> = plan
        .restored_episodes
        .iter()
        .map(|episode| episode.episode_id)
        .chain(
            plan.changed_episodes
                .iter()
                .map(|changed| changed.episode.episode_id),
        )
        .collect();
    if !ids_to_lock.is_empty() {
        ids_to_lock.sort_unstable();
        ids_to_lock.dedup();
        lock_episodes_for_update(tx, &ids_to_lock).await?;
    }

    insert_new_episodes_batch(tx, anime_id, &plan.created_episodes).await?;
    restore_deleted_episodes_batch(tx, &plan.restored_episodes).await?;
    bump_changed_episodes_batch(tx, &plan.changed_episodes).await?;

    let page_links = collect_batch_page_links(plan);
    link_episode_pages_batch(tx, &page_links).await?;
    replace_episode_list_entries_batch(tx, plan).await?;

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
        .filter(|changed| changed.entries_changed)
        .map(|changed| changed.episode.episode_id)
        .collect();
    Ok((created_episode_ids, updated_episode_ids))
}

/// Locks the undeleted episodes of `anime_id` that nothing ties to a provider any more.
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

/// Locks the given episode IDs in sorted ID order to serialize with concurrent episode saves.
async fn lock_episodes_for_update(
    tx: &mut Transaction<'_, Postgres>,
    episode_ids: &[Uuid],
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        SELECT id
        FROM episode
        WHERE id = ANY($1)
        ORDER BY id
        FOR UPDATE
        "#,
        episode_ids,
    )
    .fetch_all(&mut **tx)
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

/// Raises versions and schedules merges for changed undeleted episodes in one batched update.
async fn bump_changed_episodes_batch(
    tx: &mut Transaction<'_, Postgres>,
    changed_episodes: &[ChangedEpisode<'_>],
) -> Result<(), Error> {
    if changed_episodes.is_empty() {
        return Ok(());
    }
    let episode_ids: Vec<Uuid> = changed_episodes
        .iter()
        .map(|changed| changed.episode.episode_id)
        .collect();
    let entries_changed_flags: Vec<bool> = changed_episodes
        .iter()
        .map(|changed| changed.entries_changed)
        .collect();

    sqlx::query!(
        r#"
        UPDATE episode
        SET version = episode.version + 1,
            merge_requested_at = COALESCE(episode.merge_requested_at, now()),
            next_refresh_at = CASE
                WHEN changed.entries_changed THEN NULL
                ELSE episode.next_refresh_at
            END,
            updated_at = now()
        FROM UNNEST($1::uuid[], $2::bool[]) AS changed(episode_id, entries_changed)
        WHERE episode.id = changed.episode_id
        "#,
        &episode_ids,
        &entries_changed_flags,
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

/// Validates ownership, acquires sorted advisory locks, and links new episode pages in batches.
async fn link_episode_pages_batch(
    tx: &mut Transaction<'_, Postgres>,
    links: &[(Uuid, PageKey)],
) -> Result<(), Error> {
    if links.is_empty() {
        return Ok(());
    }
    check_intra_batch_page_conflicts(links)?;
    let providers: Vec<&str> = links
        .iter()
        .map(|(_, key)| key.provider().as_str())
        .collect();
    let addresses: Vec<&str> = links
        .iter()
        .map(|(_, key)| key.address().as_str())
        .collect();
    let episode_ids: Vec<Uuid> = links.iter().map(|(episode_id, _)| *episode_id).collect();

    acquire_page_advisory_locks(tx, &providers, &addresses).await?;
    verify_batch_page_ownership(tx, links, &providers, &addresses).await?;
    upsert_episode_page_links(tx, &episode_ids, &providers, &addresses).await
}

/// Acquires transaction-scoped advisory locks on episode page keys in sorted `COLLATE "C"` order.
async fn acquire_page_advisory_locks(
    tx: &mut Transaction<'_, Postgres>,
    providers: &[&str],
    addresses: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        r#"
        SELECT pg_advisory_xact_lock(hashtextextended(page_key.provider || ':episode:' || page_key.address, 0))
        FROM (
            SELECT provider, address
            FROM UNNEST($1::text[], $2::text[]) AS raw_key(provider, address)
            ORDER BY provider COLLATE "C", address COLLATE "C"
        ) AS page_key
        "#,
        providers as &[&str],
        addresses as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Replaces each episode's page links for the updated providers and ensures `provider_page` rows.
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

/// Rejects any page key claimed by two distinct episodes within the same batch.
fn check_intra_batch_page_conflicts(sorted_links: &[(Uuid, PageKey)]) -> Result<(), Error> {
    for pair in sorted_links.windows(2) {
        if pair[0].1 == pair[1].1 && pair[0].0 != pair[1].0 {
            return Err(Error::invalid_argument(format!(
                "episode page {}:episode:{} cannot be linked to both episode {} and episode {} in the same save",
                pair[0].1.provider(),
                pair[0].1.address(),
                pair[0].0,
                pair[1].0
            )));
        }
    }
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

/// Clears old list entries for restored/changed episodes and inserts updated entries in batches.
async fn replace_episode_list_entries_batch(
    tx: &mut Transaction<'_, Postgres>,
    plan: &SyncPlan<'_>,
) -> Result<(), Error> {
    let ids_to_clear: Vec<Uuid> = plan
        .restored_episodes
        .iter()
        .map(|ep| ep.episode_id)
        .chain(
            plan.changed_episodes
                .iter()
                .filter(|changed| changed.entries_changed)
                .map(|changed| changed.episode.episode_id),
        )
        .collect();
    if !ids_to_clear.is_empty() {
        sqlx::query!(
            "DELETE FROM episode_list_entry WHERE episode_id = ANY($1)",
            &ids_to_clear,
        )
        .execute(&mut **tx)
        .await?;
    }

    let episodes_to_insert = plan
        .created_episodes
        .iter()
        .copied()
        .chain(plan.restored_episodes.iter().copied())
        .chain(
            plan.changed_episodes
                .iter()
                .filter(|changed| changed.entries_changed)
                .map(|changed| changed.episode),
        );
    insert_episode_list_entries_batch(tx, episodes_to_insert).await
}

/// Column buffers for a batched `episode_list_entry` insert.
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

/// Inserts normalized list entries for all given episodes in one batched statement.
async fn insert_episode_list_entries_batch<'a>(
    tx: &mut Transaction<'_, Postgres>,
    episodes: impl Iterator<Item = &'a EpisodeReference>,
) -> Result<(), Error> {
    let mut list_entry_columns = ListEntryBatchColumns::default();
    for episode in episodes {
        for entry in normalize_list_entries(&episode.list_entries) {
            list_entry_columns.push_list_entry(episode.episode_id, entry);
        }
    }
    if list_entry_columns.episode_ids.is_empty() {
        return Ok(());
    }

    sqlx::query!(
        r#"
        INSERT INTO episode_list_entry (
            episode_id, provider, title, aired_at, duration_seconds, is_filler, is_recap
        )
        SELECT episode_id, provider, title, aired_at, duration_seconds, is_filler, is_recap
        FROM UNNEST(
            $1::uuid[],
            $2::text[],
            $3::text[],
            $4::timestamptz[],
            $5::int4[],
            $6::bool[],
            $7::bool[]
        ) AS entry(episode_id, provider, title, aired_at, duration_seconds, is_filler, is_recap)
        "#,
        &list_entry_columns.episode_ids,
        &list_entry_columns.providers,
        &list_entry_columns.titles as &[Option<String>],
        &list_entry_columns.aired_ats as &[Option<DateTime<Utc>>],
        &list_entry_columns.durations as &[Option<i32>],
        &list_entry_columns.fillers as &[Option<bool>],
        &list_entry_columns.recaps as &[Option<bool>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}
