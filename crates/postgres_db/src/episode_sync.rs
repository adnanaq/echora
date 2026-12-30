//! Bulk-diff episode synchronization and known-episode loading for work saves.
//!
//! When a work saves its episode list, [`sync_anime_episodes`] reads the work's stored episode
//! rows, page links and list entries in three unlocked bulk queries (serialized by the parent
//! `anime` `FOR NO KEY UPDATE` lock), diffs them in Rust, and locks and writes only the new,
//! restored or changed episodes in batched statements. Unchanged episodes take zero row locks
//! and zero advisory locks.

use std::collections::{BTreeMap, HashMap, HashSet};

use chrono::{DateTime, Timelike as _, Utc};
use echora_domain::{EntityType, KeyError, PageKey, Provider};
use sqlx::{Postgres, Transaction};
use url::Url;
use uuid::Uuid;

use crate::episode::{EpisodeListEntry, EpisodeReference, soft_delete_episodes};
use crate::episode_sync_writes::{apply_episode_sync_plan, lock_unlisted_episodes};
use crate::error::ErrorKind;
use crate::outbox::EventEncoder;
use crate::{Error, PageSource};

/// The episodes a work's save created and the existing ones whose list entries changed.
#[derive(Debug)]
pub(crate) struct SyncAnimeEpisodesOutcome {
    /// Episodes the save created or brought back, to refresh next.
    pub created_episode_ids: Vec<Uuid>,
    /// Existing episodes whose list entries changed.
    pub updated_episode_ids: Vec<Uuid>,
}

/// Stored metadata of an episode row relevant to work-save diffing.
struct ExistingEpisodeMetadata {
    anime_id: Uuid,
    episode_number: i32,
    is_deleted: bool,
}

/// One existing undeleted episode whose number, page links or list entries changed.
pub(crate) struct ChangedEpisode<'a> {
    pub episode: &'a EpisodeReference,
    pub new_page_keys: Vec<PageKey>,
    pub entries_changed: bool,
    pub is_renumbered: bool,
}

impl ChangedEpisode<'_> {
    /// Returns whether the change reaches the episode's own merged record.
    pub(crate) fn is_refresh_due(&self) -> bool {
        self.entries_changed || self.is_renumbered
    }
}

/// Partition of a work's incoming episodes into created, restored, and changed subsets.
pub(crate) struct SyncPlan<'a> {
    pub created_episodes: Vec<&'a EpisodeReference>,
    pub restored_episodes: Vec<&'a EpisodeReference>,
    pub changed_episodes: Vec<ChangedEpisode<'a>>,
    /// Unlisted episodes whose number a renumbered episode takes.
    pub conflicting_unlisted_ids: Vec<Uuid>,
    /// Otherwise unchanged episodes that lose a page to another episode of the work.
    pub lost_page_episode_ids: Vec<Uuid>,
}

/// Checks the episodes a work save lists before any write.
///
/// # Errors
///
/// Returns an invalid-argument error for a negative episode number, a page key that is
/// not an episode page, or a negative list entry duration.
pub(crate) fn validate_anime_episode_references(
    episodes: &[EpisodeReference],
) -> Result<(), Error> {
    for episode in episodes {
        if episode.episode_number < 0 {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "episode {} has negative episode_number {}",
                episode.episode_id, episode.episode_number
            ))));
        }
        for page_source in &episode.page_sources {
            if page_source.page_key.entity_type() != EntityType::Episode {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "episode {} page_source {} must have EntityType::Episode, got {}",
                    episode.episode_id,
                    page_source.page_key,
                    page_source.page_key.entity_type()
                ))));
            }
        }
        for entry in &episode.list_entries {
            if let Some(seconds) = entry.duration_seconds
                && seconds < 0
            {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "episode {} list entry from {} has negative duration_seconds {seconds}",
                    episode.episode_id, entry.provider
                ))));
            }
        }
    }
    Ok(())
}

/// Brings a work's stored episodes in line with the episodes its merge lists.
///
/// - A new episode gets its row, page links and list entries, with `merged_at` empty.
/// - A soft-deleted episode of the work comes back under its ID, as if new: `merged_at` is
///   empty, so its next merge writes `episode.created` again.
/// - An existing episode whose number, page links or list entries changed gets a new version
///   and a merge request. The merge keeps an episode's ID with its pages, so a provider that
///   adds or drops an episode at the front changes the numbers of the ones behind it.
/// - An existing episode whose number or list entries changed is also made due at once, since
///   the sweep skips episodes of finished works.
/// - A page moves to the episode of the work that lists it now.
/// - An unlisted episode whose number a renumbered episode takes is soft-deleted. It keeps its
///   corrections, and comes back with them when its number is listed again. An unlisted episode
///   whose number nobody takes stays, since a provider page that could not be read lists nothing.
/// - An unlisted episode with no page links, no list entries and no corrections is
///   soft-deleted. This happens after a source page moved to another work and took its episode
///   pages along.
///
/// Reads existing episode rows, page links, and list entries in three unlocked bulk queries
/// (relying on the parent `anime` `FOR NO KEY UPDATE` lock), diffs in memory, and locks and
/// writes only the new, restored, or changed episodes via batched statements.
///
/// # Errors
///
/// Returns an invalid-argument error when an episode belongs to another work, two listed
/// episodes name the same page or a page belongs to another work's episode, a unique violation
/// when a new or returning episode takes a number an undeleted episode holds, a version
/// conflict when an episode was deleted or restored after it was read, or a database error when
/// a query fails.
pub(crate) async fn sync_anime_episodes(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    episodes: &[EpisodeReference],
    now: DateTime<Utc>,
    traceparent: Option<&str>,
    event_encoder: &impl EventEncoder,
) -> Result<SyncAnimeEpisodesOutcome, Error> {
    let mut created_episode_ids = Vec::new();
    let mut updated_episode_ids = Vec::new();

    if !episodes.is_empty() {
        let mut sorted_episodes: Vec<&EpisodeReference> = episodes.iter().collect();
        sorted_episodes.sort_by_key(|episode| episode.episode_id);
        let plan = build_episode_sync_plan(tx, anime_id, &sorted_episodes).await?;

        let (created_ids, updated_ids) =
            apply_episode_sync_plan(tx, anime_id, &plan, now, traceparent, event_encoder).await?;
        created_episode_ids = created_ids;
        updated_episode_ids = updated_ids;
    }

    let listed_episode_ids: Vec<Uuid> = episodes.iter().map(|episode| episode.episode_id).collect();
    let unlisted_episode_ids = lock_unlisted_episodes(tx, anime_id, &listed_episode_ids).await?;
    soft_delete_episodes(
        tx,
        anime_id,
        &unlisted_episode_ids,
        now,
        traceparent,
        event_encoder,
    )
    .await?;

    Ok(SyncAnimeEpisodesOutcome {
        created_episode_ids,
        updated_episode_ids,
    })
}

/// Frees the episode pages and list entries works held through source pages they lost.
///
/// A work holds at most one source page per provider, and its episodes get that provider's
/// episode pages and list entries only from that page. When the page leaves the work, those
/// rows go with it, so the work gaining the page can link the episode pages to its own
/// episodes. Each episode that lost a row gets a new version, so a merge that loaded it
/// before fails its version check. An episode that keeps pages, list entries or corrections
/// is also marked for a merge. One left with nothing is not: the losing work's next save
/// deletes it, and a refresh started for it would only find it gone. The statement's
/// subqueries read the rows as they were before its deletes, so they skip the lost
/// providers' rows themselves.
///
/// # Errors
///
/// Returns a database error when the query fails.
pub(crate) async fn release_lost_source_episodes(
    tx: &mut Transaction<'_, Postgres>,
    lost_sources: &[(Uuid, Provider)],
) -> Result<(), Error> {
    if lost_sources.is_empty() {
        return Ok(());
    }
    let (anime_ids, provider_names): (Vec<Uuid>, Vec<&str>) = lost_sources
        .iter()
        .map(|&(anime_id, provider)| (anime_id, provider.as_str()))
        .unzip();
    sqlx::query!(
        r#"
        WITH lost AS (
            SELECT anime_id, provider
            FROM UNNEST($1::uuid[], $2::text[]) AS lost(anime_id, provider)
        ),
        released_pages AS (
            DELETE FROM episode_source link
            USING episode e, lost
            WHERE link.episode_id = e.id
              AND e.anime_id = lost.anime_id
              AND link.provider = lost.provider
            RETURNING link.episode_id
        ),
        released_entries AS (
            DELETE FROM episode_list_entry entry
            USING episode e, lost
            WHERE entry.episode_id = e.id
              AND e.anime_id = lost.anime_id
              AND entry.provider = lost.provider
            RETURNING entry.episode_id
        )
        UPDATE episode e
        SET version = e.version + 1,
            merge_requested_at = CASE
                WHEN EXISTS (
                    SELECT 1 FROM episode_source kept
                    WHERE kept.episode_id = e.id
                      AND NOT EXISTS (
                          SELECT 1 FROM lost
                          WHERE lost.anime_id = e.anime_id AND lost.provider = kept.provider
                      )
                ) OR EXISTS (
                    SELECT 1 FROM episode_list_entry kept
                    WHERE kept.episode_id = e.id
                      AND NOT EXISTS (
                          SELECT 1 FROM lost
                          WHERE lost.anime_id = e.anime_id AND lost.provider = kept.provider
                      )
                ) OR EXISTS (
                    SELECT 1 FROM episode_field_correction correction
                    WHERE correction.episode_id = e.id
                )
                THEN COALESCE(e.merge_requested_at, now())
                ELSE e.merge_requested_at
            END,
            updated_at = now()
        WHERE e.deleted_at IS NULL
          AND e.id IN (
              SELECT episode_id FROM released_pages
              UNION
              SELECT episode_id FROM released_entries
          )
        "#,
        &anime_ids,
        &provider_names as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Loads the episodes of `anime_id` the merge may keep IDs for, with their page keys and list
/// entries.
///
/// These are the undeleted episodes, then the soft-deleted ones, so the merge can bring one
/// back when a provider lists its number again. The merge keeps the first episode per
/// number, so an undeleted episode always wins over a deleted one, and of two deleted ones
/// the later delete wins. Within each group episodes come in episode-number order, and each
/// episode's page keys and list entries in provider order, so two loads of the same rows give
/// the same list.
///
/// # Errors
///
/// Returns a database error when a query fails, or an invalid-argument error when a
/// stored provider or address no longer passes validation.
pub(crate) async fn load_known_episodes(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<Vec<EpisodeReference>, Error> {
    let episode_rows = sqlx::query!(
        r#"
        SELECT id, episode_number, title
        FROM episode
        WHERE anime_id = $1
        ORDER BY deleted_at IS NOT NULL, episode_number, deleted_at DESC, id
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;
    let mut page_sources_by_episode = load_page_sources_by_episode(tx, anime_id).await?;
    let mut list_entries_by_episode = load_list_entries_by_episode(tx, anime_id).await?;

    Ok(episode_rows
        .into_iter()
        .map(|episode_row| EpisodeReference {
            episode_id: episode_row.id,
            episode_number: episode_row.episode_number,
            title: episode_row.title.unwrap_or_default(),
            page_sources: page_sources_by_episode
                .remove(&episode_row.id)
                .unwrap_or_default(),
            list_entries: list_entries_by_episode
                .remove(&episode_row.id)
                .unwrap_or_default(),
        })
        .collect())
}

/// Keeps at most one page key per provider in sorted `(provider, address)` order.
pub(crate) fn select_desired_page_keys(
    page_sources: &[PageSource],
) -> BTreeMap<&'static str, PageKey> {
    let mut sorted_keys: Vec<&PageKey> = page_sources
        .iter()
        .map(|page_source| &page_source.page_key)
        .collect();
    sorted_keys.sort_by(|left, right| {
        (left.provider().as_str(), left.address().as_str())
            .cmp(&(right.provider().as_str(), right.address().as_str()))
    });
    let mut by_provider = BTreeMap::new();
    for page_key in sorted_keys {
        by_provider.insert(page_key.provider().as_str(), page_key.clone());
    }
    by_provider
}

/// Keeps one list entry per provider, with times cut to PostgreSQL's microsecond precision.
pub(crate) fn normalize_list_entries(entries: &[EpisodeListEntry]) -> Vec<EpisodeListEntry> {
    let mut deduplicated_entries: BTreeMap<&'static str, EpisodeListEntry> = BTreeMap::new();
    for entry in entries {
        let mut normalized_entry = entry.clone();
        normalized_entry.aired_at = normalized_entry.aired_at.map(truncate_to_micros);
        deduplicated_entries.insert(entry.provider.as_str(), normalized_entry);
    }
    deduplicated_entries.into_values().collect()
}

/// Loads existing episode state in bulk and classifies incoming episodes into write subsets.
async fn build_episode_sync_plan<'a>(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    sorted_episodes: &[&'a EpisodeReference],
) -> Result<SyncPlan<'a>, Error> {
    let incoming_ids: Vec<Uuid> = sorted_episodes
        .iter()
        .map(|episode| episode.episode_id)
        .collect();
    let existing_rows = load_existing_episode_metadata(tx, anime_id, &incoming_ids).await?;
    let existing_pages = load_page_sources_by_episode(tx, anime_id).await?;
    let existing_entries = load_list_entries_by_episode(tx, anime_id).await?;

    classify_episode_changes(
        anime_id,
        sorted_episodes,
        &existing_rows,
        &existing_pages,
        &existing_entries,
    )
}

/// Loads id, parent anime, and soft-delete state for all work episodes and incoming IDs.
async fn load_existing_episode_metadata(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    incoming_ids: &[Uuid],
) -> Result<HashMap<Uuid, ExistingEpisodeMetadata>, Error> {
    let rows = sqlx::query!(
        r#"
        SELECT id, anime_id, episode_number, deleted_at IS NOT NULL AS "is_deleted!"
        FROM episode
        WHERE anime_id = $1 OR id = ANY($2)
        "#,
        anime_id,
        incoming_ids,
    )
    .fetch_all(&mut **tx)
    .await?;

    Ok(rows
        .into_iter()
        .map(|row| {
            (
                row.id,
                ExistingEpisodeMetadata {
                    anime_id: row.anime_id,
                    episode_number: row.episode_number,
                    is_deleted: row.is_deleted,
                },
            )
        })
        .collect())
}

/// Diffs incoming episode references against bulk-loaded stored state in memory.
///
/// # Errors
///
/// Returns an invalid-argument error when an episode belongs to another work or two incoming
/// episodes name the same page.
fn classify_episode_changes<'a>(
    anime_id: Uuid,
    sorted_episodes: &[&'a EpisodeReference],
    existing_rows: &HashMap<Uuid, ExistingEpisodeMetadata>,
    existing_pages: &HashMap<Uuid, Vec<PageSource>>,
    existing_entries: &HashMap<Uuid, Vec<EpisodeListEntry>>,
) -> Result<SyncPlan<'a>, Error> {
    let mut created_episodes = Vec::new();
    let mut restored_episodes = Vec::new();
    let mut changed_episodes: Vec<ChangedEpisode<'a>> = Vec::new();
    let owner_by_page_key = assign_page_owners(sorted_episodes)?;

    for &episode in sorted_episodes {
        match existing_rows.get(&episode.episode_id) {
            None => created_episodes.push(episode),
            Some(metadata) if metadata.anime_id != anime_id => {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "episode_id {} cannot be updated by anime {}",
                    episode.episode_id, anime_id
                ))));
            }
            Some(metadata) if metadata.is_deleted => restored_episodes.push(episode),
            Some(metadata) => {
                let is_renumbered = metadata.episode_number != episode.episode_number;
                if let Some(diff) =
                    diff_existing_episode(episode, is_renumbered, existing_pages, existing_entries)
                {
                    changed_episodes.push(diff);
                }
            }
        }
    }

    let conflicting_unlisted_ids =
        find_conflicting_unlisted_episodes(sorted_episodes, &changed_episodes, existing_rows);
    let written_ids: HashSet<Uuid> = changed_episodes
        .iter()
        .map(|changed| changed.episode.episode_id)
        .chain(conflicting_unlisted_ids.iter().copied())
        .collect();
    let lost_page_episode_ids = existing_pages
        .iter()
        .filter(|&(episode_id, page_sources)| {
            !written_ids.contains(episode_id)
                && page_sources.iter().any(|page_source| {
                    owner_by_page_key
                        .get(&page_source.page_key)
                        .is_some_and(|owner_id| owner_id != episode_id)
                })
        })
        .map(|(&episode_id, _)| episode_id)
        .collect();

    Ok(SyncPlan {
        created_episodes,
        restored_episodes,
        changed_episodes,
        conflicting_unlisted_ids,
        lost_page_episode_ids,
    })
}

/// Maps each listed page to the one episode that lists it.
///
/// # Errors
///
/// Returns an invalid-argument error when two episodes list the same page.
fn assign_page_owners(episodes: &[&EpisodeReference]) -> Result<HashMap<PageKey, Uuid>, Error> {
    let mut owner_by_page_key = HashMap::with_capacity(episodes.len());
    for episode in episodes {
        for page_key in select_desired_page_keys(&episode.page_sources).into_values() {
            if let Some(owner_id) = owner_by_page_key.insert(page_key.clone(), episode.episode_id)
                && owner_id != episode.episode_id
            {
                return Err(Error::new(ErrorKind::InvalidArgument(format!(
                    "episode page {page_key} cannot be linked to both episode {owner_id} and \
                     episode {} in the same save",
                    episode.episode_id
                ))));
            }
        }
    }
    Ok(owner_by_page_key)
}

/// Finds the unlisted episodes whose number a renumbered episode takes.
fn find_conflicting_unlisted_episodes(
    listed_episodes: &[&EpisodeReference],
    changed_episodes: &[ChangedEpisode<'_>],
    existing_rows: &HashMap<Uuid, ExistingEpisodeMetadata>,
) -> Vec<Uuid> {
    let taken_numbers: HashSet<i32> = changed_episodes
        .iter()
        .filter(|changed| changed.is_renumbered)
        .map(|changed| changed.episode.episode_number)
        .collect();
    let listed_ids: HashSet<Uuid> = listed_episodes
        .iter()
        .map(|episode| episode.episode_id)
        .collect();
    existing_rows
        .iter()
        .filter(|(episode_id, metadata)| {
            !metadata.is_deleted
                && !listed_ids.contains(episode_id)
                && taken_numbers.contains(&metadata.episode_number)
        })
        .map(|(&episode_id, _)| episode_id)
        .collect()
}

/// Compares one undeleted episode's incoming state against its stored state.
fn diff_existing_episode<'a>(
    episode: &'a EpisodeReference,
    is_renumbered: bool,
    existing_pages: &HashMap<Uuid, Vec<PageSource>>,
    existing_entries: &HashMap<Uuid, Vec<EpisodeListEntry>>,
) -> Option<ChangedEpisode<'a>> {
    let stored_keys: HashSet<&PageKey> = existing_pages
        .get(&episode.episode_id)
        .into_iter()
        .flatten()
        .map(|page_source| &page_source.page_key)
        .collect();
    let new_page_keys = collect_new_page_keys(&episode.page_sources, &stored_keys);
    let stored_entries = existing_entries
        .get(&episode.episode_id)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let entries_changed =
        normalize_list_entries(stored_entries) != normalize_list_entries(&episode.list_entries);
    (!new_page_keys.is_empty() || entries_changed || is_renumbered).then_some(ChangedEpisode {
        episode,
        new_page_keys,
        entries_changed,
        is_renumbered,
    })
}

/// Returns incoming page keys that are not already linked to the episode, deduplicated per provider.
fn collect_new_page_keys(
    incoming_pages: &[PageSource],
    stored_keys: &HashSet<&PageKey>,
) -> Vec<PageKey> {
    select_desired_page_keys(incoming_pages)
        .into_values()
        .filter(|page_key| !stored_keys.contains(page_key))
        .collect()
}

/// Cuts a timestamp to the microsecond precision PostgreSQL stores.
fn truncate_to_micros(timestamp: DateTime<Utc>) -> DateTime<Utc> {
    let truncated_nanos = (timestamp.nanosecond() / 1_000) * 1_000;
    timestamp
        .with_nanosecond(truncated_nanos)
        .unwrap_or(timestamp)
}

/// Loads the pages of every undeleted episode of `anime_id` with their URLs and titles.
///
/// A page whose URL or title is not stored has none.
///
/// # Errors
///
/// Returns a database error when the query fails, or a corrupt-data error when a stored
/// provider, address or URL no longer passes validation.
async fn load_page_sources_by_episode(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<HashMap<Uuid, Vec<PageSource>>, Error> {
    let page_rows = sqlx::query!(
        r#"
        SELECT link.episode_id, link.provider, link.address, page.source, page.title
        FROM episode_source link
        JOIN episode e ON e.id = link.episode_id
        JOIN provider_page page USING (provider, entity_type, address)
        WHERE e.anime_id = $1 AND e.deleted_at IS NULL
        ORDER BY link.episode_id, link.provider, link.address
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;

    let mut page_sources_by_episode: HashMap<Uuid, Vec<PageSource>> = HashMap::new();
    for page_row in page_rows {
        let episode_id = page_row.episode_id;
        let page_key = page_row
            .provider
            .parse()
            .and_then(|provider| PageKey::new(provider, EntityType::Episode, page_row.address))
            .map_err(|err: KeyError| {
                Error::corrupt_data_with_source(format!("source page of episode {episode_id}"), err)
            })?;
        let source = page_row
            .source
            .map(|source| {
                Url::parse(&source).map_err(|err| {
                    Error::corrupt_data_with_source(
                        format!("URL {source:?} of page {page_key}"),
                        err,
                    )
                })
            })
            .transpose()?;
        page_sources_by_episode
            .entry(episode_id)
            .or_default()
            .push(PageSource {
                page_key,
                source,
                title: page_row.title,
            });
    }
    Ok(page_sources_by_episode)
}

/// Loads the list entries of every undeleted episode of `anime_id`, grouped by episode.
///
/// # Errors
///
/// Returns a database error when the query fails, or a corrupt-data error when a stored
/// provider is not a known provider.
async fn load_list_entries_by_episode(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
) -> Result<HashMap<Uuid, Vec<EpisodeListEntry>>, Error> {
    let entry_rows = sqlx::query!(
        r#"
        SELECT
            ele.episode_id,
            ele.provider,
            ele.title,
            ele.aired_at,
            ele.duration_seconds,
            ele.is_filler,
            ele.is_recap
        FROM episode_list_entry ele
        JOIN episode e ON e.id = ele.episode_id
        WHERE e.anime_id = $1 AND e.deleted_at IS NULL
        ORDER BY ele.episode_id, ele.provider
        "#,
        anime_id
    )
    .fetch_all(&mut **tx)
    .await?;

    let mut list_entries_by_episode: HashMap<Uuid, Vec<EpisodeListEntry>> = HashMap::new();
    for entry_row in entry_rows {
        list_entries_by_episode
            .entry(entry_row.episode_id)
            .or_default()
            .push(EpisodeListEntry {
                provider: entry_row.provider.parse().map_err(|err: KeyError| {
                    Error::corrupt_data_with_source(
                        format!(
                            "provider of a list entry of episode {}",
                            entry_row.episode_id
                        ),
                        err,
                    )
                })?,
                title: entry_row.title,
                aired_at: entry_row.aired_at,
                duration_seconds: entry_row.duration_seconds,
                is_filler: entry_row.is_filler,
                is_recap: entry_row.is_recap,
            });
    }
    Ok(list_entries_by_episode)
}

#[cfg(test)]
mod tests {
    use sqlx::PgPool;

    use super::*;
    use crate::episode::delete_episode;
    use crate::test_event_encoder::TestEventEncoder;

    #[sqlx::test(migrations = "./migrations")]
    async fn apply_episode_sync_plan_episode_deleted_after_read_returns_version_conflict(
        pool: PgPool,
    ) {
        let anime_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();
        sqlx::query("INSERT INTO anime (id) VALUES ($1)")
            .bind(anime_id)
            .execute(&pool)
            .await
            .unwrap();
        sqlx::query("INSERT INTO episode (id, anime_id, episode_number) VALUES ($1, $2, 1)")
            .bind(episode_id)
            .bind(anime_id)
            .execute(&pool)
            .await
            .unwrap();
        let episode = EpisodeReference {
            episode_id,
            episode_number: 1,
            title: String::new(),
            page_sources: vec![PageSource {
                page_key: PageKey::new(Provider::Kitsu, EntityType::Episode, "101").unwrap(),
                source: None,
                title: None,
            }],
            list_entries: Vec::new(),
        };

        let mut tx = pool.begin().await.unwrap();
        let plan = build_episode_sync_plan(&mut tx, anime_id, &[&episode])
            .await
            .unwrap();
        delete_episode(&pool, episode_id, 1, None, &TestEventEncoder)
            .await
            .unwrap();
        let apply_error = apply_episode_sync_plan(
            &mut tx,
            anime_id,
            &plan,
            Utc::now(),
            None,
            &TestEventEncoder,
        )
        .await
        .unwrap_err();

        assert!(apply_error.is_version_conflict());
        assert!(apply_error.to_string().contains("was deleted"));
    }
}
