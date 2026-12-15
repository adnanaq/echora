//! Serializable inputs, outputs and plan items of `LoadSeedReleaseWorkflow`.
//!
//! The seed load turns a cleaned seed, one work per line with its source and partial-source
//! page keys, into works and page links in PostgreSQL. A plan activity decides every change
//! once and writes the plan to the seed store; later activities apply it in batches. Only
//! keys, hashes and positions pass through Temporal, since a plan for tens of thousands of
//! works is far past Temporal's 2 MB payload limit.

use echora_domain::{MAX_PAGE_SIZE, PageKey};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Workflow ID of the seed load; started with the `FAIL` conflict policy.
///
/// One ID for every load, so Temporal refuses a second load while one runs. A finished load
/// leaves the ID free for the next one.
pub const SEED_LOAD_WORKFLOW_ID: &str = "seed-release";

/// Key in the seed store the plan is written to, beside the cleaned seed.
///
/// Each load writes it again. A load checks the plan's hash in every batch, so a plan rewritten
/// while a load runs stops that load instead of being applied.
pub const SEED_LOAD_PLAN_KEY: &str = "seed_load_plan.jsonl";

/// Plan items one apply activity handles.
///
/// Matches `MAX_PENDING_BULK_REFRESHES`' default, so one refresh batch can fill an empty cap.
/// A create batch is one `CreateAnime` transaction of up to this many works with about ten
/// page links each, which PostgreSQL commits in well under a second.
pub const SEED_LOAD_BATCH_SIZE: u32 = 500;

/// Page keys asked of `FindEntitiesByPages` and works asked of `ListAnimeSourcePages` per call.
///
/// Reuses [`MAX_PAGE_SIZE`] directly so client batching can never drift past the server bound.
pub const PAGE_OWNER_LOOKUP_BATCH_SIZE: usize = MAX_PAGE_SIZE as usize;

/// Workflow type of the Agent Service runs a refresh starts, counted by the seed load.
///
/// The Python Agent Service registers it (ECHO-165). Until it does, the count is zero.
pub const AGENT_RUN_WORKFLOW_TYPE: &str = "RunAgentBranchWorkflow";

/// One work of the cleaned seed: its source and partial-source page keys.
///
/// Matches `work_matching.WorkPageKeys`, which writes each line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedLine {
    /// Pages the work is built from, at most one per provider.
    pub source_pages: Vec<PageKey>,
    /// Pages describing part of the work, linked for reference.
    pub partial_source_pages: Vec<PageKey>,
}

/// One stored link between a work page and a work, as `FindEntitiesByPages` or
/// `ListAnimeSourcePages` reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimePageOwner {
    /// The linked work page.
    pub page_key: PageKey,
    /// The undeleted work holding it.
    pub anime_id: Uuid,
    /// Whether the work holds it as a partial source rather than a source.
    pub is_partial_source: bool,
    /// Whether the page's provider has reported it missing or dead (`is_dead` or `missing_since`).
    pub is_missing_or_dead: bool,
}

/// One new work of a `CreateAnime` request.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NewAnime {
    /// The new work's `UUIDv7`, chosen once by the plan.
    pub anime_id: Uuid,
    /// Its source pages.
    pub source_pages: Vec<PageKey>,
    /// Its partial-source pages.
    pub partial_source_pages: Vec<PageKey>,
}

/// How one `DeleteAnime` attempt ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteAnimeAttempt {
    /// The work is deleted, by this attempt or an earlier one whose answer was lost.
    Deleted,
    /// The work's version changed since it was read (`ABORTED`); read it again and retry.
    VersionConflict,
}

/// One page link or move of a `RelinkPages` request.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct PageMove {
    /// The work page to link or move.
    pub page_key: PageKey,
    /// The work it leaves, or `None` when no work holds it in this role.
    pub from_anime_id: Option<Uuid>,
    /// The work it is linked to.
    pub to_anime_id: Uuid,
    /// Whether it is linked as a partial source.
    pub is_partial_source: bool,
}

/// One work page whose address its provider changed, sent with `RelinkPages`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct PageRename {
    /// The address the provider no longer uses.
    pub old_page_key: PageKey,
    /// The address the provider uses now.
    pub new_page_key: PageKey,
}

/// One change of the plan, a line of the plan file.
///
/// The plan lists every create, then every relink, then every delete, then every refresh, the
/// order they are applied in.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(tag = "step", rename_all = "snake_case", deny_unknown_fields)]
pub enum SeedLoadPlanItem {
    /// A new work with its pages no work holds as a source yet.
    Create(NewAnime),
    /// Links, moves, renames, and split work creations sharing works, sent as one `RelinkPages` request.
    ///
    /// A work holds one source page per provider, so a move into a work and a move out of it
    /// of the same provider must reach PostgreSQL together. A split work whose source pages all
    /// move from stored works is created in the same request so no empty work is ever committed.
    Relink {
        /// Links and moves.
        page_moves: Vec<PageMove>,
        /// Renamed pages.
        page_renames: Vec<PageRename>,
        /// Split works created atomically in this `RelinkPages` request.
        #[serde(default)]
        create_anime_ids: Vec<Uuid>,
    },
    /// A work the moves left without source pages, merged into the work that took most of them.
    Delete {
        /// The emptied work.
        anime_id: Uuid,
        /// The work it was merged into.
        merged_into_anime_id: Uuid,
    },
    /// A work that is new or gained, lost or renamed a page.
    Refresh {
        /// The work to refresh.
        anime_id: Uuid,
        /// Whether the load created it; a stored work is sent `merge_requested` instead, so a
        /// refresh it already runs merges the change.
        is_new_work: bool,
    },
}

/// The plan's key, hash, optional store `ETag`, and item counts per step.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SeedLoadPlan {
    /// Key of the plan file in the seed store.
    pub plan_key: String,
    /// Lowercase hex SHA-256 of the plan file.
    pub plan_sha256: String,
    /// Store `ETag` returned when the plan was written, used with conditional range reads.
    #[serde(default)]
    pub plan_etag: Option<String>,
    /// `Create` items, first in the file.
    pub create_count: u64,
    /// `Relink` items, after the creates.
    pub relink_count: u64,
    /// `Delete` items, after the relinks.
    pub delete_count: u64,
    /// `Refresh` items, last in the file.
    pub refresh_count: u64,
}

impl SeedLoadPlan {
    /// Returns the number of items in the plan.
    #[must_use]
    pub const fn count_items(&self) -> u64 {
        self.create_count
            .saturating_add(self.relink_count)
            .saturating_add(self.delete_count)
            .saturating_add(self.refresh_count)
    }

    /// Returns the step of the item at `item_index` and the index where that step ends.
    ///
    /// `None` when `item_index` is past the last item.
    #[must_use]
    pub const fn find_step(&self, item_index: u64) -> Option<(SeedLoadStep, u64)> {
        let creates_end = self.create_count;
        let relinks_end = creates_end.saturating_add(self.relink_count);
        let deletes_end = relinks_end.saturating_add(self.delete_count);
        let refreshes_end = deletes_end.saturating_add(self.refresh_count);
        if item_index < creates_end {
            Some((SeedLoadStep::Create, creates_end))
        } else if item_index < relinks_end {
            Some((SeedLoadStep::Relink, relinks_end))
        } else if item_index < deletes_end {
            Some((SeedLoadStep::Delete, deletes_end))
        } else if item_index < refreshes_end {
            Some((SeedLoadStep::Refresh, refreshes_end))
        } else {
            None
        }
    }
}

/// The step a plan item belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SeedLoadStep {
    /// `CreateAnime`.
    Create,
    /// `RelinkPages`.
    Relink,
    /// `LoadAnime` then `DeleteAnime`.
    Delete,
    /// Refresh starts.
    Refresh,
}

/// Input of `LoadSeedReleaseWorkflow`, carried through each continue-as-new.
///
/// The operator starts the load with the cleaned seed's key and the hash from
/// `cleaned_seed.jsonl.sha256`; the first run adds the plan, and each later run continues
/// from `next_item`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoadSeedReleaseInput {
    /// Key of the cleaned seed in the seed store, such as `cleaned_seed.jsonl`.
    pub seed_key: String,
    /// Lowercase hex SHA-256 the cleaned seed must have.
    pub seed_sha256: String,
    /// The plan, once the first run wrote it.
    #[serde(default)]
    pub plan: Option<SeedLoadPlan>,
    /// Index of the next plan item to apply.
    #[serde(default)]
    pub next_item: u64,
    /// Byte offset of `next_item` in the plan file, for $O(N)$ sequential range reads.
    #[serde(default)]
    pub next_byte_offset: u64,
    /// Refreshes the load started so far.
    #[serde(default)]
    pub refreshes_started: u64,
}

/// Final summary returned by `LoadSeedReleaseWorkflow`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct LoadSeedReleaseOutcome {
    /// The plan the load applied.
    pub plan: SeedLoadPlan,
    /// Refreshes the load started.
    pub refreshes_started: u64,
}

/// Input of the plan activity.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct PlanSeedLoadInput {
    /// Key of the cleaned seed in the seed store.
    pub seed_key: String,
    /// Lowercase hex SHA-256 the cleaned seed must have.
    pub seed_sha256: String,
}

/// Input of the apply and refresh activities: a run of plan items of one step.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct ApplySeedLoadItemsInput {
    /// Key of the plan file in the seed store.
    pub plan_key: String,
    /// Lowercase hex SHA-256 the plan file must have.
    pub plan_sha256: String,
    /// Store `ETag` returned when the plan was written, for conditional range reads.
    #[serde(default)]
    pub plan_etag: Option<String>,
    /// Index of the first item to apply.
    pub first_item: u64,
    /// Byte offset of `first_item` in the plan file.
    #[serde(default)]
    pub byte_offset: u64,
    /// Number of items to apply, all of one step.
    pub item_count: u32,
}

/// Output of `apply_seed_load_items`: items applied and the byte offset of the next item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct ApplySeedLoadItemsOutput {
    /// Number of plan items applied.
    pub items_applied: u32,
    /// Byte offset in the plan file where the next item starts.
    pub next_byte_offset: u64,
}

/// Output of `start_seed_load_refreshes`: refreshes started and the byte offset of the next item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct StartSeedLoadRefreshesOutput {
    /// Number of refreshes started or signalled.
    pub refreshes_started: usize,
    /// Byte offset in the plan file where the next item starts.
    pub next_byte_offset: u64,
}
