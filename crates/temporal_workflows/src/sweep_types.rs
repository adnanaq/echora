//! Serializable inputs, outputs and settings of the catalogue sweep and the requested-merge pass.

use std::time::{Duration, SystemTime};

use echora_domain::{EntityType, MAX_ON_DEMAND_REFRESH_AGE_YEARS, MAX_PAGE_SIZE};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::refresh_types::{InvalidRefreshSettingsError, RefreshTrigger};

/// Default entities the sweep lists and starts per page (`SWEEP_PAGE_SIZE`).
///
/// Equal to [`DEFAULT_MAX_PENDING_BULK_REFRESHES`], so an empty cap takes one full page. A page
/// never starts more refreshes than the cap has remaining capacity.
pub const DEFAULT_SWEEP_PAGE_SIZE: u32 = 500;

/// Default age in years after which an entity refreshes only when opened (`ON_DEMAND_REFRESH_AGE_YEARS`).
///
/// Matches `docs/architecture/update_service.md`: works first aired more than 30 years ago,
/// and their episodes and characters, rarely change, so the sweep leaves them alone.
pub const DEFAULT_ON_DEMAND_REFRESH_AGE_YEARS: u32 = 30;

/// Default number of a bulk trigger's refreshes allowed to run at once (`MAX_PENDING_BULK_REFRESHES`).
///
/// Matches `docs/architecture/update_service.md`. The sweep and the seed load start no more
/// than its remaining capacity, so Temporal's queues never hold the whole catalogue at once. The count
/// comes from Temporal's visibility store, which lags slightly behind new starts, so the cap is
/// approximate.
pub const DEFAULT_MAX_PENDING_BULK_REFRESHES: u32 = 500;

/// How long a bulk workflow waits between checks of its running refreshes.
///
/// Thirty seconds keeps visibility count queries rare while a drained page is noticed well
/// within one refresh's duration; a shorter wait would poll Temporal's visibility store harder.
pub const BULK_CAPACITY_CHECK_INTERVAL: Duration = Duration::from_secs(30);

/// Schedule ID of the daily catalogue sweep.
pub const SWEEP_CATALOGUE_SCHEDULE_ID: &str = "sweep-catalogue";

/// How often the catalogue sweep runs.
///
/// Daily, not weekly: each sweep takes only entities due before it started, and a refresh
/// sets `next_refresh_at` `REFRESH_AFTER_DAYS` ahead, so a weekly sweep would leave an entity
/// refreshed during one sweep due just after the next one started and refresh it every two
/// weeks. A daily sweep with the `Skip` overlap policy keeps every entity near its cadence.
pub const SWEEP_CATALOGUE_INTERVAL: Duration = Duration::from_hours(24);

/// Schedule ID of the requested-merge pass.
pub const REQUESTED_MERGES_SCHEDULE_ID: &str = "requested-merges";

/// How often the requested-merge pass runs.
///
/// Fifteen minutes, so an approved change whose `merge_requested` signal was lost is merged
/// the same hour, unless the entity's refresh is failing and waits for its backoff, as
/// `docs/architecture/update_service.md` sets out.
pub const REQUESTED_MERGES_INTERVAL: Duration = Duration::from_mins(15);

/// Entity types in the order the sweep pages through them.
///
/// Works come first, since episodes and characters of a work refresh best after it does.
pub const SWEEP_ENTITY_TYPE_ORDER: [EntityType; 3] = [
    EntityType::Anime,
    EntityType::Episode,
    EntityType::Character,
];

/// The last row of a due page, where the next page starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct DueCursor {
    /// The row's `next_refresh_at` to the microsecond PostgreSQL stores, or `None` when it was
    /// due now. A coarser time would sort before the row and list it again on the next page.
    pub next_refresh_at: Option<SystemTime>,
    /// The row's entity ID.
    pub entity_id: Uuid,
}

/// One page of a due query, as the PostgreSQL Service's `ListDueEntities` takes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DueEntitiesRequest {
    /// Entity type whose due entities are listed.
    pub entity_type: EntityType,
    /// The sweep's fixed cutoff, compared with `next_refresh_at`.
    pub due_before: SystemTime,
    /// Entities first aired more than this many years ago refresh only when opened.
    pub on_demand_refresh_age_years: u32,
    /// Most rows to return, from `1` to [`MAX_PAGE_SIZE`].
    pub page_size: u32,
    /// The previous page's last row, or `None` for the first page.
    pub previous_page_cursor: Option<DueCursor>,
    /// The worker's merge code version; entities merged by older code are always due.
    pub merge_version: i32,
}

/// A due entity and its keyset cursor value, returned by `ListDueEntities`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DueEntity {
    /// The entity's ID.
    pub entity_id: Uuid,
    /// When the entity is next due, or `None` when it is due now.
    pub next_refresh_at: Option<SystemTime>,
}

impl DueEntity {
    /// Returns the cursor the next page starts after when this entity ends a page.
    #[must_use]
    pub const fn to_cursor(self) -> DueCursor {
        DueCursor {
            next_refresh_at: self.next_refresh_at,
            entity_id: self.entity_id,
        }
    }
}

/// Input of `SweepCatalogueWorkflow`, carried through each continue-as-new.
///
/// The schedule starts the sweep with the default input. The first run fixes
/// `due_before` at its start time, and each later run continues from the
/// previous page's cursor, so no entity is picked twice in one sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SweepCatalogueInput {
    /// The sweep's fixed cutoff, or `None` before the first run sets it.
    #[serde(default)]
    pub due_before: Option<SystemTime>,
    /// Entity type of the next page.
    #[serde(default = "default_sweep_entity_type")]
    pub entity_type: EntityType,
    /// Where the next page of `entity_type` starts, or `None` for its first page.
    #[serde(default)]
    pub previous_page_cursor: Option<DueCursor>,
    /// Refreshes the sweep's earlier runs started, for its outcome and progress.
    #[serde(default)]
    pub refreshes_started: u64,
}

impl Default for SweepCatalogueInput {
    fn default() -> Self {
        Self {
            due_before: None,
            entity_type: default_sweep_entity_type(),
            previous_page_cursor: None,
            refreshes_started: 0,
        }
    }
}

/// Returns the entity type a sweep starts with.
const fn default_sweep_entity_type() -> EntityType {
    SWEEP_ENTITY_TYPE_ORDER[0]
}

/// Final summary returned by `SweepCatalogueWorkflow` once every entity type is paged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct SweepCatalogueOutcome {
    /// Refreshes the whole sweep started.
    pub refreshes_started: u64,
}

/// Input of the `start_due_refreshes` activity: one page of one entity type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct StartDueRefreshesInput {
    /// Entity type whose due entities are listed and started.
    pub entity_type: EntityType,
    /// The sweep's fixed cutoff.
    pub due_before: SystemTime,
    /// Where the page starts, or `None` for the first page.
    #[serde(default)]
    pub previous_page_cursor: Option<DueCursor>,
    /// Remaining capacity below `MAX_PENDING_BULK_REFRESHES`; the page lists at most this many
    /// entities, and at most `SWEEP_PAGE_SIZE`.
    pub remaining_capacity: u32,
}

/// Output of the `start_due_refreshes` activity.
///
/// The entity IDs stay inside the activity, so only a count and a cursor enter history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct StartDueRefreshesOutput {
    /// Refreshes started from this page.
    pub refreshes_started: usize,
    /// Where the next page starts, or `None` when this page was the entity type's last.
    #[serde(default)]
    pub next_page_cursor: Option<DueCursor>,
}

/// Final summary returned by `RequestedMergesWorkflow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct RequestedMergesOutcome {
    /// Entities sent `merge_requested` across every entity type.
    pub merges_requested: u64,
}

/// Which open workflow executions a bulk capacity check counts against `MAX_PENDING_BULK_REFRESHES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CountedRuns {
    /// Open refresh workflows (`RefreshAnimeWorkflow`, `RefreshEpisodeWorkflow`, `RefreshCharacterWorkflow`).
    Refreshes,
    /// Open Agent Service runs (`RunAgentBranchWorkflow`) started by those refreshes.
    AgentRuns,
}

/// Input of the `count_remaining_bulk_capacity` activity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct CountBulkCapacityInput {
    /// The `RefreshTrigger` search attribute value to count.
    pub trigger: RefreshTrigger,
    /// Which open workflow family to count under `trigger`.
    pub counted_runs: CountedRuns,
}

/// Input of the `signal_requested_merges` activity: one entity type bounded by remaining capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct SignalRequestedMergesInput {
    /// Entity type whose requested merges are listed and signalled.
    pub entity_type: EntityType,
    /// Remaining capacity below `MAX_PENDING_BULK_REFRESHES`; lists at most this many entities,
    /// and at most `SWEEP_PAGE_SIZE`.
    pub remaining_capacity: u32,
}

/// Worker settings of the sweep, the requested-merge pass and other bulk refresh starters.
///
/// Guarantees `page_size` in `1..=1000`, `on_demand_refresh_age_years` in `0..=1000` and
/// `max_pending_bulk_refreshes >= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BulkRefreshSettings {
    page_size: u32,
    on_demand_refresh_age_years: u32,
    max_pending_bulk_refreshes: u32,
}

impl BulkRefreshSettings {
    /// Creates [`BulkRefreshSettings`] populated with the documented default values.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            page_size: DEFAULT_SWEEP_PAGE_SIZE,
            on_demand_refresh_age_years: DEFAULT_ON_DEMAND_REFRESH_AGE_YEARS,
            max_pending_bulk_refreshes: DEFAULT_MAX_PENDING_BULK_REFRESHES,
        }
    }

    /// Returns the entities listed and started per page (`SWEEP_PAGE_SIZE`).
    #[must_use]
    pub const fn page_size(&self) -> u32 {
        self.page_size
    }

    /// Returns the age in years after which entities refresh only when opened.
    #[must_use]
    pub const fn on_demand_refresh_age_years(&self) -> u32 {
        self.on_demand_refresh_age_years
    }

    /// Returns how many of a bulk trigger's refreshes may run before it waits.
    #[must_use]
    pub const fn max_pending_bulk_refreshes(&self) -> u32 {
        self.max_pending_bulk_refreshes
    }

    /// Sets the page size, refusing a value outside `1..=1000`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidRefreshSettingsError`] when `page_size` is `0` or above
    /// [`MAX_PAGE_SIZE`].
    pub fn try_with_page_size(
        mut self,
        page_size: u32,
    ) -> Result<Self, InvalidRefreshSettingsError> {
        if !(1..=u32::from(MAX_PAGE_SIZE)).contains(&page_size) {
            return Err(InvalidRefreshSettingsError::out_of_range(
                "page_size",
                i64::from(page_size),
                1,
                Some(i64::from(MAX_PAGE_SIZE)),
            ));
        }
        self.page_size = page_size;
        Ok(self)
    }

    /// Sets the on-demand age, refusing a value above `1000`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidRefreshSettingsError`] when `years` is above
    /// [`MAX_ON_DEMAND_REFRESH_AGE_YEARS`].
    pub fn try_with_on_demand_refresh_age_years(
        mut self,
        years: u32,
    ) -> Result<Self, InvalidRefreshSettingsError> {
        if years > u32::from(MAX_ON_DEMAND_REFRESH_AGE_YEARS) {
            return Err(InvalidRefreshSettingsError::out_of_range(
                "on_demand_refresh_age_years",
                i64::from(years),
                0,
                Some(i64::from(MAX_ON_DEMAND_REFRESH_AGE_YEARS)),
            ));
        }
        self.on_demand_refresh_age_years = years;
        Ok(self)
    }

    /// Sets the pending cap, refusing `0`.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidRefreshSettingsError`] when `max_pending` is `0`.
    pub fn try_with_max_pending_bulk_refreshes(
        mut self,
        max_pending: u32,
    ) -> Result<Self, InvalidRefreshSettingsError> {
        if max_pending == 0 {
            return Err(InvalidRefreshSettingsError::out_of_range(
                "max_pending_bulk_refreshes",
                0,
                1,
                None,
            ));
        }
        self.max_pending_bulk_refreshes = max_pending;
        Ok(self)
    }
}

impl Default for BulkRefreshSettings {
    fn default() -> Self {
        Self::new()
    }
}
