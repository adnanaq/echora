//! Bounds of the scheduling lists the PostgreSQL Service serves and the Update Service pages.
//!
//! The PostgreSQL Service refuses a request past these bounds, and the Update Service checks
//! its settings against the same values at startup, so a setting it accepts is never refused.

/// Largest `page_size` of a paged scheduling list, and the largest `limit` of requested merges.
///
/// Each call stays small however large the catalogue grows, so one request never makes
/// PostgreSQL and the service build the whole result at once. A thousand rows is above any
/// page the sweep, the vector comparison job or the budgeted fetcher asks for.
pub const MAX_PAGE_SIZE: u16 = 1_000;

/// Largest `on_demand_refresh_age_years` a due query accepts.
///
/// No anime first aired more than a thousand years ago, so a larger value means the same as
/// this one. Bounding it keeps `extract(year FROM now())::int - on_demand_refresh_age_years`
/// inside PostgreSQL's integer range, so a caller's mistake is refused rather than failing the
/// query.
pub const MAX_ON_DEMAND_REFRESH_AGE_YEARS: u16 = 1_000;

/// Largest day window `ListUpcomingEpisodes` accepts for `window_days` and `retry_days`.
///
/// A window of a hundred years covers every schedule the services use. Bounding it keeps
/// `make_interval(days => ...)` added to or subtracted from `now()` inside PostgreSQL's
/// timestamp range, so a caller's mistake is refused rather than failing the query.
pub const MAX_WINDOW_DAYS: u16 = 36_500;
