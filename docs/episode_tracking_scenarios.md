# Episode Tracking Scenarios

> **Linear:** ~~ECHO-118~~

Every scenario episode tracking must handle, with what should happen in each, so the implementation and its tests cover them all. The design itself is in [[architecture/update_service#Episode tracking|Update Service]]. Each scenario has an ID for test names and review notes.

The tracker reads only the canonical record, never a provider's page, so every scenario is stated in terms of what the record holds.

---

## Daily listing

`TrackEpisodesWorkflow` runs once a day and starts one `track-episode-<anime_id>-<episode_number>` workflow per listed episode.

| ID | Scenario | Expected |
|---|---|---|
| L-01 | An episode of an ongoing work is expected within the next `EPISODE_TRACKING_WINDOW_DAYS` (7) days | A tracker starts |
| L-02 | An episode is expected later than the window | No tracker starts |
| L-03 | An episode was expected within the last `EPISODE_RETRY_DAYS` (3) days and its aired notification is not written | A tracker starts and tries at once, since its time has passed |
| L-04 | An episode was expected longer ago than its retry days | No tracker starts; only the weekly cadence refreshes it, and no aired notification is written |
| L-05 | An episode's aired notification is already written | Not listed |
| L-06 | The work is finished | Not listed |
| L-07 | The work is deleted or not merged yet (active ongoing/upcoming works older than `ON_DEMAND_REFRESH_AGE_YEARS` stay tracked) | Not listed |
| L-08 | The episode has no date or time | Not tracked; the daily sweep keeps refreshing it, and tracking starts once it has a date |
| L-09 | The work's next episode has no episode row yet | Listed with no episode ID |
| L-10 | The work's next episode and the episode's own row both have a time | Listed once, not twice |
| L-11 | The next daily run lists an episode whose tracker is still running | The running tracker is kept (`USE_EXISTING`); no second one starts |
| L-12 | An episode is listed again after its tracker ended | A new tracker starts |
| L-13 | Nothing is listed | Nothing starts and the run ends |
| L-14 | A run lists many episodes, such as a whole season released at once | One activity lists and starts them all and returns only a count, so no episode list enters the workflow's history |

## Schedule

| ID | Scenario | Expected |
|---|---|---|
| S-01 | The Update Service starts and the daily tracking schedule is missing, such as after Temporal's database was lost | The schedule is created |
| S-02 | The schedule exists with an older action, interval or overlap policy | It is updated; an operator's pause and note stay |
| S-03 | The schedule exists unchanged | It is not rewritten |
| S-04 | The previous run is still going when the next is due | The next run is skipped (`Skip` overlap policy) |

## Weekly sweep of episodes

| ID | Scenario | Expected |
|---|---|---|
| SW-01 | An episode of an ongoing or upcoming work is due on its normal cadence and its air time is still after `due_before` | The sweep leaves it out; its tracker fetches it at its air time (a `merge_version` re-merge still runs without fetching) |
| SW-02 | An episode is due and has no air time | The sweep refreshes it, since no tracker can time it (L-08) |
| SW-03 | An episode is due and its air time has passed | The sweep refreshes it weekly as before |
| SW-04 | The work of those episodes is due (including an ongoing/upcoming work older than `ON_DEMAND_REFRESH_AGE_YEARS`) | The work is swept weekly as before, so new dates, delays and hiatuses reach the record |

## Waiting for air time

| ID | Scenario | Expected |
|---|---|---|
| W-01 | The expected time is in the future | The tracker sleeps on a durable timer until then |
| W-02 | The expected time has already passed when the tracker starts | It acts at once |
| W-03 | The time has moved later, within the window, when the tracker wakes | The wake-up `GetEpisodeAiring` check sees the later time and sleeps again until then without sending a wasted fetch |
| W-04 | Every stored time, the episode's own or the work's next-episode time, is read as a full date and time | A time known only to the day is stored at midnight and is read as midnight |
| W-05 | The time has moved beyond the window when the tracker wakes, such as a two-month delay | The tracker ends without an alert; the daily run starts a new one once the episode is within the week. The work's weekly sweep goes on meanwhile, so news such as another date change reaches the record |
| W-06 | The episode's own time and the work's next-episode time disagree | The tracker follows the episode's own time when the episode exists, otherwise the work's next-episode time, the same rule `ListUpcomingEpisodes` and `GetEpisodeAiring` use. The two are meant to hold the same value; the agent will keep them so, and the tracker does not reconcile them |

## At air time

| ID | Scenario | Expected |
|---|---|---|
| A-01 | The tracker asks the work for fresh data | The work's refresh gets `fetch_requested` naming no providers, with `max_age` 0, priority 2 and the `episode` trigger |
| A-02 | The work's refresh handles that request | Every page of the work with a page fetcher is fetched, each on its own provider queue under its rate limit; budgeted providers (AniDB) and pairs with no fetcher are skipped |
| A-03 | The work has no refresh running | The update starts one (update-with-start) |
| A-04 | The work's refresh is already running, such as one the sweep started at priority 3 | The request joins it, and its later activities run at priority 2 |
| A-05 | The tracker asks the episode for fresh data | The episode's refresh gets `fetch_requested` naming no providers, with `max_age` 0, and fetches only that episode's own pages |
| A-06 | Other episodes of the work | Not fetched; the work's merge starts or merges only the ones it created or whose list entry changed |
| A-07 | The episode has no ID yet | Only the work's refresh is asked initially; the episode the merge creates starts its own refresh, and if a later retry's `GetEpisodeAiring` returns the newly created `episode_id` before it merges, the retry asks both the work and that episode |
| A-08 | A provider later gains episode pages or a new provider is added | Fetched with no change to the tracker |
| A-09 | Several sibling trackers for one work wake at the same timestamp (e.g., a batch drop) and a sibling already refreshed the work (`work_refreshed_at > expected_air_at`) | Skips redundant work `fetch_requested` on the initial wake-up and refreshes only the episode (retries still ask both the work and episode if Missing) |

## Checking after each wait

After `EPISODE_RETRY_WAIT_HOURS` (2) the tracker reads the episode with `GetEpisodeAiring` and decides in this order.

| ID | Scenario | Expected |
|---|---|---|
| C-01 | The episode is stored with an air time at or before PostgreSQL's `checked_at`, and verified fresh work data arrived after that time (`work_refreshed_at > aired_at`) | Aired. `MarkEpisodeAired` writes the notification, and the follow-ups start |
| C-02 | `MarkEpisodeAired` is called again for the same episode | No second notification |
| C-03 | Not aired and the record holds a later time | Moved. The tracker sleeps until then |
| C-04 | Not aired, no later time, and the work's latest hiatus covers today | On hiatus. The tracker ends quietly with no alert |
| C-05 | The episode aired while the record still shows an old hiatus with no end date | Aired wins, since it is checked first |
| C-06 | The record gives a new time while still showing an old hiatus | Moved wins, since it is checked before the hiatus |
| C-07 | Not aired, no later time, no hiatus | Missing. Both fetch requests are sent again and the tracker waits again |
| C-08 | Still missing after `EPISODE_DAILY_RETRIES` (3) retries | The tracker raises an alert and ends |
| C-09 | Missing, and the next daily run is within its retry days | A new tracker tries again, one round a day |
| C-10 | The work is deleted or not merged | `GetEpisodeAiring` answers `NOT_FOUND` and the tracker ends |
| C-11 | Not aired, `expected_air_at` is unset, and `has_broadcast_advanced` is false (such as a removed date or cleared next-episode time) | No time. The tracker ends quietly with no alert; the weekly sweep keeps refreshing the work, and the daily run starts a new tracker once a time appears |
| C-12 | Not aired, `expected_air_at` is unset, and `has_broadcast_advanced` is true (`next_episode_number > episode_number`, such as a long-running series rolling forward before episode `N` merges) | Missing. The tracker retries instead of ending quietly |
| C-13 | The episode has a pre-air `aired_at` that has passed, and the work only ran a merge-only refresh or a 0-of-N `PagesFailed` refresh (`work_refreshed_at <= aired_at`) or a failed merge (`work_refreshed_at` unset) | Not aired; falls through to Missing and retries instead of firing a false notification |
| C-14 | Temporal's workflow clock is slightly ahead of PostgreSQL's `checked_at` (`aired_at > checked_at`) | Not aired yet; avoids calling `MarkEpisodeAired` before PostgreSQL's `aired_at <= now()` would accept it |

## After airing

| ID | Scenario | Expected |
|---|---|---|
| F-01 | The episode is confirmed aired | 1, 3 and 7 days after its `aired_at` the episode's refresh gets `fetch_requested` naming no providers, with `max_age` 0, then the tracker ends |
| F-02 | The work goes on hiatus during the follow-ups | The follow-ups continue, since the episode already aired |
| F-03 | The episode is confirmed late, such as on a later retry day, after some follow-up times have passed | The follow-ups whose times have passed are skipped, since the fetch that confirmed the episode is newer; the ones still ahead run as planned |

## Hiatus and delays

| ID | Scenario | Expected |
|---|---|---|
| H-01 | Episode N aired on Sunday, and the work goes on hiatus before the next Sunday | N's follow-ups continue. N+1's tracker wakes next Sunday, the work's fresh fetch stores the hiatus, and the check ends N+1's tracker quietly (C-04) |
| H-02 | A one-week break for sports or news, announced with the next date | The record moves N+1 a week, and the tracker sleeps until then (C-03) |
| H-03 | An open-ended delay whose return date is announced later | Trackers end quietly while the record shows the hiatus; once the record gives a time within the window, the daily run starts a tracker |
| H-04 | The work returns by rerunning from episode 1 | Reruns create no new episode rows, so they start no trackers; tracking resumes with the next new episode number |
| H-05 | The work returns in a different time slot | The record's new time is followed (C-03 or L-01) |

## `GetEpisodeAiring`

| ID | Scenario | Expected |
|---|---|---|
| G-01 | A stored episode with a time | Its ID, `aired_at`, expected time and notification state |
| G-02 | A number only the work's next-episode time names | No ID, the next-episode time as the expected time |
| G-03 | A number with no row and not named by the work | No ID and no expected time |
| G-04 | The notification is written | `has_aired_notification` is true |
| G-05 | The work's latest hiatus covers today | `is_on_hiatus` is true |
| G-06 | The latest hiatus has ended (`hiatus_until` before today) or starts later | `is_on_hiatus` is false |
| G-07 | The work is deleted or not merged | `NOT_FOUND` |
| G-08 | Any call | Reads one episode row through `episode_number_uniq`, one broadcast row, one hiatus row, and the work's live source pages by their keys |
| G-09 | Any work | `work_refreshed_at` is `LEAST(anime.refreshed_at, MAX(provider_page.fetched_at))` over live source pages when `refresh_failures = 0` (unset when `refresh_failures > 0` or no live page was fetched), `has_broadcast_advanced` is true when `next_episode_number > episode_number`, and `checked_at` is PostgreSQL's `now()` |

## Queue and deploys

| ID | Scenario | Expected |
|---|---|---|
| Q-01 | The worker starts | The tracking workflows are registered only on the `episode-tracking` queue; their activities run on `update-service` |
| Q-02 | Versioning is on | The `episode-tracking` worker defaults to auto-upgrade, every other queue keeps the configured behaviour |
| Q-03 | Versioning is off, as in dev | Every worker is unversioned |
| Q-04 | A deploy happens while trackers sleep | They wake on the new build |
| Q-05 | A tracker's steps change | The change is patched (`ctx.patched`), so trackers that started on the old code replay their history |

## Settings

| ID | Scenario | Expected |
|---|---|---|
| P-01 | No episode tracking setting is set | `EPISODE_TRACKING_WINDOW_DAYS` 7, `EPISODE_RETRY_DAYS` 3, `EPISODE_FOLLOW_UP_DAYS` 1,3,7, `EPISODE_DAILY_RETRIES` 3, `EPISODE_RETRY_WAIT_HOURS` 2 |
| P-02 | A setting is malformed or outside its range | The worker refuses to start and names the setting. Ranges are `EPISODE_TRACKING_WINDOW_DAYS` 1 to 36,500, `EPISODE_RETRY_DAYS` 0 to 36,500 (36,500 is the PostgreSQL Service's own limit for `ListUpcomingEpisodes`), `EPISODE_FOLLOW_UP_DAYS` whole days of 1 or more in increasing order, possibly empty, `EPISODE_DAILY_RETRIES` 0 or more, and `EPISODE_RETRY_WAIT_HOURS` 1 or more |

## Alerts

| ID | Scenario | Expected |
|---|---|---|
| X-01 | A tracker raises its alert (C-08) | It ends as a failed workflow with the reason, and a Prometheus rule alerts on `temporal_workflow_failed_total{task_queue="episode-tracking", workflow_type="TrackEpisodeWorkflow"}` (including the first `0 -> 1` failure on a newly created series) |
| X-02 | Workflow tasks or activities fail on the `episode-tracking` queue | The existing Update Service rules catch them, once their queue filter includes `episode-tracking` |
| X-03 | A tracker ends quietly because the episode moved beyond the window (W-05), the work is on hiatus (C-04) or the record has no expected time (C-11) | No alert. The tracker writes a replay-safe log event (`!ctx.is_replaying()`) naming the work, the episode and the reason, through the Update Service's `event!` logging, so the endings are searchable and a spike of them can be found later |
