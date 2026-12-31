---
title: Update Service
date: 2026-11-15
tags:
  - services
  - update-service
  - temporal
status: active
related:
  - "[[temporal_infrastructure]]"
  - "[[event_driven_architecture]]"
  - "[[event_schema_specification]]"
  - "[[Architecture Index]]"
---

# Update Service

## Overview

The Update Service is a set of **Temporal workflows**, written in Rust with the Temporal Rust SDK, that keep every work, episode and character current. A workflow decides which pages are due and runs every step as a Temporal activity, so each refresh leaves a full history in Temporal and resumes where it stopped after a crash.

Works, episodes and characters are separate entities. Each has its own provider pages, its own refresh workflow and its own events, and all three refresh the same way.

The workflows own the order of the steps, and nothing else. Every step is a gRPC call to the service that owns it:

- **Enrichment Service** for anything enrichment does: fetching a page, and mapping and merging an entity's pages.
- **Agent Service** for anything AI does, such as writing a synopsis.
- **PostgreSQL Service** for storing and loading data. It never calls another service itself.

It will also serve a small gRPC API on `:8006`, where the backend asks for the refresh of a page a visitor opened. The backend never connects to Temporal itself. See [[#Image Mirroring Pipeline & Refresh-on-Open Control (:8006)]]. (ECHO-238)

Temporal retries a failed activity, so every gRPC method an activity calls must be safe to run twice. `StorePage` ignores a fetch older than the one it holds, and every save checks the entity's version and writes nothing when the entity did not change.

Every change from a refresh applies automatically for now. Sending risky changes to review is planned, once what counts as risky is decided. (P-ECHO-15)

> [!note] Why Temporal
> The service runs thousands of refreshes and episode timers, each firing at its own time, must resume after a crash without repeating finished work, and keeps a history of every run. See [[temporal_infrastructure|Temporal Infrastructure]].

---

## How a Refresh Runs

Each entity has one refresh workflow with a fixed ID:

| Entity | Workflow | ID |
|---|---|---|
| Work | `RefreshAnimeWorkflow` | `refresh-anime-<anime_id>` (~~ECHO-111~~) |
| Episode | `RefreshEpisodeWorkflow` | `refresh-episode-<episode_id>` (~~ECHO-112~~) |
| Character | `RefreshCharacterWorkflow` | `refresh-character-<character_id>` (~~ECHO-112~~) |

A work's refresh runs these activities (~~ECHO-111~~):

```
load_refresh_state(anime_id)
  PostgresService.LoadRefreshState
    every page of the work with its role, fetched_at, is_dead,
    last failure, and stored merge_version
    (malformed stored page keys are skipped and logged);
    never-fetched pages have no fetched_at, so they are due;
    also returns the worker's refresh settings
    (REFRESH_AFTER_DAYS, MERGE_VERSION, MERGE_FIRST_WAIT_MINUTES)
    into workflow history so callers only need anime_id

for each source page that is due, or that a fetch_requested update names,
whose (provider, entity_type) pair has a page fetcher (has_page_fetcher),
on that provider's task queue, all at once:
  refresh_page(page_key, max_age)
    EnrichmentService.FetchPage
      fetch the page's responses, as received; the response cache
      answers only with a response younger than max_age
    PostgresService.StorePage
      store them with fetched_at; an older fetch is ignored
    returns
      the page key, whether the page changed, and whether responses
      were stored (false on is_not_found with no responses)
  on any non-cancellation refresh_page failure (provider block,
  permanent gRPC status, exhausted 5 attempts, or
  start-to-close/heartbeat timeout), on update-service:
    record_page_failure(page_key)
      PostgresService.StorePage
        records the failure with empty responses and backoff

merge when every page has finished, MERGE_FIRST_WAIT_MINUTES (10; 0
merges immediately) after the first page was stored, or a mid-batch
merge_requested signal arrives, whichever comes first, if the entity
can merge (episodes always can; anime and characters require at least
one non-dead source page with stored responses) and a page changed,
the work's pages were relinked, entity merge_version < MERGE_VERSION,
or a merge was requested:
  merge_anime(anime_id)
    PostgresService.LoadAnime
      pages, corrections, AI text, known episodes,
      and the work's version
    EnrichmentService.MergeAnime
      map the pages, merge them, apply corrections and AI text;
      known episodes keep their IDs, new ones get a UUIDv7
    PostgresService.SaveAnime
      save if the version still matches (writes worker
      MERGE_VERSION; rejects <= 0); the same transaction
      creates new episodes and writes the outbox rows
    returns
      the new episode IDs, and whether the provider synopses changed

each page that finishes after that merge sets the merge flag again;
pages that finish close together are merged once (unused timers are
cancelled when the batch finishes)

then, through start_entity_workflows on the update-service queue:
  deduplicate overlapping targets in the batch;
  start RefreshEpisodeWorkflow (USE_EXISTING) for each new episode
  (refresh_starts), and signal-with-start merge_requested for each
  episode whose list entries changed (merge_requests), after each
  merge (User-triggered fan-out is demoted to RefreshTrigger::Fanout
  at priority 3 / fairness key fanout); the same batch shape starts
  or signals works and characters, and carries fetch_requested
  update-with-start (fetch_requests) for ECHO-135
  start WriteSynopsisWorkflow once every page has finished or failed,
  if any merge of this refresh reported changed provider synopses
  (keeping the work's trigger and priority)
  [agent design: RunAgentBranchWorkflow at the same point,
  with no provider synopsis check; see agent_service.md]

record_refresh(entity_type, entity_id, outcome, refresh_after)
  PostgresService.RecordRefresh
    sets next_refresh_at = now() + refresh_after, which the workflow
    computes from the pages it fetches (compute_refresh_after):
    REFRESH_AFTER_DAYS after a full success, changed or not; the
    earliest retry time when a fetchable non-budgeted page has an
    unresolved failure; the earliest due or retry time among untouched
    or failed fetchable non-budgeted pages after a partial run, such
    as a remerge (~~ECHO-117~~); a backoff when the refresh failed
    (also runs with a detached cancellation token on any failure
    or workflow cancellation before returning)

finally, right before returning (after synopsis start and
record_refresh):
  if merge_requested or fetch_requested is set, loop and run another
  cycle so no signal or update is lost
```

An episode's or a character's refresh shares the same parameterized workflow engine (`run_entity_refresh`), `load_refresh_state`, `refresh_page`, `record_page_failure`, `record_refresh`, signal and update handling, and cancellation cleanup: `LoadEpisode -> MergeEpisode (with episode_number) -> SaveEpisode (with page_sources; rejects merge_version <= 0)` or `LoadCharacter -> MergeCharacter -> SaveCharacter (with page_sources; rejects merge_version <= 0)`, then `RecordRefresh`. Every refresh workflow accepts raw start payloads (`RawValue`) and decodes them with `#[serde(deny_unknown_fields)]` and priority validation (`1..=5`) inside `#[run]`, so a malformed start payload fails the execution cleanly once as a non-retryable failure instead of wedging workflow tasks in a retry loop. (~~ECHO-112~~)

~~An episode's load also returns its list entries, what each provider's work page says about it, since only MAL and aniSearch have a page per episode. (ECHO-103)~~

~~The episode merges its own pages and those entries together, so an episode with no page of its own still merges. (ECHO-109)~~

- **Due pages.** A page is due when it was never fetched, or was fetched longer than `REFRESH_AFTER_DAYS` ago, and is not dead. A page whose fetches keep failing waits `2^failures` hours, at most a week, before it is tried again, and the refresh records that retry time as the entity's next due time, so the next daily sweep after it retries the page instead of waiting the whole interval. (~~ECHO-111~~)
  - **When the entity is next due.** ~~(ECHO-117)~~ The **workflow**, not PostgreSQL's `RecordRefresh` SQL, computes the `refresh_after` it records (`compute_refresh_after`), since only the workflow knows which providers have a page fetcher and which are budgeted. It counts only live, non-partial source pages that have a page fetcher and are not budgeted:
    - a page fetched successfully in this cycle is next due at `now + REFRESH_AFTER_DAYS`;
    - a page that failed in this cycle, or is still in failure backoff, is next due once its backoff ends (`fetch_failed_at + backoff(fetch_failures)`) and its last stored fetch is `REFRESH_AFTER_DAYS` old;
    - an untouched healthy page is next due at `fetched_at + REFRESH_AFTER_DAYS`, or now when never fetched, but only after a partial run, since a full run fetched every page then due.
    The earliest of those, clamped to `[1 second, REFRESH_AFTER_DAYS]`, is recorded, so a finished sweep refresh always moves `next_refresh_at` past the sweep's cutoff. A run is full when its first cycle took due pages, which every trigger but a remerge does; a remerge merges stored pages without fetching, so it never pushes the entity past an untouched page's cadence. The refresh reports `PagesFailed` whenever such a page still has an unresolved failure. Budgeted (`anidb`, about a 110-day cycle) and fetcher-less pages never move `next_refresh_at`, earlier or later, so they cannot keep an entity due on every sweep.
- **Requested pages.** A page a `fetch_requested` Temporal Update names is fetched when its `fetched_at` is older than the request's `max_age`, whatever `REFRESH_AFTER_DAYS` says. A `max_age` of 0 always fetches, and an empty `providers` list targets all non-dead fetcher-supported source pages. Because `fetch_requested` is an Update with a validator (`#[update_validator]`), payloads with unknown fields, unknown providers, negative durations, or priorities outside `1..=5` are rejected by the worker before entering workflow history. (~~ECHO-111~~, ~~ECHO-112~~)
- **The synopsis waits for the pages.** An early merge may hold only one or two fast providers, and the next merge, minutes later, would change the provider synopses again. `WriteSynopsisWorkflow` therefore starts once every page of the refresh has finished or failed, so one refresh asks for at most one synopsis. Episode and character refreshes start after each merge, since a repeated start joins the one already running. (~~ECHO-111~~)
  - In the agent design, the refresh starts `RunAgentBranchWorkflow` at the same point, after every cycle except a remerge, for works, episodes and characters alike, and the run's first activity decides which fields are due. See [[agent_service#What starts a run|Agent Service]].
- **The first merge does not wait for the slowest provider.** Every provider's page is valid input on its own, since every mapper sets a title, a type and a status, so the work can be saved with the pages that are in. Setting `MERGE_FIRST_WAIT_MINUTES=0` triggers that first merge immediately after the first page is stored. A page that is still waiting, such as an AniDB page behind AniDB's slow queue, merges when it arrives, while the workflow is still open. Most works still merge once, since the fast providers arrive well within the wait. An unmerged anime or character skips merging when zero non-dead source pages hold stored responses (for example when every initial fetch failed or returned `is_not_found`), so a missing provider page never fails the refresh with an empty title or character name. (~~ECHO-111~~, ~~ECHO-112~~)
- **Requested merges.** A change made in the database, such as an approved correction of a provider field or a page move, needs a merge even when nothing is refreshing the entity. An AI-written text or a correction of an AI-only field needs none, since it writes the visible field itself (ECHO-162, ECHO-132).
  - ~~The change sets `merge_requested_at`, and the save that follows clears it. (ECHO-98)~~
  - A pass every 15 minutes finds the entities still marked, so the change is merged even when the `merge_requested` signal was lost. (~~ECHO-117~~)
  - A refresh merges when `LoadRefreshState` reports a merge request, so a refresh the sweep started serves a request whose signal was lost. (~~ECHO-117~~)
  - A refresh that has nothing to merge clears the request. A work or character with no stored source page cannot merge, so when every page it fetches succeeded, it tells `RecordRefresh`, and the request is cleared if the entity is still at the `version` the refresh loaded. A request that arrived during the refresh raised the version and stays. A refresh with failed pages keeps the request. (~~ECHO-117~~)
  - Every refresh records the version it loaded (`refreshed_version`), or the current version when it failed before loading one. (~~ECHO-117~~)
- **Merge version.** A refresh also merges, without fetching, when the entity was last merged by older mapping or merge code (`merge_version`), so a mapping fix reaches every entity, including those the sweep otherwise leaves alone. (~~ECHO-111~~) The sweep lists such entities once per sweep, after any failure backoff, and, once refreshed, only while they have a stored source page to merge. A work whose only source page belongs to a budgeted provider therefore follows its own due time instead of being refreshed every day. (~~ECHO-117~~)
- **A deleted entity ends its refresh.** The sweep and the requested-merge pass list entities before their refreshes start, so an entity can be deleted in between. When `LoadRefreshState` answers `NOT_FOUND`, the refresh ends without recording anything and returns no outcome. Any other error still fails it. (~~ECHO-117~~)
- **A page the provider says is gone stays.**
  - ~~Seed releases never remove pages. (ECHO-107)~~
  - `FetchPage` reports the provider's own "not found" as `is_not_found`. (ECHO-99)
  - ~~`StorePage` marks the page missing, keeps its last data in the merge, and after two answers a day apart sends it for review as a `dead_page`. With the provider's `DEAD_PAGE_REVIEW` setting turned off, once reviews keep confirming, it marks the page dead directly. (ECHO-97)~~
  - ~~Otherwise only an approval marks it dead. (ECHO-131)~~
- **A failed page does not fail the refresh.** When `refresh_page` fails for any non-cancellation reason (provider block, permanent gRPC status, exhausted attempts, or timeout), the workflow records the failure through `record_page_failure` (`PostgresService.StorePage` with empty responses) and continues with the pages that were stored. Only a failed `load_refresh_state`, `record_page_failure`, merge, save, downstream start, or workflow cancellation fails the refresh, which `RecordRefresh(Failed)` then records (using a detached cancellation token so cancellation also records backoff). (~~ECHO-111~~)

A partial-source page is linked to a work but never merged into it, so a change to it starts no merge. (~~ECHO-111~~)

A refresh fetches only a work's source pages, so a partial-source page that no work holds as a source is never fetched, and cannot be found dead. Whether such pages are fetched, and by which workflow, is still to be decided. (~~ECHO-111~~)

### Starting other workflows

> **Linear:** ~~ECHO-111~~

Workflows never start other workflows as child workflows. A `start_entity_workflows` activity starts refreshes, tracked episodes and synopses as top-level workflows through the Temporal client, a batch of IDs per call, each with the `USE_EXISTING` conflict policy:

- **`USE_EXISTING` needs the client.** Child workflows do not support a workflow ID conflict policy, so a second start for an entity already refreshing would fail instead of joining the running refresh.
- **Nothing ends with its starter.** A child workflow's default parent close policy terminates it when the parent ends or continues as new, which would end a sweep's or a seed load's refreshes in flight. A workflow started through the client has no parent.
- **No child limit.** A workflow can have at most 2,000 child workflows open, and each one adds events to its history. A long series such as One Piece lists more than 1,100 episodes. Starts made inside an activity add only that activity's input and result.

The activity deduplicates overlapping entity IDs within a batch before calling Temporal: an ID present in both plain-start and signal/update lists is upgraded to the stronger action, and duplicate character fetch requests for the same ID are coalesced by taking the provider union, minimum `max_age`, and highest priority (lowest key). Retrying `start_entity_workflows` after a partial failure is safe for plain starts (`USE_EXISTING` returns the running workflow) and idempotent for `merge_requested` / `fetch_requested` deliveries (re-delivered requests are absorbed by the entity version check and page freshness check). A refresh started by another workflow normally carries its starter's `RefreshTrigger` and priority so a seed load's episode refreshes count against the seed load's limit; the one exception is `User`-triggered child fan-out (created/updated episodes and character fan-out), which is demoted to `RefreshTrigger::Fanout` (priority 3, fairness key `fanout`) so one user opening a long-running series does not starve other users' priority-1 refreshes, while `WriteSynopsisWorkflow` keeps the work's trigger and priority.

### Only references pass through Temporal

Temporal keeps every activity's input and result in the workflow's history. It warns when a single payload passes 512 KB, fails at 2 MB, and stops a workflow whose history reaches 50 MB. A raw provider page, such as the character list of a long series, can pass those sizes.

So the large data never leaves an activity. `refresh_page` fetches and stores a page in one activity, and `merge_anime`, `merge_episode`, and `merge_character` load, merge and save in another. Each returns only keys, IDs and flags. This is Temporal's claim check pattern, with PostgreSQL as the store the references point to. (~~ECHO-111~~, ~~ECHO-112~~)

Inside an activity the pages still travel over gRPC, and they are large. The saved One Piece pages are 2.7 MB from AniDB and 1.8 MB from aniSearch's episode list, among others, past gRPC's 4 MB default for one message. A merge needs every page in memory at once, so streaming one page per message would add code without lowering memory. So each side sets its message limit explicitly to 64 MiB, uses gRPC's gzip compression, which shrinks HTML and XML several times over, and records the largest message size it handles as a metric:

- ~~the PostgreSQL Service (ECHO-97),~~
- the Enrichment Service (ECHO-99),
- ~~the Update Service's clients (ECHO-111).~~

When a MAL page shows a new episode, the refresh fetches that one page and merges the work again from what PostgreSQL already holds. No other provider is fetched, and nothing runs again from scratch. (~~ECHO-111~~)

The same workflow serves two other cases:

- **First enrichment of a new work.** Every page is due, so every page is fetched, then the work is merged once, and each episode it lists starts its own first refresh. Its characters come from the character list and refresh on their own. (~~ECHO-111~~) (ECHO-135)
- **A page moving between works**, after a seed release or a review answer.
  - ~~The links change in PostgreSQL. (ECHO-107)~~
  - Each affected work is merged again from its stored pages, and only a page new to the catalogue is fetched. (~~ECHO-111~~)

### How page bodies travel

> **Linear:** ECHO-212

In one refresh of one work:

1. PostgreSQL stores each response body gzip-compressed.
2. `load_anime` decompresses every body into a `Vec<u8>`, and tonic gzip-compresses the whole response again.
3. `update_service` decompresses, decodes the bodies into new `Vec<u8>` (a copy), encodes them into `MergeAnimeRequest` (another copy) and gzip-compresses again.
4. The Enrichment Service decompresses and parses.

Measured on the dev database (63 works, 2,737 stored responses), bodies compress about 5.9 times. A work's decompressed pages are 1.6 MB at the median, 3.1 MB at p95 and 6.6 MB at most. So one load runs about five compression passes over a few megabytes, plus two body copies in `update_service`. A long-running work can be far larger, see [[#Still open]].

- **Message size.** Production services commonly send single gRPC messages of 1 to 20 MB, and streaming in chunks is advised above that ([grpc-io](https://groups.google.com/g/grpc-io/c/VJkC62deAZw/m/84FagIbQBgAJ)). Unary calls are the default for one round trip, even with a large response ([guide](https://alivedise.github.io/backend-engineering-essentials/distributed-systems/grpc-streaming-patterns)). The largest load in this sample is 6.6 MB, so unary calls with the 64 MiB limit are fine for it and streaming is not needed.
- **`bytes::Bytes` fields.** `prost_build::Config::bytes` generates `bytes::Bytes` instead of `Vec<u8>` for chosen fields ([docs](https://docs.rs/prost-build/latest/prost_build/struct.Config.html)). Decoding then slices the receive buffer without copying, checked in the source: tonic 0.14.9's `DecodeBuf::copy_to_bytes` calls `BytesMut::copy_to_bytes`, which is `split_to(len).freeze()` in bytes 1.12.2. Encoding still copies once into the send buffer.
- **Compression.** tonic supports gzip, deflate and zstd ([docs](https://docs.rs/tonic/latest/tonic/codec/enum.CompressionEncoding.html)). Python grpcio 1.84 supports only gzip and deflate (checked locally), so every hop to the Enrichment Service stays gzip.

Three changes are measured before any is made (ECHO-212):

| Option | What is known |
| --- | --- |
| `bytes::Bytes` for `PageResponse.body` | It cannot cover `FieldCorrection.value`, a `google.protobuf.Any` whose Rust type comes precompiled from `prost-types` |
| Send stored gzip bodies as they are | It removes about four compression passes per load, but saves only milliseconds per refresh at the measured sizes |
| zstd between `update_service` and `postgres_service` | Only these two can use it, since the Enrichment Service cannot |

### One door per entity

> **Linear:** ~~ECHO-111~~

Only an entity's own refresh workflow merges and saves it. Temporal allows at most one open run per workflow ID, so two merges of one entity never overlap. The one exception is an AI-only field, such as a synopsis, which the merge never writes: the method that decides it, the Agent Service's save, an approval or the feel pass, writes it under the same version check, see [[agent_service#Who writes an AI-only field|Agent Service]].

- **Starting.** Refreshes start with the `USE_EXISTING` conflict policy. A second start for an entity already refreshing gets the running refresh back instead of an error, so fifty users opening the same old work start one refresh, not fifty.
- **Asking for specific pages.** A trigger that needs pages that are not due, such as episode tracking at air time, sends a `fetch_requested` Temporal Update with update-with-start (`execute_update_with_start_workflow`), naming the providers, a `max_age` and its priority. It starts the refresh when none is running, rejects invalid payloads in the update validator before writing to history, and adds valid requests to a running refresh's work instead of dropping them as a plain `USE_EXISTING` start would. Later activities run at the highest priority the refresh has received, so a user's request is not stuck behind a seed load's.
- **Asking for another merge.** A workflow that changes a work's inputs without fetching — such as `FetchBudgetedPagesWorkflow` after a budgeted provider page changes, or a review approval that moves pages or updates a non-AI field — sends the work's refresh a `merge_requested` signal with signal-with-start. If no refresh is running, the signal starts one, with the `review` trigger. An AI save asks for no merge, since it writes the visible field itself in the same transaction; see [[agent_service#Who writes an AI-only field|Agent Service]]. (ECHO-162) If one is running, the signal handler only sets a flag. After each merge, the workflow checks the flag and merges again while it is set, and checks it once more before it ends. A signal that arrives while the workflow is completing makes the server reject the completion and run the workflow again with the signal, so the final check sees it and no request is lost.
- **The version check.** Every load returns the entity's version, and every save writes only if the version still matches. A save that finds another change in between returns `ABORTED`, and the merge activity loads, merges and saves again within the same attempt. This catches anything outside the workflow, such as a seed load relinking pages, a new AI-written synopsis or a new correction, since each of these increases the version.

### Provider rate limits

> **Linear:** ~~ECHO-113~~

Every provider has its own Temporal task queue for `refresh_page`, and each queue has a rate limit on activities per second, applied on the queue itself via Temporal's `UpdateTaskQueueConfig` RPC by running the one-shot `update_service configure-queues` command during deployment (using the same server API as `temporal task-queue config set --queue-rps-limit`; see [[temporal_infrastructure#Rate limits|Temporal Infrastructure]]). Temporal enforces that limit on the server, across every worker polling the queue, so adding workers never raises a provider's request rate. A limit set on the queue takes precedence over the workers' own `max_task_queue_activities_per_second`, so differently configured workers cannot fight over it, and normal worker restarts never overwrite live operator overrides.

Only providers whose pages the Enrichment Service fetches have a worker on their queue (`PAGE_FETCH_PROVIDERS` in `temporal_workflows`). Because some providers only support a subset of entity types (for example AniDB fetches anime and character pages, not episode pages, while AnimeSchedule and Syoboi fetch anime pages only), refreshes check the two-dimensional `has_page_fetcher(provider, entity_type)` matrix matching `libs/enrichment`, and skip and log any unsupported `(provider, entity_type)` pair. Simkl, LiveChart and Anime News Network join the list with ECHO-80, ECHO-81 and ECHO-82.

All triggers share these queues, so their order is set with Temporal's task queue priority and fairness:

| Work | Priority key | Fairness key |
|---|---|---|
| Opened by a user | 1 | `user` |
| Episode tracking at air time | 2 | `episode` |
| Requested merges (approvals, page moves, new text) | 2 | `review` |
| Child fan-out from a user-triggered refresh | 3 | `fanout` |
| Daily sweep | 3 | `sweep` |
| Seed load | 3 | `seed` |
| Re-merge after a merge-version raise | 4 | `remerge` |

A lower priority key always goes first. Within priority 3, the keys `fanout`, `sweep` and `seed` each have the weight 1.0, so when multiple queues have work waiting, they share every provider's rate evenly without starving priority-1 user requests. A 39,000-work seed load therefore does not stop the sweep, the sweep does not stop the seed load, and one user opening a 1,100-episode series does not block other users. The weights are set where each workflow starts, and can be changed without a deploy with `temporal task-queue config set --fairness-key-weight`.

### Providers with a daily budget

AniDB bans on daily request volume. It publishes no limit, and it banned this client after about 235 requests in one day, so it gets a budget of 200 a day. Everything else that uses AniDB from the same address, such as seed cleaning, comes out of the remaining 35. Its 16,370 work pages then take about 82 days to go round once, and a weekly cycle would add about 2,300 a day to a queue that drains 200. Work refreshes would stay open for months waiting on AniDB, and the sweep's limit of running refreshes would fill with them. (~~ECHO-119~~)

So budgeted providers are fetched apart from work refreshes:

- **Refreshes skip them.** A refresh, of a work or a character, fetches every due page except those of budgeted providers (`BUDGETED_PROVIDERS`, `anidb`), whether due or named by `fetch_requested`, and merges with what the store already holds for them. A provider's work and character pages share its queue and its daily budget, so refreshes leave both out; an empty `BUDGETED_PROVIDERS` makes refreshes fetch them again. The fetcher takes work pages only, so AniDB character pages are not fetched for now. (~~ECHO-117~~, ~~ECHO-119~~)
- **One budgeted fetcher per provider.** A long-running `FetchBudgetedPagesWorkflow` (`budgeted-fetch-anidb`) takes pages in due order from `ListDuePages`, fetches them one at a time through `refresh_page` on the provider's queue, and sends the page's work `merge_requested` when a page changed. (~~ECHO-119~~)
  - It continues as new after 20 pages, or after an hour with nothing due, so it moves to a new build and sees a changed `BUDGETED_PROVIDERS` within a few hours. A fetcher whose provider is no longer budgeted ends.
  - The Update Service starts it at startup and joins one that already runs. It is not a schedule, since Temporal adds the start time to a scheduled workflow's ID and signals need a fixed one. A `page_requested` signal starts it too when none runs.
  - A page is due when it was never stored or its last stored fetch is `REFRESH_AFTER_DAYS` old, so a small catalogue is not fetched in a loop.
  - A page the provider answered as not found also waits `REFRESH_AFTER_DAYS` before it is asked for again, since asking for the same page twice in a day can get the client banned. Refreshes of other providers keep asking at once, since their requests are not counted.
- **One attempt per page.** Every attempt takes a slot of the budget, so a failed page is recorded and waits out its backoff instead of being retried at once. The steps that only use our own services are retried until they succeed. (~~ECHO-119~~)
  - When an Echora service the fetch needs, such as the Enrichment or PostgreSQL Service, refuses the connection, the page gets no failure, and the fetcher tries the same page again after a minute, at the queue's next free slot. A restart or deploy of those services therefore costs no page a backoff. Compose also starts the Update Service only once both report healthy.
  - A refused `FetchPage` asked no provider. A refused `StorePage` comes after the provider answered, so the next try fetches the page again, and the Enrichment Service's HTTP cache answers it with the response it just received, without asking the provider.
  - A crash of the Update Service while it fetches a page counts as a failed fetch once the heartbeat times out. That page, even one a user asked for, then waits out its backoff and returns in due order. A normal stop lets the fetch finish.
- **Nothing is sent during a ban.** AniDB publishes no ban length, and its staff say a request sent during a ban may extend it. (~~ECHO-119~~)
  - When the provider blocks the client, the fetcher sends nothing for 24 hours. Each further refusal doubles the wait, up to 7 days, and an answered fetch resets it. The refused page keeps its place and gets no failure.
  - Three fetches in a row that the provider leaves unanswered, or answers with an error, count as a block. `FetchPage` marks them with `x-echora-fetch-error: provider_unreachable` or `provider_error_response`, so an outage of our own services does not count. The pause log says which of the two it was and quotes the provider's answer: an error such as AniDB's `302` for an unknown client repeats until a setting is fixed.
  - The pause is part of the workflow's input, so a restart or a deploy does not shorten it. To end it early, terminate `budgeted-fetch-<provider>`, restart the Enrichment Service, which holds its own ban in memory, and then restart the Update Service, which starts a fetcher without a pause.
  - The Enrichment Service also stops contacting AniDB for `ANIDB_BAN_COOLDOWN` (24 hours) after a ban, which covers seed cleaning.
- **An even pace, not a burst.** The `provider-anidb` queue's rate limit is 200 a day (`ANIDB_DAILY_BUDGET / 86_400` ≈ `0.00231` RPS), one request about every 7 minutes. Pages beyond the budget wait in the queue for the next free slot, and a day of bursts is what gets an IP banned. (~~ECHO-113~~)
- **Visits first.**
  - When the backend reports that a visitor opened a due page (`RequestRefresh`), the Update Service sends the work's refresh a `user_opened` signal with signal-with-start, so a visit reaches a refresh that is already running, such as one the sweep started, and starts one when none runs. (ECHO-238)
  - On the signal, or when a user started it, the refresh sends each due budgeted page of the work to the fetcher as a `page_requested` signal, once per run. Nothing else about the refresh changes. A request that cannot be delivered is logged, a later visit during the run tries again, and it never fails the refresh. (~~ECHO-119~~)
  - The fetcher takes requested pages before due ones, in the order they were asked for. At most 1,000 wait at once, and a page beyond that is fetched in due order. (~~ECHO-119~~)

In practice each AniDB page refreshes about every 82 days, which is what the budget allows. Another provider that gets a daily cap joins the same way. (~~ECHO-119~~)

### One fetch process per provider

> **Linear:** ~~ECHO-113~~, ~~ECHO-99~~

Request pacing in `libs/enrichment` (`polite_http.py`) holds requests to a site apart across one process, not across processes, and a queue's rate limit counts pages, while one MAL page can be several requests. So each provider's pages are fetched by exactly one Enrichment process, and the queue's limit is set from that provider's pace divided by its requests per page. Merging holds no provider pacing, so merge processes scale freely. Fetching and merging run as two deployments of the Enrichment image when load warrants it: `update_service` reads `ENRICHMENT_FETCH_SERVICE_ADDRESS` and `ENRICHMENT_MERGE_SERVICE_ADDRESS` (both defaulting to `ENRICHMENT_SERVICE_ADDRESS` so single-container deployments require no extra setup). The workers for browser-crawled and strict-pacing providers (`provider-mal`, `provider-anime_planet`, `provider-anisearch` at 2 slots; `provider-anidb` at 1 slot) cap how many activities they run at once via `WorkerTuner` / `FixedSizeSlotSupplier`, and the Enrichment Service calls `configure_browser_pool(enrichment_max_concurrent_browsers)` at startup, so slow crawls cannot pile up browsers until the process runs out of memory.

In production the Enrichment Service that fetches pages runs as one replica with the `Recreate` deployment strategy. Kubernetes' default rolling update starts the new pod before it stops the old one, and for that time two processes would fetch from the same provider. With `Recreate` the old pod stops first, so fetching pauses during a deploy and Temporal retries what was interrupted. See [[platform_infrastructure|Platform Infrastructure]].

#### Provider RPS derivation and Python intra-page pacing

Temporal limits **pages per second** (`refresh_page` activities), whereas a single `FetchPage` call often issues multiple HTTP or browser requests (for example overview + episodes/characters, or paginated API pages). The Python delays in `libs/enrichment` stay active to prevent bursts inside a single page fetch and during standalone runs, while each Temporal queue RPS limit in `resolve_provider_worker_policy` is derived from `provider request pace ÷ requests per page` (or `ANIDB_DAILY_BUDGET ÷ 86_400` for AniDB):

| Provider | Python Intra-Page Pacing & Module | Browser Pool | Block / 429 Handling | RPS Derivation | Temporal Queue Limit & Worker Cap |
| --- | --- | --- | --- | --- | --- |
| `anidb` | `anidb_fetcher.py` (`2.0s` / `anidb_min_request_interval`), `anidb_character_crawler.py` (`_INTER_REQUEST_DELAY = 2.5s`) | Characters (`zendriver`) | 555 ban cooldown (`ANIDB_BAN_COOLDOWN`, 24 hours) / `ServiceBlockedError` | `ANIDB_DAILY_BUDGET (200) / 86_400s` (below the ~235 a day that led to a ban, ~1 req / 7.2 min) | `0.00231` RPS (`200/day`), max `1` activity slot |
| `mal` | `mal_fetcher.py`, `mal_anime_crawler.py`, `mal_character_crawler.py` (`3.0s`), `mal_episode_crawler.py` (`1.5s`) | Yes (`zendriver`) | `ServiceBlockedError` / `ServiceNetworkError` | `1 req / 3s` (`0.333` req/s) ÷ ~4 requests per page (`main`, `pics`, `characters`, `episodes_page_1` after ECHO-138) ≈ `0.083` -> `0.08` | `0.08` RPS (1 page / 12.5s), max `2` activity slots |
| `anisearch` | `anisearch_http.py` via `PoliteHttpClient(min_interval = 3.0s)` | No | HTTP `403`/`423`/`429` or refused connection trips process block (`ServiceBlockedError`) | `1 req / 3s` (`0.333` req/s) ÷ ~4 requests per anime page (`main`, `relations`, `episodes`, `characters`; 3 per character) ≈ `0.083` -> `0.08` | `0.08` RPS (1 page / 12.5s), max `2` activity slots |
| `anime_planet` | `anime_planet_character_crawler.py` (`_INTER_REQUEST_DELAY = 1.5s`) | Yes (`zendriver`) | `ServiceBlockedError` / `ServiceNetworkError` | `1 req / 1.5s` (`0.667` req/s) ÷ ~2 requests per page ≈ `0.333` -> `0.33` | `0.33` RPS (1 page / 3s), max `2` activity slots |
| `anilist` | `anilist_fetcher.py` (`_INTER_PAGE_SLEEP_S = 0.5s`) | No | Checks `RateLimit-Remaining < 5`, sleeps `60s` (`Retry-After`) up to 3x -> `ServiceRateLimitedError` | Published limit `90 req/min` (`1.5` req/s) ÷ ~2-3 paginated queries with headroom -> `0.50` | `0.50` RPS (uncapped slots) |
| `kitsu` | `kitsu_fetcher.py` (`_INTER_PAGE_SLEEP_S = 0.1s`, `Semaphore` for voices, `asyncio.gather` over 6 sub-endpoints) | No | HTTP error -> `ServiceNetworkError` | 1 main request + 6 concurrent paginated sub-endpoints (≥ 7 HTTP requests/page) -> conservative `0.50` pages/s (~3.5+ req/s, tunable live) | `0.50` RPS (uncapped slots) |
| `animeschedule` | `animeschedule_fetcher.py` (no fixed sleep; Redis HTTP cache) | No | HTTP error -> `ServiceNetworkError` | Lightweight REST API, 1 request per page -> conservative `1.0` | `1.0` RPS (uncapped slots) |
| `syoboi` | `syoboi_fetcher.py` (no fixed sleep; Redis HTTP cache) | No | HTTP error -> `ServiceNetworkError` | XML API (`db.php` `TitleLookup` + `ProgLookup` = 2 requests per page) -> conservative `1.0` | `1.0` RPS (uncapped slots) |

**AniList gets a lower rate.** The `0.50` in the table assumes AniList's normal limit of 90 requests a minute, but AniList currently allows an address only 30. The queue limit goes down to `0.13` pages a second, about 23 requests a minute at 3 requests a page, and can go up again if AniList returns to 90. (ECHO-279)

- **Room for list sync.** Syncing users' lists will use the same address later. The fetcher therefore pauses for 60 seconds once `X-RateLimit-Remaining` falls below a reserve, which becomes a setting with 10 as its default instead of the fixed 5. (ECHO-279, ECHO-293)
- **Measured before list sync is built.** The number of AniList work and character pages fetched a day at the new rate shows how much room is left. (ECHO-279)

### Activity timeouts

Starting values, tuned once real runs are measured:

| Activity | Start-to-close | Heartbeat | Retries |
|---|---|---|---|
| `refresh_page` | 5 minutes (browser-crawled pages are slow) | 1 minute | Exponential backoff, at most 5 attempts (~~ECHO-111~~) |
| `load_refresh_state`, `record_page_failure`, `record_refresh` | 30 seconds | — | Exponential backoff, at most 5 attempts (~~ECHO-111~~) |
| `merge_anime` | 2 minutes | — | At most 5 attempts; `ABORTED` is retried up to 10 times inside the attempt (~~ECHO-111~~) |
| `merge_episode`, `merge_character` | 2 minutes | — | At most 5 attempts; `ABORTED` is retried up to 10 times inside the attempt (~~ECHO-112~~) |
| `start_entity_workflows` | 1 minute | — | Exponential backoff, at most 5 attempts (~~ECHO-111~~) |
| Every step of an episode tracker | 30 seconds to 2 minutes | — | Exponential backoff up to 5 minutes, for 12 hours (~~ECHO-118~~) |

- **Heartbeats during a gRPC call.** Long-running activities record a heartbeat every 20 seconds and watch `ctx.cancelled()` (checking cancellation before starting each attempt), with `tokio::select!` over the call, a heartbeat interval and cancellation. Without this loop, Temporal would time `refresh_page` out after the 1-minute heartbeat timeout. With it, a crashed worker is noticed within a minute instead of after 5, and a cancelled workflow or graceful worker shutdown stops the call promptly.
  - ~~`refresh_page`, `merge_anime`, `merge_episode`, `merge_character` (across their `ABORTED` retry loops), and `start_entity_workflows` run this loop. (ECHO-111, ECHO-112)~~
- **`ABORTED` inside the merge.** A Temporal retry policy has one attempt limit for every error, so a version conflict cannot get its own limit there. The merge activity therefore loads, merges and saves again itself when `SaveAnime`, `SaveEpisode`, or `SaveCharacter` returns `ABORTED`, up to 10 times in one attempt. Conflicts last only as long as the other change, so this ends quickly, and the policy's 5 attempts count only other failures. (~~ECHO-111~~, ~~ECHO-112~~)
- **Bans fail fast.** After a block, `polite_http` sends nothing more to that site from the process. `EnrichmentService.FetchPage` returns `UNAVAILABLE` with trailing metadata `x-echora-fetch-error: provider_blocked`, which `refresh_page` maps to a non-retryable failure on attempt 1; the workflow then records the page failure with backoff via `record_page_failure`, so a ban is never pressed further. (~~ECHO-111~~) Workers also set their own `max_task_queue_activities_per_second` from `resolve_provider_worker_policy`, which applies when a queue has no server-side limit set yet, such as in a new environment before `update_service configure-queues` runs. (~~ECHO-113~~)
- **Permanent errors are not retried.** An activity returns `ApplicationFailure::non_retryable` for a gRPC status that a retry cannot fix: `INVALID_ARGUMENT`, `NOT_FOUND`, `FAILED_PRECONDITION`, `PERMISSION_DENIED`, `UNIMPLEMENTED`, `DATA_LOSS`, which means a stored value cannot be read, and `RESOURCE_EXHAUSTED`, which our services return only for a message over the 64 MiB limit. `UNAVAILABLE`, `DEADLINE_EXCEEDED`, `CANCELLED` and `INTERNAL` stay retryable. A request that passes its service's time limit arrives as `CANCELLED`, and a provider's throttling arrives as `UNAVAILABLE`. (~~ECHO-111~~)

### gRPC status codes are the retry contract

> **Linear:** ECHO-196, ~~ECHO-198~~, ~~ECHO-199~~

- Temporal owns retries: `RetryPolicy` with 5 attempts in `temporal_workflows` ([retry policies](https://docs.temporal.io/encyclopedia/retry-policies)). Neither `postgres_db` nor `postgres_service` retries requests. The outbox relay's own retry loop is separate and appropriate.
- `map_grpc_status` (`crates/update_service/src/grpc_clients.rs`) turns status codes into retryable or non-retryable failures, and `temporal_workflows` turns those into `ApplicationFailure` ([Rust activities](https://docs.temporal.io/develop/rust/activities/basics)). The PostgreSQL Service returns `UNAVAILABLE` for a temporary database failure and `DEADLINE_EXCEEDED` for a statement timeout, and both are retried. (~~ECHO-198~~) Unreadable stored data arrives as `DATA_LOSS` and is not retried, since the row stays unreadable until it is repaired. (~~ECHO-199~~)
- The status message becomes the activity's failure message. Internal errors have a fixed message, so database text stays out of workflow history. (~~ECHO-196~~)
- The backoff in `crates/postgres_db/src/scheduling.rs` decides when an entity is next due, over days. It is not a request retry and does not duplicate Temporal.

---

## What Triggers a Refresh

A work is **older** when it first aired more than `ON_DEMAND_REFRESH_AGE_YEARS` (30) years ago and is no longer `ONGOING` or `UPCOMING`. An older work, and its episodes and characters, refresh only when a user opens their page. A work with no known year, or one that is still `ONGOING` or `UPCOMING` (such as multi-decade weekly series), counts as not older so it stays on both the daily sweep and episode tracking. A character is refreshed by the sweep only through a work the sweep refreshes, one that is ongoing or upcoming. (~~ECHO-117~~, ~~ECHO-118~~)

| Trigger | Entities | When |
|---|---|---|
| Daily sweep | Works that are not older, with every provider's statistics; episodes and characters of ongoing and upcoming works, leaving out episodes whose air time is still in the future, which episode tracking fetches at their air time (~~ECHO-118~~) | Due under `next_refresh_at`, `REFRESH_AFTER_DAYS` (7) after the last success (~~ECHO-117~~) |
| ~~Work's merge~~ | ~~Episodes of finished works~~ | ~~The work's weekly merge changed what it says about them: a changed list entry (ECHO-103)~~ |
| Character load | New characters | `CreateCharacter` created them from the character list (ECHO-135) |
| Character discovery | Known characters a new or refreshed work lists | The work's character list names a character whose appearances do not include that work yet; its refresh gets `fetch_requested` (ECHO-135) |
| Opened by a user | Any work, episode or character | The user opens its page and it is due. Bots never start a refresh. The backend limits each visitor, and the Update Service caps all visitors' refreshes together at 3 a minute (ECHO-238, ECHO-261) |
| Episode tracking | Episodes of ongoing and upcoming works | At each episode's expected air time, then 1, 3 and 7 days after it aired (~~ECHO-118~~) |

An entity a user opens is served from PostgreSQL at once, and its refresh runs behind it with priority 1. The refreshed data shows on a later view. (ECHO-238)

### Daily sweep

> **Linear:** ~~ECHO-117~~

One scheduled `SweepCatalogueWorkflow` covers the whole catalogue, instead of one schedule per entity. For each entity type, works first, then episodes, then characters, it asks the PostgreSQL Service for the entities due (`ListDueEntities`), a page at a time, and starts a refresh for each. Its page size is `SWEEP_PAGE_SIZE` (500), within the service's limit of 1,000 rows, and each next page starts from the previous page's last row (`DueCursor`). (~~ECHO-117~~) ~~(ECHO-176)~~

- **Runs daily; entities stay on their own cadence.** Running daily does not refresh any entity daily. Each sweep starts only the entities that are due: those never fetched, and those whose `next_refresh_at` has passed. An entity refreshed yesterday is not due for `REFRESH_AFTER_DAYS`, so the sweeps in between skip it. The daily run only decides how soon after its due time an entity is picked up. A sweep takes only entities due before it started, and a finished refresh sets `next_refresh_at` `REFRESH_AFTER_DAYS` ahead, so a weekly sweep would leave an entity refreshed during one sweep due just after the next sweep started, and refresh it every two weeks. A daily sweep picks every entity up within a day of its due time, and a day with little due costs a few queries.
- **Fixed cutoff.** A sweep reads every entity whose `next_refresh_at` is before the time it started, paging by `(next_refresh_at, id)`. Every refresh that finishes, failed or not, moves `next_refresh_at` past that cutoff, so no entity is picked twice in one sweep. The cursor carries `next_refresh_at` to the microsecond PostgreSQL stores, since a cursor cut to whole seconds would sort before its own row and list it again.
- **Only references in history.** One activity, `start_due_refreshes`, lists a page and starts its refreshes, so the entity IDs never enter the workflow's history; it returns the count it started and the next page's cursor.
- **Bounded.** The sweep starts a page of refreshes with `start_entity_workflows`, each tagged with the search attribute `RefreshTrigger = 'sweep'`. Before each page, it counts how many of those are still running with a visibility count query, waits while `MAX_PENDING_BULK_REFRESHES` (500) or more are, and then lists and starts at most the remaining capacity, so the queues never hold the whole catalogue at once. The visibility store lags slightly behind new starts, so the cap is approximate. It checks every 30 seconds with a workflow timer, and continues as new when Temporal suggests it during a long wait. Agent runs carry `RefreshTrigger` too (ECHO-165), so the query names the refresh workflow types, and the sweep never waits on agent runs. It continues as new between pages, so its own history stays small. (~~ECHO-117~~)
- **One sweep at a time.** The schedule (`sweep-catalogue`) uses the `Skip` overlap policy, set explicitly. A sweep still running when the next one is due is not started a second time, and the next sweep picks up whatever is then due.
- **Created at startup.** The Update Service creates the sweep and requested-merge schedules when they are missing, so a lost Temporal database needs no manual setup. An existing schedule gets this build's action, interval and overlap policy when any differs, so a changed interval or workflow input reaches schedules an older build created. A sweep input stored by an older build would otherwise fail every sweep the schedule starts. The update starts from the stored schedule, so an operator's pause and its note survive restarts, and an unchanged schedule is not rewritten. (~~ECHO-117~~)

Requested merges have their own schedule (`requested-merges`), every 15 minutes, since a reviewer's approval should not wait a day. `RequestedMergesWorkflow` checks remaining `RefreshTrigger = 'review'` capacity (`MAX_PENDING_BULK_REFRESHES`) before each entity kind, reads `ListRequestedMerges` up to `min(SWEEP_PAGE_SIZE, remaining_capacity)`, and sends each entity's refresh `merge_requested` with signal-with-start (`USE_EXISTING`, priority 2, fairness key `review`), stopping the pass early when capacity is full. Entities beyond the page or cap keep their mark and are signalled by the next pass. An entity whose last refresh loaded its current version already saw every open request and kept it, because the refresh or a page fetch failed, so it waits until its `next_refresh_at`, the end of its backoff, and a page of failing entities cannot hide newer requests. Every write that requests a merge raises the version, so a request that arrives during or after that refresh lists the entity again. A lost signal is therefore merged within the hour unless the entity's refresh keeps failing on it. A caller that changed the entity usually sent the signal already, so this pass only catches signals that were lost, or changes no caller signals. (~~ECHO-117~~)

A refresh the pass starts takes its due pages too, so it is a full run, and a run that only merges records its next due time from the pages' own cadence and backoff, never sliding `next_refresh_at` past them. (~~ECHO-117~~)

### Later: daily scores

Scores reach Echora through the daily sweep, which fetches every provider page of a work that is not older, and through episode tracking, which fetches every page of the work again with a `max_age` of 0 when an episode airs. A daily score refresh is not built, since a page fetch takes the whole page (`FetchPage` takes only a page key and a `max_age`) while the score sits only in its `main` response. It would need:

- **A score-only fetch.** `FetchPage` takes the request names to fetch, so a score refresh fetches only `main` from MAL, AniList and Kitsu.
- **The works it reads.** Ongoing works, and works finished within `SCORE_SYNC_LOOKBACK_DAYS`, paged by ID with an index on `(status, aired_to)`. A finished work without an end date stays with the daily sweep.
- **Its schedule.** Once a day at `SCORE_SYNC_HOUR`, with the `Skip` overlap policy, sending each work's refresh a `fetch_requested` update for the pages that report scores, with a `max_age` of a day. Like the 15-minute pass, it would not slide `next_refresh_at` past the untouched pages' cadence.

### Episode tracking

> **Linear:** ~~ECHO-118~~

An episode has little information before it airs, so it is not refreshed until then. Ongoing and upcoming works keep their episodes watched by their status and their episodes' expected air times:

1. **The week it airs.** A daily `TrackEpisodesWorkflow` asks for every episode expected from `EPISODE_RETRY_DAYS` (3) days back to `EPISODE_TRACKING_WINDOW_DAYS` (7) days ahead (`ListUpcomingEpisodes`) and starts a `track-episode-<anime_id>-<episode_number>` workflow for each, with `USE_EXISTING`. Every ongoing and upcoming work is tracked regardless of start year, so active multi-decade series stay tracked. One activity lists the episodes and starts their trackers, so the list never enters the workflow's history, the same way the sweep's `start_due_refreshes` works. The `get_episode_airing` activity returns the worker's episode-tracking settings alongside the database snapshot so replays stay deterministic even across auto-upgrade deploys when env vars change. The list has no page size, since the window bounds it. (~~ECHO-118~~)
2. **At air time.** The tracking workflow sleeps on a durable Temporal timer until the expected air time (`T + 0`). While it waits it reads `GetEpisodeAiring` at least once a day, since the daily run keeps a running tracker and an episode can move earlier, and it measures each wait on PostgreSQL's clock (`expected_air_at - checked_at`). When it wakes, it checks `GetEpisodeAiring` first so a move or a deleted or unmerged work saved while it slept is handled without a wasted fetch (`AnimeNotFound`, `MovedBeyondWindow`, or re-sleep if moved within the window), and an episode that is already notified goes straight to the follow-ups still ahead (`AlreadyNotified`). Otherwise it sends `fetch_requested` (`providers = []`, `max_age = 0`, priority 2, `episode` trigger) via the generalized `start_entity_workflows` (`fetch_requests`) to the work's refresh—skipping the work fetch only on the initial wake-up when a sibling tracker from a batch drop already refreshed the work after `expected_air_at` (never skipping on unconfirmed retries)—and to the episode's refresh when an `episode_id` exists (using the latest `episode_id` returned by `GetEpisodeAiring` on retries if the work created the episode mid-flight). The tracker names no providers because each provider queue's rate limit already bounds how fast a provider is asked, and because a provider added later is then fetched with no change to the tracker. Budgeted providers stay with the budgeted fetcher, as in every refresh. (~~ECHO-118~~) An episode the broadcast announced before any provider listed it has no ID yet, so only the work's refresh is asked initially, and the episode it creates starts its own refresh. The episode's refresh fetches only that episode's own pages, such as its MAL and Kitsu episode pages, never the work's other episodes. Those change only when the work's merge creates one or changes its list entry, and the work's refresh starts or merges them as it always does. (~~ECHO-118~~)
3. **Checking after the wait.** The tracker learns the outcome from PostgreSQL, not from the refresh. After the initial fetch and each `EPISODE_RETRY_WAIT_HOURS` (2) wait (1 initial check plus up to `EPISODE_DAILY_RETRIES` (3) extra retry rounds = 4 checks over 8 hours), it reads the episode with `GetEpisodeAiring`, which reads that one episode by its work and number, and decides in this order (~~ECHO-118~~):
   1. **Aired.** The episode is stored with an air time that has passed according to PostgreSQL's `checked_at` (`aired_at <= checked_at`, avoiding Temporal-vs-DB clock skew when calling `MarkEpisodeAired`), and verified fresh data arrived after that time (`work_refreshed_at > aired_at`). `GetEpisodeAiring` computes `work_refreshed_at` as `LEAST(anime.refreshed_at, MAX(provider_page.fetched_at))` over live source pages when `refresh_failures = 0` (swapping to the airing agent branch's check timestamp once the Agent Service owns airing fields), so a 0-of-N `PagesFailed` refresh, a merge-only run, or a crashed save never falsely confirms airing. The tracker calls `MarkEpisodeAired`, which writes the aired notification once, even when no save changed anything, and goes on to the follow-ups. When the record changed after the check, or the episode was deleted, nothing is written, and the tracker reads the episode and decides again. A deleted episode with no new time then ends it quietly, even once the broadcast names the next number, because the tracker knows the episode had been stored.
   2. **Moved.** The record holds a later air time, so it sleeps until then. An episode that moves to more than a day after its aired notification counts as not notified again, because the notification was for another episode whose number it took over, or was sent too early. (~~ECHO-118~~) When the new time is beyond `EPISODE_TRACKING_WINDOW_DAYS`, it ends instead, and the daily run starts a new tracker once the episode is within the window, so no tracker lives much longer than two weeks. The work's weekly sweep carries on meanwhile.
   3. **On hiatus.** Not aired, no later time, and the work's current hiatus covers today, so it ends quietly with no alert. The daily run tracks the episode again once the record gives it a time.
   4. **No time.** Not aired, no later time, not on hiatus, the record holds no expected time at all, **and** `has_broadcast_advanced` is false (`anime_broadcast.next_episode_number` has not moved past this episode). The date was genuinely cleared, so it ends quietly, and the daily run starts a new tracker once a time appears.
   5. **Missing.** Otherwise—including when `expected_air_at` is empty because `anime_broadcast.next_episode_number` already rolled forward to `N+1` before episode `N` was created and merged—it sends both `fetch_requested` updates again and waits again, up to `EPISODE_DAILY_RETRIES` (3) times, then raises an alert and ends.

   Only a missing episode raises an alert, since nothing explains it. A tracker that ends quietly, moved beyond the window, on hiatus or with no expected time, writes a log event naming the work, the episode and the reason instead. A delay or a hiatus is a normal state no one can fix, so alerting on each would fire for every postponed work, while a fault such as a merge dropping dates shows as many such events at once. (~~ECHO-118~~)

   Aired and moved come before the hiatus, so a hiatus the provider still lists after the break ended cannot hold back an episode that airs or gets a new time. A save ends the hiatus when the provider removes it (~~ECHO-224~~). Keeping the hiatus current belongs to the agent, see [[agent_service#Later: the agent fills every field|Agent Service]].
4. **Tried again on the following days.** The next daily run lists the episode again while its expected air time is within `EPISODE_RETRY_DAYS` and its aired notification is not written. Its new tracker finds the air time passed and tries at once, so a missing episode gets one round of tries a day for those days. After that only the daily sweep refreshes it, on its weekly cadence, and no aired notification is written for it. (~~ECHO-118~~)
5. **After airing.** Providers fill in titles, synopses and scores over the following days, so 1, 3 and 7 days after the episode's `aired_at` it sends the episode's refresh the same `fetch_requested` update, naming no providers, with a `max_age` of 0, then ends. A follow-up whose time has already passed when the episode is confirmed, as when it is found on a later retry day, is skipped, since the fetch that confirmed it is newer. The tracker keeps reading the record at least once a day until its last follow-up, because only one tracker can run per number. When the number then belongs to a later episode that is not notified, such as after a provider removed the notified one, the tracker waits for that episode's air time instead. (~~ECHO-118~~)

An episode with no known date or time is not tracked, since there is no time to wake at. The daily sweep keeps refreshing it, and tracking starts once its record has a date. (~~ECHO-118~~)

Every stored air time is read as a full date and time, the episode's own as well as the work's next-episode time. The tracker wakes at that time, asks for fresh fetches and counts the episode as aired once data fetched after that time has arrived. If the time has moved when it wakes, it sleeps again until the new time. The record does not mark a time known only to the day, so such a time is read as the time of day it is stored at. (~~ECHO-118~~)

- **Later: exact times from the agent.** Once the agent fills airing fields (see [[agent_service#Later: the agent fills every field|Agent Service]]), each stored time is the episode's real broadcast time, and the tracker wakes at it with no change of its own.

The tracker reads only the canonical record, never a provider's page, so where an air time comes from can change, such as to the agent reading official sites and broadcasters (see [[agent_service#Later: the agent fills every field|Agent Service]]), without changing the tracker. When the expected air time changes, as with a delay or a hiatus, the tracking workflow sees the new time when it wakes, from `GetEpisodeAiring`, and sleeps again until then. An episode no provider lists yet has its time from the work's broadcast, so the tracker follows that time too. (~~ECHO-118~~) When a work's status becomes finished, no new tracking starts for episodes still ahead. An episode whose time has passed unconfirmed stays listed for its `EPISODE_RETRY_DAYS`, since providers often mark a work finished as its last episode airs. (~~ECHO-118~~) A long-running series such as One Piece is never assumed finished.

- **Their own task queue.** A tracker lives up to about two weeks, from a week before its episode airs to the last follow-up after it, so deploys happen while it sleeps. Trackers run on their own `episode-tracking` queue, whose worker uses the auto-upgrade versioning behaviour, so a tracker that wakes after a deploy runs on the current build instead of keeping the old one running. The Rust SDK sets this behaviour per worker, not per workflow type, so a queue of their own is how the trackers get it while every other queue stays pinned. A change to a tracker's steps uses patching (`ctx.patched`), since an upgraded tracker replays its history on the new code. (~~ECHO-118~~)
- **An outage does not end a tracker.** Each tracker step is retried for 12 hours, with at most 5 minutes between tries, because a tracker already waits days and nothing starts it again once the notification is written. (~~ECHO-118~~)
- **Fetching goes through the refreshes.** A tracker never fetches a page itself. Its `fetch_requested` updates reach the refresh workflows on `update-service`, which fetch on the provider queues, so the provider rate limits, priority 2 and the `episode` fairness key apply as to any other fetch. (~~ECHO-118~~)

---

## AI-Written Synopsis

Echora never shows a provider's synopsis. A work's synopsis is written by the Agent Service from the web pages it reads, never from a provider's synopsis, which only its copy check and judge see, so the text is Echora's own. Until the Agent Service exists, works show no synopsis. (P-ECHO-14)

The design of the writing itself, its triggers, checks, review and storage, lives in [[agent_service|Agent Service]]. This section keeps only what the Update Service does and what is already built.

~~Provider synopses are still fetched and kept in the stored pages, as the input for writing. (ECHO-97)~~ The Enrichment Service's read methods take them from those pages; see [[agent_service#Reading provider text|Agent Service]].

### When it is written

Each field is written once, and a blank field is tried again on the daily sweep or when the work's status changes. See [[agent_service#When Text Is Written|Agent Service]].

- **Started by the refresh.**
  - ~~`merge_anime` reports when the provider synopses differ from the ones the current synopsis was written from (`MergeAnimeResponse.provider_synopses_hash`). (ECHO-105)~~ The agent design no longer uses this hash as a trigger; see [[agent_service#When Text Is Written|Agent Service]].
  - The work's refresh then starts a `WriteSynopsisWorkflow`. (~~ECHO-111~~) In the agent design it starts `RunAgentBranchWorkflow` instead, once every page has finished or failed; see [[agent_service#What starts a run|Agent Service]].
- **Saved directly in one transaction.** The agent's workflows save through the PostgreSQL Service, writing the visible AI-only field, entity version, and `.updated` outbox row in the same transaction with no `merge_requested` signal and no follow-up refresh. See [[agent_service#Who writes an AI-only field|Agent Service]].

### What a work shows

> **Linear:** ~~ECHO-105~~

~~`MergeAnime` sets the synopsis from, in order:~~

1. ~~an approved correction of the field,~~
2. ~~the latest AI-written synopsis,~~
3. ~~nothing.~~

~~The merge never falls back to a provider's synopsis.~~

~~The merge sets no AI-only field, the synopsis included, and its load leaves out corrections of those fields (ECHO-161).~~ The methods that decide one write it, a correction first, then the AI value, then nothing, and the merge still never falls back to a provider's text: the Agent Service's save (ECHO-162), the feel pass (ECHO-163), an approval (ECHO-167) and a person's correction (ECHO-132). See [[agent_service#Who writes an AI-only field|Agent Service]].

### Kept simple on purpose

- **Polling page fetches.** `poll_any_ready` in `refresh_workflow.rs` checks each running fetch in turn, at most 8. `FuturesUnordered` would break Temporal's replay.
- **Grouping relinks.** `group_relinks` in `seed_load_plan.rs` always joins the higher index to the lower one, so the result does not depend on the order of the links. It takes less than a millisecond for about 40,000 works.

### Still open

- ~~**Bulk-diff `sync_anime_episodes` (folded into ECHO-118).** Today, when a work's merged record changes, `SaveAnime` calls `sync_anime_episodes`, which loops over every episode in turn with `SELECT … FOR UPDATE`, `pg_advisory_xact_lock`, and per-episode page-link/list-entry queries whether or not anything changed—354 statements for Cowboy Bebop (26 episodes) and 10,840 statements / 1,410 row locks held for 3–5 seconds for One Piece (1,410 episodes), starving the connection pool and blocking concurrent `SaveEpisode` calls triggered at air time. ECHO-118 replaces the per-episode lock loop with three unlocked bulk reads (existing episodes, page links, and list entries, serialized by the parent `anime` `FOR UPDATE` lock), diffs them in Rust, and locks/writes only new, restored, or changed episodes with multi-row statements. A merge that changes no episode locks and writes zero episode rows.~~ (~~ECHO-118~~)
- **The size of a full load.** The merge loads every stored response of an entity. One Piece's `LoadAnime` measured 29.6 MB with 6 of its 9 providers stored, 73% of it character pages, against the clients' 64 MiB gRPC limit, so the largest long-running works can reach it as their character pages grow.
  - `LoadAnime` will leave out the character lists. They are a third of the uncompressed responses at the median and up to 60%, and the merged work was identical without them for all 63 works checked. They stay stored, since finding characters reads them. (ECHO-135)
- **Relinks and deletes in a seed load.** `seed_load_steps.rs` runs them one after another. Running some side by side may be faster. Time it on a load that has both, since the test load had none.
- ~~How `merge_anime` reports that the provider synopses changed: `MergeAnimeResponse.provider_synopses_hash` carries the SHA-256 hash of sorted non-empty provider synopses. (ECHO-105)~~ The agent design does not use the hash; see [[agent_service#When Text Is Written|Agent Service]].

The rules for the written text, the review of each kind of output, and what search embeds are decided in [[agent_service|Agent Service]], and its open items are listed in [[agent_service#Still Open|Agent Service]].

Character attributes are planned the same way: the Agent Service extracts typed values from provider descriptions and web results, a disagreement it cannot settle becomes an approval item, and a value is extracted again only when its sources change. The values use the same fields as provider values, and how the two combine is decided in that project, see [[Database Schema#Characters get rows, works stay strict|Database Schema]]. (P-ECHO-19)

---

## Franchise Link Check

> **Linear:** P-ECHO-22

A scheduled `CheckFranchiseLinksWorkflow` looks for franchise links a reviewer should check, and sends them to the approval queue. What it looks for, and why no rule can decide the links on its own, is in [[Database Schema#Link check|Database Schema]].

- **When.** Weekly, and after each seed release, with the `Skip` overlap policy like the sweep, so only one check runs at a time.
- **One activity.** `check_franchise_links` runs on the `update-service` queue and makes three calls:
  1. it streams every franchise link from `PostgresService.ListFranchiseLinks`;
  2. it streams them on into `EnrichmentService.FindFranchiseLinkCandidates`, which runs the check in Python;
  3. it sends the candidates to `PostgresService.CreateLinkCheckApprovals`, which writes one `link_check` approval request per candidate and skips any candidate that already has an open request.
- **The links never enter Temporal.** Every franchise link in the catalogue is too much for one payload, and Temporal keeps every activity input and result in the workflow's history. So the links move between the two services inside the one activity, which returns only the number of items it created, as `refresh_page` does with pages (see [[#Only references pass through Temporal]]).
- **Heartbeats.** The activity records a heartbeat while its calls run, the same way `refresh_page` does, so a crashed worker is noticed within a minute.
- **Answers need no workflow of their own.** `DecideApproval` writes the reviewer's correction, crossover mark or confirmation and sets `merge_requested_at` on both works. The requested-merge schedule then merges them again, and the franchises are computed again from the corrected links.

## Providers Fetched

> **Linear:** ~~ECHO-89~~, ~~ECHO-94~~, ~~ECHO-99~~

`EnrichmentService.FetchPage` uses the fetchers in `libs/enrichment`, one page at a time, and returns the responses as received. The mappers run later, inside each merge.

| Provider | How its page is read |
|---|---|
| MAL | MAL pages, read by the MAL crawlers |
| AniList | AniList GraphQL |
| Kitsu | Kitsu REST API |
| AniDB | AniDB HTTP API |
| Anime-Planet | Anime-Planet pages |
| aniSearch | aniSearch pages |
| AnimeSchedule | AnimeSchedule API |
| Syoboi | Syoboi Calendar API, for broadcast schedules and delays; AniList when the work has no Syoboi ID |

---

## Events

~~The workflows publish nothing themselves. After a save commits, the PostgreSQL Service's outbox sends the entity's `created`, `updated` or `deleted` event on NATS, as a thin notice that the vector service and notifications read back from. The episode-aired and status notifications go out the same way. See [[event_driven_architecture|Event-Driven Architecture]] and [[event_schema_specification|Event Schema Specification]]. (ECHO-106)~~

---

## Temporal Worker Configuration

| Setting | Value |
|---|---|
| ~~Task queues~~ | ~~`update-service` for workflows, merges and `start_entity_workflows`, one `provider-<name>` queue per provider for `refresh_page`, `agent-service` for AI activities (ECHO-95)~~ |
| ~~Workers~~ | ~~A Rust SDK worker polls one task queue, so `crates/update_service` runs one worker per queue in one process, sharing one client. Each registers only what its queue runs: the `update-service` worker the workflows and the merge and start activities, each provider worker `refresh_page`, and the `agent-service` worker `write_synopsis`. Every replica runs the same set, so all workers polling a queue register the same types. (ECHO-95)~~ In the agent design, the `agent-service` queue is polled only by the Agent Service's Python worker, which runs the agent workflows and their activities; see [[agent_service#Python workflows for AI work\|Agent Service]]. |
| Schedules | Daily sweep (`sweep-catalogue`) and the 15-minute requested-merge pass (`requested-merges`), both with the `Skip` overlap policy and created at startup when missing (~~ECHO-117~~) |
| Schedules | Daily episode tracking, with the `Skip` overlap policy (~~ECHO-118~~) |
| Task queues | `episode-tracking` for `TrackEpisodesWorkflow` and the `track-episode` workflows, whose worker uses the auto-upgrade versioning behaviour while every other queue stays pinned (~~ECHO-118~~) |
| Search attribute | `RefreshTrigger` (keyword: `user`, `episode`, `review`, `fanout`, `sweep`, `seed`, `remerge`), set on each refresh start, used to count the refreshes a sweep or seed load still has running (~~ECHO-111~~, ~~ECHO-112~~, ~~ECHO-117~~, ~~ECHO-120~~) |
| Workflow types | `RefreshAnimeWorkflow`, `RefreshEpisodeWorkflow`, `RefreshCharacterWorkflow`, `SweepCatalogueWorkflow` (daily sweep), `RequestedMergesWorkflow` (every 15 minutes), `TrackEpisodesWorkflow` (daily) with one `track-episode` workflow per episode, `WriteSynopsisWorkflow` (a stub the refresh starts; the agent design replaces it with the Python `RunAgentBranchWorkflow`, see [[agent_service#Python workflows for AI work\|Agent Service]]), `LoadSeedReleaseWorkflow` (loads a cleaned seed, see [[ingestion_pipeline\|Ingestion Pipeline]]) (~~ECHO-120~~), `FetchBudgetedPagesWorkflow` (one per budgeted provider) (~~ECHO-111~~, ~~ECHO-112~~, ECHO-165, ~~ECHO-117~~ to ~~ECHO-119~~) |
| Workflow IDs | `refresh-anime-<id>`, `refresh-episode-<id>`, `refresh-character-<id>`, `track-episode-<anime_id>-<episode_number>`, `synopsis-anime-<id>` (in the agent design, `agent-<entity_type>-<entity_id>`), `budgeted-fetch-<provider>`, all with conflict policy `USE_EXISTING`; `seed-release` with conflict policy `FAIL`, so a second seed load is refused while one runs (~~ECHO-120~~) (~~ECHO-111~~, ~~ECHO-112~~, ECHO-165, ~~ECHO-118~~, ~~ECHO-119~~) |
| ~~Rate limit~~ | ~~A queue rate limit per provider queue, applied via `update_service configure-queues` (`UpdateTaskQueueConfig`, equivalent to `temporal task-queue config set`) from `resolve_provider_worker_policy`, with worker `max_task_queue_activities_per_second` fallback (ECHO-113)~~ |
| ~~Priority and fairness~~ | ~~Priority keys 1 to 4 and fairness keys (`fanout`/`sweep`/`seed` weight 1.0) as in [[#Provider rate limits]] (ECHO-113)~~ |
| ~~Temporal namespace~~ | ~~`echora` in production, `echora-dev` in development (ECHO-95)~~ |

~~The workflows and activities live in `crates/temporal_workflows/`, and `crates/update_service/` runs them as a Temporal worker. See [[temporal_infrastructure|Temporal Infrastructure]] for server setup, and its [[temporal_infrastructure#Writing Workflow Code|Writing Workflow Code]] section for the Temporal Developer Skill to use when building these workflows. (ECHO-95)~~

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| ~~`TEMPORAL_ADDRESS`~~ | ~~`localhost:7233`~~ | ~~Temporal server address, as `host:port` or a URL (ECHO-95)~~ |
| ~~`TEMPORAL_NAMESPACE`~~ | ~~`echora-dev`~~ | ~~Temporal namespace; production sets `echora` (ECHO-95)~~ |
| ~~`REFRESH_AFTER_DAYS`~~ | ~~`7`~~ | ~~Age after which a work, episode or character counts as due, for the sweep and for opened pages (ECHO-111)~~ |
| ~~`MERGE_VERSION`~~ | ~~`1`~~ | ~~Version of the mapping and merge code; raised with a fix that should reach every entity (ECHO-111)~~ |
| ~~`DEAD_PAGE_REVIEW`~~ | ~~`true` per provider~~ | ~~Missing pages go to review before they are marked dead; turned off for a provider once reviews keep confirming (ECHO-97)~~ |
| ~~`MERGE_FIRST_WAIT_MINUTES`~~ | ~~`10`~~ | ~~How long a refresh waits after its first stored page before merging without the pages still in flight (ECHO-111)~~ |
| ~~`WORKER_GRACEFUL_SHUTDOWN_SECONDS`~~ | ~~`20`~~ | ~~Grace period before Temporal cancels in-flight activities during worker drain (ECHO-111)~~ |
| ~~`ENRICHMENT_FETCH_SERVICE_ADDRESS`~~ | ~~`ENRICHMENT_SERVICE_ADDRESS`~~ | ~~Optional dedicated Enrichment URL for `FetchPage` (one fetch process per provider) (ECHO-113)~~ |
| ~~`ENRICHMENT_MERGE_SERVICE_ADDRESS`~~ | ~~`ENRICHMENT_SERVICE_ADDRESS`~~ | ~~Optional dedicated Enrichment URL for scalable `Merge*` RPCs (ECHO-113)~~ |
| `BUDGETED_PROVIDERS` | `anidb` | Comma-separated providers whose work and character pages refreshes leave to a budgeted fetcher; empty budgets none (~~ECHO-117~~, ~~ECHO-119~~) |
| ~~`ANIDB_DAILY_BUDGET`~~ | ~~`200`~~ | ~~AniDB requests a day; the `provider-anidb` queue's rate limit is set from it, so rerun `update_service configure-queues` after changing it (ECHO-113)~~ |
| `ON_DEMAND_REFRESH_AGE_YEARS` | `30` | Works first aired longer ago than this, with their episodes and characters, refresh only when opened; 0 to 1000 (~~ECHO-117~~) |
| `SWEEP_PAGE_SIZE` | `500` | Entities the sweep lists and starts per page, and the requested merges signalled per kind per pass; 1 to 1000 (~~ECHO-117~~) |
| `EPISODE_TRACKING_WINDOW_DAYS` | `7` | How far ahead episode tracking starts; 1 to 36500 (~~ECHO-118~~) |
| `EPISODE_RETRY_DAYS` | `3` | Days after an episode's expected air time that the daily run still starts a new tracker for it while its aired notification is not written; 0 to 36500 (~~ECHO-118~~) |
| `EPISODE_FOLLOW_UP_DAYS` | `1,3,7` | Days after airing that an episode is refreshed again; whole days of 1 or more in increasing order, possibly empty (~~ECHO-118~~) |
| `EPISODE_DAILY_RETRIES` | `3` | Extra checks within one tracker's day, `EPISODE_RETRY_WAIT_HOURS` apart, before it raises an alert; 0 or more (~~ECHO-118~~) |
| `EPISODE_RETRY_WAIT_HOURS` | `2` | Wait between checks within a tracker's day; 1 or more (~~ECHO-118~~) |
| `SCORE_SYNC_HOUR` | `6` | Later: UTC hour of the daily score refresh, see [[#Later: daily scores]] |
| `SCORE_SYNC_LOOKBACK_DAYS` | `90` | Later: days after a work finishes that its scores keep refreshing, see [[#Later: daily scores]] |
| `MAX_PENDING_BULK_REFRESHES` | `500` | Refreshes a sweep or seed load keeps pending at once, approximately, since the running count comes from Temporal's visibility store (~~ECHO-117~~) |
| `SEED_STORE_URL` | `file:///app/data/seed_cleaning` | Where the seed load reads the cleaned seed and writes its plan, through the `object_store` crate: the mounted seed-cleaning folder today, an S3-compatible store later (~~ECHO-120~~) |

---

---

## Image Mirroring Pipeline & Refresh-on-Open Control (:8006)

> Planned under `P-ECHO-12` (*Update Service*). Sections and decisions numbered 1–6 are in [[backend_service|Backend Service]] and those numbered 7–13 in [[platform_infrastructure|Platform Infrastructure]], except the ones in this section.

### Centralized Refresh-on-Open Admission, `:8006` Control Server & AniDB Boundary — ECHO-238, ECHO-279, ECHO-119

3. **Centralized admission & Temporal dispatch in `UpdateService` (`R-05` Option A start, `F-06`, `Q-09`):** (ECHO-238)
   - **Global cap (`UPDATE_MAX_USER_REFRESHES_PER_MINUTE = 3`, env-configurable, `M-03`, `M-06`):** Kept strictly below the slowest shared provider queues (`MAL_QUEUE_RPS_LIMIT = 0.08` and `ANISEARCH_QUEUE_RPS_LIMIT = 0.08` = `4.8` pages/min = `48,384` pages/wk each; a saturated `3/min` cap is `30,240` pages/wk = `62.5%`). **Honest sweep capacity:** MAL is the higher-volume of the two `0.08` queues (`31,112` linked works = `64.3%` vs. AniSearch's `21,415` = `44.3%`; MAL's 30-year weekly sweep alone covers `~26,452` works = `55%`). Milestone 1 is safe because user refreshes and weekly sweeps overlap on the same works (a user-refreshed work is no longer due), **but Priority 1 user refreshes dispatch ahead of Priority 3 sweeps in Temporal — monitor `update_service.sweep.oldest_overdue_seconds` (no `provider` label, alerting `> 72 h` past `next_refresh_at`), `update_service.provider.last_success_timestamp_seconds{provider}` (loaded from PostgreSQL at start across all 8 providers: `anidb`, `anilist`, `anime_planet`, `animeschedule`, `anisearch`, `kitsu`, `mal`, `syoboi`; alerting on `time() - ... > 36 h` for `anidb` and `> 24 h` for the other 7, silenced when per-provider due count is `0`), and `update_service.provider.paused{provider}` (`0`/`1`, default `0`, alerting when `1` for `> 50%` of 7 days to catch flapping bans), and recalculate the cap (or add per-entity shares) for both queues before Post-M1 standalone character/episode pages ship**. Runs on **1 `update_service` pod** at launch; dropped hints only delay a refresh until a later visit or scheduled sweep and never fail page loads. (ECHO-238)
   - **Per-entity coalescing (`UPDATE_USER_REFRESH_DEDUPE_SECS = 900` = `15 min`):** Bounded in-memory dedupe map in `UpdateService` so re-opening an already queued page never re-spends the `3/min` cap; Temporal's `USE_EXISTING` + `RefreshAnimeWorkflow::user_opened` signal-with-start (`ECHO-119`) remains the durable idempotency backstop across restarts. (ECHO-238)
   - **Refusal metric & Month-1 trigger (`Q-09`):** `update_service` emits OTel counter **`update_service.refresh_hint.requests`** (`outcome = accepted | deduped | dropped_rate_limit`). If `dropped_rate_limit / (accepted + dropped_rate_limit)` exceeds **`15%` for 7 consecutive days** (reviewed after Month 1): **(1)** inspect `crates/backend`'s `client = browser | flagged_bot` breakdown first and tighten Cloudflare bot rules if JS-executing automated clients dominate; **(2)** if drops are genuine human visitors, revisit the `3 / min` global cap alongside per-provider RPS budgets and future provider-quota rebalancing across anime, episode tracking, and characters (owned by `update_service.md`). (ECHO-238, ECHO-279, ECHO-312)
   - **Clean `:8006` shutdown separation during Worker Versioning rollouts (`F-06`):** On `SIGTERM`, `update_service` immediately flips its `:8006` readiness probe to `503` (removing the draining pod from K8s endpoints so only the new pod serves `RequestRefresh`) and closes the `:8006` gRPC listener after `preStop.sleep: 10s`, while the Temporal worker loop keeps draining in-flight pinned refreshes up to `WORKER_GRACEFUL_SHUTDOWN_SECONDS`. (ECHO-238)
   - **Temporal security (`R-16`, refined in Topic 9):** Standard `networking.k8s.io/v1` `NetworkPolicy` (enforced by the cluster's CNI: Calico on MKS Free, Cilium on MKS Standard) allow-lists Temporal `:7233` strictly to `update-service`, `agent-service` workers, and optional private `temporal-ui`. Temporal enforces **frontend & internode mTLS (`requireClientAuth: true` + `clientCaFiles`)** trusting a **dedicated `cert-manager` CA (`echora-temporal-ca`)** separate from `echora-internal-ca` (certificates issued strictly to `update-service`, `agent-service`, and private `temporal-ui`, so `crates/backend`'s `echora-internal-ca` cert can never authenticate to Temporal `:7233`), alongside `USE_INTERNAL_FRONTEND=true`. Namespace JWT roles (`ClaimMapper`) are deferred until a token issuer or second trust boundary exists. (ECHO-238, ECHO-283, ECHO-296)
   - **Measured escalation & multi-pod gate:** (ECHO-238)
     - **Before adding a 2nd `update_service` pod:** Run a dev Temporal (1.32.3, `matching.enableFairness=true`) spike validating `--fairness-key-rps-limit-default` + per-key weights on `provider-mal` and `provider-anisearch` (cross-worker enforcement + backlog weight behavior). Once verified, Temporal enforces the slow-queue cap server-side and the in-memory cap becomes a crawler guard only. (ECHO-238)
     - **Episode-tracking escalation:** Monitor `provider-mal` / `provider-anisearch` `schedule_to_start_latency` and refused refreshes. Episode tracking stays Priority 2 at launch; move to Option B (Priority 1 + separate Temporal Fairness Key) if episode alerts arrive late, or Option D (queue-depth admission inside `UpdateService`) if legitimate visitors are refused while queues are idle. (ECHO-238)
4. **Character views (`RecordCharacterViews`, after launch):** (ECHO-254)
   - The backend counts character page views and sends them in batches, one every 60 seconds and a last one when it shuts down. Each entry holds the character, the UTC day the view arrived and a hash that keeps one visitor from counting twice in a day. (ECHO-254, ECHO-301)
   - The Update Service passes each batch to the PostgreSQL Service, so the backend itself keeps read-only access there. Views of unknown or deleted characters are left out and counted in `update_service.character_views_dropped_total`. (ECHO-254, ECHO-288)
   - Batches still being handled finish before the `:8006` server closes. (ECHO-254)
   - How views are stored and deduplicated is in [[users_service|Users Service]].
5. **Budgeted-provider boundary (`AniDB`, `ECHO-119`):** (ECHO-238, ECHO-119)
   - `UpdateService.RequestRefresh` sends `RefreshAnimeWorkflow::user_opened` (`RefreshTrigger::User`, Priority 1, signal-with-start), and `RefreshAnimeWorkflow` calls `request_budgeted_pages` to bump due AniDB pages. (ECHO-238, ECHO-119)
   - **Documented limit:** Because `next_refresh_at` excludes budgeted pages, a work refreshed recently by the sweep whose AniDB page is overdue waits up to **7 days** until the work is next due (`Decision 1.3` Option A). (ECHO-238, ECHO-119)

#### `Decision 1.3` — Budgeted-Provider Refresh-on-Open (`AniDB`, `ECHO-119`) — `[Decided]` → Option A — ECHO-238, ECHO-119

> **Decision (`[Decided]`):** Adopt **Option A** — `crates/backend` calls `UpdateService.RequestRefresh(entity_type, entity_id)` (`:8006`) only when `next_refresh_at <= now` (and never while serving stale-on-error); `UpdateService` dispatches `Refresh*Workflow(RefreshTrigger::User)` with signal-with-start of `user_opened` (`ECHO-119`), and `Refresh*Workflow` signals `FetchBudgetedPagesWorkflow` (`request_budgeted_pages`). Neither `PostgresService` nor `crates/backend` knows about provider budgets or connects to Temporal (`R-16`). Accepted limit: an overdue AniDB page on an otherwise fresh work waits up to 7 days until the work is next due. Rejected Option B (leaking `has_due_budgeted_page` into `GetAnime` and coupling Backend to `FetchBudgetedPagesWorkflow`).

*Verified against:* `crates/temporal_workflows/src/refresh_types.rs` (`DEFAULT_BUDGETED_PROVIDERS`, `RefreshTrigger::User`), `crates/temporal_workflows/src/refresh_workflow.rs` (budgeted pages never move `next_refresh_at`), and `docs/architecture/postgres_integration_architecture_decision.md` (`PostgresService` holds no refresh/enrichment policy).

| Option | Boundary Cleanliness | Freshness & System Impact |
|---|---|---|
| **Option A *(Selected)*: Backend only asks for a refresh (`RequestRefresh`), and `UpdateService` starts `Refresh*Workflow(RefreshTrigger::User)`; `Refresh*Workflow` signals `FetchBudgetedPagesWorkflow`** | **Strict separation of concerns.** Neither `crates/backend` nor `PostgresService` knows `BUDGETED_PROVIDERS` (policy stays solely in `temporal_workflows`/`update_service`). Zero extra Temporal RPC from Backend. | When an entity's `next_refresh_at` is due and a user opens it, `Refresh*Workflow` runs at Priority 1 and signals `FetchBudgetedPagesWorkflow`. **Trade-off:** Because budgeted pages never advance `next_refresh_at`, if non-AniDB providers are fresh while *only* AniDB is stale, opening the page waits until the entity's regular due time (or background `FetchBudgetedPagesWorkflow` drain) to refresh AniDB. |
| **Option B *(Rejected)*: `GetAnime` returns `has_due_budgeted_page: bool`; Backend signals `FetchBudgetedPagesWorkflow` directly** | **Leaky boundary.** Forces `PostgresService` to know `BUDGETED_PROVIDERS` and join `provider_page` on every `GetAnime` read, expands the cached entity, and couples Backend to `FetchBudgetedPagesWorkflow`'s signal contract. | Bumps a stale AniDB page immediately on user visits even when all 7 other providers are already fresh (marginal user benefit given AniDB's 200 req/day global cap across ~40k works). |


### Image Mirroring Pipeline & Pre-Launch Backfill (`GAP-11`) — ECHO-248, ECHO-253, ECHO-257, ECHO-225

2. **Mirroring Pipeline (`crates/update_service` + `PostgresService` + `VectorService` — `GAP-11`, Pass 2 `F-01`):** (ECHO-248, ECHO-253, ECHO-257, ECHO-225)
   - **Zero-proto-change candidate ordering:** Leave `anime.proto`, `merge.proto`, and `postgres_service.proto` **100% untouched** for image candidates — remove the 3 alphabetical `sorted(anime.images.*)` lines in `libs/enrichment/src/enrichment/pipeline/anime_proto_mapper.py:635–637`, since `merge_images(ranked)` (`link_rules.py:96–115`) already emits `covers`, `posters`, and `banners` in exact deterministic provider-priority + page order. Add **only** `position smallint NOT NULL` (no `provider` column!) to `anime_image` in PostgreSQL; the table remains keyed by `(anime_id, image_type, source)` so reorders update `position` in place rather than delete+insert, and reads use `ORDER BY image_type, position`. Select the first **`1–2` non-failed URLs per category (`cover`, `poster`, `banner`) by `position`**, skipping `failed_permanent` rows and pacing downloads by URL hostname. (ECHO-225)
   - **Downloader activity (`crates/update_service`):** `mirror_entity_images` runs after `SaveAnime` commits (and later after episode/character saves) on dedicated **`image-fetch` Temporal task queue(s)** with polite per-host limits (never competing with provider metadata queues). Streams download → validates magic bytes + `imagesize` (`<= 25 MB`, `<= 8192×8192`) → computes SHA-256 → uploads via `object_store` (`aws` feature) to **`masters/<sha256[0..2]>/<sha256>.<ext>`** (extension strictly from magic bytes; immutable forever; **masters are never deleted at launch**, `~20–35 GB` across `40k` anime). (ECHO-253)
   - **Retries & lookup status:** `404`, `410`, non-image body, or over-limit images return a Temporal non-retryable failure → recorded as `failed_permanent` in `mirrored_image` (backed by lookup table `mirrored_image_status` covered by `check_postgres_schema.py`) and try the next candidate (unit-tested so wrapping never drops non-retryable). `5xx`, timeouts, and `429` retry via Temporal backoff; if retries exhaust, record **nothing permanent** so the next refresh retries cleanly. *(Open pre-launch check: test whether MAL, AniList, or Kitsu replace artwork at the same URL; only add conditional `ETag`/`Last-Modified` checks if one does.)* (ECHO-248, ECHO-253)
   - **Storage, metadata boundary & `VectorService` unification (`F-07`):** `PostgresService` owns **`mirrored_image(source_url PK, sha256, ext, byte_size, width, height, status, mirrored_at)`** and `RecordMirroredImage` (bumping referring works' versions and writing `anime.updated` in the same transaction), and returns pure metadata **`MirroredImageRef { sha256, ext, width, height }`** on read RPCs (zero CDN hostnames, layout presets, or signing keys in `PostgresService`). `VectorService` drops `ImageDownloader` provider fetches and reads mirrored objects with **read-only** `echora-media` S3 credentials (`update_service` holds **read-write**; both in the secrets plan), and computes `image_embed_hash` over the mirrored keys (see [[event_driven_architecture|Event-Driven Architecture]]). (ECHO-248, ECHO-257)
   - **Launch readiness gate (no placeholders at launch):** All Milestone 1 anime with available cover URLs complete mirroring before launch (`AnimeCard.cover: MediaImage` stays nullable in GraphQL for ongoing edge cases; provider URLs never reach browsers). (ECHO-253)

---

## Related Documentation

- [[temporal_infrastructure|Temporal Infrastructure]] — Temporal server setup, priority and fairness settings
- [[event_driven_architecture|Event-Driven Architecture]] — The outbox and the NATS notices sent after an entity changes
- [[event_schema_specification|Event Schema Specification]] — The gRPC methods each activity calls
- [[ingestion_pipeline|Ingestion Pipeline]] — How a seed release becomes works

---

**Status**: Active | **Last Updated**: 2026-12-28
