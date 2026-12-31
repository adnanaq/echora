---
title: Ingestion Pipeline
date: 2026-11-15
tags:
  - services
  - ingestion
  - pipeline
  - enrichment
status: planned
related:
  - "[[update_service]]"
  - "[[event_driven_architecture]]"
  - "[[event_schema_specification]]"
  - "[[Database Schema]]"
  - "[[Architecture Index]]"
---

# Ingestion Pipeline

## Overview

Ingestion fills the catalogue from a seed release, the offline anime database. It has four steps:

1. **Clean the seed.** Seed cleaning decides which provider pages make up each work, and sends what the rules cannot settle to review. (~~ECHO-92~~)
2. **Load the works.** A Temporal workflow turns the cleaned seed into works and page links in PostgreSQL. (~~ECHO-120~~)
3. **Enrich each new work.**
   - The same `RefreshAnimeWorkflow` that keeps works current fetches every page of a new work, merges it and saves it. (~~ECHO-111~~)
   - Each episode the work lists then gets its own first refresh. (~~ECHO-112~~)
4. **Load the characters.** A character list is built from every work's character lists on each provider, deduplicated across providers, and loaded with `CreateCharacter`. Each new character gets its own first refresh, whose merge reads the works it appears in from its own pages. (ECHO-135) (~~ECHO-112~~)

There is no separate ingestion service and no separate enrichment path. A first enrichment is a refresh in which every page is due, so ingestion and updates share one code path, one set of provider rate limits and one history in Temporal. See [[update_service|Update Service]]. (~~ECHO-111~~)

Seed cleaning is temporary. Once discovery finds new works and pages directly from providers, the seed and `libs/seed_cleaning` are removed, and discovery feeds the same load step. `libs/work_matching`, which decides which pages belong to one work, stays: discovery uses the same rules. (P-ECHO-8)

```mermaid
flowchart TD
    seed["Seed release"]
    cleaning["1. Seed cleaning (StartSeedCleaning)
    fetch pages, place entry groups, add linked pages"]
    review["Review page
    answers to review cases"]
    cleaned["cleaned_seed.jsonl
    release plus corrections"]
    seedwf["2. LoadSeedReleaseWorkflow
    create works, relink moved pages"]
    links[("PostgreSQL
    works and page links")]
    refresh["3. RefreshAnimeWorkflow per work
    every page due"]
    saved[("PostgreSQL
    pages and merged works")]
    events["NATS anime.created
    episode.created · character.created"]
    charlist["4. Character list
    works' character lists, deduplicated"]
    charload["CreateCharacter, then
    RefreshCharacterWorkflow per character"]

    seed --> cleaning
    cleaning <--> review
    cleaning --> cleaned
    cleaned --> seedwf
    seedwf --> links
    seedwf -->|new and changed works| refresh
    refresh --> saved
    saved -->|stored works| charlist
    charlist --> charload
    charload --> saved
    saved -->|outbox| events

    classDef clean fill:#e8eaf6,stroke:#9fa8da,color:#1f1f1f
    classDef load fill:#e1f5ff,stroke:#90caf9,color:#1f1f1f
    classDef enrich fill:#e8f5e9,stroke:#a5d6a7,color:#1f1f1f
    class seed,cleaning,review,cleaned clean
    class seedwf,links load
    class refresh,saved,events,charlist,charload enrich
```

---

## 1. Clean the Seed

`EnrichmentService/StartSeedCleaning` runs `libs/seed_cleaning` on a downloaded seed release. It fetches every page of the release, and every page those pages link that no entry holds, then applies the `libs/work_matching` rules:

- **Doubled providers.** An entry listing two pages of one provider is split into the works those pages belong to.
- **Split works.** Entries that may be one work told apart by a provider are grouped, and each page is placed in a work or as a partial source.
- **Linked pages.** A page an entry links, but no entry holds, is added to the entry when the rules confirm it.
- **Searched pages.** No release lists AnimeSchedule, so it is searched with each entry's MAL, AniList or AniDB page. Once both steps above are done, each page found is checked like a linked page and added to the entry's sources when the rules confirm it. (~~ECHO-170~~)

What the rules cannot settle becomes a review case, answered on the review page. Answers are kept across runs and seed releases. The result is a list of seed corrections, and the cleaned seed is the release with those corrections applied. The release itself is never edited.

~~The review page reads the whole review file three times for every saved answer, which takes 83 ms with 2,068 cases. Only the read under the file lock is needed. The run summary is read again on every page load. (ECHO-322)~~

The run ends by writing the cleaned seed to `cleaned_seed.jsonl` in its data folder, one line per work with its source page keys and its partial-source page keys (`work_matching.WorkPageKeys`). Entries keep the seed's order, an entry left without pages is dropped, and new entries come last. That file is what the load step reads, and discovery feeds the load works of the same shape. (~~ECHO-92~~)

Right after the cleaned seed, the run writes its SHA-256 hash to `cleaned_seed.jsonl.sha256` beside it, in the format `sha256sum` writes and checks, so the load starts from the file a finished run wrote. `work_matching.write_work_page_keys_file` writes both, so discovery writes the load's file the same way. (~~ECHO-120~~)

An entry with an unsettled review case is held back from the file. An unsettled case is one that neither its own answer nor a previous answer seeing every page places. The entry may still be a season, a duplicate or part of another work, so loading it would create a work that a later answer has to merge away. An entry that may be one work with a held entry, by title or link, waits with it, so the two are never written apart. Seed entries that share their reference page contradict each other about which work the pages belong to, so they are held back until a release lists the pages once. Once the case is answered, the next run writes the entry as the answer places it. The run lists each held-back entry with the cases holding it in `review_run.json` and its log. The rule lives in `libs/work_matching` (`find_held_back_entries`), so discovery holds back its unsettled works the same way. Two runs with the same release and the same answers write byte-identical files. (~~ECHO-66~~)

The details of each step are in the `libs/seed_cleaning` and `libs/work_matching` READMEs.

---

## 2. Load the Works

A `LoadSeedReleaseWorkflow`, with the workflow ID `seed-release`, loads one cleaned seed file. Its conflict policy is `FAIL`, so a second load is refused while one runs. The workflow receives only the file's key in the seed store and its hash, never its contents, since a seed of tens of thousands of works is far beyond Temporal's 2 MB payload limit. The operator starts the load with the hash from `cleaned_seed.jsonl.sha256`. Every activity that reads the file computes its hash again and refuses a file whose hash differs, naming both hashes, so a seed-cleaning run that rewrites the file during the load stops it. (~~ECHO-120~~)

```bash
# Direct Temporal CLI (note --fail-existing so a concurrent second start is refused)
temporal workflow start --namespace echora-dev --task-queue update-service \
  --type LoadSeedReleaseWorkflow --workflow-id seed-release \
  --id-conflict-policy Fail --fail-existing \
  --input '{"seed_key":"cleaned_seed.jsonl","seed_sha256":"<hash from cleaned_seed.jsonl.sha256>"}'

# Or via update_service CLI (sets SEED_LOAD_WORKFLOW_ID and WorkflowIdConflictPolicy::Fail)
update_service start-seed-load cleaned_seed.jsonl <hash from cleaned_seed.jsonl.sha256>
```

The worker reads the cleaned seed and writes the plan through the `object_store` crate, set by `SEED_STORE_URL`, so the workflow names files by key and never by a path on one machine. Today the URL names the seed-cleaning folder, which `update-service` mounts at the same path as `enrichment-service` (`/app/data/seed_cleaning`), and both run as the same user, so either can read what the other writes. Moving to object storage changes the URL and the credentials, not the workflow. (~~ECHO-120~~)

**A release only adds and moves.**

- The load keeps a work or a page missing from a new release as it is, since the seed is one source among several. A page is found to be gone only when a refresh hears so from its provider (see [[update_service#How a Refresh Runs|Update Service]]). (~~ECHO-120~~)
- ~~The seed-load methods of the PostgreSQL Service never remove a page because a release no longer lists it. A page leaves a work only by a move, or by being confirmed dead. (ECHO-107)~~
- A release adds new works and pages, and moves a page when seed cleaning and its review answers place it in a different work. (~~ECHO-120~~)
- A release replaces a page in one case. When a stored work's line lists another page of a provider than the one the work holds, no line lists the held page, and the provider has confirmed the held page missing or dead (`provider_page.is_dead` or `missing_since IS NOT NULL`), the held page was renamed, as Anime-Planet does when it changes a slug. Every link naming the old page key moves to the new one, and the old page stays stored with no work. If the held page is still live, it is demoted to a partial source instead of destructively renamed. (~~ECHO-120~~)

The load runs in two passes, so the order of lines in the file cannot change the result:

1. **Plan.** One activity reads the whole file, decides per line and writes the plan to `seed_load_plan.jsonl` beside the cleaned seed in the seed store. A plan for tens of thousands of works is far past Temporal's 2 MB payload limit, so only the plan's key, hash, ETag (when the store returns one) and item counts pass through Temporal. Each apply and refresh batch reads only its sequential byte slice with a conditional `If-Match` check against the plan ETag (falling back to full-file SHA-256 verification when the store returns no ETag), so large plans are read in O(N) total bytes rather than re-read on every batch. The plan is written once and never changed during the load; the workflow keeps its item and byte offsets in the plan, and the next load writes it again. (~~ECHO-120~~)
   - ~~The stored work of every page key comes from `PostgresService.FindEntitiesByPages`, which returns each stored page's entity, its role and the entity's version. (ECHO-107)~~
   - The plan also reads every source page of each stored work the seed touches with `PostgresService.ListAnimeSourcePages`, 1,000 works per call, along with `is_missing_or_dead` from `provider_page`, and reads the links of unlisted missing/dead pages, so it sees what a work holds beyond the listed pages and only renames pages confirmed missing or dead. A work holds one source page per provider, and a work is deleted only when it has no source page left. (~~ECHO-120~~)

   Each line is decided this way:
   - **Which work a line is.** Each stored work goes to at most one line, the line listing most of its source pages. Ties go to the line whose smallest source page key sorts first, then to the smaller work ID. A line left without a stored work is a new work with a UUIDv7: if it has unowned source pages it is created via `CreateAnime`; if it is a pure split (all of its source pages are moving off other stored works) it is created atomically inside its `RelinkPages` call via `create_anime_ids`, so no 0-source-page work is ever left behind if the load stops between phases. (~~ECHO-120~~)
   - **New pages.** The line's pages its work does not hold yet, source and partial-source pages alike, are linked to it with `RelinkPages`. (~~ECHO-120~~)
   - **Moves.** A source page another work holds moves to the line's work. A work left with no source page by the moves was merged into the work that took most of its pages, and is deleted with `merged_into_anime_id`. The version `DeleteAnime` checks is read with `LoadRefreshState` right before the delete (avoiding full-record hydration), since `CreateAnime` and `RelinkPages` raise a work's version both when it loses a page and when its relation comes to point at a different work, so the plan cannot count the raises. A delete that returns `ABORTED` loads and tries again, and `NOT_FOUND` from `LoadRefreshState` on a retried delete counts as done, since `LoadRefreshState` skips deleted works. (~~ECHO-120~~)
   - **Renames.** When the line lists another page of a provider than its work holds, no line lists the held page, the held page is confirmed missing or dead (`is_missing_or_dead`), and no work holds the line's page as a source, the provider renamed it. `RelinkPages` moves every link naming the old page key to the new one: the work's source or partial-source link, the relations other works store by that page, and the appearances characters store by it. (~~ECHO-120~~)
   - **A held page that no longer fits.** When the line's work takes a page of a provider it already holds another source page of, and the held page is neither confirmed-missing/dead for a rename nor taken by another line, the held page becomes a partial source of the work, so the work keeps one source page per provider and the page stays linked. A page the line lists as a partial source that its work holds as a source is demoted the same way. (~~ECHO-120~~)
   - **A page the line no longer lists** stays with its work. (~~ECHO-120~~)
2. **Apply, in a fixed order.** The workflow applies the plan in the order below, a batch of 500 items per activity, and continues as new between batches, so no page is ever linked as a source of two works at once. (~~ECHO-120~~)
   - ~~`CreateAnime` creates the new works with `merged_at` empty, their pages linked before they are fetched, hidden from reads until their first merge. (ECHO-107)~~
   - ~~`RelinkPages` then applies the moves in page-key order. (ECHO-107)~~
   - Links and moves that share a work (including `create_anime_ids` for pure splits) go in one `RelinkPages` request, since a move into a work and a move out of it of one provider must reach PostgreSQL together. Each rename goes in a request of its own. Requests run in page-key order. (~~ECHO-120~~)
   - ~~`DeleteAnime` removes the works the moves emptied. (ECHO-107)~~
3. **Refresh.** The workflow starts the refreshes through `start_entity_workflows` with `RefreshTrigger = 'seed'`, for every work that is new, or gained, lost or renamed a page, and every work holding a renamed page as a partial source. A new work's refresh is started, and a stored work's refresh is sent `merge_requested` with signal-with-start, so a refresh it already runs merges the change. A work an interrupted attempt created is never left without its refresh: its `next_refresh_at` is empty, so the daily sweep finds it due first under bulk capacity, without escalating newly created works into the priority-2 requested-merge pass. See [[update_service#Starting other workflows|Update Service]]. (~~ECHO-120~~)
   - A stored work whose pages a move changed keeps the merge request that move set, so a load that stops before its refresh step still leaves the work to the 15-minute requested-merge pass. While the load waits at its cap before reaching that work, the pass may refresh it first with `RefreshTrigger = 'review'` at priority 2, and the load's own signal then finds nothing new to merge. This is accepted, since it touches only the first refresh of the stored works a release changes, the pass keeps at most 500 of its refreshes open, and later refreshes come from the sweep as usual. (~~ECHO-120~~)

The load leaves unchanged works alone. (~~ECHO-120~~)

The daily sweep keeps them current. (~~ECHO-117~~)

- **Bounded.** Before each batch of refresh starts, the workflow checks remaining capacity through the shared `count_remaining_bulk_capacity` activity and waits until fewer than `MAX_PENDING_BULK_REFRESHES` (500) of its refreshes are still running, counted by the search attribute `RefreshTrigger = 'seed'`, and until fewer than 500 of the `RunAgentBranchWorkflow` runs its refreshes started are open, counted the same way, see [[agent_service#First fill|Agent Service]]. The second count is zero until the Agent Service exists. It continues as new between batches, so its own history stays small. (~~ECHO-120~~)
- **Shares the providers fairly.** Its refreshes run with priority 3 and the fairness key `seed`. (~~ECHO-120~~)
  - The provider queues order work by priority and fairness, so works users open still go first, and the daily sweep keeps its share of every provider. See [[update_service#Provider rate limits|Update Service]]. (~~ECHO-113~~)
- **Safe to run again.** A retried or repeated load changes nothing the second time, and loading the same file again gives an empty plan. (~~ECHO-120~~)
  - ~~`CreateAnime` skips a work an earlier attempt already created, and the other seed-load writes are safe to repeat. (ECHO-107)~~
- **Scale.** The plan's lookups are batches of 1,000 pages or works, and creates run 500 works per transaction, so no request reads or writes the whole seed. The plan step holds every listed page's owner in memory, which grows with the seed; every other step reads only its batch. (~~ECHO-120~~)

---

## 3. Enrich Each New Work

The `RefreshAnimeWorkflow` of a new work finds every page due, since none has been fetched into PostgreSQL yet:

1. `refresh_page` runs once per page, on that provider's task queue. (~~ECHO-111~~)
   - ~~`EnrichmentService.FetchPage` fetches the page. (ECHO-99)~~
   - ~~`PostgresService.StorePage` stores it. (ECHO-97)~~
2. `merge_anime` runs once. (~~ECHO-111~~)
   - ~~`PostgresService.LoadAnime` loads the work's pages. (ECHO-98)~~
   - ~~`EnrichmentService.MergeAnime` merges them, and gives each episode the pages list a UUIDv7. (ECHO-105)~~
   - ~~`PostgresService.SaveAnime` saves the work. (ECHO-98)~~
   - ~~The same save creates the new episodes. (ECHO-103)~~
3. ~~`SaveAnime` saves the work and writes `anime.created` to the outbox in the same transaction. (ECHO-98)~~
   - The vector service indexes the work from that event. (ECHO-114)
4. The workflow starts a `RefreshEpisodeWorkflow` for each new episode, which fetches its own pages and sends `episode.created`. (~~ECHO-112~~)

The work's refresh creates no characters. They are loaded on their own, below.

---

## 4. Load the Characters

> **Linear:** ECHO-135

Characters have their own list, as works have the cleaned seed. Every provider with characters has a list of a work's characters, and each entry links to the character's own page:

| Provider | A work's character list |
|---|---|
| MAL | `/anime/{id}/{slug}/characters` |
| AniList | the work's `characters` connection |
| Kitsu | the work's media-characters |
| AniDB | the `<characters>` block of the work's XML |
| Anime-Planet, aniSearch | the work's characters page |

1. **Build the list.** Every work's character lists are read, each character page is kept once, and pages of one character on different providers become one entry: matched by name and role within one work's lists, with Jev deciding unclear pairs and an uncertain pair going to review as `character_match`. The list is written as a JSONL file. (ECHO-135)
   - **Later:** measure how many pairs reach Jev for the works with the largest casts, and how often a character appearing in several works is matched differently in each. Comparing every character of one provider with every one of another gives 96,866 pairs for *One Piece* on MAL and AniList alone (119 and 814 characters).
2. **Load it.** `CreateCharacter` creates each new character with its name and page links. A page that already belongs to a character links the entry's other pages to that character instead, so a repeated load creates nothing twice. (ECHO-135)
3. **Refresh.**
   - Each new character's `RefreshCharacterWorkflow` fetches its own pages, merges them and saves it. (~~ECHO-112~~)
   - ~~The merge reads the works the character appears in, and its role in each, from its own pages. (ECHO-110)~~
   - ~~`SaveCharacter` stores the merged character and sends `character.created`. It stores the works it appears in by each work's page, so the character joins every stored work whose page it names. (ECHO-104)~~

Discovery adds characters the same way. A pass runs once a day over the works added or refreshed since the last one, so an airing work's character list is read about once a week, right after its weekly refresh. It creates the characters whose pages no character holds yet, and sends a known character a refetch when a work lists it that its appearances do not name yet. (ECHO-135)

A full seed load starts tens of thousands of these workflows. They share the provider task queues and their rate limits with the daily sweep and with entities users open. A large load therefore takes as long as the slowest provider's pacing allows, without ever exceeding it. (~~ECHO-113~~)

---

## Before the Real Load

These change what the load stores, so they come first. Doing them later means fetching pages again or changing stored rows. See [[Database Schema#Ready now, built later|Database Schema]] for the full list.

- **Before the full seed load:**
  - ~~The AniList fetch asks for each tag's `rank` and spoiler flags (`_MEDIA_FIELDS` in `anilist_fetcher.py`). Otherwise every AniList page is fetched again. (ECHO-216)~~
  - ~~The word key rule gives words such as `virus` and `viruses` one key, and themes get a key. Otherwise keys that are already stored change. (ECHO-225)~~
- **Before the characters are loaded:** character fields and sections are rows (ECHO-217). Otherwise every loaded character has to be moved. That is also before launch, since the anime page shows its cast.

---

## Where It Stands

What exists today, and what the plan above still needs:

- **Enrichment reads the raw seed.** `scripts/run_enrichment.py` reads `assets/seed_data/anime-offline-database.json` directly, one entry at a time, and writes per-agent folders under `temp/`. The script is removed once the new methods replace it. (ECHO-123)
  - ~~The merge (`merge_provider_records`) has no command-line entry point, derives the work's ID from its source URLs, reads `sources` from the offline database entry and merges provider synopses. All three change when `MergeAnime` is built. (ECHO-105)~~
- **Pages are fetched twice.** Seed cleaning fetches pages for their details (titles, type, links, episode counts) and keeps them in `data/seed_cleaning/provider_pages.jsonl`. Enrichment fetches the same pages again for their full responses. The shared HTTP cache serves the second fetch while its entries last, and the planned `StorePage` makes PostgreSQL the one page store. (~~ECHO-97~~) (~~ECHO-111~~)
- **The planned methods do not exist yet.** `EnrichmentService` has only `Health` and `RunPipeline`.
  - `FetchPage` and the merge methods are planned. (P-ECHO-11)
  - The PostgreSQL Service is planned. (P-ECHO-10)
  - The Temporal workflows are planned. (P-ECHO-12)
- **Seed-cleaning files live in a host folder.** `data/seed_cleaning/` is mounted into the containers, so it outlives a container or a Docker volume but not the host's disk, and it reaches only the containers on that host. Once the catalogue platform is built, development and production move to self-hosted SeaweedFS, an S3-compatible store every replica of every service reaches by key. MinIO's free edition is archived, and its successor AIStor is free only on one node under a proprietary licence. The load then needs only a new `SEED_STORE_URL`, and seed cleaning writes `cleaned_seed.jsonl` and its checksum to the store; its working files can stay local.
- **Episodes and characters** are processed by the stage 2 and stage 5 scripts (`process_stage2_episodes.py`, `process_stage5_characters.py`), which are removed afterwards. (ECHO-123)
  - ~~Episode processing moves into `MergeEpisode`. (ECHO-109)~~
  - ~~Character processing moves into `MergeCharacter`. (ECHO-110)~~
- ~~**Failed calls retry at the same moment.** The shared retry helper waits exactly 1, 2 or 4 seconds, so callers that fail together also retry together. The provider word maps are built again for every lookup. (ECHO-323)~~
- **`utils/deduplication.py` in `libs/enrichment` has no caller.** Its semantic functions are removed first (ECHO-148). Only a test and the package's `__init__.py` use the other two, so the whole file can go.

### Not measured yet

- **Page pairs for Jev.** `suggest_stored_page_answers` looks up every pair of a case's pages. Check whether pairs of two pages that are both already placed can be left out without changing a suggestion.
- **Large cases in the split check.** `_is_tied_together` checks every entry again for each entry it reaches. Time it on the cases with the most entries.
- **Shared cache misses.** Several callers that miss the same key in `result_cache.py` at once each fetch it, and large batch reads and writes are not split. Count how often this happens in a full load.

### Small speed gains for later

- **Review page choices.** `list_group_page_choices` takes 38 ms for the largest case and 0.05 ms for a typical one. Working out the pages of each work and provider once took 2 ms, with the same choices for all 705 cases. Do it if large cases become common.
- **Page key cache.** The cache of `resolve_page_key` holds 65,536 of 192,859 addresses and never hits on a second pass. A cache of 262,144 cut that pass from 239 to 39 ms.
- **Reference page key.** `WorkEntry.reference_page_key` is computed again on every read. Reading it once per entry saves 160 ms over the whole seed.

### Kept simple on purpose

- **Request pacing.** `NetworkRequestPacer` keeps one timestamp for each provider. A queue or timing wheel would add code and no speed.
- **Part pages of a split work.** `_list_covering_runs` in `covered_part_pages.py` tries every run of part pages, since one split work has only about 2 to 6 of them.
- **Provider loops in the merge.** `page_sources.py` and `link_rules.py` use nested loops over one work's pages, at most about 12 providers and 20 addresses.
- **Merging and matching.** `cast_proto_mapper.py`, `anime_proto_mapper.py`, `episode_reference_merger.py`, `previous_answers.py` and `comparable_title.py` already look entries up by key, so their cost grows with the number of entries and not with the number of pairs.

---

## Configuration

Ingestion has no settings of its own. It uses the settings of the services it runs through:

- seed cleaning's command-line options and `--data-dir`, in the `libs/seed_cleaning` README,
- the Temporal, refresh and `MAX_PENDING_BULK_REFRESHES` settings in [[update_service#Configuration|Update Service]],
- the enrichment settings in `libs/common/src/common/config/`.

---

## Related Documentation

- [[update_service|Update Service]] — The refresh workflows that enrich every work, episode and character
- [[event_driven_architecture|Event-Driven Architecture]] — The outbox and `anime.created`
- [[event_schema_specification|Event Schema Specification]] — The gRPC methods each step calls
- [[Database Schema|Database Schema]] — Provider pages, works and their links
- `libs/seed_cleaning/README.md` and `libs/work_matching/README.md` — Seed cleaning and the matching rules

---

**Status**: Planned | **Last Updated**: 2026-11-15
