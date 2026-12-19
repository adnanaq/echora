# seed_cleaning

Repairs the seed before enrichment reads it. It fetches every page of a seed
release, and every page those pages link that no seed entry holds, so the
`work_matching` rules can decide from their links. Then it finds the seed
entries that need checking and writes the result as seed corrections:

- where each page of an entry group ends up: an entry with a doubled provider,
  or entries that may be one split work;
- which pages, linked from an entry but held by no seed entry, are added to it.

Whatever the rules cannot settle goes to the review file for a person. The
downloaded seed release is read and never changed; the run ends by writing
the cleaned seed, the release with every correction applied, to a file of its
own. The library is deleted once
discovery replaces the seed; `libs/work_matching` stays.

## Contents

- [Terms](#terms)
- [The run](#the-run)
- [Entries to check](#entries-to-check)
  - [Split-work candidates](#split-work-candidates)
- [Fetching pages](#fetching-pages)
- [Placing entry groups](#placing-entry-groups)
  - [Second pass](#second-pass)
  - [Seed corrections](#seed-corrections)
  - [Correction rules](#correction-rules)
  - [Lines of the corrections file](#lines-of-the-corrections-file)
  - [Corrected entries](#corrected-entries)
- [Adding linked pages](#adding-linked-pages)
  - [Linked-page rules](#linked-page-rules)
  - [Every linked-page scenario](#every-linked-page-scenario)
- [Adding searched pages](#adding-searched-pages)
- [Running it](#running-it)
  - [AniDB limits](#anidb-limits)
  - [Output files](#output-files)

## Terms

The matching terms (work, provider page, page key, current key, reference page,
doubled provider, split work, linked page, partial source) are defined in the
`work_matching` README, under [Terms](../work_matching/README.md#terms). This library adds:

| Term                         | Meaning                                                                                                                                                                               |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Entry to check**           | A seed entry with a doubled provider, or one of a group of split-work candidates.                                                                                                     |
| **First pass, second pass**  | The two rounds of a run. The first places the entries with a doubled provider and adds linked pages; the second groups split-work candidates on the entries as the first leaves them. |
| **Corrected seed**           | Every work entry as the first pass's corrections leave it, with how corrections name each entry (its seed entry or new entry key) and each page (the seed entry listing it).          |
| **Entry without a MAL page** | A seed entry listing no MyAnimeList page. The pages it links are checked for adding, since a missing MAL page matters most there.                                                     |
| **Seed correction**          | One change to the seed, by page: where a page of an entry ends up, or a page added to an entry (`SeedCorrection`). Corrections are rebuilt on every run.                              |
| **Provider page store**      | `data/seed_cleaning/provider_pages.jsonl`: every fetched page's details, kept beyond the 7-day HTTP cache, so a rerun fetches only what is missing.                                   |
| **Review file**              | `data/seed_cleaning/review.jsonl`: one case per decision left to a person, with the answers kept across runs.                                                                         |
| **Unsettled case**           | A review case that neither its own answer nor a previous answer seeing every page places (`work_matching.ReviewCase.is_settled`). Its entries wait for the answer.                    |

## The run

`EnrichmentService/StartSeedCleaning` runs these steps in order: a fetch, two
passes, then the searched pages, followed by `AgentService/JudgeOpenCases` for
open cases. With
`no_fetch=true` it skips the fetch and works from the pages already stored.

```mermaid
flowchart TD
    seed["Downloaded seed release"]
    store[("Provider page store")]
    answers[("review.jsonl answers kept from earlier runs")]

    subgraph fetch["Fetch"]
        direction TB
        fetch_seed["1. Fetch every seed entry's own pages"]
        fetch_linked["2. Fetch unheld linked pages, search AnimeSchedule, and fetch newly linked pages"]
        fetch_seed --> fetch_linked
    end

    subgraph first["First pass"]
        direction TB
        list["3. List entries with a doubled provider and entries without a MAL page"]
        doubled["4. Place doubled-provider entries by the rules, an answer, or a previous answer"]
        decide["5. Decide each page those entries link"]
        list --> doubled --> decide
    end

    subgraph second["Second pass"]
        direction TB
        corrected["6. Build the corrected seed (excluding entries with an unsettled case)"]
        candidates["7. Find split-work candidates by title and link"]
        split["8. Place candidate groups by an answer or a previous answer"]
        corrected --> candidates --> split
    end

    subgraph searched["Searched pages"]
        direction TB
        searched_decide["9. Decide each entry's searched pages on the entries as both passes leave them (excluding entries with an unsettled case)"]
    end

    seed --> fetch --> first
    first -- "corrections and open cases" --> second
    second -- "corrections and open cases" --> searched
    fetch -. "pages" .-> store
    store -. "pages" .-> first
    store -. "pages" .-> second
    store -. "pages" .-> searched
    answers -. "read" .-> first
    answers -. "read" .-> second
    answers -. "read" .-> searched
    answers -. "read" .-> write
    first -- "cases and corrections" --> write
    second -- "candidates, cases, and corrections" --> write
    searched -- "cases and corrections" --> write
    write["10. Attach remaining previous answers and write entries_to_check.json, review.jsonl, corrections.jsonl, cleaned_seed.jsonl (holding back entries with an unsettled case) with its hash file, and review_run.json"]
```

Solid arrows give the order of the steps; dotted arrows are what the steps
write to and read from the store and the review file:

- Steps 1 and 2 add pages to the store; the passes only read it.
- Steps 4, 5, 8 and 9 read the answers kept in `review.jsonl`. Steps 4 and 8
  also give a case a seed release renamed the answer of the case it replaces,
  which keeps placing the pages it saw (see [Placing entry groups](#placing-entry-groups)).
- Step 10 reads them once more, to show a previous answer neither pass took on
  a case of another kind, such as a split-work group the release merged into
  one entry with a doubled provider.
- Step 6 reads the downloaded seed again, to rebuild the entries the first
  pass's corrections change.
- Step 10 writes every step's results: the first pass's cases and
  corrections, the candidate groups, the second pass's cases and corrections,
  which stand in for the first pass's, and the searched pages' cases and
  corrections.

Fetch:

1. **Fetch every seed entry's own pages:** every page of a provider with an enrichment helper. Split works are found by links, and a link is only seen when the store holds the page carrying it. See [Fetching pages](#fetching-pages).
2. **Fetch every linked page no seed entry holds**, for every entry, and the current key of any linked page fetched under another spelling. Deciding a linked page needs its details, and discovery will read the same pages. **Then search AnimeSchedule** through each entry's MAL pages (else AniList, else AniDB), and fetch the linked pages the found AnimeSchedule pages add. The searches come last because they are the slow part (about 12 hours over a release) and the passes need the linked pages more.

First pass:

3. **Drop dead pages, then list the entries.** Every page its provider says does not exist is dropped from its entry, and the entries are checked without those pages, so a dead page never makes a doubled provider or reaches review. Then the entries with a doubled provider, and the entries without a MAL page, are listed. See [Entries to check](#entries-to-check).
4. **Place the doubled-provider entries:** each entry is one group, placed by the rules or by one review case. See [Placing entry groups](#placing-entry-groups).
5. **Decide the pages the placed entries and the entries without a MAL page link:** add, review, or leave out (not found, or already held under another address). See [Adding linked pages](#adding-linked-pages).

Second pass:

6. **Build the corrected seed** from the first pass's corrections, and leave out the entries of every unsettled case and the entries waiting on them. See [Second pass](#second-pass).
7. **Find split-work candidates** among those entries, by title and by link. See [Split-work candidates](#split-work-candidates).
8. **Place the candidate groups:** every group is one review case.

Searched pages:

9. **Decide each entry's searched pages** (AnimeSchedule) by the linked-page rules, on the entries as both passes' corrections leave them. An entry holding a page of an unsettled doubled-provider or split-work case is left out. See [Adding searched pages](#adding-searched-pages).

10. **Write** `entries_to_check.json`, `review.jsonl` and `corrections.jsonl`, the second pass's corrections standing in for the first's, then `cleaned_seed.jsonl`, every entry as all the corrections leave it except the entries an unsettled case holds back, and right after it its hash in `cleaned_seed.jsonl.sha256`, then `review_run.json`, what the run did, and log the counts. See [Output files](#output-files).

Each step is described below.

## Entries to check

| Entries to check          | Found by                                                                                                                                  | Why                                                                                                                                                                                                     |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Doubled provider**      | An entry with pages of one provider carrying more than one id. Simkl and AnimeCountdown count as one provider.                            | The same rule `decide_doubled_providers` uses (`find_doubled_provider_page_keys`), so exactly the pages it decides are checked.                                                                         |
| **Split-work candidates** | Entries matching by title, type, year and season, or tied by a link, joined into groups. Found in the second pass, on the corrected seed. | A site often adds a page before the seed joins it to the work's main entry, so the page becomes an entry of its own. Seasons and parts often carry titles of their own, so links find what titles miss. |

### Split-work candidates

A split-work match needs:

- the title lookup of the known work entries to find one entry for the other:
  title equal once case, punctuation, accents and season wording are folded,
  same type, and equal years or a missing year. A missing year matches because the small entry
  of a split work usually has none yet;
- seasons equal, next to each other, or one missing. Seasons far apart are
  different works ("Gelpiyo", winter and fall); neighbouring ones go either way.

Two entries are also candidates when they are tied by a link
(`find_split_work_links`):

| Link                                                                                                                    | Ties the entries | Why                                                                                                                                                      |
| ----------------------------------------------------------------------------------------------------------------------- | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A fetched page of one entry, or a page searched by one of its pages (AnimeSchedule), links a page the other entry holds | yes              | Seasons and parts link the work's main entry even when their titles differ.                                                                              |
| Both entries hold their own MAL page                                                                                    | no               | A work holds one page of each provider, so two MAL pages are two works and a review would always answer "separate".                                      |
| The linking page links two or more pages of one provider                                                                | no               | Such a page covers several works, such as an anthology.                                                                                                  |
| The linked page is linked from two or more entries holding their own MAL page                                           | no               | Such a page covers several works, such as AniDB's single page for a series and its specials; tying through it would chain separate works into one group. |
| The linking page is dead                                                                                                | no               | Its links cannot be read.                                                                                                                                |

An entry holding a page that covers several works, and no MAL page itself,
forms a group with the MAL entries linking that page, when no title or link
already groups it. Under MAL's division the page belongs to none of those
works, so the reviewer decides whether the entry stays its own work or merges
into one of them.

Two entries a first-pass answer separated, by moving a page from one into the
other, are never joined by their own title match or link. A part answered
`work 2` becomes a new entry that links the entry it left, and grouping the
two would ask the reviewer the same question again (_Cosmic Break_). A third
entry matching both can still bring them into one group, since that entry may
be one work with either of them.

Entries joined through a shared match, link or several-works page form one
group, which keeps every title match and link as its evidence
(`candidate_evidence`), and is flagged when a page tying it is also linked from
entries outside it. A group found by title alone is then judged by the
providers that list its entries apart, holding different pages of the provider
in two or more of its entries. Entries listing the same page are tied by it,
not listed apart. A group with a link is kept whatever they share, since the
link is evidence enough to ask a person:

| Providers listing the entries apart | Group                                                      | Why                                                                                                           |
| ----------------------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| none                                | kept, marked when exactly one provider has a shared page   | Nothing says the entries are different works; a shared page ties them.                                        |
| one                                 | kept, marked with that provider                            | One provider listing the entries apart does not decide: such groups are sometimes one work and sometimes not. |
| two or more                         | dropped and logged                                         | Two providers each listing the entries apart points to different works.                                       |
| MAL                                 | dropped and logged                                         | A work holds one page of each provider, so entries holding different MAL pages are never one work.            |

Title, type and year only find candidates, never decide that entries are one
work: every candidate group goes to review (see
[Placing entry groups](#placing-entry-groups)). Every path a candidate group
takes is mapped in the `work_matching` README, under
[Every split-work scenario](../work_matching/README.md#every-split-work-scenario).

## Fetching pages

`ProviderPageFetcher` (in `enrichment.pipeline`, with `page_requests.py` and
`fetch_summary.py`, so discovery can reuse them) fetches each page once through the public
`ApiFetcher.fetch_all_data`, one service at a time, with characters and
episodes off, and keeps it in the provider page store. The same fetch fills the
HTTP cache enrichment reads later.

- **Which pages:** those of the providers enrichment has a helper for
  (`FETCHED_PROVIDERS`): MAL, AniList, Kitsu, AniDB, Anime-Planet, AniSearch.
  ANN, LiveChart, Simkl and AnimeCountdown have no helper. AnimeSchedule is not
  in the seed: its page is a searched page, found by searching AnimeSchedule
  with each of the entry's MAL pages (else AniList, else AniDB), and records
  that page in `searched_by`. One AnimeSchedule page searched by pages of two
  entries keeps both.
- **Every entry:** every seed entry's pages are fetched, then every page
  they link that no seed entry holds (`fetch_seed_and_linked_pages` in
  `seed_fetch.py`). Linked pages are listed only once the seed pages are
  stored, because their links are read from the stored pages.
- **Linked pages:** a linked page is known only by its key, so its address is
  built back from the key (`build_page_address`). When its fetch reports
  another current key, that key is fetched too, so the details are stored under
  the key an entry holds the page by.
- **Dead pages:** a page is stored as dead only when its provider said it does
  not exist, that is when its helper answered None. A failed fetch (a timeout,
  a block, a page that cannot be read, a service that did not run, a payload
  without an anime record) is not stored. AnimeSchedule finding nothing stores
  nothing: there is no page.
- **Retries:** a failed page is fetched once more after the rest of its
  provider's queue, so a provider that failed for a while, such as during a
  block, gets a second chance in the same run. A page failing again is retried
  on the next run.
- **Reruns:** a page already stored, or an AnimeSchedule search that found a
  page, is not fetched again. A search that found nothing is recorded with the
  release in `not_listed_searches.jsonl` and not repeated in that release: over
  a whole release such searches take about 11 hours. A new release starts with
  none recorded, so a page AnimeSchedule added since is still found.
- **New fields:** each page keeps its episode count and air dates. Pages stored
  before a field was kept get it from one `--refetch-stored` run, which fetches
  every stored page again; the cache serves pages fetched in the last week.
- **Pace:** each provider has its own queue, one page at a time, so each
  site's rate limits hold while different sites run side by side. The cache's
  network request pacer keeps a 2-second gap between one provider's requests
  that reach the network; an answer from the cache never waits, so a run over
  pages the cache holds is not slowed. The script fetches through
  `CircuitBreakerApiFetcher` (in `enrichment.pipeline`, so discovery can reuse it):
  after 10 failures in a row a provider pauses, with one probe every 30
  minutes, so a site that blocks is not sent the rest of its queue. After 6
  hours paused it is given up on: its remaining pages fail without a request
  and are retried on the next run, so a site that is gone or an address that
  stays banned cannot keep the run going. Each provider pauses, resumes and
  gives up on its own.
- **Plan and progress:** before each fetch, one line per provider gives the
  requests needed, already stored (and how many of those are dead), and still
  to fetch, so a run over a new release shows how much of it is new. During
  the fetch, each provider logs its progress every 100 requests.

The table lists every case a page fetch meets.

| Scenario                                                                                    | What happens                                                                                                                                                  |
| ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The provider returns the page's record                                                      | The page is stored with its details and links.                                                                                                                |
| The provider says the page does not exist                                                   | Stored as dead and never fetched again.                                                                                                                       |
| The fetch fails: a timeout, a block, a page that cannot be read, a service that did not run | Nothing stored. The page is fetched once more after the rest of its provider's queue; if that fails too, the failure is printed and the next run tries again. |
| The provider answers without an anime record                                                | Counted as failed; nothing stored.                                                                                                                            |
| An unexpected error in one fetch                                                            | That page fails; the other providers' queues finish.                                                                                                          |
| The page is already stored                                                                  | Not fetched again, unless `--refetch-stored` asks, which replaces its details.                                                                                |
| The provider has no enrichment helper (ANN, LiveChart, Simkl, AnimeCountdown)               | Skipped.                                                                                                                                                      |
| The same page is listed by two entries                                                      | Fetched once, and counted once.                                                                                                                               |
| AnimeSchedule finds a page through the entry's MAL page (else AniList, else AniDB)          | Stored as a searched page, recording the page it was found by; that search is not repeated.                                                                   |
| An entry with two MAL pages                                                                 | AnimeSchedule is searched once per MAL page.                                                                                                                  |
| AnimeSchedule finds nothing                                                                 | Nothing stored; the search is recorded and repeated only in the next release.                                                                                 |
| A linked page, known only by its key                                                        | Its address is built from the key (`build_page_address`), and the page stored.                                                                                |
| A linked page reports another current key                                                   | That key is fetched too, unless it is already stored.                                                                                                         |
| A linked page of a provider without a helper                                                | Skipped.                                                                                                                                                      |

## Placing entry groups

An `EntryGroup` holds the entries one review case places, with the evidence
that grouped them. The first pass makes one group per entry with a doubled
provider; the second makes one group per set of split-work candidates
(`EntryGroup.from_candidates`). Candidate groups never share an entry, and the
second pass leaves out entries with an unsettled first-pass case, so no page is
placed by two groups at once.

`correct_entry_groups` checks each group's pages as one combined entry, from
the stored pages, including the pages searched by them. When the group is a
single entry and no decision needs review, its pages are placed at once.
Otherwise the group is one review case, and its places come from the kept
answer once a person gives a valid one (see
[Placing pages](../work_matching/README.md#placing-pages) and
[Entry groups and split works](../work_matching/README.md#entry-groups-and-split-works)
in the `work_matching` README). A group of two
or more entries always goes to review. Each placed page, and each added linked
page, becomes a seed correction.

### Second pass

The second pass places entries as the first pass left them, but corrections
name the downloaded seed, from which the cleaned seed is built.
`prepare_split_work_pass` builds the corrected seed (`build_corrected_seed`),
which keeps how corrections name every entry and page, and
`correct_entry_groups` writes the second pass's corrections with it:

| Second-pass page                                    | Correction                                                                                |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| A page of a seed entry, staying                     | none, or the first pass's correction stands                                               |
| A page the first pass moved into the entry, staying | names the seed entry listing the page, and the entry it now stays in                      |
| A page joining another entry                        | names the seed entry listing the page, and the joined entry's seed entry or new entry key |
| A page the first pass added                         | stays marked added wherever it goes                                                       |

`merge_corrections` then lets each second-pass correction stand in for the
first pass's correction of the same page of the same seed entry: the second
pass placed the page where the first left it, so its correction already holds
the final place.

Seed entries that share their reference page are a seed conflict
(`index_seed_conflicts`): seed cleaning tells entries apart by their reference
page, so such entries cannot be placed, answered or written apart. They are
held back, named `seed entries sharing reference page <page key>`, until a
release lists the pages once.

Candidate groups are found among every corrected entry, held ones included.
A group holding an entry of an unsettled first-pass case or of a seed conflict
is not placed: its other entries wait, held back by the reasons holding that
entry (`work_matching.hold_back_entry_groups`), until it is settled and
the group can be placed whole. Written alone, such an entry could become a
work that the group's answer later merges away. The group is listed in
`entries_to_check.json` with the reasons it waits for. `index_holding_reasons`
joins these waiting entries' pages with the unsettled cases' pages, for the
searched pages and the cleaned seed.

### Seed corrections

Each correction is a `SeedCorrection`:

| Field                           | Holds                                                                                                                                                                                                                                   |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `entry_reference_page`          | The reference page of the seed entry that lists the page, or that an added page joins.                                                                                                                                                  |
| `page_key`, `address`           | The page as the seed entry lists it; for an added page, its current key and the seed's spelling of it.                                                                                                                                  |
| `placement_word`                | `work 1`, `work 2` and so on, `other work` or `dropped`; `null` for a dead page and for a page added only as a partial source.                                                                                                          |
| `renamed_to`                    | The current page key, when the seed lists the page under an old address.                                                                                                                                                                |
| `target_entry_reference_page`   | The reference page of the seed entry the page joins: the target of an `other work` page (its sure move, or the entry an answer names), or the entry that survives as the page's work; `null` when the page stays or starts a new entry. |
| `named_entry_page_key`          | The page key an answer named after `other work`, which the page follows wherever it ends up. `null` when no answer named a page.                                                                                                        |
| `new_entry_key`                 | The new entry the page starts or joins: pages with the same key form one new entry. `null` when the page stays or joins a seed entry.                                                                                                   |
| `is_added_page`                 | Whether the page is not in the seed and is added to the entry (see [Adding linked pages](#adding-linked-pages)).                                                                                                                        |
| `is_dead_page`                  | Whether the provider says the page does not exist, so the run drops it from its entry.                                                                                                                                                  |
| `is_dropped_page`               | Whether an answer drops the page as a duplicate page, so it leaves its entry and joins no other.                                                                                                                                        |
| `partial_entry_reference_pages` | The reference pages of the seed entries the page is a partial source of: the works it covers together with its own, from an answer's `, partial in`, or an added page's `add as partial`.                                               |
| `partial_new_entry_keys`        | The new entry keys of the new entries the page is a partial source of.                                                                                                                                                                  |
| `is_anime_id_page`              | Whether the anime id of the seed entry this added page ends in now comes from the page, so the search entry stored under the old id must be replaced (see the anime id rule under [Linked-page rules](#linked-page-rules)).             |
| `reason`                        | Why the page is placed here: the doubled-provider decision's outcome by name (`SAME_PAGE`, `PAGES_OF_OTHER_WORKS`), the linked-page decision's reason by name, or `review answer`.                                                      |

### Correction rules

The rules:

- **Final places, not steps.** A correction says where its page ends up, so
  the order corrections are applied in never matters, even when a page moves
  into an entry that is itself being corrected.
- **Rebuilt every run** from this run's decisions and the kept answers, so the
  file always matches them and needs no clean-up.
- **Pages without a place stay** as the seed lists them and get no correction.
- **Previous answers.** A case a seed release renamed, with no answer of its
  own, is placed by the answer of the case it replaces while it still holds the
  entries that answer saw (`answer_placements`). Pages and entries the release
  added stay as the seed lists them, and only entries that answer was given
  for can be the entry a work keeps. The run counts these as "open cases
  placed by a previous answer".
- **Moves.** An `other work` page joins the seed entry its sure move names
  (`UnrelatedPage.move_target_entry`): its links name exactly one seed entry,
  that entry holds no page of the same provider, and their year and type agree.
  The rules and review answers use the same target, so neither makes a new
  doubled provider; a page an answer sends to another work without a sure
  target starts a new entry.
- **Named moves.** An answer's `other work <page key>` sends the page to the
  seed entry holding that key, and the correction records that entry as
  `target_entry_reference_page` and the key as `named_entry_page_key`. The run
  looks the key up in the seed while building the case; a key no seed entry
  holds leaves the case open.
- **Following the named page.** The page belongs with the page the answer
  named, so it ends up wherever that page ends up. When the same run moves the
  named page out of its seed entry, to another seed entry or to a new entry,
  the page follows it (`follow_named_entry_pages`, run once both passes are
  merged). Otherwise the page could be left in a seed entry that no longer
  holds the named page, or alone in it.
- **Target suggestions.** Each entry group's case lists the seed entries of
  its series a page could join (`target_entry_suggestions`); a run never
  applies them.
- **Works.** A page in `work N` joins the entry that survives as that work
  (`find_surviving_entries`); without one, the pages in that work form one new
  entry.
- **Removed entries.** A seed entry every page left is removed from the cleaned
  seed, since an entry without pages is no work.
- **Renamed pages.** The old address is dropped: the entry also lists the page
  under its current address, or the rules send the entry to review.
- **Dead pages.** A page its provider says does not exist is dropped from its
  entry, and its correction records `is_dead_page`, no `placement_word` and the
  reason `dead page`. The fetch stores a page as dead only on that answer, never
  on a failed request. An entry whose every page is dead is removed. A page the
  provider deleted after its fetch stays until a new fetch of that page.
- **Partial sources.** A page an answer makes a partial source of other works
  stays where its own place puts it and also joins each of those entries'
  partial sources. A partial source is never among an entry's own pages.
- **Dropped pages.** A duplicate page an answer drops leaves its entry, and its
  correction records `is_dropped_page`. Only an answer drops a page.

### Lines of the corrections file

Lines of the corrections file, taken from real runs. Each correction is one
line in the file; here each is shown across lines.

A page the rules keep in its entry, under the address it has now:

```json
{
  "entry_reference_page": "mal:anime:127",
  "page_key": "anime_planet:anime:gate-keepers",
  "address": "https://anime-planet.com/anime/gate-keepers",
  "placement_word": "work 1",
  "renamed_to": null,
  "target_entry_reference_page": null,
  "named_entry_page_key": null,
  "new_entry_key": null,
  "is_added_page": false,
  "is_dead_page": false,
  "is_dropped_page": false,
  "partial_entry_reference_pages": [],
  "partial_new_entry_keys": [],
  "is_anime_id_page": false,
  "reason": "SAME_PAGE"
}
```

The same page's old address, dropped because the entry also lists the current
one (`renamed_to`):

```json
{
  "entry_reference_page": "mal:anime:127",
  "page_key": "anime_planet:anime:gatekeepers",
  "address": "https://anime-planet.com/anime/gatekeepers",
  "placement_word": "work 1",
  "renamed_to": "anime_planet:anime:gate-keepers",
  "target_entry_reference_page": null,
  "named_entry_page_key": null,
  "new_entry_key": null,
  "is_added_page": false,
  "is_dead_page": false,
  "is_dropped_page": false,
  "partial_entry_reference_pages": [],
  "partial_new_entry_keys": [],
  "is_anime_id_page": false,
  "reason": "SAME_PAGE"
}
```

A page the rules move to the seed entry its links name:

```json
{
  "entry_reference_page": "mal:anime:37196",
  "page_key": "anilist:anime:199801",
  "address": "https://anilist.co/anime/199801",
  "placement_word": "other work",
  "renamed_to": null,
  "target_entry_reference_page": "mal:anime:62648",
  "named_entry_page_key": null,
  "new_entry_key": null,
  "is_added_page": false,
  "is_dead_page": false,
  "is_dropped_page": false,
  "partial_entry_reference_pages": [],
  "partial_new_entry_keys": [],
  "is_anime_id_page": false,
  "reason": "PAGES_OF_OTHER_WORKS"
}
```

A page an answer moves into the entry that survives as its work (_CUE!_: the
ANN-only entry merged into the MAL entry, which is then removed):

```json
{
  "entry_reference_page": "ann:anime:24629",
  "page_key": "ann:anime:24629",
  "address": "https://animenewsnetwork.com/encyclopedia/anime.php?id=24629",
  "placement_word": "work 1",
  "renamed_to": null,
  "target_entry_reference_page": "mal:anime:43735",
  "named_entry_page_key": null,
  "new_entry_key": null,
  "is_added_page": false,
  "is_dead_page": false,
  "is_dropped_page": false,
  "partial_entry_reference_pages": [],
  "partial_new_entry_keys": [],
  "is_anime_id_page": false,
  "reason": "review answer"
}
```

A page an answer puts in a work no entry survives as, so it starts a new entry
shared by every page with the same `new_entry_key`:

```json
{
  "entry_reference_page": "mal:anime:43735",
  "page_key": "kitsu:anime:44979",
  "address": "https://kitsu.app/anime/44979",
  "placement_word": "work 2",
  "renamed_to": null,
  "target_entry_reference_page": null,
  "named_entry_page_key": null,
  "new_entry_key": "mal:anime:43735 work 2",
  "is_added_page": false,
  "is_dead_page": false,
  "is_dropped_page": false,
  "partial_entry_reference_pages": [],
  "partial_new_entry_keys": [],
  "is_anime_id_page": false,
  "reason": "review answer"
}
```

A linked page the seed lacks, added to the entry linking it; the entry's anime
id now comes from it, since it is a MAL page:

```json
{
  "entry_reference_page": "anilist:anime:163794",
  "page_key": "mal:anime:65144",
  "address": "https://myanimelist.net/anime/65144",
  "placement_word": "work 1",
  "renamed_to": null,
  "target_entry_reference_page": null,
  "named_entry_page_key": null,
  "new_entry_key": null,
  "is_added_page": true,
  "is_dead_page": false,
  "is_dropped_page": false,
  "partial_entry_reference_pages": [],
  "partial_new_entry_keys": [],
  "is_anime_id_page": true,
  "reason": "CHECKS_PASSED"
}
```

### Corrected entries

`build_corrected_entries` turns the corrections into `WorkEntry`s: each seed
entry they change, without the pages that left it and with those moved in or
added, and each new entry, with the key its pages share. An added page that a
later correction moves joins only the entry it moves to. A new entry takes its title, type, year and season
from its most trusted fetched page; a page with no fetched details only has the
entry it came from to go by, so it takes that entry's title and an unknown
type.

## Adding linked pages

Providers link pages the seed lacks, most often a MAL page linked from an
entry's AniList, Kitsu or AniDB page. `linked_page_additions` collects these
links, has them fetched, decides each with `decide_linked_page`, and writes an
addition as a seed correction or leaves a review case (see
[Linked pages](../work_matching/README.md#linked-pages) in the `work_matching` README for
the checks and the answers).

### Linked-page rules

- **Which entries:** the entries with a doubled provider and the entries without a MAL page
  (`find_entries_without_mal_page`), as the entry group corrections leave them
  (`list_entries_with_placed_pages`). An entry holding a page of an entry
  group that waits for an answer is left out until answered: its pages are not
  placed yet, so a link on one of them may belong to another work. Pages, not
  reference pages, tell the group's entries, since a second-pass case names an
  entry by its reference page after the first pass. New entries and removed entries are
  left out, since a correction must name a seed entry that still has pages.
- **Which links:** links to anime pages of providers whose pages are fetched,
  so each linked page can be checked live. ANN, LiveChart, Simkl and
  AnimeCountdown pages come from seed releases instead.
- **Spellings:** the linked pages are grouped by the current key their fetch
  reports, so the spellings of one page (a Kitsu slug and its number) are
  decided once, with every entry linking any of them. A page a seed entry
  already holds at its current key is counted as held under another address
  and not added. An addition is recorded under the current key and the seed's
  spelling of its address.
- **Waiting:** a linked page not fetched yet, or whose fetch failed, gets no
  decision; the next run fetches it again. A page the provider says does not
  exist is stored as dead and never added.
- **One step:** corrections are rebuilt from the downloaded seed on every run,
  so an added page's own links are never followed.
- **No doubled provider from answers:** two answers adding two whole pages of
  one provider to one entry add neither; the run prints both pages and a
  warning names the entry.
- **Anime id:** enrichment derives an entry's anime id from its pages: the
  first of MAL, AniList, AniDB, Kitsu, Anime-Planet and AniSearch the entry
  holds (`find_anime_id_page_key` in `enrichment.pipeline.link_rules`). An added
  page that becomes that page, such as a MAL page added to an entry holding
  only an AniList page, changes the id, and its correction says so
  (`is_anime_id_page`). The cleaned seed must then replace the search entry
  stored under the old id.
  - The mark is set after both passes, on the entries as the merged corrections
    leave them (`mark_anime_id_pages`). The second pass can move an added page,
    or move another entry's MAL page into the added page's entry, so the first
    pass's entries can name the wrong page.
  - A page in a new entry is never marked: a new entry takes the place of no
    seed entry, so no search entry is stored under an old id.

### Every linked-page scenario

This map follows a link from an entry's page to the corrections file. The
decision in the middle is `decide_linked_page` (see
[Deciding a linked page](../work_matching/README.md#deciding-a-linked-page) in the
`work_matching` README for its checks).

```mermaid
flowchart TD
    entries["Entries with a doubled provider and entries without a MAL page"] --> placed{"Does the entry have an open case?"}
    placed -- "yes" --> left_out["Leave out until answered"]
    placed -- "no" --> corrected["Read the entry after first-pass corrections (excluding removed or new entries)"]
    corrected --> links{"Does a page link an anime page of a fetched provider that no seed entry holds?"}
    links -- "no" --> nothing["Nothing to add"]
    links -- "yes" --> fetch{"Is the linked page stored from Step 2?"}
    fetch -- "no (fetch failed or --no-fetch)" --> waiting["Wait for the next run that fetches"]
    fetch -- "yes" --> current["Group by current page key so every spelling is decided once"]
    current --> decide{"decide_linked_page"}
    decide -- "NOT_FOUND" --> skip_dead["Skip: the provider deleted the page"]
    decide -- "HELD_UNDER_OTHER_ADDRESS" --> skip_held["Skip: a seed entry already holds it"]
    decide -- "CHECKS_PASSED" --> add["Add to the entry"]
    decide -- "Needs review" --> case["Create one linked-page review case"]
    case --> answer{"Does the review file have a valid answer?"}
    answer -- "no" --> open["Leave the case open and add nothing"]
    answer -- "skip" --> skipped["Skip the linked page"]
    answer -- "add, add as partial, or either to a named entry" --> conflict{"Would two whole pages of one provider join the same entry?"}
    conflict -- "yes" --> neither["Add neither page and log a warning"]
    conflict -- "no" --> add
    add --> correction["Write correction with is_added_page"]
    correction --> anime_id{"After both passes, does the seed entry's anime ID come from this page?"}
    anime_id -- "yes" --> id_page["Mark the correction is_anime_id_page"]
```

The table lists every scenario, with a real example where one is known.

| Scenario                                                                                                                                                                                                        | Outcome                                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| An entry's group case is unsettled                                                                                                                                                                              | Its links are not read: its pages are not placed yet, so a link on one of them may belong to another work.                     |
| A new entry built from an answer, or an entry every page left                                                                                                                                                   | Not read: a correction must name a seed entry that still has pages.                                                            |
| A link to a manga page, or to a page of a provider that is not fetched (ANN, LiveChart, Simkl, AnimeCountdown)                                                                                                  | Ignored: a manga link names source material, and the other pages cannot be checked live.                                       |
| The linked page's fetch failed, or the run used `--no-fetch`                                                                                                                                                    | Waiting, with no decision; the next run that fetches tries it again.                                                           |
| The provider says the page does not exist (most MAL links from AniList and Kitsu)                                                                                                                               | `NOT_FOUND`: stored as dead, never added, no case.                                                                             |
| The link spells a page a seed entry holds another way (an AnimeSchedule Kitsu slug for a page the seed lists by number)                                                                                         | `HELD_UNDER_OTHER_ADDRESS`: not added, no case.                                                                                |
| One entry links it and every check passes (MAL 65144 _The Boxer_, linked from AniList 163794)                                                                                                                   | `CHECKS_PASSED`: added; here the entry's anime id now comes from the MAL page, so the correction is marked `is_anime_id_page`. |
| Two or more entries link it                                                                                                                                                                                     | `SEVERAL_ENTRIES`: review; the answer names the entry with `add to <reference page>`.                                          |
| The entry already holds a page of the provider                                                                                                                                                                  | `PROVIDER_IN_ENTRY`: review; `add as partial` adds it as one part of the work.                                                 |
| The entry links two unheld pages of one provider                                                                                                                                                                | `SEVERAL_PAGES_OF_PROVIDER`: review.                                                                                           |
| Year or type differ from the entry's (AniList 102289, an ONA, linked from the _Nami_ movie entry)                                                                                                               | `DETAILS_DIFFER`: review.                                                                                                      |
| Both episode counts known and different                                                                                                                                                                         | `EPISODE_COUNTS_DIFFER`: review; suggested `add as partial` when the page lists more episodes.                                 |
| Answers add two whole pages of one provider to one entry                                                                                                                                                        | Neither is added, so no doubled provider is made; the run prints both pages.                                                   |
| An added page's own links                                                                                                                                                                                       | Never followed: corrections are rebuilt from the downloaded seed on every run, so additions never chain.                       |
| An answer that is not valid: `add` while the entry holds a page of the provider, `add` with no entry named when several link the page, `add to` an entry that does not link it, or an answer naming other pages | The case stays open; nothing is added.                                                                                         |
| `add as partial` while the entry holds a page of the provider                                                                                                                                                   | Accepted: a partial source is never fetched, so it makes no doubled provider.                                                  |

## Adding searched pages

No seed release lists AnimeSchedule pages, so the fetch finds them by searching
AnimeSchedule with each entry's MAL pages, else AniList, else AniDB, and stores
each page found with the page it was found by (`searched_by`). Each found page
is then decided by the same checks, answers and corrections as a linked page
(`correct_searched_pages` in `linked_page_additions`), so a page whose type,
year or episode count disagrees with its entry goes to review as a
`linked page` case.

- **When:** after both passes, on the entries as every correction leaves them.
  A split-work answer then never has to place a searched page, and the
  split-work cases keep their names and answers.
- **Which entries:** every seed entry. An entry holding a page of an
  unsettled doubled-provider or split-work case, in either pass, is left out
  until answered. New entries built from answers and removed entries are left
  out, as for linked pages.
- **Which pages:** the pages searched by the entry's own pages
  (`find_unheld_searched_page_keys`), never the pages their links name, which
  the linked-page step reads.
- **A page found by a moved page** joins the entry the page it was found by
  moved to, since the step reads the entries as the corrections leave them.
- **A merged work with two searched pages of one provider**, each found by a
  page of one of the merged entries, sends both pages to review
  (`SEVERAL_PAGES_OF_PROVIDER`).
- **One page found by two entries** goes to review (`SEVERAL_ENTRIES`).
- **Reported with the linked pages:** the pages not found and held elsewhere
  are counted with the linked pages in `review_run.json` and the log.

## Running it

Seed cleaning is triggered through `EnrichmentService/StartSeedCleaning`
(`enrichment-service` on `:8002`):

```bash
# Fetch missing seed + linked pages, then clean entries and judge open cases
grpcurl -plaintext -import-path protos \
  -proto enrichment_service/v1/enrichment_service.proto \
  -d '{"seed_file": "/app/assets/seed_data/anime-offline-database-minified.json", "data_dir": "/app/data/seed_cleaning"}' \
  localhost:8002 enrichment_service.v1.EnrichmentService/StartSeedCleaning

# Skip network fetches (offline pass over already-stored pages; used by review_page)
grpcurl -plaintext -import-path protos \
  -proto enrichment_service/v1/enrichment_service.proto \
  -d '{"seed_file": "/app/assets/seed_data/anime-offline-database-minified.json", "data_dir": "/app/data/seed_cleaning", "no_fetch": true}' \
  localhost:8002 enrichment_service.v1.EnrichmentService/StartSeedCleaning

# Re-fetch stored pages as well (for example, when crawlers gain new fields)
grpcurl -plaintext -import-path protos \
  -proto enrichment_service/v1/enrichment_service.proto \
  -d '{"seed_file": "/app/assets/seed_data/anime-offline-database-minified.json", "data_dir": "/app/data/seed_cleaning", "refetch_stored": true}' \
  localhost:8002 enrichment_service.v1.EnrichmentService/StartSeedCleaning
```

A fetch over a whole release takes days, mostly because of AniDB's daily cap.
Each page is stored as soon as it is fetched, so a run can be stopped and
started again: it fetches only what is not stored yet. A new release fetches
only its new pages.

### AniDB limits

AniDB caps requests per day as well as per second, and a ban blocks every
AniDB request from the address, enrichment included. After a ban the AniDB
queue pauses like any other and probes every 30 minutes. A wider gap between
AniDB requests (`ANIDB_MIN_REQUEST_INTERVAL` on `enrichment-service`) lowers
the chance of a ban.

### Output files

`enrichment-service` logs the fetch plan and progress per provider, a count per
fetch outcome and the first failures, the entries found, the corrections by
kind, the review cases open and answered, the open cases placed by a previous
answer, the linked pages waiting, not found, or held under another address, and
each entry held back from the cleaned seed with the cases holding it.

Files are written to the `data_dir` passed in `StartSeedCleaningRequest`
(typically `data/seed_cleaning/`, git-ignored). The provider page store is
`provider_pages.jsonl` in that folder.

| File                        | Written                                                                                                                                                                     | Holds                                                                                                                                                                                                                                | Used for                                                                                                                                         |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `provider_pages.jsonl`      | During the run, a line per page as each fetch returns (steps 1 and 2); never when `no_fetch=true`. Added to across runs, never rewritten.                                   | Every fetched page's details, one per line, dead pages included; see `ProviderPageStore`.                                                                                                                                            | Read by every step that decides: links, episode counts and air dates. Kept beyond the 7-day HTTP cache, so a rerun fetches only what is missing. |
| `entries_to_check.json`     | At the end of the run (step 10). Rewritten each run.                                                                                                                         | The seed's `$schema` (its address names the release), the doubled-provider entries with their doubled pages, and the split-work candidate groups with their entries, their evidence, whether a tying page is linked from outside, and the reasons a group set aside waits for (`waiting_reasons`, empty for a group placed). | Read by people, to see what a release holds to check, and by the review page, for the titles of corrected entries.                               |
| `review.jsonl`              | At the end of the run (step 10), after both passes; read at the start of the next. Rewritten each run, answers kept.                                                         | One case per entry group the rules cannot place and per linked page they cannot add, with the evidence, reasons and suggested answer; see `ReviewFile`.                                                                              | A person writes each case's `answer`; the next run reads the answers back and turns the valid ones into corrections.                             |
| `corrections.jsonl`         | At the end of the run (step 10). Rewritten each run.                                                                                                                         | Every `SeedCorrection` of both passes, merged, sorted by entry reference page and page key.                                                                                                                                          | The review page's Corrections tab, and people reading what each correction did and why.             |
| `cleaned_seed.jsonl`        | At the end of the run (step 10), after `corrections.jsonl`. Rewritten each run.                                                                                              | One line per work (`work_matching.WorkPageKeys`): its source page keys and partial-source page keys, every correction applied. Entries keep the seed's order, entries left without pages are dropped, and new entries come last. An entry whose own pages hold a page of an unsettled case has no line until the case is answered (`work_matching.find_held_back_entries`), and neither has a seed entry sharing its reference page with another, nor a split-work partner of a held entry; listing such a page only as a partial source does not hold an entry back. Same inputs write a byte-identical file. | The seed load (`LoadSeedReleaseWorkflow`), which creates new works, links new pages, moves and renames pages, and writes its plan to `seed_load_plan.jsonl` in the same folder. The downloaded release is never edited.              |
| `cleaned_seed.jsonl.sha256` | Right after `cleaned_seed.jsonl` (step 10). Rewritten each run. | The cleaned seed's SHA-256 hash in the format `sha256sum` writes and checks, written by `work_matching.write_work_page_keys_file`. | The operator starts the seed load with this hash, and the load refuses a file whose hash differs. |
| `review_run.json`           | At the end of the run (step 10). Rewritten each run. Read by the next run before anything else, the fetch included, so a result it cannot read stops that run with no file in the folder changed. | What the run did (`SeedCleaningRunResult`): its seed file and times, the correction counts, the answers it rejected or found no case for, each entry held back from the cleaned seed with the reasons holding it (unsettled cases or seed conflicts), the case names and the new ones, and every answer as it wrote it.                          | The review page's run summary, each case's original value, and the seed file the page's Run reuses.                                              |
| `not_listed_searches.jsonl` | During the fetch, a line per AnimeSchedule search that finds nothing; never when `no_fetch=true`. Rewritten without other releases' lines when a new release is fetched.    | The page key each search was made by, and the release.                                                                                                                                                                               | Skipping those searches for the rest of the release.                                                                                             |
