---
title: Users Service Architecture
date: 2026-12-28
tags:
  - architecture
  - users
  - auth
  - rust
  - gdpr
  - recommendations
status: approved
related:
  - "[[Architecture Index]]"
  - "[[backend_service]]"
  - "[[platform_infrastructure]]"
  - "[[agent_service]]"
  - "[[postgres_integration_architecture_decision]]"
---

# Users Service Architecture (`crates/users_service`)

> Planned under `P-ECHO-17` (*Users Service*). Backend HTTP/GraphQL integration is tracked in `P-ECHO-25` (ECHO-274, ECHO-314). Sections and decisions numbered 1–6 are in [[backend_service|Backend Service]] and those numbered 7–13 in [[platform_infrastructure|Platform Infrastructure]], except the ones on this page.

## Watchlists, Multi-Provider Sync, Franchise Bulk-Add & Personalized Recommendations

##### 5.1.4 Milestone 5: `UsersService`, Multi-Provider Sync, Franchise Bulk-Add & Multi-Interest + TypeSafe Jev Personalization

```mermaid
flowchart LR
    subgraph Sync["Account Linking & Unlinked List Import (UsersService + Temporal)"]
        OAuth["OAuth Linking<br/>(MAL PKCE, AniList, Kitsu)<br/>Multiple Providers → 1 User"]
        Upload["Unlinked List Import<br/>POST /api/v1/library/import<br/>(MAL, Kitsu, AniDB XML/gz, Username)"]
        SyncJob["Temporal Sync Workflow<br/>Dry-Run Diff → Score Normalization<br/>→ Deterministic Merge Policy"]
        PGMap["PostgresService<br/>FindEntitiesByPages +<br/>GetAnimeRedirect"]
        OAuth --> SyncJob
        Upload --> SyncJob
        SyncJob --> PGMap
    end

    subgraph Recs["Async Pre-Computed Personalized Recommender (Temporal)"]
        Hist["User Watchlist, Ratings,<br/>Rewatches, Early Drops &<br/>Dismissals (UsersService)"]
        Clusters["Stage 1: 3–5 Multi-Interest<br/>Taste Clusters + Explicit<br/>Negative Vectors"]
        Ret["Stage 2: Multi-Channel Retrieval<br/>• Per-Cluster Qdrant Recommend (+/-)<br/>• Knowledge Graph (Sequels/Studios)<br/>• Collaborative Co-Occurrence<br/>• Hard-Exclude Seen/Dropped"]
        Jev["Stage 3: TypeSafe Jev Re-Ranker<br/>(AgentService, Atomic Parallel Nouls)<br/>• p_fit (loved patterns)<br/>• p_risk (dealbreaker/drop risk)<br/>• p_fresh (novelty vs clone)<br/>+ Deterministic Code Truth Table"]
        CacheShelves["Stage 4: Pre-Computed Shelves<br/>(UsersService / Redis)<br/>Served by BFF in < 30 ms"]
        Hist --> Clusters --> Ret --> Jev --> CacheShelves
    end
```

1. **Native Accounts & Multi-Provider Linking (`UsersService`):** (ECHO-245, ECHO-251)
   - Users create native Echora accounts and may link **multiple external providers** (`MAL`, `AniList`, `Kitsu`, etc., per the §10.5 protocol matrix) to **one single canonical `user_id`** (`user_oauth_links` table). (ECHO-245, ECHO-251)
   - OAuth access/refresh tokens are encrypted and stored strictly inside `UsersService` (never exposed to browser JS or `crates/backend` caches). Browser auth uses an `HttpOnly; Secure; SameSite=Lax` session cookie validated by `crates/backend`, with CSRF protection (`Origin` + `X-Echora-Client`) and `Cache-Control: private, no-store` + `Vary: Cookie`. (ECHO-251)
2. **Unlinked List Import & Two-Way Multi-Provider Sync (`UsersService`):** (ECHO-292, ECHO-293)
   - Users who do **not** link an OAuth account (and all **AniDB** users — AniDB has no OAuth, only a legacy UDP password-auth socket that violates our no-provider-password rule and risks IP-banning Echora's egress) can import lists via `POST /api/v1/library/import` (`multipart/form-data` accepting MAL, Kitsu or AniDB `.xml`/`.xml.gz` exports, or syncing by public username) — kept off `/graphql` to preserve `/graphql`'s tight `128 KiB` JSON body cap. (ECHO-292, ECHO-274)
     - **`MAL_XML` covers MyAnimeList and Kitsu**, since Kitsu's own export writes MyAnimeList's XML format. Kitsu writes the status `On Hold` where MyAnimeList writes `On-Hold`, so the parser accepts both. Kitsu leaves out every anime without a MyAnimeList ID and can switch the download off per user, so importing by public username is the more complete way in for Kitsu. (ECHO-292)
     - **`ANIDB_XML` covers AniDB's MyList export.** AniDB offers many export templates, each with its own XML layout, so the import page names the one template it reads. AniDB's download is a `.tgz` archive, and users upload the `mylist.xml` inside it. (ECHO-292)
     - **Open point:** the AniDB template. `xml-nx` is the candidate, once a real export confirms that it holds the user's ratings and watched episodes. (ECHO-292)
   - **Per-Provider Sync Toggles & Pull-Only Confirmed First Sync (`M-04`, `Q-12`):** Linking **MAL**, **AniList**, or **Kitsu** *(Kitsu gated on §10.5 M5 redirect-OAuth verification; never collecting passwords)* reveals two per-provider toggles in **Profile → Linked Accounts**: `"Sync with <Provider>"` (`user_oauth_links.sync_enabled BOOLEAN NOT NULL DEFAULT true`) and a separate opt-in `"Also delete from <Provider> when I remove an anime on Echora"` (`user_oauth_links.sync_deletions BOOLEAN NOT NULL DEFAULT false`; applies going forward only — never replaying earlier removals, noted explicitly in the toggle's UI help text). **First sync after linking is strictly pull-only with confirmation:** runs the dry-run merge preview diff showing **only what will change on Echora** (never mutating the external provider on first link) and applies only after one user confirmation; ongoing direct edits on Echora follow the outbound push rules thereafter. (ECHO-251)
   - **Canonical ID Resolution:** `UsersService` executes a durable Temporal workflow calling **`PostgresService.FindEntitiesByPages(page_keys)`** + **`GetAnimeRedirect`** to map external IDs (`myanimelist:anime:52991`, `anilist:anime:154587`) directly to Echora's canonical `anime_id` (falling back to normalized title + year + type only when provider IDs are absent). (ECHO-292)
   - **Shared AniList IP Budget & Adaptive Reserve (`H-07`, `Q-09`):** Because `enrichment_service`'s **catalogue GraphQL fetcher** (`anilist_fetcher.py`) and M5 `users_service` share one static outbound IP (§11.5) and AniList enforces an IP-level cap (normally `90 req/min`, currently degraded to `30 req/min`, with IP blocks for persistent `429`s), lower the catalogue GraphQL fetcher's Temporal rate now from `0.50` to **`0.13 pages/s`** (`<= 25 req/min` at 3 req/page, configurable upward if AniList restores `90 req/min`; tracked in ECHO-279, measuring daily AniList works + character page volume pre-M5). Before shipping M5 AniList sync, run a `Q-09` check confirming per-IP vs. per-token counting. Under per-IP counting, each service keeps its own Temporal ceiling (zero cross-service Redis/Valkey) and coordinates via AniList's own **`X-RateLimit-Remaining`** response header: `enrichment_service`'s catalogue GraphQL fetcher pauses **`60 s`** (`_RATE_LIMIT_SLEEP_S`) whenever `X-RateLimit-Remaining` falls below a configurable reserve (e.g., `< 10` of 30) while `users_service` spends down to `0` prioritized strictly as **(1) outbound pushes → (2) manual "Sync Now" (`1–2 min` per-user cooldown) → (3) 30-min Sync-on-Visit** (skipping Sync-on-Visit gracefully when low and obeying `Retry-After`). If `Q-09` shows separate per-token counts, the reserve is a harmless no-op and each service keeps its own budget. A dedicated second static outbound IP for `users_service` stays a documented post-M5 Growth escape hatch if sync traffic outgrows the shared IP cap. (ECHO-279, ECHO-293)
   - **Outbound Push (Local-First RYOW, Direct User Actions Only — `M-04`, `Q-12`):** Every `user_watchlist_entry` mutation carries an explicit **`change_origin`** (`USER_ACTION`, `PROVIDER_PULL`, `IMPORT`, `ANIME_MERGE`, `ANIME_UNMERGE`, `GDPR_ERASURE`, `PROVIDER_UNLINK`). **Only `USER_ACTION`** may enqueue an outbound provider push; internal Echora lifecycle actions (`ANIME_MERGE`, `ANIME_UNMERGE`, `GDPR_ERASURE`, `PROVIDER_UNLINK`) **never** push edits or `DELETE`s to MAL, AniList, or Kitsu. Edits commit immediately to `users_db` (local-first **RYOW**), then enqueue a **debounced (`~5 s`) async Temporal push** per enabled linked provider strictly on **1:1 canonical `anime_source`** links (`MAL PUT/DELETE /v2/anime/{id}/my_list_status`, `AniList SaveMediaListEntry/DeleteMediaListEntry`, `Kitsu POST/PATCH/DELETE /edge/library-entries`); if a push or manual *"Sync Now"* stays in flight `> 3 s`, the UI shows a non-blocking *"Syncing in background…"* indicator: (ECHO-293)
     - Missing on provider `P` → record `NOT_ON_PROVIDER` and skip `P` (zero retries; other linked providers still sync). (ECHO-293)
     - Shared `partialSources` page (1 provider page covers 2+ Echora entries) → skip auto-sync (`PARTIAL_SOURCE_SKIPPED`) with a non-error UI badge so updating Part 1 never corrupts Part 2 on MAL/AniList. (ECHO-293)
     - Score & episode mapping (`H-09`, `M-14`): MAL integer `0–10`, AniList format-independent `scoreRaw` `0–100` (read back via `score(format: POINT_100)` so comparisons use one scale across all `scoreFormat` settings), Kitsu `ratingTwenty`; clamp `episodesWatched` if a provider's episode ceiling is lower (recording a non-blocking sync warning). Before sending an outbound push, persist the outgoing normalized values as **`pending_provider_status`**, **`pending_provider_episodes`**, and **`pending_provider_score`** (in `POINT_100` for AniList) in `user_watchlist_provider_state`; on confirmed push success, promote them to **`last_seen_provider_*`** alongside the provider's returned `updatedAt` and clear `pending_provider_*` (on confirmed failure, clear `pending_provider_*`), so neither normal nor timed-out pushes ever cause Echora's own rounded/clamped writes to look like provider edits. (ECHO-293)
     - Outbound `DELETE` pushes only when `sync_deletions = true` for that provider; retried `DELETE` activities treat HTTP `404` as idempotent success (documented for MAL & Kitsu; AniList's already-deleted response shape confirmed at M5 build time). Delete the `user_watchlist_provider_state` row whenever an entry is removed on either side so a later re-add starts fresh. (ECHO-293)
   - **Inbound Pull, Deterministic Merge Policy & Anti-Resurrection (`M-04`, `H-09`, `M-14`, `M-17`, `Q-10` — Zero 24/7 Polling, No Cross-Provider Relay):** When a signed-in user opens **any page** (landing, anime, episode, character, profile), `viewer` hydration checks `last_synced_at` per enabled provider and triggers one deduplicated background incremental pull if `>= 30 min` (`MAL sort=list_updated_at`, `AniList UPDATED_TIME_DESC`, `Kitsu -updatedAt` — endpoints/limits verified at M5 build time; stops at `updated_at <= last_synced_at`). **`PROVIDER_PULL` updates Echora only** — there is no automatic provider-to-provider relay (eliminating cross-provider echo loops by construction; an edit made directly in MAL's app updates Echora, while AniList keeps its prior value until edited on Echora). Removals are caught **only** via a complete full-list diff on manual **"Sync Now"** and once every **24 h on visit** (`MAL limit=1000`, `AniList MediaListCollection`), requiring **(a)** an existing synced row in `user_watchlist_provider_state` for that `(user_id, anime_id, provider)` defined strictly as **`last_seen_provider_updated_at IS NOT NULL`** (set only on a confirmed push [using push-time fallback if the provider returns no timestamp] or a pull that sees the entry — never treating Echora-only, other-provider-only, `NOT_ON_PROVIDER`, `PARTIAL_SOURCE_SKIPPED`, failed first pushes, or waiting/timed-out first pushes as deleted; covered by a Rust `#[sqlx::test]` in `users_service` asserting a failed first push + full comparison preserves the entry), **(b)** every page of the listing succeeding, and **(c)** for MAL (whose `list_updated_at` pagination can shift an item across a page boundary on concurrent edits), a single-entry confirmation check (`GET /v2/anime/{id}?fields=my_list_status`, confirming exact missing-`my_list_status` behavior at M5 build time) before recording a removal — all behind a **mass-deletion guard** (pausing for confirmation *"N entries missing on `<Provider>`, remove them here too?"* if a diff exceeds a small count/share, archiving removed rows for 90 days): (ECHO-293)
     - **Per-field echo & known-drift guard (`user_watchlist_provider_state`, `H-09`, `M-14`):** Store per-`(user_id, anime_id, provider)` `last_seen_provider_updated_at` plus **`last_seen_provider_status`**, **`last_seen_provider_episodes`**, and **`last_seen_provider_score`** (updated after **every confirmed push AND every pull**), alongside `pending_provider_*` for in-flight pushes. A difference during a 24-hour full comparison counts as a conflict **only when the provider's `updatedAt` has advanced past `last_seen_provider_updated_at`** (preventing archive floods from known drift). Comparing **field by field**, any provider field matching `last_seen_provider_*` or `pending_provider_*` is ignored as Echora's own echo (when a pull matches `pending_provider_*`, promote it to `last_seen_provider_*` and clear `pending_provider_*` in the same write so a stale pending value can never mask a later edit); any value differing from both is a genuine provider edit (handling both MAL episode edits alongside untouched rounded `8` scores AND score round-trips `8 → 9 → 8` cleanly). (ECHO-293)
     - **Deterministic conflict resolution (`Q-10`, `H-09`):** For each genuinely changed field whose provider timestamp *has* moved, the **newest edit timestamp wins per field** (`updated_at` vs. `provider_updated_at`), with **Echora winning ties within `<= 5 s` clock skew or missing provider timestamps**; the displaced snapshot is archived for 90 days, and Echora-only fields (`notes`) are always preserved. For edit vs. full-diff deletion, an Echora edit beats a removal found by full comparison iff Echora's `updated_at` is **later than the last full comparison that still observed the entry on that provider**. (ECHO-293)
     - **Anti-resurrection tombstone (`user_watchlist_removal`):** Store a minimal `(user_id, anime_id, removed_at)` record (no scores/notes/history; wiped on `UserErasureWorkflow` GDPR erasure, and pruned automatically once no linked provider still lists the entry on a full diff or when all providers are unlinked). Full comparisons never re-add a tombstoned entry (even after the 90-day archive purges) unless the provider's `updatedAt > removed_at`. (ECHO-293, ECHO-308)
   - **Character Favorites & Token Upkeep:** **AniList** (`ToggleFavourite(characterId)`) runs in a per-`(user_id, provider, character_id)` Temporal activity that reads current `isFavourite` first, toggles only if differing, and re-reads to confirm (preventing double-flips on retry); **Kitsu** uses `/edge/favorites`; MAL v2 has no user-favorites API (stored natively in Echora). A lightweight scheduled keepalive refreshes MAL's 1-month refresh tokens ahead of expiry without syncing data; AniList's 1-year tokens (no refresh tokens) surface an advance *"Reconnect AniList"* notice before expiry. (ECHO-251)
3. **User Activity Enum (`WatchStatus`), Per-Entity Score Overlay, Global Counters & Live Presence:** (ECHO-247, ECHO-288, ECHO-254, ECHO-301, ECHO-314)
   - Activity enum: `WATCHING`, `PLAN_TO_WATCH`, `COMPLETED`, `ON_HOLD`, `DROPPED`, `REWATCHING`, paired with personal `score` (`0.0–10.0`), `episodesWatched` *(prefix-based count of episodes watched for that anime — clicking episode `K` sets `episodesWatched = K`, automatically marking `1..K` watched; summed across entries for total episodes watched, never a mutable episode position, `M-02`)*, `rewatchCount`, `startedAt`, `completedAt`, and `notes`. (ECHO-247, ECHO-314)
   - `Anime.viewerEntry` and `AnimeCard.viewerEntry` hydrate the user's status & personal score directly onto cards and detail pages in **one batched gRPC call** via request-scoped `UserLibraryLoader` (`UsersService.ListUserAnimeEntries`) — zero N+1. (ECHO-247, ECHO-314)
   - **Global `watchedCount` & Daily Active Watch/Read History (`Anime` & `Episode`, extensible to future `Manga` — M5, nullable `Int`, `5 min` BFF `moka` cache, exact counts):** Owned by `users_service` (`users_db`, zero full-table scans!). Every watchlist write, `UserErasureWorkflow` deletion, and merge reconciliation appends a **signed transactional delta** folded every minute into `anime_watch_stats` and a per-anime progress histogram `(anime_id, episodes_watched) → count`, plus a weekly full reconciliation. Multi-provider imports already merge into 1 `(user_id, anime_id)` row, so a user watching on both MAL & AniList counts once. `COMPLETED` and `REWATCHING` count as `1` watch for the anime and for all regular episodes (`episode_number >= 1`; `REWATCHING` never double-counts and never drops to `0`; specials `episode_number = 0` return `null`); `WATCHING`/`ON_HOLD`/`DROPPED` count `1` for `1..episodesWatched` (after `renumber_episodes_batch`, counts follow the episode number since `episodesWatched` is a count, and newly added episodes inherit the completed count). **Daily Watch/Read Activity History (`anime_daily_activity(anime_id, activity_day, active_user_count)` kept daily forever [`< 1.5 GiB/yr` max] and future `manga_daily_activity`):** Storing `last_active_day DATE` on `user_watchlist_entry` lets every live `WATCHING` / episode-progress / `COMPLETED` update (and future Manga `READING` / chapter-progress / `COMPLETED` update) append a `+1` delta only when `last_active_day IS DISTINCT FROM activity_day` — **zero historical import backfill** (bulk imports stay out of daily activity), **inbound provider syncs credit the UTC day of `provider_updated_at` only when within the last `2 days`** (skipping older edits), **same-day undos stay counted** (*"users active on this anime that day"*), and **GDPR erasure leaves anonymous daily buckets untouched**. On anime merge, **`users_service`'s merge reconciliation** (not the `catalogue_db` transaction) sums loser `anime_daily_activity` rows onto the winner with `ON CONFLICT DO UPDATE` and records moved `(day, count)` pairs so `UnmergeAnime`'s outbox notice can subtract and restore them cleanly. (ECHO-247, ECHO-314)
   - **Global `Character.viewCount` & Daily/Monthly View History (`Character` only — Post-M1, nullable `Int`, `M-07`):** Browser sends `POST /api/v1/character-view` (same-origin, bot-filtered, rate-limited). `crates/backend` stamps **`view_day` when the view arrives** (not at batch flush time) and computes a **length-prefixed daily-salted HMAC** (`daily_salt = HMAC-SHA256(BACKEND_VIEW_SALT_SECRET, "YYYY-MM-DD")` shared across pods — zero Redis!) over `("u", user_id, character_id)` when signed in (M5) or `("a", ip, user_agent, character_id)` when anonymous (once per person/browser per UTC day, zero permanent browsing history; anonymous views capped at **`<= 5` distinct User-Agents per `(daily_salted_ip_hash, character_id, view_day)` per pod** via a size-bounded `moka` cache expiring at UTC midnight to resist User-Agent spoofing), batching every `60 s` or `2,000` views (and flushing on `SIGTERM`; at most `10,000` held per pod) to `UpdateService.RecordCharacterViews` (`:8006`) → `PostgresService`. Inside `catalogue_db` (keeping `sa/backend` strictly read-only against `PostgresService` and keeping `users_db` pure PII), the batch upsert **`INNER JOIN`s incoming rows against `character_visible`** (so unknown or deleted UUIDs never fail a batch, returning `dropped_count` to increment **`update_service.character_views_dropped_total`**), executes `INSERT ... ON CONFLICT DO NOTHING` into `UNLOGGED` `character_view_daily_dedupe(view_day, dedupe_hash)`, pre-aggregates inserted rows in SQL, and performs **one** upsert per `character_id` (zero contention with `SaveCharacter` and zero wide-row rewrites) into dedicated **`character_view_total(character_id UUID PRIMARY KEY REFERENCES character(id), view_count BIGINT NOT NULL DEFAULT 0)`** (never resets) and **`character_daily_views(character_id, view_day, view_count)`** (**monthly range-partitioned on `view_day` from Day 1**). Keep **12 months of daily detail**, then a monthly rollup job sums partitions older than 12 months into **`character_monthly_views(character_id, view_month, view_count)`** (kept monthly forever) and runs `DETACH`/`DROP PARTITION`. Old dedupe days are deleted at **`01:00 UTC`** via `DELETE FROM character_view_daily_dedupe WHERE view_day < current_date` (avoiding midnight flush races; `<= 25 h` max retention; graduating to per-day rotated `UNLOGGED` tables per §13.3 if autovacuum lag appears), and `P-ECHO-23` character merges sum `character_view_total`, `character_daily_views`, and `character_monthly_views` onto the winner inside the `catalogue_db` merge transaction with moved `(period, count)` bookkeeping for 30-day unmerge. (ECHO-288, ECHO-254, ECHO-301)
   - **Additive `liveViewerCount` (`Anime`, `Character`, and extensible to future `Manga` — M5 / Growth, pullable earlier when ephemeral Valkey exists):** Tab-visible (`document.visibilityState === "visible"`) `45–60 s` HTTP heartbeat (`POST /api/v1/presence` with random in-memory per-tab UUID — zero WebSockets, zero Postgres writes, zero cookies/PII; bot-filtered & capped per IP hash per entity against fake-UUID inflation) writing to an **ephemeral non-auth Valkey** Sorted Set (`ZADD presence:<entity_type>:<id> <now> <tab_id>`, `ZREMRANGEBYSCORE` `> 90 s`, `EXPIRE 120 s`, `ZCARD`) — **strictly isolated from HA `noeviction` `auth_valkey`**. UI hides the *"N viewing now"* badge below a small threshold (e.g., `< 3` or `< 5`) so quiet pages never display *"1 viewing"*. (ECHO-274)
4. **Franchise Chain Bulk-Add (Forward Sequels / Backward Prequels with Type Exclusions):** (ECHO-247, ECHO-252, ECHO-314)
   - Solves the pain of manually opening and adding every sequel one by one (e.g., adding *Frieren Season 1* plus all subsequent seasons while skipping specials, movies, or CMs — or vice versa in reverse!). (ECHO-314)
   - **Step 1 — Preview Checklist (`franchiseChainPreview`, pure read):** (ECHO-252, ECHO-314)
     - Arguments: `animeId: ID!`, `direction: ChainDirection!` (`FORWARD` | `BACKWARD` | `BOTH`), `includeTypes: [AnimeType!]` (e.g., `[TV]` to exclude `MOVIE`, `OVA`, `SPECIAL`, `CM`), `includeEdgeTypes: [GraphEdgeType!]` (defaults to `[SEQUEL]`/`[PREQUEL]`, opt-in `SIDE_STORY`/`SPIN_OFF`/`SUMMARY`). (ECHO-314)
     - `crates/backend` walks `PostgresService.FindReachable` over `graph_edge`, hydrates each node's `AnimeCard` and existing `viewerEntry`, and returns an ordered `[FranchiseChainNode!]!` checklist (showing hop depth, edge type, format, and whether the user already has it on their list). (ECHO-252, ECHO-314)
     - **Open point:** the limit of 5 hops cuts long series. Among 7,914 works in sequel and prequel chains read from MAL, 802 have works of their chain more than 5 hops away, and the longest chains hold 62, 32 and 28 works. Ordering by hops does not give the watch order when both directions are walked. In 20 cases the next TV season is reached only through a film, so `includeTypes` has to be applied after the walk. (ECHO-252, ECHO-314)
   - **Step 2 — Atomic Bulk Save (`bulkUpsertWatchlistEntries`, single mutation):** (ECHO-247, ECHO-314)
     - User checks/unchecks items in the UI modal; frontend sends the explicit confirmed `animeIds: [ID!]!` (max 100), chosen `WatchStatus`, and `skipExisting: Boolean!` to `crates/backend` → delegated atomically to `UsersService.BulkUpsertEntries`. (ECHO-247, ECHO-314)
5. **4-Stage Hybrid Personalized Recommender (Works Accurately With Zero Opt-In Bio — Dense `BEST_SCORE` + Sparse Affinity + Graph + TypeSafe Jev):** (ECHO-260, ECHO-269, ECHO-314)
   - **How this differs from `similarAnime` / Sliders:** `similarAnime` is **item-to-item** (*"like this 1 anime, ignoring who I am"*). Personalized recommendations are **user-to-catalogue** (*"across my entire history — loved shows, early drops, rating lifts per studio/theme/mood/length, and already-seen exclusions — predict what I will love next across my distinct tastes"*). (ECHO-269)
   - **Why Echora avoids naive collaborative filtering & raw end-to-end LLM prompting:** Single-vector averaging collapses distinct tastes (*Vinland Saga* + *Bocchi the Rock!*); naive collaborative filtering pushes the top 50 mainstream shonen; prompting an LLM directly from scratch causes severe **popularity bias**, **hallucinated/already-watched titles**, and **token explosion**. (ECHO-260, ECHO-269)
   - **Stage 1 — Deterministic Structured User Profile (Automatic for Every User, Zero LLM Cost) + Optional Profile-Triggered AI Summary (`UsersService`):** (ECHO-269)
     - **Weighted Positive & Negative Sets:** `COMPLETED >= 8.5` / rewatches → strong positive (`1.0`), clustered into **3–5 distinct taste clusters**; early `DROPPED` (Ep 1–4), low scores (`<= 4.5`), and `dismissRecommendation` → **strong negative** examples. (ECHO-269)
     - **Rating-Lift & Behavioral Stats (pure SQL math):** Computes each user's mean rating delta vs. their personal baseline per genre, tag, theme, mood, atmosphere, studio, era, and episode-length bucket (e.g., `Madhouse: +1.7 lift`, `Harem: 4 early drops / -3.1 penalty`, `12–26 eps: 82% completion`). (ECHO-269)
     - **Optional On-Demand AI Taste Summary (`generateTasteSummary`):** Manually triggered from Profile (rate-limited via Tier 3 Redis) to synthesize an editable ~200–300 token prose summary (`Viewer.tasteSummary`, deletable via `deleteTasteSummary`). Enhances Stage 3 when present, **never required** for accurate recommendations. (ECHO-269, ECHO-314)
   - **Stage 2 — Hybrid Qdrant (`Dense BEST_SCORE` + `Sparse Affinity`) & Graph Retrieval (~50–100 verified candidates, `< 50 ms`, zero hallucination):** (ECHO-269)
     - **Branch A — Dense Multi-Interest `RecommendQuery` (`Prefetch` per taste cluster):** Uses Qdrant's built-in `RecommendInput(positive=[cluster_ids], negative=[dropped_low_ids], strategy=BEST_SCORE)` across named dense vectors (`story`, `atmosphere`, `character`, `visual`). `BEST_SCORE` evaluates candidates against *each* loved and *each* dropped work individually rather than blurring into one average, while atomic Qdrant `must_not` filters exclude all seen/dropped/dismissed IDs. (ECHO-269, ECHO-316)
     - **Branch B — Sparse Vector (`text_sparse_vector`) Exact-Affinity `Prefetch`:** Builds a weighted sparse query from the user's **high-lift tags, themes, moods, and niche terms** (e.g., `"iyashikei"`, `"time loop"`, `"unreliable narrator"`) to retain exact-trope precision dense vectors can soften, fused with Branch A via Qdrant **`Fusion.RRF`**. (ECHO-269, ECHO-316)
     - **Branch C — Knowledge Graph (`PostgresService`):** Unwatched sequels/spin-offs of `>= 8` completed works and acclaimed titles by high-lift studios/directors/source authors. (ECHO-269)
     - *(Cold-start fallback for brand-new users with empty lists: blends trending/hidden gems filtered by onboarding/default preferences until watch history builds up.)* (ECHO-269)
   - **Stage 3 — TypeSafe Jev Calibrated Reranking & Dealbreaker Gate (`AgentService`, Works Without Any AI Bio!):** (ECHO-260)
     - Per `typesafe-ai` craft (*"Judgments from Jev, decisions in code"* — structured JSON state works even better than prose!), `AgentService` sends Jev **structured `user_stats`** (`top_loved_anime`, `early_drops_and_low_scores`, `high_lift_traits`, `avoided_or_low_lift_traits`, plus optional `taste_summary` if user generated one) paired with each shortlisted candidate (~20–30 items) in parallel atomic questions: (ECHO-260)
       - **Noul (`fit`):** Does `candidate` match the user's loved patterns in `user_stats`? → calibrated $p_{\text{fit}} \in [0, 1]$ (ECHO-260)
       - **Noul (`dealbreaker`):** Does `candidate` trigger patterns from `early_drops_and_low_scores` or `avoided_or_low_lift_traits`? → calibrated $p_{\text{risk}} \in [0, 1]$ (ECHO-260)
       - **Noul (`freshness`):** Does `candidate` offer a fresh setting/angle rather than repeating recent watches? → calibrated $p_{\text{fresh}} \in [0, 1]$ (ECHO-260)
       - **Score (`strength`):** Concrete level-described match strength. (ECHO-260)
     - **Deterministic code truth table:** Filters out dealbreaker traps (e.g., $p_{\text{risk}} > 0.70$, catching fanservice isekai traps that vector similarity misses), blends vector + sparse + graph + calibrated Jev probabilities, and enforces long-tail diversity + max 1 entry per franchise per shelf. (ECHO-260)
     - *Example structured Jev state (works with zero opt-in prose bio; optional `taste_summary` plugs in when generated):* (ECHO-260)
       ```json
       {
         "user_stats": {
           "top_loved_anime": [
             { "title": "Frieren", "score": 10.0, "rewatches": 1, "moods": ["melancholic", "contemplative"] },
             { "title": "Monster", "score": 9.5, "rewatches": 0, "moods": ["tense", "bleak"] }
           ],
           "early_drops_and_low_scores": [
             { "title": "Generic Isekai X", "status": "DROPPED_EP_2", "tags": ["Harem", "Overpowered MC"] }
           ],
           "high_lift_traits": ["slow-burn", "philosophical", "Madhouse", "12-26 episodes"],
           "avoided_or_low_lift_traits": ["Harem", "Slapstick", "Ecchi"],
           "taste_summary": null
         },
         "candidate": {
           "title": "Mushishi",
           "genres": ["Adventure", "Mystery", "Slice of Life"],
           "moods": ["contemplative", "melancholic", "quiet"],
           "episode_count": 26,
           "synopsis": "..."
         }
       }
       ```
   - **Stage 4 — Grounded Provenance, Async Pre-Computation & Objective Evaluation:** Recomputed asynchronously via Temporal (on list import/updates + daily schedule) so homepage reads (`discoveryFeed.recommendedForYou`) serve from `UsersService`/Redis in **`< 30 ms`** with grounded provenance (`clusterLabel`, `seedAnimeTitles`, `signals`, plus optional 1-sentence grounded `explanation`). Evaluated offline via **holdout testing on imported lists** (hiding 20% of high-rated `COMPLETED` & `DROPPED` works to track `NDCG@10`, `Recall@20`, **Drop-Avoidance Rate**, and **Average Recommendation Popularity / long-tail coverage**) and online via watchlist adds, completion rate, and `dismissRecommendation` feedback. (ECHO-269, ECHO-314)


---

### Later: measuring the recommender

No recommender code or user lists exist yet, so none of this has been measured.

- **Taste clusters.** Check on real lists that the clusters are stable between runs, and decide what a user with fewer than three liked works gets.
- **Rating lift.** Check whether one highly rated work with a rare tag dominates a user's results.
- **Long lists.** Time the search with 2,000 and 15,000 watched works excluded inside Qdrant, and compare it with fetching more results and removing the watched ones afterwards.
- **Daily cost.** Count the Jev calls for one user's recalculation and multiply by the active users, before choosing who is recalculated each day.

---

## Privacy, GDPR Right-to-Erasure & Authentication Architecture

### 10.4 Privacy, Data Classification & Milestone 5 GDPR Right-to-Erasure (Article 17 — `Q-13`, `R-21`) — ECHO-307, ECHO-308

- **Data Classification:** (ECHO-308)
  - **Class 0 (Public Catalogue — Non-PII):** Anime, characters, episodes, studios, public ratings, Knowledge Graph, AI synopses/feel terms, and aggregate non-PII count tables (`character_view_total`, `character_daily_views`, `character_monthly_views`, and `anime_daily_activity` — zero `user_id`s; exempt from retroactive user erasure). (ECHO-308)
  - **Class 1 (Operational Metadata):** Hashed/truncated IP logs, OTLP traces (strictly scrubbed of cookies, emails, OAuth tokens, and raw query PII; max `<= 30 day` retention), and `catalogue_db`'s `UNLOGGED` `character_view_daily_dedupe(view_day, dedupe_hash)` keys (pseudonymous personal data kept **`<= 25 hours`** — deleted at `01:00 UTC` after each UTC day closes, `M-07` — zero raw IPs stored, excluded from WAL/PITR/standby replication and excluded from nightly R2 dumps via `--no-unlogged-table-data`; note that after a crash or failover the `UNLOGGED` table starts empty so a visitor can add `+1` once more that day). (ECHO-300, ECHO-268)
  - **Class 2 (User Personal Data — Milestone 5 `UsersService`):** Verified email, OAuth provider user IDs & AES-256-GCM encrypted OAuth tokens, watchlists, scores, AI taste summary (stored as plain queryable SQL so statistics and recommendations work without per-user DEKs; zero passwords stored). (ECHO-245, ECHO-251, ECHO-308)
- **Account Deletion (`UserErasureWorkflow` via Temporal — Durable & Idempotent, Run by `users_service`):** (ECHO-308)
  1. **Immediate Auth Kill:** `users_service` revokes & unlinks all `auth_valkey` keys tied to both `user_id` (`user:<id>:*`, `session:*`) **and** canonical `email_hash` (via a per-`email_hash` tracking set — zero Valkey `SCAN` — deleting active OTP challenges, OAuth state, and short-lived per-email rate-limit/cooldown keys) so the user is logged out and wiped from `auth_valkey` across every replica in `< 1 s`. (ECHO-245, ECHO-308)
  2. **Cancel Active User Jobs:** Cancel any running MAL import, provider sync, or taste-summary Temporal workflows for `user_id`. (ECHO-308)
  3. **Write-Ahead Erasure Replay Ledger (`F-12` — Written BEFORE Live Delete!):** Write the minimal, purpose-limited **erasure replay ledger** record (`erasure_id`, `user_id`, `erased_at`, `expires_at = erased_at + 35 days`) to an isolated encrypted store outside the `users_db` backup, auto-deleted by lifecycle at `expires_at`. Writing the ledger *before* live deletion closes the crash window where live deletion commits without a durable replay record (if the workflow crashes between Step 3 and Step 4, Temporal retries the delete, and any restore replay cleanly deletes the user anyway). **Alert if `UserErasureWorkflow` has not finished within `24 h`** so a stalled workflow never eats into the 35-day margin over 30-day backups! Under **GDPR Recital 26**, because `user_id` links to rows inside 30-day backups, this ledger is **minimal pseudonymized personal data** (never labeled "non-PII") — strictly purpose-limited to preventing account resurrection on restore and disclosed in the privacy notice and record of processing. (ECHO-308)
  4. **Hard-Delete Live Data:** Application-orchestrated cascade deleting all live `users_db` PostgreSQL rows (`users`, `user_oauth_links`, `user_watchlist_entry`, `user_taste_profile`, `custom_lists`, activity logs). (ECHO-308)
  5. **Historical Backups ("Beyond Use" + Store-Enforced Expiry + Mandatory Restore Order — `Decision 10.3`):** (ECHO-307, ECHO-308)
     - Rolling backups (`14-day` OVHcloud Business PITR + `30-day` nightly `age`-encrypted `pg_dump` in Cloudflare R2) are locked strictly for disaster recovery ("beyond use") and expire deterministically via **R2 Object Lifecycle rules** (`30 days`). **Hard rule:** never apply a bucket lock / WORM retention longer than the erasure window on the `users_db` backup prefix or erasure-ledger bucket (WORM locks in §12.2 apply strictly to public catalogue seed releases in `echora-seed`). (ECHO-307, ECHO-308)
     - **Mandatory Restore Order (Asserted in Quarterly Drills):** Restore `users_db` with `users_service` and all user-touching workers **stopped** (preventing restored accounts from emitting outbox events or starting jobs) → run `replay_erasure_ledger` → assert `0` resurrected rows for every active ledger ID → only then start `users_service` and enable traffic. (ECHO-307, ECHO-308)
- **Per-Store User-Data Erasure & Retention Ceiling (Basis for Privacy Notice):** (ECHO-308)

| Store Holding User Data / `user_id` | Erasure Path or Store-Enforced Expiry | Max Retention After Deletion |
|---|---|---|
| **`users_db` (Live PostgreSQL)** | Immediate hard-delete cascade in `UserErasureWorkflow` (including `watchlist_merge_conflict_archive`, `user_watchlist_provider_state`, and `user_watchlist_removal` tombstones) | Immediate (`< 1 min`) |
| **`watchlist_merge_conflict_archive` (Displaced Merge/Sync Rows, `SDR-08`, `Q-14`, `M-04`)** | Immediate deletion in `UserErasureWorkflow` + scheduled automatic purge (indexed on `archived_at`; disclosed in privacy notice per GDPR Art. 5(1)(e); purge also runs in §12.2 Step 4 on `users_db` restore) | **`<= 90 days` + 1 purge interval** |
| **`user_watchlist_removal` (Anti-Resurrection Tombstones, `M-04`)** | Minimal `(user_id, anime_id, removed_at)` row only; immediate deletion in `UserErasureWorkflow`, and pruned automatically once no linked provider lists the entry on a full diff or all providers are unlinked | Until unlinked / pruned / account erasure |
| **`auth_valkey` (Sessions, OAuth State, OTP & Per-Email Cooldowns)** | Immediate revocation & direct unlink by `users_service` (both `user_id` and per-`email_hash` tracking set — zero `SCAN`) | Immediate (`< 1 s`) |
| **`users_db` Backups (OVH PITR + R2 Dumps)** | DR-only ("beyond use"); `14 d` PITR / `30 d` R2 lifecycle rule (no lock `> 30 d`); scrubbed by `replay_erasure_ledger` if restored | `<= 30 days` |
| **`character_view_daily_dedupe` (`UNLOGGED` in `catalogue_db`, Post-M1, `M-07`)** | Pseudonymous daily-salted keys (zero raw IPs); scheduled `01:00 UTC` `DELETE WHERE view_day < current_date`; excluded from WAL/PITR/standby and from R2 dumps (`--no-unlogged-table-data`) | `<= 25 hours` |
| **Logs & Traces (`Loki`, `Tempo`)** | PII-scrubbed at ingest; store-enforced retention cap | `<= 30 days` |
| **Temporal Workflow Histories** | `echora` namespace retention counted from workflow close | `7 days` after close |
| **NATS `NOTIFICATION_EVENTS`** | JetStream max-age retention | `3 days` |
| **Erasure Replay Ledger (Isolated S3/R2)** | Purpose-limited minimal personal data (Recital 26); lifecycle-deleted at `expires_at` | `35 days` (`30 d` backup + `5 d` margin) |

### 10.5 Authentication, Session Lifecycle & Multi-Provider OAuth Architecture — ECHO-245, ECHO-286, ECHO-287, ECHO-274

Following OWASP 2025–2026 Authentication & Session Management guidance, authentication lives natively inside **`users_service` (Rust)** rather than an external Java/Go IdP or per-MAU SaaS — keeping `$0` per-user auth cost, 100% EU data sovereignty, native integration with `UserErasureWorkflow` (`Decision 10.3`), and first-class support for MAL/AniList OAuth refresh-token storage:

1. **Opaque Session Cookies (Never JWTs in `localStorage`):** (ECHO-245, ECHO-274)
   - Cookie name: **`__Host-echora_session`** (`__Host-` prefix enforces HTTPS `Secure`, `Path=/`, and forbids `Domain=` subdomain injection; paired with **`HttpOnly; SameSite=Lax`**; matches Cloudflare's `http.cookie contains "echora_session"` cache-bypass rule!). (ECHO-245, ECHO-274)
   - Token format: **256-bit cryptographically random opaque token** (`32` bytes base64url); **only its SHA-256 hash** is stored in **`auth_valkey`** (`noeviction` + HA), so even a Valkey memory dump cannot hijack live sessions. (ECHO-245)
   - Lifecycle: Rotate session ID on every login/privilege change (stops session fixation), `7–14 day` idle timeout / `90 day` absolute ceiling, **`< 1 ms` instant revocation** on logout / GDPR erasure / provider unlink, plus **"Sign out all devices"** (`user:<id>:sessions` set). (ECHO-245)
2. **Passwordless Email Verification Codes (`Linear`-Style — Zero Passwords, `Q-16`, `Q-17`, `Q-18`, `SDR-18`, `SDR-19`) & Transactional Email:** (ECHO-245)
   - **No passwords or `Argon2id`:** Both email sign-up and sign-in use a single-use **6-digit numeric** verification code sent to the user's email; signing back in after logout uses a fresh email code. Because email ownership is verified before any account or session is created, unverified password accounts and password pre-hijacking cannot exist. (ECHO-245)
   - **OTP challenge storage, browser binding & anti-lockout cooldowns (owned by `users_service` in `auth_valkey`, `Q-17`, `SDR-19`):** (ECHO-245)
     - Generate CSPRNG **6-digit numeric** codes (`10 min` TTL, single-use, **purpose-bound** to `login`, `email_change_old`, or `email_change_new` so codes cannot be replayed across flows), stored in `auth_valkey` **only as a keyed HMAC-SHA256 digest** (key held in `users_service`'s secret store, never in `auth_valkey`, so a Valkey dump cannot be brute-forced offline). (ECHO-245)
     - **Browser-binding cookie (`__Host-echora_otp_tx`, `HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=600`):** Set on `POST /auth/email/start` and cleared on verify/lockout; challenges are keyed per `(email_hash, sha256(tx))` and tracked in a per-`email_hash` set for `O(1)` erasure. Requesting a new code cancels **only that browser's** prior challenge — a stranger typing the owner's email in another browser cannot cancel the owner's active code or burn its attempts. *(Trade-off recorded: the code must be entered in the same browser where it was requested; the code email explicitly says "Enter this code in the browser where you asked for it".)* (ECHO-286, ECHO-274)
     - **Short progressive cooldowns (no 24-hour lockout):** Max **`5` wrong attempts** per challenge (invalidating that challenge immediately). Count both request limits (**`60 s`** resend cooldown + max **`3–5` requests per `15 min`** returning `429` + `Retry-After`) and repeated-failure cooldowns **per `email_hash`** (never per `tx`, since an attacker can drop the cookie), stacked with Turnstile and per-IP throttling (`30–60 min` IP challenge/block on cross-account abuse). After `3` consecutive failed/exhausted OTP challenges for an `email_hash`, apply a **progressive short cooldown (`15 min → 30 min → 60 min`, doubling up to a `< 24 h` cap finalized at M5 build time and resetting on successful sign-in)** and send at most one daily security notice (*"Someone is trying to sign in to your Echora account"*) after the first cooldown. *(Sustained-guessing reference at `10^6` space: `~0.24%/day` [`~58%/yr`] at `2,400` tries/day uncapped; `~0.13%/day` [`~37%/yr`] at a flat `15 min` cooldown; `~0.036%/day` [`~12%/yr`] at a `60 min` cap — accepted alongside the residual risk that a stranger can consume the `15 min` request budget on a new device.)* Consume codes atomically (`GETDEL` / Lua) and rotate `__Host-echora_session` on success. (ECHO-286)
   - **Canonicalization & anti-enumeration:** Return a generic *"If that email is valid, we sent a verification code"* response on `/auth/email/start`. Canonicalize emails strictly by **trim + lowercase only** (never strip dots or `+tags`, which are Gmail-specific) with `UNIQUE (lower(email))` in `users_db` and immutable UUIDv7 `user_id` as the account primary key. (ECHO-286)
   - **Email change & lost-mailbox recovery (`Q-18`):** (ECHO-286)
     - *Normal email change (authenticated user):* Require verifying **both** the current email (`email_change_old`) and the new email (`email_change_new`) with purpose-bound 6-digit codes, enforce `UNIQUE (lower(new_email))` (never auto-merge accounts), update `users.email` atomically, send a **security notice to the old email**, and **revoke all other active sessions** (rotating the current session). (ECHO-286)
     - *Lost / unreachable old mailbox ("dead email"):* If the user has a linked social login (**Google, Apple, or Discord**), allow self-serve email change only after a **fresh provider confirmation** — completing a `/auth/callback/<provider>` round trip for the same `(provider, external_user_id)` linked to `user_id` within the last **`5 min`**, stored single-use in `auth_valkey` keyed by the current session ID and consumed atomically on email change *(optionally passing Google `prompt=select_account` or Discord `prompt=consent` for a visible confirmation step; none of the three providers advertises `prompt=login` or `auth_time`, so this proves the **same browser** holds the victim's provider session — blocking a stolen `__Host-echora_session` cookie on another machine, while someone already sitting at an unlocked browser with an active provider session passes)* — followed by verifying `email_change_new`, enforcing `UNIQUE (lower(new_email))`, sending a security notice to the old email, and revoking all other sessions. If the user has **no linked social login**, there is no automated recovery (documented in settings/help, encouraging users to link a backup social login or future Passkey). (ECHO-286)
   - **Transactional delivery & NIST SP 800-63B accepted trade-off:** Send codes and link/unlink/email-change security alerts via an EU transactional email provider (e.g., Brevo EU), registering Echora's outbound sender domain with **SPF + DKIM** in **Apple's Private Email Relay** settings before M5 launch so emails to Apple `is_private_email` users do not bounce (§12.4). Under NIST SP 800-63B §3.1.3.1, email-code login is an explicitly accepted UX trade-off: Echora account security equals the user's mailbox security, mitigated by security alert emails and code emails stating *"Echora will only ask for this code on echora.app — enter it in the browser where you asked for it"*, with optional future **Passkeys (`webauthn-rs`)** as the phishing-resistant upgrade path. (ECHO-286)
3. **Social Login & Multi-Provider Linking (`Q-15`, `Q-16`, `SDR-18` — Per-Provider OAuth/OIDC Matrix):** (ECHO-286)
   - **Day-1 social logins:** **Google, Apple, and Discord** ship on Day 1 of Milestone 5 accounts. Echora does **not** run its own OIDC *Provider* (Keycloak/Hydra), since there is no third-party "Sign in with Echora" or multi-product SSO requirement. (ECHO-286)
   - **Per-provider protocol matrix (checked against provider discovery docs & references — never assume uniform PKCE/`id_token` across providers):** (ECHO-286)

     | Provider | Role | Protocol | PKCE | `id_token` + `nonce` | Callback & Pre-Auth Cookie `SameSite` |
     |---|---|---|---|---|---|
     | **Google** | Social login | OIDC (`openidconnect`; scopes `openid email profile`) | `S256` | Yes | `GET` (`SameSite=Lax`) |
     | **Apple** | Social login | OIDC (`openidconnect`; scopes `name email`) | None advertised (`state`, `nonce`, signed `client_secret` JWT) | Yes | `POST` `form_post` (`SameSite=None; Secure`) |
     | **Discord** | Social login | **OAuth 2.0** (`oauth2`; scopes **`identify email`**, identity from `/users/@me` over access token) | `S256` | No | `GET` (`SameSite=Lax`) |
     | **MAL** | Account linking | OAuth 2.0 (`oauth2`) | **`plain` only** *(browser-binding cookie is essential)* | No | `GET` (`SameSite=Lax`) |
     | **AniList & Kitsu** | Account linking | **Open M5 build-time check** (grant types & PKCE verified before build; Echora **never** collects provider passwords — if no redirect flow exists, replacement [import vs. no linking] is an open M5 author decision) | Check at M5 build | No | Check at M5 build |

   - **Social Login Account Resolution & Collision Guard (`Q-16`, `SDR-18` Option A — Never Auto-Merge by Email):** (ECHO-287)
     1. Look up `(provider, external_user_id)` in `user_oauth_links`. If found → sign in directly to that `user_id`. (ECHO-287)
     2. Otherwise, **require a provider-verified email before querying `users_db` by email:** accept boolean `true` **or** string `"true"` for Google & Apple `email_verified` (Google's documented example sends `"true"` as a string; pin with a unit test and reject anything else) and boolean `true` for Discord `verified` (requires `identify email` scopes). If email is missing or unverified → reject before touching `users_db` (*"Please verify your email on `<provider>` first, or sign in with an email code"*). (ECHO-287)
     3. Query canonical `lower(email)` in `users_db`: (ECHO-287)
        - **No match:** Create the new `user_id` with that verified email and link `(provider, external_user_id)` in `user_oauth_links` by default *(Apple `is_private_email` relay addresses create a distinct account unless manually linked; email-code login works normally once the sender domain is registered with Apple)*. (ECHO-287)
        - **Match exists (`SDR-18` Option A):** **Never auto-merge.** Return a collision prompt explaining an account with that email already exists and offering a user-clicked **"Sign in with email code"** button (never auto-sending an email inside `/auth/callback/<provider>`), after which they can link the social provider in **Profile → Linked Accounts**. *(Showing "account already exists" here is safe against email enumeration **strictly because** Step 2 verified email ownership via the IdP first — never reorder Steps 2 and 3.)* (ECHO-287)
   - **Profile → Linked Accounts & Account-Takeover Guard:** Any already-authenticated user (`__Host-echora_session`) can link or unlink social login providers (**Google, Apple, Discord**) and anime-list providers (**MAL, AniList, Kitsu**) via `user_oauth_links` (`UNIQUE (provider, external_user_id)`, AES-256-GCM encrypted OAuth access/refresh tokens). Every account holds a verified email by construction, so email-code sign-in remains available even if all social providers are unlinked. Send an out-of-band security notification email to the user's primary email whenever a sign-in provider is linked or unlinked. (ECHO-287)
4. **CSRF, Ephemeral Pre-Auth Cookie (`__Host-echora_oauth_tx`), Sole `auth_valkey` Ownership & Outage Degradation (`R-21`, `SDR-01`, `Q-15`):** (ECHO-287, ECHO-274)
   - **Non-callback endpoints (`POST /graphql`, `POST /api/v1/*`, and non-callback `/auth/*` routes such as email code request/verify, logout, linking initiation):** Enforce `SameSite=Lax` on `__Host-echora_session` + strict `Origin` header check matching the canonical site origin (`https://echora.app`) + custom request header **`X-Echora-Client`** (same-origin browser calls are never preflighted, while cross-origin pages cannot attach a custom header because the browser would preflight and no CORS policy allows it; `X-Requested-With` removed) + `Content-Type: application/json` on JSON routes. (ECHO-274)
   - **OAuth / OIDC callback routes (`/auth/callback/<provider>`) & `__Host-echora_oauth_tx` browser-binding flow:** Exempt from the `Origin` / `X-Echora-Client` / JSON rule (covering Apple's cross-site `form_post` `application/x-www-form-urlencoded` `POST` from `appleid.apple.com`). Because `users_service` is gRPC-only and stays the sole owner of `auth_valkey`: (ECHO-287, ECHO-274)
     1. **`UsersService.StartAuth`** generates a 256-bit random browser-binding token `tx`, stores `SHA-256(tx)` alongside `(state, pkce_verifier?, nonce?, provider, mode, user_id?)` in `auth_valkey` (`600 s` TTL), and returns `(tx, authorization_url)`. (ECHO-287)
     2. **`crates/backend`** returns **`200 OK` JSON `{ "authorizationUrl": "..." }`** alongside **`Set-Cookie: __Host-echora_oauth_tx=<tx>; HttpOnly; Secure; Path=/; Max-Age=600`** (no `Domain=`; `SameSite=Lax` for `GET` callbacks, `SameSite=None` **strictly** for Apple `form_post`) — never a `302` on a `fetch()` route, which browsers fail when following cross-site — and the frontend navigates with `window.location.assign(authorizationUrl)`. *(Concurrent sign-ins in two tabs of the same browser overwrite this single cookie; the earlier callback fails safely with `"Sign-in expired, please try again"`.)* (ECHO-274)
     3. On `/auth/callback/<provider>`, **`crates/backend`** forwards `(cookie_tx, callback_params)` to **`UsersService.CompleteAuth`**, which enforces the two universal invariants (**atomic single-use `state` consumed via `GETDEL`** + **`SHA-256(cookie_tx)` match**) plus the provider's matrix checks above (PKCE / `id_token` + `nonce` / `/users/@me`), issuing `__Host-echora_session` on success. **`crates/backend` clears `__Host-echora_oauth_tx` (`Max-Age=0`) on every callback outcome.** *(Apple disallows `localhost` and IP redirect URIs, so local Sign in with Apple testing requires an HTTPS dev hostname.)* (ECHO-286, ECHO-287, ECHO-274)
   - **One-owner-per-store session validation:** **`users_service` alone reads and writes `auth_valkey`** (`crates/backend` never holds `auth_valkey` credentials or network access!). On authenticated M5 requests, `crates/backend` calls **`UsersService.ValidateSession`** over app-native `cert-manager` mTLS (`users_service:8008`, verified caller SAN `sa/backend`) with no local session cache by default (`< 1 ms` intra-VPC, preserving `< 1 s` instant logout/revocation). (ECHO-286, ECHO-287, ECHO-274)
   - **Graceful outage degradation (`R-02`):** If `UsersService.ValidateSession` fails or times out during a public catalogue request (`anime(id)`, `browseAnime`, `search`), `crates/backend` **continues as anonymous** — serving public catalogue data normally and returning personal fields (`viewer`, `viewerEntry`) as `null` with `errors[]` and `Cache-Control: no-store` so a `users_service` outage never takes down public discovery. (ECHO-274)


## Code Patterns

How `users_service` is built. The patterns it shares with `crates/backend` (ports, errors, settings, the gRPC wrapper, shutdown) are explained in [[backend_service|Backend Service §6.7]], and this section covers what is specific to accounts, watchlists and sync.

| Pattern | Where | What it gives | Cost |
|---|---|---|---|
| Three crates, two deployments | `users_db`, `users_workflows`, `users_service` | Fast session checks, untouched by imports and syncs | Low to medium |
| Decisions kept free of I/O | `users_workflows` | Every sync conflict tested as a plain function | Low |
| Validated types | `users_workflows`, `users_db` | Raw tokens cannot be stored, and only user edits can be pushed | Low |
| Enums for providers | `users_service`, `users_workflows` | A new provider fails the build until every place handles it | Low |
| SQL functions over one transaction | `users_db` | A watchlist edit and its counters commit together | Low |
| Signed deltas for counters | `users_db` | Exact counts without locking a popular work's row | Medium |
| Durable workflows | `users_workflows` | Erasure, sync, import and recommendations survive crashes | Medium to high |
| Single-use sign-in state | `users_service/src/auth/` | Codes and callbacks cannot be replayed | Medium |

### Crates and deployments — ECHO-245

```mermaid
flowchart LR
    Backend["crates/backend"] -->|"gRPC :8008"| API
    subgraph Users["One container image"]
        API["users-service<br/>gRPC API + Temporal client"]
        Worker["users-worker<br/>Temporal worker + NATS consumer"]
    end
    API -->|"starts workflows"| Temporal["Temporal"]
    Temporal --> Worker
    API --> Stores[("users_db<br/>auth_valkey")]
    Worker --> Stores
    Worker --> Outside["Providers, email,<br/>PostgresService, VectorService,<br/>AgentService"]
    NATS["NATS ANIME_EVENTS"] --> Worker

    classDef service fill:#dbeafe,stroke:#2563eb,color:#111
    classDef store fill:#dcfce7,stroke:#16a34a,color:#111
    classDef outside fill:#fef3c7,stroke:#d97706,color:#111
    class Backend,API,Worker service
    class Stores store
    class Temporal,Outside,NATS outside
    style Users fill:#f5f3ff,stroke:#7c3aed
```

- **`users_db`** holds the SQLx migrations and the query functions.
- **`users_workflows`** holds the Temporal workflows, activities and ports, and the sync and recommendation rules. It has no `PgPool` and no Valkey connection, so workflow tests run in memory, as in `crates/temporal_workflows`.
- **`users_service`** is the thin binary, with a `serve` and a `worker` mode.
- **The two modes run as two Kubernetes Deployments**, from the same image and Helm chart with different arguments.
  - `users-service` answers gRPC on `:8008` and only starts or signals workflows. Only `sa/backend` may call it. (ECHO-296)
  - `users-worker` runs the workflows and reaches `users_db`, `auth_valkey` and the providers directly. It never serves `:8008`.
- **Why they are separate:** Temporal's production guidance advises against running workers inside an API process. A large import would compete with session checks that must finish in about a millisecond, the two scale on different load, and an old worker version has to stay alive until its running workflows finish, while the API should roll out at once.

**Ports** in `users_workflows/src/ports.rs`: `UsersPersistencePort`, `AuthValkeyPort`, `ProviderSyncPort`, `CatalogueLookupPort`, `VectorRecommendPort`, `AgentRerankPort`, `ErasureLedgerPort` and `EmailDeliveryPort`. Tests use fakes, since no provider, email service or R2 bucket may be called live. `users_db` itself has no port: it has one implementation, is called directly and is tested with `#[sqlx::test]`.

**Errors and mapping:** `users_db` and `users_workflows` have their own opaque error structs. One `map_users_error(&err) -> tonic::Status` function turns them into gRPC statuses with `google.rpc.ErrorInfo`, logs the full error for `INTERNAL` and returns a fixed message, like `map_db_error` in `postgres_service`. Proto messages are destructured without `..` in `users_service/src/mapping/`.

**Settings:** `UsersSettings` follows the `from_lookup` pattern in its own crate. It holds the database and Valkey URLs, the OAuth credentials of each provider, the key that encrypts provider tokens, the key for email codes and the email API credentials. A missing one fails the start outside `development`.

### Decisions free of I/O — ECHO-292, ECHO-293, ECHO-286, ECHO-269, ECHO-260

The hardest bugs are in small rules, so each rule is a function that takes its inputs and the current time and returns what to do. Activities then do it.

```rust
pub fn resolve_provider_pull_entry(
    local_entry: Option<&LocalWatchlistSnapshot>,
    provider_state: Option<&ProviderSyncState>,
    removal_tombstone: Option<&RemovalTombstone>,
    incoming: &NormalizedProviderEntry,
    now: DateTime<Utc>,
) -> PullResolution
```

- **Sync:** the echo guard, conflicts, tombstones and the mass-removal limit. Each case of §5.1.4 is a unit test: known drift with an unchanged `updatedAt`, a pending value confirmed by a pull, the `5 s` tie, the score `8 → 9 → 8`, a tombstone, and `PARTIAL_SOURCE_SKIPPED`. (ECHO-293)
- **Import:** the XML parser reads from any `std::io::Read`. (ECHO-292)
  - `flate2::read::MultiGzDecoder` unpacks `.xml.gz`. `GzDecoder` would silently stop after the first part of a file made of several gzip parts.
  - `.take(25 * 1024 * 1024 + 1)` limits the unpacked size, and a larger file is refused with `413`.
  - `quick-xml` runs without DTDs and with bounded element and attribute buffers.
- **Email codes:** the attempt count, the growing cooldown and the once-a-day notice. (ECHO-286)
- **Recommendations:** rating lift, taste clusters, and the table that turns Jev's probabilities into a decision. (ECHO-269, ECHO-260)

### Validated types — ECHO-245

- **`CanonicalEmail`** only trims and lowercases.
- **`OpaqueSessionToken`** is wiped from memory when dropped and has neither `Display` nor `Serialize`. It turns into a `SessionTokenHash`, and the Valkey functions accept only `&SessionTokenHash` or `&OtpHmacDigest`, so storing a raw secret does not compile.
- **`OtpPurpose`** (`Login`, `EmailChangeOld`, `EmailChangeNew`) is part of both the hashed input and the Valkey key. (ECHO-286)
- **`ChangeOrigin`** has the values of §5.1.4. `OutboundPushIntent::from_change(origin, ...)` is the only way to build a push, and it returns one only for `UserAction`. (ECHO-293)
- **`EncryptedTokenBlob { key_id, nonce, ciphertext }`** holds a provider token. The `key_id` says which key encrypted it, so new tokens use the current key while older rows stay readable during a key rotation. (ECHO-251)

### Enums for providers — ECHO-251, ECHO-287, ECHO-292, ECHO-293

`SocialLoginProvider`, `ListSyncProvider` and `ImportFormat` (`MAL_XML`, `ANIDB_XML`) are closed enums with one small module per provider (`providers/{google,apple,discord,mal,anilist,kitsu}.rs`). Each module keeps its JSON types private. The build fails until a new provider is handled everywhere, or until Kitsu is removed everywhere if it turns out to have no redirect flow.

- `oauth2` v5 and `openidconnect` v4 track configured endpoints in their types. An enum such as `SocialLoginClient { Google, Apple, Discord }` holds the finished clients without trait objects. (ECHO-287)
- **Apple** needs `ResponseMode::new("form_post")`, reads `code` and `state` from a form body, and uses a `client_secret` that is a JWT signed with ES256 from the team ID, key ID and `.p8` key, valid for up to 6 months. (ECHO-287)

### One transaction per edit — ECHO-247

- Functions in `users_db` take `conn: &mut PgConnection`, as in `crates/postgres_db`. A function that belongs to a larger edit never takes the pool, since it could then write on a second connection.
- One watchlist edit writes up to five things in one transaction:
  1. the entry with its `last_active_day`;
  2. the deltas for the watch counters and the progress histogram;
  3. a daily-activity delta, only when `last_active_day` changes;
  4. the provider state, pending or last seen; (ECHO-293)
  5. a tombstone or an archived row. (ECHO-293)
- `begin_timed_write_tx` and `begin_timed_read_tx` set `statement_timeout` and `lock_timeout = '5s'` for the transaction.
- Queries are checked at build time through `.sqlx/`, and every rule has a `#[sqlx::test]`, including the one where a failed first push followed by a full comparison keeps the entry.
- A transaction that locks several rows takes them in one fixed order, as `postgres_db` does.

### Signed deltas for counters — ECHO-247

Raising a counter inside each edit would make everyone who watches the same new episode wait for one row. An edit therefore appends small `+1` and `-1` rows, which lock nothing shared.

- **Every `60 s` one job folds them**, in one transaction:
  1. Claim up to `5,000` delta rows with `ORDER BY id FOR UPDATE SKIP LOCKED`.
  2. Add them up per work and write the totals with `INSERT ... ON CONFLICT DO UPDATE`, ordered by `anime_id`. The histogram and the daily activity work the same way.
  3. Delete the claimed rows.
- The fixed order prevents deadlocks. A bare `DELETE ... ORDER BY` does not guarantee one. `40P01` is still retried with growing waits.
- Only one fold runs at a time. A Temporal schedule starts it and skips a run while the last one is still going.
- **Open point:** one claim of 5,000 rows every 60 seconds folds at most 83 rows a second, so a large import can leave a growing backlog. One claim takes about 21 ms, so a run has time to repeat until fewer than 5,000 rows are left. (ECHO-247)
- The weekly full count checks that nothing has drifted.
- A merge locks the two works in ID order, smaller first.
- A counter can be up to `60 s` behind. The user's own entry is always current.

### Durable workflows — ECHO-251, ECHO-269, ECHO-292, ECHO-293, ECHO-308

| Workflow | ID | Repeat starts |
|---|---|---|
| `UserErasureWorkflow` (ECHO-308) | `erase-user-<user_id>` | One per user |
| `SyncProviderWatchlistWorkflow`, push (ECHO-293) | `sync-push-<user_id>-<provider>` | Edits within `~5 s` are combined by a signal and a timer |
| `SyncProviderWatchlistWorkflow`, pull (ECHO-293) | `sync-pull-<user_id>-<provider>` | `USE_EXISTING` joins the running one |
| `ImportUserListWorkflow` (ECHO-292) | `import-list-<user_id>-<idempotency_key>` | The same upload runs once |
| `RecomputeUserRecommendationsWorkflow` (ECHO-269) | `recompute-recs-<user_id>` | `USE_EXISTING`, and a change during a run starts one more round, as in `RefreshAnimeWorkflow` |

- **Erasure** runs its steps in the order of §10.4, and each can be repeated safely: `revoke_auth_valkey`, `cancel_active_user_workflows`, `write_erasure_replay_ledger`, `hard_delete_users_db`. The delete also appends the negative counter deltas and leaves the anonymous daily activity alone.
- **A push** saves its values as pending before the call. Success makes them the last seen values, and a confirmed failure clears them. After a timeout they stay, and the next pull settles them.
- **Import** offers a preview before the commit and never adds daily activity.
- Workflow code reads no clock, uses no randomness and does no I/O outside activities. Worker versions are pinned by build ID.
- **Only IDs and small values go through workflow history.** An uploaded file is parsed as a stream inside size limits, or kept briefly in temporary storage, and never stored in Temporal.

### Single-use sign-in state — ECHO-245, ECHO-286, ECHO-287

- **`GETDEL`** reads and removes the OAuth `state` and the `5 min` provider confirmation in one step. The hashes are compared in Rust with `subtle::ConstantTimeEq`, never `==`.
- **Email codes use a Lua script**, run with `redis::Script`. It checks the attempts left, compares the 32-byte digest and deletes the challenge on a match or on the fifth attempt, all in one step, so two requests cannot use one code. Lua's `==` does not take constant time, so the script compares byte by byte with `bit.bxor`.
- The `ConnectionManager` has explicit response timeouts, so a slow Valkey fails a request instead of holding it.
- The sets `user:<user_id>:sessions` and `email:<email_hash>:keys` are updated in the same pipeline or script that creates a key, and expire too. Erasure and "Sign out all devices" read them and never use `SCAN`.
  - **Open point:** a set expires as a whole, so expired members stay as long as new keys keep renewing it. After 20,000 sign-ins a set still held all 20,000 members, while a sorted set scored by expiry time held the 360 live ones. (ECHO-245)
- Tests against a separate test database (`16–31`) cover two verifications at once, an expired browser cookie, a wrong purpose and erasure.

### Undoing a merge — ECHO-247, ECHO-243

`users-worker` learns about an undone merge from NATS, through its own durable pull consumer on `ANIME_EVENTS`. It may read that stream and never publish. A missed or repeated notice is safe, because it only reverses rows recorded for that merge that are not reversed yet. **Still open:** which subject and message the notice uses. This is decided when `UnmergeAnime` is built. (ECHO-243)

### Patterns left out

| Pattern | Why it is left out |
|---|---|
| Generic `Repository<T>` and boxed unit-of-work traits | `postgres_db` works with plain functions over `&mut PgConnection`. Traits around a `sqlx` transaction cause lifetime problems and give nothing with one database |
| Event sourcing | Watchlists are plain relational state, and keeping every event conflicts with erasing a user |
| One encryption key per user | `Decision 10.3`: it breaks SQL statistics and ties erasure to key backups |
| Sticky sessions | `Decision 8.3`: every pod can check every session |
| A row for each watched episode | It would add about `40–400 GB` ([[platform_infrastructure\|§7.3C]]). `episodesWatched` stays a count |
| Passing one provider's change on to the others | It creates endless echo loops (§5.1.4) |

### Build order

1. **Before accounts launch:** the crates and the proto, the validated types, sign-in, social login and `UserErasureWorkflow`. (ECHO-245, ECHO-286, ECHO-287, ECHO-308)
2. **Watchlists, sync and import:** transactions and counters first, then linking, import and sync. (ECHO-247, ECHO-251, ECHO-292, ECHO-293)
3. **Recommendations and the backend side.** (ECHO-260, ECHO-269, ECHO-274, ECHO-314)


### Sources

- Temporal, worker deployment and versioning: https://docs.temporal.io/
- `oauth2` and `openidconnect`: https://docs.rs/oauth2, https://docs.rs/openidconnect
- `redis` and Valkey (`GETDEL`, scripts, connection timeouts): https://docs.rs/redis, https://valkey.io
- `flate2` and `quick-xml` (multi-part gzip, size limits): https://docs.rs/flate2, https://docs.rs/quick-xml
- PostgreSQL, `FOR UPDATE SKIP LOCKED` and lock order: https://www.postgresql.org/docs/current/explicit-locking.html


## Trade-Off Decisions (`Decision 10.3` & `Decision 10.4`)

#### `Decision 10.3` — Milestone 5 GDPR Right-to-Erasure, Backup Handling & Session Ownership (`Q-13`, `R-21`) — `[Decided]` → Option A (Live Delete + "Beyond Use" Backups + Automated Replay Ledger) — ECHO-307, ECHO-308

> **Decision (`[Decided]`):** Adopt **Option A** — orchestrate GDPR Article 17 deletions via a durable, idempotent Temporal **`UserErasureWorkflow`** owned by `users_service` (immediate `< 1 s` `auth_valkey` session kill → cancel active user workflows → **write-ahead erasure replay ledger BEFORE live delete**, alerting if `UserErasureWorkflow` has not finished within `24 h` per `F-12` → hard-delete all live `users_db` rows), keep rolling backups strictly DR-only ("beyond use") with store-enforced deterministic expiry (`14 d` OVHcloud PITR; `30 d` R2 Object Lifecycle rule with no bucket lock outlasting the erasure window), and maintain the isolated **erasure replay ledger** (classified accurately under GDPR Recital 26 as minimal, purpose-limited pseudonymized personal data, auto-deleted at `35 days` and disclosed in the privacy notice) automatically replayed during every restore **with `users_service` and user workers stopped** and verified in quarterly restore drills. Encrypt **only OAuth access/refresh tokens** (`user_oauth_links`, AES-256-GCM with one rotated application KEK) so watchlists and scores remain plain queryable SQL. Enforce sole `auth_valkey` ownership in `users_service` (`crates/backend` validates sessions via `UsersService.ValidateSession` over mTLS, degrading gracefully to anonymous on outage per `R-02`). Rejected Option B (per-user DEK crypto-shredding introduces key-backup expiry traps, key-store fragility, and prevents SQL watchlist stats).

#### `Decision 10.4` — Authentication & Session Architecture — `[Decided]` → Option A (Built-In Rust Auth in `users_service`) — ECHO-245, ECHO-286, ECHO-287, ECHO-274

> **Decision (`[Decided]`):** Adopt **Option A** — implement passwordless authentication natively inside **`users_service` (Rust)** using **`Linear`-style single-use 6-digit email verification codes** (zero passwords / zero `Argon2id`; purpose-bound keyed HMAC-SHA256 stored in HA `auth_valkey` owned solely by `users_service`, `10 min` TTL, `__Host-echora_otp_tx` browser binding, short progressive per-`email_hash` cooldowns `15 → 30 → 60 min` with daily attack notice and no 24-hour lockout, both-email change codes or `5 min` fresh provider confirmation on lost mailbox, and EU transactional email with Apple Private Email Relay SPF/DKIM registration), Day-1 social login via the §10.5 per-provider matrix (**Google** & **Apple** `form_post` via OIDC `openidconnect`; **Discord** `identify email` via OAuth 2.0 `S256` + `/users/@me`) with **`SDR-18` Option A strict `(provider, external_user_id)` matching** (requiring verified provider email before lookup, never auto-merging by email, and supporting **Profile → Linked Accounts** for Google/Apple/Discord alongside MAL/AniList/Kitsu; **MAL** OAuth 2.0 `plain` PKCE; **AniList/Kitsu** grant types checked at M5 build time, never collecting provider passwords; no self-hosted OIDC *Provider* needed), **OWASP `__Host-echora_session`** `HttpOnly; Secure; SameSite=Lax` opaque session cookies + ephemeral **`__Host-echora_oauth_tx`** browser-binding pre-auth cookie (set on `200` JSON `{ authorizationUrl }` and cleared on callback by `crates/backend`, SHA-256-hashed with atomic `GETDEL` `state` in `auth_valkey`), same-origin CSRF `Origin` + `X-Echora-Client` checks on `:8000`, and optional future Passkeys (`webauthn-rs`). Rejected Option B (`Ory Kratos` extra Go IdP/schema sync overhead) and Option C (`Clerk` US residency + steep per-MAU cost while still requiring custom MAL/AniList OAuth linking). Phase 10 is complete.


## Pre-Milestone 5 Auth Prerequisite — ECHO-286

- **Pre-Milestone 5 Auth Prerequisite (Before Turning On Sign in with Apple — `Q-16`, `SDR-18`):** (ECHO-286)
  - Register Echora's outbound transactional email sender domain (e.g., Brevo EU) with **SPF + DKIM** in **Apple's Private Email Relay** settings and verify in staging that both email verification codes and link/unlink security notices deliver cleanly (no bounces) to an Apple `is_private_email` relay address. (ECHO-286)
