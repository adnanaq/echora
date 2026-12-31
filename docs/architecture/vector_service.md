---
title: Vector Service Search API & Qdrant Sync Contracts
date: 2026-12-28
tags:
  - architecture
  - vector-service
  - qdrant
  - search
  - python
status: approved
related:
  - "[[Architecture Index]]"
  - "[[backend_service]]"
  - "[[event_driven_architecture]]"
  - "[[platform_infrastructure]]"
  - "[[agent_service]]"
---

# Vector Service Search API & Qdrant Sync Contracts (`apps/vector_service`)

> Planned under `P-ECHO-24` (*Vector Search API*, `I-3`) and `P-ECHO-13` (*Catalogue events and vector sync*, `I-4`). Sections and decisions numbered 1–6 are in [[backend_service|Backend Service]], except the ones on this page.

## Qdrant Payload Index Expansion — ECHO-290, ECHO-294, ECHO-295

##### Sub-Decision 1.4B — Expanding Qdrant Payload Indexes (`GAP-5`) — `[Decided]` → Option 1 — ECHO-290, ECHO-294, ECHO-295

> **Decision (`[Decided]`):** Adopt **Option 1** — add `company_ids` (canonical `company.id` UUIDv7s) and `themes` as **Qdrant payload keyword indexes** (zero new embeddings; <5 MB RAM across 40k anime points) in `qdrant_config.py` / `VectorService` indexer, and plan `atmosphere`/`mood` payload indexes for Milestones 3–4. When `AnimeSearchFilterInput.companyIds` is non-empty, `crates/backend` resolves any merged company IDs via `PostgresService.ResolveCompanyIds` (cached in `moka`: `60 s` for live IDs, `24 h` for permanently merged IDs) **before** calling `VectorService.Search` so `/search` and `/anime` stay in parity (`M-08`). Note also the live-code field names `is_nsfw` and `duration_seconds` (`docs/qdrant_payload_filters.md` needs syncing). Rejected Option 2 (keeping studio/theme filtering Browse-only).

| Option | Search UX | Qdrant Indexing & Memory Trade-Off |
|---|---|---|
| **Option 1 *(Selected)*: Add `company_ids` (studios) + `themes` to `qdrant_indexed_payload_fields` (and `atmosphere`/`mood` when Milestones 3–4 land)** | Lets users run studio- and theme-filtered semantic searches (e.g., *"dark thriller by Madhouse"*) with exact Qdrant pre-filtering—never broken Backend post-filtering (which destroys top-K recall). | Adding 2–4 keyword payload indexes on ~40k anime points adds negligible RAM (<5 MB) and ~0 ms query overhead in Qdrant, and keeps `AnimeSearchFilterInput` nearly identical to `AnimeBrowseFilterInput`. |
| **Option 2 *(Rejected)*: Do NOT add `company_ids` / `themes` to Qdrant; keep them Browse-only** | Studio and theme filtering only works on `/anime` Browse, not `/search` Hybrid Search. | Zero change to `qdrant_config.py`, but creates UX asymmetry between `/anime` and `/search` filter bars. |


## Derived Adult-Content Sync & Semantic Search Paging Contracts — ECHO-290, ECHO-257, ECHO-121

- **Qdrant propagation & repair (`M-05`):** Episode and character Qdrant points carry the exact same derived `is_nsfw` rule (`must: is_nsfw = false`). Because an anime `is_nsfw` flip or visibility change (merge/delete/unmerge) does **not** bump episode or character `version`, `PostgresService` sets **`derived_flags_changed: bool`** on the anime outbox event in the same transaction (always `true` on merge, delete, and unmerge) and emits **only** the anime event (zero per-episode/per-character outbox fan-out). Whenever `derived_flags_changed` is `true`, `VectorService`'s consumer runs two idempotent steps bypassing per-entity version checks (safe across crash-and-redelivery): **(1)** updates all of that anime's episode points in **one** filtered Qdrant `set_payload` call (`anime_id = X`), and **(2)** queries `PostgresService` at apply time for linked characters' current `is_nsfw` (`COALESCE(bool_and(a.is_nsfw), false)` over `character_animeography → anime_visible`) and updates affected character points. Every Qdrant point stores **`derived_payload_hash`** beside `text_embed_hash`/`image_embed_hash`, and `PostgresService.ListEntityVersions` adds **`bool is_nsfw = 3`** on `EntityVersion` so `VectorService` alone owns the `derived_payload_hash` recipe and `ECHO-121`'s comparison job repairs any point whose `version` matches but whose `derived_payload_hash` drifted! (ECHO-246, ECHO-257, ECHO-121)
- **Strict validation in `VectorSearchService.Search`:** Add `optional int32 offset` and enforce `offset >= 0`, `limit >= 1`, `offset + limit <= 100`, returning gRPC **`INVALID_ARGUMENT`** naming the received values and bound (e.g., `offset 90 + limit 20 exceeds 100`) with `google.rpc.ErrorInfo.reason` set (`R-03`, removing `_normalize_limit`'s silent clamping). (ECHO-290)
- **Fixed `prefetch_limit` (`>= 100`, Zero Legacy):** Replace `QdrantConfig.prefetch_limit_multiplier` with one fixed **`prefetch_limit` (`ge=100`)** calibrated in staging as the smallest depth that preserves `recall@100` against an exact-search baseline while meeting `<= 300 ms` P50 / P99 at `>= 3.5 req/s`. Because every page slices the same fused candidate list, ranking never drifts across pages — verified by a required **5-page walk test** (`first = 20`) over disagreeing rankings **including a mid-page hydration miss**, asserting zero repeated and zero skipped visible works! *(Option B — caching the 100 ranked IDs in `moka` for `~60 s` to skip BGE-M3 re-embedding on Load More — is the first optimization step before ever provisioning an `l4-90` GPU.)* (ECHO-290, ECHO-271, ECHO-275)

## Multi-Dimensional Similarity Sliders & Origin of Direction Values — ECHO-295, ECHO-309

##### 5.1.3 Milestone 4: Unified `similarAnime` Sliders & Origin of Direction Values — ECHO-295, ECHO-309
- **Why Weight Sliders and Direction Sliders Share One Server-Side `similarAnime` Endpoint:** Rather than maintaining separate `similarAnimeWeighted`, `directionSliderCandidates`, and `animeCards(ids)` endpoints (and duplicating scoring math in browser JS over a truncated 250-item subset), Milestone 4 adds optional `weights: SimilarityWeightsInput` and `directions: SimilarityDirectionsInput` directly onto Milestone 2's **`similarAnime(animeId, modality, weights?, directions?, first)`**: (ECHO-295, ECHO-309)
  - Client debounces slider drags (~150 ms after pausing) and fires one fast (~30–60 ms) Qdrant point-ID lookup + `AnimeCardLoader` hydration. (ECHO-295, ECHO-309)
  - Prevents chaotic 60 FPS poster-grid flickering while dragging, searches the **entire 40,000-anime Qdrant index** (instead of a truncated 250-item browser subset), and keeps **100% of similarity & Movie Tuner math strictly inside `VectorService`**. (ECHO-295, ECHO-309)
- **Where `−1` to `+1` Direction Slider Values Come From (per `frontend_plan.md`):** (ECHO-295)
  - **The LLM (`AgentService`) picks curated words — never raw numbers.** When enriching an anime, `AgentService` assigns curated `mood` and `atmosphere` feel terms (e.g., `"bleak"`, `"cozy"`, `"slow-burn"`). Asking an LLM directly for decimals like `0.37 dark` is uncalibrated and non-reproducible. (ECHO-295, ECHO-266)
  - **Curated feel terms (~80–150 words) are rated once** on `−1` to `+1` via Best-Worst Scaling in `apps/review_page`. Each anime's axis score is computed deterministically as the mean of its rated terms and stored in its **Qdrant payload** across 3 axes: (ECHO-295, ECHO-315)
    1. `Lighthearted ⟷ Dark` — mean of rated `mood`/`atmosphere` terms (calibrated vector+genre fallback when blank). (ECHO-295)
    2. `Grounded ⟷ Fantastical` — learned from `setting_vector` + genres trained on AniList/AniDB tag weights (genre fallback). (ECHO-295)
    3. `Slow-burn ⟷ Fast-paced` — mean of rated pacing terms in `atmosphere` (calibrated vector+genre fallback when blank). (ECHO-295)
  - Inside `VectorService`, Movie Tuner rules apply strictly server-side (only candidates lying *beyond* the base anime in the asked direction qualify, with adaptive step scaling per work). `crates/backend` stays completely decoupled—forwarding only `−1.0..=1.0` slider values. (ECHO-295)


## `vector_search.proto` & `crates/echora_protos` Contract Delta — ECHO-250, ECHO-290, ECHO-255, ECHO-294, ECHO-295

- **`crates/echora_protos/build.rs`:** Add `vector_search.proto` (Milestone 1) and `agent_service.proto` (Milestone 3) to centralized Tonic codegen (currently missing both). (ECHO-250, ECHO-258)
- **`vector_search.proto` (`R-03`, `R-18`, `R-19`, `SDR-04`):** Milestone 1 migrates `VectorSearchService.Search` to real gRPC statuses (`INVALID_ARGUMENT`, `UNAVAILABLE`, `INTERNAL`) with `google.rpc.ErrorInfo { reason, domain }` and **deletes `SearchResponse.error`** (renumbered without `reserved` pre-production, updating `scripts/populate_vector_observability.py`; follow-up PR converts `vector_admin.proto` + `enrichment_service.proto` and deletes `shared_proto/v1/error.proto`), adds **`optional int32 offset`** (validating `offset >= 0`, `limit >= 1`, `offset + limit <= 100` with descriptive `INVALID_ARGUMENT` + `ErrorInfo.reason` instead of `_normalize_limit` clamping; replacing `QdrantConfig.prefetch_limit_multiplier` with one fixed staging-calibrated `prefetch_limit >= 100` + 5-page walk test with mid-page hydration miss), and adds `company_ids` & `themes` payload indexes in `libs/common/src/common/config/qdrant_config.py` (plus `is_nsfw` indexed on episode & character points when those entity consumers ship, updated via Qdrant `set_payload` on flag flips). Milestone 2/4 add additive fields onto `SearchRequest` (`similar_to_entity_id`, `modality`, `named_vector_weights`, `direction_axes`) — keeping all similarity & Movie Tuner scoring strictly inside `VectorService`. (ECHO-290, ECHO-255, ECHO-294, ECHO-295)

## Known Limits of Today's Service

- **Shutdown leaves callers waiting.** `RequestBatcher.close()` never answers requests in a running batch. With 60 waiting requests, 40 never got an answer. (ECHO-114)
- **A cancelled request frees its embedding slot while the model still runs.** With a limit of 1, four cancelled requests led to 5 model calls at once. This affects indexing batches, and searches when batching is off. (ECHO-114)
- **A text that does not fit in GPU memory is retried unchanged.** One text is tried 9 times, and a batch of 4 texts 7 times, before the batch is made smaller. (ECHO-114)
- **The Anime-Planet statistics indexes match no stored record.** They are named `statistics.animeplanet.*`, while records use `anime_planet`. The filter test uses the wrong name too. (ECHO-290)
- **Reindexing holds every work's vectors in memory before writing**, about 4 GB for 36,101 works, estimated from 200 works. (ECHO-121)
- ~~**The health check counts every point exactly**, which takes 55 ms at 1.32 million points. The collection info gives the count in 1.4 ms. (ECHO-321)~~
- **Text searches never use the embedding cache.** One short query takes 4.5 ms on the GPU and 77 ms on 4 CPU threads. A dense vector is 22,730 bytes as JSON and 4,096 as binary, and reading it back from Redis takes 0.17 against 0.04 ms. How often queries repeat is not known yet.

### Not measured yet

- **Waiting requests.** `RequestBatcher` has no limit on waiting requests and still computes requests whose caller has gone. Check the memory and the wait when requests arrive faster than the model answers.
- **Character pictures.** `_create_character_points` embeds the pictures of one character at a time. Time it against embedding a whole cast together.
- **Image downloads.** `image_downloader.py` decodes pictures on the event loop, and its cache folder has no size limit. Check how long decoding holds up other requests.
- **Statistics indexes.** Measure what the per-provider statistics indexes cost across 1.32 million points, and which of them any search uses.
- **A wait in the request batcher.** Both Compose files set the wait to 0. With a wait set, a full batch still waits the whole time, so fix that before turning it on.
