---
title: Frontend & Backend Discovery Plan
date: 2026-11-17
tags:
  - architecture
  - frontend
  - backend
  - graphql
  - discovery
status: planned
related:
  - "[[Architecture Index]]"
  - "[[event_schema_specification]]"
  - "[[postgres_integration_architecture_decision]]"
  - "[[Database Schema]]"
---
# Frontend & Backend Discovery Plan

## Overview

This document turns the product ideas in [echora_frontend_discovery_research.md](../echora_frontend_discovery_research.md) into a phased implementation plan for the **Frontend** and the **Rust + GraphQL Backend** (`crates/backend`, `axum` + `async-graphql` + `tonic`).

Every idea from the research doc is included below—none are dropped—ordered by what the backend services and data actually support at each stage:

1. **Phase 1 — Catalogue, Detail Pages & Regular Search** (`PostgresService` + `VectorService`, no AI)
2. **Phase 2 — Graph Connections, Comparisons & Discovery Dashboard** (`PostgresService` Knowledge Graph + `VectorService` similarity)
3. **Phase 3 — Natural-Language AI Search, Explanations & Attribute Discovery** (`AgentService`)
4. **Phase 4 — Multi-Dimensional Similarity & Character/Staff/Episode Discovery** (New Qdrant sub-vectors + `P-ECHO-20` People + `character_relation`)
5. **Phase 5 — Personalization & User Library** (`P-ECHO-17` `UsersService`)

### Architecture Principles

- **Backend is the single entry point.** The Frontend talks only to `crates/backend`, over GraphQL and a few HTTP routes such as image search. `Backend` orchestrates `PostgresService`, `VectorService`, `AgentService`, and `UsersService` over mTLS gRPC.
- **Two search modes.**
  - **Regular search (`search`, `browseAnime`):** Fast and deterministic, backed by `VectorService` (BGE-M3 dense+sparse or OpenCLIP image) and `PostgresService` filters. No LLM in the loop.
  - **Natural-language AI search (`aiSearch`):** Routed to `AgentService`, which parses intent, orchestrates `VectorService` + `PostgresService` graph reads, and writes grounded explanations.
- **Separate canonical data from retrieval metadata.** Regular `search` returns plain `AnimeCard`s. `similarAnime` and `aiSearch` wrap each card in a result that carries its match signals, and for `aiSearch` its explanation and graph evidence, so relevance fields never pollute the canonical `Anime`, `Character` or `Episode` types.
- **No GraphQL N+1.** Every list or nested edge (search hits, `Anime.relations`, `Character.appearances`) resolves through `async-graphql::DataLoader` backed by batch `PostgresService` RPCs (`ListAnimeByIds` at launch, `ListCharactersByIds` and `ListCompaniesByIds` from Phase 2). Depth (`limit_depth`) and complexity (`limit_complexity`) caps are enforced on the GraphQL server.
- **Page views write nothing.** When an entity is due for a refresh, the backend's reply carries a short-lived signed `refreshHintToken`. After the page has loaded, the browser sends it to `POST /api/v1/refresh-hint`, and the backend asks the Update Service (`RequestRefresh`) to refresh the entity. Without a token the browser sends nothing, and a hint from a known bot is ignored. A later view shows the refreshed data. (ECHO-281, ECHO-261, ECHO-238)
- **Every root field can be null.** A failed section returns `null` with an entry in `errors[]`, so the rest of the page still renders. A missing entity is not an error, since lookups return `EntityNotFound`. (ECHO-297)
- **Graceful incomplete coverage.** Missing images, empty character lists, missing graph edges, or unpopulated dimensions render cleanly without looking broken.

### How the Website Talks to the Backend

- **Trusted Documents.** The build collects every GraphQL query the website uses into `persisted-documents.json`. In production the website sends only a query's hash, and the backend refuses any query text. A tab left open past the 14 days a query is kept gets `PersistedQueryNotFound` and shows a prompt to reload. (ECHO-298, ECHO-263)
- **Pages rendered on the server are anonymous.** They are rendered in safe mode and without the visitor's cookies, so the HTML is the same for everyone. Anything personal loads in the browser afterwards.
- **Status codes of a detail page.** (ECHO-243, ECHO-297)
  - `EntityNotFound` and a malformed ID give `404`.
  - A merged work gives `307` for its first 30 days, while the merge can still be undone, and `301` or `308` after that.
  - `null` with errors gives a `5xx`, never a `404`.
- **Images are shrunk in the browser before an image search.** The longest edge becomes 512 to 1024 px, saved as WebP at 75 to 80% quality or JPEG at 80 to 85%. Quality never goes below 70%, since blocky artefacts distort the embedding, and the image is never cropped to a square, since the model does its own cropping.
- **`web/` is an independent project in this repository.** It takes only the committed `schema.graphql` and `visual-search.json`, and generates its TypeScript types from them, so it can move to its own repository later. (ECHO-298)

### End-to-End Architecture & Request Workflow

#### 1. Service & Data Flow (Frontend → Rust GraphQL Backend → Services)

```mermaid
flowchart TD
    FE["Frontend (Discover | Search | Anime | Connections | Characters | Library)"]
    BE["Backend (Rust: axum + async-graphql + DataLoader)"]
    PG["PostgresService (Rust gRPC)"]
    VS["VectorService (Python gRPC)"]
    AS["AgentService (Python gRPC, Phase 3+)"]
    US["UsersService (gRPC, Phase 5)"]
    UP["UpdateService (Rust gRPC, starts refreshes)"]
    DB[("PostgreSQL + Knowledge Graph")]
    QD[("Qdrant (Named Vectors)")]
    UDB[("Users DB (Phase 5)")]

    FE <-->|"GraphQL + HTTP (image search, refresh hint)"| BE
    BE -->|"mTLS gRPC (batch DataLoader + graph reads)"| PG
    BE -->|"mTLS gRPC (IDs + scores only)"| VS
    BE -->|"mTLS gRPC (aiSearch)"| AS
    BE -->|"mTLS gRPC (watchlist / taste)"| US
    BE -.->|"RequestRefresh after a refresh hint"| UP
    PG <--> DB
    VS <--> QD
    US <--> UDB
    AS -->|"Read-only graph + vector calls"| PG
    AS --> VS
```

#### 2. Hybrid & AI Retrieval Pipeline

```mermaid
flowchart TD
    Q["User Query (search / aiSearch / similarAnime)"]
    QU["Query Understanding (Deterministic parser first -> LLM later)"]
    Q1["Dense Vectors (BGE-M3 / OpenCLIP)"]
    Q2["Sparse / BM25 (Keywords & Titles)"]
    Q3["PostgreSQL Filters (Format, Year, Studio)"]
    Q4["Knowledge Graph (Conditional: APPEARS_IN, SEQUEL, STUDIO)"]
    F["Candidate Aggregation + Weighted RRF / Score Fusion"]
    H["Batch Hydration via DataLoader (ListAnimeByIds)"]
    R["Results (AnimeCard, plus signals and evidence for similarAnime / aiSearch)"]

    Q --> QU
    QU --> Q1
    QU --> Q2
    QU --> Q3
    QU -.->|"Only when multi-hop / relation needed"| Q4
    Q1 --> F
    Q2 --> F
    Q3 --> F
    Q4 -.-> F
    F --> H --> R
```

---

## Idea-by-Idea Feasibility & Phase Map

Every idea from [echora_frontend_discovery_research.md](../echora_frontend_discovery_research.md) mapped to its phase and what is needed to make it work:

| Idea from Research Doc | Phase | Feasibility & Required Additions |
|---|---|---|
| Anime catalogue, browse & structured filters (genre, tag, studio, year, format, status) | **1** | **Doable.** Needs `BrowseAnime` RPC on `PostgresService`. |
| Exact title lookup, seasonal / airing schedules, "Newest releases", "Hidden gems" | **1** | **Doable.** Needs `ListAiringSchedule` and sort/filter support in `BrowseAnime`. |
| Anime detail page (overview, synopsis, metadata, genres, themes, characters, studios, episodes) | **1** | **Doable.** Needs `GetAnimeDetail`, the paginated `ListAnimeEpisodes` and `ListAnimeCharacters`, and `GetAnimeRedirect` for merged works. |
| Reusable anime cards | **1** | **Doable.** Needs `AnimeCard` projection + `ListAnimeByIds` batch RPC. |
| Regular hybrid search (dense + sparse BGE-M3 + structured filters) | **1** | **Doable.** Existing `VectorSearchService.Search(with_payload=false)` + `ListAnimeByIds`. |
| Image-based discovery (screenshot / artwork visual search) | **1** | **Doable.** Existing `VectorSearchService.Search(image)` (OpenCLIP `image_vector`). The image is uploaded to `POST /api/v1/search/visual`. |
| Overall "Similar anime" & "Similar characters" | **2** | **Needs addition.** Add `similar_to_entity_id` to `VectorSearchService.Search` (Qdrant point-ID lookup) so Backend doesn't re-embed. |
| Knowledge graph explorer (sequels, prequels, spin-offs, shared studios, characters, source material) | **2** | **Doable.** Existing `FindNeighbors` / `FindReachable` + `ListAnimeByIds` / `ListCompaniesByIds` / `ListCharactersByIds`. |
| Explainable connection paths (`Anime A -> Studio X -> Anime B` with type, direction, provenance) | **2** | **Doable.** Existing `FindPath` + `anime_related_anime` provider counts. |
| Structural anime comparison (2 anime: scalar diffs, shared studios, characters, genres, tags, paths) | **2** | **Doable.** Uses `CompareEntities`, which compares two works. |
| Discovery dashboard ("Connected anime", "Explore a studio", "Explore a character", "Newest releases") | **2** | **Doable** for PostgreSQL/Graph/overall-vector sections; **Phase 3/4** for AI-curated theme collections. |
| Natural-language discovery (`aiSearch`) with intent awareness & "Understanding your search" | **3** | **Needs `AgentService`.** Intent classification (`EXACT_LOOKUP`, `SEMANTIC_DISCOVERY`, etc.), constraint extraction, and structured query interpretation output. |
| Grounded per-result explanations ("Why this matches") | **3** | **Needs `AgentService`.** Grounded strictly in vector/filter/graph evidence; never show uncalibrated raw cosine % as a match score. |
| Combining vector search + graph traversal (e.g., *"like Monster, manipulative protagonist"*) | **3** | **Needs `AgentService`.** Conditional multi-step orchestration across `VectorService` + `PostgresService` graph reads. |
| Attribute & theme exploration + curated discovery collections (*unreliable narrators*, *time manipulation*) + "Unexpected discoveries" | **3** | **Needs `AgentService` + Qdrant.** Query expansion + cross-genre negative-genre-filter vector queries. |
| Character semantic discovery & character detail pages | **3** | **Doable once indexed.** Needs `VectorService` `vector-character-consumer` (`ECHO-114`) + `GetCharacter` + `ListCharacterAnime`. |
| Multi-dimensional similarity (`STORY`, `CHARACTER`, `THEMES`, `ATMOSPHERE`, `SETTING`) & user-adjustable weight sliders | **4** | **Needs Qdrant schema expansion.** Today Qdrant only has `text_vector`, `text_sparse_vector`, `image_vector`. Requires separate named vectors per dimension + AI/structured extraction (`AgentService`). |
| Staff / director / VA connections & discovery | **4** | **Needs `P-ECHO-20` (People).** `person`, `anime_staff`, `character_voice` tables and graph edges are planned last. |
| Character-to-character relationships (*rivals*, *siblings*, *mentor/student*) | **4** | **Needs `character_relation`.** Currently undecided in `Database Schema.md` (requires AI extraction). |
| Episode-level semantic discovery | **4** | **Needs `ECHO-114`.** `vector-episode-consumer` + episode text indexing + episode GraphQL search. |
| Personalization, watchlists, ratings, negative preferences, taste profiles, "Similar to what you like" | **5** | **Needs `P-ECHO-17` (`UsersService`).** Separate user database, auth/accounts, and user feedback signals. |

---

## Phase 1: Catalogue, Detail Pages & Regular Search (MVP)

**Goal:** Ship a complete, fast anime catalogue and hybrid text/image search without waiting on `AgentService`, `People`, or `UsersService`.

**Launch scope is anime first.** Studios, cast and episodes are shown inside the anime page. The standalone episode, character and company pages follow after launch, and can be pulled forward if their data is ready. Until then, episode and character cards carry no link, and a studio links to `/anime` filtered by that studio, so no link is dead. (ECHO-246, ECHO-249, ECHO-264)

**Backend dependencies:** `PostgresService`, `VectorService`, `UpdateService` (`RequestRefresh`).

### Ideas & What They Offer

- **Catalogue, Browse & Structured Filters:** Traditional structured discovery backed by PostgreSQL—browse by genre, tag, demographic, format (`TV`, `Movie`, `OVA`, `ONA`, `Special`), status, year range, season, rating, and studio, with sorting (`popularity` by default, `score`, `release date`, `hidden gems`) and cursor pagination. Serves queries where hard factual constraints are the whole intent (e.g., *"TV anime released in 2023"* or *"Anime by Madhouse"*).
- **Exact Title Lookup, Airing Schedules & "Hidden Gems":** Fast direct title lookup (including alternate/English/Romanized titles), weekly airing schedules (by weekday, premiering this week, ongoing), and curated PostgreSQL slices like *Newest Releases* (already aired, newest first) and *Hidden Gems* (high `score_weighted`, enough votes, lower member count).
- **Anime Detail Pages + Reusable Cards:** Complete canonical pages hydrated from PostgreSQL, with a clean redirect when a work was merged into another. Episode, character and company pages follow after launch. A reusable `AnimeCard` powers browse, search, graph, and comparison views—showing factual metadata everywhere, and relevance/match explanations *only* on search or recommendation results.
- **Regular Hybrid Search (Text & Image, No AI):** Fast, deterministic search combining Qdrant BGE-M3 dense vectors (semantic meaning) + sparse vectors (exact keyword/BM25 matching) + PostgreSQL structured filters, alongside OpenCLIP image upload search (find an anime from a screenshot or visually similar artwork).

### Frontend Screens

- **Catalogue / Browse (`/anime`):** Filter by genre, tag, demographic, type, status, year range, season, rating, studio; sort by popularity, score, release date or hidden gems; cursor pagination. The filter choices and their counts come from `animeFilterFacets`, and the studio picker from `searchCompanies`.
- **Header search box:** Suggests titles while the visitor types (`suggestAnimeTitles`), and pressing Enter runs the regular search.
- **Airing Schedule (`/schedule`):** Airing by weekday, premiering this week, ongoing works. The page asks for a window in UTC of at most 14 days and groups the results by the visitor's own weekday.
- **Regular Search (`/search`):** Hybrid text search (BGE-M3 dense + sparse) with structured filters, exact title fallback, and image upload search (OpenCLIP). "Load more" stops at 100 results.
- **Anime Detail (`/anime/:id`):** Overview, synopsis (AI-written or correction), metadata, genres/themes, studios/producers, paginated episodes, paginated cast (`characters`), and external/streaming links. Redirects cleanly if the work was merged into another.
- **Episode Detail (`/episode/:id`, after launch):** Episode metadata, synopsis, air date, streaming links. The address uses the episode's ID, since episode numbers can change.
- **Character Detail (`/character/:id`, after launch):** Bio, traits, attributes (with spoiler toggle), and works appeared in.
- **Company Detail (`/company/:id`, after launch):** The studio's or producer's works. Waits for duplicate companies to be merged (ECHO-134).

### Required `PostgresService` & `VectorService` Additions

The full request and response of each method is in [[postgres_integration_architecture_decision#Public Read API, Typeahead, Redirects & Schema Contracts|PostgreSQL Service]] and [[vector_service|Vector Service]].

- **`AnimeCard`:** the small set of fields a card shows, including the mirrored cover's size and hash. The backend turns those into signed image addresses. (ECHO-246, ECHO-248)
- **New `PostgresService` methods at launch:**
  - `GetAnimeDetail` returns the anime page in one read, with its studios, relations and partial sources. (ECHO-246)
  - `GetAnimeRedirect` finds the work a merged one became, and whether the merge is permanent. (ECHO-243, ECHO-246)
  - `ListAnimeByIds` returns up to 100 cards, for search results and relations. (ECHO-246)
  - `BrowseAnime` filters, sorts and pages the catalogue. (ECHO-244)
  - `ListAnimeEpisodes` pages through a long series like *One Piece*. The existing `ListEpisodes` stays as it is for internal callers. (ECHO-246)
  - `ListAnimeCharacters` is paginated by role, then favorites, then ID, since no billing order is stored. (~~ECHO-133~~, ECHO-246)
  - `ListAiringSchedule` takes a start and end time in UTC. (ECHO-244)
  - `ListFilterFacets` lists the filter choices with their counts. (ECHO-244)
  - `SuggestAnimeTitles` and `SearchCompanies` answer while the visitor types. (ECHO-284)
  - `ResolveCompanyIds` swaps the ID of a merged company for its current one before a search. (ECHO-244)
- **After launch:** `GetCompany`, `ListCompanyAnime` and `ListCharacterAnime`, for the standalone pages. (ECHO-249)
- **`VectorSearchService.Search`:** an `offset` for "Load more", and filters on companies and themes. (ECHO-290)

### GraphQL Surface (Phase 1)

The complete schema is in [[backend_service#Complete Milestone 1 GraphQL Data Model (SDL Specification — Plus M5 Seams Preview)|Backend Service]].

```graphql
type Query {
  anime(id: ID!): AnimeLookupResult         # Anime | AnimeMoved | EntityNotFound
  browseAnime(filter: AnimeBrowseFilterInput, sort: AnimeSort = POPULARITY_DESC, first: Int = 20, after: String): AnimeCardConnection
  search(query: String!, filter: AnimeSearchFilterInput, first: Int = 20, after: String): AnimeCardConnection
  suggestAnimeTitles(query: String!, includeNsfw: Boolean = false, limit: Int = 8): [AnimeSuggestion!]
  searchCompanies(query: String!, includeNsfw: Boolean = false, limit: Int = 10): [CompanySuggestion!]
  animeFilterFacets(includeNsfw: Boolean = false): AnimeFilterFacets
  airingSchedule(fromUtc: DateTime!, toUtc: DateTime!, includeNsfw: Boolean = false): [AiringSlot!]

  # After launch
  episode(id: ID!): EpisodeLookupResult
  character(id: ID!): CharacterLookupResult
  company(id: ID!): CompanyLookupResult
}
```

Image search, alone or with text, is `POST /api/v1/search/visual`. It takes the image as a file upload and returns `{ "items": [AnimeCard] }`. (ECHO-259, ECHO-261)

---

## Phase 2: Graph Connections, Comparisons & Discovery Dashboard

**Goal:** Turn Echora from a standard catalogue into a connected discovery product using `graph_edge` and Qdrant point-ID similarity—still with **no AI required**.

**Backend dependencies:** `PostgresService` Knowledge Graph (`P-ECHO-22`), `VectorService` similarity-by-ID.

### Ideas & What They Offer

- **Overall "Similar Anime" (Point-ID Similarity):** On any anime page, discover semantically and visually similar works using Qdrant point-ID lookup (`similar_to_entity_id`, no re-embedding), paired with hard factual filters (`format`, `year`). The anime itself is always left out. Because Qdrant already stores `text_vector` and `image_vector` on every anime point, Phase 2 `similarAnime` can already use `query_points()` (`Prefetch` + `RrfQuery`) to offer **Overall**, **Content only (`text_vector`)**, **Visual style only (`image_vector`)**, or a simple **Content ↔ Visuals** balance.
- **Interactive Knowledge Graph Explorer:** Turns PostgreSQL `graph_edge` rows into an explorable universe. Starting from an anime, character, studio, or source material, users can expand nodes, collapse branches, filter edge types (`SEQUEL`, `PREQUEL`, `SIDE_STORY`, `STUDIO`, `FEATURES`, `ADAPTED_FROM`), and jump to entity pages—without needing a separate graph database.
- **Explainable Connection Paths:** Instead of overwhelming users with a giant hairball graph, answers *"How are these two connected?"* with a clear path such as `Anime A --[PRODUCED_BY]--> Studio X <--[PRODUCED_BY]-- Anime B`. Preserves edge type, direction, provenance, and provider agreement counts (`anime_related_anime`), so a shared studio is never presented as equivalent to a sequel.
- **Structural Anime Comparison (2 Anime):** Side-by-side comparison showing both shared and distinct attributes: scalar metadata (format, duration, release year, score), shared studios, shared characters, overlapping genres/tags/themes, and direct graph paths. *(Expands in Phase 4 to include per-dimension similarity scores.)*
- **Discovery Dashboard (Core Sections):** Replaces a generic "popular anime" homepage with structured discovery entry points: *Currently Airing*, *Top Rated*, *Newest Releases*, *Hidden Gems*, *Explore a Studio*, *Connected Franchises* (watch orders), and *Discover Something New*.

### Frontend Screens & Features

- **Similar Anime Tab (on `/anime/:id`):** Overall semantic + visual similarity using Qdrant point-ID lookup, with structured filters (`format`, `year`).
- **Interactive Connections Explorer (`/anime/:id/connections`):** Expandable/collapsible graph starting from an anime, character, studio, or source material; filterable by edge type (`SEQUEL`, `PREQUEL`, `SIDE_STORY`, `STUDIO`, `FEATURES`, `ADAPTED_FROM`). Clearly labels relationship types (e.g., *Shared Studio* vs. *Sequel*) and provider agreement counts (`anime_related_anime`).
- **Connection Path Explainer (`/connections/path?from=...&to=...`):** Shows shortest path(s) between two entities (e.g., `Anime A --[STUDIO]--> Studio X --[STUDIO]--> Anime B`) using `FindPath`.
- **Structural Compare (`/compare?ids=a,b`):** Side-by-side diff of 2 anime: scalar fields, shared studios, shared characters, shared genres/tags/themes, and direct graph paths.
- **Discovery Dashboard (`/`):**
  - *Currently Airing*, *Top Rated* and *Newest Releases* (`BrowseAnime`)
  - *Hidden Gems* (high `score_weighted`, lower `members`)
  - *Explore a Studio* (`Company` + `STUDIO` edges)
  - *Connected Franchises* (`FindReachable` watch order by air date)

### Required Service Additions

- **`VectorSearchService.Search` (`vector_search.proto`):** Add `optional string similar_to_entity_id` (uses Qdrant `query_points` by point ID, excluding the source ID).
- **`PostgresService`:** Ensure `FindNeighbors`, `FindReachable`, `FindPath`, `CompareEntities` filter through `*_visible` views and expose `anime_related_anime` provider counts for edge confidence.

### GraphQL Additions (Phase 2)

```graphql
extend type Query {
  similarAnime(animeId: ID!, modality: SimilarityModality = OVERALL, filter: AnimeSearchFilterInput, first: Int = 12): [SimilarAnimeResult!]
  connections(entityId: ID!, entityType: GraphEntityType!, maxDepth: Int = 1, edgeTypes: [GraphEdgeType!], includeNsfw: Boolean = false, limit: Int = 50): GraphNeighborhood
  connectionPath(fromId: ID!, fromType: GraphEntityType!, toId: ID!, toType: GraphEntityType!, maxDepth: Int = 4, maxPaths: Int = 3, includeNsfw: Boolean = false): [GraphPath!]
  compareAnime(firstId: ID!, secondId: ID!, includeNsfw: Boolean = false): AnimeComparison
  discoveryFeed(includeNsfw: Boolean = false): DiscoveryFeed
}
```

---

## Phase 3: Natural-Language AI Search, Explanations & Character Discovery

**Goal:** Add `AgentService` for natural-language discovery, intent interpretation, grounded explanations, and multi-hop vector + graph queries, plus first-class Character search.

**Backend dependencies:** `AgentService` (`ECHO-91`), `VectorService` `vector-character-consumer` (`ECHO-114`).

### Ideas & What They Offer

- **Natural-Language AI Search (`aiSearch`) & "Understanding Your Search":** Lets users search with rich, conversational queries—for example: *"Anime where the protagonist is intelligent, manipulative, and always several steps ahead. Preferably psychological, with a dark atmosphere and little romance."* `AgentService` classifies intent (`EXACT_LOOKUP`, `SEMANTIC_DISCOVERY`, `SIMILARITY_SEARCH`, `ATTRIBUTE_FILTER`, `ENTITY_DISCOVERY`, `RELATIONSHIP_EXPLORATION`, `COMPARISON`, `RECOMMENDATION`), separates soft semantic cues from hard factual filters, and displays an **"Understanding your search"** panel so users can tweak interpreted constraints (e.g., *Minimal romance*, *TV series*) without rewriting their prompt.
  - *Implementation rollout:* Start with a **deterministic rule/dictionary parser** behind the `InterpretedQuery` contract (years, formats, genres/tags/studios, simple negations), benchmark accuracy (`Recall@K`, `Precision@K`, `NDCG@K`), and swap in an LLM inside `AgentService` later with zero frontend or GraphQL changes. Toggling interpreted chips re-runs `VectorService` + `PostgresService` directly without re-calling the LLM.
- **Grounded Per-Result Explanations ("Why This Matches"):** Shows *why* each anime matched and *which parts* of the query it satisfies (e.g., *Death Note* → intelligent protagonist, deception, strategic planning, psychological conflict; *Code Geass* → strategic protagonist, manipulation, political intrigue, military planning; *Tomodachi Game* → psychological games, deception, interpersonal strategy). Every explanation must be grounded in actual vector hits, matched tags/filters, or graph paths—never hallucinated, and never displaying raw cosine similarity as a percentage.
- **Combining Vector Search + Knowledge Graph Traversal:** Solves multi-hop discovery queries that neither vectors nor graphs handle alone. For example, *"Anime similar to Monster, but with a protagonist who is more intellectually manipulative"*: (1) find anime semantically similar to *Monster*, (2) search character vectors for intelligent/manipulative protagonists, (3) traverse `APPEARS_IN` graph edges to their anime, (4) fuse, rank, hydrate from PostgreSQL, and explain using both vector evidence and graph paths. Graph traversal is conditional—skipped for simple queries.
- **Attribute & Theme Exploration, Dynamic Collections & "Unexpected Discoveries":** Lets users explore narrative concepts that aren't standard genres or tags: *morally ambiguous protagonists*, *unreliable narrators*, *complex political systems*, *time manipulation*, *psychological mind games*, *intelligent antagonists*, and *non-linear storytelling*. Powers dynamically generated collections and **Unexpected Discoveries**—anime from a *different* genre that share narrative structure, character dynamics, or themes with something the user likes (implemented by excluding **all** `source.genres` via Qdrant `must_not` for `0` genre overlap, relaxing to `<= 1` overlapping genre if too few results match).
- **Character Semantic Discovery:** Promotes characters from passive cast-list entries to first-class searchable entities. Users can search characters by personality, motivations, abilities, or traits (e.g., *"Find characters like Lelouch who are strategic, manipulative, and morally ambiguous"*), find similar characters, and explore all anime a character appears in.

### Frontend Screens & Features

- **Natural-Language Discovery (`aiSearch`):**
  - Parses user intent (`EXACT_LOOKUP`, `SEMANTIC_DISCOVERY`, `SIMILARITY_SEARCH`, `ATTRIBUTE_FILTER`, `ENTITY_DISCOVERY`, `RELATIONSHIP_EXPLORATION`, `COMPARISON`, `RECOMMENDATION`).
  - Displays **"Understanding your search"** (extracted themes, character traits, constraints, and retrieval strategy) so users can tweak constraints without rewriting the prompt.
  - Returns **grounded per-result explanations** citing actual vector hits, matched tags/filters, and graph paths.
- **Combined Vector + Graph Queries:** e.g., *"Anime similar to Monster with a manipulative protagonist"* (character vectors → `APPEARS_IN` graph edges → anime similarity fusion).
- **Dynamic Discovery Collections & Unexpected Discoveries:** Curated concept collections (*unreliable narrators*, *time manipulation*, *political intrigue*) and cross-genre recommendations (high semantic similarity with `must_not` on the source anime's primary genres).
- **Character Semantic Search (`/characters/search`):** Search characters by personality, traits, and descriptions, and find similar characters.

### Required Service Additions

- **`AgentService` (`agent_service.proto`):** Add one `Discover` RPC that works out what the visitor is looking for and returns one ranked list of anime, character and episode IDs, with the interpreted query, match signals and grounded explanations. (ECHO-258)
- **`VectorService`:** Complete `vector-character-consumer` (`ECHO-114`) so characters are indexed in Qdrant.

### GraphQL Additions (Phase 3)

```graphql
extend type Query {
  aiSearch(query: String!, scope: SearchScope = ALL, filter: AnimeSearchFilterInput, first: Int = 20): AiDiscoveryResponse
  searchCharacters(query: String!, includeNsfw: Boolean = false, first: Int = 20, after: String): CharacterCardConnection
  similarCharacters(characterId: ID!, includeNsfw: Boolean = false, first: Int = 12): [CharacterCard!]
}
```

---

## Phase 4: Multi-Dimensional Similarity, People (Staff/VAs) & Episodes

**Goal:** Unlock fine-grained similarity sliders, staff/VA graph discovery, character-to-character relationships, and episode-level search.

**Backend dependencies:** Qdrant multi-vector schema expansion, `P-ECHO-20` (People), `character_relation` design, `vector-episode-consumer` (`ECHO-114`).

### Ideas & What Each Offers

1. **Multi-Dimensional Similarity (`STORY`, `CHARACTER`, `THEMES`, `ATMOSPHERE`, `SETTING`) & Weight Sliders:**
   - **What it offers:** Moves beyond a single "Similar anime" list by letting users explore similarity along specific dimensions—**Story** (narrative concepts & storytelling), **Character** (protagonist personalities & dynamics), **Themes** (psychological, philosophical, or social ideas), **Atmosphere** (tone & viewing experience), **Setting** (environments & world structures), and **Visual**—via tabs on anime detail pages and interactive **weight sliders** (e.g., `Story 40% / Characters 35% / Themes 15% / Visual 10%`).
   - **What must be built first:** Extract per-dimension text representations (via `AgentService`), add dedicated named vectors to Qdrant (`qdrant_config.py`), and calibrate scores / benchmark weighted fusion vs. RRF before shipping sliders.
2. **Staff, Director & Voice Actor Discovery (`P-ECHO-20`):**
   - **What it offers:** Connects anime and characters through real-world creators (`person`, `anime_staff`, `character_voice`, `source_material_creator`), enabling queries and graph paths like *"Anime with the same director and composer"*, *"Characters voiced by the same VA"*, and *"Adaptations from the same original author"*.
3. **Character-to-Character Relationships (`character_relation`):**
   - **What it offers:** Exposes explicit interpersonal relationships between characters (*rivals*, *siblings*, *mentor/student*, *allies*) so users can explore character networks and paths within and across works.
   - **How it is scoped:** Settle the static vs. arc-scoped temporal model, then bound AI extraction (`AgentService` reading `Character.description` + `Anime.synopsis`) strictly to **characters who co-appear in the same anime** (`Character ← Anime → Character`), flagging spoiler-sourced relations separately.
4. **Episode-Level Semantic Discovery:**
   - **What it offers:** Lets users search for specific episode plots, moments, or themes and find similar episodes across series once `vector-episode-consumer` (`ECHO-114`) is indexed.

### Named Vectors, Sliders & Qdrant Query Design

#### 1. Finalized Named Vectors by Entity (`anime.py` → Qdrant)

All vectors for an entity live on the **same Qdrant point** (`id = entity_id`):

| Entity | Named Vector | Source Fields (`anime.py`) | Notes |
|---|---|---|---|
| **Anime** | `text_vector`, `text_sparse_vector` *(existing)* | `title`, `title_english`, `synonyms`, `synopsis`, `genres`, `tags` | General Phase 1–3 hybrid search |
| **Anime** | `image_vector` *(existing, OpenCLIP)* | `images` (posters / covers) | Visual / key-art style similarity |
| **Anime** | `story_vector` | `synopsis` + `plot`, both from the Agent Service | Plot, premise, narrative structure |
| **Anime** | `themes_vector` | `themes` (`ThemeEntry` names + descriptions) + `tags` + `genres` | Conceptual themes & motifs (combining `tags` avoids sparse `themes` coverage) |
| **Anime** | `character_vector` | Aggregated `MAIN`/`SUPPORTING` `Character.description`, `traits`, `attributes` (non-spoiler) | Cast dynamics & protagonist archetypes |
| **Anime** | `atmosphere_vector` | `AgentService`-extracted tone, mood, pacing | Stored in PostgreSQL; omitted cleanly if not yet extracted |
| **Anime** | `setting_vector` | `Anime.setting`, the Agent Service's where and when: world, era, places | Stored in PostgreSQL; omitted cleanly if not yet written |
| **Character** *(Phase 3+)* | `text_vector`, `text_sparse_vector` | `name`, `name_variations`, `nicknames`, `description`, `traits`, `attributes` | `spoilers` and `spoiler_attributes` left out, see below |
| **Character** *(optional)* | `personality_vector` | `AgentService`-extracted personality/motivation from `description` + `traits` | Prevents trivia (`attributes`) from diluting personality queries |
| **Episode** *(Phase 4)* | `text_vector`, `text_sparse_vector` | `title`, `title_romaji`, `synopsis` | Filter by `anime_id`, `episode_number`, `filler`, `recap`; `spoilers` left out, see below |

Exact metadata (`year`, `type`, `status`, `rating`, `nsfw`, `companies`) stays in PostgreSQL / Qdrant payload filters and Knowledge Graph edges—not vectors.

**Spoilers are in no vector.** A work's, an episode's and a character's `spoilers`, and a character's `spoiler_attributes`, are left out of every vector above, so a search never surfaces a work by its ending. Once spoilers are marked on each value of a character field (ECHO-217), the marked values are left out instead of the `spoiler_attributes` map. Whether tags AniList marks as spoilers stay out of the search text is still open, and has to be settled before search is filled (ECHO-114). Whether to index them, for example as a separate vector a user opts into, is decided once the Agent Service's fields exist and can be measured, see [[agent_service#Spoilers|Agent Service]].

#### 2. Two Kinds of Slider, Both on an Anime Page

Both kinds start from the anime the page shows, since a slider with no anime to start from has no meaning on its own: "40% Story" needs a base to be similar to, and "darker" needs a work to be darker than.

- **Weight sliders (`0%` → `100%`): how much each kind of similarity counts.**
  - Sliders: **Story**, **Themes & Concepts**, **Characters**, **Atmosphere**, **Setting**, **Visuals** (show 4–6 in UI).
  - Meaning: `0%` = ignore that dimension; `100%` = prioritize matching it heavily.
  - The base can also be a natural-language prompt (`aiSearch`) or, in Phase 5, the user's taste profile.
- **Direction sliders (`−1` → `+1`): which way to move from this anime.**
  - Sliders: `Lighthearted` ⟷ `Dark`, `Grounded` ⟷ `Fantastical` and `Slow-burn` ⟷ `Fast-paced`, each only once its values pass the check below. `Episodic` ⟷ `Serialized` is not a slider: it means little for a film or a one-episode OVA, and no source measures it well, so it may come back later as a filter.
  - Meaning: the middle is the anime's own similar list; moving towards a pole asks for similar works further that way, and the further the handle moves, the further the results go.
  - **Finer than buttons.** Movie Tuner, MovieLens's "like this, but less violent" ([Vig et al. 2012](https://files.grouplens.org/papers/tag_genome.pdf)), used only *less / ok / more* buttons to keep the effort low. Users given control rate their recommendations far higher and want very different amounts of it ([Harper et al. 2015](https://grouplens.org/blog/putting-users-in-control-of-their-recommendations/)), so Echora gives a continuous handle instead, with the middle as the default and a reset back to it, since finer control costs more effort and most users use it lightly ([Jin et al. 2017](https://ceur-ws.org/Vol-1884/paper7.pdf)).

#### 3. How Each Kind Runs

Both kinds are optional arguments, `weights` and `directions`, of the same `similarAnime` query, and the Vector Service does all the scoring. The browser waits until a handle has rested for about 150 ms, sends one request and shows the 12 works it gets back. It never scores or re-sorts anything itself. (ECHO-295, ECHO-309)

- **Weight sliders (`query_points` + `Prefetch` + Weighted Fusion):**
  - Run parallel `Prefetch(query=<base_anime_id_or_vector>, using="<dim>_vector", limit=50)` branches for every slider with `weight > 0` (Point-ID `query` auto-excludes the source anime).
  - **Weighted RRF (`RrfQuery(rrf=Rrf(k=60, weights=[...]))`, Qdrant `v1.17+`):** Preferred default when mixing different embedding spaces (e.g., BGE-M3 text dimensions + OpenCLIP `image_vector`), because rank fusion avoids raw cosine scale mismatches.
  - **Weighted Score Sum (`FormulaQuery`):** `SumExpression` of `MultExpression([weight_i, "$score[i]"])` with `defaults={"$score[i]": 0.0}` (and optional metadata payload boosts like `score_weighted`), used only after score calibration across dimensions.
- **Direction sliders: each work has a value per dimension, and the slider moves the search towards one side of it.**
  - **Every work has a value from `−1` to `+1` on each dimension**, stored in the Qdrant payload. Every working system of this kind has one: Movie Tuner's per-film tag relevance, Spotify's per-track energy and valence behind its `target_` parameters, MoodPlay's mood map built from labelled moods ([Andjelkovic et al. 2016](https://dparra.sitios.ing.uc.cl/pdfs/Moodplay_UMAP_2016.pdf)). The values never come from the Agent Service: a number such as "0.3 dark" cannot be checked against any source, and a model gives a different one each run.
  - **The whole index is searched, not a fixed set of candidates.** A visitor who never moves a slider costs no extra request, and a handle near its pole can still find works that would not be among the most similar ones.
  - **Only works on the asked side count.** A candidate is kept only when its value lies beyond the anime's own in the direction asked, as Movie Tuner filters, so a slight move towards `Dark` never keeps a lighter work that is merely very similar. When few candidates lie beyond it, because the anime is already near that pole, the slider shows that the end is near and the list ends rather than refilling with works from the other side.
  - **Sort:** overall similarity times how far the work moves in the asked direction, with the handle's position setting how much the distance counts. Several handles moved at once each add their own distance, and a work must lie on the asked side of every one.
  - **A step means the same change on every page.** Values spread differently around each anime, so a fixed weight would change one page's list a lot and another's not at all. As MovieLens's popularity tuner does, which finds the blend that replaces 4 of the top 20 for each step ([Harper 2017](https://ceur-ws.org/Vol-1905/recsys2017_poster15.pdf)), each handle position is mapped to how many of the top 20 change, from a few near the middle to most at the end.
- **Where the values come from: rated feel terms first, a calibrated fallback for the rest.**

  | Slider | Main value | Fallback when the main value is blank |
  |---|---|---|
  | `Lighthearted` ⟷ `Dark` | The mean of the rated mood and atmosphere terms the work holds | A value learned from its story, setting and themes vectors and its genres, trained on the main values of the works that have them |
  | `Grounded` ⟷ `Fantastical` | A value learned from `setting_vector` and the genres every provider gives, trained on AniList and AniDB tag weights | The genres alone |
  | `Slow-burn` ⟷ `Fast-paced` | The mean of the rated pacing terms in its atmosphere | A value learned from its story, setting and themes vectors and its genres, trained on the main values of the works that have them |

  - **The feel terms are rated, not the works.** Mood and atmosphere each hold a curated list of about 80 to 150 terms, so rating every term once on each slider's axis gives a value to every work that holds them. A work's value is the mean of its terms that have one; a term rated neutral on that axis, such as "nostalgic" on `Lighthearted` ⟷ `Dark`, is left out instead of pulling the mean to the middle. The value is explainable from the work's own terms, and art style or setting cannot cancel tone, as "Outdoor Activities" and "Chibi" cancelled "Survival" and "Cosmic Horror" when Made in Abyss was scored from AniList tags. (ECHO-315)
  - **First, which terms are on the axis.** A rater marks each term as on or off each slider's axis, such as "bleak" on `Lighthearted` ⟷ `Dark` and "nostalgic" off it, since Best-Worst Scaling gives every term it sees a number. Only terms on the axis are scaled, and only they count in a work's mean, so this step is what leaves a neutral term out. (ECHO-315)
  - **Then terms are rated by Best-Worst Scaling** ([Kiritchenko & Mohammad, ACL 2017](https://aclanthology.org/P17-2074.pdf)): a rater sees four terms at a time and picks the most and the least on the axis, and a term's value is the share of times it was picked most minus the share it was picked least, from `−1` to `+1`. About 2N groups of four, for N terms, give each term eight appearances. With the same number of judgements it is more reliable than a rating scale. The paper had ten people judge each group, so two or three people rate the terms, or one person rates them twice, and the two halves' values must agree before they are used. (ECHO-315)
  - **New feel terms are placed when they are approved.** A term the feel pass adds is rated in a few groups of four with terms already rated, as a step of the feel pass's review, see [[agent_service#The feel pass|Agent Service]]. (ECHO-315)
  - **The fallback covers works with no feel terms.** A work gets mood and atmosphere only once it has aired and its sources say enough, so unaired and thin-source works have none, and so no atmosphere text and no `atmosphere_vector` either. Their value is learned from what they do have: `story_vector`, `setting_vector`, `themes_vector` and the genres and tags every provider gives. For `Lighthearted` ⟷ `Dark` and `Slow-burn` ⟷ `Fast-paced`, it is trained on the main values of every work that has rated terms, far more works than any provider's tags reach and with no lean towards popular titles. `Grounded` ⟷ `Fantastical` has no rated terms, so its value is trained on human tag weights: AniList's tag `rank` (0 to 100) and AniDB's tag `weight` (0 to 600, with a `localspoiler` flag), which reach 53% of seed works between them.
  - **Every fallback is on the main value's scale**, so comparing a candidate with the anime stays consistent when the results mix works with rated terms and works on the fallback. A fallback trained on the main values lands on that scale by construction; its spread is still checked on held-out works, and rescaled where it runs narrower, fitted on the works that have both.
  - **Provider tags alone cannot be the values.** Half the seed works (20,282 of 40,448) have no AniList page, and AniList returns only the 0 to 100 `rank`, with no vote count, so a rank from two voters looks like one from hundreds. Measured on 399 random works that do have an AniList page, 18% had no tags at all, 34% among the less popular half, and the tags of each pole reached 39% of them for `Lighthearted` ⟷ `Dark`, 55% for `Grounded` ⟷ `Fantastical` and 5% for `Slow-burn` ⟷ `Fast-paced`, about half that across all works. The AniList fetch asks for each tag's `rank` and spoiler flags, and the stored page holds them. (~~ECHO-216~~)
  - **Spoiler-flagged tags count as training labels** for `Grounded` ⟷ `Fantastical`, since a value is never shown. The explanation of a result names only its feel terms, never a tag.
- **One check decides which sliders ship.** A check set of about 200 works mixes popular and obscure works, OVAs and specials, and known traps such as Made in Abyss, Madoka Magica, Gintama, Yuru Camp and Frieren. Each slider's values must agree with its order, as a starting bar a Spearman ρ of at least 0.75 overall and 0.65 on the less popular works, so a dimension that only works on popular titles is caught.
  - **A model orders the works, since no person knows them all.** It sorts them with the same groups of four, which was the most reliable way to have a language model rate intensity, close to human ratings ([Bagdon et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.439/)). Being cheap, it sees each work in 6 to 12 groups rather than 2, with each work's position in the group varied, since models favour some positions.
  - **It reads only outside text, in the request, with no tools.** Each group comes with the four works' stored provider texts, the same ones `ReadProviderTexts` gives the judge, and their genres and tags, about 1,500 tokens for the four. It never sees Echora's own written fields, which are what the check grades, and it writes no text, so reading provider text carries no copy risk. A group whose works have too little text to judge is left out rather than guessed.
  - **It is from another model family than the writer's**, so it does not agree with the writer's own judgement: the production judge when that is another family, otherwise any other open model run for this job alone, about 600 requests for 200 works.
  - **People check the model on works they know.** People rate groups drawn only from 40 to 60 well-known anchor works, with a skip for any group holding a work they do not know, while the model's groups mix the anchors with every other work, so all sit on one scale. The model's order is trusted for the rest only when it agrees with the people's on the anchors, at a Spearman ρ of at least 0.80. Until it does, a slider is checked on the anchors alone, and its bar for less popular works cannot be judged yet.
- **Prerequisites:** Upgrade/verify Qdrant `v1.17+` for Weighted RRF, add the new named vectors to `qdrant_config.py` (requires collection schema update + re-index), and add dimension weights and directions to `VectorSearchService.Search`. For direction sliders: the feel terms rated, ~~the AniList fetch asking for tag `rank`~~ (~~ECHO-216~~), the fallbacks trained and calibrated, the hand-sorted check passed, and the values stored as payload.

---

## Phase 5: Personalization & User Library

**Goal:** Adapt discovery to each user once the core discovery experience is proven.

**Backend dependencies:** `P-ECHO-17` (`UsersService` + user database + auth).

### Ideas & What They Offer

- **User Library & Watchlist:** Personal watchlist, viewing status, and ratings, with automatic `merged_into_anime_id` redirect handling so merged entries never break user lists.
- **Preferences & Negative Signals:** Explicit recommendation feedback (*thumbs up / down*) and negative preferences (*"less like this"* / *"avoid romance"*) with clear user controls.
- **Personalized Feeds & Taste Profiles:** *"Similar to what you like"* and *"Discover something new"* feeds weighted by viewing history and taste profiles, automatically excluding already-watched or dropped anime.

---

## Information Architecture & UX Rules

### Navigation Structure

- **Discover:** Recommended discovery, unexpected discoveries, explore themes, explore by mood/concept.
- **Search:** Natural-language search (`aiSearch`), regular hybrid/keyword search, image search, advanced filters.
- **Anime:** Anime catalogue, anime detail, similar anime, compare anime.
- **Connections:** Relationship explorer, connection paths.
- **Characters:** Character discovery, character detail, character similarity.
- **User Library *(Phase 5)*:** Watchlist, ratings, preferences.

### Reusable Card & Detail Page Rules

- **Cards (`AnimeCard`, with match details where a result has them):** Show poster, title (and alternate title if useful), year, format, genres, and score where available, plus quick actions (*Explore similarities*, *View connections*, *Compare*). Show match reasons and matched dimensions **only** on search/recommendation cards—never fake relevance explanations on plain catalogue/browse cards.
- **Anime Detail Page Sections:** Overview, synopsis & metadata, genres & themes, characters, staff & studios, similar anime (tabs: Overall, Story, Characters, Themes once Phase 4 lands), connected anime, relationship explorer, compare with another anime, discover more.
- **Image Search Modes:** Text-to-image, image-to-image (screenshot / artwork / visual style), and character visual appearance are distinct retrieval tasks; validate each against the indexed OpenCLIP model before exposing it in the UI.
- **Discovery Dashboard (Sections Across Phases):**
  - *Phase 1–2 (Postgres + Graph + Overall Vector):* `Currently airing`, `Top rated`, `Newest releases`, `Hidden gems`, `Explore a studio`, `Connected anime`, `Discover something new`.
  - *Phase 3 (AgentService + Characters):* `Explore by themes`, `Explore a character`, `Unexpected discoveries` (different genre, shared narrative/themes), `Unusual combinations`.
  - *Phase 5 (UsersService):* `Similar to what you like`.

### Retrieval, Grounding & Evaluation Rules

- **Factual constraints win:** A semantic match must never override a factual filter (year, format, studio, official relations).
- **Grounded explanations & scores:** Never display raw cosine similarity as a percentage unless calibrated against human relevance judgments. Explanations must cite actual vector hits, matched filters/tags, or graph paths.
- **Weight slider validation *(Phase 4)*:** Normalize weights to 100%, calibrate scores across models/dimensions, and benchmark weighted score fusion vs. RRF before shipping.
- **Graph caching:** Cache frequent relationship projections (e.g., franchise watch orders) rather than running heavy traversals on every page view, and always label relationship types clearly (never equate *Shared Studio* with *Sequel*).
- **Graceful incomplete coverage:** Missing images, empty character lists, missing graph edges, or unpopulated similarity dimensions must degrade cleanly without looking broken.
- **Search quality evaluation:** Maintain a representative query dataset with human judgments and track **Recall@K**, **Precision@K**, **NDCG@K**, **Latency**, and **Diversity** (avoiding franchise/title concentration).

---

## Reference Products Worth Studying

- **Sprout Anime Recommender** (`https://anime.ameo.dev/`) — recommendation models, stats, and interactive relationship atlas.
- **Indoga** (`https://indoga.app/`) — taste-based recommendations and interactive filters.
- **Anime-Planet** (`https://www.anime-planet.com/`) — tag-based discovery, catalogue organization, and navigation.
- **Binge Senpai** (`https://bingesenpai.com/how-it-works`) — conversational discovery and recommendation explanations.

---

## Launch Scope

1. **Public discovery first.** Phases 1 to 4 need no account. Accounts, watchlists, ratings and negative preferences arrive with Phase 5 (`UsersService`).
2. **Anime first.** Standalone episode, character and company pages follow after launch, and people in Phase 4.
3. **Search and browsing stay side by side.** `browseAnime` and `search` launch first, and `aiSearch` joins them in Phase 3 without replacing them.
4. **The graph shows work-to-work relations and studios by default.** Producers, licensors, characters and source material appear when the visitor turns them on. Each link shows how many providers agree on it.

## Still Open

- **Direction slider steps.** Once works have their `−1` to `+1` values, check on a sample of works that each handle position replaces the intended number of the top 20, near a pole and with several handles moved. Also time how many searches one drag needs.
- **One search per drag.** Check whether a small table worked out ahead for each work, from handle position to search weight, lets one drag need a single search.
- **Unexpected Discoveries.** Decide how to allow at most one shared genre, which a search filter cannot express directly. Fetching about 100 results and filtering them afterwards is one way to test.
- **Weight slider candidate limit.** Check `limit=50` once the dimension vectors exist. With today's text, sparse and image vectors, 50 candidates a branch kept 80% of the top 20 found with 1,000, 100 kept 90% and 300 kept 98%, all within about 5 ms. Works that lack one of the vectors need their own check.
- **How the website is built.** Its design, framework, typography and libraries are planned later. This document covers what the website shows and what it asks the backend for.

---

## Immediate Next Step

Start **Phase 1** with `AnimeCard` and the launch read methods listed under Phase 1, defined in [[postgres_integration_architecture_decision#Public Read API, Typeahead, Redirects & Schema Contracts|PostgreSQL Service]], alongside `crates/backend`.
