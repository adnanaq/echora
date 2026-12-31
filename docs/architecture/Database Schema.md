---
title: Database Schema
date: 2026-11-14
tags:
  - database
  - schema
  - postgresql
  - ddl
status: planned
related:
  - "[[postgres_integration_architecture_decision]]"
  - "[[event_driven_architecture]]"
  - "[[event_schema_specification]]"
---

# Database Schema

PostgreSQL schema of the catalogue, owned by the [[postgres_integration_architecture_decision|PostgreSQL Service]].

> [!info] Design Approach
> - **Provider pages are stored as fetched.** Each page keeps the raw responses its provider sent, so any entity can be merged again at any time without fetching anything.
> - **Entities are built from pages.** A work, an episode and a character each link to their own provider pages, and each holds its merged record.
> - **Every field is a column or a table.** No JSONB. Each list, map and nested object of the canonical models in `libs/common/src/common/models/anime.py` has its own table, and every table is in third normal form or higher (ECHO-217), see [[#3. Normalization]].
> - ~~**One vocabulary.** Every table and column is named after the model field it stores, by the rule in [[#Naming Rule]], so nothing has to be translated between the model and the database. (ECHO-133)~~

Every stage of enrichment is stored, so nothing has to be fetched again to rebuild an entity:

| Stage | Where it is stored | Written by |
|---|---|---|
| ~~Each provider page, as received~~ | ~~`provider_page`, `provider_page_response`~~ | ~~`StorePage` (ECHO-97)~~ |
| ~~Which pages make up an entity~~ | ~~`anime_source`, `anime_partial_source`, `episode_source`~~ | ~~Merges, which link the pages they read (ECHO-97) (ECHO-107, ECHO-133)~~ |
| Which pages make up a character | `character_source` | The character load, from the character list built from works' character lists (ECHO-135) |
| ~~Which pages make up an entity~~ | ~~`anime_source`, `anime_partial_source`~~ | ~~Seed load and review answers, which create works and move pages (ECHO-107)~~ |
| Approved corrections | `anime_field_correction` and the episode and character ones | Approval queue (P-ECHO-15) |
| AI values, their drafts and attempts | `anime_field_ai_value`, `anime_field_ai_draft`, `anime_field_ai_value_attempt` and the episode and character ones | `RunAgentBranchWorkflow`; see [[agent_service#Storage\|Agent Service]] (~~ECHO-160~~, ECHO-162) |
| Jev's answers about pairs of provider pages | `page_pair_judgment` | `JudgeOpenCases`, through `SavePagePairJudgments`; see [[agent_service#Review Answer Suggestions\|Agent Service]] (ECHO-169) |
| ~~The merged work, as users see it~~ | ~~`anime` and its detail tables~~ | ~~`SaveAnime` (ECHO-98)~~ |
| ~~The merged episode~~ | ~~`episode` and its detail tables~~ | ~~`SaveEpisode` (ECHO-103)~~ |
| ~~The merged character~~ | ~~`character` and its detail tables~~ | ~~`SaveCharacter` (ECHO-104)~~ |

Mapping a page to the canonical model happens in memory during each merge and is never stored. A mapper fix therefore reaches every entity on its next merge without fetching again.

## Entity Relationship Diagrams

The schema is split into seven diagrams. Lookup tables (`anime_type`, `provider` and the others in [[#Lookup Tables]]) and the word tables (`genre`, `tag` and the others, one row per word holding its key, label and rank) are left out. Language and country codes are column types, not tables, so [[#Language and country codes]] lists the columns that hold them instead of a diagram (~~ECHO-191~~).

### Provider pages and the entities built from them

How every entity links to the pages it is merged from, and the tables that change a merge.

```mermaid
erDiagram
  direction LR
  provider_page ||--o{ provider_page_response : "received as"
  provider_page ||--o| anime_source : "source of"
  provider_page ||--o{ anime_partial_source : "partial source of"
  provider_page ||--o| episode_source : "source of"
  provider_page ||--o| character_source : "source of"
  anime ||--o{ anime_source : "built from"
  anime ||--o{ anime_partial_source : "part of"
  episode ||--o{ episode_source : "built from"
  character ||--o{ character_source : "built from"
  anime ||--o{ anime_field_correction : "corrected by"
  anime ||--o{ anime_field_ai_value : "written by AI"
  anime ||--o{ anime_field_ai_draft : "drafted by AI"
  anime ||--o{ anime_field_ai_value_attempt : "tried by AI"
  approval_request ||--o| anime_field_ai_draft : "reviews"
  approval_request ||--o| dead_page_review : "asks about"
  provider_page ||--o{ dead_page_review : "reviewed in"
  approval_request ||--o{ anime_field_correction : "approved"

  provider_page {
    text provider PK
    text entity_type PK
    text address PK
    timestamptz fetched_at
    boolean is_dead
  }
  provider_page_response {
    text provider PK
    text entity_type PK
    text address PK
    text request_name PK
    text content_type
    bytea body
  }
  anime_source {
    uuid anime_id FK
    text provider PK
    text address PK
  }
  anime_partial_source {
    uuid anime_id PK
    text provider PK
    text address PK
  }
  episode_source {
    uuid episode_id FK
    text provider PK
    text address PK
  }
  character_source {
    uuid character_id FK
    text provider PK
    text address PK
  }
  anime {
    uuid id PK
    text title
    bigint version
  }
  episode {
    uuid id PK
    uuid anime_id FK
  }
  character {
    uuid id PK
    text name
  }
  anime_field_correction {
    bigint id PK
    uuid anime_id FK
    text field_name
    text value
    timestamptz ended_at
  }
  anime_field_ai_value {
    bigint id PK
    uuid anime_id FK
    text field_name
    bytea value
  }
  anime_field_ai_draft {
    bigint approval_request_id PK
    uuid anime_id FK
    text field_name
  }
  anime_field_ai_value_attempt {
    uuid anime_id PK
    text field_name PK
    timestamptz attempted_at
    text anime_status_at_attempt
    int last_aired_episode_number_at_attempt
  }
  approval_request {
    bigint id PK
    text kind FK
    text status FK
    bytea proposal
  }
  dead_page_review {
    bigint approval_request_id PK
    text approval_status FK
    text provider FK
    text entity_type FK
    text address FK
  }
```

### Anime names and classification

Titles, synonyms, genres, tags, demographics, content warnings, themes, images and feel (atmosphere and mood) of `Anime`.

```mermaid
erDiagram
  direction LR
  anime ||--o{ anime_title : "titled"
  anime ||--o{ anime_synonym : "also called"
  anime ||--o{ anime_genre : "in genre"
  anime ||--o{ anime_tag : "tagged"
  anime ||--o{ anime_demographic : "aimed at"
  anime ||--o{ anime_content_warning : "warns of"
  anime ||--o{ anime_theme : "has theme"
  theme ||--o{ anime_theme : "theme of"
  anime ||--o{ anime_image : "has image"
  anime ||--o{ anime_atmosphere : "feels like"
  atmosphere ||--o{ anime_atmosphere : "term of"
  anime ||--o{ anime_mood : "feels"
  mood ||--o{ anime_mood : "term of"
  anime ||--o{ anime_feel_proposal : "proposed for"
  feel_type ||--o{ anime_feel_proposal : "for feel"
  approval_request ||--o{ feel_proposed_term_review : "reviews"
  anime ||--o{ anime_search_name : "found by"
  mirrored_image |o--o{ anime_image : "copy of"

  anime {
    uuid id PK
    text title
  }
  anime_search_name {
    uuid anime_id
    text name
    boolean is_nsfw
  }
  mirrored_image {
    text source_url PK
    text sha256
    text status FK
  }
  theme {
    text key PK
    text name
    smallint provider_rank
    text description
  }
  anime_title {
    uuid anime_id PK
    text language PK
    text title
  }
  anime_synonym {
    uuid anime_id PK
    text synonym PK
  }
  anime_genre {
    uuid anime_id PK
    text genre_key PK
  }
  anime_tag {
    uuid anime_id PK
    text tag_key PK
  }
  anime_demographic {
    uuid anime_id PK
    text demographic_key PK
  }
  anime_content_warning {
    uuid anime_id PK
    text content_warning_key PK
  }
  anime_theme {
    uuid anime_id PK
    text theme_key PK
  }
  anime_image {
    uuid anime_id PK
    text image_type PK
    text source PK
    smallint position
  }
  atmosphere {
    text name PK
  }
  mood {
    text name PK
  }
  anime_atmosphere {
    uuid anime_id PK
    text atmosphere PK
  }
  anime_mood {
    uuid anime_id PK
    text mood PK
  }
  feel_type {
    text value PK
  }
  anime_feel_proposal {
    uuid anime_id PK
    text feel_type PK
    text proposed_term PK
    timestamptz proposed_at
  }
  feel_proposed_term_review {
    text feel_type PK,FK
    text proposed_term PK
    bigint approval_request_id FK
  }
  approval_request {
    bigint id PK
  }
```

### Anime songs, streaming and links

~~Opening and ending themes with the episodes they play in, streaming sources with their subtitle languages, trailers and external sources of `Anime`. A URL's platform and language, and a trailer's title and thumbnail, are stored once in shared tables, since they describe the URL, not the work. (ECHO-133)~~

```mermaid
erDiagram
  direction LR
  anime ||--o{ anime_theme_song : "opens and ends with"
  theme_song_kind ||--o{ anime_theme_song : "lists"
  anime ||--o{ anime_trailer : "has trailer"
  trailer ||--o{ anime_trailer : "trailer of"
  anime ||--o{ anime_external_source : "links to"
  external_source ||--o{ anime_external_source : "linked from"
  anime ||--o{ anime_streaming_source : "streams on"
  external_source ||--o{ anime_streaming_source : "streams"
  anime_streaming_source ||--o{ anime_streaming_source_subtitle_language : "subtitled in"

  anime {
    uuid id PK
    text title
  }
  theme_song_kind {
    text value PK
  }
  anime_theme_song {
    uuid anime_id UK
    text song_kind UK
    text title UK
    text artist UK
    int4multirange episodes
  }
  external_source {
    text source PK
    text platform
    text language
  }
  anime_external_source {
    uuid anime_id PK
    text source PK
    text label
  }
  anime_streaming_source {
    bigint id PK
    uuid anime_id FK
    text source FK
    text region
  }
  anime_streaming_source_subtitle_language {
    bigint streaming_source_id PK
    text language PK
  }
  trailer {
    text source PK
    text title
    text thumbnail_source
  }
  anime_trailer {
    uuid anime_id PK
    text source PK
  }
```

### Anime statistics and schedule

Provider statistics with their contextual ranks and their history, the history of the work's own scores, the broadcast slot and the hiatus history of `Anime`.

```mermaid
erDiagram
  direction LR
  anime ||--o{ anime_statistics : "rated on"
  anime_statistics ||--o{ anime_statistics_contextual_rank : "ranked as"
  provider_page ||--o{ provider_page_statistics_history : "measured over time"
  anime ||--o{ anime_score_history : "scored over time"
  anime ||--o| anime_broadcast : "airs"
  anime ||--o{ anime_hiatus : "paused"

  anime {
    uuid id PK
    text title
  }
  anime_statistics {
    uuid anime_id PK
    text provider PK
    numeric score
    int members
  }
  anime_statistics_contextual_rank {
    uuid anime_id UK
    text provider UK
    text context UK
    text format UK
    smallint year UK
    text season UK
    int rank
  }
  provider_page {
    text provider PK
    text entity_type PK
    text address PK
  }
  provider_page_statistics_history {
    text provider PK
    text entity_type PK
    text address PK
    timestamptz fetched_at PK
    numeric score
    int members
  }
  anime_score_history {
    uuid anime_id PK
    timestamptz recorded_at PK
    numeric score_weighted
    numeric score_mean
    numeric score_median
  }
  anime_broadcast {
    uuid anime_id PK
    smallint weekday
    time jp_time
    timestamptz next_episode_at
    int next_episode_number
  }
  anime_hiatus {
    bigint id PK
    uuid anime_id FK
    date hiatus_from
    date hiatus_until
    timestamptz ended_at
  }
```

### Episodes

```mermaid
erDiagram
  direction LR
  anime ||--o{ episode : "has"
  episode ||--o{ episode_title : "titled"
  episode ||--o{ episode_image : "has image"
  episode ||--o{ episode_streaming : "streams on"
  external_source ||--o{ episode_streaming : "streams"
  episode ||--o{ episode_character : "features"
  episode ||--o{ episode_field_correction : "corrected by"

  anime {
    uuid id PK
  }
  episode {
    uuid id PK
    uuid anime_id FK
    int episode_number
    text title
    timestamptz aired_at
    bigint version
  }
  episode_title {
    uuid episode_id PK
    text language PK
    text title
  }
  episode_image {
    uuid episode_id PK
    text source PK
  }
  episode_streaming {
    uuid episode_id PK
    text source PK
  }
  external_source {
    text source PK
    text platform
  }
  episode_character {
    uuid episode_id PK
    text character_page_provider PK
    text character_page_address PK
    text role FK
  }
  episode_field_correction {
    bigint id PK
    uuid episode_id FK
    text field_name
    text value
    timestamptz ended_at
  }
```

### Characters

~~Characters are shared between works. A character's own pages list the works it appears in and its role in each, so `character_animeography` holds each work by its page, and the work is found by joining that page to `anime_source`, as a relation finds its target. A work's save writes nothing about characters. (ECHO-104)~~

```mermaid
erDiagram
  direction LR
  character ||--o{ character_source : "built from"
  character ||--o{ character_animeography : "appears in"
  character ||--o{ character_name_variation : "spelled"
  character ||--o{ character_nickname : "nicknamed"
  character ||--o{ character_trait : "has trait"
  character ||--o{ character_image : "has image"
  character ||--o{ character_fact : "described by"
  character_field ||--o{ character_fact : "names"
  character ||--o{ character_section : "has section"
  character ||--o{ character_mangaography : "appears in"
  source_material_xref ||--o{ character_mangaography : "joined by identifier"
  character ||--o{ character_field_correction : "corrected by"

  character {
    uuid id PK
    text name
    text description
    bigint version
  }
  character_source {
    uuid character_id FK
    text provider PK
    text address PK
  }
  character_animeography {
    uuid character_id PK
    text anime_page_provider PK
    text anime_page_address PK
    text role FK
  }
  character_name_variation {
    uuid character_id PK
    text name_variation PK
  }
  character_nickname {
    uuid character_id PK
    text nickname PK
  }
  character_trait {
    uuid character_id PK
    text trait_key PK
  }
  character_image {
    uuid character_id PK
    text source PK
  }
  character_field {
    text key PK
    text name
    timestamptz reviewed_at
  }
  character_fact {
    uuid character_id PK
    text field_key PK
    int position PK
    text value
    boolean is_spoiler
  }
  character_section {
    uuid character_id PK
    text heading_key PK
    text body
    boolean is_spoiler
  }
  character_mangaography {
    uuid character_id PK
    text source_material_provider PK
    text source_material_external_id PK
    text role FK
  }
  source_material_xref {
    text provider PK
    text external_id PK
    uuid source_material_id FK
  }
  character_field_correction {
    bigint id PK
    uuid character_id FK
    text field_name
    text value
    timestamptz ended_at
  }
```

### Language and country codes

Every language column holds a BCP 47 tag in canonical form and every country column an ISO 3166-1 alpha-2 code. The Enrichment Service's canonical model standardizes each code before it is saved, so the columns only check a code's shape. Two domains carry the checks, so each rule is written once (~~ECHO-191~~):

- **`language_code`** accepts a canonical tag (RFC 5646 sections 2.1 and 4.5): a language, then an optional script, region, variants, extensions and private use, in canonical case and without extended language subtags (`ja`, `zh-Hant`, `pt-BR`, `es-419`, `ja-Latn`, `und`). Used by `anime_title.language`, `episode_title.language`, `external_source.language` and `anime_streaming_source_subtitle_language.language`.
- **`country_code`** accepts two upper-case letters (`JP`). Used by `anime.country_of_origin`.

`NOT NULL` is set on each column, not on the domain, as the PostgreSQL documentation advises. A code a domain refuses fails the save as an invalid argument. Reads need no join, since the code is the value shown, and a display name in any language is read from the code, never stored.

### Relations, source material and companies

How works link to each other, to source material and to companies, and the graph projection built from them.

```mermaid
erDiagram
  direction LR
  anime ||--o{ anime_related_anime : "relates from"
  anime_source ||--o{ anime_related_anime : "target page, found by join"
  anime ||--o{ anime_related_source_material : "adapts from"
  source_material ||--o{ anime_related_source_material : "source of"
  source_material ||--o{ source_material_xref : "identified by"
  source_material ||--o{ source_material_image : "has image"
  anime ||--o{ anime_company : "made by"
  company ||--o{ anime_company : "worked on"
  company ||--o{ company_xref : "identified by"

  anime {
    uuid id PK
  }
  anime_source {
    uuid anime_id FK
    text provider PK
    text address PK
  }
  anime_related_anime {
    uuid from_anime_id FK
    text provider FK
    text relation_type FK
    text to_page_provider
    text to_page_address
  }
  source_material {
    uuid id PK
    text title
    text type FK
    int chapters
    int volumes
  }
  anime_related_source_material {
    uuid anime_id PK
    uuid source_material_id PK
    text relation_type PK
  }
  source_material_xref {
    text provider PK
    text external_id PK
    uuid source_material_id FK
  }
  source_material_image {
    uuid source_material_id PK
    text source PK
  }
  company {
    uuid id PK
    text name
  }
  company_xref {
    text provider PK
    text source PK
    uuid company_id FK
  }
  anime_company {
    uuid anime_id PK
    uuid company_id PK
    text role PK
  }
  graph_edge {
    uuid from_id PK
    uuid to_id PK
    text edge_type PK
  }
```

## Design Principles

### 1. Entities Built From Provider Pages

Each entity is stored **once** under a UUIDv7 ID:
- `anime`: one row per work
- `episode`: one row per episode of a work
- `character`: one row per character
- `source_material`: one row per source work (manga, light novel, visual novel, game, and so on)
- `company`: one row per studio, producer or licensor

**IDs are assigned once,** when the entity is first created, and never change, so nothing is derived from provider URLs.

- ~~IDs are UUIDv7, from `uuid.uuid7()` through `generate_entity_id` in `libs/common`. (ECHO-88)~~
- ~~A work from the seed gets its ID when the seed load creates it. (ECHO-107)~~
- ~~An episode or character gets its ID from the merge of the work that first lists it, and every later merge receives that ID and keeps it. (ECHO-105)~~
- ~~Rows the PostgreSQL Service creates by itself, `source_material` and `company`, get `DEFAULT uuidv7()`. (ECHO-102)~~

**Pages identify what arrives from outside.** Inside the system, only the UUID is used.

- ~~A provider page is stored once under its page key: provider, entity type and address, such as `mal`, `anime`, `21`. (ECHO-97)~~
- ~~When a seed release or discovery brings page keys, a key already linked as a source belongs to that entity. A key never seen before is a new entity, unless the matching rules or a review answer place it elsewhere. (ECHO-107)~~
- ~~A provider that changes a page's address, as Anime-Planet does when it changes a slug, gives the page a new key. When a release lists the new key for a stored work in place of an old one that the provider has confirmed missing or dead, every link naming the old key moves to the new key in one transaction, and the old `provider_page` row stays with no work. (ECHO-120)~~

A work page is linked to a work in one of two tables, one per model field:
- ~~**`anime_source`** (`Anime.sources`): the page lists this work. The page is merged into the work. A work has at most one source page per provider, and a page is the source of at most one work; both are plain unique constraints. (ECHO-97) (ECHO-133)~~
- ~~**`anime_partial_source`** (`Anime.partial_sources`): the page lists a larger work this work is part of. The page is linked for reference and is not merged. (ECHO-97) (ECHO-133)~~

A page can be a source of one work and a partial source of several, but never both for the same work: linking a work's partial source as its source moves the row from one table to the other in one transaction. The works that share a page are partial sources of each other both ways, found by joining the two tables, never stored. Episode and character pages have one table each, `episode_source` and `character_source`: each page belongs to exactly one episode or character. (ECHO-97) (ECHO-107) (ECHO-133)

- ~~Partial-source links are written by `CreateAnime` and `RelinkPages` from the cleaned seed, and `SaveAnime` never writes them. (ECHO-107)~~
- What discovery does with a partial-source page it finds is decided with discovery. (P-ECHO-8)
- A refresh fetches only a work's source pages, so a partial-source page that no work holds as a source is never fetched and cannot be found dead. Whether such pages are fetched is decided with the refresh workflow. (~~ECHO-111~~)
- Whether works sharing a partial-source page are linked in the graph is decided with the knowledge graph. (P-ECHO-22)

**Example**: "One Piece" is one `anime` row with one source page each from MAL, AniList, Kitsu, AniDB and the other providers, and each of its episodes and characters links to its own pages the same way.

---

### 2. Links Stored by Target Page

**Problem**: When work A is saved, related work B may not exist yet.

~~**Solution**: Store the relation by its target page only, and find the target work by joining that page to `anime_source`. (ECHO-133)~~
- Insert the relation with the target page (`to_page_provider`, `to_page_address`) and nothing else about the target
- The target work is whichever work holds that page in `anime_source` at the moment of reading, other than the work itself
- No row is ever updated to resolve it, so a page that moves to another work takes its relations along at once

```sql
-- A relation, stored by its target page (ECHO-102) (ECHO-133)
INSERT INTO anime_related_anime (from_anime_id, relation_type, to_page_provider, to_page_address)
VALUES ('uuid-a', 'SEQUEL', 'anilist', '141902');

-- Its target work, found when read; none while no work holds the page (ECHO-133)
SELECT r.relation_type, target.anime_id
FROM anime_related_anime r
LEFT JOIN anime_source target
  ON target.provider = r.to_page_provider AND target.entity_type = 'anime'
 AND target.address = r.to_page_address AND target.anime_id <> r.from_anime_id
WHERE r.from_anime_id = 'uuid-a';
```

**Benefits**:
- Save works in any order
- Show the link before the target exists
- ~~Nothing is stored twice, so a page move or a deleted work can never leave a relation pointing at the wrong work. A stored target ID did exactly that: after a move, two relations to one page pointed at two different works, and the graph lost the moved work's edges. (ECHO-133)~~
- ~~Measured on PostgreSQL 18.7 with 40,000 works and 240,000 relations, the join costs about 0.04 ms more per query than a stored ID, with every query under 0.3 ms at p99. Graph reads are unaffected, since they read `graph_edge`. (ECHO-133)~~

~~The same pattern links an episode to a character: `episode_character` stores the character's page, and the character is found by joining that page to `character_source`. (ECHO-103) (ECHO-133) (ECHO-104)~~

~~It also links a character to the works it appears in: `character_animeography` stores each work's page, and the work is found by joining that page to `anime_source`. A character can therefore name a work before the work is stored, and follows a page that moves between works. (ECHO-104)~~

~~Source material needs no unresolved state: a related source work always carries a title and type, so `SaveAnime` creates or finds its row through `source_material_xref` in the same transaction. (ECHO-102)~~

~~A character's mangaography names a manga or novel by its provider pages. `SaveCharacter` records each page in `source_material_xref` with its URL, the title the character's pages give it, and no source material, so it never creates a source material. A work's save that later relates the source material attaches those pages to it. A page already recorded keeps its URL, and gets the title only while it has none. (ECHO-108)~~

**Who asserts an edge:**
- ~~`anime_relation` holds only what each work's own provider pages say, in one direction, from that work. When work A lists B as a sequel and B lists A as a prequel, there are two rows, one asserted by each work. (ECHO-102)~~ ~~The table is `anime_related_anime`. (ECHO-133)~~
- ~~`SaveAnime` replaces the work's own `anime_relation` rows with what the merge produced. It never touches rows another work asserted. (ECHO-102)~~
- ~~**One row per provider's statement, one type per related work.** The merge passes each provider's related links on as it states them, with the page's URL and title, and does not group them by title. `SaveAnime` stores them in `anime_related_anime`, which holds the provider, so there is no separate claims table. The read groups the rows by the work holding each target page, or by the page when no work holds it. A related work shows the type of its `graph_edge` row, and a page no work holds shows the type picked from the work's own rows (see [[#One type per pair]]). A provider not in `RELATION_PROVIDER_PRIORITY` ranks last. That list follows the Enrichment Service's `PROVIDER_PRIORITY`, and `scripts/check_postgres_schema.py` fails when the two differ. Titles never decide which links are the same work, since seed cleaning already decided which pages belong to one work. (ECHO-187)~~
- ~~Both directions exist only in `graph_edge`. The `graph_edge` rows between two works are recomputed from both works' `anime_relation` rows and the inverse map whenever either work's relations change, so removing one work's assertion never removes an edge the other work still asserts. (ECHO-102)~~
- ~~Before recomputing a pair, the save takes a transaction-level advisory lock on that pair. `pg_advisory_xact_lock` takes a `bigint`, so PostgreSQL's `hashtextextended` hashes the text `anime_pair:<lower id>:<higher id>` to one. A save that touches several pairs takes their locks in ascending order of those hashed keys, never of the raw IDs, since the hash does not keep the IDs' order. Two related works saving at once therefore recompute their pair one after the other, each reading the other's committed rows, and cannot deadlock. A hash collision only makes two unrelated pairs wait for each other. (ECHO-102)~~
- ~~`graph_edge` is the one stored projection of relations. A pair's rows are recomputed from both works' relations joined to `anime_source`. (ECHO-133)~~
- Any transaction that changes which work holds a page as its source recomputes the `graph_edge` rows of every pair the change touches: the pairs of the work that gains the page and, when the page moves, the pairs of the work that loses it.
  - ~~A save recomputes them when it links a page. (ECHO-102)~~
  - ~~Linking a page also raises the version, sets `merge_requested_at` and writes `anime.updated` for every work whose relation now points at the new owner, so caches and vector points do not keep the unresolved relation. (ECHO-133)~~
  - ~~`CreateAnime`, `RelinkPages` and `DeleteAnime` recompute both sides when they link, move or remove a page. (ECHO-107)~~
  - ~~Linking a page as a work's source, in `link_anime_source_page`, recomputes the `FEATURES` and `APPEARS_IN` edges of the characters whose `character_animeography` rows name the page, gives them a new version and, once merged, `character.updated`. (ECHO-104)~~
  - ~~Moving or removing the page does the same for those characters, in `RelinkPages` and `DeleteAnime`. (ECHO-107)~~
  - ~~A save that names a work page holds the page's advisory lock shared and a page link holds it exclusively, so saves naming one page run side by side and a link waits for them, and they for it. (ECHO-104)~~

**A renamed page in stored responses.** A rename moves every link row from the old page key to the new one (~~ECHO-120~~), but the stored responses of other works' and characters' pages are kept as the provider sent them. A page fetched before the rename still names the old address, so the next merge of its work or character writes a row naming the old key again, which no work holds. The row resolves once that page is fetched again with the new address, and the relation or appearance still resolves through the entity's other providers' rows meanwhile. A provider that never updates its own link leaves that one row unresolved for good.

**Later: an alias for renamed pages.** The old `provider_page` row could record the key it was renamed to, and the joins that find a target page's work would follow it, so a row naming the old key resolves. Built only if unresolved rows from renamed pages show up in practice.

---

### 4. Writes and Deletes

~~**Write order.** A save upserts rows in shared tables (`genre`, `tag`, `company`, `source_material`, `character`, `graph_edge`) inside one transaction. Each save sorts its keys and writes every table in a fixed order, so two refreshes saving at the same time take their locks in the same order and cannot deadlock. (ECHO-98)~~

The shared tables `external_source`, `trailer` and `theme` follow the same order, each upserted with `ON CONFLICT DO NOTHING` in sorted key order before the work's own rows (~~ECHO-133~~). Language and country codes add no step, since their columns check them in place (~~ECHO-191~~).

**Version.** An entity's `version` increases with every change to the entity or to what its merge reads. A merge that loaded before such a change then fails its version check and starts again from a fresh load. Versions only need to grow, so a version without an event of its own is fine.

- A save that changes the entity increases it, and so does a new correction. (ECHO-98) (ECHO-132)
- ~~A page relinked to or from a work, by `CreateAnime` or `RelinkPages`, increases the work's version. (ECHO-107)~~
- A new AI value increases its entity's version, since its save writes the visible field and the entity's `.updated` outbox row in the same transaction: one saved by `SaveAiFieldOutcomes` (ECHO-162), a feel term assigned by `AssignFeelTerms` (ECHO-163), or an approved `ai_draft` (ECHO-167).

**Characters the character load creates.** `CreateCharacter` creates a character with its name and page links, from the character list built from works' character lists. Before linking, it takes an advisory lock on each page key in sorted order. When a page already belongs to a character, it links the entry's other pages to that character instead, so a repeated or concurrent load never creates a second one. (ECHO-135)

**Not yet merged.** A work exists before its first merge. Episodes a work's save creates, and characters the character load creates, follow the same rule: they exist from a list, and their own first merge sets `merged_at`. (ECHO-103) (ECHO-135)

- ~~The seed load creates the work with its ID and page links, and nothing has been fetched. A linked page that was never fetched has a NULL `fetched_at` and `responses_hash`, which also makes it due. (ECHO-107)~~
- ~~An episode's number is the one its work's episode list assigned. `LoadEpisode` returns it and the episode merge keeps it; `SaveEpisode` refuses a different number, so only the work's save renumbers. (ECHO-108)~~
- The merge keeps an episode's ID with its pages, so when a provider adds or drops an episode at the front, the work's save gives the episodes behind it their new numbers and moves pages between the work's episodes. An episode the merge no longer lists is soft-deleted when a renumbered one takes its number, and otherwise stays. (~~ECHO-118~~)
- ~~The work's `merged_at` is NULL, so `title`, `type` and `status` may be empty, and a check constraint requires all three once `merged_at` is set. The save that first sets `merged_at` writes the `created` event; every later changing save writes `updated`. (ECHO-98)~~
- ~~Every read for consumers and the backend (`Get*`, `ListEpisodes`, `ListUpcomingEpisodes`, the graph primitives) reads the `*_visible` views, which skip rows whose `merged_at` is NULL. The due queries do not: an unmerged work has never been refreshed, so it is due. (ECHO-108)~~

**Episode pages follow their work page.** A work holds at most one source page per provider, and its episodes get that provider's episode pages and list entries only from that page. When `RelinkPages` takes the page from the work, by a move or a demotion to partial source, the same transaction deletes those `episode_source` and `episode_list_entry` rows and increases each touched episode's version. The work that gains the page can then link the episode pages to its own episodes, where its save would otherwise be refused because another episode still holds them. A touched episode that keeps pages, list entries or corrections gets `merge_requested_at`. One left with nothing does not: the work's next save deletes it, and a refresh started for it would only find it gone. A partial-source move touches no episode, since partial sources never feed episodes. (~~ECHO-117~~)

**Later: move a whole episode with its page.** When every page of an episode moves to another work, and that work has no episode with the same number, the episode could move to the new work instead of being soft-deleted there and created again here. It would keep its ID and skip the `episode.deleted` and `episode.created` pair. Nothing is fetched again either way, since stored responses stay with their page, so the gain is the stable ID. Built only once user data such as watch history points at episodes, and it needs a rule for the old work's corrections on a moved episode.

**Episodes no provider lists.** A changed work's save soft-deletes each of the work's episodes it does not list that has no page links, no list entries and no corrections, and sends `episode.deleted`. Such an episode is left behind when its work loses a source page. An episode with corrections stays, since the corrections are data of its own. (~~ECHO-117~~)

- A soft-deleted episode keeps its row, so it can come back. `LoadAnime` returns the work's deleted episodes after the undeleted ones in `known_episodes`, and the merge keeps the first known episode per number. When a provider lists the number again, for example after the page moves back, the merge gives it the old ID and the save brings the episode back: `deleted_at`, `merged_at`, `merge_version` and the stored hash are cleared, so the refresh the save starts merges it even when its pages were fetched recently, the version increases, and the episode is due and marked for a merge. Its next merge then writes `episode.created` again. Its ID, corrections and AI values stay. (~~ECHO-117~~)
- An episode removed for good has its row deleted, so nothing is left to bring back. A deleted work's episodes stay deleted, since a deleted work is never saved again (~~ECHO-117~~), unless its merge is undone (ECHO-243).
- `delete_episode`, `DeleteAnime` and the save share one soft delete, which clears the episode's page links and writes `episode.deleted`. (~~ECHO-117~~) Each locks the episode's work before the episode, the order `RelinkPages` uses, so none of them deadlocks with it. (~~ECHO-206~~)

**Reading an entity.** ~~`GetAnime`, `GetEpisode`, `ListEpisodes` and `GetCharacter` return the stored entity in the shape of its merged model. (ECHO-108)~~

- ~~Each read runs in one `REPEATABLE READ READ ONLY` transaction, so an entity's row and its detail rows come from the same committed save. `ListEpisodes` reads the detail rows of all the work's episodes with one query per table (`episode_id = ANY($1)`). (ECHO-108)~~
- ~~`sources` and `partial_sources` are the `provider_page.source` URLs of the linked pages. A page whose URL no merge of its owner has chosen yet is left out. (ECHO-108)~~
- Rows that name pages of the same target form one entry, with every page URL and the most prominent role:
  - ~~a relation's target pages, grouped by the visible work that holds them, which is never the work itself; the entry takes that work's title, type, status, year and episode count; (ECHO-108)~~
  - ~~a character's animeography, grouped by the visible work holding each page, with its title; (ECHO-108)~~
  - ~~a character's mangaography, grouped by the stored source material each identifier names, with its title; a page no work has related yet is an entry of its own; (ECHO-108)~~
  - ~~an episode's characters, grouped by the visible character holding each page, with its name. (ECHO-108)~~
- ~~A target that no visible entity holds stays an entry of its own, with the URL and title stored on its page (`provider_page.source` and `title`, or `source_material_xref.source` and `title` for a manga page). The page's title is what its provider calls the page; once an entity holding the page is stored, the entry takes that entity's title instead. Type and year are not stored for such a page, and pages of one such target read as separate entries until an entity holds them. (ECHO-108)~~
- ~~A character's `anime_ids` and `roles` are the visible works its animeography names and its most prominent role in each. (ECHO-108)~~
- ~~Enum fields are stored as their lookup text (`TV SPECIAL`, `PG-13 - Teens 13 or older`), not as proto value names. One table per enum in the PostgreSQL service maps both ways, for saves and reads, and a stored value with no proto value fails the read with `INTERNAL`. (ECHO-108)~~

**Recording a refresh.** `RecordRefresh`, the last activity of every refresh, sets `next_refresh_at`, the one column every due check reads:

- **The refresh finished, with or without failed pages:** `refreshed_at = now()`, `refresh_failures = 0`, and `next_refresh_at = now() + refresh_after`, whether the merge changed something, changed nothing or did not run. `PagesFailed` is recorded as its own outcome but sets the same columns. (~~ECHO-117~~)
- **Every outcome stores the version the refresh loaded.** The refresh passes the `version` that `LoadRefreshState` returned, and `RecordRefresh` stores it in `refreshed_version`. A refresh that failed before loading one stores the current version instead. Every write that requests a merge raises the version, so `version <> refreshed_version` means a request arrived after the refresh loaded the entity. (~~ECHO-117~~)
- **The refresh had nothing to merge:** a work or character with no stored source page cannot merge, such as a work whose only page belongs to a budgeted provider. When every page it fetches succeeded, the refresh says so, and `RecordRefresh` clears `merge_requested_at` if the entity is still at the version it loaded. No merge can serve the request, and the 15-minute pass would otherwise signal the entity every time. A request that arrived during the refresh raised the version and stays. A refresh with failed pages keeps the request, so the pass tries it again. (~~ECHO-117~~)
- **The refresh failed:** `refreshed_at = now()`, one more `refresh_failures`, and `next_refresh_at = now() + 2^refresh_failures` hours, at most a week, so a work that keeps failing is not picked by every sweep and every open. `refresh_failures > 0` tells a failed last attempt apart from a finished one without a separate timestamp column. (~~ECHO-118~~)

The workflow computes `refresh_after` and passes it with the call: `REFRESH_AFTER_DAYS` after a full success, the earliest retry time of a failed page, and after a partial run, such as a remerge, the earliest due or retry time of its untouched pages, clamped to `[1 second, REFRESH_AFTER_DAYS]`. It counts only live source pages that have a page fetcher and are not budgeted. `RecordRefresh` SQL never computes a time from the stored pages itself, because `postgres_db` does not know `has_page_fetcher(provider, entity_type)` or `BUDGETED_PROVIDERS`, and unfetchable (`fetched_at IS NULL`) or budgeted (`anidb`) pages would otherwise pull `next_refresh_at` earlier or pin it in the past. See [[update_service#How a Refresh Runs|Update Service]]. (~~ECHO-117~~)

~~A page that fails every fetch attempt records `fetch_failed_at` and `fetch_failures` through `StorePage`, and the refresh goes on without it. (ECHO-97)~~

**Visible rows.** Reads for consumers and the backend go through the `anime_visible`, `episode_visible` and `character_visible` views, which hold only merged, undeleted rows.

- ~~The views are created with their tables. (ECHO-98)~~
- ~~Loads for merging, `LoadRefreshState` and the due queries read the tables, since unmerged entities must be loaded and are due. (ECHO-108)~~

**Purging deleted rows.** A deleted entity keeps its own row for good, with its ID, version, `deleted_at` and `merged_into_anime_id`, so old links and users' lists can be redirected. Its detail rows (titles, genres, images and the others) are purged 30 days after the delete by the cleanup job. Unique constraints that a deleted row could block, such as an episode's number, count only undeleted rows. (ECHO-116)

**Missing and dead pages.** A seed release never removes a work or a page; it only adds them and moves pages between works. A renamed page is the one case where a release replaces a page key, and its old `provider_page` row still stays (see [[#1. Entities Built From Provider Pages|Entities Built From Provider Pages]]). (~~ECHO-120~~) A page is found to be gone only by a refresh. When `FetchPage` reports the provider's own "not found" (not a block or an error), `StorePage` records `missing_since` and counts `missing_answers`, and keeps the page's last stored responses, which still take part in merges. After two such answers at least a day apart, with no successful fetch between them, the page becomes a `dead_page` approval item. A reviewer's approval sets `is_dead`, which takes the page out of merges and refreshes; a rejection clears the count. Once reviews of a provider's dead pages keep being confirmed, its `DEAD_PAGE_REVIEW` setting is turned off and two answers a day apart set `is_dead` directly, which also approves a request still open for the page. A successful fetch clears both `missing_since` and `missing_answers`, so two isolated answers months apart never add up to a review item. A rejection clears both too, but keeps `missing_last_at`, so a late retry of an answer already counted is still ignored. While a request is open the page is fetched and merged as before, and a successful fetch closes the request as rejected. (~~ECHO-97~~, ~~ECHO-131~~)

**Merges the database requests.** A change made in the database that the next merge must see sets `merge_requested_at` on the entity in the same transaction: `RelinkPages` (for existing works that gained, lost or renamed a page), and an approved correction of a provider field, dead page or character merge. Newly created works from `CreateAnime` or split creation in `RelinkPages` leave `merge_requested_at` empty; their `next_refresh_at` is already NULL, so the daily sweep picks them up under bulk capacity if the seed load is interrupted. An AI-written text, or a correction of an AI-only field, writes the visible field itself and sets nothing (ECHO-162). The caller also sends the entity's refresh `merge_requested` at once, so the merge usually runs within seconds. The column guarantees it runs even when that signal is lost or nothing is refreshing the entity, such as a finished work's episode the sweep skips.

- ~~The save that follows clears the column, changed or not. (ECHO-98)~~
- ~~`ListRequestedMerges` returns such entities whatever their age, status or `next_refresh_at`, oldest request first. An entity whose last refresh loaded its current version (`version = refreshed_version`) already saw every open request and kept it, because the refresh failed or a page fetch failed, so it waits until its `next_refresh_at`. Otherwise a page of such entities would come back on every pass and hide newer requests. A request that arrives during or after that refresh raises the version, so the entity is listed again.~~ (~~ECHO-108~~, ~~ECHO-117~~)
- ~~`LoadRefreshState` says whether the entity holds a merge request, and the refresh merges when it does, so a refresh the sweep started serves a request whose signal was lost.~~ (~~ECHO-117~~)
- ~~A pass every 15 minutes reads `ListRequestedMerges` and sends each entity's refresh `merge_requested`.~~ (~~ECHO-117~~)

**Approvals apply themselves.** ~~For a `dead_page` request, `DecideApproval` locks the page before it closes the request, the order a fetch takes, and refuses a request that is not open, so a decision is applied once. (ECHO-131)~~ `DecideApproval` records a reviewer's decision and, when approved, applies it in the same transaction: inserts the correction, moves the pages, sets `is_dead`, or merges two characters, and sets `merge_requested_at` on every entity it touched. It refuses a correction whose `field_name` the model does not have. Renaming a field includes a migration that renames the stored paths, and the daily cleanup job reports any stored correction whose path no longer names a field. (P-ECHO-15)

**Merging two characters.**

- Characters are matched across providers with Jev, and an uncertain match becomes a `character_match` review item, as work matching does. (ECHO-110)
- Two stored characters can still turn out to be one, when a character was first created from one provider in one work and from another provider in another. Finding such pairs is the character deduplication project. (P-ECHO-23)
- The older ID survives (UUIDv7 IDs sort by creation time). In one transaction, the newer character's page links, appearance rows and graph edges move to the survivor, and its episode appearances follow its pages, and the newer character keeps its row with `deleted_at` and `merged_into_character_id`, sends `character.deleted`, and the survivor gets `merge_requested_at`. Until reviews keep confirming them, such merges go through review like dead pages. (P-ECHO-23)

**The merge version.** A mapping fix reaches every entity this way, including finished works and those over 30 years old, with no separate workflow.

- ~~Each entity stores the `merge_version` of the code that last merged it. (ECHO-98)~~
- ~~The due queries also return entities whose `merge_version` is older than the current one, or that were never merged, whatever their age, status or `next_refresh_at`. Raising the version makes every entity due on the next sweep. Three limits keep such an entity from being refreshed again and again:~~ (~~ECHO-108~~, ~~ECHO-117~~)
  - ~~Once per sweep. Its last refresh, finished or failed, must be before the sweep's cutoff, so a refresh the sweep started moves it out of the sweep's later pages.~~ (~~ECHO-117~~)
  - ~~Failure backoff. After failed refreshes it waits for its `next_refresh_at`.~~ (~~ECHO-117~~)
  - ~~Something to merge. Once refreshed, a work or character is due this way only while it has a fetched, live source page, since its refresh cannot merge without one. A work whose only source page belongs to a budgeted provider follows its `next_refresh_at` instead of being refreshed daily. An episode always merges.~~ (~~ECHO-117~~)
- Their refresh merges them from stored pages without fetching, so they cannot use up any provider's rate. They run at priority 4 with the fairness key `remerge`, below the sweep's priority 3, so the weekly refreshes go first. (~~ECHO-111~~)

**A save writes only what changed.** A changed entity's save syncs each detail table in place instead of deleting and inserting the entity's rows again. Each table is one statement keyed by its natural key: a `WITH` deletes the rows the merge no longer lists, and an `INSERT … ON CONFLICT` adds new rows and, with `DO UPDATE … WHERE … IS DISTINCT FROM`, changes a row only when one of its values differs. An unchanged row keeps its row version, so it writes no WAL, adds no index entries and leaves nothing for vacuum, and a changed value that touches no indexed column is a heap-only (HOT) update. Shared rows follow the same rule: the `company`, `source_material` and `anime_broadcast` updates skip unchanged rows, `source_material.updated_at` moves only with another column, and `company_xref` returns its company with `ON CONFLICT DO SELECT`. Graph edges are written as a difference too: the edges a work, a work pair or a character should have are computed, the stored edges no longer wanted are deleted and the missing ones inserted. `MERGE … WHEN NOT MATCHED BY SOURCE` is not used, since it reads the whole target table when the source covers one entity. Rows are read in the merge's order by their natural keys, never by a generated ID, so a row kept in place reads back where the merged record lists it. A company's and a source material's page URLs are sorted by code point, as the merge sorts them (~~ECHO-192~~). External sources and streaming sources are ordered by platform first, and a URL's platform is stored once in the shared `external_source` row, so when two works' pages disagree on a platform, a work's read can list them in a different order from its own merged record. (~~ECHO-190~~)

**The change hash.** `merged_record_hash` is computed from the named fields of everything the save writes, the merged entity and its episode and character lists. Each value is written with its field name, so two different records cannot give the same hash input. Maps are written in key order, an enum value as the text its lookup table stores, and a list whose order means nothing is sorted first. A field that holds nothing is left out, so a new field changes the hash only of the entities that fill it. (~~ECHO-213~~) The stored value carries its format version as a prefix (such as `"1:<hash>"`), like the Vector Service's embed hashes, so bumping the format is a planned re-save of every entity with no separate `hash_format` column. (~~ECHO-118~~)

~~**`updated_at`.** The save that changes a row sets `updated_at = now()` in the same statement. There is no trigger. (ECHO-98)~~

~~A page view writes nothing: the backend decides whether an entity is due from the `next_refresh_at` that `Get*` returns. (ECHO-108)~~

**Deleting an entity.** An entity is removed by setting `deleted_at`, never by deleting its row, so consumers can still read its version. Foreign keys with `ON DELETE CASCADE` do not fire on a soft delete, so the deleting transaction removes what hangs off the entity itself:

- ~~**A work** (`DeleteAnime`, such as when merged into another): its page links are removed, so the surviving work can claim those pages as sources; its own `anime_related_anime` rows are deleted; and every `graph_edge` row from or to it is deleted. Relations other works assert towards it keep their page key and need no change: once the page leaves the deleted work, the join finds no target, or the work that holds the page next. (ECHO-107) (ECHO-133)~~
  - ~~Characters whose `character_animeography` rows reach the work through those pages get a new version and `character.updated`, since their `anime_ids` change. (ECHO-107)~~
- ~~**An episode**: its page links are deleted. (ECHO-103)~~ Episodes are not graph nodes, so no edge names one (~~ECHO-192~~).
- **A character** (by the character merge or the cleanup job): its page links, its `character_animeography` rows and every `graph_edge` row from or to it are deleted. (P-ECHO-23) (ECHO-116)
- In every case the version increases once more, and the `deleted` event is written to the outbox, by the method that deletes the entity.
- Nothing deletes an entity's row. `graph_edge` has no foreign key to its nodes, so a row deleted outside the service would leave its edges behind. Tests therefore run on databases of their own, which they drop afterwards: every database test is a Rust `#[sqlx::test]`. Python tests never touch a database, since only the PostgreSQL Service owns one (~~ECHO-192~~).

~~Every query that joins an entity filters out deleted rows. (ECHO-108)~~

**Undoing a merge of two works.** A merge can be undone for 30 days, counted from the merged-away work's `deleted_at` and never from `merged_at`, which can be much older. `UnmergeAnime` must exist before launch, because merges made before launch need it too. (ECHO-243)

- **What a merge records.** The first merge stores the page links it moved and the partial-source links it removed, so an undo knows what each work held. **Open point:** the tables that hold this.
- **When it is refused.** `FAILED_PRECONDITION` when the work was not merged into another, when the 30 days have passed, or when a later merge has to be undone first.
- **What it does, in one transaction:**
  - It gives the pages and partial-source links back. Relations other works have to a returned page follow it.
  - It clears `deleted_at` and `merged_into_anime_id` and keeps `merged_at` and the stored details, so the work is visible again at once.
  - It clears `merged_record_hash` and sets `merge_requested_at` on both works. Their next saves rebuild relations and edges, and the episodes come back with their old IDs.
  - On the work that had stayed, it removes what AI wrote since the merge and clears those fields unless a correction holds them, rejects open `ai_draft` items and deletes `anime_feel_proposal` rows from that time.
  - It writes outbox events, so search and members' lists follow.
- **Redirects.** An old ID leads to the work it was merged into, through several merges if needed. `GetAnimeRedirect` calls the redirect permanent only when every step is older than 30 days. (ECHO-246)
- **The purge after 30 days** locks the works in ID order and checks the age again under the lock, so it never races with an undo.

---

### 3. Normalization

**The goal is third normal form or higher, not fifth everywhere.** A table goes lower only for a stated gain, when the database keeps the copy correct or it can be rebuilt. There is still no JSONB. (ECHO-217)

What each form means here:

- **1NF.** No column holds a list or group. Titles, genres, streaming links and every other list become rows.
- **2NF and 3NF.** Every column describes the whole key of its own table and nothing else. A related work's title is not copied onto the relation, a theme song's episodes are not copied onto the song, and nothing that belongs to another entity is stored twice.
  - ~~A fact about a URL or a name is stored once, keyed by it, in a shared table: a URL's platform and language in `external_source`, a trailer's title and thumbnail in `trailer`, a theme's description in `theme`. A work's own tables hold only what depends on the work too, such as a link's `label`. (ECHO-133)~~
  - Every language is a canonical BCP 47 tag and every country an ISO 3166-1 alpha-2 code, checked by the `language_code` and `country_code` domains on every column that holds one: titles, external sources, subtitle languages and `country_of_origin`. One convention holds everywhere, and a code not in canonical form cannot be stored (~~ECHO-191~~).
  - ~~A relation's target work and an episode character's character are found by joining their page to its source table, never stored beside the page they follow from. (ECHO-133) (ECHO-104)~~
- **4NF.** Facts that vary independently get separate tables. A streaming entry's subtitle languages are their own table, apart from its regions and flags.
- **5NF.** A table with three or more key columns exists only when the fact really involves all of them together. `anime_company (anime_id, company_id, role)` stays three-way, because a company can animate one work and finance another, so the role cannot be rebuilt from two-way tables.

| Decision | Rationale |
|----------|-----------|
| **No JSONB** | Every field of the canonical models has a column or a table, so every value is typed, constrained and queryable. |
| **No denormalized copies of other entities** | A related work's title, type and year are read from its own row through the link. An unresolved link shows only the link until the target is stored. |
| ~~**Lookup tables instead of CHECK constraints**~~ | ~~Enum-like columns use single-column lookup tables seeded from the enums in `anime.py`, so valid values are visible in SQL and new ones need no DDL change. (ECHO-93)~~ |
| **One label per word** | Genres, tags, demographics, content warnings and character traits are rows in `genre`, `tag`, `demographic`, `content_warning` and `trait`, one per word: the key every spelling shares, the word's label and the rank of the spelling it came from. The Enrichment Service decides which spellings are one word (the key) and ranks each spelling (the most trusted provider first, a lowercase spelling after every capitalized one). A save adds a word the first time it appears and relabels it only with a lower-ranked spelling, so every entity shows one spelling and nothing recounts labels later. Entities link to the key (~~ECHO-191~~). A relabel does not yet reach the Qdrant points of the other works that use the word, so their payload label and embedding keep the old spelling until each work is next saved (ECHO-194). Themes get a key and a rank by the same rule (~~ECHO-225~~). |
| **Provider words stay in separate tables** | `genre`, `tag`, `theme`, `demographic`, `content_warning` and `trait` are not joined into one table. Every word has a key, themes included (~~ECHO-225~~), so the tables can still be joined later without breaking edits or filters. |
| **Works keep strict columns, characters get rows** | A character field that varies by series is a row, unless our code depends on it. Everything else gets a real column or table. See [[#Characters get rows, works stay strict]]. (ECHO-217) |
| **`episode_count` is the provider's total** | It is the number of episodes providers report for the work, which can be ahead of the episodes stored. It is not a count of `episode` rows. |
| **`score_weighted`, `score_mean`, `score_median` are columns** | `ScoreCalculations` has exactly three values, each depending only on the work, so the work's row holds them as three typed columns. A table of three name and value rows would lose the typed columns and their checks, and gains nothing, since the number of values never varies. |
| **Language and country codes are column types** | The model standardizes each code before it is saved, so each column only checks the code's shape through the `language_code` or `country_code` domain, and no table holds the codes. A save pays no extra upsert or lock for them. Reads need no join, since the code is the value shown; a display name in any language comes from the code when read (~~ECHO-191~~). |
| **Shared tables keyed by URL or word** | `external_source`, `trailer` and `theme` hold what depends on the URL or word alone, written in sorted key order like `genre`, so concurrent saves cannot deadlock. Rows no work uses any more are removed by the cleanup job. (ECHO-133) (ECHO-116) `theme` is keyed by the word's key, like `genre`. (~~ECHO-225~~) |
| ~~**`graph_edge` is the one stored projection**~~ | ~~It exists for the recursive graph reads. Everything else that could be derived, such as a relation's target work, is found by a join when read. (ECHO-133)~~ |
| ~~**Hiatus history**~~ | ~~`anime_hiatus` has one row per hiatus of a work, told apart by its start date, so the frontend can show a work's pauses. The current hiatus is the one row whose `ended_at` is empty. A save updates that row when the provider changes the reason or the end date, and ends it when the provider removes the hiatus or sends another start date. `ended_at` is when the save noticed this, not the date the break ended, so it is never shown as the end date. (ECHO-224)~~ |
| ~~**Source material and companies deduplicate through cross-references**~~ | ~~A source URL already in `source_material_xref` or `company_xref` reuses its row. Names are never used to merge two rows, since similar names belong to different companies and works. (ECHO-102)~~ |
| ~~**Corrections are stored per entity table**~~ | ~~`anime_field_correction` has a real foreign key to its work, instead of one table with an untyped entity reference (ECHO-98)~~ |
| ~~**Corrections are stored per entity table**~~ | ~~`episode_field_correction` has a real foreign key to its episode (ECHO-103)~~ |
| ~~**Corrections are stored per entity table**~~ | ~~`character_field_correction` has a real foreign key to its character (ECHO-104)~~ |
| ~~**Typed values as protobuf bytes**~~ | ~~A correction or approval value can be any field, nested ones included. It is stored as the protobuf message of that field, with the message name beside it, and only the merge and the approval queue read it. (ECHO-98)~~ |
| **Corrected values as plain text** | A corrected value is stored as text, such as `2009` or `FINISHED`, so SQL can read it and it does not depend on Protobuf field numbers. JSONB was compared too, and it would still need the same checks in code. Lists get rows in their own table. (ECHO-132) |
| ~~**A dead-page review stores its page as columns**~~ | ~~The database guarantees one open review per page, and `postgres_db` does not decode Protobuf for it. (ECHO-200)~~ |

### Naming Rule

> **Linear:** ECHO-133

The canonical model in `anime.py` and `anime.proto` is the only vocabulary. Every stored name follows from a model field by this rule, so nobody has to translate between two sets of names. When a model name breaks the project's naming rules, the model is renamed first and the database uses the corrected name.

| Model shape | Stored as | Example |
|---|---|---|
| Scalar field | A column with the same name | `Anime.year` → `anime.year` |
| List of values | A table `<entity>_<field in singular>`, its value column named the same | `synonyms` → `anime_synonym.synonym` |
| List of objects | A table `<entity>_<field in singular>`, its columns named after the subfields | `streaming_sources` → `anime_streaming_source` |
| Map | A table `<entity>_<field in singular>`, with key and value columns | `titles` → `anime_title(language, title)` |
| List inside a stored object | A table `<parent table>_<field in singular>`, or one column when PostgreSQL has a type for the whole list and it is never searched item by item | `ThemeSong.episodes` → `anime_theme_song.episodes`, an `int4multirange` (~~ECHO-190~~) |
| Single nested object | Columns `<field>_<subfield>`; a subfield that already names its field keeps its own name; an object with many subfields gets a one-to-one table `<entity>_<field>` | `score.weighted` → `score_weighted`; `aired_dates.aired_from` → `aired_from`; `broadcast` → `anime_broadcast` |
| Nested object of lists | One table `<entity>_<field in singular>`, with a type column whose values are the subfield names in singular | `images.covers` → `anime_image` with `image_type = 'cover'` |
| Link between two entities | A table `<entity>_<entity>`; the model fields read from it are listed in [[#Where Each Model Field Is Stored]] | `anime_company` gives `Anime.companies` |
| Value shared across entities | A table named after the value, keyed by it | `genre`, `theme`, `trailer`, `external_source` |

- A URL column is named `source`, or `<subject>_source` when a table holds more than one URL, such as `trailer.thumbnail_source`.
- Booleans start with `is_` or `has_`, and a number with a unit names it, such as `duration_seconds`, in the model and the database alike.
- ~~A lookup table is named after the model enum whose values it holds, in snake case, and a column holding one of its values takes the same name, with a `from_` or `to_` prefix when a row holds two, such as `graph_edge.from_node_type`. A page key's `entity_type` names what its page describes, with the values of `EntityType`, so pages, records and vector search use one word for one idea. (ECHO-133)~~
- Bookkeeping columns the database needs are not model fields: `version`, `merged_record_hash`, `merge_version`, `merge_requested_at`, `merged_at`, `refreshed_at`, `next_refresh_at`, `refresh_failures`, `refreshed_version`, `deleted_at`, `merged_into_*_id`, `created_at` and `updated_at`.
- ~~`scripts/check_postgres_schema.py` reads the model in `anime.py`, which `anime.proto` mirrors, and the migrations, applies the rule, and fails on a stored model field with no matching table or column. Its short list of exceptions, each with its reason, holds the fields not stored yet, such as `voice_actors`, and the fields stored where the rule cannot derive, such as a company's roles. An exception naming a field that no longer exists fails the check too. The same script checks the lookup tables against their enums. (ECHO-133)~~
- ~~Every index is named explicitly, and so is every constraint whose generated name would pass 63 bytes, since PostgreSQL silently truncates longer names. A test in `postgres_db` fails on any table, index or constraint name PostgreSQL would cut. (ECHO-133)~~

### 5. Corrections and Member Edits

> **Linear:** ECHO-132, ECHO-217, ECHO-219, ECHO-221, ECHO-222, ECHO-223

Member edits are built later, and the database is made ready for them now. The edits to come are single values (ECHO-132), character fields (ECHO-217), an anime's words and synonyms (ECHO-219), a character's names and traits (ECHO-222), sections of text (ECHO-217, ECHO-221), and story arcs (ECHO-223).

- **Every member edit is reviewed first.** The page changes only after approval. (ECHO-132)
- **An approved correction stays**, whatever a provider sends later. A field nobody corrected keeps following the providers. (ECHO-132)
- **Who made a change is stored as a kind and an ID.** The kinds are `user`, `operator` and `system`, so a workflow is never mistaken for a person. An operator is someone who decides a review before accounts exist. The ID of a user or an operator is opaque, never a name or an email, and the ID of `system` is the name of the service or workflow. (ECHO-132)

#### Ready now, built later

The test is simple. **Do it now if waiting means changing existing tables, stored data or keys. Let it wait if it only adds something new.**

| Now | Before what | Why it cannot wait | Issue |
| --- | --- | --- | --- |
| ~~AniList's tag rank and spoiler flags~~ | ~~The full seed load~~ | ~~Every AniList page would have to be fetched again~~ | ~~ECHO-216~~ |
| ~~The word key rule, for words such as `virus`~~ | ~~The full seed load~~ | ~~It changes keys that would already be stored~~ | ~~ECHO-225~~ |
| ~~A key for themes~~ | ~~The full seed load, and so before search (ECHO-114) and public filters~~ | ~~Edits, search and filters all find a word by its key~~ | ~~ECHO-225~~ |
| Character fields and sections as rows | The character load (ECHO-135), and so before launch, since the anime page shows its cast | Every loaded character would have to be moved | ECHO-217 |
| Correction and suggestion tables: text values, history, and who made the change | The first real correction | Corrections cannot be rebuilt from provider pages | ECHO-132, tables only |

**Later, since they only add something new:**

- Sending, reviewing and undoing edits (ECHO-132, the rest).
- Tables for edits to words and synonyms (ECHO-219) and to a character's names and traits (ECHO-222).
- Sections and arcs for works (ECHO-221, ECHO-223).
- The column that remembers which provider value a reviewer last saw.
- Accounts, the public edit API, votes, and other names for words.

**What a new field needs afterwards.** A new field with one value needs its own column and an entry in the list of correctable fields, but no new correction table. A new kind of list needs one new table for its edits. Neither changes stored data.

The order of all this work is in [[Architecture Index#PostgreSQL Service, words and member edits|Architecture Index]].

#### Known gaps

Nothing writes corrections yet. C1 to C3 would lose edits once ECHO-132 ships, so they are settled first.

| ID | Severity | What is wrong | Where | Issue |
| --- | --- | --- | --- | --- |
| C1 | Medium | A correction to a list, such as `tags`, is skipped with only a log warning. ~~The fields that can be corrected are not listed anywhere.~~ (~~ECHO-208~~) Refusing it when it is sent or approved is still to do | `apply_field_corrections` in `anime_field_corrections.py` | ECHO-132 |
| ~~C2~~ | ~~Medium~~ | ~~The merge applies a correction to `episode_number`, and the save then refuses the episode~~ | ~~`_PROTECTED_FIELD_NAMES` in `anime_field_corrections.py`; `crates/postgres_db/src/episode.rs:531`~~ | ~~ECHO-208~~ |
| C3 | Medium | Only one correction per field can be stored, so a second one erases the first | `UNIQUE (anime_id, field_name)`, and the same for episodes and characters | ECHO-132 |
| C4 | Low | Nothing records which value an editor saw, so a later change by the provider goes unnoticed | Correction tables | ECHO-132 |
| C5 | Medium | Which work and field a suggested edit is about is only inside encoded bytes, so it cannot be queried | `approval_request` | ECHO-132 |
| ~~C6~~ | ~~High~~ | ~~AniList's tag `rank` and spoiler flags are never requested. After the full seed load, adding them means fetching every AniList page again.~~ [[frontend_plan]] needs `rank` to train the `Grounded` ⟷ `Fantastical` slider, and rules out using provider tags directly as slider values. How to use the spoiler flags is still open | ~~`anilist_fetcher.py`, `_MEDIA_FIELDS`~~ | ~~ECHO-216~~ |
| C7 | Low | A provider with a better rank replaces a word's label, even one a person chose | `crates/postgres_db/src/defined_term.rs` | Later, with renaming words |
| C8 | Low | Correction values are stored as Protobuf bytes, which SQL cannot read and provider pages cannot rebuild. Single values sit in standard wrappers, so our own field numbers matter only for whole messages | `value` in the correction tables | ECHO-132, stored as text |
| ~~C9~~ | ~~Medium~~ | ~~A hiatus the provider removes stays the current one. It is still shown, and episode tracking can give up on a new episode. Past hiatuses are stored but cannot be read. Of 19,540 cached AnimeSchedule works, 265 have a hiatus and 7 have no end date~~ | ~~`record_hiatus_if_changed` in `crates/postgres_db/src/anime_schedule_and_stats.rs`~~ | ~~ECHO-224~~ |
| ~~C10~~ | ~~Low~~ | ~~Themes have no key, only a name, so two works whose providers spell a theme differently, such as `Bakumatsu - Meiji Period` and `Bakumatsu Meiji Period`, store it twice~~ | ~~`theme` table~~ | ~~ECHO-225~~ |
| ~~C11~~ | ~~Low~~ | ~~The word key rule cuts words that only look plural. `virus` becomes `viru`, while `viruses` becomes `virus`. Nothing in the dev cache is split by this~~ | ~~`_find_singular_form` in `same_word.py`~~ | ~~ECHO-225~~ |

#### How corrections work

The tables change first, and the rules for sending, approving and undoing edits are built later. (ECHO-132)

- **A value is plain text**, such as `2009` or `FINISHED`, and the code checks it against the field's type. An enum is stored by its name, never its number. An empty value means "this should be empty".
- **A list gets rows in its own table**, such as the heights of a character. The same goes for a section or an arc, which has more than one part.
- **Each correction records who approved it and who ended it**, each as a kind and an ID. The database refuses half of a pair.
- **A suggested edit is stored in columns**: the work, the field, the value the member saw and the value they propose. Anime, episodes and characters each have their own table.
- **Refuse what the merge cannot apply** (C1). ~~One list of correctable fields lives in `echora_domain`, and a check keeps it equal to what the Python merge accepts.~~ (~~ECHO-208~~) Edits outside the list are refused when they are sent and approved. (ECHO-132)
- **End a correction instead of replacing it** (C3), with `ended_at` and `ended_by`. Every reader must then ask for current rows only, including two checks: `crates/postgres_db/src/episode_sync_writes.rs:97`, which decides whether an unlisted episode is deleted, and `crates/postgres_db/src/episode_sync.rs:229`, which decides whether it is merged again.
- **The correction row is the mark that a person fixed the field.** Each corrected field of an anime, episode or character has one current row, holding the field's name and value. No row means the provider's value is used.
- ~~**Each correctable field has a kind, kept in code**, since it is the same for every work. An entity detail, such as the title or source material, does not change. A release schedule field, such as the episode count, status or end date, can change until the work has finished, so its correction can go out of date. Character fields are all entity details.~~ (~~ECHO-208~~)
- ~~**Some single values are left out of the list.** Scores, favorites and the next episode are replaced by every refresh, an episode's number says which episode it is, and AI-only fields never go through the merge. Parts of a map, such as `titles.de`, are left out with the lists.~~ (~~ECHO-208~~)
- **Which value is right is a separate question, left for later.** Providers can differ because they count differently, not because one is wrong. For *Fate/stay night: Unlimited Blade Works*, AniDB and AniList give 13 episodes and five others give 12.
- **A correction to a character field replaces the whole list for that field**, such as all heights.
- **The merge cannot empty a field today**, so it has to learn this before such a correction can work.
- **When a provider changes a corrected release schedule field**, such as the episode count of a work still airing, the correction stays and a reviewer is asked to look. The correction then remembers the provider's value the reviewer saw, so the same value is not flagged again. The merge must also return the provider's value of each corrected field, which it does not do today. The column can be added with the edit features.
- **Undo takes effect right away.** It ends the correction, raises the version and requests a merge. For a field only AI writes, it puts the AI value back, or empties the field when there is none.
- **Bad values are refused twice**, when an edit is sent and again when it is approved, with the same rules as a save. Otherwise one approved value, such as month 13, would block every later save of that anime.
- **A reviewer is warned only when the edited field itself changed.** The suggestion stores the value the member saw. The version is not enough, since it also rises when only a score changes.
- ~~**Field names must match the list exactly**, and the list holds only the smallest parts, such as `aired_dates.aired_to`. Otherwise two corrections could cover one field.~~ (~~ECHO-208~~)
- **Approving an edit closes the other open ones for the same field.** The exception is a character field that holds a list. The others stay open, and the reviewer sees that the list has changed.
- **One suggestion can change several fields**, such as a start and an end date, and is approved or rejected as a whole. The frontend checks that such values agree with each other. The backend checks only what would block a save.
- **When two anime are merged, the losing one's edits go back to review** on the surviving one. Edits of its episodes go to the episode with the same number, and those without a match are closed.
- **A hiatus that only a member's edit gave must not appear among the past ones once the edit is undone.** The save cannot tell it from a provider's hiatus, so how the undo removes it is still open. So is how a past hiatus is edited, since the merge returns only the current one. (ECHO-132)

#### Editing lists

| List | Where the edit is stored | Issue |
| --- | --- | --- |
| Tags, genres, themes and demographics of an anime | One row per word, in one new table for all four | ECHO-219 |
| Synonyms of an anime | One row per synonym, in its own table | ECHO-219 |
| Nicknames, name variations and traits of a character | One row per item | ECHO-222 |

- **Removing a word only disconnects it from that anime.** The word and its links to other anime stay. It is hidden whether providers call it a tag, genre, theme or demographic, until the edit is undone.
- **The table stores the word's key without a link to `tag`**, because the word may exist only as a genre or theme.
- **A word added by a member becomes a tag.** A new word gets the best rank, so no provider replaces its spelling. A word that exists keeps its stored name, or one edit would change it on every anime.
- **Adding a word the anime already has saves nothing.** The member is told where it is listed.
- **Content warnings cannot be edited here**, so removing the tag "Gore" never hides a "Gore" warning. When a provider sends an added word as a content warning, only the warning is shown.
- **Pages never read corrections.** Only a refresh does, on the connection it already uses.
- **The Enrichment Service builds the key of a word a member types**, and the backend calls it for that. It is the one exception to the rule in [[backend_service]] that the backend never calls that service. (ECHO-219)

#### What member edits still need

- **User accounts**, planned for Milestone 5 in [[backend_service]].
- **Calls to send, list and undo edits.** ECHO-132 adds them to the PostgreSQL Service. The public API still needs its own, which has no issue yet.

#### Later

Tag weight and spoiler columns, a table that joins all provider words, a type for each character field, concept pages, other names for words, votes, and members' own fields for works. Most are new tables or empty columns, and joined word tables can keep today's keys, so nothing blocks them. Members' fields for characters use `character_field`.

**Still open: spoiler tags in search.** Whether tags that AniList marks as spoilers stay out of the search text. If so, the mark must be stored before search is filled (ECHO-114), and no issue covers that yet. ECHO-216 only fetches the flags.

---

## Complete DDL

> [!info] PostgreSQL Version Requirement
> Development and CI run **PostgreSQL 19**. `company_xref` returns its company with `INSERT … ON CONFLICT DO SELECT`, which PostgreSQL 19 added, and `uuidv7()`, from 18, is the default ID of `source_material` and `company`. Work, episode and character IDs are assigned by the merge.
>
> **Production uses 19 only if OVHcloud offers it as `STABLE`**, with `pg_trgm` and a UTF-8 locale. This is checked before the pre-production database is created (ECHO-234). If it is not offered, everything moves to PostgreSQL 18 first, and the company write becomes `ON CONFLICT DO NOTHING` followed by a `SELECT` (ECHO-277). Until the check has run, new migrations and queries use no syntax that only 19 has. See [[platform_infrastructure|§11.2]].

### Lookup Tables

> **Linear:** ECHO-93

~~Each lookup is seeded from its enum in `libs/common/src/common/models/anime.py`, and CI checks that the two match (see [[echora_contracts]]).~~

```sql
-- Enums of the canonical models
CREATE TABLE anime_type (value text PRIMARY KEY);
INSERT INTO anime_type VALUES
  ('CM'), ('MOVIE'), ('MUSIC'), ('ONA'), ('OTHER'), ('OVA'), ('PV'),
  ('SPECIAL'), ('TV'), ('TV SHORT'), ('TV SPECIAL'), ('UNKNOWN');

CREATE TABLE anime_status (value text PRIMARY KEY);
INSERT INTO anime_status VALUES
  ('CANCELLED'), ('FINISHED'), ('ONGOING'), ('UNKNOWN'), ('UPCOMING');

CREATE TABLE anime_rating (value text PRIMARY KEY);
INSERT INTO anime_rating VALUES
  ('G - All Ages'), ('PG - Children'), ('PG-13 - Teens 13 or older'),
  ('R - 17+ (violence & profanity)'), ('R+ - Mild Nudity'), ('Rx - Hentai'), ('UNKNOWN');

CREATE TABLE anime_season (value text PRIMARY KEY);
INSERT INTO anime_season VALUES ('SPRING'), ('SUMMER'), ('FALL'), ('WINTER');

-- Shared by anime.source_material and source_material.type
CREATE TABLE source_material_type (value text PRIMARY KEY);
INSERT INTO source_material_type VALUES
  ('BOOK'), ('CARD GAME'), ('DOUJINSHI'), ('4-KOMA'), ('GAME'), ('LIGHT NOVEL'),
  ('MANGA'), ('MANHUA'), ('MANHWA'), ('MIXED MEDIA'), ('MUSIC'), ('NOVEL'),
  ('ONE SHOT'), ('ORIGINAL'), ('OTHER'), ('PICTURE BOOK'), ('RADIO'), ('UNKNOWN'),
  ('VISUAL NOVEL'), ('WEB MANGA'), ('WEB NOVEL'), ('WEBTOON'), ('FAIRY TALE'),
  ('SHORT STORY'), ('COMIC'), ('LIVE ACTION'), ('ILLUSTRATION'), ('WESTERN MEDIA');

-- rank orders the roles from strongest to weakest, so a character listed twice for one work
-- or source material shows its strongest role. (ECHO-104)
CREATE TABLE character_role (
  value  text PRIMARY KEY,
  rank   smallint NOT NULL UNIQUE CHECK (rank > 0)
);
INSERT INTO character_role (value, rank) VALUES
  ('MAIN', 1), ('SUPPORTING', 2), ('BACKGROUND', 3), ('UNKNOWN', 4);

CREATE TABLE company_role (value text PRIMARY KEY);
INSERT INTO company_role VALUES ('STUDIO'), ('PRODUCER'), ('LICENSOR'), ('UNKNOWN');

-- Values use underscores, exactly as AnimeRelationType defines them
CREATE TABLE anime_relation_type (value text PRIMARY KEY);
INSERT INTO anime_relation_type VALUES
  ('ADAPTATION'), ('ALTERNATIVE_VERSION'), ('ALTERNATIVE_SETTING'), ('CHARACTER'),
  ('CROSSOVER'), ('FULL_STORY'), ('OTHER'), ('PARENT_STORY'), ('PREQUEL'),
  ('SAME_FRANCHISE'), ('SAME_SETTING'), ('SEQUEL'), ('SIDE_STORY'), ('SPIN_OFF'), ('SUMMARY');

CREATE TABLE source_material_relation_type (value text PRIMARY KEY);
INSERT INTO source_material_relation_type VALUES
  ('ADAPTATION'), ('SOURCE'), ('ALTERNATIVE'), ('SPIN_OFF'), ('CHARACTER'),
  ('SEQUEL'), ('PREQUEL'), ('PARENT_STORY'), ('SIDE_STORY'), ('OTHER');

CREATE TABLE entity_type (value text PRIMARY KEY);  -- (ECHO-133)
INSERT INTO entity_type VALUES ('anime'), ('character'), ('episode');

-- Values of the storage design
CREATE TABLE provider (value text PRIMARY KEY);
INSERT INTO provider VALUES
  ('mal'), ('anilist'), ('kitsu'), ('anidb'), ('anime_planet'), ('anisearch'),
  ('animeschedule'), ('syoboi'),
  ('ann'), ('livechart'), ('simkl'),   -- from the seed's links; fetched once their fetchers exist
  ('animecountdown');                   -- link only, never fetched

CREATE TABLE anime_image_type (value text PRIMARY KEY);
INSERT INTO anime_image_type VALUES ('cover'), ('poster'), ('banner');

-- What became of an attempt to copy an image to our own storage (ECHO-248)
CREATE TABLE mirrored_image_status (value text PRIMARY KEY);
INSERT INTO mirrored_image_status VALUES ('mirrored'), ('failed_permanent');

CREATE TABLE approval_kind (value text PRIMARY KEY);
INSERT INTO approval_kind VALUES ('review_case'), ('risky_change'), ('suggested_edit'), ('dead_page'),
  ('character_match'),  -- an uncertain cross-provider character match, or two stored characters that are one
  ('link_check'),  -- franchise links the link check found worth a look
  ('source_material_match'), ('company_match'),  -- two stored rows that are one (ECHO-134)
  ('ai_draft'),  -- an AI value held for review, refused or picked by the review policy (ECHO-160)
  ('proposed_atmosphere'), ('proposed_mood');  -- a group of proposed feel terms, as one new feel term (ECHO-160)

CREATE TABLE approval_status (value text PRIMARY KEY);
INSERT INTO approval_status VALUES ('open'), ('approved'), ('rejected');

-- Who made or decided a change. An operator decides a review before accounts exist. (ECHO-132)
CREATE TABLE actor_kind (value text PRIMARY KEY);
INSERT INTO actor_kind VALUES ('user'), ('operator'), ('system');

CREATE TABLE graph_node_type (value text PRIMARY KEY);
INSERT INTO graph_node_type VALUES
  ('anime'), ('character'), ('source_material'), ('company'), ('person');

-- Every edge graph_edge may hold: an edge type with the node types it joins, one row per
-- direction (~~ECHO-192~~). Work relations join two works and take their reverse type from
-- the inversion map; a company's role is the edge type both ways. Shapes for people are
-- added with the people tables.
CREATE TABLE graph_edge_shape (
  edge_type       text NOT NULL,
  from_node_type  text NOT NULL REFERENCES graph_node_type(value),
  to_node_type    text NOT NULL REFERENCES graph_node_type(value),
  PRIMARY KEY (edge_type, from_node_type, to_node_type)
);
INSERT INTO graph_edge_shape VALUES
  ('ADAPTATION', 'anime', 'anime'), ('ALTERNATIVE_SETTING', 'anime', 'anime'),
  ('ALTERNATIVE_VERSION', 'anime', 'anime'), ('CHARACTER', 'anime', 'anime'),
  ('CROSSOVER', 'anime', 'anime'), ('FULL_STORY', 'anime', 'anime'), ('OTHER', 'anime', 'anime'),
  ('PARENT_STORY', 'anime', 'anime'), ('PREQUEL', 'anime', 'anime'),
  ('SAME_FRANCHISE', 'anime', 'anime'), ('SAME_SETTING', 'anime', 'anime'),
  ('SEQUEL', 'anime', 'anime'), ('SIDE_STORY', 'anime', 'anime'), ('SPIN_OFF', 'anime', 'anime'),
  ('SUMMARY', 'anime', 'anime'),
  ('FEATURES', 'anime', 'character'), ('APPEARS_IN', 'character', 'anime'),
  ('STUDIO', 'anime', 'company'), ('STUDIO', 'company', 'anime'),
  ('PRODUCER', 'anime', 'company'), ('PRODUCER', 'company', 'anime'),
  ('LICENSOR', 'anime', 'company'), ('LICENSOR', 'company', 'anime'),
  ('UNKNOWN', 'anime', 'company'), ('UNKNOWN', 'company', 'anime'),
  ('ADAPTED_FROM', 'anime', 'source_material'), ('WAS_ADAPTED_TO', 'source_material', 'anime');

-- Genres, tags, demographics, content warnings and traits: one row per word, keyed by
-- the key every spelling shares, with the word's label and the rank it came from. A
-- save adds a word the first time it appears and relabels it only with a lower-ranked
-- spelling. (ECHO-191)
CREATE TABLE genre (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE tag (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE demographic (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE content_warning (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE trait (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

-- The feel terms of atmosphere and mood. Unlike the names above, a row is never added by a save.
-- Terms come from an approved proposed_atmosphere or proposed_mood item, or from the exported list. (ECHO-159)
CREATE TABLE atmosphere (name text PRIMARY KEY);
CREATE TABLE mood (name text PRIMARY KEY);

-- Which feel a proposed term is for (ECHO-159)
CREATE TABLE feel_type (value text PRIMARY KEY);
INSERT INTO feel_type VALUES ('atmosphere'), ('mood');

-- Language and country codes. The model has already standardized every code
-- (LanguageCode, CountryCode), so a column only checks the code's shape; a display name
-- in any language is read from the code, never stored. NOT NULL belongs on each column,
-- not on the domain. (ECHO-191)
--
-- A BCP 47 tag in canonical form (RFC 5646 sections 2.1 and 4.5): a language, then an
-- optional script, region, variants, extensions and private use, in canonical case and
-- without extended language subtags, or a private-use tag alone.
-- e.g. 'ja', 'zh-Hant', 'pt-BR', 'es-419', 'ja-Latn'; 'und' when unknown
CREATE DOMAIN language_code AS text CHECK (
  VALUE ~ '^(?:[a-z]{2,3}(?:-[A-Z][a-z]{3})?(?:-(?:[A-Z]{2}|[0-9]{3}))?(?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*(?:-[0-9a-wy-z](?:-[a-z0-9]{2,8})+)*(?:-x(?:-[a-z0-9]{1,8})+)?|x(?:-[a-z0-9]{1,8})+)$'
);

-- ISO 3166-1 alpha-2, e.g. 'JP'
CREATE DOMAIN country_code AS text CHECK (VALUE ~ '^[A-Z]{2}$');
```

---

### Works

```sql
CREATE TABLE anime (  -- (ECHO-98)
  id                  uuid PRIMARY KEY,                 -- UUIDv7, assigned when the work is first created
  title               text,                             -- set by the first merge; see merged_at
  title_english       text,
  title_japanese      text,
  type                text REFERENCES anime_type(value),    -- set by the first merge
  status              text REFERENCES anime_status(value),  -- set by the first merge
  rating              text NOT NULL DEFAULT 'UNKNOWN' REFERENCES anime_rating(value),
  season              text REFERENCES anime_season(value),
  source_material     text REFERENCES source_material_type(value),
  year                smallint CHECK (year >= 1900),
  month               smallint CHECK (month BETWEEN 1 AND 12),  -- premiere month from AnimeSchedule
  episode_count       int NOT NULL DEFAULT 0 CHECK (episode_count >= 0),  -- the providers' total
  duration_seconds    int CHECK (duration_seconds >= 0),
  is_nsfw             boolean,
  country_of_origin   country_code,  -- ISO 3166-1 alpha-2 (ECHO-191)
  synopsis            text,                             -- from a correction or an AI value only
  plot                text,                             -- from a correction or an AI value only (ECHO-159)
  setting             text,                             -- from a correction or an AI value only (ECHO-159)
  spoilers            text,                             -- from a correction or an AI value only, once the work has finished (ECHO-159)
  aired_from          timestamptz,
  aired_to            timestamptz,
  score_weighted      numeric(4,2) CHECK (score_weighted BETWEEN 0 AND 10),
  score_mean          numeric(4,2) CHECK (score_mean BETWEEN 0 AND 10),
  score_median        numeric(4,2) CHECK (score_median BETWEEN 0 AND 10),
  popularity_members  int,                              -- the highest member count any provider reports, in practice MAL's; NULL when none does (ECHO-237)
  total_scored_by     int,                              -- the providers' scorer counts added up (ECHO-237)
  version             bigint NOT NULL DEFAULT 1,        -- increased by every change to the work or its merge inputs; sent in events
  merged_record_hash  text,                             -- format-prefixed canonical hash (e.g. "1:<hash>") of the last saved merge; an unchanged merge is not saved
  merge_version       int,                              -- version of the mapping and merge code of the last merge
  merge_requested_at  timestamptz,                      -- a change in the database needs a merge; cleared by the next save
  merged_at           timestamptz,                      -- first merge; NULL while the work exists only as page links
  refreshed_at        timestamptz,                      -- last refresh attempt, finished or failed (RecordRefresh); refresh_failures > 0 marks a failed attempt
  next_refresh_at     timestamptz,                      -- when the work is due again; NULL means due now
  refresh_failures    int NOT NULL DEFAULT 0 CHECK (refresh_failures >= 0),  -- failures since the last success
  refreshed_version   bigint,                           -- the version the last refresh loaded (RecordRefresh)
  deleted_at          timestamptz,                      -- set when the work is removed, e.g. merged into another
  merged_into_anime_id uuid REFERENCES anime(id),       -- the work it was merged into, so its pages and links can redirect
  created_at          timestamptz NOT NULL DEFAULT now(),
  updated_at          timestamptz NOT NULL DEFAULT now(),  -- set by the save that changes the row
  CHECK (merged_at IS NULL OR (title IS NOT NULL AND type IS NOT NULL AND status IS NOT NULL)),
  CHECK (merged_at IS NULL OR is_nsfw IS NOT NULL)      -- every visible work is known to be adult or not (ECHO-237)
);

-- The daily sweep pages through active works in this order. A work due now (NULL) sorts
-- first as '-infinity', so the sort key has no NULL and keyset paging works on every page.
-- Works whose merge the database requested; few at a time, so a partial index finds them
CREATE INDEX anime_merge_requested_idx ON anime(merge_requested_at) WHERE merge_requested_at IS NOT NULL;  -- (ECHO-98)
-- Foreign keys are not indexed by PostgreSQL; this one serves redirects and the FK check
CREATE INDEX anime_merged_into_idx ON anime(merged_into_anime_id) WHERE merged_into_anime_id IS NOT NULL;  -- (ECHO-98)
-- Works by country, for the browse filter on country of origin (ECHO-191)
CREATE INDEX anime_country_of_origin_idx ON anime(country_of_origin) WHERE country_of_origin IS NOT NULL;  -- (ECHO-133)

CREATE INDEX anime_refresh_order_idx  -- (ECHO-98)
  ON anime((coalesce(next_refresh_at, '-infinity'::timestamptz)), id)
  WHERE deleted_at IS NULL;

-- Every read for consumers and the backend goes through this view, never the table, so a
-- forgotten filter cannot show a deleted work or one that exists only as page links.
-- Loads for merging and the due queries read the table, since they need unmerged works.
CREATE VIEW anime_visible AS  -- (ECHO-98)
  SELECT * FROM anime WHERE merged_at IS NOT NULL AND deleted_at IS NULL;

-- One index per order the browse page offers, over the rows anime_visible shows. A missing value
-- is replaced by one that sorts last, so the sort key has no NULL and keyset paging works on
-- every page. A query's ORDER BY uses exactly the index's expression. (ECHO-244)
CREATE INDEX anime_browse_popularity_idx
  ON anime((coalesce(popularity_members, -1)) DESC, id DESC)
  WHERE merged_at IS NOT NULL AND deleted_at IS NULL;
CREATE INDEX anime_browse_score_idx  -- also Hidden Gems, which adds limits on score, votes and members
  ON anime((coalesce(score_weighted, -1.0)) DESC, id DESC)
  WHERE merged_at IS NOT NULL AND deleted_at IS NULL;
CREATE INDEX anime_browse_newest_idx
  ON anime((coalesce(aired_from, '-infinity'::timestamptz)) DESC, id DESC)
  WHERE merged_at IS NOT NULL AND deleted_at IS NULL;
CREATE INDEX anime_browse_upcoming_idx
  ON anime((coalesce(aired_from, 'infinity'::timestamptz)) ASC, id ASC)
  WHERE merged_at IS NOT NULL AND deleted_at IS NULL;

-- Every name a visible work can be found by while typing: its main, English and Japanese titles,
-- its other titles and its synonyms. See "Finding a work while typing" below. (ECHO-284)
CREATE TABLE anime_search_name (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  name      text NOT NULL,
  is_nsfw   boolean NOT NULL                    -- copied from the work, so a search reads one table
);

CREATE EXTENSION pg_trgm;

-- One or two characters: names that start with them
CREATE INDEX anime_search_name_prefix_idx
  ON anime_search_name(lower(name) text_pattern_ops) WHERE NOT is_nsfw;
-- Three or more: text inside a name, and small typos. fastupdate is off, so no search pays for
-- index entries left pending by earlier saves.
CREATE INDEX anime_search_name_trigram_idx
  ON anime_search_name USING gin (lower(name) gin_trgm_ops) WITH (fastupdate = off) WHERE NOT is_nsfw;

CREATE TABLE anime_title (  -- (ECHO-100) (ECHO-133)
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  language  language_code NOT NULL,  -- BCP 47 code, e.g. 'de', 'zh-Hant' (ECHO-191)
  title     text NOT NULL,
  PRIMARY KEY (anime_id, language)
);

CREATE TABLE anime_synonym (  -- (ECHO-100)
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  synonym   text NOT NULL,
  PRIMARY KEY (anime_id, synonym)
);

CREATE TABLE anime_genre (  -- (ECHO-100) (ECHO-191)
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  genre_key  text NOT NULL REFERENCES genre(key),
  PRIMARY KEY (anime_id, genre_key)
);

-- Works by genre
CREATE INDEX anime_genre_genre_key_idx ON anime_genre(genre_key, anime_id);  -- (ECHO-191)

-- Anime.atmosphere and Anime.mood, feel terms (ECHO-159)
CREATE TABLE anime_atmosphere (
  anime_id    uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  atmosphere  text NOT NULL REFERENCES atmosphere(name),
  PRIMARY KEY (anime_id, atmosphere)
);

CREATE TABLE anime_mood (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  mood      text NOT NULL REFERENCES mood(name),
  PRIMARY KEY (anime_id, mood)
);

-- Works by atmosphere or mood, for filters
CREATE INDEX anime_atmosphere_atmosphere_idx ON anime_atmosphere(atmosphere, anime_id);  -- (ECHO-159)
CREATE INDEX anime_mood_mood_idx ON anime_mood(mood, anime_id);  -- (ECHO-159)

-- A term a run proposed for a work's atmosphere or mood, normalized, waiting for the feel pass, a script run by hand.
-- Deleted once the pass matches it to a feel term or skips it as a rejected idea, or its group is approved or rejected. (ECHO-159)
CREATE TABLE anime_feel_proposal (
  anime_id       uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  feel_type      text NOT NULL REFERENCES feel_type(value),
  proposed_term  text NOT NULL,
  proposed_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (anime_id, feel_type, proposed_term)
);

-- The works that proposed a term, when its group joins the list
CREATE INDEX anime_feel_proposal_proposed_term_idx ON anime_feel_proposal(feel_type, proposed_term);  -- (ECHO-159)

-- Which approval item a proposed term went to review in, so the feel pass skips it while the item is
-- open and skips close matches to it once rejected. (ECHO-159)
CREATE TABLE feel_proposed_term_review (
  feel_type            text NOT NULL REFERENCES feel_type(value),
  proposed_term        text NOT NULL,
  approval_request_id  bigint NOT NULL REFERENCES approval_request(id) ON DELETE CASCADE,
  PRIMARY KEY (feel_type, proposed_term)
);

CREATE INDEX feel_proposed_term_review_approval_idx
  ON feel_proposed_term_review(approval_request_id);  -- (ECHO-159)

CREATE TABLE anime_tag (  -- (ECHO-100) (ECHO-191)
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  tag_key   text NOT NULL REFERENCES tag(key),
  PRIMARY KEY (anime_id, tag_key)
);

-- Works by tag
CREATE INDEX anime_tag_tag_key_idx ON anime_tag(tag_key, anime_id);  -- (ECHO-191)

CREATE TABLE anime_demographic (  -- (ECHO-100) (ECHO-191)
  anime_id         uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  demographic_key  text NOT NULL REFERENCES demographic(key),
  PRIMARY KEY (anime_id, demographic_key)
);

-- Works by demographic
CREATE INDEX anime_demographic_demographic_key_idx ON anime_demographic(demographic_key, anime_id);  -- (ECHO-191)

CREATE TABLE anime_content_warning (  -- (ECHO-100) (ECHO-191)
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  content_warning_key  text NOT NULL REFERENCES content_warning(key),
  PRIMARY KEY (anime_id, content_warning_key)
);

-- Works by content warning
CREATE INDEX anime_content_warning_content_warning_key_idx ON anime_content_warning(content_warning_key, anime_id);  -- (ECHO-191)

-- One row per theme, shared by every work that has it, like genre. Every spelling shares the key,
-- and the name is replaced only by a spelling with a lower rank. A description is kept when a
-- later save has none. (~~ECHO-225~~)
CREATE TABLE theme (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),              -- ThemeEntry.name
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0),
  description    text                          -- ThemeEntry.description; describes the theme, not the work
);

CREATE TABLE anime_theme (  -- (ECHO-100) (ECHO-133) (~~ECHO-225~~)
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  theme_key  text NOT NULL REFERENCES theme(key),
  CONSTRAINT anime_theme_pkey PRIMARY KEY (anime_id, theme_key)
);

CREATE INDEX anime_theme_theme_key_idx ON anime_theme(theme_key, anime_id);  -- (~~ECHO-225~~)

-- Which list of a work a song belongs to: Anime.opening_themes or Anime.ending_themes (~~ECHO-190~~)
CREATE TABLE theme_song_kind (value text PRIMARY KEY);
INSERT INTO theme_song_kind VALUES ('opening'), ('ending');

-- Anime.opening_themes and Anime.ending_themes, one row per song (~~ECHO-190~~). A song is its title
-- and artist within its list, since the merge sorts each list by them and a list index would
-- shift every later song when one is added. The merge joins one song's entries into one, and a
-- save refuses a song listed twice. Its episode ranges are one int4multirange, which keeps them
-- sorted and apart: 1–12 is stored as [1,13), and a song still in use as [25,). The merge joins
-- ranges that touch, so the stored ranges read back as the merged record lists them.
CREATE TABLE anime_theme_song (
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  song_kind  text NOT NULL REFERENCES theme_song_kind(value),
  title      text NOT NULL,
  artist     text,
  episodes   int4multirange NOT NULL DEFAULT '{}',
  CONSTRAINT anime_theme_song_key UNIQUE NULLS NOT DISTINCT (anime_id, song_kind, title, artist),
  CHECK (isempty(episodes) OR (NOT lower_inf(episodes) AND lower(episodes) >= 0))
);

-- One row per trailer video, shared by every work that lists it (ECHO-133)
CREATE TABLE trailer (
  source            text PRIMARY KEY,          -- TrailerEntry.source, the video URL
  title             text,
  thumbnail_source  text                       -- TrailerEntry.thumbnail_source
);

CREATE TABLE anime_trailer (  -- (ECHO-101) (ECHO-133)
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  source    text NOT NULL REFERENCES trailer(source),
  PRIMARY KEY (anime_id, source)
);

CREATE INDEX anime_trailer_source_idx ON anime_trailer(source, anime_id);  -- (ECHO-133)

-- One row per external URL: links and streaming pages alike. Its platform and
-- language describe the URL, whichever work lists it. (ECHO-133)
CREATE TABLE external_source (
  source    text PRIMARY KEY,
  platform  text NOT NULL,                     -- canonical platform name from the host
  language  language_code                      -- language of the linked page, when known (ECHO-191)
);

-- Anime.external_sources (ECHO-101) (ECHO-133)
CREATE TABLE anime_external_source (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  source    text NOT NULL REFERENCES external_source(source),
  label     text,                              -- the provider's own name for the link, per work
  PRIMARY KEY (anime_id, source)
);

-- Works sharing a link, such as an official site or wiki page
CREATE INDEX anime_external_source_source_idx ON anime_external_source(source, anime_id);  -- (ECHO-133)

-- Anime.streaming_sources (ECHO-101) (ECHO-133)
CREATE TABLE anime_streaming_source (
  id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  source               text NOT NULL REFERENCES external_source(source),  -- platform is read from there
  region               text,
  is_free              boolean,
  is_premium_required  boolean,
  has_dub              boolean,
  CONSTRAINT anime_streaming_source_region_key UNIQUE NULLS NOT DISTINCT (anime_id, source, region)
);

CREATE INDEX anime_streaming_source_source_idx ON anime_streaming_source(source);  -- (ECHO-133)

-- StreamingEntry.subtitle_languages (ECHO-101) (ECHO-133)
-- Constraints are named, since the generated names pass PostgreSQL's 63-byte limit
CREATE TABLE anime_streaming_source_subtitle_language (
  streaming_source_id  bigint CONSTRAINT anime_streaming_subtitle_source_not_null NOT NULL,
  language             language_code NOT NULL,  -- (ECHO-191)
  CONSTRAINT anime_streaming_subtitle_pkey PRIMARY KEY (streaming_source_id, language),
  CONSTRAINT anime_streaming_subtitle_source_fkey FOREIGN KEY (streaming_source_id)
    REFERENCES anime_streaming_source(id) ON DELETE CASCADE
);

-- position orders the images of one type, the best provider's first, counted from 1. (~~ECHO-225~~)
CREATE TABLE anime_image (  -- (ECHO-100)
  anime_id    uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  image_type  text NOT NULL REFERENCES anime_image_type(value),
  source      text NOT NULL,
  position    smallint NOT NULL CHECK (position > 0),
  PRIMARY KEY (anime_id, image_type, source)
);

-- Our own copy of a provider's image, one row per image URL. A download that failed for good is
-- recorded too, so the next image is tried instead. A failure that may pass is not recorded, so
-- the next refresh tries again. (ECHO-248)
CREATE TABLE mirrored_image (
  source_url   text PRIMARY KEY,                -- the provider's URL, as in anime_image.source
  sha256       text,                            -- set when mirrored, empty when it failed
  ext          text,
  byte_size    bigint,
  width        int,
  height       int,
  status       text NOT NULL REFERENCES mirrored_image_status(value),
  mirrored_at  timestamptz NOT NULL
);

-- Statistics as each provider reports them
CREATE TABLE anime_statistics (  -- (ECHO-101)
  anime_id    uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  provider    text NOT NULL REFERENCES provider(value),
  score       numeric(4,2) CHECK (score BETWEEN 0 AND 10),
  scored_by   int CHECK (scored_by >= 0),
  members     int CHECK (members >= 0),
  favorites   int CHECK (favorites >= 0),
  rank        int CHECK (rank > 0),
  popularity  int CHECK (popularity > 0),
  PRIMARY KEY (anime_id, provider)
);

-- How those numbers moved over time, one row per fetch that changed them. Keyed by the provider's
-- page, so the history stays with the page when it moves to another work. (~~ECHO-226~~)
CREATE TABLE provider_page_statistics_history (
  provider     text NOT NULL,
  entity_type  text NOT NULL,
  address      text NOT NULL,
  fetched_at   timestamptz NOT NULL,            -- the page's fetch time, from provider_page
  score        numeric(4,2),
  scored_by    int,
  members      int,
  favorites    int,
  rank         int,
  popularity   int,
  PRIMARY KEY (provider, entity_type, address, fetched_at)
);

-- How a work's own scores moved over time, one row per save that changed them. (~~ECHO-226~~)
CREATE TABLE anime_score_history (
  anime_id        uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  recorded_at     timestamptz NOT NULL,         -- the save's time, as in anime.updated_at
  score_weighted  numeric(4,2),
  score_mean      numeric(4,2),
  score_median    numeric(4,2),
  PRIMARY KEY (anime_id, recorded_at)
);

-- Statistics.contextual_ranks (ECHO-101) (ECHO-133). A provider can give one context for a
-- year and again for a season of it, such as AniList's "highest rated" for 2011 and for
-- Fall 2011, so a ranking is the context with its format, year and season. Any of those three
-- can be absent, which a primary key cannot hold, so the key is a unique constraint with
-- NULLS NOT DISTINCT. A save refuses two rankings that share all four. (~~ECHO-189~~)
CREATE TABLE anime_statistics_contextual_rank (
  anime_id     uuid NOT NULL,
  provider     text NOT NULL,
  context      text NOT NULL,                  -- e.g. 'highest rated', 'most popular all time'
  rank         int NOT NULL CHECK (rank > 0),
  is_all_time  boolean,
  format       text,
  season       text REFERENCES anime_season(value),
  year         smallint CHECK (year >= 1900),
  CONSTRAINT anime_statistics_contextual_rank_ranking_key
    UNIQUE NULLS NOT DISTINCT (anime_id, provider, context, format, year, season),
  FOREIGN KEY (anime_id, provider)
    REFERENCES anime_statistics(anime_id, provider) ON DELETE CASCADE
);

-- Weekly slot and premiere dates
CREATE TABLE anime_broadcast (  -- (ECHO-101)
  anime_id         uuid PRIMARY KEY REFERENCES anime(id) ON DELETE CASCADE,
  weekday          smallint CHECK (weekday BETWEEN 1 AND 7),  -- ISO weekday of the JP slot
  timezone         text,                                      -- IANA zone, e.g. 'Asia/Tokyo'
  jp_time          time,
  sub_time         time,
  dub_time         time,
  sub_delay_days   int,
  dub_delay_days   int,
  premiere_jp      timestamptz,
  premiere_sub     timestamptz,
  premiere_dub     timestamptz,
  next_episode_at      timestamptz,                            -- NULL when not airing
  next_episode_number  int CHECK (next_episode_number >= 0)    -- the episode airing at next_episode_at
);

-- ~~Episode tracking finds works whose next episode airs soon~~
CREATE INDEX anime_broadcast_next_episode_idx  -- ~~(ECHO-108)~~
  ON anime_broadcast(next_episode_at)
  WHERE next_episode_at IS NOT NULL;

-- ~~One row per hiatus of a work, told apart by its start date. The save updates the current row when
-- the provider changes its reason or end date, and ends it when the provider removes the hiatus or
-- sends another start date. A hiatus that comes back is current again on its old row. A failed fetch
-- ends nothing, since the merge reads the stored page.~~ (~~ECHO-224~~)
CREATE TABLE anime_hiatus (  -- ~~(ECHO-101)~~
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  anime_id      uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  reason        text,
  hiatus_from   date,
  hiatus_until  date,                          -- the end date the provider gave, NULL when it gave none
  recorded_at   timestamptz NOT NULL DEFAULT now(),
  ended_at      timestamptz,                   -- when a save ended it, NULL while it is the current hiatus
  CONSTRAINT anime_hiatus_start_key UNIQUE NULLS NOT DISTINCT (anime_id, hiatus_from)
);

-- One current hiatus per work
CREATE UNIQUE INDEX anime_hiatus_current_key ON anime_hiatus(anime_id) WHERE ended_at IS NULL;  -- ~~(ECHO-224)~~
```

`GetAnime` returns the current hiatus in `anime.hiatus` and the past ones in `past_hiatuses`, newest first. A past hiatus with no `hiatus_until` has an unknown end date. A hiatus that was ended before its start date never happened, so it is left out. (~~ECHO-224~~)

**Finding a work while typing.** `anime_search_name` lets PostgreSQL answer each keystroke from one index instead of joining three tables. (ECHO-284)

- The save writes it in the same transaction as the work's titles, as it does `graph_edge`. A work gets its rows with its first merge and loses them when it is deleted, so the table holds visible works only.
- Company names need no such table. `company.name` gets the same two kinds of index.
- Trigrams of Japanese text need a UTF-8 locale, checked with `SHOW lc_ctype`. A Japanese search of two characters, such as `進撃`, finds only names that start with it, since `pg_bigm` is not available on OVHcloud.
- **Open points:** (ECHO-284)
  - The table's key. Without one, 10,469 of 256,112 names repeat a name of the same work. Without an index on `anime_id`, deleting one work's names takes 7.8 ms against 0.02 ms.
  - How a search that includes adult works is indexed, since both indexes above leave them out. Such a search takes 2.8 ms against 0.09 ms.
  - Whether popularity is stored beside each name. A search of one or two common letters matches many names, and sorting them by popularity has not been timed.

**Popularity.** The merge computes both numbers and every save stores them. `popularity_members` stays empty when no provider reports members. The number of scorers never replaces it, so the column never mixes two units. (ECHO-230, ECHO-237)

**Browse order.** Hidden Gems has no column of its own. Its limits on score, votes and members are settings, so they can change without rewriting any row. When a work was added to the catalogue is never offered as an order. (ECHO-244)

**Mirrored images.** `RecordMirroredImage` writes the row. When an image is first mirrored, or its content changed, the same transaction raises the version of every work that uses it and writes `anime.updated`. Reads take a work's images by `image_type` and `position`, skip failed ones, and return the hash, extension and size, never the provider's URL. A work without a mirrored image returns none. The copying itself is in [[update_service|Update Service]]. (ECHO-248)

- **Open point:** finding every work that uses an image. `anime_image` has no index that starts with `source`, so each recorded image reads the whole table, 8.1 ms with 144,404 rows against 0.01 ms with an index. (ECHO-248)
- **Later:** check whether the character and episode image tables need the same index once their images are copied.

**Statistics history.** (~~ECHO-226~~)

- `SaveAnime` compares a provider's new numbers with the stored `anime_statistics` row before updating it, and adds a history row only when one of the six changed. It never reads the history table.
- Merging the same fetch again adds nothing, through `ON CONFLICT DO NOTHING`. When newer merge code reads other numbers from the same fetch, the first row stays.
- When a provider's numbers all disappear, a row with every number empty records it. A dead page or one never fetched adds no row.
- A page that moves to another work can add one repeated row, which charts skip. A page the provider renamed takes its history to the new address. Where both addresses have a row for one fetch time, the new address keeps its own.
- `anime_score_history` does the same for the work's own three scores. The update of the work's row compares them with the stored ones, and a save that changes one adds a row. The first merge adds one only when the work has a score.
- A week without a fetch stays a gap. No value is estimated.
- Recording starts before the full seed load, since lost numbers cannot be recovered. The table is split by year on `fetched_at` once it reaches about 20 million rows, not before. The split copies no rows. The existing table gets a checked constraint on `fetched_at` and is attached as the first partition, which took under 0.2 s for 3 million rows without other indexes.
- **Later:** a chart reads one page's rows through the primary key. Adding the numbers to that index with `INCLUDE` would read fewer blocks, at the price of a larger index.

---

### Relations, Source Material and Companies

```sql
-- Anime.related_anime as each provider's page states it: one row per provider, relation type
-- and target page. The target work is found by joining that page to anime_source, so nothing
-- here changes when the page moves. graph_edge holds the one type picked for each pair of works.
-- Read too for how many providers stand behind a relation and whether they agree on its type.
-- (ECHO-102) (ECHO-133) (~~ECHO-187~~)
CREATE TABLE anime_related_anime (
  from_anime_id     uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  provider          text NOT NULL REFERENCES provider(value),   -- whose page states the relation
  relation_type     text NOT NULL REFERENCES anime_relation_type(value),  -- the type that provider gives
  to_page_provider  text NOT NULL,
  to_page_address   text NOT NULL,
  PRIMARY KEY (from_anime_id, provider, relation_type, to_page_provider, to_page_address)
);

-- The primary key serves lookups by from_anime_id; this one finds the relations
-- pointing at a page, for the join and for recomputing a moved page's pairs (ECHO-133)
CREATE INDEX anime_related_anime_target_page_idx
  ON anime_related_anime(to_page_provider, to_page_address);

CREATE TABLE source_material (  -- (ECHO-102)
  id              uuid PRIMARY KEY DEFAULT uuidv7(),
  title           text NOT NULL,
  title_english   text,
  title_japanese  text,
  type            text NOT NULL REFERENCES source_material_type(value),
  status          text REFERENCES anime_status(value),   -- publication status
  score           numeric(4,2) CHECK (score BETWEEN 0 AND 10),
  chapters        int CHECK (chapters >= 0),
  volumes         int CHECK (volumes >= 0),
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE source_material_xref (  -- (ECHO-102)
  provider            text NOT NULL REFERENCES provider(value),
  external_id         text NOT NULL,
  source_material_id  uuid REFERENCES source_material(id) ON DELETE CASCADE,  -- NULL until a work's save relates the page (ECHO-108)
  source              text NOT NULL,
  title               text,  -- the title the page's provider gives, from a character's mangaography (ECHO-108)
  PRIMARY KEY (provider, external_id),
  UNIQUE (source_material_id, provider)
);

CREATE TABLE source_material_image (  -- (ECHO-102)
  source_material_id  uuid NOT NULL REFERENCES source_material(id) ON DELETE CASCADE,
  source              text NOT NULL,
  PRIMARY KEY (source_material_id, source)
);

-- Anime.related_source_material (ECHO-102) (ECHO-133)
CREATE TABLE anime_related_source_material (
  anime_id            uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  source_material_id  uuid NOT NULL REFERENCES source_material(id) ON DELETE CASCADE,
  relation_type       text NOT NULL REFERENCES source_material_relation_type(value),
  PRIMARY KEY (anime_id, source_material_id, relation_type)
);

CREATE INDEX anime_related_source_material_work_idx  -- (ECHO-102) (ECHO-133)
  ON anime_related_source_material(source_material_id);

CREATE TABLE company (  -- (ECHO-102)
  id           uuid PRIMARY KEY DEFAULT uuidv7(),
  name         text NOT NULL,
  description  text
);

CREATE TABLE company_xref (  -- (ECHO-102)
  provider    text NOT NULL REFERENCES provider(value),
  source      text NOT NULL,                   -- canonical company page URL
  company_id  uuid NOT NULL REFERENCES company(id) ON DELETE CASCADE,
  PRIMARY KEY (provider, source),
  UNIQUE (company_id, provider)
);

-- One row per role: a company can hold two roles on one work
CREATE TABLE anime_company (  -- (ECHO-102)
  anime_id    uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  company_id  uuid NOT NULL REFERENCES company(id) ON DELETE RESTRICT,
  role        text NOT NULL REFERENCES company_role(value),
  PRIMARY KEY (anime_id, company_id, role)
);

CREATE INDEX anime_company_company_idx ON anime_company(company_id);  -- (ECHO-102)

-- Read-optimized projection of the junction tables for graph traversal, holding both
-- directions of every edge. The PostgreSQL Service writes it in the same transaction as
-- the junction rows; for anime relations it recomputes each pair from both works' rows.
-- A reverse edge from a company has the company's role as its type, the same as the
-- forward edge, so two roles of one company on one work stay two rows.
-- A node can live in any of four tables, so an edge has no foreign key to its nodes: every
-- delete of a node removes its edges in the same transaction. The shape key refuses an edge
-- type between node types it does not join (~~ECHO-192~~).
CREATE TABLE graph_edge (  -- (ECHO-102)
  from_id         uuid NOT NULL,
  from_node_type  text NOT NULL,
  to_id           uuid NOT NULL,
  to_node_type    text NOT NULL,
  edge_type       text NOT NULL,
  PRIMARY KEY (from_id, to_id, edge_type),
  FOREIGN KEY (edge_type, from_node_type, to_node_type)
    REFERENCES graph_edge_shape(edge_type, from_node_type, to_node_type)
);

-- Two works have at most one edge each way (~~ECHO-192~~).
CREATE UNIQUE INDEX graph_edge_anime_pair_key ON graph_edge(from_id, to_id)
  WHERE from_node_type = 'anime' AND to_node_type = 'anime';

CREATE INDEX graph_edge_from_idx ON graph_edge(from_id, from_node_type, edge_type);  -- (ECHO-102)
CREATE INDEX graph_edge_to_idx   ON graph_edge(to_id,   to_node_type,   edge_type);  -- (ECHO-102)
```

- **Orphans.** `character` and `company` rows are shared, so deleting a work never deletes them (`ON DELETE RESTRICT` on their links). A weekly job deletes characters and companies no work links to any more, and source material no work or character links to. (ECHO-116)
- **Shared URL and name rows.** `external_source`, `trailer` and `theme` rows that nothing references any more are deleted by the same job. Each referencing column has its own index, so the foreign key check behind that delete never scans a table. (ECHO-116) (ECHO-133)
- **One source work or company stored twice.** When one work names a manga only by its MAL page and another only by its AniList page, the two become two `source_material` rows. A later work naming both pages is then refused with `FAILED_PRECONDITION`, since the conflict is in the stored data and not in the request (ECHO-237). No retry fixes it, so that work can never be saved. Companies behave the same way. Two such rows need merging, through review as characters are, with the older ID kept and `merged_into_source_material_id` or `merged_into_company_id` set on the other. This comes before the pre-production database is filled. A company filter naming a merged company follows `merged_into_company_id` to the one that stayed (ECHO-244). (ECHO-134)
- **Source material details from several works.** Each save overwrites a source material's title, type, status, score, chapters and volumes with what that work's pages say, so two works whose pages disagree overwrite each other on every refresh. Each provider's details are to be kept in their own row, `source_material_provider_detail (source_material_id, provider, …)`, the way `anime_statistics` keeps each provider's scores, and the shown values chosen when read. (ECHO-134)
- **`character_relation`** (direct character-to-character relations) is not part of the first migrations. Its design is still open, see [[#Open questions]]. (P-ECHO-22)

---

### Characters

> **Linear:** ECHO-104

```sql
CREATE TABLE character (
  id                   uuid PRIMARY KEY,                -- UUIDv7, assigned when the character is first created
  name                 text NOT NULL,                   -- from the character list until the first merge (ECHO-135)
  name_native          text,
  description          text,                            -- from a correction or an AI value only (ECHO-161); provider spoiler prose is provider text for the judge; see spoilers
  spoilers             text,                            -- from a correction or an AI value only, once the work has finished (ECHO-159)
  favorites            int CHECK (favorites >= 0),
  version              bigint NOT NULL DEFAULT 1,
  merged_record_hash   text,
  merge_version        int,
  merge_requested_at   timestamptz,
  merged_at            timestamptz,                     -- first merge of its own pages
  refreshed_at         timestamptz,                     -- last refresh attempt, finished or failed; refresh_failures > 0 marks failure
  next_refresh_at      timestamptz,                     -- when the character is due again; NULL means due now
  refresh_failures     int NOT NULL DEFAULT 0 CHECK (refresh_failures >= 0),
  refreshed_version    bigint,                          -- the version the last refresh loaded
  deleted_at           timestamptz,
  merged_into_character_id uuid REFERENCES character(id),  -- the character it was merged into, so links and favourites redirect
  created_at           timestamptz NOT NULL DEFAULT now(),
  updated_at           timestamptz NOT NULL DEFAULT now()  -- set by the save that changes the row
);

CREATE INDEX character_merge_requested_idx ON character(merge_requested_at) WHERE merge_requested_at IS NOT NULL;
CREATE INDEX character_merged_into_idx ON character(merged_into_character_id) WHERE merged_into_character_id IS NOT NULL;

CREATE INDEX character_refresh_order_idx
  ON character((coalesce(next_refresh_at, '-infinity'::timestamptz)), id)
  WHERE deleted_at IS NULL;

CREATE VIEW character_visible AS
  SELECT * FROM character WHERE merged_at IS NOT NULL AND deleted_at IS NULL;

-- Character.animeography: each work the character's pages list, held by the work's page,
-- with the character's role there. The work is found by joining the page to anime_source;
-- Character.roles and anime_ids are read through that join. A cast is shown ordered by
-- role, then the character's favorites, then ID, so no billing order is stored. The page
-- has no foreign key to provider_page, since the work's page may not be fetched yet. (ECHO-104)
CREATE TABLE character_animeography (
  character_id         uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  anime_page_provider  text NOT NULL,
  anime_page_address   text NOT NULL,
  role                 text NOT NULL REFERENCES character_role(value),
  PRIMARY KEY (character_id, anime_page_provider, anime_page_address)
);

-- A work's cast, and the characters to update when a page becomes a work's source
CREATE INDEX character_animeography_anime_page_idx
  ON character_animeography(anime_page_provider, anime_page_address);

CREATE TABLE character_name_variation (
  character_id    uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  name_variation  text NOT NULL,
  PRIMARY KEY (character_id, name_variation)
);

CREATE TABLE character_nickname (
  character_id  uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  nickname      text NOT NULL,
  PRIMARY KEY (character_id, nickname)
);

CREATE TABLE character_trait (  -- (ECHO-191)
  character_id  uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  trait_key     text NOT NULL REFERENCES trait(key),
  PRIMARY KEY (character_id, trait_key)
);

-- Characters by trait
CREATE INDEX character_trait_trait_key_idx ON character_trait(trait_key, character_id);

CREATE TABLE character_image (
  character_id  uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  source        text NOT NULL,                 -- image URL (ECHO-133)
  PRIMARY KEY (character_id, source)
);

-- Every field name a character can have, such as 'Age' or 'Height'. A new name from a provider is
-- saved but hidden until reviewed. (ECHO-217)
CREATE TABLE character_field (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0),
  reviewed_at    timestamptz                   -- empty while the name waits for review
);

-- The ordered values of each field, structured spoiler facts such as a bounty included. The prose
-- description spoiler becomes provider text for the judge, and the AI-written text goes to
-- character.spoilers. See [[agent_service#Spoilers|Agent Service]]. (ECHO-159) (ECHO-217)
CREATE TABLE character_fact (
  character_id  uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  field_key     text NOT NULL REFERENCES character_field(key),
  position      int NOT NULL CHECK (position > 0),
  value         text NOT NULL CHECK (value <> ''),
  number_from   numeric,                       -- a single number has the same value in both
  number_to     numeric,
  note          text CHECK (note <> ''),       -- e.g. 'former', 'after the time skip'
  is_spoiler    boolean NOT NULL DEFAULT false,
  PRIMARY KEY (character_id, field_key, position),
  CHECK ((number_from IS NULL) = (number_to IS NULL)),
  CHECK (number_from <= number_to)
);

CREATE INDEX character_fact_field_number_idx ON character_fact(field_key, number_from);  -- (ECHO-217)

-- Longer text under a heading, such as 'Personality' or 'In Fate/Zero'. (ECHO-217)
CREATE TABLE character_section (
  character_id  uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  heading_key   text NOT NULL CHECK (heading_key <> ''),
  heading       text NOT NULL CHECK (heading <> ''),
  body          text NOT NULL CHECK (body <> ''),
  is_spoiler    boolean NOT NULL DEFAULT false,
  PRIMARY KEY (character_id, heading_key)
);

-- Character.mangaography: each manga or novel the character's pages list, held by its
-- provider identifier, with the character's role there. The source material is found by
-- joining the identifier to source_material_xref, so source material stored after the
-- character still reaches it. (ECHO-104)
CREATE TABLE character_mangaography (
  character_id                 uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  source_material_provider     text NOT NULL,
  source_material_external_id  text NOT NULL,
  role                         text NOT NULL REFERENCES character_role(value),
  PRIMARY KEY (character_id, source_material_provider, source_material_external_id)
);

-- The characters of a source material, joined from its cross-references
CREATE INDEX character_mangaography_source_material_idx
  ON character_mangaography(source_material_provider, source_material_external_id);
```

~~`SaveCharacter` replaces the character's `character_animeography` rows with the works its merge found on the character's own pages, each held by the work's page. A work that is not stored yet is linked once one of its pages becomes a work's source page. (ECHO-104)~~

- ~~When several of a character's rows reach one work, through that work's pages on different providers, the strongest role is shown, by the `character_role` rank: `MAIN`, then `SUPPORTING`, `BACKGROUND` and `UNKNOWN`. (ECHO-104)~~
- ~~The `FEATURES` edge from a work to a character and the `APPEARS_IN` edge back are recomputed from the join when the character's appearances change, and when a page they name becomes a work's source page. Linking such a page also raises the character's version and, once it is merged, writes `character.updated`, since its `anime_ids` changed. (ECHO-104)~~
- ~~When a page they name stops being a work's source page, by a move or a delete, the edges, version and event follow the same way. (ECHO-107)~~
- Characters are created by the character load, from the character list built from works' character lists, not by a work's save. (ECHO-135)
- A character no stored work's pages reach any more keeps its row until the cleanup job removes it. (ECHO-116)
- ~~`StorePage` raises the version and sets `merge_requested_at` on the character that owns a changed character page, as it does for work and episode pages. (ECHO-104)~~
- ~~`mangaography` is written to `character_mangaography`, each manga or novel held by the provider identifier its URL gives. The source material is found by joining that identifier to `source_material_xref`, so a character saved before its source material still reaches it once the source material is stored. An identifier given twice keeps its strongest role. (ECHO-104)~~

#### Character views

Planned after launch. (ECHO-288)

```sql
-- All views of a character. A table of its own, so a view never rewrites the character's row or
-- waits for SaveCharacter. It never resets.
CREATE TABLE character_view_total (
  character_id  uuid PRIMARY KEY REFERENCES character(id),
  view_count    bigint NOT NULL DEFAULT 0
);

-- Views per UTC day, one partition per month, kept for 12 months
CREATE TABLE character_daily_views (
  character_id  uuid NOT NULL,
  view_day      date NOT NULL,
  view_count    bigint NOT NULL,
  PRIMARY KEY (character_id, view_day)
) PARTITION BY RANGE (view_day);

-- Older months, added up and kept for good
CREATE TABLE character_monthly_views (
  character_id  uuid NOT NULL,
  view_month    date NOT NULL,
  view_count    bigint NOT NULL,
  PRIMARY KEY (character_id, view_month)
);

-- Which visits were already counted on a day. Holds a hash only, never a user ID or an address.
CREATE UNLOGGED TABLE character_view_daily_dedupe (
  view_day     date NOT NULL,
  dedupe_hash  bytea NOT NULL,
  PRIMARY KEY (view_day, dedupe_hash)
);
```

- Views arrive in batches. A view of an unknown or deleted character is dropped and counted, so it never fails a batch. New hashes are added up first, so each character gets one write per batch.
- A monthly job adds the oldest month to `character_monthly_views` and drops its partition.
- Hashes of earlier days are deleted at 01:00 UTC, so none lives longer than 25 hours. The table is left out of backups and is empty after a crash, so a visitor can then count once more that day.
- A character merge adds all three counts to the character that stays, and records what it moved, so the merge can be undone for 30 days. (P-ECHO-23)
- How a view is recognised and counted is in [[users_service|Users Service]].

#### Characters get rows, works stay strict

> **Linear:** ECHO-217, ECHO-218

A work's fields are mostly the same everywhere: studio, source, rating, dates. They keep real columns and tables. A character's fields are not, as a check of 613 character pages showed. In a sample of 109 AniList characters from 55 anime, **38 of 47 field names appeared in only one anime**, such as `zanpakutou`, `quirk` and `boxing style`.

| Provider | Characters checked | What it sends |
| --- | --- | --- |
| AniList | 109 from 55 anime | Free-form fields inside the description |
| MAL | 100 from 51 anime | Free-form fields, with some junk such as `source` |
| Kitsu | 104 from 53 anime | Mostly plain text |
| aniSearch | 100 at random | The same basic fields for almost everyone |
| Anime-Planet | 100 from 50 anime | Five basic fields, and tags |
| AniDB | 100 at random | Grouped words, and 553 links to other characters on 84 of the 100 pages |

The rule for new information is that **a character field that varies by series is a row, unless our code depends on it. Everything else gets a real column or table.**

`character_field`, `character_fact` and `character_section` replace today's `character_attribute` and `character_spoiler_attribute`, which hold one text value per name. (ECHO-217)

- **Every field is a list.** Age, height, team and rank all change over a story. Naruto's height is `145–147 cm (I)`, `166 cm (II)` and more.
- **In the models, a field holds a list of values.** One field "Age" has the values 17 and 19, not two facts with the same name.
- **Values keep a position**, which is the order given by the provider or the editor. The note says "former" or "after the time skip". An edit replaces a field's whole list, so nothing is ever shifted.
- **Spoilers are marked per value.** This replaces only the `spoiler_attributes` map. The `spoilers` text stays. When all values of a field are spoilers, the field's name is hidden too.
- **No character type and no trait groups.** Nothing uses them, and editing does not need them.
- **Groups need no table of their own.** A group is plain text in the affiliation field.
- **New names from providers are saved but hidden until reviewed.** New names from members need approval first.
- **AI values use the same fields.** The planned "Character attributes by AI" project (P-ECHO-19) can fill them. How AI and provider values combine is decided there.
- **The planned GraphQL types change too.** [[backend_service]] has one text value per attribute.

**Fields to start with.** (ECHO-218)

| Group | Fields |
| --- | --- |
| Collected today | gender, age, height, blood type, eye colour, hair colour |
| Names to merge | `birthday`, `birthdate`, `d.o.b` into **date of birth** (partly done); `affiliations`, `affliation`, `team`, `allegiance` into **affiliation**; `occupations` into **occupation**; `race`, `classification`, AniDB `entity` into **species**; `sizes`, `bwh`, `body-dimensions` into **measurements**; `origin` into **birthplace** |
| Add from AniDB pages | weight, nationality, date of death, weapons, clothing, accessories, habits, disability |
| Dropped | `source` lines and stray sentences, zodiac signs, loved and hated ranks |

AniDB character pages are not fetched for now, because they share AniDB's daily limit with works (ECHO-188). The AniDB fields arrive only once those pages are fetched.

**Still open: whether this starting list is right.** Two choices need a second opinion, merging `team` and `allegiance` into `affiliation`, and dropping zodiac signs and the loved and hated ranks. (ECHO-218)

---

### Sections and Story Arcs

> **Linear:** ECHO-217, ECHO-221, ECHO-223

`character_section` comes with the character fields (ECHO-217). The tables below come later.

```sql
-- Later. episode_section has the same columns, with episode_id in place of anime_id. (ECHO-221)
CREATE TABLE anime_section (
  anime_id     uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  heading_key  text NOT NULL CHECK (heading_key <> ''),
  heading      text NOT NULL CHECK (heading <> ''),
  body         text NOT NULL CHECK (body <> ''),
  is_spoiler   boolean NOT NULL DEFAULT false,
  PRIMARY KEY (anime_id, heading_key)
);

-- Later. Needed to refuse arcs of one anime that overlap. (ECHO-223)
CREATE EXTENSION btree_gist;

CREATE TABLE anime_arc (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  name      text NOT NULL CHECK (name <> ''),
  episodes  int4multirange NOT NULL CHECK (
    NOT isempty(episodes) AND NOT lower_inf(episodes) AND lower(episodes) >= 0
  ),
  PRIMARY KEY (anime_id, name),
  CONSTRAINT anime_arc_episodes_excl
    EXCLUDE USING gist (anime_id WITH =, episodes WITH &&) DEFERRABLE
);
```

#### Sections of text

Characters, anime and episodes can each have sections: a heading, a text and a spoiler mark. All use one `Section` model, and a new heading needs no database change. (ECHO-217, ECHO-221)

- **One table per entity.** Four designs were compared on a throwaway PostgreSQL 19 with 600,000 made-up sections. One shared table with a type and an ID accepted sections for characters that do not exist, and left 500 behind after 100 characters were deleted. JSONB did the same, and wrote 8.6 KB per edit instead of 1.9 KB. Read speed was close for all four.
- **The merge never writes a work's sections or arcs.** No provider sends them, so an approved edit writes them directly, as it does for `synopsis`. They are part of the `Anime` and `Episode` models, so pages and search can read them. Undo brings back the previous approved version, or removes the section or arc when there is none.
- **The heading identifies a section**, and sections are read in heading order. There is no position column. Each section is edited on its own, and a position would make one edit change other rows. `anime_theme_song` avoids a list index for the same reason.
- **A heading that has its own field is refused**, such as "Plot" on an anime.

#### Story arcs

An anime lists its arcs, and an episode shows the one it belongs to. No provider we read today is known to send arcs, so members add them. (ECHO-223)

- **One new table, `anime_arc`**, with the anime, the arc's name and its episodes, such as 11–20. The `anime` and `episode` tables do not change.
- **An episode's arc is found by its number** when it is read, and is not stored. A new episode joins an open arc, such as "31 onwards", by itself.
- **An episode has at most one arc.** The database refuses arcs that overlap, which needs the `btree_gist` extension. An arc can have several ranges when filler interrupts it.
- **The database does not check that the episodes exist.** A range past the known episode count gives a warning, and a renumbering flags the anime's arcs for review.
- **Later:** groups of arcs such as sagas.

---

### Episodes

> **Linear:** ECHO-103

```sql
CREATE TABLE episode (
  id                  uuid PRIMARY KEY,                 -- UUIDv7, assigned when the episode is first created
  anime_id            uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  episode_number      int NOT NULL CHECK (episode_number >= 0),
  season_number       int CHECK (season_number > 0),
  title               text,                             -- from the work's episode list until the first merge
  title_japanese      text,
  title_romaji        text,
  synopsis            text,                             -- from a correction or an AI value only (ECHO-161)
  spoilers            text,                             -- from a correction or an AI value only, once the episode has aired (ECHO-159)
  aired_at            timestamptz,
  aired_notified_at   timestamptz,                      -- when notification.episode.aired was written; cleared when aired_at moves over a day past it (~~ECHO-118~~)
  duration_seconds    int CHECK (duration_seconds >= 0),
  is_filler           boolean NOT NULL DEFAULT false,
  is_recap            boolean NOT NULL DEFAULT false,
  score               numeric(5,2) CHECK (score >= 0),
  version             bigint NOT NULL DEFAULT 1,
  merged_record_hash  text,
  merge_version       int,
  merge_requested_at  timestamptz,
  merged_at           timestamptz,                      -- first merge of its own pages
  refreshed_at        timestamptz,                      -- last refresh attempt, finished or failed; refresh_failures > 0 marks failure
  next_refresh_at     timestamptz,                      -- when the episode is due again; NULL means due now
  refresh_failures    int NOT NULL DEFAULT 0 CHECK (refresh_failures >= 0),
  refreshed_version   bigint,                           -- the version the last refresh loaded
  deleted_at          timestamptz,
  created_at          timestamptz NOT NULL DEFAULT now(),
  updated_at          timestamptz NOT NULL DEFAULT now()   -- set by the save that changes the row
);

-- One undeleted episode per number: a removed episode does not block its number being listed again
CREATE UNIQUE INDEX episode_number_uniq ON episode(anime_id, episode_number) WHERE deleted_at IS NULL;

-- ~~Loads and saves of a work read its deleted episodes too, which episode_number_uniq leaves out~~ (~~ECHO-319~~)
CREATE INDEX episode_anime_id_idx ON episode(anime_id);

CREATE INDEX episode_merge_requested_idx ON episode(merge_requested_at) WHERE merge_requested_at IS NOT NULL;

CREATE INDEX episode_refresh_order_idx
  ON episode((coalesce(next_refresh_at, '-infinity'::timestamptz)), id)
  WHERE deleted_at IS NULL;

CREATE VIEW episode_visible AS
  SELECT * FROM episode WHERE merged_at IS NOT NULL AND deleted_at IS NULL;

-- ~~Episode tracking reads the merged episodes that air soon and have no aired notification yet~~ (~~ECHO-319~~)
CREATE INDEX episode_aired_at_idx
  ON episode(aired_at)
  WHERE aired_at IS NOT NULL
    AND merged_at IS NOT NULL
    AND deleted_at IS NULL
    AND aired_notified_at IS NULL;

CREATE TABLE episode_title (  -- (ECHO-103) (ECHO-133)
  episode_id  uuid NOT NULL REFERENCES episode(id) ON DELETE CASCADE,
  language    language_code NOT NULL,  -- (ECHO-191)
  title       text NOT NULL,
  PRIMARY KEY (episode_id, language)
);

CREATE TABLE episode_image (
  episode_id  uuid NOT NULL REFERENCES episode(id) ON DELETE CASCADE,
  source      text NOT NULL,
  PRIMARY KEY (episode_id, source)
);

-- Episode.streaming; the map's key, the platform, is read from external_source (ECHO-133)
CREATE TABLE episode_streaming (
  episode_id  uuid NOT NULL REFERENCES episode(id) ON DELETE CASCADE,
  source      text NOT NULL REFERENCES external_source(source),
  PRIMARY KEY (episode_id, source)
);

CREATE INDEX episode_streaming_source_idx ON episode_streaming(source);  -- (ECHO-133)

-- Characters in an episode, by their character page. The character is found by joining
-- that page to character_source, so nothing here changes when the character is stored,
-- moved or merged. (ECHO-103) (ECHO-133)
CREATE TABLE episode_character (
  episode_id               uuid NOT NULL REFERENCES episode(id) ON DELETE CASCADE,
  character_page_provider  text NOT NULL,
  character_page_address   text NOT NULL,
  role                     text NOT NULL REFERENCES character_role(value),
  PRIMARY KEY (episode_id, character_page_provider, character_page_address)
);

-- The episodes a character page appears in, for the join from a character (ECHO-133)
CREATE INDEX episode_character_page_idx
  ON episode_character(character_page_provider, character_page_address);
```

- ~~`Episode.streaming` is a map keyed by platform, so the save refuses two URLs of one episode on the same platform before writing. (ECHO-133)~~

---

### Provider Pages

```sql
-- One row per provider page, keyed by its page key
CREATE TABLE provider_page (  -- (ECHO-97)
  provider    text NOT NULL REFERENCES provider(value),
  entity_type   text NOT NULL REFERENCES entity_type(value),
  address     text NOT NULL,                 -- the page's address on that provider, e.g. '21'
  fetched_at  timestamptz,                   -- NULL until first fetched; an older fetch never replaces a newer one
  is_dead     boolean NOT NULL DEFAULT false,-- confirmed gone: by a reviewer, or automatically once the provider is trusted
  missing_since timestamptz,                 -- first 'not found' answer; cleared when the page is found again
  missing_last_at timestamptz,               -- latest 'not found' answer; an older fetch is ignored, after a rejection too
  missing_answers int NOT NULL DEFAULT 0 CHECK (missing_answers >= 0),  -- 'not found' answers since missing_since
  responses_hash text,                       -- hash of the uncompressed responses; StorePage compares it
  fetch_failed_at timestamptz,               -- last fetch that failed every attempt
  fetch_failures  int NOT NULL DEFAULT 0 CHECK (fetch_failures >= 0),  -- failures since the last success
  source          text,                      -- URL the last merge of the page's owner chose; NULL until a save writes it (ECHO-108)
  title           text,                      -- title the page's provider gives it; the holder writes it, a save naming the page fills it while empty (ECHO-108)
  PRIMARY KEY (provider, entity_type, address),
  CHECK ((fetched_at IS NULL) = (responses_hash IS NULL))
);

-- Every response that makes up a page, as received
-- (an AniList page is several GraphQL responses; a MAL page is several HTML pages)
CREATE TABLE provider_page_response (  -- (ECHO-97)
  provider      text NOT NULL,
  entity_type     text NOT NULL,
  address       text NOT NULL,
  request_name  text NOT NULL,               -- e.g. 'main', 'characters', 'episodes_page_2'
  content_type  text NOT NULL,               -- 'application/json', 'text/html', 'application/xml'
  body          bytea NOT NULL,              -- stored compressed
  PRIMARY KEY (provider, entity_type, address, request_name),
  FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE CASCADE
);

-- The body is already compressed, so TOAST stores it out of line without compressing again
ALTER TABLE provider_page_response ALTER COLUMN body SET STORAGE EXTERNAL;  -- (ECHO-97)

-- Anime.sources: the pages merged into each work. A page is the source of at most one
-- work, and a work has at most one source page per provider. (ECHO-97) (ECHO-133)
CREATE TABLE anime_source (
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  provider   text NOT NULL,
  entity_type  text NOT NULL DEFAULT 'anime' CHECK (entity_type = 'anime'),
  address    text NOT NULL,
  PRIMARY KEY (provider, entity_type, address),
  CONSTRAINT anime_source_provider_key UNIQUE (anime_id, provider),
  FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE RESTRICT
);

-- Anime.partial_sources: pages listing a larger work this work is part of; linked for
-- reference, never merged. A page can be a partial source of several works. (ECHO-97) (ECHO-133)
CREATE TABLE anime_partial_source (
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  provider   text NOT NULL,
  entity_type  text NOT NULL DEFAULT 'anime' CHECK (entity_type = 'anime'),
  address    text NOT NULL,
  PRIMARY KEY (anime_id, provider, entity_type, address),
  FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE RESTRICT
);

-- The works holding a page as a partial source
CREATE INDEX anime_partial_source_page_idx ON anime_partial_source(provider, entity_type, address);  -- (ECHO-133)

-- Episode.sources: each episode page belongs to exactly one episode (ECHO-103) (ECHO-133)
CREATE TABLE episode_source (
  episode_id  uuid NOT NULL REFERENCES episode(id) ON DELETE CASCADE,
  provider    text NOT NULL,
  entity_type   text NOT NULL DEFAULT 'episode' CHECK (entity_type = 'episode'),
  address     text NOT NULL,
  PRIMARY KEY (provider, entity_type, address),
  CONSTRAINT episode_source_provider_key UNIQUE (episode_id, provider),
  FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE RESTRICT
);

-- What one provider's work page says about an episode, sliced out by the work's merge.
-- Input for the episode's merge, like a page: most providers list episodes only inside
-- the work's responses. SaveAnime replaces a work's rows; a changed row makes the episode due.
CREATE TABLE episode_list_entry (  -- (ECHO-103)
  episode_id        uuid NOT NULL REFERENCES episode(id) ON DELETE CASCADE,
  provider          text NOT NULL REFERENCES provider(value),
  title             text,
  aired_at          timestamptz,
  duration_seconds  int CHECK (duration_seconds >= 0),
  is_filler         boolean,
  is_recap          boolean,
  PRIMARY KEY (episode_id, provider)
);

-- Character.sources: each character page belongs to exactly one character (ECHO-104) (ECHO-133)
CREATE TABLE character_source (
  character_id  uuid NOT NULL REFERENCES character(id) ON DELETE CASCADE,
  provider      text NOT NULL,
  entity_type     text NOT NULL DEFAULT 'character' CHECK (entity_type = 'character'),
  address       text NOT NULL,
  PRIMARY KEY (provider, entity_type, address),
  CONSTRAINT character_source_provider_key UNIQUE (character_id, provider),
  FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE RESTRICT
);
```

- ~~`StorePage` writes the page and its responses in one transaction, and only when its `fetched_at` is newer than the stored one, so a retried or late fetch never replaces newer data. It reports the page as changed when `responses_hash` differs, without reading the stored bodies. (ECHO-97)~~
- ~~`StorePage` refuses a fetch time later than the database's clock plus a small allowance, with `INVALID_ARGUMENT`. A fetch stamped far in the future would otherwise count as the newest and block every real fetch of the page after it. (ECHO-133)~~
- Each load reads an entity's pages and responses, and the merge maps them in memory.
  - ~~`LoadAnime` for a work. (ECHO-98)~~
  - ~~`LoadEpisode` for an episode. (ECHO-103)~~
  - ~~`LoadCharacter` for a character. (ECHO-104)~~
- ~~An entity's `sources` and `partial_sources` in the merged model come from these links. (ECHO-105)~~
- ~~A page's URL is a fact about the page, so it is stored once, in `provider_page.source`, and not on the link tables. The merge chooses it, in this order: the longest URL any provider record reports for the page, so a URL with the provider's slug wins; for a page whose URL does not hold its key, such as a Kitsu episode keyed by its id, the longest URL its own provider record reports for a page of its provider and kind; otherwise the provider's canonical page URL. MAL and Kitsu episode pages have no canonical URL, since their URL needs the work's slug, which the key does not hold. (ECHO-108)~~
- ~~The entity that holds a page as its source writes the page's URL and title (`page_sources`), only where they changed, and replaces what was stored before. A URL or title the merge did not learn this time is sent empty and keeps the stored one. A partial source's URL is written by the work that holds the page as its source; `SaveAnime` also fills it from `Anime.partial_sources` while none is stored, so a partial-source page no work holds still reads with its URL. (ECHO-108)~~
- ~~A save that names a page it does not hold fills the page's URL and title while none is stored: `SaveAnime` for its relations' target pages and the episode pages its episode list names (`EpisodeReference.page_sources`), `SaveCharacter` for its works' pages, `SaveEpisode` for its characters' pages. It inserts only page rows that are missing, in key order, and fills only rows it can lock at once (`FOR NO KEY UPDATE SKIP LOCKED`), so it never waits on a stored page row another save holds. (ECHO-184) A page row no entity holds is never fetched, since due pages are found through `anime_source`. (ECHO-108)~~
- ~~A page's address is the provider's own id for it. A MAL episode page has none, so its address is the work's id and the episode number joined by a colon (`21:1`), and the address check depends on the page's entity type. A Kitsu episode page's address is its Kitsu episode id. (ECHO-108)~~

---

### Approval, Corrections, AI Values and Outbox

```sql
-- One approval queue for review cases, risky changes and suggested edits
CREATE TABLE approval_request (  -- (P-ECHO-15)
  id                bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  kind              text NOT NULL REFERENCES approval_kind(value),
  proposal_message  text,                      -- protobuf message name of the proposal
  proposal          bytea,                     -- empty for a kind that stores its request in columns (ECHO-200) (ECHO-132)
  status            text NOT NULL DEFAULT 'open' REFERENCES approval_status(value),
  created_by_kind   text NOT NULL REFERENCES actor_kind(value),    -- (ECHO-132)
  created_by_id     text NOT NULL CHECK (created_by_id <> ''),     -- a workflow name, or an opaque user or operator ID
  created_at        timestamptz NOT NULL DEFAULT now(),
  decided_by_kind   text REFERENCES actor_kind(value),             -- (ECHO-132)
  decided_by_id     text CHECK (decided_by_id <> ''),
  decided_at        timestamptz,
  decision_message  text,
  decision          bytea,                     -- the answer given, kept as history; empty when status says it all, as for dead_page
  UNIQUE (id, kind),
  CONSTRAINT approval_request_id_kind_status_key UNIQUE (id, kind, status),  -- target of dead_page_review (ECHO-200)
  CHECK ((decided_by_kind IS NULL) = (decided_by_id IS NULL)),
  CONSTRAINT approval_request_proposal_check CHECK (
    (kind IN ('dead_page', 'suggested_edit')) = (proposal IS NULL)
    AND (proposal IS NULL) = (proposal_message IS NULL)
  )
);

CREATE INDEX approval_request_open_idx ON approval_request(created_at) WHERE status = 'open';  -- (P-ECHO-15)

-- Which page a dead_page request is about. approval_status is a copy of the request's status, which the
-- foreign key keeps equal, so the unique index can allow one open review per page. The check under the page's
-- advisory lock stays, and the index is the safety net behind it. (ECHO-200)
CREATE TABLE dead_page_review (
  approval_request_id  bigint PRIMARY KEY,
  approval_kind        text NOT NULL DEFAULT 'dead_page' CHECK (approval_kind = 'dead_page'),
  approval_status      text NOT NULL,
  provider             text NOT NULL,
  entity_type          text NOT NULL,
  address              text NOT NULL,
  CONSTRAINT dead_page_review_approval_fkey
    FOREIGN KEY (approval_request_id, approval_kind, approval_status)
    REFERENCES approval_request(id, kind, status) ON UPDATE CASCADE ON DELETE CASCADE,
  CONSTRAINT dead_page_review_page_fkey
    FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE RESTRICT
);

CREATE UNIQUE INDEX dead_page_review_open_page_key
  ON dead_page_review(provider, entity_type, address) WHERE approval_status = 'open';
CREATE INDEX dead_page_review_page_idx
  ON dead_page_review(provider, entity_type, address);

-- Refuses to delete a page while an approval request, open or decided, is about it, and names the
-- requests to delete first. The foreign key refuses it too, but its message does not say what to do.
CREATE FUNCTION refuse_reviewed_page_delete() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  request_ids text;
BEGIN
  SELECT string_agg(approval_request_id::text, ', ' ORDER BY approval_request_id)
  INTO request_ids
  FROM public.dead_page_review
  WHERE provider = OLD.provider AND entity_type = OLD.entity_type AND address = OLD.address;

  IF request_ids IS NOT NULL THEN
    RAISE EXCEPTION USING
      ERRCODE = 'restrict_violation',
      MESSAGE = format(
        'cannot delete provider page %s:%s:%s while approval requests are about it: %s',
        OLD.provider, OLD.entity_type, OLD.address, request_ids
      ),
      HINT = 'Delete these rows of approval_request first.',
      TABLE = 'dead_page_review',
      CONSTRAINT = 'dead_page_review_page_fkey';
  END IF;
  RETURN OLD;
END;
$$;

CREATE TRIGGER provider_page_refuse_reviewed_delete
  BEFORE DELETE ON provider_page
  FOR EACH ROW EXECUTE FUNCTION refuse_reviewed_page_delete();  -- (ECHO-200)

-- Approved corrections, applied after every merge. One table per entity, each with a real foreign key.
-- A new correction ends the current one instead of replacing it, so a field keeps its history and has
-- one current row. (ECHO-98) (ECHO-132)
CREATE TABLE anime_field_correction (
  id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  field_name           text NOT NULL CHECK (field_name <> ''),  -- e.g. 'episode_count', 'broadcast.jp_time'
  value                text CHECK (value <> ''),                -- NULL means "this should be empty"
  approval_request_id  bigint REFERENCES approval_request(id) ON DELETE SET NULL,
  approved_by_kind     text NOT NULL REFERENCES actor_kind(value),
  approved_by_id       text NOT NULL CHECK (approved_by_id <> ''),
  approved_at          timestamptz NOT NULL DEFAULT now(),
  ended_at             timestamptz,
  ended_by_kind        text REFERENCES actor_kind(value),
  ended_by_id          text CHECK (ended_by_id <> ''),
  CHECK ((ended_at IS NULL) = (ended_by_kind IS NULL)),
  CHECK ((ended_by_kind IS NULL) = (ended_by_id IS NULL))
);

CREATE UNIQUE INDEX anime_field_correction_current_key  -- (ECHO-132)
  ON anime_field_correction(anime_id, field_name) WHERE ended_at IS NULL;

CREATE INDEX anime_field_correction_approval_idx  -- (ECHO-98)
  ON anime_field_correction(approval_request_id)
  WHERE approval_request_id IS NOT NULL;

-- What a member proposes, one row per field, so one suggestion can change several fields. (ECHO-132)
CREATE TABLE anime_suggested_edit (
  approval_request_id  bigint NOT NULL,
  approval_kind        text NOT NULL DEFAULT 'suggested_edit' CHECK (approval_kind = 'suggested_edit'),
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  field_name           text NOT NULL CHECK (field_name <> ''),
  seen_value           text CHECK (seen_value <> ''),      -- NULL when the field had no value
  proposed_value       text CHECK (proposed_value <> ''),  -- NULL means "this should be empty"
  PRIMARY KEY (approval_request_id, field_name),
  FOREIGN KEY (approval_request_id, approval_kind)
    REFERENCES approval_request(id, kind) ON DELETE CASCADE
);

CREATE INDEX anime_suggested_edit_anime_idx ON anime_suggested_edit(anime_id, field_name);

-- episode_field_correction (ECHO-103) and character_field_correction (ECHO-104) have the same columns and
-- indexes, with episode_id and character_id in place of anime_id. So do episode_suggested_edit and
-- character_suggested_edit. (ECHO-132)

-- Later, with the edit features: a corrected character field's whole list of values. (ECHO-217)
CREATE TABLE character_field_correction_value (
  correction_id  bigint NOT NULL REFERENCES character_field_correction(id) ON DELETE CASCADE,
  position       int NOT NULL CHECK (position > 0),
  value          text NOT NULL CHECK (value <> ''),
  number_from    numeric,
  number_to      numeric,
  note           text CHECK (note <> ''),
  is_spoiler     boolean NOT NULL DEFAULT false,
  PRIMARY KEY (correction_id, position),
  CHECK ((number_from IS NULL) = (number_to IS NULL)),
  CHECK (number_from <= number_to)
);

-- Later, with the edit features: one word a member added to or removed from an anime. The key has no
-- link to tag, since the word may exist only as a genre or theme. Synonyms get their own table,
-- matched by their text, and a character's names and traits follow the same shape. (ECHO-219) (ECHO-222)
CREATE TABLE anime_word_correction (
  id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  word_key             text NOT NULL CHECK (word_key <> ''),
  name                 text NOT NULL CHECK (name <> ''),  -- the word as the member saw or wrote it
  is_present           boolean NOT NULL,                  -- true adds the word, false disconnects it
  approval_request_id  bigint REFERENCES approval_request(id) ON DELETE SET NULL,
  approved_by_kind     text NOT NULL REFERENCES actor_kind(value),
  approved_by_id       text NOT NULL CHECK (approved_by_id <> ''),
  approved_at          timestamptz NOT NULL DEFAULT now(),
  ended_at             timestamptz,
  ended_by_kind        text REFERENCES actor_kind(value),
  ended_by_id          text CHECK (ended_by_id <> ''),
  CHECK ((ended_at IS NULL) = (ended_by_kind IS NULL)),
  CHECK ((ended_by_kind IS NULL) = (ended_by_id IS NULL))
);

CREATE UNIQUE INDEX anime_word_correction_current_key  -- (ECHO-219)
  ON anime_word_correction(anime_id, word_key) WHERE ended_at IS NULL;
CREATE INDEX anime_word_correction_approval_idx  -- (ECHO-219)
  ON anime_word_correction(approval_request_id) WHERE approval_request_id IS NOT NULL;

-- A correction to one link between works. Keyed on page keys, never on work IDs or titles, so it
-- survives refreshes, and merges or splits of works.
CREATE TABLE anime_relation_correction (  -- (P-ECHO-22)
  id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  from_page_provider  text NOT NULL,   -- for ignore_claim, the page whose claim is ignored;
  from_page_address   text NOT NULL,   -- for set_type, any source page of the work the link starts from
  to_page_provider    text NOT NULL,
  to_page_address     text NOT NULL,
  action              text NOT NULL CHECK (action IN ('ignore_claim', 'set_type')),
  relation_type       text REFERENCES anime_relation_type(value),           -- the type set_type gives
  seen_relation_type  text NOT NULL REFERENCES anime_relation_type(value),  -- the type the reviewer saw
  approval_request_id    bigint REFERENCES approval_request(id) ON DELETE SET NULL,
  approved_by         text NOT NULL,
  approved_at         timestamptz NOT NULL DEFAULT now(),
  CHECK ((action = 'set_type') = (relation_type IS NOT NULL)),
  CONSTRAINT anime_relation_correction_link_key
    UNIQUE (from_page_provider, from_page_address, to_page_provider, to_page_address, action)
);

CREATE INDEX anime_relation_correction_approval_idx  -- (P-ECHO-22)
  ON anime_relation_correction(approval_request_id) WHERE approval_request_id IS NOT NULL;

-- A work a reviewer marked as a crossover, for crossovers the Crossover tag misses
CREATE TABLE anime_crossover_mark (  -- (P-ECHO-22)
  page_provider     text NOT NULL,   -- a source page of the crossover work
  page_address      text NOT NULL,
  approval_request_id  bigint REFERENCES approval_request(id) ON DELETE SET NULL,
  approved_by       text NOT NULL,
  approved_at       timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (page_provider, page_address)
);

CREATE INDEX anime_crossover_mark_approval_idx  -- (P-ECHO-22)
  ON anime_crossover_mark(approval_request_id) WHERE approval_request_id IS NOT NULL;

-- A franchise link a reviewer confirmed, so the link check never raises it again
CREATE TABLE confirmed_franchise_link (  -- (P-ECHO-22)
  first_page_provider   text NOT NULL,   -- a source page of each work; the pair is stored
  first_page_address    text NOT NULL,   -- with the smaller page key first
  second_page_provider  text NOT NULL,
  second_page_address   text NOT NULL,
  approval_request_id      bigint REFERENCES approval_request(id) ON DELETE SET NULL,
  approved_by           text NOT NULL,
  approved_at           timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (first_page_provider, first_page_address, second_page_provider, second_page_address)
);

CREATE INDEX confirmed_franchise_link_approval_idx  -- (P-ECHO-22)
  ON confirmed_franchise_link(approval_request_id) WHERE approval_request_id IS NOT NULL;

-- A value the Agent Service wrote for one field, shaped like a correction. Written per
-- lifecycle milestone (with compare-and-swap replacements on episode-driven anime rewrites).
-- Before ECHO-162 writes its first value, edit the CREATE TABLE migrations in place with the
-- 18 new columns across the three entities (15 shared + 3 anime-only). (ECHO-160)
CREATE TABLE anime_field_ai_value (  -- (ECHO-160)
  id                                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  anime_id                            uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  field_name                          text NOT NULL CHECK (field_name <> ''),          -- 'synopsis', 'plot', 'setting', 'atmosphere', 'mood', 'spoilers'
  value_message                       text NOT NULL CHECK (value_message <> ''),       -- protobuf message name of the value
  value                               bytea NOT NULL,         -- the value as that protobuf message; a StringList for atmosphere and mood
  model_name                          text NOT NULL CHECK (model_name <> ''),          -- locked canonical writer model name (stored_model_name; includes quantization when self-hosted)
  judge_model_name                    text CHECK (judge_model_name <> ''),             -- nullable canonical judge model name (NULL when approved without a judge run)
  prompt_version                      text NOT NULL CHECK (prompt_version <> ''),      -- per-field writer prompt hash (excluding dynamic feel-term enum list)
  judge_prompt_version                text CHECK (judge_prompt_version <> ''),         -- nullable per-field judge prompt hash (paired with judge_model_name)
  anime_status_at_write               text NOT NULL REFERENCES anime_status(value),    -- anime-only: work status when written (for rewrites)
  last_aired_episode_number_at_write  int NOT NULL CHECK (last_aired_episode_number_at_write >= 0),  -- anime-only (no DEFAULT): aired episode count when written (for Every 25 episodes rewrites)
  approval_request_id                 bigint,                 -- empty for a direct save
  approval_kind                       text NOT NULL DEFAULT 'ai_draft' CHECK (approval_kind = 'ai_draft'),  -- fixes the FK to ai_draft items only
  written_at                          timestamptz NOT NULL DEFAULT now(),
  UNIQUE (anime_id, field_name),
  CHECK ((judge_model_name IS NULL) = (judge_prompt_version IS NULL)),
  FOREIGN KEY (approval_request_id, approval_kind)
    REFERENCES approval_request(id, kind) ON DELETE SET NULL (approval_request_id)
);

CREATE INDEX anime_field_ai_value_approval_idx  -- (ECHO-160)
  ON anime_field_ai_value(approval_request_id) WHERE approval_request_id IS NOT NULL;

-- Web pages an AI value was written from
CREATE TABLE anime_field_ai_value_source (  -- (ECHO-160)
  ai_value_id  bigint NOT NULL REFERENCES anime_field_ai_value(id) ON DELETE CASCADE,
  url          text NOT NULL CHECK (url <> ''),
  PRIMARY KEY (ai_value_id, url)
);

-- Which work and field each ai_draft approval item is about. The item itself holds the drafts,
-- verdicts, cited source URLs, writer versions, optional judge versions, optional anime-only
-- status/episode snapshot fields, optional expected_ai_value_id, status and the reviewer's reason;
-- this row only places it. Every draft is kept, so the rows of one field are its review history. (ECHO-160)
CREATE TABLE anime_field_ai_draft (  -- (ECHO-160)
  approval_request_id  bigint PRIMARY KEY,
  approval_kind        text NOT NULL DEFAULT 'ai_draft' CHECK (approval_kind = 'ai_draft'),  -- fixes the FK to ai_draft items only
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  field_name           text NOT NULL CHECK (field_name <> ''),
  is_refused           boolean NOT NULL,  -- no DEFAULT; true when refused after attempts/budget, false when sampled by review policy
  FOREIGN KEY (approval_request_id, approval_kind)
    REFERENCES approval_request(id, kind) ON DELETE CASCADE
);

-- A field's drafts: whether one is open, and the latest rejection's reason
CREATE INDEX anime_field_ai_draft_field_idx  -- (ECHO-160)
  ON anime_field_ai_draft(anime_id, field_name);

-- The last attempt on a blank field or failed/rejected rewrite (coexists with anime_field_ai_value
-- during a failed rewrite), kept even when nothing was written, so the retry rules know when it
-- was tried and whether the phase, episode interval, or writer versions changed since (no judge
-- columns and no attempt_count). Deleted in the transaction that gives or replaces the field's
-- value: an AI value saved directly or approved, or a correction.
CREATE TABLE anime_field_ai_value_attempt (  -- (ECHO-160)
  anime_id                             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  field_name                           text NOT NULL CHECK (field_name <> ''),
  attempted_at                         timestamptz NOT NULL,
  anime_status_at_attempt              text NOT NULL REFERENCES anime_status(value),
  last_aired_episode_number_at_attempt int NOT NULL CHECK (last_aired_episode_number_at_attempt >= 0),  -- anime-only (no DEFAULT)
  model_name                           text NOT NULL CHECK (model_name <> ''),
  prompt_version                       text NOT NULL CHECK (prompt_version <> ''),
  PRIMARY KEY (anime_id, field_name)
);

-- episode_field_ai_value, episode_field_ai_value_source, episode_field_ai_draft and
-- episode_field_ai_value_attempt, and the four character_ tables, share the 5 universal new
-- columns (nullable paired judge_model_name/judge_prompt_version on *_field_ai_value, is_refused
-- on *_field_ai_draft, and writer model_name/prompt_version on *_field_ai_value_attempt) and
-- indexes with episode_id/character_id in place of anime_id (with explicit constraint names where
-- PostgreSQL's generated name would reach 63 bytes), while omitting the 3 anime-only rewrite
-- columns (anime_status_at_write, last_aired_episode_number_at_write, and
-- last_aired_episode_number_at_attempt). Their attempt tables keep the status of the episode's or
-- character's work, since the retry rules follow the work. (ECHO-160)

-- Every NATS event, written in the transaction of the change it reports
CREATE TABLE outbox (  -- (ECHO-98)
  id             uuid PRIMARY KEY DEFAULT uuidv7(),  -- also the Nats-Msg-Id; never reused, even after a restore
  subject        text NOT NULL,              -- 'anime.updated', 'episode.created', ...
  entity_id      uuid NOT NULL,
  version        bigint NOT NULL,
  payload        bytea NOT NULL,             -- serialized protobuf event
  created_at     timestamptz NOT NULL DEFAULT now(),
  claimed_until  timestamptz,                -- a relay is publishing the row until then ~~(ECHO-106)~~
  published_at   timestamptz,                -- ~~(ECHO-106)~~
  publish_failures int NOT NULL DEFAULT 0,   -- sends JetStream refused; an outage does not count; parked after RELAY_MAX_FAILURES ~~(ECHO-106)~~
  parked_at      timestamptz,                -- taken out of the queue; alerted on, and sent again by hand once fixed ~~(ECHO-106)~~
  traceparent    text                        -- the save's trace context, sent as a NATS header ~~(ECHO-106)~~
);

CREATE INDEX outbox_unpublished_idx ON outbox(id) WHERE published_at IS NULL AND parked_at IS NULL;  -- ~~(ECHO-106)~~
```

- The rules for sending, approving and undoing a correction are in [[#5. Corrections and Member Edits]]. (ECHO-132)
- ~~A correction holds one field's approved value. The load methods return an entity's corrections with its pages. (ECHO-98)~~
- ~~The merge applies them after merging, so a refresh never overwrites them. (ECHO-105)~~
- ~~`anime.synopsis` is set only from an approved correction or the latest `anime_generated_text` row, never from a provider. (ECHO-105)~~ In the agent design, `anime_generated_text` is replaced by `anime_field_ai_value`, and every AI-only field follows the same order: a correction, then the AI value, then nothing. See [[agent_service#Who writes an AI-only field|Agent Service]].
- Provider synopses, episode summaries and character descriptions stay in the stored page responses as input for the copy check and the judge, read by the Enrichment Service's read methods. See [[agent_service#Reading provider text|Agent Service]]. (ECHO-164)
- **Each table holds one fact.** `anime_field_ai_value` holds a field's accepted value (with its writer version pair, nullable paired judge version pair, and anime-only `anime_status_at_write` and `last_aired_episode_number_at_write`), `anime_field_ai_draft` which field an `ai_draft` item is about (`is_refused`), and `anime_field_ai_value_attempt` when a blank field or failed rewrite was last tried (with `anime_status_at_attempt`, anime-only `last_aired_episode_number_at_attempt`, and writer `model_name`/`prompt_version` only). The outcome of an attempt is not stored, since a value row or a draft row already shows it. (ECHO-160)
- **One `ai_draft` per field.** A run that writes two fields makes two items, so a reviewer can approve one and reject the other. Its proposal holds the drafts, the judge's verdicts, the cited source URLs, the snapshot metadata (writer versions, optional judge versions, optional anime-only status/episode fields), and optional `expected_ai_value_id`, not the work or field, which `anime_field_ai_draft` holds. (ECHO-162)
- **The rejection reason** is the item's `decision_message`. The next run of the field reads the latest rejected item's reason through `anime_field_ai_draft`. (ECHO-162)
- The protobuf messages of proposals and decisions per approval kind are defined with the multi-user review page. (P-ECHO-15)
- A correction can be made without review: `approval_request_id` stays empty and `approved_by_kind` and `approved_by_id` say who made it. (P-ECHO-15) (ECHO-132)
- The tables for corrections, suggested edits, character fields, sections and arcs ran on a throwaway PostgreSQL 19 on top of the current migrations and refused bad rows. No service code was written against them. (ECHO-132, ECHO-217, ECHO-219, ECHO-221, ECHO-223)
- `LoadAnime` returns the work's relation corrections with its other corrections. `MergeAnime` drops the ignored claims before it picks each link's type, then applies `set_type`, so a refresh never brings a corrected link back. (P-ECHO-22)
- The daily cleanup job reports a relation correction whose pages no longer give that link, and sends one back to review when the provider's claim changed type since `seen_relation_type`. (P-ECHO-22)
- `ExportCorrections` writes every correction, crossover mark and confirmed link to a file in the repository, and `ImportCorrections` loads that file into a rebuilt database. The decisions are then kept in git history as well as in backups. (P-ECHO-15)
- ~~The outbox relay is described in [[event_driven_architecture#2. The outbox relay publishes|Event-Driven Architecture]]. (ECHO-106)~~

---

### Page Pair Judgments

> **Linear:** ECHO-169

```sql
-- Jev's current answer about two provider pages of works, the smaller page key first. Keyed on
-- page keys with no foreign key to provider_page, since seed cleaning judges pages before they
-- are stored.
CREATE TABLE page_pair_judgment (  -- (ECHO-169)
  first_page_provider   text NOT NULL REFERENCES provider(value),
  first_page_address    text NOT NULL,
  second_page_provider  text NOT NULL REFERENCES provider(value),
  second_page_address   text NOT NULL,
  question_version      text NOT NULL,   -- hash of the question wording and the Jev model
  request_fingerprint   text NOT NULL,   -- hash of the state sent about the two pages
  is_same_franchise                  double precision NOT NULL CHECK (is_same_franchise BETWEEN 0 AND 1),
  is_same_work                       double precision NOT NULL CHECK (is_same_work BETWEEN 0 AND 1),
  is_first_work_part_of_second_work  double precision NOT NULL CHECK (is_first_work_part_of_second_work BETWEEN 0 AND 1),
  is_second_work_part_of_first_work  double precision NOT NULL CHECK (is_second_work_part_of_first_work BETWEEN 0 AND 1),
  judged_at             timestamptz NOT NULL,
  PRIMARY KEY (first_page_provider, first_page_address, second_page_provider, second_page_address),
  CHECK ((first_page_provider COLLATE "C", first_page_address COLLATE "C")
       < (second_page_provider COLLATE "C", second_page_address COLLATE "C"))
);
```

- **One row per pair.** A pair has one current answer. `SavePagePairJudgments` replaces a row only when its `question_version` or `request_fingerprint` differs, so a retried save or two replicas saving one pair write it once. (ECHO-169)
- **The two hashes are independent facts.** `question_version` changes with the questions, and `request_fingerprint` with what was sent about the pages, so neither is derived from the other. (ECHO-169)
- **Page keys split into columns**, as `confirmed_franchise_link` stores its pairs. Every judged page describes a work, so the entity type is left out. (ECHO-169)
- **The pair order uses byte order.** Python sorts page keys by code point, and the database's default collation orders `anime_planet` differently, so the check compares with `COLLATE "C"`. (ECHO-169)
- **Four probability columns**, one per question, for the same reason as `score_weighted`, `score_mean` and `score_median`. The questions are a fixed set for a `question_version`, and a change to them changes the columns in the same PR. (ECHO-169)
- **No extra index.** The primary key serves `SavePagePairJudgments` and `ListPagePairJudgments`. Rows of an older `question_version` stay until a cleanup is needed, and are never read for suggestions. (ECHO-169)

---

### People (planned last)

> **Linear:** P-ECHO-20

Voice actors, production staff and episode staff are people shared across works. They are the last part of the schema to be built, after everything else works:

- `person`, with `person_xref` from `StaffMember.staff_ids` and the voice actor's profile URLs
- `anime_staff (anime_id, person_id, role)` from `Anime.production_staff`
- `character_voice (character_id, person_id, language)` from `Character.voice_actors`
- `episode_staff (episode_id, person_id, role)` and `episode_character_voice` from `Episode.staff` and `EpisodeCharacter.voice_actors`

Until then, those model fields are not stored.

### Feel Term Ratings (planned for Milestone 4)

Reviewers rate the feel terms in `apps/review_page`, and each term gets a score from `-1` to `+1` on every slider it belongs to, see [[frontend_plan|Frontend & Backend Discovery Plan]] (Phase 4). The scores live in PostgreSQL, next to the `atmosphere` and `mood` lists they describe, in two tables. (ECHO-315)

- **The picks.** Which four terms were shown, for which slider, which one was picked as the most and which as the least, and who picked them. They are kept so that scores can be calculated again when terms are added, and so that raters can be compared.
- **The term scores.** The feel type, the term, the slider and the score, calculated from the picks.

`VectorService` reads the term scores through `PostgresService` and stores each work's own score in its Qdrant payload, see [[vector_service|Vector Service]]. (ECHO-295, ECHO-315)

**Open points:** the columns and names of both tables, how a term marked as off a slider is stored, the `PostgresService` methods, and how a changed term score reaches the works that hold the term. (ECHO-315)

---

## Deduplication Strategy

### Exact Deduplication

- ~~`provider_page` is keyed by its page key, so a page is stored once. (ECHO-97)~~
- ~~A work page is a source of at most one work, and an episode or character page belongs to exactly one episode or character, so the same provider page always maps to the same entity. (ECHO-97)~~
- ~~`source_material_xref` and `company_xref` are keyed by provider and external ID or URL, so the same external work or company always maps to the same row. (ECHO-102)~~

### Fuzzy Deduplication (Characters)

> **Linear:** P-ECHO-23

**Problem**: The same character can have pages on providers that do not link to each other.

**Solution**:
1. Use Qdrant similarity search to find candidate duplicates
2. Confirm with name variants, shared works and roles
3. Send uncertain pairs to the approval queue
4. Move the confirmed pages onto one character, keeping its ID

---

## Query Patterns

### Refresh Queries

> **Linear:** ~~ECHO-108~~

```sql
-- ListDueEntities for works: those the daily sweep refreshes, with keyset paging and a fixed cutoff.
-- next_refresh_at already holds every rule: the refresh interval after a success, the earliest
-- retry of a failed page, and the backoff after a failed refresh. NULL means due now, and sorts
-- as '-infinity', so no part of the sort key is NULL. Unmerged works are due, and are included.
-- Works first aired more than ON_DEMAND_REFRESH_AGE_YEARS ago refresh only when opened, unless they
-- are still ONGOING or UPCOMING (so active multi-decade series stay on the weekly sweep alongside
-- episode tracking). (~~ECHO-118~~)
-- The first page, with no previous_page_cursor, passes ('-infinity', the nil UUID); a cursor whose
-- row was due now has no time, and passes '-infinity' with its ID.
-- A work merged by older code, or never merged, is due whatever its age, so a mapping fix reaches
-- every work: once per sweep, after its failure backoff, and once refreshed only while it has a
-- stored source page to merge. Episodes skip the page check, since an episode always merges.
SELECT id, next_refresh_at FROM anime
WHERE deleted_at IS NULL
  AND (   (coalesce(next_refresh_at, '-infinity') < $1             -- the sweep's cutoff
           AND (status IN ('ONGOING', 'UPCOMING')
                OR year IS NULL
                OR year > extract(year FROM now()) - $2))          -- ON_DEMAND_REFRESH_AGE_YEARS
       OR (coalesce(merge_version, 0) < $6                         -- the current merge version
           AND coalesce(refreshed_at, '-infinity') < $1            -- once per sweep
           AND (refresh_failures = 0 OR coalesce(next_refresh_at, '-infinity') < $1)  -- failure backoff
           AND (refreshed_at IS NULL                               -- never refreshed
                OR EXISTS (SELECT 1 FROM anime_source link
                           JOIN provider_page page USING (provider, entity_type, address)
                           WHERE link.anime_id = anime.id
                             AND NOT page.is_dead AND page.fetched_at IS NOT NULL))))
  AND (coalesce(next_refresh_at, '-infinity'), id) > ($3, $4)     -- previous_page_cursor (DueCursor)
ORDER BY coalesce(next_refresh_at, '-infinity'), id
LIMIT $5;                                                         -- page_size, 1 to 1000

-- ListRequestedMerges: works whose merge a change in the database requested, read through
-- anime_merge_requested_idx before the sweep pages ListDueEntities. Kept out of the due query, since
-- such a work can sit anywhere in the refresh order, and an OR there would walk the whole order index.
-- A work whose last refresh loaded its current version saw every open request and kept it, so it
-- waits for its next_refresh_at; any later request raises the version and lists it again.
SELECT id FROM anime
WHERE merge_requested_at IS NOT NULL AND deleted_at IS NULL
  AND (refreshed_version IS DISTINCT FROM version
       OR coalesce(next_refresh_at, '-infinity') <= now())
ORDER BY merge_requested_at
LIMIT $1;

-- ListUpcomingEpisodes: episodes of ongoing and upcoming works expected from EPISODE_RETRY_DAYS ($2)
-- back to EPISODE_TRACKING_WINDOW_DAYS ($1) ahead (~~ECHO-118~~), both those the work lists and the next
-- episode its broadcast names. Every ongoing or upcoming work is tracked regardless of start year, so
-- active multi-decade series stay tracked. Only merged works and episodes are read. An episode row
-- exists before its first merge with no air date, so the broadcast row is skipped when a merged
-- episode already has a date or an aired notification; it carries the unmerged row's ID when one exists.
SELECT e.anime_id, e.id AS episode_id, e.episode_number, e.aired_at AS expected_air_at
FROM episode_visible e
JOIN anime_visible a ON a.id = e.anime_id
WHERE (a.status IN ('ONGOING', 'UPCOMING')
       OR (a.status = 'FINISHED' AND e.aired_at <= now()))      -- the last episode, not confirmed yet
  AND e.aired_at BETWEEN now() - make_interval(days => $2) AND now() + make_interval(days => $1)
  AND e.aired_notified_at IS NULL                                -- a delayed episode stays tracked
UNION ALL
SELECT b.anime_id,
       (SELECT pending.id FROM episode pending
        WHERE pending.anime_id = b.anime_id AND pending.episode_number = b.next_episode_number
          AND pending.deleted_at IS NULL),
       b.next_episode_number, b.next_episode_at
FROM anime_broadcast b
JOIN anime_visible a ON a.id = b.anime_id
WHERE (a.status IN ('ONGOING', 'UPCOMING')
       OR (a.status = 'FINISHED' AND b.next_episode_at <= now()))
  AND b.next_episode_number IS NOT NULL
  AND b.next_episode_at BETWEEN now() - make_interval(days => $2) AND now() + make_interval(days => $1)
  AND NOT EXISTS (
    SELECT 1 FROM episode_visible dated
    WHERE dated.anime_id = b.anime_id AND dated.episode_number = b.next_episode_number
      AND (dated.aired_at IS NOT NULL OR dated.aired_notified_at IS NOT NULL)
  )
ORDER BY expected_air_at, anime_id, episode_number;

-- GetEpisodeAiring: what an episode tracker checks on wake and after each wait, for one work ($1) and
-- episode number ($2). Reads one episode row through episode_number_uniq, one broadcast row, the current
-- hiatus row, and the latest live source page fetch time. The expected time follows the same rule as
-- ListUpcomingEpisodes: the merged episode's date, else the broadcast's time when it names this number.
-- work_refreshed_at requires both a non-failed work refresh and at least one live source page fetch
-- (LEAST of the two when refresh_failures = 0), so a total page failure (PagesFailed with 0 fetched),
-- a merge-only run, or a crashed save never falsely confirms airing, with no extra column on anime.
-- Once the Agent Service owns airing fields, the page-fetch subquery swaps to the agent's check
-- timestamp. has_broadcast_advanced catches broadcast rollover past $2 before episode $2 is merged,
-- and checked_at (DB now()) prevents Temporal-vs-PostgreSQL clock skew from dropping MarkEpisodeAired.
-- No row means the work is deleted or unmerged, answered NOT_FOUND. (~~ECHO-118~~)
SELECT e.id AS episode_id,
       v.aired_at,
       coalesce(v.aired_at,
                CASE WHEN b.next_episode_number = $2 THEN b.next_episode_at END) AS expected_air_at,
       coalesce(e.aired_notified_at IS NOT NULL, false) AS has_aired_notification,
       coalesce(h.hiatus_from <= (now() AT TIME ZONE 'UTC')::date
                AND (h.hiatus_until IS NULL OR h.hiatus_until >= (now() AT TIME ZONE 'UTC')::date), false) AS is_on_hiatus,
       CASE
         WHEN a.refresh_failures = 0
          AND a.refreshed_at IS NOT NULL
          AND p.latest_fetched_at IS NOT NULL
         THEN least(a.refreshed_at, p.latest_fetched_at)
       END AS work_refreshed_at,
       coalesce(b.next_episode_number > $2, false) AS has_broadcast_advanced,
       now() AS checked_at
FROM anime_visible a
LEFT JOIN episode e ON e.anime_id = a.id AND e.episode_number = $2 AND e.deleted_at IS NULL
LEFT JOIN episode_visible v ON v.id = e.id
LEFT JOIN anime_broadcast b ON b.anime_id = a.id
LEFT JOIN anime_hiatus h ON h.anime_id = a.id AND h.ended_at IS NULL  -- the current hiatus, through anime_hiatus_current_key
LEFT JOIN LATERAL (                                     -- latest live source fetch, proving fresh data arrived
  SELECT max(pp.fetched_at) AS latest_fetched_at
  FROM anime_source s
  JOIN provider_page pp USING (provider, entity_type, address)
  WHERE s.anime_id = a.id AND NOT pp.is_dead
) p ON true
WHERE a.id = $1;
```

~~The same due queries exist for `episode` and `character`. An episode is older when its work is. A character is due only through a work that is due itself, one that is ongoing or upcoming and not older. An entity merged by older code is due whatever its age or its works' status, as for works. (ECHO-108)~~

```sql
-- ListDuePages: one provider's source pages in due order, for the budgeted fetcher (AniDB), with the work each page is merged into. Never-fetched pages come first, and a page stored, or answered as not found, less than $3 ago is left out. Only source
-- pages are listed, since a partial-source page is never merged. (ECHO-133)
SELECT p.provider, p.entity_type, p.address, ap.anime_id
FROM provider_page p
JOIN anime_source ap USING (provider, entity_type, address)
WHERE p.provider = $1 AND NOT p.is_dead
  AND (p.fetch_failed_at IS NULL
       OR p.fetch_failed_at < now() - make_interval(hours => least(power(2, p.fetch_failures)::int, 168)))
  AND (p.fetched_at IS NULL OR p.fetched_at <= now() - $3::interval)
  AND (p.missing_last_at IS NULL OR p.missing_last_at <= now() - $3::interval)
ORDER BY p.fetched_at NULLS FIRST, p.address
LIMIT $2;
```

For episodes and characters, `ListDueEntities` returns only those of ongoing and upcoming works (regardless of premiere year, since active multi-decade series are exempt from `ON_DEMAND_REFRESH_AGE_YEARS`). On the normal refresh cadence branch, an episode whose `aired_at` is still after the sweep's fixed `due_before` cutoff (`aired_at > $1`) is left out, since its pages hold little before it airs and episode tracking fetches it at its air time; an episode with no air time (`aired_at IS NULL`) stays in, since no tracker can time it, and the `merge_version < $6` re-merge branch stays unfiltered so a mapper fix still repairs stored future episodes without fetching. (~~ECHO-118~~) A character shared by several works is due when any of its undeleted works is ongoing or upcoming. Those of finished works refresh when a user opens them, or when the work's weekly merge changes what it says about them: a changed `episode_list_entry` row, or a character added to or changed in the work's cast, sets that entity's `next_refresh_at` to NULL in the same save, and `SaveAnime` returns its ID so the work's refresh starts its refresh at once. The sweep does not pick up these entities, so the returned ID is what refreshes them. MAL alone lists about 420,000 episodes, and refreshing them all weekly at MAL's pace of one request every 1.5 seconds would need more than a day's capacity every day.

### Airing Schedule Queries

> **Linear:** P-ECHO-16

```sql
-- Premiering this week
SELECT title, aired_from FROM anime_visible
WHERE status = 'UPCOMING'
  AND aired_from BETWEEN now() AND now() + interval '7 days'
ORDER BY aired_from;

-- What airs on Sundays (ongoing works)
SELECT a.title, b.jp_time, b.sub_time, b.timezone
FROM anime_visible a
JOIN anime_broadcast b ON b.anime_id = a.id
WHERE a.status = 'ONGOING' AND b.weekday = 7;

-- The current hiatus of a work and its past ones, newest first
SELECT reason, hiatus_from, hiatus_until, ended_at IS NULL AS is_current FROM anime_hiatus
WHERE anime_id = $1
  AND (ended_at IS NULL OR hiatus_from IS NULL OR hiatus_from <= (ended_at AT TIME ZONE 'UTC')::date)
ORDER BY hiatus_from DESC NULLS LAST;  -- ~~(ECHO-224)~~
```

### Common Relationship Queries

> **Linear:** P-ECHO-16

```sql
-- All characters in a work, main characters first, then by favorites. A character listed
-- under several of the work's pages shows its strongest role. (ECHO-104)
SELECT c.id, c.name, c.favorites, min(role_order.rank) AS role_rank
FROM anime_source work_page
JOIN character_animeography appearance
  ON appearance.anime_page_provider = work_page.provider
 AND appearance.anime_page_address = work_page.address
JOIN character_role role_order ON role_order.value = appearance.role
JOIN character c ON c.id = appearance.character_id AND c.deleted_at IS NULL
WHERE work_page.anime_id = $1
GROUP BY c.id
ORDER BY role_rank, c.favorites DESC NULLS LAST, c.id;

-- All characters of a source material, through its cross-references (ECHO-104)
SELECT DISTINCT c.* FROM source_material_xref xref
JOIN character_mangaography entry
  ON entry.source_material_provider = xref.provider
 AND entry.source_material_external_id = xref.external_id
JOIN character c ON c.id = entry.character_id AND c.deleted_at IS NULL
WHERE xref.source_material_id = $1;

-- All works sharing a character (ECHO-104)
SELECT DISTINCT a.* FROM character_animeography appearance
JOIN anime_source work_page
  ON work_page.provider = appearance.anime_page_provider
 AND work_page.address = appearance.anime_page_address
JOIN anime_visible a ON a.id = work_page.anime_id
WHERE appearance.character_id = $1;

-- Relations the work's own pages list, one per related visible work with every target page URL;
-- a page no visible work holds stays a relation of its own. A related work's type is the pair's
-- graph_edge type; an unheld page's is picked from its rows. (ECHO-133) (ECHO-108)
SELECT coalesce(pair_edge.edge_type, r.relation_type) AS relation_type, t.id, t.title, t.type, t.status, t.year, t.episode_count,
       coalesce(array_agg(page.source ORDER BY page.source) FILTER (WHERE page.source IS NOT NULL),
                '{}') AS target_page_sources
FROM anime_related_anime r
LEFT JOIN provider_page page
  ON page.provider = r.to_page_provider AND page.entity_type = 'anime'
 AND page.address = r.to_page_address
LEFT JOIN anime_source target
  ON target.provider = r.to_page_provider AND target.entity_type = 'anime'
 AND target.address = r.to_page_address AND target.anime_id <> r.from_anime_id
LEFT JOIN anime_visible t ON t.id = target.anime_id
LEFT JOIN graph_edge pair_edge
  ON pair_edge.from_id = r.from_anime_id AND pair_edge.from_node_type = 'anime'
 AND pair_edge.to_id = t.id AND pair_edge.to_node_type = 'anime'
WHERE r.from_anime_id = $1
GROUP BY coalesce(pair_edge.edge_type, r.relation_type), t.id, t.title, t.type, t.status, t.year, t.episode_count,
         CASE WHEN t.id IS NULL THEN r.to_page_provider || ':' || r.to_page_address END;

-- Works by genre
SELECT a.* FROM anime_visible a
JOIN anime_genre g ON g.anime_id = a.id
WHERE g.genre_key = $1;
```

---

## Knowledge Graph

> **Linear:** P-ECHO-22

The catalogue is a knowledge graph. Works, characters, companies and source material are its nodes, and the typed links between them are its edges. The graph stands on its own: the backend reads it for pages such as a franchise's watch order or a studio's other works, and the Agent Service, when it exists, reads it through the same methods.

The graph lives inside PostgreSQL, in `graph_edge`, and is walked with recursive SQL.

- **SQL/PGQ is not available.** The SQL standard's property-graph queries (`GRAPH_TABLE`) were committed to PostgreSQL and then reverted before PostgreSQL 19, so the earliest release with them is PostgreSQL 20. The tables are shaped so they could be declared as a property graph then, without moving data: every node is an entity table with a key, and every edge has a source key, a destination key and a type.
- **Apache AGE is not used.** It keeps its own graph storage beside the tables, so the data would be held twice, and its Cypher queries are strings `sqlx` cannot check at build time.

### Nodes

| Node | Table | Notes |
|---|---|---|
| Work | `anime` | Merged from all its provider pages; provider pages are never nodes. |
| Character | `character` | |
| Company | `company` | Found or created through `company_xref`, never by name. |
| Source material | `source_material` | Found or created through `source_material_xref`. |
| Person | planned | Staff and voice actors, with the people tables (P-ECHO-20). |
| Episode | planned | Through `episode_character`, once episodes are graph nodes. |
| Franchise | planned | Computed from the links; see [[#Franchises]]. |

Genres, tags, themes and demographics are **not** nodes. They are filters on works. A popular genre such as comedy is on about a third of all works, so a walk of two hops through genres reaches more than a third of the catalogue and every answer becomes "everything". Works that share tags with a work are found by `compare`, which is a join, not a walk.

### Edges

`graph_edge` holds every edge in both directions, and `graph_edge_shape` is the one list of edges it may hold: each edge type with the node types it joins, one row per direction. The database refuses any other edge. It checks the type against the node types an edge names, not which table holds each node ID, since a node can live in any of four tables (~~ECHO-192~~). Nothing is derived at query time: a work's studio is a `STUDIO` edge to the company, so "works by the same studio" is two hops (work → company → work), and "works sharing a character" is `FEATURES` then `APPEARS_IN`.

| From → to | Edge types | Reverse |
|---|---|---|
| Work → work | `SEQUEL`, `PREQUEL`, `SIDE_STORY`, `PARENT_STORY`, `SUMMARY`, `FULL_STORY`, `SAME_FRANCHISE`, `SAME_SETTING`, `ALTERNATIVE_VERSION`, `ALTERNATIVE_SETTING`, `SPIN_OFF`, `CROSSOVER`, `CHARACTER`, `ADAPTATION`, `OTHER` | From the inversion map below |
| Work → character | `FEATURES` | `APPEARS_IN` |
| Work → company | `STUDIO`, `PRODUCER`, `LICENSOR`, `UNKNOWN` (the company's role) | The same role |
| Work → source material | `ADAPTED_FROM` | `WAS_ADAPTED_TO` |
| Person edges | planned with the people tables | |
| Character → character | planned, see [[#Open questions]] | |

**Walk defaults.** A walk follows the work relations and `STUDIO` unless the caller names other types. `PRODUCER` and `LICENSOR` are followed only when asked: a large broadcaster or licensor is linked to more than a thousand works, so one hop through it reaches far beyond the work's neighbourhood.

**Inversion map**, applied in the PostgreSQL Service (Rust), not in a trigger:

| Category | Relation types | Behaviour |
|---|---|---|
| Strict inverses | `SEQUEL ↔ PREQUEL`, `SIDE_STORY ↔ PARENT_STORY`, `SUMMARY ↔ FULL_STORY` | Both edges; each gets the other's type |
| Symmetric | `CROSSOVER`, `ALTERNATIVE_VERSION`, `ALTERNATIVE_SETTING`, `SAME_FRANCHISE`, `SAME_SETTING`, `CHARACTER`, `OTHER` | Both edges; the same type in both directions |
| One-way inverse | `SPIN_OFF → PARENT_STORY` | The spin-off's work gets `PARENT_STORY` back; `PARENT_STORY` keeps `SIDE_STORY` as its own inverse, since a stored relation keeps the type its provider gave |
| No inverse | `ADAPTATION` | One directed edge, unless the other work's own pages state a type |

Providers that state both directions confirm the `SPIN_OFF` inverse: AniList and AnimeSchedule pair `SPIN_OFF` with `PARENT_STORY` from the other work's side.

#### One type per pair

Two works have at most one edge each way, and `GetAnime` shows the same type as the edge. A unique index on work pairs refuses a second edge, so a save that changes a pair's type updates the edge in place (~~ECHO-192~~). The statements on both works' pages are weighed together, and one of them decides the pair (`resolve_pair_relation_types`):

1. A specific type beats `SAME_FRANCHISE`, which beats `OTHER`.
2. Then the provider earlier in `RELATION_PROVIDER_PRIORITY` wins.
3. When that provider contradicts itself, the type that agrees with the most statements wins.
4. Then the first type in alphabetical order wins.

The other work keeps its own best type when that type agrees with the deciding one, and otherwise gets the inverse. Two types agree when one is the inverse of the other. `PARENT_STORY` also agrees with `SUMMARY`, `CHARACTER` and `OTHER`, since AniList answers each of them with its parent relation. So a `SPIN_OFF` answered by `PARENT_STORY` stays a `SPIN_OFF`. `OTHER` is kept only when the work's own pages say nothing else.

A page no visible work holds has only one work's statements, so rules 1, 2 and 4 pick its type when the work is read.

A work's page lists only the works its own pages link. When only the other work states the link, the graph has the edge and the page does not list it.

Because both works' statements count, saving one work can change the type the other shows. That save raises only the saved work's version.

**Who writes edges.** `anime_related_anime` holds only what each work's own merged record says, in one direction. Both directions exist only in `graph_edge`. The `graph_edge` rows between two works are recomputed from both works' `anime_related_anime` rows, joined to `anime_source`, and the inversion map whenever either work's relations change or a page between them moves, under the pair's advisory lock (see [[#2. Links Stored by Target Page]]). Every junction-table write and its `graph_edge` rows commit in one transaction; a periodic reconciliation job repairs any drift (ECHO-116).

### Edge properties and provenance

`graph_edge` holds the link and its type only. Everything else about an edge stays in the table it came from and is joined when asked:

- a character's role in `character_animeography`;
- a company's role, which is the edge type itself;
- each provider's own statement about a relation in `anime_related_anime`.

`anime_related_anime` keeps, per work, which provider's page stated a relation and with which type, before one type is picked (see [[#Relations, Source Material and Companies]]). The number of providers behind an edge, and whether they agree on its type, are read from it. A relation one provider states can then be told apart from one six providers agree on, which matters for walks and for franchises.

### Franchises

A **story link** continues or retells the same story: `SEQUEL`, `PREQUEL`, `SIDE_STORY`, `PARENT_STORY`, `SUMMARY` and `FULL_STORY`.

A franchise is built from the story links, `SAME_FRANCHISE` and `SAME_SETTING`, leaving out commercials and promotional videos (`CM`, `PV`), which providers mark as side stories of several franchises at once. `SAME_SETTING` belongs there because some franchises change their cast each season: Precure's seasons are linked to each other only as the same setting. The other relation types do not join franchises.

**A work can belong to several franchises.** A crossover such as *Lupin III vs. Detective Conan* belongs to both, the way Wikidata's [media franchise (P8345)](https://www.wikidata.org/wiki/Property:P8345) property takes several values. Membership is therefore a table, not a column. (P-ECHO-22)

- A franchise is a connected group of works joined by franchise links under the rule above, computed by a job when relations change. (P-ECHO-22)
- A **crossover work** joins nothing. It is a member of every franchise its links reach, so a crossover never merges two franchises into one. (P-ECHO-22)
- A work is a crossover work when it carries the `Crossover` tag, which AniList gives, or when a reviewer marked it in `anime_crossover_mark`. A link also joins nothing when any provider's claim calls it `CROSSOVER`. (P-ECHO-22)
- The franchise tables are designed with the knowledge graph project; the rules above are their input. (P-ECHO-22)

#### Wrong franchise links

> **Linear:** P-ECHO-22

Most links that join two franchises are true, because a crossover really does link to both series. The crossover rule handles those. The links that wrongly join franchises fall into a few kinds, each fixed by a correction:

- **Films shown together in cinemas**, such as *Patlabor the Movie* with *SD Gundam no Gyakushuu*. The link is a real fact but not a story link, so a `set_type` correction makes it `OTHER`.
- **Parodies**, such as *Channel 5.5* parodying Kindaichi, Ghost in the Shell and Nodame Cantabile. A `set_type` correction makes the link `OTHER`. A `Parody` tag cannot decide it, since a parody series such as Gintama has its own franchise.
- **Errors in a provider's own list**, such as Anime-Planet listing *Devilman Crybaby* in Mazinger Z's "Same Franchise" tab. An `ignore_claim` correction drops that provider's claim, and the other providers' claims about the pair still count.
- **A page that bundles several works**, such as MAL's single entry for every *Doraemon (2005)* special, one of which is a joint Crayon Shin-chan broadcast. An `ignore_claim` correction drops the bundle's claim.
- **Promos typed as another format.** AniList has no PV format, so it files promos as ONA or Special. Most such works are a promo the seed lists twice, which seed cleaning resolves; a true bundle gets a type correction. A work typed PV or CM joins no franchise.

No automatic signal tells these apart from true links. Provider disagreement, links only Anime-Planet states, links Anime-Planet lists only one way, and Wikidata's franchise property were each tested against verified links and rejected. Wikidata is right where it has an answer, but it has one for few works. So a check lists candidates and a reviewer decides.

#### Link check

> **Linear:** P-ECHO-22

The `CheckFranchiseLinksWorkflow` runs the check and sends each candidate to the approval queue as a `link_check` item (see [[update_service#Franchise Link Check|Update Service]]). It finds two kinds of candidate:

- **Single join.** A franchise link that alone holds two parts of a group together, each part with at least `LINK_CHECK_MIN_SIDE` (3) works. Candidates are listed with the largest smaller part first, which puts the links joining two whole franchises at the top and plain sequel chains lower.
- **Sub-group pair.** Inside a group of more than `LINK_CHECK_LARGE_COMPONENT` (30) works, two sub-groups found by Louvain community detection and every link between them, as one item. This finds errors made of several links, such as a provider listing one franchise's works in another's tab, which no single link holds together. It is weaker than the single join. Louvain can put two wrongly joined franchises into one sub-group, as it did with Devilman and Cyborg 009, and the links between them are then not raised. Lowering the threshold below 30 raised many more pairs without finding more of the known errors.

A link a reviewer confirmed is in `confirmed_franchise_link` and is never raised again, and a corrected link no longer joins anything. The reviewer answers each link of an item in one of four ways:

- confirmed;
- not a franchise link (`set_type` to `OTHER`);
- ignore one provider's claim (`ignore_claim`);
- one of its works is a crossover (`anime_crossover_mark`).

`DecideApproval` writes the matching row and sets `merge_requested_at` on both works, so the next requested-merge pass merges them again.

The check does not find a wrong link inside one franchise, such as a side story attached to the wrong series of the same franchise, because such a link joins nothing that should stay apart.

`ListFranchiseLinks` streams one row per pair of works joined by a franchise link, after the crossover rule:

```sql
-- ListFranchiseLinks: franchise links between works, one row per pair, crossovers left out.
-- A link counts when either direction carries a franchise type: a SPIN_OFF gets PARENT_STORY back,
-- and only PARENT_STORY joins, so the pair is read from both directions and merged.
WITH crossover_work AS (
  SELECT anime_id FROM anime_tag WHERE tag_key = 'crossover'
  UNION
  SELECT page.anime_id
  FROM anime_crossover_mark mark
  JOIN anime_source page
    ON page.provider = mark.page_provider AND page.address = mark.page_address
), franchise_pair AS (
  SELECT DISTINCT least(ge.from_id, ge.to_id) AS first_anime_id, greatest(ge.from_id, ge.to_id) AS second_anime_id
  FROM graph_edge ge
  WHERE ge.from_node_type = 'anime' AND ge.to_node_type = 'anime'
    AND ge.edge_type IN ('SEQUEL', 'PREQUEL', 'SIDE_STORY', 'PARENT_STORY', 'SUMMARY', 'FULL_STORY',
                         'SAME_FRANCHISE', 'SAME_SETTING')
)
SELECT pair.first_anime_id,
       pair.second_anime_id,
       EXISTS (
         SELECT 1
         FROM confirmed_franchise_link confirmed
         JOIN anime_source first_page
           ON first_page.provider = confirmed.first_page_provider AND first_page.address = confirmed.first_page_address
         JOIN anime_source second_page
           ON second_page.provider = confirmed.second_page_provider AND second_page.address = confirmed.second_page_address
         WHERE ((first_page.anime_id = pair.first_anime_id AND second_page.anime_id = pair.second_anime_id)
             OR (first_page.anime_id = pair.second_anime_id AND second_page.anime_id = pair.first_anime_id))
       ) AS is_confirmed
FROM franchise_pair pair
JOIN anime_visible first_work ON first_work.id = pair.first_anime_id
JOIN anime_visible second_work ON second_work.id = pair.second_anime_id
WHERE first_work.type NOT IN ('CM', 'PV') AND second_work.type NOT IN ('CM', 'PV')
  AND pair.first_anime_id NOT IN (SELECT anime_id FROM crossover_work)
  AND pair.second_anime_id NOT IN (SELECT anime_id FROM crossover_work)
  AND NOT EXISTS (
    SELECT 1
    FROM anime_related_anime relation
    JOIN anime_source target
      ON target.provider = relation.to_page_provider AND target.address = relation.to_page_address
    WHERE relation.relation_type = 'CROSSOVER'
      AND ((relation.from_anime_id = pair.first_anime_id AND target.anime_id = pair.second_anime_id)
        OR (relation.from_anime_id = pair.second_anime_id AND target.anime_id = pair.first_anime_id))
  );
```

`EnrichmentService.FindFranchiseLinkCandidates` runs the check on those rows with networkx's built-in graph functions ([`bridges`](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.bridges.bridges.html), [`bridge_components`](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.connectivity.edge_kcomponents.bridge_components.html), [`louvain_communities`](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.community.louvain.louvain_communities.html)). Over the whole enriched catalogue it took about a second. On that catalogue the single join found every wrong link verified so far that one link causes, and the sub-group pair found most of those several links cause. The logic, as tested:

```python
"""Find franchise links worth a reviewer's look, in one pass over the franchise links."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from uuid import UUID

import networkx
from networkx.algorithms.connectivity import bridge_components


@dataclass(frozen=True)
class FranchiseLink:
    """One row of ListFranchiseLinks."""

    first_anime_id: UUID
    second_anime_id: UUID
    is_confirmed: bool


@dataclass(frozen=True)
class SingleJoinCandidate:
    """A link that alone holds two parts of a group together."""

    link: FranchiseLink
    smaller_side_size: int


@dataclass(frozen=True)
class SubCommunityPairCandidate:
    """Two sub-communities of a large component and the links between them."""

    first_sub_community: frozenset[UUID]
    second_sub_community: frozenset[UUID]
    links: tuple[FranchiseLink, ...]


def build_franchise_graph(links: Iterable[FranchiseLink]) -> tuple[networkx.Graph, dict[frozenset[UUID], FranchiseLink]]:
    """Build the undirected graph of franchise links, and look up each link by its pair of works.

    Links are added in sorted order, since Louvain's sub-groups depend on the order of the graph's
    edges as well as on its seed.
    """
    graph = networkx.Graph()
    links_by_pair = {}
    for link in sorted(links, key=lambda link: (link.first_anime_id, link.second_anime_id)):
        graph.add_edge(link.first_anime_id, link.second_anime_id)
        links_by_pair[frozenset((link.first_anime_id, link.second_anime_id))] = link
    return graph, links_by_pair


def find_single_joins(
    graph: networkx.Graph, links_by_pair: dict[frozenset[UUID], FranchiseLink], min_side_size: int
) -> list[SingleJoinCandidate]:
    """Find every bridge whose smaller side has at least min_side_size works.

    The graph's 2-edge-connected blocks, joined by its bridges, form a forest (the bridge tree).
    Weighting each block by its number of works, one post-order walk per tree gives the size of
    the part below every bridge, so no bridge needs the graph copied or searched again.
    """
    blocks = [frozenset(block) for block in bridge_components(graph)]
    block_of_work = {work_id: number for number, block in enumerate(blocks) for work_id in block}
    bridge_tree = networkx.Graph()
    bridge_tree.add_nodes_from(range(len(blocks)))
    bridge_of_blocks = {}
    for first_anime_id, second_anime_id in networkx.bridges(graph):
        block_pair = frozenset((block_of_work[first_anime_id], block_of_work[second_anime_id]))
        bridge_tree.add_edge(*block_pair)
        bridge_of_blocks[block_pair] = links_by_pair[frozenset((first_anime_id, second_anime_id))]
    candidates = []
    for tree_blocks in networkx.connected_components(bridge_tree):
        root = next(iter(tree_blocks))
        tree_size = sum(len(blocks[number]) for number in tree_blocks)
        parent_of_block = networkx.dfs_predecessors(bridge_tree, root)
        size_below = defaultdict(int)
        for number in networkx.dfs_postorder_nodes(bridge_tree, root):
            size_below[number] += len(blocks[number])
            if number not in parent_of_block:
                continue
            size_below[parent_of_block[number]] += size_below[number]
            smaller_side_size = min(size_below[number], tree_size - size_below[number])
            link = bridge_of_blocks[frozenset((number, parent_of_block[number]))]
            if smaller_side_size >= min_side_size and not link.is_confirmed:
                candidates.append(SingleJoinCandidate(link, smaller_side_size))
    return sorted(candidates, key=lambda candidate: candidate.smaller_side_size, reverse=True)


def find_sub_community_pairs(
    graph: networkx.Graph, links_by_pair: dict[frozenset[UUID], FranchiseLink], large_component_size: int
) -> list[SubCommunityPairCandidate]:
    """Find, inside every component over large_component_size works, the links between Louvain sub-communities.

    The seed is fixed and the graph is built in sorted order, so the same links give the same
    sub-communities on every run.
    """
    candidates = []
    for franchise_component in networkx.connected_components(graph):
        if len(franchise_component) <= large_component_size:
            continue
        component_graph = graph.subgraph(franchise_component)
        sub_communities = [frozenset(members) for members in networkx.community.louvain_communities(component_graph, seed=1)]
        sub_community_of_work = {work_id: number for number, members in enumerate(sub_communities) for work_id in members}
        links_between = defaultdict(list)
        for first_anime_id, second_anime_id in component_graph.edges():
            first_number, second_number = sub_community_of_work[first_anime_id], sub_community_of_work[second_anime_id]
            link = links_by_pair[frozenset((first_anime_id, second_anime_id))]
            if first_number != second_number and not link.is_confirmed:
                links_between[(min(first_number, second_number), max(first_number, second_number))].append(link)
        for (first_number, second_number), links in links_between.items():
            candidates.append(SubCommunityPairCandidate(sub_communities[first_number], sub_communities[second_number], tuple(links)))
    return candidates


def find_franchise_link_candidates(
    links: Iterable[FranchiseLink], min_side_size: int, large_component_size: int
) -> tuple[list[SingleJoinCandidate], list[SubCommunityPairCandidate]]:
    """Find both kinds of candidate, leaving out links a reviewer already confirmed."""
    graph, links_by_pair = build_franchise_graph(links)
    return (
        find_single_joins(graph, links_by_pair, min_side_size),
        find_sub_community_pairs(graph, links_by_pair, large_component_size),
    )
```

### Reads

Graph reads are `PostgresService` methods. Their messages are defined when the knowledge graph project starts.

| Read | Method | Purpose |
|---|---|---|
| `neighbors` | `FindNeighbors` | One hop from a node |
| `k_hop` | `FindReachable` | Every node within a number of hops, each with its shortest depth |
| `path` | `FindPath` | How two nodes connect, shortest first |
| `compare` | `CompareEntities` | What two nodes of the same type share and where they differ |

Each read takes a start node with its type, the edge types to follow (the walk defaults when none are given), and **node filters** applied to the works it returns: work type, year range, status, and genre, tag or theme keys, matched through `anime_genre`, `anime_tag` and `anime_theme`. A filter narrows the results; it does not block the walk from passing through a work.

All reads share these rules:

- SQL is parameterized; no input is spliced into the query text.
- Hard caps on the server: at most 5 hops, 50 results and 50 neighbours per hop.
  - **Open point:** the `k_hop` query below does not apply the limit of 50 neighbours per hop. From a work of the largest studio, five hops take 137 ms without it and 56 ms with it. The limit also changes which works are found, so it needs a fixed order. (ECHO-252)
- A 2-second statement timeout, set with `SET LOCAL statement_timeout = '2s'` inside the read's own transaction, so it never stays on a pooled connection.
- Reads use `graph_edge`, which holds both directions of every edge, and skip deleted or unmerged entities through the `*_visible` views.
- Cycles are handled by PostgreSQL itself, never by a hand-written visited list. `k_hop` and `path` both use a recursive `UNION`, which discards rows that repeat an earlier result row, so each node is expanded once per depth ([PostgreSQL 19, Recursive Queries](https://www.postgresql.org/docs/19/queries-with.html#QUERIES-WITH-RECURSIVE)).
- `path` does not use the `CYCLE` clause. `CYCLE` stops a path from returning to a node, but the query still follows every path that repeats no node, and inside a large franchise that number grows too fast to finish.

Named reads serve pages directly and are built on the same edges: a work's franchise with its watch order (story links ordered by air date), a work's cast with roles, a company's works by role, and a work's related works with how many providers state each relation.

#### `neighbors`

```sql
-- FindNeighbors(start, start_type, edge_types, limit)
SELECT ge.to_id, ge.to_node_type, ge.edge_type
FROM graph_edge ge
WHERE ge.from_id = $1 AND ge.from_node_type = $2
  AND ge.edge_type = ANY($3)
LIMIT $4;
```

#### `k_hop`

```sql
-- FindReachable(start, start_type, edge_types, max_hops, limit)
-- UNION, not UNION ALL: PostgreSQL discards a row that repeats an earlier row, so each
-- (node, depth) pair is expanded once. The hop cap ends the recursion; cycles need no
-- tracking of their own.
WITH RECURSIVE reached_nodes(node_id, node_type, depth) AS (
  SELECT $1::uuid, $2::text, 0

  UNION

  SELECT ge.to_id, ge.to_node_type, r.depth + 1
  FROM reached_nodes r
  JOIN graph_edge ge ON ge.from_id = r.node_id AND ge.from_node_type = r.node_type
  WHERE r.depth < $4
    AND ge.edge_type = ANY($3)
)
SELECT node_id, node_type, min(depth) AS min_depth
FROM reached_nodes
WHERE node_id <> $1
GROUP BY node_id, node_type
ORDER BY min_depth, node_id
LIMIT $5;
```

Node filters are applied to the returned works with a join on `anime_visible` and the category tables.

#### `path`

`path` returns the shortest routes between two nodes in two steps. It first finds each node's shortest distance from the start, the same way `k_hop` does. It then walks back from the end, following only edges into a node one step closer to the start. The walk back can never loop, and it lists only shortest routes.

```sql
-- FindPath(start, start_type, end, end_type, edge_types, max_hops)
WITH RECURSIVE reached_nodes(node_id, node_type, depth) AS (
  SELECT $1::uuid, $2::text, 0

  UNION

  SELECT ge.to_id, ge.to_node_type, r.depth + 1
  FROM reached_nodes r
  JOIN graph_edge ge ON ge.from_id = r.node_id AND ge.from_node_type = r.node_type
  WHERE r.depth < $6
    AND NOT (r.node_id = $3 AND r.node_type = $4)   -- stop expanding at the end node
    AND ge.edge_type = ANY($5)
), shortest_depths AS (
  SELECT node_id, node_type, min(depth) AS depth
  FROM reached_nodes
  GROUP BY node_id, node_type
), reverse_paths(node_id, node_type, depth, node_path, edge_path) AS (
  SELECT s.node_id, s.node_type, s.depth, ARRAY[s.node_id], ARRAY[]::text[]
  FROM shortest_depths s
  WHERE s.node_id = $3 AND s.node_type = $4

  UNION ALL

  -- Each step goes to a node exactly one hop closer to the start, so the depth falls to 0
  SELECT ge.from_id, ge.from_node_type, b.depth - 1, ge.from_id || b.node_path, ge.edge_type || b.edge_path
  FROM reverse_paths b
  JOIN graph_edge ge ON ge.to_id = b.node_id AND ge.to_node_type = b.node_type AND ge.edge_type = ANY($5)
  JOIN shortest_depths s ON s.node_id = ge.from_id AND s.node_type = ge.from_node_type AND s.depth = b.depth - 1
  WHERE b.depth > 0
)
SELECT node_path, edge_path, cardinality(edge_path) AS hops
FROM reverse_paths
WHERE depth = 0
LIMIT 10;
```

The walk back reads `graph_edge_to_idx`. Both templates were run on PostgreSQL 18.7 over the whole enriched catalogue: `path` finds routes of up to five hops inside the largest franchises in tens of milliseconds, where a `CYCLE` version did not finish in ten minutes.

#### `compare`

`compare` takes two nodes of the same type and has two parts:

- **Field differences**, per node type: for works, `type`, `year`, `season`, `status`, `rating`, `episode_count` and `source_material` from `anime_visible`; for source material, `type`, `status`, `chapters` and `volumes`. The service marks each field as the same or different.
- **Shared links**, the same query for every node type:

```sql
-- CompareEntities, shared links: nodes both start nodes link to with the same edge type
SELECT g1.to_id, g1.to_node_type, g1.edge_type
FROM graph_edge g1
JOIN graph_edge g2
  ON g1.to_id = g2.to_id AND g1.to_node_type = g2.to_node_type AND g1.edge_type = g2.edge_type
WHERE g1.from_id = $1 AND g2.from_id = $2
  AND g1.from_node_type = $3 AND g2.from_node_type = $3;
```

For works, shared genres, tags and themes come from the category tables by the same kind of join.

### Open questions

- **Character-to-character relations.** Rivals, siblings, mentor and student. Providers barely supply them (AniList has a few types, MAL none), so they would be extracted by AI from character descriptions, and they change over a story. Whether to store one canonical relation per pair or relations per arc is undecided, so `character_relation` is not in the DDL yet. In a sample of 100 characters per provider, 84 on AniDB and 19 on aniSearch had relationships, and no list of them was found on the other four providers. AniDB has the most data, but its strict limits make it unreliable as the main source. This comes later, once these questions are settled. (ECHO-220)
- **People.** `person`, `anime_staff`, `character_voice` and `source_material_creator`, with staff and voice actors from MAL, AniList and AniDB (P-ECHO-20). A producer can be a person (`anime_staff`) or a company (`anime_company`); both are kept.
- **Episodes as nodes.** `episode_character` already links episodes to characters; episodes join the graph when an episode-level question needs them.
- **Graph walks with characters.** Measure `k_hop` and `path` again once character edges are loaded. With work and studio edges only (301,970 edges), five hops from a work of the largest studio took 137 ms and the slowest path 167 ms, against the 2 s limit. Popular characters may connect far more works.
- **Adult and hidden works in graph walks.** Check whether `k_hop` and `path` may pass through deleted, unmerged or adult works on the way to a visible one. The queries above do not filter the works in between. (ECHO-252)
- **Browse filters.** Measure `BrowseAnime` with rare filter combinations on the full catalogue, with and without adult works, before adding any filter index.
- **Listing franchise links.** Measure `ListFranchiseLinks` once `confirmed_franchise_link` holds real rows, since its lookup by the second page has no index.
- **Series inside a franchise.** Community detection finds sub-series such as Gundam's Universal Century and SEED lines. Whether they become a stored level below the franchise is decided with the franchise tables.

---

## Where Each Model Field Is Stored

Every field of the canonical models in `libs/common/src/common/models/anime.py` has one place. Fields marked *read* are not stored; they are read back from other tables.

~~Every name follows [[#Naming Rule]], so a field and its table or column share one name. (ECHO-133)~~

**`Anime`**
- Scalars → columns of `anime` with the same names, such as `is_nsfw` and `duration_seconds`. `month` → a month number.
- `popularity_members`, `total_scored_by` → `anime.popularity_members`, `anime.total_scored_by`. (ECHO-230, ECHO-237)
- `id` → `anime.id`, assigned when the work is first created.
- `entity_type` → *read*, always `anime`.
- `sources` → `anime_source`. `partial_sources` → `anime_partial_source`. ~~Each URL → `provider_page.source` of the linked page (ECHO-108).~~
- `synopsis` → `anime.synopsis`, from a correction or `anime_generated_text` only. In the agent design, from a correction or `anime_field_ai_value` only; see [[agent_service#Who writes an AI-only field|Agent Service]].
- `plot`, `setting`, `spoilers` → `anime.plot`, `anime.setting`, `anime.spoilers`, from a correction or `anime_field_ai_value` only. (ECHO-159)
- `atmosphere`, `mood` → `anime_atmosphere`, `anime_mood`, with the feel terms in `atmosphere` and `mood`. (ECHO-159)
- `score` → `score_weighted`, `score_mean`, `score_median`.
- `aired_dates` → `aired_from`, `aired_to`.
- `titles` → `anime_title`, keyed by a `language_code`. `synonyms` → `anime_synonym`.
- `country_of_origin` → `anime.country_of_origin`, a `country_code`.
- `genres`, `tags`, `demographics`, `content_warnings` → `anime_genre`, `anime_tag`, `anime_demographic`, `anime_content_warning`, each holding the key, with the word's label and rank in `genre`, `tag`, `demographic` and `content_warning`.
- `themes` → `anime_theme`, holding the key, with each theme's label, rank and description in `theme`. (~~ECHO-225~~)
- `opening_themes` and `ending_themes` → `anime_theme_song`, with `song_kind` `opening` or `ending`, and each song's ranges in `episodes`. (~~ECHO-190~~)
- `trailers` → `anime_trailer`, with each video's title and thumbnail in `trailer`.
- `external_sources` → `anime_external_source`, with each URL's platform and language in `external_source`.
- `streaming_sources` → `anime_streaming_source` and `anime_streaming_source_subtitle_language`, with each URL's platform in `external_source`.
- `images` → `anime_image` (types `cover`, `poster`, `banner`), with each image's place in its list in `position`. (~~ECHO-225~~)
- `statistics` → `anime_statistics`, one row per provider, and `anime_statistics_contextual_rank`, one row per ranking that provider gives. (~~ECHO-189~~)
- `companies` → `company`, `company_xref`, `anime_company`, one row per role.
- `broadcast` → `anime_broadcast`. `hiatus` → `anime_hiatus`, a row per start date, the current one having no `ended_at` (~~ECHO-224~~).
- `sections` → `anime_section`, later. (ECHO-221) Arcs → `anime_arc`, later. (ECHO-223)
- `related_anime` → `anime_related_anime`, by the target's page; the target work is found by the join.
- `related_source_material` → `source_material`, `source_material_xref`, `source_material_image`, `anime_related_source_material`.
- `production_staff` → people tables, planned last.

**`Episode`**
- Scalars → columns of `episode` with the same names, such as `aired_at`, `is_filler`, `is_recap` and `duration_seconds`.
- `title` → `episode.title`. It becomes `optional` in `anime.proto`, so an episode without a title is sent as missing and not as an empty title. (ECHO-230)
- `id` → `episode.id`, assigned when the episode is first created. `anime_id` → `episode.anime_id`.
- `entity_type` → *read*, always `episode`.
- `sources` → `episode_source`. ~~Each URL → `provider_page.source` of the linked page (ECHO-108).~~
- `titles` → `episode_title`, keyed by a `language_code`. `images` → `episode_image`. `streaming` → `episode_streaming`, with each URL's platform, the map's key, in `external_source`.
- `synopsis`, `spoilers` → `episode.synopsis` ~~(ECHO-161)~~, `episode.spoilers` (ECHO-159), from a correction or `episode_field_ai_value` only.
- `characters` → `episode_character`, by the character's page; the character is found by the join. Their voice actors → people tables, planned last.
- `staff` → people tables, planned last.
- `sections` → `episode_section`, later. (ECHO-221) The episode's arc → *read* from `anime_arc` by its number, later. (ECHO-223)

**`Character`**
- Scalars → columns of `character`.
- `id` → `character.id`, assigned when the character is first created.
- `entity_type` → *read*, always `character`.
- `sources` → `character_source`. ~~Each URL → `provider_page.source` of the linked page (ECHO-108).~~
- `roles`, `anime_ids` → *read* from `character_animeography`, joined to `anime_source`.
- `animeography` → `character_animeography`, each work held by its page.
- `mangaography` → `character_mangaography`, each manga or novel held by its provider identifier.
- `traits` → `character_trait`, holding the key, with the label and rank in `trait`. `name_variations` → `character_name_variation`. `nicknames` → `character_nickname`. `images` → `character_image`.
- `attributes` and `spoiler_attributes` become one list of fields → `character_fact`, with each field's name in `character_field` and spoilers marked per value. Sections → `character_section`. (ECHO-217) `spoilers` → `character.spoilers`, from a correction or `character_field_ai_value` only; see [[agent_service#Spoilers|Agent Service]]. (ECHO-159)
- `voice_actors` → people tables, planned last.

### Model changes this schema needs

- ~~**`Broadcast`**: typed fields. `day` becomes an ISO weekday, `time` merges into `jp_time` as a time, `timezone` becomes an IANA zone, and `sub_time` and `dub_time` become times. (ECHO-88)~~
- ~~**`AnimeHiatus`**: `hiatus_from` and `hiatus_until` become dates. (ECHO-88)~~
- ~~**Language and country codes**: every language field (`Anime.titles` and `Episode.titles` keys, `ExternalLink.language`, `StreamingEntry.subtitle_languages`, `VoiceActor.language`) holds a BCP 47 code, and `country_of_origin` an ISO 3166-1 alpha-2 code. The shared types `LanguageCode` and `CountryCode` in `libs/common` check and standardize the value with `langcodes`: a provider's `"Japanese"`, `ja_jp` or `jpn` becomes `ja`, and a word no code matches becomes `und` with a warning, as unmapped enum words fall back to `UNKNOWN`. (ECHO-133)~~
- **Genres, tags, demographics, content warnings and traits**: each is a `DefinedTerm` (`name`, `key`, `provider_rank`). A provider's record holds only the name; the merge adds the key every spelling of the word shares (`build_word_key`: case and punctuation folded, each part shortened with `inflect`, spaces ignored, plus a short hand-checked list for abbreviations and romanizations) and the rank of the spelling it kept. A content warning never joins another word only by ignoring spaces (`Watersports` and `Water Sports`). Reads give the word's one label as the name. Qdrant indexes `genres[].key` and the others, and embeds the names (~~ECHO-191~~).
  - **One rule, in one place.** `build_word_key` in the Enrichment Service joins spellings such as `Robot`, `Robots` and `robot`. Of the 2,789 different words in the dev cache, from all seven providers, 74 groups are joined only by its plural rule.
  - ~~**Each part is shortened until `inflect` changes nothing more** (C11), so `Virus` and `Viruses` share the key `viru`, and `Taxi` and `Taxis` the key `taxi`. The key identifies the word and is never shown, so it does not have to be a correct word. No plural is listed by hand. (ECHO-225)~~
  - ~~**A test pins the keys of known words**, so that a new version of the plural library cannot change them unnoticed. (ECHO-225)~~
  - ~~**Themes get a key and a rank** (C10), like the other kinds of word, and also hold a description. (ECHO-225)~~
  - **Other names for a word come later**, such as `shonen` for `shounen`. They help people find a word and never decide its key.
- **Character fields**: `Character` holds a list of `CharacterFact` (`field`, a `DefinedTerm`, and `values`). Each `CharacterFactValue` has `value`, `number_from`, `number_to`, `note` and `is_spoiler`. `Section` has `heading`, `body` and `is_spoiler`. (ECHO-217)
- **Codes in canonical form**: `LanguageCode` gives a canonical tag, so an extended form such as `zh-nan` becomes `nan` (RFC 5646 section 4.5), and `CountryCode` keeps only the 249 assigned ISO 3166-1 codes, which are the regions the IANA subtag registry assigns that CLDR gives an ISO numeric code and does not mark as a group of countries. So `ZZ`, `EU`, `UN` and `AC` are refused, and `UK` becomes `GB`. A provider that labels languages with country flags converts them in its own model through `standardize_flag_language`, which takes a country's main language from CLDR: aniSearch's `tw` becomes `zh-Hant` and Anime-Planet's `br` becomes `pt`. A Latin-letter title for a country (Kitsu's `en_cn`) becomes the romanized language, `zh-Latn`, as AniDB's `x-zht` does (~~ECHO-191~~).
- ~~**IDs**: `generate_entity_id` uses `uuid.uuid7()`. (ECHO-88)~~
- **IDs**: a merge must receive the existing ID and keep it; `merge_provider_records` currently derives `merged["id"]` from `merged_anime_id(merged["sources"])`.
- **Derived IDs**: `merged_anime_id` and the deterministic episode and character IDs are removed. (ECHO-123)
- ~~**AI fields**: `Anime` gains `plot`, `setting`, `atmosphere`, `mood` and `spoilers`, `Episode` gains `spoilers`, and `Character.spoilers` becomes text. (ECHO-159)~~
- ~~**`StaffMember.enhancement_status`**: removed, since it records matching progress, not data. (ECHO-88)~~
- ~~**`Statistics`**: its docstring no longer says the values are mapped by AI. (ECHO-88)~~
- ~~**Names**: `nsfw` → `is_nsfw`; `duration` → `duration_seconds` on `Anime` and `Episode`; `aired` → `aired_at`; `filler`, `recap` → `is_filler`, `is_recap`; `StreamingEntry.free`, `premium_required`, `dub_available` → `is_free`, `is_premium_required`, `has_dub`; `ContextualRank.all_time` → `is_all_time`; `TrailerEntry.thumbnail` → `thumbnail_source`; `EpisodeRange.start`, `end` → `range_start`, `range_end`, since `end` is a reserved word in SQL. The protos are renumbered without gaps. (ECHO-133)~~

---

## Migration Strategy

> **Linear:** ECHO-93

### Version Control

~~Migrations are `sqlx` migration files in `crates/postgres_db/migrations/`, the only place the schema is defined:~~
- ~~Timestamped migration files~~
- ~~Version tracking in the database by `sqlx migrate`~~
- ~~Queries checked against the migrated schema at build time~~

### Schema Evolution

**Adding a column**: safe when nullable or defaulted.
```sql
ALTER TABLE anime ADD COLUMN is_adult boolean;
```

**Adding a list field to a model**: a new detail table, keyed by the entity's ID.

**Adding an enum value**: one `INSERT` into its lookup table, in the same PR as the enum change.

**Adding an index**: built concurrently. `CREATE INDEX CONCURRENTLY` cannot run inside a transaction, so its migration file starts with `sqlx`'s `-- no-transaction` line and holds only that statement.
```sql
-- no-transaction
CREATE INDEX CONCURRENTLY anime_year_idx ON anime(year);
```

---

## Related Documentation

- [[postgres_integration_architecture_decision|PostgreSQL Architecture]] - Service design
- [[event_driven_architecture|Event-Driven Architecture]] - The outbox and NATS events
- [[event_schema_specification|Event Schema Specification]] - Events and gRPC messages
- [[update_service|Update Service]] - The workflows that write works

---

**Status**: Planned | **Last Updated**: 2026-12-29
