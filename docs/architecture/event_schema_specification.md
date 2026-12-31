---
title: Event Schema Specification
date: 2026-12-29
tags:
  - protobuf
  - events
  - schema
  - api
status: active
related:
  - "[[event_driven_architecture]]"
  - "[[update_service]]"
  - "[[postgres_integration_architecture_decision]]"
  - "[[Database Schema]]"
---

# Event Schema Specification

## Overview

This page defines the messages the services exchange:

- **Events** on NATS, which the PostgreSQL Service outbox sends after a commit. Every catalogue event is a thin notice holding an ID and a version, never the changed data. An anime event also holds one flag, `derived_flags_changed`. (ECHO-246)
- **gRPC methods** that Temporal activities, event consumers and the backend call. The data itself always travels over gRPC.

The domain types (`Anime`, `Episode`, `Character` and their enums) are defined once in `protos/shared_proto/v1/anime.proto`. Events and services import them and never redefine them.

| File                                                    | Package                 | Status                                                                                                        |
| ------------------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------- |
| `protos/shared_proto/v1/anime.proto`                    | `shared_proto.v1`       | Exists                                                                                                        |
| `protos/shared_proto/v1/merge.proto`                    | `shared_proto.v1`       | Exists                                                                                                        |
| `protos/enrichment_service/v1/enrichment_service.proto` | `enrichment_service.v1` | Exists, more methods planned, see [[#EnrichmentService]]                                                      |
| `protos/events/v1/events.proto`                         | `events.v1`             | Exists (`CatalogueEvent`, `AnimeStatusChangedNotification`, `EpisodeAiredNotification`)                       |
| `protos/postgres_service/v1/postgres_service.proto`     | `postgres_service.v1`   | Exists, more methods planned, see [[#PostgresService]]                                                        |
| `protos/agent_service/v1/agent_service.proto`           | `agent_service.v1`      | Exists with the review answer suggestions, natural-language search planned (ECHO-258)                         |
| `protos/shared_proto/v1/review_cases.proto`             | `shared_proto.v1`       | Exists                                                                                                        |
| `protos/vector_service/v1/vector_search.proto`          | `vector_service.v1`     | Exists, see [[vector_service\|Vector Service]] for the planned fields                                         |
| `protos/vector_service/v1/vector_admin.proto`           | `vector_service.v1`     | Exists                                                                                                        |
| `protos/update_service/v1/update_service.proto`         | `update_service.v1`     | Planned, see [[update_service\|Update Service]] (ECHO-238)                                                    |
| `protos/users_service/v1/users_service.proto`           | `users_service.v1`      | Planned, see [[users_service\|Users Service]] (ECHO-245)                                                      |

The planned changes are listed in [[echora_contracts#Planned Contract Changes|Schema Ownership & Contracts]].

## Catalogue Events

~~Works, episodes and characters are separate entities, each with its own refresh, so each has its own created, updated and deleted events. All of them use one message, and the subject says which entity and which change. They go to the `ANIME_EVENTS` stream. See [[event_driven_architecture#Thin Events|Thin Events]] for why they carry no data. (ECHO-90)~~

~~The subjects come from `event_bus::catalogue_subject`, and the Rust and Python types are generated from `events.proto` into `echora_protos::events_proto` and `libs/common/src/events_proto`. (ECHO-90)~~

```protobuf
// protos/events/v1/events.proto
syntax = "proto3";

package events.v1;

import "google/protobuf/timestamp.proto";
import "shared_proto/v1/anime.proto";

// A work, an episode or a character was created, changed or removed.
message CatalogueEvent {  // (ECHO-90)
  string event_id = 1;                       // outbox row ID, also the Nats-Msg-Id
  google.protobuf.Timestamp saved_at = 2;
  string entity_id = 3;                      // the anime, episode or character ID
  int64 version = 4;                         // the entity's version after this change
  optional string anime_id = 5;              // the episode's work, set on episode events only
  bool derived_flags_changed = 6;            // set on anime events only (ECHO-246)
}
```

| Subject             | Sent when                                           | Consumers                                                                    |
| ------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------- |
| ~~`anime.created`~~ | ~~A work is saved for the first time~~ | ~~Vector Service, later "recently added" and new-anime notifications (ECHO-98)~~ |
| ~~`anime.updated`~~ | ~~An existing work is saved with changes~~ | ~~Vector Service (ECHO-98)~~ |
| ~~`anime.deleted`~~ | ~~A work is removed, such as when merged into another~~ | ~~Vector Service (ECHO-107)~~ |
| ~~`episode.created`~~ | ~~An episode is saved for the first time~~ | ~~Vector Service (ECHO-103)~~ |
| ~~`episode.updated`~~ | ~~An existing episode is saved with changes~~ | ~~Vector Service (ECHO-103)~~ |
| ~~`episode.deleted`~~ | ~~An episode is removed~~ | ~~Vector Service (ECHO-103)~~ |
| ~~`character.created`~~ | ~~A character is saved for the first time~~ | ~~Vector Service (ECHO-104)~~ |
| ~~`character.updated`~~ | ~~An existing character is saved with changes~~ | ~~Vector Service (ECHO-104)~~ |
| `character.deleted` | A character is removed as a merged duplicate        | Vector Service (P-ECHO-23)                                                   |
| `character.deleted` | A character no work links to any more is removed    | Vector Service (ECHO-116)                                                    |

- ~~**Version.** Each save that changes an entity increases its `version` in the same transaction. A consumer stores the version it last handled and skips any event whose version is not newer. (ECHO-98)~~
- **`derived_flags_changed`.** Episodes and characters take their adult flag from their works, so a change to a work can change theirs without raising their versions. This flag tells the vector service to look at them. It is set when the work's adult flag changes, and always when the work is merged, deleted or restored. See [[event_driven_architecture#Adult flags of episodes and characters|Event-Driven Architecture]]. (ECHO-246)
- **Undoing a merge** sends a notice for both works, the one that comes back and the one it was merged into. The subject the users service listens to for this is not chosen yet. (ECHO-243)
- **Deletes.** A removed entity keeps its row with `deleted_at` set, and its `version` increases once more, so the delete event's version is newer than every update before it.
  - ~~`DeleteAnime` removes works this way. (ECHO-107)~~
  - ~~Episodes are removed this way. (ECHO-103)~~
  - Characters are removed this way, by the character merge and the cleanup job. (P-ECHO-23) (ECHO-116)
  - A consumer reads a deleted entity back like any other, and `Get*` answers `NOT_FOUND`, which confirms the delete. (ECHO-114)
- **Removing an episode.** A work's save removes an episode it does not list that has no page links, no list entries and no corrections, and sends `episode.deleted`. The soft-deleted episode keeps its ID and comes back, with `episode.created` at its next merge, when a provider lists its number again. See [[Database Schema#4. Writes and Deletes|Database Schema]]. (~~ECHO-117~~)

## Notification Events

Notification events carry what a notification shows, so the notification service can send a message without reading PostgreSQL. They come from the same outbox as catalogue events.

- ~~They go to the `NOTIFICATION_EVENTS` stream, which allows a per-message expiry. (ECHO-90)~~
- ~~The status notification is written by the work's save, in the same transaction as the status change. (ECHO-98)~~
- ~~The aired notification is written by `MarkEpisodeAired`, once, when episode tracking confirms the episode aired. (ECHO-103)~~
- ~~The relay sends each one with a 24-hour `Nats-TTL`, so a notification the service could not deliver within a day expires. (ECHO-106)~~

```protobuf
// Episode tracking confirmed an episode aired, through MarkEpisodeAired.
message EpisodeAiredNotification {  // (ECHO-90)
  string event_id = 1;
  google.protobuf.Timestamp saved_at = 2;
  string anime_id = 3;
  string anime_title = 4;
  string episode_id = 5;
  int32 episode_number = 6;
  google.protobuf.Timestamp aired_at = 7;
}

// A work changed airing status.
message AnimeStatusChangedNotification {  // (ECHO-90)
  string event_id = 1;
  google.protobuf.Timestamp saved_at = 2;
  string anime_id = 3;
  string anime_title = 4;
  shared_proto.v1.AnimeStatus previous_status = 5;
  shared_proto.v1.AnimeStatus current_status = 6;
}
```

| Subject                             | Message                          | Consumers                                 |
| ----------------------------------- | -------------------------------- | ----------------------------------------- |
| ~~`notification.episode.aired`~~ | ~~`EpisodeAiredNotification`~~ | ~~Notification Service (planned) (ECHO-103)~~ |
| ~~`notification.anime.status.changed`~~ | ~~`AnimeStatusChangedNotification`~~ | ~~Notification Service (planned) (ECHO-98)~~ |

The Notification Service that reads these subjects is planned. (P-ECHO-18)

Reminders before an episode airs are not catalogue changes and are not sent through the outbox. Their sender is decided with the notification service. (P-ECHO-18)

## gRPC Services

Every method called from a Temporal activity is safe to run twice, because Temporal retries a failed activity. See [[update_service#How a Refresh Runs|How a Refresh Runs]] for the order of the calls.

A failed call answers with a gRPC status and a machine-readable reason, never with an error message inside a successful response. See [[echora_contracts#Errors|Schema Ownership & Contracts]]. (ECHO-250)

### Shared messages

~~Several services exchange provider pages, corrections, generated text and entity references, the inputs and outputs of a merge, so these messages live in `shared_proto.v1`. No service proto imports another service's proto. (ECHO-97)~~

```protobuf
// protos/shared_proto/v1/merge.proto
syntax = "proto3";

package shared_proto.v1;

import "google/protobuf/any.proto";
import "google/protobuf/timestamp.proto";
import "shared_proto/v1/anime.proto";

// A provider page, named by provider, the entity type it describes (EntityType from
// anime.proto: ANIME, CHARACTER, EPISODE) and the page's address on that provider.
message PageKey {  // (ECHO-97) (ECHO-133)
  string provider = 1;                       // 'mal', 'anilist', ...
  EntityType entity_type = 2;
  string address = 3;                        // e.g. '21'
}

// A provider page with its URL and title: a provider-reported URL with its slug when one is
// known, or the provider's canonical page URL otherwise, and the title its provider gives it.
message PageSource {  // (ECHO-108)
  PageKey page_key = 1;
  string source = 2;                         // stored in provider_page.source; empty when no URL is known
  string title = 3;                          // stored in provider_page.title; a character page's name; empty when unknown
}

// One response of a page, exactly as the provider sent it.
message PageResponse {  // (ECHO-97)
  string request_name = 1;                   // e.g. 'main', 'characters', 'episodes_page_2'
  string content_type = 2;                   // 'application/json', 'text/html', 'application/xml'
  bytes body = 3;                            // exactly as the provider sent it; gRPC compresses it in transit
}

// A provider page as fetched. PostgreSQL compresses the bodies at rest; on the wire they are as received.
message StoredPage {  // (ECHO-97)
  PageKey page_key = 1;
  google.protobuf.Timestamp fetched_at = 2;
  bool is_dead = 3;                          // confirmed gone: by a reviewer, or automatically once trusted; StorePage refuses it
  repeated PageResponse responses = 4;
  bool is_not_found = 5;                     // this fetch got the provider's own "not found"; StorePage records it, keeping the old responses
}

// An approved change to one field, applied after every merge.
message FieldCorrection {  // (ECHO-98)
  string field_name = 1;                     // e.g. 'episode_count', 'broadcast.jp_time'
  google.protobuf.Any value = 2;             // the value as its own protobuf message
  string approved_by = 3;
  google.protobuf.Timestamp approved_at = 4;
}

// A list of terms, such as an AI value for atmosphere or mood, since protobuf has no list of its own.
message StringList {  // (ECHO-160)
  repeated string values = 1;
}

// What an ai_draft approval item shows the reviewer: every attempt of one field plus the exact
// run-time snapshot metadata for the candidate draft being approved (writer versions, optional
// judge versions — set iff that candidate draft ran through run_judge, unset if it failed before
// judging even when an earlier attempt was judged — and anime-only status/episode fields from
// prepare), copied verbatim on DecideApproval.
message AiDraftProposal {  // (ECHO-162)
  repeated AiDraftAttempt attempts = 1;      // the last only when the review policy sent it; every one when refused
  string model_name = 2;                     // canonical writer stored_model_name
  optional string judge_model_name = 3;      // canonical judge stored_model_name for the approved draft (paired with judge_prompt_version; unset if that draft was not judged)
  string prompt_version = 4;                 // per-field writer prompt hash
  optional string judge_prompt_version = 5;  // per-field judge prompt hash for the approved draft (paired with judge_model_name; unset if that draft was not judged)
  optional shared_proto.v1.AnimeStatus anime_status_at_write = 6;  // anime only
  optional int32 last_aired_episode_number_at_write = 7;           // anime only
  optional int64 expected_ai_value_id = 8;   // set on rewrites; DecideApproval fails with FAILED_PRECONDITION on mismatch
}

message AiDraftAttempt {  // (ECHO-162)
  google.protobuf.Any value = 1;
  repeated string source_urls = 2;
  repeated string proposed_terms = 3;       // atmosphere and mood only
  repeated CriterionFailure criterion_failures = 4;  // the judge's failures in this attempt
}

message CriterionFailure {  // (ECHO-162)
  string criterion = 1;                      // e.g. 'unsupported_claims'
  string failing_text = 2;
  string failure_reason = 3;
}

// An episode a work lists, with its ID once assigned.
message EpisodeReference {  // (ECHO-105)
  string episode_id = 1;                     // existing ID, or a new UUIDv7 from the merge
  int32 episode_number = 2;
  string title = 3;
  repeated PageSource page_sources = 4;      // each page the work's lists name, with the URL they link it by (ECHO-108)
  repeated EpisodeListEntry list_entries = 5;  // what each provider's work page says about it
}

// One provider's facts about an episode, sliced out of the work's page by the work's merge.
// Most providers list episodes only inside the work's responses.
message EpisodeListEntry {  // (ECHO-105)
  string provider = 1;                       // 'mal', 'anilist', ...
  optional string title = 2;
  optional google.protobuf.Timestamp aired_at = 3;
  optional int32 duration_seconds = 4;
  optional bool is_filler = 5;
  optional bool is_recap = 6;
}

// One provider's own statement that the work relates to a target page, with the type that
// provider gave. The read groups statements by the work holding each page and shows one type per work.
message RelationClaim {  // (ECHO-102) (~~ECHO-187~~)
  string provider = 1;                       // 'mal', 'anilist', ...
  AnimeRelationType relation_type = 2;
  PageKey target_page = 3;
  string source = 4;                         // the target page's URL as the provider gave it
  string title = 5;                          // the target's title as the provider gave it; empty when unknown
}
```

~~`PageKey` holds the same three parts as the page key string `libs/work_matching` uses, `provider:kind:id` such as `mal:anime:21`, with `kind` named `entity_type` and `id` named `address`. Manga pages (`mal:manga:13`) are not fetched as provider pages; they identify source material through `source_material_xref`. (ECHO-97)~~

~~`FieldCorrection.value` is a `google.protobuf.Any`: the type URL names the value's message and the bytes hold it. PostgreSQL stores the two as `value_message` and `value` (see [[Database Schema#Approval, Corrections, AI Values and Outbox|Database Schema]]). (ECHO-98)~~

PostgreSQL will store a corrected value as plain text, such as `2009` or `FINISHED`, and who approved it as a kind and an ID. The merge needs typed values, so the text is turned into the field's type before it is applied, in the PostgreSQL Service or in the merge. The loads return current corrections only. (ECHO-132) A word and synonym edit is carried in `LoadAnimeResponse` and `MergeAnimeRequest` beside the corrections, and the `Anime` message does not change. (ECHO-219)

### EnrichmentService

The enrichment service owns everything enrichment does. It holds no data between calls. A caller passes in what a method needs and stores what it returns.

```protobuf
import "google/protobuf/duration.proto";

service EnrichmentService {
  rpc Health(HealthRequest) returns (HealthResponse);                    // exists
  rpc RunPipeline(RunPipelineRequest) returns (RunPipelineResponse);    // exists, replaced by the methods below; removed before any shared deployment (ECHO-123)
  // Fetch one provider page, as received. Nothing is mapped.
  rpc FetchPage(FetchPageRequest) returns (FetchPageResponse);  // (ECHO-99)
  // Map a work's stored pages, merge them, then apply corrections and AI text.
  rpc MergeAnime(MergeAnimeRequest) returns (MergeAnimeResponse);  // (ECHO-105)
  rpc MergeEpisode(MergeEpisodeRequest) returns (MergeEpisodeResponse);  // (ECHO-109)
  rpc MergeCharacter(MergeCharacterRequest) returns (MergeCharacterResponse);  // (ECHO-110)
  // Read the provider texts stored pages hold, for the Agent Service. Nothing is fetched or stored.
  rpc ReadProviderTexts(ReadProviderTextsRequest) returns (ReadProviderTextsResponse);  // (ECHO-164)
  // Find franchise links worth a reviewer's look. The links stream in; the candidates come back.
  // Messages are defined with the knowledge graph project.
  rpc FindFranchiseLinkCandidates(stream FindFranchiseLinkCandidatesRequest) returns (FindFranchiseLinkCandidatesResponse);  // (P-ECHO-22)
}

message FetchPageRequest {  // (ECHO-99)
  shared_proto.v1.PageKey page_key = 1;
  google.protobuf.Duration max_age = 2;      // the response cache answers only with a younger response; 0 always fetches
}

message FetchPageResponse {  // (ECHO-99)
  shared_proto.v1.StoredPage page = 1;
}

message MergeAnimeRequest {  // (ECHO-105)
  string anime_id = 1;                                        // the work's existing ID
  repeated shared_proto.v1.StoredPage source_pages = 2;
  repeated shared_proto.v1.PageKey partial_source_pages = 3;  // linked, not merged
  repeated shared_proto.v1.FieldCorrection corrections = 4;   // never of an AI-only field (ECHO-161)
  repeated shared_proto.v1.EpisodeReference known_episodes = 5;
}

message MergeAnimeResponse {  // (ECHO-105)
  shared_proto.v1.Anime anime = 1;
  repeated shared_proto.v1.EpisodeReference episodes = 2;     // every episode the pages list
  repeated shared_proto.v1.RelationClaim relation_claims = 3;  // each provider's related links; anime.related_anime stays empty (ECHO-105) (~~ECHO-187~~)
  string provider_synopses_hash = 4;                           // SHA-256 of sorted non-empty provider synopses (ECHO-105)
  repeated shared_proto.v1.PageSource page_sources = 5;        // URL of each source page; a partial source's URL comes from its owner's merge (ECHO-108)
}

message MergeEpisodeRequest {  // (ECHO-109)
  string episode_id = 1;
  string anime_id = 2;
  repeated shared_proto.v1.StoredPage source_pages = 3;          // from LoadEpisodeResponse ~~(ECHO-176)~~
  repeated shared_proto.v1.FieldCorrection corrections = 4;
  repeated shared_proto.v1.EpisodeListEntry list_entries = 5;  // merged with the pages, so an episode with no page of its own still merges
  int32 episode_number = 6;                                    // from LoadEpisodeResponse (ECHO-108)
}

message MergeEpisodeResponse {  // (ECHO-109)
  shared_proto.v1.Episode episode = 1;
  repeated shared_proto.v1.PageSource page_sources = 2;  // canonical URL of each linked page (ECHO-108)
}

message MergeCharacterRequest {  // (ECHO-110)
  string character_id = 1;
  repeated shared_proto.v1.StoredPage source_pages = 2;          // from LoadCharacterResponse ~~(ECHO-176)~~
  repeated shared_proto.v1.FieldCorrection corrections = 3;
}

message MergeCharacterResponse {  // (ECHO-110)
  shared_proto.v1.Character character = 1;
  repeated shared_proto.v1.PageSource page_sources = 2;  // canonical URL of each linked page (ECHO-108)
}

message ReadProviderTextsRequest {  // (ECHO-164)
  shared_proto.v1.EntityType entity_type = 1;
  repeated shared_proto.v1.StoredPage pages = 2;           // the main responses ListEntityPageResponses returns
}

message ReadProviderTextsResponse {  // (ECHO-164)
  repeated ProviderText provider_texts = 1;
}

// One text a provider's page holds, which the copy check and the judge read and the writer never sees.
message ProviderText {  // (ECHO-164)
  string provider = 1;                       // e.g. 'mal', as the page key names it
  string field_name = 2;                     // the canonical field it maps to: 'synopsis', 'description', 'spoilers'
  string text = 3;
}
```

- ~~**Mapping happens in the merge.** `MergeAnime` runs each provider's mapper on the stored responses, merges the results with `merge_provider_records` from `libs/enrichment`, then applies the corrections. (ECHO-105)~~
  - ~~Nothing mapped is stored, because the fetchers return pages as received. AniList and Kitsu move first. (ECHO-89)~~
  - ~~MAL, Anime-Planet and aniSearch follow. (ECHO-94)~~
  - ~~AniDB, AnimeSchedule and Syoboi follow. (ECHO-99)~~
- ~~**IDs are assigned at the merge.** The work's ID is passed in. An episode the pages list keeps its ID when `known_episodes` already has it, matched by page key or episode number. One the work has never listed gets a new UUIDv7. (ECHO-105)~~ A work's merge lists no characters: a character comes from the character list and is created by `CreateCharacter`. (ECHO-135)
- ~~**The merges write no AI-only field.** A work's, episode's and character's merge leaves `synopsis`, `plot`, `setting`, `spoilers`, the feel terms and a character's `description` empty, and `LoadAnime`, `LoadEpisode` and `LoadCharacter` leave out corrections of those fields. Each comes from a correction, else its AI value, written by the method that decides it, see [[agent_service#Who writes an AI-only field|Agent Service]]. (ECHO-161)~~
- ~~The work's `sources` and `partial_sources` come from the page links, so the merge no longer reads the offline database entry. (ECHO-105)~~

### AgentService

The Agent Service has no method for writing a field. A refresh starts `RunAgentBranchWorkflow` on the `agent-service` queue, and the workflows read their input and save their output through the PostgreSQL Service, so nothing calls the Agent Service to fill a field. It serves gRPC health, the review answer suggestions `JudgeOpenCases` and `SuggestPageAnswers` (ECHO-137), whose answers are saved through the PostgreSQL Service's `SavePagePairJudgments` and read with `ListPagePairJudgments` (ECHO-169), and natural-language search through one method, `Discover`, whose `scope` says whether to look for works, characters or episodes (ECHO-258). Character attributes come as more agent branches. See [[agent_service|Agent Service]]. (ECHO-91)

```protobuf
// protos/agent_service/v1/agent_service.proto
service AgentService {
  rpc SuggestPageAnswers(SuggestPageAnswersRequest) returns (SuggestPageAnswersResponse);  // (ECHO-137)
  rpc JudgeOpenCases(JudgeOpenCasesRequest) returns (JudgeOpenCasesResponse);              // (ECHO-137)
}

message SuggestPageAnswersRequest {  // (ECHO-137)
  shared_proto.v1.ReviewCase review_case = 1;
}

message PageAnswerSuggestion {  // (ECHO-137)
  string page_key = 1;
  string answer_word = 2;                    // the place as a review answer writes it
  double score = 3;                          // from 0.7 to 1, its least sure answer
}

message SuggestPageAnswersResponse {  // (ECHO-137)
  repeated PageAnswerSuggestion page_suggestions = 1;  // sorted by page key; empty for an answered case
}

message JudgeOpenCasesRequest {  // (ECHO-137)
  repeated shared_proto.v1.ReviewCase review_cases = 1;
  map<string, string> synopses_by_page_key = 2;  // only the paired pages, placeholders left out
}

message JudgeOpenCasesResponse {  // (ECHO-137); input_token_count removed (ECHO-169)
  int32 judged_pair_count = 1;
  int32 failed_pair_count = 2;
}
```

### PostgresService

The PostgreSQL Service is the only owner of the database. It stores and returns data and never calls another service.

```protobuf
// protos/postgres_service/v1/postgres_service.proto
service PostgresService {
  // Pages
  rpc StorePage(StorePageRequest) returns (StorePageResponse);  // (ECHO-97)

  // Works
  rpc LoadAnime(LoadAnimeRequest) returns (LoadAnimeResponse);  // (ECHO-98)
  rpc SaveAnime(SaveAnimeRequest) returns (SaveAnimeResponse);  // (ECHO-98)

  // Episodes and characters
  rpc LoadEpisode(LoadEpisodeRequest) returns (LoadEpisodeResponse);  // (ECHO-103)
  rpc SaveEpisode(SaveEpisodeRequest) returns (SaveEpisodeResponse);  // (ECHO-103)
  rpc LoadCharacter(LoadCharacterRequest) returns (LoadCharacterResponse);  // (ECHO-104)
  rpc SaveCharacter(SaveCharacterRequest) returns (SaveCharacterResponse);  // (ECHO-104)
  rpc CreateCharacter(CreateCharacterRequest) returns (CreateCharacterResponse);  // (ECHO-135)

  // Work creation, page links and soft-deletion
  rpc FindEntitiesByPages(FindEntitiesByPagesRequest) returns (FindEntitiesByPagesResponse);  // ~~(ECHO-107)~~
  rpc ListAnimeSourcePages(ListAnimeSourcePagesRequest) returns (ListAnimeSourcePagesResponse);  // ~~(ECHO-120)~~
  rpc CreateAnime(CreateAnimeRequest) returns (CreateAnimeResponse);  // ~~(ECHO-107)~~
  rpc RelinkPages(RelinkPagesRequest) returns (RelinkPagesResponse);  // ~~(ECHO-107)~~
  rpc DeleteAnime(DeleteAnimeRequest) returns (DeleteAnimeResponse);  // ~~(ECHO-107)~~

  // What is due
  rpc LoadRefreshState(LoadRefreshStateRequest) returns (LoadRefreshStateResponse);  // ~~(ECHO-108)~~ ~~(ECHO-176)~~
  rpc RecordRefresh(RecordRefreshRequest) returns (RecordRefreshResponse);  // ~~(ECHO-108)~~
  rpc ListDueEntities(ListDueEntitiesRequest) returns (ListDueEntitiesResponse);  // ~~(ECHO-108)~~ ~~(ECHO-176)~~
  rpc ListUpcomingEpisodes(ListUpcomingEpisodesRequest) returns (ListUpcomingEpisodesResponse);  // ~~(ECHO-108)~~
  rpc GetEpisodeAiring(GetEpisodeAiringRequest) returns (GetEpisodeAiringResponse);  // (~~ECHO-118~~)
  rpc ListRequestedMerges(ListRequestedMergesRequest) returns (ListRequestedMergesResponse);  // ~~(ECHO-108)~~
  rpc MarkEpisodeAired(MarkEpisodeAiredRequest) returns (MarkEpisodeAiredResponse);  // (ECHO-103)

  // AI values and feel terms, for the Agent Service's workflows
  rpc ListEntityFieldStates(ListEntityFieldStatesRequest) returns (ListEntityFieldStatesResponse);  // (ECHO-162)
  rpc ListCharacterWorks(ListCharacterWorksRequest) returns (ListCharacterWorksResponse);  // (ECHO-162)
  rpc ListEntityPageResponses(ListEntityPageResponsesRequest) returns (ListEntityPageResponsesResponse);  // (ECHO-162)
  rpc ListFeelTerms(ListFeelTermsRequest) returns (ListFeelTermsResponse);  // (ECHO-162)
  rpc SaveAiFieldOutcomes(SaveAiFieldOutcomesRequest) returns (SaveAiFieldOutcomesResponse);  // (ECHO-162)
  rpc ClearAiFieldValues(ClearAiFieldValuesRequest) returns (ClearAiFieldValuesResponse);  // designed now; built when first needed
  rpc ListFeelProposals(ListFeelProposalsRequest) returns (ListFeelProposalsResponse);  // (ECHO-163)
  rpc AssignFeelTerms(AssignFeelTermsRequest) returns (AssignFeelTermsResponse);  // (ECHO-163)
  rpc CreateFeelTermReviews(CreateFeelTermReviewsRequest) returns (CreateFeelTermReviewsResponse);  // (ECHO-163)
  rpc AddFeelTerms(AddFeelTermsRequest) returns (AddFeelTermsResponse);  // (ECHO-163)
  rpc ListEntitiesForAgentFill(ListEntitiesForAgentFillRequest) returns (ListEntitiesForAgentFillResponse);  // (ECHO-162)

  // Page pair judgments, for the Agent Service's review answer suggestions
  rpc SavePagePairJudgments(SavePagePairJudgmentsRequest) returns (SavePagePairJudgmentsResponse);  // (ECHO-169)
  rpc ListPagePairJudgments(ListPagePairJudgmentsRequest) returns (ListPagePairJudgmentsResponse);  // (ECHO-169)

  // Reads, for event consumers and the backend
  rpc GetAnime(GetAnimeRequest) returns (GetAnimeResponse);  // ~~(ECHO-108)~~
  rpc GetEpisode(GetEpisodeRequest) returns (GetEpisodeResponse);  // ~~(ECHO-108)~~
  rpc ListEpisodes(ListEpisodesRequest) returns (ListEpisodesResponse);  // ~~(ECHO-108)~~
  rpc GetCharacter(GetCharacterRequest) returns (GetCharacterResponse);  // ~~(ECHO-108)~~
  rpc ListEntityVersions(ListEntityVersionsRequest) returns (ListEntityVersionsResponse);  // ~~(ECHO-108)~~

  // Reads for the pages the frontend shows; messages are in the PostgreSQL Service page
  rpc GetAnimeDetail(GetAnimeDetailRequest) returns (GetAnimeDetailResponse);  // (ECHO-246)
  rpc GetAnimeRedirect(GetAnimeRedirectRequest) returns (GetAnimeRedirectResponse);  // (ECHO-246)
  rpc ListAnimeByIds(ListAnimeByIdsRequest) returns (ListAnimeByIdsResponse);  // (ECHO-246)
  rpc ListAnimeEpisodes(ListAnimeEpisodesRequest) returns (ListAnimeEpisodesResponse);  // (ECHO-246)
  rpc ListAnimeCharacters(ListAnimeCharactersRequest) returns (ListAnimeCharactersResponse);  // (ECHO-246)
  rpc BrowseAnime(BrowseAnimeRequest) returns (BrowseAnimeResponse);  // (ECHO-244)
  rpc ListFilterFacets(ListFilterFacetsRequest) returns (ListFilterFacetsResponse);  // (ECHO-244)
  rpc ListAiringSchedule(ListAiringScheduleRequest) returns (ListAiringScheduleResponse);  // (ECHO-244)
  rpc ResolveCompanyIds(ResolveCompanyIdsRequest) returns (ResolveCompanyIdsResponse);  // (ECHO-244)
  rpc SuggestAnimeTitles(SuggestAnimeTitlesRequest) returns (SuggestAnimeTitlesResponse);  // (ECHO-284)
  rpc SearchCompanies(SearchCompaniesRequest) returns (SearchCompaniesResponse);  // (ECHO-284)

  // Undoing a merge of two works
  rpc UnmergeAnime(UnmergeAnimeRequest) returns (UnmergeAnimeResponse);  // (ECHO-243)

  // Mirrored images
  rpc RecordMirroredImage(RecordMirroredImageRequest) returns (RecordMirroredImageResponse);  // (ECHO-248)

  // Budgeted providers
  rpc ListDuePages(ListDuePagesRequest) returns (ListDuePagesResponse);  // ~~(ECHO-108)~~

  // Knowledge graph reads, for the backend and the Agent Service; messages defined with that project
  rpc FindNeighbors(FindNeighborsRequest) returns (GraphNodesResponse);  // (P-ECHO-22)
  rpc FindReachable(FindReachableRequest) returns (GraphNodesResponse);  // (P-ECHO-22)
  rpc FindPath(FindPathRequest) returns (GraphPathsResponse);  // (P-ECHO-22)
  rpc CompareEntities(CompareEntitiesRequest) returns (CompareEntitiesResponse);  // (P-ECHO-22)

  // Franchise link check; messages defined with the knowledge graph project
  rpc ListFranchiseLinks(ListFranchiseLinksRequest) returns (stream ListFranchiseLinksResponse);  // (P-ECHO-22)
  rpc CreateLinkCheckApprovals(CreateLinkCheckApprovalsRequest) returns (CreateLinkCheckApprovalsResponse);  // (P-ECHO-22)

  // Reviewers' decisions
  rpc DecideApproval(DecideApprovalRequest) returns (DecideApprovalResponse);  // ~~(ECHO-131)~~

  // Corrections kept in the repository; messages defined with the approval queue
  rpc ExportCorrections(ExportCorrectionsRequest) returns (stream ExportCorrectionsResponse);  // (P-ECHO-15)
  rpc ImportCorrections(stream ImportCorrectionsRequest) returns (ImportCorrectionsResponse);  // (P-ECHO-15)
}

message StorePageRequest {  // (ECHO-97)
  shared_proto.v1.StoredPage page = 1;
}

message StorePageResponse {  // (ECHO-97)
  bool has_changed = 1;                      // false when the responses matched, or the fetch was older
}

message LoadAnimeRequest {  // (ECHO-98)
  string anime_id = 1;
}

message LoadAnimeResponse {  // (ECHO-98)
  int64 version = 1;                         // passed back to SaveAnime as expected_version
  repeated shared_proto.v1.StoredPage source_pages = 2;
  repeated shared_proto.v1.PageKey partial_source_pages = 3;
  repeated shared_proto.v1.FieldCorrection corrections = 4;
  repeated shared_proto.v1.EpisodeReference known_episodes = 5;      // undeleted episodes, then soft-deleted ones, so the merge keeps their IDs (ECHO-103) (~~ECHO-117~~)
}

message SaveAnimeRequest {  // (ECHO-98)
  string anime_id = 1;
  int64 expected_version = 2;
  shared_proto.v1.Anime anime = 3;           // an anime.id that is set must equal anime_id, else INVALID_ARGUMENT ~~(ECHO-176)~~
  int32 merge_version = 4;                   // the mapping and merge code that produced the save; must be positive (> 0), else INVALID_ARGUMENT (~~ECHO-111~~)
  repeated shared_proto.v1.RelationClaim relation_claims = 5;  // stored in anime_related_anime; anime.related_anime must be empty (ECHO-102) (ECHO-133) (~~ECHO-187~~)
  repeated shared_proto.v1.EpisodeReference episodes = 6;      // (ECHO-103)
  repeated shared_proto.v1.PageSource page_sources = 7;        // from MergeAnimeResponse (ECHO-108)
}

message SaveAnimeResponse {  // (ECHO-98)
  bool has_changed = 1;
  int64 version = 2;
  repeated string created_episode_ids = 3;   // episodes to refresh next (ECHO-103)
  repeated string updated_episode_ids = 4;   // existing episodes whose list entries changed (ECHO-103)
}

message LoadEpisodeRequest {  // (ECHO-103)
  string episode_id = 1;
}

message LoadEpisodeResponse {  // (ECHO-103)
  int64 version = 1;
  string anime_id = 2;
  repeated shared_proto.v1.StoredPage source_pages = 3;  // the episode's fetched source pages ~~(ECHO-176)~~
  repeated shared_proto.v1.FieldCorrection corrections = 4;
  repeated shared_proto.v1.EpisodeListEntry list_entries = 5;
  int32 episode_number = 6;                  // the number the work's list assigned; the merge keeps it (ECHO-108)
}

message SaveEpisodeRequest {  // (ECHO-103)
  string episode_id = 1;
  int64 expected_version = 2;
  shared_proto.v1.Episode episode = 3;       // an episode.id that is set must equal episode_id, else INVALID_ARGUMENT ~~(ECHO-176)~~
  int32 merge_version = 4;
  repeated shared_proto.v1.PageSource page_sources = 5;  // from MergeEpisodeResponse (ECHO-108)
}

message LoadCharacterRequest {  // (ECHO-104)
  string character_id = 1;
}

message LoadCharacterResponse {  // (ECHO-104)
  int64 version = 1;
  repeated shared_proto.v1.StoredPage source_pages = 2;  // the character's fetched source pages ~~(ECHO-176)~~
  repeated shared_proto.v1.FieldCorrection corrections = 3;
}

message SaveCharacterRequest {  // (ECHO-104)
  string character_id = 1;
  int64 expected_version = 2;
  shared_proto.v1.Character character = 3;   // a character.id that is set must equal character_id, else INVALID_ARGUMENT ~~(ECHO-176)~~
  int32 merge_version = 4;
  repeated shared_proto.v1.PageSource page_sources = 5;  // from MergeCharacterResponse (ECHO-108)
}

// Every RPC has its own request and response, since buf's STANDARD lint
// (RPC_REQUEST_STANDARD_NAME, RPC_RESPONSE_STANDARD_NAME, RPC_REQUEST_RESPONSE_UNIQUE)
// refuses a shared one. Fields several RPCs need live in one shared message they wrap,
// such as VisibleEpisode. (ECHO-90) ~~(ECHO-176)~~
message SaveEpisodeResponse {  // (ECHO-103)
  bool has_changed = 1;
  int64 version = 2;
}

message SaveCharacterResponse {  // (ECHO-104)
  bool has_changed = 1;
  int64 version = 2;
}

message CreateCharacterRequest {  // (ECHO-135)
  string name = 1;                           // from the character list, until the first merge
  repeated shared_proto.v1.PageKey page_keys = 2;
}

message CreateCharacterResponse {  // (ECHO-135)
  string character_id = 1;                   // the new character, or the one that already held a page
  bool is_created = 2;
}

message DeleteAnimeResponse {  // ~~(ECHO-107)~~
  bool has_changed = 1;                      // false on an idempotent retry (same merged_into_anime_id and stored version == expected_version + 1)
  int64 version = 2;
}

message FindEntitiesByPagesRequest {  // ~~(ECHO-107)~~
  repeated shared_proto.v1.PageKey page_keys = 1;
}

message FindEntitiesByPagesResponse {  // ~~(ECHO-107)~~
  repeated PageOwner page_owners = 1;        // only the pages already linked to undeleted anime, episode or character entities
}

message PageOwner {  // ~~(ECHO-107)~~
  shared_proto.v1.PageKey page_key = 1;
  string entity_id = 2;
  bool is_partial_source = 3;
  int64 version = 4;                         // the entity's current version, which DeleteAnime needs as expected_version
}

message ListAnimeSourcePagesRequest {  // ~~(ECHO-120)~~
  repeated string anime_ids = 1;             // 1 to 1,000 works
}

message ListAnimeSourcePagesResponse {  // ~~(ECHO-120)~~
  repeated AnimeSourcePage source_pages = 1; // a deleted or unknown work has none
}

message AnimeSourcePage {  // ~~(ECHO-120)~~
  string anime_id = 1;
  shared_proto.v1.PageKey page_key = 2;
  bool is_missing_or_dead = 3;               // provider_page.is_dead OR missing_since IS NOT NULL
}

message CreateAnimeRequest {  // ~~(ECHO-107)~~
  repeated NewAnime new_works = 1;
}

message NewAnime {  // ~~(ECHO-107)~~
  string anime_id = 1;                       // a new UUIDv7, assigned by the caller
  repeated shared_proto.v1.PageKey source_pages = 2;
  repeated shared_proto.v1.PageKey partial_source_pages = 3;
}

message CreateAnimeResponse {  // ~~(ECHO-107)~~
  repeated string created_anime_ids = 1;     // works already created by an earlier attempt are left out
}

message RelinkPagesRequest {  // ~~(ECHO-107)~~
  repeated PageMove page_moves = 1;
  repeated PageRename page_renames = 2;      // ~~(ECHO-120)~~
  repeated string create_anime_ids = 3;      // ~~(ECHO-120)~~ UUIDv7s created atomically for pure splits
}

message PageRename {  // ~~(ECHO-120)~~
  shared_proto.v1.PageKey old_page_key = 1;  // the address the provider no longer uses
  shared_proto.v1.PageKey new_page_key = 2;  // same provider and entity type
}

message PageMove {  // ~~(ECHO-107)~~
  shared_proto.v1.PageKey page_key = 1;
  string from_anime_id = 2;                  // empty when linking an unowned page to to_anime_id
  string to_anime_id = 3;
  bool is_partial_source = 4;
}

message RelinkPagesResponse {  // ~~(ECHO-107)~~
  repeated string affected_anime_ids = 1;    // works to merge again
}

message DeleteAnimeRequest {  // ~~(ECHO-107)~~
  string anime_id = 1;
  int64 expected_version = 2;
  optional string merged_into_anime_id = 3;
}

message ListDueEntitiesRequest {  // ~~(ECHO-108)~~ ~~(ECHO-176)~~
  shared_proto.v1.EntityType entity_type = 1;    // UNSPECIFIED is INVALID_ARGUMENT
  google.protobuf.Timestamp due_before = 2;      // the sweep's fixed cutoff, compared with next_refresh_at; required
  int32 on_demand_refresh_age_years = 3;         // ON_DEMAND_REFRESH_AGE_YEARS: entities first aired longer ago refresh only when opened; 0 to 1000
  int32 page_size = 4;                           // 1 to 1000
  optional DueCursor previous_page_cursor = 5;   // the previous page's last row; unset on the first page
  int32 merge_version = 6;                       // the current merge code; entities merged by older code are due whatever their age, once per sweep
}

// The last row of a due page: where the next page starts in (next_refresh_at, id) order.
message DueCursor {  // ~~(ECHO-176)~~ (~~ECHO-117~~)
  optional google.protobuf.Timestamp next_refresh_at = 1;  // unset when that row was due now; sent back to the microsecond, as returned
  string entity_id = 2;                                    // required, so a time is never sent without its row
}

message ListDueEntitiesResponse {  // ~~(ECHO-176)~~
  repeated DueEntity entities = 1;               // in (next_refresh_at, id) order
}

message DueEntity {  // (ECHO-108)
  string entity_id = 1;
  optional google.protobuf.Timestamp next_refresh_at = 2;  // unset when due now
}

message ListUpcomingEpisodesRequest {  // (ECHO-108)
  int32 window_days = 1;                     // 0 to 36500
  int32 retry_days = 2;                      // 0 to 36500 (~~ECHO-118~~)
}

message ListUpcomingEpisodesResponse {  // (ECHO-108)
  repeated UpcomingEpisode episodes = 1;
}

message UpcomingEpisode {  // (ECHO-108)
  string anime_id = 1;
  optional string episode_id = 2;            // unset when the work has not listed it yet
  int32 episode_number = 3;
  google.protobuf.Timestamp expected_air_at = 4;
}

message GetEpisodeAiringRequest {  // (~~ECHO-118~~)
  string anime_id = 1;
  int32 episode_number = 2;
}

message GetEpisodeAiringResponse {  // (~~ECHO-118~~)
  optional string episode_id = 1;                         // unset when no episode row has this number
  optional google.protobuf.Timestamp aired_at = 2;        // the merged episode's air date
  optional google.protobuf.Timestamp expected_air_at = 3; // aired_at, else the broadcast's time for this number
  bool has_aired_notification = 4;                        // MarkEpisodeAired already wrote it
  bool is_on_hiatus = 5;                                  // the work's current hiatus covers today
  optional google.protobuf.Timestamp work_refreshed_at = 6; // latest verified work refresh (LEAST(refreshed_at, max live source fetched_at) when refresh_failures = 0; later the airing agent's check time)
  bool has_broadcast_advanced = 7;                        // anime_broadcast.next_episode_number > episode_number (rollover past this episode before its row merged)
  google.protobuf.Timestamp checked_at = 8;               // PostgreSQL transaction now(), used to compare aired_at without Temporal-vs-DB clock skew
}

message LoadRefreshStateRequest {  // (ECHO-108) ~~(ECHO-176)~~
  shared_proto.v1.EntityType entity_type = 1;
  string entity_id = 2;
}

message LoadRefreshStateResponse {  // (~~ECHO-108~~, ~~ECHO-111~~, ~~ECHO-176~~, ~~ECHO-117~~)
  repeated EntityPage pages = 1;             // malformed stored page keys are skipped and logged rather than blocking the entity
  optional int32 merge_version = 2;          // entity's stored merge_version; unset before first merge
  int64 version = 3;                         // raised by every write that requests a merge
  bool is_merge_requested = 4;               // the database holds a merge request the refresh serves by merging
}

message EntityPage {  // (ECHO-108)
  shared_proto.v1.PageKey page_key = 1;
  bool is_partial_source = 2;
  optional google.protobuf.Timestamp fetched_at = 3;       // unset when never fetched
  bool is_dead = 4;
  optional google.protobuf.Timestamp fetch_failed_at = 5;
  int32 fetch_failures = 6;
  optional google.protobuf.Timestamp missing_last_at = 7;  // the provider's last "not found" answer ~~(ECHO-119)~~
}

message RecordRefreshRequest {  // (ECHO-108)
  shared_proto.v1.EntityType entity_type = 1;
  string entity_id = 2;
  RefreshOutcome outcome = 3;
  google.protobuf.Duration refresh_after = 4;  // REFRESH_AFTER_DAYS, from the Update Service's settings
  optional int64 loaded_version = 5;         // the version LoadRefreshState returned, stored as refreshed_version; unset when the refresh failed before loading, and the current version is stored (~~ECHO-117~~)
  bool has_nothing_to_merge = 6;             // every fetched page stored but nothing could merge; clears a merge request still at loaded_version (~~ECHO-117~~)
}

enum RefreshOutcome {  // (ECHO-108)
  REFRESH_OUTCOME_UNSPECIFIED = 0;
  REFRESH_OUTCOME_SUCCEEDED = 1;             // every page fetched or not due
  REFRESH_OUTCOME_PAGES_FAILED = 2;          // merged, but some pages failed; due again when the first may retry
  REFRESH_OUTCOME_FAILED = 3;                // the merge or save failed; due again after a backoff
}

message RecordRefreshResponse {}  // (ECHO-108)

message ListRequestedMergesRequest {  // (ECHO-108)
  shared_proto.v1.EntityType entity_type = 1;
  int32 limit = 2;                           // 1 to 1000; not paged, since merged entities leave the list ~~(ECHO-176)~~
}

message ListRequestedMergesResponse {  // (ECHO-108)
  repeated string entity_ids = 1;
}

message ListEntityFieldStatesRequest {  // (ECHO-162)
  shared_proto.v1.EntityType entity_type = 1;
  repeated string entity_ids = 2;            // 1 ID from prepare_agent_branch_run; up to 500 from apps/agent_service:summarize_fill
  repeated string field_names = 3;           // the fields the entity's agent branches fill
}

message ListEntityFieldStatesResponse {  // (ECHO-162)
  repeated EntityFieldStates entities = 1;
}

message EntityFieldStates {  // (ECHO-162)
  string entity_id = 1;
  shared_proto.v1.AnimeStatus entity_status = 2;  // an episode's or a character's as agent_service.md derives it
  optional google.protobuf.Timestamp aired_from = 3;
  optional google.protobuf.Timestamp aired_to = 4;
  optional int32 last_aired_episode_number = 5;   // anime only: COALESCE(max(episode_number), 0) over aired/notified non-deleted episodes
  repeated FieldState field_states = 6;
}

message WriterVersionTuple {  // (ECHO-162)
  string model_name = 1;
  string prompt_version = 2;
}

message ValueVersionTuple {  // (ECHO-162)
  string model_name = 1;
  optional string judge_model_name = 2;      // paired with judge_prompt_version; unset if not judged
  string prompt_version = 3;
  optional string judge_prompt_version = 4;  // paired with judge_model_name; unset if not judged
}

message FieldState {  // (ECHO-162)
  string field_name = 1;
  bool has_value = 2;                        // the field holds an AI value or a correction
  bool has_correction = 3;                   // true when a human correction holds the field (rewrites never overwrite)
  bool is_approved_value = 4;                // true when *_field_ai_value.approval_request_id IS NOT NULL (distinguishes approved values from saved_direct)
  optional int64 ai_value_id = 5;            // current *_field_ai_value.id when present (for expected_ai_value_id CAS)
  optional shared_proto.v1.AnimeStatus anime_status_at_write = 6;  // anime only
  optional int32 last_aired_episode_number_at_write = 7;           // anime only
  optional ValueVersionTuple value_versions = 8;
  bool has_open_ai_draft = 9;
  optional bool open_ai_draft_is_refused = 10;  // set when has_open_ai_draft is true; distinguishes in_review_refused from in_review_sampled
  optional google.protobuf.Timestamp last_attempt_at = 11;
  optional shared_proto.v1.AnimeStatus entity_status_at_attempt = 12;
  optional int32 last_aired_episode_number_at_attempt = 13;        // anime only
  optional WriterVersionTuple attempt_versions = 14;
  optional string latest_rejection_reason = 15;  // from latest rejected ai_draft even when decision_message IS NULL (unset if NULL)
  optional google.protobuf.Timestamp latest_rejection_decided_at = 16;
}

message ListEntityPageResponsesRequest {  // (ECHO-162)
  shared_proto.v1.EntityType entity_type = 1;
  string entity_id = 2;
  repeated string request_names = 3;         // e.g. 'main'; partial sources and dead pages are left out
}

message ListEntityPageResponsesResponse {  // (ECHO-162)
  repeated shared_proto.v1.StoredPage pages = 1;  // each holding only the named responses
}

message ListCharacterWorksRequest {  // (ECHO-162)
  string character_id = 1;
}

message ListCharacterWorksResponse {  // (ECHO-162)
  repeated AnimeSummary works = 1;
}

message AnimeSummary {  // (ECHO-162)
  string anime_id = 1;
  map<string, string> titles = 2;            // by language code
  optional int32 year = 3;
  shared_proto.v1.AnimeType type = 4;
}

enum FeelType {  // (ECHO-162)
  FEEL_TYPE_UNSPECIFIED = 0;
  FEEL_TYPE_ATMOSPHERE = 1;
  FEEL_TYPE_MOOD = 2;
}

message ListFeelTermsRequest {  // (ECHO-162)
  FeelType feel_type = 1;
}

message ListFeelTermsResponse {  // (ECHO-162)
  repeated string feel_terms = 1;
}

message SaveAiFieldOutcomesRequest {  // (ECHO-162)
  shared_proto.v1.EntityType entity_type = 1;
  string entity_id = 2;
  repeated SavedAiValue saved_values = 3;    // saved directly
  repeated AiDraft ai_drafts = 4;            // sent to review, or refused
  repeated AttemptedField attempted_fields = 5;  // blank or failed rewrite
  repeated EmptyPrelistFeelProposal empty_prelist_feel_proposals = 6;  // stored directly when feel list is empty (no AI value row, attempt kept)
}

message SavedAiValue {  // (ECHO-162)
  string field_name = 1;
  google.protobuf.Any value = 2;             // the value as its own protobuf message
  repeated string source_urls = 3;
  string model_name = 4;
  optional string judge_model_name = 5;      // paired with judge_prompt_version; unset if not judged
  string prompt_version = 6;
  optional string judge_prompt_version = 7;  // paired with judge_model_name; unset if not judged
  optional shared_proto.v1.AnimeStatus anime_status_at_write = 8;  // anime only
  optional int32 last_aired_episode_number_at_write = 9;           // anime only
  bool allow_replace = 10;                   // true on episode-driven anime rewrites
  optional int64 expected_ai_value_id = 11;  // CAS guard when allow_replace is true; skipped if current ID differs
  repeated string proposed_terms = 12;       // atmosphere and mood: stored in anime_feel_proposal for the feel pass
}

message AttemptedField {  // (ECHO-162)
  string field_name = 1;
  shared_proto.v1.AnimeStatus entity_status_at_attempt = 2;
  optional int32 last_aired_episode_number_at_attempt = 3;  // anime only
  WriterVersionTuple versions = 4;
}

message EmptyPrelistFeelProposal {  // (ECHO-162)
  FeelType feel_type = 1;
  repeated string proposed_terms = 2;        // stored directly in anime_feel_proposal; no AI value written
  AttemptedField attempt = 3;                // attempt row kept so work refills after initial list approval
}

message AiDraft {  // (ECHO-162)
  string field_name = 1;
  shared_proto.v1.AiDraftProposal proposal = 2;  // stored as the approval item's proposal (carries snapshot metadata + optional expected_ai_value_id)
  AttemptedField attempt = 3;                // attempt row upserted alongside the open draft
  bool is_refused = 4;                       // stored on *_field_ai_draft.is_refused (true if refused, false if review-sampled)
}

message SaveAiFieldOutcomesResponse {  // (ECHO-162)
  repeated string saved_field_names = 1;     // empty when a retry found every field already saved
}

message ClearAiFieldValuesRequest {  // designed now; built when first needed
  shared_proto.v1.EntityType entity_type = 1;
  string field_name = 2;
  optional string model_name = 3;
  optional string judge_model_name = 4;
  optional string prompt_version = 5;
  optional string judge_prompt_version = 6;
  optional google.protobuf.Timestamp written_before = 7;
  optional google.protobuf.Timestamp written_after = 8;
  bool unreviewed_only = 9;                  // true restricts to approval_request_id IS NULL
}

message ClearAiFieldValuesResponse {
  int64 cleared_count = 1;
}

message ListFeelProposalsRequest {  // (ECHO-163)
  FeelType feel_type = 1;
}

message ListFeelProposalsResponse {  // (ECHO-163)
  repeated FeelProposal feel_proposals = 1;  // proposed terms under open review are left out
  repeated string rejected_terms = 2;        // the terms of rejected groups, which the feel pass skips close matches to
}

message FeelProposal {  // (ECHO-163)
  string proposed_term = 1;
  int32 work_count = 2;                      // the works that proposed it, counted in SQL
}

message AssignFeelTermsRequest {  // (ECHO-163)
  FeelType feel_type = 1;
  repeated FeelTermAssignment assignments = 2;
}

message FeelTermAssignment {  // (ECHO-163)
  string feel_term = 1;                      // must already be in the list
  repeated string proposed_terms = 2;        // a proposing work with that field's AI value and fewer than 7 terms gets the term
}

message AssignFeelTermsResponse {}  // (ECHO-163)

message CreateFeelTermReviewsRequest {  // (ECHO-163)
  FeelType feel_type = 1;
  repeated FeelTermReview feel_term_reviews = 2;
}

message FeelTermReview {  // (ECHO-163)
  string feel_term = 1;                      // the name the group would join the list under
  repeated string proposed_terms = 2;
}

message CreateFeelTermReviewsResponse {}  // (ECHO-163)

message AddFeelTermsRequest {  // (ECHO-163)
  FeelType feel_type = 1;
  repeated string feel_terms = 2;            // the exported list, loaded into a rebuilt database; a term already in the list is skipped
}

message AddFeelTermsResponse {}  // (ECHO-163)

message ListEntitiesForAgentFillRequest {  // (ECHO-162)
  shared_proto.v1.EntityType entity_type = 1;
  repeated string field_names = 2;           // the fields the entity type's agent branch fills
  optional string after_entity_id = 3;       // the last ID of the previous page; unset for the first
  int32 page_size = 4;
}

message ListEntitiesForAgentFillResponse {  // (ECHO-162)
  repeated string entity_ids = 1;            // in ID order, each matching at least one blank field
}

message PagePair {  // (ECHO-169)
  shared_proto.v1.PageKey first_page = 1;    // the smaller page key first (byte order); entity_type must be ENTITY_TYPE_ANIME or INVALID_ARGUMENT
  shared_proto.v1.PageKey second_page = 2;
}

message PagePairJudgment {  // (ECHO-169)
  PagePair page_pair = 1;
  string question_version = 2;               // hash of the question wording and the Jev model
  string request_fingerprint = 3;            // hash of the state sent about the two pages
  double is_same_franchise = 4;
  double is_same_work = 5;
  double is_first_work_part_of_second_work = 6;
  double is_second_work_part_of_first_work = 7;
  google.protobuf.Timestamp judged_at = 8;
}

message SavePagePairJudgmentsRequest {  // (ECHO-169)
  repeated PagePairJudgment judgments = 1;   // a row changes only when its question version or fingerprint differs
}

message SavePagePairJudgmentsResponse {}  // (ECHO-169)

message ListPagePairJudgmentsRequest {  // (ECHO-169)
  repeated PagePair page_pairs = 1;
}

message ListPagePairJudgmentsResponse {  // (ECHO-169)
  repeated PagePairJudgment judgments = 1;   // the stored rows of the pairs asked for; a pair with none is left out
}

message MarkEpisodeAiredRequest {  // (ECHO-103)
  string episode_id = 1;
}

message MarkEpisodeAiredResponse {  // (ECHO-103)
  bool has_notified = 1;                     // false when it was already written, or the episode has not aired
}

message GetAnimeRequest { string anime_id = 1; }          // (ECHO-108) (ECHO-90)
message GetEpisodeRequest { string episode_id = 1; }      // (ECHO-108) (ECHO-90)
message ListEpisodesRequest { string anime_id = 1; }      // (ECHO-108) (ECHO-90); the work whose episodes to list
message GetCharacterRequest { string character_id = 1; }  // (ECHO-108) (ECHO-90)

// A visible entity is merged at least once and not deleted, read through the *_visible views.
message VisibleAnime {  // ~~(ECHO-176)~~
  shared_proto.v1.Anime anime = 1;
  int64 version = 2;                         // the version the vector service stores in the point
  google.protobuf.Timestamp next_refresh_at = 3;  // unset when due now; the backend decides an open's refresh from it
  repeated shared_proto.v1.AnimeHiatus past_hiatuses = 4;  // ~~(ECHO-224)~~ newest first, without the current one in anime.hiatus
}

message VisibleEpisode {  // ~~(ECHO-176)~~
  shared_proto.v1.Episode episode = 1;
  int64 version = 2;
  google.protobuf.Timestamp next_refresh_at = 3;  // unset when due now; the backend decides an open's refresh from it
}

message VisibleCharacter {  // ~~(ECHO-176)~~
  shared_proto.v1.Character character = 1;
  int64 version = 2;
  google.protobuf.Timestamp next_refresh_at = 3;  // unset when due now; the backend decides an open's refresh from it
}

message GetAnimeResponse { VisibleAnime visible_anime = 1; }               // (ECHO-108) ~~(ECHO-176)~~
message GetEpisodeResponse { VisibleEpisode visible_episode = 1; }         // (ECHO-108) ~~(ECHO-176)~~
message GetCharacterResponse { VisibleCharacter visible_character = 1; }   // (ECHO-108) ~~(ECHO-176)~~
message ListEpisodesResponse { repeated VisibleEpisode episodes = 1; }     // (ECHO-108) ~~(ECHO-176)~~

message ListEntityVersionsRequest {  // (ECHO-108)
  shared_proto.v1.EntityType entity_type = 1;
  int32 page_size = 2;                       // 1 to 1000 ~~(ECHO-176)~~
  optional string after_id = 3;              // keyset: the last ID of the previous page
}

message ListEntityVersionsResponse {  // (ECHO-108)
  repeated EntityVersion entities = 1;       // visible entities only, in ID order
}

message EntityVersion {  // (ECHO-108)
  string entity_id = 1;
  int64 version = 2;
  bool is_nsfw = 3;                          // the adult flag the entity has now (ECHO-246)
}

message ListDuePagesRequest {  // (ECHO-108)
  string provider = 1;                       // any provider; the budgeted fetcher asks for 'anidb'
  int32 page_size = 2;                       // 1 to 1000 ~~(ECHO-176)~~
  google.protobuf.Duration refresh_after = 3;  // age of the last stored fetch before a page is due; required ~~(ECHO-119)~~
}

message ListDuePagesResponse {  // (ECHO-108)
  repeated DuePage pages = 1;                // never-fetched first, then oldest fetch
}

message DuePage {  // (ECHO-108)
  shared_proto.v1.PageKey page_key = 1;
  string anime_id = 2;                       // the work to send merge_requested when the page changed
}

message DecideApprovalRequest {  // ~~(ECHO-131)~~
  int64 approval_request_id = 1;
  ApprovalDecision decision = 2;
  string decided_by = 3;                     // who decided; required
  optional string decision_message = 4;      // the reviewer's reason, kept on the request
}

enum ApprovalDecision {  // ~~(ECHO-131)~~
  APPROVAL_DECISION_UNSPECIFIED = 0;
  APPROVAL_DECISION_APPROVED = 1;
  APPROVAL_DECISION_REJECTED = 2;
}

message DecideApprovalResponse {  // ~~(ECHO-131)~~
  shared_proto.v1.EntityType entity_type = 1;
  repeated string entity_ids = 2;            // entities to send merge_requested; empty after a rejection
}
```

- **Saves check the version.** A save writes only when the stored version still equals `expected_version`, and otherwise returns `ABORTED`.
  - ~~`SaveAnime` checks it. (ECHO-98)~~
  - ~~`SaveEpisode` checks it. (ECHO-103)~~
  - ~~`SaveCharacter` checks it. (ECHO-104)~~
  - ~~`DeleteAnime` checks it. (ECHO-107)~~
  - On `ABORTED`, the merge activity loads, merges and saves again within the same attempt. (~~ECHO-111~~)
  - ~~A save that changes nothing writes nothing and sends nothing. (ECHO-98)~~
  - `RecordRefresh`, the refresh's last call, records that it finished. (ECHO-108)
- **`SaveAnime` creates what the work lists.**
  - ~~An episode the merge gave a new ID is created with its page links, and the response names it so the workflow can start its refresh. (ECHO-103)~~
- ~~**`SaveCharacter` stores where the character appears.** It replaces the character's `character_animeography` rows with the works its merged `animeography` names, each by the work's page, so a work not stored yet is linked once its page becomes a work's source. `Character.roles` and `anime_ids` are read through that join, and a work's save writes nothing about characters. (ECHO-104)~~
- **`CreateCharacter`** creates a character from the character list with its page links, or returns the character that already holds one of the pages. (ECHO-135)
- ~~**`StorePage`** stores a page and its responses only when its `fetched_at` is newer than the stored one, so a retried or late fetch never replaces newer data. It reports the page as changed when the hash of the responses differs, without reading the stored bodies. (ECHO-97)~~
- ~~**`CreateAnime` and `RelinkPages`** recompute, in the same transaction, the `graph_edge` rows of every pair a linked or moved page touches: the pairs of the work that gains the page and those of the work that loses it. A relation stores only its target page, so it follows the page with no update. They also increase the version of every work that gains or loses a page, and of every work whose relation now points at a different work, so a merge that loaded before the move starts again. (ECHO-107) (ECHO-133)~~
- ~~**`CreateAnime` writes partial-source links** from the cleaned seed. `SaveAnime` never writes them. (ECHO-107)~~
- **`RelinkPages` frees the episode pages of a lost source page.** When a work loses a source page, by a move or a demotion to partial source, the same transaction deletes the episode pages and list entries its episodes held from that page, and increases those episodes' versions, so the work gaining the page can link them. An episode that keeps pages, list entries or corrections is marked for a merge; the losing work's next save deletes one left with nothing. (~~ECHO-117~~)
- **`RelinkPages` creates split works atomically.** `create_anime_ids` accepts UUIDv7s for pure-split works that receive only moved pages and have no unowned pages for `CreateAnime`. Each ID is inserted with `ON CONFLICT (id) DO NOTHING` (with `merge_requested_at` empty and `version = 1`) in the same transaction before applying moves, must receive at least one non-partial source move, and cannot be a `from_anime_id`. (~~ECHO-120~~)
- **`RelinkPages` renames pages.** Each `PageRename` moves every row naming the old work page key to the new key, in the same transaction as the moves: the source link in `anime_source`, the partial-source links in `anime_partial_source`, the relations other works store by that page (`anime_related_anime`), the appearances characters store by it (`character_animeography`) and the page's statistics history (`provider_page_statistics_history`). A row already naming the new key is kept once. The work keeps the page, so no graph edge changes and no relating work or character changes, but the work holding it as a source and every work holding it as a partial source get a new version, `merge_requested_at` and a place in `affected_anime_ids`, since the new page has never been fetched. The old `provider_page` row stays with no work, and a rename whose old page no work holds while the new one is already held (as a source or partial source) was already applied and is a no-op. A rename across providers, of a non-work page, or naming a page another move or rename in the request names is `INVALID_ARGUMENT`. A rename whose two pages are both works' source pages, or whose old and new pages belong to no work at all, is `FAILED_PRECONDITION`. (~~ECHO-120~~)
- **`ListAnimeSourcePages`** returns every source page of up to 1,000 undeleted works from one read-only snapshot, ordered by work and page, along with `is_missing_or_dead` (`provider_page.is_dead OR missing_since IS NOT NULL`). The seed load reads it for each stored work a seed touches, so its plan sees the pages a release no longer lists and only renames an unlisted held page once the provider has confirmed it missing or dead. More than 1,000 works is `INVALID_ARGUMENT`. (~~ECHO-120~~)
- **`Get*` answers `NOT_FOUND`** for an entity that is deleted or not merged yet, so consumers confirm deletes by reading back. Otherwise they return the entity with its version, which the vector service stores in the point. (ECHO-108)
- **`ListEntityVersions`** pages through the visible entities of one kind with their versions, for the vector service's comparison job. (ECHO-108) It also returns each entity's `is_nsfw`, because an episode or character can change its adult flag without a new version, and the job then still finds the wrong flag. (ECHO-246)
- ~~**`StorePage` records a missing page instead of deleting it.** A fetch with `is_not_found` sets `missing_since` and counts the answer, and keeps the stored responses. Two answers a day apart create a `dead_page` review item, or, once the provider is trusted, set `is_dead`. Seed releases never remove pages. See [[Database Schema#4. Writes and Deletes|Database Schema]]. (ECHO-97)~~
- **Addresses are checked.** An address that does not match its provider's pattern is refused with `INVALID_ARGUMENT`, before it reaches a URL. A relation claim in `SaveAnime` is the exception: providers mistype links to other works, so a claim with such an address is left out with a warning, and the rest of the work is saved.
  - `FetchPage` checks it. (ECHO-99)
  - ~~`StorePage` checks it. (ECHO-97)~~
- ~~**`StorePage` refuses `is_dead`.** A fetch reports what the provider answered, never that a page is dead. Only an approved `dead_page` review, or two "not found" answers a day apart once the provider's review is turned off, marks a page dead, so `StorePage` returns `INVALID_ARGUMENT` for a page with `is_dead` set. (ECHO-103)~~
- ~~**`LoadAnime` returns the work's known episodes.** `known_episodes` holds every undeleted episode with its page keys and list entries, so the merge keeps their IDs. (ECHO-103)~~
- ~~**Rule violations are not retried.** A unique violation returns `FAILED_PRECONDITION`, such as a new episode ID for a number an undeleted episode holds, and a foreign-key violation returns `INVALID_ARGUMENT`, such as an unknown lookup value. Both are permanent, so the activity does not retry them, where `INTERNAL` would be retried. (ECHO-103)~~
- ~~**`MarkEpisodeAired`** writes `notification.episode.aired` once, when the episode's `aired_at` has passed and `aired_notified_at` is unset. The tracker calls it at air time, so the notification does not depend on a save changing something. (ECHO-103)~~ A save that moves `aired_at` to more than a day after the notification unsets `aired_notified_at`, so the episode is notified again at its new time. (~~ECHO-118~~)
- **`ListDuePages`** lists one provider's source pages in due order with their work, for the budgeted fetcher. A page stored less than `refresh_after` ago is left out. The service does not know which providers are budgeted. (ECHO-108) ~~(ECHO-176)~~ ~~(ECHO-119)~~
- ~~**`SaveAnime` stores each episode's list entries** in `episode_list_entry`.~~
  - ~~An existing episode whose entries changed is made due at once and returned in `updated_episode_ids`, so the refresh starts it. (ECHO-103)~~
- **Works exist before their first merge.** See [[Database Schema#4. Writes and Deletes|Database Schema]].
  - ~~`CreateAnime` writes the work's ID and page links with `merged_at` unset, and links pages that were never fetched. (ECHO-107)~~
  - The `Get*` and listing methods skip such works. (ECHO-108)
  - ~~The save that first sets `merged_at` writes `anime.created`. (ECHO-98)~~
- **`LoadRefreshState` and `RecordRefresh`** load where a refresh starts (the entity's pages with their fetch state, and its merge version) and record where it ended, including a refresh that changed nothing, one that left pages failed, and one that failed. (ECHO-108)
  - ~~`LoadRefreshState` also returns the entity's `version` and whether it holds a merge request, which the refresh serves by merging. The refresh passes the version back as `loaded_version`, which `RecordRefresh` stores as `refreshed_version`, and with `has_nothing_to_merge` it clears `merge_requested_at` if the entity is still at that version.~~ (~~ECHO-117~~)
  - ~~`NOT_FOUND` from `LoadRefreshState` ends the refresh without recording anything, since the sweep and the requested-merge pass list entities before their refreshes load them.~~ (~~ECHO-117~~)
- **Message size.** Every method that carries page bodies (`StorePage`, `LoadAnime`, `MergeAnime`, `MergeEpisode`, `MergeCharacter` and their loads) runs with a 64 MiB limit, set on every server and every client: `max_decoding_message_size` and `max_encoding_message_size` in `tonic`, whose decoding limit defaults to 4 MB on both ends, and `grpc.max_receive_message_length` and `grpc.max_send_message_length` in `grpcio`. Messages are gzip-compressed.
  - ~~The PostgreSQL Service sets the limit and compression on its server. It returns `RESOURCE_EXHAUSTED` only for a message over the limit, never for a passing condition, so it is not retried. (ECHO-97)~~
  - The Enrichment Service sets them on its server, and returns a provider's throttling as `UNAVAILABLE`. (ECHO-99)
  - ~~The Update Service sets them on its clients. (ECHO-111)~~
- ~~**`DeleteAnime`** soft-deletes the work and every undeleted child episode (clearing their `episode_source` and `graph_edge` rows and writing `episode.deleted` events), removes the work's page links, its own relations and every `graph_edge` row from or to it, all in one transaction. Relations other works assert towards it keep their target page and need no change, since the target is found by the page's current owner. (ECHO-133) A work merged into another keeps `merged_into_anime_id`, so its old links can redirect. An exact retry of an already-applied delete (same `merged_into_anime_id` and `stored_version == expected_version + 1`) returns `has_changed = false` without writing a second event. See [[Database Schema#4. Writes and Deletes|Database Schema]]. (ECHO-107)~~
- **A page view writes nothing.** The backend decides from `next_refresh_at` in the `Get*` response whether an opened entity is due, so a view costs one read, and a cached one none. (ECHO-108)
- **`ListRequestedMerges`** returns the entities whose `merge_requested_at` is set, through a partial index. The sweep starts their refreshes before paging the due queries. (ECHO-108) ~~An entity whose last refresh loaded its current version (`version = refreshed_version`) waits until its `next_refresh_at`.~~ (~~ECHO-117~~)
- ~~**`DecideApproval`** decides `dead_page` requests and returns the entities it requested a merge of, so the caller can signal their refreshes at once. An unknown request is `NOT_FOUND`, and one that is not open or of another kind is `FAILED_PRECONDITION`, with the earlier decision in the message. (ECHO-131)~~ For the other kinds it records a reviewer's decision and, when approved, applies it in the same transaction: a correction, a page move or a character merge. It sets `merge_requested_at` on every entity it touched, except for an AI-only field, which it writes into the visible field itself with the entity's version and outbox row, see [[agent_service#Who writes an AI-only field|Agent Service]]. It refuses a correction whose field name the model does not have. An approved `ai_draft` saves its AI value, and an approved feel term joins its list and is given to the works that proposed it by the same rule as `AssignFeelTerms`: only a work with that field's AI value, no correction of that field, and fewer than 7 terms in `anime_atmosphere` or `anime_mood`, in chunks of about 100 works, each its own transaction. (P-ECHO-15; ECHO-167 for AI drafts and feel terms, ECHO-132 for corrections)
- **Member edits** get calls to send a suggestion, list the open ones for an entity, and undo a correction. `decided_by` becomes a kind (`user`, `operator` or `system`) and an ID. The rules each call follows are in [[Database Schema#5. Corrections and Member Edits|Database Schema]]. (ECHO-132)
- **`ListDueEntities`** pages one entity type's due entities by `(next_refresh_at, id)` from a fixed cutoff, through a `DueCursor` holding the previous page's last row. `RecordRefresh` sets `next_refresh_at` past the cutoff for every refresh that finishes, so a sweep never picks the same entity twice. (ECHO-108) ~~(ECHO-176)~~
- ~~**Paged lists are bounded.** Every `page_size`, and the `limit` of `ListRequestedMerges`, is 1 to 1,000, so one call never returns everything at once. A larger value is `INVALID_ARGUMENT`. (ECHO-176)~~
- ~~**A save keeps its entity's ID.** `SaveAnime`, `SaveEpisode` and `SaveCharacter` refuse with `INVALID_ARGUMENT` an entity whose `id` is set and differs from the request's, since an ID is assigned once and never changes. (ECHO-176)~~
- **`ListUpcomingEpisodes`** returns the listed episodes airing in the window, and also the next episode a work's broadcast announces before any provider lists it, with `episode_id` unset. (ECHO-108) The window runs from `retry_days` back to `window_days` ahead, and an episode whose aired notification is written is left out, so an episode that has not appeared is tracked again on each of its retry days. A finished work returns only episodes whose time has passed. (~~ECHO-118~~)
- **`GetEpisodeAiring`** answers what an episode tracker checks on wake and after each wait, for one work and episode number. It returns the episode's ID when a row has that number, the merged episode's `aired_at`, whether its aired notification is written, the time it is expected, by the same rule as `ListUpcomingEpisodes`, whether the work's current hiatus covers today, `work_refreshed_at`, whether `anime_broadcast.next_episode_number` has already moved past this episode (`has_broadcast_advanced`), and PostgreSQL's `checked_at` (`now()`). `work_refreshed_at` is `LEAST(anime.refreshed_at, MAX(provider_page.fetched_at))` over the work's live source pages when `refresh_failures = 0` (switching to the airing agent branch's check timestamp once the Agent Service owns airing fields), so a 0-of-N `PagesFailed` refresh, a merge-only run, or a crashed save never falsely confirms airing. The tracker counts the episode as aired once `aired_at <= checked_at` (using DB time so Temporal-vs-PostgreSQL clock skew cannot make `MarkEpisodeAired` silently skip the notification) and `work_refreshed_at > aired_at`. When `expected_air_at` is unset while `has_broadcast_advanced` is true (such as a long-running anime rolling `next_episode_number` to `N+1` before episode `N` merges), the tracker retries instead of ending quietly, unless it has already seen the episode stored, which means the episode was deleted. `MarkEpisodeAired` cannot answer this, since it reports no notification both for an episode that has not aired and for one already notified. It reads one episode row through `episode_number_uniq`, one `anime_broadcast` row, the current hiatus row, and the work's few source pages by their keys, so each check holds a PostgreSQL connection only briefly, where `ListEpisodes` would read every episode of the work. A deleted or unmerged work answers `NOT_FOUND`, which ends the tracker. (~~ECHO-118~~)
- **`ListEntityFieldStates` to `ListEntitiesForAgentFill`** (plus `ClearAiFieldValues`, designed now and built when first needed) serve the Agent Service's workflows (ECHO-162) and its feel pass (ECHO-163). What each reads and writes, and why, is in [[agent_service|Agent Service]]'s PostgreSQL Service methods. `SaveAiFieldOutcomes` writes a run's fields in one transaction, skips blank-fill fields that already hold a value or an open draft (and guards `allow_replace` rewrites with `expected_ai_value_id`), so a retried save writes nothing twice.
- **`ListFranchiseLinks`** streams one row per pair of works joined by a franchise link, after the crossover rule, with whether a reviewer confirmed it. **`CreateLinkCheckApprovals`** writes a `link_check` approval request per candidate and skips a candidate that already has an open request. See [[Database Schema#Link check|Database Schema]]. (P-ECHO-22)
- **`ExportCorrections`** streams every correction, crossover mark and confirmed link, for a file kept in the repository. **`ImportCorrections`** loads that file into a rebuilt database, skipping rows it already holds. (P-ECHO-15)
- **The reads for the frontend's pages**, from `GetAnimeDetail` to `SearchCompanies`, are called by the backend. What each takes and returns, and the reads later milestones add, are in [[postgres_integration_architecture_decision#Public Read API, Typeahead, Redirects & Schema Contracts|PostgreSQL Service]]. (ECHO-244, ECHO-246, ECHO-284)
- **`UnmergeAnime`** undoes a merge for 30 days after the merged-away work was deleted. See [[Database Schema#4. Writes and Deletes|Database Schema]]. (ECHO-243)
- **`RecordMirroredImage`** stores where the copy of a provider's image is kept, and sends `anime.updated` for every work that uses it. The copying itself is in [[update_service|Update Service]]. (ECHO-248)
- Calls that add requests to the approval queue are defined with the features that need them.

## Schema Evolution

> [!note] Full details in [[echora_contracts|Schema Ownership & Contracts]]
> The toolchain, CI checks and distribution are described there. The rules below cover what changes in a message.

`libs/common/src/common/models/anime.py` is the source of truth for the domain types. `protos/shared_proto/v1/anime.proto` mirrors it, and a change to one changes the other in the same PR. `scripts/check_anime_model_proto_contract.py` checks that they match.

~~Messages PostgreSQL stores follow the production rules below from the first migration that stores them: the messages of `anime.proto`, since a `FieldCorrection` value can be any of them, `FieldCorrection` itself, the approval queue's proposals and decisions, and `CatalogueEvent` in the outbox. Protobuf bytes name fields by number, so a renumbered field would silently read a stored value into the wrong field. (ECHO-98)~~

Before any service runs in production, every other message may change in place:

- **Removing a field** deletes it and renumbers the message's fields from 1 without gaps. No numbers or names are reserved.
- **Adding or renaming a field** changes the model and the proto together, then regenerates the stubs.

Once services exchange these messages across versions in production:

- **Adding an optional field** is safe. An old message without it reads as the default.
- **Removing a field** reserves its number and name, which are never reused.
- **Renaming a field or changing its type** adds a new field beside the old one, and removes the old one once every consumer has moved.

Thin events make this rarely matter for events. A domain field added to `Anime` changes no event message, since events carry only an ID, a version and at most one flag.

~~Stored corrections, approval values and outbox events are protobuf messages too, which is why they follow the production rules from the start. (ECHO-98)~~

~~PostgreSQL migrations are written by hand. A model field without a database column is caught at build time, when `cargo sqlx prepare` checks the queries against the schema. (ECHO-93)~~

## Related Documentation

- [[event_driven_architecture|Event-Driven Architecture]] — Streams, subjects, the outbox and consumers
- [[update_service|Update Service]] — The Temporal workflows that call these methods
- [[Database Schema|Database Schema]] — Where each message is stored
- [[echora_contracts|Schema Ownership & Contracts]] — Toolchain, CI and distribution
- [[postgres_integration_architecture_decision|PostgreSQL Service]] — The PostgreSQL Service

---

**Status**: Active | **Last Updated**: 2026-12-29
