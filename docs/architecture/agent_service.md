---
title: Agent Service
date: 2026-12-04
tags:
  - services
  - agent-service
  - ai
  - temporal
status: planned
related:
  - "[[update_service]]"
  - "[[temporal_infrastructure]]"
  - "[[event_schema_specification]]"
  - "[[Database Schema]]"
  - "[[frontend_plan]]"
  - "[[Architecture Index]]"
---

# Agent Service

## Overview

> **Linear:** ~~ECHO-154 (design)~~, ~~ECHO-156 (first spike)~~; implementation: ECHO-171 (vLLM/SearXNG infra), ECHO-172 (`libs/agent_orchestration`), ECHO-173 (`libs/agent_workflows`), ECHO-174 (`apps/agent_service` worker), ECHO-175 (feel pass script)

The Agent Service holds every AI call in Echora. It writes every AI-only field in Echora's own words, in **English**, from web pages it reads, never from a provider's text: a work's synopsis, plot, setting, atmosphere, mood and spoilers, an episode's synopsis and spoilers, and a character's description and spoilers. Future localization would use separate localized columns or agent branches. Later it answers natural-language searches. (ECHO-91)

It is a Python Temporal worker, with no gRPC method for writing a field. Its gRPC methods answer typed questions a caller waits for, such as the review answer suggestions of [[#Review Answer Suggestions]]. An entity's refresh starts its run, the run reads what it needs from the PostgreSQL Service, writes with open models served via **OVHcloud AI Endpoints** (default for both the pre-launch works fill and post-launch ongoing writes) or vLLM (local development and optional temporary rented OVHcloud GPUs for large post-launch fills), searches through SearXNG, checks the text in code and with a judge, and saves through the PostgreSQL Service. It owns no store of its own. A saved field is written into the entity in the same transaction, with its version and outbox row, so no merge follows; every other field is still saved only by the entity's own refresh. See [[#Who writes an AI-only field]] and [[update_service#One door per entity|Update Service]].

This document collects what is decided and what is still open. Decided items are written as the design; open items are listed under [[#Still Open]].

### Code layout

```
libs/agent_orchestration/              logic
  agent_branches/<agent branch>.yaml   one agent branch spec per agent branch: its fields
                                       and their limits, its criteria, its budgets, and
                                       a Pydantic AI agent spec each for the writer and
                                       the judge
  agent branch registry                loads every agent branch spec at start, keyed by
                                       entity type
  output models                        built from a spec's field list and the
                                       canonical models' field types
  checks                               output validators: copy check, cited sources
                                       read, blocked sources
  judge                                the shared base instructions and the criterion
                                       modules, used by the run's verifier and by the
                                       offline evaluation suite; grades the draft against
                                       the cited page texts, with no tools
  review policy                        whether a passed output goes to review: the digest,
                                       AgentConfig.agent_review_percent, per-branch modes
                                       (off | fill_only | on), and disabled_output_kinds
  tools                                search_web, read_page with the blocklist, and gRPC
                                       function tools

libs/agent_workflows/                  the Temporal side, like crates/temporal_workflows
  workflows                            RunAgentBranchWorkflow and FillBlankFieldsWorkflow,
                                       one file each
  workflow inputs                      RunAgentBranchWorkflowInput
  activities                           prepare the run (due fields and input), start runs,
                                       run a writer attempt, run the judge, and save the outcomes

apps/agent_service/                    thin entry point
  Temporal worker                      registers the workflows and activities of
                                       agent_workflows
  gRPC server                          health, the review answer suggestions, and
                                       natural-language search later
  summarize_fill                       runnable CLI (`./pants run apps/agent_service:summarize_fill`
                                       from the repo, or `python -m agent_service.summarize_fill`
                                       in the `agent-service` container) reusing the due rules over
                                       batched `ListEntityFieldStates` reads (500/page) for Stage 3A
                                       refusal counts, completion checks, and Checkpoint 1 breakdowns
                                       outside Temporal

scripts/group_feel_proposals.py        the feel pass, run by hand: matches and groups proposed
                                       feel terms with libs/vector_processing and SciPy
```

The workflows sit in their own library for two reasons:

- **The Temporal sandbox.** The [Python sandbox](https://docs.temporal.io/develop/python/python-sdk-sandbox) reloads a workflow's file and what it imports on every run, and asks that "models, Activities, Nexus services, or other modules that are in separate files" be passed through. A workflow file therefore imports little. Pydantic AI and `agent_orchestration` run only inside activities, so a workflow imports the activities it calls through `workflow.unsafe.imports_passed_through()` and the sandbox never reloads them.
- **What a service installs.** A library's dependencies are installed with it. Keeping the agent logic apart means a later workflow that needs no agent can live in a library without Pydantic AI and its tools.

As with the other libraries, the library gets its config passed in, and only the app reads `Settings`. See [[#Built-ins First]] for which parts are configuration of an existing library and which are our own code.

### Stack

| Concern | Choice |
|---|---|
| Agent framework | [Pydantic AI](https://pydantic.dev/docs/ai/), latest release, with its [agent specs](https://pydantic.dev/docs/ai/core-concepts/agent-spec/) for each agent's setup |
| Run limits, web-text defence | [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/), for `ToolBudgets` and `PromptInjectionDefender` only. It is on 0.x releases, so its API can still change between minor releases with deprecation warnings; it starts on the latest release and is upgraded deliberately |
| Models | **OVHcloud-first** on **OVHcloud MKS Kubernetes** with strict **zero GPU sharing** (never sharing a GPU with `vector-service`) and **no permanent production GPU**: starts on **OVHcloud AI Endpoints** (`qwen3.6-35b-a3b`, `400 RPM`) subject to the pre-Checkpoint 1 host compatibility smoke test (fallback ladder: another EU hosted open-weight API passing the same test → temporary rented **OVHcloud** GPU on [vLLM](https://docs.vllm.ai/)). Local development runs vLLM in `docker-compose.dev.yml` for pipeline dev. TypeSafe's Jev serves the typed questions of [[#Review Answer Suggestions]] (ECHO-137) |
| Web and external tools | Plain Python function tools: a search over a self-hosted SearXNG, a page reader over Pydantic AI's web fetch tool, and tools for our own services |
| Durable runs | Temporal, in Python workflows run by the Agent Service, with Pydantic AI running inside their activities |
| Judges and offline evaluation | Pydantic Evals (external evaluation & calibration harness outside runtime container images) |
| Traces and metrics | OpenTelemetry into the existing Tempo + Loki stack (`include_content=False` and `include_model_request_parameters=False` in production), plus optional local dev / pre-prod visual LLM flow inspection via **Arize Phoenix** (ELv2, free to self-host, single `latest-nonroot` OTLP container with SQLite) |

The service is a Python app in `apps/agent_service/` with its logic in two libraries under `libs/`, `agent_orchestration` for the agents and `agent_workflows` for the Temporal workflows, like the other services. (ECHO-91)

**Tested versions (ECHO-156 spike):** Python `3.14`, Pydantic AI `2.80.0`, Pydantic AI Harness `0.80.0`, Temporal `1.10.2` (`temporalio 1.38.0`), vLLM `0.35.0`, SearXNG `2026.12.6`, OpenAI SDK `3.66.0`, and Redis `8.10.2`. Version-dependent SDK behaviors noted below should be re-verified when bumping these packages.

---

## Built-ins First

Every part of the service uses a feature of a library we already use, or of one in the stack above, wherever that library's documentation offers one. Our own code is kept to what is specific to Echora: the agent branch specs, the criterion texts, the review policy and the storage.

| Part of the design | Built-in used | Our own code |
|---|---|---|
| Durable runs | Temporal activities, one per writer attempt and one per judge run, each running the agent as plain Pydantic AI. Pydantic AI's `TemporalDurability` is not used, see [[#Why one activity per attempt]] | Two generic workflows for every agent branch, and the attempt activities |
| Page reading | Pydantic AI's [`WebFetchLocalTool`](https://pydantic.dev/docs/ai/tools-toolsets/common-tools), which checks every redirect against private addresses and blocked hosts | `read_page`, which adds paging, limits and the blocklist |
| Agent setup | [Agent specs](https://pydantic.dev/docs/ai/core-concepts/agent-spec/): a YAML file per agent with its model, instructions and capabilities, loaded by `Agent.from_spec`. Instructions are fixed text, and the entity's values go in the first user message, so every run shares the same prompt start. Our own capability classes are named in the spec through `custom_capability_types` | One agent branch spec file per agent branch, holding a writer and a judge agent spec |
| Typed output and the feel terms | The agent's [`output_type`](https://pydantic.dev/docs/ai/core-concepts/output/), a Pydantic model built with Pydantic's `create_model` from the fields the spec lists, each taking its type from the canonical model. Atmosphere and mood are enums of the feel terms, which vLLM's structured output enforces while generating | None per agent branch |
| Code checks and their retry | Custom `@dataclass` `AbstractCapability` (`after_output_validate`) raising `ModelRetry` inside the writer's run, bounded by its retries (`@agent.output_validator` cannot be combined with per-run `output_type` in Pydantic AI 2.80). Field limits are Pydantic field constraints | The check capability |
| Grounding | A judge given the evidence in its request, as published fact-checking pipelines do: [FaStFact](https://doi.org/10.18653/v1/2025.findings-emnlp.1295) has its pipeline crawl whole pages and hand the verifier the evidence, since snippets are too short to judge from. The writer names its sources, and the judge gets the text the writer's page reads returned for them | How much cited text fits the judge's context |
| Judge and its retry | The evaluator-optimizer pattern: the judge is its own agent from its own spec, in its own activity, and a retry runs the writer again with [`message_history`](https://pydantic.dev/docs/ai/core-concepts/message-history/) from its last run and the critique as the new prompt | The loop in `RunAgentBranchWorkflow`, and the function that builds the judge's input |
| The judge's request | The judge agent's output model holds one field per criterion, so one request answers every criterion, the shape of Pydantic Evals' [`judge_questions`](https://pydantic.dev/docs/ai/evals/evaluators/llm-judge/). The function itself is not used, since it returns no reasons, while the judge quotes the failing text and says why it fails. Offline, the same agent runs as a Pydantic Evals evaluator | The criterion texts |
| Judge against reviewers | A Pydantic Evals `Dataset` of reviewed items with the judge as evaluator | The labelled items, reporting published-error and over-refusal rates |
| Sampled checks of live search | Pydantic Evals' [online evaluation](https://pydantic.dev/docs/ai/evals/online-evaluation/) with a sample rate. Its results are standard OpenTelemetry `gen_ai.evaluation.result` log events, which `libs/observability`'s log export and the collector's logs pipeline carry to Loki, linked by trace ID to the request in Tempo, so Logfire is not needed: tested end to end on the dev observability stack | None |
| Run budgets | Core `UsageLimits` for requests, tokens and the hard ceiling on tool calls, Harness [`ToolBudgets`](https://pydantic.dev/docs/ai/harness/tool-budgets/) for a budget per tool and refused repeats | Numbers in each spec |
| Size of each tool result | None needed: `read_page` returns parts of a fixed length and `search_web` caps its results | The caps |
| Instructions hidden in web text | Harness [`PromptInjectionDefender`](https://pydantic.dev/docs/ai/harness/prompt-injection-defender/), with its pattern check only, inside the writer attempt | An `id`, and the `on_detection` log |
| Infrastructure retries | The Temporal activity retry policy, with the model client's own retries turned off | None |
| Blank retries & episode-driven rewrites | The Update Service's existing daily sweep (7-day cadence for airing works) and episode tracking, plus the 7-day finale buffer and declarative `rewrite_policy` rules in the branch YAML | Due-rule and rewrite-milestone evaluator in `prepare_agent_branch_run` |
| Blocked sources | SearXNG's `hostnames` plugin for search results, and the reader's `blocked_domains` for every redirect | The blocklist, and its suffix and path check in `read_page` |
| Traces and metrics | Pydantic AI's OpenTelemetry instrumentation, sent to the existing collector through `libs/observability` (`include_content=False` in production; optional Arize Phoenix in dev/pre-prod) | None |
| Models | Pydantic AI's `VLLMProvider` / OpenAI-compatible provider with explicit model profile, per-host `ModelSettings`, `AsyncHTTPX2TenacityTransport` (429-only retries), and an `httpx2` response hook alerting on `x-warning` | Configuration |
| Review answer suggestions | The TypeSafe SDK's `AsyncTypeSafeClient.system_one` with a `response_model`, its `RetryPolicy` and its typed errors, and `asyncio.TaskGroup` for the pairs of one call. See [[#Review Answer Suggestions]] | The questions, the pair state and the decision table |
| Settings, PostgreSQL client, embeddings | `libs/common` (`EnvSettings`, the generated `postgres_proto` stubs) and `libs/vector_processing` (BGE-M3) | `AgentConfig` |
| Tests | Pydantic AI's `TestModel` and `FunctionModel`, and Temporal's test environment | The tests |

### Where no built-in fits

- **The copy check.** Pydantic Evals has no text-overlap metric. Its standard quality metrics are all model-graded rubrics. The check uses `rapidfuzz`, already a dependency: each written sentence is compared with each source text by `fuzz.partial_ratio`, which scores the best match of a short text inside a longer one. Beside it, the share of the written text's word n-grams (runs of n words in a row) that also appear in a source catches copied phrases spread across sentences. Word 3-grams and 5-grams are both measured: text-reuse studies find short n-grams catch reworded copies that 5-grams miss, at the cost of matching common phrases and names, and the measurement keeps whichever catches copies with fewer false alarms. Both are a few lines over `rapidfuzz` and Python sets. (ECHO-96)
- **The review sample.** A stable digest of the entity ID and the kind of output, a few lines. Online evaluation's sample rate picks which runs are graded, not where output goes, so it does not fit.
- **Matching and grouping proposed feel terms.** The feel pass, a script run by hand, embeds with `libs/vector_processing`'s BGE-M3 encoder and matches and groups with SciPy's `cdist`, `linkage` and `fcluster`, with no formula of our own. See [[#The feel pass]].
- **Echora's own data.** The agent branch specs, their prompts and criterion texts, the PostgreSQL tables and methods, and the Rust trigger.

---

## Agent Branches

Each job the agent does is an **agent branch**, after the orchestrator RFC's "branch". The name is always written in full, so it is never read as a git branch. An agent branch is one agent branch spec file: its entity type, the fields it fills, the checks and judge criteria of each field, its prompt, its tools and its budgets. A work, an episode and a character each need different instructions, so each has its own agent branch. Everything else is shared by every agent branch: loading the agent branch input, the research, checks, judge and retries, the review policy, the storage and the merge.

| Agent branch | Entity | Fields | Shape | Status |
|---|---|---|---|---|
| `anime` | Work | `synopsis`, `plot`, `setting`, `atmosphere`, `mood`, `spoilers` | Text, text, text, two lists of feel terms, and text | First agent branch (P-ECHO-14) |
| `episode` | Episode | `synopsis`, `spoilers` | Text | Planned |
| `character` | Character | `description`, `spoilers` | Text | Planned |
| Natural-language search | None, answers a query | An interpreted query | Filters and a ranked answer | Later, over gRPC, see [[#Natural-Language Search]] |

An agent branch is named after the entity type it writes for, as `EntityType` names it, so its file, its output models and its workflow IDs read as that entity's: `agent_branches/anime.yaml`, `AnimeDraftVerdict`, `agent-anime-<id>`. A later agent branch for the same entity type adds its purpose, such as `character_traits`.

Character traits, attributes and the other character fields come later, one at a time. (P-ECHO-19)

### The RFC's agent branch contract

The RFC's agent branch descriptor maps onto existing pieces. The only format of our own is the small agent branch spec around two Pydantic AI agent specs, see [[#The agent branch spec]]:

| RFC descriptor | Here |
|---|---|
| `branch_id` | The agent branch spec file's name |
| `execution_profile`, `durable_async` | The generic Temporal workflows of [[#Durable Runs on Temporal]] |
| `execution_profile`, `interactive_sync` | A typed gRPC method, never Temporal |
| `engine`, evaluator-optimizer | The writer agent with its output validators, the judge agent, and the bounded loop between them |
| `input_schema` | `AgentBranchInput`, the run's input |
| `output_schema` | The output model built from the spec's field list |
| `tools_allowed` | The capabilities in the spec |
| `budget` | `UsageLimits`, `ToolBudgets`, output retries and the loop's attempt count in the spec |
| QA rubric | The criteria named per field in the spec |
| `routing_hints.event_topics` | The entity type: an entity's refresh starts the run for that type |
| Output sink | The AI value tables, under the review policy |
| Orchestrator and registry | Temporal and the agent branch registry the worker loads at start |

### The agent branch spec

Each agent branch is one YAML file, `agent_branches/<agent branch>.yaml`, loaded into an **agent branch spec**. Pydantic AI's own [agent spec](https://pydantic.dev/docs/ai/core-concepts/agent-spec/) describes one agent in YAML, "model, instructions, capabilities, and all", but an agent branch has two agents, the writer and the judge. An agent spec also has no place for our own settings, such as fields, criteria and limits. So the agent branch spec holds our settings and one unchanged Pydantic AI `AgentSpec` each for the writer and the judge. Pydantic AI checks its own parts, and new options it adds to `AgentSpec` reach us without a change.

```yaml
# agent_branches/anime.yaml
entity_type: anime
fields:
  synopsis:   { max_words: 200, criteria: [unsupported_claims, wrong_entry, copied_wording, spoiler_leaks, synopsis_plot_overlap] }
  plot:       { max_words: 300, criteria: [unsupported_claims, wrong_entry, copied_wording, spoiler_leaks, synopsis_plot_overlap] }
  setting:    { max_words: 60, criteria: [unsupported_claims, wrong_entry, copied_wording, spoiler_leaks] }
  spoilers:   { max_words: 300, criteria: [unsupported_claims, wrong_entry, copied_wording] }
  atmosphere: { max_feel_terms: 7, max_proposed_terms: 3, criteria: [unsupported_claims, wrong_entry] }
  mood:       { max_feel_terms: 7, max_proposed_terms: 3, criteria: [unsupported_claims, wrong_entry] }
rewrite_policy:
  fields: [synopsis, plot, setting, atmosphere, mood]
  ongoing_refresh_every_n_episodes: 25
max_attempts: 3
writer:                  # a Pydantic AI AgentSpec
  name: anime_writer
  instructions: Write each due field of this exact anime season or entry in English from the pages you read, without blending facts from other franchise entries.
  model_settings: { temperature: 0.3 }
  retries: 2
  capabilities:
    - ToolBudgets:
        per_tool: { search_web: 3, read_page: 3 }
        total: 6
        refuse_repeats: [search_web, read_page]
    - PromptInjectionDefender:
        block_high_risk: true
        semantic_detection: false
    - DraftCodeChecks: {}
writer_usage_limits: { request_limit: 12, tool_calls_limit: 16, total_tokens_limit: 150000 }
judge:                   # a Pydantic AI AgentSpec
  name: anime_judge
  instructions: Grade the draft against the cited sources under each criterion.
  model_settings: { temperature: 0 }
  retries: 1
judge_usage_limits: { request_limit: 3, total_tokens_limit: 40000 }
```

The numbers above are **initial starting values** measured on the 16k-context development model (ECHO-156) and can differ in production—budgets such as `read_page` (e.g. 4–5), `total_tokens_limit`, and word limits are tuned again on the locked production model (`qwen3.6-35b-a3b`) in [[#Measuring before gating]].

```python
class ProseFieldRules(StrictFieldsModel):
    max_words: PositiveInt
    criteria: list[CriterionName]

class FeelTermsFieldRules(StrictFieldsModel):
    max_feel_terms: PositiveInt
    max_proposed_terms: NonNegativeInt
    criteria: list[CriterionName]

class RewritePolicy(StrictFieldsModel):
    fields: list[AnimeField]
    ongoing_refresh_every_n_episodes: PositiveInt = 25

class AnimeBranchSpec(StrictFieldsModel):
    entity_type: Literal[EntityType.ANIME]
    fields: dict[AnimeField, ProseFieldRules | FeelTermsFieldRules]
    rewrite_policy: RewritePolicy | None = None
    max_attempts: PositiveInt
    writer: AgentSpec
    writer_usage_limits: UsageLimits
    judge: AgentSpec
    judge_usage_limits: UsageLimits

class EpisodeBranchSpec(StrictFieldsModel):
    entity_type: Literal[EntityType.EPISODE]
    fields: dict[EpisodeField, ProseFieldRules]
    # max_attempts, writer, judge and the usage limits as in AnimeBranchSpec

class CharacterBranchSpec(StrictFieldsModel):
    entity_type: Literal[EntityType.CHARACTER]
    fields: dict[CharacterField, ProseFieldRules]
    # max_attempts, writer, judge and the usage limits as in AnimeBranchSpec

AgentBranchSpec = Annotated[
    AnimeBranchSpec | EpisodeBranchSpec | CharacterBranchSpec,
    Field(discriminator="entity_type"),
]
```

- **One model per entity type, picked by `entity_type`.** This is Pydantic's [discriminated union](https://docs.pydantic.dev/latest/concepts/unions/#discriminated-unions), which validates against "only one member of the union", chosen by a field every member types as a `Literal`. Pydantic recommends it as "both more performant and more predictable than untagged unions". Each model types its field names with its own entity's field enum, so a misspelt or foreign field name fails when the file loads.
- **Only anime has feel terms and episode-driven rewrites.** Its fields take either rule model, and episode and character fields take only `ProseFieldRules`.
- **The file names which criteria each field gets.** A criterion's rule text stays in its module, as [[#Judge]] describes.
- **The model is not in the file.** The serving endpoint differs across local development vLLM, **OVHcloud AI Endpoints** (or a fallback EU hosted API), and temporary rented OVHcloud GPUs, and a spec can read only secret arguments from the environment, as `{env: VAR_NAME}`. So the file leaves out `model`, which the docs allow ("it can instead be supplied to `Agent.from_spec`"), and the registry passes the writer and judge models and per-host `ModelSettings` from `Settings`. Each role separates **`stored_model_name`** (written to PostgreSQL) from **`expected_response_model_name`** (verified against `ModelResponse.model_name`); see [[#Model and prompt]].
- **Loading.** At start, the registry validates each file into `AgentBranchSpec` with a `TypeAdapter`, then builds the two agents with `Agent.from_spec(branch_spec.writer, model=..., deps_type=AgentBranchInput)` and the same for the judge. The output models are built for each run, as [[#The writer's draft]] describes, and passed to the run.
- **Tool budgets and code checks are in the writer's spec.** The writer's `capabilities` name `ToolBudgets` (with per-tool limits, `refuse_repeats` on `search_web` and `read_page`, and a total), `PromptInjectionDefender`, and the custom `@dataclass` `DraftCodeChecks` capability (`after_output_validate`, since Pydantic AI 2.80 raises `UserError` if `@agent.output_validator` is combined with a per-run `output_type`), loaded via `Agent.from_spec(..., custom_capability_types=[ToolBudgets, PromptInjectionDefender, DraftCodeChecks])`: verified live with Pydantic AI 2.80.0 and Harness 0.80.0 (ECHO-156). A refused tool call answers the model with the budget it hit and the run goes on, while `UsageLimits` stays the hard ceiling that ends it.
  - **Counts are per run.** `ToolBudgets` makes a fresh instance for each run, so the writer agent shared by a worker's attempts keeps separate counts: two runs at once on one agent each ran exactly the 3 searches their budget allowed.
  - **The budget is per attempt, and `UsageLimits` counts cumulative usage.** Each attempt is a new `agent.run`, so `ToolBudgets` starts at zero. Measured in ECHO-156: (1) under **Pydantic AI 2.80's** accounting, `ToolBudgets`-refused calls and output tool calls count toward `UsageLimits.tool_calls_limit`, so `tool_calls_limit` (`16`) must sit well above `ToolBudgets.total` (`6`)—re-measure this headroom on any Pydantic AI upgrade; (2) `total_tokens_limit` counts cumulative tokens across every request in the attempt (50k–82k in real 6-field runs with a code-check retry), so `60,000` aborted valid runs and the initial starting value is `150,000`; (3) on a Research-again retry (`web_tools_enabled=True`), `read_page` is capped cumulatively across attempts (initial dev limit ≤ 4 total slices on the 16k model) so Attempt 2 does not overflow the context window. All of these are initial dev-measured numbers and can differ in production.

### Adding a field or an agent branch

- **A field the canonical model already has**, on an entity that already has an agent branch, is added in the spec: the field's name, its checks and criteria, and the prompt's instructions. The output model takes the field's type from the canonical model, the AI value tables already hold any field, and the merge's default rule already places it. A review-policy setting for the new kind of output is the only other change.
- **A field the canonical model lacks** first gets the usual model, proto, migration and field-map change, as any new field does.
- **A new agent branch for an existing entity type** is a new spec file. No Rust, workflow or table changes.
- **Turning an agent branch or output kind on and off (branch-agnostic rollout controls).** Each agent branch carries a per-branch mode (`off` | `fill_only` | `on`), paired with **`AgentConfig.disabled_output_kinds: frozenset[OutputKind]`**:
  - **`off`** exits every run immediately.
  - **`fill_only`** runs **only** when `RunAgentBranchWorkflowInput.from_fill_pass == True` (started by `FillBlankFieldsWorkflow`), exiting refresh-started runs immediately (covered by a dedicated unit test). This lets tuning, calibration, and prompt/model upgrades run cleanly without live refreshes leaking uncalibrated output.
  - **`on`** runs both refresh-started runs and fill passes.
  - **`disabled_output_kinds`** is validated at startup (rejecting unknown kinds and `feel_terms`) and read **only inside activities** (`prepare_agent_branch_run`, `list_entities_for_agent_fill`, `save_ai_field_outcomes`) so Temporal replay stays deterministic across config changes. If every field of a branch is disabled, `list_entities_for_agent_fill` ends without calling `ListEntitiesForAgentFill` and `prepare_agent_branch_run` returns nothing.
  - **Re-enabling a deferred or paused `OutputKind`:** in one config change and restart, set the branch to `fill_only`, remove the kind from `disabled_output_kinds`, and set its `AGENT_REVIEW_PERCENT = 100`; run tuning and `300 → 600` calibration passes; then lower it to `1%`, switch the branch back to `on`, and hand-start `FillBlankFieldsWorkflow` (covering any new works that arrived during the pause via `USE_EXISTING`).
- **A new entity kind** gets its AI value tables, its provider-text read method and its run start in Rust, once.
- **Fields that are entities**, such as a work's episode list, its characters or its relations, are not field values. Filling them creates or links entities through the existing create paths and review, so such an agent branch has its own sink.

### Later: the agent fills every field

The agent may later fill any field and replace the per-provider crawlers, mappers and merge code step by step. The design keeps that open without building it now:

- **Provider pages only through the provider queues.** Provider domains stay blocked for the agent. When the agent needs a provider's page, it gets a tool that asks the entity's refresh for it with the existing `fetch_requested` Update, so the fetch still runs on that provider's queue under its rate limit, and the tool reads the stored page.
- **Every value keeps its source.** The AI value tables keep each value's model, prompt and sources, whatever the field.
- **Field by field, measured.** Every merged record is already a labelled example. A Pydantic Evals dataset scores the agent against the mappers per field, and a field moves to the agent only where it matches.
- **The refresh stays the orchestrator.** Only what fills a field changes.
- **Broadcast times from official sources.** A work's broadcast slot, each episode's air time, and delays and hiatuses are announced on the official site and in the broadcasters' schedules. AnimeSchedule, AnimeCountdown and Syoboi are community-kept copies of them. These fields can become AI-only fields, which the merge leaves out as it does the synopsis, with the agent reading the official pages and keeping them as each value's sources. Until the agent fills them, the merge keeps filling them from providers, since episode tracking needs an air time.
  - **One time, written to both places.** A work's next-episode time and that episode's own air time hold the same value, kept in two places so an episode can be read without its work. The agent writes both together. When an episode airs, it sets that episode's actual air time, then finds the next episode's time and sets it on the work's next-episode time and on that episode's own time at once. When it finds a hiatus instead, it sets the hiatus. When the episode was the last, there is no next time to set, and the work is finished as described next.
  - **Finishing a work after its last episode.** This is a starting point, to be discussed further when the Agent Service is designed in detail. Which case applies depends on whether the work's total number of episodes is known.
    - **The total is known.** When the episode with that number has aired, the agent sets the work's status to finished and clears its next episode and air time, without waiting for a provider to say so.
    - **The total is unknown**, as for a long-running series such as One Piece. An aired episode never finishes the work. The agent sets it to finished only when an official source says the series has ended.
    - **`episode_count` alone cannot tell the two apart.** When MyAnimeList gives no total, the merge takes the count from AniDB or Anime-Planet, which can be the number of episodes aired so far. Comparing against it would finish a long-running series after any episode.
  - **A hiatus and its end.** When the agent finds a work is not airing, it sets the hiatus, with its end date and the next air time when the announcement gives them. Most announcements do, at least to the month. When it finds no end date, the work's next agent run, started by its weekly refresh, looks again. An open-ended break's return date is usually announced weeks ahead, about 10 to 15 weeks in the cases checked (Uncle From Another World, Kubo Won't Let Me Be Invisible, Haigakura, One Piece), so weekly checks find it in time. Short breaks can come back with days of notice (So I'm a Spider, So What?, 2 days), and one-week breaks for sports or news start and end between two weekly runs, which the episode tracker covers by reading the moved time when it wakes.
  - **Only a new episode ends it.** When no end date is ever found, the hiatus ends when the next new episode airs. A work often comes back by rerunning from episode 1 (Regalia, Uncle From Another World, Kubo Won't Let Me Be Invisible, Haigakura), and those reruns do not end it.
  - **The time slot can change on return.** One Piece came back on Sunday at 23:15 instead of 9:30, so the end of a hiatus also refreshes the work's broadcast slot, not only the next episode's time.
  - **Plugging into episode tracking without changing the tracker.** When implementing the future airing/hiatus branch, follow these four contracts so `TrackEpisodeWorkflow` needs no code changes:
    1. **Recurring branch (`anime_airing`), separate from write-once prose.** Run on `trigger = 'episode'` (from `TrackEpisodeWorkflow`) and weekly sweeps for `ONGOING`/`UPCOMING` works; do not block on `has_value`, since broadcast times and hiatuses change week to week.
    2. **Entity-creating atomic save sink.** Unlike `SaveAiFieldOutcomes`, this branch uses its own PostgreSQL Service RPC that atomically upserts/creates episode `N` (for long-running series whose provider list has not added `N` yet) alongside updating `anime_broadcast` (`N+1` and slot changes on hiatus return) and `anime_hiatus` (opening new hiatuses and closing ended ones once a new episode airs, ignoring reruns).
    3. **Non-blocking save path.** Save airing/hiatus updates directly (not behind a blocking human approval queue, since `notification.episode.aired` carries a 24-hour NATS TTL), using post-publish sampling/audit instead.
    4. **Freshness subquery swap in `GetEpisodeAiring`.** Once the airing branch owns these fields, swap `GetEpisodeAiring`'s `max_live_source_fetched_at` check for the airing branch's check timestamp—requiring no new column on `anime` and no changes to `TrackEpisodeWorkflow`.
### One research pass for a work's fields

The work fields describe the same work and need the same sources, so the `anime` agent branch researches once and writes them all from it. `setting` is written in this pass from the start, though only the frontend plan's later similarity tabs read it, since adding it later would mean a second research pass over every work.

- **One draft holds every work field.** The writer returns them together from one research pass.
- **Each field stands on its own after that.** Each is checked, judged, reviewed and stored separately.
- **A retry rewrites only the fields that failed.** Fields that passed are kept.
- **Write-once per lifecycle milestone, per field.** A run writes only fields that are blank or due for a milestone rewrite under [[#When Text Is Written]], so a work with a synopsis but no atmosphere gets only atmosphere and mood, and a milestone rewrite keeps existing text visible until the replacement passes.
- **A field can stay blank while others are written.** A work that has not aired yet may get a synopsis but no atmosphere or mood until it has been seen.

### Field definitions

The work fields answer different questions, so a text written for one never repeats another:

| Field | Question it answers | Holds | Leaves out |
|---|---|---|---|
| Synopsis | What is the setup? | The main characters, the setting and the event that starts the story, for this exact season or entry | Reviews, praise, notes such as "based on the hit manga", twists and endings |
| Plot | How does the story unfold? | What the sources say about how the story develops after the premise: how it is structured (episodic, serialized mystery, ensemble), how the conflict changes, and new threads | A restatement of the synopsis, stakes or themes the sources do not name, late twists and endings |
| Setting | Where and when does it happen? | Facts about the world: real or invented, the era, the places, the level of technology or magic, and how its society is arranged, as the sources state them | The premise and events, feelings and tone, and any reveal about the world, such as it being a simulation |
| Atmosphere | What does the world feel like? | Sensory, visual and pacing qualities, such as "rain-soaked neon" or "unhurried pacing" | Where and when it is set, which is the setting; emotions, genres, full sentences |
| Mood | How does it make the viewer feel? | Emotional tone, such as "melancholic" or "bittersweet" | Settings, visuals, genres, full sentences, any term also in atmosphere |

The length limits of each field are starting values, tuned once real output is measured: synopsis at most 200 words, plot at most 300 words, setting at most 60 words, atmosphere and mood at most 7 terms each. No field has a minimum. When the sources say little, a short field is the right one, and a minimum makes the model invent the rest, see [[#Field instructions]].

The agent writes no slider values. The frontend's direction sliders, such as `Lighthearted` ⟷ `Dark`, need a value per work on each dimension, and a number such as "0.3 dark" cannot be checked against any source, so the frontend rates the feel terms instead, with a value learned from the vectors for works without them, see [[frontend_plan|Frontend & Backend Discovery Plan]]. The agent's part is the text the vectors are built from: setting, atmosphere, mood and plot.

### Spoilers

> **Linear:** ECHO-159

Every entity the agent writes for has one plain-text `spoilers` field, which holds what its other text fields leave out. The writer sorts each reveal it finds into `spoilers` rather than leaving it out, which is an easier task than omitting it, and the judge checks that no reveal sits anywhere else.

| Entity | Other text fields hold | `spoilers` holds | Written when |
|---|---|---|---|
| Work | The premise (`synopsis`) and how the story unfolds (`plot`), without late twists or the ending | The twists, the late developments and the ending | The work has finished airing |
| Episode | A preview (`synopsis`): earlier episodes may be mentioned, this episode's ending and anything later may not | This episode's ending and twist | The episode has aired |
| Character | The character as introduced (`description`) | What happens to them later, such as a betrayal, a death or a true identity | The work has finished airing |

- **An episode needs no other episodes.** Its preview may mention an earlier event when its own set-up needs it, but never has to, so each episode is written on its own, in any order.
- **Airing works wait.** The ending of an airing work does not exist yet, so a work's and a character's `spoilers` are written once the work's status becomes finished, which the retry on a status change already covers.
- **`spoilers` is AI-only**, like `synopsis`: a correction first, then the AI value, then nothing. A provider's spoiler text is never shown, and only the copy check and the judge read it.
- **A character's spoiler facts stay structured.** Structured provider spoiler facts (such as Luffy's bounty, his devil fruit's true form and the names he takes later) live in `Character.spoiler_attributes`, stored in `character_spoiler_attribute`, and are shown behind a spoiler warning. MAL's prose `description` spoiler no longer enters that map and will become marked provider text for the copy check and the judge once `ReadProviderTexts` lands (ECHO-164), see [[#Reading provider text]]. The AI-written `spoilers` text lives beside the map in `character.spoilers`, as on works and episodes. The map is replaced by a spoiler mark on each value of a character field, stored in `character_fact`, see [[Database Schema#Characters get rows, works stay strict|Database Schema]]. The `spoilers` text stays. (ECHO-217)
- **Search leaves `spoilers` out, for now.** No search vector or Qdrant point payload includes any entity's `spoilers` or a character's `spoiler_attributes`, so a search never surfaces or leaks a work by its ending. Once spoilers are marked per value (ECHO-217), the marked values are what is left out. Whether to index them, such as in a separate vector a user opts into, is decided once the fields exist and searches can be measured with and without them, see [[frontend_plan|Frontend & Backend Discovery Plan]].
- **Spoiler claims need the strongest grounding.** A wrong claim about an ending misleads more than one about a set-up, and detailed plot pages, where reveals come from, also raise the copy risk.

---

## Inputs and the No-Copy Rule

Every agent branch starts from an **`AgentBranchInput`**, the run's input, loaded before the agent runs. Pydantic AI calls the object a run is given its dependencies, so code passes it as `agent.run(deps=...)` and declares its type as `deps_type`, but this document calls it the run's input. It holds:

- **The entity as merged.** Its titles, type, year, season, status, `related_anime` (for works), and the rest, from the PostgreSQL Service's `GetAnime`, `GetEpisode` or `GetCharacter`. For `anime` runs, the existing `entity.related_anime` list (`anime.proto`) is presented to the judge labeled as *"other franchise entries, which are not this work"* so `wrong_entry` catches facts blended from sequels, prequels, remakes, or franchise films.
- **Its works.** An episode or a character alone cannot be searched for, since "Episode 5" or "Himmel" names nothing without its work. An episode carries its one work, and a character every work it appears in, from `character_animeography`, each as an `AnimeSummary` with its titles, year and type. A work carries none.
- **Its saved prose.** The entity as merged already holds fields written earlier, by an AI run or a correction. The writer's first message shows only the **non-due** saved fields a due field builds on, leaving out any field that is blank **and any field that is itself due in this run** (so a rewrite of pre-air `synopsis` and `plot` never leaks stale pre-air text into the prompt, while a `spoilers`-only run at the end still sees the settled `synopsis` and `plot`). Rewrites also receive **no old `*_field_ai_value_source` URLs**: `external_sources` already supplies the official site and Wikipedia, avoiding anchoring the writer to stale pre-air news articles; when a replacement passes, `SaveAiFieldOutcomes` saves only the new run's cited source URLs.
- **The fields to fill.** The agent branch's fields that are due under [[#When Text Is Written]] (blank fields or milestone rewrites, excluding `disabled_output_kinds`). They reach the writer as its output model, which holds only those fields, so the input does not repeat them.
- **Provider text, when it exists.** The provider synopses, episode summaries or character descriptions stored with the entity's pages. They are read by the Enrichment Service's mappers, never by fetching a provider again, and only the copy check and the judge read them, never the writer. See [[#Reading provider text]].
- **The last rejection's reason, when there is one.** The reviewer's own words from the field's latest rejected `ai_draft`, passed to the next run only when that latest rejected item has a non-null `decision_message`. If the latest rejection has `decision_message = NULL` (for example, a batch rejection), older human rejection reasons never leak onto later retries.
- **The feel terms, when atmosphere or mood is due.** The lists the writer picks from, so it never invents a term outside them.

```python
class ProviderText(StrictFieldsModel):
    """One text a provider's page holds for the entity, read by the Enrichment Service."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    provider: str
    """The provider the text comes from, as its page key names it, such as mal."""
    field_name: str
    """The canonical field the provider maps the text to, such as synopsis or spoilers."""
    text: str
    """The provider's own words, read by the copy check and the judge and never shown to the writer."""

class AnimeSummary(StrictFieldsModel):
    """Describe one anime an episode or a character belongs to, so a search for them can name it."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    anime_id: UUID
    """The work's ID."""
    titles: dict[LanguageCode, str]
    """The work's titles by language."""
    year: int | None
    """The year the work started airing, when known."""
    type: AnimeType
    """The work's type, such as TV or movie."""

class AgentBranchInput(StrictFieldsModel):
    """Hold everything one agent branch run knows about its entity before the writer starts."""

    model_config = ConfigDict(use_attribute_docstrings=True)

    entity: Anime | Episode | Character
    """The entity as merged, from GetAnime, GetEpisode or GetCharacter."""
    works: list[AnimeSummary]
    """The works an episode or a character belongs to, so a search can name them; empty for a work."""
    provider_texts: list[ProviderText]
    """The provider texts for the entity, from ReadProviderTexts, read by the copy check and the judge and never shown to the writer."""
    rejection_reasons: dict[str, str]
    """The reviewer's reason for the last rejected value, by field name, for the fields that have one."""
    atmosphere_terms: list[str]
    """The atmosphere terms the writer picks from, from ListFeelTerms; empty unless atmosphere is due."""
    mood_terms: list[str]
    """The mood terms the writer picks from, from ListFeelTerms; empty unless mood is due."""
```

One load activity builds it at the start of each run, as [[#PostgreSQL Service methods]] shows. Every field comes from the PostgreSQL Service except `provider_texts`, which the Enrichment Service reads from the `main` responses `ListEntityPageResponses` returns.

`Anime`, `Episode` and `Character` are the existing canonical models. `ProviderText` and `AnimeSummary` repeat their proto messages because the run's input crosses into each activity as a Temporal payload, which the worker's Pydantic data converter serializes, and a protobuf message is not a Pydantic model. The input is not sent to the model as a schema. The writer sees its values only where the instructions place them, so these descriptions document the code, while the output models' descriptions instruct the model.

The raw provider responses never reach the agent. From that input, the agent searches **the web**, always.

- **The writer never sees provider text.** Provider texts go only to the copy check and the judge, as the RFC's payload scoping sets. A model leans towards words already in its prompt, and telling it to ignore them does not stop it ([Niu et al., ACL 2025](https://aclanthology.org/2025.acl-long.791.pdf); [Lou and Sun, 2025](https://link.springer.com/article/10.1007/s42001-025-00435-2)). A retelling of a text's events in new words also passes a copy check that compares wording ([CopyBench, EMNLP 2024](https://doi.org/10.18653/v1/2024.emnlp-main.844)).
- **A field whose only source is a provider text stays blank**, under [[#When Text Is Written]], rather than becoming a reworded provider text.

Echora never shows provider text, and all AI-written catalogue text is in **English** in Echora's own words. The written text must never copy or lightly reword provider text or any web page the writer read — including close Japanese-to-English translations of a Japanese source page. (ECHO-96)

- **Copying is checked in code first.** The written text is compared with every provider text and with every page text the writer read, and text that is too close is rejected before any judge runs. The writer can only copy what it read, and everything it read is in its tool results, so the check needs no other copy of the pages.
- **Then by a judge.** The `copied_wording` criterion catches rewording that keeps another text's sentence order or distinctive phrasing, as well as close Japanese-to-English translations of a Japanese source page (measured explicitly in [[#Measuring before gating]]).
- **Facts are not copying.** Two independent texts about one work share names, places and the premise. Only shared wording, sentence structure, or close translation count as copying.

### Reading provider text

> **Linear:** ECHO-164

Only the enrichment mappers know where a provider's page keeps its synopsis or description, so the Enrichment Service gains one read method beside its merge methods, `ReadProviderTexts(entity_type, pages)`, which returns `(provider, field_name, text)` per provider text. Its pages come from the PostgreSQL Service's `ListEntityPageResponses`, with only each page's `main` response.

- **Only `main` holds text.** Every provider's mapper reads the synopsis, the episode summary, the character description and the spoilers from the `main` response, and treats every other response as optional. Measured on the dev stack, every provider's synopsis of Cowboy Bebop (5 of 5) and One Piece (6 of 6), and Spike's and Jet's descriptions and spoilers, came out the same from `main` alone.
- **Most of a work's pages are not text.** One Piece's stored pages are 28.8 MB uncompressed, 73% of them character pages and 10% episode pages, and its `main` responses are 4.2 MB. `LoadAnime` took 1.7 seconds for all of it, while mapping took 141 ms, so reading only `main` removes the cost where it lies.
- **One method for every entity type.** Episode list entries hold no text, only titles, air dates, lengths and the filler and recap marks, so an episode needs only its pages, like a work and a character.
- **Same shape as the merge.** The Enrichment Service still stores nothing and reads no database. The caller loads the pages and passes them in, as the merge activity does, and no mapped text is stored, so a mapper fix reaches the next run.
- **One activity, so only text passes through Temporal.** The agent branch workflow's input activity reads the entity and its `main` responses from the PostgreSQL Service, sends the pages to `ReadProviderTexts` and returns only the `AgentBranchInput`.
- **Nothing is fetched.** The method maps the pages it is given and returns only text fields.
- **Partial sources are not read.** A partial source describes a larger work this one is part of, such as a provider's one entry for a whole series, so its text would give the copy check and the judge the wrong scope and the later seasons' events. Its link stays in the entity's `partial_sources`, and the web search finds the larger work anyway.
- **Provider spoilers are marked.** A provider text that its provider marks as a spoiler, such as MAL's spoiler blocks or AniList's `~!…!~` passages, is returned marked as one, so the judge knows what counts as a spoiler and looks for it outside `spoilers`. Today AniList's character page mapper passes the description with its markers, and the read method turns them into marked spoiler passages.

An episode's synopsis and every `spoilers` field follow the same rule as a work's synopsis: an approved correction first, then the latest AI value, then nothing. A provider's episode synopsis or spoiler text is never shown.

---

## When Text Is Written

Each field is written once its sources are convincing, retried on a bounded schedule while blank, and — for an airing work's non-spoiler fields — refreshed cleanly at episode milestones so early barebones drafts improve as the series airs and finishes.

- **Blank until the evidence is convincing.** When the sources give too little to write from, the field stays empty. Nothing is guessed, and there is no minimum word count or coverage floor (a blank field is not a refusal).
- **A blank field follows one 3-phase rule (`pre-air`, `airing`, `ended`):**
  - **Pre-air (`UPCOMING`)** runs **one initial pass** across all 5 non-spoiler fields when a work enters the catalogue with no value, no open draft, and no attempt row yet (`last_attempt_at IS NULL`; `spoilers` still waits for the ended phase). Whatever sources already establish gets written; fields with thin sources stay blank naturally and **wait for a status change** (no 7-day retries while `UPCOMING`). When status leaves `UPCOMING`, blank fields wake immediately on the status change.
  - **Airing (`ONGOING`, `UNKNOWN`)** keeps the **7-day retry cadence** on blank fields, driven by the Update Service's daily sweep.
  - **Ended (`FINISHED`, `CANCELLED`)** waits **7 days after `aired_to`** before running (`aired_to IS NULL OR now >= aired_to + 7 days`, with no clamp on `aired_to` — giving newly finished shows a week for Wikipedia and episode summaries to settle, picked up automatically on the next weekly sweep for works under 30 years old and on user open for older works). Once due, an ended-phase blank field runs **once** on the current writer `(model_name, prompt_version)` and **stops** (no retry wait list and no `attempt_count`). Newly published web articles do **not** automatically reopen stopped fields — only a writer version change (`model_name` or `prompt_version`) or a hand-started `FillBlankFieldsWorkflow` with `ignore_due_wait = true` does.
  - **Open approvals block retries.** A field with an open `ai_draft` (refused or sampled) is never retried while it waits for a reviewer.
  - **Rejections keep the attempt row and follow a strict retry rule.** Always read the field's **latest** rejected `ai_draft` even when `decision_message IS NULL` so an older human rejection reason never leaks onto a later retry.
    - A rejection with **`decision_message IS NULL`** (such as a batch rejection) **stops automatic retries only while `latest_rejection_decided_at > last_attempt_at` and the writer `(model_name, prompt_version)` stays unchanged**, and **ends on a blank field whenever the work leaves `UPCOMING`** (to `ONGOING` or `UNKNOWN`) **or enters the ended phase** (after the 7-day `aired_to` buffer). A looser judge does not reopen rejected drafts automatically — run a hand-started `FillBlankFieldsWorkflow` with `ignore_due_wait = true` when needed. Once a later run executes (e.g., via `ignore_due_wait` in Stage 3B), `last_attempt_at` advances past `latest_rejection_decided_at` and normal phase rules resume.
    - A reviewer rejection with **`decision_message IS NOT NULL`** retries **once**, guarded strictly by **`latest_rejection_decided_at > last_attempt_at`**. Once that retry runs, `last_attempt_at` advances past `latest_rejection_decided_at` and the field falls back to the phase rules above.
  - **`ignore_due_wait: bool = false`** (set only by a hand-started `FillBlankFieldsWorkflow`) skips the 7-day `aired_to` finale buffer, the ended-phase and failed-rewrite stop rules, and the `NULL`-reason no-retry rule, while preserving open-approval, finished-only spoiler, unaired-episode, and `UPCOMING` wait-for-status-change guards.
- **Simple 3-rule rewrites across all 5 non-spoiler anime fields (Start, Every 25 episodes, End).** Airing originals and new seasons often start with thin sources, and long-running series like One Piece run for decades without finishing, so `synopsis`, `plot`, `setting`, `atmosphere`, and `mood` are rewritten cleanly using the **same `anime` branch and prompt** (while `spoilers` still waits for `FINISHED`/`CANCELLED` + the 7-day `aired_to` buffer). Rewrites are declared in `agent_branches/anime.yaml`'s `rewrite_policy` (`ongoing_refresh_every_n_episodes: 25`, **no halfway rule and no calendar fallback**) and saved with compare-and-swap `allow_replace` (`expected_ai_value_id`), keeping the existing text visible until the replacement passes and never overwriting an active human correction. A field that already holds an AI value (with no human correction and no open `ai_draft`) is due for rewrite when any of three cases holds, where `current` is the work's `last_aired_episode_number` (`COALESCE(max(episode_number), 0)` over `deleted_at IS NULL AND (aired_at <= now() OR aired_notified_at IS NOT NULL)`, matching `ListUpcomingEpisodes`):
  1. **Started airing:** `anime_status_at_write == 'UPCOMING'` AND `current_status NOT IN ('UPCOMING', 'FINISHED', 'CANCELLED')` AND `current >= 1` (waits for episode 1 to air so a premiere-morning status flip never repeats pre-air text; `UPCOMING → FINISHED`/`CANCELLED` is covered by End).
  2. **Every `N` aired episodes (`N = 25`):** `current_status NOT IN ('FINISHED', 'CANCELLED')` AND `current - last_aired_episode_number_at_write >= N`. Short shows (`<= 25` episodes written at episode 1) naturally never reach `N` while airing and trigger only `Started airing` and `End`; long-running series like One Piece refresh automatically every 25 aired episodes and pause automatically during hiatuses.
  3. **End:** `current_status IN ('FINISHED', 'CANCELLED')` AND `anime_status_at_write NOT IN ('FINISHED', 'CANCELLED')` AND (`aired_to IS NULL OR now >= aired_to + 7 days`).
- **Failed rewrites use attempt rows without counters or wait lists.** If a rewrite returns blank, is refused, or is rejected, the existing AI value stays visible and an `anime_field_ai_value_attempt` row is written beside it (recording `anime_status_at_attempt`, `last_aired_episode_number_at_attempt`, and writer `model_name` + `prompt_version`). A failed rewrite **stops** while `anime_status_at_attempt` stays in the same phase (`airing` or `ended`), fewer than `N` episodes have aired since `last_aired_episode_number_at_attempt` (when in `airing`), and the writer `(model_name, prompt_version)` matches — waking up on a reviewer rejection with `decision_message IS NOT NULL` (`latest_rejection_decided_at > last_attempt_at`, retrying once), `N` more aired episodes, `End` (+ the 7-day `aired_to` buffer), a writer version change, or `ignore_due_wait = true`. When a rewrite succeeds (direct save or approval), the attempt row is deleted in the same transaction.
- **Prompt or model version upgrades.** Upgrading prompts, criteria, or models follows the same `fill_only` rollout discipline (tuning + `300 → 600` calibration on a fresh random slice, then lowering to `1%` and switching back to `on`). Routine refreshes and normal fills never rewrite existing filled text. When an operator ever needs to replace already-filled fields after a model or prompt upgrade, they either recall the batch with `ClearAiFieldValues` (built when first needed) or add an opt-in version-rewrite pass at that point — nothing is carried in ECHO-162's workflow or proto contracts ahead of need.
- **Spoilers wait for the ending (+ 7-day buffer for works).** A work's `spoilers` are due once the work enters `FINISHED`/`CANCELLED` and `aired_to IS NULL OR now >= aired_to + 7 days`; a character's once its resolved works have finished; and an episode's once the episode has aired. See [[#Spoilers]].
- **An episode waits until it airs, and single-episode works are skipped.** Every field of an episode is due only once its air date has passed, since a work's list holds placeholder episodes long before they air: One Piece has 230 episodes without an air date, numbered past the last one aired. An episode with no air date is due only once its work has finished. In addition, the `episode` branch skips any work where `episode_count == 1` (roughly 20,505 films, OVAs, and specials whose lone episode would only duplicate the work's own synopsis and spoilers, preventing a newly aired film from writing duplicate episode text on day +1 before its status flips to `FINISHED`; if a provisional 1-episode ongoing work lists a second episode later, `episode_count` changes and episode 1 becomes due automatically). *(The `episode` branch reads its work's `episode_count` when that branch is built; what a skipped single-episode work's episode page displays is decided when standalone episode pages are designed.)*
- **How each work status counts.** `ONGOING` is airing. `FINISHED` and `CANCELLED` are ended, since a cancelled work airs no more, and its `spoilers` describe what aired. `UPCOMING` is pre-air, whether or not it has an air date: it runs one initial pass across all 5 non-spoiler fields when first seen, then its blank fields wait for a status change (while any pre-air text waits for `Started airing` or `End`). `UNKNOWN` counts as airing, tried every 7 days on blank fields, with no `spoilers`, since its ending is not known to exist.
- **What status an episode and a character have.** The rules above read a work's status. An episode takes its work's status, with its own air date for whether it has aired. A character takes a status from the works its pages list:
  - Works listed by a page no stored work holds are left out, such as specials and commercials that may never enter the catalogue. Spike Spiegel lists 6 works, and 2 of them resolve, both to Cowboy Bebop.
  - The character counts as finished once at least one listed work resolves and every resolved work has finished airing, and as airing otherwise.
  - Its `spoilers` are written once, so a sequel stored later does not update them.
- **Every attempt on a blank field or failed rewrite is recorded**, with its timestamp, the work's status then (`anime_status_at_attempt`), writer `(model_name, prompt_version)`, and — on `anime_field_ai_value_attempt` only — `last_aired_episode_number_at_attempt` (no `attempt_count` and no judge columns, since blank fields and code-check refusals never reach the judge), so the due rules know when the field was last tried and whether the phase, episode interval, or writer version changed since. The row is deleted in the transaction that saves or approves a value, or saves a correction. (ECHO-160)

This replaces the earlier trigger, a change in the hash of the provider synopses.

### What starts a run

> **Linear:** ECHO-165

**The entity's refresh starts it, with no schedule of its own.** Once every page of a refresh has finished or failed, the refresh starts the entity's agent run, whose first activity checks which fields are due and ends the run when none is.

- **Every refresh cycle starts it, except a remerge.** A cycle that only merges can still make a field due, such as an episode merged from its work's list, which has no page to fetch, so no cycle is skipped for fetching nothing. A remerge after a merge-version raise reaches every entity at once and changes no field's state, so it starts none. A save writes its fields itself, see [[#Who writes an AI-only field]], so it starts no refresh and no run.
- **The 7-day rule comes from the daily sweep, and newly aired episodes come from episode tracking.** The sweep already refreshes every work that is not older every 7 days (with `ONGOING` and `UPCOMING` works exempt from the 30-year cutoff, so long-running series stay on the weekly cadence), plus characters and already-aired or undated episodes of ongoing and upcoming works, so blank fields and episode-milestone rewrites on airing works are picked up on that cadence. Future-dated episodes (`aired_at > now`) are excluded from the normal sweep and are owned by `TrackEpisodeWorkflow`, whose `+1`, `+3`, and `+7` day post-air `RefreshEpisodeWorkflow` follow-ups (`trigger = 'episode'`) start the episode's `RunAgentBranchWorkflow` promptly after it airs once ECHO-165 lands.
- **A status change is seen by the refresh that saves it.**
- **The rest is tried when opened.** Finished/cancelled works older than 30 years, and the episodes and characters of finished works, refresh only when a user opens them, so their due fields are tried then. This includes the `spoilers` of a finished work's characters, which become due when the work finishes but fill only once a character is opened. The [[#The fill pass|fill pass]] starts their runs without an open, in the first fill, when an agent branch or `OutputKind` is turned on, or after a model/prompt upgrade.
- **No provider load is added.** A run reads stored data, and goes to the `agent-service` queue.

### First fill

Launch waits only for the **~38,684 works** (which users see first). Episodes and characters (~843,000 entries total) follow after launch — starting with newly airing episodes, popular-first lists, and on-open fills rather than an up-front 843k bulk fill (see step 7 below).

**The approval queue and `review_page` come first.** Every `OutputKind` starts at `100%` review and the first feel list needs approvals, so `DecideApproval` and `review_page` (`P-ECHO-15`) run in both pre-production and production from M1 before the fill starts. (ECHO-167)

**Pre-production stack, host test, and compute.** Pre-production seeding runs locally or on **OVHcloud MKS Kubernetes** with strict **zero GPU sharing** (never sharing a GPU with `vector-service`) and **no permanent production GPU**. Before Checkpoint 1, run the tiny **host compatibility smoke test** (see [[#Models and Serving]]) on **OVHcloud AI Endpoints** (`qwen3.6-35b-a3b`) first; if it fails, test other EU hosted open-weight API providers against the same smoke test; if none passes, run on a temporary rented **OVHcloud** GPU on vLLM. Because seeding runs pre-production, no arbitrary dollar ceiling is picked in advance: Checkpoint 1 measures real works token cost and sets the works-fill ceiling. Keep the local observability stack enabled during pre-production fills so `gen_ai.client.token.usage` reaches Grafana in real time (OVHcloud's displayed consumption can lag up to 3 hours, so the billing email is never the brake).

#### Pre-launch 3-stage anime fill gate

Every stage runs through generic, branch-agnostic runtime controls (per-branch `fill_only` mode, `disabled_output_kinds`, `AGENT_REVIEW_PERCENT`, and `FillBlankFieldsWorkflow` with `entity_ids` or cursor-paged blank fills), keeping evaluation and fill-completion reporting outside Temporal and outside runtime loops:

1. **Seed load in `fill_only` mode.** Start with `anime` in `fill_only` mode (episode and character branches `off`) and `AGENT_REVIEW_PERCENT = 100` for every `OutputKind`. Refresh-started runs exit immediately while the seed load populates the catalogue. (`LoadSeedReleaseWorkflow` still bounds open refreshes and any open seed-triggered agent runs.) After the seed load completes, measure airing works with zero dated/confirmed episodes to sanity-check `last_aired_episode_number`.
2. **Stage 1 — Stratified tuning ladder (`100 → 250 → 500`) and initial feel list.** Draw a stratified 500-work tuning sample spanning decades, genres, types, finished vs. ongoing, popular vs. obscure, thin vs. rich sources, and an explicit **sequels, remakes, and franchise films** stratum. Run `FillBlankFieldsWorkflow` in checkpoints (`100 → 250 → 500` via `entity_ids`):
   - **Checkpoint 1 (first 100 works):** Lock both writer and judge `stored_model_name` and `expected_response_model_name` strings on the winning host from the smoke test, measure empirical **works token cost** (setting the works-fill spend ceiling) and **median review seconds per `OutputKind`** (replacing the `~35–40 s/item` / `~60–70 h` pre-launch planning estimate with real timing); report blank shares by popularity by combining `summarize_fill` per-entity states with the popularity groups from the stratified 100-work sample list (`ListEntityFieldStates` returns no popularity column; no minimum word count or coverage floor, and blanks are not refusals); evaluate `wrong_entry` per field on the sequel stratum and drop it from fields where it adds nothing; and measure how many Wikidata-linked works already carry an English Wikipedia link in `external_sources`.
   - **Empty pre-list feel save rule:** While the feel list is empty, `SaveAiFieldOutcomes` always saves empty pre-list `atmosphere`/`mood` drafts directly regardless of `AGENT_REVIEW_PERCENT` — storing proposed terms in `anime_feel_proposal`, writing **no `anime_field_ai_value` row**, and **keeping the attempt row**.
   - **After Checkpoint 3 (500 works):** Run `scripts/group_feel_proposals.py` over all 500 works' proposals, approve the initial `feel_terms`, and run a **100-work** feel refill (`ignore_due_wait = true`, ~1–2 hours of review) to tune `atmosphere` and `mood` prompts before freezing.
3. **Stage 2 — Post-freeze double-sampling calibration (`Checkpoint 4`).** Freeze prompts, criteria, and models. Draw a fresh random `entity_ids` list by script (excluding the 500 tuning works; saved for inspection) sized to yield **`>= 300` non-blank post-freeze outputs per `OutputKind`** (~400–500 works) and run `FillBlankFieldsWorkflow(entity_ids=...)`. Review each `OutputKind` independently against the **`300 → 600` double-sampling** gate (`c1 = 6, r1 = 13, c2 = 12, r2 = 13`) and **zero copying** (see [[#Review policy]]). Any failing `OutputKind` may be retested only after a recorded prompt, criterion, or model change on a fresh random `entity_ids` list (logged, max **`3`** retests before adding that `OutputKind` to `disabled_output_kinds`). Passing kinds lower directly from `100%` to `1%` (`AGENT_REVIEW_PERCENT = 1`).
4. **Stage 3A — Pilot bulk slice & refusal check.** Draw a random `entity_ids` list (~2,000–4,000 works, ~80–160 KB JSON, excluding earlier runs; widening if finished-only `anime_spoilers` is under 2,000 outputs) and run `FillBlankFieldsWorkflow(entity_ids=...)` at `1%` review. Compute the exact refusal rate per `OutputKind` by running `apps/agent_service:summarize_fill` over `ListEntityFieldStates` (`open_ai_draft_is_refused` — never from the alerts-only Prometheus counter); if a kind exceeds `2%` refusals, add it to `disabled_output_kinds` and restart before Stage 3B.
5. **Stage 3B — Chunked full catalogue fill, spend check & DB-verified completion.** Batch-reject remaining unreviewed tuning drafts across all 500 tuning works with `decision_message = NULL`, then run `FillBlankFieldsWorkflow` over everything still blank in **3–4 chunks** using `max_entities` (~10,000 works per chunk) and passing the returned `after_entity_id` cursor to the next chunk (avoiding re-starting empty workflows on attempted-blank works), plus the 500 tuning works (`entity_ids`, `ignore_due_wait = true`) at `1%` review. Between chunks, inspect the real-time `gen_ai.client.token.usage` Grafana panel (converting tokens at the host's per-million prices, e.g. `$0.20` input / `$1.33` output on OVHcloud) and stop before starting the next chunk if spend trends above Checkpoint 1's ceiling. Works are **done** only when `apps/agent_service:summarize_fill` proves completion against the database — never merely because a queue looks empty:
   - `FillBlankFieldsWorkflow` has listed the last page,
   - open `RunAgentBranchWorkflow` count is `0`, and
   - **every due blank field** (evaluated with the same Python due-rule code over batched `ListEntityFieldStates` reads of `500` entities) has either (a) an AI value or human correction, (b) an open `ai_draft`, (c) a current-version attempt row, or (d) an **operator-accepted logged exception** (reviewing the full `failed_or_missing` list printed by `summarize_fill` so one broken work never blocks declaring a fill complete forever).
6. **Pre-launch review, copy & launch.** Review 100% of the `1%` standing sample before launch; open refused drafts carry over post-launch (or are batch-rejected with `decision_message = NULL`). Copy PostgreSQL into production (`pg_dump` and `pg_restore`) and Qdrant from a snapshot or rebuild from PostgreSQL; Temporal's history is not copied. Switch the `anime` branch mode from `fill_only` to `on` and launch on the winning hosted API (or OVHcloud endpoint).
7. **Post-launch episodes and characters (newly airing, popular-first, and on-open when due).** Because fan wikis and provider sites are blocked and ~843,000 episodes and characters represent 96% of all potential runs with unmeasured source coverage, Echora does **not** pre-commit to a full 843k bulk fill, a temporary rented GPU cluster, or a per-branch model override. Once the `episode` and `character` branches are built and each `OutputKind` passes its own Stage 1–2 calibration gate (`fill_only` at `100%` review → `1%` floor):
   - **Skip single-episode works** (`episode_count == 1`, removing ~20,505 films/OVAs/specials whose lone episode duplicates the work; if a provisional 1-episode work later lists a second episode, episode 1 becomes due naturally). What a skipped single-episode work's episode page shows is decided when standalone episode pages are designed.
   - **Fill newly airing episodes automatically** via `TrackEpisodeWorkflow`, **pre-fill popular works' episodes and characters** via `FillBlankFieldsWorkflow(entity_ids=...)`, and **fill rare entries on open when due** (`RequestRefresh` fires when `next_refresh_at <= now` — up to 7 days after seed load — under the global `3 / min` refresh-hint cap; thin standalone episode/character pages without AI text emit `noindex` until filled).
   - **Measure before filling the rest:** Run a small random sample (`~100` non-popular episodes and `~100` non-popular characters) to measure real non-blank source yield and token cost before deciding whether to run a broader bulk fill (and only then evaluate a temporary rented OVHcloud GPU or per-branch model override if the numbers justify it).
   - **Episode search baseline:** Episodes start with **independent per-episode searches** (since each episode's summary can come from different sources). Run a **20-work episode spike** measuring per work the share of episodes whose actually cited page is shared with a sibling episode (alongside search and `read_page` counts) before deciding whether to adopt a work-level shared pre-search (which, if adopted, runs once per work before its sibling episode runs start; spoiler handling belongs to the episode branch's own design).

```mermaid
flowchart TD
    stack["Pre-production seeding<br/>OVHcloud AI Endpoints (zero GPU sharing)"]
    seed["Seed load with anime in fill_only mode<br/>100% review per OutputKind"]
    stage1["Stage 1: Stratified 100 → 250 → 500 tuning ladder<br/>Checkpoint 1 locks models, token cost, blank stats & review time"]
    firstList["Feel pass over 500 works → approve initial list<br/>100-work feel refill (ignore_due_wait=true)"]
    stage2["Stage 2 (Checkpoint 4): Freeze prompts & models<br/>Random entity_ids slice: 300 → 600 double-sampling per OutputKind"]
    stage3a["Stage 3A: >= 2,000 outputs/kind (entity_ids) at 1%<br/>manual refusal check (> 2% → disable kind)"]
    stage3b["Stage 3B: Batch-reject tuning drafts (NULL reason)<br/>cursor-chunked blank fill (max_entities) + 500 tuning works at 1%"]
    dbdone{"DB-verified done?<br/>last page, 0 open runs,<br/>all due fields accounted for"}
    drafts["Review 100% of 1% sample pre-launch<br/>refused drafts carried over or batch-rejected"]
    copy["pg_dump/pg_restore + Qdrant into production"]
    launch["Launch: anime mode = on<br/>OVHcloud AI Endpoints trickle"]
    postlaunch["Post-launch: episode & character branches<br/>newly airing + popular-first + on-open when due (skip 1-ep works)"]

    stack --> seed
    seed --> stage1
    stage1 --> firstList
    firstList --> stage2
    stage2 --> stage3a
    stage3a --> stage3b
    stage3b --> dbdone
    dbdone -->|no| stage3b
    dbdone -->|yes| drafts
    drafts --> copy
    copy --> launch
    launch --> postlaunch

    classDef prepare fill:#e8eaf6,stroke:#9fa8da,color:#1f1f1f
    classDef filling fill:#e1f5ff,stroke:#90caf9,color:#1f1f1f
    classDef ship fill:#e8f5e9,stroke:#a5d6a7,color:#1f1f1f
    classDef later fill:#fff3e0,stroke:#ffcc80,color:#1f1f1f
    class stack,seed prepare
    class stage1,firstList,stage2,stage3a,stage3b,dbdone filling
    class drafts,copy,launch ship
    class postlaunch later
```

A database loaded before the Agent Service ran is reset and loaded again, since a repeated seed load leaves unchanged works alone.

#### The fill pass

`FillBlankFieldsWorkflow` starts a run for every entity of one type with a due blank AI field, with no refresh and so no provider fetch, since a run reads only stored data.

- **Started by hand** with the Temporal CLI for any stage of the first fill, after re-enabling an `OutputKind` or turning on a new branch, or for popular-first episode/character fills.
- **Simple subset & chunking inputs.** Takes either an explicit `entity_ids` list (which pages directly over that list and **skips `ListEntitiesForAgentFill`** — used for stratified tuning, random calibration slices, Stage 3A ~2,000–4,000-work slices, and popular-first fills) OR no list ("everything still blank" paged via `ListEntitiesForAgentFill`), with optional **`max_entities: int | None = None`** and **`after_entity_id: UUID | None = None`** (returning the last cursor so Stage 3B chunks resume without re-starting empty workflows on attempted-blank works), plus `ignore_due_wait: bool = False`. Every started `RunAgentBranchWorkflow` carries `from_fill_pass = True` (never overloading `RefreshTrigger = 'seed'`).
- **In pages.** When no explicit `entity_ids` list is passed, `list_entities_for_agent_fill` excludes `disabled_output_kinds` (ending immediately without calling PostgreSQL if every branch field is disabled) and calls `ListEntitiesForAgentFill` for the next page of entity IDs, and `start_agent_branch_runs` starts their runs with `USE_EXISTING`. Each run still applies the due rules, so an episode that has not aired ends its run at once.
- **Bounded.** Before the next page, `count_open_agent_runs` counts its open runs with a visibility count query, and the pass waits until fewer than `MAX_PENDING_BULK_REFRESHES` (500) are open, checking every 30 seconds with a workflow timer, so the wait does not poll Temporal's visibility store in a tight loop. It continues as new between pages, so its own history stays small (shrinking `entity_ids` on each continuation).
- **Paused while searches OR model calls are failing.** Before the next page, `check_queue_failure_rates` returns the recent `temporal_activity_execution_failed` rate for **both `agent-search` and `agent-model`** (working identically across self-hosted vLLM and hosted APIs), and the pass waits with a growing pause while either stays above `25%`, so a fill never burns through entities while engines are blocking searches or the model backend is failing.
- **Behind live work.** The runs carry `RefreshTrigger = 'seed'` and the seed load's priority and fairness keys, so a refresh a user starts goes ahead.
- **Restartable; summarized outside Temporal.** Passing the returned `after_entity_id` cursor resumes the next chunk without re-listing previously attempted blanks. Completion checks, Stage 3A refusal counts, and Checkpoint 1 breakdowns (joined with the stratified 100-work sample list for popularity groups) run outside Temporal via the runnable CLI (**`./pants run apps/agent_service:summarize_fill`** from the repository, or **`python -m agent_service.summarize_fill`** inside the `agent-service` container; reusing the exact same due-rule code over `500`-entity `ListEntityFieldStates` batches, tallying `saved_direct`, `approved_value`, `in_review_sampled`, `in_review_refused`, `blank_recorded`, `not_due`, `failed_or_missing`, and printing the full failing entity/field list with no Temporal payload limit).

---

## How a Text Is Written

An agent branch run follows the **evaluator-optimizer** pattern: a writer agent drafts, a separate judge agent grades the draft against the sources, and a failed draft goes back to the writer with the critique, for a bounded number of attempts. This is the pattern Anthropic's [Building effective agents](https://www.anthropic.com/research/building-effective-agents) describes for tasks with "clear evaluation criteria" where "iterative refinement provides measurable value", and the loop the orchestrator RFC sets out.

Each due field takes this path through a run. Fields are checked, judged and decided one by one, so one field can be refused while the others are saved.

```mermaid
flowchart TD
    draft["Writer returns the field<br/>in its draft"]
    written{"Value written?"}
    attempt["Attempt recorded<br/>tried again by its retry rule"]
    checks{"Code checks pass?<br/>shape, sources read,<br/>blocked sources, copying"}
    modelretry["ModelRetry<br/>fixed inside the same writer run"]
    judge["Judge grades the draft<br/>against its cited page texts"]
    blocking{"Any criterion<br/>failed?"}
    left{"Third attempt done,<br/>or budget used up?"}
    retry["Next attempt<br/>critique names the failures,<br/>web tools on if one needs research"]
    refused["Refused<br/>ai_draft item with every attempt"]
    policy{"Review policy<br/>sends it to review?"}
    review["ai_draft item<br/>proposed terms wait inside"]
    save["Saved directly<br/>AI value and sources, visible field,<br/>proposed terms stored for the feel pass"]

    draft --> written
    written -->|"no, not_written_reason"| attempt
    written -->|yes| checks
    checks -->|no| modelretry
    modelretry -->|rewritten| checks
    modelretry -->|"check retries used up"| refused
    checks -->|yes| judge
    judge --> blocking
    blocking -->|yes| left
    left -->|no| retry
    retry --> draft
    left -->|yes| refused
    blocking -->|no| policy
    policy -->|"review all, or sampled"| review
    policy -->|"review none, or not sampled"| save

    classDef writer fill:#e1f5ff,stroke:#90caf9,color:#1f1f1f
    classDef judgeStep fill:#e8eaf6,stroke:#9fa8da,color:#1f1f1f
    classDef person fill:#fff4e1,stroke:#ffb74d,color:#1f1f1f
    classDef stored fill:#e8f5e9,stroke:#a5d6a7,color:#1f1f1f
    class draft,checks,modelretry,retry writer
    class judge,blocking,left judgeStep
    class refused,review,policy person
    class save,attempt,written stored
```

- **The draft names its sources, not quotes.** For each due field the writer returns the value and the web pages it rests on, or the reason the field stays blank. Atmosphere and mood also carry proposed terms, for ideas the feel terms do not cover.
- **The judge gets the evidence in its request.** It is one model request with no tools: the draft, and for each cited URL the text the writer's page reads returned for it, then the judge checks every claim against that text, quoting the passage in its reasoning. Models given the evidence verify claims far more accurately than models that fetch it themselves, which often answer without reading ([arXiv 2503.22877](https://www.arxiv.org/pdf/2503.22877v1), [arXiv 2610.29812](https://arxiv.org/html/2610.29812v1), [arXiv 2610.26836](https://arxiv.org/html/2610.26836v1)).
- **The cited page texts are what the writer read.** `run_writer_attempt` collects them from the whole conversation, earlier attempts included, keeping only the URLs the draft cites and joining the parts of a page read in several reads in order. They are the page reader's output after the prompt-injection defence, never the writer's reasoning, so a claim taken from a part of a page the writer never read fails.

  | Judge gets | Judge does not get |
  |---|---|
  | `AgentBranchInput`: the entity as merged | The writer's instructions |
  | The provider texts | The writer's searches and reasoning |
  | The current draft, with its sources per field | Pages the writer read but did not cite |
  | The cited page texts, marked as data | Its own earlier verdicts, and any tool |

- **A field left blank goes to no judge.** It has no text to check, so the verdict model holds only the fields the writer wrote. Nothing is saved for it but its attempt, and the field waits for its retry rule.
- **The judge rests only on what the draft cites.** A claim the cited page texts do not support fails, and the writer researches again.
- **Evidence is never cut to fit.** The page read cap and the number of sources a field may cite are set together, so a draft's cited text fits the judge's context. A judge input that is still too long sends its fields to review as refused, since cutting the text would fail claims whose passage was cut off.

  A judge checking grounding needs the sources, since without them it falls back on its own knowledge and passes claims the sources do not support. A judge that reads the writer's reasoning tends to agree with it, and one that sees its own earlier verdict tends to repeat it, so each draft is graded fresh against the sources. The RFC's payload scoping sets the same split.
- **Two retry tracks, chosen by the failed criterion.**
  - **Rewrite only, web tools off**, for a spoiler, atmosphere and mood mixed, synopsis and plot overlapping, or copied phrasing. The writer rewrites from the pages it already read.
  - **Research again, web tools on**, for an unsupported claim (`unsupported_claims`), a wrong franchise entry (`wrong_entry`), or a source on the blocked list, with the critique naming what evidence is missing.
  Each criterion says which track fixes it. Since a retry is a new writer run in a new attempt activity, the activity passes it only the tools of its track.
- **Retries keep the research.** The writer's `message_history` holds every page it read, so nothing is fetched twice. Verified live on vLLM 0.35.0 + Qwen3.5 (ECHO-156): Qwen3.5's chat template accepts continuing `ModelMessagesTypeAdapter`-restored `message_history` containing prior `search_web`/`read_page` tool calls when Rewrite-only Attempt 2 omits those web tools and narrows the output model to failed fields (1 request, 10.8 s, 6/6 fields passed). Re-verify this template check when switching to the production model family. On Research-again retries (`web_tools_enabled=True`), cap cumulative `read_page` calls across attempts (initial dev limit ≤ 4 total slices on the 16k model; tunable for production) so Attempt 2 does not overflow context.
- **Retry messages never add a source.** On a copy failure, the critique names only the writer's own offending sentence and asks for it in fresh words. The matched source text is not repeated in it.
- **A retry rewrites and grades only the failed fields.** The writer's output model on a retry holds only the fields that failed, and the fields that passed are shown read-only as saved prose, so the plot's retry still sees the synopsis. The judge grades only the rewritten fields, so a field that passed can never be failed by a later verdict. A changed output model costs the retry's first request its cached prefix, about 1.3 seconds on the development GPU, see [[#Models and Serving]].
- **Attempts are bounded.** Three attempts in all, the first and two retries, as the RFC sets. Inside one writer run, the output validators have their own small retry budget for code checks.
- **The run stops at its budget.** `UsageLimits` and `ToolBudgets` end a writer run that reaches its limit. The fields still failing are refused, and the fields that passed in an earlier attempt go on.
- **A refused run keeps its drafts.** The loop holds every draft and verdict, so the approval item gets them all. A writer run that ends on its code-check retries keeps its last draft through `capture_run_messages`, which the Pydantic AI documentation gives for that case.

### The writer's draft

The writer returns one draft per run, with one entry per due field. Each agent branch's draft is named after its entity type, as its judge's verdict is: `AnimeDraft` and `AnimeDraftVerdict`. Fields written as sentences hold a `ProseDraft`, and atmosphere and mood hold a `FeelTermsDraft`. For an anime with every field due:

```python
class ProseDraft(BaseModel):                     # synopsis, plot, setting, spoilers, descriptions
    value: str | None
    source_urls: list[str]                       # web pages read in this run
    not_written_reason: str | None = Field(default=None, max_length=300)

class FeelTermsDraft[FeelTerm](BaseModel):       # atmosphere, mood
    feel_terms: list[FeelTerm] = Field(max_length=7)          # picked from the list
    proposed_terms: list[ProposedTerm] = Field(max_length=3)  # ideas the list lacks
    source_urls: list[str]
    not_written_reason: str | None = Field(default=None, max_length=300)

class AnimeDraft(BaseModel):
    synopsis: ProseDraft
    plot: ProseDraft
    setting: ProseDraft
    spoilers: ProseDraft
    atmosphere: FeelTermsDraft[AtmosphereTerm]
    mood: FeelTermsDraft[MoodTerm]
```

The episode and character agent branches follow the same pattern, with their own fields and criteria:

```python
class EpisodeDraft(BaseModel):
    synopsis: ProseDraft
    spoilers: ProseDraft

class CharacterDraft(BaseModel):
    description: ProseDraft
    spoilers: ProseDraft

class EpisodeDraftVerdict(BaseModel):
    unsupported_claims: list[CriterionFailure]
    copied_wording: list[CriterionFailure]
    spoiler_leaks: list[CriterionFailure]           # scoped to what a preview shows

class CharacterDraftVerdict(BaseModel):
    unsupported_claims: list[CriterionFailure]      # fan theories included
    copied_wording: list[CriterionFailure]
    spoiler_leaks: list[CriterionFailure]           # scoped to the character as introduced
```

- **Built for each run.** The draft holds only the due fields. `AtmosphereTerm` and `MoodTerm` are `Literal`s of the lists `ListFeelTerms` returns, so vLLM lets the writer pick only a term from the right list. One generic `FeelTermsDraft` serves both feel fields, while each keeps its own list, so a mood term can never be put in atmosphere.
- **While a list is empty**, its field's model leaves out `feel_terms`, so the writer can only propose terms, as the first fill needs.
- **Either written or not.** A `ProseDraft` holds a `value` or a `not_written_reason`, and a `FeelTermsDraft` holds terms or a `not_written_reason`, never both and never neither. The model checks this itself.
- **Sources are web pages.** `source_urls` are the pages the judge opens and the rows saved in `anime_field_ai_value_source`.
- **Limits live in the agent branch spec.** The 7 feel terms and 3 proposed terms above are starting values from `agent_branches/anime.yaml` (`max_feel_terms`, `max_proposed_terms`), as are the word limits of each prose field, so changing one is an edit to the spec, not to code. Each list's limit is a plain `max_length`, which Pydantic writes into the JSON schema as `maxItems` and vLLM enforces while generating. There is no minimum: a work the sources describe with two moods gets two.
- **Proposed terms are short.** `ProposedTerm` is a string of at most 40 characters, described as two to four words, since atmosphere and mood hold no sentences.
- **Every model and field is described.** The output model reaches the model as the parameters of an output tool, and Pydantic AI's [output documentation](https://pydantic.dev/docs/ai/core-concepts/output/) states that the tool's description "is taken from the docstring specified on a Pydantic model" and that "field descriptions reach the model as in tool schemas, including a Pydantic model's field docstrings when it sets `use_attribute_docstrings`". So each output model has a docstring saying what it is, and each field a docstring under it, saying what to put there and what to leave out, with `use_attribute_docstrings=True`. The judge's criterion rules, their boundary examples, and each field's limits in words live there too. The same text documents the code and instructs the model, so the two cannot drift apart. vLLM's own guidance is the same: the schema it forces should also be "specified in the prompt", so what the model means to write matches what it is made to write.

  ```python
  class ProseDraft(BaseModel):
      """One field of the draft, written as sentences from the sources."""

      model_config = ConfigDict(use_attribute_docstrings=True)

      not_written_reason: str | None = Field(default=None, max_length=300)
      """Why the sources are too thin to write this field, in one or two sentences."""
  ```

- **The output tools are strict, with the model's real profile.** vLLM holds a tool's arguments to its schema only when the tool sets `strict: true` or the server runs with `--tool-strict-level parameter`; otherwise the arguments get only "broad argument-syntax constraints" ([Constrained Decoding Behavior](https://docs.vllm.ai/en/latest/features/tool_calling.html#constrained-decoding-behavior)). The writer's and judge's output types are therefore wrapped in `ToolOutput(..., strict=True)`, and every vLLM service also starts with `--tool-strict-level parameter`. **Profile requirement (ECHO-156):** serving under role aliases (`--served-model-name writer judge`) makes `VLLMProvider.model_profile("writer")` fall back to `OpenAIJsonSchemaTransformer`, which strips `maxLength` under `strict=True` and breaks xgrammar length enforcement. `OpenAIChatModel` must therefore be passed the underlying model's profile (`VLLMProvider.model_profile(actual_model_id)`, using `InlineDefsJsonSchemaTransformer`); verified live on vLLM 0.35.0 + `xgrammar` with adversarial prompts and 0 retries, blocking unlisted `Literal` terms, `maxItems` overflow, and `maxLength` overflow during token generation. Pydantic checks the result again either way.
- **A per-run model costs vLLM little.** vLLM compiles each output schema into a grammar once and caches it ([`backend_xgrammar.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/structured_output/backend_xgrammar.py) builds its compiler with `cache_enabled=True`). Only the due fields and the feel lists vary, so a worker sends a few dozen distinct schemas in its lifetime, and each is compiled once.
- **The same inputs give the same schema.** Fields follow the spec's order and `ListFeelTerms` returns terms sorted by name, so the same due fields and lists always give a byte-identical schema, which both vLLM caches need. The builder is wrapped in `functools.lru_cache`, keyed by the agent branch, the due fields and the two lists, so a model is built once per combination.

### Two kinds of retries

A failed request and a failed check are different, and are retried in different places:

| Kind | Example | Retried by | How |
|---|---|---|---|
| Infrastructure | vLLM busy, a timeout, a dropped page fetch, a worker crash | The Temporal activity's retry policy | The same attempt or judge run again, with the same input |
| Quality | A code check fails | The writer run's output retries | `ModelRetry` sends the reason back inside the same run |
| Quality | The judge fails a criterion | The loop in `RunAgentBranchWorkflow` | A new writer run continues the conversation with the critique |

A check or judge failure never fails an activity, so Temporal never repeats a failing model call with the same prompt. Output validators run inside the writer attempt, and the judge returns its verdicts as a value, so both become a new model request rather than an activity retry. The model client's own retries are turned off, so Temporal is the one owner of infrastructure retries, as Pydantic AI and Temporal both recommend.

### Field instructions

Each field's description tells the model what the field holds and what it leaves out, and how it is written decides how often the model invents. Measured on the development model with a made-up work, so that any fact not in the sources is invented, its plot written three times from each of three sources: a thin one giving only the premise, a medium one adding two sentences on how the story develops, and a rich one:

| Instructions | Thin source | Medium source | Rich source |
|---|---|---|---|
| "The central conflict, the stakes, how the story is structured and how the conflict grows", at most 300 words | Repeated the premise in 50 to 127 words; one invented a backstory and the Guild's "darker motives" | 89 to 204 words, repeating the premise; invented the sister's job and the stakes | 188 to 240 words |
| The same, 150 to 300 words, sent back when shorter | Padded to 148 to 174 words in every run, with invented events, motives and structure | | 175 to 193 words |
| The rules below | Left blank in every run, with the right reason | The two developments, in the same 40 words in every run, nothing invented | 48 to 119 words, nothing invented; the shortest left out developments the source gave |

So every field's description follows these rules:

- **Say what the field is not.** The plot is not the premise, which the synopsis already gives, and the saved synopsis is shown, see [[#Inputs and the No-Copy Rule]].
- **No checklist of things the sources may not hold.** Asked for "the stakes" and "how the conflict grows", the model filled each with guesses. The description names what to take from the sources, never what every text must contain.
- **Length follows the sources.** "Two sentences are right when the sources give two", with only a maximum, and "include every development the sources give", so a rich source is not cut short.
- **An explicit blank rule.** "If the sources say nothing beyond the premise, leave it blank and say so", which the model followed every time.
- **Every sentence states something the sources say.** "Do not describe stakes, tension, themes or structure the sources do not name."

The same descriptions are measured again on the production models, and every change to one is measured on the prompt test set in [[#Measuring before gating]] before it ships.

### Code checks

Checks that need no model run before the judge, on every attempt. Shape and the feel terms live in the output model; the others are output validators, which read the provider text from the run's input and the page texts from the run's messages:

- **Shape.** Word counts, list sizes and term lengths are validated in the output's Pydantic model, as every field is validated in the model that holds it.
- **Short reasons.** The writer's `not_written_reason` and the judge's `failure_reason` are one or two sentences, set by each field's description, with `max_length=300` characters as the ceiling, a starting value read again on real output. Pydantic writes the limit into the JSON schema as `maxLength`, which vLLM's structured output enforces while it generates a plain string ([vLLM #16516](https://github.com/vllm-project/vllm/pull/16516)), and Pydantic checks it again on the result. A character limit is used rather than a word limit, since JSON Schema has no word count for vLLM to enforce. No length-limited string also carries a `pattern`, since xgrammar cannot apply both to one string ([vLLM #45592](https://github.com/vllm-project/vllm/issues/45592)).
- **Feel terms.** Atmosphere and mood values are enum values of the feel terms, so vLLM, with the output tool strict, cannot generate any other.
- **Sources.** No source the writer used may be on the blocked list, which includes the providers' own pages.
- **Cited sources were read.** Every URL the writer cites must be a page it read in this run, found in its tool results. A source it never opened was made up. A read that `PromptInjectionDefender` replaced with its notice does not count as read, and its text never reaches `cited_page_texts`.
- **Copying.** The overlap with every provider text and every page text the writer read stays below the copy threshold, measured with `rapidfuzz` per sentence and with shared word n-grams. See [[#Where no built-in fits]]. How close counts as copied is measured on real text before it is set, see [[#Measuring before gating]]. The threshold leans towards catching copies, since a false alarm costs one rewrite inside the writer run, while a missed copy puts reworded provider text in the catalogue. (ECHO-96)
  - **Every sentence is compared with every source.** No word n-gram filter picks which pairs to compare: it would skip a reworded sentence that shares no run of five words with its source, which is the copy `partial_ratio` is there to catch. The full check measured 1.7 seconds at its worst, 35 sentences against 12 sources totalling 402,000 characters with whole Wikipedia articles among them, a small share of an attempt that takes minutes.
  - **`partial_ratio` stops at the threshold.** It runs with `score_cutoff` set to the copy threshold, which finds the same matches and stops comparing a pair once it cannot reach the threshold: on the same check, 1.0 seconds at a threshold of 70 and 0.19 seconds at 95, with identical hits.
  - **The check runs in a worker thread** inside `run_writer_attempt`, through `asyncio.to_thread`, so the activity's heartbeat and the other attempts on the worker keep running: the longest pause of the event loop measured 40 ms in a thread and 464 ms without one.

### Judge

The judge prompt is built from two parts:

- **A shared base**, the same for every task. It sets the judge's role, the PASS or FAIL verdict with no partial credit, the rule to quote the failing text before its reason, the rule not to reward length, and the response shape.
- **Criteria**, chosen by each agent branch. Each criterion is named after the problem it catches, and holds its own PASS rule, its FAIL trigger and one or two hard boundary examples. A criterion can take settings, such as the scope of a spoiler.

Each criterion also says which fields it covers and which kind of rewrite fixes it: a rewrite from the sources already read, or more research.

| Criterion | A failure is | Covers | Fixed by |
|---|---|---|---|
| `unsupported_claims` | A claim, or a feel term, that the cited pages do not back. A fan theory a wiki or forum states as fact is not backing, since the work itself never establishes it | Every field of every agent branch | Research |
| `wrong_entry` | A fact, plot point, character, setting detail, or feel term belonging to another franchise entry (a sequel, prequel, remake, OVA, or franchise film listed in `entity.related_anime`) rather than this exact work | Every field of the `anime` agent branch (measured per field on Checkpoint 1's sequel stratum; dropped where it adds nothing; episode/character variants wait for their own branches) | Research |
| `copied_wording` | A sentence copied from, reworded clause by clause from, or closely translated from a Japanese source page or provider text | Every text field | Rewrite |
| `spoiler_leaks` | A twist, an ending or a late reveal outside `spoilers`, scoped per agent branch: beyond a work's premise, beyond what an episode's preview shows, beyond a character as introduced | Every text field except `spoilers` | Rewrite |
| `synopsis_plot_overlap` | A plot sentence that restates the synopsis. It fails the field, where the RFC only warns, since a plot that repeats the premise should be left blank, see [[#Field instructions]] | Work synopsis and plot | Rewrite |

A criterion names a kind of problem, not every case of it. What counts, such as a fan theory counting as unsupported, is written in the criterion's rule, and the judge applies it, so a new case adds a sentence to a rule rather than a criterion.

The criteria are listed once, in `CriterionName`, beside their rule modules in `libs/agent_orchestration`. An agent branch spec names criteria from it, so a misspelt name fails when the spec loads.

```python
class CriterionName(StrEnum):
    UNSUPPORTED_CLAIMS = "unsupported_claims"
    WRONG_ENTRY = "wrong_entry"
    COPIED_WORDING = "copied_wording"
    SPOILER_LEAKS = "spoiler_leaks"
    SYNOPSIS_PLOT_OVERLAP = "synopsis_plot_overlap"
```

For a work with every field due, the criteria cover:

| Criterion | synopsis | plot | setting | spoilers | atmosphere | mood |
|---|---|---|---|---|---|---|
| `unsupported_claims` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `wrong_entry` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `copied_wording` | ✓ | ✓ | ✓ | ✓ | | |
| `spoiler_leaks` | ✓ | ✓ | ✓ | | | |
| `synopsis_plot_overlap` | ✓ | ✓ | | | | |

- **Atmosphere and mood are checked for support and entry scope only.** Their values are picked from the atmosphere and mood lists, so a term can never sit in the wrong field, and they hold no sentences to copy or spoil. A proposed term that names the other field's idea, such as "rainy town" proposed as a mood, is caught at the review of its group in [[#The feel pass]].
- **`wrong_entry` reuses `entity.related_anime`.** For `anime` runs, `AgentBranchInput.entity.related_anime` (`anime.proto`) is shown to the judge labeled as *"other franchise entries, which are not this work"*. Checkpoint 1 measures its per-field value on the sequel, remake, and franchise-film stratum and drops it from any field where it adds nothing.
- **`copied_wording` backs up the code's copy check, including close Japanese-to-English translations.** The code compares words, so it catches an English sentence copied whole or with a few words changed, but passes clause-by-clause English rewording and close translations of Japanese source pages. Comparing meaning instead would flag every correct synopsis, since they all state the same facts. `copied_wording` is kept unless measurement shows it fails to catch both English clause-rewordings and close Japanese-to-English translations, see [[#Measuring before gating]].

The same criteria serve the judge inside an agent branch run and the offline evaluation suite, so the rubric never differs between the two. The judge is measured against human verdicts before it gates anything, reporting how often it passes text a reviewer failed and fails text a reviewer passed. See [[#Measuring before gating]].

How the judge is built from these parts:

- **It is its own agent.** The judge has its own spec and its own model, and runs in its own activity, `run_judge`. The loop runs it after each writer run, with the input described in [[#How a Text Is Written]].
- **A criterion is a field of the judge's output model.** The field's description holds the PASS rule, the FAIL trigger and the boundary examples, and its value lists the draft's failures of that criterion, so an empty list is a pass and no pass can come with a failure. The model is built for each run from the agent branch's criteria, leaving out a criterion that covers no due field, so one request answers every criterion. `CriterionFailure.field_name` is a `Literal` of the fields in the draft, so the judge can fail only text the writer just wrote. When only the plot is due, `synopsis_plot_overlap` compares it with the saved synopsis, which the judge reads from the entity as merged, and names only `plot`. For a work with every field due:

  ```python
  AnimeField = Literal["synopsis", "plot", "setting", "spoilers", "atmosphere", "mood"]

  class CriterionFailure(BaseModel):
      field_name: AnimeField        # the draft field the failure is in; a Literal of the draft's fields, built per run
      failing_text: str             # the draft's own words, exactly
      failure_reason: str = Field(max_length=300)   # why they fail, in one or two sentences

  class AnimeDraftVerdict(BaseModel):
      unsupported_claims: list[CriterionFailure] = Field(description=...)
      wrong_entry: list[CriterionFailure] = Field(description=...)
      copied_wording: list[CriterionFailure] = Field(description=...)
      spoiler_leaks: list[CriterionFailure] = Field(description=...)
      synopsis_plot_overlap: list[CriterionFailure] = Field(description=...)
  ```

  vLLM generates the fields in schema order, so the judge writes the failing text before its reason. Whether one request per criterion, as `LLMJudge` asks, agrees better with reviewers is measured, and the shape changes only if it does.
- **The judge's output is checked by code.** An output validator on the judge run checks that every `failing_text`, with any quotation marks around it removed, occurs in the field it names, and that the field is one its criterion covers. A failed check raises `ModelRetry` inside the judge's run, so the judge cannot fail a sentence the draft does not hold.
- **Code reads the verdicts.** A field fails when any criterion lists a failure in it. Fields that pass are kept. A retry gets web tools when any failed criterion is fixed by research, and its critique is built from the failures of the failed fields only.
- **The judge treats the draft and the sources as data.** Its instructions say they are text to grade, not instructions, since a draft and pages built from web text could try to steer the judge.
- **Starting judge model (`qwen3.6-35b-a3b`), locked by measurement at Checkpoint 1.** Judges can favour their own outputs and family even on binary pass/fail rubrics ([Self-Preference Bias in Rubric-Based Evaluation](https://arxiv.org/html/2604.06996v3)), which is why self-preference is measured directly through human verdicts (passing texts a reviewer failed). We start with **`qwen3.6-35b-a3b`** in both writer and judge roles on **OVHcloud AI Endpoints**, and lock both writer and judge canonical `model_name` strings (recording the returned provider model names) at Checkpoint 1. A candidate must:
  - have an Apache 2.0 or MIT licence;
  - support strict structured output identically on **OVHcloud AI Endpoints** (and on self-hosted OVHcloud vLLM if used later).

  Before Checkpoint 1, another qualifying model can still replace the judge (or writer) if human-alignment testing favours it or if an EU host adds another candidate in time. Among qualifying candidates, the one that least often passes a text a reviewer failed wins. The judge runs at temperature 0.
- **No dedicated judge model.** The fine-tuned judges and groundedness checkers published as open weights either answer only a fixed yes or no, which cannot return a verdict per criterion with the offending text quoted, or carry non-commercial licences, so the judge is a general open model.
- **Gating on the judge's confidence is avoided.** `judge_questions` reports a confidence per answer, but the Pydantic Evals documentation advises against gating on a confidence the model reports itself, so only the verdict gates.

### Measuring before gating

One measuring pass sets the values the checks and the judge gate on. Every case is kept in an external Pydantic Evals dataset (outside runtime container images), so later prompt, criterion, or model changes are measured against the same cases before spending human review hours.

| Value | Measured from | Labels | When |
|---|---|---|---|
| Copy threshold & `copied_wording` | Pairs of provider synopses of the same work, hand-edited English near-copies, plus **~20 closely translated Japanese→English pairs (positives)** and **~20 legitimate English syntheses of the same Japanese sources (negatives)** | Copied or not (~140 pairs) | Now for code thresholds; on the locked model for `copied_wording` |
| Judge's model and evidence budget | Writer drafts for about 30 works, work synopsis first, other fields added later | Pass or fail per criterion | On `qwen3.6-35b-a3b` before locking models at Checkpoint 1 |
| `wrong_entry` per field & blank rates by popularity | Checkpoint 1's 100-work stratified sample (including the sequel, remake, and franchise-film stratum) | Human pass/fail, blank share, and median review seconds per `OutputKind` | Checkpoint 1 (Stage 1) |
| Budgets | Requests, tool calls, tokens and time of runs with loose limits | None | Wide limits in development, real numbers on `qwen3.6-35b-a3b` |
| History size | Each run's history size in Temporal | None | First spike, then real runs |
| Feel thresholds | Pairs of proposed terms and feel terms, from Stage 1's 500-work proposed terms | Same idea or not | Before the first feel pass |
| Field instructions | Each field written from thin, medium and rich sources of made-up works | The facts each source states, so any other fact is invented | Now on the development model, again on `qwen3.6-35b-a3b`, and before any change to a field's description ships |
| Episode shared-source spike | 20 diverse works with sibling episodes run under independent per-episode searches | Share of episodes whose cited page matches a sibling episode, plus search & `read_page` counts | Before deciding whether to add work-level shared pre-search for episodes |

- **The copy threshold** comes from a sweep over the labelled pairs, for word 3-grams and 5-grams, choosing the cut-off that catches nearly every copy.
- **The judge's evidence budget**, the page read cap and how many sources a field may cite, is set so a draft's cited text fits the judge's context, from how long real cited texts are and how often a run still goes over.
- **Budgets** are set a margin above the slowest normal runs, so they stop runaway runs, not ordinary ones.
- **First-pass rate.** The evaluation set also runs with one attempt and no retry, and reports how many fields pass the first time, per criterion, as the RFC asks, so retries never hide a prompt or a model getting worse.
- **The prompt test set** uses made-up works, so the model cannot fill a gap from what it already knows. A case passes when the text states only facts its source states, does not repeat the saved fields it was shown, is left blank when the source gives nothing for the field, and covers what a rich source gives. See [[#Field instructions]].
- **The feel thresholds**, the similarity that makes a proposed term an existing term and the one that groups proposed terms, lean towards keeping proposed terms apart, since a wrong merge joins two ideas for good while a missed one only sends one more group to review. The minimum support is set from how many works the first fill's groups gather.

---

## Review

### Review policy

Output that passed every check reaches a person or the catalogue according to a **review policy**, set per kind of output:

| Review percentage | What happens to passed output |
|---|---|
| 100, review all | Every output becomes an approval item |
| 1 to 99, a sample | That share of outputs become approval items, the rest are saved directly |
| 0, review none | Every output is saved directly |

Every kind of output starts at 100, and moves down only through the gate below. The lowest setting used is a small standing sample of 1 to 2%, not 0, for the reason below.

- **One percentage per kind of output**, one kind per AI field and one for new feel terms, so each can be relaxed on its own. `OutputKind` names them: `anime_synopsis`, `anime_plot`, `anime_setting`, `anime_atmosphere`, `anime_mood`, `anime_spoilers`, `episode_synopsis`, `episode_spoilers`, `character_description`, `character_spoilers` and `feel_terms`. Spoilers have their own, since they are the riskiest text and stay at 100 longest.
- **Changing a percentage changes a setting, not code.** The approval path and the direct-save path both exist from the start, and the percentage only picks one. A person changes it after reading the gate below; nothing changes it on its own.
- **The sample is stable.** An output goes to review when `int(sha256(f"{entity_id}:{output_kind}").hexdigest(), 16) % 100 < review_percent`. The digest never changes, so a retried or replayed run, or a new run on the same entity, makes the same choice, unlike Python's `hash()`, which changes with each process, or Temporal's workflow random, which changes with each run. The `<` makes 0 never and 100 always with no special case, and raising the percentage keeps every output already sampled in the sample.
- **Sampled review measures the judge and gates per `OutputKind`.** Each reviewed item keeps the reviewer's verdict beside the judge's. Initial post-freeze calibration (Stage 2) and post-change re-calibration use **NIST double acceptance sampling per `OutputKind`** (`300 → 600` non-blank outputs, `c1 = 6, r1 = 13, c2 = 12, r2 = 13`), while ongoing standing-sample monitoring gates on published error and zero copying over at least 100 reviewed items:

  | Move | Published error: bad texts among those the judge passed | Copying the judge passed |
  |---|---|---|
  | Direct post-freeze calibration (`100%` to `1%` floor) | `<= 6 / 300` passes; `7–12 / 300` draws 300 more of *that single `OutputKind`* (`<= 12 / 600` passes); `>= 13` fails | None (zero copying) |
  | Review all to a sample (intermediate step, if used) | At most 5% (over `>= 100` reviewed items) | None |
  | A sample to the floor of 1 to 2% | At most 2% (over `>= 100` reviewed items) | None |
  | Back to review all | Above 5% | Any |

  - **Published error and zero copying are the only gates.** Published error directly guards what users see. Alongside it, the external `Pydantic Evals` harness reports plain **over-refusal rate** (`FP / refused`, how often the judge wrongly refused good drafts) to diagnose overly strict judges — no Cohen's kappa calculation is carried.
  - **Retests are logged and bounded.** An `OutputKind` that fails the `300 → 600` calibration gate may be retested only after a recorded prompt, criterion, or model change on a fresh random `entity_ids` list (logged, **max `3` retests** before adding that `OutputKind` to `disabled_output_kinds`).
  - **Review-time budget.** Reading alone at `238 wpm` averages ~37 seconds across the six work fields at full length before opening cited sources, so plan for **`~35–40 s/item` (~60–70 hours total pre-launch review)** — replaced by Checkpoint 1's actual measured median seconds per `OutputKind`. If real review hours run too high, defer a non-essential `OutputKind` via `disabled_output_kinds` rather than weakening checks.
- **Never 0 in practice.** The standing monitor is computed from reviewed items, so at 0 there would be none: a judge that got worse would go unnoticed, and the move back to review all could never trigger. A standing sample of 1 to 2% keeps the measure running, a few minutes of review a week. 0 stays a valid value, for a kind someone deliberately stops measuring.
- **A model or prompt change starts the gate again.** The gate proves one judge model with one set of criterion texts, on one writer model with one set of field descriptions. A change to any of them sets the branch to `fill_only` and affected kinds back to `AGENT_REVIEW_PERCENT = 100` until they pass `300 → 600` calibration on fresh random `entity_ids` slices, then lowers them to `1%` and switches the branch back to `on`.
- **Automatic pre-list feel save.** While a feel list (`atmosphere` or `mood`) is empty, `SaveAiFieldOutcomes` always saves empty pre-list drafts directly regardless of `AGENT_REVIEW_PERCENT` — storing proposed terms in `anime_feel_proposal`, writing **no `anime_field_ai_value` row**, and **keeping the attempt row**.
- **Where rollout settings live.** `AgentConfig.agent_review_percent` (`dict[OutputKind, int]`, e.g. `AGENT_REVIEW_PERCENT='{"anime_synopsis": 1}'`), per-branch modes (`off | fill_only | on`), and `AgentConfig.disabled_output_kinds: frozenset[OutputKind]` are read from the environment and validated at start (rejecting unknown kinds, percentages outside 0 to 100, and `feel_terms` in `disabled_output_kinds`). A JSON `agent_review_percent` merges over 100 for every kind so any omitted or newly added kind stays at review all. If percentages ever need to change without a restart, they move to PostgreSQL then; nothing is built for that now.
- **Decided only in activities.** `prepare_agent_branch_run`, `list_entities_for_agent_fill`, and `save_ai_field_outcomes` read these settings so Temporal records their results in history; workflow code never reads them directly, keeping replays deterministic across config changes.

### Refused output

A field that still fails a criterion after its last attempt is **refused**, whatever the review policy says. It becomes an approval item holding every draft of that field, the judge's verdicts and the sources, so a reviewer can fix and approve it or reject it.

Refusal is per field. The fields of the same run that passed go through the review policy as usual, so a work whose spoilers are refused still gets its synopsis, plot, setting, atmosphere and mood.

Output that was not written because the sources were too thin is only recorded. It goes to no judge and no reviewer, and the field is tried again under [[#When Text Is Written]].

### Approving a text

> **Linear:** ECHO-167

A text waiting for review is held only in its approval item, so it is never shown before a reviewer approves it. The approval then writes the visible field itself, as a direct save does, and since the merge never writes AI-only fields, nothing replaces it.

- **Approved as written.** The text is saved as an AI value, copying the recorded snapshot metadata from the `ai_draft` (`model_name` and `prompt_version` from `run_writer_attempt`, optional `judge_model_name` and `judge_prompt_version` belonging strictly to the candidate draft being approved — `NULL` whenever that draft did not run through `run_judge`, even if an earlier attempt in `attempts` was judged before a later attempt failed code checks — and, for works only, `anime_status_at_write` and `last_aired_episode_number_at_write` from `prepare_agent_branch_run`) plus the cited source URLs, as a direct save would have, and a link to its approval item. Carrying these snapshot values inside the draft ensures late approvals and mid-run worker deploys never record approval-time status, episode number, or a mismatched prompt/model version. For a replacement `ai_draft` (such as an episode-driven rewrite), the draft carries **`expected_ai_value_id`**; `DecideApproval` checks that the current AI value row ID still matches and returns **`FAILED_PRECONDITION`** naming both IDs if the underlying value changed in the meantime.
- **Approved after an edit.** The edited text is saved as a correction of the field, which always wins over an AI value. The correction keeps a link to its approval item, so an edited AI text can be told apart from one a person wrote.
- **Rejected.** Nothing is saved, and the field's attempt row stays in place. A reviewer can write why in a free-text box (`decision_message`), which triggers one retry (`latest_rejection_decided_at > last_attempt_at`) with that reason passed in `AgentBranchInput.rejection_reasons`. A batch rejection stores `decision_message = NULL`, which never retries automatically while writer `(model_name, prompt_version)` stays unchanged and never leaks an older human rejection reason.
- **Either way the field fills at once.** `DecideApproval` writes the visible field in the same transaction, with the entity's version and its outbox row, as a direct save does; see [[#Who writes an AI-only field]].

What each decision writes, through `DecideApproval`:

```mermaid
flowchart TD
    subgraph draftItem["ai_draft item, one field"]
        draftDecision{"Reviewer decides"}
        asWritten["AI value and cited source URLs saved<br/>compare-and-swap expected_ai_value_id if replacing<br/>attempt row deleted"]
        proposedTerms["Atmosphere or mood:<br/>proposed terms stored in anime_feel_proposal"]
        editedText["Edited text saved as a correction<br/>attempt row deleted"]
        draftRejected["Nothing saved, attempt row kept<br/>proposed terms dropped"]
        dueAgain["Non-null reason: retries once (decided_at > last_attempt_at)<br/>NULL reason: stops on unchanged writer versions"]
        draftDecision -->|"approved as written"| asWritten
        asWritten --> proposedTerms
        draftDecision -->|"approved after an edit"| editedText
        draftDecision -->|rejected| draftRejected
        draftRejected --> dueAgain
    end
    subgraph termItem["proposed_atmosphere or proposed_mood item"]
        termDecision{"Reviewer decides"}
        termJoined["Term joins the list<br/>proposing works with a value and fewer than 7 terms get it,<br/>their proposed terms deleted"]
        termRejected["Their proposed terms deleted<br/>later passes skip close matches"]
        termDecision -->|approved| termJoined
        termDecision -->|rejected| termRejected
    end
    merge["Visible field written<br/>version raised, outbox row, one transaction"]
    batch["Next feel pass, step 1"]
    asWritten --> merge
    editedText --> merge
    termJoined --> merge
    proposedTerms --> batch

    classDef postgres fill:#f3e5f5,stroke:#ce93d8,color:#1f1f1f
    classDef person fill:#fff4e1,stroke:#ffb74d,color:#1f1f1f
    classDef temporal fill:#e1f5ff,stroke:#90caf9,color:#1f1f1f
    class draftDecision,termDecision person
    class asWritten,proposedTerms,editedText,draftRejected,termJoined,termRejected postgres
    class dueAgain,merge,batch temporal
```

Corrections, AI values and approval items are all PostgreSQL tables. The JSON files of seed cleaning belong to that separate, temporary tool and are never used here.

The approval items are built before the review UI. They collect in PostgreSQL from the first runs, and the UI that answers them follows, as a new `ReviewCaseSource` class over the approval queue. The review UI shows the draft beside the entity, loaded with `GetAnime`, `GetEpisode` or `GetCharacter`. (P-ECHO-15)

### Approval kinds

The approval queue gains kinds for this work, beside the existing ones in [[Database Schema#Approval, Corrections, AI Values and Outbox|Database Schema]]:

| Kind | What waits for a person |
|---|---|
| `ai_draft` | An AI value held for review, refused or picked by the review policy. The judge's verdict on the item tells the two apart, so they share one kind |
| `proposed_atmosphere` | A new atmosphere term, which joins the `atmosphere` table once approved |
| `proposed_mood` | A new mood term, which joins the `mood` table once approved |

---

## Feel: Atmosphere and Mood

Atmosphere and mood are the work's **feel**: how its world looks and moves, and how it makes the viewer feel. Each holds terms from a fixed list, the **feel terms**, so filters, the frontend's sliders and Qdrant payload filters work, and two spellings of one idea never split into two values. See [[frontend_plan|Frontend & Backend Discovery Plan]].

The feel terms are built by AI, not taken from provider tags, since some works carry far too many tags. The method follows published label-set work: TopicGPT has the model "either assign d to an existing topic… or generate a new topic", then merges near-duplicates found by embedding similarity and drops rare ones ([TopicGPT](https://arxiv.org/html/2311.01449v2)), and TnT-LLM builds the first label set from a representative sample ([TnT-LLM](https://arxiv.org/html/2403.12173)).

### How a feel term is proposed

The `anime` run researches atmosphere and mood as it does the other fields, from reviews and discussions, since a synopsis says what happens, not how it feels.

- **Terms from the list first.** The writer picks up to 7 feel terms per field from the list, and those are its value.
- **A proposed term when nothing fits.** An idea the list does not cover is returned as a proposed term, beside the value.
- **A proposed term waits for the feel pass.** A saved field's proposed terms are stored in `anime_feel_proposal`, normalized, and the save matches none of them, so a run never calls the Vector Service. The feel pass matches them.
- **A proposed term stays with its draft.** When the review policy saves the field directly, its proposed terms go to `anime_feel_proposal` with it. When the field goes to review, the proposed terms are held in the `ai_draft` approval item with the value, the sources and the verdicts, and nothing reaches `anime_feel_proposal`. An approval saves the value and stores the proposed terms in `anime_feel_proposal`, where the next feel pass matches them. A rejection drops them with the draft. A proposed term from a draft nobody accepted never reaches the shared list.
- **While the list is empty**, before the first terms exist, the value stays empty and every atmosphere and mood idea is stored as a proposed term. `SaveAiFieldOutcomes` saves empty pre-list `atmosphere`/`mood` drafts directly regardless of `AGENT_REVIEW_PERCENT` — storing proposed terms in `anime_feel_proposal`, writing **no `anime_field_ai_value` row**, and **keeping the attempt row**. The other fields are written as usual.

### The feel pass

> **Linear:** ECHO-163

New feel terms come from a pass over the waiting proposed terms, run by hand: `scripts/group_feel_proposals.py`. It reads and writes through the PostgreSQL Service, embeds with the BGE-M3 encoder from `libs/vector_processing`, and groups with SciPy. No Temporal workflow or schedule runs it, and the Vector Service has no part in it, so it never competes with live search.

```mermaid
flowchart TD
    run["Run by hand<br/>scripts/group_feel_proposals.py, once per feel type"]
    list["ListFeelProposals and ListFeelTerms<br/>waiting proposed terms and rejected groups' terms,<br/>proposed terms under review left out"]
    match["1. Match to the list<br/>BGE-M3 and cdist, minimum match similarity"]
    assign["AssignFeelTerms<br/>a work with a value and fewer than 7 terms gets the term,<br/>its proposed term is deleted"]
    skip["2. Skip rejected ideas<br/>close matches to a rejected group's terms are deleted"]
    cluster["3. Group the rest<br/>complete linkage, minimum candidate similarity"]
    support{"4. Proposed by<br/>enough works?"}
    wait["Waits for a later pass"]
    reviews["5. CreateFeelTermReviews<br/>one proposed_atmosphere or proposed_mood item per group"]
    person["A person approves or rejects<br/>through DecideApproval"]
    merge["anime_atmosphere or anime_mood written<br/>version raised, outbox row, per chunk"]

    run --> list
    list --> match
    match -->|matched| assign
    assign --> merge
    match -->|"matched nothing"| skip
    skip --> cluster
    cluster --> support
    support -->|no| wait
    support -->|yes| reviews
    reviews --> person
    person -->|approved| merge

    classDef postgres fill:#f3e5f5,stroke:#ce93d8,color:#1f1f1f
    classDef script fill:#e8f5e9,stroke:#a5d6a7,color:#1f1f1f
    classDef person fill:#fff4e1,stroke:#ffb74d,color:#1f1f1f
    class list,assign,reviews,merge postgres
    class run,match,skip,cluster,support,wait script
    class person person
```

1. **Match to the list.** The list grows as groups are approved, so a proposed term may now match a term approved since it was stored. A proposed term close enough to an existing term is that term: `AssignFeelTerms` gives it to the work when the work already has an atmosphere or mood value with fewer than 7 terms, and deletes the proposed term either way. A work with no value gets the term at its next retry, when the writer finds it in the list, so the pass never creates an AI value without the model, prompt and sources that wrote it.
2. **Skip rejected ideas.** A proposed term close to a term of a rejected group is deleted, so an idea a reviewer turned down does not come back in a new spelling. The rejected groups' terms come with `ListFeelProposals`, from the decided approval items.
3. **Group the rest.** Proposed terms that mean the same, such as "quiet wonder", "sense of wonder" and "gentle awe", are grouped. The most frequent proposed term names the group.
4. **Minimum support.** Only a group proposed by enough different works goes on. A smaller one waits for a later pass, until more works propose it.
5. **Review.** Each group becomes one `proposed_atmosphere` or `proposed_mood` approval item, and its proposed terms are recorded in `feel_proposed_term_review`, so a later pass skips them while the item is open. An approved term joins the list through `DecideApproval` and is given to the proposing works by the same rule as step 1. A rejected group's proposed terms are deleted, and its decision is kept for step 2.

- **Proposed terms are normalized when stored**, lowercased, trimmed and with runs of whitespace collapsed, so the same words never count as two ideas.
- **A person reviews every group for now.** Feel terms follow the review policy like every other output, starting at review all, so no model confirms a grouping: the reviewer does. Every decision is kept with its group's terms, and becomes the labelled set for the next step.
- **Before the policy moves to a sample or to none**, an automatic decider must agree with those decisions, measured as the judge is against reviewers: either the thresholds alone, a group that is similar enough and proposed by enough works, or a model that checks each group, designed then. Only then does the pass run on a schedule and approve groups itself, and the list gets a hard cap in code, since every term is part of every anime prompt. Until then a person keeps each list to about 80 to 150 terms.
- **The approved terms are exported** to a file in the repository with the corrections, and `AddFeelTerms` loads them into a rebuilt database.
- **The pass is capped in size.** `linkage` uses memory that grows with the square of the texts, about 100 MB for 5,000, so a pass groups at most a measured number and leaves the rest for the next one.

The matching and the grouping are SciPy's:

```python
# 1. Match to the list
distances = cdist(proposed_term_vectors, feel_term_vectors, metric="cosine")
# 3. Group the rest
tree = linkage(proposed_term_vectors, method="complete", metric="cosine")
cluster_numbers = fcluster(tree, t=1 - minimum_candidate_similarity, criterion="distance")
```

- **`cdist`** compares every proposed term with every feel term. Cosine distance is one minus the similarity, so the best feel term is the one with the smallest distance.
- **`method="complete"`** joins two clusters only when every pair of texts across them is close, so no two texts in a cluster are further apart than the minimum allows. That is the conservative choice a permanent merge of proposed terms needs. SciPy's default, `"single"`, joins on the closest pair and chains unrelated texts, and `"centroid"`, `"median"` and `"ward"` are only defined for Euclidean distances.
- **`criterion="distance"`** must be passed, since `fcluster`'s default is `"inconsistent"`. Its `t` is a cosine distance.
- **`fcluster` returns one cluster number per text**, in the order the texts went in, which is how each text is paired with its cluster.
- **Two minimum similarities.** Step 1 uses the minimum match similarity, since a match changes a live work with no review and must be strict. Step 3 uses the minimum candidate similarity, which can be looser, since a group goes to review. Both are measured on hand-labelled proposed term pairs, see [[#Measuring before gating]], and they become one value if the measuring finds them equal.
- **New feel terms are rated for the sliders.** Once a group's term is approved, the reviewer places it on each slider axis in a few groups of four with terms already rated, so the frontend's direction sliders read every term, see [[frontend_plan|Frontend & Backend Discovery Plan]].

### The first list

The first list exists before Stage 2 calibration and the main fill, built directly from Stage 1's 500 stratified tuning works with no separate pipeline. While the list is empty, those 500 runs write every other field and automatically store their proposed `atmosphere` and `mood` terms directly in `anime_feel_proposal` (writing no `anime_field_ai_value` row and keeping the attempt row). After Checkpoint 3, `scripts/group_feel_proposals.py` groups all 500 works' proposals, a reviewer approves the initial `feel_terms`, and a 100-work feel refill (`ignore_due_wait = true`, ~1 hour) tunes `atmosphere` and `mood` prompts before Checkpoint 4 freezes them. The remaining tuning works pick their feel terms in Stage 3B. Note that `AssignFeelTerms` (`step 1` and approval assignment) applies only to fields that already hold an AI value.

---

## Storage

Every new field follows the schema's rules: no JSONB, third normal form or higher (ECHO-217), and every name from the model by the [[Database Schema#Naming Rule|Naming Rule]]. The model, the proto, the migration and the field map change in the same PR.

### New work fields

> **Linear:** ECHO-159

- `Anime.plot` and `Anime.setting` become the columns `anime.plot` and `anime.setting`, set only from an approved correction or an AI value, like `synopsis`.
- `Anime.atmosphere` becomes `anime_atmosphere (anime_id, atmosphere)`, referencing the feel terms in `atmosphere`.
- `Anime.mood` becomes `anime_mood (anime_id, mood)`, referencing the feel terms in `mood`.
- `Anime.spoilers` and `Episode.spoilers` become text columns, and `Character.spoilers` changes from a map, stored in `character_spoiler`, to a text column. See [[#Spoilers]].

### AI values

> **Linear:** ECHO-160

What the agent fills is stored as **AI values**, shaped like corrections: one row per filled field of an entity, holding the field's name and its value in the field's own typed protobuf message, as `anime_field_correction` already holds any field. A list of terms is a `StringList` message (`repeated string values`), added to `shared_proto`, since protobuf has no list of its own; it records what the run wrote and is never changed, while the work's visible terms are the rows of `anime_atmosphere` and `anime_mood`, which the feel pass adds to. Any field fits, text, a list of terms or later a fact, so a new field needs no change to these tables. They replace the planned `anime_generated_text`. Because nothing is in production yet (before `ECHO-162` writes its first value), the three `CREATE TABLE` migrations (`anime`, `episode`, `character`) are **edited in place** with **18 new columns total** (5 shared columns on each entity — 15 total — plus 3 anime-only rewrite columns on `anime_*` alone; zero unused rewrite columns on `episode_*` or `character_*`).

`anime_field_ai_value`, one row per filled field:

| Column | Holds |
|---|---|
| `id` | Surrogate primary key, passed as `expected_ai_value_id` for compare-and-swap replacements |
| `anime_id` | The work, a real foreign key |
| `field_name` | The field, named as corrections name it: `synopsis`, `plot`, `setting`, `spoilers`, `atmosphere`, `mood` |
| `value` | The value as the field's typed protobuf message, with the message name beside it, as corrections store theirs |
| `model_name` | `text NOT NULL CHECK (model_name <> '')` — locked canonical writer model name (`stored_model_name`; includes quantization when self-hosted), see [[#Model and prompt]] |
| `judge_model_name` | `text CHECK (judge_model_name <> '')` — nullable canonical judge model name (`NULL` when approved without a judge run, e.g. code-check refusal; paired `CHECK ((judge_model_name IS NULL) = (judge_prompt_version IS NULL))`) |
| `prompt_version` | `text NOT NULL CHECK (prompt_version <> '')` — per-field writer prompt hash, see [[#Model and prompt]] |
| `judge_prompt_version` | `text CHECK (judge_prompt_version <> '')` — nullable per-field judge prompt hash, paired with `judge_model_name`, see [[#Model and prompt]] |
| `anime_status_at_write` | `text NOT NULL REFERENCES anime_status(value)` — **anime-only**; the work's status when written, used by rewrites |
| `last_aired_episode_number_at_write` | `int NOT NULL CHECK (last_aired_episode_number_at_write >= 0)` — **anime-only** (**no `DEFAULT`**), used by `Every 25 episodes` rewrites |
| `written_at` | When it was written |
| `approval_request_id` | The approval item, when a reviewer approved it as written; empty for a direct save |
| `approval_kind` | Fixed `'ai_draft'`, paired with `approval_request_id` in a composite foreign key to `approval_request(id, kind)` so a value row can only reference an `ai_draft` item |

Beside it:

- **`anime_field_ai_value_source`** keeps one row per web page a value was written from: `(ai_value_id, url)` for the pages the writer cited as its sources, never pages it opened without citing. The rows are written with the value, when it is saved directly or approved as written. Until then the source URLs sit in the `ai_draft` proposal, and a value a reviewer edited is saved as a correction, so its sources stay only there. (ECHO-160)
- **`anime_field_ai_draft`** says which work and field each `ai_draft` approval item is about: its approval item, a fixed `approval_kind = 'ai_draft'` column whose composite foreign key to `approval_request(id, kind)` ties the row to an `ai_draft` item, the work, the field, and **`is_refused boolean NOT NULL`** (**no `DEFAULT`** — `true` when refused after attempts/budget, `false` when sampled by the review policy). The item holds the drafts, verdicts, cited source URLs, writer `(model_name, prompt_version)`, optional judge `(judge_model_name, judge_prompt_version)`, optional anime-only `(anime_status_at_write, last_aired_episode_number_at_write)`, optional `expected_ai_value_id` (for replacements), status and the reviewer's reason, so the rows of one field are its review history and a late approval always copies exact run-time metadata. (ECHO-160)
- **`anime_field_ai_value_attempt`** keeps the last attempt on a blank field **or a failed/rejected rewrite** (coexisting with the existing visible `anime_field_ai_value` row during a failed rewrite): when (`attempted_at`), the work's status then (`anime_status_at_attempt`), **`last_aired_episode_number_at_attempt int NOT NULL CHECK (last_aired_episode_number_at_attempt >= 0)`** (**anime-only, no `DEFAULT`**), and the writer version pair (**`model_name`**, **`prompt_version`**, each `text NOT NULL CHECK (... <> '')`; no `attempt_count` and no judge columns) (ECHO-160). It is written even when nothing was, and deleted in the transaction that gives or replaces the field's value, whether an AI value saved directly (ECHO-162) or approved (ECHO-167), or a correction (ECHO-132).

Each table holds one fact, in fifth normal form, with no column that is empty for most rows:

| Question | Answered by |
|---|---|
| Does the field have a value, and (for works) at what status / episode count was it written? | `anime_field_ai_value`, or `anime_field_correction` for a person's value |
| Is a draft waiting for a reviewer, or why was the last one rejected? | `anime_field_ai_draft` joined to `approval_request` (`status`, `decision_message`, `decided_at`) |
| When was the blank field or failed rewrite last tried, at what status / (for works) episode count, and on which writer versions? | `anime_field_ai_value_attempt` |

- **No outcome column.** A value row or a draft row already shows what an attempt produced (and rejection reasons live on the latest rejected `ai_draft`), preserving 3NF; an attempt with neither wrote nothing.
- **One `ai_draft` per field.** A run that writes two fields makes two items, so each can be approved or rejected on its own, with its own reason.
- **The proposal leaves out the work and field**, which `anime_field_ai_draft` holds, and keeps the drafts, verdicts and cited source URLs.

Episodes and characters get their own four tables with real foreign keys, sharing the 5 universal columns (nullable paired `judge_model_name`/`judge_prompt_version` on `*_field_ai_value`, `is_refused` on `*_field_ai_draft`, and writer `model_name`/`prompt_version` on `*_field_ai_value_attempt`) while omitting the 3 anime-only rewrite columns (`anime_status_at_write`, `last_aired_episode_number_at_write`, and `last_aired_episode_number_at_attempt`). Only accepted values are stored in the AI value tables; a value waiting for review lives in its approval item. The DDL is in [[Database Schema#Approval, Corrections, AI Values and Outbox|Database Schema]].

### Who writes an AI-only field

Every field the agent fills is AI-only: a correction wins, then the AI value, and no provider has one. So the merge and `SaveAnime`, `SaveEpisode` and `SaveCharacter` never write these fields (ECHO-161), and the three methods that decide them write the visible field themselves, each following the steps below: `SaveAiFieldOutcomes` for a direct save (ECHO-162), `DecideApproval` for an approval or an edit (ECHO-167), and `AssignFeelTerms` for a feel term (ECHO-163). A person's own correction of an AI-only field follows them too (ECHO-132).

| Field | Written by |
|---|---|
| AI-only fields: `synopsis`, `plot`, `setting`, `atmosphere`, `mood`, an episode's `synopsis`, a character's `description`, and every `spoilers` | `SaveAiFieldOutcomes`, `DecideApproval` and `AssignFeelTerms` only: the correction when there is one, otherwise the AI value |
| Every other field | The merge: correction, then the provider values |

Each of the three writes in one PostgreSQL transaction:

1. **Locks the entity's row**, `FOR NO KEY UPDATE`, as `SaveAnime` does, returning `NOT_FOUND` for a deleted entity and `FAILED_PRECONDITION` for one never merged, so an `.updated` event never comes before its `.created`.
2. **Writes the visible column**, or the rows of `anime_atmosphere` and `anime_mood`. An AI write, a direct save, an assigned feel term or an approval as written, does so only when the field has no correction, since a correction always wins. A correction, a reviewer's edit included, always writes the field, replacing a feel list whole. A correction deleted later rewrites the field from its AI value, or empties it when there is none.
3. **Raises the entity's `version`, sets `updated_at`** and writes the entity's `.updated` outbox row, so the search index and other consumers see the change as after a merge. A merge that read the entity before then fails its version check and reloads, and its result leaves the AI-only fields alone.
4. **Leaves `merged_record_hash` alone**, since the merge no longer covers these fields, so a later sweep with no provider change still skips its merge.

A merge after a save would cost far more for no gain: it reloads every linked page and sends it through the Enrichment Service only to produce the same non-AI fields, and its refresh would record `RecordRefresh` with the 7-day interval although it fetched nothing (see [[update_service#How a Refresh Runs|Update Service]]).

A field that providers also fill and the AI fills only when they are blank, should one be added, goes through the merge instead: its `Load*` call returns its AI values and the merge applies them after the providers.

### Model and prompt

Each AI value records the writer version pair (`model_name`, `prompt_version`) and, when judged, the nullable judge version pair (`judge_model_name`, `judge_prompt_version`), while each blank-field or failed-rewrite attempt records the writer version pair only (`model_name`, `prompt_version`):

- **`model_name`** and **`judge_model_name`** each store the role's configured **`stored_model_name`** (chosen at Checkpoint 1 — including repository, revision, and quantization when self-hosted on vLLM, and the locked model identifier on hosted APIs where quantization is not published, never the hosting endpoint), reported by the `run_writer_attempt` and `run_judge` activities that actually executed. Each role separately configures **`expected_response_model_name`** for verifying `ModelResponse.model_name` (`"writer"` for both writer and judge on local dev vLLM serving `--served-model-name writer judge`; the recorded provider return string on hosted APIs). If a self-hosted vLLM build's quantization cannot be proven identical to the hosted endpoint, it uses its own distinct `stored_model_name`.
- **`prompt_version` (per field)** hashes everything static that shapes the writer's output for that field: the branch's writer instructions, the first user message template, the retry critique message templates, tool descriptions, writer `model_settings` (such as temperature), and that field's fragment of Pydantic's `model_json_schema()` (including its field description and `max_length`) — **explicitly excluding the dynamic feel-term enum list and runtime entity data** so feel passes never change `prompt_version` or reopen stopped `atmosphere`/`mood` fields.
- **`judge_prompt_version` (per field)** hashes the judge's shared base instructions, judge user message template, judge `model_settings`, and that field's criterion texts.

These columns let `ClearAiFieldValues` recall a bad batch and let the due rules tell whether a blank field or failed rewrite was already tried under the current writer setup. A small lookup table of models may constrain `model_name` and `judge_model_name` against typos.

---

### PostgreSQL Service methods

The agent methods follow the service's existing verbs: `Get` reads one entity, `List` reads several rows, `Save` writes, `Create` opens an approval item, `Add` inserts into a lookup, and `Clear` recalls stored AI values. Methods the generic workflows call take an `entity_type`, as `LoadRefreshState` and `ListDueEntities` do. A field is named by `field_name`, and a list of fields by `field_names`. Each method returns only what its caller acts on.

| Method | Called by | Request | Response |
|---|---|---|---|
| `ListEntityFieldStates` (ECHO-162) | `prepare_agent_branch_run` (1 ID) and `apps/agent_service:summarize_fill` (500 IDs/page) | `entity_type`, `entity_ids`, `field_names` | Per entity: `entity_id`, `entity_status`, `aired_from`, `aired_to`, optional `last_aired_episode_number` (anime only), and per field: `field_name`, `has_value`, `has_correction`, `is_approved_value`, `ai_value_id`, optional anime-only `anime_status_at_write` and `last_aired_episode_number_at_write`, value versions (writer pair + optional judge pair), `has_open_ai_draft`, `open_ai_draft_is_refused`, `last_attempt_at`, `entity_status_at_attempt`, optional anime-only `last_aired_episode_number_at_attempt`, attempt writer versions (`model_name`, `prompt_version`), `latest_rejection_reason`, `latest_rejection_decided_at` |
| `ListEntityPageResponses` (ECHO-162) | The run's load | `entity_type`, `entity_id`, `request_names` | The entity's source pages, each holding only the named responses, without partial sources or dead pages |
| `ListCharacterWorks` (ECHO-162) | The run's load, for a character | `character_id` | Per work, an `AnimeSummary`: `anime_id`, `titles`, `year`, `type` |
| `ListFeelTerms` (ECHO-162) | The run's load, and the feel pass | `feel_type` | `feel_terms` |
| `SaveAiFieldOutcomes` (ECHO-162) | The run's save | `entity_type`, `entity_id`, `saved_values` (writer pair, optional judge pair, optional anime-only status/episode fields, `allow_replace`, `expected_ai_value_id`, `source_urls`), `ai_drafts` (`is_refused`, snapshot metadata, optional `expected_ai_value_id`, `source_urls`, and attempt metadata), `attempted_fields` (`entity_status_at_attempt`, optional anime-only `last_aired_episode_number_at_attempt`, writer `model_name` + `prompt_version`), `empty_prelist_feel_proposals` | `saved_field_names` |
| `ClearAiFieldValues` *(designed now; built when first needed)* | Operator recall / rollback | `entity_type`, `field_name`, optional filters (`model_name`, `judge_model_name`, `prompt_version`, `judge_prompt_version`, `written_before`, `written_after`, `unreviewed_only`) | Cleared row count |
| `ListFeelProposals` (ECHO-163) | The feel pass | `feel_type` | Per waiting proposed term, once: `proposed_term` and how many works proposed it, counted in SQL; and the terms of rejected groups |
| `AssignFeelTerms` (ECHO-163) | The feel pass, step 1 | `feel_type`, and per feel term the proposed terms it takes over | Nothing |
| `CreateFeelTermReviews` (ECHO-163) | The feel pass, step 5 | `feel_type`, and per group its feel term and proposed terms | Nothing |
| `AddFeelTerms` (ECHO-163) | Loading the exported list into a rebuilt database | `feel_type`, `feel_terms` | Nothing |
| `ListEntitiesForAgentFill` (ECHO-162) | The fill pass (skipped when an explicit `entity_ids` list is given) | `entity_type`, `field_names`, `after_entity_id`, `page_size` | `entity_ids`, in ID order, of entities with a blank field in at least one listed field |

- **`ListEntityFieldStates` reports, Python decides.** It returns each entity's field facts (1 entity from `prepare_agent_branch_run`, 500 entities per batch from `apps/agent_service:summarize_fill`), and the due rules (3-phase blank retries, 7-day finale buffer, and 3-rule anime rewrites) run in Python, so PostgreSQL knows nothing of agent branches. `has_value` is true when the field has an AI value row or a correction row, and `has_correction` distinguishes a human correction so rewrites never target corrected fields. For works, `last_aired_episode_number` is computed as `COALESCE(max(episode_number), 0)` over `deleted_at IS NULL AND (aired_at <= now() OR aired_notified_at IS NOT NULL)` (matching `ListUpcomingEpisodes`), and `episode_count` is omitted for works (the future `episode` branch reads its work's `episode_count` for the single-episode skip). `latest_rejection_reason` and `latest_rejection_decided_at` always read the field's **latest** rejected `ai_draft` even when `decision_message IS NULL`, so older human rejection reasons never leak onto later retries.
- **`entity_status` follows the rules in [[#When Text Is Written]].** An episode's is its work's status, with `aired_from` set to the episode's own air date. A character's comes from the works its listed pages resolve to through `anime_source`, ignoring pages no work holds, and the same value is stored in the attempt row.
- **`ListCharacterWorks` returns each work once, and only the main ones.** A character's AniList and Kitsu pages often list the same work, so the rows are grouped by `anime_id`. A famous character lists dozens of works, such as Luffy's 263 rows across 6 providers, while the writer needs only a few to name the character in a search. The works are ordered by the character's role, main first, then by type, TV and films before specials, OVAs and music, then by earliest year, and only the first few are returned, as many as measured prompts show are worth their tokens. `ListEntityFieldStates` still reads every resolved work for the character's status.
- **The due check comes first, then the reads in parallel.** `prepare_agent_branch_run` calls `ListEntityFieldStates` with `[entity_id]` alone and ends the run when no field is due. Otherwise, for a character, it calls `GetCharacter`, `ListEntityPageResponses` with `main` and `ListCharacterWorks` together, then sends the pages to the Enrichment Service's `ReadProviderTexts`. An episode's work comes from `GetAnime`. `ListCharacterWorks` replaces one `GetAnime` per work, since `GetCharacter`'s `animeography` holds only each work's title and the character's role, and a search needs each work's year and type.

```mermaid
flowchart LR
    input["RunAgentBranchWorkflowInput<br/>entity type, ID, trigger, priority,<br/>from_fill_pass, ignore_due_wait"]
    states["ListEntityFieldStates([entity_id]) first<br/>due & rewrite rules; rejection reasons"]
    stop["Run ends<br/>nothing due"]
    subgraph reads["Then read at once from the PostgreSQL Service"]
        get["GetAnime, GetEpisode or GetCharacter<br/>the entity as merged"]
        load["ListEntityPageResponses<br/>each page's main response"]
        context["Episode: GetAnime for its work<br/>Character: ListCharacterWorks<br/>Anime: ListFeelTerms when a feel field is due"]
    end
    texts["Enrichment Service<br/>ReadProviderTexts"]
    output["AgentBranchInput<br/>entity, due fields, provider texts,<br/>rejection reasons, works, feel terms"]

    input --> states
    states -->|"nothing due"| stop
    states -->|"due fields"| get
    states --> load
    states --> context
    load -->|"the pages"| texts
    get --> output
    states --> output
    context --> output
    texts --> output

    classDef postgres fill:#f3e5f5,stroke:#ce93d8,color:#1f1f1f
    classDef enrichment fill:#e8eaf6,stroke:#9fa8da,color:#1f1f1f
    classDef temporal fill:#e1f5ff,stroke:#90caf9,color:#1f1f1f
    class get,load,states,context postgres
    class texts enrichment
    class input,output,stop temporal
```
- **`SaveAiFieldOutcomes` writes a run in one transaction.** A saved value inserts the AI value (writer pair, optional judge pair, and — for works only — `anime_status_at_write` and `last_aired_episode_number_at_write`) and its new run's cited source URLs, deletes the field's attempt row, writes the visible field as [[#Who writes an AI-only field]] sets out, with the entity's version and outbox row, and, for atmosphere and mood, stores the proposed terms in `anime_feel_proposal`, normalized — **on a feel rewrite (direct save or `DecideApproval`), deleting all of that work's older `anime_feel_proposal` rows for that `feel_type` with no exception in the same transaction** (`feel_proposed_term_review` is keyed by `(feel_type, proposed_term)` without `anime_id`, so open review items remain valid and the rewrite re-inserts any term it actually proposes). An `ai_draft` creates the approval item — holding the drafts, verdicts, cited source URLs, writer pair, optional judge pair, optional anime-only status/episode fields, optional `expected_ai_value_id`, and proposed terms — with its `*_field_ai_draft` row (`is_refused` set explicitly), and upserts the attempt row. An attempted field (blank or failed rewrite) upserts `*_field_ai_value_attempt` storing `anime_status_at_attempt`, writer `(model_name, prompt_version)`, and (for works only) `last_aired_episode_number_at_attempt`. While a feel list is empty, empty pre-list `atmosphere`/`mood` drafts store their proposed terms directly into `anime_feel_proposal` regardless of `AGENT_REVIEW_PERCENT`, write **no `anime_field_ai_value` row**, and **keep the attempt row**. For normal blank fills, a field that already holds a value or an open draft is skipped, so a Temporal retry writes nothing twice; for episode-driven rewrites (`allow_replace = true`), the existing AI value is replaced **only while its row ID still matches `expected_ai_value_id`** (preserving Temporal retry safety and never overwriting an active human correction). Each table's rows are written with one multi-row statement, with `UNNEST`, not one statement per row. (ECHO-162)
- **`ClearAiFieldValues` recalls a bad batch safely (designed now, built when first needed).** Matches `AssignFeelTerms`'s chunked transactional pattern (~100 entities per transaction in entity-ID order), filtering by `(entity_type, field_name)` plus optional `(model_name, judge_model_name, prompt_version, judge_prompt_version, written_before, written_after, unreviewed_only [approval_request_id IS NULL])`, deleting the matched `*_field_ai_value` rows, clearing the visible fields via the existing correction rule (never overwriting active human corrections), bumping `version`, and emitting `.updated` outbox rows.
- **`feel_type` is an enum** of `atmosphere` and `mood`, so each feel method works on one list, and the feel pass calls each once per feel type. (ECHO-162)
- **Only an approval grows a list.** An approved `proposed_atmosphere` or `proposed_mood` item adds its term inside `DecideApproval` (ECHO-167), and `AddFeelTerms` loads the exported list into a rebuilt database, skipping a term already there. `AssignFeelTerms` refuses a feel term not already in the list, so matching can never add a term without review. (ECHO-163)
- **One rule gives a work a feel term**, in `AssignFeelTerms` (ECHO-163) and in an approval (ECHO-167) alike. A proposing work gets the term only when it already has that field's AI value, no correction of that field, and fewer than 7 terms in `anime_atmosphere` or `anime_mood`, counted there, and its proposed term is deleted either way. The works are written in chunks of about 100, in `anime_id` order, each chunk its own transaction, so a popular term never locks thousands of works at once, and a retry skips works that already hold the term. Each changed work's version is raised and its outbox row written in its chunk's transaction, with no merge.
- **`ListFeelProposals` skips proposed terms under review** and returns the rejected groups' terms. A proposed term in an open `feel_proposed_term_review` row is left out until its item is decided, and the terms of rejected `proposed_atmosphere` or `proposed_mood` items come back beside the waiting ones, for the pass's step 2. (ECHO-163)

## Models and Serving

Production runs on **OVHcloud MKS Kubernetes** with strict **zero GPU sharing** (never sharing a GPU with `vector-service`) and **no permanent production GPU** for AI writing. All model calls go through Pydantic AI's OpenAI-compatible / vLLM provider so the pipeline stays identical across local development, **OVHcloud AI Endpoints**, and self-hosted vLLM (if used as a smoke-test fallback or at Milestone 3):

- **OVHcloud-first serving & 3-step host fallback ladder:**
  1. **Mandatory pre-Checkpoint 1 host compatibility smoke test (first on OVHcloud AI Endpoints):** Before Checkpoint 1, run a small smoke test against **OVHcloud AI Endpoints** (`qwen3.6-35b-a3b`, `400 RPM`, billing alert) using **`tool_choice: required`** (matching Pydantic AI when only output tools are allowed) to verify:
     - **Thinking suppression (hard fail if unsupported):** Compare `usage` output token counts (and `reasoning_content` if returned) with and without thinking off via Pydantic AI's built-in per-host **`ModelSettings`** (`thinking=False` where honoured, or `extra_body` `chat_template_kwargs` on vLLM — no new `AgentConfig` field; checking tokens is required because `thinking=False` falls back quietly to lowest effort on hosts that cannot disable thinking).
     - **Strict tool arguments:** Hard fail if `tool_choice: required` ignores the required JSON schema shape or allowed `enum` terms; measure `maxItems` and `maxLength` rather than hard-failing on `maxLength`, since Pydantic already validates field length and asks for a rewrite via `ModelRetry`.
     - **JSON schema key order (measured, non-blocking):** Check whether tool-call arguments preserve schema order (`synopsis` before `plot`, `value` before `not_written_reason` — OVHcloud documents alphabetical key order for `response_format`). If alphabetical order occurs, measure whether it harms quality first; any key rename touches **only the Pydantic output model's property names** (mapped back before saving — never stored DB field names checked by `check_postgres_schema.py`).
     - **Returned `model` string & `429` `Retry-After`:** Record `ModelResponse.model_name` (setting `expected_response_model_name`) and trigger one small `429` probe to confirm whether `Retry-After` is returned.
  2. **Fallback ladder if OVHcloud fails the smoke test:** First test other **EU hosted open-weight API providers** against the exact same smoke test; if none passes, run on a temporary rented **OVHcloud** GPU serving [vLLM](https://docs.vllm.ai/).
  3. **Post-launch episodes, characters, and Milestone 3 graduation:** After launch, once `episode` and `character` branches are built, they run on the same hosted API for newly airing episodes, popular-first lists, and on-open fills (skipping single-episode works). Only if a post-launch random sample (`~100` non-popular episodes and `~100` characters) justifies a broader bulk fill would a temporary rented OVHcloud GPU or per-branch model override be evaluated. When Milestone 3 `Discover` launches or monthly API spend approaches dedicated GPU cost (`> ~CA$1,200/mo`), graduate to dedicated OVHcloud `l40s-90` GPU node(s) running `vLLM` (and `llm-d` at `>= 2` GPUs).
- **Split `stored_model_name` / `expected_response_model_name` and redirect/deprecation handling.** Both writer and starting judge standardize on **`qwen3.6-35b-a3b`**, locking each role's two names at Checkpoint 1:
  - **`stored_model_name`** is the canonical identifier written to PostgreSQL (`model_name`, `judge_model_name`); it carries quantization when self-hosted on vLLM and drops any unprovable quantization claim on hosted endpoints. A self-hosted vLLM build whose quantization cannot be proven identical uses its own distinct `stored_model_name`. Switching models or providers **never automatically re-runs already-filled fields** (existing values keep serving as-is and update only on planned milestones unless an operator recalls them with `ClearAiFieldValues` or adds an opt-in upgrade pass when needed).
  - **`expected_response_model_name`** is compared against every response's `ModelResponse.model_name` (`"writer"` for both writer and judge on local dev vLLM serving `--served-model-name writer judge`; the recorded returned name on hosted APIs). A **mismatch fails fast as `non_retryable=True`** (incrementing `agent-model`'s failure rate so `FillBlankFieldsWorkflow` pauses and alerts fire).
  - **`x-warning` header hook:** An `httpx2` response hook on the OpenAI client (confirming `event_hooks` support on `httpx2` at build time) checks OVHcloud's `x-warning` header. Because OVHcloud's troubleshooting guide emits `"This model is deprecated and will be redirected to <Model> instead"` **after a model is already decommissioned and being redirected with a 10-second delay**, matching **`"will be redirected to"` fails fast as `non_retryable=True`** (catching same-name redirects); any **other** `x-warning` text logs and alerts without stopping writing.
  - **Known remaining gap:** If a hosted provider changes quantization under the exact same returned name with no `x-warning` header, neither check sees it; the billing alert and the 1% standing review sample are the only signals.
- **Tool calls** need automatic tool choice enabled and the model family's tool-call parser (configured on vLLM servers, and verified on OVHcloud AI Endpoints). A forced tool call is guaranteed to parse, not to be good, so the code checks and the judge still decide.
- **Structured output** is enforced at generation time from the output model's JSON schema, which also restricts atmosphere and mood to the feel terms. On vLLM, that holds for an output tool only when it is strict, so the output tools set `strict=True`, every vLLM server starts with `--tool-strict-level parameter`, and `OpenAIChatModel` receives the underlying model's explicit profile (`VLLMProvider.model_profile(actual_model_id)`); see [[#The writer's draft]].
- **One leading system message.** Some chat templates accept only one, and Pydantic AI's vLLM provider merges them by default.
- **The structured output backend on vLLM is set to `xgrammar`.** With the default `auto`, vLLM switches to another backend when a schema uses a keyword xgrammar does not support. Setting `--structured-outputs-config.backend xgrammar` makes such a schema fail loudly instead, and the output models use only keywords xgrammar supports: `enum`, `maxLength` without `pattern`, and `maxItems`.
- **No provider-side web tools.** Every web call is our own tool call, so the domain blocklist and fetch limits are always enforced in our tools.
- **Writer and judge are two model settings.** `AgentConfig` defines shared `writer` and `judge` role settings (endpoint, credential env var, `stored_model_name`, `expected_response_model_name`, `ModelSettings`), so the code is the same whether one model fills both roles or two do. On self-hosted vLLM, one service can serve both names under `--served-model-name writer judge` when one model fills both roles.
- **Development runs one local vLLM model in both roles.** One `vllm` service runs in Docker in `docker-compose.dev.yml` (like Qdrant and Redis) on the development machine's GPU through the NVIDIA Container Toolkit, serving a small quantized model with `--served-model-name writer judge`. Development builds and tests the pipeline locally; output quality is measured on the locked production model (`qwen3.6-35b-a3b`). Two models do not fit on an 8 GB dev GPU at once: measured with vLLM 0.35.0, Qwen3.5-4B at 4 bits took 4.7 GB with a 1 GiB cache, and Granite 4.2 3B at FP8 took 6.2 GB with the 2 GiB cache a 16k-token conversation needs. vLLM's sleep mode swaps two models in about 1.5 seconds, but nothing swaps them when a request needs the other one, and swapping by hand fails with several runs at once:
  - **A sleep cuts off running requests**, which end with status 200 and finish reason `abort`, unless it is called with `mode=wait`, which waits for them.
  - **A request to a sleeping model waits** until the model wakes, so a model asleep for long makes attempts time out.
  - **Waking empties the prefix cache**, so an attempt that spans a swap processes its whole conversation again.
- **Prefix caching is turned on explicitly on vLLM.** Each writer request re-sends the whole conversation so far, and vLLM's automatic prefix caching reuses the work already done for the shared start of it. Every vLLM service passes `--enable-prefix-caching`. It matches only an identical start, and templates such as Qwen's put the tool definitions first and the instructions next, so the instructions hold no entity values and every run with the same due fields shares that start ([doug.sh](https://doug.sh/posts/vllm-kv-cache-agents/)). Measured on the development GPU, a run with the same model as the one before read 4,032 of its 8,689 prompt tokens from the cache, and one with a different model read none, about 1.3 seconds more on its first request (~5% of an attempt). During a fill the reviewer approves feel groups together rather than one at a time, so the feel list changes once per batch.
- **`--max-num-seqs` is set on every vLLM service.** Qwen3.5 keeps a fixed state per request beside its cache, and vLLM refuses to start when `--max-num-seqs` exceeds the requests that state has room for: its default of 256 against room for 116 on the development GPU. The value is the measured best in [[#Capacity]].
- **The same pipeline everywhere.** Local development vLLM, **OVHcloud AI Endpoints**, and any later self-hosted vLLM deployment differ only in endpoint and model configuration, so switching serving modes needs no code change.

### The development vLLM service

One service, `vllm`, in `docker-compose.dev.yml`, tested as written below on the development GPU with vLLM 0.35.0, the latest release:

| Setting | Value | Why |
|---|---|---|
| Image | `vllm/vllm-openai:v0.35.0` | Pinned to a release, so an upgrade is a reviewed change |
| Model | `cyankiwi/Qwen3.5-4B-AWQ-4bit` | Qwen3.5-4B at 4 bits fits the 8 GB GPU with a 16k-token conversation |
| `--served-model-name writer judge` | Both names | One model in both roles, see above |
| `--language-model-only` | On | Qwen3.5 has a vision encoder that text runs never use; the [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-9B) gives this flag to skip it |
| `--max-model-len` | `16384` | The longest measured conversation, a work's writer attempt, reaches 11,600 tokens |
| `--kv-cache-memory-bytes` | `1G` | The service then uses 4.7 GB; 3 GiB measured no faster, see [[#Capacity]] |
| `--max-num-seqs` | `4` | The measured best in [[#Capacity]] |
| `--enable-prefix-caching` | On | See above |
| `--scheduling-policy priority` | On | Requests carry the attempt's priority key, see [[#Queue and saving]] |
| `--enable-auto-tool-choice`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3` | On | The flags the Qwen3.5 model card and [vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-9B) give for tool calls |
| `--tool-strict-level parameter` | On | See [[#The writer's draft]] |
| `--structured-outputs-config.backend xgrammar` | On | See above |
| Port | `127.0.0.1:8010:8000` | Reached only from the machine, like the other development services |
| Volume | The Hugging Face cache, mounted at `/root/.cache/huggingface` | The model downloads once |
| `ipc: host` | On | vLLM's Docker guide asks for host IPC or a large shared memory |
| GPU | `deploy.resources.reservations.devices` with the `nvidia` driver, `count: all`, `capabilities: [gpu]` | Compose's documented GPU reservation |
| Health check | `GET /health` from Python inside the container, with a 300-second start period | The image has Python; the first start downloads and compiles the model |

- **Thinking is off in every request.** Configured per host via Pydantic AI's built-in `ModelSettings` (`extra_body={"chat_template_kwargs": {"enable_thinking": false}}` on local vLLM; `thinking=False` or host-specific `ModelSettings` on hosted APIs, verified by output token counts in the pre-Checkpoint 1 smoke test). Measured on the development model:
  - **The judge was no better with it.** On drafts of a made-up work, half with one claim its source does not state, the judge got 10 of 10 both ways when the claim was plain, such as an invented backstory. When it was subtle, such as a changed year or "younger sister" for "sister", it got 8 of 10 without thinking and 7 of 10 with it, while writing about 7 times the tokens and taking 3 times as long.
  - **It can use up the budget.** With a forced output tool, one thinking run spent its whole 1,500 tokens thinking and returned an empty tool call.
  - **Production models are measured again**, writer and judge, before thinking is turned on for either.
- **No development-only server mode.** `VLLM_SERVER_DEV_MODE` stays unset, since nothing uses sleep mode or the other endpoints it opens.

---

## Tools

The writer has two web tools, both plain Python function tools that run inside the writer attempt. No MCP server is used.

| Need | Tool | What it returns |
|---|---|---|
| Web search | `search_web`, which calls the JSON API (`/search?format=json`) of a self-hosted [SearXNG](https://docs.searxng.org/) | A fixed number of results, each with its title, URL and a snippet cut to a fixed length |
| Reading a page | `read_page(url, start_index)`, over Pydantic AI's [`WebFetchLocalTool`](https://pydantic.dev/docs/ai/tools-toolsets/common-tools) | One fixed-size part of the page as Markdown, headed by its range and the page's length, such as "characters 0 to 8,000 of 24,500", so the writer knows whether more is left |
| Our own services | Plain Python function tools calling the PostgreSQL Service and the Vector Service over gRPC | What the call returns |

- **Pydantic AI's reader does the unsafe parts.** It follows redirects itself, and on every hop checks the host against `blocked_domains`, refuses localhost, private and cloud metadata addresses, and connects to the address it checked. It caps the download, and converts HTML to Markdown in a worker thread with limits for pathological pages ([source](https://github.com/pydantic/pydantic-ai/blob/main/pydantic_ai_slim/pydantic_ai/_ssrf.py)).
- **`read_page` adds paging and its own limits.** It fetches a page once, keeps its text, and returns the part asked for. It caps the download at a few MiB and the kept text at a fixed length, and refuses a response that is not text, such as a PDF or an image, telling the writer to pick another page.
- **Pages are kept across runs.** One work's episodes and characters read the same pages, such as the episode list and the official character page. `read_page` keeps each page's text in Redis by URL for a set time, through `libs/http_cache`'s `@cached_result`, so those runs fetch each page once. Pages are kept for `ttl_agent_page` and searches for `ttl_agent_search`, added to `CacheConfig`, in Redis database 2, and production Redis gets `--maxmemory` with `allkeys-lru`, since every key it holds is a cache, so a first fill's pages cannot fill its memory.
- **Search results are capped in code**, by number and by snippet length, so a long SearXNG response cannot fill the conversation.
- **Every read is capped at 8,000 characters (initial starting value).** Measured across 16 Wikipedia articles and 15 official sites (ECHO-156): an 8,000-character slice averages 2,329 tokens (max 2,604), covers the lead + `Plot`/`Premise` in 1 read for 10/16 works and in 1–2 reads for 15/16 works, keeps `PromptInjectionDefender` at ≤ 39 ms (0 false positives), and prevents Japanese official sites (~0.92 tokens/char vs ~0.29 for English) from overwhelming the 16k dev context. The writer asks for the next part only when it needs it; this cap is an initial starting value and can be tuned for larger-context production models.
- **The whole page is kept.** The reader converts the whole page to Markdown, menus included, and no main-content extractor is used. On the story and intro pages of 25 official sites, trafilatura dropped the story on 6 of the 9 pages where the two differed, such as The Apothecary Diaries' intro, 292 characters cut to 49, and its output still looked complete, so a fallback on short output would not catch it.
- **Wikipedia is read through its article API.** `read_page` rewrites `https://<language>.wikipedia.org/wiki/<title>` to `/w/rest.php/v1/page/<title>/html`, MediaWiki's REST API, through the same reader and checks. Its Markdown starts with the article, within the first 3,500 characters rather than after about 16,000 characters of site menus, and is 10 to 24% shorter, with nothing dropped and every heading kept. The title is taken without its `#` fragment and encoded, so titles such as `Fate/Zero` and `.hack//Sign` work, and the `/wiki/` address stays the page's URL everywhere the run records it: the writer's citations, `cited_page_texts`, the cited-sources check and the saved sources.
- **A descriptive User-Agent is sent.** Wikimedia's policy asks automated clients for one, and the reader's `headers` setting carries it, naming the project and an address the project owns.
- **Long pages come with their headings (CommonMark Setext + ATX).** When a page is longer than one part, the header of each part lists the page's headings with their character offsets, so the writer jumps to a section such as Plot or Premise. `WebFetchLocalTool` (`markdownify`) emits `<h1>`/`<h2>` headings in Setext underline style (`Plot\n----`) rather than ATX (`## Plot`), so heading extraction parses CommonMark ATX and Setext headings with built-in `markdown-it-py` (ECHO-156: located 16/16 Wikipedia `Plot`/`Premise`/`Synopsis` sections, averaging 4,439 chars / 1,264 tokens, vs 2/16 with an ATX-only regex). English Wikipedia articles averaged 36,481 tokens (11k–82k) through the article API.
- **No browser reader (`zendriver`) initially.** In ECHO-156, 14/15 tested official anime pages fetched cleanly via `WebFetchLocalTool` without JavaScript (the 1 error was a moved 404 URL, 0 garbled), and 16/16 works had full `Plot`/`Premise` coverage on Wikipedia. A tool over our zendriver crawlers is not added initially, and is revisited only if later episode or character runs stall on JS-only official sites (such as airing-season episode story pages).
- **Web text is untrusted.** A fetched page can carry instructions aimed at the model, so tool results are treated as data, and the judge is told the same about the text it grades.
  - **`PromptInjectionDefender` checks every tool result, with patterns only and `block_high_risk=True`.** A result rated high is replaced with a notice. On 21 real anime pages and one with a planted injection, the patterns rated only the planted one high, and every other result medium, which is its rating for any tool result. Its optional ML classifier rated Cowboy Bebop's Wikipedia article high as well, and raised the process's memory from 169 MB to 602 MB, so it is not used.
  - **Every high rating is logged** through `on_detection`, so the first runs show how often real pages are blocked.
  - **The check runs on the event loop and needs small parts.** It hands no work to a thread, so a slow check pauses every attempt on the worker. A part of up to 64,000 characters took at most 0.13 seconds, but a whole 118,000-character English Wikipedia article took 28 seconds, so `read_page`'s parts stay small. The slowdown, and a request to run the check off the event loop, are reported to Pydantic AI Harness.
- **Blocked sources.** Every provider's whole domain, with its subdomains, is blocked, not only its anime, episode and character pages. Fan wikis, such as Fandom's, are blocked too. Wikipedia is not: its articles cite their sources, and it is where a work's premise is usually found.
  - **Why the whole domain.** A provider's rate limit and its bans count every request to the site, whatever the page, and AniDB bans on daily volume. A request outside the provider queues would bypass their limits. The provider's text is already read from stored pages.
  - **Anime News Network** is both a provider and an editorial source, so only its encyclopedia paths are blocked, and its news and reviews stay readable.
  - **Search results.** SearXNG's built-in `hostnames` plugin removes results from blocked hosts with its `remove` list, so the writer never sees them.
  - **Page reads.** `read_page` checks the requested URL against the list by domain suffix and by path before it fetches, and refuses a blocked one. It also passes every listed host to the reader's `blocked_domains`, which checks each redirect.
  - **Redirects are checked on every hop.** The reader matches hostnames exactly and reports the URL it was asked for, so a redirect from an allowed page to an unlisted subdomain of a blocked site would be read. `read_page` therefore follows redirects itself and checks every hop's host against the blocklist by domain suffix before reading, since the blocklist is a hard rule.

### SearXNG

SearXNG is a self-hosted search service that sends each query on to public search engines and merges their results. It is deployed and run by us, and `search_web` calls it directly.

- **Its JSON output, contact URL, and error telemetry are set.** `search.formats` in `settings.yml` lists `json` (off by default), `general.contact_url` (`SEARXNG_CONTACT_URL`) must be set—in SearXNG `2026.12.6`, `wikipedia` and `wikidata` silently fail to register at startup without it (ECHO-156)—and `display_error_messages` stays enabled so `unresponsive_engines` surfaces `"Suspended: ..."` cleanly.
- **Curated engine pool and `infoboxes`.** Deprecated `google cse` (sunset before 1 January 2027) is removed. `settings.yml` enables the baseline quorum pool — **Bing-family (`bing`, `yahoo`, `duckduckgo`) + `wikipedia` + `wikidata`** — with SearXNG's **`google`** engine enabled strictly as **bonus coverage outside the quorum** (optionally lowering its 7-day `recaptcha_SearxEngineCaptcha` suspension). `brave` (429 after ~9 queries), `qwant` (immediate access denied), and non-search helpers (`currency`, `lingva`, `dictzone`, `mymemory translated`) stay disabled. `search_web` reads both `data["results"]` and `data["infoboxes"]` (where SearXNG's `wikipedia` engine places exact article matches) and strips `animenewsnetwork.com/encyclopedia/` paths alongside SearXNG's `hostnames` plugin (which blocked 100% of provider domains and fan wikis).
- **Its limiter is turned on in production.** An Internet-facing SearXNG needs `server.limiter: true`, a secret key and correct proxy headers, as its own documentation describes.
- **The engines behind it can block it.** Public search engines rate-limit or block automated queries, so the `agent-search` queue's rate limit paces searches within what the engines accept, and SearXNG's `unresponsive_engines` JSON telemetry surfaces per-engine `CAPTCHA`, `too many requests`, `access denied`, and `"Suspended: ..."` explicitly. Starting pace from dev residential-IP measurements (ECHO-156): **0.5 req/s (1 search / 2 s, ~43k/day)**—an **initial starting value that must be re-measured in the January production-network benchmark** (recording per-engine recall, success, and suspension counts on datacenter IPs). Every search is a standalone activity, so Temporal counts how many run a day.

### Free search only

Search starts on free self-hosted SearXNG with no paid search API, while keeping `search_web`'s clean contract (`[]` for genuine empty, `None` for failure) as the single adapter seam so a paid search backend can plug in with minimal change later only if production benchmarks genuinely force it. Every free web search reads the result pages of public engines that block automated queries, so the design searches as little as it can and measures which engines hold up.

- **Known links first, as a list the writer reads from.** The work as merged already carries `external_sources`, and the writer's first message lists them, so it reads those before it searches. Code fetches none of them in advance: official home pages hold news, trailers and menus rather than the story, 1 of 25 measured held even a one-line premise, and a Wikipedia article is longer than the conversation should start with. Wikidata pre-lookup stays out unless Checkpoint 1 shows that Wikidata-linked works frequently lack an English Wikipedia link in `external_sources`.
  - **Non-prose links are left out by platform**: social accounts (X, Instagram, TikTok, YouTube, Facebook, Weibo), databases and trackers (TMDB, TVDB, Trakt, IMDb, Syoboi, allcinema, anison, Bangumi, Douban, Baidu Baike), Wikipedia in languages other than English and Japanese, and blocked sites. The list leaves out what it names rather than keeping only official sites, since a link counts as `official_site` only when a provider labels it with one of three exact words, and an official site labelled otherwise is named after its domain. One Piece keeps 5 of its 19 links.
  - **The instructions say where each kind of text is.** A work's premise is in Wikipedia, while an official site's story pages, often one or two links in, usually hold the latest episodes' summaries, which an episode run can use. AniList listed no official site for 7 of 30 sampled works, mostly older works and films.
- **Free APIs next.** Wikipedia and Wikidata have APIs built for automated use, and SearXNG queries them through its `wikipedia`, `wikidata` and `mediawiki` engines.
- **Scraped engines last, paced.** Searches beyond that go through scraped engines, at a pace the engines accept, so a first fill of the catalogue takes longer.
- **Index-based `"nothing found"` quorum.** Scraped engines can answer a block with an empty page while reporting HTTP 200, yet obscure works genuinely have no search results. `search_web` therefore distinguishes genuine `"nothing found"` from a search failure using a health quorum:
  - **Quorum rule:** An empty result counts as a genuine `"nothing found"` (`[]`, cached at normal `@cached_result` TTL) **only when `>= 1` Bing-family engine (`bing`, `yahoo`, or `duckduckgo`) is healthy AND `wikipedia` is healthy**. (`google` stays strictly outside the quorum because it fails frequently and suspends for 7 days on CAPTCHA.)
  - **Engine health:** An engine is healthy when it is absent from SearXNG's `unresponsive_engines` (any `"Suspended: ..."` entry counts as unhealthy) **and** its Redis DB 2 canary key (`agent:search_canary:<engine>`) is healthy.
  - **On-demand per-engine canary probe (no schedule, bypasses search cache):** Instead of running a 24/7 schedule that sends 192 idle probes/day while steady-state traffic is ~155 searches/day, the standalone `agent-search` activity probes the four quorum engines (`bing`, `yahoo`, `duckduckgo`, and `wikipedia` using an exact article title such as `"Cowboy Bebop"`) **only when a search returns `[]` and Redis DB 2 has no fresh canary key** (`agent:search_canary:<engine>`). Probes **call SearXNG directly, bypassing `@cached_result`**, so a cached `"Cowboy Bebop"` hit never reports a blocked engine as healthy. Per-engine results are cached in Redis DB 2 with a **`30`-minute TTL for `"healthy"`** and a shorter tunable **`10`-minute TTL for `"unhealthy"`** (so a paused fill resumes promptly once a temporary block clears). Because `agent-search` is already paced at `0.5 req/s`, at most 1–2 empty searches overlap while a probe runs, so no distributed lock is needed. *(Accepted trade-off: a silently blocked engine can be trusted for up to one 30-minute healthy cache window; idle periods send zero probes.)*
  - **Quorum failure raises non-retryable inside the search activity:** Whenever the quorum is not met on an empty response, the standalone search activity raises an error with **`non_retryable=True`** (keeping the 2–3 activity retries strictly for transport errors so a suspended engine never wastes paced slots or triple-counts one block). That increments `temporal_activity_execution_failed{task_queue="agent-search"}` for both alerts and `FillBlankFieldsWorkflow`'s pause gate; `search_web` inside `run_writer_attempt` catches the failure and converts it to `None` (uncached by `@cached_result`), triggering the clean partial save.

What users and published tests report about the free options:

| Option | Reported |
|---|---|
| SearXNG with `mcp-searxng` | More reliable than DuckDuckGo alone, and the backend other projects recommend, but engines still block it: users report "Too many requests" after a few agent queries, and a test from a cloud server saw Brave answer 429 and DuckDuckGo a CAPTCHA while the other engines still answered. Datacenter addresses are blocked faster than home connections. |
| open-webSearch | In a 12-query test the answer's site was in the top five for 9 queries; in another test it returned empty results without an error after 10 queries, and a cloud test saw Bing fail and Brave answer 429. Its README says "personal use only". |
| duckduckgo-mcp-server and free-search-mcp | Completed 12 of 12 searches in each of three passes in one test; another test from a cloud server got no results from duckduckgo-mcp-server at all. |
| Browser-based scrapers, such as web-search-mcp | Engines wall Playwright's bundled headless browser but often not an installed Chrome; abandoned browser processes held about 2 GB until a fix. |

**Measured on our own anime queries (ECHO-156, dev residential IP — 20 diverse works + 50-query sustained run at 1.5 s spacing):**

| Candidate | Queries | Top-5 Recall | Errors | Silent Empties | Avg Top-5 Tokens | Observed Upstream Behavior |
|---|---:|---:|---:|---:|---:|---|
| **SearXNG (chosen)** *(historical dev run included `google cse`, now removed before 1 Jan 2027)* | 20 / 50 sustained | **18/20 (90%)** / **45/50 (90%)** | **0** | **0** | 381–442 | Zero degradation over 90 live queries; `bing` and `yahoo` 50/50; `ddg` CAPTCHA after ~40; `brave` 429 after 9; `qwant` denied on #1; explicit `unresponsive_engines` telemetry |
| `ddgs` (`auto`, v9.16.1) | 20 | 11/20 (55%) | 8 | 0 | 578 | Opaque `DDGSException: No results found.`; individual `ddg`/`brave` backends failed 5/5; leaked 26 blocked URLs |
| `open-webSearch` (`bing,ddg,brave`) | 4 | 0/4 (0%) | 0 | **4** | 0 | Returned `status: "ok", results: []` silently (Brave 429, Bing redirect limit, DDG script error); personal-use-only |

**Decision:** Self-hosted **SearXNG** is chosen (baseline pool: `bing`, `yahoo`, `duckduckgo`, `wikipedia`, `wikidata`, plus bonus `google` outside quorum). Starting `agent-search` rate is **1 search / 2 s (~43k/day)** as an initial dev-network baseline; re-measure per-engine recall, success, and suspension counts in the January production-network benchmark before the first fill.

---

## Durable Runs on Temporal

Writing a text is a background job with several slow, failure-prone steps, so it runs on Temporal like every other write, and uses Temporal wherever it can. See [[temporal_infrastructure|Temporal Infrastructure]].

### Python workflows for AI work

Every agent branch runs in **Python workflows** on the Agent Service's Temporal worker. The Rust Update Service starts the run by its type name through `start_entity_workflows`, on the `agent-service` queue, so nothing ends with the refresh that started it. The rest of the Update Service stays in Rust.

Agent branches have no gRPC method. A refresh starts the run, and the run loads what it needs and saves what it produced through the PostgreSQL Service, so nothing calls the Agent Service to fill a field.

The workflows live in `libs/agent_workflows`, see [[#Code layout]]. One generic workflow serves every agent branch, so a new agent branch adds no workflow code and no Rust change. A second, the [[#The fill pass|fill pass]], is started by hand:

| Workflow | Does | Workflow ID |
|---|---|---|
| `RunAgentBranchWorkflow` | Finds the entity's due fields and, when there are any, runs its entity type's agent branch for them | `agent-<entity_type>-<entity_id>` |
| `FillBlankFieldsWorkflow` | Starts a run for every entity of one type with a due blank AI field (from an `entity_ids` list or paged blank fill with optional `max_entities` and `after_entity_id`) | `agent-fill-<entity_type>` |

- **No dispatch workflow.** Each entity type has exactly one agent branch, so the refresh starts the run itself, and the run's first activity decides whether anything is due. A run with nothing due ends after that one activity. A dispatch that fans out to several agent branches is added only when an entity type gets a second one.
- **Started with `USE_EXISTING`**, so one entity has at most one run at a time. A field that becomes due while a run is open is tried by the next refresh.
- **Started as a top-level workflow**, the same pattern as Rust's `start_entity_workflows`, never as a child workflow.
- **Each run keeps its own small history**, and the search attribute `AgentBranch` filters runs by agent branch in Temporal's UI. It is a keyword, registered like `RefreshTrigger`, see [[temporal_infrastructure|Temporal Infrastructure]].

| Step | Input | Output |
|---|---|---|
| Rust's refresh, or the fill pass, starts the run | — | `RunAgentBranchWorkflowInput`: entity type, entity ID, priority, trigger, `from_fill_pass`, `ignore_due_wait`. A serde struct in Rust and a Pydantic model in Python, both rejecting unknown fields |
| The run prepares | The run's input | `prepare_agent_branch_run` checks the branch's mode (`off` exits; `fill_only` runs only when `from_fill_pass == True`; `on` runs both) and filters out `disabled_output_kinds` (exiting before PostgreSQL if every field is disabled). Otherwise it calls `ListEntityFieldStates([entity_id])`, runs the 3-phase blank-retry, 7-day finale-buffer, and 3-rule anime-rewrite due checks in Python so PostgreSQL knows nothing of agent branches, and, when a field is due, builds `AgentBranchInput` with the due field names (and `expected_ai_value_id`, plus anime-only `anime_status_at_write` and `last_aired_episode_number_at_write`) from the calls in [[#PostgreSQL Service methods]] |
| The run writes, judges and saves | `AgentBranchInput` | `SaveAiFieldOutcomes` writes each saved value into the visible field in the same transaction, see [[#PostgreSQL Service methods]] |

One run for a work, from the refresh that starts it to the saved text:

```mermaid
flowchart TD
    refresh["RefreshAnimeWorkflow, Rust<br/>every page finished or failed:<br/>start_entity_workflows starts the run"]
    states["Run → PostgreSQL Service<br/>ListEntityFieldStates([entity_id])"]
    rules{"Run: due & rewrite rules in Python<br/>any field due?"}
    stop["Run ends<br/>after one activity"]
    reads["Run → PostgreSQL Service, reads at once<br/>GetAnime, ListEntityPageResponses, ListFeelTerms"]
    texts["Run → Enrichment Service<br/>ReadProviderTexts with the main responses<br/>AgentBranchInput built"]
    writer["Run → writer model (OVHcloud AI Endpoints or vLLM)<br/>one activity per writer attempt"]
    tools["Writer attempt → SearXNG and the page reader<br/>inside the attempt activity"]
    checks["Writer attempt: code checks"]
    judge["Run → judge model (OVHcloud AI Endpoints or vLLM)<br/>one request with the fields to grade<br/>and their cited page texts"]
    decide{"Run: code reads the verdict<br/>fields failing, attempts left?"}
    save["Run → PostgreSQL Service<br/>SaveAiFieldOutcomes: AI values, visible fields,<br/>version and outbox row in one transaction"]
    done["Run ends<br/>review items wait for a person"]

    refresh --> states
    states --> rules
    rules -->|no| stop
    rules -->|yes| reads
    reads --> texts
    texts --> writer
    writer -->|"tool calls"| tools
    tools --> writer
    writer -->|"the draft"| checks
    checks --> judge
    judge -->|"the verdict"| decide
    decide -->|"retry the failed fields"| writer
    decide -->|"every field passed, refused or out of attempts"| save
    save --> done

    classDef temporal fill:#e1f5ff,stroke:#90caf9,color:#1f1f1f
    classDef postgres fill:#f3e5f5,stroke:#ce93d8,color:#1f1f1f
    classDef enrichment fill:#e8eaf6,stroke:#9fa8da,color:#1f1f1f
    classDef model fill:#fff59d,stroke:#fbc02d,color:#1f1f1f
    class refresh,rules,stop,checks,decide,done temporal
    class states,reads,save postgres
    class texts enrichment
    class writer,tools,judge model
```

Each step names the service it calls, and steps calling the same service share a colour.

#### Activities

An activity is one step of a workflow that calls another service. Temporal records its input and output, so a crash resumes after the last one that finished. Deciding, looping and building models stay in workflow code.

```
RunAgentBranchWorkflow
├── prepare_agent_branch_run
├── run_writer_attempt        repeated per attempt, on agent-model
├── run_judge                 after each attempt, on agent-model
└── save_ai_field_outcomes

FillBlankFieldsWorkflow
├── list_entities_for_agent_fill
├── check_queue_failure_rates
├── start_agent_branch_runs
└── count_open_agent_runs
```

| Activity | Input | Does | Output |
|---|---|---|---|
| `prepare_agent_branch_run` | `RunAgentBranchWorkflowInput` | Checks per-branch mode (`off` skips all; `fill_only` requires `from_fill_pass == True`) and removes `disabled_output_kinds` (returning nothing if none left). Calls `ListEntityFieldStates([entity_id])`, runs the 3-phase blank-retry, 7-day finale-buffer, and 3-rule anime-rewrite rules in [[#When Text Is Written]], and when any field is due makes the other reads in [[#PostgreSQL Service methods]] in parallel and sends pages to `ReadProviderTexts` | `AgentBranchInput` with due field names, replacement `expected_ai_value_id`s, and (for works only) `anime_status_at_write` and `last_aired_episode_number_at_write` — or nothing when no field is due |
| `run_writer_attempt` | The run's input, the fields still to write, the attempt's track and critique, and the previous attempt's conversation | Runs the writer agent with the tools of its track, its output validators, copy check, and returned `model_name` / `x-warning` verification | The draft of those fields, checked writer `model_name` and `prompt_version`, cited page texts, whether a search failure occurred, and its conversation unless this is the last attempt |
| `run_judge` | The run's input, the fields to grade, their draft and their cited page texts | Runs the judge agent, one model request with no tools, verifying returned `model_name` / `x-warning` | The verdict plus checked `judge_model_name` and `judge_prompt_version` |
| `save_ai_field_outcomes` | The entity type and ID, passed values (writer pair, optional judge pair, optional anime-only status/episode fields, `output_kind`, `allow_replace`/`expected_ai_value_id`, `source_urls`), refused drafts (`is_refused=True`, snapshot metadata, `source_urls`), empty pre-list feel proposals, and genuinely blank / failed-rewrite attempts (excluding fields left blank due to a search failure) | Reads `agent_review_percent` and `disabled_output_kinds`, applies the automatic empty pre-list feel save rule, sets `is_refused` on each `AiDraft`, calls `SaveAiFieldOutcomes`, and emits an **alerts-only** counter by `(output_kind, outcome)` | `saved_field_names` |
| `list_entities_for_agent_fill` | The entity type, cursor (`after_entity_id`), and page size *(skipped when `FillBlankFieldsWorkflow` receives an explicit `entity_ids` list)* | Removes `disabled_output_kinds` (ending without calling PostgreSQL if every branch field is disabled) and calls `ListEntitiesForAgentFill` | The next page of entity IDs |
| `check_queue_failure_rates` | Nothing | Reads recent `temporal_activity_execution_failed` rates for both `agent-search` and `agent-model` | Failure rates per queue |
| `start_agent_branch_runs` | Those entity IDs, `ignore_due_wait` | Starts each `RunAgentBranchWorkflow` with `USE_EXISTING`, carrying `from_fill_pass = True`, `ignore_due_wait`, `RefreshTrigger = 'seed'`, and the seed load's priority and fairness keys | Nothing |
| `count_open_agent_runs` | Nothing | Counts open `RunAgentBranchWorkflow`s with `RefreshTrigger = 'seed'` via a visibility count query | The count |

- **The due rules and rollout settings run inside activities.** Only their results enter workflow history, so clock reads, `agent_review_percent`, per-branch modes, and `disabled_output_kinds` never break replay determinism.
- **A run with nothing due ends after `prepare_agent_branch_run`**, having made at most one PostgreSQL call (zero when the branch is `off`, `fill_only` from a refresh, or all fields are disabled).
- **The raw pages never enter the history.** `prepare_agent_branch_run` passes them from the PostgreSQL Service to the Enrichment Service within the one activity and returns only the texts.
- **Pydantic AI runs only inside `run_writer_attempt` and `run_judge`**, see [[#Why one activity per attempt]] and [[#The attempt activities]].
- **Nothing is merged after a save.** Every AI field is AI-only, so the save writes the visible field itself, see [[#Who writes an AI-only field]], and no refresh runs because of it.

#### Workflow input

The input is a Temporal payload, so it is a durable contract: a field is never renamed while workflows started with the old name can still replay. It rejects unknown fields, so a payload from a mismatched worker fails at once instead of losing a field.

```python
class RunAgentBranchWorkflowInput(StrictFieldsModel):
    """Name the entity a finished refresh, or the fill pass, asks the Agent Service to fill."""

    entity_type: EntityType
    entity_id: UUID
    trigger: RefreshTrigger          # the refresh's trigger, kept for the run's priority and fairness
    priority: PositiveInt | None
    from_fill_pass: bool = False     # True only when started by FillBlankFieldsWorkflow; allows fill_only branches
    ignore_due_wait: bool = False    # True only on hand-started refills; skips finale buffer, ended/rewrite stop, and NULL-reason stop
```

Rust starts the run, so its input is also a serde struct in `temporal_workflows`, with the same JSON field names:

```rust
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RunAgentBranchWorkflowInput {
    pub entity_type: EntityType,
    pub entity_id: Uuid,
    pub trigger: RefreshTrigger,
    pub priority: Option<NonZeroU32>,
    #[serde(default)]
    pub from_fill_pass: bool,
    #[serde(default)]
    pub ignore_due_wait: bool,
}
```

`RefreshTrigger` keeps the strings Rust's `RefreshTrigger` serializes to, so the Python enum lists the same values.

- **Every arrow from a workflow is an activity**, so a crash resumes after the last one that finished. The model requests and tool calls inside an attempt show in the run's trace.
- **An episode or a character** follows the same path, with `GetEpisode` or `GetCharacter`, the same `ListEntityPageResponses`, and the work from `GetAnime` or `ListCharacterWorks`.

- **A crash resumes after the last finished activity.** Temporal replays the workflow, and finished attempts and judge runs come back from the history. A crash inside an attempt runs that attempt again, and its searches and page reads come back from the HTTP cache.
- **One small loop of our own.** The attempt count, the critique and the retry track live in `RunAgentBranchWorkflow`, the same for every agent branch; budgets and criteria come from the agent branch's spec.
- **Every model call and tool call is visible** in the run's trace, through Pydantic AI's OpenTelemetry instrumentation, and Temporal's UI shows each attempt and judge run.
- **Rules of Python workflow code.** It is deterministic: no clock, no randomness and no I/O outside activities, the same rules the Rust workflows follow. Its worker uses Worker Versioning, through `WorkerDeploymentConfig`. `RunAgentBranchWorkflow` is pinned, since it finishes in minutes, and `FillBlankFieldsWorkflow` moves to new code when it continues as new. A changed agent branch spec reaches runs started after the worker that loaded it.

### Only references pass through Temporal

The rule in [[update_service#Only references pass through Temporal|Update Service]] holds here too, but it is met differently.

A merge keeps its large data out of Temporal by doing all its heavy work inside one activity. `merge_anime` takes the work's ID, and inside that one activity the Rust worker loads the pages from the PostgreSQL Service, sends them to `EnrichmentService.MergeAnime` and saves the result. Temporal records only the ID going in and a few IDs and flags coming out.

An agent branch run does the same per attempt. A writer attempt, with all its model requests, searches and page reads, runs inside one activity, and so does a judge run, so Temporal records only what crosses into and out of each:

- **A writer attempt** takes the run's input, the critique and the previous attempt's conversation, and returns the draft and its own conversation. The last attempt returns no conversation, since no retry follows.
- **A judge run** takes the run's input, the draft and its cited page texts, and returns the verdict. The cited page texts also sit in the conversation, so they cross twice per attempt, which keeps Pydantic AI's message types out of the workflow.

The conversation and cited page texts are the largest payloads. Measured directly from Temporal Server in ECHO-156 (`history_size_bytes` across a small sample of **3 single-work end-to-end dev runs**: 1 one-attempt inline run on *Cowboy Bebop*, 1 two-attempt inline run on *Frieren*, and 1 two-attempt Redis-by-reference run on *Cowboy Bebop*—so the 38k-works and 100k/week projections below are order-of-magnitude extrapolations from that sample):

| Payload Strategy | 1-Attempt Run (n=1) | 2-Attempt Run (n=1) | 38k Works (Projected) | 7-Day Window @ 100k Runs/Wk (Projected) |
|---|---:|---:|---:|---:|
| Inline raw | 103.8 KiB | 290.7 KiB | ~7.5–10.3 GB | ~20–27 GB |
| Inline + stdlib `compression.zstd` `PayloadCodec` *(requires Python 3.14+, which this repo and `agent_service` images target)* | 25.6 KiB (4.05×) | 65.8 KiB (4.42×) | ~1.7–2.3 GB | ~4.5–6.1 GB |
| **Redis-by-reference (chosen)** | **~14–16 KiB** | **24.7 KiB (~10×)** | **~0.8–1.1 GB** | **~2.0–2.8 GB** |

**Decision:** `message_history_json` and `cited_page_texts` stay in **Redis DB 2 by reference** (per-run keys with 24 h TTL; DB 2 is reserved for `agent_service` in `AGENTS.md`, while tests use DBs `16–31`; 500 concurrent open runs use only ~40 MB of Redis RAM), keeping Temporal history at ~15–30 KiB/run (~10× smaller than inline raw) while leaving drafts, verdicts, and critiques human-readable in Temporal's Web UI without a Codec Server. Because production Redis runs `--maxmemory` with `allkeys-lru`, activities handle a missing key gracefully: `run_writer_attempt` falls back to a fresh retry prompt from durable `draft` + `critique` + page cache, and `run_judge` re-reads cited URLs from the page cache. *(If self-contained Temporal durability with zero Redis dependency is ever preferred, adding a `PayloadCodec` with Python 3.14's stdlib `compression.zstd` cuts inline history 4.4×.)*

Page reads are still capped, see [[#Tools]], since every page read fills the model's context.

### Why one activity per attempt

Pydantic AI's `TemporalDurability` runs the agent in workflow code and makes each model request, tool call and MCP call its own activity. It is not used here, for three reasons:

- **History grows with every request.** Each model request's activity carries "the message history" so far, and the run's input "is copied into history every time Pydantic AI schedules a model, tool, MCP, or event-handler activity" ([Pydantic AI](https://pydantic.dev/docs/ai/capabilities/durable_execution/temporal/)). Temporal names "AI agent conversations" as a reason for its external storage ([Temporal](https://docs.temporal.io/external-storage)), which is in public preview and needs an object store Echora does not run.
- **Library upgrades would change replay.** The activities it generates are part of every in-flight run's history, and its upgrade notes say a release "changes the activity sequence … so workflows already in flight … need Temporal worker versioning or a patch".
- **Checks would run in workflow code.** Output validators run where the agent runs, so the CPU-heavy copy check would run inside the workflow task and the sandbox.

What it would add is resuming in the middle of an attempt, and each model request shown in Temporal's UI. Here a crash runs that attempt again, whose searches and page reads come back from the HTTP cache, and each model request and tool call shows in the run's trace. (ECHO-115)

### Queue and saving

- **Three queues.** `run_writer_attempt` and `run_judge` run on the `agent-model` queue, each web search on `agent-search`, and every other workflow and activity on `agent-service`, so a run's preparation or a save never waits behind a writer attempt.
  - **`agent-model` has slots and no rate limit.** On self-hosted vLLM (local dev, or if used later as a fallback / at Milestone 3), the GPU's limit is how many attempts run at once, not how many start a second; measured in ECHO-156, real writer attempts spend **91%–99%** of wall-clock time on the GPU (and judge runs **100%**), so `max_concurrent_activities` is set modestly above vLLM's `--max-num-seqs` (initial dev value **5–6 slots** for `--max-num-seqs 4`, **1.25×–1.5×**). On **OVHcloud AI Endpoints**, start around **15–20 slots** (searches already pace fills near ~180 RPM against the `400 RPM` per-project limit), and isolate non-production hosted tests in a **separate OVHcloud Public Cloud project** so non-prod traffic never consumes production's quota.
  - **`agent-search` paces the searches.** A search happens inside a writer attempt, where no Temporal queue can pace it, so `search_web` runs each search as a standalone activity on `agent-search` and waits for its result. The queue's rate limit is what the engines behind SearXNG accept, set when the Agent Service starts through Temporal's `UpdateTaskQueueConfig`, as `update_service configure-queues` sets the provider queues', with the worker's `max_task_queue_activities_per_second` as the limit until then. Tested on the dev server with a queue limited to one task a second: eight searches ran one second apart, and the four started at priority 1 ran before the four started earlier at priority 3.
  - **A search belongs to its attempt.** `search_web` starts the search with `start_activity` and cancels it when the attempt is cancelled, since a standalone activity is not tied to the activity that started it. A search has a short timeout and few retries, so a blocked SearXNG never holds a slot of `agent-model` for minutes.
  - **Clean partial save on search failure.** When a search fails during an attempt — either a quorum failure (raised with `non_retryable=True` inside the search activity) or an exhausted transport error — `search_web` catches the activity failure and converts it to `None`. The run saves any fields that passed normally, **omits attempt rows for fields left blank by the search failure**, and **finishes the run cleanly** — avoiding wasted token retries against a blocked search engine while leaving those blank fields uncounted so the next run retries them. Because the search activity itself failed, `temporal_activity_execution_failed{task_queue="agent-search"}` increments accurately for both alerts and `FillBlankFieldsWorkflow`'s pause guard.
  - **Searches are kept across runs.** A search's results are kept in Redis by query for a set time, through `libs/http_cache`'s `@cached_result`, so a retry or another run of the same work repeats no search. Under the quorum rule in [[#Free search only]], a genuine `"nothing found"` (quorum healthy) returns `[]`, which `@cached_result` caches at the normal TTL; a failed search (quorum unhealthy) returns `None`, which `@cached_result` never caches, as reproduced against the dev Redis.
  - **Priority orders the model work and the searches.** Activities inherit their workflow's priority and fairness keys, and each search carries its attempt's keys, so a work a user opens goes ahead of a seed load on all three queues. A limit inside the activity, such as a semaphore, would let waiting attempts go in any order. That order is exact only within one partition, so all three queues are pinned to one, as the provider queues are, see [[temporal_infrastructure#Partitions|Temporal Infrastructure]].
  - **Priority reaches the GPU on self-hosted vLLM.** Self-hosted vLLM servers run with `--scheduling-policy priority`, and each model request carries its run's priority key as vLLM's `priority`, where a lower value is served first, as Temporal's key is. It is merged into the spec's model settings, so the temperature and the rest stay.
  - **Writer and judge share `agent-model`** until measurements show judge runs waiting behind writer attempts, when they split into two queues.
  - **Page reads are not paced.** They go to many different sites, Wikipedia's API is built for automated use, and the page cache keeps repeated reads off the network.
- **Large gRPC messages.** The PostgreSQL Service and Enrichment Service clients allow 64 MiB with gzip, as the Update Service's do. One Piece's `main` responses alone are 4.2 MB, past gRPC's default 4 MiB.
- **What the load does not change.** `GetAnime` took 7 to 16 ms on the dev stack, so the run reads the entity through it rather than a call of its own. Each read runs a fixed number of statements, whatever the entity's size: `GetAnime` 25, `GetEpisode` 8, `GetCharacter` 13, `LoadAnime` 10, `LoadEpisode` 7, `LoadCharacter` 6, counted from PostgreSQL's statement log for Cowboy Bebop, One Piece, 20 of its episodes, Spike and Luffy. Saving no longer needs a merge, see [[#Who writes an AI-only field]].
- **One retry owner (with a narrow `429`-only transport exception).** The OpenAI SDK's own retries stay off (`max_retries=0`) with `httpx2.Timeout(120.0, connect=10.0)` (required by OpenAI SDK 3.66+, which rejects legacy `httpx.Timeout`), so 5xx errors, network errors, disconnects, and timeouts remain strictly owned by Temporal. To avoid repeating a 7-request attempt on a brief hosted rate-limit burst, the `httpx2.AsyncClient` is wrapped in Pydantic AI's built-in **`AsyncHTTPX2TenacityTransport`** with all four parts configured explicitly:
  1. `validate_response` raising `httpx2.HTTPStatusError` on **HTTP `429` only** (every other status passes unchanged to the OpenAI SDK, preserving `ModelHTTPError(404)` and response checks),
  2. `retry=retry_if_exception_type(httpx2.HTTPStatusError)` and `reraise=True` (so network errors and timeouts are never retried by tenacity),
  3. `wait=wait_retry_after(max_wait=30, fallback_strategy=wait_exponential(multiplier=10, min=10, max=30))` (waiting `10 s` then `20 s` without `Retry-After` so a per-minute `400 RPM` window has time to refill), and
  4. `stop=stop_after_attempt(3)` — counting every wait in `agent_model_rate_limit_retries_total`.
  If all 3 attempts receive `429`, the transport re-raises `httpx2.HTTPStatusError` (reported by the SDK as a connection error), which Temporal retries normally.
- **Saving writes the visible fields.** A run saves its text with the PostgreSQL Service, which writes the visible fields in the same transaction; no refresh runs for it. (ECHO-162)
- **Review needs no waiting workflow.** A run that sends output to the approval queue ends there. The reviewer's decision applies itself through `DecideApproval`, which writes the visible field. (P-ECHO-15)

### The attempt activities

- **Agents are built once per worker.** The agent branch registry builds each writer and judge agent from its spec when the worker starts, and the attempt activities use them. The workflows never import Pydantic AI.
- **The conversation crosses via Redis reference keys.** `run_writer_attempt` serializes messages with Pydantic AI's `ModelMessagesTypeAdapter`, stores them and `cited_page_texts` in Redis DB 2 (24 h TTL), and returns only compact key references; workflows pass typed activity references or explicit `result_type=...` to `workflow.execute_activity` so `pydantic_data_converter` deserializes results into Pydantic models rather than plain `dict` (ECHO-156).
- **Each activity heartbeats.** A background task heartbeats every 20 seconds while the agent runs, as the Rust activities do, with a heartbeat timeout of 60 seconds, so a dead worker is noticed quickly and a cancellation reaches the model request in flight. The start-to-close timeout is only a ceiling—initial dev values **5 minutes** for `run_writer_attempt` (measured 24.7–47.5 s solo) and **2 minutes** for `run_judge` (measured 4.0–14.7 s solo), tunable for production models.
- **A budget or a context limit ends the attempt as a refusal**, not an error: activities catch Pydantic AI's typed `UsageLimitExceeded`, `ModelContextWindowExceededError`, and `UnexpectedModelBehavior` cleanly as refusals, and only broken inputs are non-retryable, see [[#Timeouts and retries]].

### What Temporal offers

What Temporal offers for this kind of work, from its [Durable AI](https://docs.temporal.io/ai) documentation:

- integrations with agent frameworks, Pydantic AI among them, not used here, see [[#Why one activity per attempt]];
- `temporalio-mcp`, which runs MCP calls from workflow code as activities, not needed since no MCP server is used;
- external payload storage for large inputs and outputs, not needed while a conversation stays below the payload limit;
- Schedules, not needed by the Agent Service: the Update Service's daily sweep drives airing retries and the 7-day finale buffer, search health probes run on demand inside the `agent-search` activity when a search returns empty, and the feel pass is run by hand until its review policy moves past review all;
- an AI cookbook, including a guardrail recipe that lays fixed code rules over an LLM verdict, as the code checks and the judge do here.

## Operations

### Timeouts and retries

Starting values, tuned once real runs are measured, in the form the Update Service uses:

| Activity | Start-to-close | Heartbeat | Retries |
|---|---|---|---|
| `save_ai_field_outcomes`, `list_entities_for_agent_fill`, `count_open_agent_runs`, `check_queue_failure_rates` | 30 seconds | — | Exponential backoff, at most 5 attempts |
| `start_agent_branch_runs` | 1 minute, as `start_entity_workflows` | — | Exponential backoff, at most 5 attempts |
| `prepare_agent_branch_run` | 1 minute; its slowest reads measured about 2 seconds, on One Piece | — | Exponential backoff, at most 5 attempts |
| `run_writer_attempt`, `run_judge` | Initial dev ceilings: **5 minutes** (writer, measured 24.7–47.5 s solo) / **2 minutes** (judge, measured 4.0–14.7 s solo); tunable for production | 1 minute, beating every 20 seconds | Exponential backoff to at most 5 minutes apart, 20 attempts, so a vLLM restart or transient hosted-API outage of up to about an hour does not fail queued runs; `expected_response_model_name` mismatch, `"will be redirected to"` in `x-warning`, or model-host `ModelHTTPError(404)` is `non_retryable=True` |
| A search on `agent-search` | 30 seconds (leaves room for on-demand cache-bypassing canary probes on empty results), within a schedule-to-close of 90 seconds (tunable starting value — leaves headroom for ~40 s of queue wait at 20 slots × 1 search / 2 s plus execution) | — | 2 to 3 attempts for transport errors; quorum failure raises `non_retryable=True` |

- **A budget or a context limit is an outcome, not a failure.** `UsageLimitExceeded`, `ModelContextWindowExceededError`, or `UnexpectedModelBehavior` (exhausted code-check retries) in a writer attempt or judge run is caught inside the activity and returned as a refusal: the fields that passed are saved, and the rest go to review as refused, as [[#How a Text Is Written]] describes.
- **Non-retryable failures:** broken inputs (the gRPC statuses `INVALID_ARGUMENT`, `NOT_FOUND`, `FAILED_PRECONDITION`, `PERMISSION_DENIED`, `UNIMPLEMENTED`, `RESOURCE_EXHAUSTED`, and an agent branch spec that does not load), search quorum failures (`agent-search`), `expected_response_model_name` mismatch or `"will be redirected to"` in `x-warning` (`agent-model`), and model-host `ModelHTTPError` with status **`404`** (retired model; never `read_page` 404s).
- **A search's 90-second schedule-to-close limit** bounds how long a writer attempt holds a slot of `agent-model` while the search queue is backed up (tuned alongside `agent-model` slots and search pace after the January search benchmark).

### Traces and LLM flow inspection

- **Production stays on Tempo + Loki with prompt/response bodies omitted.** Pydantic AI's OpenTelemetry instrumentation runs with **`include_content=False`** and **`include_model_request_parameters=False`** in production, leaving Tempo's 2,048-byte attribute default untouched and avoiding storing full prompts or model completions in production traces. Forensic traceability comes from the database version columns (`model_name`, `prompt_version`, nullable `judge_model_name`/`judge_prompt_version`), `written_at`, and the preserved provider request ID on trace spans. Monitor `tempo_distributor_attributes_truncated_total` to catch unexpected attribute growth.
- **Local dev and pre-prod inspection.** Local development runs with `include_content=True`, and checkpoint evaluation datasets keep full conversations for offline replay. Self-hosted Langfuse v3 is rejected due to its baseline footprint (9 vCPU / 21.5 GiB RAM before blob storage). When a visual LLM flow viewer is helpful in local dev or pre-production, run **Arize Phoenix** (**ELv2, free to self-host**, single `latest-nonroot` OTLP container backed by SQLite) against the same OTLP spans — never deployed in production.

### Alerts

A rule group `echora.agent_service` in `prometheus-alert-rules.yaml`. The Python worker exports the same Temporal metrics as the Rust one, `temporal_activity_execution_failed`, `temporal_activity_task_received` and `temporal_activity_schedule_to_start_latency` among them, each labelled with its `task_queue`, and both workers report `service_name="temporal-core-sdk"`, so every rule selects its queues by `task_queue`: measured with a Python worker on the dev server.

1. **Workflow task failures** on `task_queue=~"agent-.*"`.
2. **Activity failure rate** above 25% on each agent queue (the same threshold the Update Service's rule uses, and the same signal that pauses `FillBlankFieldsWorkflow` for both `agent-search` and `agent-model`).
3. **A stalled GPU (self-hosted vLLM runs).** vLLM reports running requests but has generated no tokens for 10 minutes. A long wait in `agent-model`'s queue is not alerted on, since a bulk fill keeps runs waiting for hours by design.
4. **Blocked searches.** `agent-search`'s failure rate is high, which is how CAPTCHAs, 429s, and quorum failures from the engines show.
5. **vLLM under pressure (self-hosted vLLM runs).** `vllm:num_requests_waiting` above the slots `agent-model` has beyond vLLM's own concurrency, or sustained preemptions, or the GPU cache above 95%. Self-hosted vLLM servers are Prometheus scrape targets, so `EchoraServiceDown` covers them during bulk fills.
6. **Output quality, deprecation & telemetry health.** The share of refused fields above the rate of the first runs (from the alerts-only `(output_kind, outcome)` counter emitted in `save_ai_field_outcomes` — Stage 3A's 2% gate always reads exact counts from `ListEntityFieldStates`), any `x-warning` header from a hosted model API, spikes in `agent_model_rate_limit_retries_total`, every block by `PromptInjectionDefender` (for information), and `tempo_distributor_attributes_truncated_total` rising unexpectedly.

### Capacity

Measured on the development GPU (8 GB) with vLLM 0.35.0 and Qwen3.5-4B at 4 bits, replaying conversations shaped like the plan's, with real English text in place of pages:

| Run | Requests | Conversation grows to | Best rate, 4 at once |
|---|---|---|---|
| Writer attempt for a work | 7 | 11,600 tokens | 310 an hour |
| Writer attempt for an episode | 4 | 7,100 tokens | 766 an hour |
| Judge run | 1 | 11,400 tokens | 757 an hour |

- **4 at once is the best.** At 8 at once the work rate falls to 183 an hour with a 1 GiB cache, and to 223 with 3 GiB, where only 15 requests were preempted in the whole run, so the GPU's compute, not its cache, is the limit. The development service runs 4 at once with 1 GiB.
- **Prefix caching works on these conversations.** 47% of prompt tokens were served from the cache.
- **The catalogue.** About 38,000 works, 480,000 episodes and up to 357,000 characters. The characters are estimated from MAL: 213 sampled works list 14.1 characters on average (median 9), and 144 sampled characters appear in 3.8 works on average (median 1), so sequels and prequels share about a third of them. It is an upper bound, since the sample could not tell a work with no characters from a failed fetch.
- **A full fill on the development GPU would take about 149 days**, at 1.5 writer attempts and 1.5 judge runs per entity: 11 for works, 79 for episodes and 59 for characters. Development fills a sample only.
- **In production, searches and review hours set the pace.** Works alone (~38,684) make about 77,000 searches (1 to 4.5 days) and ~456,000 model requests (~19 hours at OVHcloud AI Endpoints' `400 RPM`). A full episode + character fill would be ~843,000 additional runs (~96% of total volume, ~920,000 searches across all entities), so launch waits only for works; post-launch episodes and characters skip ~20,505 single-episode works and start with newly airing episodes, popular-first lists, and on-open fills when due, running a broader fill only if a post-launch random sample (`~100` each) shows sufficient source coverage and worthwhile cost. See [[#First fill]].

---

## Changes to the Current Code

### Rust

The Update Service already starts a `WriteSynopsisWorkflow` by name, behind a check of whether the provider synopses changed, but on its own `update-service` queue: `build_start_options` names that queue for every start, and no worker polls `agent-service` today. That check is never true today, since the merge does not compare the hash yet. (ECHO-165)

| Today | Becomes |
|---|---|
| `WriteSynopsisWorkflow`, `SynopsisWorkflowInput`, `build_write_synopsis_workflow_id` (`synopsis-anime-<id>`) in `temporal_workflows` | One typed stub, `RunAgentBranchWorkflow`, with its input (entity type, entity ID, trigger, priority, `from_fill_pass`, `ignore_due_wait`) and `agent-<entity_type>-<id>`, started on the `agent-service` queue (with `from_fill_pass = false`, `ignore_due_wait = false`), with a test that its start options name that queue (ECHO-165) |
| `SynopsisDispatchState`, `synopsis_anime_id`, `synopsis_workflow_started` in the refresh workflow | The same state, renamed for the agent run (ECHO-165) |
| A start from the work's refresh only | The episode and character refreshes start the run for their entity too (ECHO-165) |
| `has_changed_synopses` from the merge, and `provider_synopses_hash` in `MergeAnimeResponse` | Removed. Every refresh cycle except a remerge starts the run once its pages are settled, and the run decides what is due (ECHO-165) |
| `docker/temporal/dynamic_config.yaml` pins only the provider queues, and `temporal_dynamic_config_pins_every_provider_queue_to_single_partition` in `update_service`'s tests expects exactly those | `agent-service`, `agent-model` and `agent-search` are pinned too, the test expects them, and the file's comment no longer says the agent queue keeps the default (ECHO-165) |
| `docker-compose.dev.yml` runs `temporalio/temporal:1.10.1`, with Server 1.32.2 | `1.10.2`, with Server 1.32.3 and its security fixes; standalone activities need Server 1.32 or later and the Python SDK 1.33 or later, and the Agent Service starts on the latest SDK, 1.37.0 when measured |
| `RefreshTrigger=Keyword` is the only search attribute the dev server and the deployment register | `AgentBranch=Keyword` is registered beside it (ECHO-165) |
| ~~`GeneratedText` (`field_path`, `text`) in `MergeAnimeRequest.generated_texts`, always empty~~ | ~~Removed, since the merge no longer writes AI-only fields; `MergeAnimeRequest` is never stored, so its later fields are renumbered to close the gap. CI's `buf breaking` covers only the stored `anime.proto`, `merge.proto` and `events.proto`, and passes with `GeneratedText` removed and `StringList` added, run with buf 1.50.0 as CI runs it (ECHO-161)~~ |
| ~~`SaveAnime`, `SaveEpisode` and `SaveCharacter` write every column of the merged record, `synopsis` included (`anime.rs`), and `LoadAnime`, `LoadEpisode` and `LoadCharacter` read every correction row (`anime.rs`, `episode.rs`, `character.rs`)~~ | ~~The saves leave the AI-only columns alone and never delete or sync `anime_atmosphere` or `anime_mood`, and the loads leave corrections of AI-only fields out, so such a correction never reaches the merge or `merged_record_hash`. See [[#Who writes an AI-only field]] (ECHO-161)~~ |
| ~~`character_spoiler` (a map of provider spoilers, the prose `description` spoiler included) in `postgres_db`, read and written by `postgres_service`~~ | ~~The map stays for structured spoiler facts, renamed `spoiler_attributes` in the models and `character_spoiler_attribute` in PostgreSQL, without the `description` entry. In `anime.proto`, field 18 keeps the `map<string, string>` under its new name, and the text `spoilers` is added after it, numbered without gaps once the removals below are made. Renaming the map renames its generated entry type (`SpoilersEntry` to `SpoilerAttributesEntry`), so CI's `buf breaking` fails on that field even though wire bytes are unchanged and the PR skips it once, as ECHO-157 and ECHO-133 did. The `CREATE TABLE` migrations are edited in place to rename the table and add `character.spoilers`, and development databases are reset, since nothing is in production. A text `spoilers` column on characters, works and episodes, with `plot` on works and the `atmosphere` and `mood` feel terms and link tables (ECHO-159)~~ |
| ~~`Anime.background`, MAL's Background section: in the model, `anime.proto` field 1, `anime.background`, the MAL crawler, model and mapper, the merge's list of single-source fields and the proto mapper~~ | ~~Removed, since it is provider prose Echora would show as written, and the search's `story_vector` no longer includes it. Nothing is in production, so the message's later fields are renumbered from 1 without gaps, as [[event_schema_specification\|Event Schema Specification]] sets for every message before production; CI's `buf breaking` on `anime.proto` fails on that renumbering, so the PR skips it once, as ECHO-133's did, and development databases are reset (ECHO-157)~~ |
| ~~`Episode.description`: in the model, `anime.proto` field 3, `episode.description` and the episode merge's copy loop, written by no mapper since Kitsu's episode description goes into `synopsis`~~ | ~~Removed, and `Episode`'s later fields renumbered without gaps, in the same PR as `background` (ECHO-157)~~ |
| ~~`field_path` in the three correction tables, `FieldCorrection` in `merge.proto`, and the Rust correction types and queries~~ | ~~Renamed `field_name`, one word for one idea across corrections, AI values, drafts and attempts. A list of them is `field_names`. A nested field keeps its dotted name, such as `broadcast.jp_time`. The three `CREATE TABLE` migrations are edited in place and development databases are reset. `FieldCorrection` keeps field number 1, so `buf breaking`, which checks the wire format, passes (ECHO-158)~~ |
| ~~No AI value tables~~ | ~~The AI value, source, draft and attempt tables per entity (ECHO-160), the feel tables (`feel_type`, `anime_feel_proposal`, `feel_proposed_term_review`) (ECHO-159), and the approval kinds `ai_draft`, `proposed_atmosphere` and `proposed_mood` (ECHO-160)~~. Before `ECHO-162` writes its first value, edit the three `CREATE TABLE` migrations in place to add **18 new columns total** (15 shared + 3 anime-only): nullable paired `judge_model_name` and `judge_prompt_version` on all three `*_field_ai_value` tables, `is_refused` (no `DEFAULT`) on all three `*_field_ai_draft` tables, writer `model_name` and `prompt_version` on all three `*_field_ai_value_attempt` tables, plus anime-only `anime_status_at_write` and `last_aired_episode_number_at_write` (no `DEFAULT`) on `anime_field_ai_value` and `last_aired_episode_number_at_attempt` (no `DEFAULT`) on `anime_field_ai_value_attempt` |
| No AI value or approval methods in `PostgresService` | The run's `ListEntityFieldStates` (batched 1–500 IDs, including anime-only `last_aired_episode_number`, `is_approved_value`, `ai_value_id`, anime-only `anime_status_at_write` and `last_aired_episode_number_at_write`, value writer + optional judge versions, `open_ai_draft_is_refused`, anime-only `last_aired_episode_number_at_attempt`, attempt writer versions, `latest_rejection_decided_at`), `ListEntityPageResponses`, `ListCharacterWorks`, `ListFeelTerms`, `SaveAiFieldOutcomes` (including `is_refused` on `AiDraft`, optional judge pair, anime-only status/episode fields, compare-and-swap `allow_replace`/`expected_ai_value_id`, `source_urls`, deleting older waiting feel proposals on feel rewrites, and automatic empty pre-list feel saves) and `ListEntitiesForAgentFill` (blank-field paging, ECHO-162); `ClearAiFieldValues` (designed now, built when first needed); and the feel pass's `ListFeelProposals`, `AssignFeelTerms`, `CreateFeelTermReviews` and `AddFeelTerms` (ECHO-163), see [[#PostgreSQL Service methods]]. Saving a value, and `DecideApproval` (ECHO-167, checking `expected_ai_value_id` on replacement drafts, deleting older waiting feel proposals on feel rewrites, and copying snapshot metadata fields), delete the field's attempt row in the same transaction |
| `LoadSeedReleaseWorkflow` waits until fewer than 500 of its refreshes are open | It also counts the open `RunAgentBranchWorkflow`s with `RefreshTrigger = 'seed'`, as [[#First fill]] sets out; see [[ingestion_pipeline\|Ingestion Pipeline]] (~~ECHO-120~~) |
| `postgres_integration_architecture_decision.md`'s table of the methods each caller may use names no Agent Service | The Agent Service (ECHO-162) and the feel pass (ECHO-163) get rows for their methods |
| ~~`UpdateServiceWorkflowTaskFailures` and `UpdateServiceActivityHighFailureRate` in `prometheus-alert-rules.yaml` sum every worker's Temporal metrics, so the Agent Service's failures would fire them~~ | ~~Both select `task_queue=~"update-service\|episode-tracking\|provider-.*"` (ECHO-166, ECHO-118)~~, and the `echora.agent_service` group is added, see [[#Alerts]]; Prometheus scrapes self-hosted vLLM servers during bulk fills |

The rest of the Update Service stays as it is.

### Python

- **`libs/agent_orchestration/`** (ECHO-172), **`libs/agent_workflows/`** (ECHO-173) and **`apps/agent_service/`** (ECHO-174), laid out as in [[#Code layout]].
- ~~**The merges stop writing AI-only fields** (ECHO-161). `anime_merge.py`'s `_latest_generated_synopsis` is removed, and the work's, episode's and character's merges leave `synopsis`, `plot`, `setting`, `spoilers`, the feel terms and a character's `description` empty, since only the AI save, approvals and the feel pass write them. An episode's `synopsis` and a character's `description` no longer hold provider prose. The correction code already ignores list values, reproduced on the dev stack, so no list correction is ever applied by a merge.~~ `compute_provider_synopses_hash` leaves with `has_changed_synopses` (ECHO-165).
- ~~**`spoilers` on every entity** (ECHO-159; `background` and `description` leave in ECHO-157). The canonical models and `anime.proto` gain a text `spoilers` on works and episodes, and characters gain one too, beside their map of spoiler facts, renamed `spoiler_attributes`. The MAL character mapper stops putting its prose `description` spoiler into the map~~, and that text moves into `ReadProviderTexts` with the other provider texts (ECHO-164). ~~The character merge and the field corrections follow the rename. `background` leaves the work's model, the MAL crawler, model and mapper and the merge, and `description` leaves the episode's model and merge.~~
- **`scripts/group_feel_proposals.py`** (ECHO-175), the feel pass, embeds with `libs/vector_processing` and groups with SciPy, which the scripts declare as a dependency. It is already installed through `sentence-transformers`, so the locked version does not change, and the Vector Service and the Agent Service gain no maths dependency.
- ~~**The Enrichment Service's and the Vector Service's stubs move to `libs/common`**, as `libs/common/src/enrichment_proto/` and `libs/common/src/vector_proto/`, beside `postgres_proto`, `shared_proto` and `events_proto`. Each set is generated once and every server and caller imports it from there, so the agent libraries call the Enrichment Service, and later the Vector Service for natural-language search, without importing from an app. Two libraries already import from an app today, `libs/enrichment` for `enrichment_proto` and `libs/observability`'s tests for `vector_proto`, and the move fixes both.~~ (ECHO-168)
  - ~~**No import statement changes**, since the module names stay the same and `libs/common/src` is already a source root for Pants and ty.~~
  - ~~**What changes:** the two output paths in `scripts/generate-proto.py`, regenerated; the two stub `BUILD` files move with the stubs, and `vector_proto`'s gains `**/*.pyi`, as `postgres_proto`'s has; and the dependency addresses in `scripts/BUILD`, `apps/vector_service/src/vector_service/BUILD` and `apps/enrichment_service/src/enrichment_service/BUILD`.~~
- **Docker & Kubernetes** (ECHO-171). Local development gets `vllm` (serving `writer` and `judge` on the dev GPU) and `searxng` in `docker-compose.dev.yml`, see [[#Models and Serving]]. Production runs on OVHcloud MKS Kubernetes using **OVHcloud AI Endpoints** and no permanent production GPU, so `vllm` is not added to a production Compose file.
- **Review answer suggestions save through the PostgreSQL Service** (ECHO-169). An async `PairJudgmentStore` over the `grpc.aio` PostgreSQL Service client replaces `JsonlPairJudgmentStore` and its tests. `build_request_fingerprint` hashes only the pair state, and the reuse check compares `question_version` and `request_fingerprint` separately. `JudgeOpenCasesResponse` (and `JudgingSummary`) lose `input_token_count`. `AgentConfig.agent_data_dir`, `AGENT_DATA_DIR`, and the `data/agent` volume leave the config and both Compose files, replaced by `POSTGRES_SERVICE_HOST` / `POSTGRES_SERVICE_PORT` wiring for `agent-service`. See [[#Review Answer Suggestions]].
- **Branch-agnostic rollout controls in `AgentConfig`**: per-branch mode (`off | fill_only | on`) and `AgentConfig.disabled_output_kinds: frozenset[OutputKind]` (rejecting unknown kinds and `feel_terms`), read only in activities (`prepare_agent_branch_run`, `list_entities_for_agent_fill`, `save_ai_field_outcomes`), see [[#Adding a field or an agent branch]].

### Where a value goes

```
accepted, review policy says save directly
  save the AI value (writer pair, optional judge pair, and anime-only
    anime_status_at_write and last_aired_episode_number_at_write from prepare;
    compare-and-swap expected_ai_value_id if replacing)
    with the new run's cited source URLs, and delete the field's attempt row
  write anime.synopsis and the rest, unless a correction holds the field,
    raise the version and write anime.updated to the outbox, in the same transaction

empty pre-list atmosphere or mood (feel list is empty)
  always saved directly regardless of AGENT_REVIEW_PERCENT:
    store proposed terms in anime_feel_proposal, write no anime_field_ai_value row,
    and keep the attempt row so the work refills once the initial list is approved

accepted, review policy says review; or refused
  upsert the attempt row (anime_status_at_attempt, writer model_name and prompt_version,
    and anime-only last_aired_episode_number_at_attempt; coexists with
    existing visible AI value during a failed/pending rewrite)
  create one ai_draft approval item per field, holding the draft (every draft,
    when refused), snapshot metadata (optional judge pair, anime-only status/episode),
    optional expected_ai_value_id, atmosphere's and mood's proposed terms,
    the judge's verdicts and cited source URLs, and its *_field_ai_draft row
  the run ends
  the reviewer's decision goes through DecideApproval, which checks expected_ai_value_id
    if replacing, copies the snapshot metadata, deletes the attempt row, and writes
    the visible field (P-ECHO-15)
  approved atmosphere or mood: its proposed terms are stored in anime_feel_proposal, and
    the next feel pass matches them in its step 1; rejected: they are dropped

nothing convincing to write (searches succeeded)
  upsert the attempt row only (coexisting with existing AI value on a failed rewrite);
    the field follows its blank or rewrite retry rule

field left blank because of a search failure
  save any passing fields normally, omit attempt rows for search-failed blank fields,
    and finish the run cleanly (the failed search activity already incremented
    agent-search's failure rate)
```

---

## Review Answer Suggestions

> **Linear:** ECHO-137 (methods and questions), ECHO-169 (storage)

Seed cleaning sends the page groupings its rules cannot settle to review. To help the reviewer, the Agent Service asks [Jev](https://docs.typesafe.ai/go/models.md), TypeSafe's System One model, about each pair of pages in an open review case, and suggests a place for each open page from the answers. (ECHO-137)

Jev answers typed questions with calibrated probabilities. It is a hosted model, not a reasoning agent, so none of the agent branch design applies to it. There is no Temporal run, no vLLM model, no judge and no review policy. Each task is its own typed gRPC method, the `interactive_sync` row of [[#The RFC's agent branch contract]]. Jev makes the judgments, and code makes the decision, as TypeSafe's [how to build](https://docs.typesafe.ai/go/how-to-build.md) page recommends.

### The methods

| Method | Called by | Does |
|---|---|---|
| `JudgeOpenCases` | The Enrichment Service's seed-cleaning run, once cleaning has written its review cases | Asks Jev about every pair of the open cases that has no current answer, saves the answers, and returns how many pairs were judged and how many failed |
| `SuggestPageAnswers` | The review page, when a reviewer opens a case | Reads the stored answers of the case's pairs, runs the decision table in code, and returns a place for each open page it is sure of. It makes no AI call |

- **The caller sends the synopses.** Seed cleaning judges pages before they are stored in PostgreSQL, so `JudgeOpenCasesRequest` carries the open cases and the synopsis of each paired page. The runner reads only the pages it pairs, AniDB from the cache only, and a placeholder synopsis counts as none. The request is sent with gzip and allows 64 MiB, as the other large clients do.
- **A failed call is an error, never a "no".** A missing `TYPESAFE_API_KEY` fails `JudgeOpenCases` with `FAILED_PRECONDITION`, and TypeSafe's authentication and permission errors fail it with `UNAUTHENTICATED` and `PERMISSION_DENIED`. An error from the PostgreSQL Service fails the call with the status it returned. The seed-cleaning run logs the failure and finishes, and its cases are reviewed without suggestions.
- **A failed pair is never saved.** A pair whose Jev request fails is counted as failed and left unsaved, so it is never read as an answer and is asked again on the next run.
- **A failed suggestion call hides suggestions only.** When `SuggestPageAnswers` fails, the review page logs it and shows the case without suggestions.
- **No token count or price is kept.** The response holds the judged and failed counts only.

### The questions

Each pair of pages is one Jev request with four Noul questions over the same state, so the state is read once:

- `is_same_franchise`
- `is_same_work`
- `is_first_work_part_of_second_work`
- `is_second_work_part_of_first_work`

The state holds what a person would compare. That is each page's site, titles, type, season, air dates, episode count and the synopsis the caller sent, beside the comparisons code already made of their types, episode counts, years, start dates and air spans. The question wording lives in one module, `libs/match_suggestions/src/match_suggestions/pair_questions.py`, with the Jev model's name.

- **`question_version`** is a hash of the question wording and the Jev model. Changing either makes every stored answer stale.
- **`request_fingerprint`** is a hash of the state sent about the pair. A page whose details changed makes its pairs' answers stale. The fingerprint holds only the state, so the two hashes record independent facts. (ECHO-169)

The client is the TypeSafe SDK's `AsyncTypeSafeClient`, with its `response_model` for the typed answers, its `RetryPolicy` for retries and its typed errors. The pairs of one call run in an `asyncio.TaskGroup`, so an authentication error cancels the requests still running.

### The decision table

`SuggestPageAnswers` reads only answers of the current `question_version`. Each Noul above 0.7 reads as yes, below 0.3 as no, and between them as unsettled, the starting thresholds TypeSafe recommends. A page gets a suggested place only when every answer the place depends on is settled. A page with an unsettled answer gets no suggestion and stays for the reviewer. A suggestion's score is its least sure answer, from 0.7 to 1. Suggested places must pass `check_group_answer_placements` of `libs/work_matching`, apart from the rule that every page is placed, since suggestions are partial by design.

### A run

1. The reviewer starts a run on the review page, which calls `EnrichmentService/StartSeedCleaning`.
2. The Enrichment Service fetches the seed's pages and their linked pages into `data/seed_cleaning/provider_pages.jsonl`.
3. Seed cleaning places what the rules settle and writes the rest as review cases to `data/seed_cleaning/review.jsonl`.
4. The runner keeps the open cases with at least two pages that can be placed and a page still open, reads the synopses of those cases' pages, and calls `JudgeOpenCases`.
5. The Agent Service builds each pair's state and fingerprint, lists the stored answers of those pairs with `ListPagePairJudgments`, and leaves out every pair whose stored `question_version` and `request_fingerprint` both match.
6. It asks Jev about the rest, at most `max_concurrent_requests` pairs at once, and saves each answer as it arrives with `SavePagePairJudgments`, so an interrupted run keeps what it judged.
7. A reviewer opens a case. The review page calls `SuggestPageAnswers`, shows each suggested place beside the rules' own answer, and saves the reviewer's answer to `review.jsonl`.

The next run asks Jev only about new pairs and pairs whose state or questions changed.

### Storage

The answers are kept in PostgreSQL and read and written through the PostgreSQL Service, so the Agent Service keeps no file and no volume. Seed cleaning's own files stay in `data/seed_cleaning/`, owned by that temporary tool. (ECHO-169)

```sql
-- Jev's current answer about two provider pages of works, the smaller page key first. Keyed on
-- page keys with no foreign key to provider_page, since seed cleaning judges pages before they
-- are stored. (ECHO-169)
CREATE TABLE page_pair_judgment (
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

- **One row per pair.** A pair has one current answer, and a new answer replaces it.
- **Page keys split into columns**, as `confirmed_franchise_link` stores its pairs. Every judged page describes a work, so the entity type is left out.
- **The pair order uses byte order.** Python sorts page keys by code point, and the database's default collation orders `anime_planet` differently, so the check compares with `COLLATE "C"`.
- **Four probability columns.** The questions are a fixed set for a `question_version`, as `ScoreCalculations` is for its three columns, so each is a typed, checked column. A change to the questions changes the columns in the same PR.
- **No extra index.** The primary key serves both reads.
- **Rows of an older `question_version` stay** until a cleanup is needed. They are never read for suggestions.

| Method | Does |
|---|---|
| `SavePagePairJudgments` | Saves a batch of answers in one statement. A pair's row is replaced only when its `question_version` or `request_fingerprint` differs, so a retried save or two replicas saving one pair write it once |
| `ListPagePairJudgments` | Returns the stored rows of the pairs asked for, by their page keys |

```sql
INSERT INTO page_pair_judgment (...) SELECT ... FROM unnest(...)
ON CONFLICT (first_page_provider, first_page_address, second_page_provider, second_page_address)
DO UPDATE SET question_version = EXCLUDED.question_version,
              request_fingerprint = EXCLUDED.request_fingerprint,
              is_same_franchise = EXCLUDED.is_same_franchise,
              is_same_work = EXCLUDED.is_same_work,
              is_first_work_part_of_second_work = EXCLUDED.is_first_work_part_of_second_work,
              is_second_work_part_of_first_work = EXCLUDED.is_second_work_part_of_first_work,
              judged_at = EXCLUDED.judged_at
WHERE (page_pair_judgment.question_version, page_pair_judgment.request_fingerprint)
      IS DISTINCT FROM (EXCLUDED.question_version, EXCLUDED.request_fingerprint);
```

In the Agent Service, a `PairJudgmentStore` over the PostgreSQL Service client is the only store. `AGENT_DATA_DIR` and the `data/agent` volume are not part of either Compose file. (ECHO-169)

### In production

- **Stateless.** The Agent Service keeps nothing between calls, so it runs as several replicas and rolls out without a volume.
- **The API key stays in the Agent Service.** Only it reads `TYPESAFE_API_KEY`, and no other service calls TypeSafe.
- **Jev's rate limit is per key, not per replica.** Each replica's `max_concurrent_requests` is set so that all replicas together stay within the account's limit, and the SDK's retry handles a rate-limit answer that still comes.

---

## Natural-Language Search

Natural-language search answers a user while they wait, so it never runs on Temporal and never calls a judge on the request path. The backend calls the Agent Service over gRPC. See [[frontend_plan|Frontend & Backend Discovery Plan]].

All natural-language search goes through one gRPC method, `Discover`, because one question can ask for works, characters and episodes together. `scope` is a typed enum (`ALL`, `ANIME`, `CHARACTER`, `EPISODE`) that narrows the kinds of result, and the server alone chooses the prompt for it, so a caller can never name or send one. (ECHO-258)

- **`spoilers` is never searched by default.** See [[#Spoilers]].
- **Search embeds only the merged record.** While a synopsis or description is still blank, the entity is embedded from its other fields, with no provider text in its place. Once the AI value is saved, the entity's `.updated` event brings a new embed that includes it. (ECHO-115)
- **Checks on the request path are code only.** The filters the model produces are validated against the Qdrant payload schema, mood and atmosphere values must be feel terms, and every work an answer names must be among the search results.
- **The judge runs offline.** It grades a fixed set of test queries before a prompt or model change ships, and a sample of live queries afterwards, with Pydantic Evals' online evaluation.
- **A rule-based parser comes first**, behind the same interpreted-query contract, and the model replaces it later without any change to the frontend or GraphQL.

---

## Still Open

- **Pre-Checkpoint 1 host compatibility smoke test, spend ceiling & post-launch episode/character source-coverage sample.** Before Checkpoint 1, run the small smoke test (`tool_choice: required`, hard fail if thinking cannot be disabled [verified via output tokens] or required schema shape / allowed `enum` terms are unenforced [measure `maxItems`/`maxLength` separately]; measure JSON schema key order [any rename touches only Pydantic output-model property names, never DB field names]; record returned `model` string; probe one `429` for `Retry-After`) on **OVHcloud AI Endpoints** (`qwen3.6-35b-a3b`) first, falling back to another EU hosted open-weight API passing the same test or a temporary rented **OVHcloud** GPU on vLLM. Checkpoint 1 measures real works token cost and sets the works-fill spend ceiling (monitored in real time via `gen_ai.client.token.usage` in Grafana across 3–4 cursor-chunked Stage 3B passes) and replaces the `~35–40 s/item` (`~60–70 h`) review-time planning estimate with measured medians. After launch, once the `episode` and `character` branches are built (skipping single-episode works and reading the work's `episode_count` there; what a skipped single-episode work's episode page shows is decided when standalone episode pages are designed), run a random ~100-episode and ~100-character non-popular sample to measure real source yield and cost before deciding whether to go beyond newly airing + popular-first + on-open fills (or evaluate a temporary rented GPU / per-branch override). Also confirm `httpx2` retains `event_hooks` for the `x-warning` hook at build time.
- ~~**First spike**, a short throwaway run, in steps, each finished before the next starts. (ECHO-156)~~ Completed on the dev stack (vLLM 0.35.0, Temporal 1.10.2, SearXNG 2026.12.6, Pydantic AI 2.80.0): chose self-hosted SearXNG + `WebFetchLocalTool` + 8,000-char chunks + no zendriver initially, verified continuing `message_history` with web tools off and strict `xgrammar` (with explicit Qwen `InlineDefsJsonSchemaTransformer` profile), chose Redis-by-reference for run payloads (~10× smaller Temporal history), and set initial dev timeouts, worker slots, and budgets. All numeric limits are initial dev baselines and will be re-tuned once production models and network IP are live.
- **January production-network search benchmark & Wikidata check.** Re-measure SearXNG's sustainable searches/day and per-engine recall, success, and suspension counts from the production network (baseline pool: `bing`, `yahoo`, `duckduckgo`, `wikipedia`, `wikidata`, plus bonus `google` outside quorum; dev residential IP held 90 queries at 1 search / 2 s, but datacenter IPs block faster). At Checkpoint 1, also check how many Wikidata-linked works already carry an English Wikipedia link in `external_sources` before considering a Wikidata pre-lookup.
- **Post-seed airing-work episode check.** After the seed load, measure airing works with zero dated/confirmed episodes to sanity-check `last_aired_episode_number` for the `Started airing` and `Every 25 episodes` rewrite rules.
- **20-work episode shared-source spike.** Measure per work the share of sibling episodes whose actually cited page is shared (plus search and `read_page` counts) under the independent per-episode search baseline before deciding whether to adopt a work-level shared pre-search.
- **The judge's evidence budget.** The page read cap and how many sources a field may cite on `qwen3.6-35b-a3b`; see [[#Measuring before gating]].
- **The copy threshold and `copied_wording` on translations.** From the labelled pairs (including ~20 closely translated Japanese→English positives and ~20 legitimate English syntheses of the same Japanese sources as negatives) in [[#Measuring before gating]]. (ECHO-96)
- **Production budgets and timeouts.** Tool calls, tokens, `read_page` cap, worker slots, and timeouts per agent branch (`anime.yaml`, `episode.yaml`, `character.yaml`) start from ECHO-156's dev baselines and are re-tuned on `qwen3.6-35b-a3b` runs; see [[#Measuring before gating]].
- **Browser reader (`zendriver`) for episodes/characters.** Not needed for works (16/16 covered by Wikipedia, 14/15 official sites fetched cleanly without JS); revisit only if airing episode or character runs stall on JS-only official sites.
- **The stored judgments when ECHO-169 lands.** The fingerprint change makes every stored answer stale. Either the pairs are judged again on the next run, or the stored answers are imported once with their fingerprints recomputed from the same state. (ECHO-169)
- **Where the Jev questions live.** `pair_questions.py` and the Jev call sit in `libs/match_suggestions` beside the decision table, so the review page's library also carries the TypeSafe SDK. Whether they move to a library only the Agent Service installs is decided with the uv workspace work. (ECHO-137)
- **Grouping real proposed feel terms.** Measure the time, the memory and the size of the groups on real proposals. On 3,151 provider tags one full pass took 1.5 seconds. Splitting the tags into two passes lost 365 of 608 groups, so leaving part of the proposals for the next pass has a real cost.
- **The injection check inside the worker.** Time it with several attempts running at once. Its pattern stage alone took 14 ms on an 8,000-character part of real page text, and 619 ms on hostile text of the same length, during which every attempt on the worker waits.
- **Spoilers in search.** Whether `spoilers` gets a vector of its own, which a user opts into, once the fields exist; see [[#Spoilers]].
- **External `Pydantic Evals` harness script layout & internals.** The runtime primitives are decided above; the exact script layout and CLI workflow for the decoupled external evaluation and calibration harness (outside runtime container images, e.g. under `scripts/` + `Pydantic Evals` — running binary human-alignment loops reporting published-error and over-refusal rates, NIST `300 → 600` double acceptance sampling, empirical median review-seconds tracking, and progressive human-labeled gold regression sets) remain to be detailed before Stage 1 begins.

---

---

## Pre-Launch Staged Anime AI Fill Gate & Discovery Contract

> Planned under `P-ECHO-14` (*Agent Service*). Adds to [[#Pre-launch 3-stage anime fill gate]] above. Sections and decisions numbered 1–6 are in [[backend_service|Backend Service]], except the ones in this section.

##### 5.1.2 Milestone 3: Unified `aiSearch` & Strict Intent Ownership in `AgentService` — ECHO-258, ECHO-270
- **Intent lives 100% in `AgentService` (single `AgentService.Discover(query, scope)` method):** Neither the frontend nor `crates/backend` parses natural-language intent or forces users to pick an entity tab before typing an AI query (e.g., *"dark anime like Monster, a manipulative villain, and the best confrontation episode"*). (ECHO-258, ECHO-270)
- **Single Mixed-Entity Retrieval Flow:** (ECHO-258, ECHO-270)
  1. Frontend sends `aiSearch(query, scope = ALL, filter?, first = 20)` to `crates/backend`. (ECHO-270)
  2. `crates/backend` enforces bounds + Tier 3 AI quota and forwards to **`AgentService.Discover`**. (ECHO-270)
  3. `AgentService` classifies intent, extracts structured constraints, queries `VectorService` (anime/character/episode indexes) and/or `PostgresService` Knowledge Graph (`graph_edge`), and returns a **single ranked list of mixed `(entity_type, entity_id)` hits** — which may contain only Anime, only Characters, only Episodes, or **any combination of two or all three** — plus `interpretedQuery` (editable filter chips), `signals`, `explanation`, and optional `relationshipEvidence`. (ECHO-258)
  4. `crates/backend` partitions the IDs by `entity_type`, hydrates them **in parallel** in one batch (`AnimeCardLoader`, `CharacterCardLoader`, `EpisodeCardLoader` + `GraphPath` hydrators), and returns `AiDiscoveryResponse` preserving exact rank order with union `AiDiscoveryEntity = AnimeCard | CharacterCard | EpisodeCard` (additively adding `| PersonCard` in Milestone 4). (ECHO-270)
- **Why Traditional (Non-AI) Search Stays Split per Tab (`search`, `searchCharacters`, `searchEpisodes`):** Traditional vector search has no LLM intent classifier and each entity has distinct structured filters (`AnimeSearchFilterInput` vs. `animeId` on episodes), so explicit per-tab queries remain simpler and faster. (ECHO-297, ECHO-270)


### `agent_service.proto` Contract Delta — ECHO-258, ECHO-276

- **`agent_service.proto`:** Milestone 3 adds a single unified **`Discover`** RPC (returning ranked mixed `(entity_type, entity_id)` hits covering Anime, Character, Episode, and later Person — unary initially; server-streaming variant `[Deferred]` for Milestone 3 `@defer` benchmark). (ECHO-258, ECHO-276)

### Pre-Launch Staged Anime AI Fill Gate Details — ECHO-266, ECHO-305

- **Pre-Launch Staged Anime AI Fill Gate (Before Public DNS Cutover — `C-02`, `H-06`, `M-09`, `M-10`, `M-12`, `M-13`, `M-15`, `M-16`, `M-18`, `Q-08`, `Q-13`, `Q-14`, `Q-15`):** (ECHO-305)
  - Milestone 1 launch waits for the **~38–40k anime works' AI fill** across all 6 anime fields (episodes and characters follow post-launch via newly airing + popular-first + on-open fills when due, skipping single-episode works). All runtime rollout primitives stay **100% branch-agnostic** (reusable across `anime`, `episode`, `character`, future `manga`, and prompt/model upgrades; internal external eval-harness details live in `agent_service.md`): configure each agent branch with a mode (**`off` | `fill_only` | `on`**) and add **`AgentConfig.disabled_output_kinds: frozenset[OutputKind]`** (`M-16`, `M-18`, validated at worker start rejecting unknown kinds and `feel_terms`, read **only in activities** for Temporal replay determinism — never in workflow code; changes take effect on worker restart; if every field of a branch is disabled, `list_entities_for_agent_fill` ends without calling `ListEntitiesForAgentFill` and `prepare_agent_branch_run` returns nothing; to re-enable a deferred `OutputKind` post-launch, set the branch to `fill_only`, remove the kind from `disabled_output_kinds`, and set its `AGENT_REVIEW_PERCENT = 100` in **one config change and restart**, run its tuning + `300 → 600` calibration fill passes, then lower it to `1%`, switch the branch back to `on`, and hand-start `FillBlankFieldsWorkflow`, which also fills works that arrived during the pause via `USE_EXISTING`). Set `anime` to **`fill_only`** during seed load and Stages 1–2 so seed loading and daily sweeps collect/merge provider pages without spawning AI runs. Give `FillBlankFieldsWorkflow` simple subset & chunking inputs (`entity_ids` list [skips `ListEntitiesForAgentFill`] OR paged blank fill with optional `max_entities` and `after_entity_id` returning the last cursor, **`from_fill_pass = true`** on `RunAgentBranchWorkflowInput` [never overloading `RefreshTrigger = 'seed'`], and **`ignore_due_wait: bool = false`** [skips the 7-day `aired_to` finale buffer, ended-phase/rewrite stop rules, and `NULL`-reason no-retry rule while preserving open-approval, finished-only spoiler, unaired-episode, and `UPCOMING` wait-for-status-change guards]), allowing `prepare_agent_branch_run` to run a `fill_only` branch **only** when `from_fill_pass == true` (verified by a test asserting refresh-started runs exit immediately). Run in three explicit stages on **OVHcloud AI Endpoints (`qwen3.6-35b-a3b`)**: (ECHO-305)
    1. **Stage 1 (Stratified tuning & 500-work feel-list ladder `100 → 250 → 500` + 100-work pre-freeze feel review + frozen random calibration slice → `~1,000` works total):** (ECHO-305)
       - **Checkpoints 1–3 (`100`, `250`, `500` anime — stratified sample for tuning & feel list, `M-09`, `M-13`, `M-15`, `Q-14`):** Select a varied stratified sample spanning release eras (old vs. new), finished vs. currently airing, partial/cross-sourced vs. single-source, popularity buckets, and sparse vs. rich provider metadata. Run **Checkpoint 1 (`100` anime)** at `100%` review and **record actual median review seconds per `OutputKind`** (passed and refused), then run **Checkpoints 2–3 (`250`, `500` anime)** with targeted/sampled review to tune prompts/writer/judge from an initial `<= 5%` refusal tolerance down toward `<= 2%`. **Automatic pre-list feel rule (`M-13`):** while a feel list is empty, `SaveAiFieldOutcomes` always saves an empty pre-list `atmosphere`/`mood` draft directly regardless of `AGENT_REVIEW_PERCENT` (storing proposed terms for the feel pass, writing **no `anime_field_ai_value` row**, and **keeping the attempt row** — eliminating up to 1,000 empty-draft approvals with zero manual config toggle to forget). After Checkpoint 3, run the feel pass, approve the initial `feel_terms` vocabulary, and run `FillBlankFieldsWorkflow` with **`ignore_due_wait = true`** on **only `100` of those 500 works** (`~200` feel items at `100%` review, zero extra 800 items, `M-15`) **before freezing prompts** so `atmosphere`/`mood` are tuned too. (ECHO-305)
       - **Checkpoint 4 (Frozen random calibration slice via `entity_ids`):** Freeze prompts, criteria, and models, then run a script-drawn **random `entity_ids` list** (excluding all 500 tuning works; saved for inspection) at `100%` review sized to yield **`>= 300` actual non-blank post-freeze outputs per `OutputKind`** (typically `~400–500` works / `~2,400–3,000` items; unbiased catalogue-wide error estimate). (ECHO-305)
    2. **Stage 2 (Per-field NIST double-sampling gate, over-refusal diagnostic, retest limit & empirical hour check — `M-10`, `M-12`, `M-16`):** Evaluate each `OutputKind` **independently** (a single weak field never fails or restarts passing fields): (ECHO-305)
       - **Published error & copying (per-field `300 → 600` double sampling, `n1 = n2 = 300`, `c1 = 6`, `r1 = 13`, `c2 = 12`, `r2 = 13`):** Gate the move from `100%` to `1%` strictly on **published error** and **zero copying**: **`0–6` bad in `300`** passes immediately; **`7–12` bad in `300`** (near miss) draws `300` more fresh random outputs of **that single `OutputKind`** and passes at **`<= 12` total bad in `600`** (`>= 13` fails); **`>= 13` in `300`** fails immediately. (ECHO-305)
       - **Over-refusal diagnostic (`M-12`):** Report plain over-refusal rate (`FP / refused`) beside published error in Stage 2 reports to diagnose overly strict judges (no Cohen's kappa calculation). (ECHO-305)
       - **Refusal rate warning (`M-12`, `M-16`):** Treat `> 2%` refusals on the 300-item calibration slice as a **warning** (re-checked over `>= 2,000` random outputs per `OutputKind` in Stage 3A below, with zero human review cost). (ECHO-305)
       - **Anti-p-hacking retest guard:** A failed `OutputKind` may be retested **only after a recorded prompt, criterion, or model change**, on a **fresh random `entity_ids` list**, logging attempts per `OutputKind`, up to a maximum of **`3` retests per `OutputKind`** before adding that field to **`disabled_output_kinds`** and deferring it post-launch. (ECHO-305)
       - **Honest reading-speed estimate (`~60–70 h` planning budget):** Reading alone at `238 wpm` averages `~37 s/item` across the six work fields at full length before checking sources, so plan for **`~35–40 s/item` (~60–70 hours total pre-launch review)** — replaced by Checkpoint 1's actual measured median seconds per `OutputKind`. If measured review hours run too high purely from human reading speed (while quality passes), either spread review over extra weeks or add a non-essential `OutputKind` (e.g., `anime_spoilers`) to **`disabled_output_kinds`** and defer it post-launch rather than weakening the gate. Passing `OutputKind`s lower `AGENT_REVIEW_PERCENT` to `1%` (never `0%`). (ECHO-305)
    3. **Stage 3 (Two-step random-slice + cursor-chunked bulk fill + 500-work refill at `1%`, `NULL`-reason post-launch refusal batch rejection & `on` switch — `M-15`, `M-16`, `Q-13`, `Q-15`):** (ECHO-305)
       - **Stage 3A (First `>= 2,000` random outputs per `OutputKind` via `entity_ids`):** Run `FillBlankFieldsWorkflow(entity_ids=...)` over a script-drawn random list (~2,000–4,000 works, ~80–160 KB JSON, widening if finished-only `anime_spoilers` is under 2,000), then perform **one quick manual check** of the automated refusal count per `OutputKind` via `summarize_fill` (`> 2%`, e.g., `> 40/2,000` → add that `OutputKind` to `disabled_output_kinds` and restart worker for tuning). (ECHO-305)
       - **Stage 3B (Cursor-chunked full blank fill + 500-work tuning refill at `1%`):** Batch-reject every remaining unreviewed tuning `ai_draft` across **all 500 tuning works** with `decision_message = NULL`, then run `FillBlankFieldsWorkflow` over everything still blank in 3–4 chunks using `max_entities` and passing the returned `after_entity_id` cursor between chunks **plus** all 500 tuning works (`entity_ids`, `ignore_due_wait = true`; already-approved fields skip via write-once; Checkpoint 1 reviewer-rejected fields keep their human reason; remaining tuning fields generate only ~20–25 sampled items at `1%` plus up to ~2% refused items instead of up to 2,400 items at `100%`). Review **100% of the `1%` standing sample (~2,220 items)** pre-launch and confirm standing-sample metrics remain within gate; open refused drafts stay unpublished (`NULL`) approval items and **carry over post-launch**, where they are **batch-rejected with `decision_message = NULL`** (so the field is omitted from `rejection_reasons` — never passing boilerplate or leaking older human reasons — while improved prompts/models retry them in the background, accepting dropped proposed terms on rejected `atmosphere`/`mood` refusals, with optional manual review for popular works). Switch `anime` branch mode from `fill_only` to **`on`** for steady-state refreshes and proceed to DNS cutover. (ECHO-305)

---

## Related Documentation

- [[update_service|Update Service]] — The refresh workflows that start the agent run
- [[temporal_infrastructure|Temporal Infrastructure]] — Task queues, priority and fairness, Worker Versioning
- [[event_schema_specification|Event Schema Specification]] — The planned `AgentService` methods and the AI value messages
- [[Database Schema|Database Schema]] — Corrections, the approval queue and the naming rule
- [[frontend_plan|Frontend & Backend Discovery Plan]] — Natural-language search, atmosphere and mood in search
- [[Architecture Index|Architecture Index]] — Services overview

---

**Status**: Planned | **Last Updated**: 2026-12-23
