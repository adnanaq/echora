# Coding Style, Naming, and Docstring Standards

The **Size & General Principles** and **Naming Conventions** sections apply to **both Python (`apps/`, `libs/`, `scripts/`) and Rust (`crates/`)**. The **Python Docstring and Documentation Rules**, **Python Class Member Ordering**, and **Python Test Conventions** sections apply to Python, where line limits and docstring rules are automatically enforced by `tests/test_docstrings.py`.

## Size & General Principles (Python & Rust)

- **Code quality:** Focus on making code expressive, cohesive, and efficient using appropriate data structures.
- **Plain domain language:** Use plain language and established project glossary terms; avoid terse shorthands, complex jargon, metaphorical language, or made-up terminology.
- **Zero legacy code:** Never introduce legacy aliases, dual keyword arguments, or backward-compatibility shims (`from_form_field = parse_form_field`, `page_list_rows = paginate_rows`). Refactor definitions, call sites, and test cases directly so the codebase stays up to date.
- **500-line file cap / 50-line function cap:** Only executable lines of code count—blank lines, comments, and docstrings/doc comments are excluded.
  - **Model files** (Python: `model_<concept>.py`, `<provider>_models.py`, `models.py`, and files in a `models/` package; Rust: dedicated domain model files under `models/`) are exempt from the 500-line file cap since a model's fields belong together, but their functions keep the 50-line cap.
  - **Test files** (Python: `tests/` and `test_*.py`; Rust: `crates/*/tests/*.rs` and `#[cfg(test)]` modules) are exempt from both the 500-line file cap and the 50-line function cap.

## Naming Conventions (Python & Rust)

Apply these rules consistently across both Python and Rust. In Rust, required standard or external trait method names (such as `fmt`, `from`, `default`) keep their trait signatures; all project-defined functions, methods, types, fields, and variables follow the rules below.

- **Domain alignment over vague words:** Name variables, functions, constants, and values after the specific domain concept or model they hold (`retry_delay_seconds`, `pages_by_provider`, `failed_requests`). Prohibit bare, generic placeholder names such as `data`, `info`, `group`, `item`, `result`, or `stuff` when a concrete domain noun applies, and keep names aligned with the value's actual domain type (`run_summary` or `last_run_summary` for a `RunSummary`, `last_run_result` for a `SeedCleaningRunResult`, `check_result` for a `RuleCheckResult`—never a bare `result` or a mismatched name). In loops, iterators, and comprehensions, use domain nouns (`[check_case(case) for case in cases]`, `for case in cases`—never `for item in items`).
- **No bare adjectives:** Never use bare adjectives as variable, parameter, or field names (`original`, `saved`, `unsaved`, `chosen`, `selected`). Always pair adjectives with the concrete domain noun they qualify (`original_answer`, `saved_answer`, `unsaved_answer`, `chosen_answer`).
- **Functions and methods:** Every function or method name must have at least two words and start with an active verb (`fetch_entry_pages`, `build_corrected_entries`, `read_answer_placements`, `parse_form_field`, `paginate_rows`), never bare nouns (`entry_pages`, `entry_labels`, `from_form_field`). Choose verb prefixes consistently by operation kind (including private helpers):
  - `get_` / `set_`: Methods on an object, struct, or source that directly retrieve or mutate a stored value (`get_page`, `get_case`, `set_page`). Never use `get_` on standalone functions or for computations/builders.
  - `find_`: Searching or querying across a collection, sequence, or fallback chain where the target might not exist (`find_by_page_key`, `find_next_case_name`, `_find_page_address`).
  - `resolve_`: Evaluating conditions, priorities, or rules to determine a state or classification (`resolve_saved_change`, `resolve_case_edit_state`).
  - `build_`: Constructing a new model, view projection, or composite structure (`build_case_view`, `build_case_buttons`, `build_run_summary`).
  - `read_` / `load_` / `fetch_`: Extracting a value from a message or payload (`read_case_answer`), loading from disk (`load_seed_entries`), or fetching over the network (`fetch_entry_pages`).
  - `is_` / `has_`: Functions, methods, and properties answering yes or no start with `is_` (`is_expired`), or `has_` when checking for presence (`has_errors`).
- **Classes, structs, and enums:** Types hold state or models, so their names are nouns describing what they represent (`SeedCorrection`, `failed_pages`, `REFERENCE_ORDER`). Name types after domain concepts, models, and projections (`CaseView`, `TargetEntrySuggestion`), never transient UI widget mechanics or presentation templates.
- **Accuracy and specificity:** A name says why the thing exists, what it does, and how it is used, so a reader needs no other context. Never claim an action the code does not take (`update_user` that inserts), and never reuse a domain word for something else: a field holding a reference page key is `entry_reference_page`, not `entry` (which means a `WorkEntry`); a field holding a page key is `page_key`, not `page` (which means a `ProviderPage`).
- **Consistency and searchability:** One word for one idea everywhere (if one type has `is_dead_page`, no other has `is_dead` for the same concept; do not call the same action `add` in one place and `insert` in another). Avoid single-character names (loop counters included), abbreviations that read as another word, and names differing only by a small suffix.
- **No articles, possessives, or embedded types:** Do not include articles (`a`, `an`, `the`), possessives (`its`, `their`), or hedging words. Leave the type out of names: `pages`, not `pages_list`, `pages_vec`, or `pages_dict`; type annotations already specify data types.

## Python Docstring and Documentation Rules

- **Module and package docstrings:** Every Python file, including package `__init__.py` files, must begin with a module docstring stating what the module or package provides.
- **Active imperative opening:** Start the very first sentence with an active imperative verb (`Check`, `Report`, `Calculate`) to state exactly what the function does in a single line. Prohibit passive introductory phrases like `"This function is used to"` or `"A report is generated for."`
- **Natural, complete sentences:** Enforce one idea per sentence to avoid dense, run-on explanations, while keeping sentences complete, naturally connected, and grammatically sound. Do not produce staccato, telegraphic fragments or omit necessary conjunctions and transitions.
- **Domain concepts over colloquial developer thoughts:** Avoid casual developer notes-to-self, narrative monologues, or conversational prose (avoid `"another tab saved since, and that answer must not be replaced unseen"`; write `"Detects optimistic concurrency conflicts when another session modified storage concurrently"`). Use standard domain and software engineering concepts.
- **Explicit domain subjects without bare pronoun openers:** Automated docstring tests fail when sentences open with bare third-person pronouns (`It`, `They`, `Its`, `Their`). Explicitly state the domain subject (`The review case`, `The baseline answer`, `This validator`) rather than chopping sentences into staccato fragments to avoid pronouns.
- **Formatting and section blocks:**
  - Separate the brief summary line from the rest of the documentation using a clear blank line before the extended description.
  - Include standard Google-style section blocks titled exactly `Args:` and `Returns:` (or `Yields:`) to explicitly detail data types and expected outputs for all functions that accept arguments or return values.
  - Use clean bulleted lists inside the extended description to break down multiple rules, conditions, or attributes instead of writing them in a single paragraph. Never use Markdown tables in docstrings or comments (they do not render in terminal help text; tables belong in `.md` files only). When each item has several parts, put one line above the list naming them, such as ``Each item reads `<check>: <outcome>. <reason>`.``.

## Python Class Member Ordering

Order class members top to bottom as follows:

```text
 1. ClassVar / class-level constants     (TYPE_MAPPING = {...}, etc.)
 2. __slots__
 3. __init__                             (always first method)
 4. Representation dunders               (__repr__, __str__, __eq__, __hash__, __len__)
 5. @property                            (getter → setter → deleter as a unit, one property at a time)
 6. @classmethod
 7. @staticmethod                        (rare; prefer classmethod or plain function)
 8. Public instance methods              (async before sync when both exist for same operation)
 9. Protected methods (_name)            (async before sync when both exist)
10. Private methods (__name)             (very rare in this codebase)
11. Context-manager protocol last        (__enter__/__exit__, __aenter__/__aexit__)
```

**Key rules:**

- **Visibility grouping over decorator grouping:** All public methods go in section 8 and all protected methods go in section 9, regardless of whether they are async. Do not scatter protected helpers between public methods.
- **Logical cohesion within a section:** Within sections 8 and 9, group related operations together (for example, `encode_text` followed by `encode_texts_batch`, not separated by unrelated methods). No strict alphabetical ordering is required inside a section.
- **Async before sync for the same operation:** When an async and sync variant exist in the same section, put async first:

  ```python
  async def encode_text(self, text: str) -> list[float]: ...
  def encode_text_sync(self, text: str) -> list[float]: ...  # sync variant
  ```

- **`@property` pairs stay together:** Getter, setter, and deleter for the same property must be adjacent.

**Special cases:**

- **Pydantic `BaseModel`:** Field declarations come first (no `__init__`), followed by validator methods, then regular methods.
- **`@dataclass`:** Fields are the class body; if methods are added, follow sections 3–11.
- **gRPC servicers:** Thin adapter classes — method order should mirror the proto service definition order, with no reordering needed.

> **Enforcement:** `ruff` has no class-member-order rule; enforce via PR review.

## Python Test Conventions

### Naming

Test names follow `test_<unit>_<scenario>_<expected_result>`:

- `<unit>` is the function, method, or class under test (without a leading underscore), so the name starts with what is tested.
- `<scenario>` is the case being exercised; omit it for the default case.
- `<expected_result>` is the observable outcome.
- No articles (`a`, `an`, `the`) and no hedging, contrast, or filler words (`instead`, `maybe`, `could`, `would`, `might`, `probably`, `as long as`). Domain terms that match one, such as Qdrant's `should` clause, are fine.

```python
def test_submit_wrong_result_count_fails_every_request(): ...
def test_get_by_id_missing_point_returns_none(): ...
def test_encode_text_empty_string_returns_zero_embedding(): ...
```

### Files

- One test file per source module, named after it: `qdrant_db/tracing.py` is tested by `tests/libs/qdrant_db/unit/test_tracing.py`. Add tests to the existing file rather than splitting it.
- The 500-line file limit and 50-line function limit apply to source files only; test files have no line limit.
- No comments or docstrings in Python test files; the test name says what it checks.

### Saved Pages (Crawler Tests)

- A saved page sits in the folder named after the test module that reads it (`test_anisearch_anime_crawler/one_piece_main.html`), read through `pytest-datadir`'s `original_datadir`, which does not copy files. Keep the whole page as received; markup that looks like noise is often what a parser depends on.
- What a crawler extracts from a page is checked with `data_regression.check(values, basename=<page name>)`, saved beside the page as `<page name>.yml`. Do not keep hand-copied extraction output: it drifts from the page.
- Hand-written assertions stay only for the facts a test is about (a rule shown on one page), not for values the saved output already checks.
- After an intended change to what a crawler extracts, regenerate with plain `pytest` (`--force-regen`, or `--regen-all` for many files) — not Pants, which runs tests in a copy of the tree — and review the `.yml` diff before committing.
- The module's `conftest.py` lists where each page came from and when it was captured.

### Mocks, Fakes, and Spies

Following [Thea Flowers' Python testing style guide](https://blog.thea.codes/my-python-testing-style-guide/):

- Use the real object when it is cheap to build: `Settings`, `EmbeddingConfig`, dataclasses such as `VectorRuntime`, protobuf messages, Qdrant response models (`qdrant_client.http.models.QueryResponse`, `ScoredPoint`, `Record`), and gRPC's `HealthServicer`.
- When a collaborator must be replaced, autospec it: `create_autospec(AsyncQdrantClient, instance=True)` or `patch.object(module, "name", autospec=True)`. Never use a plain `Mock()`, `MagicMock()`, or `AsyncMock()`, and never use a hand-written `spec=[...]` list: they accept any method and arguments, so a test keeps passing after the real interface changes. Autospec produces an `AsyncMock` for async methods automatically.
- To inspect calls on a real object while keeping its behavior, use a spy: `Mock(wraps=real_object)`.
- A fake (a working implementation with shortcuts, such as an in-memory store) should subclass the collaborator it stands in for.
- Name a mock after the collaborator it replaces (`client`, `text_model`), without a `mock_` prefix.
- Assert outcomes (return values, published state, recorded spans and metrics) rather than which calls were made. Check call arguments only when the request sent to an external service is what the test is about, such as the query a search builds for Qdrant.

### Shared Setup (`tests/conftest.py`)

- Tests that check spans or metrics use the `span_exporter` and `metric_reader` fixtures. Never call `trace.set_tracer_provider` or `metrics.set_meter_provider` in a test file: OpenTelemetry keeps only the first provider set in a process, so a second one makes other files' tests collect nothing when `pytest` runs them together.
- Settings classes ignore `.env` during tests, so tests see code defaults plus explicitly set environment variables. Set what a test needs with `patch.dict("os.environ", ...)`, never through `.env`.
- Tests must pass both under Pants (one process per file) and in a single `pytest` process over many files.
