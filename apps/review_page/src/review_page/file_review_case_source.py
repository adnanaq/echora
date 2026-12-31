"""Read and persist review cases in local seed-cleaning files and manage pipeline runs.

Implements ``ReviewCaseSource`` over the local ``review.jsonl`` file, correction
outputs, and ``EnrichmentService`` seed-cleaning RPCs.

Each operational rule reads `<rule>: <reason>`:
- File-backed reads: Cases come from ``review.jsonl`` through ``ReviewCaseLoader``,
  and the last run's corrections and result from ``corrections.jsonl`` and
  ``review_run.json`` through ``FileContentLoader``. Each file is converted once
  per file version and read again whenever it changes, so the page always shows
  what the files hold.
- Pre-save rule validation: Every submitted answer is validated through
  ``answer_checks`` using domain placement rules before writing to disk.
- Seed entry resolution: Answers referencing an external seed entry via
  ``other work`` are resolved against the active seed release, cached by file
  path and modification timestamp, so unknown or conflicting target entries
  are rejected before saving.
- Dead pages: A key whose page the last run dropped as dead names no entry,
  as in the run, so saving refuses it. The dead keys come from the last run's
  corrections, so the large page store is never loaded.
- Atomic line updates: Validated answers are persisted together through
  ``ReviewFile.save_answers``, which acquires the review file lock and rewrites
  only modified lines.
- Provider conflict warnings: Linked-page answers that attach whole pages from
  the same provider to a single work entry are saved with a warning so the
  reviewer can resolve the conflict before running the pipeline.
- Pipeline runs: Starting a run and reporting whether one is active are
  delegated through ``SeedCleaningRunClient`` to ``EnrichmentService``.
- Consistent seed release selection: Runs use the explicitly configured seed file
  or fall back to the seed file recorded by the previous run so releases never
  switch unexpectedly.
"""

import json
import threading
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

from google.protobuf import json_format
from pydantic import JsonValue
from review_page.answer_checks import (
    check_case_answer,
    list_conflict_warnings,
    read_case_answer,
    read_seen_saved_answers,
)
from review_page.enrichment_run_client import (
    GrpcSeedCleaningRunClient,
    SeedCleaningRunClient,
)
from review_page.errors import RunSeedFileUnknownError, SeedFileUnavailableError
from review_page.models import InvalidNamedPageKeyReason
from review_page.review_case_loader import (
    FileVersion,
    ReviewCaseLoader,
    find_file_version,
)
from review_page.review_case_source import ReviewCaseSource
from seed_cleaning import (
    CORRECTIONS_FILE_NAME,
    ENTRIES_TO_CHECK_FILE_NAME,
    REVIEW_ANSWER_REASON,
    REVIEW_FILE_NAME,
    RUN_RESULT_FILE_NAME,
    SeedCleaningRunResult,
    SeedCorrection,
    describe_correction_reason,
    find_correction_change,
    read_seed_cleaning_run_result,
)
from shared_proto.v1 import review_cases_pb2
from work_matching import (
    KnownWorkEntriesFromSeed,
    ReviewCase,
    ReviewFile,
    build_target_entry_suggestion,
    list_named_entry_page_keys,
    resolve_named_entries,
)
from work_matching.review_case_messages import (
    list_ordered_mappings,
)


class FileReviewCaseSource(ReviewCaseSource):
    """Manage review cases, saved answers, and pipeline runs using local files."""

    def __init__(
        self,
        data_dir: Path,
        *,
        seed_file: Path | None = None,
        run_client: SeedCleaningRunClient | None = None,
    ) -> None:
        """Initialize the file-backed review case source with paths and run client.

        Args:
            data_dir: Directory containing ``review.jsonl`` and run outputs.
            seed_file: Explicit seed release file path, or None to use the path
                recorded by the previous pipeline run.
            run_client: gRPC client calling ``EnrichmentService`` for seed runs.
        """
        self._data_dir = data_dir
        self._seed_file = seed_file
        self._review_file_path = data_dir / REVIEW_FILE_NAME
        self._review_case_loader = ReviewCaseLoader(self._review_file_path)
        self._correction_loader = FileContentLoader(
            data_dir / CORRECTIONS_FILE_NAME, read_correction_messages, ()
        )
        self._run_result_loader = FileContentLoader(
            data_dir / RUN_RESULT_FILE_NAME, read_run_result_message, None
        )
        self._run_client = run_client or GrpcSeedCleaningRunClient("127.0.0.1:8002")

    def list_cases(self) -> list[review_cases_pb2.ReviewCase]:
        """Read all review cases from the local review file in file order.

        Returns:
            All review cases converted to protobuf messages.
        """
        return list(self._review_case_loader.load_cases().case_messages)

    def get_case(self, case_name: str) -> review_cases_pb2.ReviewCase | None:
        """Read a single review case by name from the local review file.

        Args:
            case_name: The unique identifier of the review case to look up.

        Returns:
            The matching review case message, or None when absent from the file.
        """
        return next(
            (
                case_message
                for case_message in self._review_case_loader.load_cases().case_messages
                if case_message.case_name == case_name
            ),
            None,
        )

    def get_last_run_result(self) -> review_cases_pb2.SeedCleaningRunResult | None:
        """Read the ``SeedCleaningRunResult`` recorded by the most recent pipeline run.

        Returns:
            The last run result message, or None before the first run completes.
        """
        return self._run_result_loader.load_content()

    def save_answers(
        self, case_answers: Sequence[review_cases_pb2.CaseAnswer]
    ) -> list[review_cases_pb2.RuleCheckResult]:
        """Validate submitted answers against placement rules and write valid answers to disk.

        Args:
            case_answers: Submitted case answers to validate and save; an unset
                answer clears the existing saved answer.

        Returns:
            One validation check result per submitted answer in request order.

        Raises:
            ReviewFileLockedError: A pipeline run holds the review file lock.
            UnknownCaseError: A concurrent run removed a target case between
                validation and persistence.
            SavedAnswerChangedError: Another session modified a case's saved
                answer between validation and persistence.
            SeedFileUnavailableError: An answer names a seed entry and the seed
                file is missing or unknown.
        """
        cases_by_name = {
            case.case_name: case for case in self._review_case_loader.load_cases().cases
        }
        seen_saved_answers = read_seen_saved_answers(case_answers)
        answers_to_save: dict[str, JsonValue] = {}
        check_results: list[review_cases_pb2.RuleCheckResult] = []
        for case_answer in case_answers:
            answer = read_case_answer(case_answer)
            case = cases_by_name.get(case_answer.case_name)
            if case is not None and list_named_entry_page_keys(answer):
                case = self._resolve_live_named_entries(case, answer)
            check_result = check_case_answer(
                case, case_answer.case_name, answer, seen_saved_answers
            )
            if check_result.is_saved:
                answers_to_save[case_answer.case_name] = answer
            check_results.append(check_result)
        if answers_to_save:
            ReviewFile(self._review_file_path).save_answers(
                answers_to_save,
                seen_saved_answers={
                    case_name: seen_answer
                    for case_name, seen_answer in seen_saved_answers.items()
                    if case_name in answers_to_save
                },
            )
            warnings_by_case_name = list_conflict_warnings(
                cases_by_name, answers_to_save
            )
            for check_result in check_results:
                check_result.warnings.extend(
                    warnings_by_case_name.get(check_result.case_name, ())
                )
        return check_results

    def start_run(self) -> review_cases_pb2.RunState:
        """Start a ``--no-fetch`` seed-cleaning run via ``EnrichmentService`` if idle.

        Returns:
            The active run state marked as running.

        Raises:
            RunSeedFileUnknownError: Neither configured settings nor a previous
                run result specifies a seed file path.
        """
        return self._run_client.start_run(self._find_seed_file(), self._data_dir)

    def get_run_state(self) -> review_cases_pb2.RunState:
        """Report whether a pipeline run is active and the exit code of the last run.

        ``EnrichmentService`` runs every seed cleaning and counts a held review
        file lock as a run, so its answer is used as given.

        Returns:
            The current run state message with active status and last exit code.
        """
        return self._run_client.get_run_state(self._data_dir)

    def find_invalid_named_page_keys(
        self, page_keys: Sequence[str]
    ) -> dict[str, InvalidNamedPageKeyReason]:
        """Find the page keys an answer cannot name after ``other work``, and why.

        Without a seed file, only dead keys are found, since unknown keys cannot
        be told apart. Saving then refuses the answer with a notice instead.

        Args:
            page_keys: The page keys an answer names after ``other work``.

        Returns:
            Each invalid key mapped to the reason it is invalid. Valid keys are left out.
        """
        if not page_keys:
            return {}
        dead_page_keys = self._list_dead_page_keys()
        try:
            seed_entries: KnownWorkEntriesFromSeed | None = self._load_seed_entries()
        except SeedFileUnavailableError:
            seed_entries = None
        invalid_reasons: dict[str, InvalidNamedPageKeyReason] = {}
        for page_key in page_keys:
            if page_key in dead_page_keys:
                invalid_reasons[page_key] = InvalidNamedPageKeyReason.DEAD_PAGE
            elif seed_entries is not None and not seed_entries.find_by_page_key(
                page_key
            ):
                invalid_reasons[page_key] = InvalidNamedPageKeyReason.UNKNOWN_PAGE
        return invalid_reasons

    def find_named_entry_suggestions(
        self, page_keys: Sequence[str]
    ) -> dict[str, review_cases_pb2.TargetEntrySuggestion]:
        """Find the seed entry holding each page key, from the active seed file.

        Args:
            page_keys: The page keys to look up.

        Returns:
            Each key a seed entry holds, mapped to that entry's suggestion
            message; empty when the seed file cannot be read.
        """
        try:
            seed_entries = self._load_seed_entries()
        except SeedFileUnavailableError:
            return {}
        return {
            page_key: review_cases_pb2.TargetEntrySuggestion(
                **build_target_entry_suggestion(work_entry).model_dump()
            )
            for page_key in page_keys
            if (work_entry := seed_entries.find_by_page_key(page_key))
        }

    def list_corrections(self) -> list[review_cases_pb2.SeedCorrection]:
        """Read all seed corrections from the last run with change labels and reasons.

        Returns:
            All seed correction messages, or an empty list before the first run.
        """
        return list(self._correction_loader.load_content())

    def list_checked_entries(self) -> list[review_cases_pb2.CheckedEntry]:
        """Read deduplicated checked entries from ``entries_to_check.json``.

        Entries from split-work candidates include anime type and year metadata
        and therefore supersede doubled-provider entries for the same reference page.

        Returns:
            One checked entry message per reference page key, or an empty list
            before the first run.
        """
        entries_path = self._data_dir / ENTRIES_TO_CHECK_FILE_NAME
        if not entries_path.exists():
            return []
        document = json.loads(entries_path.read_text(encoding="utf-8"))
        entries_by_reference_page = {
            entry["reference_page"]: review_cases_pb2.CheckedEntry(
                entry_reference_page=entry["reference_page"], title=entry["title"]
            )
            for entry in document.get("doubled_provider_entries", [])
        }
        for candidate in document.get("split_work_candidates", []):
            for entry in candidate["entries"]:
                entries_by_reference_page[entry["reference_page"]] = (
                    review_cases_pb2.CheckedEntry(
                        entry_reference_page=entry["reference_page"],
                        title=entry["title"],
                        type=entry.get("type"),
                        year=entry.get("year"),
                    )
                )
        return list(entries_by_reference_page.values())

    def _resolve_live_named_entries(
        self, case: ReviewCase, answer: JsonValue
    ) -> ReviewCase:
        """Resolve an answer's named keys against the seed without its dead pages.

        Args:
            case: The review case the answer is for.
            answer: The answer as submitted.

        Returns:
            The case, each named key that a seed entry holds and that is not
            dead mapped to that entry's reference page.

        Raises:
            SeedFileUnavailableError: The seed file is unknown or missing.
        """
        resolved_case = resolve_named_entries(case, self._load_seed_entries(), answer)
        dead_page_keys = self._list_dead_page_keys()
        return resolved_case.model_copy(
            update={
                "named_entry_reference_pages": {
                    page_key: reference_page
                    for page_key, reference_page in (
                        resolved_case.named_entry_reference_pages.items()
                    )
                    if page_key not in dead_page_keys
                }
            }
        )

    def _list_dead_page_keys(self) -> set[str]:
        """List the page keys the last run dropped because their provider no longer has them.

        Returns:
            The dead page keys, or none before the first run.
        """
        return {
            correction.page_key
            for correction in self.list_corrections()
            if correction.is_dead_page
        }

    def _load_seed_entries(self) -> KnownWorkEntriesFromSeed:
        """Load the seed entries that named entries are looked up in.

        Returns:
            The seed's work entries, loaded once per seed file version.

        Raises:
            SeedFileUnavailableError: The seed file is unknown or missing.
        """
        try:
            return load_seed_entries(self._find_seed_file())
        except (RunSeedFileUnknownError, FileNotFoundError) as error:
            raise SeedFileUnavailableError from error

    def _find_seed_file(self) -> Path:
        """Resolve the seed file path from configuration or the previous run result.

        Returns:
            The resolved seed release file path.

        Raises:
            RunSeedFileUnknownError: No seed file is configured or recorded.
        """
        if self._seed_file is not None:
            return self._seed_file
        last_run_result = self.get_last_run_result()
        if last_run_result is None:
            raise RunSeedFileUnknownError
        return Path(last_run_result.seed_file)


class FileContentLoader[Content]:
    """Load what a file of the last run holds, converting it once per file version.

    The page needs the last run's corrections and result on most requests, and
    a run writes tens of thousands of corrections. Each rule reads
    ``<rule>: <reason>``.

    - One conversion per file version (``find_file_version``): the content is
      kept until the file changes, because converting it is the slowest step
      of a request. Only a run rewrites these files.
    - The file stays the only source of truth: nothing is kept that the file
      does not hold, and a changed file is always read again.
    - One reader at a time: a lock keeps two requests from converting the same
      version twice.
    - Shared results: callers receive the kept content and must not change the
      messages in it.
    """

    def __init__(
        self,
        file_path: Path,
        read_content: Callable[[Path], Content],
        missing_file_content: Content,
    ) -> None:
        """Keep the file's path and how to read it, with nothing read yet.

        Args:
            file_path: The file to load.
            read_content: Reads the file and converts what it holds.
            missing_file_content: The content while the file does not exist.
        """
        self._file_path = file_path
        self._read_content = read_content
        self._missing_file_content = missing_file_content
        self._read_lock = threading.Lock()
        self._read_version: FileVersion | None = None
        self._content = missing_file_content

    def load_content(self) -> Content:
        """Load the content, converting it again only after the file changes.

        Returns:
            The file's converted content, or the content for a missing file.
        """
        with self._read_lock:
            file_version = find_file_version(self._file_path)
            if file_version is None:
                self._content = self._missing_file_content
            elif file_version != self._read_version:
                self._content = self._read_content(self._file_path)
            self._read_version = file_version
            return self._content


def read_correction_messages(
    corrections_path: Path,
) -> tuple[review_cases_pb2.SeedCorrection, ...]:
    """Read every non-blank line of the corrections file as a message.

    Lines end at ``\\n`` only: a value may hold U+2028 or U+0085 unescaped,
    which ``str.splitlines`` would also split at.

    Args:
        corrections_path: The corrections file, ``corrections.jsonl``.

    Returns:
        The correction messages in file order.
    """
    with corrections_path.open(encoding="utf-8") as corrections_file:
        return tuple(
            convert_correction_to_message(SeedCorrection.model_validate_json(line))
            for line in corrections_file
            if line.strip()
        )


def read_run_result_message(
    run_result_path: Path,
) -> review_cases_pb2.SeedCleaningRunResult | None:
    """Read the last run's result as a message.

    Args:
        run_result_path: The result file, ``review_run.json``.

    Returns:
        The run result message, or None when no run has written one yet.
    """
    run_result = read_seed_cleaning_run_result(run_result_path.parent)
    return None if run_result is None else convert_run_result_to_message(run_result)


def convert_run_result_to_message(
    run_result: SeedCleaningRunResult,
) -> review_cases_pb2.SeedCleaningRunResult:
    """Convert a ``SeedCleaningRunResult`` model into its protobuf message.

    Args:
        run_result: The run result model written by the seed-cleaning pipeline.

    Returns:
        The corresponding protobuf message with ordered count entries preserved.
    """
    return json_format.ParseDict(
        list_ordered_mappings(run_result.model_dump(mode="json")),
        review_cases_pb2.SeedCleaningRunResult(),
    )


def convert_correction_to_message(
    correction: SeedCorrection,
) -> review_cases_pb2.SeedCorrection:
    """Convert a seed correction model into a protobuf message with display metadata.

    Populates the change category label, human-readable reason sentence, and
    whether the placement originated from a reviewer answer.

    Args:
        correction: A single seed correction model from the corrections file.

    Returns:
        The populated ``SeedCorrection`` protobuf message.
    """
    fields = {
        field: value
        for field, value in correction.model_dump(mode="json").items()
        if value is not None
    }
    message = json_format.ParseDict(fields, review_cases_pb2.SeedCorrection())
    if change_name := find_correction_change(correction):
        message.change = change_name
    message.reason_sentence = describe_correction_reason(correction)
    message.is_from_answer = correction.reason == REVIEW_ANSWER_REASON
    return message


_SEED_LOAD_LOCK = threading.Lock()


def load_seed_entries(seed_file: Path) -> KnownWorkEntriesFromSeed:
    """Load work entries from a seed file, reusing the cached lookup when unchanged.

    Args:
        seed_file: Path to the seed release JSON file.

    Returns:
        The indexed lookup of known work entries from the seed file.
    """
    with _SEED_LOAD_LOCK:
        return _load_seed_entries_at(seed_file, seed_file.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _load_seed_entries_at(
    seed_file: Path, modified_at_ns: int
) -> KnownWorkEntriesFromSeed:
    """Parse work entries from a seed file, cached by path and modification timestamp.

    Args:
        seed_file: Path to the seed release JSON file.
        modified_at_ns: File modification time in nanoseconds used as part of
            the cache key.

    Returns:
        The indexed lookup of known work entries from the seed file.
    """
    del modified_at_ns
    return KnownWorkEntriesFromSeed.load_seed_file(seed_file)
