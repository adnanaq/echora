"""Run seed cleaning and delegate open-case Jev judging to agent_service."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import grpc
from agent_proto.v1 import agent_service_pb2, agent_service_pb2_grpc
from common.config import EnrichmentConfig
from enrichment.pipeline.api_fetcher import ApiFetcher
from enrichment.pipeline.circuit_breaker_api_fetcher import CircuitBreakerApiFetcher
from enrichment.pipeline.fetch_summary import describe_fetch_summary
from enrichment.pipeline.page_synopsis_reader import PageSynopsisReader
from enrichment.pipeline.provider_page_fetcher import ProviderPageFetcher
from enrichment.sources.anidb.anidb_helper import AniDBHelper
from enrichment.sources.animeschedule.animeschedule_helper import require_app_token
from http_cache import HTTPCacheManager
from seed_cleaning import (
    REVIEW_FILE_NAME,
    NotListedSearchFile,
    SeedCleaningRunResult,
    fetch_seed_and_linked_pages,
    read_seed_cleaning_run_result,
    read_seed_release_name,
    run_seed_cleaning,
)
from seed_cleaning.models import SeedFetchSummary
from shared_proto.v1 import review_cases_pb2
from work_matching import (
    KnownWorkEntriesFromSeed,
    ProviderPage,
    ProviderPageStore,
    ReviewCase,
    ReviewCaseKind,
    is_review_file_locked,
    rank_by_provider_trust,
    read_placements,
    replace_file_lines,
)
from work_matching.review_case_messages import convert_case_to_message

logger = logging.getLogger(__name__)

_EXIT_CODE_FILE_NAME = "review_run.exit_code"
_PROVIDER_PAGES_FILE_NAME = "provider_pages.jsonl"
_NOT_LISTED_SEARCHES_FILE_NAME = "not_listed_searches.jsonl"
_JUDGE_TIMEOUT_SECONDS = 600.0
_MAX_GRPC_MESSAGE_BYTES = 64 * 1024 * 1024
_MAX_CONCURRENT_SYNOPSIS_READS = 8
_SECONDS_BETWEEN_PROBES = 30 * 60.0
_SECONDS_BEFORE_GIVING_UP = 6 * 3600.0


@dataclass(frozen=True)
class SeedFetchPacing:
    """Rate-limiting and circuit-breaker intervals for bulk seed-page fetches."""

    seconds_between_requests: float = 2.0
    failures_before_pausing: int = 10
    seconds_between_probes: float = _SECONDS_BETWEEN_PROBES
    seconds_before_giving_up: float | None = _SECONDS_BEFORE_GIVING_UP
    max_listed_failed_pages: int = 20


class SeedCleaningRunner:
    """Manage background seed-cleaning runs and track status in each data directory."""

    def __init__(
        self,
        *,
        enrichment: EnrichmentConfig,
        cache: HTTPCacheManager,
        agent_service_address: str,
        fetch_pacing: SeedFetchPacing | None = None,
    ) -> None:
        """Initialize shared enrichment, cache, agent address, and fetch pacing.

        Args:
            enrichment: Enrichment configuration used for fetching pages and synopses.
            cache: Shared HTTP cache manager for page fetches and synopsis lookups.
            agent_service_address: ``host:port`` address of ``agent_service``.
            fetch_pacing: Optional bulk-fetch rate limits and circuit-breaker settings.
        """
        self._enrichment = enrichment
        self._cache = cache
        self._agent_service_address = agent_service_address
        self._fetch_pacing = fetch_pacing or SeedFetchPacing()
        self._active_tasks: dict[Path, asyncio.Task[None]] = {}
        self._active_fetch_count = 0
        self._previous_pacer_interval: float | None = None

    def start_run(
        self,
        *,
        seed_file: Path,
        data_dir: Path,
        no_fetch: bool = False,
        refetch_stored: bool = False,
    ) -> review_cases_pb2.RunState:
        """Start a background seed-cleaning run when none is active for ``data_dir``.

        Args:
            seed_file: Path to the seed release JSON file.
            data_dir: Directory holding ``review.jsonl`` and ``provider_pages.jsonl``.
            no_fetch: Skip network page fetches before cleaning.
            refetch_stored: Re-fetch already stored pages when fetching is enabled.

        Returns:
            Current ``RunState`` marked as running.
        """
        if self._is_running(data_dir):
            return review_cases_pb2.RunState(is_running=True)
        (data_dir / _EXIT_CODE_FILE_NAME).unlink(missing_ok=True)
        task = asyncio.create_task(
            self._run_and_record(
                seed_file,
                data_dir,
                no_fetch=no_fetch,
                refetch_stored=refetch_stored,
            )
        )
        self._active_tasks[data_dir] = task
        return review_cases_pb2.RunState(is_running=True)

    def read_run_state(self, data_dir: Path) -> review_cases_pb2.RunState:
        """Report whether a run is active in ``data_dir`` and the last exit code.

        Args:
            data_dir: Directory holding ``review.jsonl`` and ``review_run.exit_code``.

        Returns:
            Current ``RunState`` protobuf message.
        """
        if self._is_running(data_dir):
            return review_cases_pb2.RunState(is_running=True)
        exit_code = _read_exit_code(data_dir / _EXIT_CODE_FILE_NAME)
        if exit_code is None:
            return review_cases_pb2.RunState(is_running=False)
        return review_cases_pb2.RunState(is_running=False, last_exit_code=exit_code)

    async def _run_and_record(
        self,
        seed_file: Path,
        data_dir: Path,
        *,
        no_fetch: bool,
        refetch_stored: bool,
    ) -> None:
        exit_code = 0
        try:
            await self._execute_run(
                seed_file,
                data_dir,
                no_fetch=no_fetch,
                refetch_stored=refetch_stored,
            )
        except Exception:
            logger.exception(f"Seed cleaning run failed for {data_dir}")
            exit_code = 1
        finally:
            replace_file_lines(data_dir / _EXIT_CODE_FILE_NAME, [str(exit_code)])
            self._active_tasks.pop(data_dir, None)

    async def _execute_run(
        self,
        seed_file: Path,
        data_dir: Path,
        *,
        no_fetch: bool,
        refetch_stored: bool,
    ) -> None:
        (
            seed_document,
            known_work_entries,
            store,
            previous_run_result,
        ) = await asyncio.to_thread(_load_seed_inputs, seed_file, data_dir)
        if not no_fetch:
            release_name = read_seed_release_name(seed_document)
            await self._fetch_pages(
                known_work_entries,
                store,
                release_name,
                data_dir,
                refetch_stored=refetch_stored,
            )
        await asyncio.to_thread(
            run_seed_cleaning,
            seed_document,
            seed_file,
            known_work_entries,
            store,
            data_dir,
            previous_run_result,
        )
        await self._judge_open_cases(data_dir)

    async def _fetch_pages(
        self,
        known_work_entries: KnownWorkEntriesFromSeed,
        store: ProviderPageStore,
        release_name: str,
        data_dir: Path,
        *,
        refetch_stored: bool,
    ) -> None:
        require_app_token(self._enrichment.animeschedule_token)
        pacing = self._fetch_pacing
        page_fetcher = ProviderPageFetcher(
            lambda: CircuitBreakerApiFetcher(
                self._enrichment,
                self._cache,
                failures_before_pausing=pacing.failures_before_pausing,
                seconds_between_probes=pacing.seconds_between_probes,
                seconds_before_giving_up=pacing.seconds_before_giving_up,
            ),
            store,
            is_stored_page_fetched_again=refetch_stored,
            not_listed_searches=NotListedSearchFile(
                data_dir / _NOT_LISTED_SEARCHES_FILE_NAME, release_name
            ),
        )
        self._acquire_bulk_fetch_pacing()
        try:
            seed_fetch_summary = await fetch_seed_and_linked_pages(
                known_work_entries, store, page_fetcher
            )
        finally:
            self._release_bulk_fetch_pacing()
        _log_fetch_summaries(seed_fetch_summary, len(store), pacing)

    async def _judge_open_cases(self, data_dir: Path) -> None:
        target_cases = await asyncio.to_thread(_load_open_review_cases, data_dir)
        if not target_cases:
            return
        synopses = await self._read_case_synopses(target_cases)
        request = agent_service_pb2.JudgeOpenCasesRequest(
            review_cases=[convert_case_to_message(case) for case in target_cases],
            synopses_by_page_key=synopses,
        )
        try:
            async with grpc.aio.insecure_channel(
                self._agent_service_address,
                options=[
                    ("grpc.max_send_message_length", _MAX_GRPC_MESSAGE_BYTES),
                    ("grpc.max_receive_message_length", _MAX_GRPC_MESSAGE_BYTES),
                ],
                compression=grpc.Compression.Gzip,
            ) as channel:
                stub = agent_service_pb2_grpc.AgentServiceStub(channel)
                summary = await stub.JudgeOpenCases(
                    request, timeout=_JUDGE_TIMEOUT_SECONDS
                )
            logger.info(
                f"Answer suggestions: {summary.judged_pair_count} pairs answered, "
                f"{summary.failed_pair_count} failed, "
                f"{summary.input_token_count} input tokens billed"
            )
        except grpc.RpcError as error:
            logger.warning(
                f"Answer suggestions skipped: AgentService {error.code().name}: "
                f"{error.details()}"
            )

    async def _read_case_synopses(self, cases: list[ReviewCase]) -> dict[str, str]:
        pages_by_key = _list_paired_pages(cases)
        if not pages_by_key:
            return {}
        synopsis_factories = {
            **ApiFetcher._REGISTRY,
            "anidb": _build_cache_only_anidb_helper,
        }
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_SYNOPSIS_READS)

        async def _read_one_page(
            page_key: str, page: ProviderPage
        ) -> tuple[str, str | None]:
            async with semaphore:
                reader = PageSynopsisReader(
                    ApiFetcher(
                        self._enrichment,
                        self._cache,
                        helper_factories=synopsis_factories,
                    )
                )
                return page_key, await reader.read_synopsis(page)

        results = await asyncio.gather(
            *(_read_one_page(page_key, page) for page_key, page in pages_by_key.items())
        )
        return {page_key: synopsis for page_key, synopsis in results if synopsis}

    def _is_running(self, data_dir: Path) -> bool:
        active_task = self._active_tasks.get(data_dir)
        if active_task is not None and not active_task.done():
            return True
        return is_review_file_locked(data_dir / REVIEW_FILE_NAME)

    def _acquire_bulk_fetch_pacing(self) -> None:
        pacer = self._cache.network_request_pacer
        if self._active_fetch_count == 0:
            current_gap = pacer.get_seconds_between_requests("__bulk_default__")
            self._previous_pacer_interval = current_gap
            pacer.set_seconds_between_requests(
                max(current_gap, self._fetch_pacing.seconds_between_requests)
            )
        self._active_fetch_count += 1

    def _release_bulk_fetch_pacing(self) -> None:
        self._active_fetch_count = max(0, self._active_fetch_count - 1)
        if self._active_fetch_count == 0 and self._previous_pacer_interval is not None:
            self._cache.network_request_pacer.set_seconds_between_requests(
                self._previous_pacer_interval
            )
            self._previous_pacer_interval = None


def _build_cache_only_anidb_helper(
    config: EnrichmentConfig, cache: HTTPCacheManager
) -> AniDBHelper:
    return AniDBHelper(config, cache, cache_only=True)


def _list_paired_pages(cases: list[ReviewCase]) -> dict[str, ProviderPage]:
    paired_pages: dict[str, ProviderPage] = {}
    for review_case in cases:
        non_searched = {
            page.key: page for page in review_case.pages if not page.searched_by
        }
        placeable_pages = {
            page_key: non_searched[page_key]
            for page_key in review_case.placeable_page_keys
            if page_key in non_searched
        }
        if len(placeable_pages) < 2:
            continue
        placed_keys = {
            page_key
            for page_key, placement in read_placements(
                review_case.suggested_answer
            ).items()
            if placement.is_case_work
        }
        if not placed_keys:
            placed_keys = {min(sorted(placeable_pages), key=rank_by_provider_trust)}
        open_keys = (
            placeable_pages.keys() - placed_keys - review_case.suggested_answer.keys()
        )
        if open_keys:
            paired_pages.update(placeable_pages)
    return paired_pages


def _load_seed_inputs(
    seed_file: Path, data_dir: Path
) -> tuple[
    dict[str, Any],
    KnownWorkEntriesFromSeed,
    ProviderPageStore,
    SeedCleaningRunResult | None,
]:
    previous_run_result = read_seed_cleaning_run_result(data_dir)
    seed_document = json.loads(seed_file.read_text(encoding="utf-8"))
    known_work_entries = KnownWorkEntriesFromSeed(seed_document["data"])
    store = ProviderPageStore(data_dir / _PROVIDER_PAGES_FILE_NAME)
    return seed_document, known_work_entries, store, previous_run_result


def _load_open_review_cases(data_dir: Path) -> list[ReviewCase]:
    review_path = data_dir / REVIEW_FILE_NAME
    if not review_path.exists():
        return []
    return [
        case
        for line in review_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        and (case := ReviewCase.model_validate_json(line)).answer is None
        and case.kind is not ReviewCaseKind.LINKED_PAGE
    ]


def _log_fetch_summaries(
    seed_fetch_summary: SeedFetchSummary,
    stored_page_count: int,
    pacing: SeedFetchPacing,
) -> None:
    for summary_label, fetch_summary in (
        ("Seed pages", seed_fetch_summary.seed_page_summary),
        ("Linked pages", seed_fetch_summary.linked_page_summary),
        ("AnimeSchedule searches", seed_fetch_summary.animeschedule_search_summary),
    ):
        for report_line in describe_fetch_summary(
            summary_label, fetch_summary, pacing.max_listed_failed_pages
        ):
            logger.info(report_line)
    logger.info(f"Pages in the store: {stored_page_count}")


def _read_exit_code(exit_code_path: Path) -> int | None:
    if not exit_code_path.exists():
        return None
    text = exit_code_path.read_text(encoding="utf-8").strip()
    return int(text) if text else None
