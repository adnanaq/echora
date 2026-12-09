from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import create_autospec, patch

import pytest
from common.config import CacheConfig, EnrichmentConfig, RedisConfig
from enrichment.pipeline.fetch_summary import FetchSummary
from enrichment_service import seed_cleaning_runner as runner_module
from enrichment_service.seed_cleaning_runner import (
    SeedCleaningRunner,
    SeedFetchPacing,
)
from http_cache import HTTPCacheManager
from pydantic import SecretStr
from seed_cleaning.models import SeedFetchSummary
from work_matching import (
    LinkedPageDecision,
    LinkedPageReason,
    ProviderPage,
    ProviderPageStore,
    ReviewCase,
    WorkEntry,
)


def _build_uncached_manager() -> HTTPCacheManager:
    return HTTPCacheManager(CacheConfig(cache_enabled=False), RedisConfig())


def _build_empty_fetch_summary() -> SeedFetchSummary:
    empty = FetchSummary(outcomes={}, errors_by_request_label={})
    return SeedFetchSummary(
        seed_page_summary=empty,
        linked_page_summary=empty,
        animeschedule_search_summary=empty,
    )


def _write_seed_file(seed_file: Path) -> None:
    seed_file.write_text(
        json.dumps(
            {
                "$schema": "https://example.test/refs/tags/2026-44/schemas/aod.json",
                "data": [],
            }
        ),
        encoding="utf-8",
    )


@pytest.mark.asyncio
async def test_seed_cleaning_runner_starts_once_when_idle_and_records_exit_code(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    seed_file = tmp_path / "seed.json"
    _write_seed_file(seed_file)

    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )
    executed = asyncio.Event()

    async def _fake_execute(
        target_seed_file: Path,
        target_data_dir: Path,
        *,
        no_fetch: bool,
        refetch_stored: bool,
    ) -> None:
        assert target_seed_file == seed_file
        assert target_data_dir == data_dir
        assert no_fetch is True
        assert refetch_stored is False
        executed.set()

    with patch.object(runner, "_execute_run", side_effect=_fake_execute, autospec=True):
        first_state = runner.start_run(
            seed_file=seed_file,
            data_dir=data_dir,
            no_fetch=True,
        )
        second_state = runner.start_run(
            seed_file=seed_file,
            data_dir=data_dir,
            no_fetch=True,
        )
        assert first_state.is_running is True
        assert second_state.is_running is True
        await asyncio.wait_for(executed.wait(), timeout=2.0)
        await asyncio.sleep(0)

    final_state = runner.read_run_state(data_dir)
    assert final_state.is_running is False
    assert final_state.last_exit_code == 0


@pytest.mark.asyncio
async def test_seed_cleaning_runner_failure_records_nonzero_exit_code(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    seed_file = tmp_path / "seed.json"
    _write_seed_file(seed_file)

    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )

    with patch.object(
        runner, "_execute_run", side_effect=RuntimeError("boom"), autospec=True
    ):
        runner.start_run(seed_file=seed_file, data_dir=data_dir, no_fetch=True)
        await asyncio.sleep(0.05)

    state = runner.read_run_state(data_dir)
    assert state.is_running is False
    assert state.last_exit_code == 1


@pytest.mark.asyncio
async def test_seed_cleaning_runner_no_fetch_skips_page_fetch_and_cleans(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    seed_file = tmp_path / "seed.json"
    _write_seed_file(seed_file)

    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )

    with (
        patch.object(
            runner_module, "fetch_seed_and_linked_pages", autospec=True
        ) as fetch_fn,
        patch.object(runner_module, "run_seed_cleaning", autospec=True) as clean_fn,
        patch.object(runner, "_judge_open_cases", autospec=True) as judge_fn,
    ):
        await runner._execute_run(
            seed_file, data_dir, no_fetch=True, refetch_stored=False
        )

    fetch_fn.assert_not_awaited()
    clean_fn.assert_called_once()
    judge_fn.assert_awaited_once_with(data_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize("refetch_stored", [False, True])
async def test_seed_cleaning_runner_fetch_mode_fetches_and_restores_pacer(
    tmp_path: Path,
    refetch_stored: bool,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    seed_file = tmp_path / "seed.json"
    _write_seed_file(seed_file)
    cache = _build_uncached_manager()
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(animeschedule_token=SecretStr("app-token")),
        cache=cache,
        agent_service_address="127.0.0.1:8005",
        fetch_pacing=SeedFetchPacing(seconds_between_requests=3.5),
    )
    observed_refetch_flags: list[bool] = []
    observed_pacer_gaps: list[float] = []

    async def _fake_fetch(
        known_work_entries: object,
        store: ProviderPageStore,
        page_fetcher: object,
    ) -> SeedFetchSummary:
        del known_work_entries, store
        observed_refetch_flags.append(
            getattr(page_fetcher, "_is_stored_page_fetched_again")
        )
        observed_pacer_gaps.append(
            cache.network_request_pacer.get_seconds_between_requests("anilist")
        )
        return _build_empty_fetch_summary()

    with (
        patch.object(
            runner_module,
            "fetch_seed_and_linked_pages",
            side_effect=_fake_fetch,
            autospec=True,
        ),
        patch.object(runner_module, "run_seed_cleaning", autospec=True) as clean_fn,
        patch.object(runner, "_judge_open_cases", autospec=True) as judge_fn,
    ):
        await runner._execute_run(
            seed_file, data_dir, no_fetch=False, refetch_stored=refetch_stored
        )

    assert observed_refetch_flags == [refetch_stored]
    assert observed_pacer_gaps == [3.5]
    assert cache.network_request_pacer.get_seconds_between_requests("anilist") == 0.0
    clean_fn.assert_called_once()
    judge_fn.assert_awaited_once_with(data_dir)


@pytest.mark.asyncio
async def test_seed_cleaning_runner_fetch_error_restores_pacer(tmp_path: Path) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    seed_file = tmp_path / "seed.json"
    _write_seed_file(seed_file)
    cache = _build_uncached_manager()
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(animeschedule_token=SecretStr("app-token")),
        cache=cache,
        agent_service_address="127.0.0.1:8005",
        fetch_pacing=SeedFetchPacing(seconds_between_requests=2.5),
    )

    with (
        patch.object(
            runner_module,
            "fetch_seed_and_linked_pages",
            side_effect=RuntimeError("fetch failed"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="fetch failed"),
    ):
        await runner._execute_run(
            seed_file, data_dir, no_fetch=False, refetch_stored=False
        )

    assert cache.network_request_pacer.get_seconds_between_requests("anilist") == 0.0


@pytest.mark.asyncio
async def test_seed_cleaning_runner_judge_open_cases_skips_unavailable_agent(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    open_case = ReviewCase(
        case_name="case-open",
        reasons=("details differ",),
        decisions=(),
        entries={
            "mal:anime:1": WorkEntry(
                title="Cowboy Bebop",
                type="TV",
                year=1998,
                addresses_by_page_key={
                    "mal:anime:1": "https://myanimelist.net/anime/1"
                },
            ),
            "anilist:anime:1": WorkEntry(
                title="Cowboy Bebop",
                type="TV",
                year=1998,
                addresses_by_page_key={"anilist:anime:1": "https://anilist.co/anime/1"},
            ),
        },
        pages=(
            ProviderPage(
                key="mal:anime:1",
                address="https://myanimelist.net/anime/1",
                titles=["Cowboy Bebop"],
                type="TV",
                year=1998,
            ),
        ),
    )
    answered_case = open_case.model_copy(
        update={
            "case_name": "case-answered",
            "answer": {"mal:anime:1": "work 1"},
        }
    )
    linking_entry = WorkEntry(
        title="Other",
        type="TV",
        year=2000,
        addresses_by_page_key={"mal:anime:2": "https://myanimelist.net/anime/2"},
    )
    linked_case = ReviewCase(
        case_name="case-linked",
        reasons=("DETAILS_DIFFER",),
        decisions=(
            LinkedPageDecision(
                page_key="anilist:anime:2",
                reason=LinkedPageReason.DETAILS_DIFFER,
                linking_entries=(linking_entry,),
            ),
        ),
        entries={"mal:anime:2": linking_entry},
        pages=(
            ProviderPage(
                key="mal:anime:2",
                address="https://myanimelist.net/anime/2",
                titles=["Other"],
                type="TV",
                year=2000,
            ),
        ),
    )
    (data_dir / "review.jsonl").write_text(
        "\n".join(
            case.model_dump_json() for case in (open_case, answered_case, linked_case)
        )
        + "\n",
        encoding="utf-8",
    )

    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:1",
    )

    with patch.object(
        runner_module.PageSynopsisReader,
        "read_synopsis",
        return_value="Space bounty hunters",
        autospec=True,
    ) as read_synopsis_fn:
        await runner._judge_open_cases(data_dir)

    assert read_synopsis_fn.await_count == 1


def test_seed_cleaning_runner_external_lock_reports_running(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=create_autospec(HTTPCacheManager, instance=True),
        agent_service_address="127.0.0.1:8005",
    )

    with patch.object(
        runner_module,
        "is_review_file_locked",
        return_value=True,
        autospec=True,
    ):
        state = runner.read_run_state(data_dir)

    assert state.is_running is True
    assert not state.HasField("last_exit_code")
