from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, create_autospec, patch

import grpc
import pytest
from agent_proto.v1 import agent_service_pb2
from common.config import CacheConfig, EnrichmentConfig, RedisConfig
from enrichment.pipeline.fetch_summary import FetchSummary
from enrichment_service import seed_cleaning_runner as runner_module
from enrichment_service.seed_cleaning_runner import (
    SeedCleaningRunner,
    SeedFetchPacing,
)
from http_cache import HTTPCacheManager
from pydantic import SecretStr, ValidationError
from seed_cleaning.models import SeedFetchSummary
from work_matching import (
    LinkedPageDecision,
    LinkedPageReason,
    ProviderPage,
    ProviderPageStore,
    ReviewCase,
    WorkEntry,
    hold_review_file_lock,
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
async def test_seed_cleaning_runner_unreadable_previous_result_stops_before_fetch(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    (data_dir / "review_run.json").write_text('{"seed_file": "old"}', encoding="utf-8")
    seed_file = tmp_path / "seed.json"
    _write_seed_file(seed_file)
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(animeschedule_token=SecretStr("app-token")),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )

    with (
        patch.object(
            runner_module, "fetch_seed_and_linked_pages", autospec=True
        ) as fetch_fn,
        patch.object(runner_module, "run_seed_cleaning", autospec=True) as clean_fn,
        pytest.raises(ValidationError),
    ):
        await runner._execute_run(
            seed_file, data_dir, no_fetch=False, refetch_stored=False
        )

    fetch_fn.assert_not_awaited()
    clean_fn.assert_not_called()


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
            "anidb:anime:1": WorkEntry(
                title="Cowboy Bebop",
                type="TV",
                year=1998,
                addresses_by_page_key={"anidb:anime:1": "https://anidb.net/anime/1"},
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
            ProviderPage(
                key="anilist:anime:1",
                address="https://anilist.co/anime/1",
                titles=["Cowboy Bebop"],
                type="TV",
                year=1998,
            ),
            ProviderPage(
                key="anidb:anime:1",
                address="https://anidb.net/anime/1",
                titles=["Cowboy Bebop"],
                type="TV",
                year=1998,
            ),
            ProviderPage(
                key="animeschedule:anime:cowboy-bebop",
                address="https://animeschedule.net/anime/cowboy-bebop",
                titles=["Cowboy Bebop"],
                type="TV",
                year=1998,
                searched_by=("mal:anime:1",),
            ),
            ProviderPage(
                key="kitsu:anime:1",
                address="https://kitsu.app/anime/1",
                titles=["Cowboy Bebop"],
                type="TV",
                year=1998,
            ),
        ),
        placeable_page_keys=("mal:anime:1", "anilist:anime:1", "anidb:anime:1"),
        suggested_answer={"mal:anime:1": "work 1"},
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
    read_keys: list[str] = []
    anidb_cache_only_flags: list[bool] = []

    async def _record_synopsis(
        reader: runner_module.PageSynopsisReader,
        page: ProviderPage,
    ) -> str:
        read_keys.append(page.key)
        anidb_factory = reader._api_fetcher._factories["anidb"]
        anidb_helper = anidb_factory(runner._enrichment, runner._cache)
        anidb_cache_only_flags.append(anidb_helper._cache_only)
        return "Space bounty hunters"

    with patch.object(
        runner_module.PageSynopsisReader,
        "read_synopsis",
        side_effect=_record_synopsis,
        autospec=True,
    ):
        await runner._judge_open_cases(data_dir)

    assert sorted(read_keys) == ["anidb:anime:1", "anilist:anime:1", "mal:anime:1"]
    assert anidb_cache_only_flags == [True, True, True]


@pytest.mark.asyncio
async def test_seed_cleaning_runner_judge_open_cases_succeeds_and_logs_summary(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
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
            ProviderPage(
                key="anilist:anime:1",
                address="https://anilist.co/anime/1",
                titles=["Cowboy Bebop"],
                type="TV",
                year=1998,
            ),
        ),
        placeable_page_keys=("mal:anime:1", "anilist:anime:1"),
        suggested_answer={"mal:anime:1": "work 1"},
    )
    (data_dir / "review.jsonl").write_text(
        open_case.model_dump_json() + "\n", encoding="utf-8"
    )
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )
    stub = create_autospec(
        runner_module.agent_service_pb2_grpc.AgentServiceStub, instance=True
    )
    stub.JudgeOpenCases = AsyncMock(
        return_value=agent_service_pb2.JudgeOpenCasesResponse(
            judged_pair_count=2,
            failed_pair_count=1,
            input_token_count=450,
        )
    )

    with (
        caplog.at_level(logging.INFO, logger=runner_module.__name__),
        patch.object(
            runner_module.PageSynopsisReader,
            "read_synopsis",
            return_value="Space bounty hunters",
            autospec=True,
        ),
        patch.object(
            runner_module.agent_service_pb2_grpc,
            "AgentServiceStub",
            return_value=stub,
            autospec=True,
        ),
    ):
        await runner._judge_open_cases(data_dir)

    stub.JudgeOpenCases.assert_awaited_once()
    assert (
        "Answer suggestions: 2 pairs answered, 1 failed, 450 input tokens billed"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_seed_cleaning_runner_judge_open_cases_timeout_skips_gracefully(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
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
            ProviderPage(
                key="anilist:anime:1",
                address="https://anilist.co/anime/1",
                titles=["Cowboy Bebop"],
                type="TV",
                year=1998,
            ),
        ),
        placeable_page_keys=("mal:anime:1", "anilist:anime:1"),
        suggested_answer={"mal:anime:1": "work 1"},
    )
    (data_dir / "review.jsonl").write_text(
        open_case.model_dump_json() + "\n", encoding="utf-8"
    )
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )
    stub = create_autospec(
        runner_module.agent_service_pb2_grpc.AgentServiceStub, instance=True
    )
    stub.JudgeOpenCases = AsyncMock(
        side_effect=grpc.aio.AioRpcError(
            code=grpc.StatusCode.DEADLINE_EXCEEDED,
            initial_metadata=grpc.aio.Metadata(),
            trailing_metadata=grpc.aio.Metadata(),
            details="Deadline Exceeded",
        )
    )

    with (
        caplog.at_level(logging.WARNING, logger=runner_module.__name__),
        patch.object(
            runner_module.PageSynopsisReader,
            "read_synopsis",
            return_value="Space bounty hunters",
            autospec=True,
        ),
        patch.object(
            runner_module.agent_service_pb2_grpc,
            "AgentServiceStub",
            return_value=stub,
            autospec=True,
        ),
    ):
        await runner._judge_open_cases(data_dir)

    assert "DEADLINE_EXCEEDED" in caplog.text


@pytest.mark.asyncio
async def test_seed_cleaning_runner_judge_open_cases_missing_or_empty_review_skips(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )

    with patch.object(
        runner_module.PageSynopsisReader,
        "read_synopsis",
        autospec=True,
    ) as read_synopsis_fn:
        await runner._judge_open_cases(data_dir)
        answered_case = ReviewCase(
            case_name="case-answered",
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
                )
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
            answer={"mal:anime:1": "work 1"},
        )
        (data_dir / "review.jsonl").write_text(
            answered_case.model_dump_json() + "\n", encoding="utf-8"
        )
        await runner._judge_open_cases(data_dir)

    read_synopsis_fn.assert_not_awaited()


def test_seed_cleaning_runner_read_run_state_without_exit_code_file_reports_idle(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=create_autospec(HTTPCacheManager, instance=True),
        agent_service_address="127.0.0.1:8005",
    )

    state = runner.read_run_state(data_dir)

    assert state.is_running is False
    assert not state.HasField("last_exit_code")


def test_seed_cleaning_runner_held_review_file_lock_reports_running_and_starts_nothing(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "seed_cleaning"
    data_dir.mkdir()
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=create_autospec(HTTPCacheManager, instance=True),
        agent_service_address="127.0.0.1:8005",
    )

    with hold_review_file_lock(data_dir / "review.jsonl"):
        state = runner.read_run_state(data_dir)
        start_state = runner.start_run(
            seed_file=tmp_path / "seed.json", data_dir=data_dir, no_fetch=True
        )

    released_state = runner.read_run_state(data_dir)
    assert (
        state.is_running,
        state.HasField("last_exit_code"),
        start_state.is_running,
        released_state.is_running,
        released_state.HasField("last_exit_code"),
    ) == (True, False, True, False, False)


@pytest.mark.asyncio
async def test_seed_cleaning_runner_read_case_synopses_single_placeable_page_returns_empty() -> (
    None
):
    single_page_case = ReviewCase(
        case_name="single-placeable",
        reasons=("details differ",),
        decisions=(),
        entries={
            "mal:anime:1": WorkEntry(
                title="Show A",
                type="TV",
                year=2020,
                addresses_by_page_key={
                    "mal:anime:1": "https://myanimelist.net/anime/1"
                },
            )
        },
        pages=(
            ProviderPage(
                key="mal:anime:1",
                address="https://myanimelist.net/anime/1",
                titles=["Show A"],
                type="TV",
                year=2020,
            ),
        ),
        placeable_page_keys=("mal:anime:1",),
    )
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )

    with patch.object(
        runner_module.PageSynopsisReader,
        "read_synopsis",
        return_value="Synopsis text",
        autospec=True,
    ) as read_synopsis_fn:
        assert await runner._read_case_synopses([single_page_case]) == {}
        read_synopsis_fn.assert_not_awaited()


@pytest.mark.asyncio
async def test_seed_cleaning_runner_read_case_synopses_fallback_placed_page_leaves_no_open_pages() -> (
    None
):
    fallback_placed_case = ReviewCase(
        case_name="fallback-places-trusted-page",
        reasons=("details differ",),
        decisions=(),
        entries={
            "mal:anime:1": WorkEntry(
                title="Show A",
                type="TV",
                year=2020,
                addresses_by_page_key={
                    "mal:anime:1": "https://myanimelist.net/anime/1"
                },
            ),
            "anilist:anime:1": WorkEntry(
                title="Show A",
                type="TV",
                year=2020,
                addresses_by_page_key={"anilist:anime:1": "https://anilist.co/anime/1"},
            ),
        },
        pages=(
            ProviderPage(
                key="mal:anime:1",
                address="https://myanimelist.net/anime/1",
                titles=["Show A"],
                type="TV",
                year=2020,
            ),
            ProviderPage(
                key="anilist:anime:1",
                address="https://anilist.co/anime/1",
                titles=["Show A"],
                type="TV",
                year=2020,
            ),
        ),
        placeable_page_keys=("mal:anime:1", "anilist:anime:1"),
        suggested_answer={"anilist:anime:1": "other work"},
    )
    runner = SeedCleaningRunner(
        enrichment=EnrichmentConfig(),
        cache=_build_uncached_manager(),
        agent_service_address="127.0.0.1:8005",
    )

    with patch.object(
        runner_module.PageSynopsisReader,
        "read_synopsis",
        return_value="Synopsis text",
        autospec=True,
    ) as read_synopsis_fn:
        assert await runner._read_case_synopses([fallback_placed_case]) == {}
        read_synopsis_fn.assert_not_awaited()
