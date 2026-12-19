from __future__ import annotations

from pathlib import Path
from unittest.mock import create_autospec

import grpc
import pytest
from common.config import EnrichmentConfig
from enrichment_proto.v1 import enrichment_service_pb2
from enrichment_service.routes.adapter import EnrichmentRoutes
from enrichment_service.routes.seed_cleaning import (
    get_seed_cleaning_status,
    start_seed_cleaning,
)
from enrichment_service.runtime import EnrichmentRuntime
from enrichment_service.seed_cleaning_runner import SeedCleaningRunner
from http_cache import HTTPCacheManager
from shared_proto.v1 import review_cases_pb2


def _build_runtime(
    seed_cleaning_runner: SeedCleaningRunner | None,
) -> EnrichmentRuntime:
    return EnrichmentRuntime(
        default_file_path="assets/seed_data/anime-offline-database.json",
        output_dir="assets/seed_data",
        enrichment=EnrichmentConfig(),
        cache=create_autospec(HTTPCacheManager, instance=True),
        seed_cleaning_runner=seed_cleaning_runner,
    )


@pytest.mark.asyncio
async def test_start_seed_cleaning_route_delegates_to_runner(tmp_path: Path) -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runner.start_run.return_value = review_cases_pb2.RunState(is_running=True)
    runtime = _build_runtime(runner)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    seed_file = tmp_path / "seed.json"
    data_dir = tmp_path / "data"
    request = enrichment_service_pb2.StartSeedCleaningRequest(
        seed_file=str(seed_file),
        data_dir=str(data_dir),
        no_fetch=True,
    )

    response = await start_seed_cleaning(runtime, request, context)

    assert response.run_state.is_running is True
    runner.start_run.assert_called_once_with(
        seed_file=seed_file,
        data_dir=data_dir,
        no_fetch=True,
        refetch_stored=False,
    )


@pytest.mark.asyncio
async def test_start_seed_cleaning_route_missing_seed_file_aborts(
    tmp_path: Path,
) -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runtime = _build_runtime(runner)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    request = enrichment_service_pb2.StartSeedCleaningRequest(
        seed_file="",
        data_dir=str(tmp_path),
        no_fetch=True,
    )

    with pytest.raises(RuntimeError, match="aborted"):
        await start_seed_cleaning(runtime, request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_start_seed_cleaning_route_defaults_enable_incremental_fetch(
    tmp_path: Path,
) -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runner.start_run.return_value = review_cases_pb2.RunState(is_running=True)
    runtime = _build_runtime(runner)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    seed_file = tmp_path / "seed.json"
    data_dir = tmp_path / "data"
    request = enrichment_service_pb2.StartSeedCleaningRequest(
        seed_file=str(seed_file),
        data_dir=str(data_dir),
    )

    response = await start_seed_cleaning(runtime, request, context)

    assert response.run_state.is_running is True
    runner.start_run.assert_called_once_with(
        seed_file=seed_file,
        data_dir=data_dir,
        no_fetch=False,
        refetch_stored=False,
    )


@pytest.mark.asyncio
async def test_start_seed_cleaning_route_no_fetch_and_refetch_stored_aborts(
    tmp_path: Path,
) -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runtime = _build_runtime(runner)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    request = enrichment_service_pb2.StartSeedCleaningRequest(
        seed_file=str(tmp_path / "seed.json"),
        data_dir=str(tmp_path),
        no_fetch=True,
        refetch_stored=True,
    )

    with pytest.raises(RuntimeError, match="aborted"):
        await start_seed_cleaning(runtime, request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT
    runner.start_run.assert_not_called()


@pytest.mark.asyncio
async def test_get_seed_cleaning_status_route_reads_runner_state(
    tmp_path: Path,
) -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runner.read_run_state.return_value = review_cases_pb2.RunState(
        is_running=False, last_exit_code=0
    )
    runtime = _build_runtime(runner)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    request = enrichment_service_pb2.GetSeedCleaningStatusRequest(
        data_dir=str(tmp_path)
    )
    response = await get_seed_cleaning_status(runtime, request, context)

    assert response.run_state.is_running is False
    assert response.run_state.last_exit_code == 0
    runner.read_run_state.assert_called_once_with(tmp_path)


@pytest.mark.asyncio
async def test_start_seed_cleaning_route_missing_data_dir_aborts(
    tmp_path: Path,
) -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runtime = _build_runtime(runner)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    request = enrichment_service_pb2.StartSeedCleaningRequest(
        seed_file=str(tmp_path / "seed.json"),
        data_dir="",
    )

    with pytest.raises(RuntimeError, match="aborted"):
        await start_seed_cleaning(runtime, request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT
    runner.start_run.assert_not_called()


@pytest.mark.asyncio
async def test_start_seed_cleaning_route_missing_runner_aborts(
    tmp_path: Path,
) -> None:
    runtime = _build_runtime(None)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    request = enrichment_service_pb2.StartSeedCleaningRequest(
        seed_file=str(tmp_path / "seed.json"),
        data_dir=str(tmp_path),
    )

    with pytest.raises(RuntimeError, match="aborted"):
        await start_seed_cleaning(runtime, request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.asyncio
async def test_get_seed_cleaning_status_route_missing_data_dir_aborts() -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runtime = _build_runtime(runner)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    request = enrichment_service_pb2.GetSeedCleaningStatusRequest(data_dir="")

    with pytest.raises(RuntimeError, match="aborted"):
        await get_seed_cleaning_status(runtime, request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT
    runner.read_run_state.assert_not_called()


@pytest.mark.asyncio
async def test_get_seed_cleaning_status_route_missing_runner_aborts(
    tmp_path: Path,
) -> None:
    runtime = _build_runtime(None)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    request = enrichment_service_pb2.GetSeedCleaningStatusRequest(
        data_dir=str(tmp_path)
    )

    with pytest.raises(RuntimeError, match="aborted"):
        await get_seed_cleaning_status(runtime, request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.asyncio
async def test_enrichment_routes_seed_cleaning_rpcs_delegate_to_handlers(
    tmp_path: Path,
) -> None:
    runner = create_autospec(SeedCleaningRunner, instance=True)
    runner.start_run.return_value = review_cases_pb2.RunState(is_running=True)
    runner.read_run_state.return_value = review_cases_pb2.RunState(
        is_running=False, last_exit_code=0
    )
    routes = EnrichmentRoutes(_build_runtime(runner))
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    start_response = await routes.StartSeedCleaning(
        enrichment_service_pb2.StartSeedCleaningRequest(
            seed_file=str(tmp_path / "seed.json"),
            data_dir=str(tmp_path),
            no_fetch=True,
        ),
        context,
    )
    status_response = await routes.GetSeedCleaningStatus(
        enrichment_service_pb2.GetSeedCleaningStatusRequest(data_dir=str(tmp_path)),
        context,
    )

    assert start_response.run_state.is_running is True
    assert (
        status_response.run_state.is_running,
        status_response.run_state.last_exit_code,
    ) == (False, 0)
