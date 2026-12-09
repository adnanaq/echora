from __future__ import annotations

import asyncio
import logging
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest
from common.config import EnrichmentConfig
from enrichment.sources.base.page_fetcher import PageFetcher
from enrichment_service import main
from enrichment_service.runtime import EnrichmentRuntime
from http_cache import HTTPCacheManager


def test_setup_observability_calls_telemetry_bootstrap(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def _fake_setup_telemetry(**kwargs) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(main, "setup_telemetry", _fake_setup_telemetry)

    settings = SimpleNamespace(
        service=SimpleNamespace(api_version="1.0.0", log_level="DEBUG"),
        observability=SimpleNamespace(
            otel_enabled=True,
            otel_exporter_otlp_endpoint="http://otel:4317",
            otel_enable_metrics=True,
            otel_enable_tracing=True,
            otel_enable_logging=True,
            otel_enable_grpc_server_instrumentation=True,
            otel_enable_grpc_client_instrumentation=True,
            otel_enable_aiohttp_client_instrumentation=True,
            otel_enable_redis_instrumentation=False,
        ),
        environment=SimpleNamespace(value="staging"),
    )

    main._setup_observability(settings)

    assert captured["service_name"] == "echora-enrichment-service"
    assert captured["environment"] == "staging"
    assert captured["endpoint"] == "http://otel:4317"
    assert captured["enable_aiohttp_client_instrumentation"] is True
    assert "enable_grpc_server_instrumentation" not in captured


def test_setup_observability_otel_disabled_configures_standard_logging() -> None:
    settings = SimpleNamespace(
        service=SimpleNamespace(
            log_level="INFO",
            log_format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        ),
        observability=SimpleNamespace(otel_enabled=False),
    )

    with patch.object(
        main, "setup_standard_logging", autospec=True
    ) as setup_standard_logging:
        main._setup_observability(settings)

    setup_standard_logging.assert_called_once_with(
        level="INFO",
        log_format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


class _FakeLoop:
    def __init__(self) -> None:
        self.handlers: dict[signal.Signals, object] = {}

    def add_signal_handler(self, sig: signal.Signals, callback: object) -> None:
        self.handlers[sig] = callback


@pytest.mark.asyncio
async def test_register_sigterm_shutdown_stops_server_with_grace() -> None:
    server = AsyncMock()
    loop = _FakeLoop()

    main._register_sigterm_shutdown(server, grace=5, loop=loop)

    assert signal.SIGTERM in loop.handlers

    callback = loop.handlers[signal.SIGTERM]
    callback()
    await asyncio.sleep(0)

    server.stop.assert_awaited_once_with(grace=5)


@pytest.mark.asyncio
async def test_close_page_fetchers_closes_every_registered_fetcher() -> None:
    first_fetcher = create_autospec(PageFetcher, instance=True)
    second_fetcher = create_autospec(PageFetcher, instance=True)
    runtime = EnrichmentRuntime(
        default_file_path="db.json",
        output_dir="out",
        enrichment=EnrichmentConfig(),
        cache=create_autospec(HTTPCacheManager, instance=True),
        page_fetchers={"anilist": first_fetcher, "kitsu": second_fetcher},
    )

    await main._close_page_fetchers(runtime)

    first_fetcher.close.assert_awaited_once()
    second_fetcher.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_serve_configures_browser_pool_from_settings(monkeypatch, caplog) -> None:
    """Confirm serve() applies enrichment_max_concurrent_browsers at startup."""
    fake_settings = SimpleNamespace(
        environment=SimpleNamespace(value="development"),
        observability=SimpleNamespace(
            otel_enabled=False,
            otel_enable_grpc_server_instrumentation=False,
        ),
        service=SimpleNamespace(
            enrichment_service_host="127.0.0.1",
            enrichment_service_port=0,
            log_level="INFO",
            log_format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            api_version="0.1.0",
        ),
        enrichment=SimpleNamespace(enrichment_max_concurrent_browsers=3),
    )
    fake_server = MagicMock()
    fake_server.add_insecure_port = MagicMock()
    fake_server.start = AsyncMock()
    fake_server.wait_for_termination = AsyncMock()
    fake_server.stop = AsyncMock()
    fake_runtime = EnrichmentRuntime(
        default_file_path="db.json",
        output_dir="out",
        enrichment=EnrichmentConfig(enrichment_max_concurrent_browsers=3),
        cache=create_autospec(HTTPCacheManager, instance=True),
        page_fetchers={},
    )
    configure_pool_mock = MagicMock()

    monkeypatch.setattr(main, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(main, "configure_browser_pool", configure_pool_mock)
    monkeypatch.setattr(main, "build_runtime", AsyncMock(return_value=fake_runtime))
    monkeypatch.setattr(main.grpc.aio, "server", lambda **_kwargs: fake_server)
    monkeypatch.setattr(main, "close_cache", AsyncMock())

    with caplog.at_level(logging.INFO, logger=main.__name__):
        await main.serve()

    configure_pool_mock.assert_called_once_with(3)
    assert "Configured browser pool limit: max_concurrent_browsers=3" in caplog.messages
