from __future__ import annotations

import inspect
import logging

import observability
from observability.logging import ECHORA_LOGGERS
from observability.metrics import _HISTOGRAM_VIEWS


def _reset_telemetry_state(monkeypatch) -> None:
    monkeypatch.setattr(observability, "_telemetry_initialized", False)
    monkeypatch.setattr(observability, "_telemetry_init_signature", None)


def test_setup_telemetry_all_signals_enabled_initializes_every_pipeline(
    monkeypatch,
) -> None:
    _reset_telemetry_state(monkeypatch)
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(
        observability,
        "setup_logging",
        lambda *, level, service_name, environment, **_: calls.append(
            ("logging", (level, service_name, environment))
        ),
    )
    monkeypatch.setattr(
        observability,
        "setup_tracing",
        lambda *, service_name, endpoint, resource_attributes, **_: calls.append(
            ("tracing", (service_name, endpoint, resource_attributes))
        ),
    )
    monkeypatch.setattr(
        observability,
        "setup_metrics",
        lambda *, service_name, endpoint, resource_attributes, **_: calls.append(
            ("metrics", (service_name, endpoint, resource_attributes))
        ),
    )
    monkeypatch.setattr(
        observability,
        "instrument_grpc_client",
        lambda: calls.append(("grpc_client", True)),
    )
    monkeypatch.setattr(
        observability,
        "instrument_aiohttp_client",
        lambda: calls.append(("aiohttp_client", True)),
    )

    observability.setup_telemetry(
        service_name="echora-test-service",
        version="1.2.3",
        environment="development",
        endpoint="http://otel-collector:4317",
        log_level="DEBUG",
        enable_grpc_client_instrumentation=True,
        enable_aiohttp_client_instrumentation=True,
    )

    call_names = [name for name, _ in calls]
    assert call_names == [
        "logging",
        "tracing",
        "metrics",
        "grpc_client",
        "aiohttp_client",
    ]


def test_observability_package_exports_no_grpc_server_hook() -> None:
    assert "instrument_grpc_server" not in observability.__all__
    assert not hasattr(observability, "instrument_grpc_server")


def test_observability_package_offers_no_qdrant_client_auto_instrumentation() -> None:
    assert "instrument_qdrant_client" not in observability.__all__
    assert not hasattr(observability, "instrument_qdrant_client")
    assert (
        "enable_qdrant_client_instrumentation"
        not in inspect.signature(observability.setup_telemetry).parameters
    )


def test_histogram_views_batcher_histograms_have_explicit_buckets() -> None:
    names = {view._instrument_name for view in _HISTOGRAM_VIEWS}
    assert {
        "echora_batcher_queue_wait_seconds",
        "echora_batcher_batch_size",
    } <= names


def test_setup_telemetry_signals_turned_off_skips_their_pipelines(monkeypatch) -> None:
    _reset_telemetry_state(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(
        observability, "setup_logging", lambda **_: calls.append("logging")
    )
    monkeypatch.setattr(
        observability, "setup_tracing", lambda **_: calls.append("tracing")
    )
    monkeypatch.setattr(
        observability, "setup_metrics", lambda **_: calls.append("metrics")
    )

    observability.setup_telemetry(
        service_name="echora-test-service",
        version="1.2.3",
        environment="development",
        endpoint="http://otel-collector:4317",
        enable_logging=False,
        enable_tracing=False,
        enable_metrics=True,
    )

    assert calls == ["metrics"]


def test_setup_telemetry_repeated_calls_initializes_once(monkeypatch) -> None:
    _reset_telemetry_state(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(
        observability, "setup_logging", lambda **_: calls.append("logging")
    )
    monkeypatch.setattr(
        observability, "setup_tracing", lambda **_: calls.append("tracing")
    )
    monkeypatch.setattr(
        observability, "setup_metrics", lambda **_: calls.append("metrics")
    )
    monkeypatch.setattr(
        observability, "instrument_grpc_client", lambda: calls.append("grpc_client")
    )

    observability.setup_telemetry(
        service_name="echora-test-service",
        version="1.2.3",
        environment="development",
        endpoint="http://otel-collector:4317",
        enable_grpc_client_instrumentation=True,
    )
    observability.setup_telemetry(
        service_name="echora-test-service",
        version="1.2.3",
        environment="development",
        endpoint="http://otel-collector:4317",
        enable_grpc_client_instrumentation=True,
    )

    assert calls == ["logging", "tracing", "metrics", "grpc_client"]


def test_setup_standard_logging_clamps_third_party_loggers_and_keeps_echora_level() -> (
    None
):
    root = logging.getLogger()
    previous_root_level = root.level
    previous_handlers = list(root.handlers)
    previous_levels = {name: logging.getLogger(name).level for name in ECHORA_LOGGERS}
    try:
        root.handlers.clear()
        observability.setup_standard_logging(level="DEBUG")
        assert len(root.handlers) == 1
        assert root.level == logging.WARNING
        assert logging.getLogger("enrichment.pipeline.api_fetcher").isEnabledFor(
            logging.DEBUG
        )
        assert logging.getLogger("agent_service.main").isEnabledFor(logging.INFO)
        assert not logging.getLogger("websockets.client").isEnabledFor(logging.INFO)
        assert not logging.getLogger("zendriver.core.browser").isEnabledFor(
            logging.INFO
        )
        assert logging.getLogger("websockets.client").isEnabledFor(logging.WARNING)

        observability.setup_standard_logging(level="ERROR")
        assert root.level == logging.ERROR
        assert not logging.getLogger("enrichment_service").isEnabledFor(logging.WARNING)
        assert logging.getLogger("enrichment_service").isEnabledFor(logging.ERROR)
    finally:
        root.setLevel(previous_root_level)
        root.handlers[:] = previous_handlers
        for name, previous_level in previous_levels.items():
            logging.getLogger(name).setLevel(previous_level)
