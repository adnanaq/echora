"""Start and run the enrichment_service gRPC process.

This module owns application bootstrap for enrichment_service:
it configures logging, builds runtime dependencies, registers the gRPC
service and health checks, and starts the server loop.
"""

from __future__ import annotations

import asyncio
import logging
import signal

import grpc
from common.config import Settings, get_settings
from enrichment.sources.base.browser import configure_browser_pool
from enrichment_proto.v1 import enrichment_service_pb2_grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from http_cache import close_cache
from observability import setup_telemetry

from .routes import EnrichmentRoutes
from .runtime import EnrichmentRuntime, build_runtime

logger = logging.getLogger(__name__)


def _setup_observability(settings) -> None:
    if not settings.observability.otel_enabled:
        logging.basicConfig(
            level=getattr(logging, settings.service.log_level.upper(), logging.INFO),
            format=settings.service.log_format,
        )
        return

    setup_telemetry(
        service_name="echora-enrichment-service",
        version=settings.service.api_version,
        environment=settings.environment.value,
        endpoint=settings.observability.otel_exporter_otlp_endpoint,
        log_level=settings.service.log_level,
        enable_logging=settings.observability.otel_enable_logging,
        enable_tracing=settings.observability.otel_enable_tracing,
        enable_metrics=settings.observability.otel_enable_metrics,
        enable_grpc_client_instrumentation=(
            settings.observability.otel_enable_grpc_client_instrumentation
        ),
        enable_aiohttp_client_instrumentation=(
            settings.observability.otel_enable_aiohttp_client_instrumentation
        ),
        enable_redis_instrumentation=(
            settings.observability.otel_enable_redis_instrumentation
        ),
    )


def _register_sigterm_shutdown(
    server: grpc.aio.Server,
    *,
    grace: int = 5,
    loop: asyncio.AbstractEventLoop | None = None,
) -> None:
    """Register a SIGTERM handler that initiates graceful shutdown.

    Args:
        server: Running gRPC server instance to stop when SIGTERM is received.
        grace: Grace period in seconds passed to ``server.stop``.
        loop: Event loop used to register the signal handler. When omitted, the
            current running loop is used.
    """
    if loop is None:
        loop = asyncio.get_running_loop()

    _shutdown_task: asyncio.Task[None] | None = None

    def _handle_sigterm() -> None:
        nonlocal _shutdown_task
        if _shutdown_task is None or _shutdown_task.done():
            _shutdown_task = asyncio.create_task(server.stop(grace=grace))

    try:
        loop.add_signal_handler(signal.SIGTERM, _handle_sigterm)
    except NotImplementedError:
        logger.warning("SIGTERM handler is not supported on this platform")
    except RuntimeError:
        logger.warning("Unable to register SIGTERM handler without a running loop")


async def _close_page_fetchers(runtime: EnrichmentRuntime) -> None:
    """Close open transport sessions held by registered provider fetchers.

    Args:
        runtime: Enrichment runtime owning the registered page fetchers.
    """
    for page_fetcher in runtime.page_fetchers.values():
        await page_fetcher.close()


def _configure_browser_pool(settings: Settings) -> None:
    """Apply the configured concurrent browser cap to the enrichment browser pool.

    Args:
        settings: Application settings containing the enrichment browser pool limit.
    """
    max_browsers = settings.enrichment.enrichment_max_concurrent_browsers
    configure_browser_pool(max_browsers)
    logger.info(
        "Configured browser pool limit: max_concurrent_browsers=%d", max_browsers
    )


async def serve() -> None:
    """Start the enrichment_service gRPC server.

    This function builds runtime dependencies, registers gRPC handlers and
    health checks, and blocks until termination.

    Returns:
        None. This coroutine runs until the server receives termination.
    """
    settings = get_settings()
    # 1. Initialize Telemetry (MUST BE FIRST)
    _setup_observability(settings)
    _configure_browser_pool(settings)

    runtime = await build_runtime(settings)

    # 2. Configure server with interceptors
    interceptors = []
    if (
        settings.observability.otel_enabled
        and settings.observability.otel_enable_grpc_server_instrumentation
    ):
        from observability import AioServerInterceptor

        interceptors.append(AioServerInterceptor())

    server = grpc.aio.server(
        interceptors=interceptors,
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
        compression=grpc.Compression.Gzip,
    )

    servicer = EnrichmentRoutes(runtime=runtime)
    enrichment_service_pb2_grpc.add_EnrichmentServiceServicer_to_server(
        servicer, server
    )

    health_servicer = health.aio.HealthServicer()  # ty: ignore[unresolved-attribute]
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    await health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
    await health_servicer.set(
        "enrichment_service.v1.EnrichmentService",
        health_pb2.HealthCheckResponse.SERVING,
    )

    host = settings.service.enrichment_service_host
    port = settings.service.enrichment_service_port
    bind = f"{host}:{port}"
    server.add_insecure_port(bind)
    logger.info(f"Starting enrichment_service gRPC server on {bind}")

    try:
        await server.start()
        _register_sigterm_shutdown(server, grace=5)
        await server.wait_for_termination()
    finally:
        logger.info("Shutting down enrichment_service gRPC server")
        await server.stop(grace=5)
        await _close_page_fetchers(runtime)
        await close_cache()
        from observability import stop_logging

        stop_logging()


if __name__ == "__main__":
    asyncio.run(serve())
