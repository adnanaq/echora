"""
Parallel API fetcher for anime enrichment.
Fetches data from all APIs concurrently using existing helpers.
Reduces API fetching from 30-60s sequential to 5-10s parallel.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, ClassVar

from common.config import EnrichmentConfig
from enrichment.sources.anidb.anidb_helper import AniDBHelper
from enrichment.sources.anilist.anilist_helper import AniListHelper
from enrichment.sources.anime_planet.anime_planet_helper import AnimePlanetHelper
from enrichment.sources.animeschedule.animeschedule_helper import AnimescheduleHelper
from enrichment.sources.anisearch.anisearch_helper import AniSearchHelper
from enrichment.sources.base.base_helper import (
    BaseEnrichmentHelper,
    normalize_enrichment_payload,
)
from enrichment.sources.kitsu.kitsu_helper import KitsuHelper
from enrichment.sources.mal.mal_helper import MalHelper
from http_cache import HTTPCacheManager
from opentelemetry import metrics as otel_metrics
from opentelemetry import trace as otel_trace

logger = logging.getLogger(__name__)

_tracer = otel_trace.get_tracer("echora.enrichment")
_meter = otel_metrics.get_meter("echora.enrichment")
_api_duration = _meter.create_histogram(
    "echora_enrichment_api_duration_seconds",
    unit="s",
    description="External API fetch duration per service",
)
_api_requests = _meter.create_counter(
    "echora_enrichment_api_requests_total",
    description="Total external API fetch attempts by service and status",
)


# Builds one source's helper from the pipeline's config and cache.
type HelperFactory = Callable[
    [EnrichmentConfig, HTTPCacheManager], BaseEnrichmentHelper
]


class ApiFetcher:
    """Fetch data from all anime APIs in parallel.

    Implements graceful degradation — continues with partial data if individual APIs fail.
    """

    _REGISTRY: ClassVar[dict[str, HelperFactory]] = {
        "anilist": lambda config, cache: AniListHelper(cache),
        "kitsu": lambda config, cache: KitsuHelper(cache),
        "anidb": AniDBHelper,
        "anime_planet": lambda config, cache: AnimePlanetHelper(),
        "anisearch": lambda config, cache: AniSearchHelper(),
        "animeschedule": lambda config, cache: AnimescheduleHelper(
            cache, config.animeschedule_token
        ),
        "mal": lambda config, cache: MalHelper(),
    }

    def __init__(
        self,
        config: EnrichmentConfig,
        cache: HTTPCacheManager,
        *,
        helper_factories: dict[str, HelperFactory] | None = None,
    ):
        """Initialize the parallel API fetcher.

        Args:
            config: Passed to helpers that need it, such as AniDB's credentials.
            cache: Passed to helpers that make HTTP requests.
            helper_factories: Service name to helper factory, replacing the
                built-in registry.
        """
        self.config = config
        self.cache = cache
        self._factories = helper_factories or self._REGISTRY

        # Track API performance
        self.api_timings: dict[str, float] = {}
        self.api_errors: dict[str, str] = {}

    @staticmethod
    def _should_include(
        service: str,
        only: list[str] | None,
        skip: list[str] | None,
    ) -> bool:
        """Return True if service should be fetched given only/skip filter lists."""
        if only:
            return service in only
        if skip:
            return service not in skip
        return True

    def _build_helpers(
        self,
        skip_services: list[str] | None = None,
        only_services: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a fresh helper instance per service for a single fetch run."""
        return {
            name: build(self.config, self.cache)
            for name, build in self._factories.items()
            if self._should_include(name, only_services, skip_services)
        }

    async def fetch_all_data(
        self,
        ids: dict[str, str],
        offline_data: dict[str, Any],
        temp_dir: str | None = None,
        skip_services: list[str] | None = None,
        only_services: list[str] | None = None,
        *,
        fetch_characters: bool = True,
        fetch_episodes: bool = True,
    ) -> dict[str, Any]:
        """Fetch data from multiple anime APIs concurrently with optional service filtering.

        Args:
            ids: Platform-key → ID/URL map (e.g. ``"mal_url"``, ``"anilist_url"``, ``"kitsu_url"``).
            offline_data: Original offline anime metadata; used as input/fallback by some fetchers.
            temp_dir: Directory where per-service JSONL files are written when provided.
            skip_services: Services to omit. Ignored when ``only_services`` is set.
            only_services: Exclusive allowlist; takes precedence over ``skip_services``.
            fetch_characters: When False, skip character fetching across all sources.
            fetch_episodes: When False, skip episode fetching across all sources.

        Returns:
            Mapping of service name → fetched result dict, or ``None`` for failed/timed-out services.
        """
        self.api_timings = {}
        self.api_errors = {}

        helpers = self._build_helpers(
            skip_services=skip_services, only_services=only_services
        )

        if only_services:
            logger.debug(f"Only fetching services: {only_services}")
        elif skip_services:
            logger.debug(f"Skipping services: {skip_services}")

        start_time = time.time()
        tasks: list[tuple[str, Any]] = [
            (
                name,
                self._fetch_service(
                    name,
                    helper,
                    ids,
                    offline_data,
                    temp_dir,
                    fetch_characters=fetch_characters,
                    fetch_episodes=fetch_episodes,
                ),
            )
            for name, helper in helpers.items()
        ]

        try:
            results = await self._gather(tasks)
        finally:
            for helper in helpers.values():
                if hasattr(helper, "close"):
                    await helper.close()

        results = {
            name: normalize_enrichment_payload(result) if result is not None else None
            for name, result in results.items()
        }

        elapsed = time.time() - start_time
        self._log_performance_metrics(elapsed, is_single_service=len(helpers) == 1)

        return results

    async def _fetch_with_telemetry(self, service: str, coro: Any) -> Any:
        """Wrap an API fetch coroutine with a child span and per-service metrics.

        Records a CLIENT span named ``enrichment.api.<service>`` and increments
        ``echora_enrichment_api_requests_total`` / ``echora_enrichment_api_duration_seconds``
        regardless of whether the fetch succeeded, returned no data, or timed out.
        """
        with _tracer.start_as_current_span(
            f"enrichment.api.{service}",
            kind=otel_trace.SpanKind.CLIENT,
            attributes={"api.service": service},
        ) as span:
            _start = time.perf_counter()
            result: Any = None
            try:
                result = await coro
            except Exception as exc:
                span.set_status(otel_trace.StatusCode.ERROR, str(exc))
                raise
            else:
                if result is None:
                    span.set_status(
                        otel_trace.StatusCode.ERROR,
                        f"{service} returned no data",
                    )
                return result
            finally:
                _api_duration.record(time.perf_counter() - _start, {"service": service})
                _api_requests.add(
                    1,
                    {
                        "service": service,
                        "status": "success" if result is not None else "error",
                    },
                )

    async def _fetch_service(
        self,
        name: str,
        helper: Any,
        ids: dict[str, str],
        offline_data: dict[str, Any],
        temp_dir: str | None,
        *,
        fetch_characters: bool = True,
        fetch_episodes: bool = True,
    ) -> dict[str, Any] | None:
        """Generic fetcher for any registered service."""
        try:
            start = time.time()
            result = await self._fetch_with_telemetry(
                name,
                helper.fetch_all(
                    ids,
                    offline_data,
                    temp_dir,
                    fetch_characters=fetch_characters,
                    fetch_episodes=fetch_episodes,
                ),
            )
            self.api_timings[name] = time.time() - start
        except Exception as e:
            logger.exception(f"API {name} fetch failed")
            self.api_errors[name] = str(e)
            return None
        else:
            return result

    async def _gather(self, tasks: list[tuple[str, Any]]) -> dict[str, Any]:
        """Run named coroutines concurrently and collect results with graceful degradation."""
        results: dict[str, Any] = {}
        task_names = [name for name, _ in tasks]
        coroutines = [coro for _, coro in tasks]

        task_results = await asyncio.gather(*coroutines, return_exceptions=True)

        for i, result in enumerate(task_results):
            name = task_names[i]
            if isinstance(result, Exception):
                logger.error(f"API {name} failed with error: {result}")
                results[name] = None
                self.api_errors[name] = str(result)
            else:
                results[name] = result
                if result:
                    logger.debug(f"API {name} completed successfully")
                else:
                    logger.warning(f"API {name} returned empty result")

        return results

    def _log_performance_metrics(
        self, total_time: float, *, is_single_service: bool = False
    ) -> None:
        """Log per-service timings, errors, and overall success rate in one line.

        Args:
            total_time: Total elapsed seconds for the parallel fetch.
            is_single_service: Emit summary at DEBUG when only one provider ran.
        """
        total_apis = len(self.api_timings) + len(self.api_errors)
        timings = ", ".join(
            f"{api}={timing:.2f}s" for api, timing in self.api_timings.items()
        )
        summary = (
            f"Fetched {len(self.api_timings)}/{total_apis} APIs in {total_time:.2f}s"
        )
        if timings:
            summary = f"{summary} ({timings})"
        log_fn = logger.debug if is_single_service else logger.info
        log_fn(summary)

        if self.api_errors:
            errors = ", ".join(
                f"{api}={error}" for api, error in self.api_errors.items()
            )
            logger.warning(f"API errors: {errors}")

    async def __aenter__(self) -> ApiFetcher:
        """Enter async context."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        return False
