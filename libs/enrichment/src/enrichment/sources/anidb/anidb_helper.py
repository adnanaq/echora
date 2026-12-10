#!/usr/bin/env python3
"""AniDB enrichment helper — XML API for anime, episodes, and characters.

Usage:
    # Fetch anime metadata
    python -m enrichment.sources.anidb.anidb_helper anime https://anidb.net/anime/69 anidb_anime.json

    # Fetch episodes
    python -m enrichment.sources.anidb.anidb_helper episodes https://anidb.net/anime/69 anidb_episodes.json

    # Fetch characters (live JSONL, cancel after N characters)
    python -m enrichment.sources.anidb.anidb_helper characters https://anidb.net/anime/69 anidb_characters.jsonl

    # Fetch all (anime + episodes + characters)
    python -m enrichment.sources.anidb.anidb_helper all https://anidb.net/anime/69 output_dir/
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import os
import re
import sys
import time
from typing import Any

import aiohttp
from common.config import CacheConfig, EnrichmentConfig, RedisConfig
from common.utils.jsonl_utils import append_jsonl
from enrichment.sources.anidb.anidb_character_crawler import fetch_anidb_characters
from enrichment.sources.anidb.anidb_mapper import (
    anime_from_anidb,
    character_from_anidb,
    episode_from_anidb,
)
from enrichment.sources.anidb.anidb_models import AniDBAnime
from enrichment.sources.anidb.anidb_xml_parser import parse_anime_xml
from enrichment.sources.base.base_helper import (
    BaseEnrichmentHelper,
    normalize_enrichment_payload,
)
from enrichment.sources.base.exceptions import (
    ServiceBlockedError,
    ServiceNetworkError,
    ServiceParseError,
)
from enrichment.sources.base.utils import sanitize_output_path
from http_cache import HTTPCacheManager, configure_cache

logger = logging.getLogger(__name__)

# AniDB's HTTP API answers an anime id it does not have with the body
# <error>Anime not found</error>.
_ANIME_NOT_FOUND = "anime not found"
# Why a lookup fails while banned: only cached answers can be read, and this
# one is not cached, so whether the anime exists is unknown.
_BANNED_NOT_CACHED = "banned and this anime is not cached"


class _ClientState:
    """AniDB state that belongs to the client rather than to one helper.

    ``ApiFetcher`` builds a fresh helper per anime, so anything kept on the
    instance is discarded before the next anime begins. Everything here was
    previously per-instance and therefore silently ineffective across a run:

    * ``ban_lifts_at`` - a banned client kept calling, once per anime.
    * ``last_request_at`` - the 2s minimum gap was only ever applied between
      retries of one anime, never between anime.
    * ``consecutive_failures`` - the error back-off reset on every anime.
    * ``lock`` - requests for different anime never queued behind each other,
      so a batch of 10 went out at once.

    AniDB rate limits and bans the client, not the object, so this is the
    boundary the limits actually apply to.
    """

    def __init__(self) -> None:
        """Start with no ban, no request history and no lock bound yet."""
        self.ban_lifts_at: float = 0.0
        self.last_request_at: float = 0.0
        self.consecutive_failures: int = 0
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def lock(self) -> asyncio.Lock:
        """Return the shared request lock, bound to the running event loop.

        Rebinds if the loop changed, since a lock is not portable between
        loops and the pipeline may run more than one over a process lifetime.

        Returns:
            The lock every AniDB request serialises on.
        """
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def reset(self) -> None:
        """Forget the ban, the request history and the failure streak."""
        self.ban_lifts_at = 0.0
        self.last_request_at = 0.0
        self.consecutive_failures = 0


_state = _ClientState()


def reset_client_state() -> None:
    """Clear process-wide AniDB state.

    For tests, and for an operator choosing to retry before a ban expires.
    """
    _state.reset()


class AniDBHelper(BaseEnrichmentHelper):
    """AniDB XML API enrichment helper.

    Handles HTTP transport, adaptive rate limiting, and circuit breaking.
    Delegates XML parsing to ``anidb_xml_parser`` and field mapping to
    ``anidb_mapper``.
    """

    def __init__(
        self,
        config: EnrichmentConfig,
        cache: HTTPCacheManager,
        *,
        cache_only: bool = False,
    ) -> None:
        """Initialise the AniDB helper with client metadata and resilience config.

        Args:
            config: The registered client name and version, and the rate
                limits and back-off to apply.
            cache: Supplies the HTTP session, cached when caching is on.
            cache_only: When True, serve only cached AniDB responses and return
                None on cache misses without calling AniDB over the network.
        """
        self._cache = cache
        self._cache_only = cache_only
        self.base_url = "http://api.anidb.net:9001/httpapi"
        self.client_name = config.anidb_client
        self.client_version = config.anidb_clientver
        self.protocol_version = config.anidb_protover

        self.session = None
        self._session_created_at: float = 0.0
        self._session_max_age = 300

        self.min_request_interval = config.anidb_min_request_interval
        self.max_request_interval = config.anidb_max_request_interval
        self.error_cooldown_base = config.anidb_error_cooldown_base
        self.max_retries = config.anidb_max_retries

        self.ban_cooldown = config.anidb_ban_cooldown
        # AniDB's minimum gap is kept by the cache's pacer, which waits only for
        # requests that reach AniDB; an answer from the cache does not wait.
        cache.network_request_pacer.set_minimum_seconds_between_requests(
            "anidb", self.min_request_interval
        )

    # =========================================================================
    # PUBLIC INTERFACE (BaseEnrichmentHelper contract)
    # =========================================================================

    async def fetch_all(
        self,
        ids: dict[str, str],
        offline_data: dict[str, Any],
        temp_dir: str | None = None,
        *,
        fetch_characters: bool = True,
        fetch_episodes: bool = True,
    ) -> dict[str, Any] | None:
        """Fetch all AniDB data for a single anime.

        Args:
            ids: Platform ID map. Must contain ``anidb_url``
            (e.g. ``"https://anidb.net/anime/69"``).
            offline_data: Original offline anime metadata from the seed database.
            temp_dir: Optional directory for intermediate JSONL output files.
            fetch_characters: When False, skip character fetching.
            fetch_episodes: When False, skip episode fetching.

        Returns:
            Dict with keys ``anime``, ``episodes``, and ``characters`` passed
            through ``normalize_enrichment_payload``, or None when the anime
            fetch fails.
        """
        anidb_url = ids.get("anidb_url")
        if not anidb_url:
            return None

        anime_output_path = (
            os.path.join(temp_dir, "anidb_anime.jsonl") if temp_dir else None
        )
        episodes_output_path = (
            os.path.join(temp_dir, "anidb_episodes.jsonl") if temp_dir else None
        )
        characters_output_path = (
            os.path.join(temp_dir, "anidb_characters.jsonl") if temp_dir else None
        )

        logger.info(f"Fetching AniDB data for: {anidb_url}")
        anime_dict, anime_model = await self._fetch_anime(
            anidb_url, output_path=anime_output_path
        )
        if not anime_dict or not anime_model:
            return None

        logger.info(f"AniDB anime fetched: {anime_dict.get('title', anidb_url)}")

        episodes_data: list[dict[str, Any]] = []
        if fetch_episodes:
            try:
                episodes_data = await self._fetch_episodes(
                    anime_model, output_path=episodes_output_path
                )
            except Exception as e:
                logger.warning(
                    f"Episode fetch failed, continuing without episodes: {e}"
                )

        characters_data: list[dict[str, Any]] = []
        if fetch_characters:
            try:
                characters_data = await self._fetch_characters(
                    anime_model, output_path=characters_output_path
                )
            except Exception as e:
                logger.warning(
                    f"Character fetch failed, continuing without characters: {e}"
                )

        logger.info(f"AniDB episodes fetched: {len(episodes_data)}")
        logger.info(f"AniDB characters fetched: {len(characters_data)}")

        return normalize_enrichment_payload(
            {
                "anime": anime_dict,
                "episodes": episodes_data,
                "characters": characters_data,
            }
        )

    # =========================================================================
    # PROTECTED FETCH METHODS
    # =========================================================================

    async def _fetch_anime(
        self,
        anidb_url: str,
        *,
        output_path: str | None = None,
    ) -> tuple[dict[str, Any] | None, AniDBAnime | None]:
        """Fetch XML, parse to AniDBAnime model, and map to canonical dict.

        Args:
            anidb_url: Original AniDB URL (e.g. ``"https://anidb.net/anime/69"``).
                The numeric ID is extracted from it for the API call, and the
                URL itself is passed to the mapper as the canonical source URL.
            output_path: If provided, write the canonical anime dict as a
                JSONL line to this file.

        Returns:
            Tuple of (canonical anime dict, AniDBAnime model). Both elements
            are None when AniDB has no such anime or the address names none.

        Raises:
            ServiceNetworkError: If the request fails after its retries.
            ServiceParseError: If AniDB's XML cannot be read.
        """
        match = re.search(r"/anime/(\d+)", anidb_url)
        if not match:
            logger.warning(f"Could not extract AniDB ID from URL: {anidb_url}")
            return None, None
        anidb_id = int(match.group(1))

        xml_content = await self._fetch_xml(anidb_id)
        if not xml_content:
            return None, None
        try:
            anime_model = parse_anime_xml(xml_content)
        except ValueError as error:
            raise ServiceParseError(service="anidb", cause=error) from error
        anime_dict = anime_from_anidb(anime_model, anidb_url=anidb_url)
        if output_path:
            append_jsonl(output_path, anime_dict)
        return anime_dict, anime_model

    async def _fetch_episodes(
        self,
        anime_model: AniDBAnime,
        *,
        output_path: str | None = None,
    ) -> list[dict[str, Any]]:
        """Map regular episodes from the parsed anime model (no network calls).

        Args:
            anime_model: Parsed AniDBAnime containing all episode elements.
            output_path: If provided, each mapped episode is appended as a
                JSONL line to this file.

        Returns:
            List of canonical episode dicts (regular episodes only;
            specials, credits, trailers, and parodies are excluded).
        """
        episodes = [
            ep
            for e in anime_model.episodes
            if (ep := episode_from_anidb(e)) is not None
        ]
        if output_path:
            for episode in episodes:
                append_jsonl(output_path, episode)
        return episodes

    async def _fetch_characters(
        self,
        anime_model: AniDBAnime,
        *,
        output_path: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch and map character data for the given anime.

        Args:
            anime_model: Parsed AniDBAnime containing character elements.
            output_path: If provided, each mapped character is appended as a
                JSONL line to this file.

        Returns:
            List of canonical character dicts.
        """
        xml_by_id = {c.id: c for c in anime_model.characters if c.id is not None}
        char_ids = list(xml_by_id.keys())

        characters: list[dict[str, Any]] = []

        async for char_id, page in fetch_anidb_characters(char_ids):
            xml_char = xml_by_id[char_id]
            char_dict = character_from_anidb(xml_char, page_data=page)
            characters.append(char_dict)
            if output_path:
                append_jsonl(output_path, char_dict)

        for char_model in anime_model.characters:
            if char_model.id is None:
                char_dict = character_from_anidb(char_model, page_data=None)
                characters.append(char_dict)
                if output_path:
                    append_jsonl(output_path, char_dict)

        return characters

    async def _fetch_xml(self, anidb_id: int) -> str | None:
        """Fetch the raw XML response from AniDB HTTP API.

        Args:
            anidb_id: AniDB numeric anime ID.

        Returns:
            Raw XML string, or None when AniDB has no such anime.
        """
        return await self._make_request({"request": "anime", "aid": anidb_id})

    # =========================================================================
    # BAN GATE
    # =========================================================================

    def _ban_remaining(self) -> float:
        """Seconds left on a standing AniDB ban, or 0 when not banned.

        Returns:
            Remaining cooldown in seconds.
        """
        return max(0.0, _state.ban_lifts_at - time.time())

    def _record_ban(self) -> None:
        """Latch a ban so no helper contacts AniDB until the cooldown expires."""
        _state.ban_lifts_at = time.time() + self.ban_cooldown
        logger.error(
            f"AniDB banned this client (555). Standing down for "
            f"{self.ban_cooldown:.0f}s across every helper in this process."
        )

    # =========================================================================
    # RATE LIMITING
    # =========================================================================

    async def _adaptive_rate_limit(self, is_retry: bool = False) -> None:
        """Slow down after failed requests, with exponential back-off.

        The normal gap between requests is kept by the cache's network
        request pacer, which waits only for requests that reach AniDB. This
        wait adds the back-off after failures, which grows with each failure in
        a row, up to ``max_request_interval``.

        Args:
            is_retry: When True, multiplies the back-off by 1.5 to add extra
                delay for retry attempts.
        """
        if _state.consecutive_failures == 0:
            _state.last_request_at = time.time()
            return
        error_multiplier = min(2**_state.consecutive_failures, 8)
        adaptive_interval = min(
            self.error_cooldown_base * error_multiplier, self.max_request_interval
        )
        if is_retry:
            adaptive_interval *= 1.5

        time_since_last = time.time() - _state.last_request_at
        if time_since_last < adaptive_interval:
            wait_time = adaptive_interval - time_since_last
            logger.info(f"Rate limiting: waiting {wait_time:.2f}s")
            await asyncio.sleep(wait_time)

        _state.last_request_at = time.time()

    # =========================================================================
    # HTTP SESSION
    # =========================================================================

    async def _ensure_session_health(self) -> None:
        """Ensure an active HTTP session exists, recreating it if expired."""
        current_time = time.time()
        if (
            self.session is None
            or current_time - self._session_created_at > self._session_max_age
        ):
            if self.session:
                await self.session.close()

            headers = {
                "Accept-Encoding": "gzip, deflate",
                "User-Agent": f"{self.client_name}/{self.client_version}",
                "Accept": "application/xml, text/xml",
                "Connection": "keep-alive",
                "Cache-Control": "no-cache",
            }
            connector = aiohttp.TCPConnector(
                limit=2,
                limit_per_host=1,
                ttl_dns_cache=300,
                use_dns_cache=True,
                keepalive_timeout=60,
                enable_cleanup_closed=True,
            )
            self.session = self._cache.get_aiohttp_session(
                "anidb",
                timeout=aiohttp.ClientTimeout(total=60, connect=30),
                headers=headers,
                connector=connector,
            )
            self._session_created_at = current_time

    async def _make_request(self, params: dict[str, Any]) -> str | None:
        """Serialise requests through a lock and delegate to retry logic.

        Args:
            params: AniDB API query parameters.

        Returns:
            Decoded response content, or None when AniDB has no such anime.
        """
        async with _state.lock():
            return await self._make_request_with_retry(params)

    async def _make_request_with_retry(self, params: dict[str, Any]) -> str | None:
        """Make a request with exponential back-off retry and circuit breaker checks.

        Args:
            params: AniDB API query parameters.

        A failed attempt is retried after a growing wait; "Anime not found" is
        an answer, not a failure, so it returns at once.

        Returns:
            Decoded response content, or None when AniDB has no such anime.

        Raises:
            ServiceNetworkError: After all retry attempts are exhausted.
            ServiceBlockedError: If AniDB bans this client, or a ban is active
                and the answer is not cached.
        """
        last_exception = None

        # Checked once per call rather than per attempt: nothing inside the
        # loop can lift a ban, and a 555 raises out of it immediately. While
        # banned the request still runs, restricted to the cache, so responses
        # already stored stay readable; a miss comes back as no data without
        # calling a service that has refused us.
        if self._cache_only or self._ban_remaining() > 0:
            await self._ensure_session_health()
            return await self._make_single_request(params, 0, cache_only=True)

        for attempt in range(self.max_retries + 1):
            try:
                is_retry = attempt > 0
                await self._adaptive_rate_limit(is_retry=is_retry)
                await self._ensure_session_health()

                result = await self._make_single_request(params, attempt)
            except ServiceBlockedError:
                # Retrying a ban is what deepens it, and the gate above means
                # every later anime stops before it reaches the network.
                raise
            except Exception as e:
                last_exception = e
                _state.consecutive_failures += 1
                if attempt < self.max_retries:
                    wait = (2**attempt) + (time.time() % 1)
                    logger.warning(f"Request exception, retrying in {wait:.2f}s: {e}")
                    await asyncio.sleep(wait)
                else:
                    logger.exception(
                        f"Request failed after {self.max_retries + 1} attempts"
                    )
            else:
                _state.consecutive_failures = 0
                return result

        if isinstance(last_exception, ServiceNetworkError):
            raise last_exception
        raise ServiceNetworkError(
            service="anidb", cause=last_exception or "no request attempted"
        )

    async def _make_single_request(
        self, params: dict[str, Any], attempt: int, *, cache_only: bool = False
    ) -> str | None:
        """Make a single HTTP request to the AniDB API.

        Handles gzip decompression and AniDB-specific error status codes
        (503 service unavailable, 555 banned).

        A ban arrives two ways. HTTP 555 is the documented one. In practice
        AniDB also answers HTTP 200 with ``<error code="500">banned</error>``
        when the daily request volume is exceeded, which is the form seen in
        the wild; both record the ban so the client stands down. The body
        ``<error>Anime not found</error>`` returns None: the anime does not
        exist. Any other error body or status is a failed request.

        Args:
            params: AniDB API query parameters.
            attempt: Zero-based attempt number (used for debug logging).
            cache_only: Serve from the HTTP cache and never call AniDB. Used
                while banned, so stored responses stay readable. A miss comes
                back as 504.

        Returns:
            Decoded XML string, or None when AniDB has no such anime.

        Raises:
            RuntimeError: If the session has not been initialised.
            ServiceBlockedError: On HTTP 555, on an HTTP 200 body reporting a
                ban, or on a cache miss while banned.
            ServiceNetworkError: On any other error status or error body.
        """
        request_params = {
            **params,
            "client": self.client_name,
            "clientver": self.client_version,
            "protover": self.protocol_version,
        }

        if self.session is None:
            raise RuntimeError("Session not initialized")

        cache_only_header = (
            {"headers": {"Cache-Control": "only-if-cached"}} if cache_only else {}
        )
        async with self.session.get(
            self.base_url, params=request_params, **cache_only_header
        ) as response:
            if cache_only and response.status == 504:
                if self._cache_only:
                    return None
                raise ServiceBlockedError(_BANNED_NOT_CACHED, service="anidb")
            if response.status == 200:
                return self._parse_ok_response(await response.read(), params)

            elif response.status == 555:
                self._record_ban()
                raise ServiceBlockedError(
                    "banned/blocked (555) — serious rate limit violation",
                    service="anidb",
                )

            else:
                raise ServiceNetworkError(
                    service="anidb", cause=f"HTTP {response.status}"
                )

    def _parse_ok_response(self, content: bytes, params: dict[str, Any]) -> str | None:
        if content.startswith(b"\x1f\x8b"):
            content = gzip.decompress(content)
        text = self._decode_content(content)
        if text and not text.strip().startswith("<error"):
            return text
        error_text = (text or "").lower()
        if "banned" in error_text:
            self._record_ban()
            raise ServiceBlockedError(
                "banned — daily request volume exceeded",
                service="anidb",
            )
        if _ANIME_NOT_FOUND in error_text:
            logger.warning(f"AniDB anime not found: {params}")
            return None
        raise ServiceNetworkError(
            service="anidb", cause=f"error response: {(text or '')[:200]}"
        )

    def _decode_content(self, content: bytes) -> str | None:
        """Decode raw response bytes using UTF-8 with latin-1 fallback.

        Args:
            content: Raw bytes from the HTTP response body.

        Returns:
            Decoded string, or None if all encodings fail.
        """
        for encoding in ("utf-8", "latin-1"):
            try:
                return content.decode(encoding)
            except UnicodeDecodeError:
                continue
        logger.error("Failed to decode AniDB response content")  # pragma: no cover
        return None  # pragma: no cover

    # =========================================================================
    # CONTEXT MANAGER
    # =========================================================================

    async def close(self) -> None:
        """Close and release the internal HTTP session."""
        if self.session:
            try:
                await self.session.close()
            except Exception as e:
                logger.warning(f"Error closing AniDB session: {e}")
            finally:
                self.session = None
                self._session_created_at = 0


# =============================================================================
# CLI TEST DRIVER
# =============================================================================


def _write_json(path: str, data: object) -> None:  # pragma: no cover
    safe = sanitize_output_path(path)
    with open(safe, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved to {safe}")


async def main() -> int:  # pragma: no cover
    """CLI entrypoint for inspecting AniDB data fetching."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="Fetch data from AniDB HTTP API")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_anime = sub.add_parser("anime", help="Fetch anime metadata")
    p_anime.add_argument(
        "anidb_url", help="AniDB anime URL (e.g. https://anidb.net/anime/69)"
    )
    p_anime.add_argument("output_file", help="Output JSON file")
    p_anime.add_argument(
        "--save-xml",
        type=str,
        nargs="?",
        const="",
        default=None,
        help="Also save raw XML (default: anidb_{id}_raw.xml)",
    )

    p_eps = sub.add_parser("episodes", help="Fetch regular episodes")
    p_eps.add_argument(
        "anidb_url", help="AniDB anime URL (e.g. https://anidb.net/anime/69)"
    )
    p_eps.add_argument("output_file", help="Output JSON file")

    p_chars = sub.add_parser("characters", help="Fetch character data")
    p_chars.add_argument(
        "anidb_url", help="AniDB anime URL (e.g. https://anidb.net/anime/69)"
    )
    p_chars.add_argument(
        "output_file",
        help="Output JSONL file (written live as each character is fetched)",
    )

    p_all = sub.add_parser("all", help="Fetch anime, episodes, and characters")
    p_all.add_argument(
        "anidb_url", help="AniDB anime URL (e.g. https://anidb.net/anime/69)"
    )
    p_all.add_argument(
        "output_dir",
        help="Directory to write anidb_anime.json, anidb_episodes.json, anidb_characters.json",
    )

    args = parser.parse_args()
    helper = AniDBHelper(
        EnrichmentConfig(), configure_cache(CacheConfig(), RedisConfig())
    )

    try:
        anime_dict, anime_model = await helper._fetch_anime(args.anidb_url)
        if not anime_dict or not anime_model:
            logger.error(f"No data returned for: {args.anidb_url}")
            return 1

        if args.cmd == "anime":
            if args.save_xml is not None:
                match = re.search(r"/anime/(\d+)", args.anidb_url)
                if match:
                    xml_response = await helper._fetch_xml(int(match.group(1)))
                    if xml_response:
                        xml_path = args.save_xml or f"anidb_{match.group(1)}_raw.xml"
                        with open(
                            sanitize_output_path(xml_path), "w", encoding="utf-8"
                        ) as f:
                            f.write(xml_response)
                        logger.info(f"Raw XML saved to {xml_path}")
            _write_json(args.output_file, anime_dict)

        elif args.cmd == "episodes":
            episodes = await helper._fetch_episodes(anime_model)
            _write_json(args.output_file, episodes)

        elif args.cmd == "characters":
            await helper._fetch_characters(anime_model, output_path=args.output_file)

        elif args.cmd == "all":
            os.makedirs(args.output_dir, exist_ok=True)
            episodes = await helper._fetch_episodes(anime_model)
            characters = await helper._fetch_characters(anime_model)
            _write_json(os.path.join(args.output_dir, "anidb_anime.json"), anime_dict)
            _write_json(os.path.join(args.output_dir, "anidb_episodes.json"), episodes)
            _write_json(
                os.path.join(args.output_dir, "anidb_characters.json"), characters
            )

    except KeyboardInterrupt:
        return 1
    else:
        return 0
    finally:
        await helper.close()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(asyncio.run(main()))
