#!/usr/bin/env python3
"""Kitsu data fetcher for the AI enrichment pipeline."""

import asyncio
import logging
import os
import sys
from contextlib import nullcontext
from types import TracebackType
from typing import Any, cast

import aiohttp
from common.config import CacheConfig, RedisConfig
from common.models.anime import ThemeEntry
from common.utils.retry import retry_with_backoff
from enrichment.sources.base.base_helper import (
    BaseEnrichmentHelper,
    normalize_enrichment_payload,
)
from enrichment.sources.base.exceptions import ServiceNetworkError, ServiceNotFoundError
from enrichment.sources.base.framework.repository import FileRepository, NullRepository
from enrichment.sources.base.network_errors import is_aiohttp_network_error
from http_cache import HTTPCacheManager, configure_cache

from .kitsu_mapper import (
    anime_from_kitsu,
    character_from_kitsu,
    episode_from_kitsu,
)
from .kitsu_models import (
    KitsuAnime,
    KitsuAnimeographyEntry,
    KitsuCategory,
    KitsuCharacter,
    KitsuCharacterVoice,
    KitsuEpisode,
    KitsuGenre,
    KitsuMapping,
    KitsuMediaCharacter,
    KitsuPerson,
    KitsuProduction,
)

logger = logging.getLogger(__name__)

_PAGE_SIZE = 20
_INTER_PAGE_SLEEP_S = 0.1
_CHARACTER_CONCURRENCY = 5


class KitsuHelper(BaseEnrichmentHelper):
    """Helper for Kitsu data fetching in AI enrichment pipeline."""

    def __init__(self, cache: HTTPCacheManager) -> None:
        """Initialize Kitsu helper.

        Args:
            cache: Supplies the HTTP sessions, cached when caching is on.
        """
        self.base_url = "https://kitsu.io/api/edge"
        self._cache = cache

    async def fetch_all(
        self,
        ids: dict[str, str],
        offline_data: dict[str, Any],
        temp_dir: str | None = None,
        *,
        fetch_characters: bool = True,
        fetch_episodes: bool = True,
    ) -> dict[str, Any] | None:
        """Fetch canonical anime, episodes, and characters from Kitsu.

        Args:
            ids: Dictionary of validated platform IDs/URLs. Must contain 'kitsu_url'.
            offline_data: The original offline anime metadata.
            temp_dir: Optional directory for intermediate JSONL storage.
            fetch_characters: When False, skip character fetching.
            fetch_episodes: When False, skip episode fetching.

        Returns:
            ``{"anime": dict, "episodes": list, "characters": list}``, or ``None``
            when Kitsu has no such anime. An episode or character failure leaves
            that list empty.

        Raises:
            ServiceNetworkError: If the anime request fails.
            aiohttp.ClientError: If resolving a slug address fails.
        """
        kitsu_url = ids.get("kitsu_url")
        if not kitsu_url:
            return None

        raw_id = kitsu_url.rstrip("/").split("/")[-1]
        try:
            numeric_id = int(raw_id)
        except ValueError:
            # Slug — resolve to numeric ID first
            logger.info(f"Resolving Kitsu slug '{raw_id}' to numeric ID...")
            data = await self._make_request("/anime", params={"filter[slug]": raw_id})
            if not data.get("data"):
                logger.warning(f"No Kitsu anime found for slug: {raw_id}")
                return None
            numeric_id = int(data["data"][0]["id"])
            logger.info(f"Resolved slug '{raw_id}' to ID {numeric_id}")

        logger.debug(f"Fetching Kitsu data for: {numeric_id}")
        anime_path = os.path.join(temp_dir, "kitsu_anime.jsonl") if temp_dir else None
        episodes_path = (
            os.path.join(temp_dir, "kitsu_episodes.jsonl") if temp_dir else None
        )
        characters_path = (
            os.path.join(temp_dir, "kitsu_characters.jsonl") if temp_dir else None
        )

        async with self._cache.get_aiohttp_session(
            "kitsu", timeout=aiohttp.ClientTimeout(total=30)
        ) as session:
            # Fetch anime first: episode pages are addressed by the anime's slug.
            fetched = await self._fetch_anime_with_slug(
                numeric_id, output_path=anime_path, session=session
            )
            if not fetched:
                logger.warning(f"Kitsu returned no anime for ID {numeric_id}")
                return None
            canonical_anime, anime_slug = fetched

            async def _empty() -> list:
                return []

            canonical_episodes, canonical_characters = await asyncio.gather(
                self.fetch_episodes(
                    numeric_id,
                    anime_slug=anime_slug,
                    output_path=episodes_path,
                    session=session,
                )
                if fetch_episodes
                else _empty(),
                self.fetch_characters(
                    numeric_id, output_path=characters_path, session=session
                )
                if fetch_characters
                else _empty(),
                return_exceptions=True,
            )

        if isinstance(canonical_episodes, BaseException):
            logger.error(
                f"Kitsu episodes fetch failed for ID {numeric_id}: {canonical_episodes}"
            )
            canonical_episodes = []
        if isinstance(canonical_characters, BaseException):
            logger.error(
                f"Kitsu characters fetch failed for ID {numeric_id}: "
                f"{canonical_characters}"
            )
            canonical_characters = []
        if fetch_episodes:
            logger.info(f"Kitsu episodes fetched: {len(canonical_episodes)} episodes")
        if fetch_characters:
            logger.info(
                f"Kitsu characters fetched: {len(canonical_characters)} characters"
            )
        return normalize_enrichment_payload(
            {
                "anime": canonical_anime,
                "episodes": canonical_episodes,
                "characters": canonical_characters,
            }
        )

    async def _make_request(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        session: Any | None = None,
    ) -> dict[str, Any]:
        """Perform a GET request to a Kitsu API endpoint.

        Args:
            endpoint: API path appended to base_url (e.g. ``/anime/1``).
            params: Optional query parameters.
            session: Optional aiohttp session to reuse.

        Returns:
            Parsed JSON response body including a ``_from_cache`` bool key.

        Raises:
            ServiceNotFoundError: If the server returns 404.
            aiohttp.ClientResponseError: For other non-200 HTTP status codes.
        """
        headers = {
            "Accept": "application/vnd.api+json",
            "Content-Type": "application/vnd.api+json",
        }
        url = f"{self.base_url}{endpoint}"

        async def _execute() -> dict[str, Any]:
            ctx = (
                nullcontext(session)
                if session is not None
                else self._cache.get_aiohttp_session(
                    "kitsu", timeout=aiohttp.ClientTimeout(total=30)
                )
            )
            async with ctx as active_session:
                async with cast(aiohttp.ClientSession, active_session).get(
                    url, headers=headers, params=params
                ) as response:
                    if response.status == 404:
                        raise ServiceNotFoundError(  # noqa: TRY003
                            f"not found: {endpoint}", service="kitsu"
                        )
                    if response.status != 200:
                        response.raise_for_status()
                    payload = cast(dict[str, Any], await response.json())
                    from_cache = bool(getattr(response, "from_cache", False))
                    payload["_from_cache"] = from_cache
                    logger.debug(f"{'CACHE' if from_cache else 'LIVE'} {response.url}")
                    return payload

        return await retry_with_backoff(
            operation=_execute,
            max_retries=3,
            retry_delay=1.0,
            is_transient_error=is_aiohttp_network_error,
        )

    async def _fetch_all_pages(
        self,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        session: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Paginate a Kitsu collection endpoint, returning all items across pages.

        Args:
            endpoint: API path for a collection resource.
            params: Extra query parameters merged with pagination params.
            session: Optional aiohttp session to reuse across page requests.

        Returns:
            All resource objects from the collection.

        Raises:
            aiohttp.ClientError: If any page fails, so a list is never cut short.
        """
        items, _ = await self._paginate(endpoint, params=params, session=session)
        return items

    async def _paginate(
        self,
        endpoint: str,
        *,
        params: dict[str, Any] | None = None,
        session: Any | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Paginate a Kitsu collection endpoint, collecting items and included resources.

        Args:
            endpoint: API path for a collection resource.
            params: Extra query parameters merged with pagination params.
            session: Optional aiohttp session to reuse across page requests.

        Returns:
            Tuple of (all data items, all included items) across all pages.

        Raises:
            aiohttp.ClientError: If any page fails, so a list is never cut short.
        """
        all_items: list[dict[str, Any]] = []
        all_included: list[dict[str, Any]] = []
        page = 0
        base_params = dict(params or {})
        while True:
            page_params = {
                **base_params,
                "page[limit]": _PAGE_SIZE,
                "page[offset]": page * _PAGE_SIZE,
            }
            response = await self._make_request(endpoint, page_params, session=session)
            if not response or "data" not in response:
                break
            items = response["data"]
            if not items:
                break
            all_items.extend(items)
            all_included.extend(response.get("included", []))
            count = response.get("meta", {}).get("count", 0)
            if len(all_items) >= count or len(items) < _PAGE_SIZE:
                break
            page += 1
            if not response.get("_from_cache", False):
                await asyncio.sleep(_INTER_PAGE_SLEEP_S)
        return all_items, all_included

    async def get_anime_by_id(
        self, anime_id: int, *, session: Any | None = None
    ) -> dict[str, Any] | None:
        """Fetch a single anime resource by its Kitsu ID.

        Args:
            anime_id: Kitsu integer anime ID.
            session: Optional aiohttp session to reuse.

        Returns:
            Raw Kitsu anime ``data`` dict, or None when Kitsu answers 404.

        Raises:
            aiohttp.ClientError: If the request fails for any other reason.
        """
        try:
            response = await self._make_request(f"/anime/{anime_id}", session=session)
        except ServiceNotFoundError:
            logger.warning(f"Kitsu anime not found: ID {anime_id}")
            return None
        return response.get("data") if response else None

    async def get_anime_episodes(
        self, anime_id: int, *, session: Any | None = None
    ) -> list[dict[str, Any]]:
        """Fetch all episode resources for a Kitsu anime ID.

        Args:
            anime_id: Kitsu integer anime ID.
            session: Optional aiohttp session to reuse.

        Returns:
            List of raw episode ``data`` dicts.
        """
        return await self._fetch_all_pages(
            f"/anime/{anime_id}/episodes", session=session
        )

    async def get_anime_categories(
        self, anime_id: int, *, session: Any | None = None
    ) -> list[dict[str, Any]]:
        """Fetch all category resources for a Kitsu anime ID.

        Args:
            anime_id: Kitsu integer anime ID.
            session: Optional aiohttp session to reuse.

        Returns:
            List of raw category ``data`` dicts.
        """
        return await self._fetch_all_pages(
            f"/anime/{anime_id}/categories", session=session
        )

    async def get_anime_genres(
        self, anime_id: int, *, session: Any | None = None
    ) -> list[dict[str, Any]]:
        """Fetch all genre resources for a Kitsu anime ID.

        Args:
            anime_id: Kitsu integer anime ID.
            session: Optional aiohttp session to reuse.

        Returns:
            List of raw genre ``data`` dicts.
        """
        return await self._fetch_all_pages(f"/anime/{anime_id}/genres", session=session)

    async def get_anime_productions(
        self, anime_id: int, *, session: Any | None = None
    ) -> list[KitsuProduction]:
        """Fetch the companies credited on a Kitsu anime, with their roles.

        The role lives on the join row, not on the company, so the same company
        can come back twice under different roles for one anime.

        A join row names no company - it references one by id. Kitsu's
        ``include`` parameter, spelled as the JSON:API standard requires, asks
        for those referenced companies to be returned in the response's
        ``included`` array, so the names arrive in the same request rather than
        one lookup per company.

        Args:
            anime_id: Kitsu integer anime ID.
            session: Optional aiohttp session to reuse.

        Kitsu repeats some join rows verbatim - Death Note credits VAP, Konami,
        Shueisha and Viz Media twice each, same company id and same role - so
        rows are deduplicated on that pair. Two records for one real company are
        left alone: Madhouse is both id 5 and id 917 there, and reconciling that
        is a question about names, which the merge answers.

        Returns:
            One ``KitsuProduction`` per credited company and role, skipping rows
            whose company failed to sideload.
        """
        sideload_companies = {"include": "producer"}
        join_rows, sideloaded = await self._paginate(
            f"/anime/{anime_id}/anime-productions",
            params=sideload_companies,
            session=session,
        )
        company_names = {
            company["id"]: (company.get("attributes") or {}).get("name")
            for company in sideloaded
            if company.get("type") == "producers"
        }
        credited: dict[tuple[str | None, str | None], KitsuProduction] = {}
        for join_row in join_rows:
            company_id = (
                (join_row.get("relationships") or {}).get("producer", {}).get("data")
                or {}
            ).get("id")
            name = company_names.get(company_id)
            if not name:
                continue
            role = (join_row.get("attributes") or {}).get("role")
            credited.setdefault(
                (company_id, role),
                KitsuProduction(name=name, role=role, company_id=company_id),
            )
        return list(credited.values())

    async def get_anime_mappings(
        self, anime_id: int, *, session: Any | None = None
    ) -> list[KitsuMapping]:
        """Fetch every mapping Kitsu holds for an anime, as Kitsu states it.

        A mapping names another site and this anime's id there, such as
        ``myanimelist/anime`` 21; the mapper turns the ones with a known address
        into external links.

        Args:
            anime_id: Kitsu integer anime ID.
            session: Optional aiohttp session to reuse.

        Returns:
            One mapping per Kitsu mapping resource, in Kitsu's order.

        Examples:
            For One Piece (Kitsu 12) Kitsu holds, among others,
            ``myanimelist/anime`` 21, ``anidb`` 69, ``thetvdb/series`` 81797
            and ``trakt`` 37696.
        """
        items = await self._fetch_all_pages(
            f"/anime/{anime_id}/mappings", session=session
        )
        return [KitsuMapping.model_validate(item) for item in items]

    async def get_anime_characters(
        self, anime_id: int, *, session: Any | None = None
    ) -> list[KitsuMediaCharacter]:
        """Fetch all mediaCharacters for a Kitsu anime ID with characters sideloaded.

        Uses ``GET /anime/{id}/characters?include=character`` — the newer endpoint
        with broader coverage than the legacy ``/anime-characters`` endpoint.

        Returns:
            List of ``KitsuMediaCharacter`` with ``.character`` populated from included[].
        """
        items, included = await self._paginate(
            f"/anime/{anime_id}/characters",
            params={"include": "character"},
            session=session,
        )
        char_map: dict[str, dict[str, Any]] = {
            i["id"]: i for i in included if i.get("type") == "characters"
        }
        media_chars: list[KitsuMediaCharacter] = []
        for item in items:
            char = KitsuMediaCharacter.model_validate(item)
            char_id = (
                item.get("relationships", {})
                .get("character", {})
                .get("data", {})
                .get("id")
            )
            if char_id and char_id in char_map:
                char.character = KitsuCharacter.model_validate(char_map[char_id])
            media_chars.append(char)
        return media_chars

    async def get_character_voices(
        self, media_char_id: str, *, session: Any | None = None
    ) -> list[KitsuCharacterVoice]:
        """Fetch all voice actor records for one mediaCharacter resource.

        Uses ``GET /media-characters/{id}/voices?include=person``.

        Returns:
            List of ``KitsuCharacterVoice`` with ``.person`` populated from included[].
        """
        items, included = await self._paginate(
            f"/media-characters/{media_char_id}/voices",
            params={"include": "person"},
            session=session,
        )
        person_map: dict[str, dict[str, Any]] = {
            i["id"]: i for i in included if i.get("type") == "people"
        }
        voices: list[KitsuCharacterVoice] = []
        for item in items:
            voice = KitsuCharacterVoice.model_validate(item)
            person_id = (
                item.get("relationships", {})
                .get("person", {})
                .get("data", {})
                .get("id")
            )
            if person_id and person_id in person_map:
                voice.person = KitsuPerson.model_validate(person_map[person_id])
            voices.append(voice)
        return voices

    async def get_character_animeography(
        self, char_id: str, *, session: Any | None = None
    ) -> list[KitsuAnimeographyEntry]:
        """Fetch all media appearances for a Kitsu character ID.

        Uses ``GET /characters/{id}/media-characters?include=media``.

        Returns:
            List of ``KitsuAnimeographyEntry`` with ``.media`` and ``.media_type`` populated.
        """
        items, included = await self._paginate(
            f"/characters/{char_id}/media-characters",
            params={"include": "media"},
            session=session,
        )
        media_map: dict[str, dict[str, Any]] = {i["id"]: i for i in included}
        entries: list[KitsuAnimeographyEntry] = []
        for item in items:
            entry = KitsuAnimeographyEntry.model_validate(item)
            rel = item.get("relationships", {}).get("media", {}).get("data", {})
            media_id = rel.get("id")
            media_type = rel.get("type")
            entry.media_type = media_type
            if media_id and media_id in media_map:
                entry.media = KitsuAnime.model_validate(media_map[media_id])
            entries.append(entry)
        return entries

    async def fetch_anime(
        self,
        anime_id: int,
        *,
        output_path: str | None = None,
        session: Any | None = None,
    ) -> dict[str, Any] | None:
        """Fetch and map a Kitsu anime to the canonical Anime dict.

        Args:
            anime_id: Kitsu integer anime identifier.
            output_path: If provided, write result as JSONL to this path.
            session: Optional aiohttp session to reuse.

        Returns:
            Canonical anime dict, or ``None`` if the anime was not found.
        """
        fetched = await self._fetch_anime_with_slug(
            anime_id, output_path=output_path, session=session
        )
        return fetched[0] if fetched else None

    async def fetch_episodes(
        self,
        anime_id: int,
        *,
        anime_slug: str | None = None,
        output_path: str | None = None,
        session: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch and map all Kitsu episodes to canonical Episode dicts.

        Args:
            anime_id: Kitsu integer anime identifier.
            anime_slug: Kitsu anime slug used to build episode source URLs.
            output_path: If provided, write results as JSONL to this path.
            session: Optional aiohttp session to reuse.

        Returns:
            List of canonical episode dicts.
        """
        logger.debug(f"Fetching Kitsu episodes for: {anime_id}")
        raw_episodes = await self.get_anime_episodes(anime_id, session=session)
        total = len(raw_episodes)
        repo = FileRepository(output_path) if output_path else NullRepository()
        results: list[dict[str, Any]] = []
        for i, ep_raw in enumerate(raw_episodes, 1):
            ep = episode_from_kitsu(
                KitsuEpisode.model_validate(ep_raw), anime_slug=anime_slug
            )
            logger.debug(f"Episode {i}/{total}: {ep.get('title', '?')}")
            results.append(ep)
            repo.save(ep)
        return results

    async def fetch_characters(
        self,
        anime_id: int,
        *,
        output_path: str | None = None,
        session: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch and map all Kitsu characters (with voices + animeography) to canonical dicts.

        For each character:
        1. ``GET /anime/{id}/characters?include=character``
        2. Concurrently per character: voices + animeography (semaphore-limited to 5).

        Args:
            anime_id: Kitsu integer anime identifier.
            output_path: If provided, write results as JSONL to this path.
            session: Optional aiohttp session to reuse across all sub-requests.

        Returns:
            List of canonical character dicts.
        """
        logger.debug(f"Fetching Kitsu characters for: {anime_id}")
        media_chars = await self.get_anime_characters(anime_id, session=session)
        resolved = [
            (char, char.character) for char in media_chars if char.character is not None
        ]
        total = len(resolved)

        sem = asyncio.Semaphore(_CHARACTER_CONCURRENCY)
        repo = FileRepository(output_path) if output_path else NullRepository()

        async def _fetch_one(
            char: KitsuMediaCharacter, character: KitsuCharacter
        ) -> dict[str, Any] | None:
            char_id = character.id
            char_name = (
                character.attributes.canonicalName
                or character.attributes.name
                or char_id
            )
            async with sem:
                voices, animeography = await asyncio.gather(
                    self.get_character_voices(char.id, session=session),
                    self.get_character_animeography(char_id, session=session),
                    return_exceptions=True,
                )
            if isinstance(voices, BaseException):
                logger.warning(f"Voices fetch failed for mediaChar {char.id}: {voices}")
                voices = []
            if isinstance(animeography, BaseException):
                logger.warning(
                    f"Animeography fetch failed for char {char_id}: {animeography}"
                )
                animeography = []
            char.voices = voices
            char.animeography = animeography
            try:
                result = character_from_kitsu(char)
            except Exception:
                logger.exception(f"character_from_kitsu failed for mediaChar {char.id}")
                return None
            logger.debug(f"Character {char_name} ({total} total)")
            repo.save(result)
            return result

        char_results = await asyncio.gather(
            *[_fetch_one(char, character) for char, character in resolved]
        )
        return [r for r in char_results if r is not None]

    async def close(self) -> None:
        """No-op — sessions are created per-request and managed by the cache manager."""

    async def _fetch_anime_with_slug(
        self,
        anime_id: int,
        *,
        output_path: str | None = None,
        session: Any | None = None,
    ) -> tuple[dict[str, Any], str | None] | None:
        """Fetch and map a Kitsu anime, keeping its slug for episode addresses.

        The canonical record addresses the anime by number, but Kitsu serves
        episode pages only under the anime's slug.

        Args:
            anime_id: Kitsu integer anime identifier.
            output_path: If provided, write result as JSONL to this path.
            session: Optional aiohttp session to reuse.

        Returns:
            The canonical anime dict and the anime's slug, or ``None`` if the
            anime was not found.

        The record is complete or not made: if the anime request or any of its
        lists (genres, categories, companies, mappings) fails, nothing is
        returned, so a page is never kept with links or details missing.

        Raises:
            ServiceNetworkError: If any of the anime's requests fails or is
                cancelled.
        """
        logger.debug(f"Fetching Kitsu anime for: {anime_id}")
        async with (
            self._cache.get_aiohttp_session(
                "kitsu", timeout=aiohttp.ClientTimeout(total=30)
            )
            if session is None
            else nullcontext(session)
        ) as active_session:
            (
                anime_raw,
                genre_raw,
                category_raw,
                production_raw,
                mapping_raw,
            ) = await asyncio.gather(
                self.get_anime_by_id(anime_id, session=active_session),
                self.get_anime_genres(anime_id, session=active_session),
                self.get_anime_categories(anime_id, session=active_session),
                self.get_anime_productions(anime_id, session=active_session),
                self.get_anime_mappings(anime_id, session=active_session),
                return_exceptions=True,
            )

        anime_resource = _result_or_raise(anime_raw)
        if not anime_resource:
            return None

        anime_model = KitsuAnime.model_validate(anime_resource)
        anime_model.genres = [
            name
            for genre in _result_or_raise(genre_raw)
            if (name := KitsuGenre.model_validate(genre).attributes.name) is not None
        ]
        anime_model.themes = [
            ThemeEntry(
                name=category.attributes.title,
                description=category.attributes.description or None,
            )
            for category in map(
                KitsuCategory.model_validate, _result_or_raise(category_raw)
            )
            if category.attributes.title
        ]
        anime_model.companies = _result_or_raise(production_raw)
        anime_model.mappings = _result_or_raise(mapping_raw)
        result = anime_from_kitsu(anime_model)
        logger.info(f"Kitsu anime fetched: {result.get('title', anime_id)}")

        repo = FileRepository(output_path) if output_path else NullRepository()
        repo.save(result)
        return result, anime_model.attributes.slug

    async def __aenter__(self) -> KitsuHelper:
        """Return self."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        """Return False (exceptions not suppressed)."""
        return False


def _result_or_raise[Result](part: Result | BaseException) -> Result:
    """Return one part of an anime record, or raise if fetching it failed.

    The anime's requests run together and their errors come back as values;
    a failed part fails the whole record, so it is never kept incomplete.

    Raises:
        ServiceNetworkError: If the part is the error its request raised.
    """
    if isinstance(part, BaseException):
        raise ServiceNetworkError(service="kitsu", cause=part) from part
    return part


async def main() -> int:
    """CLI entry point for fetching Kitsu anime data."""
    import argparse
    import json as _json

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description="Fetch anime data from Kitsu")
    parser.add_argument(
        "url",
        type=str,
        help="Kitsu anime URL (e.g. https://kitsu.app/anime/47450)",
    )
    parser.add_argument(
        "--output", type=str, default="kitsu_anime.json", help="Output file path"
    )
    try:
        args = parser.parse_args()
    except SystemExit:
        return 1

    helper = KitsuHelper(configure_cache(CacheConfig(), RedisConfig()))
    try:
        data = await helper.fetch_all({"kitsu_url": args.url}, {})
    except Exception:
        logger.exception(f"Failed to fetch Kitsu data for: {args.url}")
        return 1

    if not data:
        logger.error(f"No data for: {args.url}")
        return 1

    with open(args.output, "w", encoding="utf-8") as f:
        _json.dump(data, f, ensure_ascii=False, indent=4)
    logger.info(f"Data saved to {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    sys.exit(asyncio.run(main()))
