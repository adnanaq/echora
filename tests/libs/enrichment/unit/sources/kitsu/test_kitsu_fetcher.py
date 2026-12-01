import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any
from unittest.mock import create_autospec, patch

import aiohttp
import pytest
from enrichment.sources.kitsu import kitsu_fetcher
from enrichment.sources.kitsu.kitsu_fetcher import KitsuFetcher
from http_cache import HTTPCacheManager
from shared_proto.v1.anime_pb2 import EntityType
from shared_proto.v1.merge_pb2 import PageKey

_KITSU_API = "https://kitsu.io/api/edge"


def _build_response(
    status: int,
    payload: dict[str, Any],
    *,
    from_cache: bool,
) -> aiohttp.ClientResponse:
    response = create_autospec(aiohttp.ClientResponse, instance=True)
    response.status = status
    response.headers = {"Content-Type": "application/vnd.api+json"}
    response.from_cache = from_cache
    response.read.return_value = json.dumps(payload).encode("utf-8")
    if status != 200:
        response.raise_for_status.side_effect = aiohttp.ClientResponseError(
            create_autospec(aiohttp.RequestInfo, instance=True),
            (),
            status=status,
            message="Service Unavailable",
        )
    return response


def _mock_kitsu_cache(
    routes: dict[str, dict[str, Any]],
    *,
    not_found_paths: set[str] | None = None,
    failing_paths: set[str] | None = None,
    from_cache: bool = True,
) -> tuple[HTTPCacheManager, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []
    not_found = not_found_paths or set()
    failing = failing_paths or set()

    def build_get(session_url: str, **request: Any) -> Any:
        recorded.append({"url": session_url, **request})
        path = session_url.removeprefix(_KITSU_API)
        page_offset = (request.get("params") or {}).get("page[offset]", 0)
        if path in not_found:
            status, payload = 404, {"errors": [{"status": "404"}]}
        elif path in failing:
            status, payload = 503, {"errors": [{"status": "503"}]}
        else:
            status, payload = 200, routes.get(f"{path}@{page_offset}", routes.get(path))

        @asynccontextmanager
        async def answer() -> AsyncIterator[aiohttp.ClientResponse]:
            yield _build_response(status, payload, from_cache=from_cache)

        return answer()

    @asynccontextmanager
    async def open_session(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        session = create_autospec(aiohttp.ClientSession, instance=True)
        session.get.side_effect = build_get
        yield session

    cache = create_autospec(HTTPCacheManager, instance=True)
    cache.get_aiohttp_session.side_effect = open_session
    return cache, recorded


@pytest.mark.asyncio
async def test_kitsu_fetcher_fetches_raw_anime_pages() -> None:
    routes = {
        "/anime/12": {
            "data": {
                "id": "12",
                "type": "anime",
                "attributes": {
                    "slug": "one-piece",
                    "canonicalTitle": "One Piece",
                    "subtype": "TV",
                    "status": "current",
                },
            }
        },
        "/anime/12/genres": {
            "data": [{"id": "1", "type": "genres", "attributes": {"name": "Action"}}],
            "meta": {"count": 1},
        },
        "/anime/12/categories": {
            "data": [
                {
                    "id": "2",
                    "type": "categories",
                    "attributes": {"title": "Pirates", "description": "Sea"},
                }
            ],
            "meta": {"count": 1},
        },
        "/anime/12/anime-productions": {
            "data": [],
            "included": [],
            "meta": {"count": 0},
        },
        "/anime/12/mappings": {"data": [], "meta": {"count": 0}},
        "/anime/12/episodes": {"data": [], "meta": {"count": 0}},
        "/anime/12/characters": {"data": [], "included": [], "meta": {"count": 0}},
    }
    cache, calls = _mock_kitsu_cache(routes)
    fetcher = KitsuFetcher(cache)
    key = PageKey(
        provider="kitsu", entity_type=EntityType.ENTITY_TYPE_ANIME, address="12"
    )

    fetched = await fetcher.fetch_page(key, max_age=timedelta(seconds=120))

    assert fetched.is_not_found is False
    names = {r.request_name for r in fetched.responses}
    assert {
        "main",
        "genres_page_1",
        "categories_page_1",
        "productions_page_1",
        "mappings_page_1",
        "episodes_page_1",
        "characters_page_1",
    }.issubset(names)
    assert calls[0]["headers"]["Cache-Control"] == "max-age=120"


@pytest.mark.asyncio
async def test_kitsu_fetcher_reports_not_found_on_404() -> None:
    cache, _ = _mock_kitsu_cache({}, not_found_paths={"/anime/999999"})
    fetcher = KitsuFetcher(cache)
    key = PageKey(
        provider="kitsu", entity_type=EntityType.ENTITY_TYPE_ANIME, address="999999"
    )

    fetched = await fetcher.fetch_page(key)

    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
async def test_kitsu_fetcher_fetches_character_page() -> None:
    routes = {
        "/characters/40": {
            "data": {
                "id": "40",
                "type": "characters",
                "attributes": {"name": "Luffy", "slug": "luffy"},
            }
        },
        "/characters/40/media-characters": {
            "data": [
                {
                    "id": "501",
                    "type": "mediaCharacters",
                    "attributes": {"role": "main"},
                    "relationships": {"media": {"data": {"id": "12", "type": "anime"}}},
                }
            ],
            "included": [
                {
                    "id": "12",
                    "type": "anime",
                    "attributes": {"canonicalTitle": "One Piece"},
                }
            ],
            "meta": {"count": 1},
        },
        "/media-characters/501/voices": {
            "data": [],
            "included": [],
            "meta": {"count": 0},
        },
    }
    cache, _ = _mock_kitsu_cache(routes)
    fetcher = KitsuFetcher(cache)
    key = PageKey(
        provider="kitsu", entity_type=EntityType.ENTITY_TYPE_CHARACTER, address="40"
    )

    fetched = await fetcher.fetch_page(key)

    assert fetched.is_not_found is False
    names = [r.request_name for r in fetched.responses]
    assert "main" in names
    assert "media_characters_page_1" in names
    assert "voices_501_page_1" in names


@pytest.mark.asyncio
async def test_kitsu_fetcher_resolves_slug_and_handles_missing_slug() -> None:
    routes = {
        "/anime": {"data": [{"id": "12", "type": "anime"}]},
        "/anime/12": {
            "data": {
                "id": "12",
                "type": "anime",
                "attributes": {"slug": "one-piece", "canonicalTitle": "One Piece"},
            }
        },
        "/anime/12/genres": {"data": [], "meta": {"count": 0}},
        "/anime/12/categories": {"data": [], "meta": {"count": 0}},
        "/anime/12/anime-productions": {
            "data": [],
            "included": [],
            "meta": {"count": 0},
        },
        "/anime/12/mappings": {"data": [], "meta": {"count": 0}},
        "/anime/12/episodes": {"data": [], "meta": {"count": 0}},
        "/anime/12/characters": {"data": [], "included": [], "meta": {"count": 0}},
    }
    cache, _ = _mock_kitsu_cache(routes)
    fetched = await KitsuFetcher(cache).fetch_page(
        PageKey(
            provider="kitsu",
            entity_type=EntityType.ENTITY_TYPE_ANIME,
            address="one-piece",
        )
    )
    assert fetched.is_not_found is False
    assert fetched.responses[0].request_name == "main"

    missing_cache, _ = _mock_kitsu_cache({"/anime": {"data": []}})
    missing = await KitsuFetcher(missing_cache).fetch_page(
        PageKey(
            provider="kitsu",
            entity_type=EntityType.ENTITY_TYPE_ANIME,
            address="no-such-anime",
        )
    )
    assert missing.is_not_found is True
    assert missing.responses == ()


@pytest.mark.asyncio
async def test_kitsu_fetcher_reports_not_found_for_missing_character() -> None:
    cache, _ = _mock_kitsu_cache({}, not_found_paths={"/characters/999999"})
    fetched = await KitsuFetcher(cache).fetch_page(
        PageKey(
            provider="kitsu",
            entity_type=EntityType.ENTITY_TYPE_CHARACTER,
            address="999999",
        )
    )
    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
async def test_kitsu_fetcher_episode_page_stores_main_with_included_work() -> None:
    episode_record = {
        "data": {
            "id": "103482",
            "type": "episodes",
            "attributes": {"number": 1, "canonicalTitle": "I'm Luffy!"},
            "relationships": {"media": {"data": {"id": "12", "type": "anime"}}},
        },
        "included": [
            {"id": "12", "type": "anime", "attributes": {"slug": "one-piece"}}
        ],
    }
    cache, calls = _mock_kitsu_cache({"/episodes/103482": episode_record})

    fetched = await KitsuFetcher(cache).fetch_page(
        PageKey(
            provider="kitsu",
            entity_type=EntityType.ENTITY_TYPE_EPISODE,
            address="103482",
        ),
        max_age=timedelta(0),
    )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == ["main"]
    assert fetched.responses[0].content_type == "application/vnd.api+json"
    assert json.loads(fetched.responses[0].body) == episode_record
    assert [(call["url"], call["params"]) for call in calls] == [
        (f"{_KITSU_API}/episodes/103482", {"include": "media"})
    ]
    assert calls[0]["headers"]["Cache-Control"] == "no-cache"


@pytest.mark.asyncio
async def test_kitsu_fetcher_unknown_episode_returns_not_found() -> None:
    cache, _ = _mock_kitsu_cache({}, not_found_paths={"/episodes/999999999"})

    fetched = await KitsuFetcher(cache).fetch_page(
        PageKey(
            provider="kitsu",
            entity_type=EntityType.ENTITY_TYPE_EPISODE,
            address="999999999",
        )
    )

    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
async def test_kitsu_fetcher_slug_episode_address_raises_value_error() -> None:
    cache, calls = _mock_kitsu_cache({})

    with pytest.raises(ValueError, match="requires a numeric address"):
        await KitsuFetcher(cache).fetch_page(
            PageKey(
                provider="kitsu",
                entity_type=EntityType.ENTITY_TYPE_EPISODE,
                address="one-piece-episode-1",
            )
        )

    assert calls == []


@pytest.mark.asyncio
async def test_kitsu_fetcher_slug_lookup_not_found_returns_not_found() -> None:
    cache, _ = _mock_kitsu_cache({}, not_found_paths={"/characters"})

    fetched = await KitsuFetcher(cache).fetch_page(
        PageKey(
            provider="kitsu",
            entity_type=EntityType.ENTITY_TYPE_CHARACTER,
            address="monkey-d-luffy",
        )
    )

    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
async def test_kitsu_fetcher_unmatched_character_slug_returns_not_found() -> None:
    cache, calls = _mock_kitsu_cache({"/characters": {"data": []}})

    fetched = await KitsuFetcher(cache).fetch_page(
        PageKey(
            provider="kitsu",
            entity_type=EntityType.ENTITY_TYPE_CHARACTER,
            address="no-such-character",
        )
    )

    assert fetched.is_not_found is True
    assert [call["params"] for call in calls] == [{"filter[slug]": "no-such-character"}]


@pytest.mark.asyncio
async def test_kitsu_fetcher_live_list_fetches_every_page_with_pause() -> None:
    full_page = {
        "data": [{"id": str(number), "type": "episodes"} for number in range(20)],
        "meta": {"count": 25},
    }
    last_page = {
        "data": [{"id": str(number), "type": "episodes"} for number in range(5)],
        "meta": {"count": 25},
    }
    empty_list = {"data": [], "meta": {"count": 0}}
    routes = {
        "/anime/12": {"data": {"id": "12", "type": "anime", "attributes": {}}},
        "/anime/12/genres": empty_list,
        "/anime/12/categories": empty_list,
        "/anime/12/anime-productions": empty_list,
        "/anime/12/mappings": empty_list,
        "/anime/12/episodes@0": full_page,
        "/anime/12/episodes@20": last_page,
        "/anime/12/characters": empty_list,
    }
    cache, _ = _mock_kitsu_cache(routes, from_cache=False)

    with patch.object(kitsu_fetcher.asyncio, "sleep", autospec=True) as sleep:
        fetched = await KitsuFetcher(cache).fetch_page(
            PageKey(
                provider="kitsu", entity_type=EntityType.ENTITY_TYPE_ANIME, address="12"
            )
        )

    episode_responses = [
        response
        for response in fetched.responses
        if response.request_name.startswith("episodes_page_")
    ]
    assert [response.request_name for response in episode_responses] == [
        "episodes_page_1",
        "episodes_page_2",
    ]
    assert [json.loads(response.body) for response in episode_responses] == [
        full_page,
        last_page,
    ]
    sleep.assert_awaited_once_with(kitsu_fetcher._INTER_PAGE_SLEEP_S)


@pytest.mark.asyncio
async def test_kitsu_fetcher_server_error_raises_client_response_error() -> None:
    cache, _ = _mock_kitsu_cache({}, failing_paths={"/episodes/103482"})

    with pytest.raises(aiohttp.ClientResponseError) as raised:
        await KitsuFetcher(cache).fetch_page(
            PageKey(
                provider="kitsu",
                entity_type=EntityType.ENTITY_TYPE_EPISODE,
                address="103482",
            )
        )

    assert raised.value.status == 503
