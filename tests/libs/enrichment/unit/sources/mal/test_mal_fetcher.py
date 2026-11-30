from unittest.mock import patch

import pytest
from enrichment.sources.base.exceptions import ServiceNetworkError, ServiceParseError
from enrichment.sources.base.page_fetcher import FetchedPage
from enrichment.sources.mal import mal_fetcher
from enrichment.sources.mal.mal_fetcher import MalFetcher
from shared_proto.v1.anime_pb2 import EntityType
from shared_proto.v1.merge_pb2 import PageKey

_BEBOP_ADDRESS = "https://myanimelist.net/anime/1/Cowboy_Bebop"
_PICS_HTML = "<html><body><div class='border_solid'>Pictures</div></body></html>"
_CHARACTERS_HTML = (
    "<html><body><table class='js-anime-character-table'></table></body></html>"
)
_NOT_FOUND_HTML = '<html><body><div class="error404">Not Found</div></body></html>'


def _build_work_html(*tab_paths: str) -> str:
    tab_links = "".join(
        f'<li><a href="{tab_path}">tab</a></li>' for tab_path in tab_paths
    )
    return (
        f'<html><head><link rel="canonical" href="{_BEBOP_ADDRESS}" /></head><body>'
        '<h1 class="title-name"><strong>Cowboy Bebop</strong></h1>'
        f'<div id="horiznav_nav"><ul>{tab_links}</ul></div></body></html>'
    )


def _build_list_html(page_number: int, *offsets: int) -> str:
    page_links = "".join(
        f'<a class="link" href="{_BEBOP_ADDRESS}/episode?offset={offset}">page</a>'
        for offset in offsets
    )
    return (
        f'<html><body><h1 class="title-name">List page {page_number}</h1>'
        f'<div class="pagination ac">{page_links}</div></body></html>'
    )


def _serve_work_pages(work_html: str, **pages: str) -> dict[str, str]:
    return {
        "https://myanimelist.net/anime/1": work_html,
        f"{_BEBOP_ADDRESS}/pics": _PICS_HTML,
        f"{_BEBOP_ADDRESS}/characters": _CHARACTERS_HTML,
        **{
            f"{_BEBOP_ADDRESS}/{page_path}": page_html
            for page_path, page_html in pages.items()
        },
    }


async def _fetch_mal_page(
    browser, open_browser, entity_type: EntityType, address: str
) -> FetchedPage:
    with (
        open_browser(mal_fetcher, browser),
        patch.object(mal_fetcher.asyncio, "sleep", autospec=True),
    ):
        return await MalFetcher().fetch_page(
            PageKey(provider="mal", entity_type=entity_type, address=address)
        )


def _list_requested_urls(browser) -> list[str]:
    return [call.args[0] for call in browser.get.call_args_list]


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_without_episodes_tab_stores_no_list(
    browser_serving, open_browser
) -> None:
    browser = browser_serving(
        _serve_work_pages(_build_work_html("/anime/1/Cowboy_Bebop/video"))
    )

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1"
    )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == [
        "main",
        "pics",
        "characters",
    ]
    assert all(response.content_type == "text/html" for response in fetched.responses)
    assert _list_requested_urls(browser) == [
        "https://myanimelist.net/anime/1",
        f"{_BEBOP_ADDRESS}/pics",
        f"{_BEBOP_ADDRESS}/characters",
    ]


@pytest.mark.asyncio
async def test_mal_fetcher_error404_marker_returns_not_found(
    browser_serving, open_browser
) -> None:
    browser = browser_serving(
        {"https://myanimelist.net/anime/9999999": _NOT_FOUND_HTML}
    )

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "9999999"
    )

    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
async def test_mal_fetcher_character_page_returns_main_response(
    browser_serving, open_browser
) -> None:
    character_html = (
        '<html><body><h2 class="normal_header">Jet Black '
        "<small>(ジェット・ブラック)</small></h2></body></html>"
    )
    browser = browser_serving({"https://myanimelist.net/character/3": character_html})

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_CHARACTER, "3"
    )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == ["main"]
    assert fetched.responses[0].body == character_html.encode("utf-8")


@pytest.mark.asyncio
async def test_mal_fetcher_character_page_error404_returns_not_found(
    browser_serving, open_browser
) -> None:
    browser = browser_serving(
        {"https://myanimelist.net/character/9999999": _NOT_FOUND_HTML}
    )

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_CHARACTER, "9999999"
    )

    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
async def test_mal_fetcher_browser_url_without_slug_uses_canonical_link(
    browser_serving, open_browser
) -> None:
    browser = browser_serving(_serve_work_pages(_build_work_html()))

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1"
    )

    assert [response.request_name for response in fetched.responses] == [
        "main",
        "pics",
        "characters",
    ]
    assert _list_requested_urls(browser)[1:] == [
        f"{_BEBOP_ADDRESS}/pics",
        f"{_BEBOP_ADDRESS}/characters",
    ]


@pytest.mark.asyncio
async def test_mal_fetcher_empty_main_html_raises_network_error(
    browser_serving, open_browser, tab_showing
) -> None:
    work_url = "https://myanimelist.net/anime/1"
    empty_tab = tab_showing(_build_work_html(), work_url)
    empty_tab.get_content.return_value = ""
    browser = browser_serving({})
    browser.get.side_effect = None
    browser.get.return_value = empty_tab

    with pytest.raises(ServiceNetworkError, match=f"no HTML from {work_url}"):
        await _fetch_mal_page(browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1")


@pytest.mark.asyncio
async def test_mal_fetcher_navigation_failure_raises_service_network_error(
    browser_serving, open_browser
) -> None:
    browser = browser_serving({})

    with pytest.raises(
        ServiceNetworkError,
        match="navigation failed for https://myanimelist.net/anime/1",
    ):
        await _fetch_mal_page(browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1")


@pytest.mark.asyncio
async def test_mal_fetcher_optional_subpage_failure_keeps_main_response(
    browser_serving, open_browser
) -> None:
    browser = browser_serving({"https://myanimelist.net/anime/1": _build_work_html()})

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1"
    )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == ["main"]


@pytest.mark.asyncio
async def test_mal_fetcher_episode_page_uses_placeholder_slug_and_returns_html(
    browser_serving, open_browser
) -> None:
    episode_url = "https://myanimelist.net/anime/21/_/episode/1"
    episode_html = (
        '<html><head><meta property="og:url" '
        'content="https://myanimelist.net/anime/21/One_Piece/episode/1" /></head>'
        '<body><h2 class="fs18">#1 - I\'m Luffy!</h2></body></html>'
    )
    browser = browser_serving({episode_url: episode_html})

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_EPISODE, "21:1"
    )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == ["main"]
    assert _list_requested_urls(browser) == [episode_url]


@pytest.mark.asyncio
async def test_mal_fetcher_episode_page_error404_returns_not_found(
    browser_serving, open_browser
) -> None:
    browser = browser_serving(
        {"https://myanimelist.net/anime/21/_/episode/99999": _NOT_FOUND_HTML}
    )

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_EPISODE, "21:99999"
    )

    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_address", ["21", "21:", ":1", "21:²", "²:1", "21:abc"])
async def test_mal_fetcher_episode_page_invalid_address_raises_value_error(
    bad_address: str,
) -> None:
    with pytest.raises(ValueError, match="MAL episode address"):
        await MalFetcher().fetch_page(
            PageKey(
                provider="mal",
                entity_type=EntityType.ENTITY_TYPE_EPISODE,
                address=bad_address,
            )
        )


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_short_list_stores_one_list_page(
    browser_serving, open_browser
) -> None:
    list_html = _build_list_html(1)
    browser = browser_serving(
        _serve_work_pages(
            _build_work_html("/anime/1/Cowboy_Bebop/episode"), episode=list_html
        )
    )

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1"
    )

    assert [response.request_name for response in fetched.responses] == [
        "main",
        "pics",
        "characters",
        "episodes_page_1",
    ]
    assert fetched.responses[3].body == list_html.encode("utf-8")
    assert fetched.responses[3].content_type == "text/html"


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_long_list_stores_every_list_page_in_order(
    browser_serving, open_browser
) -> None:
    first_list_html = _build_list_html(1, 0, 100, 200)
    second_list_html = _build_list_html(2, 0, 100, 200)
    third_list_html = _build_list_html(3, 0, 100, 200)
    browser = browser_serving(
        _serve_work_pages(
            _build_work_html(
                "/anime/1/Cowboy_Bebop/video", "/anime/1/Cowboy_Bebop/episode"
            ),
            **{
                "episode": first_list_html,
                "episode?offset=100": second_list_html,
                "episode?offset=200": third_list_html,
            },
        )
    )

    fetched = await _fetch_mal_page(
        browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1"
    )

    list_responses = {
        response.request_name: response.body
        for response in fetched.responses
        if response.request_name.startswith("episodes_page_")
    }
    assert list_responses == {
        "episodes_page_1": first_list_html.encode("utf-8"),
        "episodes_page_2": second_list_html.encode("utf-8"),
        "episodes_page_3": third_list_html.encode("utf-8"),
    }
    assert _list_requested_urls(browser)[3:] == [
        f"{_BEBOP_ADDRESS}/episode",
        f"{_BEBOP_ADDRESS}/episode?offset=100",
        f"{_BEBOP_ADDRESS}/episode?offset=200",
    ]


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_list_page_not_loading_raises_network_error(
    browser_serving, open_browser
) -> None:
    browser = browser_serving(
        _serve_work_pages(
            _build_work_html("/anime/1/Cowboy_Bebop/episode"),
            episode=_build_list_html(1, 0, 100, 200),
            **{"episode?offset=100": _build_list_html(2, 0, 100, 200)},
        )
    )

    with pytest.raises(ServiceNetworkError) as raised:
        await _fetch_mal_page(browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1")

    assert str(raised.value).startswith(
        "[mal] network error: MAL anime 1 episode list page 3 of 3 did not load: "
        f"navigation failed for {_BEBOP_ADDRESS}/episode?offset=200"
    )


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_list_answering_404_raises_parse_error(
    browser_serving, open_browser
) -> None:
    browser = browser_serving(
        _serve_work_pages(
            _build_work_html("/anime/1/Cowboy_Bebop/episode"),
            episode=_NOT_FOUND_HTML,
        )
    )

    with pytest.raises(ServiceParseError) as raised:
        await _fetch_mal_page(browser, open_browser, EntityType.ENTITY_TYPE_ANIME, "1")

    assert str(raised.value) == (
        "[mal] parse error: MAL anime 1 episode list page 1 at "
        f"{_BEBOP_ADDRESS}/episode answered with MAL's 404 page, although the work "
        "page links the episode list"
    )
