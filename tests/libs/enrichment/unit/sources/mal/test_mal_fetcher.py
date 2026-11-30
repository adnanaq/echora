from typing import Any, Self
from unittest.mock import patch

import pytest
from enrichment.sources.base.exceptions import ServiceNetworkError, ServiceParseError
from enrichment.sources.mal import mal_fetcher
from enrichment.sources.mal.mal_fetcher import MalFetcher
from shared_proto.v1.anime_pb2 import EntityType
from shared_proto.v1.merge_pb2 import PageKey


class _FakePage:
    def __init__(self, html: str, final_url: str) -> None:
        self.url = final_url
        self._html = html

    async def get_content(self) -> str:
        return self._html


class _FakeBrowser:
    def __init__(
        self,
        pages_by_url: dict[str, tuple[str, str]],
        failing_urls: set[str] | None = None,
    ) -> None:
        self._pages_by_url = pages_by_url
        self._failing_urls = failing_urls or set()

    async def get(self, url: str) -> _FakePage:
        if url in self._failing_urls:
            raise RuntimeError(f"boom for {url}")
        html, final_url = self._pages_by_url[url]
        return _FakePage(html, final_url)


class _FakeBrowserSession:
    def __init__(
        self,
        pages_by_url: dict[str, tuple[str, str]],
        failing_urls: set[str] | None = None,
    ) -> None:
        self.browser = _FakeBrowser(pages_by_url, failing_urls=failing_urls)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: Any) -> bool:
        return False


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_returns_raw_html_responses() -> None:
    anime_html = """
    <html><head><link rel="canonical" href="https://myanimelist.net/anime/1/Cowboy_Bebop" /></head>
    <body>
      <h1 class="title-name"><strong>Cowboy Bebop</strong></h1>
    </body></html>
    """
    pics_html = "<html><body><div class='border_solid'>Pictures</div></body></html>"
    chars_html = (
        "<html><body><table class='js-anime-character-table'></table></body></html>"
    )
    pages = {
        "https://myanimelist.net/anime/1": (
            anime_html,
            "https://myanimelist.net/anime/1/Cowboy_Bebop",
        ),
        "https://myanimelist.net/anime/1/Cowboy_Bebop/pics": (
            pics_html,
            "https://myanimelist.net/anime/1/Cowboy_Bebop/pics",
        ),
        "https://myanimelist.net/anime/1/Cowboy_Bebop/characters": (
            chars_html,
            "https://myanimelist.net/anime/1/Cowboy_Bebop/characters",
        ),
    }

    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
        patch.object(mal_fetcher.asyncio, "sleep", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal", entity_type=EntityType.ENTITY_TYPE_ANIME, address="1"
            )
        )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == [
        "main",
        "pics",
        "characters",
    ]
    assert all(response.content_type == "text/html" for response in fetched.responses)


@pytest.mark.asyncio
async def test_mal_fetcher_error404_marker_returns_not_found() -> None:
    pages = {
        "https://myanimelist.net/anime/9999999": (
            '<html><body><div class="error404">Not Found</div></body></html>',
            "https://myanimelist.net/anime/9999999",
        )
    }
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal",
                entity_type=EntityType.ENTITY_TYPE_ANIME,
                address="9999999",
            )
        )

    assert fetched.is_not_found is True
    assert fetched.responses == ()


@pytest.mark.asyncio
async def test_mal_fetcher_character_page_returns_main_response() -> None:
    char_html = """
    <html><body>
      <h2 class="normal_header">Jet Black <small>(ジェット・ブラック)</small></h2>
    </body></html>
    """
    pages = {
        "https://myanimelist.net/character/3": (
            char_html,
            "https://myanimelist.net/character/3/Jet_Black",
        )
    }
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal",
                entity_type=EntityType.ENTITY_TYPE_CHARACTER,
                address="3",
            )
        )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == ["main"]


@pytest.mark.asyncio
async def test_mal_fetcher_browser_url_without_slug_uses_canonical_link() -> None:
    anime_html = """
    <html><head><link rel="canonical" href="https://myanimelist.net/anime/1/Cowboy_Bebop" /></head>
    <body><h1 class="title-name"><strong>Cowboy Bebop</strong></h1></body></html>
    """
    pics_html = "<html><body><div class='border_solid'>Pictures</div></body></html>"
    chars_html = (
        "<html><body><table class='js-anime-character-table'></table></body></html>"
    )
    pages = {
        "https://myanimelist.net/anime/1": (
            anime_html,
            "https://myanimelist.net/anime/1",
        ),
        "https://myanimelist.net/anime/1/Cowboy_Bebop/pics": (
            pics_html,
            "https://myanimelist.net/anime/1/Cowboy_Bebop/pics",
        ),
        "https://myanimelist.net/anime/1/Cowboy_Bebop/characters": (
            chars_html,
            "https://myanimelist.net/anime/1/Cowboy_Bebop/characters",
        ),
    }

    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
        patch.object(mal_fetcher.asyncio, "sleep", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal", entity_type=EntityType.ENTITY_TYPE_ANIME, address="1"
            )
        )

    assert [response.request_name for response in fetched.responses] == [
        "main",
        "pics",
        "characters",
    ]


@pytest.mark.asyncio
async def test_mal_fetcher_empty_main_html_raises_network_error() -> None:
    pages = {"https://myanimelist.net/anime/1": ("", "https://myanimelist.net/anime/1")}
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
        pytest.raises(ServiceNetworkError),
    ):
        await MalFetcher().fetch_page(
            PageKey(
                provider="mal", entity_type=EntityType.ENTITY_TYPE_ANIME, address="1"
            )
        )


@pytest.mark.asyncio
async def test_mal_fetcher_episode_page_uses_placeholder_slug_and_returns_html() -> (
    None
):
    episode_html = """
    <html><head>
      <meta property="og:url" content="https://myanimelist.net/anime/21/One_Piece/episode/1" />
    </head><body>
      <h2 class="fs18">#1 - I'm Luffy!</h2>
    </body></html>
    """
    pages = {
        "https://myanimelist.net/anime/21/_/episode/1": (
            episode_html,
            "https://myanimelist.net/anime/21/One_Piece/episode/1",
        )
    }
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal",
                entity_type=EntityType.ENTITY_TYPE_EPISODE,
                address="21:1",
            )
        )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == ["main"]


@pytest.mark.asyncio
async def test_mal_fetcher_episode_page_error404_returns_not_found() -> None:
    pages = {
        "https://myanimelist.net/anime/21/_/episode/99999": (
            '<html><body><div class="error404">Not Found</div></body></html>',
            "https://myanimelist.net/anime/21/_/episode/99999",
        )
    }
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal",
                entity_type=EntityType.ENTITY_TYPE_EPISODE,
                address="21:99999",
            )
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
async def test_mal_fetcher_navigation_failure_raises_service_network_error() -> None:
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(
                {}, failing_urls={"https://myanimelist.net/anime/1"}
            ),
        ),
        pytest.raises(ServiceNetworkError, match="navigation failed"),
    ):
        await MalFetcher().fetch_page(
            PageKey(
                provider="mal", entity_type=EntityType.ENTITY_TYPE_ANIME, address="1"
            )
        )


@pytest.mark.asyncio
async def test_mal_fetcher_optional_subpage_failure_keeps_main_response() -> None:
    anime_html = """
    <html><head><link rel="canonical" href="https://myanimelist.net/anime/1/Cowboy_Bebop" /></head>
    <body><h1 class="title-name"><strong>Cowboy Bebop</strong></h1></body></html>
    """
    pages = {
        "https://myanimelist.net/anime/1": (
            anime_html,
            "https://myanimelist.net/anime/1/Cowboy_Bebop",
        )
    }
    failing = {
        "https://myanimelist.net/anime/1/Cowboy_Bebop/pics",
        "https://myanimelist.net/anime/1/Cowboy_Bebop/characters",
    }
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages, failing_urls=failing),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
        patch.object(mal_fetcher.asyncio, "sleep", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal", entity_type=EntityType.ENTITY_TYPE_ANIME, address="1"
            )
        )

    assert fetched.is_not_found is False
    assert [response.request_name for response in fetched.responses] == ["main"]


@pytest.mark.asyncio
async def test_mal_fetcher_character_page_error404_returns_not_found() -> None:
    pages = {
        "https://myanimelist.net/character/9999999": (
            '<html><body><div class="error404">Not Found</div></body></html>',
            "https://myanimelist.net/character/9999999",
        )
    }
    with (
        patch(
            "enrichment.sources.mal.mal_fetcher.browser_session",
            return_value=_FakeBrowserSession(pages),
        ),
        patch.object(mal_fetcher, "wait_for_page", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal",
                entity_type=EntityType.ENTITY_TYPE_CHARACTER,
                address="9999999",
            )
        )

    assert fetched.is_not_found is True
    assert fetched.responses == ()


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


async def _fetch_bebop_work(browser, open_browser) -> Any:
    with (
        open_browser(mal_fetcher, browser),
        patch.object(mal_fetcher.asyncio, "sleep", autospec=True),
    ):
        return await MalFetcher().fetch_page(
            PageKey(
                provider="mal", entity_type=EntityType.ENTITY_TYPE_ANIME, address="1"
            )
        )


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_saved_work_stores_episode_list(
    original_datadir, browser_serving, open_browser
) -> None:
    saved_pages_dir = original_datadir.parent / "test_mal_episode_parser"
    work_html = (saved_pages_dir / "cowboy_bebop_main.html").read_text(encoding="utf-8")
    list_html = (saved_pages_dir / "cowboy_bebop_episodes.html").read_text(
        encoding="utf-8"
    )
    browser = browser_serving(_serve_work_pages(work_html, episode=list_html))

    fetched = await _fetch_bebop_work(browser, open_browser)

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

    fetched = await _fetch_bebop_work(browser, open_browser)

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
    assert [call.args[0] for call in browser.get.call_args_list][3:] == [
        f"{_BEBOP_ADDRESS}/episode",
        f"{_BEBOP_ADDRESS}/episode?offset=100",
        f"{_BEBOP_ADDRESS}/episode?offset=200",
    ]


@pytest.mark.asyncio
async def test_mal_fetcher_anime_page_without_episodes_tab_stores_no_list(
    original_datadir, browser_serving, open_browser
) -> None:
    movie_html = (
        original_datadir.parent
        / "test_mal_episode_parser"
        / "cowboy_bebop_movie_main.html"
    ).read_text(encoding="utf-8")
    movie_address = "https://myanimelist.net/anime/5/Cowboy_Bebop__Tengoku_no_Tobira"
    browser = browser_serving(
        {
            "https://myanimelist.net/anime/5": movie_html,
            f"{movie_address}/pics": _PICS_HTML,
            f"{movie_address}/characters": _CHARACTERS_HTML,
        }
    )

    with (
        open_browser(mal_fetcher, browser),
        patch.object(mal_fetcher.asyncio, "sleep", autospec=True),
    ):
        fetched = await MalFetcher().fetch_page(
            PageKey(
                provider="mal", entity_type=EntityType.ENTITY_TYPE_ANIME, address="5"
            )
        )

    assert [response.request_name for response in fetched.responses] == [
        "main",
        "pics",
        "characters",
    ]
    assert not any("/episode" in call.args[0] for call in browser.get.call_args_list)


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
        await _fetch_bebop_work(browser, open_browser)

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
        await _fetch_bebop_work(browser, open_browser)

    assert str(raised.value) == (
        "[mal] parse error: MAL anime 1 episode list page 1 at "
        f"{_BEBOP_ADDRESS}/episode answered with MAL's 404 page, although the work "
        "page links the episode list"
    )
