"""Fixtures for MAL crawler unit tests.

Fixtures are real captured HTML from live MAL pages:
- mal_anime_html:                   https://myanimelist.net/anime/21 (2026-06-09)
- mal_anime_pics_html:              https://myanimelist.net/anime/21/One_Piece/pics (2026-10-05)
- mal_anime_not_found_html:         https://myanimelist.net/anime/60661 (2026-10-05, HTTP 404, deleted entry)
- mal_anime_extracted:              XPath-extracted dict from mal_anime_html (with _url/_picture_urls)
- mal_character_html:               https://myanimelist.net/character/40 (2026-06-09, with scroll)
- mal_character_extracted:          XPath-extracted dict from mal_character_html
- mal_char_refs_html:               https://myanimelist.net/anime/21/.../characters (2026-06-09, 5-row subset)
- mal_episode_html:                 https://myanimelist.net/anime/21/One_Piece/episode/1 (2026-06-09)
- mal_episode_filler_html:          https://myanimelist.net/anime/21/One_Piece/episode/50 (2026-06-09)
- mal_episode_recap_html:           https://myanimelist.net/anime/21/One_Piece/episode/279 (2026-06-09)
- mal_episode_no_synopsis_html:     https://myanimelist.net/anime/21/One_Piece/episode/1152 (2026-06-09)
- mal_episode_extracted:            XPath-extracted dict from mal_episode_html
- mal_episode_filler_extracted:     XPath-extracted dict from mal_episode_filler_html
- mal_episode_recap_extracted:      XPath-extracted dict from mal_episode_recap_html
- mal_episode_no_synopsis_extracted: XPath-extracted dict from mal_episode_no_synopsis_html

Saved pages read through ``read_page`` sit in the folder named after the test module
that reads them, next to the values ``data_regression`` saved from them
(``<page>.yml``). Regenerate those with plain pytest (``--force-regen``), not Pants,
and review the diff. Each item reads ``<file>: <address>, captured <date>``.

- test_mal_episode_parser/one_piece_episodes.html:
  https://myanimelist.net/anime/21/One_Piece/episode, captured on 2026-11-27.
- test_mal_episode_parser/one_piece_episodes_offset_100.html:
  https://myanimelist.net/anime/21/One_Piece/episode?offset=100, captured on
  2026-11-27.
- test_mal_episode_parser/one_piece_episodes_offset_200.html:
  https://myanimelist.net/anime/21/One_Piece/episode?offset=200, captured on
  2026-11-27.
- test_mal_episode_parser/cowboy_bebop_episodes.html:
  https://myanimelist.net/anime/1/Cowboy_Bebop/episode, captured on 2026-11-27.
- test_mal_episode_parser/cowboy_bebop_main.html:
  https://myanimelist.net/anime/1, captured on 2026-11-29. Its tab bar links the
  episode list.
- test_mal_episode_parser/cowboy_bebop_movie_main.html:
  https://myanimelist.net/anime/5, captured on 2026-11-29. A movie whose tab bar has
  no episode list, and whose ``/episode`` address answers with MAL's 404 page.
"""

from pathlib import Path

import pytest

_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def mal_anime_html() -> str:
    return (_FIXTURES / "mal_anime_21.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_anime_kingdom_6th_season_html() -> str:
    return (_FIXTURES / "mal_anime_kingdom_6th_season.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_anime_pics_html() -> str:
    return (_FIXTURES / "mal_anime_21_pics.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_anime_empty_pics_html() -> str:
    return (_FIXTURES / "mal_anime_pics_empty.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_anime_not_found_html() -> str:
    return (_FIXTURES / "mal_anime_60661_not_found.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_anime_extracted(mal_anime_html, mal_anime_pics_html) -> dict:
    from enrichment.sources.mal.mal_anime_crawler import (
        _extract_anime_from_html,
        _extract_pics_from_html,
    )

    raw = _extract_anime_from_html(mal_anime_html)
    assert raw is not None, "HTML fixture produced no extraction — fixture may be stale"
    raw["_url"] = "https://myanimelist.net/anime/21/One_Piece"
    raw["_picture_urls"] = _extract_pics_from_html(mal_anime_pics_html)
    return raw


@pytest.fixture(scope="session")
def mal_character_html() -> str:
    return (_FIXTURES / "mal_character_40.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_char_refs_html() -> str:
    return (_FIXTURES / "mal_char_refs_21.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_character_extracted(mal_character_html) -> dict:
    from enrichment.sources.mal.mal_character_crawler import (
        _extract_character_from_html,
    )

    raw = _extract_character_from_html(mal_character_html)
    assert raw is not None, "HTML fixture produced no extraction — fixture may be stale"
    return raw


@pytest.fixture(scope="session")
def mal_character_content_html(mal_character_html) -> str:
    """The page's content block, which the regex helpers parse.

    The crawler consumes this during extraction and does not keep it, so tests
    that exercise those helpers directly re-derive it here.
    """
    from enrichment.sources.mal.mal_character_crawler import _XPATHS
    from lxml import etree

    tree = etree.fromstring(
        mal_character_html.encode(), etree.HTMLParser(encoding="utf-8")
    )
    els = tree.xpath(_XPATHS["content"])
    assert els, "content block not found — fixture may be stale"
    return etree.tostring(els[0], encoding="unicode", method="html")


@pytest.fixture(scope="session")
def mal_episode_html() -> str:
    return (_FIXTURES / "mal_episode_1.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_episode_filler_html() -> str:
    return (_FIXTURES / "mal_episode_50.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_episode_recap_html() -> str:
    return (_FIXTURES / "mal_episode_279.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_episode_no_synopsis_html() -> str:
    return (_FIXTURES / "mal_episode_1152.html").read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def mal_episode_extracted(mal_episode_html) -> dict:
    from enrichment.sources.mal.mal_episode_parser import extract_episode_from_html

    raw = extract_episode_from_html(mal_episode_html)
    assert raw is not None, "HTML fixture produced no extraction — fixture may be stale"
    return raw


@pytest.fixture(scope="session")
def mal_episode_filler_extracted(mal_episode_filler_html) -> dict:
    from enrichment.sources.mal.mal_episode_parser import extract_episode_from_html

    raw = extract_episode_from_html(mal_episode_filler_html)
    assert raw is not None, "HTML fixture produced no extraction — fixture may be stale"
    return raw


@pytest.fixture(scope="session")
def mal_episode_recap_extracted(mal_episode_recap_html) -> dict:
    from enrichment.sources.mal.mal_episode_parser import extract_episode_from_html

    raw = extract_episode_from_html(mal_episode_recap_html)
    assert raw is not None, "HTML fixture produced no extraction — fixture may be stale"
    return raw


@pytest.fixture(scope="session")
def mal_episode_no_synopsis_extracted(mal_episode_no_synopsis_html) -> dict:
    from enrichment.sources.mal.mal_episode_parser import extract_episode_from_html

    raw = extract_episode_from_html(mal_episode_no_synopsis_html)
    assert raw is not None, "HTML fixture produced no extraction — fixture may be stale"
    return raw
