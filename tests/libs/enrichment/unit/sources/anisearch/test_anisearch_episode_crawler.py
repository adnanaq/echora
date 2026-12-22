"""Unit tests for anisearch_episode_crawler (plain HTTP + lxml XPath)."""

import json
import re
from pathlib import Path
from unittest.mock import patch

import pytest
from enrichment.sources.anisearch import anisearch_episode_crawler as crawler_module
from enrichment.sources.anisearch.anisearch_episode_crawler import (
    _XPATHS,
    AniSearchEpisodeCrawler,
    _extract_episodes_from_html,
    _fetch_anisearch_episode_data,
    _parse_episode_row,
    fetch_anisearch_episodes,
)
from enrichment.sources.base.framework import NullRepository
from enrichment.sources.base.polite_http import FetchedPage

_URL = "https://www.anisearch.com/anime/2227,one-piece"
_EDGE_CASE_EPISODE_NUMBERS = ("1", "2", "279", "457", "50", "1144", "1200")


@pytest.fixture
def one_piece_episodes_raw(read_page) -> dict:
    values = _extract_episodes_from_html(read_page("one_piece_episodes"))
    assert values is not None
    rows_by_number = {
        re.sub(r"\D.*", "", row["episode_number_raw"]): row
        for row in values["episodes"]
    }
    return {
        "episodes": [rows_by_number[number] for number in _EDGE_CASE_EPISODE_NUMBERS]
    }


def test_extract_episodes_from_html_saved_page_matches_saved_values(
    read_page, data_regression
) -> None:
    data_regression.check(
        _extract_episodes_from_html(read_page("one_piece_episodes")),
        basename="one_piece_episodes",
    )


# ---------------------------------------------------------------------------
# _XPATHS
# ---------------------------------------------------------------------------


def test_xpaths_has_episode_rows_key() -> None:
    assert "episode_rows" in _XPATHS
    assert "episode-card" in _XPATHS["episode_rows"]


def test_xpaths_has_all_field_keys() -> None:
    assert {
        "episode_number_raw",
        "runtime",
        "release_date",
        "title_en",
        "title_ja",
        "title_de",
        "title_fr",
        "title_it",
    } <= set(_XPATHS)


def test_xpaths_episode_number_raw_targets_number_and_markers() -> None:
    assert "episodeNumber" in _XPATHS["episode_number_raw"]
    assert "episode-marker" in _XPATHS["episode_number_raw"]


# ---------------------------------------------------------------------------
# _extract_episodes_from_html
# ---------------------------------------------------------------------------


def test_extract_episodes_empty_html_returns_none() -> None:
    assert _extract_episodes_from_html("") is None


def test_extract_episodes_no_table_returns_empty_list() -> None:
    raw = _extract_episodes_from_html("<html><body><p>nothing</p></body></html>")
    assert raw is not None
    assert raw["episodes"] == []


# ---------------------------------------------------------------------------
# normalize_identifier
# ---------------------------------------------------------------------------


def test_normalize_passes_through_valid_url() -> None:
    crawler = AniSearchEpisodeCrawler(NullRepository())
    url = "https://www.anisearch.com/anime/18878,dan-da-dan/episodes"
    assert crawler.normalize_identifier(url) == url


def test_normalize_rejects_non_anisearch_url() -> None:
    crawler = AniSearchEpisodeCrawler(NullRepository())
    with pytest.raises(ValueError, match="Not an AniSearch"):
        crawler.normalize_identifier("https://myanimelist.net/anime/123")


# ---------------------------------------------------------------------------
# _parse_episode_row
# ---------------------------------------------------------------------------


def test_parse_episode_row_normal_episode() -> None:
    raw = {
        "episode_number_raw": "1",
        "runtime": "24 min",
        "release_date": "20. Oct 1999",
        "title_en": "I'm Luffy! The Man Who's Gonna Be King Of The Pirates!",
        "title_ja": "Ore wa Luffy! Kaizoku Ou ni naru Otoko da! (俺はルフィ!海賊王になる男だ!)",
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["episode_number"] == 1
    assert result["is_filler"] is False
    assert result["is_recap"] is False
    assert result["duration"] == 1440
    assert result["aired"] == "1999-10-20"
    assert result["title"] == "I'm Luffy! The Man Who's Gonna Be King Of The Pirates!"
    assert result["title_romaji"] == "Ore wa Luffy! Kaizoku Ou ni naru Otoko da!"
    assert result["title_japanese"] == "俺はルフィ!海賊王になる男だ!"


def test_parse_episode_row_filler_only() -> None:
    raw = {
        "episode_number_raw": "50Filler",
        "runtime": "24 min",
        "release_date": None,
        "title_en": None,
        "title_ja": None,
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["episode_number"] == 50
    assert result["is_filler"] is True
    assert result["is_recap"] is False


def test_parse_episode_row_recap_only() -> None:
    raw = {
        "episode_number_raw": "457Recap",
        "runtime": None,
        "release_date": None,
        "title_en": None,
        "title_ja": None,
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["episode_number"] == 457
    assert result["is_filler"] is False
    assert result["is_recap"] is True


def test_parse_episode_row_filler_and_recap() -> None:
    raw = {
        "episode_number_raw": "279FillerRecap",
        "runtime": "24 min",
        "release_date": None,
        "title_en": None,
        "title_ja": None,
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["episode_number"] == 279
    assert result["is_filler"] is True
    assert result["is_recap"] is True


def test_parse_episode_row_strips_dubbed_title_prefix() -> None:
    raw = {
        "episode_number_raw": "1",
        "runtime": "24 min",
        "release_date": "20. Oct 1999",
        "title_en": "I'm Gonna Be King of the Pirates! [4Kids Ep 1] | I'm Luffy! The Man Who's Gonna Be King Of The Pirates!",
        "title_ja": None,
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["title"] == "I'm Luffy! The Man Who's Gonna Be King Of The Pirates!"


def test_parse_episode_row_future_episode_nulls() -> None:
    raw = {
        "episode_number_raw": "1157",
        "runtime": None,
        "release_date": None,
        "title_en": None,
        "title_ja": None,
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["episode_number"] == 1157
    assert result["is_filler"] is False
    assert result["is_recap"] is False
    assert result["duration"] is None
    assert result["aired"] is None
    assert result["title"] is None


def test_parse_episode_row_question_mark_values_become_none() -> None:
    raw = {
        "episode_number_raw": "1157",
        "runtime": "?",
        "release_date": "?",
        "title_en": "",
        "title_ja": "",
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["duration"] is None
    assert result["aired"] is None
    assert result["title"] is None


def test_parse_episode_row_returns_none_without_episode_number() -> None:
    assert _parse_episode_row({"episode_number_raw": "", "title_en": "Title"}) is None


def test_parse_episode_row_title_ja_without_kanji() -> None:
    raw = {
        "episode_number_raw": "1",
        "runtime": None,
        "release_date": None,
        "title_en": None,
        "title_ja": "Ore wa Luffy",
    }
    result = _parse_episode_row(raw)
    assert result is not None
    assert result["title_romaji"] == "Ore wa Luffy"
    assert result["title_japanese"] is None


# ---------------------------------------------------------------------------
# fetch_anisearch_episodes — async, mocked
# ---------------------------------------------------------------------------


def _episodes_page(html: str | None) -> FetchedPage | None:
    return None if html is None else FetchedPage(url=f"{_URL}/episodes", html=html)


@pytest.mark.usefixtures("cache_off")
async def test_fetch_anisearch_episodes_real_page_returns_parsed_list(
    one_piece_episodes_raw: dict,
) -> None:
    with (
        patch.object(
            crawler_module,
            "fetch_anisearch_page",
            autospec=True,
            return_value=_episodes_page("<html></html>"),
        ),
        patch.object(
            crawler_module,
            "_extract_episodes_from_html",
            autospec=True,
            return_value=one_piece_episodes_raw,
        ),
    ):
        result = await fetch_anisearch_episodes(_URL)

    assert result is not None
    assert len(result) == 7
    assert result[0]["episode_number"] == 1
    assert (
        result[0]["title"] == "I’m Luffy! The Man Who’s Gonna Be King Of The Pirates!"
    )
    assert result[2]["is_filler"] is True
    assert result[2]["is_recap"] is True
    assert result[3]["is_recap"] is True
    assert result[3]["is_filler"] is False
    assert result[4]["is_filler"] is True
    assert result[4]["is_recap"] is False
    assert result[0]["titles"] == {
        "de": "Hier kommt Ruffy, der künftige König der Piraten!",
        "fr": "Je suis Luffy ! Celui qui deviendra Roi des pirates !",
        "it": "Il ragazzo di gomma",
    }
    assert set(result[1]["titles"].keys()) == {"de", "fr", "it"}
    assert set(result[5]["titles"]) == {"de"}
    assert result[5]["episode_number"] == 1144


@pytest.mark.usefixtures("cache_off")
async def test_fetch_anisearch_episodes_page_unreadable_returns_none() -> None:
    with patch.object(
        crawler_module, "fetch_anisearch_page", autospec=True, return_value=None
    ):
        assert await fetch_anisearch_episodes(_URL) is None


@pytest.mark.usefixtures("cache_off")
async def test_fetch_anisearch_episodes_unparseable_rows_dropped(
    one_piece_episodes_raw: dict,
) -> None:
    episodes = one_piece_episodes_raw["episodes"]
    with_bad_row = {"episodes": [episodes[0], {"episode_number_raw": ""}, episodes[1]]}
    with (
        patch.object(
            crawler_module,
            "fetch_anisearch_page",
            autospec=True,
            return_value=_episodes_page("<html></html>"),
        ),
        patch.object(
            crawler_module,
            "_extract_episodes_from_html",
            autospec=True,
            return_value=with_bad_row,
        ),
    ):
        result = await fetch_anisearch_episodes(_URL)

    assert result is not None
    assert [episode["episode_number"] for episode in result] == [1, 2]


@pytest.mark.usefixtures("cache_off")
async def test_fetch_anisearch_episode_data_empty_page_returns_none() -> None:
    with patch.object(
        crawler_module,
        "fetch_anisearch_page",
        autospec=True,
        return_value=_episodes_page(""),
    ):
        assert await _fetch_anisearch_episode_data(_URL) is None


@pytest.mark.usefixtures("cache_off")
async def test_fetch_anisearch_episode_data_real_html_returns_all_rows(
    read_page,
) -> None:
    with patch.object(
        crawler_module,
        "fetch_anisearch_page",
        autospec=True,
        return_value=_episodes_page(read_page("one_piece_episodes")),
    ):
        result = await _fetch_anisearch_episode_data(_URL)

    assert result == _extract_episodes_from_html(read_page("one_piece_episodes"))


def test_get_extraction_schema_returns_xpaths() -> None:
    crawler = AniSearchEpisodeCrawler(NullRepository())
    schema = crawler.get_extraction_schema()
    assert schema == {"xpaths": _XPATHS}


@pytest.mark.usefixtures("cache_off")
async def test_fetch_anisearch_episodes_output_path_writes_each_episode(
    tmp_path: Path, one_piece_episodes_raw: dict
) -> None:
    output = tmp_path / "episodes.jsonl"
    with (
        patch.object(
            crawler_module,
            "fetch_anisearch_page",
            autospec=True,
            return_value=_episodes_page("<html></html>"),
        ),
        patch.object(
            crawler_module,
            "_extract_episodes_from_html",
            autospec=True,
            return_value=one_piece_episodes_raw,
        ),
    ):
        result = await fetch_anisearch_episodes(_URL, output_path=str(output))

    assert result is not None
    assert len(result) == 7
    assert len([json.loads(line) for line in output.read_text().splitlines()]) == 7
