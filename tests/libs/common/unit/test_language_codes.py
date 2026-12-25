import logging

import pytest
from common.models.language_codes import (
    UNDETERMINED_LANGUAGE,
    find_country_language,
    standardize_country_code,
    standardize_flag_language,
    standardize_language_code,
)


@pytest.mark.parametrize(
    ("provider_value", "language_code"),
    [
        ("ja", "ja"),
        ("ja_jp", "ja-JP"),
        ("pt_br", "pt-BR"),
        ("jpn", "ja"),
        ("cmn", "zh"),
        ("iw", "he"),
        ("zh-hant", "zh-Hant"),
        ("x-jat", "x-jat"),
        (" de ", "de"),
        ("und", "und"),
        ("zh-nan", "nan"),
        ("zh-hak", "hak"),
        ("zh-nan-TW", "nan-TW"),
        ("zh-yue", "yue"),
        ("en-u-ca-gregory", "en-u-ca-gregory"),
        ("ja-JP-u-ca-japanese", "ja-JP-u-ca-japanese"),
    ],
)
def test_standardize_language_code_tag_returns_standard_tag(
    provider_value: str, language_code: str
) -> None:
    assert standardize_language_code(provider_value) == language_code


@pytest.mark.parametrize(
    ("provider_value", "language_code"),
    [
        ("Japanese", "ja"),
        ("JAPANESE", "ja"),
        ("English", "en"),
        ("Mandarin", "zh"),
        ("Hebrew", "he"),
        ("Latin American Spanish", "es-419"),
    ],
)
def test_standardize_language_code_english_name_returns_tag(
    provider_value: str, language_code: str
) -> None:
    assert standardize_language_code(provider_value) == language_code


@pytest.mark.parametrize("provider_value", ["jp", "Not a language", ""])
def test_standardize_language_code_unknown_word_returns_undetermined_and_logs_warning(
    provider_value: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        language_code = standardize_language_code(provider_value)

    assert language_code == UNDETERMINED_LANGUAGE
    assert repr(provider_value) in caplog.text


def test_standardize_language_code_non_string_returns_value_unchanged() -> None:
    assert standardize_language_code(12) == 12


@pytest.mark.parametrize(
    ("provider_value", "country_code"),
    [
        ("JP", "JP"),
        ("jp", "JP"),
        (" kr ", "KR"),
        ("UK", "GB"),
        ("bu", "MM"),
        ("aq", "AQ"),
        ("SS", "SS"),
        ("BQ", "BQ"),
    ],
)
def test_standardize_country_code_iso_code_returns_upper_case_code(
    provider_value: str, country_code: str
) -> None:
    assert standardize_country_code(provider_value) == country_code


@pytest.mark.parametrize(
    "provider_value",
    ["XX", "ZZ", "AA", "JPN", "419", "Japan", "J1", "EU", "EZ", "UN", "AC", "IC", "TA"],
)
def test_standardize_country_code_unknown_code_returns_none_and_logs_warning(
    provider_value: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        country_code = standardize_country_code(provider_value)

    assert country_code is None
    assert repr(provider_value) in caplog.text


def test_standardize_country_code_empty_text_returns_none_without_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        country_code = standardize_country_code("  ")

    assert country_code is None
    assert caplog.text == ""


def test_standardize_country_code_non_string_returns_value_unchanged() -> None:
    assert standardize_country_code(81) == 81


@pytest.mark.parametrize(
    ("country_code", "language_code"),
    [
        ("tw", "zh-Hant"),
        ("hk", "zh-Hant"),
        ("CN", "zh"),
        ("my", "ms"),
        ("sg", "en"),
        ("kp", "ko"),
        ("kr", "ko"),
        ("vn", "vi"),
        ("ph", "fil"),
        (" jp ", "ja"),
        ("br", "pt"),
    ],
)
def test_find_country_language_assigned_country_returns_main_language(
    country_code: str, language_code: str
) -> None:
    assert find_country_language(country_code) == language_code


@pytest.mark.parametrize(
    "country_code", ["aq", "xx", "zz", "aa", "ja", "en", "", "jpn"]
)
def test_find_country_language_no_country_or_no_language_returns_none(
    country_code: str,
) -> None:
    assert find_country_language(country_code) is None


@pytest.mark.parametrize(
    ("flag", "language_code"),
    [
        ("tw", "zh-Hant"),
        ("my", "ms"),
        ("sg", "en"),
        ("kp", "ko"),
        ("vn", "vi"),
        ("ph", "fil"),
        ("us", "en"),
        ("fr", "fr"),
        ("ja", "ja"),
        ("en", "en"),
        ("ko", "ko"),
        ("zh", "zh"),
    ],
)
def test_standardize_flag_language_flag_or_language_code_returns_language(
    flag: str, language_code: str
) -> None:
    assert standardize_flag_language(flag) == language_code


def test_standardize_flag_language_unknown_code_returns_undetermined_and_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        language_code = standardize_flag_language("qq")

    assert language_code == UNDETERMINED_LANGUAGE
    assert "'qq'" in caplog.text


def test_standardize_flag_language_non_string_returns_value_unchanged() -> None:
    assert standardize_flag_language(7) == 7
