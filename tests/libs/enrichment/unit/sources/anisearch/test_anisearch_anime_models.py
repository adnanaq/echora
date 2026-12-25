import pytest
from enrichment.sources.anisearch.anisearch_anime_models import (
    AniSearchAnime,
    AniSearchCharacter,
    AniSearchTitleBlock,
)
from pydantic import ValidationError


def _block(language: str, title: str, *native_titles: str) -> dict:
    return {"language": language, "title": title, "native_titles": list(native_titles)}


def _title_fields(*blocks: dict) -> tuple:
    anime = AniSearchAnime.model_validate({"title_blocks": list(blocks)})
    return anime.title, anime.title_english, anime.title_japanese, anime.titles


def test_anisearch_anime_japanese_work_takes_romaji_title_and_kanji_japanese_title() -> (
    None
):
    assert _title_fields(
        _block("ja", "Kami no Tou (2024)", "Kami no Tō (2024)", "神之塔 （2024）"),
        _block("en", "Tower of God: Season 2"),
        _block("de", "Tower of God: Staffel 2"),
    ) == (
        "Kami no Tou (2024)",
        "Tower of God: Season 2",
        "神之塔 （2024）",
        {"de": "Tower of God: Staffel 2"},
    )


def test_anisearch_anime_chinese_work_files_native_script_under_its_language() -> None:
    assert _title_fields(
        _block("zh", "Ba La La Xiao Mo Xian Zhi: Qiji Wubu", "巴啦啦小魔仙之奇迹舞步"),
        _block("en", "Balala the Fairies 2"),
    ) == (
        "Ba La La Xiao Mo Xian Zhi: Qiji Wubu",
        "Balala the Fairies 2",
        None,
        {"zh": "巴啦啦小魔仙之奇迹舞步"},
    )


def test_anisearch_anime_chinese_work_with_japanese_release_files_japanese_romaji_under_x_jat() -> (
    None
):
    assert _title_fields(
        _block("zh", "Mo Dao Zu Shi: Qianchen Pian", "魔道祖师 前尘篇"),
        _block(
            "ja",
            "Madou Soshi: Zenjin Hen",
            "Madō Soshi: Zenjin Hen",
            "魔道祖師 前塵編",
        ),
        _block("en", "The Founder of Diabolism"),
        _block("it", "The Founder of Diabolism"),
    ) == (
        "Mo Dao Zu Shi: Qianchen Pian",
        "The Founder of Diabolism",
        "魔道祖師 前塵編",
        {"zh": "魔道祖师 前尘篇", "ja-Latn": "Madou Soshi: Zenjin Hen"},
    )


def test_anisearch_anime_korean_language_code_becomes_ko() -> None:
    assert _title_fields(
        _block("kr", "Pororo Daemoheom", "뽀로로의 대모험"),
        _block("en", "Pororo to the Cookie Castle"),
        _block("fr", "Pororo au Royaume des Friandises"),
    )[3] == {"ko": "뽀로로의 대모험", "fr": "Pororo au Royaume des Friandises"}


@pytest.mark.parametrize(
    ("flag", "language"),
    [
        ("hk", "zh-Hant"),
        ("tw", "zh-Hant"),
        ("kp", "ko"),
        ("kr", "ko"),
        ("my", "ms"),
        ("sg", "en"),
        ("vn", "vi"),
        ("ph", "fil"),
        ("ja", "ja"),
        ("zh", "zh"),
        ("de", "de"),
    ],
)
def test_anisearch_title_block_flag_becomes_language_of_country(
    flag: str, language: str
) -> None:
    block = AniSearchTitleBlock.model_validate({"language": flag, "title": "Title"})

    assert block.language == language


@pytest.mark.parametrize(
    ("flag", "title", "native_title", "language"),
    [
        ("hk", "Siu Sin", "小倩", "zh-Hant"),
        ("tw", "Buxiang De Yifang", "不詳的一方", "zh-Hant"),
        ("kp", "Dalam-iwa Goseumdochi", "다람이와 고슴도치", "ko"),
    ],
)
def test_anisearch_anime_flagged_original_title_files_native_script_under_language(
    flag: str, title: str, native_title: str, language: str
) -> None:
    assert _title_fields(
        _block(flag, title, native_title),
        _block("en", "English Title"),
    )[3] == {language: native_title}


def test_anisearch_anime_singapore_flag_fills_english_title() -> None:
    assert _title_fields(
        _block("sg", "Ikeda Spa: The Story of Aiko San's Wedding Ring"),
    )[:2] == (
        "Ikeda Spa: The Story of Aiko San's Wedding Ring",
        "Ikeda Spa: The Story of Aiko San's Wedding Ring",
    )


def test_anisearch_anime_titles_repeating_another_title_left_out() -> None:
    assert _title_fields(
        _block(
            "ja", "RWBY: Hyousetsu Teikoku", "RWBY: Hyōsetsu Teikoku", "RWBY 氷雪帝国"
        ),
        _block("en", "RWBY: Ice Queendom"),
        _block("de", "RWBY: Ice Queendom"),
        _block("fr", "RWBY : Ice Queendom"),
        _block("es", "Rwby Ice Queendom 2"),
        _block("it", "rwby ice queendom 2"),
    )[3] == {"es": "Rwby Ice Queendom 2"}


def test_anisearch_anime_empty_title_blocks_gives_no_titles() -> None:
    assert _title_fields() == (None, None, None, {})


def test_anisearch_anime_without_title_blocks_keeps_given_titles() -> None:
    anime = AniSearchAnime(title="One Piece", title_japanese="ワンピース")
    assert (anime.title, anime.title_japanese, anime.titles) == (
        "One Piece",
        "ワンピース",
        {},
    )


@pytest.mark.parametrize(
    ("type_line", "episode_count"),
    [
        ("Type: TV-Series, 52 (~24 min, Total: ~20 h 48 min)", 52),
        ("Type: Web, 15 (~26 min)", 15),
        ("Type: TV-Series, 1200 (~24 min, Total: ~20 d)", 1200),
        ("Type: TV-Series, ? (~24 min)", None),
        ("Type: TV-Series", None),
        (None, None),
    ],
)
def test_anisearch_anime_type_line_gives_episode_count(
    type_line: str | None, episode_count: int | None
) -> None:
    assert AniSearchAnime.model_validate({"type": type_line}).episode_count == (
        episode_count
    )


def test_anisearch_anime_type_line_with_episode_count_keeps_type() -> None:
    anime = AniSearchAnime.model_validate({"type": "Type: Web, 15 (~26 min)"})
    assert (anime.type, anime.episode_count) == ("Web", 15)


def test_anisearch_anime_given_episode_count_kept() -> None:
    anime = AniSearchAnime.model_validate(
        {"type": "Type: TV-Series, 52 (~24 min)", "episode_count": 12}
    )
    assert anime.episode_count == 12


def test_anisearch_anime_estimated_episode_count_reads_unknown() -> None:
    anime = AniSearchAnime.model_validate(
        {"type": "Type: TV-Series, 12", "is_episode_count_estimated": True}
    )
    assert (anime.type, anime.episode_count) == ("TV-Series", None)


def test_anisearch_anime_episode_count_not_estimated_kept() -> None:
    anime = AniSearchAnime.model_validate(
        {"type": "Type: TV-Series, 12", "is_episode_count_estimated": False}
    )
    assert anime.episode_count == 12


def test_anisearch_anime_synonyms_stripped_and_blank_names_dropped() -> None:
    anime = AniSearchAnime.model_validate(
        {"synonyms": [" Age 12: Kiss, Hate, Love ", "", "OP"]}
    )
    assert anime.synonyms == ["Age 12: Kiss, Hate, Love", "OP"]


def test_anisearch_anime_synonyms_as_one_text_rejected() -> None:
    with pytest.raises(ValidationError):
        AniSearchAnime.model_validate({"synonyms": "Synonyms: OP, OneP"})


def test_anisearch_character_tags_strip_and_drop_empty_texts() -> None:
    character = AniSearchCharacter(
        source="https://www.anisearch.com/character/1234,monkey-d-luffy",
        tags=[" Pirate ", " "],
    )
    assert character.tags == ["Pirate"]
