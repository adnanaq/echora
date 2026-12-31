import logging

import pytest
from common.models import base
from common.models.anime import AnimeStatus, AnimeType
from common.models.base import ProviderMappedEnum


def test_from_provider_value_repeated_lookups_build_word_map_once_per_enum() -> None:
    built_maps: list[str] = []

    class Season(ProviderMappedEnum):
        WINTER = "WINTER"

        @classmethod
        def provider_value_map(cls) -> dict[str, Season]:
            built_maps.append(cls.__name__)
            return {"cold": cls.WINTER}

    class Weather(ProviderMappedEnum):
        SNOW = "SNOW"

        @classmethod
        def provider_value_map(cls) -> dict[str, Weather]:
            built_maps.append(cls.__name__)
            return {"cold": cls.SNOW}

    for _ in range(3):
        assert Season.from_provider_value("Cold ") is Season.WINTER
        assert Weather.from_provider_value("cold") is Weather.SNOW
        assert Season.from_provider_value("hot") is None

    assert built_maps == ["Season", "Weather"]


@pytest.mark.parametrize("enum", ProviderMappedEnum.__subclasses__())
def test_from_provider_value_every_listed_word_returns_mapped_value(
    enum: type[ProviderMappedEnum],
) -> None:
    provider_words = enum.provider_value_map()

    assert provider_words
    assert {
        word: enum.from_provider_value(f" {word} ") for word in provider_words
    } == provider_words


def test_build_provider_words_change_attempt_fails() -> None:
    provider_words = base._build_provider_words(AnimeStatus)

    with pytest.raises(TypeError):
        provider_words["airing"] = AnimeStatus.UNKNOWN


def test_provider_value_or_fallback_unknown_word_warns_on_every_lookup(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="common.models.base"):
        assert [AnimeType("hologram"), AnimeType("hologram")] == [
            AnimeType.UNKNOWN,
            AnimeType.UNKNOWN,
        ]

    assert (
        caplog.messages
        == ["AnimeType has no canonical value for 'hologram'; using UNKNOWN"] * 2
    )
