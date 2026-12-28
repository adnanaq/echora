from unittest.mock import create_autospec

import inflect
import pytest
from enrichment.pipeline import same_word
from enrichment.pipeline.relationship_merger import PROVIDER_PRIORITY
from enrichment.pipeline.same_word import (
    build_spaced_word_key,
    build_word_key,
    rank_spelling,
)


@pytest.mark.parametrize(
    "spellings",
    [
        ("Aliens", "alien", "Alien"),
        ("Super Power", "Superpower", "Superpowers", "super power"),
        ("Sci-Fi", "Sci Fi", "Science Fiction", "Science-Fiction", "science fiction"),
        ("Cross Dressing", "Crossdressing", "cross-dressing"),
        ("Anti-Hero", "antihero"),
        ("Witch", "Witches"),
        ("Elf", "Elves"),
        ("Superhero", "Superheroes"),
        ("Zombie", "Zombies"),
        ("Rivalries", "rivalry"),
        ("Kaiju", "Kaijuu"),
        ("Shogi", "shougi"),
        ("Modeling", "Modelling"),
        ("LGBTQ+ Themes", "LGBT Themes"),
        ("Anthropomorphic", "Anthropomorphism"),
        ("Bakumatsu   Meiji Period", "Bakumatsu - Meiji Period"),
        ("Iyashikei", "iyashi-kei"),
        ("Virus", "Viruses", "virus"),
        ("Octopus", "Octopuses"),
        ("Kami", "Kamis"),
        ("Taxi", "Taxis"),
        ("Ski", "Skis"),
        ("Water Ski", "Water Skis"),
        ("Menu", "Menus"),
        ("Otaku", "Otakus"),
        ("Samurai", "Samurais"),
        ("Alibi", "Alibis"),
        ("Class", "Classes"),
        ("Crisis", "Crises"),
        ("Lens", "Lenses"),
    ],
)
def test_build_word_key_spellings_of_one_word_share_key(
    spellings: tuple[str, ...],
) -> None:
    assert len({build_word_key(spelling) for spelling in spellings}) == 1


@pytest.mark.parametrize(
    ("first_word", "second_word"),
    [
        ("Hero of Strong Character", "Heroine of Strong Character"),
        ("World War I", "World War II"),
        ("omiai", "omimai"),
        ("Swordplay", "wordplay"),
        ("Male Harem", "Female Harem"),
        ("Crude", "rude"),
        ("10th Century", "11th Century"),
        ("Shounen", "Shounen Ai"),
        ("Us", "Me"),
        ("Them", "It"),
        ("Theirs", "Its"),
    ],
)
def test_build_word_key_words_only_looking_alike_stay_apart(
    first_word: str, second_word: str
) -> None:
    assert build_word_key(first_word) != build_word_key(second_word)


@pytest.mark.parametrize(
    ("spelling", "word_key"),
    [
        ("Robots", "robot"),
        ("Virus", "viru"),
        ("Viruses", "viru"),
        ("Octopus", "octopu"),
        ("Octopuses", "octopu"),
        ("Space Opera", "spaceopu"),
        ("Crisis", "crisi"),
        ("Crises", "crisi"),
        ("Class", "class"),
        ("Classes", "class"),
        ("Lens", "len"),
        ("Lenses", "len"),
        ("Kami", "kami"),
        ("Kamis", "kami"),
        ("Taxi", "taxi"),
        ("Taxis", "taxi"),
        ("Ski", "ski"),
        ("Skis", "ski"),
        ("Menu", "menu"),
        ("Menus", "menu"),
        ("Otaku", "otaku"),
        ("Otakus", "otaku"),
        ("Elf", "elf"),
        ("Elves", "elf"),
        ("Rivalry", "rivalry"),
        ("Rivalries", "rivalry"),
        ("Sports", "sport"),
        ("Sci-Fi", "scifi"),
        ("Super Powers", "superpower"),
        ("Them", "them"),
        ("???", ""),
    ],
)
def test_build_word_key_spelling_returns_exact_key(
    spelling: str, word_key: str
) -> None:
    assert build_word_key(spelling) == word_key


def test_build_word_key_singular_forms_repeating_in_circle_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_autospec(inflect.engine, instance=True)
    engine.singular_noun.side_effect = {"zigword": "zagword", "zagword": "zigword"}.get
    monkeypatch.setattr(same_word, "_inflect_engine", engine)

    assert build_word_key("zigword") == "zagword"
    assert engine.singular_noun.call_count == 2


def test_build_spaced_word_key_keeps_apart_words_joined_only_by_ignoring_spaces() -> (
    None
):
    assert build_word_key("Watersports") == build_word_key("Water Sports")
    assert build_spaced_word_key("Watersports") != build_spaced_word_key("Water Sports")
    assert build_spaced_word_key("watersports") == build_spaced_word_key("Watersports")


def test_rank_spelling_lowercase_ranks_below_every_capitalized_spelling() -> None:
    provider_positions = range(len(PROVIDER_PRIORITY) + 1)
    worst_capitalized_rank = max(
        rank_spelling("Action", provider_position)
        for provider_position in provider_positions
    )
    best_lowercase_rank = min(
        rank_spelling("action", provider_position)
        for provider_position in provider_positions
    )

    assert worst_capitalized_rank < best_lowercase_rank
    assert [
        rank_spelling("Action", provider_position)
        for provider_position in provider_positions
    ] == sorted(
        rank_spelling("Action", provider_position)
        for provider_position in provider_positions
    )
    assert (
        min(
            rank_spelling("Action", provider_position)
            for provider_position in provider_positions
        )
        == 1
    )
