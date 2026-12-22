import pytest
from enrichment.pipeline.relationship_merger import PROVIDER_PRIORITY
from enrichment.pipeline.same_word import rank_spelling, spaced_word_key, word_key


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
    ],
)
def test_word_key_spellings_of_one_word_share_key(spellings: tuple[str, ...]) -> None:
    assert len({word_key(spelling) for spelling in spellings}) == 1


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Hero of Strong Character", "Heroine of Strong Character"),
        ("World War I", "World War II"),
        ("omiai", "omimai"),
        ("Swordplay", "wordplay"),
        ("Male Harem", "Female Harem"),
        ("Crude", "rude"),
        ("10th Century", "11th Century"),
        ("Shounen", "Shounen Ai"),
    ],
)
def test_word_key_words_only_looking_alike_stay_apart(first: str, second: str) -> None:
    assert word_key(first) != word_key(second)


def test_spaced_word_key_keeps_apart_words_joined_only_by_ignoring_spaces() -> None:
    assert word_key("Watersports") == word_key("Water Sports")
    assert spaced_word_key("Watersports") != spaced_word_key("Water Sports")
    assert spaced_word_key("watersports") == spaced_word_key("Watersports")


def test_rank_spelling_lowercase_ranks_below_every_capitalized_spelling() -> None:
    positions = range(len(PROVIDER_PRIORITY) + 1)
    worst_capitalized = max(rank_spelling("Action", position) for position in positions)
    best_lowercase = min(rank_spelling("action", position) for position in positions)

    assert worst_capitalized < best_lowercase
    assert [rank_spelling("Action", position) for position in positions] == sorted(
        rank_spelling("Action", position) for position in positions
    )
    assert min(rank_spelling("Action", position) for position in positions) == 1
