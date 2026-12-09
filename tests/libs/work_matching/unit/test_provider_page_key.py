import pytest
from work_matching.provider_page_key import (
    PROVIDERS,
    REFERENCE_ORDER,
    build_page_address,
    has_repeated_provider,
    is_mal_page,
    read_page_id,
    read_page_kind,
    read_page_provider,
    resolve_page_key,
)


@pytest.mark.parametrize(
    ("first_address", "second_address"),
    [
        (
            "https://myanimelist.net/anime/21/One_Piece",
            "https://myanimelist.net/anime/21",
        ),
        (
            "https://www.anisearch.com/anime/2227,one-piece",
            "https://anisearch.com/anime/2227",
        ),
        (
            "https://anidb.net/perl-bin/animedb.pl?show=anime&aid=69",
            "https://anidb.net/anime/69",
        ),
        (
            "http://anidb.net/perl-bin/animedb.pl?aid=69&show=anime",
            "https://anidb.net/anime/69",
        ),
        ("https://WWW.MyAnimeList.net/anime/21", "https://myanimelist.net/anime/21"),
        ("https://kitsu.io/anime/12", "https://kitsu.app/anime/12"),
        (
            "https://www.anime-planet.com/anime/one-piece",
            "https://anime-planet.com/anime/one-piece",
        ),
        (
            "http://www.animenewsnetwork.com/encyclopedia/anime.php?page=2&id=836",
            "https://animenewsnetwork.com/encyclopedia/anime.php?id=836",
        ),
        ("https://www.animecountdown.com/38636", "https://animecountdown.com/38636"),
        (
            "https://www.animeschedule.net/anime/one-piece/",
            "https://animeschedule.net/anime/one-piece",
        ),
        (
            "https://myanimelist.net/character/40/Luffy_Monkey_D",
            "https://myanimelist.net/character/40",
        ),
        (
            "https://anilist.co/character/40/Monkey-D-Luffy",
            "https://anilist.co/character/40",
        ),
        (
            "https://www.anisearch.com/character/4852,monkey-d-ruffy",
            "https://anisearch.com/character/4852",
        ),
        ("https://anidb.net/character/1954/", "https://anidb.net/character/1954"),
        (
            "https://kitsu.io/characters/monkey-d-luffy",
            "https://kitsu.app/characters/monkey-d-luffy",
        ),
        (
            "https://www.anime-planet.com/characters/monkey-d-luffy",
            "https://anime-planet.com/characters/monkey-d-luffy",
        ),
        (
            "https://myanimelist.net/anime/21/One_Piece/episode/1",
            "https://myanimelist.net/anime/21/episode/1",
        ),
        ("https://www.anidb.net/episode/412", "https://anidb.net/episode/412"),
    ],
)
def test_resolve_page_key_two_spellings_give_one_key(
    first_address: str, second_address: str
) -> None:
    assert resolve_page_key(first_address) == resolve_page_key(second_address)


def test_resolve_page_key_recognised_page_gives_provider_kind_and_id() -> None:
    assert (
        resolve_page_key("https://myanimelist.net/anime/21/One_Piece") == "mal:anime:21"
    )


def test_resolve_page_key_animeschedule_page_gives_slug_key() -> None:
    assert (
        resolve_page_key("https://animeschedule.net/anime/one-piece")
        == "animeschedule:anime:one-piece"
    )


def test_resolve_page_key_character_page_gives_character_kind() -> None:
    assert (
        resolve_page_key("https://myanimelist.net/character/40/Luffy_Monkey_D")
        == "mal:character:40"
    )


def test_resolve_page_key_character_and_anime_with_same_id_stay_apart() -> None:
    assert resolve_page_key("https://myanimelist.net/character/21") != (
        resolve_page_key("https://myanimelist.net/anime/21")
    )


def test_resolve_page_key_mal_episode_page_gives_work_id_and_episode_number() -> None:
    assert (
        resolve_page_key("https://myanimelist.net/anime/21/One_Piece/episode/1")
        == "mal:episode:21:1"
    )


def test_resolve_page_key_mal_episode_list_keeps_anime_kind() -> None:
    assert (
        resolve_page_key("https://myanimelist.net/anime/21/One_Piece/episode")
        == "mal:anime:21"
    )


def test_resolve_page_key_kitsu_slug_and_number_stay_apart() -> None:
    assert resolve_page_key("https://kitsu.io/anime/one-piece") != resolve_page_key(
        "https://kitsu.app/anime/12"
    )


def test_resolve_page_key_id_prefix_of_another_id_stays_apart() -> None:
    assert resolve_page_key("https://myanimelist.net/anime/466") != resolve_page_key(
        "https://myanimelist.net/anime/46633"
    )


def test_resolve_page_key_animecountdown_page_gives_anime_kind() -> None:
    assert (
        resolve_page_key("https://animecountdown.com/38636")
        == "animecountdown:anime:38636"
    )


def test_resolve_page_key_id_followed_by_letters_keeps_address() -> None:
    address = "https://myanimelist.net/anime/21extra"
    assert resolve_page_key(address) == address


def test_resolve_page_key_unrecognised_address_drops_www_host_case_and_trailing_slash() -> (
    None
):
    assert (
        resolve_page_key("HTTPS://WWW.Example.com/Show/") == "https://example.com/Show"
    )


def test_resolve_page_key_address_without_scheme_keeps_address() -> None:
    assert resolve_page_key("myanimelist.net/anime/21/") == "myanimelist.net/anime/21"


def test_resolve_page_key_ann_manga_page_gives_manga_key() -> None:
    assert (
        resolve_page_key("https://www.animenewsnetwork.com/encyclopedia/manga.php?id=1")
        == "ann:manga:1"
    )


def test_resolve_page_key_ann_page_without_id_keeps_address() -> None:
    assert (
        resolve_page_key(
            "https://www.animenewsnetwork.com/encyclopedia/anime.php?list=A"
        )
        == "https://animenewsnetwork.com/encyclopedia/anime.php?list=A"
    )


def test_resolve_page_key_anidb_legacy_non_anime_page_keeps_address() -> None:
    address = "https://anidb.net/perl-bin/animedb.pl?show=character&aid=69"
    assert resolve_page_key(address) == address


def test_read_page_provider_recognised_key_gives_provider() -> None:
    assert read_page_provider(resolve_page_key("https://anidb.net/anime/69")) == "anidb"


def test_read_page_provider_unrecognised_key_gives_none() -> None:
    assert read_page_provider(resolve_page_key("https://example.com/show")) is None


@pytest.mark.parametrize(
    ("page_key", "is_mal"),
    [("mal:anime:21", True), ("anidb:anime:69", False), ("https://example.com", False)],
)
def test_is_mal_page_only_mal_keys_return_true(page_key, is_mal) -> None:
    assert is_mal_page(page_key) is is_mal


def test_reference_order_starts_with_merged_id_providers() -> None:
    assert REFERENCE_ORDER[:6] == (
        "mal",
        "anilist",
        "anidb",
        "kitsu",
        "anime_planet",
        "anisearch",
    )


@pytest.mark.parametrize(
    ("page_keys", "expected"),
    [
        (["mal:anime:1", "kitsu:anime:1", "mal:anime:2"], True),
        (["mal:anime:1", "kitsu:anime:1"], False),
        (["https://example.com/first", "https://example.com/second"], False),
    ],
)
def test_has_repeated_provider_counts_pages_of_known_providers(
    page_keys: list[str], expected: bool
) -> None:
    assert has_repeated_provider(page_keys) is expected


@pytest.mark.parametrize(
    ("page_key", "page_kind"),
    [
        ("anilist:manga:119534", "manga"),
        ("mal:anime:21", "anime"),
        ("mal:character:40", "character"),
        ("mal:episode:21:1", "episode"),
        ("https://example.com/show", None),
    ],
)
def test_read_page_kind_gives_kind_of_recognised_key(
    page_key: str, page_kind: str | None
) -> None:
    assert read_page_kind(page_key) == page_kind


def test_read_page_id_recognised_key_gives_id() -> None:
    assert read_page_id("animecountdown:anime:38636") == "38636"


def test_read_page_id_unrecognised_key_gives_key() -> None:
    assert read_page_id("https://example.com/show") == "https://example.com/show"


def test_read_page_id_id_with_colon_kept_whole() -> None:
    assert read_page_id("anime_planet:anime:re:zero") == "re:zero"


@pytest.mark.parametrize(
    "address",
    [
        "https://myanimelist.net/anime/65124",
        "https://myanimelist.net/manga/2",
        "https://anilist.co/anime/182615",
        "https://kitsu.app/anime/40741",
        "https://kitsu.app/anime/one-piece",
        "https://anidb.net/anime/1159",
        "https://anime-planet.com/anime/raise-a-suilen-nvade-show",
        "https://anisearch.com/anime/9010",
        "https://animenewsnetwork.com/encyclopedia/anime.php?id=32920",
        "https://livechart.me/anime/12932",
        "https://simkl.com/anime/48858",
        "https://animecountdown.com/48858",
        "https://animeschedule.net/anime/one-piece",
        "https://myanimelist.net/character/40",
        "https://kitsu.app/characters/monkey-d-luffy",
        "https://anime-planet.com/characters/monkey-d-luffy",
        "https://kitsu.app/anime/one-piece/episodes/1",
        "https://anidb.net/episode/412",
    ],
)
def test_build_page_address_seed_address_key_gives_seed_address(address: str) -> None:
    assert build_page_address(resolve_page_key(address)) == address


def test_build_page_address_every_provider_gives_address_with_same_key() -> None:
    page_keys = {f"{provider}:anime:21" for provider in PROVIDERS}
    assert {
        page_key
        for page_key in page_keys
        if resolve_page_key(build_page_address(page_key) or "") != page_key
    } == set()


def test_build_page_address_unrecognised_key_gives_none() -> None:
    assert build_page_address("https://example.com/anime/one-piece") is None


def test_build_page_address_mal_episode_key_gives_none() -> None:
    assert build_page_address("mal:episode:21:1") is None


def test_build_page_address_kitsu_episode_id_key_gives_none() -> None:
    assert build_page_address("kitsu:episode:103482") is None
