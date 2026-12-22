"""Unit tests for kitsu_mapper.py."""

import json

import pytest
from common.models.anime import ThemeEntry
from enrichment.sources.kitsu.kitsu_mapper import (
    anime_from_kitsu,
    character_from_kitsu,
    episode_from_kitsu,
    map_kitsu_episode_responses,
)
from enrichment.sources.kitsu.kitsu_models import (
    KitsuAnime,
    KitsuAnimeAttributes,
    KitsuAnimeographyAttributes,
    KitsuAnimeographyEntry,
    KitsuCharacter,
    KitsuCharacterAttributes,
    KitsuCharacterNames,
    KitsuCharacterVoice,
    KitsuCharacterVoiceAttributes,
    KitsuEpisode,
    KitsuEpisodeAttributes,
    KitsuImage,
    KitsuMapping,
    KitsuMediaCharacter,
    KitsuMediaCharacterAttributes,
    KitsuPerson,
    KitsuPersonAttributes,
    KitsuProduction,
    KitsuTitles,
)
from shared_proto.v1.merge_pb2 import PageResponse

# =============================================================================
# Fixtures
# =============================================================================


def _make_anime(**overrides) -> KitsuAnime:
    """Minimal valid KitsuAnime with sensible defaults."""
    attrs = KitsuAnimeAttributes(
        slug="one-piece",
        canonicalTitle="One Piece",
        titles=KitsuTitles(en="One Piece", en_jp="One Piece", ja_jp="ONE PIECE"),
        subtype="TV",
        status="current",
        startDate="1999-10-20",
        episodeCount=1000,
        episodeLength=24,
        averageRating="83.40",
        userCount=500000,
        favoritesCount=30000,
        ratingFrequencies={"14": "40000", "16": "60000", "18": "70000", "20": "90000"},
        popularityRank=3,
        ratingRank=50,
        ageRating="PG",
        nsfw=False,
        posterImage=KitsuImage(original="https://example.com/poster.jpg"),
        coverImage=KitsuImage(original="https://example.com/cover.jpg"),
        youtubeVideoId="abc123",
        abbreviatedTitles=["OP"],
    )
    companies = overrides.pop("companies", [])
    mappings = overrides.pop("mappings", [])
    for key, val in overrides.items():
        setattr(attrs, key, val)
    return KitsuAnime(id="12", attributes=attrs, companies=companies, mappings=mappings)


def _mapping(site: str, external_id: str) -> KitsuMapping:
    return KitsuMapping.model_validate(
        {"id": site, "attributes": {"externalSite": site, "externalId": external_id}}
    )


@pytest.mark.parametrize(
    ("site", "external_id", "platform", "address"),
    [
        ("myanimelist/anime", "21", "myanimelist", "https://myanimelist.net/anime/21"),
        ("anilist/anime", "21", "anilist", "https://anilist.co/anime/21"),
        ("anilist/manga", "30013", "anilist", "https://anilist.co/manga/30013"),
        ("anidb", "69", "anidb", "https://anidb.net/anime/69"),
        (
            "animenewsnetwork",
            "836",
            "anime_news_network",
            "https://www.animenewsnetwork.com/encyclopedia/anime.php?id=836",
        ),
        (
            "thetvdb/series",
            "81797",
            "thetvdb",
            "https://thetvdb.com/dereferrer/series/81797",
        ),
        (
            "thetvdb/season",
            "482226",
            "thetvdb",
            "https://thetvdb.com/dereferrer/season/482226",
        ),
        ("trakt", "37696", "trakt", "https://trakt.tv/shows/37696"),
    ],
)
def test_anime_from_kitsu_mapping_with_known_site_becomes_external_link(
    site: str, external_id: str, platform: str, address: str
) -> None:
    result = anime_from_kitsu(_make_anime(mappings=[_mapping(site, external_id)]))
    assert result["external_sources"] == [{"platform": platform, "source": address}]


def test_anime_from_kitsu_thetvdb_series_and_season_number_links_series() -> None:
    result = anime_from_kitsu(_make_anime(mappings=[_mapping("thetvdb", "79099/3")]))
    assert [link["source"] for link in result["external_sources"]] == [
        "https://thetvdb.com/dereferrer/series/79099"
    ]


def test_anime_from_kitsu_mappings_to_same_address_give_one_link() -> None:
    result = anime_from_kitsu(
        _make_anime(
            mappings=[
                _mapping("thetvdb/series", "79099"),
                _mapping("thetvdb", "79099/3"),
                _mapping("thetvdb/season", "482226"),
            ]
        )
    )
    assert [link["source"] for link in result["external_sources"]] == [
        "https://thetvdb.com/dereferrer/series/79099",
        "https://thetvdb.com/dereferrer/season/482226",
    ]


@pytest.mark.parametrize(
    "mapping",
    [
        _mapping("aozora", "a70pbqlcBK"),
        _mapping("hulu", "50024059"),
        _mapping("some-new-site", "1"),
        _mapping("anidb", ""),
    ],
    ids=["aozora", "hulu", "unknown_site", "empty_id"],
)
def test_anime_from_kitsu_mapping_without_linkable_page_skipped(
    mapping: KitsuMapping,
) -> None:
    result = anime_from_kitsu(_make_anime(mappings=[mapping]))
    assert result["external_sources"] == []


def test_anime_from_kitsu_trakt_mapping_on_movie_links_series_show_page() -> None:
    result = anime_from_kitsu(
        _make_anime(subtype="movie", mappings=[_mapping("trakt", "24724")])
    )
    assert result["external_sources"] == [
        {"platform": "trakt", "source": "https://trakt.tv/shows/24724"}
    ]


def test_anime_from_kitsu_without_mappings_gives_no_external_links() -> None:
    assert anime_from_kitsu(_make_anime())["external_sources"] == []


def test_companies_split_by_role() -> None:
    result = anime_from_kitsu(
        _make_anime(
            companies=[
                KitsuProduction(name="Toei Animation", role="studio"),
                KitsuProduction(name="Fuji TV", role="producer"),
                KitsuProduction(name="Funimation", role="licensor"),
                KitsuProduction(name="Madhouse", role="studio"),
                KitsuProduction(name="Madhouse", role="producer"),
            ]
        )
    )
    assert {c["name"]: c["roles"] for c in result["companies"]} == {
        "Toei Animation": ["STUDIO"],
        "Madhouse": ["STUDIO", "PRODUCER"],
        "Fuji TV": ["PRODUCER"],
        "Funimation": ["LICENSOR"],
    }
    assert not {"studios", "producers", "licensors"} & result.keys()


def test_companies_with_unknown_role_are_dropped() -> None:
    result = anime_from_kitsu(
        _make_anime(companies=[KitsuProduction(name="Mystery Co", role="publisher")])
    )
    assert result.get("companies", []) == []


def _make_media_char(
    char: KitsuCharacter | None = None, role: str = "main"
) -> KitsuMediaCharacter:
    mc = KitsuMediaCharacter(
        id="46066",
        attributes=KitsuMediaCharacterAttributes(role=role),
    )
    mc.character = char or _make_character()
    return mc


def _make_character() -> KitsuCharacter:
    return KitsuCharacter(
        id="411",
        attributes=KitsuCharacterAttributes(
            slug="monkey-d-luffy",
            canonicalName="Monkey D. Luffy",
            names=KitsuCharacterNames(ja_jp="モンキー・D・ルフィ"),
            malId=40,
            description="<p>Captain of the Straw Hats</p>",
            image=KitsuImage(original="https://example.com/luffy.jpg"),
            otherNames=["Luffy", "Straw Hat"],
        ),
    )


def _make_voice(locale: str = "ja_jp", person_id: str = "1") -> KitsuCharacterVoice:
    voice = KitsuCharacterVoice(
        id=f"v{person_id}",
        attributes=KitsuCharacterVoiceAttributes(locale=locale),
    )
    voice.person = KitsuPerson(
        id=person_id,
        attributes=KitsuPersonAttributes(
            name="Mayumi Tanaka",
            description="<p>Veteran voice actress</p>",
            image=KitsuImage(original="https://example.com/mayumi.jpg"),
        ),
    )
    return voice


def _make_animeography_entry(media_type: str = "anime") -> KitsuAnimeographyEntry:
    entry = KitsuAnimeographyEntry(
        id="99",
        attributes=KitsuAnimeographyAttributes(role="main"),
    )
    entry.media_type = media_type
    entry.media = KitsuAnime(
        id="12",
        type=media_type,
        attributes=KitsuAnimeAttributes(slug="one-piece", canonicalTitle="One Piece"),
    )
    return entry


# =============================================================================
# anime_from_kitsu
# =============================================================================


def test_anime_from_kitsu_full():
    anime = _make_anime()
    genres = ["Action", "Adventure", "Comedy"]
    themes = [ThemeEntry(name="Pirate", description="High seas pirates")]

    anime.genres = genres
    anime.themes = themes
    result = anime_from_kitsu(anime)

    assert result["title"] == "One Piece"
    assert result["title_english"] == "One Piece"
    assert result["title_japanese"] == "ONE PIECE"
    assert result["type"] == "TV"
    assert result["status"] == "ONGOING"
    assert result["season"] == "FALL"
    assert result["year"] == 1999
    assert result["episode_count"] == 1000
    assert result["duration_seconds"] == 24 * 60
    assert [term["name"] for term in result["genres"]] == [
        "Action",
        "Adventure",
        "Comedy",
    ]
    assert result["themes"][0]["name"] == "Pirate"
    assert result["synonyms"] == ["OP"]
    assert result["sources"] == ["https://kitsu.app/anime/12"]
    assert result["images"]["posters"] == ["https://example.com/poster.jpg"]
    assert result["images"]["covers"] == ["https://example.com/cover.jpg"]
    assert result["statistics"]["kitsu"]["score"] == pytest.approx(8.34, abs=0.01)
    assert result["statistics"]["kitsu"]["members"] == 500000
    assert result["statistics"]["kitsu"]["scored_by"] == 260000
    assert result["statistics"]["kitsu"]["rank"] == 50
    assert result["trailers"][0]["source"] == "https://www.youtube.com/watch?v=abc123"
    assert result["aired_dates"]["aired_from"].startswith(
        "1999-10-19"
    )  # midnight JST → UTC prev day
    assert result["rating"] == "PG - Children"


def test_anime_from_kitsu_minimal():
    """Minimal anime with only required fields — no crash, sensible defaults."""
    anime = KitsuAnime(
        id="99",
        attributes=KitsuAnimeAttributes(
            canonicalTitle="Test Anime",
            subtype="TV",
            status="current",
        ),
    )
    result = anime_from_kitsu(anime)

    assert result["title"] == "Test Anime"
    assert result["episode_count"] == 0
    assert result["genres"] == []
    assert result["trailers"] == []  # empty list, not None
    assert "aired_dates" not in result  # no startDate → excluded


def test_anime_from_kitsu_without_slug_gives_numeric_page() -> None:
    anime = KitsuAnime(id="99", attributes=KitsuAnimeAttributes(canonicalTitle="Test"))
    assert anime_from_kitsu(anime)["sources"] == ["https://kitsu.app/anime/99"]


def test_anime_from_kitsu_r18_rating():
    """R18+ ageRating should map to the RX canonical rating."""
    anime = _make_anime(ageRating="R18+")
    result = anime_from_kitsu(anime)
    assert result["rating"] == "Rx - Hentai"


@pytest.mark.parametrize(
    ("age_rating", "guide", "expected"),
    [
        ("PG", "Teens 13 or older", "PG-13 - Teens 13 or older"),
        ("PG", "Children", "PG - Children"),
        ("R", "Mild Nudity", "R+ - Mild Nudity"),
        ("R", "17+ (violence & profanity)", "R - 17+ (violence & profanity)"),
        ("R", "Violence, Profanity", "R - 17+ (violence & profanity)"),
        ("G", "All Ages", "G - All Ages"),
    ],
)
def test_anime_from_kitsu_rating_guide_wins(age_rating, guide, expected):
    """ageRating alone collapses PG-13 and R+; the guide resolves them."""
    anime = _make_anime(ageRating=age_rating, ageRatingGuide=guide)
    result = anime_from_kitsu(anime)
    assert result["rating"] == expected


def test_anime_from_kitsu_unrecognized_guide_falls_back_to_code():
    anime = _make_anime(ageRating="R", ageRatingGuide="Mature Themes")
    result = anime_from_kitsu(anime)
    assert result["rating"] == "R - 17+ (violence & profanity)"


def test_anime_from_kitsu_missing_guide_falls_back_to_code():
    anime = _make_anime(ageRating="R", ageRatingGuide=None)
    result = anime_from_kitsu(anime)
    assert result["rating"] == "R - 17+ (violence & profanity)"


def test_anime_from_kitsu_no_rating_at_all_is_unknown():
    anime = _make_anime(ageRating=None, ageRatingGuide=None)
    result = anime_from_kitsu(anime)
    assert result["rating"] == "UNKNOWN"


def test_anime_from_kitsu_next_release_sets_broadcast():
    anime = _make_anime(nextRelease="2024-04-05T09:30:00.000+09:00")
    result = anime_from_kitsu(anime)
    assert result["broadcast"]["next_episode_at"] == "2024-04-05T00:30:00Z"


def test_anime_from_kitsu_season_derivation():
    """startDate month determines the anime season."""
    for month, expected_season in [
        ("01", "WINTER"),
        ("04", "SPRING"),
        ("07", "SUMMER"),
        ("10", "FALL"),
    ]:
        anime = _make_anime(startDate=f"2020-{month}-01")
        result = anime_from_kitsu(anime)
        assert result["season"] == expected_season, f"month {month}"


# =============================================================================
# character_from_kitsu
# =============================================================================


def test_character_from_kitsu():
    mc = _make_media_char()
    voices = [
        _make_voice("ja_jp", "1"),
        _make_voice("en", "2"),
        _make_voice("pt_br", "3"),
    ]
    animeography = [
        _make_animeography_entry("anime"),
        _make_animeography_entry("manga"),
    ]

    mc.voices = voices
    mc.animeography = animeography
    result = character_from_kitsu(mc)

    assert result["name"] == "Monkey D. Luffy"
    assert result["name_native"] == "モンキー・D・ルフィ"
    assert result["name_variations"] == ["Luffy", "Straw Hat"]
    assert result["description"] == "Captain of the Straw Hats"
    assert result["images"] == ["https://example.com/luffy.jpg"]
    assert result["roles"] == ["MAIN"]
    assert "https://kitsu.io/characters/monkey-d-luffy" in result["sources"]
    assert "https://myanimelist.net/character/40" in result["sources"]

    assert [actor["language"] for actor in result["voice_actors"]] == [
        "ja",
        "en",
        "pt-BR",
    ]
    va_jp = result["voice_actors"][0]
    assert va_jp["name"] == "Mayumi Tanaka"
    assert va_jp["language"] == "ja"
    assert va_jp["image"] == "https://example.com/mayumi.jpg"
    assert va_jp["biography"] == "Veteran voice actress"
    assert va_jp["sources"] == ["https://kitsu.app/people/1"]

    assert len(result["animeography"]) == 1
    assert result["animeography"][0]["title"] == "One Piece"
    assert result["animeography"][0]["role"] == "MAIN"
    assert result["animeography"][0]["sources"] == ["https://kitsu.app/anime/12"]

    assert len(result["mangaography"]) == 1
    assert result["mangaography"][0]["sources"] == ["https://kitsu.app/manga/12"]


def test_character_from_kitsu_skips_voice_without_person():
    mc = _make_media_char()
    voice_no_person = KitsuCharacterVoice(
        id="v_orphan", attributes=KitsuCharacterVoiceAttributes(locale="ja_jp")
    )
    # person is None — should be skipped, not crash
    mc.voices = [voice_no_person]
    mc.animeography = []
    result = character_from_kitsu(mc)
    assert result["voice_actors"] == []


def test_character_from_kitsu_skips_animeography_without_media():
    mc = _make_media_char()
    entry_no_media = KitsuAnimeographyEntry(
        id="e_orphan", attributes=KitsuAnimeographyAttributes(role="main")
    )
    # media is None — should be skipped, not crash
    mc.voices = []
    mc.animeography = [entry_no_media]
    result = character_from_kitsu(mc)
    assert result.get("animeography", []) == []


def test_character_from_kitsu_no_character_raises():
    mc = KitsuMediaCharacter(
        id="99", attributes=KitsuMediaCharacterAttributes(role="main")
    )
    mc.character = None
    with pytest.raises(ValueError, match="no resolved character"):
        character_from_kitsu(mc)


# =============================================================================
# episode_from_kitsu
# =============================================================================


def test_episode_from_kitsu():
    ep = KitsuEpisode(
        id="ep1",
        attributes=KitsuEpisodeAttributes(
            canonicalTitle="I'm Luffy! The Man Who Will Become the Pirate King!",
            titles=KitsuTitles(
                ja_jp="俺はルフィ！海賊王になる男だ！",
                en_jp="Ore wa Rufi! Kaizoku Ou ni Naru Otoko da!",
            ),
            synopsis="<p>Luffy sets sail.</p>",
            number=1,
            seasonNumber=1,
            airdate="1999-10-20",
            length=24,
            thumbnail=KitsuImage(original="https://example.com/ep1.jpg"),
        ),
    )

    result = episode_from_kitsu(ep, anime_slug="one-piece")

    assert result["title"] == "I'm Luffy! The Man Who Will Become the Pirate King!"
    assert result["title_japanese"] == "俺はルフィ！海賊王になる男だ！"
    assert result["title_romaji"] == "Ore wa Rufi! Kaizoku Ou ni Naru Otoko da!"
    assert result["episode_number"] == 1
    assert result["season_number"] == 1
    assert result["synopsis"] == "Luffy sets sail."
    assert result["duration_seconds"] == 24 * 60
    assert result["images"] == ["https://example.com/ep1.jpg"]
    assert result["sources"] == ["https://kitsu.app/anime/one-piece/episodes/1"]
    # airdate "1999-10-20" → midnight UTC
    assert result["aired_at"].startswith("1999-10-19")  # midnight JST → UTC prev day


def test_episode_from_kitsu_fallback_title():
    """Episode with no canonicalTitle falls back to en_us then en_jp."""
    ep = KitsuEpisode(
        id="ep2",
        attributes=KitsuEpisodeAttributes(
            titles=KitsuTitles(en_us="Episode Title US"),
            number=2,
        ),
    )
    result = episode_from_kitsu(ep)
    assert result["title"] == "Episode Title US"
    assert result["sources"] == []  # no slug → no valid URL


def test_character_description_strips_preamble():
    """character_from_kitsu strips preamble from description before storing."""
    preamble_desc = (
        "Name: Franky Age: 34 Height: 225 cm"
        "  Franky is the shipwright of the Straw Hat Pirates."
    )
    char = KitsuCharacter(
        id="42",
        attributes=KitsuCharacterAttributes(
            slug="franky",
            canonicalName="Franky",
            description=preamble_desc,
        ),
    )
    mc = _make_media_char(char=char)
    mc.voices = []
    mc.animeography = []
    result = character_from_kitsu(mc)
    assert result["description"] == "Franky is the shipwright of the Straw Hat Pirates."


def test_episode_from_kitsu_with_slug():
    """Episode with anime_slug produces correct kitsu.app URL."""
    ep = KitsuEpisode(
        id="ep3",
        attributes=KitsuEpisodeAttributes(number=11),
    )
    result = episode_from_kitsu(ep, anime_slug="DAN-DA-DAN")
    assert result["sources"] == ["https://kitsu.app/anime/DAN-DA-DAN/episodes/11"]


def _validated_anime(**attributes: object) -> KitsuAnime:
    return KitsuAnime.model_validate(
        {
            "id": "12",
            "attributes": {
                "slug": "one-piece",
                "canonicalTitle": "One Piece",
                **attributes,
            },
        }
    )


def test_anime_from_kitsu_zero_average_rating_gives_zero_score() -> None:
    result = anime_from_kitsu(_validated_anime(averageRating="0.00"))

    assert result["statistics"]["kitsu"]["score"] == 0.0


def test_anime_from_kitsu_empty_titles_left_out() -> None:
    result = anime_from_kitsu(_validated_anime(titles={"en": "", "ja_jp": " "}))

    assert "title_english" not in result
    assert "title_japanese" not in result


def test_anime_from_kitsu_us_english_title_fills_missing_english_title() -> None:
    result = anime_from_kitsu(
        _validated_anime(
            titles={
                "en_jp": "Poputepipikku Specials",
                "en_us": "Pop Team Epic Specials",
            }
        )
    )

    assert result["title_english"] == "Pop Team Epic Specials"


def test_anime_from_kitsu_localized_titles_leave_out_repeats_of_own_titles() -> None:
    result = anime_from_kitsu(
        _validated_anime(
            titles={
                "en": "Pyramid Game",
                "en_jp": "Piramideu Geim",
                "en_kr": "Pyramid Game",
                "ko_kr": "피라미드 게임",
                "ko_kn": "피라미드 게임",
            }
        )
    )

    assert result["titles"] == {"ko": "피라미드 게임"}


def test_anime_from_kitsu_empty_abbreviated_title_left_out() -> None:
    result = anime_from_kitsu(_validated_anime(abbreviatedTitles=["OP", ""]))

    assert result["synonyms"] == ["OP"]


def test_episode_from_kitsu_empty_synopsis_html_uses_description() -> None:
    episode = KitsuEpisode.model_validate(
        {
            "id": "1",
            "attributes": {
                "number": 1,
                "synopsis": "<p></p>",
                "description": "Luffy sets sail.",
            },
        }
    )

    assert episode_from_kitsu(episode)["synopsis"] == "Luffy sets sail."


def test_map_kitsu_anime_and_episode_responses() -> None:
    import json

    from enrichment.sources.kitsu.kitsu_mapper import (
        map_kitsu_anime_episode_responses,
        map_kitsu_anime_responses,
    )
    from shared_proto.v1.merge_pb2 import PageResponse

    responses = [
        PageResponse(
            request_name="main",
            content_type="application/vnd.api+json",
            body=json.dumps(
                {
                    "data": {
                        "id": "12",
                        "type": "anime",
                        "attributes": {
                            "slug": "one-piece",
                            "canonicalTitle": "One Piece",
                            "subtype": "TV",
                            "status": "current",
                        },
                    }
                }
            ).encode("utf-8"),
        ),
        PageResponse(
            request_name="genres_page_1",
            content_type="application/vnd.api+json",
            body=json.dumps(
                {
                    "data": [
                        {
                            "id": "1",
                            "type": "genres",
                            "attributes": {"name": "Action"},
                        }
                    ]
                }
            ).encode("utf-8"),
        ),
        PageResponse(
            request_name="categories_page_1",
            content_type="application/vnd.api+json",
            body=json.dumps(
                {
                    "data": [
                        {
                            "id": "2",
                            "type": "categories",
                            "attributes": {"title": "Pirates", "description": "Sea"},
                        }
                    ]
                }
            ).encode("utf-8"),
        ),
        PageResponse(
            request_name="episodes_page_1",
            content_type="application/vnd.api+json",
            body=json.dumps(
                {
                    "data": [
                        {
                            "id": "101",
                            "type": "episodes",
                            "attributes": {"number": 1, "canonicalTitle": "I'm Luffy!"},
                        }
                    ]
                }
            ).encode("utf-8"),
        ),
    ]
    anime = map_kitsu_anime_responses(responses)
    assert anime["title"] == "One Piece"
    assert [term["name"] for term in anime["genres"]] == ["Action"]
    assert anime["themes"][0]["name"] == "Pirates"
    listed_episodes = map_kitsu_anime_episode_responses(responses)
    assert [kitsu_episode_id for kitsu_episode_id, _ in listed_episodes] == ["101"]
    assert listed_episodes[0][1]["title"] == "I'm Luffy!"
    assert listed_episodes[0][1]["sources"] == [
        "https://kitsu.app/anime/one-piece/episodes/1"
    ]


def test_map_kitsu_episode_responses_episode_with_included_work_gives_slug_url(
    original_datadir,
) -> None:
    episode = map_kitsu_episode_responses(
        [
            PageResponse(
                request_name="main",
                content_type="application/vnd.api+json",
                body=(
                    original_datadir / "kitsu_episode_103482_with_media.json"
                ).read_bytes(),
            )
        ]
    )

    assert episode["episode_number"] == 1
    assert episode["sources"] == ["https://kitsu.app/anime/one-piece/episodes/1"]


def test_map_kitsu_episode_responses_episode_without_included_work_gives_no_url() -> (
    None
):
    episode = map_kitsu_episode_responses(
        [
            PageResponse(
                request_name="main",
                content_type="application/vnd.api+json",
                body=json.dumps(
                    {
                        "data": {
                            "id": "1",
                            "type": "episodes",
                            "attributes": {"number": 1},
                        }
                    }
                ).encode("utf-8"),
            )
        ]
    )

    assert episode["sources"] == []


def test_map_kitsu_responses_productions_errors_and_incomplete_character_ography() -> (
    None
):
    from enrichment.sources.kitsu.kitsu_mapper import (
        map_kitsu_anime_responses,
        map_kitsu_character_page_responses,
    )

    with pytest.raises(ValueError, match="missing required 'main'"):
        map_kitsu_anime_responses([])
    with pytest.raises(TypeError, match="missing 'data' object"):
        map_kitsu_anime_responses(
            [
                PageResponse(
                    request_name="main",
                    content_type="application/vnd.api+json",
                    body=b'{"data": null}',
                )
            ]
        )

    anime = map_kitsu_anime_responses(
        [
            PageResponse(
                request_name="main",
                content_type="application/vnd.api+json",
                body=json.dumps(
                    {
                        "data": {
                            "id": "12",
                            "type": "anime",
                            "attributes": {
                                "slug": "one-piece",
                                "canonicalTitle": "One Piece",
                                "subtype": "TV",
                                "status": "current",
                            },
                        }
                    }
                ).encode("utf-8"),
            ),
            PageResponse(
                request_name="productions_page_1",
                content_type="application/vnd.api+json",
                body=json.dumps(
                    {
                        "data": [
                            {
                                "attributes": {"role": "studio"},
                                "relationships": {"producer": {"data": {"id": "1"}}},
                            },
                            {
                                "attributes": {"role": "producer"},
                                "relationships": {"producer": {"data": {"id": "999"}}},
                            },
                        ],
                        "included": [
                            {
                                "id": "1",
                                "type": "producers",
                                "attributes": {"name": "Toei Animation"},
                            }
                        ],
                    }
                ).encode("utf-8"),
            ),
        ]
    )
    assert [company["name"] for company in anime["companies"]] == ["Toei Animation"]

    character = map_kitsu_character_page_responses(
        [
            PageResponse(
                request_name="main",
                content_type="application/vnd.api+json",
                body=json.dumps(
                    {
                        "data": {
                            "id": "101",
                            "type": "characters",
                            "attributes": {"canonicalName": "Luffy"},
                        }
                    }
                ).encode("utf-8"),
            ),
            PageResponse(
                request_name="media_characters_page_1",
                content_type="application/vnd.api+json",
                body=json.dumps(
                    {
                        "data": [
                            {
                                "attributes": {"role": "main"},
                                "relationships": {
                                    "media": {"data": {"id": "12", "type": "anime"}}
                                },
                            }
                        ],
                        "included": [],
                    }
                ).encode("utf-8"),
            ),
        ]
    )
    assert character["animeography"] == []
