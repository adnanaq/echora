from __future__ import annotations

from datetime import UTC, date, datetime, time

import pytest
from common.models.anime import (
    AnimeRating,
    AnimeRelationType,
    AnimeSeason,
    AnimeStatus,
    AnimeType,
    CharacterRole,
    CompanyRole,
    EntityType,
    SourceMaterialType,
)
from enrichment.pipeline.anime_proto_mapper import (
    _build_aired_dates,
    _build_broadcast,
    _build_hiatus,
    _build_statistics,
    _format_date_value,
    _format_time_value,
    build_anime_proto,
    sort_anime_proto_lists,
    to_proto_timestamp,
)
from enrichment.pipeline.proto_enum_maps import build_enum_proto_map
from shared_proto.v1 import anime_pb2


def test_timestamp_and_date_time_formatters() -> None:
    assert to_proto_timestamp(None) is None
    assert to_proto_timestamp("") is None
    assert to_proto_timestamp("not-a-date") is None
    assert to_proto_timestamp(12345) is None  # type: ignore[arg-type]

    z_ts = to_proto_timestamp("2026-03-15T12:00:00Z")
    assert z_ts is not None
    assert z_ts.ToDatetime(tzinfo=UTC).year == 2026

    naive_ts = to_proto_timestamp(datetime(2026, 4, 1, 8, 30))
    assert naive_ts is not None
    assert naive_ts.ToDatetime(tzinfo=UTC).hour == 8

    assert _format_time_value(None) is None
    assert _format_time_value("") is None
    assert _format_time_value(time(23, 5)) == "23:05:00"
    assert _format_time_value("01:00") == "01:00"

    assert _format_date_value(None) is None
    assert _format_date_value("") is None
    assert _format_date_value(datetime(2026, 5, 2, 10, 0)) == "2026-05-02"
    assert _format_date_value(date(2026, 5, 3)) == "2026-05-03"
    assert _format_date_value("2026-05-04") == "2026-05-04"


def test_nested_schedule_builders_handle_empty_and_full_dicts() -> None:
    assert _build_aired_dates(None) is None
    assert _build_aired_dates({"aired_from": "bad", "aired_to": "bad"}) is None
    assert _build_broadcast(None) is None
    assert _build_hiatus(None) is None

    stats = _build_statistics(
        {
            "invalid": "not-a-dict",
            "mal": {
                "score": 8.72,
                "scored_by": 100000,
                "rank": 50,
                "popularity": 10,
                "members": 500000,
                "favorites": 25000,
                "contextual_ranks": [
                    {
                        "rank": 1,
                        "context": "Spring 2026",
                        "format": "TV",
                        "year": 2026,
                        "season": "SPRING",
                        "is_all_time": False,
                    }
                ],
            },
        }
    )
    assert stats["mal"].rank == 50
    assert stats["mal"].contextual_ranks[0].year == 2026
    assert stats["mal"].contextual_ranks[0].is_all_time is False


def test_build_anime_proto_populates_all_fields_and_sorts() -> None:
    record = {
        "id": "0195b42a-0000-7000-8000-000000000010",
        "entity_type": "ANIME",
        "title": "Full Test Anime",
        "title_english": "Full Test",
        "title_japanese": "テスト",
        "country_of_origin": "JP",
        "synopsis": "A summary.",
        "plot": "The mystery deepens across three arcs.",
        "setting": "A rain-soaked coastal city in the near future.",
        "spoilers": "The detective is the culprit.",
        "duration_seconds": 1440,
        "episode_count": 24,
        "month": 4,
        "year": 2026,
        "is_nsfw": False,
        "rating": "PG13",
        "season": "SPRING",
        "source_material": "MANGA",
        "status": "FINISHED",
        "type": "TV",
        "atmosphere": ["unhurried pacing", "rain-soaked neon"],
        "content_warnings": [
            {"name": "Violence", "key": "violence", "provider_rank": 2}
        ],
        "demographics": [{"name": "Shounen", "key": "shounen", "provider_rank": 1}],
        "genres": [
            {"name": "Drama", "key": "drama", "provider_rank": 1},
            {"name": "Action", "key": "action", "provider_rank": 1},
        ],
        "mood": ["melancholic", "bittersweet"],
        "sources": ["https://myanimelist.net/anime/1"],
        "partial_sources": ["https://anidb.net/anime/2"],
        "synonyms": ["FTA"],
        "tags": [{"name": "Time Loop", "key": "timeloop", "provider_rank": 2}],
        "opening_themes": [
            {
                "title": "Opening 1",
                "artist": "Band A",
                "episodes": [{"range_start": 1, "range_end": 12}],
            },
            {
                "title": "Opening 1",
                "artist": "Band A",
                "episodes": [
                    {"range_start": 40, "range_end": 45},
                    {"range_start": 13, "range_end": 20},
                ],
            },
        ],
        "ending_themes": [
            {
                "title": "Ending 1",
                "episodes": [{"range_start": 5, "range_end": None}],
            },
            {
                "title": "Ending 1",
                "episodes": [
                    {"range_start": 30, "range_end": 31},
                    {"range_start": 1, "range_end": 4},
                ],
            },
        ],
        "themes": [
            {
                "name": "School",
                "key": "school",
                "provider_rank": 2,
                "description": "Set in high school",
            },
            {"name": "Military", "key": "military", "provider_rank": 1},
        ],
        "trailers": [
            {
                "source": "https://youtube.com/watch?v=1",
                "title": "PV 1",
                "thumbnail_source": "https://img.youtube.com/1.jpg",
            }
        ],
        "external_sources": [
            {
                "platform": "Official Site",
                "source": "https://example.com",
                "label": "Official",
                "language": "ja",
            }
        ],
        "streaming_sources": [
            {
                "platform": "Crunchyroll",
                "source": "https://crunchyroll.com/series/1",
                "region": "US",
                "is_free": False,
                "is_premium_required": True,
                "has_dub": True,
                "subtitle_languages": ["en", "es"],
            }
        ],
        "companies": [
            {
                "name": "Studio B",
                "description": "Animation",
                "sources": ["https://anilist.co/studio/1"],
                "roles": ["STUDIO"],
            }
        ],
        "images": {
            "covers": [
                "https://cdn.example.com/c2.jpg",
                "https://cdn.example.com/c1.jpg",
            ],
            "posters": [
                "https://cdn.example.com/p2.jpg",
                "https://cdn.example.com/p1.jpg",
            ],
            "banners": [
                "https://cdn.example.com/b2.jpg",
                "https://cdn.example.com/b1.jpg",
            ],
        },
        "aired_dates": {
            "aired_from": "2026-04-01T00:00:00Z",
            "aired_to": "2026-09-23T00:00:00Z",
        },
        "broadcast": {
            "day": 5,
            "timezone": "Asia/Tokyo",
            "jp_time": time(23, 0),
            "sub_time": time(16, 0),
            "dub_time": time(18, 0),
            "sub_delay_days": 0,
            "dub_delay_days": 14,
            "premiere_jp": "2026-04-01T14:00:00Z",
            "premiere_sub": "2026-04-01T15:00:00Z",
            "premiere_dub": "2026-04-15T15:00:00Z",
            "next_episode_at": "2026-04-08T14:00:00Z",
            "next_episode_number": 2,
        },
        "hiatus": {
            "reason": "Production",
            "hiatus_from": date(2026, 6, 1),
            "hiatus_until": date(2026, 6, 15),
        },
        "score": {"weighted": 8.5, "mean": 8.6, "median": 8.7},
        "titles": {"en": "Full Test", "ja": "テスト"},
        "statistics": {"mal": {"score": 8.5}},
        "related_anime": {
            "SEQUEL": [
                {
                    "title": "Sequel",
                    "type": "TV",
                    "sources": ["https://anilist.co/anime/2"],
                    "status": "UPCOMING",
                    "year": 2027,
                    "score": 8.1,
                    "episode_count": 12,
                }
            ]
        },
        "related_source_material": {
            "ADAPTATION": [
                {
                    "title": "Manga Z",
                    "type": "MANGA",
                    "sources": ["https://anilist.co/manga/99"],
                    "status": "ONGOING",
                    "score": 8.9,
                    "chapters": 120,
                    "volumes": 14,
                },
                {
                    "title": "Manga A",
                    "type": "MANGA",
                    "sources": ["https://anilist.co/manga/98"],
                },
            ]
        },
    }
    proto = build_anime_proto(record)

    assert proto.duration_seconds == 1440
    assert proto.plot == "The mystery deepens across three arcs."
    assert proto.setting == "A rain-soaked coastal city in the near future."
    assert proto.spoilers == "The detective is the culprit."
    assert list(proto.atmosphere) == ["rain-soaked neon", "unhurried pacing"]
    assert list(proto.mood) == ["bittersweet", "melancholic"]
    assert proto.season == anime_pb2.ANIME_SEASON_SPRING
    assert proto.rating == anime_pb2.ANIME_RATING_PG13
    assert proto.source_material == anime_pb2.SOURCE_MATERIAL_TYPE_MANGA
    assert [(g.key, g.name, g.provider_rank) for g in proto.genres] == [
        ("action", "Action", 1),
        ("drama", "Drama", 1),
    ]
    assert [
        (song.title, song.artist, [(r.range_start, r.range_end) for r in song.episodes])
        for song in proto.opening_themes
    ] == [("Opening 1", "Band A", [(1, 20), (40, 45)])]
    assert [
        (
            song.title,
            [(r.range_start, r.HasField("range_end")) for r in song.episodes],
        )
        for song in proto.ending_themes
    ] == [("Ending 1", [(1, False)])]
    assert list(proto.images.covers) == [
        "https://cdn.example.com/c2.jpg",
        "https://cdn.example.com/c1.jpg",
    ]
    assert list(proto.images.posters) == [
        "https://cdn.example.com/p2.jpg",
        "https://cdn.example.com/p1.jpg",
    ]
    assert list(proto.images.banners) == [
        "https://cdn.example.com/b2.jpg",
        "https://cdn.example.com/b1.jpg",
    ]
    assert list(proto.themes) == [
        anime_pb2.ThemeEntry(name="Military", key="military", provider_rank=1),
        anime_pb2.ThemeEntry(
            name="School",
            key="school",
            provider_rank=2,
            description="Set in high school",
        ),
    ]
    assert not proto.themes[0].HasField("description")
    assert proto.broadcast.jp_time == "23:00:00"
    assert proto.hiatus.hiatus_from == "2026-06-01"
    assert proto.score.weighted == 8.5
    assert proto.companies[0].roles == [anime_pb2.COMPANY_ROLE_STUDIO]
    assert [
        item.title for item in proto.related_source_material["ADAPTATION"].items
    ] == ["Manga A", "Manga Z"]
    assert len(proto.related_anime) == 0


@pytest.mark.parametrize("field", ["genres", "themes"])
@pytest.mark.parametrize("unset_values", [{}, {"key": "", "provider_rank": None}])
def test_build_anime_proto_word_without_key_or_rank_leaves_both_unset(
    field: str, unset_values: dict[str, object]
) -> None:
    anime = build_anime_proto(
        {
            "id": "work-1",
            "title": "Words",
            field: [{"name": "School", **unset_values}, {"name": ""}],
        }
    )

    (entry,) = getattr(anime, field)
    assert entry.name == "School"
    assert not entry.HasField("key")
    assert not entry.HasField("provider_rank")


def test_enum_proto_maps_cover_every_canonical_enum_member() -> None:
    from enrichment.pipeline.proto_enum_maps import (
        ANIME_RATING_MAP,
        ANIME_RELATION_TYPE_MAP,
        ANIME_SEASON_MAP,
        ANIME_STATUS_MAP,
        ANIME_TYPE_MAP,
        CHARACTER_ROLE_MAP,
        COMPANY_ROLE_MAP,
        ENTITY_TYPE_MAP,
        SOURCE_MATERIAL_MAP,
        resolve_enum_key,
    )

    mapped_enums = [
        (EntityType, ENTITY_TYPE_MAP),
        (AnimeStatus, ANIME_STATUS_MAP),
        (AnimeType, ANIME_TYPE_MAP),
        (AnimeRating, ANIME_RATING_MAP),
        (AnimeSeason, ANIME_SEASON_MAP),
        (SourceMaterialType, SOURCE_MATERIAL_MAP),
        (CompanyRole, COMPANY_ROLE_MAP),
        (AnimeRelationType, ANIME_RELATION_TYPE_MAP),
        (CharacterRole, CHARACTER_ROLE_MAP),
    ]
    for enum_cls, proto_map in mapped_enums:
        for member in enum_cls:
            by_value = proto_map.get(resolve_enum_key(member.value))
            by_name = proto_map.get(resolve_enum_key(member.name))
            assert by_value is not None, (
                f"{enum_cls.__name__}.{member.name} value missing"
            )
            assert by_name is not None, (
                f"{enum_cls.__name__}.{member.name} name missing"
            )
            assert by_value == by_name
            assert by_value != 0

    pg13_anime = build_anime_proto(
        {"id": "work-pg13", "title": "One Piece", "rating": AnimeRating.PG13.value}
    )
    assert pg13_anime.rating == anime_pb2.ANIME_RATING_PG13


def test_build_enum_proto_map_missing_member_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Incomplete proto mapping for EntityType"):
        build_enum_proto_map(
            EntityType,
            {EntityType.ANIME: anime_pb2.ENTITY_TYPE_ANIME},
        )


def test_sort_anime_proto_lists_reversed_nested_collections_produce_identical_bytes() -> (
    None
):
    forward = anime_pb2.Anime(
        id="work-sort",
        opening_themes=[
            anime_pb2.ThemeSong(
                title="OP 1",
                artist="Band",
                episodes=[
                    anime_pb2.EpisodeRange(range_start=1, range_end=12),
                    anime_pb2.EpisodeRange(range_start=13, range_end=24),
                ],
            ),
            anime_pb2.ThemeSong(
                title="OP 1",
                artist="Band",
                episodes=[anime_pb2.EpisodeRange(range_start=25, range_end=36)],
            ),
        ],
        trailers=[
            anime_pb2.TrailerEntry(
                source="https://youtube.com/watch?v=a",
                title="PV",
                thumbnail_source="https://img/a.jpg",
            ),
            anime_pb2.TrailerEntry(
                source="https://youtube.com/watch?v=b",
                title="PV",
                thumbnail_source="https://img/b.jpg",
            ),
        ],
        streaming_sources=[
            anime_pb2.StreamingEntry(
                platform="Crunchyroll",
                source="https://cr/1",
                region="US",
                subtitle_languages=["en", "es"],
            )
        ],
        companies=[
            anime_pb2.CompanyEntry(
                name="Toei",
                roles=[anime_pb2.COMPANY_ROLE_STUDIO, anime_pb2.COMPANY_ROLE_PRODUCER],
                sources=[
                    "https://anilist.co/studio/1",
                    "https://myanimelist.net/anime/producer/18",
                ],
            )
        ],
        statistics={
            "mal": anime_pb2.Statistics(
                contextual_ranks=[
                    anime_pb2.ContextualRank(rank=1, context="Top", year=2025),
                    anime_pb2.ContextualRank(rank=2, context="Top", year=2026),
                ]
            )
        },
        related_source_material={
            "ADAPTATION": anime_pb2.RelatedSourceMaterialList(
                items=[
                    anime_pb2.RelatedSourceMaterial(
                        title="Manga",
                        sources=["https://m/1", "https://m/2"],
                    )
                ]
            )
        },
    )
    reversed_proto = anime_pb2.Anime(
        id="work-sort",
        opening_themes=[
            anime_pb2.ThemeSong(
                title="OP 1",
                artist="Band",
                episodes=[anime_pb2.EpisodeRange(range_start=25, range_end=36)],
            ),
            anime_pb2.ThemeSong(
                title="OP 1",
                artist="Band",
                episodes=[
                    anime_pb2.EpisodeRange(range_start=13, range_end=24),
                    anime_pb2.EpisodeRange(range_start=1, range_end=12),
                ],
            ),
        ],
        trailers=[
            anime_pb2.TrailerEntry(
                source="https://youtube.com/watch?v=b",
                title="PV",
                thumbnail_source="https://img/b.jpg",
            ),
            anime_pb2.TrailerEntry(
                source="https://youtube.com/watch?v=a",
                title="PV",
                thumbnail_source="https://img/a.jpg",
            ),
        ],
        streaming_sources=[
            anime_pb2.StreamingEntry(
                platform="Crunchyroll",
                source="https://cr/1",
                region="US",
                subtitle_languages=["es", "en"],
            )
        ],
        companies=[
            anime_pb2.CompanyEntry(
                name="Toei",
                roles=[anime_pb2.COMPANY_ROLE_PRODUCER, anime_pb2.COMPANY_ROLE_STUDIO],
                sources=[
                    "https://myanimelist.net/anime/producer/18",
                    "https://anilist.co/studio/1",
                ],
            )
        ],
        statistics={
            "mal": anime_pb2.Statistics(
                contextual_ranks=[
                    anime_pb2.ContextualRank(rank=2, context="Top", year=2026),
                    anime_pb2.ContextualRank(rank=1, context="Top", year=2025),
                ]
            )
        },
        related_source_material={
            "ADAPTATION": anime_pb2.RelatedSourceMaterialList(
                items=[
                    anime_pb2.RelatedSourceMaterial(
                        title="Manga",
                        sources=["https://m/2", "https://m/1"],
                    )
                ]
            )
        },
    )

    sort_anime_proto_lists(forward)
    sort_anime_proto_lists(reversed_proto)

    assert forward.SerializeToString(deterministic=True) == (
        reversed_proto.SerializeToString(deterministic=True)
    )
