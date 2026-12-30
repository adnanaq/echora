from __future__ import annotations

from datetime import UTC, date, datetime, time
from enum import StrEnum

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
from enrichment.pipeline.anime_field_corrections import (
    CORRECTABLE_FIELD_NAMES,
    apply_field_corrections,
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
from google.protobuf import duration_pb2, wrappers_pb2
from google.protobuf.any_pb2 import Any as AnyProto
from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message
from google.protobuf.timestamp_pb2 import Timestamp
from shared_proto.v1 import anime_pb2
from shared_proto.v1.merge_pb2 import FieldCorrection


def _pack(msg: object) -> AnyProto:
    packed = AnyProto()
    packed.Pack(msg)  # type: ignore[arg-type]
    return packed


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


def test_apply_field_corrections_handles_nested_enum_message_and_invalid_paths() -> (
    None
):
    anime = build_anime_proto({"id": "work-1", "title": "Initial", "status": "ONGOING"})

    apply_field_corrections(
        anime,
        [
            FieldCorrection(
                field_name="", value=_pack(wrappers_pb2.StringValue(value="x"))
            ),
            FieldCorrection(field_name="title"),
            FieldCorrection(
                field_name="title",
                value=_pack(duration_pb2.Duration(seconds=10)),
            ),
            FieldCorrection(
                field_name=".",
                value=_pack(wrappers_pb2.StringValue(value="ignored")),
            ),
            FieldCorrection(
                field_name="missing_nested.field",
                value=_pack(wrappers_pb2.StringValue(value="ignored")),
            ),
            FieldCorrection(
                field_name="unknown_leaf",
                value=_pack(wrappers_pb2.StringValue(value="ignored")),
            ),
            FieldCorrection(
                field_name="status",
                value=_pack(wrappers_pb2.StringValue(value="finished")),
            ),
            FieldCorrection(
                field_name="broadcast.jp_time",
                value=_pack(wrappers_pb2.StringValue(value="22:30:00")),
            ),
            FieldCorrection(
                field_name="hiatus.reason",
                value=_pack(wrappers_pb2.StringValue(value="Special broadcast")),
            ),
        ],
    )

    assert anime.status == anime_pb2.ANIME_STATUS_FINISHED
    assert anime.broadcast.jp_time == "22:30:00"
    assert anime.hiatus.reason == "Special broadcast"


def test_apply_field_corrections_accepts_bare_type_url_without_prefix() -> None:
    anime = build_anime_proto({"id": "work-2", "title": "Initial", "status": "ONGOING"})
    raw_string_any = AnyProto(
        type_url="google.protobuf.StringValue",
        value=wrappers_pb2.StringValue(value="Overridden Title").SerializeToString(),
    )
    raw_timestamp_any = AnyProto(
        type_url="google.protobuf.Timestamp",
        value=Timestamp(seconds=940_000_000).SerializeToString(),
    )

    apply_field_corrections(
        anime,
        [
            FieldCorrection(field_name="title", value=raw_string_any),
            FieldCorrection(
                field_name="aired_dates.aired_from", value=raw_timestamp_any
            ),
        ],
    )

    assert anime.title == "Overridden Title"
    assert anime.aired_dates.aired_from == Timestamp(seconds=940_000_000)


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


def test_apply_field_corrections_guards_invalid_paths_types_and_protected_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    anime = build_anime_proto(
        {
            "id": "anime-safe",
            "title": "Original",
            "episode_count": 12,
            "genres": [{"name": "Action", "key": "action", "provider_rank": 1}],
            "status": "ONGOING",
        }
    )
    episode = anime_pb2.Episode(
        id="ep-safe",
        anime_id="anime-safe",
        entity_type=anime_pb2.ENTITY_TYPE_EPISODE,
        episode_number=1,
        title="Ep 1",
    )
    character = anime_pb2.Character(
        id="char-safe",
        entity_type=anime_pb2.ENTITY_TYPE_CHARACTER,
        name="Luffy",
        roles=[anime_pb2.CHARACTER_ROLE_MAIN],
        anime_ids=["anime-safe"],
    )

    apply_field_corrections(
        anime,
        [
            FieldCorrection(
                field_name="title.child",
                value=_pack(wrappers_pb2.StringValue(value="x")),
            ),
            FieldCorrection(
                field_name="opening_themes.title",
                value=_pack(wrappers_pb2.StringValue(value="x")),
            ),
            FieldCorrection(
                field_name="related_anime.SEQUEL",
                value=_pack(wrappers_pb2.StringValue(value="x")),
            ),
            FieldCorrection(
                field_name="episode_count",
                value=_pack(wrappers_pb2.StringValue(value="not-int")),
            ),
            FieldCorrection(
                field_name="genres",
                value=_pack(wrappers_pb2.StringValue(value="Comedy")),
            ),
            FieldCorrection(
                field_name="hiatus",
                value=_pack(wrappers_pb2.StringValue(value="bad-msg")),
            ),
            FieldCorrection(
                field_name="hiatus",
                value=_pack(anime_pb2.AnimeHiatus(reason="whole message")),
            ),
            FieldCorrection(
                field_name="aired_dates.aired_from",
                value=_pack(wrappers_pb2.StringValue(value="1999-10-20")),
            ),
            FieldCorrection(
                field_name="title",
                value=_pack(anime_pb2.AnimeHiatus(reason="wrong-type")),
            ),
            FieldCorrection(
                field_name="title",
                value=_pack(Timestamp(seconds=1)),
            ),
            FieldCorrection(
                field_name="status",
                value=_pack(wrappers_pb2.StringValue(value="NOT_A_STATUS")),
            ),
            FieldCorrection(
                field_name="id",
                value=_pack(wrappers_pb2.StringValue(value="hijacked")),
            ),
            FieldCorrection(
                field_name="entity_type",
                value=_pack(wrappers_pb2.StringValue(value="CHARACTER")),
            ),
            FieldCorrection(
                field_name="titles.en",
                value=_pack(wrappers_pb2.StringValue(value="English Title")),
            ),
            FieldCorrection(
                field_name="titles.ja",
                value=_pack(wrappers_pb2.Int32Value(value=123)),
            ),
        ],
    )
    assert anime.id == "anime-safe"
    assert anime.entity_type == anime_pb2.ENTITY_TYPE_ANIME
    assert anime.title == "Original"
    assert anime.episode_count == 12
    assert [genre.name for genre in anime.genres] == ["Action"]
    assert (
        "Refusing correction of Anime field 'genres', which is not a correctable field"
        in caplog.messages
    )
    assert anime.status == anime_pb2.ANIME_STATUS_ONGOING
    assert not anime.titles
    assert not anime.HasField("hiatus")
    assert not anime.HasField("aired_dates")

    apply_field_corrections(
        episode,
        [
            FieldCorrection(
                field_name="id",
                value=_pack(wrappers_pb2.StringValue(value="hijacked-ep")),
            ),
            FieldCorrection(
                field_name="anime_id",
                value=_pack(wrappers_pb2.StringValue(value="hijacked-anime")),
            ),
            FieldCorrection(
                field_name="entity_type",
                value=_pack(wrappers_pb2.StringValue(value="ANIME")),
            ),
            FieldCorrection(
                field_name="streaming.crunchyroll",
                value=_pack(wrappers_pb2.StringValue(value="https://cr.example/1")),
            ),
            FieldCorrection(
                field_name="episode_number",
                value=_pack(wrappers_pb2.Int32Value(value=2)),
            ),
        ],
    )
    assert episode.id == "ep-safe"
    assert episode.anime_id == "anime-safe"
    assert episode.entity_type == anime_pb2.ENTITY_TYPE_EPISODE
    assert not episode.streaming
    assert episode.episode_number == 1

    apply_field_corrections(
        character,
        [
            FieldCorrection(
                field_name="id",
                value=_pack(wrappers_pb2.StringValue(value="hijacked-char")),
            ),
            FieldCorrection(
                field_name="entity_type",
                value=_pack(wrappers_pb2.StringValue(value="ANIME")),
            ),
            FieldCorrection(
                field_name="roles",
                value=_pack(wrappers_pb2.StringValue(value="BACKGROUND")),
            ),
            FieldCorrection(
                field_name="anime_ids",
                value=_pack(wrappers_pb2.StringValue(value="other")),
            ),
            FieldCorrection(
                field_name="attributes.age",
                value=_pack(wrappers_pb2.StringValue(value="19")),
            ),
            FieldCorrection(
                field_name="spoiler_attributes.bounty",
                value=_pack(wrappers_pb2.StringValue(value="3,000,000,000")),
            ),
            FieldCorrection(
                field_name="spoilers",
                value=_pack(wrappers_pb2.StringValue(value="Awakens Gear 5.")),
            ),
        ],
    )
    assert character.id == "char-safe"
    assert character.entity_type == anime_pb2.ENTITY_TYPE_CHARACTER
    assert list(character.roles) == [anime_pb2.CHARACTER_ROLE_MAIN]
    assert list(character.anime_ids) == ["anime-safe"]
    assert not character.attributes
    assert not character.spoiler_attributes
    assert not character.HasField("spoilers")


@pytest.mark.parametrize(
    "field_name",
    [
        "year.",
        ".year",
        "..year",
        " year",
        "Year",
        "aired_dates..aired_to",
        ".aired_dates.aired_to",
        "aired_dates",
        "broadcast",
        "score.mean",
        "broadcast.next_episode_at",
        "broadcast.next_episode_number",
        "synopsis",
        "name",
    ],
)
def test_apply_field_corrections_inexact_or_unlisted_name_leaves_work_unchanged(
    field_name: str, caplog: pytest.LogCaptureFixture
) -> None:
    anime = anime_pb2.Anime(id="work-exact", title="Initial", year=1999)
    expected_anime = anime_pb2.Anime()
    expected_anime.CopyFrom(anime)

    apply_field_corrections(
        anime,
        [
            FieldCorrection(field_name=field_name, value=_pack(correction_value))
            for correction_value in (
                wrappers_pb2.Int32Value(value=2001),
                wrappers_pb2.StringValue(value="2001"),
                wrappers_pb2.DoubleValue(value=2001.0),
                Timestamp(seconds=1),
                anime_pb2.AiredDates(aired_to=Timestamp(seconds=1)),
            )
        ],
    )

    assert anime == expected_anime
    assert (
        caplog.messages
        == [
            f"Refusing correction of Anime field {field_name!r}, "
            "which is not a correctable field"
        ]
        * 5
    )


def _find_field_descriptor(entity: Message, field_name: str) -> FieldDescriptor:
    message_descriptor = entity.DESCRIPTOR
    *parent_names, leaf_name = field_name.split(".")
    for parent_name in parent_names:
        message_descriptor = message_descriptor.fields_by_name[parent_name].message_type
    return message_descriptor.fields_by_name[leaf_name]


def _build_correction_value(field_descriptor: FieldDescriptor) -> Message:
    if field_descriptor.type == FieldDescriptor.TYPE_MESSAGE:
        assert field_descriptor.message_type.full_name == "google.protobuf.Timestamp"
        return Timestamp(seconds=1_000)
    if field_descriptor.type == FieldDescriptor.TYPE_BOOL:
        return wrappers_pb2.BoolValue(value=True)
    if field_descriptor.type == FieldDescriptor.TYPE_INT32:
        return wrappers_pb2.Int32Value(value=7)
    if field_descriptor.type == FieldDescriptor.TYPE_ENUM:
        return wrappers_pb2.StringValue(
            value=field_descriptor.enum_type.values_by_number[1].name
        )
    assert field_descriptor.type == FieldDescriptor.TYPE_STRING
    return wrappers_pb2.StringValue(value="corrected")


@pytest.mark.parametrize(
    ("message_name", "field_name"),
    [
        (message_name, field_name)
        for message_name, field_names in CORRECTABLE_FIELD_NAMES.items()
        for field_name in field_names
    ],
)
def test_apply_field_corrections_every_listed_field_sets_only_named_value(
    message_name: str, field_name: str
) -> None:
    corrected_entity = getattr(anime_pb2, message_name)()
    field_descriptor = _find_field_descriptor(corrected_entity, field_name)
    correction_value = _build_correction_value(field_descriptor)
    assert not field_descriptor.is_repeated

    apply_field_corrections(
        corrected_entity,
        [FieldCorrection(field_name=field_name, value=_pack(correction_value))],
    )

    owner_message = corrected_entity
    *parent_names, leaf_name = field_name.split(".")
    for parent_name in parent_names:
        assert [field.name for field, _ in owner_message.ListFields()] == [parent_name]
        owner_message = getattr(owner_message, parent_name)
    ((set_field, stored_value),) = owner_message.ListFields()
    assert set_field.name == leaf_name
    if field_descriptor.type == FieldDescriptor.TYPE_ENUM:
        assert stored_value == 1
    elif field_descriptor.type == FieldDescriptor.TYPE_MESSAGE:
        assert stored_value == correction_value
    else:
        assert stored_value == getattr(correction_value, "value")


@pytest.mark.parametrize(
    ("field_name", "correction_value"),
    [
        (field_name, correction_value)
        for field_name, accepted_types in (
            ("title", (wrappers_pb2.StringValue,)),
            ("episode_count", (wrappers_pb2.Int32Value,)),
            ("is_nsfw", (wrappers_pb2.BoolValue,)),
            ("status", (wrappers_pb2.Int32Value,)),
            ("aired_dates.aired_from", (Timestamp,)),
            ("broadcast.day", (wrappers_pb2.Int32Value,)),
            ("broadcast.premiere_jp", (Timestamp,)),
            ("hiatus.reason", (wrappers_pb2.StringValue,)),
        )
        for correction_value in (
            wrappers_pb2.StringValue(value="1"),
            wrappers_pb2.Int32Value(value=0),
            wrappers_pb2.Int32Value(value=2),
            wrappers_pb2.Int64Value(value=2),
            wrappers_pb2.Int64Value(value=2**40),
            wrappers_pb2.BoolValue(value=False),
            wrappers_pb2.BoolValue(value=True),
            wrappers_pb2.FloatValue(value=2.0),
            wrappers_pb2.DoubleValue(value=2.0),
            Timestamp(seconds=2),
        )
        if not isinstance(correction_value, accepted_types)
    ],
)
def test_apply_field_corrections_mismatched_value_refused_with_warning(
    field_name: str, correction_value: Message, caplog: pytest.LogCaptureFixture
) -> None:
    anime = anime_pb2.Anime(
        title="Merged",
        episode_count=12,
        is_nsfw=True,
        status=anime_pb2.ANIME_STATUS_ONGOING,
        aired_dates=anime_pb2.AiredDates(aired_from=Timestamp(seconds=1)),
    )
    expected_anime = anime_pb2.Anime()
    expected_anime.CopyFrom(anime)

    apply_field_corrections(
        anime, [FieldCorrection(field_name=field_name, value=_pack(correction_value))]
    )

    assert anime == expected_anime
    (warning,) = caplog.messages
    assert warning.startswith("Ignoring ")
    assert f"for field {field_name!r}, expected " in warning


@pytest.mark.parametrize(
    ("field_name", "enum_member"),
    [
        (field_name, enum_member)
        for field_name, enum_class in (
            ("rating", AnimeRating),
            ("season", AnimeSeason),
            ("source_material", SourceMaterialType),
            ("status", AnimeStatus),
            ("type", AnimeType),
        )
        for enum_member in enum_class
    ],
)
def test_apply_field_corrections_every_enum_name_sets_its_number(
    field_name: str, enum_member: StrEnum
) -> None:
    anime = anime_pb2.Anime()

    apply_field_corrections(
        anime,
        [
            FieldCorrection(
                field_name=field_name,
                value=_pack(wrappers_pb2.StringValue(value=enum_member.name)),
            )
        ],
    )

    expected_anime = build_anime_proto({field_name: enum_member})
    assert getattr(anime, field_name) == getattr(expected_anime, field_name) != 0


@pytest.mark.parametrize(
    ("field_name", "enum_member", "enum_name"),
    [
        ("rating", AnimeRating.PG13, "AnimeRating"),
        ("source_material", SourceMaterialType.KOMA_4, "SourceMaterialType"),
    ],
)
def test_apply_field_corrections_enum_lookup_text_refused_with_warning(
    field_name: str,
    enum_member: StrEnum,
    enum_name: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    anime = anime_pb2.Anime()

    apply_field_corrections(
        anime,
        [
            FieldCorrection(
                field_name=field_name,
                value=_pack(wrappers_pb2.StringValue(value=enum_member.value)),
            )
        ],
    )

    assert anime == anime_pb2.Anime()
    assert caplog.messages == [
        f"Ignoring invalid enum correction {enum_member.value!r} "
        f"for field {field_name!r}, expected a name or number of {enum_name}"
    ]


def test_apply_field_corrections_newest_approved_at_wins_regardless_of_input_order() -> (
    None
):
    anime = build_anime_proto({"id": "work-order", "title": "Initial"})
    newer = FieldCorrection(
        field_name="title",
        value=_pack(wrappers_pb2.StringValue(value="Newer Title")),
        approved_at=Timestamp(seconds=200, nanos=0),
    )
    older = FieldCorrection(
        field_name="title",
        value=_pack(wrappers_pb2.StringValue(value="Older Title")),
        approved_at=Timestamp(seconds=100, nanos=0),
    )

    apply_field_corrections(anime, [newer, older])

    assert anime.title == "Newer Title"


def test_build_enum_proto_map_missing_member_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Incomplete proto mapping for EntityType"):
        build_enum_proto_map(
            EntityType,
            {EntityType.ANIME: anime_pb2.ENTITY_TYPE_ANIME},
        )


def test_apply_field_corrections_enum_numeric_bool_and_float_values() -> None:
    anime = build_anime_proto({"id": "work-enum", "status": "ONGOING"})

    apply_field_corrections(
        anime,
        [
            FieldCorrection(
                field_name="status",
                value=_pack(wrappers_pb2.BoolValue(value=True)),
            ),
            FieldCorrection(
                field_name="status",
                value=_pack(wrappers_pb2.Int32Value(value=9999)),
            ),
            FieldCorrection(
                field_name="status",
                value=_pack(wrappers_pb2.FloatValue(value=1.5)),
            ),
            FieldCorrection(
                field_name="status",
                value=_pack(
                    wrappers_pb2.Int32Value(value=anime_pb2.ANIME_STATUS_UNSPECIFIED)
                ),
            ),
            FieldCorrection(
                field_name="status",
                value=_pack(wrappers_pb2.StringValue(value="unspecified")),
            ),
            FieldCorrection(
                field_name="status",
                value=_pack(wrappers_pb2.StringValue(value="ANIME_STATUS_UNSPECIFIED")),
            ),
        ],
    )
    assert anime.status == anime_pb2.ANIME_STATUS_ONGOING

    apply_field_corrections(
        anime,
        [
            FieldCorrection(
                field_name="status",
                value=_pack(
                    wrappers_pb2.Int32Value(value=anime_pb2.ANIME_STATUS_FINISHED)
                ),
            )
        ],
    )
    assert anime.status == anime_pb2.ANIME_STATUS_FINISHED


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
