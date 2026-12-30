from __future__ import annotations

from enum import StrEnum

import pytest
from common.models.anime import (
    AnimeRating,
    AnimeSeason,
    AnimeStatus,
    AnimeType,
    SourceMaterialType,
)
from enrichment.pipeline.anime_field_corrections import (
    CORRECTABLE_FIELD_NAMES,
    apply_field_corrections,
)
from enrichment.pipeline.anime_proto_mapper import (
    build_anime_proto,
)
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
