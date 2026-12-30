"""Apply approved FieldCorrection protobuf overrides onto merged entity messages.

``CORRECTABLE_FIELD_NAMES`` lists the fields a correction may override. The Rust services
hold the same names, with the reasons a field is left out, in
``crates/echora_domain/src/correctable_field.rs``, and ``scripts/check_postgres_schema.py``
fails when the two lists differ.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any, cast

from google.protobuf import wrappers_pb2
from google.protobuf.any_pb2 import Any as AnyProto  # ty: ignore[unresolved-import]
from google.protobuf.descriptor import Descriptor, FieldDescriptor
from google.protobuf.message import Message
from google.protobuf.timestamp_pb2 import Timestamp  # ty: ignore[unresolved-import]
from shared_proto.v1.merge_pb2 import FieldCorrection

logger = logging.getLogger(__name__)

CORRECTABLE_FIELD_NAMES: dict[str, tuple[str, ...]] = {
    "Anime": (
        "aired_dates.aired_from",
        "aired_dates.aired_to",
        "broadcast.day",
        "broadcast.dub_delay_days",
        "broadcast.dub_time",
        "broadcast.jp_time",
        "broadcast.premiere_dub",
        "broadcast.premiere_jp",
        "broadcast.premiere_sub",
        "broadcast.sub_delay_days",
        "broadcast.sub_time",
        "broadcast.timezone",
        "country_of_origin",
        "duration_seconds",
        "episode_count",
        "hiatus.hiatus_from",
        "hiatus.hiatus_until",
        "hiatus.reason",
        "is_nsfw",
        "month",
        "rating",
        "season",
        "source_material",
        "status",
        "title",
        "title_english",
        "title_japanese",
        "type",
        "year",
    ),
    "Character": (
        "name",
        "name_native",
    ),
    "Episode": (
        "aired_at",
        "duration_seconds",
        "is_filler",
        "is_recap",
        "season_number",
        "title",
        "title_japanese",
        "title_romaji",
    ),
}

_WRAPPER_NAMES: tuple[str, ...] = (
    "StringValue",
    "Int32Value",
    "Int64Value",
    "BoolValue",
    "FloatValue",
    "DoubleValue",
)

_WRAPPER_TYPES_BY_FULL_NAME: dict[str, type[Message]] = {
    wrapper_cls.DESCRIPTOR.full_name: wrapper_cls
    for wrapper_name in _WRAPPER_NAMES
    if (wrapper_cls := getattr(wrappers_pb2, wrapper_name)).DESCRIPTOR is not None
}


def _unpack_any_value(any_value: AnyProto) -> Any:
    """Unpack a ``google.protobuf.Any`` wrapper or timestamp into a Python value.

    Args:
        any_value: Packed protobuf ``Any`` payload.

    Returns:
        Unpacked scalar or ``Timestamp``, or ``None`` if unsupported.
    """
    type_name = any_value.type_url.rsplit("/", 1)[-1]
    if (wrapper_cls := _WRAPPER_TYPES_BY_FULL_NAME.get(type_name)) is not None:
        wrapper_message = wrapper_cls()
        wrapper_message.ParseFromString(any_value.value)
        return getattr(wrapper_message, "value")
    if type_name == Timestamp.DESCRIPTOR.full_name:
        timestamp = Timestamp()
        timestamp.ParseFromString(any_value.value)
        return timestamp

    logger.warning(f"Unsupported FieldCorrection Any type_url: {any_value.type_url!r}")
    return None


def _resolve_enum_number(
    field_descriptor: FieldDescriptor,
    value: Any,
) -> int | None:
    """Resolve a string or integer correction value into a protobuf enum number.

    Number 0 is the enum's ``UNSPECIFIED`` value, which names no choice, so a correction to it
    is invalid.

    Args:
        field_descriptor: Enum ``FieldDescriptor`` on the target message.
        value: Candidate enum name string or integer enum number.

    Returns:
        Matching protobuf enum number, or ``None`` if the value is invalid.
    """
    enum_type = field_descriptor.enum_type
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value and value in enum_type.values_by_number else None
    if not isinstance(value, str):
        return None
    enum_value = enum_type.values_by_name.get(value)
    if enum_value is None:
        normalized = value.strip().upper().replace(" ", "_")
        enum_prefix = re.sub(r"(?<!^)(?=[A-Z])", "_", enum_type.name).upper()
        enum_value = enum_type.values_by_name.get(f"{enum_prefix}_{normalized}")
    return enum_value.number if enum_value is not None and enum_value.number else None


def _assign_field_value(
    target_message: Message,
    field_name: str,
    value: Any,
) -> None:
    """Assign an unpacked correction value onto one correctable field.

    A value of the wrong type is refused with a warning, and the field keeps its merged value.

    Args:
        target_message: Entity message mutated in place.
        field_name: Correctable field name, dotted for a part of a nested object.
        value: Unpacked correction value.
    """
    parent_name, _, leaf_name = field_name.rpartition(".")
    parent_message = (
        getattr(target_message, parent_name) if parent_name else target_message
    )
    parent_descriptor = cast(Descriptor, parent_message.DESCRIPTOR)
    field_descriptor = parent_descriptor.fields_by_name[leaf_name]
    if field_descriptor.type == FieldDescriptor.TYPE_ENUM:
        enum_number = _resolve_enum_number(field_descriptor, value)
        if enum_number is None:
            logger.warning(
                f"Ignoring invalid enum correction {value!r} for field {field_name!r}"
            )
            return
        setattr(parent_message, leaf_name, enum_number)
        return
    if field_descriptor.type == FieldDescriptor.TYPE_MESSAGE:
        expected_name = field_descriptor.message_type.full_name
        if (
            not isinstance(value, Message)
            or value.DESCRIPTOR.full_name != expected_name
        ):
            logger.warning(
                f"Ignoring mismatched message correction for field {field_name!r} "
                f"(expected {expected_name})"
            )
            return
        getattr(parent_message, leaf_name).CopyFrom(value)
        return
    try:
        setattr(parent_message, leaf_name, value)
    except TypeError, ValueError:
        logger.warning(
            f"Ignoring mismatched scalar correction {value!r} for field {field_name!r}"
        )


def apply_field_corrections(
    target_message: Message,
    corrections: Sequence[FieldCorrection],
) -> None:
    """Apply approved ``FieldCorrection`` overrides in ``approved_at`` order.

    Corrections are stably sorted by ``(approved_at.seconds, approved_at.nanos)``
    so the most recently approved override wins when multiple corrections target
    the same field. A correction whose name is not exactly one of the entity's
    ``CORRECTABLE_FIELD_NAMES`` is refused with a warning.

    Args:
        target_message: ``Anime``, ``Character`` or ``Episode`` message mutated in place.
        corrections: Sequence of approved ``FieldCorrection`` messages.
    """
    message_name = cast(Descriptor, target_message.DESCRIPTOR).name
    correctable_names = CORRECTABLE_FIELD_NAMES[message_name]
    ordered_corrections = sorted(
        corrections,
        key=lambda correction: (
            correction.approved_at.seconds,
            correction.approved_at.nanos,
        ),
    )
    for correction in ordered_corrections:
        if correction.field_name not in correctable_names:
            logger.warning(
                f"Refusing correction of {message_name} field "
                f"{correction.field_name!r}, which is not a correctable field"
            )
            continue
        if not correction.HasField("value"):
            continue
        unpacked = _unpack_any_value(correction.value)
        if unpacked is None:
            continue
        _assign_field_value(target_message, correction.field_name, unpacked)
