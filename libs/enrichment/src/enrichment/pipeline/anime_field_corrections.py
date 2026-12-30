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
from typing import cast

from google.protobuf.any_pb2 import Any as AnyProto  # ty: ignore[unresolved-import]
from google.protobuf.descriptor import Descriptor, EnumDescriptor, FieldDescriptor
from google.protobuf.message import Message
from google.protobuf.timestamp_pb2 import Timestamp  # ty: ignore[unresolved-import]
from google.protobuf.wrappers_pb2 import (
    BoolValue,  # ty: ignore[unresolved-import]
    Int32Value,  # ty: ignore[unresolved-import]
    StringValue,  # ty: ignore[unresolved-import]
)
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

_VALUE_TYPES_BY_FIELD_TYPE: dict[int, tuple[type[Message], ...]] = {
    FieldDescriptor.TYPE_STRING: (StringValue,),
    FieldDescriptor.TYPE_INT32: (Int32Value,),
    FieldDescriptor.TYPE_BOOL: (BoolValue,),
    FieldDescriptor.TYPE_ENUM: (StringValue, Int32Value),
    FieldDescriptor.TYPE_MESSAGE: (Timestamp,),
}


def _find_value_type(
    any_value: AnyProto, field_descriptor: FieldDescriptor
) -> type[Message] | None:
    """Find the message type of a packed value among those its field accepts.

    Args:
        any_value: Packed correction value.
        field_descriptor: Correctable field the value is meant for.

    Returns:
        The value's message type, or ``None`` when the field does not accept it.
    """
    type_name = any_value.TypeName()
    return next(
        (
            value_type
            for value_type in _VALUE_TYPES_BY_FIELD_TYPE[field_descriptor.type]
            if cast(Descriptor, value_type.DESCRIPTOR).full_name == type_name
        ),
        None,
    )


def _resolve_enum_number(enum_type: EnumDescriptor, value: str | int) -> int | None:
    """Resolve an enum name or number into the number of a protobuf enum.

    Number 0 is the enum's ``UNSPECIFIED`` value, which names no choice, so a correction to it
    is invalid.

    Args:
        enum_type: Enum of the correctable field.
        value: Enum name, with or without the enum's prefix, or enum number.

    Returns:
        Matching protobuf enum number, or ``None`` if the value is invalid.
    """
    if isinstance(value, int):
        enum_value = enum_type.values_by_number.get(value)
    elif (enum_value := enum_type.values_by_name.get(value)) is None:
        normalized = value.strip().upper().replace(" ", "_")
        enum_prefix = re.sub(r"(?<!^)(?=[A-Z])", "_", enum_type.name).upper()
        enum_value = enum_type.values_by_name.get(f"{enum_prefix}_{normalized}")
    return enum_value.number if enum_value is not None and enum_value.number else None


def _assign_field_value(
    target_message: Message, field_name: str, any_value: AnyProto
) -> None:
    """Assign a packed correction value onto one correctable field.

    The value's type is compared with the field's before anything is set, so a refused value
    changes nothing and the field keeps its merged value.

    Args:
        target_message: Entity message mutated in place.
        field_name: Correctable field name, dotted for a part of a nested object.
        any_value: Packed correction value.
    """
    parent_name, _, leaf_name = field_name.rpartition(".")
    parent_message = (
        getattr(target_message, parent_name) if parent_name else target_message
    )
    parent_descriptor = cast(Descriptor, parent_message.DESCRIPTOR)
    field_descriptor = parent_descriptor.fields_by_name[leaf_name]
    value_type = _find_value_type(any_value, field_descriptor)
    if value_type is None:
        expected_types = " or ".join(
            accepted_type.__name__
            for accepted_type in _VALUE_TYPES_BY_FIELD_TYPE[field_descriptor.type]
        )
        logger.warning(
            f"Ignoring correction of type {any_value.TypeName()!r} for field "
            f"{field_name!r}, expected {expected_types}"
        )
        return
    value_message = value_type.FromString(any_value.value)
    if field_descriptor.type == FieldDescriptor.TYPE_MESSAGE:
        getattr(parent_message, leaf_name).CopyFrom(value_message)
        return
    value = getattr(value_message, "value")
    if field_descriptor.type == FieldDescriptor.TYPE_ENUM:
        enum_number = _resolve_enum_number(field_descriptor.enum_type, value)
        if enum_number is None:
            logger.warning(
                f"Ignoring invalid enum correction {value!r} for field {field_name!r}, "
                f"expected a name or number of {field_descriptor.enum_type.name}"
            )
            return
        value = enum_number
    setattr(parent_message, leaf_name, value)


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
        if correction.HasField("value"):
            _assign_field_value(target_message, correction.field_name, correction.value)
