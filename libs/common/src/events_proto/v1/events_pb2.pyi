import datetime

from google.protobuf import timestamp_pb2 as _timestamp_pb2
from shared_proto.v1 import anime_pb2 as _anime_pb2
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class CatalogueEvent(_message.Message):
    __slots__ = ("event_id", "saved_at", "entity_id", "version", "anime_id")
    EVENT_ID_FIELD_NUMBER: _ClassVar[int]
    SAVED_AT_FIELD_NUMBER: _ClassVar[int]
    ENTITY_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    ANIME_ID_FIELD_NUMBER: _ClassVar[int]
    event_id: str
    saved_at: _timestamp_pb2.Timestamp
    entity_id: str
    version: int
    anime_id: str
    def __init__(self, event_id: _Optional[str] = ..., saved_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., entity_id: _Optional[str] = ..., version: _Optional[int] = ..., anime_id: _Optional[str] = ...) -> None: ...

class AnimeStatusChangedNotification(_message.Message):
    __slots__ = ("event_id", "saved_at", "anime_id", "anime_title", "previous_status", "current_status")
    EVENT_ID_FIELD_NUMBER: _ClassVar[int]
    SAVED_AT_FIELD_NUMBER: _ClassVar[int]
    ANIME_ID_FIELD_NUMBER: _ClassVar[int]
    ANIME_TITLE_FIELD_NUMBER: _ClassVar[int]
    PREVIOUS_STATUS_FIELD_NUMBER: _ClassVar[int]
    CURRENT_STATUS_FIELD_NUMBER: _ClassVar[int]
    event_id: str
    saved_at: _timestamp_pb2.Timestamp
    anime_id: str
    anime_title: str
    previous_status: _anime_pb2.AnimeStatus
    current_status: _anime_pb2.AnimeStatus
    def __init__(self, event_id: _Optional[str] = ..., saved_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., anime_id: _Optional[str] = ..., anime_title: _Optional[str] = ..., previous_status: _Optional[_Union[_anime_pb2.AnimeStatus, str]] = ..., current_status: _Optional[_Union[_anime_pb2.AnimeStatus, str]] = ...) -> None: ...

class EpisodeAiredNotification(_message.Message):
    __slots__ = ("event_id", "saved_at", "anime_id", "anime_title", "episode_id", "episode_number", "aired_at")
    EVENT_ID_FIELD_NUMBER: _ClassVar[int]
    SAVED_AT_FIELD_NUMBER: _ClassVar[int]
    ANIME_ID_FIELD_NUMBER: _ClassVar[int]
    ANIME_TITLE_FIELD_NUMBER: _ClassVar[int]
    EPISODE_ID_FIELD_NUMBER: _ClassVar[int]
    EPISODE_NUMBER_FIELD_NUMBER: _ClassVar[int]
    AIRED_AT_FIELD_NUMBER: _ClassVar[int]
    event_id: str
    saved_at: _timestamp_pb2.Timestamp
    anime_id: str
    anime_title: str
    episode_id: str
    episode_number: int
    aired_at: _timestamp_pb2.Timestamp
    def __init__(self, event_id: _Optional[str] = ..., saved_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., anime_id: _Optional[str] = ..., anime_title: _Optional[str] = ..., episode_id: _Optional[str] = ..., episode_number: _Optional[int] = ..., aired_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...
