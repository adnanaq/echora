import datetime

from google.protobuf import timestamp_pb2 as _timestamp_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class AnimeStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ANIME_STATUS_UNSPECIFIED: _ClassVar[AnimeStatus]
    ANIME_STATUS_FINISHED: _ClassVar[AnimeStatus]
    ANIME_STATUS_UPCOMING: _ClassVar[AnimeStatus]
    ANIME_STATUS_ONGOING: _ClassVar[AnimeStatus]
    ANIME_STATUS_UNKNOWN: _ClassVar[AnimeStatus]
    ANIME_STATUS_CANCELLED: _ClassVar[AnimeStatus]

class EntityType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ENTITY_TYPE_UNSPECIFIED: _ClassVar[EntityType]
    ENTITY_TYPE_ANIME: _ClassVar[EntityType]
    ENTITY_TYPE_CHARACTER: _ClassVar[EntityType]
    ENTITY_TYPE_EPISODE: _ClassVar[EntityType]

class AnimeType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ANIME_TYPE_UNSPECIFIED: _ClassVar[AnimeType]
    ANIME_TYPE_MOVIE: _ClassVar[AnimeType]
    ANIME_TYPE_ONA: _ClassVar[AnimeType]
    ANIME_TYPE_OVA: _ClassVar[AnimeType]
    ANIME_TYPE_SPECIAL: _ClassVar[AnimeType]
    ANIME_TYPE_TV: _ClassVar[AnimeType]
    ANIME_TYPE_UNKNOWN: _ClassVar[AnimeType]
    ANIME_TYPE_MUSIC: _ClassVar[AnimeType]
    ANIME_TYPE_PV: _ClassVar[AnimeType]
    ANIME_TYPE_TV_SPECIAL: _ClassVar[AnimeType]
    ANIME_TYPE_TV_SHORT: _ClassVar[AnimeType]
    ANIME_TYPE_CM: _ClassVar[AnimeType]
    ANIME_TYPE_OTHER: _ClassVar[AnimeType]

class SourceMaterialType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SOURCE_MATERIAL_TYPE_UNSPECIFIED: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_ORIGINAL: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_MANGA: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_LIGHT_NOVEL: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_VISUAL_NOVEL: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_GAME: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_WEB_MANGA: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_WEB_NOVEL: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_NOVEL: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_ONE_SHOT: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_DOUJINSHI: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_KOMA_4: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_MIXED_MEDIA: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_MUSIC: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_RADIO: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_BOOK: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_PICTURE_BOOK: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_CARD_GAME: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_OTHER: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_UNKNOWN: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_MANHWA: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_MANHUA: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_COMIC: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_LIVE_ACTION: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_ILLUSTRATION: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_WESTERN_MEDIA: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_WEBTOON: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_FAIRY_TALE: _ClassVar[SourceMaterialType]
    SOURCE_MATERIAL_TYPE_SHORT_STORY: _ClassVar[SourceMaterialType]

class AnimeRating(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ANIME_RATING_UNSPECIFIED: _ClassVar[AnimeRating]
    ANIME_RATING_G: _ClassVar[AnimeRating]
    ANIME_RATING_PG: _ClassVar[AnimeRating]
    ANIME_RATING_PG13: _ClassVar[AnimeRating]
    ANIME_RATING_R: _ClassVar[AnimeRating]
    ANIME_RATING_RPLUS: _ClassVar[AnimeRating]
    ANIME_RATING_RX: _ClassVar[AnimeRating]
    ANIME_RATING_UNKNOWN: _ClassVar[AnimeRating]

class AnimeSeason(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ANIME_SEASON_UNSPECIFIED: _ClassVar[AnimeSeason]
    ANIME_SEASON_SPRING: _ClassVar[AnimeSeason]
    ANIME_SEASON_SUMMER: _ClassVar[AnimeSeason]
    ANIME_SEASON_FALL: _ClassVar[AnimeSeason]
    ANIME_SEASON_WINTER: _ClassVar[AnimeSeason]

class CharacterRole(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CHARACTER_ROLE_UNSPECIFIED: _ClassVar[CharacterRole]
    CHARACTER_ROLE_MAIN: _ClassVar[CharacterRole]
    CHARACTER_ROLE_SUPPORTING: _ClassVar[CharacterRole]
    CHARACTER_ROLE_BACKGROUND: _ClassVar[CharacterRole]
    CHARACTER_ROLE_UNKNOWN: _ClassVar[CharacterRole]

class CompanyRole(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    COMPANY_ROLE_UNSPECIFIED: _ClassVar[CompanyRole]
    COMPANY_ROLE_STUDIO: _ClassVar[CompanyRole]
    COMPANY_ROLE_PRODUCER: _ClassVar[CompanyRole]
    COMPANY_ROLE_LICENSOR: _ClassVar[CompanyRole]
    COMPANY_ROLE_UNKNOWN: _ClassVar[CompanyRole]

class AnimeRelationType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ANIME_RELATION_TYPE_UNSPECIFIED: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_ADAPTATION: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_ALTERNATIVE_VERSION: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_ALTERNATIVE_SETTING: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_CHARACTER: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_CROSSOVER: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_FULL_STORY: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_OTHER: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_PARENT_STORY: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_PREQUEL: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_SAME_FRANCHISE: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_SAME_SETTING: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_SEQUEL: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_SIDE_STORY: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_SPIN_OFF: _ClassVar[AnimeRelationType]
    ANIME_RELATION_TYPE_SUMMARY: _ClassVar[AnimeRelationType]

class SourceMaterialRelationType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SOURCE_MATERIAL_RELATION_TYPE_UNSPECIFIED: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_ADAPTATION: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_SOURCE: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_SPIN_OFF: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_ALTERNATIVE: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_OTHER: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_CHARACTER: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_SEQUEL: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_PREQUEL: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_PARENT_STORY: _ClassVar[SourceMaterialRelationType]
    SOURCE_MATERIAL_RELATION_TYPE_SIDE_STORY: _ClassVar[SourceMaterialRelationType]
ANIME_STATUS_UNSPECIFIED: AnimeStatus
ANIME_STATUS_FINISHED: AnimeStatus
ANIME_STATUS_UPCOMING: AnimeStatus
ANIME_STATUS_ONGOING: AnimeStatus
ANIME_STATUS_UNKNOWN: AnimeStatus
ANIME_STATUS_CANCELLED: AnimeStatus
ENTITY_TYPE_UNSPECIFIED: EntityType
ENTITY_TYPE_ANIME: EntityType
ENTITY_TYPE_CHARACTER: EntityType
ENTITY_TYPE_EPISODE: EntityType
ANIME_TYPE_UNSPECIFIED: AnimeType
ANIME_TYPE_MOVIE: AnimeType
ANIME_TYPE_ONA: AnimeType
ANIME_TYPE_OVA: AnimeType
ANIME_TYPE_SPECIAL: AnimeType
ANIME_TYPE_TV: AnimeType
ANIME_TYPE_UNKNOWN: AnimeType
ANIME_TYPE_MUSIC: AnimeType
ANIME_TYPE_PV: AnimeType
ANIME_TYPE_TV_SPECIAL: AnimeType
ANIME_TYPE_TV_SHORT: AnimeType
ANIME_TYPE_CM: AnimeType
ANIME_TYPE_OTHER: AnimeType
SOURCE_MATERIAL_TYPE_UNSPECIFIED: SourceMaterialType
SOURCE_MATERIAL_TYPE_ORIGINAL: SourceMaterialType
SOURCE_MATERIAL_TYPE_MANGA: SourceMaterialType
SOURCE_MATERIAL_TYPE_LIGHT_NOVEL: SourceMaterialType
SOURCE_MATERIAL_TYPE_VISUAL_NOVEL: SourceMaterialType
SOURCE_MATERIAL_TYPE_GAME: SourceMaterialType
SOURCE_MATERIAL_TYPE_WEB_MANGA: SourceMaterialType
SOURCE_MATERIAL_TYPE_WEB_NOVEL: SourceMaterialType
SOURCE_MATERIAL_TYPE_NOVEL: SourceMaterialType
SOURCE_MATERIAL_TYPE_ONE_SHOT: SourceMaterialType
SOURCE_MATERIAL_TYPE_DOUJINSHI: SourceMaterialType
SOURCE_MATERIAL_TYPE_KOMA_4: SourceMaterialType
SOURCE_MATERIAL_TYPE_MIXED_MEDIA: SourceMaterialType
SOURCE_MATERIAL_TYPE_MUSIC: SourceMaterialType
SOURCE_MATERIAL_TYPE_RADIO: SourceMaterialType
SOURCE_MATERIAL_TYPE_BOOK: SourceMaterialType
SOURCE_MATERIAL_TYPE_PICTURE_BOOK: SourceMaterialType
SOURCE_MATERIAL_TYPE_CARD_GAME: SourceMaterialType
SOURCE_MATERIAL_TYPE_OTHER: SourceMaterialType
SOURCE_MATERIAL_TYPE_UNKNOWN: SourceMaterialType
SOURCE_MATERIAL_TYPE_MANHWA: SourceMaterialType
SOURCE_MATERIAL_TYPE_MANHUA: SourceMaterialType
SOURCE_MATERIAL_TYPE_COMIC: SourceMaterialType
SOURCE_MATERIAL_TYPE_LIVE_ACTION: SourceMaterialType
SOURCE_MATERIAL_TYPE_ILLUSTRATION: SourceMaterialType
SOURCE_MATERIAL_TYPE_WESTERN_MEDIA: SourceMaterialType
SOURCE_MATERIAL_TYPE_WEBTOON: SourceMaterialType
SOURCE_MATERIAL_TYPE_FAIRY_TALE: SourceMaterialType
SOURCE_MATERIAL_TYPE_SHORT_STORY: SourceMaterialType
ANIME_RATING_UNSPECIFIED: AnimeRating
ANIME_RATING_G: AnimeRating
ANIME_RATING_PG: AnimeRating
ANIME_RATING_PG13: AnimeRating
ANIME_RATING_R: AnimeRating
ANIME_RATING_RPLUS: AnimeRating
ANIME_RATING_RX: AnimeRating
ANIME_RATING_UNKNOWN: AnimeRating
ANIME_SEASON_UNSPECIFIED: AnimeSeason
ANIME_SEASON_SPRING: AnimeSeason
ANIME_SEASON_SUMMER: AnimeSeason
ANIME_SEASON_FALL: AnimeSeason
ANIME_SEASON_WINTER: AnimeSeason
CHARACTER_ROLE_UNSPECIFIED: CharacterRole
CHARACTER_ROLE_MAIN: CharacterRole
CHARACTER_ROLE_SUPPORTING: CharacterRole
CHARACTER_ROLE_BACKGROUND: CharacterRole
CHARACTER_ROLE_UNKNOWN: CharacterRole
COMPANY_ROLE_UNSPECIFIED: CompanyRole
COMPANY_ROLE_STUDIO: CompanyRole
COMPANY_ROLE_PRODUCER: CompanyRole
COMPANY_ROLE_LICENSOR: CompanyRole
COMPANY_ROLE_UNKNOWN: CompanyRole
ANIME_RELATION_TYPE_UNSPECIFIED: AnimeRelationType
ANIME_RELATION_TYPE_ADAPTATION: AnimeRelationType
ANIME_RELATION_TYPE_ALTERNATIVE_VERSION: AnimeRelationType
ANIME_RELATION_TYPE_ALTERNATIVE_SETTING: AnimeRelationType
ANIME_RELATION_TYPE_CHARACTER: AnimeRelationType
ANIME_RELATION_TYPE_CROSSOVER: AnimeRelationType
ANIME_RELATION_TYPE_FULL_STORY: AnimeRelationType
ANIME_RELATION_TYPE_OTHER: AnimeRelationType
ANIME_RELATION_TYPE_PARENT_STORY: AnimeRelationType
ANIME_RELATION_TYPE_PREQUEL: AnimeRelationType
ANIME_RELATION_TYPE_SAME_FRANCHISE: AnimeRelationType
ANIME_RELATION_TYPE_SAME_SETTING: AnimeRelationType
ANIME_RELATION_TYPE_SEQUEL: AnimeRelationType
ANIME_RELATION_TYPE_SIDE_STORY: AnimeRelationType
ANIME_RELATION_TYPE_SPIN_OFF: AnimeRelationType
ANIME_RELATION_TYPE_SUMMARY: AnimeRelationType
SOURCE_MATERIAL_RELATION_TYPE_UNSPECIFIED: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_ADAPTATION: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_SOURCE: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_SPIN_OFF: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_ALTERNATIVE: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_OTHER: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_CHARACTER: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_SEQUEL: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_PREQUEL: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_PARENT_STORY: SourceMaterialRelationType
SOURCE_MATERIAL_RELATION_TYPE_SIDE_STORY: SourceMaterialRelationType

class TrailerEntry(_message.Message):
    __slots__ = ("source", "title", "thumbnail_source")
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    THUMBNAIL_SOURCE_FIELD_NUMBER: _ClassVar[int]
    source: str
    title: str
    thumbnail_source: str
    def __init__(self, source: _Optional[str] = ..., title: _Optional[str] = ..., thumbnail_source: _Optional[str] = ...) -> None: ...

class AiredDates(_message.Message):
    __slots__ = ("aired_from", "aired_to")
    AIRED_FROM_FIELD_NUMBER: _ClassVar[int]
    AIRED_TO_FIELD_NUMBER: _ClassVar[int]
    aired_from: _timestamp_pb2.Timestamp
    aired_to: _timestamp_pb2.Timestamp
    def __init__(self, aired_from: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., aired_to: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class Broadcast(_message.Message):
    __slots__ = ("day", "timezone", "jp_time", "sub_time", "dub_time", "sub_delay_days", "dub_delay_days", "premiere_jp", "premiere_sub", "premiere_dub", "next_episode_at", "next_episode_number")
    DAY_FIELD_NUMBER: _ClassVar[int]
    TIMEZONE_FIELD_NUMBER: _ClassVar[int]
    JP_TIME_FIELD_NUMBER: _ClassVar[int]
    SUB_TIME_FIELD_NUMBER: _ClassVar[int]
    DUB_TIME_FIELD_NUMBER: _ClassVar[int]
    SUB_DELAY_DAYS_FIELD_NUMBER: _ClassVar[int]
    DUB_DELAY_DAYS_FIELD_NUMBER: _ClassVar[int]
    PREMIERE_JP_FIELD_NUMBER: _ClassVar[int]
    PREMIERE_SUB_FIELD_NUMBER: _ClassVar[int]
    PREMIERE_DUB_FIELD_NUMBER: _ClassVar[int]
    NEXT_EPISODE_AT_FIELD_NUMBER: _ClassVar[int]
    NEXT_EPISODE_NUMBER_FIELD_NUMBER: _ClassVar[int]
    day: int
    timezone: str
    jp_time: str
    sub_time: str
    dub_time: str
    sub_delay_days: int
    dub_delay_days: int
    premiere_jp: _timestamp_pb2.Timestamp
    premiere_sub: _timestamp_pb2.Timestamp
    premiere_dub: _timestamp_pb2.Timestamp
    next_episode_at: _timestamp_pb2.Timestamp
    next_episode_number: int
    def __init__(self, day: _Optional[int] = ..., timezone: _Optional[str] = ..., jp_time: _Optional[str] = ..., sub_time: _Optional[str] = ..., dub_time: _Optional[str] = ..., sub_delay_days: _Optional[int] = ..., dub_delay_days: _Optional[int] = ..., premiere_jp: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., premiere_sub: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., premiere_dub: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., next_episode_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., next_episode_number: _Optional[int] = ...) -> None: ...

class AnimeHiatus(_message.Message):
    __slots__ = ("reason", "hiatus_from", "hiatus_until")
    REASON_FIELD_NUMBER: _ClassVar[int]
    HIATUS_FROM_FIELD_NUMBER: _ClassVar[int]
    HIATUS_UNTIL_FIELD_NUMBER: _ClassVar[int]
    reason: str
    hiatus_from: str
    hiatus_until: str
    def __init__(self, reason: _Optional[str] = ..., hiatus_from: _Optional[str] = ..., hiatus_until: _Optional[str] = ...) -> None: ...

class RelatedSourceMaterial(_message.Message):
    __slots__ = ("title", "type", "sources", "status", "score", "images", "chapters", "volumes")
    TITLE_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    IMAGES_FIELD_NUMBER: _ClassVar[int]
    CHAPTERS_FIELD_NUMBER: _ClassVar[int]
    VOLUMES_FIELD_NUMBER: _ClassVar[int]
    title: str
    type: SourceMaterialType
    sources: _containers.RepeatedScalarFieldContainer[str]
    status: AnimeStatus
    score: float
    images: _containers.RepeatedScalarFieldContainer[str]
    chapters: int
    volumes: int
    def __init__(self, title: _Optional[str] = ..., type: _Optional[_Union[SourceMaterialType, str]] = ..., sources: _Optional[_Iterable[str]] = ..., status: _Optional[_Union[AnimeStatus, str]] = ..., score: _Optional[float] = ..., images: _Optional[_Iterable[str]] = ..., chapters: _Optional[int] = ..., volumes: _Optional[int] = ...) -> None: ...

class RelatedAnime(_message.Message):
    __slots__ = ("title", "type", "sources", "status", "year", "score", "images", "episode_count")
    TITLE_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    YEAR_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    IMAGES_FIELD_NUMBER: _ClassVar[int]
    EPISODE_COUNT_FIELD_NUMBER: _ClassVar[int]
    title: str
    type: AnimeType
    sources: _containers.RepeatedScalarFieldContainer[str]
    status: AnimeStatus
    year: int
    score: float
    images: _containers.RepeatedScalarFieldContainer[str]
    episode_count: int
    def __init__(self, title: _Optional[str] = ..., type: _Optional[_Union[AnimeType, str]] = ..., sources: _Optional[_Iterable[str]] = ..., status: _Optional[_Union[AnimeStatus, str]] = ..., year: _Optional[int] = ..., score: _Optional[float] = ..., images: _Optional[_Iterable[str]] = ..., episode_count: _Optional[int] = ...) -> None: ...

class RelatedAnimeList(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[RelatedAnime]
    def __init__(self, items: _Optional[_Iterable[_Union[RelatedAnime, _Mapping]]] = ...) -> None: ...

class RelatedSourceMaterialList(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[RelatedSourceMaterial]
    def __init__(self, items: _Optional[_Iterable[_Union[RelatedSourceMaterial, _Mapping]]] = ...) -> None: ...

class ExternalLink(_message.Message):
    __slots__ = ("platform", "source", "label", "language")
    PLATFORM_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    platform: str
    source: str
    label: str
    language: str
    def __init__(self, platform: _Optional[str] = ..., source: _Optional[str] = ..., label: _Optional[str] = ..., language: _Optional[str] = ...) -> None: ...

class StreamingEntry(_message.Message):
    __slots__ = ("platform", "source", "region", "is_free", "is_premium_required", "has_dub", "subtitle_languages")
    PLATFORM_FIELD_NUMBER: _ClassVar[int]
    SOURCE_FIELD_NUMBER: _ClassVar[int]
    REGION_FIELD_NUMBER: _ClassVar[int]
    IS_FREE_FIELD_NUMBER: _ClassVar[int]
    IS_PREMIUM_REQUIRED_FIELD_NUMBER: _ClassVar[int]
    HAS_DUB_FIELD_NUMBER: _ClassVar[int]
    SUBTITLE_LANGUAGES_FIELD_NUMBER: _ClassVar[int]
    platform: str
    source: str
    region: str
    is_free: bool
    is_premium_required: bool
    has_dub: bool
    subtitle_languages: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, platform: _Optional[str] = ..., source: _Optional[str] = ..., region: _Optional[str] = ..., is_free: _Optional[bool] = ..., is_premium_required: _Optional[bool] = ..., has_dub: _Optional[bool] = ..., subtitle_languages: _Optional[_Iterable[str]] = ...) -> None: ...

class ThemeEntry(_message.Message):
    __slots__ = ("name", "description", "key", "provider_rank")
    NAME_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    KEY_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_RANK_FIELD_NUMBER: _ClassVar[int]
    name: str
    description: str
    key: str
    provider_rank: int
    def __init__(self, name: _Optional[str] = ..., description: _Optional[str] = ..., key: _Optional[str] = ..., provider_rank: _Optional[int] = ...) -> None: ...

class DefinedTerm(_message.Message):
    __slots__ = ("name", "key", "provider_rank")
    NAME_FIELD_NUMBER: _ClassVar[int]
    KEY_FIELD_NUMBER: _ClassVar[int]
    PROVIDER_RANK_FIELD_NUMBER: _ClassVar[int]
    name: str
    key: str
    provider_rank: int
    def __init__(self, name: _Optional[str] = ..., key: _Optional[str] = ..., provider_rank: _Optional[int] = ...) -> None: ...

class EpisodeRange(_message.Message):
    __slots__ = ("range_start", "range_end")
    RANGE_START_FIELD_NUMBER: _ClassVar[int]
    RANGE_END_FIELD_NUMBER: _ClassVar[int]
    range_start: int
    range_end: int
    def __init__(self, range_start: _Optional[int] = ..., range_end: _Optional[int] = ...) -> None: ...

class ThemeSong(_message.Message):
    __slots__ = ("title", "artist", "episodes")
    TITLE_FIELD_NUMBER: _ClassVar[int]
    ARTIST_FIELD_NUMBER: _ClassVar[int]
    EPISODES_FIELD_NUMBER: _ClassVar[int]
    title: str
    artist: str
    episodes: _containers.RepeatedCompositeFieldContainer[EpisodeRange]
    def __init__(self, title: _Optional[str] = ..., artist: _Optional[str] = ..., episodes: _Optional[_Iterable[_Union[EpisodeRange, _Mapping]]] = ...) -> None: ...

class Ography(_message.Message):
    __slots__ = ("title", "role", "sources")
    TITLE_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    title: str
    role: CharacterRole
    sources: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, title: _Optional[str] = ..., role: _Optional[_Union[CharacterRole, str]] = ..., sources: _Optional[_Iterable[str]] = ...) -> None: ...

class StaffMember(_message.Message):
    __slots__ = ("staff_ids", "name", "native_name", "role", "image", "biography", "birth_date", "hometown", "primary_occupations", "years_active", "gender", "blood_type", "community_favorites")
    class StaffIdsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: int
        def __init__(self, key: _Optional[str] = ..., value: _Optional[int] = ...) -> None: ...
    STAFF_IDS_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    NATIVE_NAME_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    IMAGE_FIELD_NUMBER: _ClassVar[int]
    BIOGRAPHY_FIELD_NUMBER: _ClassVar[int]
    BIRTH_DATE_FIELD_NUMBER: _ClassVar[int]
    HOMETOWN_FIELD_NUMBER: _ClassVar[int]
    PRIMARY_OCCUPATIONS_FIELD_NUMBER: _ClassVar[int]
    YEARS_ACTIVE_FIELD_NUMBER: _ClassVar[int]
    GENDER_FIELD_NUMBER: _ClassVar[int]
    BLOOD_TYPE_FIELD_NUMBER: _ClassVar[int]
    COMMUNITY_FAVORITES_FIELD_NUMBER: _ClassVar[int]
    staff_ids: _containers.ScalarMap[str, int]
    name: str
    native_name: str
    role: str
    image: str
    biography: str
    birth_date: str
    hometown: str
    primary_occupations: _containers.RepeatedScalarFieldContainer[str]
    years_active: _containers.RepeatedScalarFieldContainer[int]
    gender: str
    blood_type: str
    community_favorites: int
    def __init__(self, staff_ids: _Optional[_Mapping[str, int]] = ..., name: _Optional[str] = ..., native_name: _Optional[str] = ..., role: _Optional[str] = ..., image: _Optional[str] = ..., biography: _Optional[str] = ..., birth_date: _Optional[str] = ..., hometown: _Optional[str] = ..., primary_occupations: _Optional[_Iterable[str]] = ..., years_active: _Optional[_Iterable[int]] = ..., gender: _Optional[str] = ..., blood_type: _Optional[str] = ..., community_favorites: _Optional[int] = ...) -> None: ...

class VoiceActor(_message.Message):
    __slots__ = ("name", "native_name", "id", "language", "image", "biography", "birth_date", "blood_type", "character_assignments", "sources")
    NAME_FIELD_NUMBER: _ClassVar[int]
    NATIVE_NAME_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    IMAGE_FIELD_NUMBER: _ClassVar[int]
    BIOGRAPHY_FIELD_NUMBER: _ClassVar[int]
    BIRTH_DATE_FIELD_NUMBER: _ClassVar[int]
    BLOOD_TYPE_FIELD_NUMBER: _ClassVar[int]
    CHARACTER_ASSIGNMENTS_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    name: str
    native_name: str
    id: str
    language: str
    image: str
    biography: str
    birth_date: str
    blood_type: str
    character_assignments: _containers.RepeatedScalarFieldContainer[str]
    sources: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, name: _Optional[str] = ..., native_name: _Optional[str] = ..., id: _Optional[str] = ..., language: _Optional[str] = ..., image: _Optional[str] = ..., biography: _Optional[str] = ..., birth_date: _Optional[str] = ..., blood_type: _Optional[str] = ..., character_assignments: _Optional[_Iterable[str]] = ..., sources: _Optional[_Iterable[str]] = ...) -> None: ...

class CompanyEntry(_message.Message):
    __slots__ = ("name", "description", "sources", "roles")
    NAME_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    ROLES_FIELD_NUMBER: _ClassVar[int]
    name: str
    description: str
    sources: _containers.RepeatedScalarFieldContainer[str]
    roles: _containers.RepeatedScalarFieldContainer[CompanyRole]
    def __init__(self, name: _Optional[str] = ..., description: _Optional[str] = ..., sources: _Optional[_Iterable[str]] = ..., roles: _Optional[_Iterable[_Union[CompanyRole, str]]] = ...) -> None: ...

class AnimeImages(_message.Message):
    __slots__ = ("covers", "posters", "banners")
    COVERS_FIELD_NUMBER: _ClassVar[int]
    POSTERS_FIELD_NUMBER: _ClassVar[int]
    BANNERS_FIELD_NUMBER: _ClassVar[int]
    covers: _containers.RepeatedScalarFieldContainer[str]
    posters: _containers.RepeatedScalarFieldContainer[str]
    banners: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, covers: _Optional[_Iterable[str]] = ..., posters: _Optional[_Iterable[str]] = ..., banners: _Optional[_Iterable[str]] = ...) -> None: ...

class StaffMemberList(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[StaffMember]
    def __init__(self, items: _Optional[_Iterable[_Union[StaffMember, _Mapping]]] = ...) -> None: ...

class ProductionStaff(_message.Message):
    __slots__ = ("roles",)
    class RolesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: StaffMemberList
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[StaffMemberList, _Mapping]] = ...) -> None: ...
    ROLES_FIELD_NUMBER: _ClassVar[int]
    roles: _containers.MessageMap[str, StaffMemberList]
    def __init__(self, roles: _Optional[_Mapping[str, StaffMemberList]] = ...) -> None: ...

class ContextualRank(_message.Message):
    __slots__ = ("rank", "context", "format", "year", "season", "is_all_time")
    RANK_FIELD_NUMBER: _ClassVar[int]
    CONTEXT_FIELD_NUMBER: _ClassVar[int]
    FORMAT_FIELD_NUMBER: _ClassVar[int]
    YEAR_FIELD_NUMBER: _ClassVar[int]
    SEASON_FIELD_NUMBER: _ClassVar[int]
    IS_ALL_TIME_FIELD_NUMBER: _ClassVar[int]
    rank: int
    context: str
    format: str
    year: int
    season: str
    is_all_time: bool
    def __init__(self, rank: _Optional[int] = ..., context: _Optional[str] = ..., format: _Optional[str] = ..., year: _Optional[int] = ..., season: _Optional[str] = ..., is_all_time: _Optional[bool] = ...) -> None: ...

class Statistics(_message.Message):
    __slots__ = ("score", "scored_by", "rank", "popularity", "members", "favorites", "contextual_ranks")
    SCORE_FIELD_NUMBER: _ClassVar[int]
    SCORED_BY_FIELD_NUMBER: _ClassVar[int]
    RANK_FIELD_NUMBER: _ClassVar[int]
    POPULARITY_FIELD_NUMBER: _ClassVar[int]
    MEMBERS_FIELD_NUMBER: _ClassVar[int]
    FAVORITES_FIELD_NUMBER: _ClassVar[int]
    CONTEXTUAL_RANKS_FIELD_NUMBER: _ClassVar[int]
    score: float
    scored_by: int
    rank: int
    popularity: int
    members: int
    favorites: int
    contextual_ranks: _containers.RepeatedCompositeFieldContainer[ContextualRank]
    def __init__(self, score: _Optional[float] = ..., scored_by: _Optional[int] = ..., rank: _Optional[int] = ..., popularity: _Optional[int] = ..., members: _Optional[int] = ..., favorites: _Optional[int] = ..., contextual_ranks: _Optional[_Iterable[_Union[ContextualRank, _Mapping]]] = ...) -> None: ...

class ScoreCalculations(_message.Message):
    __slots__ = ("weighted", "mean", "median")
    WEIGHTED_FIELD_NUMBER: _ClassVar[int]
    MEAN_FIELD_NUMBER: _ClassVar[int]
    MEDIAN_FIELD_NUMBER: _ClassVar[int]
    weighted: float
    mean: float
    median: float
    def __init__(self, weighted: _Optional[float] = ..., mean: _Optional[float] = ..., median: _Optional[float] = ...) -> None: ...

class EpisodeCharacter(_message.Message):
    __slots__ = ("name", "role", "sources", "voice_actors")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    VOICE_ACTORS_FIELD_NUMBER: _ClassVar[int]
    name: str
    role: CharacterRole
    sources: _containers.RepeatedScalarFieldContainer[str]
    voice_actors: _containers.RepeatedCompositeFieldContainer[VoiceActor]
    def __init__(self, name: _Optional[str] = ..., role: _Optional[_Union[CharacterRole, str]] = ..., sources: _Optional[_Iterable[str]] = ..., voice_actors: _Optional[_Iterable[_Union[VoiceActor, _Mapping]]] = ...) -> None: ...

class EpisodeStaff(_message.Message):
    __slots__ = ("name", "role", "sources")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    name: str
    role: str
    sources: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, name: _Optional[str] = ..., role: _Optional[str] = ..., sources: _Optional[_Iterable[str]] = ...) -> None: ...

class Character(_message.Message):
    __slots__ = ("description", "favorites", "id", "entity_type", "name", "name_native", "roles", "anime_ids", "animeography", "traits", "images", "mangaography", "name_variations", "nicknames", "sources", "voice_actors", "attributes", "spoiler_attributes", "spoilers")
    class AttributesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    class SpoilerAttributesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    FAVORITES_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    ENTITY_TYPE_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    NAME_NATIVE_FIELD_NUMBER: _ClassVar[int]
    ROLES_FIELD_NUMBER: _ClassVar[int]
    ANIME_IDS_FIELD_NUMBER: _ClassVar[int]
    ANIMEOGRAPHY_FIELD_NUMBER: _ClassVar[int]
    TRAITS_FIELD_NUMBER: _ClassVar[int]
    IMAGES_FIELD_NUMBER: _ClassVar[int]
    MANGAOGRAPHY_FIELD_NUMBER: _ClassVar[int]
    NAME_VARIATIONS_FIELD_NUMBER: _ClassVar[int]
    NICKNAMES_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    VOICE_ACTORS_FIELD_NUMBER: _ClassVar[int]
    ATTRIBUTES_FIELD_NUMBER: _ClassVar[int]
    SPOILER_ATTRIBUTES_FIELD_NUMBER: _ClassVar[int]
    SPOILERS_FIELD_NUMBER: _ClassVar[int]
    description: str
    favorites: int
    id: str
    entity_type: EntityType
    name: str
    name_native: str
    roles: _containers.RepeatedScalarFieldContainer[CharacterRole]
    anime_ids: _containers.RepeatedScalarFieldContainer[str]
    animeography: _containers.RepeatedCompositeFieldContainer[Ography]
    traits: _containers.RepeatedCompositeFieldContainer[DefinedTerm]
    images: _containers.RepeatedScalarFieldContainer[str]
    mangaography: _containers.RepeatedCompositeFieldContainer[Ography]
    name_variations: _containers.RepeatedScalarFieldContainer[str]
    nicknames: _containers.RepeatedScalarFieldContainer[str]
    sources: _containers.RepeatedScalarFieldContainer[str]
    voice_actors: _containers.RepeatedCompositeFieldContainer[VoiceActor]
    attributes: _containers.ScalarMap[str, str]
    spoiler_attributes: _containers.ScalarMap[str, str]
    spoilers: str
    def __init__(self, description: _Optional[str] = ..., favorites: _Optional[int] = ..., id: _Optional[str] = ..., entity_type: _Optional[_Union[EntityType, str]] = ..., name: _Optional[str] = ..., name_native: _Optional[str] = ..., roles: _Optional[_Iterable[_Union[CharacterRole, str]]] = ..., anime_ids: _Optional[_Iterable[str]] = ..., animeography: _Optional[_Iterable[_Union[Ography, _Mapping]]] = ..., traits: _Optional[_Iterable[_Union[DefinedTerm, _Mapping]]] = ..., images: _Optional[_Iterable[str]] = ..., mangaography: _Optional[_Iterable[_Union[Ography, _Mapping]]] = ..., name_variations: _Optional[_Iterable[str]] = ..., nicknames: _Optional[_Iterable[str]] = ..., sources: _Optional[_Iterable[str]] = ..., voice_actors: _Optional[_Iterable[_Union[VoiceActor, _Mapping]]] = ..., attributes: _Optional[_Mapping[str, str]] = ..., spoiler_attributes: _Optional[_Mapping[str, str]] = ..., spoilers: _Optional[str] = ...) -> None: ...

class Episode(_message.Message):
    __slots__ = ("aired_at", "anime_id", "duration_seconds", "episode_number", "is_filler", "id", "entity_type", "is_recap", "score", "season_number", "synopsis", "title", "title_japanese", "title_romaji", "images", "streaming", "sources", "characters", "staff", "titles", "spoilers")
    class StreamingEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    class TitlesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    AIRED_AT_FIELD_NUMBER: _ClassVar[int]
    ANIME_ID_FIELD_NUMBER: _ClassVar[int]
    DURATION_SECONDS_FIELD_NUMBER: _ClassVar[int]
    EPISODE_NUMBER_FIELD_NUMBER: _ClassVar[int]
    IS_FILLER_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    ENTITY_TYPE_FIELD_NUMBER: _ClassVar[int]
    IS_RECAP_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    SEASON_NUMBER_FIELD_NUMBER: _ClassVar[int]
    SYNOPSIS_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    TITLE_JAPANESE_FIELD_NUMBER: _ClassVar[int]
    TITLE_ROMAJI_FIELD_NUMBER: _ClassVar[int]
    IMAGES_FIELD_NUMBER: _ClassVar[int]
    STREAMING_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    CHARACTERS_FIELD_NUMBER: _ClassVar[int]
    STAFF_FIELD_NUMBER: _ClassVar[int]
    TITLES_FIELD_NUMBER: _ClassVar[int]
    SPOILERS_FIELD_NUMBER: _ClassVar[int]
    aired_at: _timestamp_pb2.Timestamp
    anime_id: str
    duration_seconds: int
    episode_number: int
    is_filler: bool
    id: str
    entity_type: EntityType
    is_recap: bool
    score: float
    season_number: int
    synopsis: str
    title: str
    title_japanese: str
    title_romaji: str
    images: _containers.RepeatedScalarFieldContainer[str]
    streaming: _containers.ScalarMap[str, str]
    sources: _containers.RepeatedScalarFieldContainer[str]
    characters: _containers.RepeatedCompositeFieldContainer[EpisodeCharacter]
    staff: _containers.RepeatedCompositeFieldContainer[EpisodeStaff]
    titles: _containers.ScalarMap[str, str]
    spoilers: str
    def __init__(self, aired_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., anime_id: _Optional[str] = ..., duration_seconds: _Optional[int] = ..., episode_number: _Optional[int] = ..., is_filler: _Optional[bool] = ..., id: _Optional[str] = ..., entity_type: _Optional[_Union[EntityType, str]] = ..., is_recap: _Optional[bool] = ..., score: _Optional[float] = ..., season_number: _Optional[int] = ..., synopsis: _Optional[str] = ..., title: _Optional[str] = ..., title_japanese: _Optional[str] = ..., title_romaji: _Optional[str] = ..., images: _Optional[_Iterable[str]] = ..., streaming: _Optional[_Mapping[str, str]] = ..., sources: _Optional[_Iterable[str]] = ..., characters: _Optional[_Iterable[_Union[EpisodeCharacter, _Mapping]]] = ..., staff: _Optional[_Iterable[_Union[EpisodeStaff, _Mapping]]] = ..., titles: _Optional[_Mapping[str, str]] = ..., spoilers: _Optional[str] = ...) -> None: ...

class Anime(_message.Message):
    __slots__ = ("country_of_origin", "duration_seconds", "episode_count", "id", "entity_type", "month", "is_nsfw", "rating", "season", "source_material", "status", "synopsis", "title", "title_english", "title_japanese", "type", "year", "content_warnings", "demographics", "ending_themes", "genres", "opening_themes", "related_anime", "related_source_material", "sources", "streaming_sources", "synonyms", "tags", "themes", "trailers", "aired_dates", "broadcast", "external_sources", "images", "score", "production_staff", "statistics", "hiatus", "titles", "companies", "partial_sources", "plot", "setting", "spoilers", "atmosphere", "mood")
    class RelatedAnimeEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: RelatedAnimeList
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[RelatedAnimeList, _Mapping]] = ...) -> None: ...
    class RelatedSourceMaterialEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: RelatedSourceMaterialList
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[RelatedSourceMaterialList, _Mapping]] = ...) -> None: ...
    class StatisticsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: Statistics
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[Statistics, _Mapping]] = ...) -> None: ...
    class TitlesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    COUNTRY_OF_ORIGIN_FIELD_NUMBER: _ClassVar[int]
    DURATION_SECONDS_FIELD_NUMBER: _ClassVar[int]
    EPISODE_COUNT_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    ENTITY_TYPE_FIELD_NUMBER: _ClassVar[int]
    MONTH_FIELD_NUMBER: _ClassVar[int]
    IS_NSFW_FIELD_NUMBER: _ClassVar[int]
    RATING_FIELD_NUMBER: _ClassVar[int]
    SEASON_FIELD_NUMBER: _ClassVar[int]
    SOURCE_MATERIAL_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    SYNOPSIS_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    TITLE_ENGLISH_FIELD_NUMBER: _ClassVar[int]
    TITLE_JAPANESE_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    YEAR_FIELD_NUMBER: _ClassVar[int]
    CONTENT_WARNINGS_FIELD_NUMBER: _ClassVar[int]
    DEMOGRAPHICS_FIELD_NUMBER: _ClassVar[int]
    ENDING_THEMES_FIELD_NUMBER: _ClassVar[int]
    GENRES_FIELD_NUMBER: _ClassVar[int]
    OPENING_THEMES_FIELD_NUMBER: _ClassVar[int]
    RELATED_ANIME_FIELD_NUMBER: _ClassVar[int]
    RELATED_SOURCE_MATERIAL_FIELD_NUMBER: _ClassVar[int]
    SOURCES_FIELD_NUMBER: _ClassVar[int]
    STREAMING_SOURCES_FIELD_NUMBER: _ClassVar[int]
    SYNONYMS_FIELD_NUMBER: _ClassVar[int]
    TAGS_FIELD_NUMBER: _ClassVar[int]
    THEMES_FIELD_NUMBER: _ClassVar[int]
    TRAILERS_FIELD_NUMBER: _ClassVar[int]
    AIRED_DATES_FIELD_NUMBER: _ClassVar[int]
    BROADCAST_FIELD_NUMBER: _ClassVar[int]
    EXTERNAL_SOURCES_FIELD_NUMBER: _ClassVar[int]
    IMAGES_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    PRODUCTION_STAFF_FIELD_NUMBER: _ClassVar[int]
    STATISTICS_FIELD_NUMBER: _ClassVar[int]
    HIATUS_FIELD_NUMBER: _ClassVar[int]
    TITLES_FIELD_NUMBER: _ClassVar[int]
    COMPANIES_FIELD_NUMBER: _ClassVar[int]
    PARTIAL_SOURCES_FIELD_NUMBER: _ClassVar[int]
    PLOT_FIELD_NUMBER: _ClassVar[int]
    SETTING_FIELD_NUMBER: _ClassVar[int]
    SPOILERS_FIELD_NUMBER: _ClassVar[int]
    ATMOSPHERE_FIELD_NUMBER: _ClassVar[int]
    MOOD_FIELD_NUMBER: _ClassVar[int]
    country_of_origin: str
    duration_seconds: int
    episode_count: int
    id: str
    entity_type: EntityType
    month: int
    is_nsfw: bool
    rating: AnimeRating
    season: AnimeSeason
    source_material: SourceMaterialType
    status: AnimeStatus
    synopsis: str
    title: str
    title_english: str
    title_japanese: str
    type: AnimeType
    year: int
    content_warnings: _containers.RepeatedCompositeFieldContainer[DefinedTerm]
    demographics: _containers.RepeatedCompositeFieldContainer[DefinedTerm]
    ending_themes: _containers.RepeatedCompositeFieldContainer[ThemeSong]
    genres: _containers.RepeatedCompositeFieldContainer[DefinedTerm]
    opening_themes: _containers.RepeatedCompositeFieldContainer[ThemeSong]
    related_anime: _containers.MessageMap[str, RelatedAnimeList]
    related_source_material: _containers.MessageMap[str, RelatedSourceMaterialList]
    sources: _containers.RepeatedScalarFieldContainer[str]
    streaming_sources: _containers.RepeatedCompositeFieldContainer[StreamingEntry]
    synonyms: _containers.RepeatedScalarFieldContainer[str]
    tags: _containers.RepeatedCompositeFieldContainer[DefinedTerm]
    themes: _containers.RepeatedCompositeFieldContainer[ThemeEntry]
    trailers: _containers.RepeatedCompositeFieldContainer[TrailerEntry]
    aired_dates: AiredDates
    broadcast: Broadcast
    external_sources: _containers.RepeatedCompositeFieldContainer[ExternalLink]
    images: AnimeImages
    score: ScoreCalculations
    production_staff: ProductionStaff
    statistics: _containers.MessageMap[str, Statistics]
    hiatus: AnimeHiatus
    titles: _containers.ScalarMap[str, str]
    companies: _containers.RepeatedCompositeFieldContainer[CompanyEntry]
    partial_sources: _containers.RepeatedScalarFieldContainer[str]
    plot: str
    setting: str
    spoilers: str
    atmosphere: _containers.RepeatedScalarFieldContainer[str]
    mood: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, country_of_origin: _Optional[str] = ..., duration_seconds: _Optional[int] = ..., episode_count: _Optional[int] = ..., id: _Optional[str] = ..., entity_type: _Optional[_Union[EntityType, str]] = ..., month: _Optional[int] = ..., is_nsfw: _Optional[bool] = ..., rating: _Optional[_Union[AnimeRating, str]] = ..., season: _Optional[_Union[AnimeSeason, str]] = ..., source_material: _Optional[_Union[SourceMaterialType, str]] = ..., status: _Optional[_Union[AnimeStatus, str]] = ..., synopsis: _Optional[str] = ..., title: _Optional[str] = ..., title_english: _Optional[str] = ..., title_japanese: _Optional[str] = ..., type: _Optional[_Union[AnimeType, str]] = ..., year: _Optional[int] = ..., content_warnings: _Optional[_Iterable[_Union[DefinedTerm, _Mapping]]] = ..., demographics: _Optional[_Iterable[_Union[DefinedTerm, _Mapping]]] = ..., ending_themes: _Optional[_Iterable[_Union[ThemeSong, _Mapping]]] = ..., genres: _Optional[_Iterable[_Union[DefinedTerm, _Mapping]]] = ..., opening_themes: _Optional[_Iterable[_Union[ThemeSong, _Mapping]]] = ..., related_anime: _Optional[_Mapping[str, RelatedAnimeList]] = ..., related_source_material: _Optional[_Mapping[str, RelatedSourceMaterialList]] = ..., sources: _Optional[_Iterable[str]] = ..., streaming_sources: _Optional[_Iterable[_Union[StreamingEntry, _Mapping]]] = ..., synonyms: _Optional[_Iterable[str]] = ..., tags: _Optional[_Iterable[_Union[DefinedTerm, _Mapping]]] = ..., themes: _Optional[_Iterable[_Union[ThemeEntry, _Mapping]]] = ..., trailers: _Optional[_Iterable[_Union[TrailerEntry, _Mapping]]] = ..., aired_dates: _Optional[_Union[AiredDates, _Mapping]] = ..., broadcast: _Optional[_Union[Broadcast, _Mapping]] = ..., external_sources: _Optional[_Iterable[_Union[ExternalLink, _Mapping]]] = ..., images: _Optional[_Union[AnimeImages, _Mapping]] = ..., score: _Optional[_Union[ScoreCalculations, _Mapping]] = ..., production_staff: _Optional[_Union[ProductionStaff, _Mapping]] = ..., statistics: _Optional[_Mapping[str, Statistics]] = ..., hiatus: _Optional[_Union[AnimeHiatus, _Mapping]] = ..., titles: _Optional[_Mapping[str, str]] = ..., companies: _Optional[_Iterable[_Union[CompanyEntry, _Mapping]]] = ..., partial_sources: _Optional[_Iterable[str]] = ..., plot: _Optional[str] = ..., setting: _Optional[str] = ..., spoilers: _Optional[str] = ..., atmosphere: _Optional[_Iterable[str]] = ..., mood: _Optional[_Iterable[str]] = ...) -> None: ...

class AnimeRecord(_message.Message):
    __slots__ = ("anime", "characters", "episodes")
    ANIME_FIELD_NUMBER: _ClassVar[int]
    CHARACTERS_FIELD_NUMBER: _ClassVar[int]
    EPISODES_FIELD_NUMBER: _ClassVar[int]
    anime: Anime
    characters: _containers.RepeatedCompositeFieldContainer[Character]
    episodes: _containers.RepeatedCompositeFieldContainer[Episode]
    def __init__(self, anime: _Optional[_Union[Anime, _Mapping]] = ..., characters: _Optional[_Iterable[_Union[Character, _Mapping]]] = ..., episodes: _Optional[_Iterable[_Union[Episode, _Mapping]]] = ...) -> None: ...
