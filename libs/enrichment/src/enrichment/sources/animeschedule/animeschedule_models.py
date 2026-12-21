"""Pydantic models for the AnimeSchedule API v3 anime response.

These mirror the JSON structure with camelCase → snake_case aliases. The
models turn AnimeSchedule's values into field values (HTML descriptions into
plain text, its "not set" date into None, its month name into a number);
mapping to the canonical Anime model lives in animeschedule_mapper.py.
"""

import logging
from typing import Annotated, Any

from enrichment.sources.base.field_types import (
    PlainText,
    StrippedText,
    StrippedTextList,
    strip_text_or_none,
)
from enrichment.sources.base.utils import parse_month_name
from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field

logger = logging.getLogger(__name__)

_UNSET_DATE_PREFIX = "0001-01-01"


def _unset_date_to_none(value: object) -> object:
    """Turn AnimeSchedule's "not set" date ("0001-01-01T00:00:00Z") into None.

    >>> _unset_date_to_none("0001-01-01T00:00:00Z") is None
    True
    >>> _unset_date_to_none("1999-10-20T00:00:00Z")
    '1999-10-20T00:00:00Z'
    """
    value = strip_text_or_none(value)
    if isinstance(value, str) and value.startswith(_UNSET_DATE_PREFIX):
        return None
    return value


AnimeScheduleDate = Annotated[str | None, BeforeValidator(_unset_date_to_none)]


def _read_month_number(value: object) -> int | None:
    """Turn AnimeSchedule's premiere month name ("October") into its number.

    A value that names no month logs a warning and becomes None, so one odd
    value does not reject the whole record.

    Args:
        value: The ``month`` value AnimeSchedule sent.

    Returns:
        The month number from 1 to 12, or ``None``.

    Examples:
        >>> _read_month_number("October")
        10
        >>> print(_read_month_number(""))
        None
    """
    month_text = strip_text_or_none(value)
    if month_text is None:
        return None
    month_number = parse_month_name(str(month_text))
    if month_number is None:
        logger.warning(f"AnimeSchedule month names no month: {month_text!r}")
    return month_number


AnimeScheduleMonth = Annotated[int | None, BeforeValidator(_read_month_number)]


def _strip_slashes(slugs: list[str]) -> list[str]:
    """Strip slashes around the slugs of related works.

    AnimeSchedule sends a few slugs with a slash in front, and a page address built from
    one would name no page.

    Args:
        slugs: The slugs, already stripped of surrounding whitespace.

    Returns:
        The slugs without surrounding slashes, in their order.

    Examples:
        >>> _strip_slashes(["/dandadan", "dandadan-2"])
        ['dandadan', 'dandadan-2']
    """
    return [slug.strip("/") for slug in slugs]


RelatedSlugList = Annotated[StrippedTextList, AfterValidator(_strip_slashes)]


class AnimeScheduleStats(BaseModel):
    """Community statistics sub-object."""

    average_score: float | None = Field(None, alias="averageScore")
    rating_count: int | None = Field(None, alias="ratingCount")
    tracked_count: int | None = Field(None, alias="trackedCount")
    tracked_rating: int | None = Field(None, alias="trackedRating")

    model_config = ConfigDict(populate_by_name=True)


class AnimeScheduleNames(BaseModel):
    """Title variants for an anime entry."""

    native: StrippedText = None  # Japanese title
    romaji: StrippedText = None
    english: StrippedText = None
    abbreviation: StrippedText = None
    synonyms: list[str] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True)


class AnimeScheduleSeason(BaseModel):
    """Season metadata sub-object.

    ``season`` is None for year-only entries (e.g. "2026"), which AnimeSchedule
    sends as an empty string.
    """

    title: str | None = None
    year: str | None = None
    season: StrippedText = None
    route: str | None = None

    model_config = ConfigDict(populate_by_name=True)


class AnimeScheduleStream(BaseModel):
    """Single streaming platform entry inside ``websites.streams``."""

    platform: str
    url: str  # partial URL (no scheme)
    name: str

    model_config = ConfigDict(populate_by_name=True)


class AnimeScheduleAnime(BaseModel):
    """Typed representation of an AnimeSchedule API v3 anime object.

    Dates AnimeSchedule sends as "not set" ("0001-01-01T00:00:00Z") are None.
    ``websites`` values are partial URLs (no scheme) except for the
    ``streams`` key which holds a list of dicts.
    """

    # ── Identity ─────────────────────────────────────────────────────────
    id: str
    title: str
    route: str  # URL slug, e.g. "dandadan"

    # ── Metadata ─────────────────────────────────────────────────────────
    description: PlainText = None
    status: str | None = None  # "Finished"|"Ongoing"|"Upcoming"|"Delayed"
    episodes: int | None = None
    length_min: int | None = Field(None, alias="lengthMin")

    # ── Dates (ISO) ──────────────────────────────────────────────────────
    premier: AnimeScheduleDate = None  # JP original premiere
    sub_premier: AnimeScheduleDate = Field(None, alias="subPremier")
    dub_premier: AnimeScheduleDate = Field(None, alias="dubPremier")
    jpn_time: AnimeScheduleDate = Field(
        None, alias="jpnTime"
    )  # latest known JP air time
    sub_time: AnimeScheduleDate = Field(None, alias="subTime")
    dub_time: AnimeScheduleDate = Field(None, alias="dubTime")
    delayed_from: AnimeScheduleDate = Field(None, alias="delayedFrom")
    delayed_until: AnimeScheduleDate = Field(None, alias="delayedUntil")
    delayed_reason: StrippedText = Field(None, alias="delayedDesc")

    # ── Calendar ─────────────────────────────────────────────────────────
    month: AnimeScheduleMonth = None
    year: int | None = None
    season: AnimeScheduleSeason | None = None

    # ── Taxonomy ({name, route} dicts) ───────────────────────────────────
    genres: list[dict[str, str]] = Field(default_factory=list)
    studios: list[dict[str, str]] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)  # source material
    media_types: list[dict[str, str]] = Field(default_factory=list, alias="mediaTypes")

    # ── Media ────────────────────────────────────────────────────────────
    image_version_route: str | None = Field(None, alias="imageVersionRoute")

    # ── Community data ───────────────────────────────────────────────────
    stats: AnimeScheduleStats | None = None

    # ── Names / titles ───────────────────────────────────────────────────
    names: AnimeScheduleNames | None = None

    # ── Relations: key → list of slugs ───────────────────────────────────
    # Keys: "sequels"|"prequels"|"parents"|"sideStories"|"spinoffs"|"alternatives"|"other"
    # A few slugs come with a space or a slash in front, which no address holds.
    relations: dict[str, RelatedSlugList] = Field(default_factory=dict)

    # ── Cross-source links ───────────────────────────────────────────────
    # String values are partial URLs (no scheme).
    # "streams" key holds list[dict] — handled separately by the mapper.
    websites: dict[str, Any] = Field(default_factory=dict)

    # ── DB timestamps ────────────────────────────────────────────────────
    created_at: str | None = Field(None, alias="createdAt")
    updated_at: str | None = Field(None, alias="updatedAt")

    model_config = ConfigDict(populate_by_name=True, extra="allow")
