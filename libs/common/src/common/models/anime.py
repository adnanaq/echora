"""Pydantic models for anime, character, and episode data used across Echora services."""

from collections.abc import Iterable
from datetime import date, datetime, time
from enum import StrEnum
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from common.models.base import ProviderMappedEnum, StrictFieldsModel
from common.models.language_codes import CountryCode, LanguageCode
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    field_validator,
)

ScoreOutOfTen = Annotated[float, Field(ge=0, le=10)]
MonthNumber = Annotated[int, Field(ge=1, le=12)]


# =============================================================================
# ENUMS
# =============================================================================


class AnimeStatus(ProviderMappedEnum):
    """Anime airing status classification."""

    CANCELLED = "CANCELLED"
    FINISHED = "FINISHED"
    ONGOING = "ONGOING"
    UNKNOWN = "UNKNOWN"
    UPCOMING = "UPCOMING"

    @classmethod
    def _missing_(cls, value: object) -> AnimeStatus:
        return cls.provider_value_or_fallback(value, fallback=cls.UNKNOWN)

    @classmethod
    def provider_value_map(cls) -> dict[str, AnimeStatus]:
        """Return the canonical value for a provider word, or the fallback.

        Handles values from MAL, AniList, Kitsu, AniDB, AniSearch, etc.
        """
        return {
            # MAL
            "currently airing": cls.ONGOING,
            "finished airing": cls.FINISHED,
            "not yet aired": cls.UPCOMING,
            # AniList
            "releasing": cls.ONGOING,
            "not_yet_released": cls.UPCOMING,
            "cancelled": cls.CANCELLED,
            "hiatus": cls.ONGOING,
            # Kitsu
            "current": cls.ONGOING,
            "tba": cls.UPCOMING,
            "unreleased": cls.UPCOMING,
            "upcoming": cls.UPCOMING,
            # AnimeSchedule / AniSearch
            "ongoing": cls.ONGOING,
            "completed": cls.FINISHED,
            "delayed": cls.ONGOING,
            "on hold": cls.ONGOING,
            # Catch-all
            "finished": cls.FINISHED,
            "airing": cls.ONGOING,
            "unknown": cls.UNKNOWN,
        }


class EntityType(StrEnum):
    """Name the type of catalogue entity a record holds.

    The same type says what a provider page describes, so PostgreSQL stores it with
    every page key, and vector search filters points by it.
    """

    ANIME = "anime"
    CHARACTER = "character"
    EPISODE = "episode"


class AnimeType(ProviderMappedEnum):
    """Anime type/format classification."""

    CM = "CM"
    MOVIE = "MOVIE"
    MUSIC = "MUSIC"
    ONA = "ONA"
    OTHER = "OTHER"  # Pilot films and other formats (Anime-Planet, AniSearch)
    OVA = "OVA"
    PV = "PV"
    SPECIAL = "SPECIAL"
    TV = "TV"
    TV_SHORT = "TV SHORT"
    TV_SPECIAL = "TV SPECIAL"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def _missing_(cls, value: object) -> AnimeType:
        return cls.provider_value_or_fallback(value, fallback=cls.UNKNOWN)

    @classmethod
    def provider_value_map(cls) -> dict[str, AnimeType]:
        """Normalize format strings from multiple sources.

        Handles variants from MAL, AniList, AniDB, AnimePlanet, etc.
        """
        return {
            # Common across MAL, AniList, Kitsu, AnimeSchedule, AnimePlanet, AniSearch
            "tv": cls.TV,
            "movie": cls.MOVIE,
            "ova": cls.OVA,
            "special": cls.SPECIAL,
            # Common across MAL, AniList, Kitsu, AnimePlanet
            "ona": cls.ONA,
            "music": cls.MUSIC,
            # MAL
            "tv special": cls.TV_SPECIAL,
            "pv": cls.PV,
            "cm": cls.CM,
            # AniList
            "tv_short": cls.TV_SHORT,
            # AnimeSchedule
            "tv short": cls.TV_SHORT,
            "ona (chinese)": cls.ONA,
            "movie (chinese)": cls.MOVIE,
            "tv (chinese)": cls.TV,
            "ova (chinese)": cls.OVA,
            "special (chinese)": cls.SPECIAL,
            "tv short (chinese)": cls.TV_SHORT,
            # AniDB / AnimePlanet / AniSearch
            "tv series": cls.TV,
            "tvseries": cls.TV,  # AnimePlanet JSON-LD @type value
            "web": cls.ONA,
            "music video": cls.MUSIC,
            "bonus": cls.SPECIAL,
            "dvd special": cls.SPECIAL,
            "oav": cls.OVA,
            "tv-series": cls.TV,
            "tv-special": cls.TV_SPECIAL,
            # Catch-all
            "unknown": cls.UNKNOWN,
            "other": cls.OTHER,  # AnimePlanet, AniSearch
        }


class AnimeRating(ProviderMappedEnum):
    """Anime content rating classification."""

    G = "G - All Ages"
    PG = "PG - Children"
    PG13 = "PG-13 - Teens 13 or older"
    R = "R - 17+ (violence & profanity)"
    RPLUS = "R+ - Mild Nudity"
    RX = "Rx - Hentai"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def _missing_(cls, value: object) -> AnimeRating:
        return cls.provider_value_or_fallback(value, fallback=cls.UNKNOWN)

    @classmethod
    def provider_value_map(cls) -> dict[str, AnimeRating]:
        """Return each provider word, in lower case, with the canonical value it means."""
        return {
            # Codes
            "g": cls.G,
            "pg": cls.PG,
            "pg_13": cls.PG13,
            "r": cls.R,
            "r17+": cls.R,
            "r+": cls.RPLUS,
            "rx": cls.RX,
            "r18+": cls.RX,
            "r18": cls.RX,
            # Guide phrases (Kitsu ageRatingGuide)
            "all ages": cls.G,
            "children": cls.PG,
            "teens 13 or older": cls.PG13,
            "17+ (violence & profanity)": cls.R,
            "violence, profanity": cls.R,
            "mild nudity": cls.RPLUS,
            "hentai": cls.RX,
            "none": cls.UNKNOWN,  # MAL and Kitsu send "None" for no rating
            # Other wordings of Kitsu's ageRatingGuide
            "13": cls.PG13,
            "13 teens or older": cls.PG13,
            "violence": cls.R,
            "violence & profanity": cls.R,
            "violence and profanity": cls.R,
            "17+ (violence and profanity)": cls.R,
        }


class AnimeSeason(StrEnum):
    """Anime season classification."""

    SPRING = "SPRING"
    SUMMER = "SUMMER"
    FALL = "FALL"
    WINTER = "WINTER"

    @classmethod
    def _missing_(cls, value: object) -> AnimeSeason | None:
        if not isinstance(value, str):
            return None  # type: ignore[return-value]
        _map = {
            "spring": cls.SPRING,
            "summer": cls.SUMMER,
            "fall": cls.FALL,
            "winter": cls.WINTER,
        }
        return _map.get(value.lower())  # type: ignore[return-value]


class CharacterRole(ProviderMappedEnum):
    """Character significance within a specific anime."""

    BACKGROUND = "BACKGROUND"
    MAIN = "MAIN"
    SUPPORTING = "SUPPORTING"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def _missing_(cls, value: object) -> CharacterRole:
        return cls.provider_value_or_fallback(value, fallback=cls.UNKNOWN)

    @classmethod
    def provider_value_map(cls) -> dict[str, CharacterRole]:
        """Return the canonical value for a provider word, or the fallback.

        Handles values from MAL, AniList, AnimePlanet, AniSearch, and AniDB.
        """
        return {
            # MAL ("Main", "Supporting") / AniList ("MAIN", "SUPPORTING", "BACKGROUND") / Kitsu ("main", "supporting")
            "main": cls.MAIN,
            "supporting": cls.SUPPORTING,
            "background": cls.BACKGROUND,
            # AniDB (pre-normalized by anidb_helper to "Main", "Secondary", "Minor")
            "main character in": cls.MAIN,
            "secondary cast in": cls.SUPPORTING,
            "appears in": cls.BACKGROUND,
            "cameo appearance in": cls.BACKGROUND,
            # AnimePlanet / AniDB normalized ("Main", "Secondary", "Minor")
            "secondary": cls.SUPPORTING,
            "minor": cls.BACKGROUND,
            # AniSearch refs page section labels
            "main character": cls.MAIN,
            "secondary character": cls.SUPPORTING,
            "extra": cls.BACKGROUND,
            "organisation": cls.BACKGROUND,
            # common / catch-all
            "other": cls.BACKGROUND,
            "sub": cls.SUPPORTING,
            "unknown": cls.BACKGROUND,
        }


class CompanyRole(ProviderMappedEnum):
    """What a company did on one specific anime.

    A role belongs to the work, not the company: Toei Animation animates one
    title and finances another, and both are true. A company can also hold two
    roles on a single anime, which is why these are collected in a list.
    """

    STUDIO = "STUDIO"
    PRODUCER = "PRODUCER"
    LICENSOR = "LICENSOR"
    UNKNOWN = "UNKNOWN"

    @classmethod
    def _missing_(cls, value: object) -> CompanyRole:
        return cls.provider_value_or_fallback(value, fallback=cls.UNKNOWN)

    @classmethod
    def provider_value_map(cls) -> dict[str, CompanyRole]:
        """Return the canonical value for a provider word, or the fallback.

        Kitsu is the only provider sending a raw role string, lowercase on its
        anime-productions rows, and it sends values outside the three we model.
        Those become UNKNOWN rather than dropping the company: the name and its
        link are still worth keeping when the role is not.
        """
        return {
            "studio": cls.STUDIO,
            "producer": cls.PRODUCER,
            "licensor": cls.LICENSOR,
        }


class SourceMaterialType(ProviderMappedEnum):
    """Source material type — used on both Anime and RelatedSourceMaterial models."""

    BOOK = "BOOK"
    CARD_GAME = "CARD GAME"
    DOUJINSHI = "DOUJINSHI"
    KOMA_4 = "4-KOMA"  # Python/Rust identifiers can't start with a digit
    GAME = "GAME"
    LIGHT_NOVEL = "LIGHT NOVEL"
    MANGA = "MANGA"
    MANHUA = "MANHUA"
    MANHWA = "MANHWA"
    MIXED_MEDIA = "MIXED MEDIA"
    MUSIC = "MUSIC"
    NOVEL = "NOVEL"
    ONE_SHOT = "ONE SHOT"
    ORIGINAL = "ORIGINAL"
    OTHER = "OTHER"
    PICTURE_BOOK = "PICTURE BOOK"
    RADIO = "RADIO"
    UNKNOWN = "UNKNOWN"
    VISUAL_NOVEL = "VISUAL NOVEL"
    WEB_MANGA = "WEB MANGA"
    WEB_NOVEL = "WEB NOVEL"
    WEBTOON = "WEBTOON"  # Vertical-scroll web comics (AniSearch, AnimePlanet)
    FAIRY_TALE = "FAIRY TALE"  # Fairy and folk tales (AniSearch, AnimePlanet)
    SHORT_STORY = "SHORT STORY"  # Short prose fiction (AniSearch)
    COMIC = "COMIC"  # Western comics (DC, Marvel, etc.)
    LIVE_ACTION = "LIVE ACTION"  # Based on live-action film/drama
    ILLUSTRATION = "ILLUSTRATION"  # AniDB: CG collection (illustrated story)
    WESTERN_MEDIA = (
        "WESTERN MEDIA"  # AniDB: western animated cartoon / american derived
    )

    @classmethod
    def _missing_(cls, value: object) -> SourceMaterialType:
        return cls.provider_value_or_fallback(value, fallback=cls.UNKNOWN)

    @classmethod
    def provider_value_map(cls) -> dict[str, SourceMaterialType]:
        """Normalize source-specific strings from all enrichment sources.

        Handles MAL, AniList, AnimeSchedule, and other variant spellings.
        """
        return {
            # MAL / AnimeSchedule (Title Case → lowercase key)
            "manga": cls.MANGA,
            "4-koma manga": cls.KOMA_4,
            "4-koma": cls.KOMA_4,
            "doujinshi": cls.DOUJINSHI,
            "one-shot": cls.ONE_SHOT,
            "one_shot": cls.ONE_SHOT,
            "one shot": cls.ONE_SHOT,
            "manhwa": cls.MANHWA,
            "manhua": cls.MANHUA,
            "light novel": cls.LIGHT_NOVEL,
            "light_novel": cls.LIGHT_NOVEL,
            "novel": cls.NOVEL,
            "visual novel": cls.VISUAL_NOVEL,
            "visual_novel": cls.VISUAL_NOVEL,
            "game": cls.GAME,
            "video_game": cls.GAME,  # AniList
            "video game": cls.GAME,  # AnimeSchedule: "Video Game"
            "card game": cls.CARD_GAME,
            "card_game": cls.CARD_GAME,
            "music": cls.MUSIC,
            "radio": cls.RADIO,
            "book": cls.BOOK,
            "picture book": cls.PICTURE_BOOK,
            "picture_book": cls.PICTURE_BOOK,
            "original": cls.ORIGINAL,
            "original work": cls.ORIGINAL,  # AniSearch
            "webtoon": cls.WEBTOON,  # AniSearch, AnimePlanet
            # AnimePlanet source tags ("Based on a ...")
            "mobile game": cls.GAME,
            "otome game": cls.VISUAL_NOVEL,
            "eroge": cls.VISUAL_NOVEL,
            "religious text": cls.BOOK,
            "cartoon": cls.WESTERN_MEDIA,
            "play": cls.OTHER,
            "web toon": cls.WEBTOON,
            "fairy tale": cls.FAIRY_TALE,  # AniSearch, AnimePlanet
            "short story": cls.SHORT_STORY,  # AniSearch
            "mixed media": cls.MIXED_MEDIA,
            "mixed_media": cls.MIXED_MEDIA,
            "multimedia_project": cls.MIXED_MEDIA,  # AniList schema
            "web manga": cls.WEB_MANGA,
            "web_manga": cls.WEB_MANGA,
            "web novel": cls.WEB_NOVEL,
            "web_novel": cls.WEB_NOVEL,
            "comic": cls.COMIC,
            "live_action": cls.LIVE_ACTION,
            "live action": cls.LIVE_ACTION,
            "live-action": cls.LIVE_ACTION,  # AniSearch
            # AnimePlanet "Based on a Movie" / "Based on a TV Series": the
            # tagged works are live-action films and dramas (Star Wars,
            # Kamen Rider, Garo), as AniDB's two tags below.
            "movie": cls.LIVE_ACTION,
            "tv series": cls.LIVE_ACTION,
            "live-action film": cls.LIVE_ACTION,  # AniDB tag name
            "television programme": cls.LIVE_ACTION,  # AniDB tag name
            "western comics": cls.COMIC,  # AniDB tag name
            "radio programme": cls.RADIO,  # AniDB tag name
            "new": cls.ORIGINAL,  # AniDB tag name (original work)
            "western animated cartoon": cls.WESTERN_MEDIA,  # AniDB tag name
            "american derived": cls.WESTERN_MEDIA,  # AniDB tag name
            "cg collection": cls.ILLUSTRATION,  # AniDB tag name
            "anime": cls.OTHER,  # AniList: anime based on existing anime
            "other": cls.OTHER,
            "unknown": cls.UNKNOWN,
            "": cls.UNKNOWN,
        }


class SourceMaterialRelationType(ProviderMappedEnum):
    """Relation type between an anime and its original source work."""

    ADAPTATION = "ADAPTATION"
    SOURCE = "SOURCE"
    ALTERNATIVE = "ALTERNATIVE"
    SPIN_OFF = "SPIN_OFF"
    CHARACTER = "CHARACTER"
    SEQUEL = "SEQUEL"
    PREQUEL = "PREQUEL"
    PARENT_STORY = "PARENT_STORY"
    SIDE_STORY = "SIDE_STORY"
    OTHER = "OTHER"

    @classmethod
    def _missing_(cls, value: object) -> SourceMaterialRelationType:
        return cls.provider_value_or_fallback(value, fallback=cls.OTHER)

    @classmethod
    def provider_value_map(cls) -> dict[str, SourceMaterialRelationType]:
        """Normalize source-specific relation strings from all enrichment sources."""
        return {
            # MAL (Title Case)
            "adaptation": cls.ADAPTATION,
            "source": cls.SOURCE,
            "alternative": cls.ALTERNATIVE,
            "alternative version": cls.ALTERNATIVE,  # MAL
            "spin-off": cls.SPIN_OFF,
            "spinoff": cls.SPIN_OFF,
            "spin_off": cls.SPIN_OFF,
            "other": cls.OTHER,
            # AniList (UPPER_SNAKE) — schema-only, 0 data hits
            "compilation": cls.OTHER,
            "contains": cls.OTHER,
            "character": cls.CHARACTER,  # AniList: shares characters
            # AniList relations to a manga or novel
            "sequel": cls.SEQUEL,
            "prequel": cls.PREQUEL,
            "parent": cls.PARENT_STORY,
            "side_story": cls.SIDE_STORY,
            # AniSearch
            "original work": cls.ADAPTATION,
            "adaptation: incomplete": cls.ADAPTATION,
            "adaptation: spin-off": cls.SPIN_OFF,
            "same origin": cls.SIDE_STORY,
            "?": cls.OTHER,
        }


class AnimeRelationType(ProviderMappedEnum):
    """Relation type between two anime entries (cross-source normalized).

    Maps from platform-specific strings:
    - MAL: "Sequel", "Prequel", "Alternative version", "Alternative setting",
           "Side story", "Full story", "Parent story", "Spin-off", "Summary",
           "Adaptation", "Character", "Crossover", "Other"
    - AniList: "SEQUEL", "PREQUEL", "ALTERNATIVE" (→ ALTERNATIVE_VERSION),
               "SIDE_STORY", "CHARACTER", "SUMMARY", "PARENT", "SPIN_OFF",
               "ADAPTATION", "OTHER"

    ALTERNATIVE_VERSION = same story retold (e.g. TV vs. movie cut).
    ALTERNATIVE_SETTING = same characters, different universe / AU.
    SAME_FRANCHISE = another entry of the same franchise, with no narrower relation stated.
    SAME_SETTING = same universe, world or timeline, with different characters.

    Anime-Planet lists a work's whole franchise and labels most entries only "Same Franchise",
    or not at all; those are SAME_FRANCHISE, not side stories. AniDB's "Same Setting" and
    aniSearch's "Shared Universe" are SAME_SETTING, as AniDB defines it.
    """

    ADAPTATION = "ADAPTATION"
    ALTERNATIVE_VERSION = (
        "ALTERNATIVE_VERSION"  # Same story, different version (e.g. TV vs movie cut)
    )
    ALTERNATIVE_SETTING = (
        "ALTERNATIVE_SETTING"  # Same characters, different universe/AU
    )
    CHARACTER = "CHARACTER"
    CROSSOVER = "CROSSOVER"
    FULL_STORY = "FULL_STORY"
    OTHER = "OTHER"
    PARENT_STORY = "PARENT_STORY"
    PREQUEL = "PREQUEL"
    SAME_FRANCHISE = "SAME_FRANCHISE"
    SAME_SETTING = "SAME_SETTING"
    SEQUEL = "SEQUEL"
    SIDE_STORY = "SIDE_STORY"
    SPIN_OFF = "SPIN_OFF"
    SUMMARY = "SUMMARY"

    @classmethod
    def _missing_(cls, value: object) -> AnimeRelationType:
        return cls.provider_value_or_fallback(value, fallback=cls.OTHER)

    @classmethod
    def provider_value_map(cls) -> dict[str, AnimeRelationType]:
        """Normalize source-specific relation strings from all enrichment sources.

        Handles MAL, AniList, Kitsu, AnimeSchedule (camelCase dict keys), and others.
        """
        return {
            # MAL (Title Case)
            "sequel": cls.SEQUEL,
            "prequel": cls.PREQUEL,
            "alternative version": cls.ALTERNATIVE_VERSION,
            "alternative setting": cls.ALTERNATIVE_SETTING,
            "side story": cls.SIDE_STORY,
            "full story": cls.FULL_STORY,
            "parent story": cls.PARENT_STORY,
            "spin-off": cls.SPIN_OFF,
            "summary": cls.SUMMARY,
            "adaptation": cls.ADAPTATION,
            "character": cls.CHARACTER,
            "crossover": cls.CROSSOVER,
            "other": cls.OTHER,
            # AniList (UPPER_SNAKE)
            "alternative": cls.ALTERNATIVE_VERSION,
            "side_story": cls.SIDE_STORY,
            "parent": cls.PARENT_STORY,
            "spin_off": cls.SPIN_OFF,
            # Kitsu (snake_case)
            "alternative_version": cls.ALTERNATIVE_VERSION,
            "alternative_setting": cls.ALTERNATIVE_SETTING,
            "full_story": cls.FULL_STORY,
            "parent_story": cls.PARENT_STORY,
            "spinoff": cls.SPIN_OFF,
            # AnimeSchedule (camelCase dict keys)
            "sequels": cls.SEQUEL,
            "prequels": cls.PREQUEL,
            "parents": cls.PARENT_STORY,
            "sidestories": cls.SIDE_STORY,
            "spinoffs": cls.SPIN_OFF,
            "alternatives": cls.ALTERNATIVE_VERSION,
            # AnimePlanet subtypes (relation_subtype field from RelatedEntry__subtitle)
            "same franchise": cls.SAME_FRANCHISE,
            "other franchise": cls.OTHER,
            "omake": cls.SIDE_STORY,
            "remake": cls.ALTERNATIVE_VERSION,
            "alternate universe": cls.ALTERNATIVE_SETTING,
            "condensed version": cls.SUMMARY,
            "recap": cls.SUMMARY,
            # AniDB
            "same setting": cls.SAME_SETTING,
            # AniSearch
            "main story": cls.PARENT_STORY,
            "complete story": cls.FULL_STORY,
            "original work": cls.ADAPTATION,
            "adaptation: incomplete": cls.ADAPTATION,
            # AnimePlanet: a special's "Original" is the series it comes from
            "original": cls.PARENT_STORY,
            "full version": cls.FULL_STORY,
            "alternative environment": cls.ALTERNATIVE_SETTING,
            "shared universe": cls.SAME_SETTING,
            "same origin": cls.SAME_SETTING,
            "?": cls.OTHER,
        }


# =============================================================================
# SUPPORTING MODELS
# =============================================================================


class Ography(StrictFieldsModel):
    """A single anime or manga appearance entry on a character's page."""

    title: str = Field(description="Title of the anime or manga")
    role: CharacterRole = Field(
        default=CharacterRole.UNKNOWN, description="Character's role in this title"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Source URLs for this entry (e.g., MAL anime/manga page URL)",
    )


class TrailerEntry(StrictFieldsModel):
    """Trailer information from external APIs"""

    source: str | None = Field(None, description="Trailer video URL")
    title: str | None = Field(None, description="Trailer title")
    thumbnail_source: str | None = Field(None, description="Trailer thumbnail URL")


class AiredDates(StrictFieldsModel):
    """Detailed airing dates."""

    aired_from: datetime | None = Field(None, description="Start date with timezone")
    aired_to: datetime | None = Field(None, description="End date with timezone")


class Broadcast(StrictFieldsModel):
    """Recurring broadcast schedule and premiere dates.

    Merges the weekly broadcast slot (from MAL) with per-version
    airtimes and premiere dates (from AnimeSchedule).
    """

    # Weekly recurring slot (from MAL)
    day: int | None = Field(
        None, ge=1, le=7, description="ISO weekday (1=Monday .. 7=Sunday)"
    )
    timezone: str | None = Field(
        None, description="IANA time zone name (e.g., 'Asia/Tokyo')"
    )

    # Per-version airtimes (from AnimeSchedule / MAL)
    jp_time: time | None = Field(None, description="Japanese broadcast time of day")
    sub_time: time | None = Field(None, description="Subtitle broadcast time of day")
    dub_time: time | None = Field(None, description="Dub broadcast time of day")
    sub_delay_days: int | None = Field(None, description="Days after JP that sub drops")
    dub_delay_days: int | None = Field(None, description="Days after JP that dub drops")

    # Per-version premiere dates (from AnimeSchedule)
    premiere_jp: datetime | None = Field(None, description="Original JP premiere date")
    premiere_sub: datetime | None = Field(None, description="Subtitle premiere date")
    premiere_dub: datetime | None = Field(None, description="Dub premiere date")

    # Next episode (from AniList)
    next_episode_at: datetime | None = Field(
        None, description="UTC datetime of next episode airing (from AniList)"
    )
    next_episode_number: NonNegativeInt | None = Field(
        None,
        description="Number of the episode airing at next_episode_at (from AniList)",
    )

    @field_validator("timezone")
    @classmethod
    def validate_iana_timezone(cls, timezone_name: str | None) -> str | None:
        """Validate that a provided timezone string is an IANA time zone.

        Args:
            timezone_name: Candidate IANA time zone name or None.

        Returns:
            Validated IANA time zone string or None.
        """
        if timezone_name is None:
            return None
        try:
            ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            error_message = (
                f"timezone must be a valid IANA time zone, got {timezone_name!r}"
            )
            raise ValueError(error_message) from exc
        return timezone_name


class AnimeHiatus(StrictFieldsModel):
    """Current hiatus snapshot from AnimeSchedule."""

    reason: str | None = Field(None, description="Reason for hiatus or delay")
    hiatus_from: date | None = Field(None, description="Hiatus start date")
    hiatus_until: date | None = Field(
        None, description="Hiatus end date (None = still on hiatus)"
    )


class RelatedSourceMaterial(StrictFieldsModel):
    """Source work (manga, light novel, visual novel, game, etc.) with multi-source data."""

    title: str = Field(description="Original work title")
    type: SourceMaterialType = Field(description="Source material type")
    sources: list[str] = Field(
        default_factory=list,
        description="Source URLs for this work from various platforms",
    )
    status: AnimeStatus | None = Field(None, description="Current publication status")
    score: ScoreOutOfTen | None = Field(None, description="Average score (0-10)")
    images: list[str] = Field(default_factory=list, description="Cover image URLs")
    chapters: NonNegativeInt | None = Field(
        None, description="Number of chapters (manga)"
    )
    volumes: NonNegativeInt | None = Field(
        None, description="Number of volumes (manga/LN)"
    )


class RelatedAnime(StrictFieldsModel):
    """Related anime entry with consolidated multi-source data."""

    title: str = Field(description="Related anime title")
    type: AnimeType = Field(
        description="Type of the related anime (TV, MOVIE, OVA, etc.)"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Source URLs for this anime from various platforms",
    )
    status: AnimeStatus | None = Field(None, description="Current release status")
    year: int | None = Field(None, description="Year the related anime aired")
    score: ScoreOutOfTen | None = Field(None, description="Average score (0-10)")
    images: list[str] = Field(default_factory=list, description="Cover image URLs")
    episode_count: NonNegativeInt | None = Field(None, description="Number of episodes")


class ExternalLink(StrictFieldsModel):
    """External link entry"""

    platform: str = Field(description="Canonical platform name from the host")
    source: str = Field(description="Link URL")
    label: str | None = Field(None, description="Provider's own name for the link")
    language: LanguageCode | None = Field(
        None, description="BCP 47 code of the linked page's language"
    )


class StreamingEntry(StrictFieldsModel):
    """Streaming platform entry"""

    platform: str = Field(description="Streaming platform name")
    source: str = Field(description="Streaming URL")
    region: str | None = Field(None, description="Available regions")
    has_dub: bool | None = Field(None, description="Dub available")
    is_free: bool | None = Field(None, description="Free to watch")
    is_premium_required: bool | None = Field(
        None, description="Premium subscription required"
    )
    subtitle_languages: list[LanguageCode] = Field(
        default_factory=list, description="BCP 47 codes of the subtitle languages"
    )


class AnimeImages(StrictFieldsModel):
    """Anime image URLs organized by type, aggregated across all sources."""

    covers: list[str] = Field(
        default_factory=list, description="Cover/key visual image URLs"
    )
    posters: list[str] = Field(default_factory=list, description="Poster image URLs")
    banners: list[str] = Field(
        default_factory=list, description="Banner/wide image URLs"
    )


class ThemeEntry(StrictFieldsModel):
    """Thematic element with description"""

    name: str = Field(description="Theme name")
    description: str | None = Field(None, description="Theme description")


def _read_defined_term_name(value: object) -> object:
    """Read a provider's plain word as a defined term that holds only its name.

    Mappers pass each word as the provider wrote it, and the merge adds the key and the
    rank. A value that is not a string is returned unchanged, so the model checks it.

    Args:
        value: A word such as ``"Action"``, or a defined term already in object form.

    Returns:
        ``{"name": value}`` for a string, otherwise ``value``.
    """
    return {"name": value} if isinstance(value, str) else value


class DefinedTerm(StrictFieldsModel):
    """A genre, tag, demographic, content warning or trait.

    - A provider's record holds only the name, as the provider wrote it.
    - The merge adds the key every spelling of the word shares and the rank of the
      spelling it kept.
    - A read gives the key and the word's one label as the name.
    """

    name: str = Field(description="The word as written, or its one label when read")
    key: str | None = Field(None, description="Key every spelling of the word shares")
    provider_rank: PositiveInt | None = Field(
        None, description="Rank of the kept spelling, the lowest being the best"
    )


DefinedTermValue = Annotated[DefinedTerm, BeforeValidator(_read_defined_term_name)]


def build_defined_terms(names: Iterable[str]) -> list[DefinedTerm]:
    """Build defined terms that hold only a name, as a provider's mapper records them.

    Args:
        names: Words as the provider wrote them.

    Returns:
        One defined term per word, without a key or a rank.
    """
    return [DefinedTerm(name=name) for name in names]


class EpisodeRange(StrictFieldsModel):
    """Represents a range of episodes (e.g., 1-12) or a single episode (range_start=range_end)."""

    range_start: NonNegativeInt = Field(description="Starting episode number")
    range_end: NonNegativeInt | None = Field(
        None, description="Ending episode number (None means ongoing)"
    )


class ThemeSong(StrictFieldsModel):
    """Opening or ending theme song entry with structured episode coverage."""

    title: str = Field(description="Theme song title")
    artist: str | None = Field(None, description="Artist name")
    episodes: list[EpisodeRange] = Field(
        default_factory=list, description="List of episode ranges covered by this song"
    )


class EpisodeCharacter(StrictFieldsModel):
    """Character appearance in a specific episode (community-contributed on MAL)."""

    # ── Scalar fields (alphabetical) ──────────────────────────────────────
    name: str = Field(description="Character name")
    role: CharacterRole = Field(description="Role in episode (Main or Supporting)")

    # ── Array fields (alphabetical) ───────────────────────────────────────
    sources: list[str] = Field(
        default_factory=list,
        description="Source URLs for this character (e.g., MAL character page URL)",
    )
    voice_actors: list[VoiceActor] = Field(
        default_factory=list,
        description="Voice actors for this character in this episode",
    )


class EpisodeStaff(StrictFieldsModel):
    """Staff credit for a specific episode (community-contributed on MAL)."""

    # ── Scalar fields (alphabetical) ──────────────────────────────────────
    name: str = Field(description="Staff member name")
    role: str | None = Field(
        None, description="Role (Script, Animation Director, etc.)"
    )

    # ── Array fields (alphabetical) ───────────────────────────────────────
    sources: list[str] = Field(
        default_factory=list,
        description="Source URLs for this staff member (e.g., MAL people page URL)",
    )


class StaffMember(StrictFieldsModel):
    """Individual staff member with multi-source integration"""

    staff_ids: dict[str, int] = Field(
        default_factory=dict, description="Staff IDs across platforms (anidb, anilist)"
    )
    name: str = Field(description="Staff member name")
    native_name: str | None = Field(None, description="Native language name")
    role: str = Field(description="Primary role")
    image: str | None = Field(None, description="Staff member image URL")
    biography: str | None = Field(None, description="Staff member biography")
    birth_date: str | None = Field(None, description="Birth date")
    hometown: str | None = Field(None, description="Hometown")
    primary_occupations: list[str] = Field(
        default_factory=list, description="Primary occupations"
    )
    years_active: list[int] = Field(default_factory=list, description="Years active")
    gender: str | None = Field(None, description="Gender")
    blood_type: str | None = Field(None, description="Blood type")
    community_favorites: NonNegativeInt | None = Field(
        None, description="Community favorites count"
    )


class VoiceActor(StrictFieldsModel):
    """Voice actor — unified model covering all detail levels, from episode reference to full entity.

    Sparse at fetch time (name + language only); fully populated after consolidation.
    Fields absent from a given source are omitted via model_dump(exclude_none=True).
    """

    # ── Scalar fields (alphabetical) ──────────────────────────────────────
    biography: str | None = Field(None, description="Voice actor biography")
    birth_date: str | None = Field(None, description="Birth date")
    blood_type: str | None = Field(None, description="Blood type")
    id: str | None = Field(None, description="Unique UUID for the voice actor")
    image: str | None = Field(None, description="Voice actor image URL")
    language: LanguageCode | None = Field(
        None, description="BCP 47 code of the voice acting language (ja, en, etc.)"
    )
    name: str = Field(description="Voice actor name")
    native_name: str | None = Field(None, description="Native language name")

    # ── Array / dict fields (alphabetical) ────────────────────────────────
    character_assignments: list[str] = Field(
        default_factory=list, description="Characters voiced"
    )
    sources: list[str] = Field(
        default_factory=list, description="Voice actor profile URLs"
    )


class CompanyEntry(StrictFieldsModel):
    """Studio/Producer/Licensor company entry"""

    name: str = Field(description="Company name")
    roles: list[CompanyRole] = Field(
        default_factory=list,
        description="What this company did on this anime; a company may hold more than one",
    )
    description: str | None = Field(None, description="Company bio/description")
    sources: list[str] = Field(
        default_factory=list, description="Canonical source URLs"
    )


class ProductionStaff(BaseModel):
    """Production staff organized by role — supports unlimited roles dynamically"""

    model_config = ConfigDict(extra="allow")

    __pydantic_extra__: dict[str, list[StaffMember]] = Field(init=False)

    def get_all_roles(self) -> dict[str, list[StaffMember]]:
        """Return every role that has at least one staff member."""
        return {role: staff for role, staff in self.__pydantic_extra__.items() if staff}


class ContextualRank(StrictFieldsModel):
    """Contextual ranking information from platforms like AniList"""

    # ── Scalars (alphabetical) ────────────────────────────────────────────────
    context: str = Field(
        description="Human-readable ranking context (e.g. 'highest rated all time')",
    )
    format: str | None = Field(None, description="Format context (TV, Movie, etc.)")
    is_all_time: bool | None = Field(
        None, description="Whether this is an all-time ranking"
    )
    rank: PositiveInt = Field(description="Rank position")
    season: str | None = Field(
        None, description="Season context (SPRING, SUMMER, FALL, WINTER)"
    )
    year: int | None = Field(None, description="Year context")


class Statistics(StrictFieldsModel):
    """Standardized statistics entry across all provider platforms."""

    # ── Scalars (alphabetical) ────────────────────────────────────────────────
    favorites: NonNegativeInt | None = Field(
        None, description="Number of users who favorited"
    )
    members: NonNegativeInt | None = Field(
        None, description="Total members/users tracking"
    )
    popularity: PositiveInt | None = Field(
        None, description="Popularity ranking position"
    )
    rank: PositiveInt | None = Field(None, description="Overall ranking position")
    score: ScoreOutOfTen | None = Field(
        None, description="Rating score (normalized to 0-10 scale)"
    )
    scored_by: NonNegativeInt | None = Field(
        None, description="Number of users who rated"
    )

    # ── Arrays (alphabetical) ─────────────────────────────────────────────────
    contextual_ranks: list[ContextualRank] | None = Field(
        None, description="Contextual ranking achievements (e.g., 'Best of 2021')"
    )


class ScoreCalculations(StrictFieldsModel):
    """Aggregated score calculations across platforms"""

    weighted: ScoreOutOfTen | None = Field(
        None,
        description=(
            "Confidence-adjusted score used for ranking. Unset until at least "
            "one provider reports a vote count. See docs/merge_rules.md"
        ),
    )
    mean: ScoreOutOfTen | None = Field(None, description="Arithmetic mean of scores")
    median: ScoreOutOfTen | None = Field(None, description="Median of scores")


# =============================================================================
# ANIME ENTITY MODEL (becomes an Anime Point in the vector database)
# =============================================================================


class Anime(StrictFieldsModel):
    """Core anime data that becomes an Anime Point in the vector database."""

    # =====================================================================
    # SCALAR FIELDS (alphabetical)
    # =====================================================================
    country_of_origin: CountryCode = Field(
        None,
        description="ISO 3166-1 alpha-2 country code (e.g. 'JP', 'CN', 'KR') — from AniList",
    )
    duration_seconds: NonNegativeInt | None = Field(
        None, description="Episode duration in seconds"
    )
    episode_count: NonNegativeInt = Field(default=0, description="Number of episodes")
    id: str | None = Field(None, description="Unique identifier for the anime entry")
    entity_type: EntityType = Field(
        default=EntityType.ANIME,
        description="Entity type for vector search filtering",
    )
    is_nsfw: bool | None = Field(None, description="Not Safe For Work flag from Kitsu")
    month: MonthNumber | None = Field(
        None, description="Premiere month number, 1 for January to 12 for December"
    )
    plot: str | None = Field(
        None,
        description="How the story unfolds beyond the premise, written by the Agent Service or a correction",
    )
    rating: AnimeRating = Field(
        default=AnimeRating.UNKNOWN, description="Content rating (PG-13, R, etc.)"
    )
    season: AnimeSeason | None = Field(
        None, description="Anime season (SPRING, SUMMER, FALL, WINTER)"
    )
    setting: str | None = Field(
        None,
        description="Facts about the world, era, and places, written by the Agent Service or a correction",
    )
    source_material: SourceMaterialType | None = Field(
        None, description="Source material type (manga, light novel, etc.)"
    )
    spoilers: str | None = Field(
        None,
        description="Twists, late developments, and ending prose, written by the Agent Service or a correction",
    )
    status: AnimeStatus = Field(description="Airing status")
    synopsis: str | None = Field(
        None, description="Detailed anime synopsis from external sources"
    )
    title: str = Field(description="Primary anime title")
    title_english: str | None = Field(None, description="English title")
    title_japanese: str | None = Field(None, description="Japanese title")
    type: AnimeType = Field(description="TV, Movie, OVA, etc.")
    year: int | None = Field(None, description="Release year")

    # =====================================================================
    # ARRAY FIELDS (alphabetical)
    # =====================================================================
    atmosphere: list[str] = Field(
        default_factory=list,
        description="Sensory, visual, and pacing feel terms, set by the Agent Service or a correction",
    )
    companies: list[CompanyEntry] = Field(
        default_factory=list,
        description="Studios, producers and licensors, each carrying its roles",
    )
    content_warnings: list[DefinedTermValue] = Field(
        default_factory=list, description="Content warnings"
    )
    demographics: list[DefinedTermValue] = Field(
        default_factory=list, description="Target demographics (Shounen, Seinen, etc.)"
    )
    ending_themes: list[ThemeSong] = Field(
        default_factory=list, description="Ending theme songs"
    )
    external_sources: list[ExternalLink] = Field(
        default_factory=list, description="External links (official site, social media)"
    )
    genres: list[DefinedTermValue] = Field(
        default_factory=list, description="Anime genres"
    )
    mood: list[str] = Field(
        default_factory=list,
        description="Emotional tone feel terms, set by the Agent Service or a correction",
    )
    opening_themes: list[ThemeSong] = Field(
        default_factory=list, description="Opening theme songs"
    )
    partial_sources: list[str] = Field(
        default_factory=list,
        description=(
            "Provider pages covering this anime together with other anime, "
            "each a source of another anime; never fetched for this one"
        ),
    )
    related_anime: dict[AnimeRelationType, list[RelatedAnime]] = Field(
        default_factory=dict,
        description="Related anime grouped by relationship type (SEQUEL, PREQUEL, etc.)",
    )
    related_source_material: dict[
        SourceMaterialRelationType, list[RelatedSourceMaterial]
    ] = Field(
        default_factory=dict,
        description="Original source work relations (manga, light novel, visual novel, game, etc.)",
    )
    sources: list[str] = Field(description="Source URLs from various providers")
    streaming_sources: list[StreamingEntry] = Field(
        default_factory=list, description="Streaming platform information"
    )
    synonyms: list[str] = Field(default_factory=list, description="Alternative titles")
    tags: list[DefinedTermValue] = Field(
        default_factory=list,
        description="Descriptive tags (cast traits, settings, technical notes)",
    )
    themes: list[ThemeEntry] = Field(
        default_factory=list, description="Thematic elements with descriptions"
    )
    trailers: list[TrailerEntry] = Field(
        default_factory=list, description="Trailer information"
    )

    # =====================================================================
    # OBJECT/DICT FIELDS (alphabetical)
    # =====================================================================
    aired_dates: AiredDates | None = Field(None, description="Detailed airing dates")
    broadcast: Broadcast | None = Field(
        None, description="Recurring broadcast schedule and premiere dates"
    )
    hiatus: AnimeHiatus | None = Field(
        None, description="Current hiatus snapshot from AnimeSchedule"
    )
    images: AnimeImages = Field(
        default_factory=AnimeImages,
        description="Images organized by type (covers, posters, banners)",
    )
    score: ScoreCalculations | None = Field(
        None, description="Aggregated score calculations from all platforms"
    )
    production_staff: ProductionStaff | None = Field(
        None, description="Production staff organized by role"
    )
    statistics: dict[str, Statistics] = Field(
        default_factory=dict,
        description="Standardized statistics from different platforms (mal, anilist, kitsu, animeschedule)",
    )
    titles: dict[LanguageCode, str] = Field(
        default_factory=dict,
        description="Official titles in other languages keyed by BCP 47 language code (e.g. 'de', 'ko', 'zh-Hant')",
    )


# =============================================================================
# CHARACTER ENTITY MODEL (becomes an Character Point in the vector database)
# =============================================================================


class Character(StrictFieldsModel):
    """Character data that becomes a Character Point in the vector database."""

    # =====================================================================
    # SCALAR FIELDS (alphabetical)
    # =====================================================================
    description: str | None = Field(None, description="Character description/biography")
    favorites: NonNegativeInt | None = Field(
        None, description="Number of users who favorited this character"
    )
    id: str | None = Field(None, description="Unique UUID for the character")
    entity_type: EntityType = Field(
        default=EntityType.CHARACTER,
        description="Entity type for vector search filtering",
    )
    name: str = Field(description="Character name")
    name_native: str | None = Field(
        None, description="Native language name (Japanese/Kanji)"
    )
    roles: list[CharacterRole] = Field(
        default_factory=list,
        description="All roles this character has played across anime (Main, Supporting, etc.)",
    )
    spoilers: str | None = Field(
        None,
        description="Spoiler prose about later developments, written by the Agent Service or a correction",
    )

    # =====================================================================
    # ARRAY FIELDS (alphabetical)
    # =====================================================================
    anime_ids: list[str] = Field(
        default_factory=list,
        description="UUIDs of anime this character appears in",
    )
    animeography: list[Ography] = Field(
        default_factory=list,
        description="Anime appearances with role context (from MAL character page)",
    )
    traits: list[DefinedTermValue] = Field(
        default_factory=list,
        description="Character traits/tags (e.g., 'Ninja', 'Pirates', 'Superpowers')",
    )
    images: list[str] = Field(default_factory=list, description="Character image URLs")
    mangaography: list[Ography] = Field(
        default_factory=list,
        description="Manga appearances with role context (from MAL character page)",
    )
    name_variations: list[str] = Field(
        default_factory=list, description="All name spellings and variations"
    )
    nicknames: list[str] = Field(
        default_factory=list, description="Character nicknames"
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Character profile URLs from different platforms",
    )
    voice_actors: list[VoiceActor] = Field(
        default_factory=list, description="Voice actor information"
    )

    # =====================================================================
    # OBJECT/DICT FIELDS (alphabetical)
    # =====================================================================
    attributes: dict[str, str] = Field(
        default_factory=dict,
        description="Biographical attributes scraped from character page (keys vary by series)",
    )
    spoiler_attributes: dict[str, str] = Field(
        default_factory=dict,
        description="Structured spoiler attribute facts keyed by field name (such as bounty or true form)",
    )


# =============================================================================
# EPISODE ENTITY MODEL (becomes an Episode Point in the vector database)
# =============================================================================


class Episode(StrictFieldsModel):
    """Episode data that becomes an Episode Point in the vector database."""

    # =====================================================================
    # SCALAR FIELDS (alphabetical)
    # =====================================================================
    aired_at: datetime | None = Field(
        None, description="Episode air date with timezone"
    )
    anime_id: str | None = Field(None, description="UUID of the parent anime")
    duration_seconds: NonNegativeInt | None = Field(
        None, description="Episode duration in seconds"
    )
    episode_number: NonNegativeInt = Field(description="Episode number")
    id: str | None = Field(
        None, description="Deterministic ID (hash of anime_id + episode_number)"
    )
    entity_type: EntityType = Field(
        default=EntityType.EPISODE,
        description="Entity type for vector search filtering",
    )
    is_filler: bool = Field(default=False, description="Whether episode is filler")
    is_recap: bool = Field(default=False, description="Whether episode is recap")
    score: Annotated[FiniteFloat, Field(ge=0)] | None = Field(
        None, description="Episode rating score"
    )
    season_number: PositiveInt | None = Field(None, description="Season number")
    spoilers: str | None = Field(
        None,
        description="Episode ending and twist prose, written by the Agent Service or a correction",
    )
    synopsis: str | None = Field(None, description="Episode synopsis/description")
    title: str = Field(description="Primary episode title")
    title_japanese: str | None = Field(None, description="Japanese episode title")
    title_romaji: str | None = Field(None, description="Romanized episode title")
    titles: dict[LanguageCode, str] = Field(
        default_factory=dict,
        description="Additional titles keyed by BCP 47 language code (e.g. 'de', 'fr')",
    )

    # =====================================================================
    # ARRAY FIELDS (alphabetical)
    # =====================================================================
    characters: list[EpisodeCharacter] = Field(
        default_factory=list,
        description="Characters appearing in this episode (community-contributed via MAL)",
    )
    images: list[str] = Field(default_factory=list, description="Episode image URLs")
    sources: list[str] = Field(
        default_factory=list,
        description="Episode page URLs from different platforms",
    )
    staff: list[EpisodeStaff] = Field(
        default_factory=list,
        description="Staff credits for this episode (community-contributed via MAL)",
    )

    # =====================================================================
    # OBJECT/DICT FIELDS (alphabetical)
    # =====================================================================
    streaming: dict[str, str] = Field(
        default_factory=dict, description="Streaming platforms and URLs {platform: url}"
    )


# =============================================================================
# AGGREGATE MODEL (container for data ingestion)
# =============================================================================


class AnimeRecord(StrictFieldsModel):
    """Aggregate container for data ingestion that groups anime with its characters and episodes."""

    anime: Anime = Field(description="Core anime data")
    characters: list[Character] = Field(
        default_factory=list,
        description="Character information with multi-source support",
    )
    episodes: list[Episode] = Field(
        default_factory=list,
        description="Detailed episode information with multi-source integration",
    )
