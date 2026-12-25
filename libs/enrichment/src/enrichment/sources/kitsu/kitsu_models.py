"""Kitsu typed models for anime, character, episode, and related resources.

All models use extra="allow" so unknown API fields are preserved without crashing.
Fields use camelCase to match the Kitsu API attribute names directly.
"""

import logging
import re
from typing import Annotated

from common.models.anime import AnimeRating, ThemeEntry
from common.models.language_codes import (
    UNDETERMINED_LANGUAGE,
    find_romanized_country_language,
    standardize_language_code,
)
from enrichment.sources.base.field_types import (
    PlainText,
    StrippedText,
    strip_text_or_none,
    strip_texts,
)
from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
)

logger = logging.getLogger(__name__)

_PREAMBLE_START = re.compile(r"^[A-Za-z][A-Za-z /]+:\s*")
# A line break in the raw description: HTML <br> or paragraph tags, or a newline.
_LINE_BREAK = re.compile(r"\s*(?:<br\s*/?>|</?p\b[^>]*>|\n)\s*", re.IGNORECASE)
_VALUE_CONTINUATION = re.compile(r"^[\d(]")
# Prose start embedded in a value-continuation chunk: after ")" or a digit, a Capital word
_PROSE_IN_VALUE = re.compile(r"[)\d]\s+([A-Z][a-z])")
# Rating guide wordings for teen content: "13 - Teens 13 or older", "PG-13".
_TEEN_CONTENT_IN_RATING_GUIDE = re.compile(r"13|teen", re.IGNORECASE)
# Rating guide wordings for sexual content: "partial nudity", "Ecchi", "smut".
_SEXUAL_CONTENT_IN_RATING_GUIDE = re.compile(
    r"nudit|ecchi|sex|smut|erotica", re.IGNORECASE
)


def _without_null_texts(values: object) -> object:
    """Leave out null items, and read a null list as an empty one.

    Kitsu sometimes sends ``null`` inside a list of titles or names, or instead
    of the list. Rejecting it would reject the whole record, so enrichment would
    get nothing from Kitsu for that anime.
    """
    if values is None:
        return []
    if isinstance(values, list):
        return [value for value in values if value is not None]
    return values


def _strip_preamble(value: object) -> object:
    """Discard the run-on metadata preamble that precedes the narrative text.

    Kitsu character descriptions sometimes start with a flat key-value block:
        "Name: Luffy Age: 17; 19 Birthdate: May 5, Taurus Height: 172 cm  Luffy is …"

    It runs on the raw description, before HTML is turned into text, because
    line breaks (``<br>``, paragraphs, newlines) separate the preamble from the
    narrative just as double spaces do, and turning HTML into text merges them.

    Complication: some preambles contain internal double-spaces (e.g. after a
    zodiac sign) that create multiple key-value chunks when split. The algorithm
    therefore splits on *all* double-space runs and skips chunks that still look
    like preamble data, collecting only the first non-preamble chunk onward as
    narrative.

    An additional edge case: "Key:  value" (double-space between key and value)
    may place numeric value text and narrative in the same chunk. In that case
    the regex looks for a capitalized prose word following ")" or a digit.

    Returns ``None`` when the description is preamble-only with no narrative,
    and a description without a preamble unchanged.

    >>> _strip_preamble("Age: 17; 19 Birthday: May 5  Luffy is the captain.")
    'Luffy is the captain.'
    >>> _strip_preamble("Age: 17<br><br>Luffy is the <i>captain</i>.")
    'Luffy is the <i>captain</i>.'
    >>> print(_strip_preamble("Debut: Chapter 673; Episode 599"))
    None
    """
    if not isinstance(value, str):
        return value
    text = _LINE_BREAK.sub("  ", value).strip()
    if not _PREAMBLE_START.match(text):
        return value

    parts = re.split(r"  +", text)
    narrative_parts: list[str] = []
    in_narrative = False

    for part in parts:
        part = part.strip()
        if not part:
            continue
        if in_narrative:
            narrative_parts.append(part)
        elif _PREAMBLE_START.match(part):
            continue  # still in preamble key-value block
        elif _VALUE_CONTINUATION.match(part):
            # Value continuation after "Key:  value" split — search for prose start
            m = _PROSE_IN_VALUE.search(part)
            if m:
                narrative_parts.append(part[m.start(1) :])
                in_narrative = True
        else:
            narrative_parts.append(part)
            in_narrative = True

    return " ".join(narrative_parts).strip() or None


# Kitsu locales that mean more than their language: "es_la" is Latin American
# Spanish (not Spanish of Laos), "pt_br" Brazilian Portuguese, and "zh_cn" and
# "zh_tw" the simplified and traditional scripts. Every other locale means its
# language alone, the country only telling where Kitsu's editors found it.
_LOCALE_LANGUAGES: dict[str, str] = {
    "es_la": "es-419",
    "pt_br": "pt-BR",
    "zh_cn": "zh-Hans",
    "zh_tw": "zh-Hant",
}
# Title locales that have a field of their own: English, romaji and Japanese.
_OWN_TITLE_LOCALES = frozenset({"en", "en_us", "en_jp", "ja_jp"})
# Title locales Kitsu misspelled, read as the locale meant. "xh_cn" holds the
# simplified Chinese title of a Chinese series, beside its "en_cn" romanization,
# so it is "zh_cn" and not Xhosa. "kr_ko" holds the title of a Korean series with
# language and country swapped, so it is "ko_kr" and not Kanuri.
_MISSPELLED_TITLE_LOCALES: dict[str, str] = {"xh_cn": "zh_cn", "kr_ko": "ko_kr"}


def _resolve_locale_language(value: object) -> object:
    """Resolve the language code a Kitsu locale stands for.

    - A locale listed above becomes its code: ``es_la`` becomes ``es-419``.
    - Any other locale, written language and country with an underscore,
      becomes its language: ``ja_jp`` becomes ``ja`` and ``ko_kr`` becomes ``ko``.
    - A code written with a hyphen is already resolved and stays the same, so
      validating a voice twice changes nothing.

    The canonical model then puts the code in canonical form.

    Args:
        value: The locale as the Kitsu API sends it, such as ``ja_jp``.

    Returns:
        The language code, None for an empty locale, or ``value`` when it is not
        a string.

    >>> _resolve_locale_language("es_la")
    'es-419'
    >>> _resolve_locale_language("ko_kr")
    'ko'
    >>> _resolve_locale_language("zh-Hans")
    'zh-Hans'
    >>> _resolve_locale_language("") is None
    True
    """
    if not isinstance(value, str):
        return value
    locale = value.strip().lower() if "_" in value else value.strip()
    if locale in _LOCALE_LANGUAGES:
        return _LOCALE_LANGUAGES[locale]
    return locale.partition("_")[0] or None


def _resolve_title_locale_language(locale: str) -> str | None:
    """Resolve the language of one of a Kitsu work's title locales.

    Kitsu writes a title in Latin letters under ``en`` and a country, as it
    writes romaji under ``en_jp``: ``en_cn`` holds romanized Chinese and
    ``en_kr`` romanized Korean. Such a title gets the country's language in the
    ``Latn`` script. A Latin-letter locale for a country whose language already
    uses Latin letters names no romanization, so it gives None.

    Args:
        locale: The title locale, such as ``zh_cn`` or ``en_kr``.

    Returns:
        The canonical language code, or None when the locale names no language
        (``und`` included).
    """
    language, _, country = locale.strip().lower().partition("_")
    if language == "en" and country:
        return find_romanized_country_language(country)
    resolved = _resolve_locale_language(locale)
    language = standardize_language_code(resolved) if resolved else None
    return None if language in {None, UNDETERMINED_LANGUAGE} else str(language)


KitsuLocale = Annotated[str | None, BeforeValidator(_resolve_locale_language)]

TextList = Annotated[
    list[str],
    BeforeValidator(_without_null_texts),
    AfterValidator(strip_texts),
]
CharacterDescription = Annotated[PlainText, BeforeValidator(_strip_preamble)]


class KitsuImage(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    tiny: str | None = None
    small: str | None = None
    medium: str | None = None
    large: str | None = None
    original: str | None = None


class KitsuTitles(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    # Kitsu writes a few locale keys with a hyphen ("en-us"), meaning the same locale
    en: StrippedText = None  # English title
    en_jp: StrippedText = Field(
        None, validation_alias=AliasChoices("en_jp", "en-jp")
    )  # Romanized title
    en_us: StrippedText = Field(
        None, validation_alias=AliasChoices("en_us", "en-us")
    )  # US English title, the only English title of some works
    ja_jp: StrippedText = Field(
        None, validation_alias=AliasChoices("ja_jp", "ja-jp")
    )  # Japanese title

    def list_localized_titles(self) -> list[tuple[str, str]]:
        """List the titles in every other locale, each with its language code.

        A locale that names no language is left out with a warning, so new
        Kitsu locales show up instead of being stored under a wrong code.

        Returns:
            Language code and title pairs, in the order Kitsu sent them.
        """
        localized: list[tuple[str, str]] = []
        for locale, title in (self.model_extra or {}).items():
            text = strip_text_or_none(title)
            # Kitsu writes a few keys with a hyphen ("zh-cn"); they mean the same locale
            normalized = locale.strip().lower().replace("-", "_")
            normalized = _MISSPELLED_TITLE_LOCALES.get(normalized, normalized)
            if not isinstance(text, str) or normalized in _OWN_TITLE_LOCALES:
                continue
            if language := _resolve_title_locale_language(normalized):
                localized.append((language, text))
            else:
                logger.warning(
                    f"Kitsu title locale {locale!r} names no language; leaving out {text!r}"
                )
        return localized


class KitsuAnimeAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    slug: str | None = None
    synopsis: PlainText = None
    canonicalTitle: StrippedText = None
    titles: KitsuTitles = Field(default_factory=KitsuTitles)
    abbreviatedTitles: TextList = Field(default_factory=list)
    # Sent as text, e.g. "78.34" on a 0-100 scale.
    averageRating: Annotated[float | None, BeforeValidator(strip_text_or_none)] = None
    userCount: int | None = None
    favoritesCount: int | None = None
    # Rating histogram, keys "2".."20", counts sent as text. See `scored_by`.
    ratingFrequencies: dict[str, int] = Field(default_factory=dict)
    startDate: str | None = None  # "1999-10-20"
    endDate: str | None = None
    popularityRank: int | None = None
    ratingRank: int | None = None
    ageRating: str | None = None  # "G", "PG", "R"
    ageRatingGuide: str | None = None  # "Children", "Teens 13 or older"
    subtype: str | None = None  # "TV", "movie", "OVA", "ONA", "special", "music"
    status: str | None = None  # "current", "finished", "tba", "unreleased", "upcoming"
    posterImage: KitsuImage | None = None
    coverImage: KitsuImage | None = None
    episodeCount: int | None = None
    episodeLength: int | None = None  # minutes
    youtubeVideoId: str | None = None
    nextRelease: str | None = None  # ISO datetime e.g. "2023-10-08T09:30:00.000+09:00"
    nsfw: bool = False

    @property
    def content_rating(self) -> AnimeRating:
        """Read the age rating from Kitsu's rating code and its free-text guide.

        Kitsu's ``ageRating`` code has no PG-13 or R+ level; editors note
        those in ``ageRatingGuide``, typed by hand in many wordings.

        - The code sets the level (G, PG, R, R18), because it comes from a
          fixed list and the guide is free text.
        - A guide naming teen content ("13", "teen") raises PG to PG-13.
        - A guide naming sexual content ("nudity", "ecchi", "smut") raises R to
          R+, never to Rx: Kitsu codes adult titles R18.
        - Without a code, the guide alone is read the same way. A guide that
          still has no meaning is logged, since the rating is then unknown.

        Returns:
            The canonical rating, or ``UNKNOWN`` when neither field gives one.
        """
        guide = self.ageRatingGuide or ""
        is_teen_content = bool(_TEEN_CONTENT_IN_RATING_GUIDE.search(guide))
        is_sexual_content = bool(_SEXUAL_CONTENT_IN_RATING_GUIDE.search(guide))
        if self.ageRating:
            coded_rating = AnimeRating(self.ageRating)
            if coded_rating is AnimeRating.PG and is_teen_content:
                return AnimeRating.PG13
            if coded_rating is AnimeRating.R and is_sexual_content:
                return AnimeRating.RPLUS
            return coded_rating
        if is_sexual_content:
            return AnimeRating.RPLUS
        if is_teen_content:
            return AnimeRating.PG13
        return AnimeRating(guide) if guide.strip() else AnimeRating.UNKNOWN

    @property
    def scored_by(self) -> int | None:
        """How many users rated this anime.

        Kitsu publishes no vote count. `userCount` counts everyone with the
        anime in their library, which on One Piece is 324,398 against 167,208
        who rated it, and the ratio varies by title, so it cannot stand in.

        The rating histogram is the real count: recomputing the mean from its
        buckets reproduces Kitsu's own `averageRating` to within 0.3%, so these
        are the ratings behind that average. There is no bucket for unrated
        library entries.

        Returns:
            Total ratings, or ``None`` when Kitsu reported no histogram.
        """
        if not self.ratingFrequencies:
            return None
        return sum(self.ratingFrequencies.values())


class KitsuAnime(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    type: str | None = None
    attributes: KitsuAnimeAttributes = Field(default_factory=KitsuAnimeAttributes)
    # Populated by the helper after fetching /genres and /categories endpoints
    genres: list[str] = Field(default_factory=list)
    themes: list[ThemeEntry] = Field(default_factory=list)
    # Populated by the helper after fetching /anime-productions
    companies: list[KitsuProduction] = Field(default_factory=list)
    # Populated by the helper after fetching /mappings
    mappings: list[KitsuMapping] = Field(default_factory=list)


class KitsuProduction(BaseModel):
    """One company's involvement in one anime.

    Kitsu carries the role on the join row rather than on the company, so one
    company can appear twice for the same anime under different roles - it
    files Madhouse as both producer and studio on Death Note.
    """

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    name: str
    role: str | None = None  # "studio", "producer", "licensor"
    company_id: str | None = None  # Kitsu producer id, the only stable handle


class KitsuGenreAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    name: str | None = None
    slug: str | None = None


class KitsuGenre(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuGenreAttributes = Field(default_factory=KitsuGenreAttributes)


class KitsuMappingAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    external_site: str | None = Field(None, alias="externalSite")  # e.g. "anidb"
    external_id: str | None = Field(None, alias="externalId")


class KitsuMapping(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuMappingAttributes = Field(default_factory=KitsuMappingAttributes)


class KitsuCategoryAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    title: str | None = None
    description: str | None = None
    slug: str | None = None


class KitsuCategory(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuCategoryAttributes = Field(default_factory=KitsuCategoryAttributes)


class KitsuCharacterNames(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    en: str | None = None  # English name
    ja_jp: str | None = None  # Japanese name


class KitsuCharacterAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    slug: str | None = None
    name: str | None = None
    names: KitsuCharacterNames = Field(default_factory=KitsuCharacterNames)
    canonicalName: str | None = None
    otherNames: TextList = Field(default_factory=list)
    malId: int | None = None
    description: CharacterDescription = None
    image: KitsuImage | None = None


class KitsuCharacter(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuCharacterAttributes = Field(
        default_factory=KitsuCharacterAttributes
    )


class KitsuMediaCharacterAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    role: str | None = None  # "main", "supporting"


class KitsuMediaCharacter(BaseModel):
    """A mediaCharacters resource: character's appearance in one specific anime."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuMediaCharacterAttributes = Field(
        default_factory=KitsuMediaCharacterAttributes
    )
    character: KitsuCharacter | None = None  # resolved from included[] at parse time
    # Populated by the helper after fetching /voices and /media-characters endpoints
    voices: list[KitsuCharacterVoice] = Field(default_factory=list)
    animeography: list[KitsuAnimeographyEntry] = Field(default_factory=list)


class KitsuPersonAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    name: str | None = None
    description: PlainText = None
    image: KitsuImage | None = None


class KitsuPerson(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str  # used to build source URL: https://kitsu.app/people/{id}
    attributes: KitsuPersonAttributes = Field(default_factory=KitsuPersonAttributes)


class KitsuCharacterVoiceAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    # Kitsu sends "ja_jp", "en", "pt_br", "es_la" and the like; held as a language code
    locale: KitsuLocale = None


class KitsuCharacterVoice(BaseModel):
    """A characterVoices resource: one voice actor for one locale."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuCharacterVoiceAttributes = Field(
        default_factory=KitsuCharacterVoiceAttributes
    )
    person: KitsuPerson | None = None  # resolved from included[] at parse time


class KitsuAnimeographyAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    role: str | None = None  # "main", "supporting"


class KitsuAnimeographyEntry(BaseModel):
    """A mediaCharacters resource: one of a character's appearances across all media."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuAnimeographyAttributes = Field(
        default_factory=KitsuAnimeographyAttributes
    )
    media_type: str | None = None  # "anime" or "manga" — from relationship data.type
    media: KitsuAnime | None = None  # resolved from included[] at parse time


class KitsuEpisodeAttributes(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    canonicalTitle: StrippedText = None
    titles: KitsuTitles = Field(default_factory=KitsuTitles)
    synopsis: PlainText = None
    description: PlainText = None
    number: int | None = None
    seasonNumber: int | None = None
    airdate: str | None = None  # "1999-10-20"
    length: int | None = None  # minutes
    thumbnail: KitsuImage | None = None


class KitsuEpisode(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")

    id: str
    attributes: KitsuEpisodeAttributes = Field(default_factory=KitsuEpisodeAttributes)
