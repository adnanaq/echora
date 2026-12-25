"""Standard language and country codes for the canonical model's fields.

Every language field of the canonical model holds a BCP 47 language tag in
canonical form, and every country field an assigned ISO 3166-1 alpha-2 code, so
one convention holds from the mappers to the database.
"""

import logging
from functools import cache
from importlib.resources import as_file, files
from typing import Annotated
from xml.etree import ElementTree

import langcodes
from langcodes.registry_parser import parse_registry
from pydantic import BeforeValidator

logger = logging.getLogger(__name__)

# BCP 47's tag for a language that cannot be determined.
UNDETERMINED_LANGUAGE = "und"


@cache
def _read_country_codes() -> frozenset[str]:
    """Read the two-letter codes ISO 3166-1 assigns to countries.

    A code counts as a country when it meets every rule below.

    - The IANA subtag registry that ships with ``langcodes`` lists it as a
      two-letter region it neither deprecates (the former ``YU``) nor reserves
      for private use (``AA``, ``ZZ`` and the ``XA`` to ``XZ`` range).
    - Unicode's CLDR, which ships with ``langcodes[data]``, gives it an ISO 3166
      numeric code. The codes ISO only reserves, such as ``AC`` (Ascension
      Island), ``IC`` (Canary Islands) and ``UN`` (United Nations), have none.
    - CLDR does not mark it as a grouping of countries, as it does ``EU``.

    Returns:
        The upper-case country codes.
    """
    supplemental_data = files("language_data") / "data" / "supplementalData.xml"
    with as_file(supplemental_data) as supplemental_path:
        # Trusted data shipped with an installed package, not outside input
        cldr_tree = ElementTree.parse(supplemental_path)  # noqa: S314
    numeric_codes = {
        territory.get("type")
        for territory in cldr_tree.iter("territoryCodes")
        if territory.get("numeric")
    }
    grouping_codes = {
        territory_group.get("type")
        for territory_group in cldr_tree.iter("group")
        if territory_group.get("grouping") == "true"
    }
    return frozenset(
        record["Subtag"]
        for record in parse_registry()
        if record.get("Type") == "region"
        and len(record["Subtag"]) == 2
        and record["Subtag"].isalpha()
        and "Deprecated" not in record
        and record["Description"] != ["Private use"]
        and record["Subtag"] in numeric_codes
        and record["Subtag"] not in grouping_codes
    )


def _drop_extended_language(tag: str) -> str:
    """Put a tag that carries an extended language subtag into canonical form.

    RFC 5646 section 4.5 says the canonical form contains no extended language
    subtags, so the extended subtag replaces its prefix: ``zh-nan`` becomes
    ``nan``. ``langcodes`` does this for some tags (``zh-yue``) but not all.

    Args:
        tag: A tag ``langcodes`` has already standardized.

    Returns:
        The tag without its extended language subtag.
    """
    language = langcodes.Language.get(tag)
    if not language.extlangs:
        return tag
    canonical = langcodes.Language.make(
        **{**language.to_dict(), "language": language.extlangs[0], "extlangs": None}
    )
    return langcodes.standardize_tag(canonical.to_tag(), macro=True)


def standardize_language_code(value: object) -> object:
    """Turn a provider's language tag or English language name into a canonical BCP 47 tag.

    - A valid tag is put in canonical form: ``ja_jp`` becomes ``ja-JP``,
      ``jpn`` becomes ``ja``, the macrolanguage member ``cmn`` becomes ``zh``
      and the extended form ``zh-nan`` becomes ``nan``.
    - An English language name becomes its tag: ``Japanese`` becomes ``ja``.
    - A word that is neither becomes ``und`` and logs a warning, so new provider
      words show up instead of being stored unchecked.

    A value that is not a string is returned unchanged, so the field's own type
    check reports it.

    Args:
        value: The language as the provider wrote it.

    Returns:
        The canonical tag, or ``value`` when it is not a string.

    >>> standardize_language_code("ja_jp")
    'ja-JP'
    >>> standardize_language_code("Japanese")
    'ja'
    >>> standardize_language_code("zh-nan")
    'nan'
    >>> standardize_language_code("jp")
    'und'
    """
    if not isinstance(value, str):
        return value
    language_text = value.strip()
    tag_text = language_text.replace("_", "-")
    if tag_text and langcodes.tag_is_valid(tag_text):
        return _drop_extended_language(langcodes.standardize_tag(tag_text, macro=True))
    if language_text:
        try:
            found_language = langcodes.find(language_text)
        except LookupError:
            pass
        else:
            return _drop_extended_language(
                langcodes.standardize_tag(str(found_language), macro=True)
            )
    logger.warning(f"No language code matches {value!r}; using {UNDETERMINED_LANGUAGE}")
    return UNDETERMINED_LANGUAGE


def standardize_country_code(value: object) -> object:
    """Turn a provider's country code into an assigned upper-case ISO 3166-1 alpha-2 code.

    - An assigned two-letter code is upper-cased: ``jp`` becomes ``JP``.
    - A code Unicode's CLDR aliases to another becomes that code: ``UK``
      becomes ``GB`` and the former ``BU`` becomes ``MM``.
    - Any other text becomes None and logs a warning, since an unknown country
      is no country at all. That includes private-use codes such as ``ZZ`` and
      codes that name no country, such as ``EU`` and ``UN``.

    A value that is not a string is returned unchanged, so the field's own type
    check reports it.

    Args:
        value: The country code as the provider wrote it.

    Returns:
        The standard code, None for an unknown code, or ``value`` when it is not a string.

    >>> standardize_country_code("jp")
    'JP'
    >>> standardize_country_code("UK")
    'GB'
    >>> standardize_country_code("ZZ") is None
    True
    """
    if not isinstance(value, str):
        return value
    country_text = value.strip().upper()
    if not country_text:
        return None
    if len(country_text) == 2 and country_text.isalpha():
        territory = langcodes.Language.get(f"und-{country_text}").territory
        if territory in _read_country_codes():
            return territory
    logger.warning(f"{value!r} is not an ISO 3166-1 alpha-2 country code; dropping it")
    return None


def find_country_language(country_code: str) -> str | None:
    """Find the main language of a country, as Unicode's CLDR likely-subtags data gives it.

    - The script is kept only when it is not the language's usual one: Taiwan
      gives ``zh-Hant``, while Malaysia gives ``ms``.
    - A text that is no assigned country, or a country with no main language
      (Antarctica), gives None.

    Args:
        country_code: A two-letter country code in any case, such as ``tw``.

    Returns:
        The canonical BCP 47 tag of the country's main language, or None.

    >>> find_country_language("tw")
    'zh-Hant'
    >>> find_country_language("MY")
    'ms'
    >>> find_country_language("ja") is None
    True
    """
    country = country_code.strip().upper()
    if country not in _read_country_codes():
        return None
    likely = langcodes.Language.get(f"und-{country}").maximize()
    if likely.language in {None, UNDETERMINED_LANGUAGE}:
        return None
    usual_script = langcodes.Language.get(likely.language).maximize().script
    script = None if likely.script == usual_script else likely.script
    return langcodes.Language.make(language=likely.language, script=script).to_tag()


def find_romanized_country_language(country_code: str) -> str | None:
    """Find the tag for a country's main language written in Latin letters.

    A romanized title is tagged with the language and the ``Latn`` script, as
    AniDB's ``x-zht`` becomes ``zh-Latn``.

    - China gives ``zh-Latn`` and Korea gives ``ko-Latn``.
    - A country whose main language is already written in Latin letters gives
      None, since its titles cannot be romanizations: Argentina, Switzerland.
    - A text that is no assigned country gives None.

    Args:
        country_code: A two-letter country code in any case, such as ``cn``.

    Returns:
        The canonical tag of the romanized language, or None.

    >>> find_romanized_country_language("cn")
    'zh-Latn'
    >>> find_romanized_country_language("ar") is None
    True
    """
    country_language = find_country_language(country_code)
    if country_language is None:
        return None
    language = langcodes.Language.get(country_language)
    if language.maximize().script == "Latn":
        return None
    return langcodes.Language.make(language=language.language, script="Latn").to_tag()


def standardize_flag_language(value: object) -> object:
    """Turn a provider's flag code into the canonical BCP 47 tag of its language.

    Some providers label a language with the flag of a country, such as ``tw``
    for Traditional Chinese or ``kr`` for Korean. A code naming an assigned
    country becomes that country's main language. Any other code goes through
    ``standardize_language_code``, so a provider that also uses language codes
    no country has (``ja``, ``en``, ``ko``) keeps them.

    Use it only for a provider whose codes are flags, since a few codes are both
    a country and a language: ``my`` is Malaysia here, not Burmese.

    Args:
        value: The flag code as the provider wrote it.

    Returns:
        The canonical tag, or ``value`` when it is not a string.

    >>> standardize_flag_language("tw")
    'zh-Hant'
    >>> standardize_flag_language("ja")
    'ja'
    """
    if isinstance(value, str) and (language := find_country_language(value)):
        return language
    return standardize_language_code(value)


LanguageCode = Annotated[str, BeforeValidator(standardize_language_code)]
# Optional by itself, since an unknown code becomes None
CountryCode = Annotated[str | None, BeforeValidator(standardize_country_code)]
