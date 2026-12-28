"""Decide when two differently-written words are the same word, and which spelling to keep.

Providers write one word several ways: in another case or with other punctuation
(``Sci-Fi``, ``sci fi``), with or without a space (``Super Power``,
``Superpower``), and in the plural (``Robot``, ``Robots``). ``build_word_key`` folds
all of these into one key: it folds case and punctuation, shortens every part to
its singular form with ``inflect``, and ignores spaces.

A key identifies a word and is never shown. ``inflect`` also takes the ``s`` off some
words that are already singular, so ``Virus`` has the key ``viru``. ``Viruses`` has the
same key, because each part is shortened until ``inflect`` changes nothing more.

Measured on the 2,827 genres, themes, demographics and tags the seven providers
use, the rule joins every group that is one word and keeps apart the words that
only look alike (``Hero``/``Heroine``, ``World War I``/``World War II``,
``omiai``/``omimai``). Ignoring spaces wrongly joins one pair, AniList's adult
``Watersports`` and aniSearch's ``Water Sports``, which ``merge_categories``
keeps apart with ``build_spaced_word_key``.

A rule cannot know that an abbreviation and its expansion are one word, or two
romanizations of one Japanese word. Those pairs are listed in ``_KEYS_JOINED_BY_HAND``, each
checked by hand.

There is deliberately no list of genres or themes here. Which field a word
belongs in is decided by what the providers called it, not by a vocabulary we
maintain. See ``merge_categories``.
"""

from __future__ import annotations

from functools import cache

import inflect
from enrichment.utils.text_utils import fold_for_comparison

# One word written in a way no rule joins, as build_word_key forms it before this list.
# Each key maps to the key of the other spelling.
_KEYS_JOINED_BY_HAND: dict[str, str] = {
    # abbreviation and expansion
    "sciencefiction": "scifi",
    # two romanizations of one Japanese word
    "kaijuu": "kaiju",
    "shougi": "shogi",
    # British and American spelling
    "modelling": "modeling",
    # the same themes, with and without the trailing Q
    "lgbtqtheme": "lgbttheme",
    # different ending, same idea
    "anthropomorphism": "anthropomorphic",
}

# Rank added to an all-lowercase spelling. Larger than any provider's position, so a
# lowercase spelling, such as everything AniDB writes, ranks below every capitalized one.
# The PostgreSQL Service keeps a word's label from the lowest rank it has seen.
LOWERCASE_RANK_PENALTY = 100

_inflect_engine = inflect.engine()

# Plural pronouns, from inflect's own table. inflect gives "us" the singular "me" and
# "them" the singular "it", which would join the words "Us" and "Me" or "Them" and "It".
_PLURAL_PRONOUNS = frozenset(inflect.si_pron["nom"]) | frozenset(inflect.si_pron["acc"])


def _find_singular_form(word_part: str) -> str:
    """Find the form of one part of a word that its singular and plural share.

    ``inflect`` shortens ``viruses`` to ``virus``, and ``virus`` itself to ``viru``.
    Repeating the step until nothing changes gives both the same form. A form already
    seen ends the search, so no ``inflect`` rule can make it run forever.

    Args:
        word_part: One folded part of a word, such as ``robots``.

    Returns:
        The shared form, or ``word_part`` when ``inflect`` finds nothing to shorten.
    """
    singular_form = word_part
    seen_forms = {word_part}
    while singular_form not in _PLURAL_PRONOUNS:
        shorter_form = _inflect_engine.singular_noun(singular_form)
        if not shorter_form or shorter_form in seen_forms:
            break
        seen_forms.add(shorter_form)
        singular_form = shorter_form
    return singular_form


@cache
def build_spaced_word_key(provider_word: str) -> str:
    """Build the key of a word with its spaces kept.

    Two words whose keys match only once spaces are ignored, such as ``water sport``
    and ``watersport``, have different spaced keys.

    Args:
        provider_word: A genre, theme, demographic, tag, content warning or trait
            as a provider wrote it.

    Returns:
        The folded, singular parts of the word joined by single spaces.

    >>> build_spaced_word_key("Water Sports")
    'water sport'
    """
    return " ".join(
        _find_singular_form(word_part)
        for word_part in fold_for_comparison(provider_word).split()
    )


@cache
def build_word_key(provider_word: str) -> str:
    """Build the key every spelling of this word shares.

    Args:
        provider_word: A genre, theme, demographic, tag, content warning or trait
            as a provider wrote it.

    Returns:
        A key for grouping. Two values that mean the same word share it.

    >>> build_word_key("Super Powers")
    'superpower'
    >>> build_word_key("Science-Fiction") == build_word_key("Sci-Fi")
    True
    """
    folded_key = build_spaced_word_key(provider_word).replace(" ", "")
    return _KEYS_JOINED_BY_HAND.get(folded_key, folded_key)


def rank_spelling(spelling: str, provider_position: int) -> int:
    """Rank one provider's spelling of a word, the lowest rank being the best.

    - The more trusted the provider, the lower the rank.
    - An all-lowercase spelling ranks below every capitalized one.

    Args:
        spelling: The word as the provider wrote it.
        provider_position: The provider's position in the merge's priority order,
            counted from 0.

    Returns:
        The spelling's rank, at least 1.

    >>> rank_spelling("Super Power", 0)
    1
    >>> rank_spelling("super power", 2)
    103
    """
    lowercase_penalty = LOWERCASE_RANK_PENALTY if spelling == spelling.lower() else 0
    return provider_position + 1 + lowercase_penalty
