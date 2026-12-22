"""Decide when two differently-written words are the same word, and which spelling to keep.

Providers write one word several ways: in another case or with other punctuation
(``Sci-Fi``, ``sci fi``), with or without a space (``Super Power``,
``Superpower``), and in the plural (``Robot``, ``Robots``). ``word_key`` folds
all of these into one key: it folds case and punctuation, puts every part in
its singular form with ``inflect``, and ignores spaces.

Measured on the 2,827 genres, themes, demographics and tags the seven providers
use, the rule joins every group that is one word and keeps apart the words that
only look alike (``Hero``/``Heroine``, ``World War I``/``World War II``,
``omiai``/``omimai``). Ignoring spaces wrongly joins one pair, AniList's adult
``Watersports`` and aniSearch's ``Water Sports``, which ``merge_categories``
keeps apart with ``spaced_word_key``.

A rule cannot know that an abbreviation and its expansion are one word, or two
romanizations of one Japanese word. Those pairs are listed in ``_SAME``, each
checked by hand.

There is deliberately no list of genres or themes here. Which field a word
belongs in is decided by what the providers called it, not by a vocabulary we
maintain. See ``merge_categories``.
"""

from __future__ import annotations

from functools import cache

import inflect
from enrichment.utils.text_utils import fold_for_comparison

# One word written in a way no rule joins, as word_key forms it before this list.
# Each key maps to the key of the other spelling.
_SAME: dict[str, str] = {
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


def _singular(part: str) -> str:
    """Return the singular form ``inflect`` gives one part of a word, or the part itself.

    Args:
        part: One folded part of a word, such as ``robots``.

    Returns:
        The singular form, or ``part`` when it is not a plural.
    """
    return _inflect_engine.singular_noun(part) or part


@cache
def spaced_word_key(value: str) -> str:
    """Return the key of a word with its spaces kept.

    Two words whose keys match only once spaces are ignored, such as ``water sport``
    and ``watersport``, have different spaced keys.

    Args:
        value: A genre, theme, demographic, tag, content warning or trait as a
            provider wrote it.

    Returns:
        The folded, singular parts of the word joined by single spaces.

    >>> spaced_word_key("Water Sports")
    'water sport'
    """
    return " ".join(_singular(part) for part in fold_for_comparison(value).split())


@cache
def word_key(value: str) -> str:
    """Return the key every spelling of this word shares.

    Args:
        value: A genre, theme, demographic, tag, content warning or trait as a
            provider wrote it.

    Returns:
        A key for grouping. Two values that mean the same word share it.

    >>> word_key("Super Powers")
    'superpower'
    >>> word_key("Science-Fiction") == word_key("Sci-Fi")
    True
    """
    folded = spaced_word_key(value).replace(" ", "")
    return _SAME.get(folded, folded)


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
    penalty = LOWERCASE_RANK_PENALTY if spelling == spelling.lower() else 0
    return provider_position + 1 + penalty
