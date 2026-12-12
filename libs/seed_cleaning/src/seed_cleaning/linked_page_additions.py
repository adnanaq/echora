"""Add the pages entries link that no seed entry holds, as seed corrections.

Providers link pages the seed lacks, most often a MAL page linked from an
entry's AniList, Kitsu or AniDB page. Each such linked page is fetched and
checked by the work matching rules (``linked_page_check``). The page joins the
entry linking it when the checks pass or a person's answer accepts it.

Each item gives the rule, then the reason for it.

- Read the links of each entry to check and each entry without a MAL page, as
  the entry group corrections leave the entry. A page moved to another
  entry is read under that entry.
- Leave out an entry whose entry group waits for a review answer. The
  entry's pages are not placed yet, so a link on one of them may belong to
  another work.
- Leave out new entries built from answers. A correction must name a seed entry.
- Keep only links to anime pages of providers whose pages are fetched. Each
  linked page can then be checked live; other providers' pages come from seed
  releases.
- Group the linked pages by the current key their fetch reports. One page can be
  linked under several spellings, such as a Kitsu slug and the Kitsu number.
- Give a linked page not fetched yet, or whose fetch failed, no decision. The
  next run fetches the page again.
- Never follow an added page's own links. Corrections are rebuilt from the
  downloaded seed on every run, so additions never chain.
- Add neither page when answers add two whole pages of one provider to one
  entry. Both pages would make a doubled provider; a warning names the entry.

Searched pages, such as AnimeSchedule's, are found by searching their provider
with an entry's pages, since no seed release lists them. Each one is checked
and added by the same rules as a linked page (``correct_searched_pages``), with
these differences:

- Check every entry, after both passes, as every correction leaves it. A
  split-work answer then never has to place a searched page, and a merged work
  that ends up with two searched pages of one provider goes to review.
- Leave out an entry holding a page of an open doubled-provider or split-work
  case of either pass, for the reason linked pages leave such entries out.
"""

import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from itertools import chain
from operator import itemgetter
from typing import NamedTuple

from enrichment.pipeline.page_requests import FETCHED_PROVIDERS
from seed_cleaning.corrected_entries import (
    build_corrected_entries,
)
from seed_cleaning.models import (
    CorrectedEntry,
    LinkedPageCorrections,
    LinkedPageGroup,
    LinkingSeedEntry,
    PlacementCorrections,
    SeedCorrection,
)
from seed_cleaning.seed_corrections import (
    REVIEW_ANSWER_REASON,
)
from work_matching import (
    FIRST_WORK,
    KnownWorkEntries,
    KnownWorkEntriesFromSeed,
    LinkedPageAddition,
    LinkedPageDecision,
    LinkedPageOutcome,
    LinkedPageReason,
    LinkingEntryDetails,
    ProviderPage,
    ProviderPageStore,
    ReviewCase,
    ReviewFile,
    WorkEntry,
    build_page_address,
    decide_linked_page,
    find_entry_episode_count,
    find_unheld_linked_page_keys,
    find_unheld_searched_page_keys,
    is_mal_page,
    read_page_provider,
)

logger = logging.getLogger(__name__)

# Finds the pages to check for one entry, from the entry's fetched pages and
# the pages searched by them.
type PageKeyFinder = Callable[
    [WorkEntry, Sequence[ProviderPage], KnownWorkEntries], frozenset[str]
]
# Linked pages are kept only for providers whose pages are fetched, so each one
# can be checked live.
_find_fetched_linked_page_keys: PageKeyFinder = partial(
    find_unheld_linked_page_keys, providers=FETCHED_PROVIDERS
)


class _PageAddition(NamedTuple):
    """Hold a linked page to add, the entry it joins, whether as a partial source, and why."""

    # The page's current key and the address the seed spells it with, which
    # can differ from the link's own spelling, such as a Kitsu slug.
    page_key: str
    address: str
    # The reference page of the work entry the page joins, as decided.
    entry_reference_page: str
    is_partial_source: bool
    # The decision's reason by name, or ``review answer``.
    reason: str


def find_entries_without_mal_page(entries: Iterable[WorkEntry]) -> list[WorkEntry]:
    """Return the entries holding no MAL page, in the order given.

    Every page MAL lists is a work of its own. An entry's anime id comes from the entry's MAL
    page first. A missing MAL page therefore matters most for these entries.

    Args:
        entries: The entries to filter, such as every seed entry.

    Returns:
        The entries without a MAL page.
    """
    return [
        entry
        for entry in entries
        if not any(is_mal_page(page_key) for page_key in entry.addresses_by_page_key)
    ]


def list_entries_with_placed_pages(
    entries: Iterable[WorkEntry],
    group_corrections: PlacementCorrections,
    known_work_entries: KnownWorkEntries,
    store: ProviderPageStore,
) -> list[CorrectedEntry]:
    """Return the entries whose links can be read, as the corrections leave them.

    Args:
        entries: The entries whose links to read.
        group_corrections: The corrections and review cases of the entry
            groups.
        known_work_entries: Every seed entry.
        store: The fetched pages.

    Returns:
        Each seed entry once, corrected where the corrections change it: the
        given entries in their order, then the entries pages moved into. An
        entry holding a page of an unanswered entry group case is left out,
        and so are new entries. Pages, not reference pages, tell the case's
        entries, since a second-pass case names an entry by its reference page
        after the first pass, which can differ from its seed entry's.
    """
    unplaced_page_keys = {
        page_key
        for review_case in group_corrections.review_cases
        if review_case.accepted_answer is None
        for case_entry in review_case.entries.values()
        for page_key in case_entry.addresses_by_page_key
    }
    corrected_entries = {
        corrected_entry.seed_entry_reference_page: corrected_entry
        for corrected_entry in build_corrected_entries(
            group_corrections.corrections, known_work_entries, store
        )
        if corrected_entry.seed_entry_reference_page is not None
    }
    placed_entries = {
        entry.reference_page_key: corrected_entries.get(
            entry.reference_page_key, CorrectedEntry(entry.reference_page_key, entry)
        )
        for entry in entries
    } | corrected_entries
    return [
        placed_entry
        for placed_entry in placed_entries.values()
        if placed_entry.entry is None
        or unplaced_page_keys.isdisjoint(placed_entry.entry.addresses_by_page_key)
    ]


def find_linking_seed_entries(
    entries: Iterable[CorrectedEntry],
    store: ProviderPageStore,
    known_work_entries: KnownWorkEntries,
    find_page_keys: PageKeyFinder = _find_fetched_linked_page_keys,
) -> dict[str, tuple[LinkingSeedEntry, ...]]:
    """Return the entries linking each page that no seed entry holds, by page key.

    Args:
        entries: The entries whose links to read, as
            ``list_entries_with_placed_pages`` gives them.
        store: The fetched pages, whose links are read.
        known_work_entries: Every seed entry.
        find_page_keys: Finds an entry's pages to check from the entry's
            fetched and searched pages, either the pages its links name or its
            searched pages.

    Returns:
        Each linked page's key, sorted, mapped to the entries linking it. A
        new entry links nothing, since no seed entry stands for it. A removed
        entry links nothing either, since it has no pages left.
    """
    linking_seed_entries_by_page_key: defaultdict[str, list[LinkingSeedEntry]] = (
        defaultdict(list)
    )
    for corrected_entry in entries:
        if (
            corrected_entry.seed_entry_reference_page is None
            or (entry := corrected_entry.entry) is None
        ):
            continue
        entry_pages = store.get_entry_pages(entry)
        linked_page_keys = find_page_keys(entry, entry_pages, known_work_entries)
        entry_details = LinkingEntryDetails(
            entry, find_entry_episode_count(entry, entry_pages), linked_page_keys
        )
        for page_key in linked_page_keys:
            linking_seed_entries_by_page_key[page_key].append(
                LinkingSeedEntry(
                    corrected_entry.seed_entry_reference_page, entry_details
                )
            )
    return {
        page_key: tuple(linking_seed_entries_by_page_key[page_key])
        for page_key in sorted(linking_seed_entries_by_page_key)
    }


def correct_linked_pages(
    linking_seed_entries_by_page_key: Mapping[str, Sequence[LinkingSeedEntry]],
    store: ProviderPageStore,
    known_work_entries: KnownWorkEntries,
    review_file: ReviewFile,
) -> LinkedPageCorrections:
    """Decide each fetched linked page, and turn additions into corrections.

    Args:
        linking_seed_entries_by_page_key: Each linked page's key mapped to the
            entries linking it, as ``find_linking_seed_entries`` gives them.
        store: The fetched pages, holding the linked pages fetched so far.
        known_work_entries: Every seed entry, to tell a page held under another address.
        review_file: The review file, for the answers kept in it.

    Returns:
        The corrections adding pages, the review cases, and the pages not added.
    """
    linked_page_groups_by_current_key, waiting_page_keys = (
        group_linked_pages_by_current_key(linking_seed_entries_by_page_key, store)
    )
    page_additions: list[_PageAddition] = []
    review_cases: list[ReviewCase] = []
    skipped_page_keys: defaultdict[LinkedPageReason, list[str]] = defaultdict(list)
    for page, linking_seed_entries in linked_page_groups_by_current_key.values():
        decision = decide_linked_page(
            page,
            (
                linking_seed_entry.entry_details
                for linking_seed_entry in linking_seed_entries
            ),
            known_work_entries,
        )
        if decision.outcome is LinkedPageOutcome.SKIP:
            skipped_page_keys[decision.reason].append(decision.page_key)
            continue
        review_case, page_addition = _place_linked_page(
            decision, page, store, review_file
        )
        if review_case is not None:
            review_cases.append(review_case)
        if page_addition is not None:
            page_additions.append(page_addition)
    kept_additions, conflicting_page_keys = _drop_conflicting_additions(page_additions)
    return LinkedPageCorrections(
        corrections=tuple(
            _build_addition_corrections(
                kept_additions, linking_seed_entries_by_page_key
            )
        ),
        review_cases=tuple(review_cases),
        waiting_page_keys=waiting_page_keys,
        not_found_page_keys=tuple(skipped_page_keys[LinkedPageReason.NOT_FOUND]),
        held_page_keys=tuple(
            skipped_page_keys[LinkedPageReason.HELD_UNDER_OTHER_ADDRESS]
        ),
        conflicting_page_keys=conflicting_page_keys,
    )


def correct_searched_pages(
    corrections: Sequence[SeedCorrection],
    entry_group_cases: Sequence[ReviewCase],
    known_work_entries: KnownWorkEntriesFromSeed,
    store: ProviderPageStore,
    review_file: ReviewFile,
) -> LinkedPageCorrections:
    """Decide each searched page on the entries every correction leaves, as a linked page.

    Args:
        corrections: Both passes' corrections, merged.
        entry_group_cases: Both passes' doubled-provider and split-work cases,
            with their kept answers; an entry holding a page of an open one is
            left out.
        known_work_entries: Every seed entry.
        store: The fetched pages, holding the searched pages.
        review_file: The review file, for the answers kept in it.

    Returns:
        The corrections adding searched pages, their review cases, and the
        searched pages not added.
    """
    placed_entries = list_entries_with_placed_pages(
        known_work_entries,
        PlacementCorrections(tuple(corrections), tuple(entry_group_cases)),
        known_work_entries,
        store,
    )
    return correct_linked_pages(
        find_linking_seed_entries(
            placed_entries, store, known_work_entries, find_unheld_searched_page_keys
        ),
        store,
        known_work_entries,
        review_file,
    )


def combine_linked_page_corrections(
    *linked_page_corrections: LinkedPageCorrections,
) -> LinkedPageCorrections:
    """Combine the outcomes of the linked-page and searched-page steps, for the run's report.

    Args:
        *linked_page_corrections: Each step's outcomes, in the order the run
            makes them.

    Returns:
        Every field's items, each step's after the step before it.
    """
    steps = linked_page_corrections
    return LinkedPageCorrections(
        corrections=tuple(chain.from_iterable(step.corrections for step in steps)),
        review_cases=tuple(chain.from_iterable(step.review_cases for step in steps)),
        waiting_page_keys=tuple(
            chain.from_iterable(step.waiting_page_keys for step in steps)
        ),
        not_found_page_keys=tuple(
            chain.from_iterable(step.not_found_page_keys for step in steps)
        ),
        held_page_keys=tuple(
            chain.from_iterable(step.held_page_keys for step in steps)
        ),
        conflicting_page_keys=tuple(
            chain.from_iterable(step.conflicting_page_keys for step in steps)
        ),
    )


def _place_linked_page(
    decision: LinkedPageDecision,
    page: ProviderPage,
    store: ProviderPageStore,
    review_file: ReviewFile,
) -> tuple[ReviewCase | None, _PageAddition | None]:
    """Turn a decision to add or review a linked page into its addition or review case.

    Args:
        decision: A decision with the outcome ``ADD`` or ``REVIEW``.
        page: The linked page's fetched details.
        store: The fetched pages, for the details the review case shows.
        review_file: The review file, for the answer kept for the case.

    Returns:
        The review case with its kept answer, or None for a page the rules add.
        Then the addition, when the rules or an accepted answer add the page.
    """
    page_key = decision.page_key
    # The seed's spelling of the page's current key, not the link's.
    address = build_page_address(page_key) or page.address
    if decision.outcome is LinkedPageOutcome.ADD:
        # Only a page one entry links passes every check, so an added page has
        # exactly one linking entry (``decide_linked_page``).
        [entry] = decision.linking_entries
        reason = decision.reason.name
        return None, _PageAddition(
            page_key,
            address,
            entry.reference_page_key,
            is_partial_source=False,
            reason=reason,
        )
    entry_pages = (
        entry_page
        for entry in decision.linking_entries
        for entry_page in store.get_entry_pages(entry)
    )
    review_case = review_file.attach_kept_answer(
        ReviewCase.build_linked_page_case(decision, [page, *entry_pages])
    )
    addition = review_case.accepted_answer
    if not isinstance(addition, LinkedPageAddition):
        return review_case, None
    return review_case, _PageAddition(
        page_key,
        address,
        addition.entry_reference_page,
        addition.is_partial_source,
        REVIEW_ANSWER_REASON,
    )


def _drop_conflicting_additions(
    page_additions: Sequence[_PageAddition],
) -> tuple[list[_PageAddition], tuple[str, ...]]:
    """Leave out whole pages added two or more per provider to one entry.

    A work holds one page of each provider among its sources, while partial
    sources are never fetched and never conflict. Two whole pages of one
    provider joining one entry would make a doubled provider. The rules never add two such pages, because an entry
    linking two of them sends both to review. Only answers can add two, so
    neither page is added and a warning names the entry.

    Args:
        page_additions: The additions from the rules and the accepted answers.

    Returns:
        The additions kept, and the sorted keys of the pages left out.
    """
    whole_page_counts = Counter(
        (page_addition.entry_reference_page, read_page_provider(page_addition.page_key))
        for page_addition in page_additions
        if not page_addition.is_partial_source
    )
    kept_additions: list[_PageAddition] = []
    conflicting_page_keys: list[str] = []
    for page_addition in page_additions:
        entry_provider = (
            page_addition.entry_reference_page,
            read_page_provider(page_addition.page_key),
        )
        if (
            not page_addition.is_partial_source
            and whole_page_counts[entry_provider] > 1
        ):
            logger.warning(
                f"Not adding {page_addition.page_key}: answers add two or more "
                f"pages of its provider to {page_addition.entry_reference_page}"
            )
            conflicting_page_keys.append(page_addition.page_key)
        else:
            kept_additions.append(page_addition)
    return kept_additions, tuple(sorted(conflicting_page_keys))


def _build_addition_corrections(
    page_additions: Sequence[_PageAddition],
    linking_seed_entries_by_page_key: Mapping[str, Sequence[LinkingSeedEntry]],
) -> list[SeedCorrection]:
    """Turn additions into corrections, each naming the seed entry the page joins.

    Each correction names the seed entry by the seed entry's own reference
    page. The cleaned seed then finds the entry whatever the corrections did to
    the entry's current reference page.

    Args:
        page_additions: The additions kept.
        linking_seed_entries_by_page_key: Each linked page's key mapped to the
            entries linking it, for each entry's seed reference page and pages.

    Returns:
        One correction per addition, in the order given.
    """
    # Keyed by the corrected entry's reference page, which is unique: each page
    # belongs to one seed entry, and the corrections move a page, never copy it.
    linking_seed_entry_by_entry_reference_page = {
        linking_seed_entry.entry_details.entry.reference_page_key: linking_seed_entry
        for linking_seed_entries in linking_seed_entries_by_page_key.values()
        for linking_seed_entry in linking_seed_entries
    }
    corrections: list[SeedCorrection] = []
    for page_addition in page_additions:
        seed_entry_reference_page = linking_seed_entry_by_entry_reference_page[
            page_addition.entry_reference_page
        ].seed_entry_reference_page
        corrections.append(
            SeedCorrection(
                entry_reference_page=seed_entry_reference_page,
                page_key=page_addition.page_key,
                address=page_addition.address,
                # A partial source is no entry's source, so it has no work.
                placement_word=None if page_addition.is_partial_source else FIRST_WORK,
                is_added_page=True,
                partial_entry_reference_pages=(seed_entry_reference_page,)
                if page_addition.is_partial_source
                else (),
                reason=page_addition.reason,
            )
        )
    return corrections


def group_linked_pages_by_current_key(
    linking_seed_entries_by_page_key: Mapping[str, Sequence[LinkingSeedEntry]],
    store: ProviderPageStore,
) -> tuple[dict[str, LinkedPageGroup], tuple[str, ...]]:
    """Group the fetched linked pages by the current key their fetch reports.

    Links spell one page several ways, such as a Kitsu slug and the Kitsu
    number the seed uses. Only the fetched page tells which spellings are one
    page. Grouping applies two rules:

    - The spellings of one page are decided once, with every entry linking any
      of them.
    - Each entry's other linked pages are named by their current key too, so
      two spellings of one page never count as two pages of one provider.

    Args:
        linking_seed_entries_by_page_key: Each linked page's key mapped to the
            entries linking it.
        store: The fetched pages.

    Returns:
        Each current key, sorted, mapped to the page's details (stored at the
        current key when fetched there) and the entries linking it; and the
        sorted keys of linked pages not fetched yet.
    """
    fetched_pages = {
        page_key: page
        for page_key in linking_seed_entries_by_page_key
        if (page := store.get_page(page_key)) is not None
    }
    current_page_key_by_linked_page_key = {
        page_key: page.current_key for page_key, page in fetched_pages.items()
    }
    linking_seed_entries_by_current_key: defaultdict[
        str, dict[str, LinkingSeedEntry]
    ] = defaultdict(dict)
    for page_key, current_page_key in current_page_key_by_linked_page_key.items():
        for linking_seed_entry in linking_seed_entries_by_page_key[page_key]:
            linking_seed_entries_by_current_key[current_page_key].setdefault(
                linking_seed_entry.seed_entry_reference_page,
                rename_linked_pages_to_current_keys(
                    linking_seed_entry, current_page_key_by_linked_page_key
                ),
            )
    linked_page_groups_by_current_key = {
        current_page_key: (
            store.get_page(current_page_key) or fetched_pages[linked_page_key],
            tuple(linking_seed_entries_by_current_key[current_page_key].values()),
        )
        for linked_page_key, current_page_key in sorted(
            current_page_key_by_linked_page_key.items(), key=itemgetter(1)
        )
    }
    waiting_page_keys = tuple(
        sorted(
            page_key
            for page_key in linking_seed_entries_by_page_key
            if page_key not in fetched_pages
        )
    )
    return linked_page_groups_by_current_key, waiting_page_keys


def rename_linked_pages_to_current_keys(
    linking_seed_entry: LinkingSeedEntry,
    current_page_key_by_linked_page_key: Mapping[str, str],
) -> LinkingSeedEntry:
    """Rename a linking entry's other linked pages to their fetched current keys.

    Args:
        linking_seed_entry: An entry linking a page, with the linked pages as
            its links spell them.
        current_page_key_by_linked_page_key: Each fetched linked page's current
            key, by the key its link spells; pages not fetched keep their
            spelling.

    Returns:
        The same linking entry, its linked pages named by current key.
    """
    return replace(
        linking_seed_entry,
        entry_details=replace(
            linking_seed_entry.entry_details,
            linked_page_keys=frozenset(
                current_page_key_by_linked_page_key.get(
                    linked_page_key, linked_page_key
                )
                for linked_page_key in linking_seed_entry.entry_details.linked_page_keys
            ),
        ),
    )
