"""Prepare the second pass: split-work candidates on the first pass's entries.

The first pass resolves doubled providers and adds linked pages. Split works
are then looked for on the entries as that pass leaves them, so a page the
first pass moved or added is grouped where it now is, and a new entry an answer
made can be a candidate too. The rules:

Each item gives the rule, then the reason for it.

- Entries holding a page of an unsettled first-pass case are left out
  (``find_held_back_entries``). The pages of such entries are not placed
  yet, so grouping them would ask about pages twice at once. These entries
  join the second pass once their case is settled.
- Seed entries sharing their reference page are left out too, and held back
  (``index_seed_conflicts``). Seed cleaning tells entries apart by their
  reference page, so such entries cannot be placed or answered apart.
- A candidate group holding such an entry waits as a whole, and its other
  entries are held back by the reasons holding that entry
  (``work_matching.hold_back_entry_groups``). Written alone, an entry could
  become a work that the group's answer later merges away. The group is
  listed with those reasons in ``entries_to_check.json`` and placed once
  they are gone.
  Groups are found among every entry for this, so a held entry still ties
  the entries it would join.
- Two entries a first-pass answer separated, by moving a page from one into
  the other, are not grouped by their own title match or link
  (``split_work_candidates``). Otherwise every answered split would come back
  as a split-work case asking the same question.
- Links and titles are read from the corrected entries
  (``split_work_links``, ``split_work_candidates``). Corrections are
  rebuilt from the seed every run, so the second pass always sees the first
  pass's latest answers.
"""

from collections import defaultdict
from collections.abc import Iterable

from seed_cleaning.corrected_seed import build_corrected_seed, find_move_destination
from seed_cleaning.models import (
    CorrectedSeed,
    EntryIdentity,
    SeedCorrection,
    SplitWorkPass,
)
from seed_cleaning.seed_corrections import REVIEW_ANSWER_REASON
from seed_cleaning.split_work_candidates import (
    find_split_work_candidates,
)
from seed_cleaning.split_work_links import find_split_work_links
from work_matching import (
    KnownWorkEntriesFromSeed,
    ProviderPageStore,
    ReviewCase,
    WorkEntry,
    find_held_back_entries,
    hold_back_entry_groups,
    index_unsettled_case_names,
    join_holding_reasons,
)


def prepare_split_work_pass(
    first_pass_corrections: Iterable[SeedCorrection],
    first_pass_review_cases: Iterable[ReviewCase],
    known_work_entries: KnownWorkEntriesFromSeed,
    store: ProviderPageStore,
) -> SplitWorkPass:
    """Find the split-work candidates among the entries the first pass leaves.

    Args:
        first_pass_corrections: The first pass's corrections.
        first_pass_review_cases: The first pass's review cases, with their
            kept answers; the entries of each unsettled case are left out.
        known_work_entries: Every seed entry.
        store: The fetched pages, for the corrected entries' links.

    Returns:
        The corrected seed, the entries grouped, the candidate groups to place
        and those set aside to wait, and the pages of the entries waiting for
        another reason than a case of their own.
    """
    first_pass_corrections = list(first_pass_corrections)
    corrected_seed = build_corrected_seed(
        first_pass_corrections, known_work_entries, store
    )
    entries = corrected_seed.known_work_entries
    seed_conflicts = index_seed_conflicts(known_work_entries)
    held_reasons_by_page_key = join_holding_reasons(
        index_unsettled_case_names(first_pass_review_cases), seed_conflicts
    )
    candidate_groups = find_split_work_candidates(
        entries,
        find_split_work_links(entries, store),
        _find_separated_reference_page_pairs(first_pass_corrections, corrected_seed),
    )
    waiting_reasons_by_group, waiting_partners = hold_back_entry_groups(
        (candidate_group.entries for candidate_group in candidate_groups),
        held_reasons_by_page_key,
    )
    held_back_entries = find_held_back_entries(
        entries, join_holding_reasons(held_reasons_by_page_key, waiting_partners)
    )
    return SplitWorkPass(
        corrected_seed,
        KnownWorkEntriesFromSeed.index_work_entries(
            entry
            for entry in entries
            if entry.reference_page_key not in held_back_entries
        ),
        [
            candidate_group
            for candidate_group, waiting_reasons in zip(
                candidate_groups, waiting_reasons_by_group, strict=True
            )
            if not waiting_reasons
        ],
        [
            candidate_group.model_copy(update={"waiting_reasons": waiting_reasons})
            for candidate_group, waiting_reasons in zip(
                candidate_groups, waiting_reasons_by_group, strict=True
            )
            if waiting_reasons
        ],
        join_holding_reasons(seed_conflicts, waiting_partners),
    )


def index_seed_conflicts(
    known_work_entries: KnownWorkEntriesFromSeed,
) -> dict[str, list[str]]:
    """Index the pages of seed entries that share their reference page with another.

    Seed cleaning tells entries apart by their reference page, so such entries
    cannot be placed, answered or written apart. The release contradicts
    itself about which work the pages belong to, so the entries are held back
    until a release lists the pages once.

    Args:
        known_work_entries: Every seed entry.

    Returns:
        Each page of such an entry, mapped to the conflict holding it back.
    """
    entries_by_reference_page: defaultdict[str, list[WorkEntry]] = defaultdict(list)
    for entry in known_work_entries:
        entries_by_reference_page[entry.reference_page_key].append(entry)
    return {
        page_key: [f"seed entries sharing reference page {reference_page}"]
        for reference_page, sharing_entries in entries_by_reference_page.items()
        if len(sharing_entries) > 1
        for entry in sharing_entries
        for page_key in entry.addresses_by_page_key
    }


def index_holding_reasons(
    review_cases: Iterable[ReviewCase], split_work_pass: SplitWorkPass
) -> dict[str, list[str]]:
    """Index the reasons holding each page back, the waiting entries' included.

    Args:
        review_cases: The review cases, with their kept and previous answers.
        split_work_pass: The second pass, for the entries waiting for another
            reason than a case of their own.

    Returns:
        Each page of an unsettled case or of a waiting entry, mapped to the
        names of the cases, or the seed conflict, holding it.
    """
    return join_holding_reasons(
        index_unsettled_case_names(review_cases),
        split_work_pass.waiting_reasons_by_page_key,
    )


def _find_separated_reference_page_pairs(
    first_pass_corrections: Iterable[SeedCorrection], corrected_seed: CorrectedSeed
) -> frozenset[frozenset[str]]:
    """Find each two corrected entries a first-pass answer separated.

    An answer that moves a page out of its seed entry, into a new entry or
    another seed entry, says the page is a different work from the entry it
    leaves.

    Args:
        first_pass_corrections: The first pass's corrections.
        corrected_seed: The entries the first pass leaves, with how
            corrections name them.

    Returns:
        The reference pages of the entry each answered page left and the
        entry it joined, one pair per move.
    """
    reference_page_by_identity = {
        identity: reference_page
        for reference_page, identity in corrected_seed.identity_by_reference_page.items()
    }
    return frozenset(
        frozenset((origin_reference_page, destination_reference_page))
        for correction in first_pass_corrections
        if correction.reason == REVIEW_ANSWER_REASON
        and (destination := find_move_destination(correction))
        and (
            origin_reference_page := reference_page_by_identity.get(
                EntryIdentity(correction.entry_reference_page, None)
            )
        )
        and (destination_reference_page := reference_page_by_identity.get(destination))
        and origin_reference_page != destination_reference_page
    )
