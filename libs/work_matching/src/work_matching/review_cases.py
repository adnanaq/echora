"""Model review cases that the matching rules leave to a person, along with their answers.

Every entry group the rules cannot place (``entry_group``) and every linked
page they cannot add on their own becomes a review case: one JSON line in the
review file. A person, or later the review agent, writes the answer into the
line, and the next run hands it back to the caller, who applies it. The rules:

- One case per entry group: all the group's pages are placed together, because
  telling which works the group holds needs all its pages at once, and because
  an answer's ``work 2`` then names the same work on every page. Every group of
  two or more entries is a case, since a shared title never proves one work.
- Case name: a case is named by its kind and its sorted page keys, never by an
  entry's position, so the same case in a later seed release or discovery run
  meets its kept answer. A single entry's case (``doubled provider``) names its
  doubled pages and its reference page. A group's case (``split work``) names
  every page of its entries, since its answer places every page.
- Changed pages: a case whose pages changed, or whose doubled pages moved to
  another entry, gets a new name, so it is asked again. The answer of the case
  it replaces comes with it (``previous_answers``), and keeps placing the pages
  that answer placed while the case has the same entries.
- Answers: an entry group's answer places pages with the words in
  ``page_placement`` (``work 1``, ``work 2`` and so on, ``other work``, ``, main`` and
  ``, part``); a linked page's answer uses the words in ``linked_page_check``
  (``add``, ``add as part``, either with ``to <reference page>``, and
  ``skip``). Any other answer leaves the case open.
- Linked-page case name: the linked page and the sorted reference pages of
  the entries linking it, so a page linked from a new entry is asked again.
- Suggested answer: an entry group's case carries the places its links point
  to, and a linked-page case may carry ``add as part``, so a person starts from
  them rather than from nothing.
- Kept answers: an answer whose case no longer comes up is kept as written,
  never applied, and reported.
- Settled: a case is settled by its own accepted answer, or by a previous
  answer that still applies and saw every page. An unsettled case's entries
  are not final, so they are held back from becoming works
  (``find_held_back_entries``), and so are the other entries of a group that
  may be one work with one of them (``hold_back_entry_groups``).
- Rewrite: the file is rewritten whole on each run, because people edit lines in
  place; only each line's case name and answer are read back.

Real lines of the review file are shown in the README, under "Lines of the
review file".
"""

import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from work_matching.answer_placement_check import PlacementCheck
from work_matching.entry_group import (
    check_group_answer_placements,
    combine_group_entries,
    list_mal_page_review_reasons,
    suggest_group_page_placements,
)
from work_matching.linked_page_check import (
    check_linked_page_answer,
    suggest_linked_page_answer,
)
from work_matching.models import (
    DoubledProviderDecision,
    LinkedPageAddition,
    LinkedPageAnswerCheck,
    LinkedPageAnswerRule,
    LinkedPageDecision,
    PlacementRule,
    PreviousAnswer,
)
from work_matching.page_details_comparison import MalPageComparison
from work_matching.page_placement import PagePlacement, list_placeable_page_keys
from work_matching.provider_page import ProviderPage, index_pages_by_current_page_key
from work_matching.split_work_check import SplitWorkReviewReason
from work_matching.work_entry import WorkEntry

logger = logging.getLogger(__name__)


class ReviewCaseKind(StrEnum):
    """Define the kinds of review cases, named as their case names begin."""

    DOUBLED_PROVIDER = "doubled provider"
    SPLIT_WORK = "split work"
    LINKED_PAGE = "linked page"

    @property
    def description(self) -> str:
        """Return what a case of this kind asks the reviewer to decide.

        Returns:
            The user-facing description of the review case kind.
        """
        return _DESCRIPTION_BY_CASE_KIND[self]


_DESCRIPTION_BY_CASE_KIND: dict[ReviewCaseKind, str] = {
    ReviewCaseKind.DOUBLED_PROVIDER: (
        "A seed entry contains two or more pages from the same provider. "
        "Assign each page to the work it belongs to."
    ),
    ReviewCaseKind.SPLIT_WORK: (
        "Two or more seed entries may represent parts of the same work. "
        "Assign the pages that belong together to the same work."
    ),
    ReviewCaseKind.LINKED_PAGE: (
        "A seed entry links to a provider page that no entry currently holds. "
        "Decide whether to add the linked page to the entry."
    ),
}


class TargetEntrySuggestion(BaseModel):
    """Hold a seed entry of the case's series offered as the move target for an ``other work`` page."""

    model_config = ConfigDict(frozen=True)

    entry_reference_page: str
    title: str
    # The providers the entry already holds pages of, so the page offers it
    # only for pages of other providers, never doubling one.
    providers: tuple[str, ...]


class ReviewCase(BaseModel):
    """Hold one decision left to a person, including what the rules found and the answer given.

    Fields are written in this order, so ``case_name``, ``answer`` and
    ``suggested_answer`` open each line of the review file and a person finds
    them first.
    """

    model_config = ConfigDict(frozen=True)

    # Its kind and its sorted page keys.
    case_name: str
    # As written in the file; ``accepted_answer`` says whether it is valid.
    answer: JsonValue = None
    # For an entry group's case, the place the links point to for each page
    # they tie to a work; for a linked-page case, ``add as part`` when the page
    # looks like one season of its entry's work.
    suggested_answer: dict[str, str] = {}
    # Names, which stay when the wording changes: for an entry group's case,
    # each decision's outcome followed by its review reasons, then the
    # split-work review reasons, then why the MAL check left pages without a
    # suggestion; for a linked page, the decision's reason.
    reasons: tuple[str, ...]
    # For a split-work case, why its entries are candidates: each shared title
    # and each link that tied them; empty for other cases.
    candidate_evidence: tuple[str, ...] = ()
    # Each entry involved, by its reference page.
    entries: dict[str, WorkEntry]
    # Every doubled-provider decision of the group's combined entry (none when
    # no provider is doubled), or the one decision on a linked page.
    decisions: tuple[DoubledProviderDecision, ...] | tuple[LinkedPageDecision]
    # The entries' fetched pages and the pages searched by them, which hold
    # the links behind the decisions.
    pages: tuple[ProviderPage, ...] = ()
    # Each page key the answer names after ``other work``, mapped to the
    # reference page of the seed entry holding it. ``resolve_named_entries``
    # fills it from the seed before the answer is checked; an unfilled key
    # breaks ``UNKNOWN_NAMED_ENTRY``.
    named_entry_reference_pages: dict[str, str] = {}
    # Seed entries of the same series as the case's entries, offered as the
    # entry a page in ``other work`` moves to; never applied without an answer.
    target_entry_suggestions: tuple[TargetEntrySuggestion, ...] = ()
    # The seed entries outside the case that a page of the case covers too,
    # offered as works the page can be a partial source of
    # (``find_covered_outside_entries``); never applied without an answer.
    # Left out when empty, so cases without one are written as before.
    covered_outside_entries: tuple[TargetEntrySuggestion, ...] = Field(
        default=(), exclude_if=lambda covered_entries: not covered_entries
    )
    # The answer of the answered case this case replaces, when a seed release
    # changed the case's pages (``previous_answers``). Left out when None, so
    # cases without one are written as before.
    previous_answer: PreviousAnswer | None = Field(
        default=None, exclude_if=lambda previous_answer: previous_answer is None
    )

    @classmethod
    def build_entry_group_case(
        cls,
        entries: Sequence[WorkEntry],
        decisions: Sequence[DoubledProviderDecision],
        split_work_review_reasons: Sequence[SplitWorkReviewReason],
        pages: Iterable[ProviderPage],
        *,
        candidate_evidence: Sequence[str] = (),
    ) -> Self:
        """Build the review case for an entry group whose pages the rules could not place.

        Args:
            entries: The group's entries: one entry with doubled providers, or
                two or more entries that may be one split work.
            decisions: Every decision ``decide_doubled_providers`` made for the
                combined entry (``combine_group_entries``).
            split_work_review_reasons: What speaks against the entries being
                one work; empty for a single entry.
            pages: The fetched pages; the details of the group's pages are kept.
            candidate_evidence: Why the entries are candidates, shown to the
                reviewer; empty for a single entry.

        Returns:
            The case. A single entry's case is named by its doubled pages and
            its reference page; a group's case by every page of its entries.
        """
        pages = tuple(pages)
        doubled_page_keys = [
            page_key for decision in decisions for page_key in decision.page_keys
        ]
        group_page_keys = [
            page_key for entry in entries for page_key in entry.addresses_by_page_key
        ]
        return cls(
            case_name=_build_entry_group_case_name(
                entries, doubled_page_keys, group_page_keys
            ),
            suggested_answer=suggest_group_page_placements(entries, decisions, pages),
            reasons=_list_entry_group_reason_names(
                decisions,
                split_work_review_reasons,
                list_mal_page_review_reasons(entries, decisions, pages),
            ),
            candidate_evidence=tuple(candidate_evidence),
            entries={entry.reference_page_key: entry for entry in entries},
            decisions=tuple(decisions),
            pages=_select_page_details(
                pages, frozenset(group_page_keys) | set(doubled_page_keys)
            ),
        )

    @classmethod
    def build_linked_page_case(
        cls, decision: LinkedPageDecision, pages: Iterable[ProviderPage]
    ) -> Self:
        """Build the review case for a linked page the rules could not add on their own.

        Args:
            decision: The decision ``decide_linked_page`` made.
            pages: The fetched pages, including the linked page itself; the
                details of the linked page and of the linking entries' pages
                are kept.

        Returns:
            The case named by the linked page's current key and the linking
            entries' reference pages, with a suggested answer when one applies.
        """
        pages = tuple(pages)
        entries = {
            entry.reference_page_key: entry for entry in decision.linking_entries
        }
        linked_page = next(
            page for page in pages if page.current_key == decision.page_key
        )
        return cls(
            case_name=(
                f"{_build_case_name(ReviewCaseKind.LINKED_PAGE, [decision.page_key])}"
                f" from {' '.join(entries)}"
            ),
            suggested_answer=suggest_linked_page_answer(decision, linked_page),
            reasons=(decision.reason.name,),
            entries=entries,
            decisions=(decision,),
            pages=_select_page_details(
                pages,
                frozenset(
                    {
                        decision.page_key,
                        *(
                            page_key
                            for entry in decision.linking_entries
                            for page_key in entry.addresses_by_page_key
                        ),
                    }
                ),
            ),
        )

    @property
    def kind(self) -> ReviewCaseKind:
        """Return what the case decides, read from its decisions and entries.

        Returns:
            ``LINKED_PAGE`` for a linked page's decision, ``SPLIT_WORK`` for a
            group of two or more entries, ``DOUBLED_PROVIDER`` otherwise.
        """
        if self.linked_page_decision is not None:
            return ReviewCaseKind.LINKED_PAGE
        if len(self.entries) > 1:
            return ReviewCaseKind.SPLIT_WORK
        return ReviewCaseKind.DOUBLED_PROVIDER

    @property
    def entry_page_keys(self) -> frozenset[str]:
        """Return every page key the case's entries list.

        Returns:
            The page keys of all the case's entries.
        """
        return frozenset(
            page_key
            for entry in self.entries.values()
            for page_key in entry.addresses_by_page_key
        )

    @property
    def linked_page_decision(self) -> LinkedPageDecision | None:
        """Return the decision of a linked-page case.

        Returns:
            The case's one linked-page decision, or None for an entry group case.
        """
        return next(
            (
                decision
                for decision in self.decisions
                if isinstance(decision, LinkedPageDecision)
            ),
            None,
        )

    @property
    def placeable_page_keys(self) -> tuple[str, ...]:
        """Return the keys of the pages an answer to an entry group case places.

        The review page offers a place for each, and suggestions name pages by
        the same keys. Doubled pages are named by their current key, as the
        decisions name them.

        Returns:
            The doubled pages first, then the entries' other pages, as
            ``list_placeable_page_keys`` orders them.
        """
        return list_placeable_page_keys(
            combine_group_entries(list(self.entries.values())),
            self.doubled_provider_decisions,
        )

    @property
    def doubled_provider_decisions(self) -> tuple[DoubledProviderDecision, ...]:
        """Return the doubled-provider decisions of an entry group case.

        Returns:
            The case's doubled-provider decisions; empty for a linked-page case.
        """
        return tuple(
            decision
            for decision in self.decisions
            if isinstance(decision, DoubledProviderDecision)
        )

    @property
    def accepted_answer(
        self,
    ) -> dict[str, PagePlacement] | LinkedPageAddition | str | None:
        """Return the case's answer read for the caller, when the answer is valid.

        Returns:
            The answer, read by the case's kind:

            Each item reads ``<case kind>: <what a valid answer comes back as>``.

            - Entry group: each placed page's ``PagePlacement``.
            - Linked page: the ``LinkedPageAddition``, or ``skip``.

            None when the case is open or the answer is not valid.
        """
        answer_check = self._check_answer(self.answer)
        if isinstance(answer_check, LinkedPageAnswerCheck):
            return answer_check.accepted_answer
        return answer_check.placements if answer_check.is_valid else None

    @property
    def is_settled(self) -> bool:
        """Report whether an answer settles the case.

        Each item gives the rule, then the reason for it.

        - The case's own accepted answer settles it. A page the release adds
          without renaming the case, such as a page that is not doubled in a
          doubled-provider case, needs no placement and stays where the seed
          lists it, so the answer still holds.
        - A previous answer settles it while the answer still applies and the
          release added no page. The case was renamed because its pages
          changed, so an added page waits for a person to answer again.

        Returns:
            True when the case's own accepted answer, or a previous answer
            seeing every page, settles the case.
        """
        previous_answer = self.previous_answer
        return self.accepted_answer is not None or (
            previous_answer is not None
            and previous_answer.is_applied
            and not previous_answer.added_page_keys
        )

    def list_broken_answer_rules(
        self, answer: JsonValue
    ) -> tuple[PlacementRule, ...] | tuple[LinkedPageAnswerRule, ...]:
        """List the rules an answer to this case breaks, with the run's own checks.

        The review page checks an answer with this before saving it, so it
        never saves an answer the run would refuse.

        Args:
            answer: The answer as it would be written in the file.

        Returns:
            Each broken rule; empty when the run would accept the answer.
        """
        return self._check_answer(answer).broken_rules

    def _check_answer(
        self, answer: JsonValue
    ) -> PlacementCheck | LinkedPageAnswerCheck:
        """Check an answer with the rules of the case's kind.

        Args:
            answer: The answer as it would be written in the file.

        Returns:
            The linked-page check for a linked-page case; otherwise the group's
            placement check, with the case's resolved named entries.
        """
        if self.linked_page_decision is not None:
            return check_linked_page_answer(answer, self.linked_page_decision)
        return check_group_answer_placements(
            answer,
            list(self.entries.values()),
            self.doubled_provider_decisions,
            {page.key: page.renamed_to for page in self.pages if page.renamed_to},
            named_entry_reference_pages=self.named_entry_reference_pages,
        )


def _build_entry_group_case_name(
    entries: Sequence[WorkEntry],
    doubled_page_keys: Iterable[str],
    group_page_keys: Iterable[str],
) -> str:
    """Build an entry group's case name.

    A single entry's case names its doubled pages and its reference page, since
    its answer places pages relative to that entry. A group's case names every
    page of its entries, since its answer places every page.

    Args:
        entries: The group's entries.
        doubled_page_keys: The group's doubled page keys.
        group_page_keys: Every page key listed across the group's entries.

    Returns:
        The formatted case name.
    """
    if len(entries) == 1:
        return (
            f"{_build_case_name(ReviewCaseKind.DOUBLED_PROVIDER, doubled_page_keys)}"
            f" in {entries[0].reference_page_key}"
        )
    return _build_case_name(ReviewCaseKind.SPLIT_WORK, set(group_page_keys))


def _list_entry_group_reason_names(
    decisions: Iterable[DoubledProviderDecision],
    split_work_review_reasons: Iterable[SplitWorkReviewReason],
    mal_page_review_reasons: Iterable[MalPageComparison],
) -> tuple[str, ...]:
    """List each decision's outcome and review reasons, then the other reasons.

    The split-work reasons come next, then why the MAL check left pages out.

    Args:
        decisions: The doubled-provider decisions for the group.
        split_work_review_reasons: The split-work review reasons.
        mal_page_review_reasons: The MAL page comparison reasons.

    Returns:
        All reason names in order.
    """
    return (
        *(
            name
            for decision in decisions
            for name in (
                decision.outcome.name,
                *(reason.name for reason in decision.review_reasons),
            )
        ),
        *(reason.name for reason in split_work_review_reasons),
        *(comparison.name for comparison in mal_page_review_reasons),
    )


def _build_case_name(case_kind: ReviewCaseKind, page_keys: Iterable[str]) -> str:
    """Build a case name from its kind and its sorted page keys.

    Args:
        case_kind: The case kind, written as the name's prefix.
        page_keys: The page keys to sort into the case name.

    Returns:
        The formatted case name prefix and sorted page keys.
    """
    return f"{case_kind.value}: {' '.join(sorted(page_keys))}"


def _select_page_details(
    pages: Iterable[ProviderPage], page_keys: frozenset[str]
) -> tuple[ProviderPage, ...]:
    """Return the details of these pages and of pages searched by them.

    A page is kept when its key or its current key is one of ``page_keys``, or
    when it was searched by one of them (an AnimeSchedule page searched by MAL
    id), so a reviewer sees every link the decision read. Sorted by current key.

    Args:
        pages: The candidate fetched pages.
        page_keys: The page keys belonging to the review case.

    Returns:
        The matching pages sorted by current page key.
    """
    return tuple(
        page
        for current_page_key, page in sorted(
            index_pages_by_current_page_key(pages).items()
        )
        if {current_page_key, page.key, *page.searched_by} & page_keys
    )


# Every name that can follow an entry group's decisions in its reasons.
_SENTENCE_BY_LATER_REASON_NAME: dict[str, str] = {
    **{reason.name: reason.value for reason in SplitWorkReviewReason},
    **{comparison.name: comparison.value for comparison in MalPageComparison},
}


def index_unsettled_case_names(
    review_cases: Iterable[ReviewCase],
) -> dict[str, list[str]]:
    """Index the names of the unsettled cases by each page their entries list.

    A caller holds back every entry listing one of these pages. Pages are
    matched rather than reference pages, since a case names its entries as
    they stood when it was made, and later corrections can change an
    entry's reference page.

    Args:
        review_cases: The review cases, with their kept and previous answers.

    Returns:
        Each page key an unsettled case's entries list, mapped to the names of
        the unsettled cases listing it, in the cases' order.
    """
    return join_holding_reasons(
        *(
            dict.fromkeys(review_case.entry_page_keys, [review_case.case_name])
            for review_case in review_cases
            if not review_case.is_settled
        )
    )


def join_holding_reasons(
    *reasons_by_page_key: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Join indexes of the reasons holding each page back.

    A reason is an unsettled case's name, or another reason a caller holds
    entries back for, such as a seed conflict.

    Args:
        reasons_by_page_key: Indexes mapping each page to the reasons holding it.

    Returns:
        Each page mapped to every index's reasons for it, in the indexes' order.
    """
    joined_reasons_by_page_key: defaultdict[str, list[str]] = defaultdict(list)
    for index in reasons_by_page_key:
        for page_key, reasons in index.items():
            joined_reasons_by_page_key[page_key].extend(reasons)
    return dict(joined_reasons_by_page_key)


def find_held_back_entries(
    entries: Iterable[WorkEntry], reasons_by_page_key: Mapping[str, Sequence[str]]
) -> dict[str, tuple[str, ...]]:
    """Find the entries held back from becoming works, with the reasons holding them.

    Each item gives the rule, then the reason for it.

    - An entry whose own pages hold a page of an unsettled case is held back.
      A work is created from every entry loaded, and the case's answer may
      still merge the entry into another work.
    - An entry listing such a page only as a partial source is not held back.
      The case changes the entry's own pages, not the works the page covers
      too.

    Args:
        entries: The work entries to load.
        reasons_by_page_key: The reasons holding each page back, as
            ``index_unsettled_case_names`` gives them, joined with any other
            reasons a caller holds entries back for (``join_holding_reasons``).

    Returns:
        Each held-back entry's reference page, mapped to the sorted reasons
        holding it, in the entries' order.
    """
    held_back_entries: dict[str, tuple[str, ...]] = {}
    for entry in entries:
        holding_reasons = {
            reason
            for page_key in entry.addresses_by_page_key
            for reason in reasons_by_page_key.get(page_key, ())
        }
        if holding_reasons:
            held_back_entries[entry.reference_page_key] = tuple(sorted(holding_reasons))
    return held_back_entries


def hold_back_entry_groups(
    entry_groups: Iterable[Sequence[WorkEntry]],
    reasons_by_page_key: Mapping[str, Sequence[str]],
) -> tuple[list[tuple[str, ...]], dict[str, list[str]]]:
    """Find which groups wait on a held entry, and index the entries waiting with it.

    A group is entries that may be one work, such as split-work candidates.
    A group's entries are placed together, so a group holding a held entry
    waits as a whole: written alone, another entry of the group could become a
    work that the group's answer later merges away.

    Args:
        entry_groups: The groups of entries that may be one work.
        reasons_by_page_key: The reasons holding each page back.

    Returns:
        Each group's sorted waiting reasons, the reasons holding its held
        entries (empty for a group to place), in the groups' order; and each
        page of a waiting group's entry that is not held itself, mapped to
        the group's reasons.
    """
    waiting_reasons_by_group: list[tuple[str, ...]] = []
    waiting_reasons_by_page_key: dict[str, list[str]] = {}
    for entry_group in entry_groups:
        held_back_entries = find_held_back_entries(entry_group, reasons_by_page_key)
        group_reasons = tuple(
            sorted(
                {reason for reasons in held_back_entries.values() for reason in reasons}
            )
        )
        waiting_reasons_by_group.append(group_reasons)
        for entry in entry_group:
            if group_reasons and entry.reference_page_key not in held_back_entries:
                waiting_reasons_by_page_key |= dict.fromkeys(
                    entry.addresses_by_page_key, list(group_reasons)
                )
    return waiting_reasons_by_group, waiting_reasons_by_page_key


def describe_case_reasons(case: ReviewCase) -> tuple[str, ...]:
    """Return the sentence of each of a case's reasons, in the case's order.

    Args:
        case: The review case.

    Returns:
        One sentence per name in ``case.reasons``.
    """
    if case.linked_page_decision is not None:
        decision_sentences = [case.linked_page_decision.reason.value]
    else:
        decision_sentences = [
            sentence
            for decision in case.doubled_provider_decisions
            for sentence in _describe_decision(decision)
        ]
    later_reason_names = case.reasons[len(decision_sentences) :]
    return (
        *decision_sentences,
        *(
            _SENTENCE_BY_LATER_REASON_NAME.get(name, name)
            for name in later_reason_names
        ),
    )


def _describe_decision(decision: DoubledProviderDecision) -> list[str]:
    """Return a doubled-provider decision's outcome and review reasons as sentences.

    Each sentence starts with the decision's provider. A case can hold one
    decision per doubled provider, often with the same reasons, and the
    provider tells the reviewer which pages each sentence is about.

    Args:
        decision: The doubled-provider decision.

    Returns:
        The provider-prefixed outcome and review reason sentences.
    """
    return [
        f"{decision.provider}: {sentence}"
        for sentence in (
            decision.outcome.value,
            *(reason.value for reason in decision.review_reasons),
        )
    ]
