import pytest
from seed_cleaning.cleaning_report import (
    ANSWER_REASON_SENTENCE,
    DEAD_PAGE_REASON_SENTENCE,
    build_entries_to_check_document,
    count_corrected_entries,
    count_corrections,
    describe_correction_reason,
    describe_linked_page_outcomes,
    find_correction_change,
)
from seed_cleaning.models import (
    CorrectedEntry,
    LinkedPageCorrections,
    SeedCorrection,
    SplitWorkCandidates,
)
from seed_cleaning.seed_corrections import DEAD_PAGE_REASON, REVIEW_ANSWER_REASON
from work_matching import DoubledProviderOutcome, LinkedPageReason, WorkEntry


def _entry(title: str, *addresses: str) -> WorkEntry:
    return WorkEntry.read_seed_entry(
        {"title": title, "type": "TV", "sources": list(addresses)}
    )


def test_build_entries_to_check_document_names_entries_by_reference_page() -> None:
    doubled_entry = _entry(
        "Rock Star",
        "https://anilist.co/anime/120516",
        "https://anilist.co/anime/120517",
    )
    candidate_group = SplitWorkCandidates(
        entries=(
            _entry("CUE!", "https://animenewsnetwork.com/encyclopedia/anime.php?id=1"),
            _entry("Cue!", "https://myanimelist.net/anime/43735"),
        ),
        shared_provider=None,
        candidate_evidence=("same title: 'CUE!' and 'Cue!'",),
    )
    document = build_entries_to_check_document(
        "seed-schema-url", [doubled_entry], [candidate_group]
    )
    assert document["seed_schema"] == "seed-schema-url"
    assert document["doubled_provider_entries"] == [
        {
            "reference_page": "anilist:anime:120516",
            "title": "Rock Star",
            "doubled_providers": {
                "anilist": ("anilist:anime:120516", "anilist:anime:120517")
            },
        }
    ]
    [candidates] = document["split_work_candidates"]
    assert candidates["shared_provider"] is None
    assert candidates["candidate_evidence"] == ["same title: 'CUE!' and 'Cue!'"]
    assert candidates["has_shared_tying_link"] is False
    assert candidates["waiting_reasons"] == []


def test_build_entries_to_check_document_lists_waiting_group_with_reasons() -> None:
    waiting_group = SplitWorkCandidates(
        entries=(
            _entry("CUE!", "https://animenewsnetwork.com/encyclopedia/anime.php?id=1"),
            _entry("Cue!", "https://myanimelist.net/anime/43735"),
        ),
        waiting_reasons=(
            "doubled provider: kitsu:anime:1 kitsu:anime:2 in mal:anime:43735",
        ),
    )
    [candidates] = build_entries_to_check_document(None, [], [waiting_group])[
        "split_work_candidates"
    ]
    assert candidates["waiting_reasons"] == [
        "doubled provider: kitsu:anime:1 kitsu:anime:2 in mal:anime:43735"
    ]
    assert [entry["reference_page"] for entry in candidates["entries"]] == [
        "ann:anime:1",
        "mal:anime:43735",
    ]


def _correction(page_key: str, placement_word: str | None, **fields) -> SeedCorrection:
    return SeedCorrection(
        entry_reference_page="mal:anime:1",
        page_key=page_key,
        address=f"https://example.com/{page_key}",
        placement_word=placement_word,
        reason="review answer",
        **fields,
    )


def test_count_corrections_counts_each_change_once() -> None:
    corrections = (
        _correction("kitsu:anime:1", "work 1"),
        _correction("kitsu:anime:2", "dropped", is_dropped_page=True),
        _correction(
            "kitsu:anime:6", "work 1", partial_new_entry_keys=("mal:anime:1 work 2",)
        ),
        _correction("kitsu:anime:3", "work 1", renamed_to="kitsu:anime:2"),
        _correction(
            "kitsu:anime:4", "other work", target_entry_reference_page="mal:anime:9"
        ),
        _correction("kitsu:anime:5", "work 2", new_entry_key="mal:anime:1 work 2"),
        _correction("mal:anime:2", "work 1", is_added_page=True),
        _correction(
            "anidb:anime:2",
            None,
            is_added_page=True,
            partial_entry_reference_pages=("mal:anime:1",),
        ),
        _correction("anilist:anime:9", None, is_dead_page=True),
    )
    assert count_corrections(corrections, ()) == {
        "partial sources added": 1,
        "duplicate pages dropped": 1,
        "old addresses dropped": 1,
        "dead pages dropped": 1,
        "pages moved to a seed entry": 1,
        "pages moved to a new entry": 1,
        "pages added": 1,
        "pages added as partial sources": 1,
        "review cases answered": 0,
        "review cases open": 0,
        "open cases placed by a previous answer": 0,
    }


def test_count_corrected_entries_counts_removed_and_untyped_new_entries() -> None:
    show = WorkEntry.read_seed_entry(
        {"title": "Show", "type": "TV", "sources": ["https://myanimelist.net/anime/1"]}
    )
    untyped_show = show.model_copy(update={"type": "UNKNOWN"})
    assert count_corrected_entries(
        [
            CorrectedEntry("mal:anime:1", None),
            CorrectedEntry(None, untyped_show, "mal:anime:1 work 2"),
            CorrectedEntry(None, show, "mal:anime:1 work 3"),
            CorrectedEntry("mal:anime:2", untyped_show),
        ]
    ) == {
        "entries removed, no page left": 1,
        "new entries with an unknown type": 1,
    }


def test_describe_linked_page_outcomes_counts_then_conflicting_pages_listed() -> None:
    linked_page_corrections = LinkedPageCorrections(
        corrections=(),
        review_cases=(),
        waiting_page_keys=("anidb:anime:1", "anidb:anime:2"),
        not_found_page_keys=("mal:anime:3",),
        held_page_keys=(),
        conflicting_page_keys=("mal:anime:4",),
    )
    assert describe_linked_page_outcomes(linked_page_corrections) == [
        "Linked pages waiting for a fetch: 2",
        "Linked pages not found: 1",
        "Linked pages held under another address: 0",
        "Answer not applied, another page of its provider is added to the same "
        "entry: mal:anime:4",
    ]


@pytest.mark.parametrize(
    ("fields", "change_name"),
    [
        ({}, None),
        ({"is_dropped_page": True}, "duplicate pages dropped"),
        (
            {"partial_entry_reference_pages": ("mal:anime:9",)},
            "partial sources added",
        ),
        ({"renamed_to": "kitsu:anime:2"}, "old addresses dropped"),
        ({"is_dead_page": True}, "dead pages dropped"),
        ({"target_entry_reference_page": "mal:anime:9"}, "pages moved to a seed entry"),
        ({"new_entry_key": "mal:anime:1 work 2"}, "pages moved to a new entry"),
        ({"is_added_page": True}, "pages added"),
        (
            {"is_added_page": True, "partial_entry_reference_pages": ("mal:anime:1",)},
            "pages added as partial sources",
        ),
    ],
)
def test_find_correction_change_names_change_counted(fields, change_name) -> None:
    assert (
        find_correction_change(_correction("kitsu:anime:1", "work 1", **fields))
        == change_name
    )


def _reason_correction(reason: str, *, is_added_page: bool = False) -> SeedCorrection:
    return SeedCorrection(
        entry_reference_page="mal:anime:1",
        page_key="kitsu:anime:1",
        address="https://kitsu.app/anime/1",
        placement_word="work 1",
        is_added_page=is_added_page,
        reason=reason,
    )


def test_describe_correction_reason_answer_says_answer() -> None:
    assert describe_correction_reason(_reason_correction(REVIEW_ANSWER_REASON)) == (
        ANSWER_REASON_SENTENCE
    )


def test_describe_correction_reason_dead_page_says_page_does_not_exist() -> None:
    assert describe_correction_reason(_reason_correction(DEAD_PAGE_REASON)) == (
        DEAD_PAGE_REASON_SENTENCE
    )


def test_describe_correction_reason_kept_page_gives_doubled_provider_outcome() -> None:
    assert describe_correction_reason(_reason_correction("SAME_PAGE")) == (
        DoubledProviderOutcome.SAME_PAGE.value
    )


def test_describe_correction_reason_added_page_gives_linked_page_reason() -> None:
    assert (
        describe_correction_reason(
            _reason_correction("CHECKS_PASSED", is_added_page=True)
        )
        == LinkedPageReason.CHECKS_PASSED.value
    )


def test_describe_correction_reason_unknown_name_shown_as_written() -> None:
    assert describe_correction_reason(_reason_correction("NEWER_RULE")) == "NEWER_RULE"
