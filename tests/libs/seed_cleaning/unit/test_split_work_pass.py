import pytest
from seed_cleaning.group_placement import correct_entry_groups
from seed_cleaning.models import EntryGroup, SeedCorrection
from seed_cleaning.seed_corrections import REVIEW_ANSWER_REASON
from seed_cleaning.split_work_pass import (
    index_holding_reasons,
    index_seed_conflicts,
    prepare_split_work_pass,
)
from work_matching import (
    KnownWorkEntriesFromSeed,
    PreviousAnswer,
    ProviderPage,
    ProviderPageStore,
    ReviewFile,
)

MAL = "https://myanimelist.net/anime/1"
KITSU_ONE = "https://kitsu.app/anime/1"
KITSU_TWO = "https://kitsu.app/anime/2"
ANN = "https://animenewsnetwork.com/encyclopedia/anime.php?id=2"


def _seed_entry(title: str, *addresses: str) -> dict:
    return {
        "title": title,
        "type": "TV",
        "sources": list(addresses),
        "animeSeason": {"season": "SPRING", "year": 2020},
    }


@pytest.fixture
def store(tmp_path) -> ProviderPageStore:
    return ProviderPageStore(tmp_path / "provider_pages.jsonl")


def test_prepare_split_work_pass_entry_with_open_first_pass_case_left_out(
    store, tmp_path
) -> None:
    works = KnownWorkEntriesFromSeed(
        [_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO), _seed_entry("Other", ANN)]
    )
    first_pass = correct_entry_groups(
        [EntryGroup((next(iter(works)),))],
        store,
        works,
        ReviewFile(tmp_path / "review.jsonl"),
    )
    split_work_pass = prepare_split_work_pass(
        first_pass.corrections, first_pass.review_cases, works, store
    )
    assert [
        entry.reference_page_key for entry in split_work_pass.known_work_entries
    ] == ["ann:anime:2"]
    assert split_work_pass.candidates == []
    assert split_work_pass.waiting_reasons_by_page_key == {}


def test_prepare_split_work_pass_candidate_partner_of_held_entry_waits(
    store, tmp_path
) -> None:
    works = KnownWorkEntriesFromSeed(
        [_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO), _seed_entry("Show", ANN)]
    )
    first_pass = correct_entry_groups(
        [EntryGroup((next(iter(works)),))],
        store,
        works,
        ReviewFile(tmp_path / "review.jsonl"),
    )
    [doubled_case] = first_pass.review_cases
    split_work_pass = prepare_split_work_pass(
        first_pass.corrections, first_pass.review_cases, works, store
    )
    assert list(split_work_pass.known_work_entries) == []
    assert split_work_pass.candidates == []
    assert split_work_pass.waiting_reasons_by_page_key == {
        "ann:anime:2": [doubled_case.case_name]
    }
    [waiting_group] = split_work_pass.waiting_candidates
    assert [entry.reference_page_key for entry in waiting_group.entries] == [
        "mal:anime:1",
        "ann:anime:2",
    ]
    assert waiting_group.waiting_reasons == (doubled_case.case_name,)


def test_prepare_split_work_pass_entry_of_case_settled_by_previous_answer_grouped(
    store, tmp_path
) -> None:
    works = KnownWorkEntriesFromSeed(
        [_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO), _seed_entry("Show", ANN)]
    )
    first_pass = correct_entry_groups(
        [EntryGroup((next(iter(works)),))],
        store,
        works,
        ReviewFile(tmp_path / "review.jsonl"),
    )
    settled_cases = [
        review_case.model_copy(
            update={
                "previous_answer": PreviousAnswer(
                    case_name="doubled provider: old",
                    answer={"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"},
                    is_applied=True,
                )
            }
        )
        for review_case in first_pass.review_cases
    ]
    split_work_pass = prepare_split_work_pass(
        first_pass.corrections, settled_cases, works, store
    )
    assert [
        entry.reference_page_key for entry in split_work_pass.known_work_entries
    ] == ["mal:anime:1", "ann:anime:2"]


def test_index_holding_reasons_joins_unsettled_and_waiting_cases(
    store, tmp_path
) -> None:
    works = KnownWorkEntriesFromSeed(
        [_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO), _seed_entry("Show", ANN)]
    )
    first_pass = correct_entry_groups(
        [EntryGroup((next(iter(works)),))],
        store,
        works,
        ReviewFile(tmp_path / "review.jsonl"),
    )
    [doubled_case] = first_pass.review_cases
    split_work_pass = prepare_split_work_pass(
        first_pass.corrections, first_pass.review_cases, works, store
    )
    assert index_holding_reasons(first_pass.review_cases, split_work_pass) == {
        "mal:anime:1": [doubled_case.case_name],
        "kitsu:anime:1": [doubled_case.case_name],
        "kitsu:anime:2": [doubled_case.case_name],
        "ann:anime:2": [doubled_case.case_name],
    }


def test_index_seed_conflicts_maps_pages_of_entries_sharing_reference_page() -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _seed_entry("Show", MAL, KITSU_ONE),
            _seed_entry("Show", MAL, ANN),
            _seed_entry("Other", "https://myanimelist.net/anime/9", KITSU_TWO),
            _seed_entry("Other", "https://anilist.co/anime/9", KITSU_TWO),
        ]
    )
    conflict = ["seed entries sharing reference page mal:anime:1"]
    assert index_seed_conflicts(works) == {
        "mal:anime:1": conflict,
        "kitsu:anime:1": conflict,
        "ann:anime:2": conflict,
    }


def test_prepare_split_work_pass_duplicated_entry_and_partner_left_out(store) -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _seed_entry("Show", MAL, KITSU_ONE),
            _seed_entry("Show", MAL, KITSU_ONE),
            _seed_entry("Show", ANN),
        ]
    )
    split_work_pass = prepare_split_work_pass([], [], works, store)
    conflict = ["seed entries sharing reference page mal:anime:1"]
    assert list(split_work_pass.known_work_entries) == []
    assert split_work_pass.candidates == []
    assert split_work_pass.waiting_reasons_by_page_key == {
        "mal:anime:1": conflict,
        "kitsu:anime:1": conflict,
        "ann:anime:2": conflict,
    }


def _split_kitsu_page_into_new_entry() -> list[SeedCorrection]:
    return [
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="kitsu:anime:1",
            address=KITSU_ONE,
            placement_word="work 2",
            new_entry_key="mal:anime:1 work 2",
            reason=REVIEW_ANSWER_REASON,
        )
    ]


def test_prepare_split_work_pass_entries_split_by_answer_not_grouped_together(
    store,
) -> None:
    works = KnownWorkEntriesFromSeed([_seed_entry("Show", MAL, KITSU_ONE)])
    store.add_pages(
        ProviderPage.read_canonical_record(
            KITSU_ONE,
            {"title": "Show", "type": "TV", "year": 2020, "sources": [MAL]},
        )
    )
    split_work_pass = prepare_split_work_pass(
        _split_kitsu_page_into_new_entry(), (), works, store
    )
    assert (
        split_work_pass.candidates,
        split_work_pass.corrected_seed.identity_by_reference_page[
            "kitsu:anime:1"
        ].new_entry_key,
    ) == ([], "mal:anime:1 work 2")


def test_prepare_split_work_pass_new_entry_of_first_pass_becomes_candidate(
    store,
) -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _seed_entry("Show", MAL, KITSU_ONE),
            _seed_entry("Side Story", ANN),
        ]
    )
    store.add_pages(
        ProviderPage.read_canonical_record(
            KITSU_ONE, {"title": "Side Story", "type": "TV", "year": 2020}
        )
    )
    split_work_pass = prepare_split_work_pass(
        _split_kitsu_page_into_new_entry(), (), works, store
    )
    [candidates] = split_work_pass.candidates
    assert [entry.reference_page_key for entry in candidates.entries] == [
        "ann:anime:2",
        "kitsu:anime:1",
    ]
