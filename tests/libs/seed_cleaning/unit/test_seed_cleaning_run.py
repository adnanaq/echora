import copy
import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from seed_cleaning.models import read_seed_cleaning_run_result
from seed_cleaning.seed_cleaning_run import (
    find_doubled_provider_entries,
    run_seed_cleaning,
)
from work_matching import (
    KnownWorkEntriesFromSeed,
    PreviousAnswer,
    ProviderPage,
    ProviderPageStore,
    ReviewCase,
    ReviewFile,
    ReviewFileLockedError,
    WorkEntry,
)

MAL = "https://myanimelist.net/anime/1"
KITSU_ONE = "https://kitsu.app/anime/1"
KITSU_TWO = "https://kitsu.app/anime/2"
KITSU_THREE = "https://kitsu.app/anime/3"
OTHER_MAL = "https://myanimelist.net/anime/9"
OTHER_KITSU_ONE = "https://kitsu.app/anime/91"
OTHER_KITSU_TWO = "https://kitsu.app/anime/92"
DOUBLED_CASE_NAME = "doubled provider: kitsu:anime:1 kitsu:anime:2 in mal:anime:1"


def _seed_entry(title: str, *addresses: str) -> dict:
    return {
        "title": title,
        "type": "TV",
        "sources": list(addresses),
        "animeSeason": {"season": "SPRING", "year": 2020},
    }


def _page(address: str, *linked_addresses: str) -> ProviderPage:
    return ProviderPage.read_canonical_record(
        address,
        {
            "title": "Show",
            "external_sources": [
                {"source": linked_address} for linked_address in linked_addresses
            ],
        },
    )


@pytest.fixture
def seed_document() -> dict:
    return {
        "$schema": "https://example.com/refs/tags/2026-43/schemas/seed.json",
        "data": [_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO)],
    }


@pytest.fixture
def store(tmp_path) -> ProviderPageStore:
    store = ProviderPageStore(tmp_path / "provider_pages.jsonl")
    store.add_pages(_page(KITSU_ONE, MAL), _page(KITSU_TWO, MAL))
    return store


@pytest.fixture
def data_dir(tmp_path) -> Path:
    return tmp_path / "seed_cleaning"


def _run(seed_document, store, data_dir, **options):
    return run_seed_cleaning(
        seed_document,
        Path("assets/seed_data/seed.json"),
        KnownWorkEntriesFromSeed(seed_document["data"]),
        store,
        data_dir,
        read_seed_cleaning_run_result(data_dir),
        **options,
    )


def test_run_seed_cleaning_lists_cases_and_open_count(
    seed_document, store, data_dir
) -> None:
    run_result = _run(seed_document, store, data_dir)
    assert (
        run_result.case_names,
        run_result.correction_counts["review cases open"],
    ) == (
        (DOUBLED_CASE_NAME,),
        1,
    )


def test_run_seed_cleaning_writes_result_file_read_back_unchanged(
    seed_document, store, data_dir
) -> None:
    run_result = _run(seed_document, store, data_dir)
    assert read_seed_cleaning_run_result(data_dir) == run_result


def test_run_seed_cleaning_keeps_seed_file(seed_document, store, data_dir) -> None:
    assert (
        _run(seed_document, store, data_dir).seed_file == "assets/seed_data/seed.json"
    )


def test_run_seed_cleaning_first_run_marks_no_case_new(
    seed_document, store, data_dir
) -> None:
    assert _run(seed_document, store, data_dir).new_case_names == ()


def test_run_seed_cleaning_case_missing_from_previous_run_marked_new(
    seed_document, store, data_dir
) -> None:
    _run(seed_document, store, data_dir)
    seed_document["data"].append(
        _seed_entry("Other", OTHER_MAL, OTHER_KITSU_ONE, OTHER_KITSU_TWO)
    )
    store.add_pages(
        _page(OTHER_KITSU_ONE, OTHER_MAL), _page(OTHER_KITSU_TWO, OTHER_MAL)
    )
    run_result = _run(seed_document, store, data_dir)
    assert run_result.new_case_names == (
        "doubled provider: kitsu:anime:91 kitsu:anime:92 in mal:anime:9",
    )


def test_run_seed_cleaning_keeps_answers_as_written_as_originals(
    seed_document, store, data_dir
) -> None:
    _run(seed_document, store, data_dir)
    answer = {"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"}
    ReviewFile(data_dir / "review.jsonl").save_answers({DOUBLED_CASE_NAME: answer})
    run_result = _run(seed_document, store, data_dir)
    assert (
        run_result.original_answers,
        run_result.correction_counts["review cases answered"],
        run_result.correction_counts["duplicate pages dropped"],
    ) == ({DOUBLED_CASE_NAME: answer}, 1, 1)


def test_run_seed_cleaning_lists_answer_rules_refuse(
    seed_document, store, data_dir
) -> None:
    _run(seed_document, store, data_dir)
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {DOUBLED_CASE_NAME: {"kitsu:anime:1": "work 1"}}
    )
    assert _run(seed_document, store, data_dir).rejected_answer_case_names == (
        DOUBLED_CASE_NAME,
    )


def test_run_seed_cleaning_lists_answers_whose_case_is_gone(
    seed_document, store, data_dir
) -> None:
    _run(seed_document, store, data_dir)
    gone_case = ReviewCase.model_validate_json(
        (data_dir / "review.jsonl").read_text(encoding="utf-8")
    ).model_copy(
        update={
            "case_name": "doubled provider: kitsu:anime:5 in mal:anime:5",
            "entries": {
                "mal:anime:5": WorkEntry(
                    title="Gone",
                    type="TV",
                    year=2020,
                    addresses_by_page_key={
                        "mal:anime:5": "https://myanimelist.net/anime/5",
                        "kitsu:anime:5": "https://kitsu.app/anime/5",
                    },
                )
            },
        }
    )
    with (data_dir / "review.jsonl").open("a", encoding="utf-8") as review_file:
        review_file.write(gone_case.model_dump_json() + "\n")
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {gone_case.case_name: {"kitsu:anime:5": "work 1"}}
    )
    assert _run(seed_document, store, data_dir).unused_answer_case_names == (
        gone_case.case_name,
    )


def test_run_seed_cleaning_release_adding_doubled_page_keeps_previous_answer_applied(
    seed_document, store, data_dir
) -> None:
    _run(seed_document, store, data_dir)
    answer = {"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"}
    ReviewFile(data_dir / "review.jsonl").save_answers({DOUBLED_CASE_NAME: answer})
    seed_document["data"][0]["sources"].append(KITSU_THREE)
    store.add_pages(_page(KITSU_THREE, MAL))
    run_result = _run(seed_document, store, data_dir)
    [carrying_case] = [
        ReviewCase.model_validate_json(line)
        for line in (data_dir / "review.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["case_name"] != DOUBLED_CASE_NAME
    ]
    dropped_page_keys = [
        correction["page_key"]
        for correction in map(
            json.loads,
            (data_dir / "corrections.jsonl").read_text(encoding="utf-8").splitlines(),
        )
        if correction["is_dropped_page"]
    ]
    assert run_result.unused_answer_case_names == ()
    assert run_result.correction_counts["open cases placed by a previous answer"] == 1
    assert carrying_case.previous_answer == PreviousAnswer(
        case_name=DOUBLED_CASE_NAME,
        answer=answer,
        added_page_keys=("kitsu:anime:3",),
        is_applied=True,
    )
    assert dropped_page_keys == ["kitsu:anime:2"]
    assert run_result.held_back_entries == {"mal:anime:1": (carrying_case.case_name,)}
    assert _read_cleaned_seed(data_dir) == []


def test_run_seed_cleaning_release_adding_undoubled_page_keeps_own_answer_settled(
    seed_document, store, data_dir
) -> None:
    _run(seed_document, store, data_dir)
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {DOUBLED_CASE_NAME: {"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"}}
    )
    seed_document["data"][0]["sources"].append("https://anilist.co/anime/1")
    run_result = _run(seed_document, store, data_dir)
    assert run_result.case_names == (DOUBLED_CASE_NAME,)
    assert run_result.held_back_entries == {}
    assert _read_cleaned_seed(data_dir) == [
        (["mal:anime:1", "kitsu:anime:1", "anilist:anime:1"], [])
    ]


def test_run_seed_cleaning_previous_answer_naming_removed_page_places_remaining_pages(
    seed_document, store, data_dir
) -> None:
    _add_searched_pages(seed_document, store)
    seed_document["data"][0]["sources"].append(KITSU_THREE)
    store.add_pages(_page(KITSU_THREE, MAL))
    [case_name] = _run(seed_document, store, data_dir).case_names
    answer = {
        "kitsu:anime:1": "work 1",
        "kitsu:anime:2": "dropped",
        "kitsu:anime:3": "dropped",
    }
    ReviewFile(data_dir / "review.jsonl").save_answers({case_name: answer})
    seed_document["data"][0]["sources"].remove(KITSU_TWO)
    run_result = _run(seed_document, store, data_dir)
    answer_corrections = [
        (correction["page_key"], correction["placement_word"])
        for correction in map(
            json.loads,
            (data_dir / "corrections.jsonl").read_text(encoding="utf-8").splitlines(),
        )
        if correction["reason"] == "review answer"
    ]
    assert run_result.unused_answer_case_names == ()
    assert answer_corrections == [
        ("kitsu:anime:1", "work 1"),
        ("kitsu:anime:3", "dropped"),
    ]
    assert run_result.held_back_entries == {}
    assert _read_cleaned_seed(data_dir) == [
        (["mal:anime:1", "kitsu:anime:1", "animeschedule:anime:show"], []),
        (["mal:anime:9", "animeschedule:anime:other"], []),
    ]


def test_run_seed_cleaning_release_merging_split_work_shows_previous_answer_not_applied(
    seed_document, store, data_dir
) -> None:
    merged_entries = seed_document["data"]
    seed_document["data"] = [
        _seed_entry("Show", MAL, KITSU_ONE),
        _seed_entry("Show", KITSU_TWO),
    ]
    [split_case_name] = _run(seed_document, store, data_dir).case_names
    answer = {
        "mal:anime:1": "work 1",
        "kitsu:anime:1": "work 1",
        "kitsu:anime:2": "work 2",
    }
    ReviewFile(data_dir / "review.jsonl").save_answers({split_case_name: answer})
    seed_document["data"] = merged_entries
    run_result = _run(seed_document, store, data_dir)
    [doubled_case] = [
        ReviewCase.model_validate_json(line)
        for line in (data_dir / "review.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["case_name"] == DOUBLED_CASE_NAME
    ]
    answer_reasons = [
        correction["reason"]
        for correction in map(
            json.loads,
            (data_dir / "corrections.jsonl").read_text(encoding="utf-8").splitlines(),
        )
        if correction["reason"] == "review answer"
    ]
    assert run_result.unused_answer_case_names == ()
    assert doubled_case.previous_answer == PreviousAnswer(
        case_name=split_case_name,
        answer=answer,
        added_page_keys=(),
        is_applied=False,
    )
    assert answer_reasons == []
    assert run_result.held_back_entries == {"mal:anime:1": (DOUBLED_CASE_NAME,)}
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {DOUBLED_CASE_NAME: {"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"}}
    )
    _run(seed_document, store, data_dir)
    assert split_case_name in {
        json.loads(line)["case_name"]
        for line in (data_dir / "review.jsonl").read_text(encoding="utf-8").splitlines()
    }
    seed_document["data"] = [
        _seed_entry("Show", MAL, KITSU_ONE),
        _seed_entry("Show", KITSU_TWO),
    ]
    split_run_result = _run(seed_document, store, data_dir)
    assert split_run_result.held_back_entries == {}
    assert _read_cleaned_seed(data_dir) == [
        (["mal:anime:1", "kitsu:anime:1"], []),
        (["kitsu:anime:2"], []),
    ]


def test_run_seed_cleaning_dead_pages_dropped_before_any_case(
    seed_document, store, data_dir
) -> None:
    seed_document["data"].append(_seed_entry("Lost", OTHER_MAL))
    store.add_pages(
        ProviderPage.build_dead_page(KITSU_TWO), ProviderPage.build_dead_page(OTHER_MAL)
    )
    run_result = _run(seed_document, store, data_dir)
    dead_page_corrections = [
        (correction["entry_reference_page"], correction["page_key"])
        for correction in map(
            json.loads,
            (data_dir / "corrections.jsonl").read_text(encoding="utf-8").splitlines(),
        )
        if correction["is_dead_page"]
    ]
    assert run_result.case_names == ()
    assert dead_page_corrections == [
        ("mal:anime:1", "kitsu:anime:2"),
        ("mal:anime:9", "mal:anime:9"),
    ]
    assert run_result.correction_counts["dead pages dropped"] == 2
    assert run_result.corrected_entry_counts["entries removed, no page left"] == 1
    assert _read_cleaned_seed(data_dir) == [(["mal:anime:1", "kitsu:anime:1"], [])]


def test_run_seed_cleaning_dead_reference_page_corrections_name_seed_entry(
    store, data_dir
) -> None:
    seed_document = {
        "$schema": "https://example.com/refs/tags/2026-43/schemas/seed.json",
        "data": [_seed_entry("Other", OTHER_MAL, OTHER_KITSU_ONE, OTHER_KITSU_TWO)],
    }
    store.add_pages(
        ProviderPage.build_dead_page(OTHER_MAL),
        _page(OTHER_KITSU_ONE),
        _page(OTHER_KITSU_TWO),
    )
    [case_name] = _run(seed_document, store, data_dir).case_names
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {case_name: {"kitsu:anime:91": "work 1", "kitsu:anime:92": "work 2"}}
    )
    run_result = _run(seed_document, store, data_dir)
    assert run_result.rejected_answer_case_names == ()
    assert [
        (
            correction["entry_reference_page"],
            correction["page_key"],
            correction["new_entry_key"],
            correction["is_dead_page"],
        )
        for correction in map(
            json.loads,
            (data_dir / "corrections.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    ] == [
        ("mal:anime:9", "kitsu:anime:91", None, False),
        ("mal:anime:9", "kitsu:anime:92", "kitsu:anime:91 work 2", False),
        ("mal:anime:9", "mal:anime:9", None, True),
    ]


def test_run_seed_cleaning_review_file_locked_by_other_process_raises(
    seed_document, store, data_dir
) -> None:
    data_dir.mkdir(parents=True)
    holder = subprocess.Popen(  # noqa: S603  (fixed test arguments)
        [
            sys.executable,
            "-c",
            "import sys, time, filelock\n"
            "with filelock.FileLock(sys.argv[1]):\n"
            "    print('held', flush=True); time.sleep(5)",
            str(data_dir / "review.jsonl.lock"),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(ReviewFileLockedError):
            _run(seed_document, store, data_dir, seconds_to_wait_for_lock=0)
        assert sorted(path.name for path in data_dir.iterdir()) == ["review.jsonl.lock"]
    finally:
        holder.kill()
        holder.wait()


def _add_searched_pages(seed_document, store) -> None:
    seed_document["data"].append(_seed_entry("Other", OTHER_MAL))
    store.add_pages(
        ProviderPage.read_canonical_record(
            "https://animeschedule.net/anime/show", {"title": "Show"}, MAL
        ),
        ProviderPage.read_canonical_record(
            "https://animeschedule.net/anime/other", {"title": "Other"}, OTHER_MAL
        ),
    )


def _read_correction_page_keys(data_dir: Path) -> list[str]:
    return [
        correction["page_key"]
        for correction in map(
            json.loads,
            (data_dir / "corrections.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    ]


def _read_cleaned_seed(data_dir: Path) -> list[tuple[list[str], list[str]]]:
    return [
        (work["source_pages"], work["partial_source_pages"])
        for work in map(
            json.loads,
            (data_dir / "cleaned_seed.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    ]


def test_run_seed_cleaning_adds_searched_page_of_placed_entry_only(
    seed_document, store, data_dir
) -> None:
    _add_searched_pages(seed_document, store)
    run_result = _run(seed_document, store, data_dir)
    assert (
        run_result.case_names,
        run_result.correction_counts["pages added"],
        _read_correction_page_keys(data_dir),
    ) == ((DOUBLED_CASE_NAME,), 1, ["animeschedule:anime:other"])


def test_run_seed_cleaning_answered_case_releases_searched_page(
    seed_document, store, data_dir
) -> None:
    _add_searched_pages(seed_document, store)
    _run(seed_document, store, data_dir)
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {DOUBLED_CASE_NAME: {"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"}}
    )
    _run(seed_document, store, data_dir)
    assert _read_correction_page_keys(data_dir) == [
        "animeschedule:anime:show",
        "kitsu:anime:1",
        "kitsu:anime:2",
        "animeschedule:anime:other",
    ]


def test_run_seed_cleaning_page_linked_and_searched_added_once(
    seed_document, store, data_dir
) -> None:
    anilist = "https://anilist.co/anime/77"
    schedule = "https://animeschedule.net/anime/linked-show"
    seed_document["data"].append(_seed_entry("Linked Show", anilist))
    store.add_pages(
        _page(anilist, schedule),
        ProviderPage.read_canonical_record(schedule, {"title": "Linked Show"}, anilist),
    )
    _run(seed_document, store, data_dir)
    assert _read_correction_page_keys(data_dir) == ["animeschedule:anime:linked-show"]


def test_run_seed_cleaning_same_inputs_write_same_files(
    seed_document, store, data_dir
) -> None:
    _add_searched_pages(seed_document, store)
    seed_document["data"] += [
        _seed_entry("Twin", OTHER_KITSU_ONE),
        _seed_entry("Twin", "https://anilist.co/anime/91"),
    ]
    _run(seed_document, store, data_dir)
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {
            "split work: anilist:anime:91 kitsu:anime:91": {
                "kitsu:anime:91": "work 1",
                "anilist:anime:91": "work 1",
            }
        }
    )
    first_result = _run(seed_document, store, data_dir)
    first_files = [
        (data_dir / name).read_bytes()
        for name in ("corrections.jsonl", "review.jsonl", "cleaned_seed.jsonl")
    ]
    second_result = _run(seed_document, store, data_dir)
    assert [
        (data_dir / name).read_bytes()
        for name in ("corrections.jsonl", "review.jsonl", "cleaned_seed.jsonl")
    ] == first_files
    assert (
        second_result.held_back_entries
        == first_result.held_back_entries
        == {"mal:anime:1": (DOUBLED_CASE_NAME,)}
    )
    assert _read_cleaned_seed(data_dir) == [
        (["mal:anime:9", "animeschedule:anime:other"], []),
        (["anilist:anime:91", "kitsu:anime:91"], []),
    ]


def test_run_seed_cleaning_cleaned_seed_applies_answer_and_searched_pages(
    seed_document, store, data_dir
) -> None:
    _add_searched_pages(seed_document, store)
    _run(seed_document, store, data_dir)
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {DOUBLED_CASE_NAME: {"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"}}
    )
    downloaded_seed = copy.deepcopy(seed_document)
    _run(seed_document, store, data_dir)
    assert _read_cleaned_seed(data_dir) == [
        (["mal:anime:1", "kitsu:anime:1", "animeschedule:anime:show"], []),
        (["mal:anime:9", "animeschedule:anime:other"], []),
    ]
    assert seed_document == downloaded_seed


def test_run_seed_cleaning_cleaned_seed_holds_back_open_case_entry(
    seed_document, store, data_dir
) -> None:
    run_result = _run(seed_document, store, data_dir)
    assert run_result.held_back_entries == {"mal:anime:1": (DOUBLED_CASE_NAME,)}
    assert _read_cleaned_seed(data_dir) == []


def test_run_seed_cleaning_cleaned_seed_writes_answered_case_and_holds_back_open_case(
    seed_document, store, data_dir, caplog
) -> None:
    seed_document["data"] += [
        _seed_entry("Other", OTHER_MAL),
        _seed_entry("Other", OTHER_KITSU_ONE),
    ]
    split_case_name = "split work: kitsu:anime:91 mal:anime:9"
    assert _run(seed_document, store, data_dir).case_names == (
        DOUBLED_CASE_NAME,
        split_case_name,
    )
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {DOUBLED_CASE_NAME: {"kitsu:anime:1": "work 1", "kitsu:anime:2": "dropped"}}
    )
    with caplog.at_level(logging.INFO, logger="seed_cleaning.seed_cleaning_run"):
        run_result = _run(seed_document, store, data_dir)
    assert run_result.held_back_entries == {
        "mal:anime:9": (split_case_name,),
        "kitsu:anime:91": (split_case_name,),
    }
    assert read_seed_cleaning_run_result(data_dir) == run_result
    assert _read_cleaned_seed(data_dir) == [(["mal:anime:1", "kitsu:anime:1"], [])]
    assert [
        message
        for message in caplog.messages
        if message.startswith(("Held", "Entries held"))
    ] == [
        "Entries held back from the cleaned seed: 2",
        f"Held back mal:anime:9 by {split_case_name}",
        f"Held back kitsu:anime:91 by {split_case_name}",
    ]


def test_run_seed_cleaning_cleaned_seed_joins_split_work_answered_as_one(
    store, data_dir
) -> None:
    seed_document = {"data": [_seed_entry("Show", MAL), _seed_entry("Show", KITSU_ONE)]}
    [split_case_name] = _run(seed_document, store, data_dir).case_names
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {split_case_name: {"mal:anime:1": "work 1", "kitsu:anime:1": "work 1"}}
    )
    _run(seed_document, store, data_dir)
    assert _read_cleaned_seed(data_dir) == [(["mal:anime:1", "kitsu:anime:1"], [])]


def test_run_seed_cleaning_cleaned_seed_follows_each_changed_split_work_answer(
    store, data_dir
) -> None:
    seed_document = {"data": [_seed_entry("Show", MAL), _seed_entry("Show", KITSU_ONE)]}
    [split_case_name] = _run(seed_document, store, data_dir).case_names
    one_work = (["mal:anime:1", "kitsu:anime:1"], [])
    two_works = [(["mal:anime:1"], []), (["kitsu:anime:1"], [])]
    answers_and_lines = [
        ({"mal:anime:1": "work 1", "kitsu:anime:1": "work 1"}, [one_work]),
        ({"mal:anime:1": "work 1", "kitsu:anime:1": "work 2"}, two_works),
        ({"mal:anime:1": "work 1", "kitsu:anime:1": "work 1"}, [one_work]),
        (None, []),
    ]
    for answer, cleaned_seed_lines in answers_and_lines:
        ReviewFile(data_dir / "review.jsonl").save_answers({split_case_name: answer})
        _run(seed_document, store, data_dir)
        assert _read_cleaned_seed(data_dir) == cleaned_seed_lines


def test_run_seed_cleaning_cleaned_seed_follows_each_changed_linked_page_answer(
    data_dir, tmp_path
) -> None:
    anilist = "https://anilist.co/anime/5"
    linked_mal = "https://myanimelist.net/anime/5"
    seed_document = {"data": [_seed_entry("Show", anilist)]}
    store = ProviderPageStore(tmp_path / "linked_pages.jsonl")
    store.add_pages(
        _page(anilist, linked_mal),
        ProviderPage.read_canonical_record(
            linked_mal, {"title": "Show", "type": "MOVIE", "year": 2020}
        ),
    )
    case_name = "linked page: mal:anime:5 from anilist:anime:5"
    assert _run(seed_document, store, data_dir).case_names == (case_name,)
    answers_and_lines = [
        ({"mal:anime:5": "add"}, [(["anilist:anime:5", "mal:anime:5"], [])]),
        ({"mal:anime:5": "add as partial"}, [(["anilist:anime:5"], ["mal:anime:5"])]),
        ({"mal:anime:5": "skip"}, [(["anilist:anime:5"], [])]),
        ({"mal:anime:5": "add"}, [(["anilist:anime:5", "mal:anime:5"], [])]),
        (None, []),
    ]
    for answer, cleaned_seed_lines in answers_and_lines:
        ReviewFile(data_dir / "review.jsonl").save_answers({case_name: answer})
        _run(seed_document, store, data_dir)
        assert _read_cleaned_seed(data_dir) == cleaned_seed_lines


def test_run_seed_cleaning_added_linked_page_entry_in_open_split_work_held_back(
    data_dir, tmp_path
) -> None:
    anilist = "https://anilist.co/anime/5"
    linked_mal = "https://myanimelist.net/anime/5"
    seed_document = {"data": [_seed_entry("Show", anilist)]}
    store = ProviderPageStore(tmp_path / "linked_pages.jsonl")
    store.add_pages(
        _page(anilist, linked_mal),
        ProviderPage.read_canonical_record(
            linked_mal, {"title": "Show", "type": "MOVIE", "year": 2020}
        ),
    )
    linked_case_name = "linked page: mal:anime:5 from anilist:anime:5"
    _run(seed_document, store, data_dir)
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {linked_case_name: {"mal:anime:5": "add"}}
    )
    seed_document["data"].append(_seed_entry("Show", KITSU_ONE))
    run_result = _run(seed_document, store, data_dir)
    split_case_name = "split work: anilist:anime:5 kitsu:anime:1 mal:anime:5"
    assert run_result.held_back_entries == {
        "mal:anime:5": (split_case_name,),
        "kitsu:anime:1": (split_case_name,),
    }
    assert _read_cleaned_seed(data_dir) == []
    seed_document["data"].pop()
    _run(seed_document, store, data_dir)
    assert _read_cleaned_seed(data_dir) == [(["anilist:anime:5", "mal:anime:5"], [])]


def test_run_seed_cleaning_answered_split_partner_held_when_other_entry_gains_doubled_page(
    store, data_dir
) -> None:
    seed_document = {"data": [_seed_entry("Show", MAL), _seed_entry("Show", KITSU_ONE)]}
    [split_case_name] = _run(seed_document, store, data_dir).case_names
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {split_case_name: {"mal:anime:1": "work 1", "kitsu:anime:1": "work 1"}}
    )
    _run(seed_document, store, data_dir)
    assert _read_cleaned_seed(data_dir) == [(["mal:anime:1", "kitsu:anime:1"], [])]
    seed_document["data"][1]["sources"].append(KITSU_TWO)
    run_result = _run(seed_document, store, data_dir)
    [doubled_case_name] = [
        case_name
        for case_name in run_result.case_names
        if case_name.startswith("doubled provider")
    ]
    assert run_result.held_back_entries == {
        "mal:anime:1": (doubled_case_name,),
        "kitsu:anime:1": (doubled_case_name,),
    }
    assert _read_cleaned_seed(data_dir) == []
    [waiting_group] = json.loads(
        (data_dir / "entries_to_check.json").read_text(encoding="utf-8")
    )["split_work_candidates"]
    assert waiting_group["waiting_reasons"] == [doubled_case_name]


def test_run_seed_cleaning_duplicated_seed_entry_held_back_until_listed_once(
    store, data_dir
) -> None:
    seed_document = {
        "data": [_seed_entry("Show", MAL, OTHER_KITSU_ONE)] * 2
        + [_seed_entry("Other", OTHER_MAL)]
    }
    run_result = _run(seed_document, store, data_dir)
    assert run_result.held_back_entries == {
        "mal:anime:1": ("seed entries sharing reference page mal:anime:1",)
    }
    assert _read_cleaned_seed(data_dir) == [(["mal:anime:9"], [])]
    seed_document["data"].pop(0)
    assert _run(seed_document, store, data_dir).held_back_entries == {}
    assert _read_cleaned_seed(data_dir) == [
        (["mal:anime:1", "kitsu:anime:91"], []),
        (["mal:anime:9"], []),
    ]


def test_run_seed_cleaning_cleaned_seed_refused_answer_holds_back_entry(
    seed_document, store, data_dir
) -> None:
    _run(seed_document, store, data_dir)
    ReviewFile(data_dir / "review.jsonl").save_answers(
        {DOUBLED_CASE_NAME: {"kitsu:anime:1": "work 7"}}
    )
    run_result = _run(seed_document, store, data_dir)
    assert run_result.rejected_answer_case_names == (DOUBLED_CASE_NAME,)
    assert run_result.held_back_entries == {"mal:anime:1": (DOUBLED_CASE_NAME,)}
    assert _read_cleaned_seed(data_dir) == []


def test_find_doubled_provider_entries_lists_entry_with_two_pages_of_one_provider(
    seed_works,
) -> None:
    assert [entry.title for entry in find_doubled_provider_entries(seed_works)] == [
        "Boku Dake no Rock Star"
    ]


def test_find_doubled_provider_entries_simkl_and_animecountdown_same_number_not_listed(
    seed_works,
) -> None:
    cue = next(work for work in seed_works if work.title == "Cue!")
    assert {
        "simkl:anime:1467793",
        "animecountdown:anime:1467793",
    } <= cue.addresses_by_page_key.keys()
    assert find_doubled_provider_entries([cue]) == []
