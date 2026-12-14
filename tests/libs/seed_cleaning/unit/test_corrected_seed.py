import hashlib
import json

import pytest
from seed_cleaning.corrected_entries import build_corrected_entries
from seed_cleaning.corrected_seed import (
    build_corrected_seed,
    translate_corrected_seed_corrections,
    write_cleaned_seed,
)
from seed_cleaning.models import EntryIdentity, PageOrigin, SeedCorrection
from work_matching import (
    KnownWorkEntriesFromSeed,
    PreviousAnswer,
    ProviderPageStore,
    ReviewCase,
    WorkEntry,
    index_unsettled_case_names,
)

CUE_ANN = "https://animenewsnetwork.com/encyclopedia/anime.php?id=24629"
CUE_MAL = "https://myanimelist.net/anime/43735"
CUE_KITSU = "https://kitsu.app/anime/44979"
OTHER_MAL = "https://myanimelist.net/anime/9"
ADDED_ANILIST = "https://anilist.co/anime/9"


def _build_seed_entry(title: str, *addresses: str) -> dict:
    return {"title": title, "type": "TV", "sources": list(addresses)}


@pytest.fixture
def known_work_entries() -> KnownWorkEntriesFromSeed:
    return KnownWorkEntriesFromSeed(
        [
            _build_seed_entry("CUE!", CUE_ANN),
            _build_seed_entry("Cue!", CUE_MAL, CUE_KITSU),
            _build_seed_entry("Other", OTHER_MAL),
        ]
    )


@pytest.fixture
def store(tmp_path) -> ProviderPageStore:
    return ProviderPageStore(tmp_path / "provider_pages.jsonl")


def _build_correction(**fields) -> SeedCorrection:
    return SeedCorrection(
        **{"placement_word": "work 1", "reason": "review answer"} | fields
    )


def test_build_corrected_seed_without_corrections_keeps_seed_entries(
    known_work_entries, store
) -> None:
    corrected_seed = build_corrected_seed([], known_work_entries, store)
    assert [
        entry.reference_page_key for entry in corrected_seed.known_work_entries
    ] == [
        "ann:anime:24629",
        "mal:anime:43735",
        "mal:anime:9",
    ]
    assert corrected_seed.identity_by_reference_page["mal:anime:9"] == EntryIdentity(
        "mal:anime:9", None
    )
    assert corrected_seed.find_page_origin(
        "mal:anime:43735", "kitsu:anime:44979"
    ) == PageOrigin("mal:anime:43735", CUE_KITSU)


def test_build_corrected_seed_moved_page_keeps_entry_listing_it_as_origin(
    known_work_entries, store
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="ann:anime:24629",
            page_key="ann:anime:24629",
            address=CUE_ANN,
            target_entry_reference_page="mal:anime:43735",
        )
    ]
    corrected_seed = build_corrected_seed(corrections, known_work_entries, store)
    assert [
        entry.reference_page_key for entry in corrected_seed.known_work_entries
    ] == [
        "mal:anime:43735",
        "mal:anime:9",
    ]
    assert corrected_seed.find_page_origin(
        "mal:anime:43735", "ann:anime:24629"
    ) == PageOrigin("ann:anime:24629", CUE_ANN)


def test_build_corrected_seed_new_entry_identified_by_new_entry_key(
    known_work_entries, store
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            placement_word="work 2",
            new_entry_key="mal:anime:43735 work 2",
        )
    ]
    corrected_seed = build_corrected_seed(corrections, known_work_entries, store)
    assert corrected_seed.identity_by_reference_page[
        "kitsu:anime:44979"
    ] == EntryIdentity(None, "mal:anime:43735 work 2")
    assert corrected_seed.find_page_origin(
        "kitsu:anime:44979", "kitsu:anime:44979"
    ) == PageOrigin("mal:anime:43735", CUE_KITSU)


def test_build_corrected_seed_added_page_marked_added(
    known_work_entries, store
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:9",
            page_key="anilist:anime:9",
            address=ADDED_ANILIST,
            is_added_page=True,
        )
    ]
    corrected_seed = build_corrected_seed(corrections, known_work_entries, store)
    assert corrected_seed.find_page_origin(
        "mal:anime:9", "anilist:anime:9"
    ) == PageOrigin("mal:anime:9", ADDED_ANILIST, is_added_page=True)


def test_translate_corrected_seed_corrections_rewrites_origins_and_destinations(
    known_work_entries, store
) -> None:
    first_pass = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            new_entry_key="mal:anime:43735 work 2",
        ),
        _build_correction(
            entry_reference_page="mal:anime:9",
            page_key="anilist:anime:9",
            address=ADDED_ANILIST,
            is_added_page=True,
        ),
    ]
    corrected_seed = build_corrected_seed(first_pass, known_work_entries, store)
    second_pass = [
        _build_correction(
            entry_reference_page="kitsu:anime:44979",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            partial_entry_reference_pages=("mal:anime:9", "kitsu:anime:44979"),
            partial_new_entry_keys=("ann:anime:24629 work 2",),
        ),
        _build_correction(
            entry_reference_page="mal:anime:9",
            page_key="anilist:anime:9",
            address=ADDED_ANILIST,
            target_entry_reference_page="mal:anime:9",
        ),
    ]
    [staying_in_new_entry, staying_in_seed_entry] = (
        translate_corrected_seed_corrections(second_pass, corrected_seed)
    )
    assert (
        staying_in_new_entry.entry_reference_page,
        staying_in_new_entry.target_entry_reference_page,
        staying_in_new_entry.new_entry_key,
        staying_in_new_entry.partial_entry_reference_pages,
        staying_in_new_entry.partial_new_entry_keys,
    ) == (
        "mal:anime:43735",
        None,
        "mal:anime:43735 work 2",
        ("mal:anime:9",),
        ("ann:anime:24629 work 2", "mal:anime:43735 work 2"),
    )
    assert (
        staying_in_seed_entry.entry_reference_page,
        staying_in_seed_entry.is_added_page,
        staying_in_seed_entry.target_entry_reference_page,
        staying_in_seed_entry.new_entry_key,
    ) == ("mal:anime:9", True, None, None)


def _read_cleaned_seed(cleaned_seed_path) -> list[tuple[list[str], list[str]]]:
    return [
        (work["source_pages"], work["partial_source_pages"])
        for work in map(
            json.loads, cleaned_seed_path.read_text(encoding="utf-8").splitlines()
        )
    ]


def _write_and_read_cleaned_seed(
    tmp_path, corrections, known_work_entries, store
) -> list[tuple[list[str], list[str]]]:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    assert (
        write_cleaned_seed(
            cleaned_seed_path,
            build_corrected_entries(corrections, known_work_entries, store),
            known_work_entries,
            index_unsettled_case_names([]),
        )
        == {}
    )
    assert (tmp_path / "cleaned_seed.jsonl.sha256").read_text(encoding="utf-8") == (
        f"{hashlib.sha256(cleaned_seed_path.read_bytes()).hexdigest()}"
        "  cleaned_seed.jsonl\n"
    )
    return _read_cleaned_seed(cleaned_seed_path)


def _build_open_case(case_name: str, *entry_addresses: tuple[str, ...]) -> ReviewCase:
    entries = [
        WorkEntry.read_seed_entry(_build_seed_entry("Cue", *addresses))
        for addresses in entry_addresses
    ]
    return ReviewCase(
        case_name=case_name,
        reasons=(),
        entries={entry.reference_page_key: entry for entry in entries},
        decisions=(),
    )


def test_write_cleaned_seed_without_corrections_writes_seed_entries_in_order(
    tmp_path, known_work_entries, store
) -> None:
    assert _write_and_read_cleaned_seed(tmp_path, [], known_work_entries, store) == [
        (["ann:anime:24629"], []),
        (["mal:anime:43735", "kitsu:anime:44979"], []),
        (["mal:anime:9"], []),
    ]


def test_write_cleaned_seed_drops_emptied_entry_and_appends_new_entry(
    tmp_path, known_work_entries, store
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="ann:anime:24629",
            page_key="ann:anime:24629",
            address=CUE_ANN,
            target_entry_reference_page="mal:anime:43735",
        ),
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            placement_word="work 2",
            new_entry_key="mal:anime:43735 work 2",
        ),
    ]
    assert _write_and_read_cleaned_seed(
        tmp_path, corrections, known_work_entries, store
    ) == [
        (["mal:anime:43735", "ann:anime:24629"], []),
        (["mal:anime:9"], []),
        (["kitsu:anime:44979"], []),
    ]


def test_write_cleaned_seed_lists_partial_sources_apart_from_sources(
    tmp_path, known_work_entries, store
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            partial_entry_reference_pages=("mal:anime:9",),
        )
    ]
    assert _write_and_read_cleaned_seed(
        tmp_path, corrections, known_work_entries, store
    ) == [
        (["ann:anime:24629"], []),
        (["mal:anime:43735", "kitsu:anime:44979"], []),
        (["mal:anime:9"], ["kitsu:anime:44979"]),
    ]


def test_write_cleaned_seed_empty_seed_replaces_previous_file_with_empty_file(
    tmp_path, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    cleaned_seed_path.write_text(
        '{"source_pages": ["mal:anime:1"]}\n', encoding="utf-8"
    )
    assert (
        write_cleaned_seed(cleaned_seed_path, [], KnownWorkEntriesFromSeed([]), {})
        == {}
    )
    assert cleaned_seed_path.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    "page_drop_fields",
    [
        {"placement_word": None, "is_dead_page": True, "reason": "dead page"},
        {"placement_word": "dropped", "is_dropped_page": True},
    ],
)
def test_write_cleaned_seed_dead_or_dropped_page_left_out(
    tmp_path, known_work_entries, store, page_drop_fields
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            **page_drop_fields,
        )
    ]
    assert _write_and_read_cleaned_seed(
        tmp_path, corrections, known_work_entries, store
    )[1] == (["mal:anime:43735"], [])


def test_write_cleaned_seed_renamed_page_written_under_current_key_only(
    tmp_path, store
) -> None:
    old_planet = "https://anime-planet.com/anime/old-name"
    new_planet = "https://anime-planet.com/anime/new-name"
    known_work_entries = KnownWorkEntriesFromSeed(
        [_build_seed_entry("Show", OTHER_MAL, new_planet, old_planet)]
    )
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:9",
            page_key="anime_planet:anime:old-name",
            address=old_planet,
            renamed_to="anime_planet:anime:new-name",
        )
    ]
    assert _write_and_read_cleaned_seed(
        tmp_path, corrections, known_work_entries, store
    ) == [(["mal:anime:9", "anime_planet:anime:new-name"], [])]


@pytest.mark.parametrize(
    ("addition_fields", "cleaned_seed_line"),
    [
        ({}, (["mal:anime:9", "anilist:anime:9"], [])),
        (
            {"placement_word": None, "partial_entry_reference_pages": ("mal:anime:9",)},
            (["mal:anime:9"], ["anilist:anime:9"]),
        ),
    ],
)
def test_write_cleaned_seed_added_page_written_as_source_or_partial_source(
    tmp_path, known_work_entries, store, addition_fields, cleaned_seed_line
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:9",
            page_key="anilist:anime:9",
            address=ADDED_ANILIST,
            is_added_page=True,
            **addition_fields,
        )
    ]
    assert (
        _write_and_read_cleaned_seed(tmp_path, corrections, known_work_entries, store)[
            2
        ]
        == cleaned_seed_line
    )


def test_write_cleaned_seed_partial_source_of_new_entry_listed_on_new_entry(
    tmp_path, known_work_entries, store
) -> None:
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="mal:anime:43735",
            address=CUE_MAL,
            partial_new_entry_keys=("mal:anime:43735 work 2",),
        ),
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            placement_word="work 2",
            new_entry_key="mal:anime:43735 work 2",
        ),
    ]
    assert _write_and_read_cleaned_seed(
        tmp_path, corrections, known_work_entries, store
    )[1:] == [
        (["mal:anime:43735"], []),
        (["mal:anime:9"], []),
        (["kitsu:anime:44979"], ["mal:anime:43735"]),
    ]


def test_write_cleaned_seed_unsettled_case_holds_back_its_entries(
    tmp_path, known_work_entries, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    open_case = _build_open_case("split work: cue", (CUE_ANN,), (CUE_MAL, CUE_KITSU))
    held_back_entries = write_cleaned_seed(
        cleaned_seed_path,
        build_corrected_entries([], known_work_entries, store),
        known_work_entries,
        index_unsettled_case_names([open_case]),
    )
    assert held_back_entries == {
        "ann:anime:24629": ("split work: cue",),
        "mal:anime:43735": ("split work: cue",),
    }
    assert _read_cleaned_seed(cleaned_seed_path) == [(["mal:anime:9"], [])]


def test_write_cleaned_seed_case_settled_by_previous_answer_writes_entries(
    tmp_path, known_work_entries, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    settled_case = _build_open_case(
        "split work: cue", (CUE_ANN,), (CUE_MAL, CUE_KITSU)
    ).model_copy(
        update={
            "previous_answer": PreviousAnswer(
                case_name="split work: old cue",
                answer={"ann:anime:24629": "work 1"},
                is_applied=True,
            )
        }
    )
    assert (
        write_cleaned_seed(
            cleaned_seed_path,
            build_corrected_entries([], known_work_entries, store),
            known_work_entries,
            index_unsettled_case_names([settled_case]),
        )
        == {}
    )
    assert len(_read_cleaned_seed(cleaned_seed_path)) == 3


def test_write_cleaned_seed_new_entry_holding_unsettled_page_held_back(
    tmp_path, known_work_entries, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            placement_word="work 2",
            new_entry_key="mal:anime:43735 work 2",
        )
    ]
    open_case = _build_open_case(
        "linked page: mal:anime:5 from kitsu:anime:44979", (CUE_KITSU,)
    )
    held_back_entries = write_cleaned_seed(
        cleaned_seed_path,
        build_corrected_entries(corrections, known_work_entries, store),
        known_work_entries,
        index_unsettled_case_names([open_case]),
    )
    assert held_back_entries == {"kitsu:anime:44979": (open_case.case_name,)}
    assert _read_cleaned_seed(cleaned_seed_path) == [
        (["ann:anime:24629"], []),
        (["mal:anime:43735"], []),
        (["mal:anime:9"], []),
    ]


def test_write_cleaned_seed_partial_source_of_unsettled_page_still_written(
    tmp_path, known_work_entries, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            partial_entry_reference_pages=("mal:anime:9",),
        )
    ]
    open_case = _build_open_case("doubled provider: cue", (CUE_MAL, CUE_KITSU))
    held_back_entries = write_cleaned_seed(
        cleaned_seed_path,
        build_corrected_entries(corrections, known_work_entries, store),
        known_work_entries,
        index_unsettled_case_names([open_case]),
    )
    assert held_back_entries == {"mal:anime:43735": ("doubled provider: cue",)}
    assert _read_cleaned_seed(cleaned_seed_path) == [
        (["ann:anime:24629"], []),
        (["mal:anime:9"], ["kitsu:anime:44979"]),
    ]


def test_write_cleaned_seed_open_case_listing_old_and_current_key_holds_renamed_entry(
    tmp_path, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    old_planet = "https://anime-planet.com/anime/old-name"
    new_planet = "https://anime-planet.com/anime/new-name"
    known_work_entries = KnownWorkEntriesFromSeed(
        [_build_seed_entry("Show", OTHER_MAL, new_planet, old_planet)]
    )
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:9",
            page_key="anime_planet:anime:old-name",
            address=old_planet,
            renamed_to="anime_planet:anime:new-name",
        )
    ]
    open_case = _build_open_case(
        "doubled provider: renamed", (OTHER_MAL, new_planet, old_planet)
    )
    held_back_entries = write_cleaned_seed(
        cleaned_seed_path,
        build_corrected_entries(corrections, known_work_entries, store),
        known_work_entries,
        index_unsettled_case_names([open_case]),
    )
    assert held_back_entries == {"mal:anime:9": ("doubled provider: renamed",)}
    assert _read_cleaned_seed(cleaned_seed_path) == []


def test_write_cleaned_seed_added_page_of_held_entry_not_written(
    tmp_path, known_work_entries, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    corrections = [
        _build_correction(
            entry_reference_page="mal:anime:43735",
            page_key="anilist:anime:9",
            address=ADDED_ANILIST,
            is_added_page=True,
            reason="linked page",
        )
    ]
    open_case = _build_open_case("split work: cue", (CUE_ANN,), (CUE_MAL, CUE_KITSU))
    write_cleaned_seed(
        cleaned_seed_path,
        build_corrected_entries(corrections, known_work_entries, store),
        known_work_entries,
        index_unsettled_case_names([open_case]),
    )
    assert _read_cleaned_seed(cleaned_seed_path) == [(["mal:anime:9"], [])]


def test_write_cleaned_seed_settled_work_held_only_by_unsettled_case_covering_it(
    tmp_path, known_work_entries, store
) -> None:
    cleaned_seed_path = tmp_path / "cleaned_seed.jsonl"
    corrections = [
        _build_correction(
            entry_reference_page="ann:anime:24629",
            page_key="ann:anime:24629",
            address=CUE_ANN,
            target_entry_reference_page="mal:anime:43735",
        )
    ]
    answered_case = _build_open_case(
        "split work: cue", (CUE_ANN,), (CUE_MAL, CUE_KITSU)
    ).model_copy(
        update={
            "previous_answer": PreviousAnswer(
                case_name="split work: old cue",
                answer={"ann:anime:24629": "work 1"},
                is_applied=True,
            )
        }
    )
    open_linked_case = _build_open_case(
        "linked page: animeschedule:anime:cue from mal:anime:43735",
        (CUE_MAL, CUE_KITSU),
    )
    held_back_entries = write_cleaned_seed(
        cleaned_seed_path,
        build_corrected_entries(corrections, known_work_entries, store),
        known_work_entries,
        index_unsettled_case_names([answered_case, open_linked_case]),
    )
    assert held_back_entries == {"mal:anime:43735": (open_linked_case.case_name,)}
    assert _read_cleaned_seed(cleaned_seed_path) == [(["mal:anime:9"], [])]
