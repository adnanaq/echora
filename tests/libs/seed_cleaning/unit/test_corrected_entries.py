import itertools

import pytest
from seed_cleaning.corrected_entries import (
    UnknownSeedEntryError,
    build_corrected_entries,
    mark_anime_id_pages,
)
from seed_cleaning.group_placement import correct_entry_groups
from seed_cleaning.models import CorrectedEntry, EntryGroup, SeedCorrection
from seed_cleaning.seed_corrections import merge_corrections
from work_matching import (
    KnownWorkEntriesFromSeed,
    ProviderPage,
    ProviderPageStore,
    ReviewFile,
    WorkEntry,
)

MAL = "https://myanimelist.net/anime/1"
KITSU_ONE = "https://kitsu.app/anime/1"
KITSU_TWO = "https://kitsu.app/anime/2"
TARGET_MAL = "https://myanimelist.net/anime/9"
OLD_PLANET = "https://www.anime-planet.com/anime/old-name"
NEW_PLANET = "https://www.anime-planet.com/anime/new-name"
KITSU_FIVE = "https://kitsu.app/anime/5"
KITSU_SIX = "https://kitsu.app/anime/6"
ADDED_ANILIST = "https://anilist.co/anime/5"


def _build_seed_entry(title: str, *addresses: str) -> dict:
    return {
        "title": title,
        "type": "TV",
        "sources": list(addresses),
        "animeSeason": {"season": "SPRING", "year": 2020},
    }


def _build_page(address: str, *linked_addresses: str, **details) -> ProviderPage:
    return ProviderPage.read_canonical_record(
        address,
        {
            "title": "Show",
            "external_sources": [
                {"source": linked_address} for linked_address in linked_addresses
            ],
        }
        | details,
    )


@pytest.fixture
def known_work_entries() -> KnownWorkEntriesFromSeed:
    return KnownWorkEntriesFromSeed(
        [
            _build_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO),
            _build_seed_entry("Show Movie", TARGET_MAL),
        ]
    )


@pytest.fixture
def entry(known_work_entries) -> WorkEntry:
    return next(iter(known_work_entries))


@pytest.fixture
def store(tmp_path) -> ProviderPageStore:
    return ProviderPageStore(tmp_path / "provider_pages.jsonl")


@pytest.fixture
def review_file(tmp_path) -> ReviewFile:
    return ReviewFile(tmp_path / "review.jsonl")


def _correct_entry(entry, store, known_work_entries, review_file):
    return correct_entry_groups(
        [EntryGroup((entry,))], store, known_work_entries, review_file
    )


def test_build_corrected_entries_moved_page_leaves_entry_and_joins_seed_entry(
    entry, store, known_work_entries, review_file
) -> None:
    store.add_pages(_build_page(KITSU_ONE, MAL), _build_page(KITSU_TWO, TARGET_MAL))
    corrections = _correct_entry(
        entry, store, known_work_entries, review_file
    ).corrections
    assert build_corrected_entries(corrections, known_work_entries, store) == [
        CorrectedEntry(
            seed_entry_reference_page="mal:anime:1",
            entry=entry.model_copy(
                update={
                    "addresses_by_page_key": {
                        "mal:anime:1": MAL,
                        "kitsu:anime:1": KITSU_ONE,
                    }
                }
            ),
        ),
        CorrectedEntry(
            seed_entry_reference_page="mal:anime:9",
            entry=WorkEntry(
                title="Show Movie",
                type="TV",
                year=2020,
                season="SPRING",
                addresses_by_page_key={
                    "mal:anime:9": TARGET_MAL,
                    "kitsu:anime:2": KITSU_TWO,
                },
            ),
        ),
    ]


def test_build_corrected_entries_two_pages_moved_to_one_entry_both_join(
    store, known_work_entries
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key=page_key,
            address=address,
            placement_word="other work",
            target_entry_reference_page="mal:anime:9",
            reason="review answer",
        )
        for page_key, address in (
            ("kitsu:anime:1", KITSU_ONE),
            ("kitsu:anime:2", KITSU_TWO),
        )
    ]
    [source_entry, target_entry] = build_corrected_entries(
        corrections, known_work_entries, store
    )
    assert list(source_entry.entry.addresses_by_page_key) == ["mal:anime:1"]
    assert list(target_entry.entry.addresses_by_page_key) == [
        "mal:anime:9",
        "kitsu:anime:1",
        "kitsu:anime:2",
    ]


def test_build_corrected_entries_page_moved_into_entry_corrected_itself_joins_corrected_entry(
    store, review_file
) -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _build_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO),
            _build_seed_entry("Show Movie", TARGET_MAL, NEW_PLANET, OLD_PLANET),
        ]
    )
    store.add_pages(
        _build_page(KITSU_ONE, MAL),
        _build_page(KITSU_TWO, TARGET_MAL),
        _build_page(OLD_PLANET, sources=[OLD_PLANET, NEW_PLANET]),
        _build_page(NEW_PLANET),
    )
    corrections = correct_entry_groups(
        [EntryGroup((work,)) for work in works], store, works, review_file
    ).corrections
    corrected_entries = build_corrected_entries(corrections, works, store)
    [target_entry] = [
        corrected_entry.entry
        for corrected_entry in corrected_entries
        if corrected_entry.seed_entry_reference_page == "mal:anime:9"
    ]
    assert list(target_entry.addresses_by_page_key) == [
        "mal:anime:9",
        "anime_planet:anime:new-name",
        "kitsu:anime:2",
    ]


def test_build_corrected_entries_renamed_old_address_dropped(
    store, review_file
) -> None:
    works = KnownWorkEntriesFromSeed(
        [_build_seed_entry("Show", MAL, NEW_PLANET, OLD_PLANET)]
    )
    store.add_pages(
        _build_page(OLD_PLANET, sources=[OLD_PLANET, NEW_PLANET]),
        _build_page(NEW_PLANET),
    )
    corrections = _correct_entry(
        next(iter(works)), store, works, review_file
    ).corrections
    [corrected_entry] = build_corrected_entries(corrections, works, store)
    assert list(corrected_entry.entry.addresses_by_page_key) == [
        "mal:anime:1",
        "anime_planet:anime:new-name",
    ]


@pytest.mark.parametrize(
    ("destination_fields", "destination_page_keys"),
    [
        (
            {"placement_word": "work 2", "new_entry_key": "mal:anime:1 work 2"},
            ["anime_planet:anime:new-name"],
        ),
        (
            {
                "placement_word": "other work",
                "target_entry_reference_page": "mal:anime:9",
            },
            ["mal:anime:9", "anime_planet:anime:new-name"],
        ),
    ],
)
def test_build_corrected_entries_renamed_page_moving_joins_under_current_key_only(
    store, destination_fields, destination_page_keys
) -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _build_seed_entry("Show", MAL, NEW_PLANET, OLD_PLANET),
            _build_seed_entry("Show Movie", TARGET_MAL),
        ]
    )
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="anime_planet:anime:new-name",
            address=NEW_PLANET,
            reason="review answer",
            **destination_fields,
        ),
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="anime_planet:anime:old-name",
            address=OLD_PLANET,
            renamed_to="anime_planet:anime:new-name",
            reason="review answer",
            **destination_fields,
        ),
    ]
    assert [
        list(corrected_entry.entry.addresses_by_page_key)
        for corrected_entry in build_corrected_entries(corrections, works, store)
        if corrected_entry.entry is not None
    ] == [["mal:anime:1"], destination_page_keys]


def test_build_corrected_entries_renamed_page_answered_as_moving_partial_source_keeps_current_key_only(
    store, review_file
) -> None:
    works = KnownWorkEntriesFromSeed(
        [_build_seed_entry("Show", MAL, KITSU_ONE, KITSU_TWO, NEW_PLANET, OLD_PLANET)]
    )
    store.add_pages(
        _build_page(KITSU_ONE, MAL),
        _build_page(KITSU_TWO, MAL),
        _build_page(NEW_PLANET),
        _build_page(OLD_PLANET, sources=[OLD_PLANET, NEW_PLANET]),
    )
    entry = next(iter(works))
    [review_case] = _correct_entry(entry, store, works, review_file).review_cases
    review_file.write_cases([review_case])
    review_file.save_answers(
        {
            review_case.case_name: {
                "mal:anime:1": "work 1",
                "kitsu:anime:1": "work 1",
                "kitsu:anime:2": "work 2",
                "anime_planet:anime:new-name": "work 2, partial in work 1",
            }
        }
    )
    corrections = _correct_entry(entry, store, works, review_file).corrections
    assert [
        (
            list(corrected_entry.entry.addresses_by_page_key),
            list(corrected_entry.entry.partial_addresses_by_page_key),
        )
        for corrected_entry in build_corrected_entries(corrections, works, store)
        if corrected_entry.entry is not None
    ] == [
        (["mal:anime:1", "kitsu:anime:1"], ["anime_planet:anime:new-name"]),
        (["kitsu:anime:2", "anime_planet:anime:new-name"], []),
    ]


@pytest.mark.parametrize(
    ("placement_word", "page_drop_fields"),
    [
        (None, {"is_dead_page": True, "reason": "dead page"}),
        ("dropped", {"is_dropped_page": True, "reason": "review answer"}),
    ],
)
def test_build_corrected_entries_dead_or_dropped_page_leaves_entry(
    entry, store, known_work_entries, placement_word, page_drop_fields
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="kitsu:anime:2",
            address=KITSU_TWO,
            placement_word=placement_word,
            **page_drop_fields,
        )
    ]
    [corrected_entry] = build_corrected_entries(corrections, known_work_entries, store)
    assert list(corrected_entry.entry.addresses_by_page_key) == [
        "mal:anime:1",
        "kitsu:anime:1",
    ]


def test_build_corrected_entries_partial_source_joins_other_entries_only(
    entry, store, known_work_entries
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="kitsu:anime:1",
            address=KITSU_ONE,
            placement_word="work 1",
            partial_entry_reference_pages=("mal:anime:9",),
            partial_new_entry_keys=("mal:anime:1 work 2",),
            reason="review answer",
        ),
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="kitsu:anime:2",
            address=KITSU_TWO,
            placement_word="work 2",
            new_entry_key="mal:anime:1 work 2",
            reason="review answer",
        ),
    ]
    corrected_entries = build_corrected_entries(corrections, known_work_entries, store)
    assert [
        (
            list(corrected_entry.entry.addresses_by_page_key),
            corrected_entry.entry.partial_addresses_by_page_key,
        )
        for corrected_entry in corrected_entries
        if corrected_entry.entry is not None
    ] == [
        (["mal:anime:1", "kitsu:anime:1"], {}),
        (["mal:anime:9"], {"kitsu:anime:1": KITSU_ONE}),
        (["kitsu:anime:2"], {"kitsu:anime:1": KITSU_ONE}),
    ]


def test_build_corrected_entries_added_page_joins_entry(
    store, known_work_entries
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:9",
            page_key="anilist:anime:9",
            address="https://anilist.co/anime/9",
            placement_word="work 1",
            is_added_page=True,
            reason="review answer",
        )
    ]
    [corrected_entry] = build_corrected_entries(corrections, known_work_entries, store)
    assert (
        corrected_entry.seed_entry_reference_page,
        corrected_entry.entry.addresses_by_page_key,
    ) == (
        "mal:anime:9",
        {"mal:anime:9": TARGET_MAL, "anilist:anime:9": "https://anilist.co/anime/9"},
    )


def test_build_corrected_entries_added_partial_source_joins_partial_sources(
    store, known_work_entries
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:9",
            page_key="anilist:anime:9",
            address="https://anilist.co/anime/9",
            placement_word=None,
            is_added_page=True,
            partial_entry_reference_pages=("mal:anime:9",),
            reason="review answer",
        )
    ]
    [corrected_entry] = build_corrected_entries(corrections, known_work_entries, store)
    assert (
        corrected_entry.entry.addresses_by_page_key,
        corrected_entry.entry.partial_addresses_by_page_key,
    ) == (
        {"mal:anime:9": TARGET_MAL},
        {"anilist:anime:9": "https://anilist.co/anime/9"},
    )


def test_build_corrected_entries_added_page_moved_joins_target_only(
    store, known_work_entries
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:9",
            page_key="anilist:anime:9",
            address="https://anilist.co/anime/9",
            placement_word="work 1",
            is_added_page=True,
            target_entry_reference_page="mal:anime:1",
            reason="review answer",
        )
    ]
    assert {
        corrected_entry.seed_entry_reference_page: list(
            corrected_entry.entry.addresses_by_page_key
        )
        for corrected_entry in build_corrected_entries(
            corrections, known_work_entries, store
        )
        if corrected_entry.entry is not None
    } == {
        "mal:anime:9": ["mal:anime:9"],
        "mal:anime:1": [
            "mal:anime:1",
            "kitsu:anime:1",
            "kitsu:anime:2",
            "anilist:anime:9",
        ],
    }


def test_build_corrected_entries_work_pages_become_new_entry_from_trusted_page(
    entry, store, known_work_entries
) -> None:
    store.add_pages(
        _build_page(
            KITSU_TWO, title="Show: The Movie", type="MOVIE", year=2021, season="FALL"
        )
    )
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="kitsu:anime:2",
            address=KITSU_TWO,
            placement_word="work 2",
            new_entry_key="mal:anime:1 work 2",
            reason="review answer",
        )
    ]
    assert build_corrected_entries(corrections, known_work_entries, store)[
        1
    ] == CorrectedEntry(
        seed_entry_reference_page=None,
        entry=WorkEntry(
            title="Show: The Movie",
            type="MOVIE",
            year=2021,
            season="FALL",
            addresses_by_page_key={"kitsu:anime:2": KITSU_TWO},
        ),
        new_entry_key="mal:anime:1 work 2",
    )


def test_build_corrected_entries_page_without_details_new_entry_takes_entry_title(
    entry, store, known_work_entries, caplog
) -> None:
    ann = "https://animenewsnetwork.com/encyclopedia/anime.php?id=5"
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:1",
            page_key="ann:anime:5",
            address=ann,
            placement_word="other work",
            new_entry_key="mal:anime:1 ann:anime:5",
            reason="review answer",
        )
    ]
    assert build_corrected_entries(corrections, known_work_entries, store)[
        1
    ] == CorrectedEntry(
        seed_entry_reference_page=None,
        entry=WorkEntry(
            title="Show", type="UNKNOWN", addresses_by_page_key={"ann:anime:5": ann}
        ),
        new_entry_key="mal:anime:1 ann:anime:5",
    )
    assert "ann:anime:5" in caplog.text


def test_build_corrected_entries_entry_missing_from_seed_raises(
    store, known_work_entries
) -> None:
    correction = SeedCorrection(
        entry_reference_page="mal:anime:404",
        page_key="kitsu:anime:1",
        address=KITSU_ONE,
        placement_word="other work",
        reason="review answer",
    )
    with pytest.raises(UnknownSeedEntryError):
        build_corrected_entries([correction], known_work_entries, store)


CUE_ANN = "https://animenewsnetwork.com/encyclopedia/anime.php?id=24629"
CUE_MAL = "https://myanimelist.net/anime/43735"
CUE_KITSU = "https://kitsu.app/anime/44979"


@pytest.fixture
def split_work_entries() -> KnownWorkEntriesFromSeed:
    return KnownWorkEntriesFromSeed(
        [
            _build_seed_entry("CUE!", CUE_ANN),
            _build_seed_entry("Cue!", CUE_MAL, CUE_KITSU),
        ]
    )


def test_build_corrected_entries_entry_left_without_pages_gives_no_entry(
    split_work_entries, store
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="ann:anime:24629",
            page_key="ann:anime:24629",
            address=CUE_ANN,
            placement_word="work 1",
            target_entry_reference_page="mal:anime:43735",
            reason="review answer",
        )
    ]
    corrected_entries = build_corrected_entries(corrections, split_work_entries, store)
    assert corrected_entries[0] == CorrectedEntry(
        seed_entry_reference_page="ann:anime:24629", entry=None
    )
    assert corrected_entries[1].entry is not None
    assert list(corrected_entries[1].entry.addresses_by_page_key) == [
        "mal:anime:43735",
        "kitsu:anime:44979",
        "ann:anime:24629",
    ]


def test_build_corrected_entries_pages_of_two_entries_with_one_new_entry_key_form_one_entry(
    split_work_entries, store
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page=reference_page,
            page_key=page_key,
            address=address,
            placement_word="work 2",
            new_entry_key="mal:anime:43735 work 2",
            reason="review answer",
        )
        for reference_page, page_key, address in [
            ("ann:anime:24629", "ann:anime:24629", CUE_ANN),
            ("mal:anime:43735", "kitsu:anime:44979", CUE_KITSU),
        ]
    ]
    new_entries = [
        corrected_entry.entry
        for corrected_entry in build_corrected_entries(
            corrections, split_work_entries, store
        )
        if corrected_entry.seed_entry_reference_page is None
    ]
    assert [
        list(new_entry.addresses_by_page_key)
        for new_entry in new_entries
        if new_entry is not None
    ] == [["ann:anime:24629", "kitsu:anime:44979"]]


def test_build_corrected_entries_later_work_page_without_move_stays(
    split_work_entries, store
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page="mal:anime:43735",
            page_key="kitsu:anime:44979",
            address=CUE_KITSU,
            placement_word="work 2",
            reason="review answer",
        )
    ]
    [corrected_entry] = build_corrected_entries(corrections, split_work_entries, store)
    assert corrected_entry.entry is not None
    assert "kitsu:anime:44979" in corrected_entry.entry.addresses_by_page_key


def test_build_corrected_entries_new_entry_without_details_takes_most_trusted_entry_title(
    split_work_entries, store
) -> None:
    corrections = [
        SeedCorrection(
            entry_reference_page=reference_page,
            page_key=page_key,
            address=address,
            placement_word="work 2",
            new_entry_key="mal:anime:43735 work 2",
            reason="review answer",
        )
        for reference_page, page_key, address in [
            ("ann:anime:24629", "ann:anime:24629", CUE_ANN),
            ("mal:anime:43735", "kitsu:anime:44979", CUE_KITSU),
        ]
    ]
    [new_entry] = [
        corrected_entry.entry
        for corrected_entry in build_corrected_entries(
            corrections, split_work_entries, store
        )
        if corrected_entry.seed_entry_reference_page is None
    ]
    assert new_entry is not None
    assert new_entry.title == "Cue!"


@pytest.fixture
def anime_id_entries() -> KnownWorkEntriesFromSeed:
    return KnownWorkEntriesFromSeed(
        [
            _build_seed_entry("Show", KITSU_FIVE),
            _build_seed_entry("Show Movie", TARGET_MAL),
            _build_seed_entry("Show Special", KITSU_SIX),
        ]
    )


def _build_added_page_correction(**placement) -> SeedCorrection:
    return SeedCorrection(
        **{
            "entry_reference_page": "kitsu:anime:5",
            "page_key": "anilist:anime:5",
            "address": ADDED_ANILIST,
            "placement_word": "work 1",
            "is_added_page": True,
            "reason": "CHECKS_PASSED",
        }
        | placement
    )


def _mark_corrections(corrections, anime_id_entries, store) -> list[SeedCorrection]:
    return mark_anime_id_pages(
        corrections, build_corrected_entries(corrections, anime_id_entries, store)
    )


def test_mark_anime_id_pages_added_page_giving_entry_anime_id_marked(
    anime_id_entries, store
) -> None:
    [correction] = _mark_corrections(
        [_build_added_page_correction()], anime_id_entries, store
    )
    assert correction.is_anime_id_page


def test_mark_anime_id_pages_mal_page_moved_into_entry_unmarks_added_page(
    anime_id_entries, store
) -> None:
    moved_mal_correction = SeedCorrection(
        entry_reference_page="mal:anime:9",
        page_key="mal:anime:9",
        address=TARGET_MAL,
        placement_word="work 1",
        target_entry_reference_page="kitsu:anime:5",
        reason="review answer",
    )
    corrections = [
        _build_added_page_correction(is_anime_id_page=True),
        moved_mal_correction,
    ]
    assert _mark_corrections(corrections, anime_id_entries, store) == [
        _build_added_page_correction(),
        moved_mal_correction,
    ]


def test_mark_anime_id_pages_added_page_moved_to_seed_entry_marked(
    anime_id_entries, store
) -> None:
    [correction] = _mark_corrections(
        [_build_added_page_correction(target_entry_reference_page="kitsu:anime:6")],
        anime_id_entries,
        store,
    )
    assert correction.is_anime_id_page


def test_mark_anime_id_pages_added_page_in_new_entry_not_marked(
    anime_id_entries, store
) -> None:
    [correction] = _mark_corrections(
        [
            _build_added_page_correction(
                new_entry_key="kitsu:anime:5 work 2", is_anime_id_page=True
            )
        ],
        anime_id_entries,
        store,
    )
    assert not correction.is_anime_id_page


def test_mark_anime_id_pages_entry_holding_mal_page_leaves_added_page_unmarked(
    anime_id_entries, store
) -> None:
    [correction] = _mark_corrections(
        [
            _build_added_page_correction(
                entry_reference_page="mal:anime:9", is_anime_id_page=True
            )
        ],
        anime_id_entries,
        store,
    )
    assert not correction.is_anime_id_page


def _build_moved_page_correction(target_entry_reference_page: str) -> SeedCorrection:
    return SeedCorrection(
        entry_reference_page="kitsu:anime:5",
        page_key="kitsu:anime:5",
        address=KITSU_FIVE,
        placement_word="other work",
        target_entry_reference_page=target_entry_reference_page,
        reason="review answer",
    )


def _read_pages_by_entry(corrected_entries) -> dict:
    return {
        (corrected_entry.seed_entry_reference_page, corrected_entry.new_entry_key): None
        if corrected_entry.entry is None
        else list(corrected_entry.entry.addresses_by_page_key)
        for corrected_entry in corrected_entries
    }


def test_build_corrected_entries_page_moved_by_both_passes_ends_in_one_entry(
    anime_id_entries, store
) -> None:
    corrections = merge_corrections(
        [_build_moved_page_correction("mal:anime:9")],
        [_build_moved_page_correction("kitsu:anime:6")],
    )
    pages_by_entry = _read_pages_by_entry(
        build_corrected_entries(corrections, anime_id_entries, store)
    )
    assert [
        entry_name
        for entry_name, page_keys in pages_by_entry.items()
        if page_keys and "kitsu:anime:5" in page_keys
    ] == [("kitsu:anime:6", None)]


def test_build_corrected_entries_any_correction_order_gives_same_entries(
    anime_id_entries, store
) -> None:
    corrections = [
        _build_added_page_correction(),
        SeedCorrection(
            entry_reference_page="mal:anime:9",
            page_key="mal:anime:9",
            address=TARGET_MAL,
            placement_word="work 1",
            target_entry_reference_page="kitsu:anime:5",
            reason="review answer",
        ),
        SeedCorrection(
            entry_reference_page="kitsu:anime:6",
            page_key="kitsu:anime:6",
            address=KITSU_SIX,
            placement_word="work 2",
            new_entry_key="kitsu:anime:6 work 2",
            reason="review answer",
        ),
    ]
    entries_by_order = [
        _read_pages_by_entry(build_corrected_entries(order, anime_id_entries, store))
        for order in itertools.permutations(corrections)
    ]
    assert all(entries == entries_by_order[0] for entries in entries_by_order)
