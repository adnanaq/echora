import json
import logging

import pytest
from seed_cleaning.group_placement import correct_entry_groups
from seed_cleaning.linked_page_additions import (
    combine_linked_page_corrections,
    correct_linked_pages,
    correct_searched_pages,
    find_entries_without_mal_page,
    find_linking_seed_entries,
    group_linked_pages_by_current_key,
    list_entries_with_placed_pages,
    rename_linked_pages_to_current_keys,
)
from seed_cleaning.models import (
    CorrectedEntry,
    EntryGroup,
    LinkedPageCorrections,
    LinkingSeedEntry,
    SeedCorrection,
)
from work_matching import (
    KnownWorkEntriesFromSeed,
    LinkingEntryDetails,
    ProviderPage,
    ProviderPageStore,
    ReviewFile,
    WorkEntry,
    index_unsettled_case_names,
)

BOXER_ANILIST = "https://anilist.co/anime/163794"
BOXER_MAL = "https://myanimelist.net/anime/65144"
YAMATO_ANILIST = "https://anilist.co/anime/182615"
YAMATO_ANIDB = "https://anidb.net/anime/18902"
YAMATO_MAL = "https://myanimelist.net/anime/65124"
MORI_NO_YOUSEI_KITSU = "https://kitsu.app/anime/40741"


def _seed_entry(title: str, work_type: str, *addresses: str) -> dict:
    return {
        "title": title,
        "type": work_type,
        "sources": list(addresses),
        "animeSeason": {"season": "UNDEFINED"},
    }


BOXER_SEED_ENTRY = _seed_entry("The Boxer", "TV", BOXER_ANILIST)
YAMATO_SEED_ENTRY = _seed_entry(
    "Space Battleship Yamato Movie (New)", "MOVIE", YAMATO_ANIDB, YAMATO_ANILIST
)
MORI_NO_YOUSEI_SEED_ENTRY = _seed_entry(
    "Mori no Yousei: Kinoko no Musume", "TV", MORI_NO_YOUSEI_KITSU
)


def _page(address: str, *linked_addresses: str, **details) -> ProviderPage:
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
        [BOXER_SEED_ENTRY, YAMATO_SEED_ENTRY, MORI_NO_YOUSEI_SEED_ENTRY]
    )


@pytest.fixture
def store(tmp_path) -> ProviderPageStore:
    return ProviderPageStore(tmp_path / "provider_pages.jsonl")


@pytest.fixture
def review_file(tmp_path) -> ReviewFile:
    return ReviewFile(tmp_path / "review.jsonl")


def _unchanged(known_work_entries: KnownWorkEntriesFromSeed) -> list[CorrectedEntry]:
    return [
        CorrectedEntry(entry.reference_page_key, entry) for entry in known_work_entries
    ]


def _correct(
    known_work_entries: KnownWorkEntriesFromSeed,
    store: ProviderPageStore,
    review_file: ReviewFile,
) -> LinkedPageCorrections:
    return correct_linked_pages(
        find_linking_seed_entries(
            _unchanged(known_work_entries), store, known_work_entries
        ),
        store,
        known_work_entries,
        review_file,
    )


def test_correct_linked_pages_slug_of_held_page_not_added(
    store, known_work_entries, review_file
) -> None:
    kitsu_slug = "https://kitsu.app/anime/mori-no-yousei-kinoko-no-musume"
    store.add_pages(
        _page(BOXER_ANILIST, kitsu_slug),
        _page(kitsu_slug, type="TV", sources=[kitsu_slug, MORI_NO_YOUSEI_KITSU]),
    )
    linked_page_corrections = _correct(known_work_entries, store, review_file)
    assert (
        linked_page_corrections.corrections,
        linked_page_corrections.review_cases,
        linked_page_corrections.held_page_keys,
    ) == ((), (), ("kitsu:anime:40741",))


def test_correct_linked_pages_slug_of_unheld_page_added_under_number(
    store, known_work_entries, review_file
) -> None:
    kitsu_slug = "https://kitsu.app/anime/the-boxer"
    store.add_pages(
        _page(BOXER_ANILIST, kitsu_slug),
        _page(
            kitsu_slug, type="TV", sources=[kitsu_slug, "https://kitsu.app/anime/51119"]
        ),
    )
    [correction] = _correct(known_work_entries, store, review_file).corrections
    assert (correction.page_key, correction.address) == (
        "kitsu:anime:51119",
        "https://kitsu.app/anime/51119",
    )


def test_correct_linked_pages_two_spellings_from_two_entries_decided_together(
    store, known_work_entries, review_file
) -> None:
    kitsu_slug = "https://kitsu.app/anime/the-boxer"
    kitsu_number = "https://kitsu.app/anime/51119"
    store.add_pages(
        _page(BOXER_ANILIST, kitsu_slug),
        _page(YAMATO_ANILIST, kitsu_number),
        _page(kitsu_slug, type="TV", sources=[kitsu_slug, kitsu_number]),
        _page(kitsu_number, type="TV"),
    )
    linked_page_corrections = _correct(known_work_entries, store, review_file)
    [review_case] = linked_page_corrections.review_cases
    assert (linked_page_corrections.corrections, review_case.case_name) == (
        (),
        "linked page: kitsu:anime:51119 from anilist:anime:163794 anilist:anime:182615",
    )


def test_find_entries_without_mal_page_keeps_entries_lacking_mal(
    known_work_entries,
) -> None:
    entries = [
        *known_work_entries,
        WorkEntry.read_seed_entry(_seed_entry("Mal", "TV", YAMATO_MAL)),
    ]
    assert [entry.title for entry in find_entries_without_mal_page(entries)] == [
        "The Boxer",
        "Space Battleship Yamato Movie (New)",
        "Mori no Yousei: Kinoko no Musume",
    ]


def test_list_entries_with_placed_pages_corrected_entry_replaces_seed_entry(
    store, known_work_entries, review_file
) -> None:
    doubled_entry = WorkEntry.read_seed_entry(
        _seed_entry("The Boxer", "TV", BOXER_ANILIST, "https://anilist.co/anime/9")
    )
    store.add_pages(
        _page(BOXER_ANILIST, sources=[BOXER_ANILIST, "https://anilist.co/anime/9"]),
        _page("https://anilist.co/anime/9"),
    )
    works = KnownWorkEntriesFromSeed(
        [
            _seed_entry("The Boxer", "TV", BOXER_ANILIST, "https://anilist.co/anime/9"),
            YAMATO_SEED_ENTRY,
        ]
    )
    doubled_corrections = correct_entry_groups(
        [EntryGroup((doubled_entry,))], store, works, review_file
    )
    placed_entries = list_entries_with_placed_pages(
        list(works),
        doubled_corrections.corrections,
        index_unsettled_case_names(doubled_corrections.review_cases),
        works,
        store,
    )
    assert [
        (placed.seed_entry_reference_page, list(placed.entry.addresses_by_page_key))
        for placed in placed_entries
    ] == [
        ("anilist:anime:163794", ["anilist:anime:9"]),
        ("anilist:anime:182615", ["anidb:anime:18902", "anilist:anime:182615"]),
    ]


def test_list_entries_with_placed_pages_entry_with_open_case_left_out(
    store, review_file
) -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _seed_entry(
                "Show", "TV", "https://kitsu.app/anime/1", "https://kitsu.app/anime/2"
            ),
            BOXER_SEED_ENTRY,
        ]
    )
    doubled_corrections = correct_entry_groups(
        [EntryGroup((next(iter(works)),))], store, works, review_file
    )
    placed_entries = list_entries_with_placed_pages(
        list(works),
        doubled_corrections.corrections,
        index_unsettled_case_names(doubled_corrections.review_cases),
        works,
        store,
    )
    assert [placed.seed_entry_reference_page for placed in placed_entries] == [
        "anilist:anime:163794"
    ]


def test_find_linking_seed_entries_groups_entries_linking_each_unheld_page(
    store, known_work_entries
) -> None:
    store.add_pages(
        _page(BOXER_ANILIST, BOXER_MAL),
        _page(YAMATO_ANILIST, BOXER_MAL, YAMATO_ANIDB),
        _page(
            MORI_NO_YOUSEI_KITSU,
            "https://animenewsnetwork.com/encyclopedia/anime.php?id=1",
        ),
    )
    linked_pages = find_linking_seed_entries(
        _unchanged(known_work_entries), store, known_work_entries
    )
    assert {
        key: [linking.seed_entry_reference_page for linking in linkings]
        for key, linkings in linked_pages.items()
    } == {"mal:anime:65144": ["anilist:anime:163794", "anilist:anime:182615"]}


def test_find_linking_seed_entries_new_entry_links_nothing(
    store, known_work_entries
) -> None:
    store.add_pages(_page(BOXER_ANILIST, BOXER_MAL))
    new_entry = CorrectedEntry(None, WorkEntry.read_seed_entry(BOXER_SEED_ENTRY))
    assert find_linking_seed_entries([new_entry], store, known_work_entries) == {}


def test_correct_linked_pages_page_passing_checks_added_to_entry(
    store, known_work_entries, review_file
) -> None:
    store.add_pages(
        _page(BOXER_ANILIST, BOXER_MAL, episode_count=12),
        _page(BOXER_MAL, type="TV"),
    )
    linked_page_corrections = _correct(known_work_entries, store, review_file)
    assert linked_page_corrections.corrections == (
        SeedCorrection(
            entry_reference_page="anilist:anime:163794",
            page_key="mal:anime:65144",
            address=BOXER_MAL,
            placement_word="work 1",
            is_added_page=True,
            reason="CHECKS_PASSED",
        ),
    )
    assert linked_page_corrections.review_cases == ()


def test_correct_linked_pages_page_not_stored_waits_for_fetch(
    store, known_work_entries, review_file
) -> None:
    store.add_pages(_page(BOXER_ANILIST, BOXER_MAL))
    linked_page_corrections = _correct(known_work_entries, store, review_file)
    assert (
        linked_page_corrections.corrections,
        linked_page_corrections.waiting_page_keys,
    ) == ((), ("mal:anime:65144",))


def test_correct_linked_pages_dead_page_not_added(
    store, known_work_entries, review_file
) -> None:
    store.add_pages(
        _page(MORI_NO_YOUSEI_KITSU, "https://myanimelist.net/anime/35362"),
        ProviderPage.build_dead_page("https://myanimelist.net/anime/35362"),
    )
    linked_page_corrections = _correct(known_work_entries, store, review_file)
    assert (
        linked_page_corrections.corrections,
        linked_page_corrections.review_cases,
        linked_page_corrections.not_found_page_keys,
    ) == ((), (), ("mal:anime:35362",))


def test_correct_linked_pages_page_needing_person_becomes_review_case(
    store, known_work_entries, review_file
) -> None:
    store.add_pages(
        _page(BOXER_ANILIST, BOXER_MAL, episode_count=12),
        _page(BOXER_MAL, type="TV", episode_count=1),
    )
    linked_page_corrections = _correct(known_work_entries, store, review_file)
    [review_case] = linked_page_corrections.review_cases
    assert (linked_page_corrections.corrections, review_case.case_name) == (
        (),
        "linked page: mal:anime:65144 from anilist:anime:163794",
    )


def test_correct_linked_pages_kept_answer_adds_partial_source(
    tmp_path, store, known_work_entries
) -> None:
    review_path = tmp_path / "review.jsonl"
    review_path.write_text(
        json.dumps(
            {
                "case_name": "linked page: mal:anime:65144 from anilist:anime:163794",
                "answer": {"mal:anime:65144": "add as partial"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    store.add_pages(
        _page(BOXER_ANILIST, BOXER_MAL, episode_count=12),
        _page(BOXER_MAL, type="TV", episode_count=1),
    )
    [correction] = _correct(
        known_work_entries, store, ReviewFile(review_path)
    ).corrections
    assert (
        correction.is_added_page,
        correction.placement_word,
        correction.partial_entry_reference_pages,
        correction.reason,
    ) == (True, None, ("anilist:anime:163794",), "review answer")


def test_correct_linked_pages_answers_adding_two_pages_of_provider_add_neither(
    tmp_path, store, known_work_entries, caplog
) -> None:
    other_mal = "https://myanimelist.net/anime/65145"
    review_path = tmp_path / "review.jsonl"
    review_path.write_text(
        "".join(
            json.dumps(
                {
                    "case_name": f"linked page: {key} from anilist:anime:163794",
                    "answer": {key: "add"},
                }
            )
            + "\n"
            for key in ("mal:anime:65144", "mal:anime:65145")
        ),
        encoding="utf-8",
    )
    store.add_pages(
        _page(BOXER_ANILIST, BOXER_MAL, other_mal),
        _page(BOXER_MAL, type="TV"),
        _page(other_mal, type="TV"),
    )
    with caplog.at_level(logging.WARNING):
        linked_page_corrections = _correct(
            known_work_entries, store, ReviewFile(review_path)
        )
    assert (
        linked_page_corrections.corrections,
        linked_page_corrections.conflicting_page_keys,
    ) == ((), ("mal:anime:65144", "mal:anime:65145"))
    assert "anilist:anime:163794" in caplog.text


def _linking_seed_entry(address: str, *linked_page_keys: str) -> LinkingSeedEntry:
    entry = WorkEntry.read_seed_entry(
        {"title": "Show", "type": "TV", "sources": [address]}
    )
    return LinkingSeedEntry(
        entry.reference_page_key,
        LinkingEntryDetails(entry, None, frozenset(linked_page_keys)),
    )


@pytest.fixture
def linked_page_groups_store(tmp_path) -> ProviderPageStore:
    kitsu_slug = "https://kitsu.app/anime/the-boxer"
    kitsu_number = "https://kitsu.app/anime/51119"
    store = ProviderPageStore(tmp_path / "provider_pages.jsonl")
    store.add_pages(
        ProviderPage.read_canonical_record(
            kitsu_slug, {"title": "Show", "sources": [kitsu_slug, kitsu_number]}
        ),
        ProviderPage.read_canonical_record(kitsu_number, {"title": "Show"}),
    )
    return store


def test_group_linked_pages_by_current_key_two_spellings_form_one_group(
    linked_page_groups_store,
) -> None:
    boxer = _linking_seed_entry(BOXER_ANILIST, "kitsu:anime:the-boxer")
    yamato = _linking_seed_entry(YAMATO_ANILIST, "kitsu:anime:51119")
    groups, waiting_page_keys = group_linked_pages_by_current_key(
        {"kitsu:anime:the-boxer": [boxer], "kitsu:anime:51119": [yamato]},
        linked_page_groups_store,
    )
    [(page, linking_seed_entries)] = groups.values()
    assert (list(groups), page.key, waiting_page_keys) == (
        ["kitsu:anime:51119"],
        "kitsu:anime:51119",
        (),
    )
    assert [
        linking_seed_entry.seed_entry_reference_page
        for linking_seed_entry in linking_seed_entries
    ] == ["anilist:anime:163794", "anilist:anime:182615"]


def test_group_linked_pages_by_current_key_page_not_stored_waits(
    linked_page_groups_store,
) -> None:
    boxer = _linking_seed_entry(BOXER_ANILIST, "mal:anime:65144")
    groups, waiting_page_keys = group_linked_pages_by_current_key(
        {"mal:anime:65144": [boxer]}, linked_page_groups_store
    )
    assert (groups, waiting_page_keys) == ({}, ("mal:anime:65144",))


def test_rename_linked_pages_to_current_keys_unfetched_pages_keep_spelling() -> None:
    boxer = _linking_seed_entry(
        BOXER_ANILIST, "kitsu:anime:the-boxer", "mal:anime:65144"
    )
    renamed = rename_linked_pages_to_current_keys(
        boxer, {"kitsu:anime:the-boxer": "kitsu:anime:51119"}
    )
    assert renamed.entry_details.linked_page_keys == frozenset(
        {"kitsu:anime:51119", "mal:anime:65144"}
    )
    assert renamed.seed_entry_reference_page == boxer.seed_entry_reference_page


def test_group_linked_pages_by_current_key_waiting_page_keys_sorted(
    linked_page_groups_store,
) -> None:
    boxer = _linking_seed_entry(BOXER_ANILIST, "mal:anime:9", "mal:anime:10")
    _, waiting_page_keys = group_linked_pages_by_current_key(
        {"mal:anime:9": [boxer], "mal:anime:10": [boxer]}, linked_page_groups_store
    )
    assert waiting_page_keys == ("mal:anime:10", "mal:anime:9")


TOWER_MAL = "https://myanimelist.net/anime/101"
TOWER_SCHEDULE = "https://animeschedule.net/anime/tower"
TOWER_SPECIAL_ANILIST = "https://anilist.co/anime/202"
TOWER_SPECIAL_SCHEDULE = "https://animeschedule.net/anime/tower-special"
TOWER_SPECIAL_MOVE = SeedCorrection(
    entry_reference_page="anilist:anime:202",
    page_key="anilist:anime:202",
    address=TOWER_SPECIAL_ANILIST,
    placement_word="other work",
    target_entry_reference_page="mal:anime:101",
    reason="review answer",
)


def _searched_page(address: str, searched_by_address: str, **details) -> ProviderPage:
    return ProviderPage.read_canonical_record(
        address, {"title": "Tower", "type": "TV"} | details, searched_by_address
    )


@pytest.fixture
def tower_works() -> KnownWorkEntriesFromSeed:
    return KnownWorkEntriesFromSeed(
        [
            _seed_entry("Tower", "TV", TOWER_MAL),
            _seed_entry("Tower Special", "TV", TOWER_SPECIAL_ANILIST),
        ]
    )


def _review_reasons(linked_page_corrections: LinkedPageCorrections) -> list[tuple]:
    return [
        (review_case.case_name.split()[2], review_case.reasons)
        for review_case in linked_page_corrections.review_cases
    ]


def test_correct_searched_pages_page_passing_checks_added_to_entry(
    store, tower_works, review_file
) -> None:
    store.add_pages(_searched_page(TOWER_SCHEDULE, TOWER_MAL))
    assert correct_searched_pages(
        [], {}, tower_works, store, review_file
    ).corrections == (
        SeedCorrection(
            entry_reference_page="mal:anime:101",
            page_key="animeschedule:anime:tower",
            address=TOWER_SCHEDULE,
            placement_word="work 1",
            is_added_page=True,
            reason="CHECKS_PASSED",
        ),
    )


def test_correct_searched_pages_type_differs_sent_to_review(
    store, tower_works, review_file
) -> None:
    store.add_pages(_searched_page(TOWER_SCHEDULE, TOWER_MAL, type="MOVIE"))
    searched_page_corrections = correct_searched_pages(
        [], {}, tower_works, store, review_file
    )
    assert (
        searched_page_corrections.corrections,
        _review_reasons(searched_page_corrections),
    ) == ((), [("animeschedule:anime:tower", ("DETAILS_DIFFER",))])


def test_correct_searched_pages_page_found_by_two_entries_sent_to_review(
    store, tower_works, review_file
) -> None:
    store.add_pages(
        _searched_page(TOWER_SCHEDULE, TOWER_MAL),
        _searched_page(TOWER_SCHEDULE, TOWER_SPECIAL_ANILIST),
    )
    assert _review_reasons(
        correct_searched_pages([], {}, tower_works, store, review_file)
    ) == [("animeschedule:anime:tower", ("SEVERAL_ENTRIES",))]


def test_correct_searched_pages_dead_page_counted_not_found(
    store, tower_works, review_file
) -> None:
    store.add_pages(
        ProviderPage.build_dead_page(TOWER_SCHEDULE, searched_by_address=TOWER_MAL)
    )
    searched_page_corrections = correct_searched_pages(
        [], {}, tower_works, store, review_file
    )
    assert (
        searched_page_corrections.corrections,
        searched_page_corrections.not_found_page_keys,
    ) == ((), ("animeschedule:anime:tower",))


def test_correct_searched_pages_page_follows_moved_page_into_entry(
    store, tower_works, review_file
) -> None:
    store.add_pages(_searched_page(TOWER_SPECIAL_SCHEDULE, TOWER_SPECIAL_ANILIST))
    [correction] = correct_searched_pages(
        [TOWER_SPECIAL_MOVE], {}, tower_works, store, review_file
    ).corrections
    assert (correction.entry_reference_page, correction.page_key) == (
        "mal:anime:101",
        "animeschedule:anime:tower-special",
    )


def test_correct_searched_pages_merged_work_with_two_pages_sent_to_review(
    store, tower_works, review_file
) -> None:
    store.add_pages(
        _searched_page(TOWER_SCHEDULE, TOWER_MAL),
        _searched_page(TOWER_SPECIAL_SCHEDULE, TOWER_SPECIAL_ANILIST),
    )
    searched_page_corrections = correct_searched_pages(
        [TOWER_SPECIAL_MOVE], {}, tower_works, store, review_file
    )
    assert (
        searched_page_corrections.corrections,
        _review_reasons(searched_page_corrections),
    ) == (
        (),
        [
            ("animeschedule:anime:tower", ("SEVERAL_PAGES_OF_PROVIDER",)),
            ("animeschedule:anime:tower-special", ("SEVERAL_PAGES_OF_PROVIDER",)),
        ],
    )


def test_correct_searched_pages_new_entry_from_answer_left_out(
    store, tower_works, review_file
) -> None:
    store.add_pages(_searched_page(TOWER_SPECIAL_SCHEDULE, TOWER_SPECIAL_ANILIST))
    new_entry_move = TOWER_SPECIAL_MOVE.model_copy(
        update={
            "placement_word": "work 2",
            "target_entry_reference_page": None,
            "new_entry_key": "anilist:anime:202 work 2",
        }
    )
    assert (
        correct_searched_pages(
            [new_entry_move], {}, tower_works, store, review_file
        ).corrections
        == ()
    )


def test_correct_searched_pages_entry_with_open_case_left_out(
    store, review_file
) -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _seed_entry(
                "Tower",
                "TV",
                TOWER_MAL,
                "https://kitsu.app/anime/1",
                "https://kitsu.app/anime/2",
            )
        ]
    )
    store.add_pages(_searched_page(TOWER_SCHEDULE, TOWER_MAL))
    open_cases = correct_entry_groups(
        [EntryGroup(tuple(works))], store, works, review_file
    ).review_cases
    searched_page_corrections = correct_searched_pages(
        [], index_unsettled_case_names(open_cases), works, store, review_file
    )
    assert (
        searched_page_corrections.corrections,
        searched_page_corrections.review_cases,
    ) == ((), ())


def test_list_entries_with_placed_pages_case_naming_entry_by_other_page_left_out(
    store, review_file
) -> None:
    works = KnownWorkEntriesFromSeed(
        [
            _seed_entry(
                "Show", "TV", "https://kitsu.app/anime/1", "https://kitsu.app/anime/2"
            ),
            BOXER_SEED_ENTRY,
        ]
    )
    doubled_corrections = correct_entry_groups(
        [EntryGroup((next(iter(works)),))], store, works, review_file
    )
    [open_case] = doubled_corrections.review_cases
    renamed_case = open_case.model_copy(
        update={"entries": {"kitsu:anime:2": next(iter(open_case.entries.values()))}}
    )
    placed_entries = list_entries_with_placed_pages(
        list(works),
        doubled_corrections.corrections,
        index_unsettled_case_names([renamed_case]),
        works,
        store,
    )
    assert [placed.seed_entry_reference_page for placed in placed_entries] == [
        "anilist:anime:163794"
    ]


def test_combine_linked_page_corrections_items_kept_in_step_order() -> None:
    linked_page_step = LinkedPageCorrections(
        corrections=(),
        review_cases=(),
        waiting_page_keys=("mal:anime:9",),
        not_found_page_keys=("mal:anime:8",),
        conflicting_page_keys=("kitsu:anime:7",),
    )
    searched_page_step = LinkedPageCorrections(
        corrections=(TOWER_SPECIAL_MOVE,),
        review_cases=(),
        waiting_page_keys=(),
        not_found_page_keys=("animeschedule:anime:tower",),
        held_page_keys=("animeschedule:anime:tower-special",),
    )
    assert combine_linked_page_corrections(
        linked_page_step, searched_page_step
    ) == LinkedPageCorrections(
        corrections=(TOWER_SPECIAL_MOVE,),
        review_cases=(),
        waiting_page_keys=("mal:anime:9",),
        not_found_page_keys=("mal:anime:8", "animeschedule:anime:tower"),
        held_page_keys=("animeschedule:anime:tower-special",),
        conflicting_page_keys=("kitsu:anime:7",),
    )
