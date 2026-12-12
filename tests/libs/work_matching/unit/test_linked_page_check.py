import pytest
from pydantic import JsonValue
from work_matching.answer_words import SKIP_ANSWER
from work_matching.errors import NoLinkingEntryError
from work_matching.known_work_entries_from_seed import KnownWorkEntriesFromSeed
from work_matching.linked_page_check import (
    check_linked_page_answer,
    decide_linked_page,
    find_entry_episode_count,
    find_unheld_linked_page_keys,
    find_unheld_searched_page_keys,
    read_linked_page_answer,
    suggest_linked_page_answer,
)
from work_matching.models import (
    LinkedPageAddition,
    LinkedPageAnswerRule,
    LinkedPageDecision,
    LinkedPageOutcome,
    LinkedPageReason,
    LinkingEntryDetails,
)
from work_matching.provider_page import ProviderPage
from work_matching.work_entry import WorkEntry

LINKED_PROVIDERS = frozenset({"mal", "anilist", "kitsu", "anidb"})

YAMATO_SEED_ENTRY = {
    "sources": [
        "https://anidb.net/anime/18902",
        "https://anilist.co/anime/182615",
        "https://anime-planet.com/anime/space-battleship-yamato-movie-new",
    ],
    "title": "Space Battleship Yamato Movie (New)",
    "type": "MOVIE",
    "animeSeason": {"season": "UNDEFINED"},
}
BOXER_SEED_ENTRY = {
    "sources": ["https://anilist.co/anime/163794"],
    "title": "The Boxer",
    "type": "TV",
    "animeSeason": {"season": "UNDEFINED"},
}
MORI_NO_YOUSEI_SEED_ENTRY = {
    "sources": [
        "https://anidb.net/anime/13091",
        "https://anisearch.com/anime/12064",
        "https://kitsu.app/anime/40741",
    ],
    "title": "Mori no Yousei: Kinoko no Musume",
    "type": "TV",
    "animeSeason": {"season": "UNDEFINED"},
}
DOUKYUUSEI_SEED_ENTRY = {
    "sources": [
        "https://animenewsnetwork.com/encyclopedia/anime.php?id=2125",
        "https://myanimelist.net/anime/3558",
    ],
    "title": "Doukyuusei: Natsu no Owari ni",
    "type": "OVA",
    "animeSeason": {"season": "SUMMER", "year": 1994},
}

YAMATO_ANILIST_PAGE = ProviderPage(
    key="anilist:anime:182615",
    address="https://anilist.co/anime/182615",
    titles=("Uchuu Senkan Yamato √2199",),
    type="MOVIE",
    episode_count=1,
    linked_page_keys=("mal:anime:65124",),
)
YAMATO_MAL_PAGE = ProviderPage(
    key="mal:anime:65124",
    address="https://myanimelist.net/anime/65124",
    titles=("Uchuu Senkan Yamato √2199",),
    type="MOVIE",
    episode_count=1,
)
BOXER_ANILIST_PAGE = ProviderPage(
    key="anilist:anime:163794",
    address="https://anilist.co/anime/163794",
    titles=("The Boxer",),
    type="TV",
    episode_count=12,
    linked_page_keys=("mal:anime:65144",),
)
BOXER_MAL_PAGE = ProviderPage(
    key="mal:anime:65144",
    address="https://myanimelist.net/anime/65144",
    titles=("The Boxer",),
    type="TV",
)
MORI_NO_YOUSEI_KITSU_PAGE = ProviderPage(
    key="kitsu:anime:40741",
    address="https://kitsu.app/anime/40741",
    titles=("Mori no Yousei: Kinoko no Musume",),
    type="TV",
    linked_page_keys=("mal:anime:35362",),
)
DOUKYUUSEI_MAL_PAGE = ProviderPage(
    key="mal:anime:3558",
    address="https://myanimelist.net/anime/3558",
    titles=("Doukyuusei: Natsu no Owari ni",),
    type="OVA",
    year=1994,
    linked_page_keys=("anidb:anime:1159", "ann:anime:2125"),
)


@pytest.fixture(scope="module")
def known_work_entries() -> KnownWorkEntriesFromSeed:
    return KnownWorkEntriesFromSeed(
        [
            YAMATO_SEED_ENTRY,
            BOXER_SEED_ENTRY,
            MORI_NO_YOUSEI_SEED_ENTRY,
            DOUKYUUSEI_SEED_ENTRY,
        ]
    )


def _build_entry(seed_entry: dict) -> WorkEntry:
    return WorkEntry.read_seed_entry(seed_entry)


def _decide_page(
    page: ProviderPage,
    *entries: WorkEntry,
    entry_episode_count: int | None,
    other_linked_page_keys: frozenset[str] = frozenset(),
    known_work_entries: KnownWorkEntriesFromSeed | None = None,
) -> LinkedPageDecision:
    return decide_linked_page(
        page,
        [
            LinkingEntryDetails(
                entry,
                entry_episode_count,
                frozenset({page.current_key}) | other_linked_page_keys,
            )
            for entry in entries
        ],
        known_work_entries or KnownWorkEntriesFromSeed([]),
    )


def test_decide_linked_page_renamed_page_held_by_seed_entry_skipped(
    known_work_entries,
) -> None:
    kitsu_slug_page = ProviderPage(
        key="kitsu:anime:mori-no-yousei-kinoko-no-musume",
        address="https://kitsu.app/anime/mori-no-yousei-kinoko-no-musume",
        type="TV",
        renamed_to="kitsu:anime:40741",
    )
    decision = _decide_page(
        kitsu_slug_page,
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=12,
        known_work_entries=known_work_entries,
    )
    assert (decision.reason, decision.outcome, decision.page_key) == (
        LinkedPageReason.HELD_UNDER_OTHER_ADDRESS,
        LinkedPageOutcome.SKIP,
        "kitsu:anime:40741",
    )


def test_decide_linked_page_renamed_page_held_by_linking_entry_skipped() -> None:
    anilist_old_page = ProviderPage(
        key="anilist:anime:1",
        address="https://anilist.co/anime/1",
        type="TV",
        renamed_to="anilist:anime:163794",
    )
    decision = _decide_page(
        anilist_old_page, _build_entry(BOXER_SEED_ENTRY), entry_episode_count=12
    )
    assert decision.reason is LinkedPageReason.HELD_UNDER_OTHER_ADDRESS


def test_decide_linked_page_renamed_page_not_held_decided_under_current_key(
    known_work_entries,
) -> None:
    kitsu_slug_page = ProviderPage(
        key="kitsu:anime:the-boxer",
        address="https://kitsu.app/anime/the-boxer",
        type="TV",
        renamed_to="kitsu:anime:51119",
    )
    decision = _decide_page(
        kitsu_slug_page,
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=12,
        known_work_entries=known_work_entries,
    )
    assert (decision.outcome, decision.page_key) == (
        LinkedPageOutcome.ADD,
        "kitsu:anime:51119",
    )


def test_find_unheld_linked_page_keys_link_to_page_no_entry_holds_returned(
    known_work_entries,
) -> None:
    assert find_unheld_linked_page_keys(
        _build_entry(MORI_NO_YOUSEI_SEED_ENTRY),
        [MORI_NO_YOUSEI_KITSU_PAGE],
        known_work_entries,
        LINKED_PROVIDERS,
    ) == frozenset({"mal:anime:35362"})


def test_find_unheld_linked_page_keys_page_held_by_seed_entry_left_out(
    known_work_entries,
) -> None:
    page = BOXER_ANILIST_PAGE.model_copy(
        update={"linked_page_keys": ("anilist:anime:182615",)}
    )
    assert (
        find_unheld_linked_page_keys(
            _build_entry(BOXER_SEED_ENTRY),
            [page],
            known_work_entries,
            LINKED_PROVIDERS,
        )
        == frozenset()
    )


def test_find_unheld_linked_page_keys_provider_not_given_left_out(
    known_work_entries,
) -> None:
    assert find_unheld_linked_page_keys(
        _build_entry(DOUKYUUSEI_SEED_ENTRY),
        [DOUKYUUSEI_MAL_PAGE],
        known_work_entries,
        LINKED_PROVIDERS,
    ) == frozenset({"anidb:anime:1159"})


def test_find_unheld_linked_page_keys_manga_page_left_out(known_work_entries) -> None:
    page = MORI_NO_YOUSEI_KITSU_PAGE.model_copy(
        update={"linked_page_keys": ("anilist:manga:119534", "mal:anime:35362")}
    )
    assert find_unheld_linked_page_keys(
        _build_entry(MORI_NO_YOUSEI_SEED_ENTRY),
        [page],
        known_work_entries,
        LINKED_PROVIDERS,
    ) == frozenset({"mal:anime:35362"})


def test_find_unheld_linked_page_keys_link_to_entry_own_page_left_out(
    known_work_entries,
) -> None:
    entry = WorkEntry.read_seed_entry(
        {
            **BOXER_SEED_ENTRY,
            "sources": [
                *BOXER_SEED_ENTRY["sources"],
                "https://myanimelist.net/anime/65144",
            ],
        }
    )
    assert (
        find_unheld_linked_page_keys(
            entry, [BOXER_ANILIST_PAGE], known_work_entries, LINKED_PROVIDERS
        )
        == frozenset()
    )


BOXER_ANIMESCHEDULE_PAGE = ProviderPage(
    key="animeschedule:anime:the-boxer",
    address="https://animeschedule.net/anime/the-boxer",
    titles=("The Boxer",),
    type="TV",
    linked_page_keys=("anilist:anime:163794", "mal:anime:65144"),
    searched_by=("anilist:anime:163794",),
)


def test_find_unheld_searched_page_keys_searched_page_returned_without_entry_links(
    known_work_entries,
) -> None:
    assert find_unheld_searched_page_keys(
        _build_entry(BOXER_SEED_ENTRY),
        [BOXER_ANILIST_PAGE, BOXER_ANIMESCHEDULE_PAGE],
        known_work_entries,
    ) == frozenset({"animeschedule:anime:the-boxer"})


def test_find_unheld_searched_page_keys_page_held_by_entry_left_out(
    known_work_entries,
) -> None:
    entry = WorkEntry.read_seed_entry(
        {
            **BOXER_SEED_ENTRY,
            "sources": [
                *BOXER_SEED_ENTRY["sources"],
                BOXER_ANIMESCHEDULE_PAGE.address,
            ],
        }
    )
    assert (
        find_unheld_searched_page_keys(
            entry, [BOXER_ANIMESCHEDULE_PAGE], known_work_entries
        )
        == frozenset()
    )


def test_find_unheld_searched_page_keys_page_held_by_seed_entry_left_out() -> None:
    holding_seed_entry = {
        **YAMATO_SEED_ENTRY,
        "sources": [BOXER_ANIMESCHEDULE_PAGE.address],
    }
    assert (
        find_unheld_searched_page_keys(
            _build_entry(BOXER_SEED_ENTRY),
            [BOXER_ANIMESCHEDULE_PAGE],
            KnownWorkEntriesFromSeed([BOXER_SEED_ENTRY, holding_seed_entry]),
        )
        == frozenset()
    )


def test_decide_linked_page_searched_page_type_differs_reviewed() -> None:
    decision = _decide_page(
        BOXER_ANIMESCHEDULE_PAGE.model_copy(update={"type": "ONA"}),
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=None,
    )
    assert (decision.outcome, decision.reason) == (
        LinkedPageOutcome.REVIEW,
        LinkedPageReason.DETAILS_DIFFER,
    )


def test_decide_linked_page_searched_page_episode_counts_differ_reviewed() -> None:
    decision = _decide_page(
        BOXER_ANIMESCHEDULE_PAGE.model_copy(update={"episode_count": 24}),
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=12,
    )
    assert (decision.outcome, decision.reason) == (
        LinkedPageOutcome.REVIEW,
        LinkedPageReason.EPISODE_COUNTS_DIFFER,
    )


def test_find_entry_episode_count_most_trusted_page_with_count_returned() -> None:
    entry = _build_entry(YAMATO_SEED_ENTRY)
    anidb_page = ProviderPage(
        key="anidb:anime:18902",
        address="https://anidb.net/anime/18902",
        episode_count=2,
    )
    assert find_entry_episode_count(entry, [anidb_page, YAMATO_ANILIST_PAGE]) == 1


def test_find_entry_episode_count_trusted_page_without_count_skipped() -> None:
    entry = _build_entry(YAMATO_SEED_ENTRY)
    anidb_page = ProviderPage(
        key="anidb:anime:18902",
        address="https://anidb.net/anime/18902",
        episode_count=2,
    )
    anilist_page = YAMATO_ANILIST_PAGE.model_copy(update={"episode_count": None})
    assert find_entry_episode_count(entry, [anilist_page, anidb_page]) == 2


def test_find_entry_episode_count_no_page_with_count_returns_none() -> None:
    assert find_entry_episode_count(_build_entry(BOXER_SEED_ENTRY), []) is None


def test_decide_linked_page_page_agreeing_with_entry_added() -> None:
    decision = _decide_page(
        YAMATO_MAL_PAGE, _build_entry(YAMATO_SEED_ENTRY), entry_episode_count=1
    )
    assert (decision.reason, decision.outcome) == (
        LinkedPageReason.CHECKS_PASSED,
        LinkedPageOutcome.ADD,
    )


def test_decide_linked_page_unknown_episode_count_does_not_stop_addition() -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE, _build_entry(BOXER_SEED_ENTRY), entry_episode_count=12
    )
    assert decision.outcome is LinkedPageOutcome.ADD


def test_decide_linked_page_without_linking_entry_raises() -> None:
    with pytest.raises(NoLinkingEntryError, match="mal:anime:65144"):
        decide_linked_page(BOXER_MAL_PAGE, [], KnownWorkEntriesFromSeed([]))


def test_decide_linked_page_dead_page_skipped() -> None:
    dead_page = ProviderPage.build_dead_page("https://myanimelist.net/anime/35362")
    decision = _decide_page(
        dead_page, _build_entry(MORI_NO_YOUSEI_SEED_ENTRY), entry_episode_count=None
    )
    assert (decision.reason, decision.outcome) == (
        LinkedPageReason.NOT_FOUND,
        LinkedPageOutcome.SKIP,
    )


def test_decide_linked_page_page_linked_from_two_entries_goes_to_review() -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE,
        _build_entry(BOXER_SEED_ENTRY),
        _build_entry(YAMATO_SEED_ENTRY),
        entry_episode_count=None,
    )
    assert (decision.reason, decision.outcome) == (
        LinkedPageReason.SEVERAL_ENTRIES,
        LinkedPageOutcome.REVIEW,
    )


def test_decide_linked_page_entry_holding_provider_goes_to_review() -> None:
    anidb_page = ProviderPage(
        key="anidb:anime:20000", address="https://anidb.net/anime/20000", type="MOVIE"
    )
    decision = _decide_page(
        anidb_page, _build_entry(YAMATO_SEED_ENTRY), entry_episode_count=1
    )
    assert decision.reason is LinkedPageReason.PROVIDER_IN_ENTRY


def test_decide_linked_page_entry_linking_two_pages_of_provider_goes_to_review() -> (
    None
):
    decision = _decide_page(
        BOXER_MAL_PAGE,
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=12,
        other_linked_page_keys=frozenset({"mal:anime:1", "anidb:anime:1"}),
    )
    assert decision.reason is LinkedPageReason.SEVERAL_PAGES_OF_PROVIDER


def test_decide_linked_page_other_linked_page_of_other_provider_does_not_stop_addition() -> (
    None
):
    decision = _decide_page(
        BOXER_MAL_PAGE,
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=12,
        other_linked_page_keys=frozenset({"anidb:anime:1"}),
    )
    assert decision.outcome is LinkedPageOutcome.ADD


def test_decide_linked_page_year_differing_from_entry_goes_to_review() -> None:
    anidb_page = ProviderPage(
        key="anidb:anime:1159",
        address="https://anidb.net/anime/1159",
        type="OVA",
        year=2001,
    )
    decision = _decide_page(
        anidb_page, _build_entry(DOUKYUUSEI_SEED_ENTRY), entry_episode_count=4
    )
    assert decision.reason is LinkedPageReason.DETAILS_DIFFER


def test_decide_linked_page_episode_counts_differing_goes_to_review() -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE.model_copy(update={"episode_count": 1}),
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=12,
    )
    assert (decision.reason, decision.entry_episode_count) == (
        LinkedPageReason.EPISODE_COUNTS_DIFFER,
        12,
    )


def test_decide_linked_page_linking_entries_sorted_by_reference_page() -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE,
        _build_entry(YAMATO_SEED_ENTRY),
        _build_entry(BOXER_SEED_ENTRY),
        entry_episode_count=None,
    )
    assert [entry.reference_page_key for entry in decision.linking_entries] == [
        "anilist:anime:163794",
        "anilist:anime:182615",
    ]


def test_suggest_linked_page_answer_page_with_more_episodes_suggests_partial() -> None:
    page = BOXER_MAL_PAGE.model_copy(update={"episode_count": 24})
    decision = _decide_page(
        page, _build_entry(BOXER_SEED_ENTRY), entry_episode_count=12
    )
    assert suggest_linked_page_answer(decision, page) == {
        "mal:anime:65144": "add as partial"
    }


def test_suggest_linked_page_answer_page_with_fewer_episodes_suggests_nothing() -> None:
    page = BOXER_MAL_PAGE.model_copy(update={"episode_count": 1})
    decision = _decide_page(
        page, _build_entry(BOXER_SEED_ENTRY), entry_episode_count=12
    )
    assert suggest_linked_page_answer(decision, page) == {}


def test_suggest_linked_page_answer_several_entries_suggests_nothing() -> None:
    page = BOXER_MAL_PAGE.model_copy(update={"episode_count": 1})
    decision = _decide_page(
        page,
        _build_entry(BOXER_SEED_ENTRY),
        _build_entry(YAMATO_SEED_ENTRY),
        entry_episode_count=12,
    )
    assert suggest_linked_page_answer(decision, page) == {}


@pytest.mark.parametrize(
    ("answer_text", "expected"),
    [
        ("add", LinkedPageAddition("anilist:anime:163794", is_partial_source=False)),
        (
            "add as partial",
            LinkedPageAddition("anilist:anime:163794", is_partial_source=True),
        ),
        (
            "add to anilist:anime:163794",
            LinkedPageAddition("anilist:anime:163794", is_partial_source=False),
        ),
        ("skip", SKIP_ANSWER),
        ("add to anilist:anime:1", None),
        ("move", None),
    ],
)
def test_read_linked_page_answer_one_linking_entry(
    answer_text: str, expected: object
) -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE, _build_entry(BOXER_SEED_ENTRY), entry_episode_count=12
    )
    assert (
        read_linked_page_answer({"mal:anime:65144": answer_text}, decision) == expected
    )


@pytest.mark.parametrize(
    ("answer_text", "expected"),
    [
        ("add", None),
        (
            "add as partial to anilist:anime:182615",
            LinkedPageAddition("anilist:anime:182615", is_partial_source=True),
        ),
        (
            "add to anilist:anime:163794",
            LinkedPageAddition("anilist:anime:163794", is_partial_source=False),
        ),
    ],
)
def test_read_linked_page_answer_several_linking_entries_needs_target(
    answer_text: str, expected: object
) -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE,
        _build_entry(BOXER_SEED_ENTRY),
        _build_entry(YAMATO_SEED_ENTRY),
        entry_episode_count=None,
    )
    assert (
        read_linked_page_answer({"mal:anime:65144": answer_text}, decision) == expected
    )


def test_read_linked_page_answer_add_to_entry_holding_provider_rejected() -> None:
    anidb_page = ProviderPage(
        key="anidb:anime:20000", address="https://anidb.net/anime/20000", type="MOVIE"
    )
    decision = _decide_page(
        anidb_page, _build_entry(YAMATO_SEED_ENTRY), entry_episode_count=1
    )
    assert read_linked_page_answer({"anidb:anime:20000": "add"}, decision) is None


def test_read_linked_page_answer_partial_to_entry_holding_provider_accepted() -> None:
    anidb_page = ProviderPage(
        key="anidb:anime:20000", address="https://anidb.net/anime/20000", type="MOVIE"
    )
    decision = _decide_page(
        anidb_page, _build_entry(YAMATO_SEED_ENTRY), entry_episode_count=1
    )
    assert read_linked_page_answer(
        {"anidb:anime:20000": "add as partial"}, decision
    ) == LinkedPageAddition("anilist:anime:182615", is_partial_source=True)


@pytest.mark.parametrize(
    "answer",
    [
        "add",
        {"mal:anime:1": "add"},
        {"mal:anime:65144": "add", "mal:anime:1": "add"},
        {"mal:anime:65144": 1},
    ],
)
def test_read_linked_page_answer_answer_not_naming_page_alone_rejected(
    answer: JsonValue,
) -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE, _build_entry(BOXER_SEED_ENTRY), entry_episode_count=12
    )
    assert read_linked_page_answer(answer, decision) is None


@pytest.mark.parametrize(
    ("answer", "broken_rules"),
    [
        ("add", (LinkedPageAnswerRule.WRONG_LINKED_PAGE_KEY,)),
        ({"mal:anime:1": "add"}, (LinkedPageAnswerRule.WRONG_LINKED_PAGE_KEY,)),
        ({"mal:anime:65144": 1}, (LinkedPageAnswerRule.INVALID_LINKED_PAGE_ANSWER,)),
        (
            {"mal:anime:65144": "move"},
            (LinkedPageAnswerRule.INVALID_LINKED_PAGE_ANSWER,),
        ),
        (
            {"mal:anime:65144": "add to anilist:anime:1"},
            (LinkedPageAnswerRule.TARGET_ENTRY_NOT_LINKING,),
        ),
        ({"mal:anime:65144": "add"}, ()),
        ({"mal:anime:65144": "skip"}, ()),
    ],
)
def test_check_linked_page_answer_one_linking_entry_reports_broken_rules(
    answer: JsonValue, broken_rules: tuple[LinkedPageAnswerRule, ...]
) -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE, _build_entry(BOXER_SEED_ENTRY), entry_episode_count=12
    )
    assert check_linked_page_answer(answer, decision).broken_rules == broken_rules


def test_check_linked_page_answer_several_entries_without_name_reports_rule() -> None:
    decision = _decide_page(
        BOXER_MAL_PAGE,
        _build_entry(BOXER_SEED_ENTRY),
        _build_entry(YAMATO_SEED_ENTRY),
        entry_episode_count=None,
    )
    assert check_linked_page_answer(
        {"mal:anime:65144": "add"}, decision
    ).broken_rules == (LinkedPageAnswerRule.MISSING_TARGET_ENTRY,)


def test_check_linked_page_answer_whole_page_to_entry_holding_provider_reports_rule() -> (
    None
):
    anidb_page = ProviderPage(
        key="anidb:anime:20000", address="https://anidb.net/anime/20000", type="MOVIE"
    )
    decision = _decide_page(
        anidb_page, _build_entry(YAMATO_SEED_ENTRY), entry_episode_count=1
    )
    assert check_linked_page_answer(
        {"anidb:anime:20000": "add"}, decision
    ).broken_rules == (LinkedPageAnswerRule.PROVIDER_ALREADY_IN_ENTRY,)
