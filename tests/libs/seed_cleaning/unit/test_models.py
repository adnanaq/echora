import json

import pytest
from pydantic import ValidationError
from seed_cleaning.models import (
    EntryGroup,
    SplitWorkCandidates,
    read_seed_cleaning_run_result,
)
from work_matching import WorkEntry


def _entry(address: str) -> WorkEntry:
    return WorkEntry.read_seed_entry(
        {"title": "Show", "type": "TV", "sources": [address]}
    )


def test_entry_group_from_candidates_keeps_evidence_and_shared_link_flag() -> None:
    entries = (
        _entry("https://myanimelist.net/anime/1"),
        _entry("https://anidb.net/anime/2"),
    )
    candidates = SplitWorkCandidates(
        entries=entries,
        candidate_evidence=("anidb:anime:2 links mal:anime:1",),
        has_shared_tying_link=True,
    )
    assert EntryGroup.from_candidates(candidates) == EntryGroup(
        entries, ("anidb:anime:2 links mal:anime:1",), has_shared_tying_link=True
    )


def test_entry_group_single_entry_has_no_evidence() -> None:
    entry = _entry("https://myanimelist.net/anime/1")
    assert EntryGroup((entry,)) == EntryGroup((entry,), (), has_shared_tying_link=False)


def test_read_seed_cleaning_run_result_no_run_yet_gives_none(tmp_path) -> None:
    assert read_seed_cleaning_run_result(tmp_path) is None


def test_read_seed_cleaning_run_result_result_without_held_back_entries_raises(
    tmp_path,
) -> None:
    (tmp_path / "review_run.json").write_text(
        json.dumps(
            {
                "seed_file": "assets/seed_data/seed.json",
                "started_at": "2026-11-01T13:58:37+00:00",
                "finished_at": "2026-11-01T13:58:39+00:00",
                "correction_counts": {},
                "corrected_entry_counts": {},
                "linked_page_counts": {},
                "rejected_answer_case_names": [],
                "conflicting_linked_page_keys": [],
                "unused_answer_case_names": [],
                "case_names": [],
                "new_case_names": [],
                "original_answers": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="held_back_entries"):
        read_seed_cleaning_run_result(tmp_path)
