import json

import pytest
from review_page.correction_loader import CorrectionLoader
from shared_proto.v1 import review_cases_pb2
from work_matching import replace_file_lines

CORRECTION_LINES = [
    json.dumps({"page_key": "mal:anime:1"}) + "\n",
    json.dumps({"page_key": "animeschedule:anime:tower"}) + "\n",
]


def _convert_line(line: str) -> review_cases_pb2.SeedCorrection:
    return review_cases_pb2.SeedCorrection(page_key=json.loads(line)["page_key"])


def _read_page_keys(loader: CorrectionLoader) -> list[str]:
    return [correction.page_key for correction in loader.load_corrections()]


@pytest.fixture
def corrections_path(tmp_path):
    path = tmp_path / "corrections.jsonl"
    replace_file_lines(path, CORRECTION_LINES)
    return path


def test_load_corrections_unchanged_file_reuses_converted_corrections(
    corrections_path,
) -> None:
    loader = CorrectionLoader(corrections_path, _convert_line)
    first_corrections = loader.load_corrections()
    assert loader.load_corrections() is first_corrections


def test_load_corrections_replaced_file_reads_new_corrections(
    corrections_path,
) -> None:
    loader = CorrectionLoader(corrections_path, _convert_line)
    first_page_keys = _read_page_keys(loader)
    replace_file_lines(corrections_path, CORRECTION_LINES[1:])
    assert (first_page_keys, _read_page_keys(loader)) == (
        ["mal:anime:1", "animeschedule:anime:tower"],
        ["animeschedule:anime:tower"],
    )


def test_load_corrections_removed_file_gives_no_corrections(
    corrections_path,
) -> None:
    loader = CorrectionLoader(corrections_path, _convert_line)
    loader.load_corrections()
    corrections_path.unlink()
    assert loader.load_corrections() == ()


def test_load_corrections_skips_blank_lines(corrections_path) -> None:
    replace_file_lines(corrections_path, [CORRECTION_LINES[0], "\n", " \n"])
    assert _read_page_keys(CorrectionLoader(corrections_path, _convert_line)) == [
        "mal:anime:1"
    ]
