import hashlib
import json
import shutil
import subprocess

from work_matching.models import WorkPageKeys
from work_matching.work_page_keys_file import write_work_page_keys_file

WORKS = (
    WorkPageKeys(
        source_pages=("mal:anime:43735", "kitsu:anime:44979"),
        partial_source_pages=("mal:anime:9",),
    ),
    WorkPageKeys(source_pages=("ann:anime:24629",)),
)


def test_write_work_page_keys_file_works_written_one_per_line_in_order(
    tmp_path,
) -> None:
    path = tmp_path / "cleaned_seed.jsonl"
    write_work_page_keys_file(path, WORKS)
    assert [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ] == [
        {
            "source_pages": ["mal:anime:43735", "kitsu:anime:44979"],
            "partial_source_pages": ["mal:anime:9"],
        },
        {"source_pages": ["ann:anime:24629"], "partial_source_pages": []},
    ]


def test_write_work_page_keys_file_hash_file_holds_sha256sum_line(tmp_path) -> None:
    path = tmp_path / "cleaned_seed.jsonl"
    write_work_page_keys_file(path, WORKS)
    assert (tmp_path / "cleaned_seed.jsonl.sha256").read_text(encoding="utf-8") == (
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  cleaned_seed.jsonl\n"
    )


def test_write_work_page_keys_file_hash_file_passes_sha256sum_check(tmp_path) -> None:
    write_work_page_keys_file(tmp_path / "cleaned_seed.jsonl", WORKS)
    sha256sum_path = shutil.which("sha256sum")
    assert sha256sum_path is not None
    completed = subprocess.run(  # noqa: S603  (fixed test arguments)
        [sha256sum_path, "--check", "cleaned_seed.jsonl.sha256"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_write_work_page_keys_file_rewrite_replaces_file_and_hash(tmp_path) -> None:
    path = tmp_path / "cleaned_seed.jsonl"
    write_work_page_keys_file(path, WORKS)
    write_work_page_keys_file(path, WORKS[1:])
    assert path.read_text(encoding="utf-8").count("\n") == 1
    assert (tmp_path / "cleaned_seed.jsonl.sha256").read_text(encoding="utf-8").split()[
        0
    ] == hashlib.sha256(path.read_bytes()).hexdigest()
