from review_page.file_version import find_file_version
from work_matching import replace_file_lines


def test_find_file_version_missing_file_gives_none(tmp_path) -> None:
    assert find_file_version(tmp_path / "corrections.jsonl") is None


def test_find_file_version_same_file_gives_same_version(tmp_path) -> None:
    file_path = tmp_path / "corrections.jsonl"
    replace_file_lines(file_path, ["line\n"])
    assert find_file_version(file_path) == find_file_version(file_path)


def test_find_file_version_replaced_file_gives_new_version(tmp_path) -> None:
    file_path = tmp_path / "corrections.jsonl"
    replace_file_lines(file_path, ["line\n"])
    first_version = find_file_version(file_path)
    replace_file_lines(file_path, ["line\n"])
    assert find_file_version(file_path) != first_version
