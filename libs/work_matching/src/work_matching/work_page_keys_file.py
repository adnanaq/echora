"""Write the file of work page keys the load reads, with its SHA-256 hash.

The load (``LoadSeedReleaseWorkflow``) reads one file of works, one
``WorkPageKeys`` per line. Seed cleaning writes it as ``cleaned_seed.jsonl``,
and discovery will add its works to the same file, so the file's format lives
here, apart from whatever chooses its lines.

Each item gives the rule, then the reason for it.

- The file is written whole in one step (``replace_file_lines``), so a reader
  never sees half a file.
- Its SHA-256 hash goes right after it to ``<file name>.sha256``, in the format
  ``sha256sum`` writes and checks. The load is started with that hash and
  refuses a file whose hash differs, so it always loads the file a finished
  writer wrote, and stops if a later writer rewrites it.
- The hash is read back from the written file, so it covers exactly the bytes
  on disk.
- The two files are replaced one after the other, so for a moment the new
  file sits beside the previous hash. A load started in that moment is
  refused with both hashes named, never given the wrong file; starting it
  again with the new hash works.
"""

import hashlib
from collections.abc import Iterable
from pathlib import Path

from work_matching.models import WorkPageKeys
from work_matching.review_file import replace_file_lines


def write_work_page_keys_file(path: str | Path, works: Iterable[WorkPageKeys]) -> None:
    """Write the works in place of the file, one per line, then its hash file.

    Args:
        path: The JSON Lines file the load reads.
        works: Each work's source and partial-source page keys, in file order.
    """
    path = Path(path)
    replace_file_lines(path, (work.model_dump_json() + "\n" for work in works))
    with path.open("rb") as written_file:
        file_hash = hashlib.file_digest(written_file, "sha256").hexdigest()
    replace_file_lines(
        path.with_name(f"{path.name}.sha256"), [f"{file_hash}  {path.name}\n"]
    )
