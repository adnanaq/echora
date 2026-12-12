"""Tell one version of a seed-cleaning file from the next, so a reader can keep what it parsed.

The review page keeps the cases of ``review.jsonl`` and the corrections of
``corrections.jsonl`` until the file changes, because parsing and converting
every line is the slowest step of a request.

Each rule reads ``<rule>: <reason>``.

- Version by inode, modification time and size: runs and saves replace a file
  through ``replace_file_lines``, which gives it a new inode, so a change made
  within one clock tick is still noticed. A hand edit changes the time or size.
- No version for a missing file: a reader then holds nothing, since the file is
  the only source of truth.
"""

from pathlib import Path

# The inode, modification time in nanoseconds, and size that identify one
# version of a file.
type FileVersion = tuple[int, int, int]


def find_file_version(file_path: Path) -> FileVersion | None:
    """Return a file's current version, or None when the file does not exist.

    Args:
        file_path: The file to identify.

    Returns:
        The file's inode, modification time in nanoseconds and size.
    """
    try:
        file_status = file_path.stat()
    except FileNotFoundError:
        return None
    return (file_status.st_ino, file_status.st_mtime_ns, file_status.st_size)
