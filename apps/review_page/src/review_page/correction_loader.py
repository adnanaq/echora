"""Load the last run's seed corrections in ``corrections.jsonl``, converting each line once.

The case panel and the Corrections tab need every correction on every request,
and a run writes tens of thousands of them.

Each rule reads ``<rule>: <reason>``.

- One conversion per file version (``find_file_version``): the corrections are
  kept until the file changes, because converting every line is the slowest
  step of a request. Only a run rewrites the file.
- The file stays the only source of truth: nothing is kept that the file does
  not hold, and a changed file is always read again.
- One reader at a time: a lock keeps two requests from converting the same
  version twice.
- Shared results: callers receive the kept tuple and must not change the
  messages in it.
- The caller converts each line: only ``file_review_case_source`` reads the
  ``seed_cleaning`` models, so this module stays free of them.
"""

import threading
from collections.abc import Callable
from pathlib import Path

from review_page.file_version import FileVersion, find_file_version
from shared_proto.v1 import review_cases_pb2

# Converts one line of the corrections file into its message.
type CorrectionLineConverter = Callable[[str], review_cases_pb2.SeedCorrection]


class CorrectionLoader:
    """Load the corrections file's messages, loading again only when the file changes."""

    def __init__(
        self, corrections_path: Path, convert_line: CorrectionLineConverter
    ) -> None:
        """Keep the corrections file's path and line converter, with nothing read yet.

        Args:
            corrections_path: The corrections file, ``corrections.jsonl``.
            convert_line: Converts one line of the file into its message.
        """
        self._corrections_path = corrections_path
        self._convert_line = convert_line
        self._read_lock = threading.Lock()
        self._read_version: FileVersion | None = None
        self._corrections: tuple[review_cases_pb2.SeedCorrection, ...] = ()

    def load_corrections(self) -> tuple[review_cases_pb2.SeedCorrection, ...]:
        """Load the corrections, converting them again only after the file changes.

        Returns:
            The correction messages in file order; none when the file does not
            exist.
        """
        with self._read_lock:
            file_version = find_file_version(self._corrections_path)
            if file_version is None:
                self._read_version = None
                self._corrections = ()
            elif file_version != self._read_version:
                self._corrections = self._convert_lines()
                self._read_version = file_version
            return self._corrections

    def _convert_lines(self) -> tuple[review_cases_pb2.SeedCorrection, ...]:
        """Convert every non-blank line of the corrections file.

        Lines end at ``\\n`` only: a value may hold U+2028 or U+0085 unescaped,
        which ``str.splitlines`` would also split at.

        Returns:
            The correction messages in file order.
        """
        with self._corrections_path.open(encoding="utf-8") as corrections_file:
            return tuple(
                self._convert_line(line) for line in corrections_file if line.strip()
            )
