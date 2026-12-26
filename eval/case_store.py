"""Durable, append-as-you-go case store for the eval (Task 7).

Why: an evaluation can cost real money and take minutes. If it crashes on
case 30 of 39, the first 29 answers (already paid for) must not be lost, and we
must be able to re-grade them later without calling the writer model again.

How: one JSONL file, one line per event, flushed+fsynced the moment it is
written — so a crash keeps everything up to the last completed case.

  line 1        {"type": "meta",  ...}     run-level metadata, complete=False
  per case      {"type": "answer", ...}    written BEFORE the judge is called
                {"type": "grade",  ...}    written AFTER grading succeeds
                {"type": "error",  ...}    a product or judge error for a case
  last line     {"type": "end", "complete": true/false, ...}

Completeness marker: while writing, the file name ends in ".partial". On a clean
close it is renamed to drop ".partial"; a file still ending in ".partial" (or
whose "end" line says complete=false) is an unfinished run. The store never
overwrites an existing file.

Everything is written UTF-8 with ensure_ascii=False, so non-English evidence is
stored as real characters (correct on Windows too).
"""

from __future__ import annotations

import json
import os
from pathlib import Path


class CaseStore:
    def __init__(self, final_path: str | Path, meta: dict):
        self.final_path = Path(final_path)
        self.partial_path = Path(str(self.final_path) + ".partial")
        # Never overwrite: refuse if either the final or a partial file exists.
        for p in (self.final_path, self.partial_path):
            if p.exists():
                raise FileExistsError(f"refusing to overwrite existing results file: {p}")
        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.partial_path, "w", encoding="utf-8", newline="\n")
        self._closed = False
        self._complete = False
        self._write({"type": "meta", "complete": False, **meta})

    def _write(self, obj: dict) -> None:
        self._fh.write(json.dumps(obj, ensure_ascii=False, default=str))
        self._fh.write("\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())  # survive a crash, not just a clean exit

    def write_answer(self, record: dict) -> None:
        self._write({"type": "answer", **record})

    def write_grade(self, record: dict) -> None:
        self._write({"type": "grade", **record})

    def write_error(self, record: dict) -> None:
        self._write({"type": "error", **record})

    def close(self, complete: bool, summary: dict | None = None) -> Path:
        """Write the end line and close. On complete, drop the .partial suffix."""
        if self._closed:
            return self.path
        self._write({"type": "end", "complete": complete, **(summary or {})})
        self._fh.close()
        self._closed = True
        self._complete = complete
        if complete:
            os.replace(self.partial_path, self.final_path)  # atomic rename
        return self.path

    @property
    def path(self) -> Path:
        """Where the data currently lives (final when complete, else .partial)."""
        return self.final_path if self._complete else self.partial_path


def read_cases(path: str | Path) -> list[dict]:
    """Read a (possibly partial) store back into a list of event dicts."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
