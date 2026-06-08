"""Low-level reading of Claude Code .jsonl transcripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


def iter_records(path: Path) -> Iterator[dict]:
    """Yield parsed JSON objects, skipping blank/malformed lines (warned to stderr)."""
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            row = line.strip()
            if not row:
                continue
            try:
                yield json.loads(row)
            except json.JSONDecodeError as exc:
                print(f"warning: skipping malformed line {lineno}: {exc}", file=sys.stderr)


def first_cwd(path: Path, max_lines: int = 60) -> str | None:
    """Cheaply read the real working directory recorded in a transcript."""
    try:
        with Path(path).open(encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= max_lines:
                    break
                row = line.strip()
                if not row or '"cwd"' not in row:
                    continue
                try:
                    cwd = json.loads(row).get("cwd")
                except json.JSONDecodeError:
                    continue
                if cwd:
                    return cwd
    except OSError:
        return None
    return None
