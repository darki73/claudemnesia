"""Locating and identifying Claude Code's on-disk project store."""

from __future__ import annotations

import os
import re
from pathlib import Path


def default_projects_dir() -> Path:
    """Infer the projects dir: $CLAUDE_CONFIG_DIR/projects, else ~/.claude/projects."""
    cfg = os.environ.get("CLAUDE_CONFIG_DIR")
    base = Path(cfg) if cfg else Path.home() / ".claude"
    return base / "projects"


def slugify_cwd(path: str | os.PathLike[str]) -> str:
    """Encode a cwd the way Claude Code names its project folders:
    every non-alphanumeric character becomes '-'  (D:\\Work\\x -> D--Work-x)."""
    return re.sub(r"[^a-zA-Z0-9]", "-", str(path))


def norm(p: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.normpath(str(p)))
