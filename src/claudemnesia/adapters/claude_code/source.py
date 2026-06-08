"""ClaudeCodeSource — a TranscriptSource over the local ~/.claude project store."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING

from ...domain.models import ConversationRef, ProjectRef
from ...domain.text import clean_text, is_marker
from ...ports.source import TranscriptSource
from .paths import default_projects_dir, norm, slugify_cwd
from .reader import first_cwd, iter_records

if TYPE_CHECKING:
    from collections.abc import Iterator


def _kept(text: str) -> bool:
    """True if this text survives extraction (same filter as the domain)."""
    cleaned = clean_text(text)
    return bool(cleaned) and not is_marker(cleaned)


def _has_text(content) -> bool:
    """Does this record produce a kept text segment — matching domain extraction exactly?"""
    if isinstance(content, str):
        return _kept(content)
    if isinstance(content, list):
        return any(isinstance(b, dict) and b.get("type") == "text" and _kept(b.get("text") or "") for b in content)
    return False


def _scan_meta(path: Path) -> ConversationRef:
    """One light pass for the selector's display metadata."""
    ref = ConversationRef(path=path, session_id=path.stem, size_bytes=path.stat().st_size)
    last_role: str | None = None  # to count turns (role-runs ≈ merged turns)
    for rec in iter_records(path):
        ts = rec.get("timestamp")
        if ts:
            if ref.first_ts is None:
                ref.first_ts = ts
            ref.last_ts = ts
        if ref.cwd is None and rec.get("cwd"):
            ref.cwd = rec["cwd"]
        rtype = rec.get("type")
        if rtype == "ai-title" and rec.get("aiTitle"):
            ref.title = rec["aiTitle"]
        elif rtype == "last-prompt" and rec.get("lastPrompt"):
            ref.last_prompt = rec["lastPrompt"]
        elif (
            rtype in ("user", "assistant")
            and not rec.get("isMeta")
            and not rec.get("isSidechain")
            and not rec.get("isCompactSummary")
        ) and _has_text((rec.get("message") or {}).get("content")):
            # A new turn starts when the role changes (consecutive same-role records
            # merge into one turn), matching the count recall/get_turn cite against.
            if rtype != last_role:
                ref.msg_count += 1
            last_role = rtype
    return ref


class ClaudeCodeSource(TranscriptSource):
    def __init__(self, projects_dir: Path | None = None):
        self.projects_dir = projects_dir or default_projects_dir()

    # --- TranscriptSource ---

    def iter_records(self, ref: ConversationRef) -> Iterator[dict]:
        return iter_records(ref.path)

    def list_projects(self) -> list[ProjectRef]:
        projects: list[ProjectRef] = []
        if not self.projects_dir.is_dir():
            return projects
        for child in self.projects_dir.iterdir():
            if child.is_dir():
                info = self._project_from_dir(child)
                if info:
                    projects.append(info)
        projects.sort(key=lambda p: p.last_activity, reverse=True)
        return projects

    def list_conversations(self, project: ProjectRef) -> list[ConversationRef]:
        refs = [_scan_meta(t) for t in project.transcripts]
        refs.sort(key=lambda r: r.last_ts or "", reverse=True)
        return refs

    def find_by_session(self, session_id: str, project_dir=None) -> ConversationRef | None:
        if project_dir:
            path = self.projects_dir / slugify_cwd(project_dir) / f"{session_id}.jsonl"
            if path.is_file():
                return _scan_meta(path)
        for project in self.list_projects():
            for conv in self.list_conversations(project):
                if conv.session_id == session_id:
                    return conv
        return None

    def find_project_for_cwd(self, cwd) -> ProjectRef | None:
        projects = self.list_projects()
        by_path: dict[str, ProjectRef] = {}
        for proj in projects:
            by_path.setdefault(norm(proj.label), proj)

        cur = Path(cwd)
        with contextlib.suppress(OSError):
            cur = cur.resolve()
        while True:
            hit = by_path.get(norm(cur))
            if hit:
                return hit
            if cur.parent == cur:
                break
            cur = cur.parent

        slug_dir = self.projects_dir / slugify_cwd(cwd)
        if slug_dir.is_dir():
            return self._project_from_dir(slug_dir, label=str(cwd))
        return None

    # --- helpers ---

    def _project_from_dir(self, directory: Path, *, label: str | None = None) -> ProjectRef | None:
        transcripts = sorted(directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not transcripts:
            return None
        return ProjectRef(
            id=directory.name,
            label=label or first_cwd(transcripts[0]) or directory.name,
            conversation_count=len(transcripts),
            last_activity=transcripts[0].stat().st_mtime,
            transcripts=transcripts,
        )
