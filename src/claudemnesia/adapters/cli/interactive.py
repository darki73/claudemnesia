"""Interactive numbered-menu selector (a ConversationSelector). No third-party deps.

Auto-detects the current directory's project (skips the project picker); falls back
to a full picker otherwise. Supports --latest (no prompt) and --pick (force picker).
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ...ports.selector import ConversationSelector

if TYPE_CHECKING:
    from ...domain.models import ConversationRef, ProjectRef
    from ...ports.source import TranscriptSource


def _fmt_ts(ts: str | None) -> str:
    if not ts:
        return "?"
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return "?"


def _human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


class _BackError(Exception):
    """The user chose to go back a level."""


def _menu(prompt: str, options: list[str], *, allow_back: bool) -> int:
    if not options:
        print("  (nothing to choose from)", file=sys.stderr)
        raise SystemExit(1)
    for i, opt in enumerate(options, 1):
        print(f"  [{i}] {opt}")
    hint = f"1-{len(options)}" + (", b=back" if allow_back else "") + ", q=quit"
    while True:
        try:
            raw = input(f"{prompt} [{hint}]: ").strip().lower()
        except EOFError:
            print(
                "error: interactive selection needs a terminal; use --latest, or pass a path / --cwd.", file=sys.stderr
            )
            raise SystemExit(2) from None
        except KeyboardInterrupt:
            print()
            raise SystemExit(130) from None
        if raw in ("q", "quit", "exit"):
            raise SystemExit(0)
        if allow_back and raw in ("b", "back"):
            raise _BackError()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return int(raw) - 1
        print(f"  please enter a number 1-{len(options)}.")


def _conv_label(ref: ConversationRef) -> str:
    title = ref.title or ref.last_prompt or "(untitled)"
    title = " ".join(title.split())
    if len(title) > 70:
        title = title[:67] + "..."
    return f"{title}\n        {_fmt_ts(ref.last_ts)} | {ref.msg_count} msgs | {_human_size(ref.size_bytes)}"


class InteractiveSelector(ConversationSelector):
    def select(
        self, source: TranscriptSource, *, cwd=None, latest: bool = False, pick: bool = False
    ) -> ConversationRef:
        projects = source.list_projects()
        if not projects:
            print("error: no transcripts found in the store.", file=sys.stderr)
            raise SystemExit(1)

        project = None if pick else source.find_project_for_cwd(cwd or Path.cwd())
        if project is not None:
            print(f"Matched directory to project: {project.label}", file=sys.stderr)
            try:
                return self._pick_conversation(source, project, latest)
            except _BackError:
                pass
        elif not pick:
            print(f"note: {cwd or Path.cwd()} isn't a known project; choose from all.", file=sys.stderr)

        while True:
            project = self._pick_project(projects)
            try:
                return self._pick_conversation(source, project, latest)
            except _BackError:
                continue

    def _pick_project(self, projects: list[ProjectRef]) -> ProjectRef:
        print("\nProjects (most recent first):\n")
        labels = [
            f"{p.label}\n        {p.conversation_count} conversation"
            f"{'s' if p.conversation_count != 1 else ''}, "
            f"last {datetime.fromtimestamp(p.last_activity).strftime('%Y-%m-%d %H:%M')}"
            for p in projects
        ]
        return projects[_menu("Select project", labels, allow_back=False)]

    def _pick_conversation(self, source: TranscriptSource, project: ProjectRef, latest: bool) -> ConversationRef:
        print(f"\nScanning {project.conversation_count} conversation(s)...", file=sys.stderr)
        refs = source.list_conversations(project)
        if latest or len(refs) == 1:
            chosen = refs[0]
            why = "only conversation" if len(refs) == 1 else "most recent conversation"
            print(f"Using {why}: {chosen.title or chosen.session_id}", file=sys.stderr)
            return chosen
        print(f"\nConversations in {project.label}:\n")
        return refs[_menu("Select conversation", [_conv_label(r) for r in refs], allow_back=True)]
