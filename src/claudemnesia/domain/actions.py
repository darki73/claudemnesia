"""The actions projection — what the assistant DID to the workspace.

The conversation projection (extraction.py) keeps user/assistant *text* and drops
tool_use/tool_result as noise. But "noise" is per-question: a tool_use block is noise to
the *dialogue* and pure signal when the question is "what did we change?". This module is
the second projection over the same record stream — file writes and shell commands —
recovered with its own relevance filter and kept in its own channel, never mixed back
into recall. Pure: no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .models import Conversation

# tool name -> action kind. Writes change files; commands change the world. Reads,
# searches and navigation are left out — they're not changes.
_WRITE_TOOLS = {"Write": "write", "Edit": "edit", "MultiEdit": "edit", "NotebookEdit": "edit"}
_CMD_TOOLS = {"Bash": "command"}


@dataclass
class Action:
    kind: str  # 'write' | 'edit' | 'command'
    tool: str  # raw tool name (Write, Edit, Bash, ...)
    target: str  # file path (writes/edits) or command line (commands)
    timestamp: str | None = None
    uuid: str | None = None
    turn: int = -1  # conversation turn it belongs to (-1 until linked)


@dataclass
class FileTouch:
    path: str
    edits: int = 0
    writes: int = 0
    first_turn: int = -1
    last_turn: int = -1
    first_ts: str | None = None
    last_ts: str | None = None

    @property
    def total(self) -> int:
        return self.edits + self.writes


def _target(tool: str, inp: dict) -> str:
    if tool in _WRITE_TOOLS:
        return inp.get("file_path") or inp.get("notebook_path") or inp.get("path") or ""
    if tool in _CMD_TOOLS:
        return (inp.get("command") or "").strip()
    return ""


def extract_actions(records: Iterable[dict]) -> list[Action]:
    """Walk raw records and pull the assistant's file writes and shell commands from
    tool_use blocks — the actions projection of the same transcript."""
    actions: list[Action] = []
    for rec in records:
        if rec.get("type") != "assistant" or rec.get("isMeta") or rec.get("isSidechain"):
            continue
        content = (rec.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        ts, uid = rec.get("timestamp"), rec.get("uuid")
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            tool = block.get("name") or ""
            kind = _WRITE_TOOLS.get(tool) or _CMD_TOOLS.get(tool)
            if not kind:
                continue
            target = _target(tool, block.get("input") or {})
            if target:
                actions.append(Action(kind=kind, tool=tool, target=target, timestamp=ts, uuid=uid))
    return actions


def link_to_turns(actions: list[Action], conversation: Conversation) -> list[Action]:
    """Attribute each action to the conversation turn whose time-span contains it. A turn
    carries its first timestamp; a tool_use fires *within* the assistant turn that issued
    it (after that turn's text, before the next turn), so 'the last turn whose timestamp
    <= action.timestamp' is that turn. Decoupled from extraction (no record-id plumbing)
    and robust to merged turns."""
    bounds = [(m.timestamp or "", m.index) for m in conversation.messages]  # chronological
    for a in actions:
        t = a.timestamp or ""
        turn = -1
        for ts, idx in bounds:
            if ts <= t:
                turn = idx
            else:
                break
        a.turn = turn
    return actions


def files_touched(actions: Iterable[Action]) -> list[FileTouch]:
    """Aggregate write/edit actions per file path; most-touched first (ties by recency)."""
    files: dict[str, FileTouch] = {}
    for a in actions:
        if a.kind not in ("write", "edit"):
            continue
        f = files.get(a.target)
        if f is None:
            f = files[a.target] = FileTouch(path=a.target, first_turn=a.turn, first_ts=a.timestamp)
        if a.kind == "edit":
            f.edits += 1
        else:
            f.writes += 1
        f.last_turn, f.last_ts = a.turn, a.timestamp
    return sorted(files.values(), key=lambda f: (f.total, f.last_ts or ""), reverse=True)
