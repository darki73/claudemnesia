"""Pure domain models — provider-agnostic. No I/O, no framework imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class SegmentKind(StrEnum):
    PROSE = "prose"  # natural language — the conversation's vibe
    SNIPPET = "snippet"  # small fenced code/log/json, kept inline
    DUMP = "dump"  # large machine block — collapsible attachment
    THINKING = "thinking"  # assistant internal reasoning (opt-in)


@dataclass
class Segment:
    """A span within a message, classified by kind (and, for code-ish spans, subtype)."""

    kind: SegmentKind
    text: str  # full text; fenced blocks keep their ``` markers
    subtype: str | None = None  # log | trace | diff | data | code | prose | thinking
    char_len: int = 0
    line_len: int = 0
    gzip_ratio: float | None = None
    uniq_line_ratio: float | None = None

    @property
    def is_dump(self) -> bool:
        return self.kind is SegmentKind.DUMP


@dataclass
class Message:
    role: Role
    segments: list[Segment]
    timestamp: str | None = None
    uuid: str | None = None
    index: int = 0
    compaction: bool = False  # True => this is a compaction-summary marker

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.segments)

    @property
    def char_len(self) -> int:
        return sum(s.char_len for s in self.segments)

    @property
    def has_dump(self) -> bool:
        return any(s.is_dump for s in self.segments)


@dataclass
class Conversation:
    session_id: str
    messages: list[Message]
    markers: list[Message] = field(default_factory=list)  # compaction summaries set aside
    title: str | None = None
    cwd: str | None = None
    source_path: Path | None = None
    first_ts: str | None = None
    last_ts: str | None = None

    def counts(self) -> dict[str, int]:
        return {
            "messages": len(self.messages),
            "user": sum(1 for m in self.messages if m.role is Role.USER),
            "assistant": sum(1 for m in self.messages if m.role is Role.ASSISTANT),
            "compactions": len(self.markers),
            "dumps": sum(1 for m in self.messages for s in m.segments if s.is_dump),
        }


@dataclass
class ProjectRef:
    """Identifies a project in a transcript store (a directory of conversations)."""

    id: str  # store-local id (e.g. the directory slug)
    label: str  # human label — the real cwd if known, else the id
    conversation_count: int = 0
    last_activity: float = 0.0  # max mtime of its transcripts (epoch seconds)
    transcripts: list[Path] = field(default_factory=list)


@dataclass
class ConversationRef:
    """A pointer to one conversation, plus the cheap metadata a selector displays."""

    path: Path
    session_id: str
    title: str | None = None
    last_prompt: str | None = None
    first_ts: str | None = None
    last_ts: str | None = None
    msg_count: int = 0
    size_bytes: int = 0
    cwd: str | None = None

    @classmethod
    def from_path(cls, path: str | Path) -> ConversationRef:
        p = Path(path)
        return cls(path=p, session_id=p.stem, size_bytes=p.stat().st_size if p.exists() else 0)
