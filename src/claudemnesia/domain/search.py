"""Search primitives over a conversation's turns — provider-agnostic.

The unit of retrieval is a *turn* (a Message): it already carries role, index and
timestamp, so every hit is citable. Dumps are indexed only by a short head + subtype
so a pasted vLLM log can't drown the actual dialogue in the term statistics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import Message, SegmentKind

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) >= 2]


def searchable_text(message: Message, *, dump_cap: int = 200) -> str:
    """The text of a message that participates in search (dumps capped, thinking out)."""
    parts: list[str] = []
    for s in message.segments:
        if s.kind is SegmentKind.THINKING:
            continue
        if s.is_dump:
            parts.append(f"[{s.subtype}] {s.text[:dump_cap]}")
        else:
            parts.append(s.text)
    return "\n".join(parts)


def make_snippet(text: str, terms: list[str], *, width: int = 220) -> str:
    """A one-line excerpt centered on the first matched term."""
    low = text.lower()
    pos = min((low.find(t) for t in terms if low.find(t) != -1), default=-1)
    if pos == -1:
        snippet, start, end = text[:width], 0, min(width, len(text))
    else:
        start = max(0, pos - width // 3)
        end = min(len(text), start + width)
        snippet = text[start:end]
    snippet = " ".join(snippet.split())
    return f"{'…' if start > 0 else ''}{snippet}{'…' if end < len(text) else ''}"


@dataclass
class SearchHit:
    message: Message
    score: float
    snippet: str
    matched_terms: list[str] = field(default_factory=list)
