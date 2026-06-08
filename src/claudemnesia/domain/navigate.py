"""Positional, structural & literal navigation over an extracted Conversation.

These are the *orientation* primitives the recall tools lean on right after a /compact —
distinct from `search.py`'s ranking. They answer the questions a model actually asks
when its context resets:

  - recent             — "what were we just doing?" (the immediate, dropped tail)
  - outline            — "what was the whole arc?" (the user turns = the spine of intent)
  - since_last_compact — "what happened since the last amnesia event?"
  - grep               — exact-substring lookup that *sees inside collapsed dumps*
  - dump_segments      — the collapsed dump data of a turn, for windowed retrieval

All pure: no I/O, no model, instant.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Conversation, Message, Role, Segment, SegmentKind
from .search import make_snippet


def recent(conv: Conversation, n: int = 8) -> list[Message]:
    """The last `n` turns, in order — the immediate context a compaction just dropped."""
    return conv.messages[-max(1, n) :]


def outline(conv: Conversation, *, role: Role | None = Role.USER) -> list[Message]:
    """The conversation's spine. Default = the user turns (the asks/decisions): the
    cheapest faithful table-of-contents for reconstructing the whole arc. `role=None`
    returns every turn."""
    if role is None:
        return list(conv.messages)
    return [m for m in conv.messages if m.role is role]


def since_last_compact(conv: Conversation) -> tuple[Message | None, list[Message]]:
    """Split the timeline at the most recent compaction summary. Returns
    `(boundary_marker, turns_after)`. Compaction summaries are set aside as `markers`
    (not in `messages`), so the split is by timestamp. No markers -> `(None, [])`."""
    if not conv.markers:
        return None, []
    last = conv.markers[-1]
    bound = last.timestamp or ""
    return last, [m for m in conv.messages if (m.timestamp or "") > bound]


def dump_segments(message: Message) -> list[Segment]:
    """The collapsed dump segments of a turn, in order — the data get_turn() hides behind
    placeholders. Index into this list with get_dump(); grep() reports the same index."""
    return [s for s in message.segments if s.is_dump]


@dataclass
class GrepHit:
    """One exact-substring match, located precisely. `dump_index` is None for a prose
    match; otherwise it's the index into dump_segments(turn) and `offset` is the char
    position within that dump — so get_dump(turn, dump_index, offset) reads exactly there."""

    message: Message
    snippet: str
    count: int  # occurrences within this segment
    offset: int  # char offset of the first match within the segment
    dump_index: int | None = None  # None => prose; else which dump of the turn
    subtype: str | None = None


def grep(conv: Conversation, text: str, *, k: int = 10, width: int = 200) -> list[GrepHit]:
    """Exact, case-insensitive substring search that *sees inside collapsed dumps*.

    recall() caps each dump to a 200-char head so a pasted log can't drown the dialogue —
    but that hides content. grep scans the dump's FULL text instead (free: it's already in
    memory) and, on a dump match, reports the dump index + offset so you can follow up with
    get_dump(turn, dump_index, offset) to read precisely there. Model-free, instant, ranked
    by occurrences per segment."""
    needle = text.lower().strip()
    if not needle:
        return []
    # Aggregate per (turn, dump_index): a turn's prose segments collapse to one hit
    # (prose isn't separately addressable), while distinct dumps stay separate (each has
    # its own get_dump index). Counts sum; offset/snippet keep the first occurrence.
    agg: dict[tuple[int, int | None], GrepHit] = {}
    for m in conv.messages:
        dump_i = -1
        for s in m.segments:
            if s.kind is SegmentKind.THINKING:
                continue
            in_dump = s.is_dump
            if in_dump:
                dump_i += 1
            low = s.text.lower()
            count = low.count(needle)
            if not count:
                continue
            key = (m.index, dump_i if in_dump else None)
            existing = agg.get(key)
            if existing is None:
                agg[key] = GrepHit(
                    message=m,
                    snippet=make_snippet(s.text, [needle], width=width),
                    count=count,
                    offset=low.find(needle),
                    dump_index=(dump_i if in_dump else None),
                    subtype=s.subtype,
                )
            else:
                existing.count += count
    return sorted(agg.values(), key=lambda h: h.count, reverse=True)[: max(1, k)]
