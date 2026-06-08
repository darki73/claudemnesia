"""Tiny builders for tests — construct domain objects and raw transcript records by hand,
so each test states exactly the shape it cares about (no fixtures, no on-disk transcripts)."""

from __future__ import annotations

from claudemnesia.domain.models import Conversation, Message, Role, Segment, SegmentKind


def seg(text: str, kind: SegmentKind = SegmentKind.PROSE, subtype: str = "prose") -> Segment:
    return Segment(kind=kind, text=text, subtype=subtype, char_len=len(text), line_len=text.count("\n") + 1)


def msg(
    role: Role, text: str | None = None, *, segments=None, ts=None, index: int = 0, compaction: bool = False
) -> Message:
    if segments is None:
        segments = [seg(text if text is not None else "")]
    return Message(role=role, segments=segments, timestamp=ts, index=index, compaction=compaction)


def conv(messages, *, markers=None, session_id="sess", **kw) -> Conversation:
    return Conversation(session_id=session_id, messages=list(messages), markers=list(markers or []), **kw)


# --- raw transcript record builders (for extraction / actions) ---


def urec(text, **kw) -> dict:
    return {"type": "user", "message": {"content": text}, **kw}


def arec(content, **kw) -> dict:
    """content is a str or a list of content blocks."""
    return {"type": "assistant", "message": {"content": content}, **kw}


def text_block(t: str) -> dict:
    return {"type": "text", "text": t}


def thinking_block(t: str) -> dict:
    return {"type": "thinking", "thinking": t}


def tool_use_block(name: str, **inp) -> dict:
    return {"type": "tool_use", "name": name, "input": inp}
