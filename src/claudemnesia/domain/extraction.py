"""The core transform: a stream of raw transcript records -> a lean Conversation.

Pure and provider-agnostic. The caller (a TranscriptSource adapter) is responsible
for producing the raw record dicts; this module knows the *meaning* of the records.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .classify import BlockClassifier, HeuristicClassifier
from .models import Conversation, Message, Role, Segment, SegmentKind
from .policy import ExtractionPolicy
from .segment import segment_text
from .text import clean_text, is_marker

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def _is_exchange(rec: dict, policy: ExtractionPolicy) -> bool:
    if rec.get("type") not in ("user", "assistant"):
        return False
    if rec.get("isMeta"):
        return False
    return not (rec.get("isSidechain") and not policy.include_sidechains)


def _segments_for(rec: dict, policy: ExtractionPolicy, classifier: BlockClassifier) -> list[Segment]:
    segments: list[Segment] = []
    content = (rec.get("message") or {}).get("content")

    if isinstance(content, str):
        t = clean_text(content)
        if t and not is_marker(t):
            segments += segment_text(t, policy, classifier)
        return segments

    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                t = clean_text(block.get("text", ""))
                if t and not is_marker(t):
                    segments += segment_text(t, policy, classifier)
            elif btype == "thinking" and policy.include_thinking:
                th = (block.get("thinking") or "").strip()
                if th:
                    segments.append(Segment(SegmentKind.THINKING, th, "thinking", len(th), th.count("\n") + 1))
            # tool_use / tool_result / image -> noise, skipped.
    return segments


def extract_conversation(
    records: Iterable[dict],
    policy: ExtractionPolicy | None = None,
    classifier: BlockClassifier | None = None,
    *,
    session_id: str = "",
    title: str | None = None,
    cwd: str | None = None,
    source_path: Path | None = None,
) -> Conversation:
    policy = policy or ExtractionPolicy()
    classifier = classifier or HeuristicClassifier()

    messages: list[Message] = []
    markers: list[Message] = []
    first_ts: str | None = None
    last_ts: str | None = None
    idx = 0
    boundary = False  # a dropped compaction summary separates turns

    for rec in records:
        ts = rec.get("timestamp")
        if ts:
            first_ts = first_ts or ts
            last_ts = ts
        if rec.get("type") == "ai-title" and rec.get("aiTitle"):
            title = rec["aiTitle"]
        if cwd is None and rec.get("cwd"):
            cwd = rec["cwd"]

        if not _is_exchange(rec, policy):
            continue

        segments = _segments_for(rec, policy, classifier)
        if not segments:
            continue

        msg = Message(
            role=Role(rec["type"]),
            segments=segments,
            timestamp=ts,
            uuid=rec.get("uuid"),
            index=idx,
            compaction=bool(rec.get("isCompactSummary")),
        )
        idx += 1

        if msg.compaction:
            markers.append(msg)
            if not policy.include_compaction_summaries:
                boundary = True  # don't merge real turns across the dropped summary
                continue

        # Merge a turn that was split around tool calls into one message — but never across
        # a compaction boundary (those are distinct exchanges, and citations must stay exact).
        if messages and not boundary and messages[-1].role is msg.role and messages[-1].compaction == msg.compaction:
            messages[-1].segments.extend(msg.segments)
        else:
            messages.append(msg)
        boundary = False

    # Re-index so a message's index == its final position (stable citations for recall).
    for i, m in enumerate(messages):
        m.index = i

    return Conversation(
        session_id=session_id,
        messages=messages,
        markers=markers,
        title=title,
        cwd=cwd,
        source_path=source_path,
        first_ts=first_ts,
        last_ts=last_ts,
    )
