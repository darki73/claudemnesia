"""Segment a message's text into prose / snippet / dump spans.

Rules (non-destructive — a 'dump' keeps its full text; renderers may collapse it):
  * below the size floor  -> keep inline (snippet if fenced, else prose), ANY type
  * above the floor, and a machine subtype (log/trace/diff/data) OR over the hard cap
                           -> dump (collapsible)
  * otherwise (real code / long prose) -> keep inline
Only fenced blocks and fence-less spans are classified; the gate never collapses a
short paste, and dialogue prose is never machine-typed, so the vibe is safe.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .classify import BlockClassifier, redundancy
from .models import Segment, SegmentKind

if TYPE_CHECKING:
    from .policy import ExtractionPolicy

_FENCE = re.compile(r"```.*?```", re.DOTALL)
_MACHINE_SUBTYPES = frozenset({"log", "trace", "diff", "data", "code"})


def _line_count(text: str) -> int:
    return sum(1 for ln in text.splitlines() if ln.strip())


def _fence_inner(fenced: str) -> str:
    """Strip the ```lang opener and closing ``` to get the block's body."""
    body = fenced
    if body.startswith("```"):
        nl = body.find("\n")
        body = body[nl + 1 :] if nl != -1 else body[3:]
    if body.endswith("```"):
        body = body[:-3]
    return body.strip()


def _decide(inner: str, subtype: str, policy: ExtractionPolicy, *, fenced: bool) -> SegmentKind:
    # Prose is the conversation's vibe — never collapse it, whatever its size.
    if subtype not in _MACHINE_SUBTYPES:
        return SegmentKind.SNIPPET if fenced else SegmentKind.PROSE
    n, lines = len(inner), _line_count(inner)
    if n < policy.dump_char_floor and lines < policy.dump_line_floor:
        return SegmentKind.SNIPPET  # small machine block, inline
    if subtype in policy.collapse_subtypes or n > policy.dump_hard_cap:
        return SegmentKind.DUMP
    return SegmentKind.SNIPPET  # medium code, inline


def _segment(full: str, inner: str, policy: ExtractionPolicy, classifier: BlockClassifier, *, fenced: bool) -> Segment:
    cls = classifier.classify(inner)
    kind = _decide(inner, cls.subtype, policy, fenced=fenced)
    gz, uniq = redundancy(inner)
    return Segment(
        kind=kind,
        text=full,
        subtype=cls.subtype,
        char_len=len(full),
        line_len=_line_count(full),
        gzip_ratio=gz,
        uniq_line_ratio=uniq,
    )


def _merge_prose(segs: list[Segment]) -> list[Segment]:
    out: list[Segment] = []
    for s in segs:
        if out and out[-1].kind is SegmentKind.PROSE and s.kind is SegmentKind.PROSE:
            prev = out[-1]
            text = prev.text + "\n\n" + s.text
            out[-1] = Segment(SegmentKind.PROSE, text, "prose", len(text), _line_count(text))
        else:
            out.append(s)
    return out


def segment_text(text: str, policy: ExtractionPolicy, classifier: BlockClassifier) -> list[Segment]:
    """Split text into ordered prose / snippet / dump segments."""
    segs: list[Segment] = []
    pos = 0
    for m in _FENCE.finditer(text):
        pre = text[pos : m.start()].strip()
        if pre:
            segs.append(_segment(pre, pre, policy, classifier, fenced=False))
        fenced = m.group(0)
        segs.append(_segment(fenced, _fence_inner(fenced), policy, classifier, fenced=True))
        pos = m.end()
    tail = text[pos:].strip()
    if tail:
        segs.append(_segment(tail, tail, policy, classifier, fenced=False))
    return _merge_prose(segs)
