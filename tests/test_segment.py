"""The classification gate — the project's safety-critical promise: dialogue prose is
NEVER collapsed, while large machine blocks are. Tests _decide directly (the policy
logic) and segment_text end-to-end."""

from claudemnesia.domain.classify import HeuristicClassifier
from claudemnesia.domain.models import SegmentKind
from claudemnesia.domain.policy import ExtractionPolicy
from claudemnesia.domain.segment import _decide, _fence_inner, segment_text

P = ExtractionPolicy()
C = HeuristicClassifier()


# --- _decide: the promise, unit-tested ---


def test_prose_is_never_dumped_however_huge():
    assert _decide("x" * 10_000, "prose", P, fenced=False) is SegmentKind.PROSE


def test_fenced_prose_is_a_snippet():
    assert _decide("x" * 10_000, "prose", P, fenced=True) is SegmentKind.SNIPPET


def test_small_machine_block_stays_inline():
    assert _decide("a short log line", "log", P, fenced=True) is SegmentKind.SNIPPET


def test_large_machine_subtype_collapses_to_dump():
    body = "\n".join(f"line {i}" for i in range(25))  # >= dump_line_floor lines
    assert _decide(body, "log", P, fenced=True) is SegmentKind.DUMP


def test_medium_code_stays_inline():
    # 'code' is a machine subtype but NOT in collapse_subtypes, so under the hard cap it
    # stays inline even past the size floor — real code isn't a firehose.
    body = "\n".join("x = compute(i)" for _ in range(30))
    assert _decide(body, "code", P, fenced=True) is SegmentKind.SNIPPET


def test_oversized_code_collapses_on_hard_cap():
    assert _decide("x" * (P.dump_hard_cap + 1), "code", P, fenced=True) is SegmentKind.DUMP


# --- segment_text: integration ---


def test_huge_prose_blob_is_one_prose_segment_not_a_dump():
    text = "\n".join(f"This is sentence number {i}, with assorted natural words and ideas." for i in range(80))
    segs = segment_text(text, P, C)
    assert len(segs) == 1
    assert segs[0].kind is SegmentKind.PROSE
    assert not segs[0].is_dump
    assert segs[0].char_len > P.dump_hard_cap  # huge, yet kept whole


def test_fence_splits_prose_and_code():
    text = "before the block\n\n```python\nprint('hi')\n```\n\nafter the block"
    segs = segment_text(text, P, C)
    assert [s.kind for s in segs] == [SegmentKind.PROSE, SegmentKind.SNIPPET, SegmentKind.PROSE]
    assert segs[1].text.startswith("```")


def test_large_fenced_log_becomes_a_dump():
    log = "\n".join(f"2026-01-01T00:00:{i:02d} INFO something happened {i}" for i in range(30))
    segs = segment_text(f"```\n{log}\n```", P, C)
    assert len(segs) == 1
    assert segs[0].kind is SegmentKind.DUMP
    assert segs[0].subtype == "log"


def test_fence_inner_strips_markers():
    assert _fence_inner("```py\ncode here\n```") == "code here"
