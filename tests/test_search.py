"""search primitives — tokenize, searchable_text (dumps capped, thinking out), snippet."""

from builders import msg, seg

from claudemnesia.domain.models import Role, SegmentKind
from claudemnesia.domain.search import make_snippet, searchable_text, tokenize


def test_tokenize_lowercases_and_drops_singletons():
    assert tokenize("Hello, WORLD! a 42") == ["hello", "world", "42"]


def test_searchable_text_caps_dump_head():
    m = msg(Role.USER, segments=[seg("X" * 500, kind=SegmentKind.DUMP, subtype="log")])
    s = searchable_text(m, dump_cap=200)
    assert "[log]" in s
    assert s.count("X") == 200  # only the 200-char head participates


def test_searchable_text_excludes_thinking():
    m = msg(
        Role.ASSISTANT,
        segments=[seg("hidden reasoning", kind=SegmentKind.THINKING, subtype="thinking"), seg("visible answer")],
    )
    s = searchable_text(m)
    assert "hidden" not in s and "visible" in s


def test_make_snippet_centers_on_first_term():
    s = make_snippet("the quick brown fox jumps over", ["brown"], width=12)
    assert "brown" in s
    assert s.startswith("…")  # trimmed from the left
