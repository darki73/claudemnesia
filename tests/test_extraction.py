"""extract_conversation — the merge/re-index/filter rules recall cites against."""

from builders import arec, text_block, thinking_block, tool_use_block, urec

from claudemnesia.domain.extraction import extract_conversation
from claudemnesia.domain.models import Role


def test_consecutive_same_role_merges_and_reindexes():
    recs = [
        urec("hello", timestamp="t0"),
        arec([text_block("hi")], timestamp="t1"),
        arec([tool_use_block("Bash", command="ls")], timestamp="t2"),  # no text -> skipped
        arec([text_block("more")], timestamp="t3"),  # merges into prev assistant
        urec("bye", timestamp="t4"),
    ]
    c = extract_conversation(recs)
    assert [m.role for m in c.messages] == [Role.USER, Role.ASSISTANT, Role.USER]
    assert [m.index for m in c.messages] == [0, 1, 2]  # index == final position
    assert "hi" in c.messages[1].text and "more" in c.messages[1].text


def test_thinking_excluded_by_default():
    recs = [arec([thinking_block("secret reasoning"), text_block("visible")], timestamp="t0")]
    c = extract_conversation(recs)
    assert "secret" not in c.messages[0].text
    assert "visible" in c.messages[0].text


def test_meta_and_sidechain_excluded():
    recs = [
        urec("real", timestamp="t0"),
        arec([text_block("side")], isSidechain=True, timestamp="t1"),
        arec([text_block("meta")], isMeta=True, timestamp="t2"),
    ]
    c = extract_conversation(recs)
    assert len(c.messages) == 1 and "real" in c.messages[0].text


def test_compaction_summary_set_aside_as_marker():
    recs = [
        urec("before", timestamp="t0"),
        arec([text_block("the summary text")], isCompactSummary=True, timestamp="t1"),
        urec("after", timestamp="t2"),
    ]
    c = extract_conversation(recs)
    assert len(c.markers) == 1 and "summary" in c.markers[0].text
    assert [m.text for m in c.messages] == ["before", "after"]  # summary not inline
    assert [m.index for m in c.messages] == [0, 1]


def test_interrupt_marker_text_is_dropped():
    recs = [urec("[Request interrupted by user]", timestamp="t0"), urec("real one", timestamp="t1")]
    c = extract_conversation(recs)
    assert len(c.messages) == 1 and c.messages[0].text == "real one"
