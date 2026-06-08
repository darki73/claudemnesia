"""QueryService — scope filters (role / range / since-compact) and cross-conversation
merge, with fakes so no model or filesystem is involved."""

from pathlib import Path

from builders import conv, msg

from claudemnesia.application.query_service import QueryService
from claudemnesia.domain.models import ConversationRef, Role
from claudemnesia.domain.search import SearchHit


class FakeExtraction:
    """Maps a ref (by session id) to a prebuilt Conversation, or raises if mapped to one."""

    def __init__(self, by_sid):
        self.by_sid = by_sid

    def extract(self, ref, policy):
        value = self.by_sid[ref.session_id]
        if isinstance(value, Exception):
            raise value
        return value


class FakeRetriever:
    """Returns every message as a hit, score = length of its text — deterministic ordering
    we control via the message text, no real ranking."""

    def search(self, conversation, query, *, k=10):
        return [SearchHit(message=m, score=float(len(m.text)), snippet="") for m in conversation.messages][:k]


def _ref(sid):
    return ConversationRef(path=Path(f"{sid}.jsonl"), session_id=sid)


def _scoping_conv():
    return conv(
        [
            msg(Role.USER, "uuuu", ts="t0", index=0),
            msg(Role.ASSISTANT, "aaaa", ts="t1", index=1),
            msg(Role.USER, "uuuu", ts="t3", index=2),
            msg(Role.ASSISTANT, "aaaa", ts="t4", index=3),
        ]
    )


def _svc(sid="s"):
    return QueryService(FakeExtraction({sid: _scoping_conv()}), FakeRetriever())


def test_role_scope_filters_to_user():
    hits = _svc().search(_ref("s"), "q", k=10, role=Role.USER)
    assert {h.message.index for h in hits} == {0, 2}
    assert all(h.message.role is Role.USER for h in hits)


def test_after_and_before_scope_by_turn_index():
    svc = _svc()
    assert {h.message.index for h in svc.search(_ref("s"), "q", k=10, after=1)} == {2, 3}
    assert {h.message.index for h in svc.search(_ref("s"), "q", k=10, before=2)} == {0, 1}


def test_since_compact_scopes_to_post_boundary_turns():
    c = _scoping_conv()
    c.markers = [msg(Role.USER, "summary", ts="t2")]  # boundary between index 1 and 2
    svc = QueryService(FakeExtraction({"s": c}), FakeRetriever())
    hits = svc.search(_ref("s"), "q", k=10, since_compact=True)
    assert {h.message.index for h in hits} == {2, 3}


def test_search_across_merges_by_score_and_skips_broken():
    conv_a = conv([msg(Role.ASSISTANT, "aaa", ts="t1", index=0)], session_id="A")  # score 3
    conv_b = conv([msg(Role.ASSISTANT, "aaaaaa", ts="t1", index=0)], session_id="B")  # score 6
    svc = QueryService(
        FakeExtraction({"A": conv_a, "B": conv_b, "C": RuntimeError("corrupt transcript")}), FakeRetriever()
    )
    results = svc.search_across([_ref("A"), _ref("B"), _ref("C")], "q", k=10)
    # merged, sorted by score desc; the raising ref C is skipped, not fatal
    assert [ref.session_id for ref, _ in results] == ["B", "A"]
    assert [round(hit.score) for _, hit in results] == [6, 3]
