"""navigate — orientation primitives + grep that sees inside dumps."""

from builders import conv, msg, seg

from claudemnesia.domain import navigate
from claudemnesia.domain.models import Role, SegmentKind


def _c():
    return conv(
        [
            msg(Role.USER, "first question about apples", ts="t0", index=0),
            msg(Role.ASSISTANT, "answer about apples", ts="t1", index=1),
            msg(Role.USER, "second question", ts="t2", index=2),
        ]
    )


def test_recent_returns_tail_in_order():
    assert [m.index for m in navigate.recent(_c(), 2)] == [1, 2]


def test_outline_defaults_to_user_turns():
    c = _c()
    assert [m.index for m in navigate.outline(c)] == [0, 2]
    assert [m.index for m in navigate.outline(c, role=None)] == [0, 1, 2]


def test_since_last_compact_no_marker():
    marker, after = navigate.since_last_compact(_c())
    assert marker is None and after == []


def test_since_last_compact_splits_by_timestamp():
    c = _c()
    c.markers = [msg(Role.USER, "summary", ts="t1")]  # boundary at t1
    marker, after = navigate.since_last_compact(c)
    assert marker is not None
    assert [m.index for m in after] == [2]  # only ts strictly after t1


def test_dump_segments_lists_only_dumps_in_order():
    prose = seg("intro")
    dump = seg("BIG", kind=SegmentKind.DUMP, subtype="log")
    m = msg(Role.ASSISTANT, segments=[prose, dump], index=0, ts="t0")
    assert navigate.dump_segments(m) == [dump]


def test_grep_finds_inside_dump_and_reports_location():
    prose = seg("intro with Needle in prose")
    dump = seg("noise\nERROR boom Needle here\nmore", kind=SegmentKind.DUMP, subtype="log")
    m = msg(Role.ASSISTANT, segments=[prose, dump], index=0, ts="t0")
    hits = navigate.grep(conv([m]), "Needle")
    by_dump = {h.dump_index: h for h in hits}
    assert set(by_dump) == {None, 0}  # prose hit + dump hit
    assert by_dump[0].offset == dump.text.lower().find("needle")


def test_grep_aggregates_prose_segments_of_one_turn():
    m = msg(Role.USER, segments=[seg("alpha beta"), seg("beta gamma")], index=0, ts="t0")
    hits = navigate.grep(conv([m]), "beta")
    assert len(hits) == 1
    assert hits[0].count == 2 and hits[0].dump_index is None
