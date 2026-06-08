"""HeuristicClassifier — structural detectors (tier 1) and the statistical fallback."""

from claudemnesia.domain.classify import HeuristicClassifier, redundancy

C = HeuristicClassifier()


def test_traceback_is_trace():
    t = 'Traceback (most recent call last):\n  File "x.py", line 3, in <module>\n    boom()'
    r = C.classify(t)
    assert r.subtype == "trace" and r.is_machine


def test_diff_header_is_diff():
    assert C.classify("diff --git a/x b/x\n+added line\n-removed line").subtype == "diff"


def test_timestamped_lines_are_log():
    t = "\n".join(f"2026-01-01T00:00:{i:02d} INFO event {i}" for i in range(10))
    assert C.classify(t).subtype == "log"


def test_json_blob_is_data():
    t = "{" + ", ".join(f'"key{i}": {i}' for i in range(20)) + "}"
    assert len(t) > 120
    assert C.classify(t).subtype == "data"


def test_dialogue_prose_is_not_machine():
    t = (
        "We should probably refactor the retriever so it is easier to test.\n"
        "What do you think about splitting it into two smaller functions?"
    )
    r = C.classify(t)
    assert r.subtype == "prose" and not r.is_machine


def test_redundancy_flags_repeated_lines():
    gz, uniq = redundancy("same\nsame\nsame\nsame")
    assert uniq < 0.5  # 1 unique line of 4
    assert gz > 1.0  # compresses well
