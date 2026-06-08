"""CLI argument wiring — the parser maps each action verb / modifier correctly, and
the verbs are mutually exclusive. (Pure parsing; the runners are exercised end-to-end.)"""

import pytest

from claudemnesia.adapters.cli.app import build_parser

P = build_parser()


def test_recent_optional_count():
    assert P.parse_args(["--recent", "5"]).recent == 5
    assert P.parse_args(["--recent"]).recent == 8  # nargs='?' const default
    assert P.parse_args([]).recent is None  # not selected


def test_verbs_and_modifiers_map():
    assert P.parse_args(["--outline", "--role", "all"]).role == "all"
    assert P.parse_args(["--find", "tok"]).find == "tok"
    assert P.parse_args(["--turn", "3", "--context", "1"]).context == 1
    assert P.parse_args(["--dump", "33", "--dump-index", "2"]).dump_index == 2
    assert P.parse_args(["--since-compact"]).since_compact is True
    assert P.parse_args(["--across", "q", "--scope", "all"]).scope == "all"
    assert P.parse_args(["--find-across", "m"]).find_across == "m"
    assert P.parse_args(["--actions", "--kind", "command"]).kind == "command"


def test_action_verbs_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        P.parse_args(["--recent", "3", "--outline"])
