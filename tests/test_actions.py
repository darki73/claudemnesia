"""actions projection — pull writes/commands, link to turns by timestamp, aggregate."""

from builders import arec, conv, msg, text_block, tool_use_block, urec

from claudemnesia.domain import actions
from claudemnesia.domain.models import Role


def test_extract_actions_keeps_writes_and_commands_drops_reads():
    recs = [
        arec([tool_use_block("Write", file_path="a.py"), text_block("wrote it")], timestamp="t1"),
        arec([tool_use_block("Edit", file_path="a.py")], timestamp="t2"),
        arec([tool_use_block("Bash", command="ls -la")], timestamp="t3"),
        arec([tool_use_block("Read", file_path="b.py")], timestamp="t4"),  # read = not a change
        urec("just talking", timestamp="t5"),  # not assistant
    ]
    got = {(a.kind, a.tool, a.target) for a in actions.extract_actions(recs)}
    assert got == {("write", "Write", "a.py"), ("edit", "Edit", "a.py"), ("command", "Bash", "ls -la")}


def test_link_to_turns_by_timestamp():
    c = conv([msg(Role.USER, "q", ts="t1", index=0), msg(Role.ASSISTANT, "a", ts="t3", index=1)])
    acts = [
        actions.Action("edit", "Edit", "f.py", timestamp="t4"),  # after t3 -> assistant turn 1
        actions.Action("command", "Bash", "ls", timestamp="t2"),
    ]  # between t1 and t3 -> turn 0
    actions.link_to_turns(acts, c)
    assert acts[0].turn == 1
    assert acts[1].turn == 0


def test_files_touched_aggregates_per_path():
    acts = [
        actions.Action("write", "Write", "a.py", timestamp="t1", turn=0),
        actions.Action("edit", "Edit", "a.py", timestamp="t2", turn=1),
        actions.Action("edit", "Edit", "a.py", timestamp="t3", turn=2),
        actions.Action("command", "Bash", "ls", timestamp="t4", turn=2),  # not a file
    ]
    files = actions.files_touched(acts)
    assert len(files) == 1
    f = files[0]
    assert (f.path, f.writes, f.edits, f.total) == ("a.py", 1, 2, 3)
    assert f.first_turn == 0 and f.last_turn == 2
