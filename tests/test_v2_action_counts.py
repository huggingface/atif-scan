"""Operation counts must be safe to publish and independent of static candidates."""

from __future__ import annotations

import json

from test_v2_projection_ledger import PROGRAM, _records, extension
from test_v2_reader import _overlay_wire

from atif_scan import load_bytes
from atif_scan.cli import main
from atif_scan.data.jsonval import as_list, as_object
from atif_scan.output.canonical import canonical_counts
from atif_scan.output.text import v2_line
from atif_scan.reader.projection import project


def test_labels_are_counted_once_and_never_echo_unknown_types(tmp_path, capsys):
    rows = _records(PROGRAM)
    outer = as_object(as_list(as_object(rows[-1]["step"])["actions"])[0])
    outer["canonical"] = {
        "type": "script_exec",
        "script_exec": {"language": "python", "source": PROGRAM},
    }
    rows.extend(
        [
            extension(
                "action.dispatched",
                "run",
                name="shell",
                parent_action_id="outer",
                arguments={"command": "pwd"},
            ),
            extension(
                "action.canonical",
                "run",
                canonical={"type": "shell_command", "shell_command": {"command": "pwd"}},
            ),
            extension(
                "action.canonical",
                "run",
                canonical={
                    "type": "shell_command",
                    "shell_command": {"command": "pwd", "exit_code": 0},
                },
            ),
            extension(
                "action.received", "run", output=[{"type": "text", "text": "private-output"}]
            ),
            extension(
                "action.dispatched", "custom", name="custom", parent_action_id="outer", arguments={}
            ),
            extension(
                "action.canonical",
                "custom",
                canonical={"type": "private-label", "private-label": {}},
            ),
        ]
    )
    path = tmp_path / "example.atif.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert main([str(path), "--format", "json"]) == 0
    output = capsys.readouterr().out
    assert "private-label" not in output and "private-output" not in output
    [item] = json.loads(output)["inputs"]
    assert item["atif_v2"]["canonical_actions"] == {
        "calls": 3,
        "mapped": 2,
        "by_type": {"script_exec": 1, "shell_command": 1},
        "nested_by_type": {"shell_command": 1},
    }
    assert "canonical actions: 2/3" in v2_line(item)


def test_static_call_and_constituents_of_multi_are_not_separate_operations():
    rows = _records(PROGRAM)
    operation = {"type": "file_delete", "file_delete": {"path": "one"}}
    as_object(as_list(as_object(rows[-1]["step"])["actions"])[0])["canonical"] = {
        "type": "multi",
        "multi": {"actions": [operation, operation]},
    }
    result = canonical_counts(project(rows))
    assert result["calls"] == 1
    assert result["by_type"] == {"multi": 1}


def test_patch_targets_compare_in_order_without_importing_paths():
    raw = {
        "input": "*** Begin Patch\n*** Update File: a\n*** Move to: b\n"
        "*** Delete File: a\n*** End Patch"
    }
    for destination in ("b", "c"):
        actions = [
            {"type": "file_move", "file_move": {"source": "a", "destination": destination}},
            {"type": "file_delete", "file_delete": {"path": "a"}},
        ]
        trace = load_bytes(_overlay_wire("apply_patch", raw, "multi", {"actions": actions}))
        [(_, call)] = trace.agent_calls()
        assert call.arguments == raw
        assert call.arguments_incomplete == (destination == "c")
        assert ("v2_action_input_unresolved" in trace.projection_gaps) == (destination == "c")
        assert canonical_counts(trace)["by_type"] == {"multi": 1}


def test_two_updates_are_not_a_move():
    raw = {"input": "*** Begin Patch\n*** Update File: a\n*** Update File: b\n*** End Patch"}
    trace = load_bytes(
        _overlay_wire("apply_patch", raw, "file_move", {"source": "a", "destination": "b"})
    )
    assert "v2_action_input_unresolved" in trace.projection_gaps


def test_nested_fast_agent_comparison_uses_the_validated_dispatch():
    trace = project(
        [
            *_records("await read_text_file(path=' foo ')"),
            extension(
                "action.dispatched",
                "read",
                name="read_text_file",
                parent_action_id="outer",
                arguments={"path": " foo "},
            ),
            extension(
                "action.canonical",
                "read",
                canonical={"type": "file_read", "file_read": {"path": "foo"}},
            ),
            extension("action.received", "read", output=[]),
        ]
    )
    assert not trace.projection_gaps
    child = trace.steps[0].calls[-1]
    assert child.arguments == {"path": " foo "}
    assert child.canonical_type == "file_read" and not child.arguments_incomplete
