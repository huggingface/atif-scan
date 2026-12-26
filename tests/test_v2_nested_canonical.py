"""Code Mode canonical snapshots describe dispatches, never replace them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from test_v2_projection_ledger import PROGRAM, _records, extension

from atif_scan.data.jsonval import as_list, as_object
from atif_scan.data.model import Channel
from atif_scan.reader.projection import project

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject


def _dispatch(name: str = "shell", **args: object) -> JsonObject:
    return extension(
        "action.dispatched", "inner", name=name, parent_action_id="outer", arguments=args
    )


def _receipt() -> JsonObject:
    return extension(
        "action.received", "inner", errored=False, output=[{"type": "text", "text": "result"}]
    )


def _shell(command: str = "pwd", **fields: object) -> JsonObject:
    return {
        "type": "shell_command",
        "shell_command": {"command": command, **fields},
    }


def _note(canonical: object, aid: str = "inner", **fields: object) -> JsonObject:
    return extension("action.canonical", aid, canonical=canonical, **fields)


def test_cumulative_snapshots_are_one_operation_with_one_receipt() -> None:
    mcp = {"mcp": {"server_name": "svc", "tool_name": "run"}}
    trace = project(
        [
            *_records(PROGRAM),
            _dispatch(command="pwd"),
            _note({"type": "mcp_tool", **mcp}),
            _note({**mcp, **_shell()}),
            _note({**mcp, **_shell(exit_code=1)}),
            _note({**mcp, **_shell(exit_code=1)}),
            _receipt(),
        ]
    )
    row = trace.steps[0]
    parent, child = row.calls
    assert not trace.projection_gaps and trace.tool_calls == 2
    assert parent.canonical_type is None and child.canonical_type == "shell_command"
    assert child.provenance == "runtime_recorded" and child.status == "completed"
    assert child.result_id == parent.id
    assert row.results_for(child) == [(1, row.observations[1])]
    assert row.observations[1].content.text == "result"


@pytest.mark.parametrize(
    "notes",
    [
        [_note(_shell(), aid="orphan")],
        [_note(_shell(), aid="outer")],
        [_note(_shell(), aid="")],
        [_note(_shell(), version=2)],
        [_note(_shell(), session_id="different")],
        [_note(_shell(), session_id=False)],
        [_note(_shell(), trajectory_id="unknown")],
        [{**_note(_shell()), "trajectory_id": "different"}],
        [_note(None)],
        [_note({"type": "shell_command"})],
        [_note(_shell()), _note(_shell("different")), _note(_shell())],
    ],
)
def test_unbound_or_inconsistent_notes_leave_dispatch_intact(notes: list[JsonObject]) -> None:
    trace = project([*_records(PROGRAM), _dispatch(command="pwd"), *notes, _receipt()])
    row = trace.steps[0]
    parent, child = row.calls
    assert trace.projection_gaps == ("v2_fast_agent_extension_unresolved",)
    assert parent.canonical_type is child.canonical_type is None
    assert trace.tool_calls == 2 and child.status == "completed"
    assert row.results_for(child)[0][1].content.text == "result"


def test_canonical_result_is_not_a_receipt() -> None:
    trace = project([*_records(PROGRAM), _dispatch(command="pwd"), _note(_shell(exit_code=0))])
    row = trace.steps[0]
    _, child = row.calls
    assert child.status == "in_progress" and not row.results_for(child)
    assert "v2_action_receipt_missing" in trace.projection_gaps


@pytest.mark.parametrize(
    "note",
    [
        _note(_shell("not-authored")),
        _note(_shell(), modified_fields={"canonical.shell_command.command": {}}),
    ],
)
def test_disputed_target_does_not_change_raw_evidence_or_count(note: JsonObject) -> None:
    trace = project([*_records(PROGRAM), _dispatch(command="pwd"), note, _receipt()])
    _, child = trace.steps[0].calls
    assert trace.projection_gaps == ("v2_action_input_unresolved",)
    assert trace.tool_calls == 2 and child.arguments_incomplete
    assert child.arguments == {"command": "pwd"}
    assert [f.text for _, f in child.fields if f.understood] == ["pwd"]
    assert any(ch == Channel.COMMAND and not f.understood for ch, f in child.fields)


@pytest.mark.parametrize(
    ("extra", "accept", "count"),
    [("", "text", 2), ("", "other", 3), ("\nawait local(item='other')", "text", 4)],
)
def test_redaction_merges_count_only_for_unique_compatible_literal(
    extra: str, accept: str, count: int
) -> None:
    program = "await local(headers={'Authorization': 'synthetic', 'Accept': 'text'})" + extra
    trace = project(
        [
            *_records(program),
            _dispatch("local", headers={"Authorization": "[redacted]", "Accept": accept}),
            _receipt(),
        ]
    )
    row = trace.steps[0]
    _, static, *others, child = row.calls
    assert trace.tool_calls == count and all(c.counts_as_call for c in others)
    assert static.counts_as_call == (count != 2)
    assert static.provenance == "static_inferred" and not row.results_for(static)
    assert child.provenance == "runtime_recorded" and child.arguments_incomplete
    assert trace.projection_gaps == ("v2_action_arguments_incomplete",)
    assert any(not f.understood for _, f in child.fields)
    assert all(f.text != "synthetic" for _, f in child.fields)
    assert row.results_for(child)[0][1].content.text == "result"


def test_redacted_exact_signatures_still_replace_multiple_static_calls() -> None:
    records = _records(
        "await local(token='[redacted]', item='a')\nawait local(token='[redacted]', item='b')"
    )
    for item in ("a", "b"):
        records.append(
            extension(
                "action.dispatched",
                item,
                name="local",
                parent_action_id="outer",
                arguments={"token": "[redacted]", "item": item},
            )
        )
        records.append(extension("action.received", item, errored=False, output=[]))
    trace = project(records)
    row = trace.steps[0]
    _, first, second = row.calls
    assert trace.tool_calls == 3
    for child in (first, second):
        assert child.provenance == "runtime_recorded" and child.arguments_incomplete
        assert len(row.results_for(child)) == 1


def test_redacted_string_input_keeps_static_evidence_without_extra_count() -> None:
    records = _records("await tools.apply_patch('synthetic');")
    step = as_object(records[-1]["step"])
    as_object(as_list(step["actions"])[0])["name"] = "exec"
    trace = project([*records, _dispatch("apply_patch", input="[redacted]"), _receipt()])
    row = trace.steps[0]
    _, static, child = row.calls
    assert trace.tool_calls == 2 and not static.counts_as_call
    assert static.provenance == "static_inferred" and not row.results_for(static)
    assert child.arguments == {"input": "[redacted]"} and child.arguments_incomplete
    assert row.results_for(child)[0][1].content.text == "result"
