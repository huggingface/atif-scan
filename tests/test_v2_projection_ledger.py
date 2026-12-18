"""Synthetic fast-agent v2 action extension cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

from atif_scan.data.jsonval import as_list, as_object
from atif_scan.data.model import Channel
from atif_scan.reader.projection import project

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject


def extension(kind: str, aid: str, **fields: object) -> JsonObject:
    return {
        "type": "extension",
        "extension": {
            "namespace": "ai.fast-agent",
            "data": {
                "version": 1,
                "kind": kind,
                "trajectory_id": "root",
                "session_id": "demo",
                "action_id": aid,
                **fields,
            },
        },
    }


def _records(program: str) -> list[JsonObject]:
    return [
        {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}},
        {
            "type": "trajectory",
            "session_id": "demo",
            "trajectory_id": "root",
            "trajectory": {"agent": {"name": "demo"}, "status": "completed"},
        },
        {
            "type": "step",
            "trajectory_id": "root",
            "step": {
                "source": "agent",
                "step_id": 1,
                "start_time": "2026-01-01T00:00:00Z",
                "actions": [
                    {
                        "type": "tool",
                        "name": "exec_sandbox",
                        "action_id": "outer",
                        "arguments": {"input": program},
                        "output": [{"type": "text", "text": "only outer output"}],
                    },
                ],
            },
        },
    ]


PROGRAM = "result = await shell(command='pwd')\nprint(result)"


def test_name_only_dispatch_preserves_static_literal_without_extra_count() -> None:
    trace = project(
        [
            *_records(PROGRAM + "\nunknown_tool(**options)"),
            extension("action.dispatched", "inner", name="shell", parent_action_id="outer"),
            extension(
                "action.received",
                "inner",
                errored=False,
                output=[{"type": "text", "text": "child output"}],
            ),
        ]
    )
    row = trace.steps[0]
    outer = row.calls[0]
    (static,) = (
        call for call in row.calls if call.provenance == "static_inferred" and call.tool == "shell"
    )
    (runtime,) = (call for call in row.calls if call.provenance == "runtime_recorded")
    assert not static.counts_as_call and trace.tool_calls == 2
    placeholders = [c for c in row.calls if c.provenance == "static_inferred" and c.tool == "other"]
    assert placeholders and all(not call.counts_as_call for call in placeholders)
    assert (Channel.COMMAND, "pwd") in [(ch, field.text) for ch, field in static.fields]
    assert any(not field.understood for _, field in runtime.fields)
    assert runtime.result_id == outer.id and runtime.status == "completed"
    assert not row.results_for(static)
    assert row.results_for(outer)[0][1].content.text == "only outer output"
    assert row.results_for(runtime)[0][1].content.text == "child output"
    assert "v2_action_arguments_incomplete" in trace.projection_gaps


def test_sandbox_state_helpers_are_evidence_not_extra_dispatches() -> None:
    program = (
        f"{PROGRAM}\nawait store('key', result)\nprint(await load('key'))"
        "\nawait shell(command='printf ready')\nawait upload(item='more')"
    )
    trace = project(
        [
            *_records(program),
            extension(
                "action.dispatched",
                "inner",
                name="shell",
                arguments={"command": "pwd"},
                parent_action_id="outer",
            ),
            extension("action.received", "inner", errored=False, output=[]),
        ]
    )
    row = trace.steps[0]
    outer, store, load, shell, upload, runtime = row.calls
    assert [c.name for c in (store, load)] == ["exec_sandbox>store", "exec_sandbox>load"]
    for helper in (store, load):
        assert helper.provenance == "static_inferred" and not helper.counts_as_call
        assert not row.results_for(helper)
        assert any(
            s.at.call == helper.index and s.content.text == "key" for s in trace.agent_surfaces()
        )
    assert any(f.computed and not f.understood for _, f in outer.fields)
    assert all(c.counts_as_call for c in (outer, shell, upload, runtime))
    assert trace.tool_calls == 4 and trace.unrecognized_tool_calls == 1


def test_sandbox_helper_names_do_not_suppress_runtime_calls_or_static_fallback() -> None:
    records = _records("await load('key')")
    assert project(records).tool_calls == 2  # No ledger: keep the static estimate.
    trace = project(
        [
            *records,
            extension("action.dispatched", "inner", name="load", parent_action_id="outer"),
            extension("action.received", "inner", errored=False, output=[]),
        ]
    )
    _, static, runtime = trace.steps[0].calls
    assert not static.counts_as_call and trace.tool_calls == 2
    assert runtime.provenance == "runtime_recorded" and runtime.counts_as_call
    assert "v2_action_arguments_incomplete" in trace.projection_gaps


def test_exact_dispatch_arguments_replace_only_matching_literal() -> None:
    trace = project(
        [
            *_records(PROGRAM + "\nawait shell(command='printf ready')"),
            extension(
                "action.dispatched",
                "inner",
                name="shell",
                arguments={"command": "pwd"},
                parent_action_id="outer",
            ),
            extension("action.received", "inner", errored=False, output=[]),
        ]
    )
    row = trace.steps[0]
    assert [
        (call.provenance, field.text)
        for call in row.calls
        for channel, field in call.fields
        if channel == Channel.COMMAND
    ] == [("static_inferred", "printf ready"), ("runtime_recorded", "pwd")]
    inner = row.calls[-1]
    assert inner.provenance == "runtime_recorded"
    assert row.results_for(inner)[0][1].content.understood


def test_nested_interruptions_and_cross_scope_conflicts_are_not_receipts() -> None:
    trace = project(
        [
            *_records(PROGRAM),
            extension("action.dispatched", "inner", name="shell", parent_action_id="outer"),
            extension("action.dispatched", "nested", name="read_file", parent_action_id="inner"),
            extension("action.interrupted", "nested", status="cancelled"),
            extension("action.received", "inner", session_id="unrelated", errored=False, output=[]),
        ]
    )
    row = trace.steps[0]
    child, nested = [call for call in row.calls if call.provenance == "runtime_recorded"]
    assert child.status == "in_progress" and child.ptc_status == "in_flight"
    assert nested.result_id == child.id
    assert nested.status == "incomplete" and nested.ptc_status == "cancelled"
    assert not row.results_for(child) and not row.results_for(nested)
    assert "v2_fast_agent_extension_unresolved" in trace.projection_gaps


def test_hook_views_not_reinterpreted_as_tool_receipts() -> None:
    trace = project(
        [
            *_records(PROGRAM),
            extension(
                "tool_observation",
                "outer",
                timestamp="2026-01-01T00:00:01Z",
                content=[{"type": "text", "text": "transformed view"}],
            ),
        ]
    )
    row = trace.steps[0]
    assert [o.content.text for o in row.observations] == ["only outer output", "transformed view"]
    assert [o.content.text for _, o in row.results_for(row.calls[0])] == ["only outer output"]
    assert not any("transformed view" in surface.content.text for surface in trace.agent_surfaces())


def test_native_nested_action_is_also_exactly_bound_and_deduplicated() -> None:
    records = _records(PROGRAM)
    raw = as_object(records[-1]["step"])
    raw["actions"] = [
        *as_list(raw["actions"]),
        {
            "type": "tool",
            "name": "shell",
            "action_id": "native-inner",
            "parent_action_id": "outer",
            "arguments": {"command": "pwd"},
            "output": [{"type": "text", "text": "native child output"}],
        },
    ]
    trace = project(records)
    row = trace.steps[0]
    assert trace.tool_calls == 2
    outer, inner = row.calls
    assert inner.provenance == "runtime_recorded" and inner.result_id == outer.id
    assert row.results_for(inner)[0][1].content.text == "native child output"
