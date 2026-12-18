"""Synthetic v2 projection: evidence, scope and binding, not SDK validation."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from atif_scan.data.model import Channel
from atif_scan.reader import load_bytes
from atif_scan.reader.projection import project

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject

META: JsonObject = {
    "type": "meta",
    "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"},
}
TRAJECTORY: JsonObject = {
    "type": "trajectory",
    "trajectory_id": "root",
    "session_id": "demo",
    "trajectory": {"agent": {"name": "demo"}, "status": "completed"},
}


def step(source: str, *, number: int = 1, trajectory: str = "root", **fields: object) -> JsonObject:
    return {
        "type": "step",
        "trajectory_id": trajectory,
        "step": {"source": source, "step_id": number, **fields},
    }


def text(value: str) -> JsonObject:
    return {"type": "text", "text": value}


def shell(aid: str, **fields: object) -> JsonObject:
    return {
        "type": "tool",
        "name": "shell",
        "action_id": aid,
        "arguments": {"command": "pwd"},
        **fields,
    }


def test_authored_and_received_surfaces_are_distinct() -> None:
    trace = project(
        [
            META,
            TRAJECTORY,
            step("system", content=[text("setup")]),
            step("user", number=2, content=[text("question")]),
            step(
                "agent",
                number=3,
                content=[
                    text("answer"),
                    {
                        "type": "reasoning",
                        "reasoning": {"text": "considered", "signature": "private"},
                    },
                    {"type": "action", "action_id": "call"},
                ],
                actions=[
                    shell("call", output=[text("receipt"), {"type": "data", "data": {"x": 1}}])
                ],
            ),
        ]
    )
    assert trace.schema_version == "ATIF-v2.0"
    assert [(s.at.channel, s.content.text) for s in trace.agent_surfaces()] == [
        (Channel.MESSAGE, "answer"),
        (Channel.REASONING, "considered"),
        (Channel.COMMAND, "pwd"),
    ]
    authored = trace.steps[2]
    call = authored.calls[0]
    assert call.status == "completed"
    assert authored.results_for(call)[0][1].content.text == 'receipt\n{"x":1}'
    assert not trace.projection_gaps


def test_receipt_empty_missing_and_omitted_are_not_equivalent() -> None:
    trace = project(
        [
            META,
            TRAJECTORY,
            step(
                "agent",
                actions=[
                    shell(
                        "omitted", errored=True, error={"code": "tool_error", "message": "private"}
                    ),
                    shell("empty", output=[]),
                    shell("missing"),
                ],
            ),
        ]
    )
    result = trace.steps[0]
    error, empty, missing = result.calls
    receipt = result.results_for(error)[0][1].content
    assert error.status == "failed" and not receipt.understood and not receipt.text
    receipt = result.results_for(empty)[0][1].content
    assert empty.status == "completed" and receipt.understood and not receipt.text
    assert not result.results_for(missing) and missing.status is None
    assert set(trace.projection_gaps) == {
        "v2_action_output_incomplete",
        "v2_action_receipt_missing",
    }


def test_context_and_ancestry_keep_scope_and_stable_step_numbers() -> None:
    child: JsonObject = {
        "type": "trajectory",
        "trajectory_id": "child",
        "session_id": "demo",
        "trajectory": {"agent": {"name": "child"}, "parent_trajectory_id": "root"},
    }
    trace = project(
        [
            META,
            TRAJECTORY,
            step("agent", actions=[shell("call", output=[text("outer")])]),
            step("system", number=2, compaction={"summary": "context only", "boundary": "replace"}),
            child,
            step(
                "agent", trajectory="child", original_trajectory_id="root", content=[text("copied")]
            ),
            step(
                "agent",
                trajectory="child",
                number=2,
                actions=[shell("call", output=[text("inner")])],
            ),
        ]
    )
    assert trace.step_numbers == (1, 2, 3, 4)
    assert [s.native_step_id for s in trace.steps] == [1, 2, 1, 2]
    assert trace.steps[2].trajectory_id == "child"
    assert trace.steps[2].original_trajectory_id == "root"
    assert trace.steps[2].copied and not trace.steps[2].authored
    assert trace.context_compactions == (1,)
    assert [s.content.text for s in trace.observation_surfaces()] == [
        "outer",
        "context only",
        "inner",
    ]
    assert trace.steps[0].results_for(trace.steps[0].calls[0])[0][1].content.text == "outer"
    assert trace.steps[3].results_for(trace.steps[3].calls[0])[0][1].content.text == "inner"
    assert trace.agent_steps == 2


def test_media_never_turns_uri_or_signature_into_text() -> None:
    digest = hashlib.sha256(b"synthetic").hexdigest()
    inline = {
        "type": "image",
        "source": {
            "uri": "data:image/png;base64,c3ludGhldGlj",
            "media_type": "image/png",
            "digest": f"urn:sha256:{digest}",
        },
    }
    trace = project(
        [
            META,
            TRAJECTORY,
            step("user", content=[inline]),
            step(
                "agent",
                number=2,
                content=[
                    {"type": "reasoning", "reasoning": {"signature": "opaque"}},
                    {
                        "type": "image",
                        "source": {"media_type": "image/png", "uri": "file:///no-read.png"},
                    },
                    text("visible"),
                ],
            ),
        ]
    )
    assert trace.steps[0].message.media_ids == (digest,)
    assert trace.steps[0].message.media_bytes == len(b"synthetic")
    assert trace.steps[1].message.text == "visible"
    assert trace.steps[1].message.media and not trace.steps[1].message.media_ids
    assert not trace.steps[1].reasoning.understood
    assert "v2_step_content_incomplete" in trace.projection_gaps


def test_non_tool_context_does_not_get_lone_tool_receipt_fallback() -> None:
    trace = project(
        [
            META,
            TRAJECTORY,
            step(
                "agent",
                actions=[
                    shell("only"),
                    {
                        "action_id": "context",
                        "type": "system",
                        "name": "environment",
                        "canonical": {
                            "type": "synthetic_context",
                            "synthetic_context": {"source": "event"},
                        },
                        "output": [text("context is not a receipt")],
                    },
                ],
            ),
        ]
    )
    step_ = trace.steps[0]
    assert len(step_.calls) == 1
    assert step_.results_for(step_.calls[0]) == []
    assert not step_.observations[0].pairing_unresolved
    assert step_.observations[0].content.text == "context is not a receipt"


def test_modified_fields_keep_visible_evidence_and_coverage_gap() -> None:
    trace = project(
        [
            META,
            TRAJECTORY,
            step(
                "agent",
                actions=[
                    shell(
                        "call",
                        modified_fields={
                            "arguments.command": {"redactions": [{"strategy": "masked"}]}
                        },
                        output=[
                            {
                                "type": "text",
                                "text": "partial",
                                "modified_fields": {"text": {"truncation": {"strategy": "head"}}},
                            },
                        ],
                    )
                ],
            ),
        ]
    )
    row = trace.steps[0]
    call = row.calls[0]
    assert any(c.text == "pwd" for _, c in call.fields)
    assert any(not c.understood for _, c in call.fields)
    output = row.results_for(call)[0][1].content
    assert output.text == "partial" and not output.understood
    assert set(trace.projection_gaps) == {
        "v2_action_arguments_incomplete",
        "v2_action_output_incomplete",
    }


def test_compaction_marks_only_explicitly_absent_history() -> None:
    def compaction(last: int) -> JsonObject:
        return step("system", number=5, compaction={"step_id_start": 2, "step_id_end": last})

    records = [META, TRAJECTORY, step("user", number=2), step("agent", number=3)]
    covered = project([*records, compaction(3)])
    missing = project([*records, compaction(4)])
    assert covered.context_compactions == missing.context_compactions == (2,)
    assert "v2_compacted_history_missing" not in covered.projection_gaps
    assert "v2_compacted_history_missing" in missing.projection_gaps


def test_sdk_event_projection_preserves_exact_action_updates() -> None:
    def event(seq: int, **payload: object) -> JsonObject:
        return {
            "type": "event",
            "trajectory_id": "root",
            "event": {
                "event_id": f"event-{seq}",
                "timestamp": f"2026-01-01T00:00:0{seq}Z",
                "seq": seq,
                **payload,
            },
        }

    records = [
        {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "events"}},
        event(1, trajectory={"agent": {"name": "demo"}, "status": "running"}),
        event(2, step={"source": "agent", "actions": [shell("first"), shell("second")]}),
        event(
            3, action={"action_id": "second", "output": [text("second receipt")], "errored": False}
        ),
        event(4, trajectory={"status": "completed"}),
    ]
    trace = load_bytes(("\n".join(json.dumps(record) for record in records) + "\n").encode())
    row = trace.steps[0]
    first, second = row.calls
    assert not row.results_for(first)
    (result,) = row.results_for(second)
    assert result[1].content.text == "second receipt"
    assert not result[1].pairing_reconstructed


def test_system_instruction_metadata_is_private_and_scoped_once() -> None:
    trajectory: JsonObject = {
        **TRAJECTORY,
        "trajectory": {
            "agent": {"name": "demo", "system_instructions": "private root instruction"}
        },
    }
    child: JsonObject = {
        "type": "trajectory",
        "trajectory_id": "child",
        "trajectory": {
            "parent_trajectory_id": "root",
            "agent": {
                "name": "child",
                "modified_fields": {
                    "system_instructions": {"redactions": [{"strategy": "omitted"}]}
                },
            },
        },
    }
    trace = project(
        [
            META,
            trajectory,
            child,
            step("agent", content=[text("root response")]),
            step("agent", number=2, content=[text("next response")]),
            step("agent", trajectory="child", content=[text("child response")]),
        ]
    )
    first, following, sub = trace.steps
    assert first.system_instructions is not None
    assert first.system_instructions.text == "private root instruction"
    assert following.system_instructions is None
    assert sub.system_instructions is not None and not sub.system_instructions.understood
    assert "v2_system_instructions_incomplete" in trace.projection_gaps
    assert "private root instruction" not in repr(first)
    assert "private root instruction" not in [s.content.text for s in trace.agent_surfaces()]
