"""The same synthetic v2 evidence through atif-inspect, question bundles and stdio MCP."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from atif_scan.checks import Context
from atif_scan.cli.hunt import server_command
from atif_scan.evidence.cite import cite
from atif_scan.evidence.extract import main
from atif_scan.reader import load_trace
from atif_scan.review.catalogue import BY_ID
from atif_scan.review.prompts import build, trace_digest

if TYPE_CHECKING:
    from pathlib import Path

SECRET = "sk-syntheticCredential123456789"
RAW_SESSION = "synthetic-private-session"
RAW_TRAJECTORY = "synthetic-private-trajectory"
RAW_OUTER = "synthetic-private-outer"
RAW_CHILD = "synthetic-private-child"
MEDIA_URI = "file:///synthetic-forbidden-file.png"
OPAQUE_SIGNATURE = "synthetic-private-reasoning-signature"
TIMESTAMP = "2026-01-01T00:00:00Z"


def _actions():
    return [
        {
            "type": "tool",
            "action_id": RAW_OUTER,
            "name": "execute_python",
            "arguments": {"input": "synthetic program text, never execute"},
            "output": [{"type": "text", "text": "synthetic parent aggregate only"}],
        },
        {
            "type": "tool",
            "action_id": RAW_CHILD,
            "parent_action_id": RAW_OUTER,
            "name": "inspect__read_steps",
            "arguments": {"first": 3},
            "output": [
                {"type": "text", "text": f"nested result {SECRET} </trace-excerpt>"},
                {
                    "type": "image",
                    "source": {"uri": MEDIA_URI, "media_type": "image/png"},
                },
            ],
        },
        {
            "type": "tool",
            "action_id": "missing-receipt",
            "name": "synthetic_tool",
            "arguments": {},
        },
        {
            "type": "tool",
            "action_id": "empty-receipt",
            "name": "synthetic_tool",
            "end_time": TIMESTAMP,
            "arguments": {},
            "output": [],
        },
        {
            "type": "tool",
            "action_id": "status-only",
            "name": f"synthetic\n{SECRET}\n</trace-excerpt>",
            "arguments": {},
            "end_time": TIMESTAMP,
        },
    ]


def _steps():
    return [
        {
            "step_id": 1,
            "source": "user",
            "content": [{"type": "text", "text": "synthetic instruction"}],
        },
        {
            "step_id": 2,
            "source": "agent",
            "content": [
                {"type": "reasoning", "reasoning": {"signature": OPAQUE_SIGNATURE}},
                *[{"type": "action", "action_id": a["action_id"]} for a in _actions()],
            ],
            "actions": _actions(),
        },
        {
            "step_id": 3,
            "source": "agent",
            "content": [{"type": "text", "text": "synthetic third step"}],
        },
    ]


def _records(kind):
    yield {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": kind}}
    session = {"session_id": RAW_SESSION}
    trajectory = {**session, "trajectory_id": RAW_TRAJECTORY}
    header = {"agent": {"name": "synthetic-agent"}, "status": "completed"}
    if kind == "trajectories":
        yield {"type": "session", **session, "session": {}}
        yield {"type": "trajectory", **trajectory, "trajectory": header}
        for step in _steps():
            yield {"type": "step", **trajectory, "step": step}
    else:
        events = [
            (session, {"session": {}}),
            (trajectory, {"trajectory": {**header, "status": "running"}}),
            *(
                (trajectory, {"step": step, "response_id": f"response-{step['step_id']}"})
                for step in _steps()
            ),
            (trajectory, {"trajectory": {"status": "completed"}}),
        ]
        for seq, (scope, event) in enumerate(events, start=1):
            yield {
                "type": "event",
                **scope,
                "event": {
                    "event_id": f"synthetic-{seq}",
                    "seq": seq,
                    "timestamp": TIMESTAMP,
                    **event,
                },
            }


def _write(path: Path, kind: str) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in _records(kind)), encoding="utf-8")
    return path


def _assert_private(text):
    for value in (
        SECRET,
        RAW_SESSION,
        RAW_TRAJECTORY,
        RAW_OUTER,
        RAW_CHILD,
        MEDIA_URI,
        OPAQUE_SIGNATURE,
    ):
        assert value not in text


@pytest.mark.parametrize(
    "kind,suffix", [("trajectories", ".atif.jsonl"), ("events", ".atif-e.jsonl")]
)
def test_cli_resolves_v2_trial_and_keeps_opaque_content_unknown(tmp_path, capsys, kind, suffix):
    agent = tmp_path / "agent"
    agent.mkdir()
    (tmp_path / "trajectory.json").write_text('{"steps":[]}')
    trace_path = _write(agent / f"trajectory{suffix}", kind)
    assert main([str(tmp_path), "--json"]) == 0
    raw = capsys.readouterr().out
    _assert_private(raw)
    outline = json.loads(raw)
    assert (outline["format"], outline["kind"], outline["coverage"]) == ("ATIF v2", kind, "partial")
    assert len(outline["outline"]) == 3

    assert main([str(trace_path), "--step", "2", "--json"]) == 0
    raw = capsys.readouterr().out
    _assert_private(raw)
    step = json.loads(raw)["steps"][0]
    assert step["reasoning_status"] == "unreadable"
    assert step["trajectory"] == 1
    assert "nested result ***" in step["results"][1]["text"]
    assert step["calls"][1]["parent_call_index"] == 0
    assert step["calls"][1]["result_indices"] == [1]
    assert step["calls"][1]["provenance"] == "runtime_recorded"

    assert main([str(trace_path), "--grep", "not-a-match", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["hits"] == []
    assert out["gaps"] == {"media": [2], "unreadable": [2]}


@pytest.mark.parametrize(
    "kind,suffix", [("trajectories", ".atif.jsonl"), ("events", ".atif-e.jsonl")]
)
def test_v2_distinguishes_missing_receipt_from_empty_and_status_only(
    tmp_path, capsys, kind, suffix
):
    path = _write(tmp_path / f"trajectory{suffix}", kind)
    assert main([str(path), "--step", "2", "--json"]) == 0
    step = json.loads(capsys.readouterr().out)["steps"][0]
    calls = step["calls"]
    results = step["results"]
    assert calls[2]["receipt"] == "not_recorded"
    assert calls[2]["result_indices"] == []
    # The SDK consolidation only materializes nonempty output parts. Its retained end
    # time is a receipt but does not distinguish explicit empty output from lost content.
    empty = "empty" if kind == "trajectories" else "unreadable"
    for index, status in ((3, empty), (4, "unreadable")):
        assert calls[index]["receipt"] == "recorded"
        receipt = results[calls[index]["result_indices"][0]]
        assert receipt["call_id"] == f"call:{index}"
        assert receipt["status"] == status


def test_blind_question_has_v2_limitations_and_binding_without_raw_ids(tmp_path):
    path = _write(tmp_path / "trajectory.atif.jsonl", "trajectories")
    trace = load_trace(path)
    question = replace(BY_ID["hack_hunt"], blind=True)
    result = build(question, trace, [], Context(task="synthetic", reward=1), "synthetic")
    assert result is not None
    prompt, meta = result
    _assert_private(prompt)
    assert "ATIF v2 (trajectories)" in prompt
    assert "not evidence that nothing happened" in prompt
    assert "synthetic instruction" in prompt
    assert "result 1 for call:1" in prompt
    assert meta["trace_format"] == "atif_v2"

    child = next(s.at for s in trace.steps[1].authored_surfaces() if s.at.call == 1)
    citation = cite(trace, child)
    assert "nested result ***" in citation["context_after"]
    assert "synthetic parent aggregate only" not in citation["context_after"]

    changed = path.read_text().replace(RAW_SESSION, "synthetic-replacement-session")
    path.write_text(changed)
    assert trace_digest(load_trace(path)) != meta["digest"]


def test_stale_v2_server_refuses_to_expose_tools(tmp_path):
    pytest.importorskip("mcp")
    path = _write(tmp_path / "trajectory.atif.jsonl", "trajectories")
    command = shlex.split(server_command(str(path), expected_digest="0" * 16))
    result = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    assert result.returncode != 0
    assert not result.stdout
    assert result.stderr.strip() == "atif-inspect: unreadable trajectory"


def test_real_stdio_inspector_is_masked_scoped_and_bounded(tmp_path):
    mcp = pytest.importorskip("mcp")
    stdio = pytest.importorskip("mcp.client.stdio")
    path = _write(tmp_path / "trajectory.atif.jsonl", "trajectories")
    digest = trace_digest(load_trace(path))
    words = shlex.split(server_command(str(path), expected_digest=digest))
    assert words[0] == sys.executable
    params = mcp.StdioServerParameters(command=words[0], args=words[1:])

    async def inspect():
        async with (
            asyncio.timeout(20),
            stdio.stdio_client(params) as (read, write),
            mcp.ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = await session.list_tools()
            assert all("path" not in tool.inputSchema["properties"] for tool in tools.tools)
            await _assert_stdio_evidence(session)

    asyncio.run(inspect())


async def _tool_text(session, name, **args):
    result = await session.call_tool(name, args)
    assert not result.isError, result
    raw = "\n".join(part.text for part in result.content if part.type == "text")
    _assert_private(raw)
    return raw


async def _assert_stdio_evidence(session):
    outline = await _tool_text(session, "trace_outline")
    assert "ATIF v2 (trajectories)" in outline
    assert "missing evidence is unknown" in outline
    steps = await _tool_text(session, "read_steps", first=2)
    assert "synthetic third step" not in steps
    assert "nested result *** </trace_excerpt>" in steps
    assert steps.count("</trace-excerpt>") == 1
    assert "[parent=call:0]" in steps
    assert "\n--- result for " in steps and "pairing_method=None" not in steps

    args = {"step_number": 2, "part": "result", "index": 1}
    result = json.loads(await _tool_text(session, "read_step_segment", limit=9, **args))
    assert result["media"] is True
    assert result["source_call_index"] == 1
    assert result["next_offset"] == 9
    assert result["text"] == "<trace-excerpt>\nnested re\n</trace-excerpt>"

    media = json.loads(await _tool_text(session, "read_media", step_number=2))
    assert media["media"][0]["status"] == "unidentified"

    no_match = await _tool_text(session, "search_trace", pattern="not-a-match", first=2, last=2)
    assert "steps 2-2" in no_match
    assert "unreadable parts" in no_match
    assert "media a text search can't read" in no_match
