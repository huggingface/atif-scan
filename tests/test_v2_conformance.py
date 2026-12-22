"""Opt-in scanner contracts against the upstream synthetic ATIF v2 cases.

Point ATIF_SCAN_CONFORMANCE at a local conformance/v2 directory (docs/atif-v2.md).
Only fixture data is read. No upstream code, downloads or real recordings are needed.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import atif
import pytest

from atif_scan import TraceError, load_bytes, load_trace
from atif_scan.data.jsonval import as_list, as_object

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject
    from atif_scan.data.model import Trace

_ROOT = os.environ.get("ATIF_SCAN_CONFORMANCE")
if not _ROOT:
    pytest.skip("set ATIF_SCAN_CONFORMANCE to conformance/v2", allow_module_level=True)
ROOT = Path(_ROOT).expanduser()


def _cases(*suites: str) -> list[Path]:
    cases = []
    for suite in suites:
        paths = sorted((ROOT / suite).glob("*/input.atif*.jsonl"))
        assert paths, f"Missing ATIF cases: {suite}"
        cases.extend(paths)
    return cases


def _id(path: Path) -> str:
    return path.parent.relative_to(ROOT).as_posix()


def _metadata(path: Path) -> JsonObject:
    case = path.with_name("case.json")
    return as_object(json.loads(case.read_bytes())) if case.exists() else {}


@pytest.mark.parametrize("path", _cases("events/invalid", "trajectories/invalid"), ids=_id)
def test_invalid_wire_never_clears_validation(path: Path):
    data = path.read_bytes()
    required = as_list(_metadata(path).get("rules"))
    assert required
    findings = atif.validate_bytes(data)
    assert any(f.severity == "ERROR" for f in findings)
    assert set(required) <= {f.rule_id for f in findings}
    try:
        trace = load_bytes(data)
    except TraceError:
        return  # The strict reader can reject instead of recovering a prefix.
    assert trace.v2 and trace.v2.errors and "invalid_document" in trace.projection_gaps
    assert set(required) <= set(trace.v2.errors + trace.v2.warnings)


@pytest.mark.parametrize("path", _cases("events/valid", "trajectories/valid"), ids=_id)
def test_valid_wire_and_replay_are_distinct(path: Path):
    data = path.read_bytes()
    findings = atif.validate_bytes(data)
    assert not any(f.severity == "ERROR" for f in findings)
    if path.parent.name == "forward-compat-v2.1":
        with pytest.raises(TraceError):
            load_bytes(data)  # Scanner evidence mappings are 2.0 only.
        return
    trace = load_bytes(data)
    assert trace.v2
    assert {f.rule_id for f in findings if f.severity == "WARNING"} <= set(trace.v2.warnings)
    if trace.v2.errors:
        # Some valid event prefixes never declare the required consolidated agent.
        assert trace.v2.kind == "events" and "running" in trace.projection_gaps
        assert set(trace.v2.errors) == {"consolidation-missing-agent-name", "schema-violation"}


def _native_steps(trace: Trace):
    # Self-contained goldens can include more copied ancestors than delta replay.
    native = (s for s in trace.steps if not s.copied)
    return [replace(s, index=i, step_id=i + 1) for i, s in enumerate(native)]


@pytest.mark.parametrize("path", _cases("consolidation", "hydration", "reader"), ids=_id)
def test_golden_evidence(path: Path):
    if _id(path) == "reader/unknown-record-and-meta-field":
        with pytest.raises(TraceError):
            load_trace(path)  # The upstream recovery reader is more permissive.
        return
    actual = load_trace(path)
    assert actual.v2 and actual.v2_usage
    case = _metadata(path)
    if path.parent.parent.name == "consolidation":
        assert set(as_list(case.get("rules"))) <= set(actual.v2.errors + actual.v2.warnings)
    (expected_path,) = path.parent.glob("expected.atif*.jsonl")
    if case.get("allow_invalid_output") is True:
        assert actual.v2.errors and "invalid_document" in actual.projection_gaps
        with pytest.raises(TraceError, match="invalid_atif_document"):
            load_trace(expected_path)
        return
    expected = load_trace(expected_path)
    assert expected.v2 and expected.v2_usage
    if case.get("self_contained") is True:
        assert _native_steps(actual) == _native_steps(expected)
    else:
        assert actual.steps == expected.steps
    assert actual.v2.trajectories == expected.v2.trajectories
    assert actual.tool_calls == expected.tool_calls
    assert actual.llm_calls == expected.llm_calls
    assert actual.step_usage == expected.step_usage
    assert actual.v2_usage.usage == expected.v2_usage.usage


@pytest.mark.parametrize("case", ["mid-step-fork", "mid-step-fork-self-contained"])
def test_copied_fork_prefix_does_not_add_calls_or_tokens(case: str):
    trace = load_trace(ROOT / "consolidation" / case / "expected.atif.jsonl")
    assert any(s.copied and s.source == "agent" for s in trace.steps)
    assert trace.agent_steps == trace.llm_calls == 3
    assert trace.tool_calls == 1
    assert trace.step_usage
    assert (trace.step_usage.prompt_tokens, trace.step_usage.completion_tokens) == (1700, 45)


def test_retries_keep_displaced_attempts():
    trace = load_trace(ROOT / "consolidation/multi-retry-rewind-counter/input.atif-e.jsonl")
    assert trace.v2 and trace.v2.trajectories == 4
    assert len({s.trajectory_id for s in trace.steps if s.authored}) == 4
    assert trace.agent_steps == trace.llm_calls == 4


def test_parallel_receipts_and_accounting():
    # Check independently of projecting both sides through the same code.
    trace = load_trace(ROOT / "consolidation/parallel-tools-out-of-order/input.atif-e.jsonl")
    assert not trace.projection_gaps
    assert trace.llm_calls == 2 and trace.tool_calls == 2
    assert trace.step_usage
    assert (trace.step_usage.prompt_tokens, trace.step_usage.completion_tokens) == (1850, 58)
    receipts = {}
    for step, call in trace.agent_calls():
        ((_, receipt),) = step.results_for(call)
        receipts[call.name] = receipt.content.text
    assert receipts["Read"].startswith("def verify(")
    assert receipts["Grep"].startswith("auth.py:12:")


def test_blob_references_are_not_verified_payloads():
    trace = load_trace(ROOT / "events/valid/blobs-and-truncation/input.atif-e.jsonl")
    assert trace.v2_media
    (owner,) = trace.v2_media.groups
    assert owner.owner == "step" and owner.step == 0
    image, audio = owner.parts
    assert (image.kind, image.ordinal, image.source.declared_size_bytes) == ("image", 1, 24500)
    assert (audio.kind, audio.ordinal, audio.source.declared_size_bytes) == ("audio", 2, 48000)
    assert image.source.declared_sha256 == "c" * 64
    assert audio.source.declared_sha256 == "d" * 64
    assert not trace.steps[0].message.media_ids
    assert all(part.source.verification == "unverified" for part in owner.parts)
    assert "v2_step_content_incomplete" in trace.projection_gaps


@pytest.mark.parametrize(
    ("case", "prompt", "reply"),
    [
        ("v1.8-audio", "audio/mpeg", "audio/wav"),
        ("v1.6-multimodal-tools-rl", "image/png", "image/jpeg"),
    ],
)
def test_migration_golden_media_keep_native_owners(case: str, prompt: str, reply: str):
    trace = load_trace(ROOT / "migration" / case / "expected.atif.jsonl")
    assert trace.v2_media
    user, result = trace.v2_media.groups
    assert (user.owner, result.owner) == ("step", "action")
    assert [group.parts[0].source.mime_type for group in (user, result)] == [prompt, reply]
    assert all(group.parts[0].source.verified_sha256 is None for group in (user, result))
