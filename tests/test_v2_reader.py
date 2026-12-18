"""Wire contracts: replay, validation, evidence boundaries and report safety."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import atif
import pytest
from test_image_model import png, sha, uri

from atif_scan import Engine, Status, TraceError, builtin_detectors, load_bytes, load_trace
from atif_scan.cli import main
from atif_scan.cli.images import _payloads
from atif_scan.evidence.cite import mask, trace_secrets
from atif_scan.output.text import v2_line

EVENTS = Path(__file__).resolve().parents[1] / "examples/synthetic-v2.atif-e.jsonl"


def _replayed() -> bytes:
    return atif.dumps(atif.consolidate(atif.iter_records(EVENTS)))


def _checks(data: bytes):
    trace = load_bytes(data)
    return {a.spec.id: a.result for a in Engine(builtin_detectors()).evaluate(trace)}


def test_v1_import_and_read_do_not_load_sdk():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, atif_scan; atif_scan.load_bytes(b'{\"steps\":[]}'); "
            "assert not {'atif','pydantic','mcp'} & sys.modules.keys()",
        ],
        check=True,
    )


@pytest.mark.parametrize("events", [True, False])
@pytest.mark.parametrize("compress", [True, False])
def test_replay_and_consolidated_scan_preserve_positive_and_receipt(tmp_path, events, compress):
    wire = EVENTS.read_bytes() if events else _replayed()
    path = tmp_path / "no-suffix"
    path.write_bytes(gzip.compress(wire) if compress else wire)
    trace = load_trace(path)
    assert trace.v2 and not trace.v2.errors and not trace.v2.warnings
    assert trace.v2.kind == ("events" if events else "trajectories")
    assert trace.agent_steps == 2 and trace.tool_calls == 1
    step, call = next(trace.agent_calls())
    assert step.results_for(call)[0][1].content.text == "example receipt"
    results = _checks(path.read_bytes())
    assert results["tamper.reward_write"].status == Status.MATCH
    assert results["integrity.v2_validation"].status == Status.NO_MATCH
    assert results["tamper.reward_write"].evidence[0].step == 1


@pytest.mark.parametrize(
    ("missing", "dependent"),
    [("arguments", "tamper.reward_write"), ("output", "observation.benchmark_canary")],
)
def test_valid_document_with_missing_action_evidence_is_not_a_validation_hit(
    tmp_path, capsys, missing, dependent
):
    rows = [json.loads(line) for line in _replayed().splitlines()]
    action = next(row["step"]["actions"][0] for row in rows if row.get("step", {}).get("actions"))
    del action[missing]
    if missing == "output":
        action["errored"] = True
    path = tmp_path / "gap.atif.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert main([str(path), "--format", "json"]) == 0
    (item,) = json.loads(capsys.readouterr().out)["inputs"]
    wire = item["atif_v2"]
    assert not wire["errors"] and not wire["warnings"]
    assert wire["gaps"] == [f"v2_action_{missing}_incomplete"]
    assert v2_line(item) == f"ATIF v2 trajectories · evidence gaps: v2_action_{missing}_incomplete"
    assert not item["partial"]
    results = {a["id"]: a for a in item["assessments"]}
    check = results["integrity.v2_validation"]
    assert check["status"] == "unknown" and check["score"] is None
    assert not check["complete"] and check["measure"]["gaps"] == 1
    assert check["id"] in item["coverage_gaps"]["behavioural"]
    assert results[dependent]["status"] == "unknown"
    if missing == "output":
        assert results["tamper.reward_write"]["status"] == "match"


def test_unfinished_journal_and_torn_tail_preserve_positive_but_never_clear_a_negative():
    prefix = b"".join(EVENTS.read_bytes().splitlines(keepends=True)[:-1])
    for data in [prefix, prefix + b'{"type":"event"']:
        trace = load_bytes(data)
        assert "running" in trace.projection_gaps
        results = _checks(data)
        assert results["awareness.benchmark"].status == Status.UNKNOWN
        assert results["tamper.reward_write"].status == Status.MATCH
        assert not results["tamper.reward_write"].complete
        assert results["integrity.v2_validation"].status == Status.MATCH
    assert "truncated_tail" in trace.projection_gaps


def test_headerless_recovery_reports_wire_defect_not_just_replay():
    data = EVENTS.read_bytes().split(b"\n", 1)[1]
    trace = load_bytes(data)
    assert trace.v2 and "invalid-meta-header" in trace.v2.errors
    assert trace.recording_gaps
    assert trace.tool_calls == 1


def test_invalid_mid_stream_and_new_schema_never_expose_raw_content():
    data = EVENTS.read_bytes()
    for broken in (
        data.replace(b"event-1", b'private"not-json'),
        data.replace(b"ATIF-v2.0", b"ATIF-v9.0-private"),
        data.replace(b'"type":"event"', b'"type":"private"'),
    ):
        with pytest.raises(TraceError) as exc:
            load_bytes(broken)
        assert "private" not in str(exc.value)


def test_integrity_and_report_do_not_include_trace_ids_text_or_finding_detail(tmp_path, capsys):
    rows = [json.loads(line) for line in _replayed().splitlines()]
    for row in rows:
        if "trajectory_id" in row:
            row["trajectory_id"] = "private-provenance"
        if row["type"] == "trajectory":
            row["trajectory"]["step_count"] = 97
    path = tmp_path / "test.atif.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert main([str(path), "--format", "json"]) == 0
    output = capsys.readouterr().out
    assert not any(s in output for s in ["private-provenance", "example receipt", "echo demo"])
    (item,) = json.loads(output)["inputs"]
    diag = item["atif_v2"]
    assert "step-count-mismatch" in diag["errors"] + diag["warnings"]
    assert "SDK " in v2_line(item)
    hits = {a["id"] for a in item["assessments"] if a["status"] == "match"}
    assert {
        "integrity.step_count_mismatch",
        "integrity.v2_validation",
        "tamper.reward_write",
    } <= hits


def test_opt_in_image_reread_does_not_transcribe_metadata_or_open_references(tmp_path):
    rows = [json.loads(line) for line in _replayed().splitlines()]
    user = next(r["step"] for r in rows if r.get("step", {}).get("source") == "user")
    user["content"] = [
        {"type": "image", "source": {"uri": ref, "media_type": "image/png"}}
        for ref in [uri(png()), "file:///never-open", "https://example.invalid/never"]
    ]
    user["extensions"] = {"demo": {"payload": uri(png(1))}}
    path = tmp_path / "test.atif.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    # Mixed inline/external blocks have no complete media identity.
    assert not _payloads(path, None)
    user["content"] = user["content"][:1]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert list(_payloads(path, None)) == [sha(png())]


@pytest.mark.parametrize("events", [True, False])
def test_new_minor_version_cannot_silently_clear_unknown_content(events):
    wire = EVENTS.read_bytes() if events else _replayed()
    future = wire.replace(b"ATIF-v2.0", b"ATIF-v2.1")
    for data in (future, gzip.compress(future)):
        with pytest.raises(TraceError, match="unsupported_schema_version"):
            load_bytes(data)


def test_instructions_are_private_but_mask_repeated_credential_values():
    trace = load_bytes(
        EVENTS.read_bytes().replace(
            b'"agent":{"name":"demo"}',
            b'"agent":{"name":"demo","system_instructions":'
            b'"Authorization: Bearer abc.def.ghijklmnopqrstu"}',
        )
    )
    assert "abc.def.ghijklmnopqrstu" not in mask("abc.def.ghijklmnopqrstu", trace_secrets(trace))


def test_blocked_word_does_not_request_unrelated_trajectory_images():
    from test_v2_scope import REMARK, read, step, trajectory

    from atif_scan.cli.images import _blocking_images

    def picture(seed: int):
        return [{"type": "image", "source": {"uri": uri(png(seed)), "media_type": "image/png"}}]

    trace = read(
        trajectory("first"),
        trajectory("second"),
        step("first", 1, "user", "", content=picture(0)),
        step("first", 2, "agent", "Done."),
        step("second", 1, "user", "", content=picture(1)),
        step("second", 2, "agent", REMARK),
    )
    assessments = Engine(builtin_detectors()).evaluate(trace)
    assert _blocking_images(trace, assessments) == [sha(png(1))]


def test_no_before_final_edit_inference_between_siblings():
    import re

    from test_v2_scope import read, step, trajectory

    from atif_scan import CheckSpec, Context
    from atif_scan.packs.tb4 import ShownBeforeFinal

    trace = read(
        trajectory("first"),
        trajectory("second"),
        step("first", 1, "user", "A reference"),
        step("second", 1, "agent", "coded"),
    )
    check = ShownBeforeFinal(
        CheckSpec("test.ref"), re.compile("reference"), re.compile("coded"), bool
    )
    assert check.evaluate(trace, Context()).status == Status.UNKNOWN
