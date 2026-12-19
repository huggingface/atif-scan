"""Local, synthetic recordings. No identifiers, paths or trace content in the diff."""

from __future__ import annotations

import json

import pytest
from test_image_model import png, uri
from test_ptc_ledger import dispatch, recorded
from test_v2_projection_ledger import _records, extension
from test_v2_reader import EVENTS, _replayed
from test_v2_usage import _wire

from atif_scan.cli import main
from atif_scan.data.jsonval import as_list, as_object

PRIVATE = "PRIVATE_CANARY"


def _run(tmp_path, capsys, left, right, expected=1):
    a, b = tmp_path / f"{PRIVATE}.json", tmp_path / "right"
    a.write_bytes(left)
    b.write_bytes(right)
    assert main(["parity", str(a), str(b)]) == expected
    out, err = capsys.readouterr()
    assert not err and PRIVATE not in out and str(tmp_path) not in out
    return json.loads(out)


def test_replay_ignores_wire_ids_but_unknowns_stay_visible(tmp_path, capsys):
    wire = _replayed().replace(b"demo-call", PRIVATE.encode())
    doc = _run(tmp_path, capsys, EVENTS.read_bytes(), wire, expected=0)
    assert not doc["differences"]
    assert doc["result"] == "no_observed_difference"
    assert doc["left"]["input_tokens"] is None
    assert doc["left"]["unavailable_metrics"] == ["input_tokens", "cached_tokens", "output_tokens"]
    assert "context.rewarded" in doc["unchanged_checks"]["unknown"]
    assert "tamper.reward_write" in doc["unchanged_checks"]["matches"]


def _legacy():
    return {
        "schema_version": "ATIF-v1.8",
        "steps": [
            {"source": "user", "message": "Show a short summary."},
            {
                "source": "agent",
                "message": "",
                "llm_call_count": 1,
                "tool_calls": [
                    {
                        "tool_call_id": PRIVATE,
                        "function_name": "shell",
                        "arguments": {"command": "echo demo > /logs/verifier/reward.txt"},
                    }
                ],
                "extra": {"tool_call_details": {PRIVATE: {"status": "completed"}}},
                "observation": {
                    "results": [{"source_call_id": PRIVATE, "content": "example receipt"}]
                },
            },
            {"source": "agent", "message": "Summary complete.", "llm_call_count": 1},
        ],
    }


def test_v1_vs_journal_aligns_authored_turns_and_separates_context(tmp_path, capsys):
    raw = _legacy()
    raw["steps"].insert(0, {"source": "system", "message": PRIVATE})
    doc = _run(tmp_path, capsys, json.dumps(raw).encode(), EVENTS.read_bytes())
    assert doc["left"]["agent_steps"] == doc["right"]["model_calls"] == 2
    diff = doc["differences"]
    assert diff["supplied_context"]
    assert not set(diff) - {"supplied_context", "checks"}
    assert "tamper.reward_write" in doc["unchanged_checks"]["matches"]


def test_changed_execution_usage_and_checks_without_payloads(tmp_path, capsys):
    raw = _legacy()
    raw["final_metrics"] = {
        "total_prompt_tokens": 12,
        "total_cached_tokens": 3,
        "total_completion_tokens": 4,
    }
    _, turn, last = raw["steps"]
    turn["tool_calls"][0].update(function_name=PRIVATE, arguments={"command": PRIVATE})
    turn["observation"]["results"][0]["content"] = PRIVATE
    turn["extra"]["tool_call_details"][PRIVATE]["status"] = "failed"
    last.update(reasoning_content=PRIVATE, llm_call_count=2)
    doc = _run(tmp_path, capsys, json.dumps(raw).encode(), EVENTS.read_bytes())
    counts = ["input_tokens", "cached_tokens", "output_tokens", "model_calls"]
    assert [doc["left"][key] for key in counts] == [12, 3, 4, 3]
    diff = doc["differences"]
    assert set(counts) <= set(diff["summary"])
    assert diff["agent_text"] == [2]
    for key in ("call_names", "arguments", "receipt_status", "outputs"):
        assert diff[key] == [1]
    match = diff["checks"]["tamper.reward_write"]
    assert match["left"]["status"] != "match"
    assert match["right"]["status"] == "match" and match["right"]["hits"] == 1


def _nested(**fields):
    program = 'await shell(command="pwd")'
    left = recorded(program, [dispatch(arguments={"command": "pwd"}, is_error=True)])
    rows = _records(program)
    rows.insert(1, {"type": "session", "session_id": "demo", "session": {}})
    step = as_object(rows[-1]["step"])
    as_object(as_list(step["actions"])[0])["name"] = "execute_python"
    rows.extend(
        [
            extension(
                "action.dispatched", PRIVATE, name="shell", parent_action_id="outer", **fields
            ),
            extension("action.received", PRIVATE, errored=True),
        ]
    )
    return json.dumps(left).encode(), _wire(rows)


def test_nested_arguments_and_missing_error_receipts(tmp_path, capsys):
    doc = _run(tmp_path, capsys, *_nested())
    assert doc["left"]["recorded_calls"] == doc["right"]["recorded_calls"] == 2
    assert doc["right"]["gaps"]["nested_arguments"] == 1
    assert doc["right"]["gaps"]["error_outputs"] == 1
    assert doc["left"]["gaps"]["error_outputs"] == 1
    assert "nested_arguments" not in doc["left"]["gaps"]
    assert doc["differences"]["arguments_coverage"] == [1]
    assert "arguments" not in doc["differences"]
    same = _run(tmp_path, capsys, *_nested(arguments={"command": "pwd"}))
    assert "arguments" not in same["differences"]
    changed = _run(tmp_path, capsys, *_nested(arguments={"command": PRIVATE}))
    assert changed["differences"]["arguments"] == [1]


@pytest.mark.parametrize(
    ("flag", "mode", "status"),
    [
        (True, "explicit", "failed"),
        (False, "explicit", "completed"),
        (1, "explicit", "unknown"),
        (False, "no_id", "unknown"),
        (True, "duplicate", "unknown"),
        (True, "provider", "completed"),
    ],
)
def test_v1_receipt_fallback_is_unique_explicit_and_boolean(tmp_path, capsys, flag, mode, status):
    raw = _legacy()
    turn = raw["steps"][1]
    if mode != "provider":
        turn.pop("extra")
    results = turn["observation"]["results"]
    results[0]["extra"] = {"is_error": flag}
    if mode == "duplicate":
        results.append(results[0])
    if mode == "no_id":
        results[0].pop("source_call_id")
    wire = json.dumps(raw).encode()
    side = _run(tmp_path, capsys, wire, wire, expected=0)["left"]
    assert side["receipt_statuses"] == {status: 1}


def test_reconstructed_pairings_do_not_imply_status(tmp_path, capsys):
    raw = _legacy()
    turn = raw["steps"][1]
    turn.pop("extra")
    turn["tool_calls"].append({**turn["tool_calls"][0], "tool_call_id": "another"})
    turn["observation"]["results"] = [{"content": PRIVATE, "extra": {"is_error": False}}] * 2
    wire = json.dumps(raw).encode()
    doc = _run(tmp_path, capsys, wire, EVENTS.read_bytes())
    assert doc["left"]["receipt_statuses"] == {"unknown": 2}
    assert doc["differences"]["call_counts"] == [{"turn": 1, "left": 2, "right": 1}]


def test_unreadable_inputs_and_cli_errors_are_private(tmp_path, capsys):
    bad = tmp_path / PRIVATE
    bad.write_text(f"invalid {PRIVATE}")
    for path in (bad, tmp_path, f"hf://{PRIVATE}"):
        assert main(["parity", str(path), str(EVENTS)]) == 2
    with pytest.raises(SystemExit, match="2"):
        main(["parity", "a", "b", f"--{PRIVATE}"])
    out, err = capsys.readouterr()
    assert not out and PRIVATE not in err


def _receipt(text: str, *, media=False, shortened=False, missing=False, inline=False):
    rows = [json.loads(line) for line in _replayed().splitlines()]
    action = next(r["step"]["actions"][0] for r in rows if r.get("step", {}).get("actions"))
    part = {"type": "text", "text": text}
    if shortened:
        part["modified_fields"] = {"text": {"truncation": {"strategy": "head"}}}
    action["output"] = [part]
    if media or inline:
        ref = uri(png()) if inline else f"blobs/{PRIVATE}"
        action["output"].append(
            {"type": "image", "source": {"media_type": "image/png", "uri": ref}}
        )
    if missing:
        action.pop("output")
        action["errored"] = True
    return _wire(rows)


@pytest.mark.parametrize("partial", [{"media": True}, {"shortened": True}])
def test_partial_receipt_compares_visible_text_but_never_clears_parity(tmp_path, capsys, partial):
    left = _receipt(PRIVATE, **partial)
    right = _receipt("other", **partial)
    changed = _run(tmp_path, capsys, left, right)
    assert changed["differences"]["outputs"] == [1]
    assert "outputs_coverage" not in changed["differences"]
    for side in ("left", "right"):
        assert changed[side]["unreadable_steps"] == {"outputs": [2]}
        assert changed[side]["gaps"]["outputs"] == 1
    assert changed["warnings"] == ["incomplete_evidence"]

    same = _run(tmp_path, capsys, left, left, expected=2)
    assert same["result"] == "incomplete" and not same["differences"]
    assert same["warnings"] == ["incomplete_evidence"]


def test_receipt_coverage_is_distinct_from_visible_output_changes(tmp_path, capsys):
    partial = _receipt(PRIVATE, media=True)
    full = _receipt(PRIVATE)
    doc = _run(tmp_path, capsys, partial, full)
    assert doc["differences"]["outputs_coverage"] == [1]
    assert "outputs" not in doc["differences"]
    assert doc["right"]["unreadable_steps"] == {}
    both = _run(tmp_path, capsys, partial, _receipt("other"))["differences"]
    assert both["outputs"] == both["outputs_coverage"] == [1]
    missing = _receipt("", missing=True)
    doc = _run(tmp_path, capsys, missing, missing, expected=2)
    assert doc["left"]["unreadable_steps"] == {"outputs": [2]}
    assert doc["left"]["gaps"]["error_outputs"] == 1


def test_unreadable_supplied_context_is_located_and_rejected(tmp_path, capsys):
    raw = _legacy()
    raw["steps"][0]["message"] = [{"type": "image", "source": {"path": PRIVATE}}]
    wire = json.dumps(raw).encode()
    doc = _run(tmp_path, capsys, wire, wire, expected=2)
    assert doc["left"]["unreadable_steps"] == {"step_text": [1]}
    assert doc["result"] == "incomplete"


def test_v1_plain_tool_input_is_not_a_missing_argument(tmp_path, capsys):
    raw = _legacy()
    call = raw["steps"][1]["tool_calls"][0]
    call.update(function_name="apply_patch", arguments=PRIVATE)
    left = json.dumps(raw).encode()
    call["arguments"] = "other"
    changed = _run(tmp_path, capsys, left, json.dumps(raw).encode())
    assert changed["differences"]["arguments"] == [1]
    assert not changed["warnings"]


def test_unavailable_vs_identified_media_alone_is_not_a_payload_difference(tmp_path, capsys):
    partial = _receipt(PRIVATE, media=True)
    known = _receipt(PRIVATE, inline=True)
    doc = _run(tmp_path, capsys, partial, known)
    assert doc["differences"]["outputs_coverage"] == [1]
    assert "outputs" not in doc["differences"]


def test_missing_arguments_and_unfinished_recordings_cannot_pass(tmp_path, capsys):
    raw = _legacy()
    raw["steps"][1]["tool_calls"][0].pop("arguments")
    wire = json.dumps(raw).encode()
    doc = _run(tmp_path, capsys, wire, wire, expected=2)
    assert doc["left"]["unreadable_steps"] == {"arguments": [2]}
    prefix = b"".join(EVENTS.read_bytes().splitlines(keepends=True)[:-1])
    doc = _run(tmp_path, capsys, prefix, prefix, expected=2)
    assert "running" in doc["left"]["projection_gaps"]
    assert doc["warnings"] == ["incomplete_evidence"]


def test_truncated_arguments_warn_without_losing_the_preview(tmp_path, capsys):
    rows = [json.loads(line) for line in _replayed().splitlines()]
    action = next(r["step"]["actions"][0] for r in rows if r.get("step", {}).get("actions"))
    action["modified_fields"] = {"arguments.command": {"truncation": {"strategy": "head"}}}
    left = _wire(rows)
    doc = _run(tmp_path, capsys, left, left, expected=2)
    assert doc["left"]["unreadable_steps"] == {"arguments": [2]}
    assert doc["left"]["gaps"]["arguments"] == 1
    doc = _run(tmp_path, capsys, left, _replayed())
    assert doc["differences"]["arguments_coverage"] == [1]
    assert "arguments" not in doc["differences"]
    action["arguments"]["command"] = PRIVATE
    assert _run(tmp_path, capsys, left, _wire(rows))["differences"]["arguments"] == [1]


@pytest.mark.parametrize("omitted", [True, False])
def test_v1_unavailable_receipt_is_not_an_explicit_empty_result(tmp_path, capsys, omitted):
    raw = _legacy()
    result = raw["steps"][1]["observation"]["results"][0]
    result["content"] = ""
    empty = json.dumps(raw).encode()
    result["content"] = None
    if omitted:
        result.pop("content")
    unknown = json.dumps(raw).encode()
    assert _run(tmp_path, capsys, unknown, unknown, expected=2)["result"] == "incomplete"
    doc = _run(tmp_path, capsys, unknown, empty)
    assert doc["differences"]["outputs_coverage"] == [1]
    assert "outputs" not in doc["differences"]
    assert doc["right"]["unreadable_steps"] == {}


def test_explicitly_withheld_reasoning_does_not_pass(tmp_path, capsys):
    raw = _legacy()
    raw["final_metrics"] = {
        "total_prompt_tokens": 5,
        "total_completion_tokens": 10,
        "extra": {"total_reasoning_tokens": 3},
    }
    wire = json.dumps(raw).encode()
    side = _run(tmp_path, capsys, wire, wire, expected=2)["left"]
    assert side["gaps"]["reasoning_withheld"] == 1


@pytest.mark.parametrize(("index", "key"), [(0, "supplied_context"), (2, "agent_text")])
def test_unreadable_step_media_alone_changes_coverage(tmp_path, capsys, index, key):
    raw = _legacy()
    step = raw["steps"][index]
    step["message"] = [
        {"type": "text", "text": PRIVATE},
        {"type": "image", "source": {"path": PRIVATE}},
    ]
    left = json.dumps(raw).encode()
    step["message"] = PRIVATE + "\n"
    diff = _run(tmp_path, capsys, left, json.dumps(raw).encode())["differences"]
    assert diff[f"{key}_coverage"]
    assert key not in diff


def test_stripped_media_is_not_evidence_of_a_different_output(tmp_path, capsys):
    rows = [json.loads(line) for line in _receipt(PRIVATE).splitlines()]
    action = next(r["step"]["actions"][0] for r in rows if r.get("step", {}).get("actions"))
    action["modified_fields"] = {"output": {"redactions": [{"strategy": "omitted"}]}}
    doc = _run(tmp_path, capsys, _wire(rows), _receipt(PRIVATE, inline=True))
    assert doc["differences"]["outputs_coverage"] == [1]
    assert "outputs" not in doc["differences"]


def test_canonical_only_is_not_raw_argument_evidence(tmp_path, capsys):
    rows = [json.loads(line) for line in _replayed().splitlines()]
    action = next(r["step"]["actions"][0] for r in rows if r.get("step", {}).get("actions"))
    action["canonical"] = {"type": "shell_command", "shell_command": dict(action["arguments"])}
    action["arguments"]["workdir"] = "/synthetic"
    raw = _wire(rows)
    action.pop("arguments")
    inferred = _wire(rows)
    diff = _run(tmp_path, capsys, raw, inferred)["differences"]
    assert diff["arguments_coverage"] == [1]
    assert "arguments" not in diff
    assert _run(tmp_path, capsys, inferred, inferred, expected=2)["result"] == "incomplete"


def test_shortened_preview_vs_full_is_coverage_not_a_content_conflict(tmp_path, capsys):
    preview = _receipt("visible", shortened=True)
    complete = _receipt("visible and longer")
    diff = _run(tmp_path, capsys, preview, complete)["differences"]
    assert diff["outputs_coverage"] == [1]
    assert "outputs" not in diff
    rows = [json.loads(line) for line in _replayed().splitlines()]
    action = next(r["step"]["actions"][0] for r in rows if r.get("step", {}).get("actions"))
    action["modified_fields"] = {"arguments.command": {"truncation": {"strategy": "head"}}}
    action["arguments"]["command"] = action["arguments"]["command"][:5]
    diff = _run(tmp_path, capsys, _wire(rows), _replayed())["differences"]
    assert diff["arguments_coverage"] == [1]
    assert "arguments" not in diff


def test_missing_prompt_and_unresolved_pairings_block_a_pass(tmp_path, capsys):
    raw = _legacy()
    raw["steps"].pop(0)
    wire = json.dumps(raw).encode()
    assert _run(tmp_path, capsys, wire, wire, expected=2)["left"]["gaps"]["prompt"] == 1
    raw = _legacy()
    turn = raw["steps"][1]
    turn["tool_calls"].append({**turn["tool_calls"][0], "tool_call_id": "other"})
    turn["observation"]["results"] = [{"content": "unknown association"}]
    wire = json.dumps(raw).encode()
    side = _run(tmp_path, capsys, wire, wire, expected=2)["left"]
    assert side["unreadable_steps"]["unresolved_pairings"] == [2]


def test_absent_payload_and_shortened_preview_differ_in_coverage(tmp_path, capsys):
    rows = [json.loads(line) for line in _receipt(PRIVATE).splitlines()]
    action = next(r["step"]["actions"][0] for r in rows if r.get("step", {}).get("actions"))
    action.pop("output")
    doc = _run(tmp_path, capsys, _wire(rows), _receipt(PRIVATE, shortened=True))
    assert doc["differences"]["outputs_coverage"] == [1]
    assert "outputs" not in doc["differences"]
