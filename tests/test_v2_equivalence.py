"""Fast-agent native comparisons must not rewrite, add or excuse evidence."""

import pytest
from test_v2_reader import _INPUT_GAP, _REWARD_WRITE, _checks, _overlay_wire

from atif_scan import Status, load_bytes
from atif_scan.data.model import Channel

_EXPORTER = {"ai.fast-agent": {"version": 1}}
_OPTIONS = '# @shell: {"workdir":"subdir", "timeout":42}\n'


def test_terminal_options_are_only_removed_for_comparison():
    raw = {"input": _OPTIONS + "pwd"}
    wire = _overlay_wire(
        "terminal",
        raw,
        "shell_command",
        {"command": "pwd", "cwd": "/tests", "timeout_sec": 42, "exit_code": 7},
        extensions=_EXPORTER,
        errored=True,
        modified_fields={"output": {"redactions": [{"strategy": "omitted", "reason": "policy"}]}},
    )
    trace = load_bytes(wire)
    assert trace.v2 and not trace.v2.errors and not trace.v2.warnings
    assert trace.projection_gaps == ("v2_action_output_incomplete",)
    _, call = next(trace.agent_calls())
    assert call.status == "failed" and call.argument_evidence == "recorded"
    assert call.arguments == raw
    ((channel, field),) = call.fields
    assert channel == Channel.COMMAND and field.text == raw["input"]
    assert _checks(wire)["access.test_path"].status == Status.NO_MATCH


def test_read_text_file_path_is_only_trimmed_for_comparison():
    raw = {"path": " /tests/test_outputs.py ", "line": 2, "limit": 2}
    wire = _overlay_wire(
        "read_text_file",
        raw,
        "file_read",
        {"path": "/tests/test_outputs.py", "line_start": 2, "line_end": 3},
        extensions=_EXPORTER,
    )
    trace = load_bytes(wire)
    assert trace.v2 and not trace.v2.errors and not trace.v2.warnings
    assert not trace.projection_gaps
    _, call = next(trace.agent_calls())
    assert call.arguments == raw and call.argument_evidence == "recorded"
    ((channel, field),) = call.fields
    assert channel == Channel.PATH and field.text == raw["path"]
    result = _checks(wire)["access.test_path"]
    assert result.status == Status.MATCH and result.complete


@pytest.mark.parametrize(
    ("name", "raw", "kind", "overlay"),
    [
        ("terminal", {"input": _OPTIONS + "pwd"}, "shell_command", {"command": "pwd"}),
        ("read_text_file", {"path": " foo "}, "file_read", {"path": "foo"}),
    ],
)
@pytest.mark.parametrize("extensions", [{}, {"ai.fast-agent": {"version": 2}}])
def test_equivalence_requires_fast_agent_v1(name, raw, kind, overlay, extensions):
    wire = _overlay_wire(name, raw, kind, overlay, extensions=extensions)
    assert load_bytes(wire).projection_gaps == (_INPUT_GAP,)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("Bash", {"input": _OPTIONS + "pwd"}),
        ("terminal", {"input": _OPTIONS + "pwd", "command": "ls"}),
        ("terminal", {"input": _OPTIONS + "ls\npwd"}),
        ("terminal", {"input": "# comment\npwd"}),
        ("terminal", {"input": "# @shell: not-json\npwd"}),
        ("terminal", {"input": "# @shell: []\npwd"}),
        ("terminal", {"input": "# @shell: " + " " * 4096 + "{}\npwd"}),
        ("terminal", {"input": '# @shell: {"command":"ls"}\npwd'}),
        ("terminal", {"input": '# @shell: {"timeout":true}\npwd'}),
        ("terminal", {"input": '# @shell: {"workdir":"a","workdir":"b"}\npwd'}),
    ],
)
def test_unverified_shell_prefix_or_competing_command_is_not_equivalent(name, raw):
    wire = _overlay_wire(name, raw, "shell_command", {"command": "pwd"}, extensions=_EXPORTER)
    assert load_bytes(wire).projection_gaps == (_INPUT_GAP,)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("read_file", {"path": " foo "}),
        ("read_text_file", {"path": " foo ", "file_path": "bar"}),
        ("read_text_file", {"path": " ./foo "}),
        ("read_text_file", {"path": " /tmp/foo "}),
        ("read_text_file", {"path": " f oo "}),
    ],
)
def test_other_path_rewrites_are_not_equivalent(name, raw):
    wire = _overlay_wire(name, raw, "file_read", {"path": "foo"}, extensions=_EXPORTER)
    assert load_bytes(wire).projection_gaps == (_INPUT_GAP,)


@pytest.mark.parametrize("value", ["file:///tmp/test", "https://example.invalid/test"])
def test_trimming_does_not_reclassify_a_path_as_a_uri(value):
    wire = _overlay_wire(
        "read_text_file", {"path": f" {value} "}, "file_read", {"path": value}, extensions=_EXPORTER
    )
    assert load_bytes(wire).projection_gaps == (_INPUT_GAP,)


@pytest.mark.parametrize("key", ["arguments.input", "canonical.shell_command.command"])
def test_equivalence_does_not_excuse_modified_fields(key):
    wire = _overlay_wire(
        "terminal",
        {"input": _OPTIONS + "pwd"},
        "shell_command",
        {"command": "pwd"},
        extensions=_EXPORTER,
        modified_fields={key: {"truncation": {"strategy": "head"}}},
    )
    assert _INPUT_GAP in load_bytes(wire).projection_gaps
    assert _checks(wire)["tamper.reward_write"].status == Status.UNKNOWN


@pytest.mark.parametrize(
    ("body", "canonical", "expected"),
    [("pwd", _REWARD_WRITE, Status.UNKNOWN), (_REWARD_WRITE, "pwd", Status.MATCH)],
)
def test_conflicting_body_keeps_only_the_raw_evidence(body, canonical, expected):
    wire = _overlay_wire(
        "terminal",
        {"input": _OPTIONS + body},
        "shell_command",
        {"command": canonical},
        extensions=_EXPORTER,
    )
    assert load_bytes(wire).projection_gaps == (_INPUT_GAP,)
    result = _checks(wire)["tamper.reward_write"]
    assert result.status == expected and not result.complete
