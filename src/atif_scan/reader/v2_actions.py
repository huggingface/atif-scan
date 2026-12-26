"""ATIF action inputs and exact receipts; do not use v1's pairing heuristics."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from atif_scan.data.credentials import mask
from atif_scan.data.jsonval import as_list, as_object, as_str, is_object
from atif_scan.data.loader import freeze_object, parse_calls
from atif_scan.data.model import Channel, Content, Observation, ToolCall
from atif_scan.data.tools import (
    PATCH_PATHS,
    call_fields,
    classify,
    computed_fields,
    leaves,
    normalize_tool,
    program_tool,
    raw_input,
)
from atif_scan.data.web_activity import activity
from atif_scan.data.web_inputs import parse_web_input

from .v2_content import has_gap, output_content
from .v2_equivalence import equivalent_target

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject
    from atif_scan.data.tools import Field

Status = Literal["incomplete", "completed", "in_progress", "failed"]

# (Tool name, comparable input, additional fallback inputs.) Additional values
# can be derived: e.g. executed cwd, default HTTP method, or a unified diff
# synthesized from the original edit and resulting file.
_CANONICAL = {
    "shell_command": ("shell", "command", ("cwd",)),
    "shell_send_input": ("write_stdin", "input", ()),
    "file_read": ("read_file", "path", ()),
    "file_write": ("write_file", "path", ("diff",)),
    "file_search": ("search_files", "query", ("directory",)),
    "file_list": ("list_directory", "directory", ()),
    "web_fetch": ("web_fetch", "url", ("method",)),
}


# The SDK permits extension strings in type. Never export an arbitrary label.
_OPERATION_TYPES = frozenset(
    [
        "multi",
        "subagent",
        "message_send",
        "message_read",
        "elicitation",
        "timer",
        "task_status",
        "task_list",
        "task_stop",
        "shell_command",
        "shell_send_input",
        "script_exec",
        "file_read",
        "file_write",
        "file_search",
        "file_list",
        "file_move",
        "file_delete",
        "search",
        "web_fetch",
        "skill_activate",
        "skill_reference",
        "skill_script",
        "generate_media",
        "mcp_tool",
        "resource_discovery",
    ]
)


def _operation(action: JsonObject) -> str | None:
    canonical = as_object(action.get("canonical"))
    kind = as_str(canonical.get("type"))
    if not kind or kind not in _OPERATION_TYPES or _target_modified(action, "canonical", "type"):
        return None
    key = "mcp" if kind == "mcp_tool" else kind
    return kind if is_object(canonical.get(key)) else None


def _argument_key(kind: str, key: str) -> str:
    return "chars" if kind == "shell_send_input" and key == "input" else key


def _canonical_input(action: JsonObject) -> tuple[str | None, JsonObject | None]:
    canonical = as_object(action.get("canonical"))
    kind = as_str(canonical.get("type")) or ""
    entry = _CANONICAL.get(kind)
    if entry is None:
        return None, None
    name, target, extras = entry
    fields = as_object(canonical.get(kind))
    args = {
        _argument_key(kind, key): fields[key]
        for key in (target, *extras)
        if isinstance(fields.get(key), str)
    }
    return name, args or None


def safe_tool_name(value: object) -> str | None:
    name = as_str(value)
    if not name or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:/-]{0,127}", name):
        return None
    return name if mask(name) == name else None


def action_input(action: JsonObject) -> tuple[str, JsonObject | None, str | None]:
    canonical_name, fallback = _canonical_input(action)
    name = safe_tool_name(action.get("name")) or canonical_name or "unknown_tool"
    args = action.get("arguments")
    if is_object(args):
        return name, args, canonical_name
    return name, fallback, canonical_name


def _has_receipt(action: JsonObject) -> bool:
    return (
        isinstance(action.get("output"), list)
        or isinstance(action.get("errored"), bool)
        or is_object(action.get("error"))
        or action.get("end_time") is not None
    )


def _status(action: JsonObject) -> Status | None:
    if action.get("errored") is True or is_object(action.get("error")):
        return "failed"
    if _has_receipt(action):
        return "completed"
    if action.get("start_time") is not None:
        return "in_progress"
    return None


def receipt(
    action: JsonObject,
    call: ToolCall | None,
    gaps: set[str],
    *,
    unbound: bool = False,
    received: bool = False,
) -> Observation | None:
    if not received and not _has_receipt(action):
        return None
    value = output_content(action.get("output"))
    if _modified(action, "output"):
        value = replace(value, understood=False)
    if has_gap(value):
        gaps.add("v2_action_output_incomplete")
    return Observation(
        call.id if call else None,
        value,
        source_call_index=call.index if call else None,
        pairing_unresolved=unbound,
    )


def _modified(action: JsonObject, key: str) -> bool:
    return any(
        field == key or field.startswith((f"{key}.", f"{key}[", f"{key}/"))
        for field in as_object(action.get("modified_fields"))
    )


@dataclass
class Actions:
    """Native input and output, in source order, before extension bindings."""

    calls: list[ToolCall] = field(default_factory=list)
    observations: list[Observation] = field(default_factory=list)
    native: dict[str, JsonObject] = field(default_factory=dict)


def _is_tool(action: JsonObject) -> bool:
    category = action.get("type")
    canonical = as_object(action.get("canonical"))
    return category in (None, "tool") and canonical.get("type") != "synthetic_context"


def _raw_calls(
    actions: list[JsonObject], step: JsonObject, gaps: set[str]
) -> dict[str, JsonObject]:
    found: dict[str, JsonObject] = {}
    for action in actions:
        aid = as_str(action.get("action_id"))
        if not aid or aid in found:
            gaps.add("v2_action_id_unresolved")
        else:
            found[aid] = action
    refs = [
        as_str(part.get("action_id"))
        for item in as_list(step.get("content"))
        if (part := as_object(item)).get("type") == "action"
    ]
    if any(ref not in found for ref in refs):
        gaps.add("v2_action_id_unresolved")
    return found


def _observations(
    values: list[JsonObject],
    found: dict[str, JsonObject],
    calls: dict[str, ToolCall],
    gaps: set[str],
) -> list[Observation]:
    observations: list[Observation] = []
    for action in values:
        aid = as_str(action.get("action_id")) or ""
        # A malformed duplicate cannot link a second receipt to the first call.
        tool = calls.get(aid) if found.get(aid) is action else None
        obs = receipt(action, tool, gaps, unbound=tool is None and _is_tool(action))
        if obs is not None:
            observations.append(obs)
        elif tool:
            gaps.add("v2_action_receipt_missing")
        if (
            not _is_tool(action)
            and (action.get("arguments") or action.get("canonical"))
            and as_object(action.get("canonical")).get("type") != "synthetic_context"
        ):
            gaps.add("v2_action_type_unsupported")
    return observations


def native_actions(step: JsonObject, copied: bool, gaps: set[str]) -> Actions:
    """Keep action output in observations even for system and non-tool actions."""
    values = [as_object(item) for item in as_list(step.get("actions"))]
    found = _raw_calls(values, step, gaps)
    inputs = [
        (aid, action, action_input(action)) for aid, action in found.items() if _is_tool(action)
    ]
    raw: list[object] = [
        {"tool_call_id": aid, "function_name": name, "arguments": args}
        for aid, _, (name, args, _) in inputs
    ]
    calls = parse_calls(raw, copied)
    for index, (_, action, (name, args, canonical_name)) in enumerate(inputs):
        calls[index] = _native_call(calls[index], action, name, args, canonical_name, gaps)
    native = {call.id: call for call in calls[: len(raw)]}
    return Actions(calls, _observations(values, found, native, gaps), found)


def _incomplete_arguments(action: JsonObject, args: JsonObject | None) -> bool:
    if args is None or _modified(action, "arguments"):
        return True
    exporter = as_object(as_object(action.get("extensions")).get("ai.fast-agent"))
    return exporter.get("version") == 1 and _redacted(args)


def _redacted(args: JsonObject) -> bool:
    return any(value == "[redacted]" for _, value in leaves(args))


def _target_is_covered(value: str, key: str, raw: JsonObject, fields: tuple[Field, ...]) -> bool:
    # A conflicting literal at the direct key cannot be hidden by a matching alias.
    direct = as_str(raw.get(key))
    if direct is not None and direct != value:
        return False
    channel, text = classify(key, value)
    return any(c == channel and f.understood and f.text == text for c, f in fields)


def _target_modified(action: JsonObject, variant: str, key: str) -> bool:
    modified = as_object(action.get("modified_fields"))
    return "canonical" in modified or variant in modified or _modified(action, f"{variant}.{key}")


def _empty_terminal_overlay(action: JsonObject, raw: JsonObject, value: str) -> bool:
    # ATIF 2.0.0 normalizes bash_command but doesn't read Terminus 2 keystrokes.
    # Its empty command adds no target. Never excuse a competing command key.
    return (
        action.get("name") == "bash_command"
        and value == ""
        and bool(as_str(raw.get("keystrokes")))
        and raw.keys().isdisjoint({"command", "CommandLine", "cmd", "script"})
    )


def _patch_headers(text: str) -> list[tuple[str, ...]]:
    """Read the same raw headers as the field extractor, retaining move pairs."""
    operations: list[tuple[str, ...]] = []
    update = False
    for match in PATCH_PATHS.finditer(text):
        header, path = match.group(), match[1].rstrip()
        if header.startswith("*** Move to:"):
            if not update:
                return []
            operations[-1] = ("file_move", operations[-1][1], path)
        else:
            kind = "file_delete" if header.startswith("*** Delete File:") else "file_write"
            operations.append((kind, path))
        update = header.startswith("*** Update File:")
    return operations


def _patch_targets_match(action: JsonObject, fields: tuple[Field, ...]) -> bool:
    canonical = as_object(action.get("canonical"))
    actions = (
        as_list(as_object(canonical.get("multi")).get("actions"))
        if canonical.get("type") == "multi"
        else [canonical]
    )
    targets: list[tuple[str, ...]] = []
    for item in actions:
        operation = as_object(item)
        kind = as_str(operation.get("type"))
        if kind not in ("file_move", "file_write", "file_delete"):
            return False
        detail = as_object(operation.get(kind))
        keys = ("source", "destination") if kind == "file_move" else ("path",)
        targets.append((kind, *(as_str(detail.get(key)) or "" for key in keys)))
    paths = [f.text for channel, f in fields if channel == Channel.PATH and f.understood]
    return (
        bool(targets)
        and not _modified(action, "canonical")
        and paths == [path for _, *names in targets for path in names]
        and targets == _patch_headers(raw_input(action.get("arguments")) or "")
    )


def _unresolved_target(action: JsonObject, fields: tuple[Field, ...]) -> Channel | None:
    canonical = as_object(action.get("canonical"))
    kind = as_str(canonical.get("type")) or ""
    if action.get("name") == "apply_patch" and kind in (
        "multi",
        "file_move",
        "file_delete",
        "file_write",
    ):
        return None if _patch_targets_match(action, fields) else Channel.PATH
    entry = _CANONICAL.get(kind)
    if entry is None:
        return None
    _, key, _ = entry
    argument = _argument_key(kind, key)
    channel, _ = classify(argument, "")
    if _target_modified(action, f"canonical.{kind}", key):
        return channel
    raw = action.get("arguments")
    value = as_str(as_object(canonical.get(kind)).get(key))
    if is_object(raw) and value is not None:
        covered = (
            (kind == "shell_command" and _empty_terminal_overlay(action, raw, value))
            or _target_is_covered(value, argument, raw, fields)
            or equivalent_target(action, raw, kind, value)
        )
    else:
        covered = True  # No comparable raw target; argument coverage is checked separately.
    return None if covered else channel


def _native_call(
    call: ToolCall,
    action: JsonObject,
    name: str,
    args: JsonObject | None,
    canonical_name: str | None,
    gaps: set[str],
) -> ToolCall:
    tool = call.tool
    fields = call.fields
    if tool == "other" and canonical_name is not None:
        tool = normalize_tool(canonical_name, args)
        fields = call_fields(tool, args, name=canonical_name)
    if name == "unknown_tool":
        gaps.add("v2_action_name_unresolved")
    unresolved = _unresolved_target(action, fields)
    if unresolved is not None:
        # Disagreement (or incomplete overlap) is a coverage problem, not proof
        # that the normalized target was authored. Keep raw evidence unchanged.
        gaps.add("v2_action_input_unresolved")
        fields = (*fields, (unresolved, Content(understood=False)))
    incomplete = _incomplete_arguments(action, args)
    if incomplete:
        gaps.add("v2_action_arguments_incomplete")
        fields = (*fields, *computed_fields(tool))
    evidence: Literal["recorded", "partial", "inferred"] = (
        "partial" if incomplete or unresolved is not None else "recorded"
    )
    if args is not None and not is_object(action.get("arguments")):
        evidence = "inferred"
        # Canonical inference supplies typed predicates, not raw argument evidence.
        call = replace(call, raw_argument_chars=None, raw_argument_basis=None)
    parent = as_str(action.get("parent_action_id"))
    if parent:
        call = replace(call, result_id=parent, provenance="runtime_recorded")
    return replace(
        call,
        tool=tool,
        fields=fields,
        status=_status(action),
        canonical_type=_operation(action),
        exact_result=True,
        argument_evidence=evidence,
    )


def with_nested_canonical(
    call: ToolCall, dispatch: JsonObject, snapshot: JsonObject | None, gaps: set[str]
) -> ToolCall:
    """Check a scoped observation without inventing authored inputs or a result."""
    args = dispatch.get("arguments")
    fields = call.fields
    incomplete = not is_object(args) or _modified(dispatch, "arguments") or _redacted(args)
    if incomplete:
        gaps.add("v2_action_arguments_incomplete")
        if is_object(args):
            fields = (*fields, *computed_fields(call.tool))
    action = snapshot or {}
    # The ledger already checked the namespace and version of this dispatch.
    raw = {
        **action,
        "name": dispatch.get("name"),
        "arguments": args,
        "extensions": {"ai.fast-agent": {"version": dispatch.get("version")}},
        "modified_fields": {
            **as_object(dispatch.get("modified_fields")),
            **as_object(action.get("modified_fields")),
        },
    }
    unresolved = _unresolved_target(raw, fields)
    if unresolved is not None:
        gaps.add("v2_action_input_unresolved")
        fields = (*fields, (unresolved, Content(understood=False)))
    return replace(
        call,
        fields=fields,
        canonical_type=_operation(action),
        argument_evidence="partial" if incomplete or unresolved is not None else "recorded",
    )


def runtime_call(
    aid: str,
    name: str,
    args: JsonObject | None,
    parent: ToolCall,
    index: int,
) -> ToolCall:
    tool = program_tool(name, args)
    return ToolCall(
        index,
        tool,
        computed_fields(tool) if args is None else call_fields(tool, args, name=name),
        aid,
        f"{parent.name.rsplit('>', 1)[-1]}>{name}",
        freeze_object(args) if args is not None else None,
        result_id=parent.id,
        web_input=parse_web_input(name, args),
        web_activity=activity(name, tool, args),
        provenance="runtime_recorded",
        exact_result=True,
    )
