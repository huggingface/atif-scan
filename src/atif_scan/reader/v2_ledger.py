"""Bind fast-agent extension dispatches and receipts by exact scoped IDs only."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING

from atif_scan.data.jsonval import as_list, as_object, as_str, compact_json, count, is_object
from atif_scan.data.loader import timestamp
from atif_scan.data.model import Content, Observation
from atif_scan.data.tools import PYTHON_PROGRAM_TOOLS, computed_fields, leaves, program_calls

from .v2_actions import receipt, runtime_call, safe_tool_name, with_nested_canonical
from .v2_content import has_gap, output_content

if TYPE_CHECKING:
    from datetime import datetime

    from atif_scan.data.jsonval import JsonObject
    from atif_scan.data.model import Step, ToolCall

    from .v2_actions import Actions

_ACTION_KINDS = ("action.dispatched", "action.received", "action.interrupted")
_SNAPSHOT_KINDS = ("tool_observation", "synthetic_final")
_NAMESPACE = "ai.fast-agent"
Key = tuple[str, str]


@dataclass
class Row:
    step: Step
    actions: Actions
    session: str | None
    dropped: set[int] = field(default_factory=set)


@dataclass
class _Entry:
    records: dict[str, JsonObject] = field(default_factory=dict)
    ambiguous: bool = False
    canonical: JsonObject | None = None

    def add(self, kind: str, data: JsonObject) -> None:
        if kind in self.records:
            self.ambiguous = True
        self.records[kind] = data

    @property
    def dispatch(self) -> JsonObject:
        return self.records.get("action.dispatched", {})

    @property
    def result(self) -> JsonObject | None:
        return self.records.get("action.received")

    @property
    def interruption(self) -> JsonObject | None:
        return self.records.get("action.interrupted")


def _extension(record: JsonObject) -> JsonObject:
    if record.get("type") == "extension":
        ext = as_object(record.get("extension"))
        if ext.get("namespace") == _NAMESPACE:
            return as_object(ext.get("data"))
    return {}


def _canonical_shape(data: JsonObject) -> bool:
    canonical = as_object(data.get("canonical"))
    if not (kind := as_str(canonical.get("type"))):
        return False
    return is_object(canonical.get("mcp" if kind == "mcp_tool" else kind))


def _extends(previous: JsonObject, current: JsonObject) -> bool:
    """A snapshot may add MCP provenance, one semantic operation and result fields."""
    before, after = as_object(previous.get("canonical")), as_object(current.get("canonical"))
    if before["type"] not in ("mcp_tool", after["type"]):
        return False
    if previous.get("modified_fields") != current.get("modified_fields"):
        return False
    for key, values in before.items():
        if key == "type":
            continue
        updated = after.get(key)
        if not (is_object(values) and is_object(updated) and values.items() <= updated.items()):
            return False
    return True


@dataclass
class _Ledger:
    entries: dict[Key, _Entry] = field(default_factory=dict)
    canonical: dict[Key, list[JsonObject]] = field(default_factory=lambda: defaultdict(list))
    snapshots: list[tuple[str, JsonObject]] = field(default_factory=list)

    def add(self, tid: str, kind: str, data: JsonObject, gaps: set[str]) -> None:
        if kind in _SNAPSHOT_KINDS:
            self.snapshots.append((tid, data))
        elif aid := as_str(data.get("action_id")):
            if kind == "action.canonical":
                self.canonical[tid, aid].append(data)
            else:
                self.entries.setdefault((tid, aid), _Entry()).add(kind, data)
        else:
            gaps.add("v2_fast_agent_extension_unresolved")

    def bind_canonical(self, gaps: set[str]) -> None:
        # Never create a ledger entry or invalidate a dispatch because of an overlay.
        for key, notes in self.canonical.items():
            entry = self.entries.get(key)
            if not entry or not entry.dispatch or not all(map(_canonical_shape, notes)):
                gaps.add("v2_fast_agent_extension_unresolved")
            elif all(_extends(old, new) for old, new in pairwise(notes)):
                entry.canonical = notes[-1]
            else:
                gaps.add("v2_fast_agent_extension_unresolved")


def _supported(record: JsonObject, data: JsonObject, kind: str) -> bool:
    if kind == "action.canonical" and any(
        key in source and not as_str(source[key])
        for source in (record, data)
        for key in ("session_id", "trajectory_id")
    ):
        return False
    return count(data.get("version")) == 1


def _ledger(records: list[JsonObject], sessions: dict[str, str | None], gaps: set[str]) -> _Ledger:
    ledger = _Ledger()
    for record in records:
        data = _extension(record)
        kind = as_str(data.get("kind")) or ""
        if kind in ("tool_media", "tool_loop_error", "interrupted_tool_repair"):
            gaps.add("v2_fast_agent_observation_incomplete")
        if kind not in (*_ACTION_KINDS, *_SNAPSHOT_KINDS, "action.canonical"):
            continue
        tid = _scope(record, data, sessions)
        if not tid or not _supported(record, data, kind):
            gaps.add("v2_fast_agent_extension_unresolved")
        else:
            ledger.add(tid, kind, data, gaps)
    ledger.bind_canonical(gaps)
    return ledger


def _scope(
    record: JsonObject,
    data: JsonObject,
    sessions: dict[str, str | None],
) -> str | None:
    outer_tid = as_str(record.get("trajectory_id"))
    inner_tid = as_str(data.get("trajectory_id"))
    tid = outer_tid or inner_tid
    if not tid or tid not in sessions or (outer_tid and inner_tid and outer_tid != inner_tid):
        return None
    session_ids = {sessions[tid], as_str(record.get("session_id")), as_str(data.get("session_id"))}
    return tid if len(session_ids - {None}) <= 1 else None


def _native_index(rows: list[Row]) -> dict[Key, tuple[Row, int] | None]:
    found: dict[Key, tuple[Row, int] | None] = {}
    for row in rows:
        if row.step.copied or not (tid := row.step.trajectory_id):
            continue
        for call in row.actions.calls:
            if call.id not in row.actions.native or call.provenance == "static_inferred":
                continue
            key = (tid, call.id)
            found[key] = (row, call.index) if key not in found else None
    return found


def _dispatch_status(call: ToolCall, entry: _Entry) -> ToolCall:
    result, interrupted = entry.result, entry.interruption
    error = result.get("errored") if result is not None else None
    if result is not None:
        return replace(
            call,
            status="failed" if error is True or result.get("error") else "completed",
            ptc_status="completed",
            ptc_is_error=error if isinstance(error, bool) else None,
        )
    if interrupted is not None:
        cancelled = interrupted.get("status") == "cancelled"
        return replace(
            call,
            status="incomplete" if cancelled else "failed",
            ptc_status="cancelled" if cancelled else "raised",
        )
    return replace(call, status="in_progress", ptc_status="in_flight")


def _native_patch(row: Row, index: int, entry: _Entry, gaps: set[str]) -> None:
    # Native receipts live on their native action. The producer can emit an
    # interruption for a native declaration; it does not emit a second dispatch.
    call = row.actions.calls[index]
    if entry.dispatch or entry.result is not None:
        gaps.add("v2_fast_agent_extension_unresolved")
    elif entry.interruption is not None:
        if call.status in ("completed", "failed"):
            gaps.add("v2_fast_agent_extension_unresolved")
        else:
            row.actions.calls[index] = replace(call, status=_dispatch_status(call, entry).status)


def _signature(name: str, args: object) -> tuple[str, str] | None:
    normalized = compact_json(args) if is_object(args) else None
    return (name, normalized) if normalized is not None else None


def _compatible(raw: object, literal: object) -> bool:
    """Require identical structure and all visible values for redacted dispatches."""
    if raw == "[redacted]":
        return True
    if is_object(raw) and is_object(literal):
        return raw.keys() == literal.keys() and all(
            _compatible(v, literal[k]) for k, v in raw.items()
        )
    if isinstance(raw, list) and isinstance(literal, list):
        return len(raw) == len(literal) and all(
            _compatible(v, w) for v, w in zip(as_list(raw), as_list(literal), strict=True)
        )
    return type(raw) is type(literal) and raw == literal


@dataclass
class _Static:
    exact: dict[tuple[str, str, str], deque[int]] = field(
        default_factory=lambda: defaultdict(deque)
    )
    named: dict[tuple[str, str], deque[int]] = field(default_factory=lambda: defaultdict(deque))
    literals: dict[int, object] = field(default_factory=dict, repr=False)
    placeholders: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))

    def add(self, aid: str, inner: str, args: object, index: int) -> None:
        self.named[(aid, inner)].append(index)
        # Freeform static inputs use the same shape for exact and redacted matches.
        if isinstance(args, str):
            args = {"input": args}
        if signature := _signature(inner, args):
            self.exact[(aid, *signature)].append(index)
            self.literals[index] = args

    def unique_match(self, key: Key, args: JsonObject) -> bool:
        candidates = self.named.get(key, ())
        return len(candidates) == 1 and _compatible(args, self.literals.get(candidates[0]))


def _static_calls(row: Row) -> _Static:
    inferred: dict[str, list[int]] = defaultdict(list)
    static = _Static()
    for call in row.actions.calls:
        if call.provenance != "static_inferred" or not call.result_id:
            continue
        inferred[call.result_id].append(call.index)
        if call.tool == "other" and all(field.computed for _, field in call.fields):
            static.placeholders[call.result_id].append(call.index)
    for aid, indices in inferred.items():
        action = row.actions.native[aid]
        name = safe_tool_name(action.get("name")) or ""
        calls = program_calls(name, action.get("arguments")) or []
        for index, (inner, args) in zip(indices, calls, strict=False):
            static.add(aid, inner, args, index)
    return static


@dataclass(frozen=True)
class _Attached:
    index: int
    name: str
    arguments: JsonObject | None
    redacted: bool = False


def _attach(row: Row, index: int, aid: str, entry: _Entry, gaps: set[str]) -> _Attached | None:
    name = safe_tool_name(entry.dispatch.get("name"))
    if not name:
        gaps.add("v2_fast_agent_extension_unresolved")
        return None
    parent = row.actions.calls[index]
    raw_args = entry.dispatch.get("arguments")
    args = raw_args if is_object(raw_args) else None
    child = runtime_call(aid, name, args, parent, len(row.actions.calls))
    child = with_nested_canonical(child, entry.dispatch, entry.canonical, gaps)
    child = _dispatch_status(child, entry)
    row.actions.calls.append(child)
    if entry.result is not None and entry.interruption is not None:
        gaps.add("v2_fast_agent_extension_unresolved")
    if entry.result is None or (obs := receipt(entry.result, child, gaps, received=True)) is None:
        gaps.add("v2_action_receipt_missing")
    else:
        row.actions.observations.append(obs)
    redacted = child.arguments_incomplete and any(v == "[redacted]" for _, v in leaves(args))
    return _Attached(child.index, name, args, redacted)


def _links(
    native: dict[Key, tuple[Row, int] | None], entries: dict[Key, _Entry], gaps: set[str]
) -> tuple[dict[Key, list[Key]], set[Key]]:
    children: dict[Key, list[Key]] = defaultdict(list)
    pending: set[Key] = set()
    for key, entry in entries.items():
        if entry.ambiguous:
            gaps.add("v2_fast_agent_extension_unresolved")
        elif key in native and (target := native[key]) is not None:
            _native_patch(*target, entry, gaps)
        elif key not in native and (parent := as_str(entry.dispatch.get("parent_action_id"))):
            children[(key[0], parent)].append(key)
            pending.add(key)
        else:
            gaps.add("v2_fast_agent_extension_unresolved")
    return children, pending


@dataclass
class _Dedup:
    static: dict[int, _Static] = field(default_factory=dict)
    patched_parents: set[tuple[int, int]] = field(default_factory=set)
    name_only: list[tuple[Row, tuple[str, str]]] = field(default_factory=list)

    def child(self, row: Row, parent_index: int, attached: _Attached) -> None:
        if row.step.index not in self.static:
            self.static[row.step.index] = _static_calls(row)
        static = self.static[row.step.index]
        parent = row.actions.calls[parent_index]
        key = parent.id, attached.name
        args = attached.arguments
        signature = _signature(attached.name, args)
        if signature is not None and (same := static.exact.get((parent.id, *signature))):
            row.dropped.add(same.popleft())
        elif args is None or (attached.redacted and static.unique_match(key, args)):
            self.name_only.append((row, key))
        self._python_gap(row, parent, static)

    def _python_gap(self, row: Row, parent: ToolCall, static: _Static) -> None:
        key = (row.step.index, parent.index)
        if parent.name not in PYTHON_PROGRAM_TOOLS or key in self.patched_parents:
            return
        self.patched_parents.add(key)
        # With a bound runtime dispatch, the sandbox's local state helpers are
        # static evidence, not extra executions. Keep their fields and the I/O gap.
        for helper in ("store", "load"):
            for index in static.named.get((parent.id, helper), ()):
                row.actions.calls[index] = replace(row.actions.calls[index], counts_as_call=False)
        if sentinels := static.placeholders.get(parent.id):
            # Existing unreadable static sentinels aren't a count of extra dispatches.
            for index in sentinels:
                row.actions.calls[index] = replace(row.actions.calls[index], counts_as_call=False)
        else:
            # Even a complete dispatch ledger cannot rule out Python's own I/O.
            row.actions.calls[parent.index] = replace(
                parent, fields=(*parent.fields, *computed_fields("other"))
            )

    def native_children(self, rows: list[Row]) -> None:
        for row in rows:
            if row.step.copied:
                continue
            calls = {
                call.id: call for call in row.actions.calls if call.provenance != "static_inferred"
            }
            for call in calls.values():
                parent = calls.get(call.result_id or "")
                if parent is None or call.provenance != "runtime_recorded":
                    continue
                raw_args = row.actions.native[call.id].get("arguments")
                args = raw_args if is_object(raw_args) else None
                self.child(row, parent.index, _Attached(call.index, call.name, args))

    def count_name_only(self) -> None:
        """Avoid counting each name twice, without asserting it is the same invocation.

        Both static input evidence and independently recorded runtime evidence remain
        visible, with different provenance and no substitution of receipt or inputs.
        """
        for row, key in self.name_only:
            candidates = self.static[row.step.index].named.get(key)
            while candidates:
                index = candidates.popleft()
                if index not in row.dropped:
                    row.actions.calls[index] = replace(
                        row.actions.calls[index], counts_as_call=False
                    )
                    break


def _attach_dispatches(rows: list[Row], entries: dict[Key, _Entry], gaps: set[str]) -> None:
    dedup = _Dedup()
    dedup.native_children(rows)
    if not entries:
        dedup.count_name_only()
        return
    native = _native_index(rows)
    children, pending = _links(native, entries, gaps)
    queue = deque(
        (key, *bound) for key, bound in native.items() if bound is not None and key in children
    )
    while queue:
        key, row, index = queue.popleft()
        for child_key in children.get(key, ()):
            attached = _attach(row, index, child_key[1], entries[child_key], gaps)
            if attached is None:
                continue
            pending.discard(child_key)
            queue.append((child_key, row, attached.index))
            dedup.child(row, index, attached)
    dedup.count_name_only()
    if pending:
        gaps.add("v2_fast_agent_extension_unresolved")


def _snapshot_contents(data: JsonObject) -> list[Content]:
    contents: list[Content] = [output_content(data["content"])] if "content" in data else []
    for value in as_object(data.get("results")).values():
        contents.append(output_content(as_object(value).get("output")))
    return contents


def _chronology(rows: list[Row]) -> dict[str, list[tuple[datetime, int]]]:
    chronology: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    for i, row in enumerate(rows):
        if (tid := row.step.trajectory_id) and row.step.timestamp and not row.step.copied:
            chronology[tid].append((row.step.timestamp, i))
    for times in chronology.values():
        times.sort()
    return chronology


def _add_snapshots(
    rows: list[Row], snapshots: list[tuple[str, JsonObject]], gaps: set[str]
) -> None:
    if not snapshots:
        return
    chronology = _chronology(rows)
    for tid, data in snapshots:
        times = chronology.get(tid, [])
        when = timestamp(data.get("timestamp"))
        pos = bisect_right(times, (when, len(rows))) if when else 0
        if not pos or (pos > 1 and times[pos - 2][0] == times[pos - 1][0]):
            gaps.add("v2_fast_agent_observation_incomplete")
            continue
        action_views = _snapshot_contents(data)
        if data.get("contains_error") is True or any(has_gap(value) for value in action_views):
            gaps.add("v2_fast_agent_observation_incomplete")
        row = rows[times[pos - 1][1]]
        # Model-facing snapshots aren't new executions or usable as receipts.
        row.actions.observations.extend(Observation(None, value) for value in action_views)


def apply_extensions(
    rows: list[Row],
    records: list[JsonObject],
    sessions: dict[str, str | None],
    gaps: set[str],
) -> None:
    ledger = _ledger(records, sessions, gaps)
    _attach_dispatches(rows, ledger.entries, gaps)
    _add_snapshots(rows, ledger.snapshots, gaps)


def finish(row: Row) -> Step:
    retained = [call for call in row.actions.calls if call.index not in row.dropped]
    indices = {call.index: index for index, call in enumerate(retained)}
    return replace(
        row.step,
        calls=tuple(replace(call, index=index) for index, call in enumerate(retained)),
        observations=tuple(
            replace(obs, source_call_index=indices[obs.source_call_index])
            if obs.source_call_index is not None
            else obs
            for obs in row.actions.observations
        ),
    )
