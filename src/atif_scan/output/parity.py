"""Pairwise scanner evidence, ordered by authored turn rather than wire IDs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..checks import Status
from ..data.facts import trace_facts
from ..data.model import Content
from ..data.ptc import argument_digest

if TYPE_CHECKING:
    from ..data.jsonval import Doc
    from ..data.model import Observation, Step, ToolCall, Trace
    from ..engine import Assessment, Engine


def _status(call: ToolCall, results: list[tuple[int, Observation]]) -> str | None:
    if call.ptc_is_error or call.ptc_status == "raised":
        return "failed"
    if call.status or call.provenance != "model_authored":
        return call.status or call.ptc_status
    # V1 fallback: one explicitly linked receipt, never a reconstructed pairing.
    if len(results) == 1 and call.id:
        _, obs = results[0]
        if (
            obs.source_call_id == call.id
            and not obs.pairing_reconstructed
            and obs.is_error is not None
        ):
            return "failed" if obs.is_error else "completed"
    return None


@dataclass(frozen=True, repr=False)
class _Arguments:
    digest: bytes | None
    incomplete: bool

    def coverage_changed(self, other: _Arguments) -> bool:
        return self.incomplete != other.incomplete or (self.digest is None) != (
            other.digest is None
        )


def _arguments(call: ToolCall) -> _Arguments:
    # The normalized overlay can support predicates but isn't a recorded payload.
    if call.argument_evidence == "inferred":
        return _Arguments(None, True)
    digest = call.dispatch_digest or argument_digest(call.arguments)
    return _Arguments(digest, call.arguments_incomplete or digest is None)


def _unread(value: Content) -> bool:
    return not value.understood or not _media_known(value)


@dataclass(repr=False)
class _Turn:
    """Private values. Only the names of differing fields and turn numbers leave here."""

    agent_text: tuple[Content, Content]
    call_names: list[tuple[str, str]] = field(default_factory=list)
    arguments: list[_Arguments] = field(default_factory=list)
    receipt_status: list[str | None] = field(default_factory=list)
    outputs: list[tuple[Content, ...]] = field(default_factory=list)


@dataclass(repr=False)
class _Recording:
    turns: list[_Turn] = field(default_factory=list)
    context: list[tuple[int, str, object]] = field(default_factory=list)
    gaps: Counter[str] = field(default_factory=Counter)
    statuses: Counter[str] = field(default_factory=Counter)
    unreadable_steps: dict[str, list[int]] = field(default_factory=dict)

    def _mark(self, key: str, step: Step) -> None:
        positions = self.unreadable_steps.setdefault(key, [])
        if not positions or positions[-1] != step.index + 1:
            positions.append(step.index + 1)

    def _mark_unreadable(self, step: Step) -> None:
        if unresolved := sum(o.pairing_unresolved for o in step.observations):
            self.gaps["unresolved_pairings"] += unresolved
            self._mark("unresolved_pairings", step)
        if _unread(step.message) or _unread(step.reasoning):
            self._mark("step_text", step)
            self.gaps["step_text"] += 1
        if step.system_instructions is not None and _unread(step.system_instructions):
            self._mark("system_instructions", step)
        if any(_unread(o.content) for o in step.observations):
            self._mark("outputs", step)

    def add(self, step: Step) -> None:
        self._mark_unreadable(step)
        # Header instructions and ordinary system steps occupy the same context.
        position = len(self.turns)
        if step.system_instructions is not None:
            self.context.append((position, "system", step.system_instructions))
        if not step.authored:
            self._supplied(step, position)
            return

        turn = _Turn((step.message, step.reasoning))
        self.turns.append(turn)
        linked: set[int] = set()
        for call in step.calls:
            if call.provenance != "static_inferred":
                results = step.results_for(call)
                linked.update(i for i, _ in results)
                self._record(step, turn, call, results)
        # Compaction summaries and model-facing snapshots aren't execution receipts.
        self.context.extend(
            (position + 1, "observation", o.content)
            for i, o in enumerate(step.observations)
            if i not in linked
        )

    def _supplied(self, step: Step, position: int) -> None:
        self.context.append((position, step.source, step.message))
        if step.reasoning.text or step.reasoning.media:
            self.context.append((position, "reasoning", step.reasoning))
        for call in step.calls:
            if call.provenance != "static_inferred":
                args = _arguments(call)
                if args.incomplete:
                    self._mark("arguments", step)
                self.context.append((position, "call", call.name))
                self.context.append((position, "arguments", args))
        self.context.extend((position, "output", o.content) for o in step.observations)

    def _record(
        self, step: Step, turn: _Turn, call: ToolCall, results: list[tuple[int, Observation]]
    ) -> None:
        outputs = tuple(o.content for _, o in results)
        nested = call.provenance == "runtime_recorded"
        name = call.name.rsplit(">", 1)[-1] if nested else call.name
        args = _arguments(call)
        status = _status(call, results)
        turn.call_names.append((call.provenance, name))
        turn.arguments.append(args)
        turn.receipt_status.append(status)
        self.statuses[status or "unknown"] += 1
        if args.incomplete:
            self.gaps["nested_arguments" if nested else "arguments"] += 1
            self._mark("arguments", step)
        self.gaps["receipt_status"] += status is None
        empty_error = status == "failed" and not any(o.text or o.media for o in outputs)
        missing = empty_error or not outputs or any(_unread(o) for o in outputs)
        if missing:
            self._mark("outputs", step)
        turn.outputs.append(() if empty_error else outputs)
        self.gaps["outputs"] += missing
        self.gaps["error_outputs"] += status == "failed" and missing


def _recording(trace: Trace) -> _Recording:
    record = _Recording()
    for step in trace.steps:
        record.add(step)
    record.gaps["agent_steps"] += not trace.agent_steps
    record.gaps["prompt"] += trace.head_missing
    record.gaps["reasoning_withheld"] += trace.reasoning_hidden
    record.gaps["recording_partial"] += trace.recording_gaps
    record.gaps["redacted_values"] += trace.redacted_values
    return record


def _summary(trace: Trace, record: _Recording) -> Doc:
    facts = trace_facts(trace)
    usage = facts["usage"] or {}
    metrics = {
        "model_calls": trace.llm_calls,
        "input_tokens": usage.get("input_tokens"),
        "cached_tokens": usage.get("cache_tokens"),
        "output_tokens": usage.get("output_tokens"),
    }
    return {
        "agent_steps": trace.agent_steps,
        "recorded_calls": record.statuses.total(),
        **metrics,
        "unavailable_metrics": [k for k, v in metrics.items() if v is None],
        "usage_partial": facts["usage_basis"] == "steps_partial" if usage else None,
        "receipt_statuses": dict(record.statuses),
        "gaps": dict(+record.gaps),
        "projection_gaps": sorted(trace.projection_gaps),
        "unreadable_steps": record.unreadable_steps,
    }


def _result(check: Assessment) -> Doc:
    return {
        "status": check.result.status.value,
        "hits": len(check.result.evidence),
        "complete": check.result.complete,
        "expected": bool(check.expected_by),
    }


def _checks(left: Trace, right: Trace, engine: Engine) -> Doc:
    changed: Doc = {}
    unchanged: Doc = {}
    for a, b in zip(engine.evaluate(left), engine.evaluate(right), strict=True):
        key = a.spec.id
        first, second = _result(a), _result(b)
        if first != second:
            changed[key] = {"left": first, "right": second}
        elif a.result.status == Status.MATCH:
            unchanged.setdefault("matches", {})[key] = first
        else:
            unchanged.setdefault(a.result.status.value, []).append(key)
    return {"unchanged": unchanged, "changed": changed}


def _turn_changes(left: list[_Turn], right: list[_Turn], changes: Doc) -> None:
    for i, (x, y) in enumerate(zip(left, right, strict=False), 1):
        _content_changes(x.agent_text, y.agent_text, "agent_text", i, changes)
        a, b = len(x.call_names), len(y.call_names)
        if a != b:
            changes.setdefault("call_counts", []).append({"turn": i, "left": a, "right": b})
        _paired(x.call_names, y.call_names, "call_names", i, changes)
        _paired(x.arguments, y.arguments, "arguments", i, changes)
        _paired(x.receipt_status, y.receipt_status, "receipt_status", i, changes)
        for first, second in zip(x.outputs, y.outputs, strict=False):
            _content_changes(first, second, "outputs", i, changes)


def _content_changes(
    left: tuple[Content, ...], right: tuple[Content, ...], key: str, turn: int, changes: Doc
) -> None:
    # Missing receipts are not empty receipts. Compare visible previews even
    # when a sibling block is unreadable, without shifting observation positions.
    if not left or not right:
        if left or right:
            _changed(changes, f"{key}_coverage", turn)
        return
    if len(left) != len(right):
        _changed(changes, key, turn)
    for a, b in zip(left, right, strict=False):
        if _coverage_changed(a, b):
            _changed(changes, f"{key}_coverage", turn)
        if _visible_change(a, b):
            _changed(changes, key, turn)


def _coverage_changed(a: Content, b: Content) -> bool:
    return (
        a.understood != b.understood
        or _text_known(a) != _text_known(b)
        or _media_known(a) != _media_known(b)
    )


def _text_known(value: Content) -> bool:
    return value.understood or bool(value.text)


def _media_known(value: Content) -> bool:
    # A modified array can have media removed, not just text shortened.
    return bool(value.media_ids) or (value.understood and not value.media)


def _compatible_preview(a: Content, b: Content) -> bool:
    preview, full = (b.text, a.text) if a.understood else (a.text, b.text)
    return full.startswith(preview) or full.endswith(preview)


def _visible_change(a: Content, b: Content) -> bool:
    # Neither an unavailable text field nor a media reference is a known value.
    if (
        a.text != b.text
        and _text_known(a)
        and _text_known(b)
        and (a.understood == b.understood or not _compatible_preview(a, b))
    ):
        return True
    return _media_known(a) and _media_known(b) and a.media_ids != b.media_ids


def _changed(changes: Doc, label: str, turn: int) -> None:
    turns = changes.setdefault(label, [])
    if not turns or turns[-1] != turn:
        turns.append(turn)


def _availability_only(a: object, b: object) -> bool:
    if isinstance(a, _Arguments) and isinstance(b, _Arguments):
        return a.coverage_changed(b)
    return a is None or b is None


def _paired[T](left: list[T], right: list[T], key: str, turn: int, changes: Doc) -> None:
    # Missing evidence is a coverage difference, not a contradictory execution.
    # Compare only paired positions. Additional calls are counted separately.
    for a, b in zip(left, right, strict=False):
        if a != b:
            label = f"{key}_coverage" if _availability_only(a, b) else key
            _changed(changes, label, turn)


def _context_field(a: object, b: object, changes: Doc) -> None:
    if isinstance(a, Content) and isinstance(b, Content):
        if _coverage_changed(a, b):
            changes["supplied_context_coverage"] = True
        if _visible_change(a, b):
            changes["supplied_context"] = True
    elif a != b:
        key = "supplied_context_coverage" if _availability_only(a, b) else "supplied_context"
        changes[key] = True


def _context_changes(left: _Recording, right: _Recording, changes: Doc) -> None:
    if len(left.context) != len(right.context):
        changes["supplied_context"] = True
    for (i, kind, a), (j, other, b) in zip(left.context, right.context, strict=False):
        if (i, kind) != (j, other):
            changes["supplied_context"] = True
        else:
            _context_field(a, b, changes)


def compare(left: Trace, right: Trace, engine: Engine) -> Doc:
    a, b = _recording(left), _recording(right)
    first, second = _summary(left, a), _summary(right, b)
    changes: Doc = {}
    if keys := [key for key in first if first[key] != second[key]]:
        changes["summary"] = keys
    _context_changes(a, b, changes)
    # A different number of turns is already reported by agent_steps. Do not
    # describe missing trailing turns as changed arguments or different text.
    _turn_changes(a.turns, b.turns, changes)
    checks = _checks(left, right, engine)
    if checks["changed"]:
        changes["checks"] = checks["changed"]
    # The optional status flag isn't required for a readable receipt.
    incomplete = any(
        record.unreadable_steps
        or trace.projection_gaps
        or any(count for key, count in record.gaps.items() if key != "receipt_status")
        for record, trace in ((a, left), (b, right))
    )
    unchanged_result = "incomplete" if incomplete else "no_observed_difference"
    return {
        "result": "differences" if changes else unchanged_result,
        "warnings": ["incomplete_evidence"] if incomplete else [],
        "left": first,
        "right": second,
        "differences": changes,
        "unchanged_checks": checks["unchanged"],
    }
