"""Pairwise scanner evidence, ordered by authored turn rather than wire IDs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..checks import Status
from ..data.facts import trace_facts
from ..data.ptc import argument_digest

if TYPE_CHECKING:
    from ..data.jsonval import Doc
    from ..data.model import Content, Observation, Step, ToolCall, Trace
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


def _arguments(call: ToolCall) -> bytes | None:
    return call.dispatch_digest or argument_digest(call.arguments)


def _unread(value: Content) -> bool:
    return not value.understood or (value.media and not value.media_ids)


@dataclass(repr=False)
class _Turn:
    """Private values. Only the names of differing fields and turn numbers leave here."""

    agent_text: tuple[Content, Content]
    call_names: list[tuple[str, str]] = field(default_factory=list)
    arguments: list[bytes | None] = field(default_factory=list)
    receipt_status: list[str | None] = field(default_factory=list)
    outputs: list[tuple[Content, ...] | None] = field(default_factory=list)


@dataclass(repr=False)
class _Recording:
    turns: list[_Turn] = field(default_factory=list)
    context: list[tuple[int, str, object]] = field(default_factory=list)
    gaps: Counter[str] = field(default_factory=Counter)
    statuses: Counter[str] = field(default_factory=Counter)

    def add(self, step: Step) -> None:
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
                self._record(turn, call, results)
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
                self.context.append((position, "call", (call.name, _arguments(call))))
        self.context.extend((position, "output", o.content) for o in step.observations)

    def _record(self, turn: _Turn, call: ToolCall, results: list[tuple[int, Observation]]) -> None:
        outputs = tuple(o.content for _, o in results)
        nested = call.provenance == "runtime_recorded"
        name = call.name.rsplit(">", 1)[-1] if nested else call.name
        args = _arguments(call)
        status = _status(call, results)
        turn.call_names.append((call.provenance, name))
        turn.arguments.append(args)
        turn.receipt_status.append(status)
        self.statuses[status or "unknown"] += 1
        self.gaps["nested_arguments" if nested else "arguments"] += args is None
        self.gaps["receipt_status"] += status is None
        empty_error = status == "failed" and not any(o.text or o.media for o in outputs)
        missing = empty_error or not outputs or any(_unread(o) for o in outputs)
        turn.outputs.append(None if missing else outputs)
        self.gaps["outputs"] += missing
        self.gaps["error_outputs"] += status == "failed" and missing


def _recording(trace: Trace) -> _Recording:
    record = _Recording()
    for step in trace.steps:
        record.add(step)
        record.gaps["step_text"] += _unread(step.message) or _unread(step.reasoning)
        record.gaps["unresolved_pairings"] += sum(o.pairing_unresolved for o in step.observations)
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
        if x.agent_text != y.agent_text:
            changes.setdefault("agent_text", []).append(i)
        a, b = len(x.call_names), len(y.call_names)
        if a != b:
            changes.setdefault("call_counts", []).append({"turn": i, "left": a, "right": b})
        _paired(x.call_names, y.call_names, "call_names", i, changes)
        _paired(x.arguments, y.arguments, "arguments", i, changes)
        _paired(x.receipt_status, y.receipt_status, "receipt_status", i, changes)
        _paired(x.outputs, y.outputs, "outputs", i, changes)


def _paired[T](left: list[T], right: list[T], key: str, turn: int, changes: Doc) -> None:
    # Missing evidence is a coverage difference, not a contradictory execution.
    # Compare only paired positions. Additional calls are counted separately.
    for a, b in zip(left, right, strict=False):
        if a != b:
            label = f"{key}_coverage" if a is None or b is None else key
            turns = changes.setdefault(label, [])
            if not turns or turns[-1] != turn:
                turns.append(turn)


def compare(left: Trace, right: Trace, engine: Engine) -> Doc:
    a, b = _recording(left), _recording(right)
    first, second = _summary(left, a), _summary(right, b)
    changes: Doc = {}
    if keys := [key for key in first if first[key] != second[key]]:
        changes["summary"] = keys
    if a.context != b.context:
        changes["supplied_context"] = True
    # A different number of turns is already reported by agent_steps. Do not
    # describe missing trailing turns as changed arguments or different text.
    _turn_changes(a.turns, b.turns, changes)
    checks = _checks(left, right, engine)
    if checks["changed"]:
        changes["checks"] = checks["changed"]
    return {
        "result": "differences" if changes else "no_observed_difference",
        "left": first,
        "right": second,
        "differences": changes,
        "unchanged_checks": checks["unchanged"],
    }
