"""Project consolidated ATIF v2 accounting without treating observations as bills."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from ..data.jsonval import as_list, as_object, as_str, count, number
from ..data.model import Usage, V2Usage
from ..data.usage import model_label

if TYPE_CHECKING:
    from ..data.jsonval import JsonObject
    from ..data.model import Step, Trace

# The wire totals are inclusive. Granular breakdowns and canonical subagent
# usage describe overlapping scopes, not additional charges.
_TOKEN_FIELDS = (
    "input",
    "output",
    "cached",
    "cache_write",
    "reasoning",
)
_STOP_REASONS = {
    "completed": "completed",
    "tools": "tool_use",
    "cancelled": "cancelled",
    "max_tokens": "max_tokens",
    "timed_out": "timeout",
    "errored": "error",
    "refused": "safety",
}


@dataclass(frozen=True)
class _Meter:
    usage: Usage
    cost: float | None
    source: str | None
    calls: int = 1

    @property
    def metered(self) -> bool:
        return self.usage.prompt_tokens is not None or self.usage.completion_tokens is not None


@dataclass(frozen=True)
class _Native:
    authored: list[_Meter]
    internal: list[_Meter]
    final_stop: str | None
    external_lineage: bool


@dataclass(frozen=True)
class _Totals:
    usage: Usage | None
    calls: int
    missing: int  # calls with neither input nor output tokens
    missing_output: int
    partial: tuple[str, ...]
    estimated: float | None
    metered_steps: int
    last_metered: Usage | None


def _read_metrics(metrics: JsonObject, *, prefix: str = "", calls: int = 1) -> _Meter:
    input_tokens = count(metrics.get(prefix + "input_tokens"))
    output_tokens = count(metrics.get(prefix + "output_tokens"))
    read = count(metrics.get(prefix + "cache_read_tokens"))
    write = count(metrics.get(prefix + "cache_write_tokens"))
    reasoning = count(metrics.get(prefix + "reasoning_tokens"))
    if input_tokens is None or (read or 0) + (write or 0) > input_tokens:
        read = write = None
    if output_tokens is None or (reasoning is not None and reasoning > output_tokens):
        reasoning = None
    return _Meter(
        Usage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            cached_tokens=read,
            cache_write_tokens=write,
            reasoning_tokens=reasoning,
        ),
        number(metrics.get(prefix + "cost_usd"), low=0),
        as_str(metrics.get("cost_source")),
        calls,
    )


def _own_calls(step: Step, raw: JsonObject) -> int:
    compat = as_object(as_object(raw.get("extensions")).get("com.harborframework.v1"))
    if (declared := count(compat.get("llm_call_count"))) is not None:
        return declared
    # A tool-result-only synthetic turn is not a second inference. A call-only
    # model response, an empty return with a stop reason, or a failed call is.
    has_model_output = bool(step.message.text or step.message.media or step.reasoning.text) or any(
        call.provenance == "model_authored" for call in step.calls
    )
    metadata = any(raw.get(k) is not None for k in ("metrics", "stop_reason", "error", "model"))
    return int(has_model_output or metadata)


def _step_lookup(records: list[JsonObject]) -> dict[tuple[str | None, int | None], JsonObject]:
    return {
        (as_str(record.get("trajectory_id")), count(step.get("step_id"))): step
        for record in reversed(records)
        if record.get("type") == "step"
        for step in [as_object(record.get("step"))]
    }


def _external_lineage(records: list[JsonObject], trace: Trace) -> bool:
    trajectories = [r for r in records if r.get("type") == "trajectory"]
    ids = {as_str(r.get("trajectory_id")) for r in trajectories}
    references: list[object] = [s.original_trajectory_id for s in trace.steps]
    for record in trajectories:
        trajectory = as_object(record.get("trajectory"))
        references.append(trajectory.get("parent_trajectory_id"))
        references.extend(as_list(trajectory.get("child_trajectory_ids")))
        references.extend(as_list(trajectory.get("ancestor_trajectory_ids")))
    return any(isinstance(ref, str) and ref not in ids for ref in references)


def _internal_meters(step: Step, raw: JsonObject) -> list[_Meter]:
    meters = [
        _read_metrics(as_object(metrics))
        for action in as_list(raw.get("actions"))
        if (metrics := as_object(action).get("metrics")) is not None
    ]
    if not step.authored and (metrics := raw.get("metrics")) is not None:
        meters.insert(0, _read_metrics(as_object(metrics)))
    return meters


def _native_meters(trace: Trace, records: list[JsonObject]) -> _Native:
    raw_steps = _step_lookup(records)
    authored: list[_Meter] = []
    internal: list[_Meter] = []
    stop = None
    for step in trace.steps:
        # A malformed repeated locator must not charge both scanner rows.
        raw = raw_steps.pop((step.trajectory_id, step.native_step_id), None)
        if raw is None:
            continue
        if step.source == "agent":
            code = as_str(raw.get("stop_reason")) if step.authored else None
            stop = _STOP_REASONS.get(code or "")
        if step.copied:
            continue
        if step.authored and (calls := _own_calls(step, raw)):
            authored.append(_read_metrics(as_object(raw.get("metrics")), calls=calls))
        internal.extend(_internal_meters(step, raw))
    if len({s.trajectory_id for s in trace.steps if s.authored}) > 1:
        stop = None  # encounter order across branches does not identify the run's ending
    return _Native(authored, internal, stop, _external_lineage(records, trace))


def _tokens(usage: Usage) -> tuple[int | None, ...]:
    return (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cached_tokens,
        usage.cache_write_tokens,
        usage.reasoning_tokens,
    )


def _token_sum(meters: list[_Meter]) -> tuple[Usage, tuple[str, ...]]:
    if not meters:
        return Usage(), ()
    values: list[int | None] = []
    partial = []
    calls = sum(m.calls for m in meters)
    columns = zip(*(_tokens(m.usage) for m in meters), strict=True)
    for label, counters in zip(_TOKEN_FIELDS, columns, strict=True):
        seen = [n for n in counters if n is not None]
        values.append(sum(seen) if seen else None)
        if len(seen) < calls and (seen or label in ("input", "output")):
            partial.append(label)
    prompt, output, cached, writes, reasoning = values
    return Usage(None, prompt, output, cached, reasoning, writes), tuple(partial)


def _covered_cost(meters: list[_Meter], source: str) -> float | None:
    if not meters:
        return None
    total = 0.0
    for meter in meters:
        if meter.calls != 1 or meter.cost is None or meter.source != source:
            return None
        # Match SDK left-fold arithmetic independent of Python's version of sum().
        total += meter.cost
    return number(total, low=0)


def _sum_metrics(meters: list[_Meter]) -> _Totals:
    tokens, partial = _token_sum(meters)
    usage = replace(tokens, cost_usd=_covered_cost(meters, "reported"))
    metered = [m.usage for m in meters if m.metered]
    return _Totals(
        usage=usage if usage != Usage() else None,
        calls=sum(m.calls for m in meters),
        missing=sum(m.calls - int(m.metered) for m in meters),
        missing_output=sum(m.calls - int(m.usage.completion_tokens is not None) for m in meters),
        partial=partial,
        estimated=_covered_cost(meters, "estimated"),
        metered_steps=len(metered),
        last_metered=metered[-1] if metered else None,
    )


def _agent_label(records: list[JsonObject]) -> tuple[str | None, str | None, str | None]:
    trajectories = [r for r in records if r.get("type") == "trajectory"]
    ids = {as_str(r.get("trajectory_id")) for r in trajectories}
    roots = [
        trajectory
        for r in trajectories
        if as_str((trajectory := as_object(r.get("trajectory"))).get("parent_trajectory_id"))
        not in ids
    ]
    agent = as_object(roots[0].get("agent")) if len(roots) == 1 else {}
    return (
        model_label(agent.get("name")),
        model_label(agent.get("version")),
        model_label(as_object(agent.get("model")).get("name")),
    )


def _scope_rollup(records: list[JsonObject], *, copied: bool) -> JsonObject:
    trajectories = [r for r in records if r.get("type") == "trajectory"]
    session_ids = {as_str(r.get("session_id")) for r in trajectories}
    sessions = [
        r
        for r in records
        if r.get("type") == "session" and session_ids == {as_str(r.get("session_id"))}
    ]
    if len(sessions) == 1:
        final = as_object(as_object(sessions[0].get("session")).get("final_metrics"))
        if final:
            return final
    if len(trajectories) == 1 and not copied:
        return as_object(as_object(trajectories[0].get("trajectory")).get("final_metrics"))
    return {}


def _selected_usage(rollup: _Meter, observed: _Totals, *, incomplete_scope: bool) -> Usage | None:
    # Keep a scope-qualified explicit value as recorded. Do not fill absent kinds
    # from the observed lower bound once tokens are declared for that scope.
    tokens = (observed.usage or Usage()) if rollup.usage == Usage() else rollup.usage
    cost = rollup.cost if rollup.source == "reported" and not incomplete_scope else None
    if rollup.cost is None and observed.usage is not None and not incomplete_scope:
        cost = observed.usage.cost_usd
    result = replace(tokens, cost_usd=cost)
    return result if result != Usage() else None


def _usage_basis(rollup: _Meter) -> Literal["final_metrics", "steps"]:
    if rollup.usage != Usage() or (rollup.cost is not None and rollup.source == "reported"):
        return "final_metrics"
    return "steps"


def _document_usage(
    final: JsonObject, native: _Native, observed: _Totals, *, extra_calls: int
) -> V2Usage:
    rollup = _read_metrics(final, prefix="total_")
    incomplete_scope = bool(extra_calls or native.external_lineage)
    usage = _selected_usage(rollup, observed, incomplete_scope=incomplete_scope)
    partial = bool(observed.partial or incomplete_scope)
    basis = None
    if usage is not None:
        basis = "steps_partial" if partial else _usage_basis(rollup)
    estimated = rollup.cost if rollup.source == "estimated" else None
    if rollup.cost is None:
        estimated = observed.estimated
    return V2Usage(
        usage=usage,
        basis=basis,
        calls_without_usage=observed.missing + extra_calls,
        estimated_cost_usd=None if incomplete_scope else estimated,
        authored_totals=basis == "final_metrics" and not native.internal,
    )


def apply_usage(trace: Trace, records: list[JsonObject], *, rollups_derived: bool = False) -> Trace:
    """Read native metrics once; never add session and trajectory rollups together."""
    native = _native_meters(trace, records)
    authored = _sum_metrics(native.authored)
    observed = _sum_metrics([*native.authored, *native.internal])
    copied = any(s.copied for s in trace.steps)
    final = _scope_rollup(records, copied=copied) if not rollups_derived else {}
    declared_calls = count(final.get("total_llm_calls"))
    extra_calls = max(0, (declared_calls or 0) - observed.calls)
    v2_usage = _document_usage(final, native, observed, extra_calls=extra_calls)
    missing_output = authored.missing_output + (extra_calls if not native.internal else 0)
    return replace(
        trace,
        v2_usage=v2_usage,
        usage=v2_usage.usage if v2_usage.basis == "final_metrics" else None,
        agent=_agent_label(records),
        step_usage=authored.usage,
        calls_without_usage=missing_output,
        step_kinds_partial=observed.partial,
        last_step_usage=authored.last_metered,
        metered_steps=authored.metered_steps,
        llm_calls=observed.calls + extra_calls,
        usage_calls_complete=False if missing_output or native.external_lineage else None,
        total_steps=count(final.get("total_steps")) if not copied else None,
        final_stop_reason=native.final_stop,
    )
