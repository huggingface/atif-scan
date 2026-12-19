"""Allowlisted format and coverage facts for private review surfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .cite import mask

if TYPE_CHECKING:
    from ..data.jsonval import Doc
    from ..data.model import Step, ToolCall, Trace


def safe_label(text: str, known: frozenset[str], limit: int = 120) -> str:
    """Mask the full label before bounding it; control characters never enter a heading."""
    return "".join(c if c.isprintable() else " " for c in mask(text, known)[:limit])


def v2_summary(trace: Trace) -> Doc:
    """Only counts and fixed labels: never native IDs, paths or SDK diagnostics."""
    info = trace.v2
    if info is None:
        return {}
    return {
        "format": "ATIF v2",
        "kind": info.kind,
        "trajectories": info.trajectories,
        "sessions": info.sessions,
        "coverage": "partial" if trace.recording_gaps or trace.projection_gaps else "recorded_only",
        "projection_gaps": len(trace.projection_gaps),
        "validation_errors": len(info.errors),
        "validation_warnings": len(info.warnings),
    }


def v2_header(trace: Trace) -> str:
    summary = v2_summary(trace)
    if not summary:
        return ""
    coverage = (
        "partial; missing evidence is unknown"
        if summary["coverage"] == "partial"
        else "recorded evidence only (not proof of completeness)"
    )
    return (
        f"ATIF v2 ({summary['kind']}) · {summary['trajectories']} trajectories · "
        f"{summary['sessions']} sessions · coverage: {coverage}. "
        f"Projection gap types: {summary['projection_gaps']}; "
        f"validation errors: {summary['validation_errors']}; "
        f"validation warnings: {summary['validation_warnings']}."
    )


def trajectory_number(trace: Trace, step: Step) -> int | None:
    """Stable file-local ordinal, unrelated to the raw trajectory/session identifiers."""
    if step.trajectory_id is None:
        return None
    ids = dict.fromkeys(s.trajectory_id for s in trace.steps if s.trajectory_id is not None)
    return next(i for i, tid in enumerate(ids, start=1) if tid == step.trajectory_id)


def call_receipts(step: Step, call: ToolCall) -> Doc:
    """Safe locator for nested actions and their own observations, never the parent output."""
    results = step.results_for(call) if call.provenance != "static_inferred" else []
    parents = [c.index for c in step.calls if call.result_id and c.id == call.result_id]
    return {
        "call_index": call.index,
        "parent_call_index": parents[0] if len(parents) == 1 else None,
        "provenance": call.provenance,
        "counted_action": call.counts_as_call,
        "status": call.status,
        "dispatch_status": call.ptc_status,
        "dispatch_error": call.ptc_is_error,
        "receipt": "recorded" if results else "not_recorded",
        "result_indices": [j for j, _ in results],
    }
