"""Project SDK-consolidated ATIF v2 records onto the scanner's evidence model."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING

from atif_scan.data.content import content
from atif_scan.data.jsonval import as_list, as_object, as_str, count
from atif_scan.data.loader import timestamp
from atif_scan.data.model import Content, Observation, Step, Trace
from atif_scan.data.usage import COMPACTED, model_label

from .v2_actions import native_actions
from .v2_content import has_gap, step_content
from .v2_ledger import Row, apply_extensions, finish
from .v2_media import project_media
from .v2_usage import apply_usage

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject


def _step(record: JsonObject, index: int, gaps: set[str]) -> Row:
    raw = as_object(record.get("step"))
    original = as_str(raw.get("original_trajectory_id"))
    copied = original is not None
    message, reasoning = step_content(raw)
    if raw.get("modified_fields"):
        message = replace(message, understood=False)
        reasoning = replace(reasoning, understood=False)
    extension = as_object(as_object(raw.get("extensions")).get("ai.fast-agent"))
    if extension.get("version") == 1 and extension.get("error_content_omitted") is True:
        message = replace(message, understood=False)
        reasoning = replace(reasoning, understood=False)
    if not copied and (has_gap(message) or has_gap(reasoning) or raw.get("error")):
        gaps.add("v2_step_content_incomplete")
    source = as_str(raw.get("source"))
    if source not in ("agent", "system", "user"):
        gaps.add("v2_step_source_unresolved")
        source = "unknown"
    actions = native_actions(raw, copied, set() if copied else gaps)
    _compaction_summary(raw, actions.observations)
    metrics = as_object(raw.get("metrics"))
    output = count(metrics.get("output_tokens"))
    thinking = count(metrics.get("reasoning_tokens"))
    start = raw.get("start_time")
    return Row(
        Step(
            index=index,
            source=source,
            copied=copied,
            message=message,
            reasoning=reasoning,
            step_id=index + 1,
            step_id_recorded=True,
            timestamp=timestamp(start),
            timestamp_recorded=start is not None,
            completion_tokens=output,
            reasoning_tokens=(
                thinking
                if output is not None and thinking is not None and thinking <= output
                else None
            ),
            model_name=model_label(as_object(raw.get("model")).get("name")),
            trajectory_id=as_str(record.get("trajectory_id")),
            original_trajectory_id=original,
            native_step_id=count(raw.get("step_id")),
            exact_results=True,
        ),
        actions,
        as_str(record.get("session_id")),
    )


def _compaction_summary(raw: JsonObject, observations: list[Observation]) -> None:
    # A summary is supplied context, not another inference or an execution receipt.
    if (summary := as_str(as_object(raw.get("compaction")).get("summary"))) is not None:
        observations.append(Observation(None, content(summary)))


def _system_instructions(rows: list[Row], records: list[JsonObject], gaps: set[str]) -> None:
    instructions: dict[str, Content] = {}
    for record in records:
        if record.get("type") != "trajectory" or not (tid := as_str(record.get("trajectory_id"))):
            continue
        agent = as_object(as_object(record.get("trajectory")).get("agent"))
        text = as_str(agent.get("system_instructions"))
        modified = "system_instructions" in as_object(agent.get("modified_fields"))
        if text is not None or modified:
            value = content(text)
            instructions[tid] = replace(value, understood=False) if modified else value
    for row in rows:
        tid = row.step.trajectory_id
        if tid and (value := instructions.pop(tid, None)) is not None:
            row.step = replace(row.step, system_instructions=value)
            if has_gap(value):
                gaps.add("v2_system_instructions_incomplete")


def _sessions(records: list[JsonObject], rows: list[Row]) -> dict[str, str | None]:
    sessions: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.get("type") == "trajectory" and (tid := as_str(record.get("trajectory_id"))):
            candidates = sessions[tid]
            if sid := as_str(record.get("session_id")):
                candidates.add(sid)
    for row in rows:
        if tid := row.step.trajectory_id:
            candidates = sessions[tid]
            if row.session:
                candidates.add(row.session)
    return {tid: next(iter(known), None) for tid, known in sessions.items() if len(known) <= 1}


def _missing_compacted_history(compaction: JsonObject, ids: list[int], events: set[str]) -> bool:
    first = count(compaction.get("step_id_start"))
    last = count(compaction.get("step_id_end"))
    if (
        first is not None
        and last is not None
        and first <= last
        and bisect_right(ids, last) - bisect_left(ids, first) < last - first + 1
    ):
        return True
    return any(
        (anchor := as_str(compaction.get(key))) is not None and anchor not in events
        for key in ("event_id_start", "event_id_end")
    )


def _context_compactions(records: list[JsonObject], gaps: set[str]) -> tuple[int, ...]:
    ids: dict[str, set[int]] = defaultdict(set)
    events: dict[str, set[str]] = defaultdict(set)
    compacted: list[tuple[int, str, JsonObject]] = []
    for i, record in enumerate(records):
        step = as_object(record.get("step"))
        trajectory = as_str(record.get("trajectory_id")) or ""
        if (sid := count(step.get("step_id"))) is not None:
            ids[trajectory].add(sid)
        events[trajectory].update(
            event for event in as_list(step.get("event_ids")) if isinstance(event, str)
        )
        if "compaction" in step and step.get("original_trajectory_id") is None:
            compacted.append((i, trajectory, as_object(step.get("compaction"))))
    ordered = {trajectory: sorted(ids[trajectory]) for _, trajectory, _ in compacted}
    if any(
        _missing_compacted_history(comp, ordered[tid], events[tid]) for _, tid, comp in compacted
    ):
        gaps.add("v2_compacted_history_missing")
    return tuple(i for i, _, _ in compacted)


def _compacted(steps: tuple[Step, ...]) -> tuple[int, ...]:
    return tuple(
        step.index
        for step in steps
        if not step.copied
        and step.source in ("system", "user")
        and COMPACTED.search(step.message.text)
    )


def project(records: list[JsonObject], *, rollups_derived: bool = False) -> Trace:
    """Map consolidated wire JSON, retaining encounter order and private native IDs.

    Neither SDK validation nor report serialization belongs here. Stable global
    step numbers are independent of trajectory-local step IDs and copied ancestry.
    """
    gaps: set[str] = set()
    step_records = [record for record in records if record.get("type") == "step"]
    rows = [_step(record, index, gaps) for index, record in enumerate(step_records)]
    _system_instructions(rows, records, gaps)
    sessions = _sessions(records, rows)
    apply_extensions(rows, records, sessions, gaps)
    steps = tuple(finish(row) for row in rows)
    meta = next(
        (as_object(record.get("meta")) for record in records if record.get("type") == "meta"), {}
    )
    compactions = _context_compactions(step_records, gaps)
    trace = Trace(
        schema_version=as_str(meta.get("schema_version")),
        steps=steps,
        compacted=_compacted(steps),
        context_compactions=compactions,
        projection_gaps=tuple(sorted(gaps)),
        v2_media=project_media(records, step_records, sessions),
    )
    return apply_usage(trace, records, rollups_derived=rollups_derived)
