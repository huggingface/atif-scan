"""Validate the original v2 wire data before replay; never resolve external blobs."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import TYPE_CHECKING

import atif
from atif.v2 import AtifEventsDocument, AtifTrajectoriesDocument

from ..data.loader import MAX_BYTES, TraceError
from ..data.model import V2Info
from .projection import project

if TYPE_CHECKING:
    from ..data.jsonval import JsonObject
    from ..data.model import Trace

LIMITS = atif.ReadLimits(max_document_bytes=MAX_BYTES, max_total_bytes=MAX_BYTES)


def _validated(data: bytes) -> tuple[AtifTrajectoriesDocument, V2Info]:
    # The typed document alone cannot reveal duplicate/late headers, dropped tails
    # or inconsistent event updates. Collect all three stages' diagnostics.
    findings = atif.validate_bytes(data, limits=LIMITS)
    doc = atif.loads(data, unknown="error", limits=LIMITS, on_finding=findings.append)
    if isinstance(doc, AtifEventsDocument):
        kind = "events"
        doc = atif.consolidate(doc, on_finding=findings.append)
        findings.extend(atif.validate_document(doc))
    elif isinstance(doc, AtifTrajectoriesDocument):
        kind = "trajectories"
    else:
        raise TraceError("unsupported_schema_version")
    # The SDK is forward-compatible, but our evidence mapping only covers 2.0.
    if doc.meta.schema_version != "ATIF-v2.0":
        raise TraceError("unsupported_schema_version")
    if not doc.trajectories:
        raise TraceError("missing_trajectory")
    # Identifiers here are SDK rule constants, not field paths or messages.
    info = V2Info(
        kind=kind,
        sessions=len(doc.sessions),
        trajectories=len(doc.trajectories),
        errors=tuple(sorted({f.rule_id for f in findings if f.severity == "ERROR"})),
        warnings=tuple(sorted({f.rule_id for f in findings if f.severity == "WARNING"})),
        source_digest=hashlib.sha256(data).hexdigest(),
    )
    return doc, info


def _gaps(doc: AtifTrajectoriesDocument, info: V2Info) -> list[str]:
    gaps = []
    if info.errors:
        gaps.append("invalid_document")
    if "reader-truncated-tail" in info.warnings:
        gaps.append("truncated_tail")
    if any(rule.startswith("consolidation-") for rule in info.warnings):
        gaps.append("replay_uncertain")
    if any(t.trajectory.status == "running" for t in doc.trajectories):
        gaps.append("running")
    if info.kind == "events" and any(t.trajectory.status is None for t in doc.trajectories):
        gaps.append("unconfirmed_end")
    return gaps


def decode(data: bytes) -> tuple[list[JsonObject], V2Info, list[str]]:
    try:
        doc, info = _validated(data)
        records: list[JsonObject] = [r.to_json_dict() for r in doc.to_records()]
        return records, info, _gaps(doc, info)
    except TraceError:
        raise
    except atif.LimitExceededError:
        raise TraceError("trace_too_large") from None
    except atif.UnsupportedVersionError:
        raise TraceError("unsupported_schema_version") from None
    except (atif.AtifError, ValueError, RecursionError, OverflowError, OSError):
        raise TraceError("invalid_atif_document") from None


def read(data: bytes) -> Trace:
    records, info, gaps = decode(data)
    trace = project(records, rollups_derived=info.kind == "events")
    reasons = dict.fromkeys((*gaps, *trace.projection_gaps))
    trace = replace(trace, v2=info, projection_gaps=tuple(reasons))
    if trace.v2_usage_incomplete:
        return replace(trace, usage=None, usage_calls_complete=False)
    return trace
