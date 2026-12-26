"""Aggregate recognized action labels without reinterpreting inputs or outcomes."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..data.jsonval import Doc
    from ..data.model import Trace


def canonical_counts(trace: Trace) -> Doc:
    calls = 0
    mapped: Counter[str] = Counter()
    nested: Counter[str] = Counter()
    for _, call in trace.agent_calls():
        if not call.counts_as_call or call.provenance == "static_inferred":
            continue
        calls += 1
        if kind := call.canonical_type:
            mapped[kind] += 1
            if call.provenance == "runtime_recorded":
                nested[kind] += 1
    return {
        "calls": calls,
        "mapped": mapped.total(),
        "by_type": dict(sorted(mapped.items())),
        "nested_by_type": dict(sorted(nested.items())),
    }
