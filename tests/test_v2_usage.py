"""Synthetic accounting fixtures, including the actual SDK replay/hydration path."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from atif_scan.data.facts import output_ratio, run_facts, trace_facts
from atif_scan.output.estimates import partial_usage
from atif_scan.reader import load_bytes
from atif_scan.reader.projection import project

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject

SESSION = {"session_id": "sample-session"}
ROOT = {**SESSION, "trajectory_id": "sample-root"}
AGENT = {"name": "sample-harness", "version": "1.2", "model": {"name": "sample-configured"}}
TOKENS = {
    "input_tokens": 100,
    "output_tokens": 30,
    "cache_read_tokens": 20,
    "cache_write_tokens": 10,
    "reasoning_tokens": 5,
}
COST: JsonObject = {"cost_usd": 0.03, "cost_source": "reported"}


def _meta(kind: str) -> JsonObject:
    return {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": kind}}


def _head(**fields: object) -> JsonObject:
    return {"agent": AGENT, "status": "completed", **fields}


def _step(step_id: int, metrics: JsonObject | None = None, **fields: object) -> JsonObject:
    row: JsonObject = {
        "source": "agent",
        "step_id": step_id,
        "content": [{"type": "text", "text": "A synthetic model return."}],
        "model": {"name": "sample-actual"},
        "stop_reason": "completed",
        **fields,
    }
    if metrics is not None:
        row["metrics"] = metrics
    return row


def _trajectory(scope: dict[str, str], **fields: object) -> JsonObject:
    return {"type": "trajectory", **scope, "trajectory": _head(**fields)}


def _steps(scope: dict[str, str], *steps: JsonObject) -> list[JsonObject]:
    return [{"type": "step", **scope, "step": step} for step in steps]


def _batch(*steps: JsonObject, **fields: object) -> list[JsonObject]:
    return [
        _meta("trajectories"),
        {"type": "session", **SESSION, "session": {}},
        _trajectory(ROOT, **fields),
        *_steps(ROOT, *steps),
    ]


def _journal(*steps: JsonObject, completed: bool = True) -> list[JsonObject]:
    payloads = [
        (SESSION, {"session": {}}),
        (ROOT, {"trajectory": _head(status="running")}),
        *((ROOT, {"step": step}) for step in steps),
    ]
    if completed:
        payloads.append((ROOT, {"trajectory": {"status": "completed"}}))
    rows: list[JsonObject] = [_meta("events")]
    for seq, (scope, event) in enumerate(payloads, start=1):
        rows.append(
            {
                "type": "event",
                **scope,
                "event": {
                    "event_id": f"event-{seq}",
                    "seq": seq,
                    "timestamp": "2026-01-01T00:00:00Z",
                    **event,
                },
            }
        )
    return rows


def _wire(records: list[JsonObject]) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in records).encode()


def _totals(*, factor: int = 1, **fields: object) -> JsonObject:
    return {**{f"total_{k}": factor * v for k, v in TOKENS.items()}, **fields}


@pytest.mark.parametrize("with_cost", [True, False])
def test_reported_usage_agrees_between_batch_and_derived_journal(with_cost):
    costs = COST if with_cost else {}
    step = _step(
        1,
        {
            **TOKENS,
            **costs,
            "retry_count": 2,  # transport retries are not two extra billable LLM calls
            "granular": [{"model_name": "sample-actual", **TOKENS}],
        },
    )
    totals = _totals(total_steps=1, total_llm_calls=1)
    if with_cost:
        totals.update(total_cost_usd=0.03, cost_source="reported")
    batch = load_bytes(_wire(_batch(step, final_metrics=totals)))
    journal = load_bytes(_wire(_journal(step)))
    for trace, basis in ((batch, "final_metrics"), (journal, "steps")):
        assert trace.v2 is not None and not trace.v2.errors
        facts = trace_facts(trace)
        assert facts["usage_basis"] == basis
        assert facts["llm_calls"] == 1
        assert facts["usage"] == {
            "input_tokens": 100,
            "output_tokens": 30,
            "cache_tokens": 20,
            "cost_usd": 0.03 if with_cost else None,
        }
        assert facts["cache_write_tokens"] == 10
        assert facts["reasoning"] == "withheld"
        assert facts["step_models"] == {"sample-actual": 1}
        assert (facts["agent_name"], facts["agent_version"], facts["model_name"]) == (
            "sample-harness",
            "1.2",
            "sample-configured",
        )
        assert facts["final_stop_reason"] == "completed"
        assert trace.steps[0].reasoning_tokens == 5


def test_late_metric_snapshot_replaces_rather_than_adds_to_the_original():
    data = _wire(
        _journal(
            _step(1, {"input_tokens": 80, "output_tokens": 10}),
            {"source": "agent", "step_id": 1, "metrics": {**TOKENS, **COST}},
        )
    )
    trace = load_bytes(data)
    assert trace.v2 is not None and not trace.v2.errors
    assert len(trace.steps) == 1 and trace.llm_calls == 1
    assert trace_facts(trace)["usage"] == {
        "cost_usd": 0.03,
        "input_tokens": 100,
        "cache_tokens": 20,
        "output_tokens": 30,
    }


def test_hydrated_partial_rollup_is_an_observed_lower_bound():
    data = _wire(_journal(_step(1, {**TOKENS, **COST}), _step(2), _step(3, {"input_tokens": 8})))
    trace = load_bytes(data)
    facts = trace_facts(trace)
    assert trace.v2 is not None and not trace.v2.errors
    assert facts["usage_basis"] == "steps_partial"
    assert facts["usage"] == {
        "input_tokens": 108,
        "output_tokens": 30,
        "cache_tokens": 20,
        "cost_usd": None,
    }
    assert facts["llm_calls"] == 3
    assert facts["calls_without_usage"] == 1  # the input-only call does report some tokens
    assert trace.calls_without_usage == 2  # two calls can't be compared with authored text
    assert trace.usage_calls_complete is False
    assert set(facts["step_kinds_partial"]) == {
        "input",
        "output",
        "cached",
        "cache_write",
        "reasoning",
    }
    assert facts["steps_vs_totals"] is None


def test_complete_reported_cost_does_not_estimate_extra_cost_for_unmetered_tokens():
    trace = load_bytes(_wire(_journal(_step(1, {**TOKENS, **COST}), _step(2, COST))))
    facts = run_facts({}, trace_facts(trace))
    assert facts["usage_basis"] == "steps_partial"
    assert facts["calls_without_usage"] == 1
    assert facts["cost_usd"] == 0.06
    assert facts["trajectory_reported_cost_covers_calls"] is True
    estimate = partial_usage([{**facts, "input_id": "sample-trial"}])
    assert estimate["calls_without_usage"] == 1
    assert estimate["estimate_usd"] == 0.0


def test_running_journal_does_not_make_a_complete_bill():
    trace = load_bytes(_wire(_journal(_step(1, {**TOKENS, **COST}), completed=False)))
    facts = trace_facts(trace)
    assert "running" in trace.projection_gaps
    assert facts["usage_basis"] == "steps_partial"
    assert facts["usage"]["input_tokens"] == 100
    assert facts["usage"]["cost_usd"] is None
    ratio = output_ratio(trace)
    assert ratio is not None and not ratio.low_verifiable


@pytest.mark.parametrize("delta", [True, False])
@pytest.mark.parametrize("session_total", [True, False])
def test_child_totals_do_not_charge_inherited_steps_twice(delta, session_total):
    child = {**SESSION, "trajectory_id": "sample-child"}
    own = _step(1, {**TOKENS, **COST})
    inherited = _step(1, {**TOKENS, **COST}, original_trajectory_id=ROOT["trajectory_id"])
    document_final = _totals(
        factor=2, total_llm_calls=2, total_cost_usd=0.06, cost_source="reported"
    )
    session = {"final_metrics": document_final} if session_total else {}
    records: list[JsonObject] = [
        _meta("trajectories"),
        {"type": "session", **SESSION, "session": session},
        _trajectory(ROOT, final_metrics=_totals(total_llm_calls=1)),
        *_steps(ROOT, own),
        _trajectory(
            child,
            parent_trajectory_id=ROOT["trajectory_id"],
            parent_step_id=1,
            parent_reason="retry",
            parent_steps_excluded=delta,
            first_step_id=2 if delta else 1,
            final_metrics=_totals(factor=1 if delta else 2, total_llm_calls=1 if delta else 2),
        ),
        *_steps(child, *([] if delta else [inherited]), _step(2, {**TOKENS, **COST})),
    ]
    trace = load_bytes(_wire(records))
    facts = trace_facts(trace)
    assert trace.v2 is not None and not trace.v2.errors
    assert facts["usage_basis"] == ("final_metrics" if session_total else "steps")
    assert facts["usage"] == {
        "input_tokens": 200,
        "output_tokens": 60,
        "cache_tokens": 40,
        "cost_usd": 0.06,
    }
    assert facts["llm_calls"] == 2
    assert facts["step_models"] == {"sample-actual": 2}
    assert trace.step_usage is not None and trace.step_usage.completion_tokens == 60


def test_external_lineage_keeps_native_counts_without_claiming_full_run_cost():
    records = _batch(_step(1, {**TOKENS, **COST}), child_trajectory_ids=["unbundled-child"])
    trace = project(records)
    facts = trace_facts(trace)
    assert facts["usage_basis"] == "steps_partial"
    assert facts["calls_without_usage"] == 0  # IDs outside the file do not give a call count.
    assert facts["usage"]["output_tokens"] == 30
    assert facts["usage"]["cost_usd"] is None
    assert trace.usage_calls_complete is False


def _internal_step() -> JsonObject:
    action = {
        "type": "internal",
        "action_id": "internal-call",
        "name": "summarize",
        "metrics": {**TOKENS, "cost_usd": 0.12, "cost_source": "estimated"},
    }
    return _step(
        1,
        {**TOKENS, "cost_usd": 0.03, "cost_source": "estimated"},
        actions=[action],
        content=[
            {"type": "text", "text": "Sample reply."},
            {"type": "action", "action_id": "internal-call"},
        ],
    )


@pytest.mark.parametrize("events", [True, False])
def test_estimated_internal_call_not_a_bill_or_authored_output(events):
    step = _internal_step()
    final = _totals(factor=2, total_llm_calls=2, total_cost_usd=0.15, cost_source="estimated")
    trace = load_bytes(_wire(_journal(step) if events else _batch(step, final_metrics=final)))
    facts = trace_facts(trace)
    assert trace.v2 is not None and not trace.v2.errors
    assert facts["usage_basis"] == ("steps" if events else "final_metrics")
    assert facts["llm_calls"] == 2
    assert facts["usage"]["output_tokens"] == 60
    assert facts["usage"]["cost_usd"] is None
    assert facts["trajectory_estimated_cost_usd"] == pytest.approx(0.15)
    assert run_facts({"cost_usd": 0.8}, facts)["cost_vs_trajectory"] is None
    assert run_facts({}, facts)["cost_usd"] is None
    assert facts["steps_vs_totals"] is None
    assert trace.authored_usage is None
    ratio = output_ratio(trace)
    assert ratio is not None and ratio.tokens == 25


def test_explicit_missing_calls_are_not_backfilled_by_the_last_metric():
    final = _totals(total_llm_calls=3, total_cost_usd=0.03, cost_source="reported")
    trace = project(_batch(_step(1, {**TOKENS, **COST}), final_metrics=final))
    facts = trace_facts(trace)
    assert facts["usage_basis"] == "steps_partial"
    assert facts["llm_calls"] == 3
    assert facts["calls_without_usage"] == 2
    assert trace.usage_calls_complete is False
    assert facts["steps_vs_totals"] is None
    assert facts["usage"]["cost_usd"] is None


@pytest.mark.parametrize("source", ["unknown", "estimated"])
def test_mixed_cost_sources_cannot_supply_a_reported_bill(source):
    trace = load_bytes(
        _wire(
            _journal(
                _step(1, {**TOKENS, **COST}),
                _step(2, {**TOKENS, "cost_usd": 0.04, "cost_source": source}),
            )
        )
    )
    assert trace.v2 is not None and not trace.v2.errors
    facts = trace_facts(trace)
    assert facts["usage"]["cost_usd"] is None
    assert "trajectory_estimated_cost_usd" not in facts
    assert facts["usage"]["input_tokens"] == 200


def test_zero_is_recorded_and_invalid_splits_are_not_repaired():
    trace = project(
        _batch(
            _step(
                1,
                {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_read_tokens": 1,
                    "cache_write_tokens": 2,
                    "reasoning_tokens": 3,
                    "cost_usd": 0,
                    "cost_source": "reported",
                },
            )
        )
    )
    facts = trace_facts(trace)
    assert facts["usage"] == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_tokens": None,
        "cost_usd": 0.0,
    }
    assert facts["cache_write_tokens"] is None
    assert trace.steps[0].reasoning_tokens is None
    assert output_ratio(trace) is None
