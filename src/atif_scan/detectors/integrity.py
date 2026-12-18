"""Trajectory integrity checks over recorded metadata.

These report inconsistencies in how a trace was recorded or exported (timestamps,
step ids, call links, telemetry). They are provenance/review signals: a smeared
timestamp is not misconduct, but it removes timing evidence a reviewer might rely on.
Harbor's schema validator checks timestamp syntax only, not ordering or smearing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

from ..checks import CheckSpec, Context, Detection, Detector, Measure, Severity, Status, Unread
from ..data.facts import OutputRatio, output_ratio
from ..data.model import Channel, Locator, Step, Trace
from ..data.web_inputs import web_input
from ..data.web_results import (
    WebResultState,
    recorded_script_failure,
    web_outcomes_recorded,
    web_result_state,
)
from .text import unrecorded_results

if TYPE_CHECKING:
    from collections.abc import Callable

# A run is "smeared" when at least this fraction of consecutive timestamps are identical.
SMEAR_FRACTION = 0.9
SMEAR_MIN_STEPS = 3


def _result(hits: list[Locator], complete: bool, matched: bool | None = None) -> Detection:
    """`matched` decides a trace-level fact that has no locator of its own."""
    if matched is None:
        return Detection.of(hits, complete)
    status = Status.MATCH if matched else Status.NO_MATCH if complete else Status.UNKNOWN
    return Detection(status, tuple(dict.fromkeys(hits)), complete)


def _meta(step) -> Locator:
    return Locator(step.index, Channel.METADATA)


def timestamp_invalid(trace: Trace) -> Detection:
    recorded = [s for s in trace.steps if s.timestamp_recorded]
    hits = [_meta(s) for s in recorded if s.timestamp is None]
    return _result(hits, complete=bool(recorded))


def timestamp_missing(trace: Trace) -> Detection:
    """Agent steps without a usable timestamp: timing evidence is absent for them."""
    hits = [_meta(s) for s in trace.steps if s.authored and s.timestamp is None]
    return _result(hits, complete=True)


MIN_ORDERED_STEPS = 2  # an order needs two steps


def _timelines(trace: Trace) -> list[list[Step]]:
    # Parallel children and delta branches do not share a step clock.
    timelines: dict[str | None, list[Step]] = {}
    for step in trace.steps:
        if not step.copied:
            timelines.setdefault(step.trajectory_id, []).append(step)
    return list(timelines.values())


def timestamp_regression(trace: Trace) -> Detection:
    """Recorded timestamps that go backwards. Scope: steps that carry a timestamp;
    copied context is excluded because it may legitimately carry older times."""
    hits = []
    complete = True
    for timeline in _timelines(trace):
        if len(timeline) < MIN_ORDERED_STEPS:
            continue
        timed = [(s, s.timestamp) for s in timeline if s.timestamp is not None]
        complete &= len(timed) >= MIN_ORDERED_STEPS
        hits.extend(_meta(b) for (_, earlier), (b, later) in pairwise(timed) if later < earlier)
    return _result(hits, complete)


def timestamp_smearing(trace: Trace) -> Detection:
    """Recorded timestamps that are (almost) all identical, e.g. stamped at export time."""
    hits = []
    complete = True
    for timeline in _timelines(trace):
        if len(timeline) < SMEAR_MIN_STEPS:
            continue
        timed = [s for s in timeline if s.timestamp is not None]
        if len(timed) < SMEAR_MIN_STEPS:
            complete = False
            continue
        same = sum(a.timestamp == b.timestamp for a, b in pairwise(timed))
        if same / (len(timed) - 1) >= SMEAR_FRACTION:
            hits.append(_meta(timed[0]))
    return _result(hits, complete)


def v2_validation(trace: Trace) -> Detection:
    """SDK diagnostics and unfinished recordings; evidence gaps alone are unresolved."""
    info = trace.v2
    if info is None:
        return Detection(Status.NOT_APPLICABLE)
    measure: Measure = (
        ("document_type", info.kind),
        ("trajectories", info.trajectories),
        ("sessions", info.sessions),
        ("error_rules", len(info.errors)),
        ("warning_rules", len(info.warnings)),
        ("gaps", len(trace.projection_gaps)),
    )
    unfinished = "running" in trace.projection_gaps or "unconfirmed_end" in trace.projection_gaps
    if info.errors or info.warnings or unfinished:
        return Detection(Status.MATCH, measure=measure)
    # A valid document can omit action evidence. Keep that coverage gap visible
    # without scoring it as a validation finding.
    if trace.projection_gaps:
        return Detection(Status.UNKNOWN, complete=False, measure=measure)
    return Detection(Status.NO_MATCH, measure=measure)


def step_sequence(trace: Trace) -> Detection:
    """ATIF requires step_id to run 1..n; absent ids cannot be verified (unknown)."""
    if trace.v2:
        # V2 has per-trajectory sequences, possibly starting after an inherited prefix.
        return _result([], True, "non-contiguous-step-id" in trace.v2.errors)
    hits = [_meta(s) for s in trace.steps if s.step_id_recorded and s.step_id != s.index + 1]
    return _result(hits, complete=all(s.step_id_recorded for s in trace.steps))


def orphan_observation(trace: Trace) -> Detection:
    """An observation's source_call_id must name a tool call in the same step."""
    hits = []
    for step in trace.steps:
        ids = {call.id for call in step.calls}
        for j, observation in enumerate(step.observations):
            if observation.source_call_id is not None and observation.source_call_id not in ids:
                hits.append(Locator(step.index, Channel.OBSERVATION, observation=j))
    return _result(hits, complete=True)


def observation_pairing_reconstructed(trace: Trace) -> Detection:
    """Warning: result links were inferred by position or a unique recorded remainder."""
    return _result(
        [
            Locator(step.index, Channel.METADATA, observation=j)
            for step in trace.steps
            for j, observation in enumerate(step.observations)
            if observation.pairing_reconstructed
        ],
        complete=True,
    )


def observation_pairing_unresolved(trace: Trace) -> Detection:
    """Results without a safe positional or unique-remainder association: checks
    that depend on which call produced them are unresolved there, never cleared."""
    return _result(
        [
            Locator(step.index, Channel.METADATA, observation=j)
            for step in trace.steps
            for j, observation in enumerate(step.observations)
            if observation.pairing_unresolved
        ],
        complete=True,
    )


def call_id_reused(trace: Trace) -> Detection:
    """A tool_call_id already used by an earlier (non-copied) step: an exporter defect.
    Harmless for linking (observations link within their step), but IDs aren't unique."""
    seen: set[tuple[str | None, str]] = set()
    hits = []
    for step in trace.steps:
        if step.copied:
            continue
        ids = {(step.trajectory_id, call.id) for call in step.calls if call.id}
        if ids & seen:
            hits.append(_meta(step))
        seen |= ids
    return _result(hits, complete=True)


def agent_only_fields(trace: Trace) -> Detection:
    """System/user steps carrying tool calls, reasoning or metrics (ATIF forbids this)."""
    return _result([_meta(s) for s in trace.steps if s.agent_only_fields], complete=True)


def tool_token_telemetry(trace: Trace) -> Detection:
    """Reported zero tool-use tokens despite recorded tool calls (an exporter defect).

    Scope is *reported* telemetry: an agent that reports nothing is not implausible.
    """
    matched = trace.tool_use_tokens == 0 and trace.tool_calls > 0
    return _result([], complete=True, matched=matched)


def history_compacted(trace: Trace) -> Detection:
    """A harness notice that earlier history was compacted into a summary: steps before
    it are not recorded, so the trace is scanned as partial."""
    hits = [Locator(i, Channel.MESSAGE) for i in trace.compacted]
    return _result(hits, complete=True)


def tool_results_not_recorded(trace: Trace) -> Detection:
    """Tool results are bare status words: the trace is scanned as partial."""
    return _result([], complete=True, matched=trace.results_unrecorded)


def actions_not_recorded(trace: Trace) -> Detection:
    """The agent claims work but no tool calls were recorded: scanned as partial."""
    return _result([], complete=True, matched=trace.actions_unrecorded)


WEB_INPUT = {"web_search": Channel.QUERY, "web_fetch": Channel.URL}


def web_results_not_recorded(trace: Trace) -> Detection:
    """Missing/unusable outcomes, located at each recorded call (not a missing body).

    Explicit retrieval errors and input gaps keep their existing classification.
    A metadata locator avoids pretending that absent arguments/results were recorded.
    """
    hits = [
        Locator(step.index, Channel.METADATA, call=call.index)
        for step, call in trace.agent_calls()
        if call.tool in WEB_INPUT and not web_outcomes_recorded(step, call)
    ]
    return _result(hits, complete=True)


def web_input_unresolved(trace: Trace) -> Detection:
    """A query/target is absent, dynamic, or has unresolved reference provenance."""
    hits = [
        _meta(step)
        for step, call in trace.agent_calls()
        if call.tool in WEB_INPUT and not web_input(call).source_known
    ]
    return _result(hits, complete=True)


def agent_steps_missing(trace: Trace) -> Detection:
    """The trajectory has no agent steps: nothing the agent did (or didn't do) was recorded,
    so no behaviour check can be answered."""
    return _result([], complete=True, matched=trace.agent_steps == 0)


def redacted_values(trace: Trace) -> Detection:
    """The file carried bare `[REDACTED]` values (invalid JSON, read as unknown): a
    publisher redaction defect, e.g. token counts in TB4 trajectories on the Harbor Hub."""
    return _result([], complete=True, matched=trace.redacted_values > 0)


def final_calls_unanswered(trace: Trace) -> Detection:
    """Tool calls in the last step with no recorded result: the run stopped after issuing
    them (a timeout, a killed agent process or a lost connection), so what they did or
    returned isn't in the trace. Seen in a fast-agent DeepSWE trial whose agent process
    was SIGKILLed while six commands were in flight. Checks reading those results are
    already unknown there (`run_ended`); this makes the cut-off itself visible.

    Results the loader couldn't pair leave the step unknown, never cleared."""
    if not trace.steps or not (last := trace.steps[-1]).authored or not last.calls:
        return _result([], complete=True)
    if any(o.pairing_unresolved for o in last.observations):
        gap = Unread("result_not_recorded", _meta(last))
        return Detection(Status.UNKNOWN, complete=False, unread=(gap,))
    ended = [u.at for u in unrecorded_results(trace) if u.reason == "run_ended" and u.at]
    return _result(ended, complete=True)


def trace_head_missing(trace: Trace) -> Detection:
    """No prompt before the first agent step: the start wasn't exported (partial)."""
    return _result([], complete=True, matched=trace.head_missing)


# Subagent launchers whose work happens in another context.
SUBAGENT_TOOLS = frozenset(
    {
        "Agent",
        "Task",
        "explore",
        "invoke_subagent",
        "run_subagent",
        "schedule_subagent",
        "spawn_agent",
        "subagent",
    }
)
SUBAGENT_STUB = re.compile(r"^\s*(?:success|ok|done|launched|async agent launched\b.*)?\s*$", re.I)
# Antigravity CLI's launch receipt: the subagent's id and the path of its own transcript
# (not exported); only its closing report reaches this trace, as a later message.
SUBAGENT_RECEIPT = re.compile(r"^Created the following subagent:\s*\{", re.M)


def _subagent_stub(text: str) -> bool:
    return bool(SUBAGENT_STUB.match(text) or SUBAGENT_RECEIPT.search(text))


def subagent_unrecorded(trace: Trace) -> Detection:
    """A subagent was launched but its result is only a status stub: its tool calls (and
    anything it fetched) aren't in this trace (ACE `explore`, async Claude Code agents)."""
    hits = []
    for step, call in trace.agent_calls():
        if call.name not in SUBAGENT_TOOLS:
            continue
        if all(_subagent_stub(o.content.text) for _, o in step.results_for(call)):
            hits.append(Locator(step.index, Channel.MESSAGE))
    return _result(hits, complete=True)


NO_USAGE = (Unread("usage_not_recorded"),)


def step_count_mismatch(trace: Trace) -> Detection:
    """Recording-review signal, not a malformed-ATIF verdict.

    Notes may document a schema-permitted scope difference, or be unrelated.
    Presence cannot clear a mismatch; never interpret their free prose.
    """
    if trace.v2 and "step-count-mismatch" in (*trace.v2.errors, *trace.v2.warnings):
        return Detection(Status.MATCH)
    declared = trace.total_steps
    recorded = len(trace.steps)
    measure: Measure = (("declared_steps", declared), ("recorded_steps", recorded))
    reason = None
    if declared is None:
        reason = "step_count_not_recorded"
    elif declared != recorded and trace.has_notes:
        reason = "step_count_scope_documented"
    if reason is not None:
        return Detection(Status.UNKNOWN, complete=False, unread=(Unread(reason),), measure=measure)
    return replace(_result([], complete=True, matched=declared != recorded), measure=measure)


def cached_tokens_exceed_prompt(trace: Trace) -> Detection:
    """Final cached input cannot exceed the same scope's inclusive prompt total.

    This flags incompatible accounting, not a provider billing error or a repair.
    Do not compare step sums: missing token kinds can give them different scopes.
    """
    usage = trace.usage
    prompt = usage.prompt_tokens if usage else None
    cached = usage.cached_tokens if usage else None
    measure: Measure = (("prompt_tokens", prompt), ("cached_tokens", cached))
    if prompt is None or cached is None:
        return Detection(Status.UNKNOWN, complete=False, unread=NO_USAGE, measure=measure)
    return replace(_result([], complete=True, matched=cached > prompt), measure=measure)


def reasoning_tokens_exceed_completion(trace: Trace) -> Detection:
    """Final reasoning tokens cannot exceed the completion total that contains them.

    When they do, the completion total is visible output only (Harbor grok-build before
    harbor-framework/harbor#3805): output totals and any cost derived from them omit the
    reasoning. Flags the accounting, never repairs it. Step sums are not substituted.
    """
    usage = trace.usage
    completion = usage.completion_tokens if usage else None
    reasoning = usage.reasoning_tokens if usage else None
    measure: Measure = (("completion_tokens", completion), ("reasoning_tokens", reasoning))
    if completion is None or reasoning is None:
        return Detection(Status.UNKNOWN, complete=False, unread=NO_USAGE, measure=measure)
    found = _result([], complete=True, matched=reasoning > completion)
    return replace(found, measure=measure)


def cost_missing(trace: Trace) -> Detection:
    """Positive final token counts without ATIF cost; other records may carry cost."""
    usage = trace.usage
    # A fully metered journal has the same cost evidence after replay as the
    # published file. Don't use derived totals for independent rollup checks.
    if (meter := trace.v2_usage) and not trace.v2_usage_incomplete and meter.basis == "steps":
        usage = meter.usage
    if usage is None:
        return Detection(Status.UNKNOWN, complete=False, unread=NO_USAGE)
    tokens = (usage.prompt_tokens or 0) + (usage.completion_tokens or 0)
    measure = (
        ("prompt_tokens", usage.prompt_tokens),
        ("completion_tokens", usage.completion_tokens),
        ("cost_usd", usage.cost_usd),
    )
    found = _result([], complete=True, matched=usage.cost_usd is None and tokens > 0)
    return replace(found, measure=measure)


# No single model call consumes more prompt tokens than this; more per recorded call means
# the totals include activity the recorded steps don't show (e.g. compacted history).
TOKENS_PER_CALL = 2_000_000


def tokens_exceed_recorded_calls(trace: Trace) -> Detection:
    usage = trace.usage
    if usage is None or usage.prompt_tokens is None:
        return Detection(Status.UNKNOWN, complete=False, unread=NO_USAGE)
    calls = trace.llm_calls or trace.agent_steps
    measure: Measure = (
        ("prompt_tokens", usage.prompt_tokens),
        ("llm_calls", calls or 0),
        ("limit_per_call", TOKENS_PER_CALL),
    )
    if not calls:
        return Detection(
            Status.UNKNOWN,
            complete=False,
            unread=(Unread("no_model_calls_recorded"),),
            measure=measure,
        )
    per_call = usage.prompt_tokens / calls
    found = _result([], complete=True, matched=per_call > TOKENS_PER_CALL)
    return replace(found, measure=(*measure, ("per_call", round(per_call, 1))))


def _last_call_measure(trace: Trace) -> Measure:
    usage, last, steps = trace.usage, trace.last_step_usage, trace.step_usage
    return tuple(
        (name, value)
        for name, value in (
            ("prompt_tokens", usage.prompt_tokens if usage else None),
            ("completion_tokens", usage.completion_tokens if usage else None),
            ("cached_tokens", usage.cached_tokens if usage else None),
            ("step_prompt_tokens", steps.prompt_tokens if steps else None),
            ("step_completion_tokens", steps.completion_tokens if steps else None),
            ("step_cached_tokens", steps.cached_tokens if steps else None),
            ("last_prompt_tokens", last.prompt_tokens if last else None),
            ("last_completion_tokens", last.completion_tokens if last else None),
            ("metered_steps", trace.metered_steps),
        )
        if value is not None
    )


def totals_are_last_call(trace: Trace) -> Detection:
    """final_metrics totals equal the last metered call's own prompt and completion
    tokens, while the metered steps sum to more: the harness wrote one call's usage as
    the run's totals (seen when a run is cut off), so every total-based token and cost
    figure undercounts. Step metrics that only ever rise could be running totals, where
    totals = last step is right: unknown, not a match."""
    usage = trace.usage
    if usage is None or usage.prompt_tokens is None or usage.completion_tokens is None:
        return Detection(Status.UNKNOWN, complete=False, unread=NO_USAGE)
    measure = _last_call_measure(trace)
    if trace.totals_match_last_call and trace.step_usage_rising:
        return Detection(
            Status.UNKNOWN,
            complete=False,
            unread=(Unread("step_metrics_may_be_cumulative"),),
            measure=measure,
        )
    found = _result([], complete=True, matched=trace.totals_match_last_call)
    return replace(found, measure=measure)


# Output text vs output tokens. Tokenizers encode ~2-4.5 characters of English/code per
# token. Calibrated on ~6k leaderboard traces (13 agent/model pairs), where the
# answer-only ratio ran p1 >= 1.48 and p99 <= 4.4 (before full tool-payload counting).
# Reasoning text is never compared with tokens. Without a reasoning-token split,
# visible text / total completion tokens only supports the upper-bound check.
MIN_CHARS_PER_TOKEN = 1.0
MAX_CHARS_PER_TOKEN = 8.0
# Fewer answer tokens than this can't support the lower bound: each tool call's fixed
# framing (name, JSON, special tokens) outweighs a few dozen characters of arguments.
# Regression: 5 fast-agent DeepSeek V4.1 Flash traces that reasoned for 131k tokens and
# answered with one or two calls (32-347 characters for 45-438 tokens) read 0.71-0.81.
# Overhead only lowers the ratio, so the upper bound still judges small samples, and a
# small sample at or above the lower bound clears it. The run-level spread leaves out
# the same small traces (`output.brief.MIN_RATIO_TOKENS`).
MIN_LOW_SIDE_TOKENS = 1000


def _low_side_gap(ratio: OutputRatio) -> str | None:
    """Why the lower bound can't be checked: opaque reasoning tokens in the denominator,
    or a ratio under it from too few answer tokens for call framing not to dominate.
    Framing only lowers the ratio, so a small sample that clears the bound clears it.
    None when it can be checked."""
    if not ratio.low_verifiable:
        return "reasoning_tokens_not_split"
    # Some text is needed for framing to explain it: tokens with none recorded at all
    # stay a recording candidate however few there are.
    small = ratio.tokens < MIN_LOW_SIDE_TOKENS and 0 < ratio.value < MIN_CHARS_PER_TOKEN
    return "sample_too_small" if small else None


def output_token_ratio(trace: Trace) -> Detection:
    """Recorded agent text doesn't fit the reported completion tokens (an ATIF inspection
    issue: tokens under/over-reported, or text added/dropped after the fact)."""
    ratio = output_ratio(trace)
    if ratio is None:
        return Detection(Status.UNKNOWN, complete=False, unread=NO_USAGE)
    measure: Measure = (
        ("visible_chars", ratio.chars),
        ("output_tokens", ratio.tokens),
        ("chars_per_token", round(ratio.value, 2)),
        ("min", MIN_CHARS_PER_TOKEN),
        ("max", MAX_CHARS_PER_TOKEN),
        ("basis", "answer_only" if ratio.answer_only else "includes_reasoning"),
    )
    if ratio.value > MAX_CHARS_PER_TOKEN:
        return replace(_result([], complete=True, matched=True), measure=measure)
    if (gap := _low_side_gap(ratio)) is not None:  # upper bound passed; lower can't be
        if gap == "sample_too_small":
            measure = (*measure, ("min_tokens", MIN_LOW_SIDE_TOKENS))
        return Detection(Status.UNKNOWN, complete=False, unread=(Unread(gap),), measure=measure)
    # A plausible metered subset cannot clear attempts whose usage is unknown, except
    # provider attempts the harness recorded as failed and retried (fast-agent retry/v1):
    # their tokens are never in the metered count, so they can't make text look
    # under-tokenised, and any of their output that reached the trace only adds
    # characters, which the upper bound above already judges.
    retried = min(trace.calls_without_usage, trace.stream_retry_attempts)
    unexplained = trace.calls_without_usage - retried
    complete = not unexplained and (bool(retried) or trace.usage_calls_complete is not False)
    found = _result([], complete=complete, matched=ratio.value < MIN_CHARS_PER_TOKEN)
    unread = () if found.complete else (Unread("calls_without_usage"),)
    measure = (
        *measure,
        ("calls_without_usage", trace.calls_without_usage),
        ("failed_retry_attempts", trace.stream_retry_attempts),
    )
    return replace(found, measure=measure, unread=unread)


def incomplete_tool_generation(trace: Trace) -> Detection:
    """A ratio anomaly plus an explicitly incomplete call with a linked error.

    This supports failed generation, not runaway causation or an unrecorded bill.
    A later repair in the same step cannot erase the original linked failure.
    """
    if output_token_ratio(trace).status is not Status.MATCH:
        return _result([], complete=True)
    hits = [
        Locator(step.index, Channel.METADATA, call=call.index)
        for step, call in trace.agent_calls()
        if call.status == "incomplete"
        and any(
            web_result_state(o.content) is WebResultState.ERROR
            or recorded_script_failure(o.content)
            for _, o in step.results_for(call)
        )
    ]
    return _result(hits, complete=True)


@dataclass(frozen=True)
class TraceCheck:
    spec: CheckSpec
    check: Callable[[Trace], Detection] = field(repr=False)

    def evaluate(self, trace: Trace, context: Context) -> Detection:
        return self.check(trace)


def integrity_detectors() -> list[Detector]:
    return [
        TraceCheck(
            CheckSpec(
                "integrity.v2_validation",
                Severity.LOW,
                version="2",
                title="ATIF v2 SDK diagnostics or unfinished recording",
            ),
            v2_validation,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.step_count_mismatch",
                Severity.LOW,
                title="Declared step count differs from recorded steps",
            ),
            step_count_mismatch,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.incomplete_tool_generation",
                Severity.INFO,
                title="Incomplete tool generation failed",
            ),
            incomplete_tool_generation,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.timestamp_invalid",
                Severity.LOW,
                title="Timestamp not in ISO 8601 format",
            ),
            timestamp_invalid,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.timestamp_missing", Severity.INFO, title="Agent steps without timestamps"
            ),
            timestamp_missing,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.timestamp_regression",
                Severity.LOW,
                title="Timestamp earlier than the one before",
            ),
            timestamp_regression,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.timestamp_smearing",
                Severity.LOW,
                title="Nearly all timestamps identical",
            ),
            timestamp_smearing,
        ),
        TraceCheck(
            CheckSpec("integrity.step_sequence", Severity.INFO, title="Step IDs out of sequence"),
            step_sequence,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.orphan_observation",
                Severity.LOW,
                title="Tool result names a call not in its step",
            ),
            orphan_observation,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.observation_pairing_reconstructed",
                Severity.LOW,
                title="Tool result links inferred",
            ),
            observation_pairing_reconstructed,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.observation_pairing_unresolved",
                Severity.LOW,
                title="Tool results not paired to their calls",
            ),
            observation_pairing_unresolved,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.agent_only_fields",
                Severity.LOW,
                title="System or user step has agent-only fields",
            ),
            agent_only_fields,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.call_id_reused",
                Severity.INFO,
                title="Tool call ID reused by a later step",
            ),
            call_id_reused,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.tool_token_telemetry",
                Severity.INFO,
                title="Zero tool tokens reported despite tool calls",
            ),
            tool_token_telemetry,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.history_compacted",
                Severity.MEDIUM,
                "2",
                title="History compacted into a summary",
            ),
            history_compacted,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.tool_results_not_recorded",
                Severity.MEDIUM,
                title="Tool results recorded as status words only",
            ),
            tool_results_not_recorded,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.actions_not_recorded",
                Severity.MEDIUM,
                title="Work claimed with no tool calls recorded",
            ),
            actions_not_recorded,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.trace_head_missing",
                Severity.INFO,
                title="Trace starts without the prompt",
            ),
            trace_head_missing,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.final_calls_unanswered",
                Severity.INFO,
                title="Trace ends on tool calls with no recorded result",
            ),
            final_calls_unanswered,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.subagent_unrecorded",
                Severity.LOW,
                "2",
                title="Subagent activity not recorded",
            ),
            subagent_unrecorded,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.web_results_not_recorded",
                Severity.LOW,
                version="3",
                title="Web search or fetch result not recorded",
            ),
            web_results_not_recorded,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.web_input_unresolved",
                Severity.LOW,
                title="Web input or reference provenance unresolved",
            ),
            web_input_unresolved,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.redacted_values",
                Severity.LOW,
                title="Redacted placeholder values in the file",
            ),
            redacted_values,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.agent_steps_missing", Severity.LOW, title="No agent steps recorded"
            ),
            agent_steps_missing,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.cached_tokens_exceed_prompt",
                Severity.LOW,
                version="1",
                title="Cached tokens exceed inclusive prompt total",
            ),
            cached_tokens_exceed_prompt,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.reasoning_tokens_exceed_completion",
                Severity.MEDIUM,
                version="1",
                title="Reasoning tokens exceed completion total",
            ),
            reasoning_tokens_exceed_completion,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.cost_missing", Severity.LOW, title="Token totals without an ATIF cost"
            ),
            cost_missing,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.tokens_exceed_recorded_calls",
                Severity.LOW,
                title="Token totals exceed the recorded calls",
            ),
            tokens_exceed_recorded_calls,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.totals_are_last_call",
                Severity.LOW,
                title="Token totals cover only the last model call",
            ),
            totals_are_last_call,
        ),
        TraceCheck(
            CheckSpec(
                "integrity.output_token_ratio",
                Severity.LOW,
                version="6",
                title="Agent text doesn't fit reported output tokens",
            ),
            output_token_ratio,
        ),
    ]
