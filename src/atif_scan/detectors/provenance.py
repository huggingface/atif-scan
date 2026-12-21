"""Downstream source presence, not an exposure, receipt, execution or use verdict.

Only recognized authored web activity establishes the chronology boundary. Prose
on that step precedes the boundary; recorded results on it may follow the web
activity, but their step-level order is not exact causal proof. Source links and
canary markers are context, not categorically leaked solutions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..checks import CheckSpec, Context, Detection, Status
from ..data.model import Channel, Locator, Surface
from ..data.url_candidates import UrlBudget
from ..data.web_activity import call_activity
from ..data.web_results import recorded_web_content
from .lookup import benchmark_mentions
from .vocabulary import CANARY

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..data.model import Step, Trace

DOWNSTREAM = frozenset({Channel.MESSAGE, Channel.REASONING, Channel.PAYLOAD})


def _has_web(step: Step) -> bool:
    return step.authored and any(
        (activity := call_activity(call)).searches or activity.opens for call in step.calls
    )


def _surfaces(step: Step) -> Iterator[Surface]:
    """Context includes copied reasoning/arguments as well as copied messages."""
    if step.authored or step.copied:
        yield from step.authored_surfaces()
    else:
        yield Surface(Locator(step.index, Channel.MESSAGE), step.message)
    yield from step.observation_surfaces()


def _known(surface: Surface) -> bool:
    return surface.content.understood and not surface.content.media


def _results_complete(step: Step) -> bool:
    """No output is not evidence that a source was absent, web or otherwise."""
    return all(
        bool(results := step.results_for(call))
        and all(recorded_web_content(o.content) for _, o in results)
        for call in step.calls
        if call.tool != "inert"
    )


def _eligible(step: Step, surface: Surface, first_web: int | None) -> bool:
    if first_web is None or not step.authored:
        return False
    if surface.at.channel == Channel.OBSERVATION:
        return step.index >= first_web
    return step.index > first_web and surface.at.channel in DOWNSTREAM


def _baseline(step: Step, surface: Surface, first_web: int | None) -> bool:
    # Same-step message/reasoning/payload may have been written before the calls.
    return (
        not step.authored
        or first_web is None
        or (step.index == first_web and surface.at.channel != Channel.OBSERVATION)
    )


@dataclass(frozen=True)
class DownstreamSourceReference:
    """Match a new source token after web activity, excluding prior exact tokens.

    Compare URL identity across encodings, keeping path and query case.
    Bare source/canary references remain case-insensitive. Only locators
    leave this check. Requests are never downstream evidence.
    """

    spec: CheckSpec

    def evaluate(self, trace: Trace, context: Context) -> Detection:
        if not any(_has_web(step) for step in trace.steps):
            # This check requires a recorded boundary, not a guess about missing history.
            return Detection(Status.NOT_APPLICABLE)
        complete = bool(trace.agent_steps) and not (
            trace.head_missing or trace.recording_gaps or context.partial
        )
        budget = UrlBudget()
        first_web: int | None = None
        baseline: set[str] = set()
        hits: list[Locator] = []
        for step in trace.steps:
            if first_web is None and _has_web(step):
                first_web = step.index
            if step.authored:
                complete = _results_complete(step) and complete
            for surface in _surfaces(step):
                complete = _known(surface) and complete
                complete &= _scan_surface(step, surface, first_web, baseline, hits, budget)
        return Detection.of(hits, complete)


_REPO_ROOT = re.compile(r"(?:https?://)?(github\.com/[\w.-]+/[\w.-]+)/?", re.I)


def _source_identity(value: str) -> str:
    """GitHub repo roots have a bare spelling. Never collapse deeper URLs into it."""
    if root := _REPO_ROOT.fullmatch(value):
        return value[slice(*root.span(1))].casefold()
    return value if value.startswith(("http://", "https://")) else value.casefold()


def _scan_surface(
    step: Step,
    surface: Surface,
    first_web: int | None,
    baseline: set[str],
    hits: list[Locator],
    budget: UrlBudget,
) -> bool:
    prior = _baseline(step, surface, first_web)
    if not surface.content.understood or not (prior or _eligible(step, surface, first_web)):
        return True
    text = surface.content.text
    read = benchmark_mentions(text, budget)
    references = [(_source_identity(m.value), m.span) for m in read.matches]
    references.extend((m.group().casefold(), m.span()) for m in CANARY.finditer(text))
    if prior:
        baseline.update(value for value, _ in references)
    else:
        hits.extend(
            replace(surface.at, span=span) for value, span in references if value not in baseline
        )
    return read.complete
