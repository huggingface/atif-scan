"""Web opens that name only a reference, read from their results.

Codex's web tool opens a page by a reference to an earlier result (`{"open": [{"ref_id":
"turn0search3"}]}`), so the call records no URL: its URL field is unreadable by design.
The opened page's URL is in the open's own result, whose header names it (`Title (URL)`,
then citation metadata naming the open). Reference IDs aren't resolved through earlier
search results: exports can omit those or reuse IDs across compactions (see
`data.web_inputs`). An open whose result names no page (an error, nothing recorded) stays
unresolved: what it opened is unknown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..data.model import Channel, Locator
from ..data.url_candidates import UrlBudget, extract_urls
from ..data.web_inputs import web_input
from ..data.web_results import recorded_text, recorded_web_content

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..data.model import Step, ToolCall, Trace

# A Codex `open` result's header: `Title (URL)` then citation metadata naming the open.
# A program that prints `JSON.stringify(r)` leaves the line break escaped (`\\n`).
OPENED_PAGE = re.compile(
    r"\(([^()\s]{1,8192})\)[ \t\r]*(?:\n|\\n)\ue200cite\ue202turn\d+view\d+\ue201"
    r"[^\n]{0,200}?Source:\s*open\(",
)


def by_reference(call: ToolCall) -> bool:
    """A fetch that names only a reference (`turn0search8`), not a URL."""
    return call.tool == "web_fetch" and not web_input(call).source_known


@dataclass(frozen=True)
class Opened:
    url: str = field(repr=False)
    at: Locator  # the URL in the result (the whole result when it can't be placed)


def opened(step: Step, call: ToolCall) -> Iterator[Opened]:
    """The pages an open's results name, read from the unwrapped result (Codex records a
    Python repr of text blocks)."""
    budget = UrlBudget()
    for j, obs in step.results_for(call):
        raw = obs.content.text
        text = recorded_text(obs.content)
        offset = raw.find(text)
        for m in OPENED_PAGE.finditer(text):
            token = m[1]
            parsed = extract_urls(token, budget)
            if not parsed.candidates:
                continue
            outer = parsed.candidates[0]
            if outer.embedded or outer.span != (0, len(token)):
                continue
            span = _original_span(raw, offset, m)
            yield Opened(
                outer.url, Locator(step.index, Channel.OBSERVATION, observation=j, span=span)
            )


def _original_span(raw: str, offset: int, match: re.Match[str]) -> tuple[int, int] | None:
    """Do not cite an earlier occurrence of the URL instead of the header."""
    if offset >= 0:
        return offset + match.start(1), offset + match.end(1)
    token = match[1]
    start = raw.find(token)
    if start >= 0 and start == raw.rfind(token):
        return start, start + len(token)
    return None


def unresolved(step: Step, call: ToolCall) -> bool:
    """An open by reference whose result names no page (an error, nothing recorded)."""
    if not by_reference(call):
        return False
    results = step.results_for(call)
    return not results or not all(recorded_web_content(o.content) for _, o in results)


def reference_opens(trace: Trace) -> Iterator[tuple[Step, ToolCall]]:
    """Every open by reference in the agent's calls."""
    for step, call in trace.agent_calls():
        if by_reference(call):
            yield step, call
