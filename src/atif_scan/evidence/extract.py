"""`atif-inspect`: read specific parts of one ATIF trajectory without writing JSON parsers.

    atif-inspect TRACE                      outline: one line per step (no trace text)
    atif-inspect TRACE --step 12            that step in full (message, reasoning, calls, results)
    atif-inspect TRACE --around 12 -w 2     steps 10..14
    atif-inspect TRACE --steps 5-9 --part reasoning,calls
    atif-inspect TRACE --grep 'solve\\.sh'   steps and parts matching, with windows
    atif-inspect TRACE --step 12 --json     the same as JSON

TRACE is a trajectory file or a trial folder holding `trajectory.json` (or
`agent/trajectory.json`). Step numbers are ATIF `step_id`s, as in atif-scan reports and
question prompts. Output other than the outline is trace text: credential shapes and
secret values are masked (best effort), but treat it like the trace itself. Nothing in the
trace is ever run or fetched.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ..data.loader import TraceError
from ..data.model import Channel, Content, Observation, Step, Trace
from ..data.trace_paths import resolve_trace
from ..reader import load_trace
from .cite import mask, trace_secrets
from .inspection_metadata import call_receipts, safe_label, trajectory_number, v2_header, v2_summary
from .navigation import LEGEND, TAGS, all_tags, ranges, tag_index

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence, Set

    from ..data.jsonval import Doc
    from ..data.model import ToolCall

PARTS = ("message", "reasoning", "calls", "results")
SegmentPart = Literal["message", "reasoning", "call", "call_info", "result"]
SegmentLocator = tuple[SegmentPart, int, int]
MAX_SEGMENT_CHARS = 6000


def _pairing_provenance(observation: Observation) -> Doc:
    """Inspection-only allowlist; never serialize the observation itself."""
    return {
        "source_call_index": observation.source_call_index,
        "pairing_method": observation.pairing_method,
        **({"pairing_reconstructed": True} if observation.pairing_reconstructed else {}),
        **({"pairing_unresolved": True} if observation.pairing_unresolved else {}),
    }


def _pairing_warning(result: Doc) -> str:
    if result.get("pairing_unresolved"):
        return " [WARNING: pairing unresolved]"
    if not result.get("pairing_reconstructed"):
        return ""
    method = result.get("pairing_method")
    if method == "unique_remainder":
        return " [WARNING: pairing reconstructed by unique remainder]"
    return " [WARNING: positional pairing reconstructed]"


def _segment_content(step: Step, part: SegmentPart, index: int, field: int) -> tuple[Content, Doc]:
    if part in ("message", "reasoning"):
        if index or field:
            raise ValueError("message/reasoning require index=0 and field=0")
        return (step.message if part == "message" else step.reasoning), {}
    if part == "result":
        if field:
            raise ValueError("result requires field=0")
        if index >= len(step.observations):
            raise ValueError("no such observation index")
        observation = step.observations[index]
        return observation.content, _pairing_provenance(observation)
    if part == "call_info":
        return _call_metadata(step, index, field)
    return _call_segment_content(step, index, field)


def _call_metadata(step: Step, index: int, field: int) -> tuple[Content, Doc]:
    """Counts-only call anchor, including calls with no inspectable argument fields."""
    if field or index >= len(step.calls):
        raise ValueError("invalid call metadata index")
    call = step.calls[index]
    inspectable = sum(bool(c.understood or c.text or c.media) for _, c in call.fields)
    text = (
        f"Recorded tool call {index}.\n"
        f"Inspectable argument fields: {inspectable}.\n"
        f"Linked recorded results: {len(step.results_for(call))}.\n"
        "Call metadata only; missing arguments or results have not been recovered."
    )
    return Content(text), {"metadata_only": True}


def _call_segment_content(step: Step, index: int, field: int) -> tuple[Content, Doc]:
    if index >= len(step.calls):
        raise ValueError("no such call index")
    call = step.calls[index]
    if field >= len(call.fields):
        raise ValueError("no such call field index")
    channel, content = call.fields[field]
    if step.exact_results and channel == Channel.METADATA:
        raise ValueError("no inspectable call field at that index")
    return content, {"channel": channel.value}


def _segment_status(content: Content, part: str) -> str:
    if content.media:
        return "media_partial" if content.text else "media"
    if not content.understood:
        return "unreadable_partial" if content.text else "unreadable"
    if content.text:
        return "text"
    # The parsed model does not retain presence bits for message/reasoning.
    return "empty_or_absent" if part in ("message", "reasoning") else "empty"


def read_segment(
    trace: Trace,
    step_number: int,
    part: SegmentPart,
    index: int = 0,
    field: int = 0,
    offset: int = 0,
    limit: int = 3000,
    known: frozenset[str] | None = None,
) -> Doc:
    """Private inspection of ONE field, masked before slicing.

    Indices are zero-based (call fields use ToolCall.fields order). Offsets and
    total_length count masked characters, not raw characters. No raw metadata,
    tool arguments, paths or sibling fields are returned. Empty message/reasoning
    cannot be distinguished from absence in the parsed model.
    """
    if part not in ("message", "reasoning", "call", "call_info", "result"):
        raise ValueError("invalid part")
    if any(type(n) is not int or n < 0 for n in (index, field, offset)):
        raise ValueError("indices and offset must be non-negative integers")
    if type(limit) is not int or not 1 <= limit <= MAX_SEGMENT_CHARS:
        raise ValueError(f"limit must be 1-{MAX_SEGMENT_CHARS}")
    if type(step_number) is not int or step_number not in trace.step_numbers:
        raise ValueError("no such step number")
    step = trace.steps[trace.step_numbers.index(step_number)]
    content, provenance = _segment_content(step, part, index, field)
    if trace.v2 is not None and part == "call_info":
        provenance.update(call_receipts(step, step.calls[index]))
    masked = mask(content.text, trace_secrets(trace) if known is None else known)
    if offset > len(masked):
        raise ValueError("offset exceeds masked field length")
    end = min(offset + limit, len(masked))
    return {
        "step": step_number,
        "part": part,
        "index": index,
        "field": field,
        "status": _segment_status(content, part),
        "media": content.media,
        "understood": content.understood,
        "offset": offset,
        "end_offset": end,
        "limit": limit,
        "max_limit": MAX_SEGMENT_CHARS,
        "total_length": len(masked),
        "next_offset": end if end < len(masked) else None,
        "truncated": end < len(masked),
        "text": masked[offset:end],
        **provenance,
    }


def _cut(text: str, limit: int) -> str:
    if limit and len(text) > limit:
        return text[:limit] + f"… [{len(text) - limit} more chars; raise --max-chars]"
    return text


def outline(
    trace: Trace,
    span: tuple[int | None, int | None] = (None, None),
    nav: Sequence[Sequence[str]] | None = None,
    known: frozenset[str] | None = None,
) -> list[str]:
    """One line per step (step numbers `span[0]`..`span[1]`, inclusive): number, source,
    tool names, text sizes, flags and navigation tags (`nav`, by step index; computed
    when not given). No trace text."""
    nav = all_tags(trace) if nav is None else nav
    known = trace_secrets(trace) if known is None else known
    lines = []
    numbers = trace.step_numbers
    for step in in_span(trace, span):
        sid = numbers[step.index]
        tools = safe_label(",".join(c.name for c in step.calls), known, 60)
        flags = _flags(trace, step)
        marks = " ".join(f"#{t}" for t in nav[step.index])
        lines.append(
            f"{sid:>5} {step.source:<6} {tools[:60]:<60} {' · '.join(_sizes(step))}"
            + (f"  [{', '.join(flags)}]" if flags else "")
            + (f"  {marks}" if marks else "")
        )
    return lines


def tag_summary(trace: Trace, nav: Sequence[Sequence[str]] | None = None) -> list[str]:
    """Where each navigation tag occurs across the whole trace, with the legend."""
    index = tag_index(trace, all_tags(trace) if nav is None else nav)
    if not index:
        return [f"tags: none ({LEGEND})"]
    return [f"tags ({LEGEND}):"] + [
        f"  #{tag} ({TAGS[tag]}): steps {ranges(steps)}" for tag, steps in index.items()
    ]


def in_span(trace: Trace, span: tuple[int | None, int | None]) -> list[Step]:
    """The steps whose ATIF step numbers lie in `span` (inclusive; None is open)."""
    first, last = span
    numbers = trace.step_numbers
    return [
        step
        for step in trace.steps
        if (first is None or numbers[step.index] >= first)
        and (last is None or numbers[step.index] <= last)
    ]


def _sizes(step: Step) -> list[str]:
    sizes = [
        f"{name} {len(text)}"
        for name, text in (("msg", step.message.text), ("reasoning", step.reasoning.text))
        if text
    ]
    if step.observations:
        total = sum(len(o.content.text) for o in step.observations)
        sizes.append(f"results {len(step.observations)}×/{total}")
    return sizes


def _flags(trace: Trace, step: Step) -> list[str]:
    flags = {
        "COMPACTION-SUMMARY": step.index in trace.compacted,
        "media": any(o.content.media for o in step.observations) or step.message.media,
        "copied": step.copied,
        "PAIRING-RECONSTRUCTED": any(o.pairing_reconstructed for o in step.observations),
    }
    return [flag for flag, on in flags.items() if on]


def step_record(
    trace: Trace, index: int, parts: Set[str], limit: int, known: frozenset[str]
) -> Doc:
    step = trace.steps[index]
    out: Doc = {"step": trace.step_numbers[index], "source": step.source}
    v2 = trace.v2 is not None
    if v2:
        out["trajectory"] = trajectory_number(trace, step)
    out.update(_message_fields(step, parts, limit, known, v2=v2))
    if "calls" in parts and step.calls:
        out["calls"] = [_call_record(step, call, limit, known, v2=v2) for call in step.calls]
    if "results" in parts and step.observations:
        out["results"] = [
            _result_record(o, index, limit, known, v2=v2)
            for index, o in enumerate(step.observations)
        ]
    return out


def _message_fields(
    step: Step, parts: Set[str], limit: int, known: frozenset[str], *, v2: bool
) -> Doc:
    fields: Doc = {}
    for part, content in (("message", step.message), ("reasoning", step.reasoning)):
        if part not in parts:
            continue
        if content.text:
            fields[part] = _cut(mask(content.text, known), limit)
        if v2 and (content.media or not content.understood):
            fields[f"{part}_status"] = _segment_status(content, part)
    return fields


def _call_record(step: Step, call: ToolCall, limit: int, known: frozenset[str], *, v2: bool) -> Doc:
    out: Doc = {
        "tool": safe_label(call.name, known),
        "category": call.tool,
        "id": f"call:{call.index}" if v2 else safe_label(call.id, known),
        "arguments": {
            f"{channel.value}{i}": _cut(mask(c.text, known), limit)
            for i, (channel, c) in enumerate(call.fields)
            if c.text and (not v2 or channel != Channel.METADATA)
        },
    }
    if v2:
        out.update(call_receipts(step, call))
        out["argument_gaps"] = [
            {"index": i, "status": _segment_status(c, "call")}
            for i, (channel, c) in enumerate(call.fields)
            if channel != Channel.METADATA and (c.media or not c.understood)
        ]
    return out


def _result_record(
    observation: Observation, index: int, limit: int, known: frozenset[str], *, v2: bool
) -> Doc:
    content = observation.content
    call_index = observation.source_call_index
    call_id = f"call:{call_index}" if call_index is not None else None
    return {
        "call_id": call_id
        if v2
        else safe_label(observation.source_call_id, known)
        if observation.source_call_id
        else None,
        "text": _cut(mask(content.text, known), limit),
        **({"media": True} if content.media else {}),
        **_pairing_provenance(observation),
        **({"index": index, "status": _segment_status(content, "result")} if v2 else {}),
    }


def render(record: Doc) -> str:
    suffix = f" · trajectory {record['trajectory']}" if record.get("trajectory") else ""
    lines = [f"===== step {record['step']} ({record['source']}{suffix}) ====="]
    for key in ("message", "reasoning"):
        status = record.get(f"{key}_status")
        if key in record or status:
            lines += [f"--- {key}" + (f" [{status}]" if status else ""), record.get(key, "")]
    for call in record.get("calls", []):
        lines += _render_call(call)
    for result in record.get("results", []):
        lines += _render_result(result)
    return "\n".join(lines)


def _render_call(call: Doc) -> list[str]:
    head = f"--- call {call['tool']} [{call['category']}] id={call['id']}"
    if "receipt" in call:
        parent = call.get("parent_call_index")
        head += f" [{call['provenance']}; receipt={call['receipt']}]"
        if parent is not None:
            head += f" [parent=call:{parent}]"
        if status := call.get("dispatch_status") or call.get("status"):
            head += f" [status={status}]"
        if call.get("dispatch_error") is True:
            head += " [error]"
    return [
        head,
        *(f"  {k}: {v}" for k, v in call["arguments"].items()),
        *(f"  field {gap['index']}: [{gap['status']}]" for gap in call.get("argument_gaps", [])),
    ]


def _render_result(result: Doc) -> list[str]:
    call_index = result.get("source_call_index")
    method = result.get("pairing_method")
    detail = f"; pairing_method={method}" if method else ""
    pairing = f" [source_call_index={call_index}{detail}]" if call_index is not None else ""
    status = result.get("status")
    tag = f" [{status}]" if status else " [media]" if result.get("media") else ""
    return [
        f"--- result for {result['call_id']}" + tag + _pairing_warning(result) + pairing,
        result["text"],
    ]


@dataclass(frozen=True, slots=True)
class Query:
    """One search request: a pattern, the windows to show, a step-number range."""

    pattern: str
    max_hits: int = 20
    span: tuple[int | None, int | None] = (None, None)
    windows: int = 1


# Matches counted per part before the count is reported as a lower bound.
MAX_COUNT = 1000


def segments(step: Step, *, opaque: bool = False) -> Iterator[tuple[str, SegmentLocator, Content]]:
    """Every searchable part of a step: (label, read_segment locator, content)."""
    yield "message", ("message", 0, 0), step.message
    yield "reasoning", ("reasoning", 0, 0), step.reasoning
    for i, call in enumerate(step.calls):
        for f, (ch, content) in enumerate(call.fields):
            if ch != Channel.METADATA:
                yield f"call {call.name} {ch.value}", ("call", i, f), content
    for i, o in enumerate(step.observations):
        label = (f"result {i}" if opaque else f"result {o.source_call_id}") + (
            " [PAIRING-RECONSTRUCTED]" if o.pairing_reconstructed else ""
        )
        yield label, ("result", i, 0), o.content


def grep(
    trace: Trace,
    pattern: re.Pattern[str],
    known: frozenset[str],
    window: int = 160,
    *,
    span: tuple[int | None, int | None] = (None, None),
    windows: int = 1,
) -> list[Doc]:
    """Masked windows around matches, in step order: up to `windows` per part, each with
    the part's match count (`matches`, at least that many when `matches_capped`), the
    masked offset of its match and the `read_segment` locator of the part."""
    hits: list[Doc] = []
    numbers = trace.step_numbers
    for step in in_span(trace, span):
        sid = numbers[step.index]
        for label, (part, index, field), content in segments(step, opaque=trace.v2 is not None):
            if not content.text:
                continue
            masked = mask(content.text, known)
            found = _matches(pattern, masked)
            for m in found[: max(1, windows)]:
                a = max(0, m.start() - window)
                b = min(len(masked), m.end() + window, m.start() + window * 2)
                hits.append(
                    {
                        "step": sid,
                        "part": safe_label(label, known),
                        "segment": {"part": part, "index": index, "field": field},
                        "matches": len(found),
                        **({"matches_capped": True} if len(found) >= MAX_COUNT else {}),
                        "offset": m.start(),
                        "text": ("…" if a else "") + masked[a:b] + ("…" if b < len(masked) else ""),
                    }
                )
    return hits


def _matches(pattern: re.Pattern[str], text: str) -> list[re.Match[str]]:
    found: list[re.Match[str]] = []
    for m in pattern.finditer(text):
        found.append(m)
        if len(found) >= MAX_COUNT:
            break
    return found


def unsearchable(trace: Trace, span: tuple[int | None, int | None]) -> dict[str, list[int]]:
    """Step numbers in `span` whose parts hold content a text search can't see: media
    (images and the like) and unreadable parts (e.g. arguments built at runtime)."""
    gaps: dict[str, list[int]] = {"media": [], "unreadable": []}
    for step in in_span(trace, span):
        contents = [c for _, _, c in segments(step)]
        sid = trace.step_numbers[step.index]
        if any(c.media for c in contents):
            gaps["media"].append(sid)
        if any(not c.understood for c in contents):
            gaps["unreadable"].append(sid)
    return gaps


def select(trace: Trace, args: argparse.Namespace) -> list[int]:
    numbers = trace.step_numbers
    by_number = {n: i for i, n in enumerate(numbers)}
    wanted: set[int] = set(args.step)
    for span in args.steps:
        a, _, b = span.partition("-")
        wanted.update(range(int(a), int(b or a) + 1))
    for n in args.around:
        wanted.update(range(n - args.window, n + args.window + 1))
    return [by_number[n] for n in sorted(wanted) if n in by_number]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="atif-inspect",
        description="Read parts of one ATIF trajectory (masked). Never runs trace content.",
    )
    parser.add_argument("trace", type=Path, help="trajectory file or trial folder")
    parser.add_argument("--step", type=int, action="append", default=[], help="step_id")
    parser.add_argument("--steps", action="append", default=[], help="range, e.g. 5-9")
    parser.add_argument("--around", type=int, action="append", default=[], help="step_id")
    parser.add_argument("-w", "--window", type=int, default=2, help="steps each side")
    parser.add_argument("--part", default=",".join(PARTS), help="comma list of " + "/".join(PARTS))
    parser.add_argument("--grep", help="regex over all parts (case-insensitive)")
    parser.add_argument("--max-chars", type=int, default=4000, help="per field; 0 = no limit")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    parts = {p.strip() for p in args.part.split(",") if p.strip()}
    if parts - set(PARTS):
        parser.error(f"--part takes {', '.join(PARTS)}")
    try:
        trace = load_trace(resolve_trace(args.trace))
    except (TraceError, OSError, ValueError):
        print("atif-inspect: unreadable trajectory", file=sys.stderr)
        return 2
    known = trace_secrets(trace)
    if args.grep:
        return _print_grep(trace, args, known)
    indices = select(trace, args)
    if not indices:
        return _print_outline(trace, args, known)
    records = [step_record(trace, i, parts, args.max_chars, known) for i in indices]
    if args.json:
        _print_json(trace, "steps", records)
    else:
        print("\n\n".join(render(r) for r in records))
    return 0


def _print_grep(trace: Trace, args: argparse.Namespace, known: frozenset[str]) -> int:
    hits = grep(trace, re.compile(args.grep, re.I), known)
    if args.json:
        _print_json(trace, "hits", hits, gaps=_search_gaps(trace))
    else:
        _print_header(trace)
        for h in hits:
            count = f" ({_count(h)} matches)" if h["matches"] > 1 else ""
            print(f"{h['step']:>5} {h['part']}{count}: {h['text'].replace(chr(10), ' ⏎ ')}")
        for kind, steps in _search_gaps(trace).items():
            print(f"{kind} parts not fully searched: steps {ranges(steps)}")
    return 0 if hits else 1


def _count(hit: Doc) -> str:
    """A part's match count; `1000+` when counting stopped."""
    return f"{hit['matches']}{'+' if hit.get('matches_capped') else ''}"


def _print_outline(trace: Trace, args: argparse.Namespace, known: frozenset[str]) -> int:
    """The outline when no step was asked for; exit 1 if the asked-for steps don't exist."""
    if args.step or args.steps or args.around:
        print("atif-inspect: no such step(s)", file=sys.stderr)
        return 1
    nav = all_tags(trace)
    lines = outline(trace, nav=nav, known=known)
    if args.json:
        _print_json(trace, "outline", lines)
    else:
        _print_header(trace)
        print(
            f"{len(trace.steps)} steps · {trace.agent_steps} agent · "
            f"{trace.tool_calls} tool calls" + (" · compacted" if trace.compacted else "")
        )
        print("\n".join(tag_summary(trace, nav)))
        print("\n".join(lines))
    return 0


def _search_gaps(trace: Trace) -> dict[str, list[int]]:
    return {kind: steps for kind, steps in unsearchable(trace, (None, None)).items() if steps}


def _print_json(trace: Trace, key: str, value: object, **extras: object) -> None:
    summary = v2_summary(trace)
    print(json.dumps({**summary, key: value, **extras} if summary else value, indent=1))


def _print_header(trace: Trace) -> None:
    if header := v2_header(trace):
        print(header)


if __name__ == "__main__":
    raise SystemExit(main())
