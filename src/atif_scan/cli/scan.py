"""Scanning: evaluate every input (with the result cache), assemble the report document and
write review bundles."""

from __future__ import annotations

import multiprocessing
import os
import re
import sys
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from functools import cache
from importlib.metadata import version
from itertools import chain, islice
from typing import TYPE_CHECKING

from ..browser.answers import answer_rows
from ..browser.highlights import interesting
from ..cache import ResultCache, checks_signature
from ..checks import Context, Severity, Status, check_selected
from ..data.facts import recorded_facts, run_facts, trace_facts, trial_reward, trial_task
from ..data.jsonval import as_object
from ..data.loader import TraceError
from ..data.program_state import stateful_programs
from ..data.ptc_usage import ptc_usage
from ..data.web_activity import web_activity
from ..engine import Engine, effective_context
from ..evidence.cite import citations
from ..evidence.highlights import answer_moments, finding_moments
from ..evidence.history import history_counts
from ..output.bundle import write_review
from ..output.document import assemble, document, report
from ..output.media import media_counts
from ..review.answers import Answers
from ..sources.harbor.runs import submission_near
from ..sources.inputs import (
    NO_TRAJECTORY,
    NO_TRAJECTORY_ERRORED,
    LocalTrace,
    Source,
    SourceError,
)
from .emit import emit
from .images import ImageChecker, available, notice
from .inputs import CheckPlan, Record, inputs, load_checks, status_line

if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterator
    from concurrent.futures import Future

    from ..data.jsonval import Doc
    from ..data.model import Trace
    from ..engine import Assessment

# TraceError messages are fixed codes; anything else is reported as unreadable.
ERROR_CODE = re.compile(r"[a-z_]{1,64}")
# A trial without a trajectory is a recorded run fact (e.g. it errored before the agent
# ran), not bad input: a Hub trial with none to download, or a Harbor job's trial folder.
RUN_FACT_ERRORS = frozenset({"no_trajectory_downloaded", NO_TRAJECTORY, NO_TRAJECTORY_ERRORED})


def outcome(item: Doc, threshold: Severity | None) -> tuple[bool, bool]:
    """(invalid, failed) for one report item. A trial recorded without a trajectory is a
    reported run fact, not bad input (RUN_FACT_ERRORS); unreadable files exit 2."""
    assessments = item["assessments"]
    invalid = any(a["status"] == Status.ERROR for a in assessments) or (
        item["input_status"] != "available" and item.get("input_error") not in RUN_FACT_ERRORS
    )
    failed = threshold is not None and any(
        a.get("score") is not None and a["score"] >= int(threshold) for a in assessments
    )
    return bool(invalid), bool(failed)


def _load(source: Source) -> tuple[Trace | None, str | None]:
    """(trace, None), or (None, a fixed error code) when it can't be loaded."""
    try:
        return source.load(), None
    except TraceError as exc:
        # TraceError carries fixed codes only (e.g. trace_too_large); re-check anyway.
        code = str(exc)
        return None, code if ERROR_CODE.fullmatch(code) else "unreadable_trace"


def scanned_item(
    source: Source,
    trace: Trace | None,
    error: str | None,
    context: Context,
    assessments: tuple[Assessment, ...],
) -> Doc:
    """The cacheable, trace-derived part of a report item (no run facts, no trace text)."""
    scanned = report(
        assessments,
        trace.step_numbers if trace is not None else None,
        web_activity=web_activity(trace),
        compacted=bool(trace is not None and trace.compacted),
    )
    ptc = ptc_usage(trace)
    scanned.update(
        input_id=source.label,
        input_status="available" if trace is not None else "unavailable_or_invalid",
        input_error=error,
        compacted=bool(trace is not None and trace.compacted),
        # Harness context compactions with the history kept (fast-agent): a count only.
        context_compactions=len(trace.context_compactions) if trace is not None else None,
        task=context.task,
        reward=context.reward,
        partial=context.partial,
        agent_steps=trace.agent_steps if trace is not None else None,
        # Counts only: tool names and arguments never enter the report.
        tool_calls=trace.tool_calls if trace is not None else None,
        unrecognized_tool_calls=trace.unrecognized_tool_calls if trace is not None else None,
        # Code-mode programs keeping state the trace doesn't hold (`store`/`load`): a count.
        stateful_programs=stateful_programs(trace),
        ptc_usage={
            "wrappers": ptc.wrappers,
            "runtime_recorded": ptc.runtime_recorded,
            "static_inferred": ptc.static_inferred,
            "unrecognized_wrappers": ptc.unrecognized_wrappers,
            "remaining_unrecognized": ptc.remaining_unrecognized,
        }
        if ptc is not None
        else None,
    )
    if trace is not None and trace.v2 is not None:
        info = trace.v2
        scanned["atif_v2"] = {
            "document_type": info.kind,
            "sessions": info.sessions,
            "trajectories": info.trajectories,
            "errors": list(info.errors),
            "warnings": list(info.warnings),
            "gaps": list(trace.projection_gaps),
            **({"media": media_counts(trace.v2_media)} if trace.v2_media else {}),
        }
    return scanned


@dataclass
class _Pending:
    source: Source
    context: Context
    recorded: Doc
    key: str | None


@dataclass
class _Evaluated:
    scan: Doc
    traced: Doc
    # Opt-in annotations and excerpts: returned separately, never written to the cache.
    extras: Doc = field(default_factory=dict)


@dataclass(frozen=True)
class _Workers:
    count: int
    minimum: int
    plan: CheckPlan
    cite: Severity | None
    cite_checks: tuple[str, ...]
    highlights: bool


def _worker_count(args: argparse.Namespace) -> int:
    # Plugins may depend on process-local state. Image calls and private answer
    # annotations also belong to the parent.
    if args.plugin or args.image_model or args.answers:
        return 1
    if args.scan_jobs is not None:
        return int(args.scan_jobs)
    available = int(getattr(os, "process_cpu_count", os.cpu_count)() or 1)
    return min(4, available)


@dataclass
class Scanner:
    """Scans one input at a time into a report item: cached trace results where the
    cache allows, run facts always read fresh (see `facts`)."""

    engine: Engine
    task: str | None  # --task, which beats any recorded task
    cache: ResultCache | None = None
    answers: Answers | None = None
    cite: Severity | None = None
    cite_checks: tuple[str, ...] = ()  # --cite-check globs; empty cites every check
    images: ImageChecker | None = None  # --image-model
    highlights: bool = False  # --highlights: masked excerpts of interesting moments
    workers: _Workers | None = None

    @classmethod
    def for_args(cls, args: argparse.Namespace, engine: Engine) -> Scanner:
        answers = Answers.load(args.answers) if args.answers else None
        cite = Severity[args.cite.upper()] if args.cite else None
        images = ImageChecker(args.image_model) if args.image_model else None
        cache = None
        # Citations and questions carry trace text, and answers need the trace: never cached.
        # Image readings change results without changing the trace: never cached either.
        # `cite is not None`: Severity.INFO is 0, so `--cite info` is falsy (regression).
        # Highlights carry trace text too.
        highlights = getattr(args, "highlights", None) is not None
        if not (
            args.no_cache or cite is not None or args.questions or answers or images or highlights
        ):
            directory = args.cache or args.sync_root / "results"
            cache = ResultCache(directory, version("atif-scan"), checks_signature(engine))
        scanner = cls(
            engine, args.task, cache, answers, cite, tuple(args.cite_check), images, highlights
        )
        if (count := _worker_count(args)) > 1:
            minimum = 4 if args.scan_jobs is None else 2
            scanner.workers = _Workers(
                count, minimum, args.check_plan, cite, scanner.cite_checks, highlights
            )
        return scanner

    def item(self, source: Source, context: Context) -> Doc:
        prepared = self.prepare(source, context)
        return self.complete(prepared) if isinstance(prepared, _Pending) else prepared

    @staticmethod
    def _decorate(source: Source, item: Doc) -> Doc:
        if item.get("compacted"):
            # Companion artifacts change independently of trajectory-result caches.
            item["history_archive"] = history_counts(source.local)
        if source.selection:
            # Whether it counts, and its replacement lineage (codes and trial names).
            item["selection"] = dict(source.selection)
        return item

    def prepare(self, source: Source, context: Context) -> Doc | _Pending:
        listed, result = source.meta, source.details()
        recorded = recorded_facts(listed, result)
        context = Context(
            trial_task(self.task, recorded, context.task),
            context.partial,
            trial_reward(source.reward(), listed, result),
            submission_near(source.local),
        )
        fingerprint = source.fingerprint() if self.cache is not None else None
        key = self.cache.key(fingerprint, context) if self.cache and fingerprint else None
        cached = self.cache.get(key) if self.cache and key else None
        if cached is not None and cached.get("input_id") == source.label:
            item = assemble(cached["scan"], run_facts(recorded, cached["trace_facts"]))
            return self._decorate(source, item)
        return _Pending(source, context, recorded, key)

    def complete(self, job: _Pending, result: _Evaluated | None = None) -> Doc:
        result = result or self.evaluate(job.source, job.context)
        if self.cache is not None and job.key is not None:
            self.cache.put(
                job.key,
                {"input_id": job.source.label, "scan": result.scan, "trace_facts": result.traced},
            )
        item = assemble(result.scan, run_facts(job.recorded, result.traced))
        item.update(result.extras)
        return self._decorate(job.source, item)

    def evaluate(self, source: Source, context: Context) -> _Evaluated:
        trace, error = _load(source)
        # Reported as partial when part of the session isn't recorded (Engine applies
        # the same rule itself).
        context = effective_context(trace, context)
        assessments = self.engine.evaluate(trace, context)
        image_checks: Doc = {}
        if self.images is not None and trace is not None:
            readings, image_checks = self.images.readings(source.local, trace, assessments)
            if readings:
                # Same trace, now with what the image model said the images show.
                assessments = self.engine.evaluate(trace, replace(context, images=readings))
        scanned = scanned_item(source, trace, error, context, assessments)
        if image_checks:
            scanned["image_checks"] = image_checks  # counts only
        result = _Evaluated(scanned, trace_facts(trace))
        if self.answers is not None:
            result.extras["answers"] = self.answers.annotate(source.label, trace, source.local)
        if trace is not None:
            self._trace_text(result.extras, trace, assessments)
        return result

    def _trace_text(self, item: Doc, trace: Trace, assessments: tuple[Assessment, ...]) -> None:
        """The opt-in fields that carry trace text: --cite (the only report field that
        isn't allowlisted metadata) and --highlights excerpts (export only, never a report)."""
        if self.cite is not None:
            item["citations"] = citations(trace, assessments, self.cite, self.cite_checks)
        if self.highlights:
            item["moments"] = finding_moments(trace, assessments, interesting)
            item["answer_moments"] = answer_moments(trace, answer_rows(item))


@cache
def _worker_scanner(workers: _Workers) -> Scanner:
    """Build the selected checks just once in each process."""
    return Scanner(
        Engine(workers.plan.checks()),
        None,
        cite=workers.cite,
        cite_checks=workers.cite_checks,
        highlights=workers.highlights,
    )


def _evaluate_local(
    workers: _Workers, label: str, load: LocalTrace, context: Context
) -> _Evaluated:
    """Worker entry point. No source callbacks, remote clients or cache in the pool."""
    return _worker_scanner(workers).evaluate(Source(label, load, local=load.path), context)


@dataclass
class _Batch:
    scanner: Scanner
    records: list[Record]
    progress: bool
    items: dict[int, Doc] = field(default_factory=dict)

    def _store(self, index: int, item: Doc) -> None:
        self.items[index] = item
        if self.progress:
            status_line(f"scanning {len(self.items)}/{len(self.records)}")

    def _misses(self) -> Iterator[tuple[int, _Pending, LocalTrace]]:
        for index, (source, context) in enumerate(self.records):
            prepared = self.scanner.prepare(source, context)
            if not isinstance(prepared, _Pending):
                self._store(index, prepared)
            elif isinstance(source.load, LocalTrace):
                yield index, prepared, source.load
            else:
                # Streaming sources and evidence-only trials keep their original loaders.
                self._store(index, self.scanner.complete(prepared))

    def _collect(self, pending: dict[Future[_Evaluated], tuple[int, _Pending]]) -> None:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            index, job = pending.pop(future)
            self._store(index, self.scanner.complete(job, future.result()))

    def _parallel(self, workers: _Workers) -> None:
        misses = self._misses()
        first = list(islice(misses, workers.minimum))
        if len(first) < workers.minimum:
            for index, job, _ in first:
                self._store(index, self.scanner.complete(job))
            return

        # Spawn rather than fork after threaded downloads. Keep at most two jobs per
        # worker in flight: contexts can include large patches, and runtimes vary widely.
        count = min(workers.count, len(self.records) - len(self.items))
        pending: dict[Future[_Evaluated], tuple[int, _Pending]] = {}
        with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
            for index, job, load in chain(first, misses):
                # Context's empty immutable image mapping isn't picklable.
                context = replace(job.context, images={})
                future = pool.submit(_evaluate_local, workers, job.source.label, load, context)
                pending[future] = index, job
                if len(pending) >= 2 * count:
                    self._collect(pending)
            while pending:
                self._collect(pending)

    def _scan(self) -> None:
        if self.scanner.workers is not None:
            try:
                self._parallel(self.scanner.workers)
                return
            except (BrokenProcessPool, OSError):
                print(
                    "atif-scan: scan workers unavailable; continuing serially",
                    file=sys.stderr,
                )
        # Keep completed results if the pool failed; never drop a trial.
        for index, record in enumerate(self.records):
            if index not in self.items:
                self._store(index, self.scanner.item(*record))

    def run(self) -> list[Doc]:
        if self.progress:
            status_line(f"scanning 0/{len(self.records)}")
        self._scan()
        if self.progress:
            print("\r\033[K", end="", file=sys.stderr)
        return [self.items[i] for i in range(len(self.records))]


def _scan_all(
    scanner: Scanner, records: list[Record], threshold: Severity | None
) -> tuple[list[Doc], bool, bool]:
    """(report items, any invalid input, any finding at/above `threshold`)."""
    progress = sys.stderr.isatty() and len(records) > 1
    output = _Batch(scanner, records, progress).run()
    invalid = failed = False
    for item in output:
        if not counted(item):
            continue  # replaced trials are evidence: they don't fail the scan
        bad, fail = outcome(item, threshold)
        invalid, failed = invalid or bad, failed or fail
    return output, invalid, failed


def counted(item: Doc) -> bool:
    """Part of the run's canonical set (always, without --run/--release selection)."""
    return as_object(item.get("selection")).get("role", "canonical") == "canonical"


def _document(output: list[Doc], args: argparse.Namespace, sync_failed: int, engine: Engine) -> Doc:
    # The catalog comes from this scan's engine, never from the per-trace result cache.
    doc = document([i for i in output if counted(i)], version("atif-scan"), engine.catalog())
    selection = getattr(args, "selection", None)
    if selection is not None:
        # Replaced originals and superseded links: scanned for inspection, never scored.
        doc["selection"] = selection.document()
        doc["not_counted"] = [i for i in output if not counted(i)]
    if sync_failed:
        doc["coverage"]["sync_failed_files"] = sync_failed
    if args.runs:
        doc["runs"] = args.runs
    if args.packs_loaded:
        doc["packs"] = args.packs_loaded
    if args.submission_doc:
        doc["submission"] = args.submission_doc
    return doc


def _review(doc: Doc, args: argparse.Namespace, records: list[Record], engine: Engine) -> bool:
    """Write the --questions bundle into the report; False when it failed."""
    try:
        doc["review"] = write_review(
            args.questions,
            doc,
            records,
            engine,
            args.dq_on,
            args.question_scope or "dq-candidates",
            args.question,
            blind=args.blind,
        )
    except (OSError, ValueError):
        print("atif-scan: review bundle failed (details withheld)", file=sys.stderr)
        return False
    if noted := doc["review"].get("model_mismatch_notes"):
        print(
            f"atif-scan: warning: {noted} trial(s)' prompts say the scanner flagged a model "
            "mismatch (they ran another model than the inputs' most common one). If the "
            "inputs mix runs or models on purpose (a manifest sampling several runs), write "
            "one bundle per run so the note doesn't mislead the judge.",
            file=sys.stderr,
        )
    return True


def _unmatched_checks(patterns: list[str], engine: Engine) -> list[str]:
    """--cite-check globs that select none of this scan's checks."""
    ids = [spec.id for _, spec in engine.catalog()]
    return [p for p in patterns if not any(check_selected(i, (p,)) for i in ids)]


def _prepare(args: argparse.Namespace) -> tuple[list[Record], Engine] | None:
    """(inputs, engine), or None after printing why the scan can't start."""
    try:
        records = inputs(args)
        engine = Engine(load_checks(args, records))
    except SourceError as error:
        # Fixed codes only (e.g. a missing optional extra); never paths or remote messages.
        message = {
            "no_matching_inputs": "no matching inputs; check the selected source and --pattern",
            "duplicate_input_labels": "duplicate input labels; use unique IDs in --manifest",
        }.get(str(error), str(error))
        print(f"atif-scan: {message}", file=sys.stderr)
        return None
    except Exception as error:  # noqa: BLE001 - policies and plugins can raise anything; withheld
        # The exception's class name is a fixed code that says where to look; its message
        # (which can carry paths or trace text) stays withheld.
        print(
            "atif-scan: invalid input, policy or plugin configuration"
            f" ({type(error).__name__}; details withheld)",
            file=sys.stderr,
        )
        return None
    if unmatched := _unmatched_checks(args.cite_check, engine):
        # A typo would otherwise hide every trace: say so instead of an empty report.
        print(f"atif-scan: --cite-check matches no check: {', '.join(unmatched)}", file=sys.stderr)
        return None
    return records, engine


def scan(args: argparse.Namespace) -> int:
    prepared = _prepare(args)
    if prepared is None:
        return 2
    records, engine = prepared
    sync_failed = sum(getattr(args, "sync_failures", []))
    if sync_failed:
        print(
            f"atif-scan: {sync_failed} sync file(s) unavailable; report incomplete",
            file=sys.stderr,
        )
    threshold = Severity[args.fail_on.upper()] if args.fail_on else None
    scanner = Scanner.for_args(args, engine)
    if scanner.images is not None:
        if not available(scanner.images.command):
            print("atif-scan: --image-model needs fast-agent on PATH", file=sys.stderr)
            return 2
        notice(scanner.images.model)
    output, invalid, failed = _scan_all(scanner, records, threshold)
    if scanner.images is not None:
        print(f"atif-scan: {scanner.images.summary()}", file=sys.stderr)
    doc = _document(output, args, sync_failed, engine)
    if args.questions and not _review(doc, args, records, engine):
        return 2
    emit(doc, args)
    return 2 if invalid or sync_failed else 1 if failed else 0
