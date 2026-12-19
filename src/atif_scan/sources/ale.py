"""ALE directory receipts and fixed companion locations, using capped listing reads.

No paths from receipt contents are followed. Native histories and submissions are
associated by availability only; neither is opened or executed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from ..data.ale import LIMIT, facts, recognized
from ..data.jsonval import Doc, load_object
from ..data.trace_paths import LEGACY_TRACE, trace_names

if TYPE_CHECKING:
    from .inputs import Listing


@dataclass(frozen=True)
class Attempt:
    folder: str
    trajectory: str
    metadata: Doc

    def is_trajectory(self, path: str) -> bool:
        return path in (
            *_native_names(self.folder, self.metadata["configured_agent"]),
            *_export_names(self.folder),
        )

    def replaces(self, path: str) -> bool:
        # Legacy trajectory.json files inside a receipt-backed run may be summaries
        # or native logs, not exports. Don't suppress unrelated v2 filenames.
        inside = not self.folder or path.startswith(self.folder + "/")
        return self.is_trajectory(path) or (inside and path.rpartition("/")[2] == LEGACY_TRACE)


def _path(folder: str, name: str) -> str:
    return f"{folder}/{name}" if folder else name


def _native_names(folder: str, harness: object) -> tuple[str, ...]:
    if harness != "fast_agent":
        return ()
    return tuple(_path(folder, "origin_log/fast_agent/" + name) for name in trace_names())


def _export_names(folder: str) -> tuple[str, ...]:
    # Never substitute a root trajectory.json summary for an absent/failed export.
    explicit = trace_names("atif")
    conventional_v2 = tuple(name for name in trace_names() if name != LEGACY_TRACE)
    return tuple(_path(folder, name) for name in (*explicit[:-1], *conventional_v2, explicit[-1]))


def _trajectory(listing: Listing, folder: str, harness: object) -> tuple[str, str]:
    for native in _native_names(folder, harness):
        if native in listing.paths:
            return native, "native_atif"
    exports = _export_names(folder)
    return next((path for path in exports if path in listing.paths), exports[-1]), "atif_export"


def _native_transcript(listing: Listing, folder: str, harness: object) -> bool:
    # OpenClaw receipts use underscores, but its native-log folder uses a hyphen.
    names = (harness, "openclaw-cli") if harness == "openclaw_cli" else (harness,)
    return any(
        _path(folder, f"origin_log/{name}/transcript.jsonl") in listing.paths for name in names
    )


def attempts(listing: Listing) -> list[Attempt]:
    if not listing.directory:
        return []
    found = []
    for entry in listing.entries:
        if PurePosixPath(entry.path).name != "run.json" or entry.failed:
            continue
        run = load_object(listing.read(entry.path, LIMIT + 1), LIMIT)
        if not recognized(run):
            continue
        folder = entry.path.rpartition("/")[0]
        eval_path = _path(folder, "eval_result.json")
        evaluation = load_object(
            listing.read(eval_path, LIMIT + 1) if eval_path in listing.paths else None, LIMIT
        )
        meta = facts(run, evaluation, evaluation_present=eval_path in listing.paths)
        trajectory, origin = _trajectory(listing, folder, meta["configured_agent"])
        meta.update(
            trajectory_source=origin,
            native_transcript_available=_native_transcript(
                listing, folder, meta["configured_agent"]
            ),
            submission_artifacts_available=any(
                p.startswith(_path(folder, "output/")) for p in listing.paths
            ),
        )
        if trajectory not in listing.paths:
            meta["source_issues"].append("trajectory_missing")
        found.append(Attempt(folder, trajectory, meta))
    return found
