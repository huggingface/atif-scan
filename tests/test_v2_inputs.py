"""Filename-only ATIF v2 discovery, using synthetic wire records and fake remotes."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import override

import atif
import pytest
from atif.v2 import AtifEventsDocument
from test_ale_sources import attempt, receipt
from test_harbor_files import result_json
from test_sync import FS, ROOT, trajectory

from atif_scan.cli.inputs import folder_task
from atif_scan.cli.labels import _trace_location
from atif_scan.data.loader import TraceError
from atif_scan.data.trace_paths import resolve_trace
from atif_scan.sources.harbor.hub import fetch, save_listing
from atif_scan.sources.inputs import DEFAULT_PATTERN, Source, list_input, resolve
from atif_scan.sources.layout import inspect_listing
from atif_scan.sources.sync import sync_remote

JOURNAL = (
    b'{"type":"meta","meta":{"schema_version":"ATIF-v2.0","document_type":"events"}}\n'
    b'{"type":"event","session_id":"s","event":{"event_id":"e1","seq":1,'
    b'"timestamp":"2026-01-01T00:00:01Z","session":{}}}\n'
    b'{"type":"event","session_id":"s","trajectory_id":"t","event":{"event_id":"e2","seq":2,'
    b'"timestamp":"2026-01-01T00:00:02Z","trajectory":{"agent":{"name":"synthetic"},'
    b'"status":"running"}}}\n'
    b'{"type":"event","session_id":"s","trajectory_id":"t","event":{"event_id":"e3","seq":3,'
    b'"timestamp":"2026-01-01T00:00:03Z","step":{"source":"agent",'
    b'"content":[{"type":"text","text":"Synthetic response."}]}}}\n'
    b'{"type":"event","session_id":"s","trajectory_id":"t","event":{"event_id":"e4","seq":4,'
    b'"timestamp":"2026-01-01T00:00:04Z","trajectory":{"status":"completed"}}}\n'
)
JOB = "00000000-0000-4000-8000-000000000000"
TRIAL = "example__A"
TRIAL_ID = "00000000-0000-4000-8000-000000000001"
ROW = {
    "id": TRIAL_ID,
    "name": TRIAL,
    "task_name": "example",
    "reward": 1,
}


@pytest.fixture
def consolidated() -> bytes:
    doc = atif.loads(JOURNAL)
    assert isinstance(doc, AtifEventsDocument)
    return atif.dumps(atif.consolidate(doc))


def kind(source: Source) -> str | None:
    info = source.load().v2
    return info.kind if info is not None else None


def put(root: Path, relative: str, data: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_local_expansion_collapses_only_same_stem(tmp_path, consolidated):
    v1 = put(tmp_path, "a/trajectory.json", trajectory())
    event = put(tmp_path, "a/trajectory.atif-e.jsonl", JOURNAL)
    batch = put(tmp_path, "a/trajectory.atif.jsonl.gz", gzip.compress(consolidated))
    put(tmp_path, "a/elsewhere.atif-e.jsonl", JOURNAL)
    put(tmp_path, "b/trajectory.atif-e.jsonl.gz", gzip.compress(JOURNAL))
    put(tmp_path, "c/trajectory.json", trajectory())

    by_label = {source.label: source for source in resolve([str(tmp_path)])}
    assert set(by_label) == {"a", "a/elsewhere.atif-e.jsonl", "b", "c"}
    assert by_label["a"].local == batch
    assert kind(by_label["a"]) == "trajectories"
    assert kind(by_label["b"]) == "events"
    assert by_label["c"].load().v2 is None
    explicit = resolve([str(v1), str(event)])
    assert [s.local for s in explicit] == [v1, event]
    assert explicit[0].load().v2 is None
    assert kind(explicit[1]) == "events"
    assert resolve([str(tmp_path)], pattern="*.atif-e.jsonl")[1].local == event
    assert resolve([str(tmp_path)], pattern="trajectory.json")[0].local == v1


def test_explicit_pattern_keeps_both_same_stem_variants(tmp_path, consolidated):
    batch = "a/trajectory.atif.jsonl"
    event = "a/trajectory.atif-e.jsonl"
    expected = [event, batch]
    put(tmp_path, batch, consolidated)
    put(tmp_path, event, JOURNAL)
    fs = FS({f"{ROOT}/{batch}": consolidated, f"{ROOT}/{event}": JOURNAL})
    url = f"hf://{ROOT}"
    pattern = "*.jsonl"

    for value in (str(tmp_path), url):
        assert [s.label for s in resolve([value], pattern=pattern, fs=fs)] == expected
        card = inspect_listing(list_input(value, fs), pattern, 1)
        assert card["would_scan"]["total"] == 2
    dest, counts = sync_remote(url, tmp_path / "sync", pattern=pattern, fs=fs)
    assert counts["failed"] == 0
    assert [s.label for s in resolve([str(dest)], pattern=pattern)] == expected
    assert [s.label for s in resolve([str(dest)])] == ["a"]


def test_task_from_trial_dir_does_not_use_v2_filename(tmp_path):
    put(tmp_path, f"{TRIAL}/agent/not_a_task__99.atif-e.jsonl", JOURNAL)
    (source,) = resolve([str(tmp_path)])
    assert folder_task(source) == "example"


def test_malformed_preferred_trace_is_not_replaced(tmp_path):
    primary = put(tmp_path, "trajectory.atif.jsonl", b"not an ATIF document")
    put(tmp_path, "trajectory.atif-e.jsonl", JOURNAL)
    put(tmp_path, "trajectory.json", trajectory())
    (source,) = resolve([str(tmp_path)])
    assert source.local == primary
    with pytest.raises(TraceError):
        source.load()


def test_ale_v2_keeps_receipt_facts_without_scanning_other_exports(tmp_path, consolidated):
    run = receipt()
    run["agent"]["id"] = "fast_agent"
    attempt(tmp_path, run=run)
    put(tmp_path, "trajectory.atif.jsonl", consolidated)
    native = put(tmp_path, "origin_log/fast_agent/trajectory.atif-e.jsonl", JOURNAL)
    (source,) = resolve([str(tmp_path)])
    assert source.local == native
    assert kind(source) == "events"
    assert source.meta["trajectory_source"] == "native_atif"
    assert source.meta["task"] == "synthetic__widgets" and source.meta["reward"] == 1


def test_inspection_uses_filenames_only():
    class ListingOnly(FS):
        @override
        def open(self, path, mode):
            pytest.fail("layout inspection must not open listed files")

    fs = ListingOnly(
        {
            f"{ROOT}/run.json": b"not JSON",
            f"{ROOT}/a/trajectory.json": b"not JSON",
            f"{ROOT}/a/trajectory.atif-e.jsonl": b"not JSONL",
            f"{ROOT}/a/trajectory.atif.jsonl": b"not JSONL",
            f"{ROOT}/a/second.atif.jsonl": b"not JSONL",
        }
    )
    card = inspect_listing(list_input(f"hf://{ROOT}", fs), DEFAULT_PATTERN, 1)
    assert card["would_scan"]["total"] == 2
    assert not fs.downloads


def test_hub_streaming_and_sync_preserve_trial_sidecars(tmp_path, consolidated):
    prefix = f"{ROOT}/{TRIAL}"
    batch = f"{prefix}/agent/trajectory.atif.jsonl"
    event = f"{prefix}/agent/trajectory.atif-e.jsonl"
    fs = FS(
        {
            batch: consolidated,
            event: JOURNAL,
            f"{prefix}/agent/trajectory.json": trajectory(),
            f"{prefix}/verifier/reward.txt": b"1",
            f"{prefix}/result.json": json.dumps(result_json("example", 1)).encode(),
            f"{ROOT}/other/capture.atif-e.jsonl": JOURNAL,
        }
    )
    url = f"hf://{ROOT}"
    remote = resolve([url], fs=fs)
    dest, counts = sync_remote(url, tmp_path, fs=fs)
    assert counts["failed"] == 0
    assert event not in fs.downloads
    assert f"{prefix}/agent/trajectory.json" not in fs.downloads
    mirrored = resolve([str(dest)])
    assert [s.label for s in remote] == [s.label for s in mirrored]
    for sources in (remote, mirrored):
        source = sources[0]
        assert source.label == f"{TRIAL}/agent"
        assert kind(source) == "trajectories"
        assert source.reward() == 1
        assert source.details()["task"] == "example"
    (explicit,) = resolve([f"hf://{event}"], fs=fs)
    assert kind(explicit) == "events"


def test_failed_preferred_download_remains_unknown_on_mirror_and_subtree(tmp_path, consolidated):
    class FailingPreferred(FS):
        @override
        def get_file(self, path, local):
            if path.endswith(".atif.jsonl"):
                raise OSError("synthetic download failure")
            super().get_file(path, local)

    prefix = "a/agent/trajectory"
    fs = FailingPreferred(
        {
            f"{ROOT}/{prefix}.atif.jsonl": consolidated,
            f"{ROOT}/{prefix}.atif-e.jsonl": JOURNAL,
            f"{ROOT}/{prefix}.json": trajectory(),
        }
    )
    dest, counts = sync_remote(f"hf://{ROOT}", tmp_path, fs=fs)
    assert counts["failed"] == 1
    # An interrupted old copy must not override failure in the inventory either.
    preferred = put(dest, prefix + ".atif.jsonl", consolidated)
    for value in (dest, dest / "a", preferred):
        (source,) = resolve([str(value)])
        assert source.local == preferred
        with pytest.raises(TraceError, match="sync_failed"):
            source.load()


def test_resolve_and_bundles_keep_the_selected_file(tmp_path):
    trial = tmp_path / TRIAL
    event = put(trial, "agent/trajectory.atif-e.jsonl", JOURNAL)
    ignored = put(trial, "trajectory.json", trajectory())
    custom = put(trial, "agent/custom.atif.jsonl", b"not opened")
    assert resolve_trace(trial) == event
    assert resolve_trace(event.parent) == event
    assert resolve_trace(ignored) == ignored
    assert _trace_location(tmp_path, f"{TRIAL}/agent") == event
    assert _trace_location(tmp_path, f"{TRIAL}/agent/custom.atif.jsonl") == custom
    assert _trace_location(tmp_path, "gone/agent") == tmp_path / "gone/agent/trajectory.json"
    event.unlink()
    second = put(trial, "agent/outside.atif-e.jsonl", JOURNAL)
    with pytest.raises(ValueError, match="multiple trajectories"):
        resolve_trace(second.parent)


class Harbor:
    def __init__(self, consolidated: bytes):
        self.consolidated = consolidated
        self.downloads = 0
        self.variant = ".atif.jsonl"

    def run(self, *args: str) -> str:
        self.downloads += 1
        target = Path(args[args.index("-o") + 1])
        folder = target / "outer" / TRIAL / "agent" if args[1] == "job" else target / TRIAL
        if self.variant:
            put(folder, f"trajectory{self.variant}", self.consolidated)
        return ""

    def json(self, *_args: str) -> object:
        return result_json("example", 1)


@pytest.mark.parametrize("full", [False, True])
def test_harbor_downloads_and_local_rescans_use_same_v2_file(tmp_path, consolidated, full):
    cli = Harbor(consolidated)
    paths = fetch(cli, JOB, [ROW], tmp_path, full)
    path = paths[TRIAL_ID]
    assert path.name == "trajectory.atif.jsonl"
    put(path.parent, "trajectory.atif-e.jsonl", JOURNAL)
    put(path.parent, "trajectory.json", trajectory())
    save_listing(tmp_path, JOB, {}, [ROW])
    (source,) = resolve([str(tmp_path)])
    assert source.local == path
    assert kind(source) == "trajectories"
    assert source.meta["task"] == "example"
    assert source.meta["reward"] == 1
    assert fetch(cli, JOB, [ROW], tmp_path, full)[TRIAL_ID] == path
    assert cli.downloads == 1


@pytest.mark.parametrize(
    ("direct", "agent", "winner"),
    [
        (".atif.jsonl", ".atif-e.jsonl", "trajectory.atif.jsonl"),
        (".atif-e.jsonl", ".atif.jsonl", "agent/trajectory.atif.jsonl"),
        (".atif.jsonl", ".atif.jsonl", "trajectory.atif.jsonl"),
    ],
)
def test_harbor_trial_rescan_collapses_direct_and_agent_copies(
    tmp_path, consolidated, direct, agent, winner
):
    class SplitTrial(Harbor):
        @override
        def run(self, *args: str) -> str:
            self.downloads += 1
            folder = Path(args[args.index("-o") + 1]) / TRIAL
            put(folder, f"trajectory{direct}", JOURNAL if "-e.jsonl" in direct else consolidated)
            put(
                folder, f"agent/trajectory{agent}", JOURNAL if "-e.jsonl" in agent else consolidated
            )
            return ""

    cli = SplitTrial(consolidated)
    dest = tmp_path / "mirror"
    path = fetch(cli, JOB, [ROW], dest, False)[TRIAL_ID]
    trial = dest / TRIAL
    assert path == trial / winner
    save_listing(dest, JOB, {}, [ROW])
    (source,) = resolve([str(dest)])
    assert source.local == path
    assert source.meta["reward"] == 1
    files = {
        f"{ROOT}/{f.relative_to(dest).as_posix()}": f.read_bytes()
        for f in dest.rglob("*")
        if f.is_file()
    }
    (remote,) = resolve([f"hf://{ROOT}"], fs=FS(files))
    assert remote.label == source.label
    assert remote.meta["reward"] == 1
    assert kind(remote) == kind(source)
    card = inspect_listing(list_input(str(dest)), DEFAULT_PATTERN, 1)
    assert card["selection_basis"] == "filename_pattern_before_receipt_recognition"
    assert card["would_scan"]["total"] == 2

    direct_file = trial / f"trajectory{direct}"
    agent_file = trial / f"agent/trajectory{agent}"
    explicit = resolve([str(direct_file), str(agent_file)])
    assert [s.local for s in explicit] == [direct_file, agent_file]
    assert {s.local for s in resolve([str(dest)], pattern="*.jsonl")} == {direct_file, agent_file}

    # Only the saved trial's direct and agent copies are aliases. Other folders,
    # including an unlisted lookalike and another subfolder of the trial, are not.
    extras = {
        put(dest, "unlisted__B/trajectory.atif.jsonl", consolidated),
        put(dest, "unlisted__B/agent/trajectory.atif-e.jsonl", JOURNAL),
        put(trial, "other/trajectory.atif-e.jsonl", JOURNAL),
        put(trial, "agent/independent.atif-e.jsonl", JOURNAL),
    }
    assert {s.local for s in resolve([str(tmp_path)])} == {path, *extras}


def test_harbor_refresh_cannot_fall_back_to_a_stale_journal(tmp_path, consolidated):
    cli = Harbor(consolidated)
    paths = fetch(cli, JOB, [ROW], tmp_path, False)
    batch = paths[TRIAL_ID]
    journal = put(batch.parent, "trajectory.atif-e.jsonl", JOURNAL)
    cli.variant = ""
    missing = fetch(cli, JOB, [ROW], tmp_path, False, refresh=True)[TRIAL_ID]
    assert not missing.exists()
    assert not batch.exists() and not journal.exists()
