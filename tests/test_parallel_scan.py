"""Process scans must reproduce the serial report, including evidence gaps."""

from __future__ import annotations

import json
from concurrent.futures.process import BrokenProcessPool
from importlib import import_module

import pytest
from test_brief_cache import SECRET, write_run
from test_sync import ROOT, job_files
from test_sync_integrity import FailingFS
from test_v2_reader import EVENTS, _replayed

from atif_scan.cli import main

scan = import_module("atif_scan.cli.scan")


def _report(capsys, args, jobs=None):
    flags = ["--scan-jobs", str(jobs)] if jobs is not None else []
    status = main([*args, "--format", "json", *flags])
    captured = capsys.readouterr()
    assert not captured.err
    return status, captured.out


def _no_pool(*args, **kwargs):
    raise AssertionError("unexpected worker pool")


def test_parallel_matches_serial_with_rules_pack_and_cache(tmp_path, capsys, monkeypatch):
    root = write_run(tmp_path)
    rules = tmp_path / "rules.json"
    rules.write_text(
        json.dumps(
            {"rules": [{"id": "review.rule", "severity": "high", "when": "tamper.reward_write"}]}
        )
    )
    args = [str(root), "--rules", str(rules), "--task", "git-multibranch", "--fail-on", "high"]
    serial = _report(capsys, [*args, "--no-cache"], 1)
    assert serial[0] == 1
    assert '"pack": "tb21"' in serial[1]
    assert SECRET not in serial[1]

    # The parent must not load trajectories on a parallel miss or a cache hit.
    def no_parent_load(path):
        raise AssertionError("trace was loaded in the parent")

    monkeypatch.setattr("atif_scan.sources.inputs.load_trace", no_parent_load)
    cache = tmp_path / "cache"
    cached = [*args, "--cache", str(cache)]
    assert _report(capsys, cached, 2) == serial
    assert len(list(cache.rglob("*.json"))) == 3
    # Mix two misses with a hit in the same batch.
    for path in sorted(root.rglob("trajectory.json"))[::2]:
        path.write_text(path.read_text() + " ")
    assert _report(capsys, cached, 2) == serial
    monkeypatch.setattr(scan, "ProcessPoolExecutor", _no_pool)
    assert _report(capsys, cached, 2) == serial
    assert _report(capsys, cached, 1) == serial


def test_parallel_workers_read_v2_journal_and_consolidated_file(tmp_path, capsys, monkeypatch):
    batch = tmp_path / "trajectory.atif.jsonl"
    batch.write_bytes(_replayed())
    args = [str(EVENTS), str(batch), "--no-cache"]
    serial = _report(capsys, args, 1)
    assert serial[0] == 0
    inputs = json.loads(serial[1])["inputs"]
    assert [item["atif_v2"]["document_type"] for item in inputs] == ["events", "trajectories"]

    def no_parent_load(path):
        raise AssertionError("an explicit v2 path bypassed the worker pool")

    monkeypatch.setattr("atif_scan.sources.inputs.load_trace", no_parent_load)
    assert _report(capsys, args, 2) == serial


def test_auto_scan_with_malformed_input_keeps_order_and_status(tmp_path, capsys, monkeypatch):
    root = write_run(tmp_path)
    bad = root / "bad" / "agent"
    bad.mkdir(parents=True)
    (bad / "trajectory.json").write_text("not synthetic JSON")
    args = [str(root), "--no-cache", "--task-from", "trial-dir", "--partial"]
    serial = _report(capsys, args, 1)
    assert serial[0] == 2
    pools = []
    executor = scan.ProcessPoolExecutor

    def track(count, **kwargs):
        pools.append(count)
        return executor(count, **kwargs)

    monkeypatch.setattr(scan, "ProcessPoolExecutor", track)
    monkeypatch.setattr(scan.os, "process_cpu_count", lambda: 12, raising=False)
    assert _report(capsys, args) == serial
    assert pools == [4]


def test_parallel_citations_stay_out_of_cache(tmp_path, capsys):
    cache = tmp_path / "cache"
    args = [str(write_run(tmp_path)), "--cite", "info", "--cache", str(cache)]
    serial = _report(capsys, args, 1)
    assert '"citations":' in serial[1]
    assert SECRET not in serial[1]
    assert _report(capsys, args, 2) == serial
    assert not cache.exists()


def test_failed_download_not_replaced_by_stale_file_in_worker(capsys, fake_hub):
    fs = FailingFS(job_files())
    fake_hub(lambda: fs)
    args = [f"hf://{ROOT}", "--format", "json", "--no-cache"]
    assert main(args) == 0
    capsys.readouterr()
    fs.fail = {f"{ROOT}/beta__2/agent/trajectory.json"}
    assert main([*args, "--refresh", "--scan-jobs", "2"]) == 2
    result = capsys.readouterr()
    assert "synthetic-private" not in result.out + result.err
    item = json.loads(result.out)["inputs"][1]
    assert item["input_error"] == "sync_failed"
    assert item["incomplete"]


def test_broken_pool_retries_without_omitting_inputs(tmp_path, capsys, monkeypatch):
    args = [str(write_run(tmp_path)), "--no-cache"]
    serial = _report(capsys, args, 1)

    def unavailable(*args, **kwargs):
        raise BrokenProcessPool("private error")

    monkeypatch.setattr(scan, "ProcessPoolExecutor", unavailable)
    assert main([*args, "--format", "json", "--scan-jobs", "2"]) == serial[0]
    result = capsys.readouterr()
    assert "continuing serially" in result.err and "private error" not in result.err
    assert result.out == serial[1]


def test_explicit_plugins_stay_in_parent(tmp_path, capsys, monkeypatch):
    args = [str(write_run(tmp_path)), "--plugin", "atif_scan.packs.tb21:checks", "--no-cache"]
    monkeypatch.setattr(scan, "ProcessPoolExecutor", _no_pool)
    assert _report(capsys, args, 2) == _report(capsys, args, 1)


@pytest.mark.parametrize("value", ["0", "-1"])
def test_invalid_scan_jobs(value, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--scan-jobs", value, "synthetic"])
    assert exc.value.code == 2
    assert "--scan-jobs must be at least 1" in capsys.readouterr().err
