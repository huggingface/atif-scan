"""Offline verification, separate from projection or any model call."""

from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING

import pytest

from atif_scan import load_trace
from atif_scan.cli import main

if TYPE_CHECKING:
    from pathlib import Path

    from atif_scan.data.jsonval import Doc

_DATA = b"synthetic image"
_DIGEST = hashlib.sha256(_DATA).hexdigest()
_URI = f"blobs/sha256/{_DIGEST[:2]}/{_DIGEST}"


def _source() -> Doc:
    return {
        "media_type": "image/png",
        "digest": "urn:sha256:" + _DIGEST,
        "uri": _URI,
        "size_bytes": len(_DATA),
    }


def _trace(root: Path, source: Doc) -> Path:
    path = root / "recording.atif-e.jsonl"
    part = {"type": "image", "source": source}
    step = {"source": "user", "content": [part, part]}
    event = {"timestamp": "2026-12-20T00:00:00Z"}
    receipt = {
        "version": 1,
        "media_version": 1,
        "kind": "action.received",
        "trajectory_id": "run",
        "action_id": "nested",
        "output": [part],
        # Outside the allowlist even though it looks like a reference.
        "metadata": {"source": {"uri": "file:///private_canary"}},
    }
    rows = [
        {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "events"}},
        {
            "type": "event",
            "trajectory_id": "run",
            "event": {**event, "event_id": "a", "trajectory": {"agent": {"name": "test"}}},
        },
        {
            "type": "event",
            "trajectory_id": "run",
            "event": {**event, "event_id": "b", "step": step},
        },
        {"type": "extension", "extension": {"namespace": "ai.fast-agent", "data": receipt}},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _update_receipt_part(path: Path, **fields: object) -> None:
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    rows[-1]["extension"]["data"]["output"][0].update(fields)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_only_explicit_verification_reads_blobs(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    path = _trace(tmp_path, _source())
    before = load_trace(path)
    assert main(["verify-media", str(path)]) == 2
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(_DATA)
    assert before == load_trace(path)
    assert main(["verify-media", str(path)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {
        "inline": 0,
        "blobs": 3,
        "unique_blobs": 1,
        "unavailable": 0,
    }
    assert _DIGEST not in captured.err
    blob.write_bytes(b"X" * len(_DATA))
    assert main(["verify-media", str(path)]) == 2


@pytest.mark.parametrize(
    "uri", ["../private_canary", "https://private_canary", "file:///private_canary"]
)
def test_reject_noncanonical_locator(tmp_path: Path, uri: str, capsys: pytest.CaptureFixture[str]):
    path = _trace(tmp_path, {**_source(), "uri": uri})
    assert main(["verify-media", str(path)]) == 2
    out, err = capsys.readouterr()
    assert not out
    assert "private_canary" not in err
    assert str(tmp_path) not in err


def test_reject_links_even_with_valid_bytes(tmp_path: Path):
    path = _trace(tmp_path, _source())
    blob = tmp_path / _URI
    original = tmp_path / "private"
    original.write_bytes(_DATA)
    blob.parent.mkdir(parents=True)
    blob.symlink_to(original)
    assert main(["verify-media", str(path)]) == 2
    blob.unlink()
    os.link(original, blob)
    assert main(["verify-media", str(path)]) == 2


def test_inline_bytes_and_missing_payload(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    source = {"media_type": "image/png", "uri": "data:image/png;base64,YWJj"}
    assert main(["verify-media", str(_trace(tmp_path, source))]) == 0
    assert json.loads(capsys.readouterr().out)["inline"] == 3
    assert main(["verify-media", str(_trace(tmp_path, {**_source(), **source}))]) == 2
    descriptor = _source()
    descriptor.pop("uri")
    assert main(["verify-media", str(_trace(tmp_path, descriptor))]) == 2
    assert json.loads(capsys.readouterr().out)["unavailable"] == 3


def test_inline_receipt_kind_must_match_mime(tmp_path: Path):
    source = {"media_type": "image/png", "uri": "data:image/png;base64,YWJj"}
    path = _trace(tmp_path, source)
    _update_receipt_part(path, type="audio")
    trace = load_trace(path)
    assert trace.v2_media
    (receipt,) = (group for group in trace.v2_media.groups if group.owner == "action.received")
    assert receipt.parts[0].source.verification == "invalid_inline"
    assert main(["verify-media", str(path)]) == 2


def test_verification_keeps_strict_retention_check_for_inline(tmp_path: Path):
    source = {"media_type": "image/png", "uri": "data:image/png;base64,YWJj"}
    path = _trace(tmp_path, source)
    _update_receipt_part(path, extensions={"ai.fast-agent": {"version": 1, "retention": "other"}})
    assert main(["verify-media", str(path)]) == 2


def test_normal_report_counts_references_without_fetching_or_exposing_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = _trace(tmp_path, _source())
    assert main([str(path), "--format", "json"]) == 0
    out = capsys.readouterr().out
    assert _DIGEST not in out and "private_canary" not in out
    (item,) = json.loads(out)["inputs"]
    media = item["atif_v2"]["media"]
    assert media["occurrences"] == 3
    assert media["inline_verified"] == 0
    assert media["provider_reports"] == 0


@pytest.mark.parametrize(
    "metadata", [{"retention": "inline"}, {"retention": "digest_only"}, {"media_version": 2}]
)
def test_inconsistent_or_unsupported_part_markers(tmp_path: Path, metadata: Doc):
    path = _trace(tmp_path, _source())
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(_DATA)
    _update_receipt_part(path, extensions={"ai.fast-agent": {"version": 1, **metadata}})
    assert main(["verify-media", str(path)]) == 2
