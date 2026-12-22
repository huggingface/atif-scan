"""Offline verification, separate from projection or any model call."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from typing import TYPE_CHECKING

import pytest
from test_v2_media import _extension, _part, _step, _text, _wire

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
    assert media["occurrences"] == media["blob_references"] == 3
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


def _staged(**fields: object) -> Doc:
    return {
        "index": 0,
        "origin": "attach_media",
        "action_id": "attach",
        "occurrence_id": "staged-1",
        "ordinal": 1,
        "source_kind": "inline",
        "mime_type": "image/png",
        "sha256": _DIGEST,
        "size_bytes": len(_DATA),
        "retention": "blob",
        "source": _source(),
        **fields,
    }


@pytest.mark.parametrize("folded", [False, True])
def test_staged_blobs_are_references_not_native_parts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    folded: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    path = tmp_path / ("run.atif.jsonl" if folded else "run.atif-e.jsonl")
    native = _part("native", source=_source(), retention="blob")
    media = [_staged(), _staged(index=1, ordinal=2, occurrence_id="staged-2")]
    staged = _extension("tool_media", media_version=1, count=2, media=media)
    path.write_bytes(_wire(_step("user", native), staged, folded=folded))
    trace = load_trace(path)
    assert trace.v2_media and not trace.v2_media.gaps
    user, group = trace.v2_media.groups
    assert user.owner == "step" and group.owner == "tool_media" and group.step is None
    assert group.coverage == "complete" and len(group.parts) == 2
    first = group.parts[0]
    assert (first.batch_index, first.ordinal, first.origin) == (0, 1, "attach_media")
    assert first.source.retention == "blob" and first.source.source_kind == "inline"
    assert first.source.declared_sha256 == _DIGEST and first.source.verified_sha256 is None
    assert not trace.steps[0].message.media_ids
    assert main([str(path), "--format", "json"]) == 0
    out = capsys.readouterr().out
    assert _DIGEST not in out and "staged-1" not in out
    counts = json.loads(out)["inputs"][0]["atif_v2"]["media"]
    assert counts["occurrences"] == 1 and counts["staged"] == 2
    assert counts["blob_references"] == 3 and counts["inline_verified"] == 0
    # Enough budget for one payload, not for verifying duplicate references separately.
    monkeypatch.setattr("atif_scan.reader.verify_media.MAX_BYTES", len(_DATA))
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(_DATA)
    assert main(["verify-media", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "blobs": 3,
        "unique_blobs": 1,
        "inline": 0,
        "unavailable": 0,
    }


def test_staged_only_requires_safe_retained_bytes(tmp_path: Path):
    path = tmp_path / "run.atif-e.jsonl"
    staged = _extension("tool_media", media_version=1, count=1, media=[_staged()])
    path.write_bytes(_wire(_step("user", _text("test")), staged))
    assert main(["verify-media", str(path)]) == 2
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    original = tmp_path / "private"
    original.write_bytes(_DATA)
    blob.symlink_to(original)
    assert main(["verify-media", str(path)]) == 2
    blob.unlink()
    blob.write_bytes(b"X" * len(_DATA))
    assert main(["verify-media", str(path)]) == 2
    blob.write_bytes(_DATA)
    assert main(["verify-media", str(path)]) == 0


@pytest.mark.parametrize(
    "fields",
    [
        {"sha256": "a" * 64},
        {"size_bytes": True},
        {"size_bytes": len(_DATA) + 1},
        {"mime_type": "image/jpeg"},
        {"origin": "other"},
        {"source_kind": "url"},
        {"type": "image"},
        {"extensions": {"ai.fast-agent": {"retention": "blob"}}},
        {"retention": "digest_only"},
        {"source": None},
        {"source": {}},
        {"source": {**_source(), "uri": "../private_canary"}},
        {"source": {**_source(), "uri": "https://private_canary"}},
        {"source": {**_source(), "uri": "data:image/png;base64,YWJj"}},
        {"source": {**_source(), "digest": _DIGEST}},
        {"source": {**_source(), "filename": None}},
        {"source": {**_source(), "filename": ["private_canary"]}},
        {"source": {**_source(), "filename": "name", "path": "../private_canary"}},
    ],
)
def test_invalid_staged_blob_is_a_gap_not_a_payload(
    tmp_path: Path, fields: Doc, monkeypatch: pytest.MonkeyPatch
):
    def forbidden(*args: object) -> None:
        pytest.fail("invalid declaration reached blob reader")

    monkeypatch.setattr("atif_scan.reader.verify_media._check_blob", forbidden)
    path = tmp_path / "run.atif-e.jsonl"
    staged = _extension("tool_media", media_version=1, count=1, media=[_staged(**fields)])
    path.write_bytes(_wire(_step("user", _text("test")), staged))
    trace = load_trace(path)
    assert trace.v2_media and "v2_staged_blob_invalid" in trace.v2_media.gaps
    (group,) = trace.v2_media.groups
    assert group.coverage == "partial" and group.parts[0].source.retention is None
    assert main(["verify-media", str(path)]) == 2


@pytest.mark.parametrize(
    "version", [{}, {"media_version": 2}, {"media_version": 1, "version": True}]
)
def test_staged_blob_requires_supported_versions(tmp_path: Path, version: Doc):
    path = tmp_path / "run.atif-e.jsonl"
    staged = _extension("tool_media", count=1, media=[_staged()], **version)
    path.write_bytes(_wire(_step("user", _text("test")), staged))
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(_DATA)
    assert main(["verify-media", str(path)]) == 2


def test_non_payload_descriptors_never_own_blobs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    path = tmp_path / "run.atif-e.jsonl"
    transform = {"before": _staged(), "after": _staged()}
    legacy = _staged(retention="digest_only", transforms=[transform], preview=_staged())
    legacy["source"].pop("uri")
    flat = _staged(retention="digest_only")
    flat.pop("source")
    url = _staged(source_kind="url", retention="digest_only", source={"uri": "https://private"})
    foreign = _extension("tool_media", media_version=1, count=1, media=[_staged()])
    foreign["extension"]["namespace"] = "com.example"
    path.write_bytes(
        _wire(
            _step("user", _text("test")),
            _extension("tool_media", count=3, media=[legacy, flat, url]),
            _extension("media.transform", media_version=1, **transform),
            _extension("model.input_transform", media_version=1, decisions=[transform]),
            _extension("media.generated", media_version=1, media=[_staged(preview=_staged())]),
            foreign,
        )
    )
    assert main(["verify-media", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "blobs": 0,
        "unique_blobs": 0,
        "inline": 0,
        "unavailable": 0,
    }
    assert main([str(path), "--format", "json"]) == 0
    counts = json.loads(capsys.readouterr().out)["inputs"][0]["atif_v2"]["media"]
    assert counts["blob_references"] == counts["occurrences"] == 0
    assert counts["staged"] == 3


@pytest.mark.parametrize("folded", [False, True])
def test_extract_staged_and_inline_by_digest_not_filename(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], folded: bool
):
    path = tmp_path / ("run.atif.jsonl" if folded else "run.atif-e.jsonl")
    source = {**_source(), "filename": "../private_canary.html"}
    staged = _extension("tool_media", media_version=1, count=1, media=[_staged(source=source)])
    pdf = {
        "media_type": "application/pdf",
        "uri": "data:application/pdf;base64,YWJj",
        "filename": "https://private_canary/secret.exe",
    }
    inline = _part("pdf", kind="document", source=pdf)
    path.write_bytes(_wire(_step("user", inline), staged, folded=folded))
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(_DATA)
    result = tmp_path / "private"
    assert main([str(path), "--format", "json"]) == 0
    out = capsys.readouterr().out
    assert "private_canary" not in out
    counts = json.loads(out)["inputs"][0]["atif_v2"]["media"]
    assert counts["blob_references"] == counts["staged"] == counts["inline_verified"] == 1
    assert main(["verify-media", str(path)]) == 0
    verified = capsys.readouterr()
    assert not result.exists()
    assert main(["verify-media", str(path), "--extract", str(result)]) == 0
    extracted = capsys.readouterr()
    assert extracted == verified
    assert json.loads(extracted.out) == {
        "blobs": 1,
        "unique_blobs": 1,
        "inline": 1,
        "unavailable": 0,
    }
    assert not extracted.err
    assert stat.S_IMODE(result.stat().st_mode) == 0o700
    assert {p.name: p.read_bytes() for p in result.iterdir()} == {
        f"{_DIGEST}.png": _DATA,
        f"{hashlib.sha256(b'abc').hexdigest()}.pdf": b"abc",
    }
    assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in result.iterdir())
    assert not (tmp_path / "private_canary.html").exists()


@pytest.mark.parametrize(
    ("mime", "suffix"),
    [("image/png", "png"), ("image/jpeg", "jpg"), ("image/x-private", "bin")],
)
def test_extract_deduplicates_native_and_receipt_metadata(
    tmp_path: Path, mime: str, suffix: str, capsys: pytest.CaptureFixture[str]
):
    source = {**_source(), "media_type": mime, "filename": "private_canary.exe"}
    path = _trace(tmp_path, source)
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(_DATA)
    result = tmp_path / "output"
    assert main(["verify-media", str(path), "--extract", str(result)]) == 0
    assert list(result.iterdir()) == [result / f"{_DIGEST}.{suffix}"]
    assert "private_canary" not in capsys.readouterr().out


def test_inline_and_blob_same_digest_still_checks_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data = base64.b64encode(_DATA).decode()
    inline = {**_source(), "uri": f"data:image/png;base64,{data}"}
    path = _trace(tmp_path, inline)
    # The same bytes are recorded with conflicting types. Never pick one by order.
    _update_receipt_part(path, source={**_source(), "media_type": "image/jpeg"})
    result = tmp_path / "out"
    command = ["verify-media", str(path), "--extract", str(result)]
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x" * len(_DATA))
    assert main(command) == 2
    assert not result.exists()
    blob.write_bytes(_DATA)
    monkeypatch.setattr("atif_scan.reader.verify_media.MAX_BYTES", len(_DATA))
    assert main(command) == 0
    assert list(result.iterdir()) == [result / f"{_DIGEST}.bin"]
    assert (result / f"{_DIGEST}.bin").read_bytes() == _DATA


@pytest.mark.parametrize("failure", ["unavailable", "filename", "url", "inline", "link"])
def test_late_verification_failure_never_creates_output(tmp_path: Path, failure: str):
    inline = {"media_type": "image/png", "uri": "data:image/png;base64,YWJj"}
    path = _trace(tmp_path, inline)
    source = _source()
    if failure == "unavailable":
        source.pop("uri")
    elif failure == "filename":
        source = {**inline, "filename": 3}
    elif failure == "url":
        source["uri"] = "https://private_canary"
    elif failure == "inline":
        source.update(inline)  # Mismatched digest.
    else:
        blob = tmp_path / _URI
        blob.parent.mkdir(parents=True)
        original = tmp_path / "original"
        original.write_bytes(_DATA)
        blob.symlink_to(original)
    _update_receipt_part(path, source=source)
    result = tmp_path / "out"
    assert main(["verify-media", str(path), "--extract", str(result)]) == 2
    assert not result.exists()


def test_extract_requires_new_directory_and_no_links(tmp_path: Path):
    source = {"media_type": "image/png", "uri": "data:image/png;base64,YWJj"}
    path = _trace(tmp_path, source)
    existing = tmp_path / "existing"
    existing.mkdir()
    link = tmp_path / "link"
    link.symlink_to(existing)
    for destination in (existing, link, link / "child", tmp_path / "missing" / "child", path):
        assert main(["verify-media", str(path), "--extract", str(destination)]) == 2
    assert not list(existing.iterdir())
    assert link.is_symlink()
    assert main(["verify-media", str(path)]) == 0


@pytest.mark.parametrize("limit", ["bytes", "files"])
def test_extract_combined_output_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str
):
    path = _trace(tmp_path, {"media_type": "image/png", "uri": "data:image/png;base64,YWJj"})
    _update_receipt_part(path, source=_source())
    blob = tmp_path / _URI
    blob.parent.mkdir(parents=True)
    blob.write_bytes(_DATA)
    if limit == "bytes":
        monkeypatch.setattr("atif_scan.reader.verify_media.MAX_BYTES", len(_DATA))
    else:
        monkeypatch.setattr("atif_scan.reader.media_files._MAX_FILES", 1)
    assert main(["verify-media", str(path)]) == 0
    result = tmp_path / "out"
    assert main(["verify-media", str(path), "--extract", str(result)]) == 2
    assert not result.exists()
