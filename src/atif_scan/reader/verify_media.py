"""Explicit local verification of v2 media. Never used by normal scans or transcription."""

from __future__ import annotations

import hashlib
import os
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..data.jsonval import as_list, as_object, as_str, count
from ..data.loader import MAX_BYTES
from .media_files import Extraction, open_directory
from .v2 import decode
from .v2_media import blob_identity, fast_agent_data, inline_media, staged_blob, valid_filename

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from ..data.jsonval import JsonObject

_MAX_RECORDING = MAX_BYTES
_MAX_BLOB = 64 * 1024 * 1024
_NAMESPACE = "ai.fast-agent"


@dataclass
class Verification:
    """Counts only. A hash claim never grants access to a stored transcript."""

    inline: int = 0
    blobs: int = 0
    unique_blobs: int = 0
    unavailable: int = 0


def _parts(values: object) -> Iterator[JsonObject]:
    for value in as_list(values):
        part = as_object(value)
        if part.get("type") in ("image", "audio", "video", "document"):
            yield part
        elif "source" in part:
            raise ValueError("ambiguous_source")


def _receipt(data: JsonObject) -> Iterator[JsonObject]:
    version = count(data.get("media_version", 1))
    if count(data.get("version")) != 1 or version != 1:
        raise ValueError("unsupported_receipt")
    if "output" in data and not isinstance(data["output"], list):
        raise ValueError("invalid_receipt_output")
    for part in _parts(data.get("output")):
        uri = as_str(as_object(part.get("source")).get("uri"))
        if uri and not uri.startswith("data:") and "media_version" not in data:
            raise ValueError("unversioned_blob")
        yield part


def _extension_parts(data: JsonObject) -> Iterator[JsonObject]:
    if data.get("kind") == "action.received":
        yield from _receipt(data)
    elif data.get("kind") == "tool_media":
        if "media" in data and not isinstance(data["media"], list):
            raise ValueError("invalid_staged_media")
        for item in as_list(data.get("media")):
            raw = as_object(item)
            if staged_blob(data, raw):
                yield raw


def _retained(records: list[JsonObject]) -> Iterator[JsonObject]:
    for record in records:
        if record.get("type") == "step":
            step = as_object(record.get("step"))
            yield from _parts(step.get("content"))
            for action in as_list(step.get("actions")):
                yield from _parts(as_object(action).get("output"))
        elif record.get("type") == "extension":
            yield from _extension_parts(fast_agent_data(record))
        elif record.get("type") == "session":
            extensions = as_object(as_object(record.get("session")).get("extensions"))
            if count(as_object(extensions.get(_NAMESPACE)).get("media_version", 1)) != 1:
                raise ValueError("unsupported_media_version")


def _check_blob(root: int, digest: str, size: int, buffer: bytearray | None) -> None:
    """Derive every child component from a validated digest, never from the URI."""
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = root
        for component in ("blobs", "sha256", digest[:2]):
            parent = os.open(component, directory, dir_fd=parent)
            stack.callback(os.close, parent)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(digest, flags, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise ValueError("unsafe_blob")
        actual = hashlib.sha256()
        remaining = size
        while remaining:
            chunk = os.read(fd, min(remaining, 65536))
            if not chunk:
                raise ValueError("short_blob")
            actual.update(chunk)
            if buffer is not None:
                buffer.extend(chunk)
            remaining -= len(chunk)
        if os.read(fd, 1) or actual.hexdigest() != digest:
            raise ValueError("blob_mismatch")


def _recording(root: int, name: str) -> list[JsonObject]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=root), "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise ValueError("not_regular")
        if metadata.st_size > _MAX_RECORDING:
            raise ValueError("trace_too_large")
        data = stream.read(_MAX_RECORDING + 1)
    if len(data) > _MAX_RECORDING:
        raise ValueError("trace_too_large")
    records, info, gaps = decode(data)
    if info.errors or "truncated_tail" in gaps or "replay_uncertain" in gaps:
        raise ValueError("invalid_recording")
    return records


def _source(part: JsonObject) -> tuple[JsonObject, str]:
    source = as_object(part.get("source"))
    metadata = as_object(as_object(part.get("extensions")).get(_NAMESPACE))
    if count(metadata.get("media_version", 1)) != 1:
        raise ValueError("unsupported_media_version")
    mime = as_str(source.get("media_type"))
    if not mime or not valid_filename(source):
        raise ValueError("invalid_source_metadata")
    uri = as_str(source.get("uri"))
    retention = "digest_only" if not uri else "inline" if uri.startswith("data:") else "blob"
    if metadata.get("retention", retention) != retention:
        raise ValueError("inconsistent_retention")
    return source, mime


def _verify_blob_once(
    root: int,
    source: JsonObject,
    mime: str,
    verified: dict[str, int],
    remaining: int,
    extraction: Extraction | None,
) -> int:
    """Charge the verification budget only for bytes not checked already."""
    digest, size = blob_identity(source)
    buffer = extraction.reserve(digest, mime, size) if extraction else None
    if digest in verified:
        if verified[digest] != size:
            raise ValueError("conflicting_size")
        return 0
    if size > min(remaining, _MAX_BLOB):
        raise ValueError("blob_budget")
    _check_blob(root, digest, size, buffer)
    verified[digest] = size
    return size


def _verify_inline(part: JsonObject, extraction: Extraction | None) -> None:
    media = inline_media(part)
    if media is None:
        raise ValueError("invalid_inline")
    if extraction:
        buffer = extraction.reserve(media.digest, media.mime, len(media.data))
        if buffer is not None:
            buffer.extend(media.data)


def _verify(root: int, records: list[JsonObject], extraction: Extraction | None) -> Verification:
    totals = Verification()
    verified: dict[str, int] = {}
    remaining = MAX_BYTES
    for part in _retained(records):
        source, mime = _source(part)
        uri = as_str(source.get("uri"))
        if not uri:
            totals.unavailable += 1
        elif uri.startswith("data:"):
            _verify_inline(part, extraction)
            totals.inline += 1
        else:
            remaining -= _verify_blob_once(root, source, mime, verified, remaining, extraction)
            totals.blobs += 1
    totals.unique_blobs = len(verified)
    return totals


def verify_media(path: Path, *, extract: Path | None = None) -> Verification:
    """Verify local v2 payloads before optionally writing a fresh private directory."""
    extraction = Extraction(MAX_BYTES) if extract is not None else None
    root = open_directory(path.parent)
    try:
        totals = _verify(root, _recording(root, path.name), extraction)
    finally:
        os.close(root)
    if extraction and extract is not None and not totals.unavailable:
        extraction.publish(extract)
    return totals
