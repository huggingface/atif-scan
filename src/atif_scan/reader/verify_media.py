"""Explicit local verification of v2 media. Never used by normal scans or transcription."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..data.jsonval import as_list, as_object, as_str, count
from ..data.loader import MAX_BYTES, read_bytes
from .v2 import decode
from .v2_media import inline_media

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from ..data.jsonval import JsonObject

_MAX_BLOB = 64 * 1024 * 1024
_NAMESPACE = "ai.fast-agent"
_DIGEST = re.compile("urn:sha256:([0-9a-f]{64})")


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


def _receipt(extension: JsonObject) -> Iterator[JsonObject]:
    data = as_object(extension.get("data"))
    if extension.get("namespace") != _NAMESPACE or data.get("kind") != "action.received":
        return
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


def _retained(records: list[JsonObject]) -> Iterator[JsonObject]:
    for record in records:
        if record.get("type") == "step":
            step = as_object(record.get("step"))
            yield from _parts(step.get("content"))
            for action in as_list(step.get("actions")):
                yield from _parts(as_object(action).get("output"))
        elif record.get("type") == "extension":
            yield from _receipt(as_object(record.get("extension")))
        elif record.get("type") == "session":
            extensions = as_object(as_object(record.get("session")).get("extensions"))
            if count(as_object(extensions.get(_NAMESPACE)).get("media_version", 1)) != 1:
                raise ValueError("unsupported_media_version")


def _check_blob(root: Path, digest: str, size: int) -> None:
    """Derive every child component from a validated digest, never from the URI."""
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
        raise ValueError("no_safe_local_reader")
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open(root, directory)
        stack.callback(os.close, parent)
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
            remaining -= len(chunk)
        if os.read(fd, 1) or actual.hexdigest() != digest:
            raise ValueError("blob_mismatch")


def _blob_identity(uri: str, source: JsonObject) -> tuple[str, int]:
    match = _DIGEST.fullmatch(as_str(source.get("digest")) or "")
    size = count(source.get("size_bytes"))
    if not match or size is None or size > _MAX_BLOB:
        raise ValueError("incomplete_blob")
    digest = match.group().removeprefix("urn:sha256:")
    if uri != f"blobs/sha256/{digest[:2]}/{digest}":
        raise ValueError("unsupported_locator")
    return digest, size


def _recording(path: Path) -> list[JsonObject]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("not_regular")
    records, info, gaps = decode(read_bytes(path))
    if info.errors or "truncated_tail" in gaps or "replay_uncertain" in gaps:
        raise ValueError("invalid_recording")
    return records


def _source(part: JsonObject) -> JsonObject:
    source = as_object(part.get("source"))
    metadata = as_object(as_object(part.get("extensions")).get(_NAMESPACE))
    if count(metadata.get("media_version", 1)) != 1:
        raise ValueError("unsupported_media_version")
    if not as_str(source.get("media_type")):
        raise ValueError("missing_media_type")
    uri = as_str(source.get("uri"))
    retention = "digest_only" if not uri else "inline" if uri.startswith("data:") else "blob"
    if metadata.get("retention", retention) != retention:
        raise ValueError("inconsistent_retention")
    return source


def _verify_blob_once(
    root: Path, uri: str, source: JsonObject, verified: dict[str, int], remaining: int
) -> int:
    """Charge the verification budget only for bytes not checked already."""
    digest, size = _blob_identity(uri, source)
    if digest in verified:
        if verified[digest] != size:
            raise ValueError("conflicting_size")
        return 0
    if size > remaining:
        raise ValueError("blob_budget")
    _check_blob(root, digest, size)
    verified[digest] = size
    return size


def verify_media(path: Path) -> Verification:
    """Check consolidated occurrences (replaying journals), bounded by the scanner byte cap."""
    records = _recording(path)
    totals = Verification()
    verified: dict[str, int] = {}
    remaining = MAX_BYTES
    for part in _retained(records):
        source = _source(part)
        uri = as_str(source.get("uri"))
        if not uri:
            totals.unavailable += 1
        elif uri.startswith("data:"):
            if inline_media(part) is None:
                raise ValueError("invalid_inline")
            totals.inline += 1
        else:
            remaining -= _verify_blob_once(path.parent, uri, source, verified, remaining)
            totals.blobs += 1
    totals.unique_blobs = len(verified)
    return totals
