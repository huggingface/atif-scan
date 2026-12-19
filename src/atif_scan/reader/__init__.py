"""Public file/bytes readers. Keep the SDK off the v1 and analysis paths."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ..data import loader
from ..data.jsonval import as_object

if TYPE_CHECKING:
    from pathlib import Path

    from ..data.model import Trace


def is_v2(data: bytes) -> bool:
    """Match the two v2 first-record signatures, independent of file extension."""
    if data.startswith(b"\x1f\x8b"):
        return True  # let the bounded SDK decoder inspect the compressed stream
    end = data.find(b"\n")
    # Do not copy and parse a large minified single-line v1 trace twice.
    if end in (-1, len(data) - 1) and b'"steps"' in data:
        return False
    first = data if end < 0 else data[:end]
    try:
        record = as_object(json.loads(first))
    except (ValueError, RecursionError):
        return False
    return record.get("type") in ("meta", "event")


def load_bytes(data: bytes) -> Trace:
    if len(data) > loader.MAX_BYTES:
        raise loader.TraceError("trace_too_large")
    if not is_v2(data):
        return loader.load_bytes(data)

    from .v2 import read  # noqa: PLC0415 - SDK is only needed on the v2 path

    return read(data)


def load_trace(path: Path) -> Trace:
    return load_bytes(loader.read_bytes(path))
