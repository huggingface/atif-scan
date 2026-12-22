"""Local no-follow file access and opt-in private output for verify-media only."""

from __future__ import annotations

import os
from contextlib import ExitStack
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

_MAX_FILES = 4096
# Deliberately not mimetypes: no platform lookups or arbitrary active content suffixes.
_SUFFIX = {
    "application/pdf": ".pdf",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/webm": ".webm",
    "audio/x-wav": ".wav",
    "image/avif": ".avif",
    "image/gif": ".gif",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
}


def open_directory(path: Path) -> int:
    """Pin the caller-selected directory, refusing symlinks even in ancestors."""
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
        raise ValueError("no_safe_local_reader")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    absolute = path.absolute()
    directory = os.open(absolute.anchor, flags)
    try:
        for component in absolute.parts[1:]:
            child = os.open(component, flags, dir_fd=directory)
            os.close(directory)
            directory = child
    except OSError:
        os.close(directory)
        raise
    return directory


class Extraction:
    """Buffer the exact bytes being checked; never re-open a payload after verification."""

    def __init__(self, budget: int) -> None:
        self._remaining = budget
        self._payloads: dict[str, bytearray] = {}
        self._suffixes: dict[str, str] = {}

    def reserve(self, digest: str, media_type: str, size: int) -> bytearray | None:
        """Return a buffer only for the first occurrence of a validated digest."""
        suffix = _SUFFIX.get(media_type.lower(), ".bin")
        if digest in self._payloads:
            if suffix != self._suffixes[digest]:
                self._suffixes[digest] = ".bin"
            return None
        if len(self._payloads) >= _MAX_FILES or size > self._remaining:
            raise ValueError("extraction_budget")
        self._remaining -= size
        self._suffixes[digest] = suffix
        self._payloads[digest] = payload = bytearray()
        return payload

    def publish(self, destination: Path) -> None:
        """Create exclusively after all verification succeeds. Undo failed writes."""
        with ExitStack() as stack, ExitStack() as rollback:
            parent = open_directory(destination.parent)
            stack.callback(os.close, parent)
            os.mkdir(destination.name, mode=0o700, dir_fd=parent)
            rollback.callback(os.rmdir, destination.name, dir_fd=parent)
            directory = os.open(
                destination.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent
            )
            stack.callback(os.close, directory)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            for digest, payload in self._payloads.items():
                name = digest + self._suffixes[digest]
                fd = os.open(name, flags, 0o600, dir_fd=directory)
                rollback.callback(os.unlink, name, dir_fd=directory)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
            rollback.pop_all()
