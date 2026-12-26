"""Narrow fast-agent canonical comparisons, never replacements for recorded input."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from atif_scan.data.jsonval import as_object, as_str, count, is_object
from atif_scan.data.model import Channel
from atif_scan.data.tools import classify

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject

_PRAGMA = "# @shell:"
_MAX_OPTIONS_CHARS = 4096  # Bound the extra JSON parse inside a command.
_MAX_TIMEOUT = 600  # fast-agent freeform shell, seconds


def _unique_options(pairs: list[tuple[str, object]]) -> JsonObject:
    options = dict(pairs)
    if len(options) != len(pairs):
        raise ValueError("duplicate shell option")
    return options


def _shell_options(text: str) -> bool:
    try:
        options: object = json.loads(text, object_pairs_hook=_unique_options)
    except (ValueError, RecursionError):
        return False
    if not is_object(options) or options.keys() - {"background", "timeout", "workdir"}:
        return False
    background = options.get("background", False)
    if not isinstance(background, bool) or not isinstance(options.get("workdir", ""), str):
        return False
    timeout = count(options.get("timeout"))
    return "timeout" not in options or (
        not background and timeout is not None and 0 < timeout <= _MAX_TIMEOUT
    )


def _terminal(raw: JsonObject, value: str) -> bool:
    # Only a lone input is recorded as a freeform command. Check the whole
    # remainder, not just a suffix or a command found inside the options.
    text = as_str(raw.get("input"))
    if text is None or raw.keys() != {"input"}:
        return False
    first, _, body = text.partition("\n")
    first = first.strip()
    if body != value or not first.startswith(_PRAGMA):
        return False
    options = first[len(_PRAGMA) :]
    return len(options) <= _MAX_OPTIONS_CHARS and _shell_options(options)


def _read_path(raw: JsonObject, value: str) -> bool:
    # read_text_file trims the path before resolving it. Do not resolve or
    # relativize paths here, or excuse competing path arguments.
    path = as_str(raw.get("path"))
    return (
        path is not None
        and path.strip() == value
        # Trimming must not change how the argument is classified.
        and classify("path", value) == (Channel.PATH, value)
        and raw.keys() <= {"path", "line", "limit"}
        and all(count(raw[key]) for key in ("line", "limit") if key in raw)
    )


def equivalent_target(action: JsonObject, raw: JsonObject, kind: str, value: str) -> bool:
    """Recognize two producer rewrites while retaining only the original evidence."""
    exporter = as_object(as_object(action.get("extensions")).get("ai.fast-agent"))
    if count(exporter.get("version")) != 1 or not value.strip() or value == "[redacted]":
        return False
    if any(key.startswith("arguments") for key in as_object(action.get("modified_fields"))):
        return False
    if kind == "shell_command" and action.get("name") == "terminal":
        return _terminal(raw, value)
    return kind == "file_read" and action.get("name") == "read_text_file" and _read_path(raw, value)
