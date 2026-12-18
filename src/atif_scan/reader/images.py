"""Only v2 step and action content is eligible for opt-in image transcription."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..data.jsonval import as_list, as_object, as_str
from ..data.media import text_media
from .projection import project
from .v2 import decode
from .v2_content import inline_media

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ..data.jsonval import JsonObject
    from ..data.media import Media


def _parts(values: object) -> Iterator[Media]:
    for value in as_list(values):
        part = as_object(value)
        if part.get("type") == "text":
            yield from text_media(as_str(part.get("text")) or "")
        elif media := inline_media(part):
            yield media


def visible_media(data: bytes) -> Iterator[Media]:
    records, info, _ = decode(data)
    trace = project(records, rollups_derived=info.kind == "events")
    # Never send arbitrary data URIs from metadata, orphan receipts or extensions.
    allowed = set()
    for step in trace.steps:
        for field in (step.message, step.reasoning, *(o.content for o in step.observations)):
            allowed.update(field.media_ids)
    return (media for media in _candidates(records) if media.digest in allowed)


def _candidates(records: list[JsonObject]) -> Iterator[Media]:
    for record in records:
        if record.get("type") == "step":
            step = as_object(record.get("step"))
            yield from _parts(step.get("content"))
            for action in as_list(step.get("actions")):
                yield from _parts(as_object(action).get("output"))
        elif record.get("type") == "extension":
            yield from _extension_media(as_object(record.get("extension")))


def _extension_media(extension: JsonObject) -> Iterator[Media]:
    data = as_object(extension.get("data"))
    if extension.get("namespace") != "ai.fast-agent" or data.get("version") != 1:
        return
    if data.get("kind") == "action.received":
        yield from _parts(data.get("output"))
    elif data.get("kind") in ("tool_observation", "synthetic_final"):
        yield from _parts(data.get("content"))
        for result in as_object(data.get("results")).values():
            yield from _parts(as_object(result).get("output"))
