"""Project explicit ATIF v2 content without opening media references or replay fields."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from atif_scan.data.content import content
from atif_scan.data.jsonval import as_list, as_object, as_str, compact_json
from atif_scan.data.model import Content

from .v2_media import inline_media

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject


def _part(part: JsonObject) -> Content:
    match part.get("type"):
        case "text":
            text = as_str(part.get("text"))
            value = content(text) if text is not None else Content(understood=False)
        case "reasoning":
            # An opaque signature is not reasoning text or a usable substitute.
            text = as_str(as_object(part.get("reasoning")).get("text"))
            value = content(text) if text is not None else Content(understood=False)
        case "data":
            data = part.get("data")
            text = compact_json(data) if isinstance(data, dict) else None
            value = Content(text) if text is not None else Content(understood=False)
        case "image" | "audio" | "video" | "document":
            if (media := inline_media(part)) is None:
                value = Content(media=True)
            else:
                value = Content(media=True, media_ids=(media.digest,), media_bytes=len(media.data))
        case _:
            value = Content(understood=False)
    return replace(value, understood=False) if part.get("modified_fields") else value


def combine(parts: list[Content]) -> Content:
    media = [p for p in parts if p.media]
    identified = all(p.media_ids for p in media)
    return Content(
        "\n".join(p.text for p in parts if p.text),
        all(p.understood for p in parts),
        bool(media),
        tuple(digest for p in media for digest in p.media_ids) if identified else (),
        media_bytes=sum(p.media_bytes for p in media) if identified else 0,
    )


def step_content(step: JsonObject) -> tuple[Content, Content]:
    message: list[Content] = []
    reasoning: list[Content] = []
    for value in as_list(step.get("content")):
        part = as_object(value)
        match part.get("type"):
            case "action":
                continue
            case "reasoning":
                reasoning.append(_part(part))
            case _:
                message.append(_part(part))
    return combine(message), combine(reasoning)


def output_content(output: object) -> Content:
    return (
        combine([_part(as_object(value)) for value in as_list(output)])
        if isinstance(output, list)
        else Content(understood=False)
    )


def has_gap(value: Content) -> bool:
    return not value.understood or (value.media and not value.media_ids)
