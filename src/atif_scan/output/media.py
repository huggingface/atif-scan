"""Allowlisted counts only. Do not expose MIME, identifiers, URLs or raw observations."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..data.jsonval import Doc
    from ..data.v2_media import V2Media


def media_counts(media: V2Media) -> Doc:
    parts = [
        part
        for group in media.groups
        if group.owner in ("step", "action", "action.received") and not group.copied
        for part in group.parts
    ]
    staged = [part for g in media.groups if g.owner == "tool_media" for part in g.parts]
    providers = [attempt for attempt in media.attempts if attempt.stage == "provider"]
    return {
        "occurrences": len(parts),
        "inline_verified": sum(p.source.verification == "verified" for p in parts),
        "blob_references": sum(p.source.retention == "blob" for p in (*parts, *staged)),
        "staged": len(staged),
        "provider_reports": len(providers),
        "incomplete_reports": sum(a.coverage != "complete" for a in providers),
        "request_omissions": sum(d.action == "omitted" for a in providers for d in a.decisions),
        "gaps": list(media.gaps),
    }
