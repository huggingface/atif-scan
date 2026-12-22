"""Read allowlisted media descriptors; never follow a reference or report a locator."""

from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from atif_scan.data.jsonval import as_list, as_object, as_str, count, is_object
from atif_scan.data.media import Media
from atif_scan.data.v2_media import (
    MediaAttempt,
    MediaDecision,
    MediaGroup,
    MediaPart,
    MediaScope,
    MediaSource,
    MediaTransform,
    MediaTransformRecord,
    V2Media,
)

if TYPE_CHECKING:
    from atif_scan.data.jsonval import JsonObject
    from atif_scan.data.v2_media import (
        Coverage,
        Disposition,
        GroupOwner,
        MediaKind,
        MediaPosition,
        Retention,
        SourceKind,
    )

_NAMESPACE = "ai.fast-agent"
_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}")
_MIME = re.compile(r"[a-z0-9][a-z0-9!#$&^_.+-]{0,126}/[a-z0-9][a-z0-9!#$&^_.+-]{0,126}")
_HASH = re.compile(r"[0-9a-f]{64}")
_DATA_URI = re.compile(r"data:([^;,]+);base64,([A-Za-z0-9+/]*={0,2})", re.ASCII)
_SHA_PREFIX = "urn:sha256:"


def _token(value: object) -> str | None:
    text = as_str(value)
    return text if text is not None and _TOKEN.fullmatch(text) else None


def _mime(value: object) -> str | None:
    text = (as_str(value) or "").lower()
    return text if _MIME.fullmatch(text) else None


def _sha(value: object, *, urn: bool = False) -> str | None:
    text = as_str(value) or ""
    if urn and not text.startswith(_SHA_PREFIX):
        return None
    text = text.removeprefix(_SHA_PREFIX)
    return text if _HASH.fullmatch(text) else None


def _kind(value: object) -> MediaKind | None:
    if value in ("image", "audio", "video", "document") and isinstance(value, str):
        return cast("MediaKind", value)
    return None


def _kind_for_mime(mime: str | None) -> MediaKind | None:
    return (_kind(mime.split("/", 1)[0]) or "document") if mime else None


def supported_media_version(data: JsonObject) -> bool:
    """Historic fast-agent records either predate media_version or use version 1."""
    return "media_version" not in data or count(data.get("media_version")) == 1


def _part_extension(part: JsonObject) -> JsonObject:
    data = as_object(as_object(part.get("extensions")).get(_NAMESPACE))
    return data if count(data.get("version")) == 1 and supported_media_version(data) else {}


def _retention(value: object) -> Retention | None:
    if value in ("inline", "blob", "digest_only") and isinstance(value, str):
        return cast("Retention", value)
    return None


def _source_kind(value: object) -> SourceKind:
    if value in ("inline", "url", "file", "reference", "digest_only") and isinstance(value, str):
        return cast("SourceKind", value)
    return "unknown"


def _inline(part: JsonObject, source: JsonObject, mime: str | None) -> Media | None:
    uri = as_str(source.get("uri"))
    if not uri or not mime or _kind(part.get("type")) != _kind_for_mime(mime):
        return None
    match = _DATA_URI.fullmatch(uri)
    if not match or _mime(match[1]) != mime:
        return None
    try:
        payload = base64.b64decode(match[2], validate=True)
    except ValueError:
        return None
    digest = hashlib.sha256(payload).hexdigest()
    return Media(digest, mime, payload) if _claims_match(source, digest, len(payload)) else None


def _claims_match(source: JsonObject, digest: str, size: int) -> bool:
    return ("size_bytes" not in source or count(source["size_bytes"]) == size) and (
        "digest" not in source or _sha(source["digest"], urn=True) == digest
    )


def valid_filename(source: JsonObject) -> bool:
    """ATIF filename is optional string metadata. Never retain or resolve it."""
    return "filename" not in source or as_str(source["filename"]) is not None


def inline_media(part: JsonObject) -> Media | None:
    """Decode only exact inline media whose MIME, declared size and digest agree."""
    if _kind(part.get("type")) is None:
        return None
    retention = _retention(_part_extension(part).get("retention"))
    if retention in ("blob", "digest_only"):
        return None
    source = as_object(part.get("source"))
    if not valid_filename(source):
        return None
    return _inline(part, source, _mime(source.get("media_type")))


def _blob_uri(digest: str) -> str:
    return f"blobs/sha256/{digest[:2]}/{digest}"


def blob_identity(source: JsonObject) -> tuple[str, int]:
    """Recognize only the exact digest-derived locator; never use it to open a file."""
    digest = _sha(source.get("digest"), urn=True)
    size = count(source.get("size_bytes"))
    if not digest or size is None or source.get("uri") != _blob_uri(digest):
        raise ValueError("invalid_blob_reference")
    return digest, size


def _staged_owner(raw: JsonObject) -> bool:
    return (
        raw.get("origin") == "attach_media"
        and raw.get("source_kind") == "inline"
        and count(raw.get("index")) is not None
        and count(raw.get("ordinal")) is not None
        and bool(as_str(raw.get("action_id")))
        and bool(as_str(raw.get("occurrence_id")))
        and "type" not in raw
        and "extensions" not in raw
    )


def staged_blob(data: JsonObject, raw: JsonObject) -> bool:
    """Validate a direct tool_media.media[] claim, never a preview or transform."""
    source = as_object(raw.get("source"))
    if not valid_filename(source):
        raise ValueError("invalid_staged_filename")
    if raw.get("retention") != "blob":
        # Historical digest observations (including nested sources) own no bytes.
        uri = as_str(source.get("uri")) or ""
        if (
            source.get("retention") == "blob"
            or uri.startswith("blobs/")
            or ("uri" in source and raw.get("source_kind") == "inline")
        ):
            raise ValueError("inconsistent_staged_retention")
        return False
    if count(data.get("version")) != 1 or count(data.get("media_version")) != 1:
        raise ValueError("unsupported_staged_blob")
    required = {"media_type", "digest", "size_bytes", "uri"}
    if not _staged_owner(raw) or source.keys() - {"filename"} != required:
        raise ValueError("invalid_staged_blob")
    digest, size = blob_identity(source)
    if (
        not _mime(source["media_type"])
        or raw.get("mime_type") != source["media_type"]
        or raw.get("sha256") != digest
        or count(raw.get("size_bytes")) != size
    ):
        raise ValueError("inconsistent_staged_blob")
    return True


def _native_source(part: JsonObject, retention: Retention | None) -> MediaSource:
    source = as_object(part.get("source"))
    if not valid_filename(source):
        return MediaSource()
    uri = as_str(source.get("uri")) or ""
    sha = _sha(source.get("digest"), urn=True)
    if uri.startswith("data:"):
        kind: SourceKind = "inline"
    elif uri:
        kind = "url" if uri.startswith(("https://", "http://")) else "reference"
        # Native parts need no fast-agent extension to reference the same sibling blob.
        if sha and uri == _blob_uri(sha) and retention is None:
            retention = "blob"
    else:
        kind = "digest_only" if sha else "unknown"
    metadata = MediaSource(
        mime_type=_mime(source.get("media_type")),
        declared_sha256=sha,
        declared_size_bytes=count(source.get("size_bytes")),
        source_kind=kind,
        retention=retention or _retention(kind),
    )
    if kind != "inline":
        return metadata
    verified = inline_media(part)
    if verified is None:
        return replace(metadata, verification="invalid_inline")
    return replace(
        metadata,
        verified_sha256=verified.digest,
        verified_size_bytes=len(verified.data),
        verification="verified",
    )


def _descriptor(value: object, *, prefix: str = "") -> MediaSource | None:
    """A producer observation, not actual payload. Ignore even inline URIs here."""
    raw = as_object(value)
    source = as_object(raw.get("source"))
    fields = source if source else raw
    mime = _mime(fields.get(prefix + "media_type")) or _mime(fields.get(prefix + "mime_type"))
    sha = _sha(fields.get(prefix + "digest"), urn=True) or _sha(fields.get(prefix + "sha256"))
    size = count(fields.get(prefix + "size_bytes"))
    kind = _source_kind(fields.get(prefix + "source_kind", raw.get(prefix + "source_kind")))
    if mime is None and sha is None and size is None and kind == "unknown":
        return None
    retention = _retention(fields.get("retention", raw.get("retention")))
    return MediaSource(
        mime_type=mime,
        declared_sha256=sha,
        declared_size_bytes=size,
        source_kind="digest_only" if kind == "unknown" and sha else kind,
        retention=retention or ("digest_only" if sha else None),
        declared_mime_type=_mime(raw.get(prefix + "declared_mime_type")),
        width=count(raw.get(prefix + "width")),
        height=count(raw.get(prefix + "height")),
    )


def _transform(raw: JsonObject) -> MediaTransform:
    return MediaTransform(
        stage=_token(raw.get("stage")),
        operation=_token(raw.get("operation")),
        reason=_token(raw.get("reason")),
        before=_descriptor(raw.get("before")),
        after=_descriptor(raw.get("after")),
        changes=tuple(name for v in as_list(raw.get("changes")) if (name := _token(v))),
    )


def _transforms(raw: JsonObject) -> tuple[MediaTransform, ...]:
    return tuple(_transform(item) for item in as_list(raw.get("transforms")) if is_object(item))


def _part(raw: JsonObject, ordinal: int, kind: MediaKind) -> MediaPart:
    ext = _part_extension(raw)
    source = _native_source(raw, _retention(ext.get("retention")))
    return MediaPart(
        ordinal=ordinal,
        kind=kind,
        source=replace(
            source,
            declared_mime_type=_mime(ext.get("declared_mime_type")),
            width=count(ext.get("width")),
            height=count(ext.get("height")),
        ),
        first_observed=_token(ext.get("first_observed")),
        occurrence_id=_token(ext.get("occurrence_id")),
        parent_occurrence_id=_token(ext.get("parent_occurrence_id")),
        action_id=_token(ext.get("action_id")),
        origin=_token(ext.get("origin")),
        transforms=_transforms(ext),
        modified=bool(raw.get("modified_fields")),
    )


def _omitted_count(modification: JsonObject) -> int | None:
    amounts = [
        count(raw.get("count"))
        for item in as_list(modification.get("redactions"))
        if (raw := as_object(item)).get("strategy") == "omitted"
    ]
    if not amounts or any(n is None for n in amounts):
        return None
    return sum(n for n in amounts if n is not None)


def _incomplete(part: MediaPart) -> bool:
    source = part.source
    return (
        part.modified
        or source.mime_type is None
        or source.source_kind == "unknown"
        or source.verification == "invalid_inline"
        or (part.kind is not None and part.kind != _kind_for_mime(source.mime_type))
    )


def _array_group(
    owner: GroupOwner, raw: JsonObject, key: str, scope: MediaScope, step: int | None = None
) -> MediaGroup | None:
    parts = tuple(
        _part(item, ordinal, kind)
        for ordinal, value in enumerate(as_list(raw.get(key)))
        if (kind := _kind((item := as_object(value)).get("type"))) is not None
    )
    modification = as_object(as_object(raw.get("modified_fields")).get(key))
    ext = as_object(as_object(raw.get("extensions")).get(_NAMESPACE))
    excluded = count(ext.get("version")) == 1 and ext.get("error_content_omitted") is True
    if not (parts or modification or excluded):
        return None
    incomplete = modification or excluded or any(_incomplete(part) for part in parts)
    return MediaGroup(
        owner,
        scope,
        parts,
        "partial" if incomplete else "complete",
        step=step,
        copied=as_str(raw.get("original_trajectory_id")) is not None,
        omitted_count=_omitted_count(modification),
    )


def _step_groups(
    record: JsonObject, index: int, sessions: dict[str, str | None]
) -> list[MediaGroup]:
    step = as_object(record.get("step"))
    tid = as_str(record.get("trajectory_id"))
    if not tid:
        return []
    scope = MediaScope(as_str(record.get("session_id")) or sessions.get(tid), tid)
    groups = []
    if group := _array_group("step", step, "content", scope, index):
        groups.append(group)
    for value in as_list(step.get("actions")):
        action = as_object(value)
        scoped = replace(scope, action_id=_token(action.get("action_id")))
        if group := _array_group("action", action, "output", scoped, index):
            groups.append(
                replace(group, copied=as_str(step.get("original_trajectory_id")) is not None)
            )
    return groups


def fast_agent_data(record: JsonObject) -> JsonObject:
    if record.get("type") == "extension":
        ext = as_object(record.get("extension"))
        if ext.get("namespace") == _NAMESPACE:
            return as_object(ext.get("data"))
    return {}


def extension_scope(
    record: JsonObject, data: JsonObject, sessions: dict[str, str | None]
) -> str | None:
    outer_tid = as_str(record.get("trajectory_id"))
    inner_tid = as_str(data.get("trajectory_id"))
    tid = outer_tid or inner_tid
    if not tid or tid not in sessions or (outer_tid and inner_tid and outer_tid != inner_tid):
        return None
    session_ids = {sessions[tid], as_str(record.get("session_id")), as_str(data.get("session_id"))}
    return tid if len(session_ids - {None}) <= 1 else None


def _observed_part(value: object) -> MediaPart:
    raw = as_object(value)
    ordinal = count(raw.get("ordinal"))
    source = _descriptor(raw)
    disposition = raw.get("disposition")
    preview = as_object(raw.get("preview")) if disposition == "display_only_preview" else {}
    return MediaPart(
        ordinal=ordinal if ordinal is not None else count(raw.get("index")),
        kind=_kind_for_mime(source.mime_type) if source else None,
        source=source or MediaSource(),
        occurrence_id=_token(raw.get("occurrence_id")),
        parent_occurrence_id=_token(raw.get("parent_occurrence_id")),
        action_id=_token(raw.get("action_id")),
        origin=_token(raw.get("origin")),
        preview_occurrence_id=_token(raw.get("preview_occurrence_id"))
        or _token(preview.get("occurrence_id")),
        display_preview=_descriptor(preview),
        transforms=_transforms(preview or raw),
        batch_index=count(raw.get("index")),
        disposition=(
            cast("Disposition", disposition)
            if disposition in ("returned_preview", "display_only_preview", "saved_only")
            else None
        ),
    )


def _observation_complete(part: MediaPart, owner: GroupOwner) -> bool:
    if _incomplete(part) or not part.occurrence_id:
        return False
    return bool(part.disposition if owner == "media.generated" else part.action_id)


def _observed_group(
    data: JsonObject, scope: MediaScope, owner: GroupOwner, gaps: set[str]
) -> MediaGroup:
    observed: list[MediaPart] = []
    for item in as_list(data.get("media")):
        part = _observed_part(item)
        if owner == "tool_media":
            try:
                staged_blob(data, as_object(item))
            except ValueError:
                # Preserve the occurrence, but neither of two conflicting source claims.
                gaps.add("v2_staged_blob_invalid")
                part = replace(part, source=MediaSource())
        observed.append(part)
    parts = tuple(observed)
    expected = count(data.get("count"))
    count_matches = expected == len(parts) or (owner == "media.generated" and "count" not in data)
    complete = (
        isinstance(data.get("media"), list)
        and count_matches
        and all(_observation_complete(part, owner) for part in parts)
    )
    return MediaGroup(
        owner,
        scope,
        parts,
        "complete" if complete else "partial",
        recorded_count=expected,
        reason=_token(data.get("reason")),
    )


_POSITION_LENGTHS = (3, 5)


def _position(value: object) -> MediaPosition | None:
    path = as_list(value)
    if len(path) not in _POSITION_LENGTHS:
        return None
    items = [_position_component(index, item) for index, item in enumerate(path)]
    return tuple(item for item in items if item is not None) if None not in items else None


def _position_component(index: int, item: object) -> int | str | None:
    if index % 2 == 0:
        return count(item)
    return as_str(item) if item in ("content", "output") else None


def _decision(value: object, *, wire: bool = False) -> MediaDecision:
    raw = as_object(value)
    action = _token(raw.get("action"))
    descriptor = _descriptor(raw)
    return MediaDecision(
        slot=count(raw.get("slot")),
        wire_slot=count(raw.get("wire_slot")),
        wire_position=_position(raw.get("wire_position")),
        occurrence_id=_token(raw.get("occurrence_id")),
        action=action,
        reason=_token(raw.get("reason")),
        before=None if wire else _descriptor(raw.get("before")) or descriptor,
        after=_output_descriptor(raw, action, descriptor if wire else None),
        fit_output=_descriptor(raw.get("fit_output")),
        delivery=_token(raw.get("delivery")),
        placeholder=_position(raw.get("placeholder")),
        prepared_placeholder=_position(raw.get("prepared_placeholder")),
        input_kind=_token(raw.get("input_kind")),
        placeholder_slot=count(raw.get("placeholder_slot", raw.get("placeholder"))),
        ordinal=count(raw.get("ordinal")),
        message_index=count(raw.get("message_index")),
        tool_result_index=count(raw.get("tool_result_index")),
        source=_token(raw.get("source")),
        category=_token(raw.get("category")),
        prepared_delivery=_token(raw.get("prepared_delivery")),
    )


def _output_descriptor(
    raw: JsonObject, action: str | None, uncorrelated: MediaSource | None
) -> MediaSource | None:
    if raw.get("output_scope") == "fit" or "fit_output" in raw:
        return None  # A pre-upload digest is not a measurement of the uploaded bytes.
    if action in ("omitted", "removed", "dropped", "placeholder"):
        return None
    return _descriptor(raw.get("after")) or _descriptor(raw, prefix="output_") or uncorrelated


def _coverage(data: JsonObject, decisions: tuple[MediaDecision, ...]) -> Coverage:
    reported = data.get("coverage")
    if reported != "complete":
        return "partial" if reported == "partial" else "unknown"
    expected = count(data.get("images_before"))
    if data.get("uncorrelated") or not isinstance(data.get("decisions"), list):
        return "partial"
    if count(data.get("converter_image_losses")) or (
        expected is not None and expected != len(decisions)
    ):
        return "partial"
    return "partial" if any(d.action is None for d in decisions) else "complete"


def _occurrence_coverage(
    data: JsonObject, decisions: tuple[MediaDecision, ...], coverage: Coverage
) -> Coverage:
    # Older extensions lack a claim: infer from links, still bounded by preparation coverage.
    reported = data.get("occurrence_coverage", "complete")
    if reported not in ("complete", "partial") or coverage == "unknown":
        return "unknown"
    if reported == "partial":
        # Partial does not promise even one link. Conversion can lose every image
        # before there are any decisions, or prepared decisions can lack IDs.
        observed = count(data.get("converter_image_losses")) or any(
            d.action or d.occurrence_id for d in decisions
        )
        return "partial" if observed else "unknown"
    if not any(d.occurrence_id for d in decisions):
        return "unknown"
    return "partial" if any(d.occurrence_id is None for d in decisions) else coverage


def _attempt(data: JsonObject, scope: MediaScope, step: int | None) -> MediaAttempt:
    decisions = tuple(_decision(item) for item in as_list(data.get("decisions")))
    uncorrelated = as_object(data.get("uncorrelated"))
    coverage = _coverage(data, decisions)
    return MediaAttempt(
        scope=scope,
        stage=_token(data.get("stage")),
        request_id=_token(data.get("request_id")),
        response_id=_token(data.get("response_id")),
        attempt=count(data.get("attempt")),
        decisions=decisions,
        coverage=coverage,
        occurrence_coverage=_occurrence_coverage(data, decisions, coverage),
        step=step,
        phase=_token(data.get("phase")),
        delivery=_token(data.get("delivery")),
        outcome=_token(data.get("outcome")),
        images_before=count(data.get("images_before")),
        images_after=count(data.get("images_after")),
        wire_images=count(data.get("wire_images")),
        reason=_token(data.get("reason")),
        wire_format=_token(data.get("wire_format")),
        converter=_token(data.get("converter")),
        slot_scope=_token(data.get("slot_scope")),
        fit_bytes_before=count(data.get("fit_bytes_before")),
        fit_bytes_after=count(data.get("fit_bytes_after")),
        max_images=count(data.get("max_images")),
        converter_image_losses=count(data.get("converter_image_losses")),
        uncorrelated_input=tuple(_decision(item) for item in as_list(uncorrelated.get("input"))),
        uncorrelated_wire=tuple(
            _decision(item, wire=True) for item in as_list(uncorrelated.get("wire"))
        ),
    )


def _response_steps(steps: list[JsonObject]) -> dict[tuple[str, str], int | None]:
    found: dict[tuple[str, str], int | None] = {}
    for index, record in enumerate(steps):
        step = as_object(record.get("step"))
        if step.get("original_trajectory_id"):
            continue
        tid = as_str(record.get("trajectory_id"))
        response = _token(as_object(step.get("metrics")).get("response_id"))
        if tid and response:
            key = tid, response
            found[key] = None if key in found else index
    return found


def project_media(
    records: list[JsonObject], steps: list[JsonObject], sessions: dict[str, str | None]
) -> V2Media:
    groups = [
        group for i, record in enumerate(steps) for group in _step_groups(record, i, sessions)
    ]
    responses = _response_steps(steps)
    extensions = _MediaExtensions(groups, responses)
    for record in records:
        if record.get("type") == "session":
            namespace = as_object(as_object(record.get("session")).get("extensions"))
            if not supported_media_version(as_object(namespace.get(_NAMESPACE))):
                extensions.gaps.add("v2_media_session_version_unsupported")
        else:
            extensions.add(record, sessions)
    return V2Media(
        tuple(groups),
        tuple(extensions.transforms),
        tuple(extensions.attempts),
        tuple(sorted(extensions.gaps)),
    )


class _MediaExtensions:
    def __init__(
        self, groups: list[MediaGroup], responses: dict[tuple[str, str], int | None]
    ) -> None:
        self.groups = groups
        self.responses = responses
        self.transforms: list[MediaTransformRecord] = []
        self.attempts: list[MediaAttempt] = []
        self.gaps: set[str] = set()

    def add(self, record: JsonObject, sessions: dict[str, str | None]) -> None:
        data = fast_agent_data(record)
        kind = as_str(data.get("kind"))
        if kind not in (
            "action.received",
            "tool_media",
            "media.transform",
            "media.generated",
            "model.input_transform",
        ):
            return
        tid = extension_scope(record, data, sessions)
        if not tid or count(data.get("version")) != 1 or not supported_media_version(data):
            self.gaps.add("v2_media_extension_unresolved")
            return
        session = (
            sessions[tid] or as_str(record.get("session_id")) or as_str(data.get("session_id"))
        )
        scope = MediaScope(session, tid, _token(data.get("action_id")))
        self._record(kind, data, scope)

    def _record(self, kind: str, data: JsonObject, scope: MediaScope) -> None:
        match kind:
            case "action.received":
                if group := _array_group("action.received", data, "output", scope):
                    self.groups.append(
                        group if scope.action_id else replace(group, coverage="partial")
                    )
            case "tool_media" | "media.generated":
                self.groups.append(_observed_group(data, scope, kind, self.gaps))
            case "media.transform":
                transforms = _transforms(data) if "transforms" in data else (_transform(data),)
                self.transforms.append(
                    MediaTransformRecord(scope, _token(data.get("occurrence_id")), transforms)
                )
            case "model.input_transform":
                response = _token(data.get("response_id"))
                step = self.responses.get((scope.trajectory_id, response)) if response else None
                self.attempts.append(_attempt(data, scope, step))
