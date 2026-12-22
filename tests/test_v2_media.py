"""Synthetic wire evidence for ATIF v2 media projection (no blobs opened)."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from json import dumps

import atif
import pytest
from atif.v2 import AtifEventsDocument

from atif_scan import load_bytes
from atif_scan.reader.v2_content import inline_media

_NAMESPACE = "ai.fast-agent"
_SHA = sha256(b"abc").hexdigest()
_OTHER_SHA = sha256(b"abd").hexdigest()
_URI = "data:image/png;base64,YWJj"
_PRIVATE = "https://example.invalid/private-media?token=secret"


def _source(mime="image/png", **source):
    return {"media_type": mime, "digest": f"urn:sha256:{_SHA}", "size_bytes": 3, **source}


def _part(occurrence, *, source=None, kind="image", retention="inline"):
    return {
        "type": kind,
        "source": source if source is not None else _source(uri=_URI),
        "extensions": {
            _NAMESPACE: {
                "version": 1,
                "media_version": 1,
                "occurrence_id": occurrence,
                "retention": retention,
                "origin": "synthetic",
            }
        },
    }


def _extension(kind, **data):
    return {
        "type": "extension",
        "extension": {
            "namespace": _NAMESPACE,
            "data": {
                "kind": kind,
                "version": 1,
                "session_id": "session",
                "trajectory_id": "trajectory",
                **data,
            },
        },
    }


def _step(source, *parts, **fields):
    return {"step": {"source": source, "content": list(parts), **fields}}


def _text(text):
    return {"type": "text", "text": text}


def _action(action_id, **fields):
    return {"action": {"action_id": action_id, **fields}}


def _wire(*records, folded=False):
    rows = [{"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "events"}}]
    events = [
        {"session": {"extensions": {_NAMESPACE: {"media_version": 1}}}},
        {"trajectory": {"agent": {"name": "synthetic"}, "status": "running"}},
        *records,
        {"trajectory": {"status": "completed"}},
    ]
    for n, entry in enumerate(events, 1):
        if entry.get("type") == "extension":
            rows.append(entry)
        else:
            scope = {} if "session" in entry else {"trajectory_id": "trajectory"}
            rows.append(
                {
                    "type": "event",
                    "session_id": "session",
                    **scope,
                    "event": {
                        "event_id": f"ev-{n}",
                        "seq": n,
                        "timestamp": f"2026-01-01T00:00:{n:02d}Z",
                        **entry,
                    },
                }
            )
    data = "".join(dumps(row) + "\n" for row in rows).encode()
    if not folded:
        return data
    doc = atif.loads(data)
    assert isinstance(doc, AtifEventsDocument)
    return atif.dumps(atif.consolidate(doc))


@pytest.mark.parametrize("folded", [False, True])
def test_native_media_ownership_order_and_verified_identity(folded):
    pdf = _part(
        "document-1",
        source=_source("application/pdf", uri="data:application/pdf;base64,YWJj"),
        kind="document",
    )
    inline = _part("image-1")
    second = _part("image-2")
    # Omit type where the SDK is responsible for deriving it during consolidation.
    del inline["type"]
    wire = _wire(
        _step("user", _text("before"), inline, _text("between"), second),
        _step("agent", actions=[{"action_id": "tool", "name": "tool", "arguments": {}}]),
        _action("tool", output=[_text("result"), pdf]),
        _action("tool", output=[_part("image-3")]),
        folded=folded,
    )
    trace = load_bytes(wire)
    assert trace.v2 and not trace.v2.errors
    assert trace.v2_media
    user, action = trace.v2_media.groups
    assert (user.owner, user.step, user.coverage) == ("step", 0, "complete")
    assert [p.ordinal for p in user.parts] == [1, 3]
    assert [p.occurrence_id for p in user.parts] == ["image-1", "image-2"]
    assert user.parts[0].source.verified_sha256 == _SHA
    assert trace.steps[0].message.media_ids == (_SHA, _SHA)
    assert (action.owner, action.step, action.scope.action_id) == ("action", 1, "tool")
    assert [p.kind for p in action.parts] == ["document", "image"]
    assert action.parts[0].source.verified_size_bytes == 3
    assert not trace.v2_media.attempts  # No evidence that any particular request sent the parts.


def test_references_and_modified_array_preserve_unknowns_without_locators():
    inline = _part("inline")
    digest_only = _part("digest", source=_source(), retention="digest_only")
    blob = _part("blob", source=_source(uri=f"blobs/sha256/{_SHA[:2]}/{_SHA}"), retention="blob")
    url = _part("url", source=_source(uri=_PRIVATE), retention=None)
    url["extensions"][_NAMESPACE].pop("retention")
    trace = load_bytes(
        _wire(
            _step(
                "user",
                inline,
                digest_only,
                blob,
                url,
                modified_fields={"content": {"redactions": [{"strategy": "omitted", "count": 2}]}},
            ),
            _step("agent", _text("done")),
        )
    )
    assert trace.v2_media
    (group,) = trace.v2_media.groups
    assert (group.coverage, group.omitted_count) == ("partial", 2)
    sources = [part.source for part in group.parts]
    assert [s.retention for s in sources] == ["inline", "digest_only", "blob", None]
    assert [s.source_kind for s in sources] == ["inline", "digest_only", "reference", "url"]
    assert [s.declared_sha256 for s in sources] == [_SHA] * 4
    assert [s.verified_sha256 for s in sources] == [_SHA, None, None, None]
    assert trace.steps[0].message.media and not trace.steps[0].message.media_ids
    assert "v2_step_content_incomplete" in trace.projection_gaps
    metadata = repr(asdict(trace.v2_media))
    assert not any(secret in metadata for secret in (_PRIVATE, _URI, "blobs/sha256/"))


@pytest.mark.parametrize(
    "source",
    [
        _source(uri=_URI, size_bytes=5),
        _source(uri=_URI, digest=f"urn:sha256:{_OTHER_SHA}"),
        _source("image/jpeg", uri=_URI),
        _source(uri="data:image/png;base64,ABC"),
    ],
)
def test_inline_claims_must_match_payload(source):
    part = _part("invalid", source=source)
    assert inline_media(part) is None
    trace = load_bytes(_wire(_step("user", part)))
    assert trace.v2_media
    (group,) = trace.v2_media.groups
    (media,) = group.parts
    assert media.source.verification == "invalid_inline"
    assert media.source.verified_sha256 is None and media.source.verified_size_bytes is None
    assert group.coverage == "partial"
    assert "v2_step_content_incomplete" in trace.projection_gaps


def test_staged_media_and_transforms_do_not_become_receipts_or_messages():
    before = {"source": _source(), "width": 1, "height": 1}
    after = {"source": _source(digest=f"urn:sha256:{_OTHER_SHA}")}
    operation = {
        "stage": "attach_media",
        "operation": "reencode",
        "reason": "png_resave",
        "before": before,
        "after": after,
    }
    staged = _extension(
        "tool_media",
        media_version=1,
        count=2,
        media=[
            {
                "index": 0,
                "ordinal": 0,
                "action_id": "tool",
                "occurrence_id": occurrence,
                "source": after["source"],
                "source_kind": "inline",
                "retention": "digest_only",
                "transforms": [operation],
            }
            for index, occurrence in enumerate(("staged-1", "staged-2"))
        ],
    )
    trace = load_bytes(
        _wire(
            _step("user", _text("attach")),
            _step("agent", actions=[{"action_id": "tool", "name": "tool", "arguments": {}}]),
            _action("tool", output=[_text("staged")]),
            staged,
            _extension("media.transform", media_version=1, occurrence_id="staged-1", **operation),
        )
    )
    assert trace.v2_media
    (group,) = trace.v2_media.groups
    assert group.owner == "tool_media" and group.step is None and group.coverage == "complete"
    assert [p.occurrence_id for p in group.parts] == ["staged-1", "staged-2"]
    assert group.parts[0].source.retention == "digest_only"
    assert group.parts[0].source.verified_sha256 is None
    (transform,) = trace.v2_media.transforms
    assert transform.occurrence_id == "staged-1"
    assert transform.transforms == group.parts[0].transforms
    (change,) = transform.transforms
    assert change.before and change.before.declared_sha256 == _SHA and change.before.width == 1
    assert change.after and change.after.declared_sha256 == _OTHER_SHA
    assert len(trace.steps) == 2 and trace.tool_calls == 1
    assert not trace.steps[1].observations[0].content.media


def test_nested_receipt_projects_same_source_without_granting_reference_access():
    trace = load_bytes(
        _wire(
            _step("agent", actions=[{"action_id": "parent", "name": "tool", "arguments": {}}]),
            _action("parent", output=[_text("finished")]),
            _extension(
                "action.dispatched",
                action_id="child",
                parent_action_id="parent",
                name="tool",
                arguments={},
            ),
            _extension(
                "action.received",
                action_id="child",
                media_version=1,
                output=[
                    _part("nested", source=_source(uri=_PRIVATE), retention="blob"),
                ],
            ),
        )
    )
    assert trace.v2_media
    (group,) = trace.v2_media.groups
    assert group.owner == "action.received" and group.scope.action_id == "child"
    assert group.parts[0].source.declared_sha256 == _SHA
    assert group.parts[0].source.verified_sha256 is None
    (_, child) = trace.steps[0].observations
    assert child.source_call_id == "child"
    assert child.content.media and not child.content.media_ids
    assert "v2_action_output_incomplete" in trace.projection_gaps


def test_attempts_keep_order_exact_response_scope_and_partial_legacy_coverage():
    wire = _wire(
        _step("user", _text("review")),
        _step("agent", _text("ok"), metrics={"response_id": "reply"}),
        _extension(
            "model.input_transform",
            stage="provider",
            attempt=1,
            request_id="request",
            response_id="failed-attempt",
            images_before=2,
            images_after=2,
            decisions=[
                {"slot": 0, "action": "unchanged", "sha256": _SHA, "mime_type": "image/png"}
            ],
        ),
        _extension(
            "model.input_transform",
            media_version=1,
            stage="provider",
            attempt=2,
            request_id="request",
            response_id="reply",
            phase="prepared",
            coverage="complete",
            images_before=2,
            images_after=1,
            wire_images=1,
            decisions=[
                {"slot": 0, "occurrence_id": "image-1", "action": "omitted", "before": _source()},
                {
                    "slot": 1,
                    "wire_slot": 0,
                    "occurrence_id": "image-2",
                    "action": "resized",
                    "delivery": "inline",
                    "before": _source(),
                    "after": _source(size_bytes=1),
                },
            ],
        ),
        _extension("model.input_transform", media_version=2, stage="provider"),
        _extension("model.input_transform", stage="provider", session_id="other-session"),
    )
    trace = load_bytes(wire)
    assert trace.v2_media
    legacy, retry = trace.v2_media.attempts
    assert (legacy.attempt, legacy.step, legacy.coverage) == (1, None, "unknown")
    assert legacy.decisions[0].before and legacy.decisions[0].before.verified_sha256 is None
    assert (retry.attempt, retry.step, retry.coverage, retry.phase) == (
        2,
        1,
        "complete",
        "prepared",
    )
    omitted, kept = retry.decisions
    assert omitted.after is None and omitted.wire_slot is None
    assert kept.wire_slot == 0 and kept.after and kept.after.declared_size_bytes == 1
    assert trace.v2_media.gaps == ("v2_media_extension_unresolved",)


def test_provider_and_converter_keep_local_positions_and_do_not_classify_placeholders_as_media():
    report = _extension(
        "model.input_transform",
        stage="provider",
        media_version=1,
        phase="prepared",
        coverage="complete",
        images_before=2,
        images_after=1,
        wire_images=0,
        decisions=[
            {
                "slot": 0,
                "action": "omitted",
                "reason": "byte_limit",
                "placeholder": [0, "content", 0, "output", 1],
                "sha256": _SHA,
            },
            {
                "slot": 1,
                "action": "unchanged",
                "wire_slot": 0,
                "wire_position": [0, "content", 2],
                "before": {"source": _source(), "retention": "digest_only"},
            },
        ],
    )
    partial = _extension(
        "model.input_transform",
        stage="provider",
        media_version=1,
        coverage="partial",
        decisions=[],
        uncorrelated={
            "input": [{"slot": 0, "sha256": _SHA}],
            "wire": [{"wire_slot": 0, "sha256": _OTHER_SHA}],
        },
    )
    converter = _extension(
        "model.input_transform",
        stage="converter",
        media_version=1,
        phase="prepared",
        coverage="partial",
        converter="chat_completions",
        slot_scope="converter_content",
        decisions=[
            {
                "slot": 1,
                "input_kind": "audio_content",
                "action": "placeholder",
                "reason": "unsupported_audio",
                "placeholder_slot": 0,
                "before": {"source": _source("audio/wav"), "source_kind": "inline"},
            },
        ],
    )
    trace = load_bytes(_wire(_step("user", _text("hello")), report, partial, converter))
    assert trace.v2_media
    provider, uncorrelated, converted = trace.v2_media.attempts
    assert (provider.coverage, provider.occurrence_coverage) == ("complete", "unknown")
    assert provider.wire_images == 0 and provider.fit_bytes_after is None
    omitted, kept = provider.decisions
    assert omitted.placeholder == (0, "content", 0, "output", 1) and omitted.after is None
    assert kept.wire_position == (0, "content", 2) and kept.wire_slot == 0
    assert kept.before and kept.before.declared_sha256 == _SHA
    assert uncorrelated.coverage == "partial" and not uncorrelated.decisions
    before = uncorrelated.uncorrelated_input[0].before
    after = uncorrelated.uncorrelated_wire[0].after
    assert (
        before and after and (before.declared_sha256, after.declared_sha256) == (_SHA, _OTHER_SHA)
    )
    assert (converted.stage, converted.converter) == ("converter", "chat_completions")
    assert converted.slot_scope == "converter_content" and converted.wire_images is None
    (decision,) = converted.decisions
    assert decision.placeholder_slot == 0 and decision.after is None
    assert (decision.input_kind, decision.reason) == ("audio_content", "unsupported_audio")
    assert decision.before and decision.before.mime_type == "audio/wav"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, "complete"),  # Legacy report with links but no occurrence_coverage.
        ({"occurrence_coverage": "unknown"}, "unknown"),
        ({"occurrence_coverage": "future"}, "unknown"),
        ({"occurrence_coverage": "partial"}, "partial"),
        ({"occurrence_coverage": "complete", "images_before": 2}, "partial"),
        ({"occurrence_coverage": "complete", "decisions": [{"action": "kept"}]}, "unknown"),
        ({"occurrence_coverage": "partial", "decisions": [{"action": "kept"}]}, "partial"),
        ({"occurrence_coverage": "partial", "decisions": []}, "unknown"),
        ({"occurrence_coverage": "complete", "decisions": []}, "unknown"),
        ({"occurrence_coverage": "complete", "coverage": "unknown"}, "unknown"),
        (
            {
                "occurrence_coverage": "partial",
                "coverage": "partial",
                "converter_image_losses": 1,
                "decisions": [],
            },
            "partial",
        ),
    ],
)
def test_reported_occurrence_coverage_and_observed_limits(fields, expected):
    data = {
        "coverage": "complete",
        "images_before": 1,
        "decisions": [{"slot": 0, "action": "unchanged", "occurrence_id": "image-1"}],
        **fields,
    }
    report = _extension("model.input_transform", stage="provider", media_version=1, **data)
    trace = load_bytes(_wire(_step("user", _part("image-1")), report))
    assert trace.v2_media
    (attempt,) = trace.v2_media.attempts
    assert attempt.occurrence_coverage == expected


def test_generation_originals_keep_dispositions_without_granting_payload_access():
    dispositions = ("returned_preview", "display_only_preview", "saved_only")
    trace = load_bytes(
        _wire(
            _step("user", _text("generate")),
            _extension(
                "media.generated",
                media_version=1,
                action_id="generator",
                media=[
                    {
                        "occurrence_id": f"generation-{index}",
                        "disposition": disposition,
                        "source": _source(uri=_PRIVATE),
                        "retention": "digest_only",
                        "path": "/private/generated.png",
                        "preview": {
                            "occurrence_id": "display",
                            "source": _source(uri=_PRIVATE),
                            "transforms": [{"changes": ["resize", "transcode"]}],
                        }
                        if disposition == "display_only_preview"
                        else None,
                    }
                    for index, disposition in enumerate(dispositions)
                ],
            ),
        )
    )
    assert trace.v2_media
    (group,) = trace.v2_media.groups
    assert (group.owner, group.scope.action_id, group.coverage) == (
        "media.generated",
        "generator",
        "complete",
    )
    assert [part.disposition for part in group.parts] == list(dispositions)
    returned, display, saved = group.parts
    assert not returned.display_preview and not saved.display_preview
    assert display.preview_occurrence_id == "display"
    assert display.display_preview and display.display_preview.verification == "unverified"
    assert display.transforms[0].changes == ("resize", "transcode")
    assert all(part.source.verified_sha256 is None for part in group.parts)
    assert all(part.source.declared_sha256 == _SHA for part in group.parts)
    assert not trace.steps[0].message.media
    metadata = repr(asdict(trace.v2_media))
    assert _PRIVATE not in metadata and "/private/generated.png" not in metadata


def test_pre_upload_descriptor_is_not_an_uploaded_byte_measurement():
    report = _extension(
        "model.input_transform",
        stage="provider",
        media_version=1,
        coverage="partial",
        decisions=[
            {
                "action": "unchanged",
                "output_scope": "fit",
                "output_sha256": _SHA,
                "fit_output": {"source": _source()},
                "delivery": "url",
            }
        ],
    )
    trace = load_bytes(_wire(_step("user", _text("prompt")), report))
    assert trace.v2_media
    (decision,) = trace.v2_media.attempts[0].decisions
    assert decision.after is None
    assert decision.fit_output and decision.fit_output.declared_sha256 == _SHA


def test_v1_no_v2_media_projection():
    assert load_bytes(b'{"steps":[]}').v2_media is None
