"""Private, metadata-only ATIF v2 media evidence. No locators or bytes are stored."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Coverage = Literal["complete", "partial", "unknown"]
MediaKind = Literal["image", "audio", "video", "document"]
GroupOwner = Literal["step", "action", "action.received", "tool_media", "media.generated"]
SourceKind = Literal["inline", "url", "file", "reference", "digest_only", "unknown"]
Retention = Literal["inline", "blob", "digest_only"]
MediaPosition = tuple[int | str, ...]
Disposition = Literal["returned_preview", "display_only_preview", "saved_only"]


@dataclass(frozen=True)
class MediaSource:
    mime_type: str | None = None
    declared_sha256: str | None = field(default=None, repr=False)
    declared_size_bytes: int | None = None
    source_kind: SourceKind = "unknown"
    retention: Retention | None = None
    verified_sha256: str | None = field(default=None, repr=False)
    verified_size_bytes: int | None = None
    verification: Literal["verified", "invalid_inline", "unverified"] = "unverified"
    declared_mime_type: str | None = None
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class MediaTransform:
    stage: str | None
    operation: str | None
    reason: str | None
    before: MediaSource | None
    after: MediaSource | None
    changes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MediaPart:
    # Position in the original owning array (including intervening non-media parts).
    ordinal: int | None
    kind: MediaKind | None
    source: MediaSource
    occurrence_id: str | None = field(default=None, repr=False)
    parent_occurrence_id: str | None = field(default=None, repr=False)
    action_id: str | None = field(default=None, repr=False)
    origin: str | None = None
    transforms: tuple[MediaTransform, ...] = ()
    modified: bool = False
    batch_index: int | None = None  # Staging index, distinct from per-action ordinal.
    disposition: Disposition | None = None
    first_observed: str | None = None
    preview_occurrence_id: str | None = field(default=None, repr=False)
    display_preview: MediaSource | None = None


@dataclass(frozen=True)
class MediaScope:
    session_id: str | None = field(repr=False)
    trajectory_id: str = field(repr=False)
    action_id: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class MediaGroup:
    """Coverage describes the local array, not access to its payloads or full history."""

    owner: GroupOwner
    scope: MediaScope
    parts: tuple[MediaPart, ...]
    coverage: Coverage
    step: int | None = None  # Zero-based scanner step; None for standalone observations.
    copied: bool = False
    recorded_count: int | None = None  # Producer's staging count, not a byte count.
    omitted_count: int | None = None  # All omitted array parts, not necessarily media.
    reason: str | None = None


@dataclass(frozen=True)
class MediaTransformRecord:
    scope: MediaScope
    occurrence_id: str | None = field(repr=False)
    transforms: tuple[MediaTransform, ...]


@dataclass(frozen=True)
class MediaDecision:
    slot: int | None
    wire_slot: int | None
    occurrence_id: str | None = field(repr=False)
    action: str | None
    reason: str | None
    before: MediaSource | None
    after: MediaSource | None
    delivery: str | None
    placeholder: MediaPosition | None
    wire_position: MediaPosition | None
    prepared_placeholder: MediaPosition | None
    input_kind: str | None
    placeholder_slot: int | None
    prepared_delivery: str | None
    fit_output: MediaSource | None = None
    ordinal: int | None = None
    message_index: int | None = None
    tool_result_index: int | None = None
    source: str | None = None
    category: str | None = None


@dataclass(frozen=True)
class MediaAttempt:
    """Observed preparation/dispatch metadata, never proof of provider acceptance."""

    scope: MediaScope
    stage: str | None
    request_id: str | None = field(repr=False)
    response_id: str | None = field(repr=False)
    attempt: int | None
    decisions: tuple[MediaDecision, ...]
    coverage: Coverage
    step: int | None = None  # Exact, unique scoped response_id match, when present.
    phase: str | None = None
    delivery: str | None = None
    outcome: str | None = None
    images_before: int | None = None
    images_after: int | None = None
    wire_images: int | None = None
    # Wire coverage need not establish a link back to stored ingress occurrences.
    occurrence_coverage: Coverage = "unknown"
    reason: str | None = None
    wire_format: str | None = None
    converter: str | None = None
    slot_scope: str | None = None
    fit_bytes_before: int | None = None
    fit_bytes_after: int | None = None
    max_images: int | None = None
    converter_image_losses: int | None = None
    uncorrelated_input: tuple[MediaDecision, ...] = ()
    uncorrelated_wire: tuple[MediaDecision, ...] = ()


@dataclass(frozen=True)
class V2Media:
    """Ordered evidence per family; empty attempts do not establish unchanged inputs."""

    groups: tuple[MediaGroup, ...] = ()
    transforms: tuple[MediaTransformRecord, ...] = ()
    attempts: tuple[MediaAttempt, ...] = ()
    gaps: tuple[str, ...] = ()
