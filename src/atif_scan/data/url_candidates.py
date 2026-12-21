"""Offline, span-preserving HTTP(S) sightings. Does not infer any trace action."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .url_surfaces import (
    MARKER,
    base64_token,
    boundary,
    decode_base64,
    has_marker,
    read_escapes,
    skip_opaque,
    url_token,
)
from .url_syntax import parse_http, percent_prefix, unquote_url_layer, without_partial_escape
from .url_wrappers import redirect_fields, relative_wrapper

if TYPE_CHECKING:
    from .url_syntax import HttpUrl
    from .url_wrappers import RedirectField

MAX_SURFACE_CHARS = 1 << 20
MAX_TRACE_CHARS = 16 << 20
MAX_SURFACE_TOKENS = 1024
MAX_TRACE_TOKENS = 8192
MAX_SURFACE_DECODE_BYTES = 128 << 10
MAX_TRACE_DECODE_BYTES = 1 << 20
MAX_REDIRECT_DEPTH = 3
MAX_PERCENT_LAYERS = 2
_ELLIPSIS = ("...", "…", "[...]", "[…]")


@dataclass(slots=True)
class UrlBudget:
    """Mutable limits for one trace/evaluation; contains counts, never URL values."""

    remaining_chars: int = MAX_TRACE_CHARS
    remaining_tokens: int = MAX_TRACE_TOKENS
    remaining_decode_bytes: int = MAX_TRACE_DECODE_BYTES


@dataclass(frozen=True, slots=True, repr=False)
class UrlCandidate:
    span: tuple[int, int]
    url: str
    host: str
    path: str
    embedded: bool
    transforms: tuple[str, ...]
    depth: int  # Number of wrapper edges; an encoded standalone URL has depth zero.

    def reader_source(self) -> bool:
        """First source in a known reader's path, never a nested redirect."""
        return self.depth == 1 and any(tag in {"jina", "ghproxy"} for tag in self.transforms)


@dataclass(frozen=True, slots=True)
class UrlExtraction:
    candidates: tuple[UrlCandidate, ...] = ()
    complete: bool = True


@dataclass(slots=True, repr=False)
class _Scan:
    budget: UrlBudget
    complete: bool
    tokens: int = MAX_SURFACE_TOKENS
    decode_bytes: int = MAX_SURFACE_DECODE_BYTES
    stopped: bool = False
    candidates: dict[tuple[tuple[int, int], str, bool], UrlCandidate] = field(default_factory=dict)

    def attempt(self) -> bool:
        if self.tokens <= 0 or self.budget.remaining_tokens <= 0:
            self.complete = False
            self.stopped = True
            return False
        self.tokens -= 1
        self.budget.remaining_tokens -= 1
        return True

    def decoding(self, value: str) -> bool:
        size = len(value.encode("utf-8", errors="surrogatepass"))
        if size > min(self.decode_bytes, self.budget.remaining_decode_bytes):
            self.complete = False
            # This transformation didn't fit, but later literal or cheaper candidates might.
            return False
        self.decode_bytes -= size
        self.budget.remaining_decode_bytes -= size
        return True

    def add(
        self,
        span: tuple[int, int],
        parsed: HttpUrl,
        embedded: bool,
        transforms: tuple[str, ...],
        depth: int,
    ) -> None:
        key = (span, parsed.url, embedded)
        self.candidates.setdefault(
            key,
            UrlCandidate(span, parsed.url, parsed.host, parsed.path, embedded, transforms, depth),
        )


def direct_url(value: str) -> str | None:
    """Canonical whole absolute HTTP(S) operand, not a redirect target or encoded scheme."""
    parsed = parse_http(value)
    return parsed.url if parsed else None


def _percent_layers(
    scan: _Scan,
    value: str,
    transforms: tuple[str, ...],
    *,
    form: bool = False,
    allow_network: bool = False,
) -> tuple[str, tuple[str, ...]] | None:
    for _ in range(MAX_PERCENT_LAYERS):
        if not percent_prefix(value, allow_network=allow_network):
            break
        if without_partial_escape(value) is not None:
            scan.complete = False
            return None
        decoded = unquote_url_layer(value, form=form) if scan.decoding(value) else None
        if decoded is None:
            return None
        value = decoded
        transforms += ("percent",)
        form = False  # Only the outer parsed query field has form '+' semantics.
    if percent_prefix(value, allow_network=allow_network):
        scan.complete = False
        return None
    if form and "+" in value:
        value = value.replace("+", " ")
        transforms += ("form",)
    return value, transforms


def _redirect_target(scan: _Scan, field: RedirectField) -> tuple[str, tuple[str, ...]] | None:
    value = field.value
    transforms = (field.kind,)
    if field.base64:
        if "%" in value:
            decoded = unquote_url_layer(value, form=False) if scan.decoding(value) else None
            if decoded is None:
                return None
            value = decoded
            transforms += ("percent",)
        decoded = decode_base64(value) if scan.decoding(value) else None
        return (decoded, (*transforms, "base64")) if decoded else None
    return _percent_layers(scan, value, transforms, form=field.form, allow_network=True)


def _read_redirects(
    scan: _Scan,
    span: tuple[int, int],
    path: str,
    query: str,
    parsed: HttpUrl | None,
    transforms: tuple[str, ...],
    depth: int,
) -> None:
    for target in redirect_fields(path, query, parsed):
        if depth >= MAX_REDIRECT_DEPTH:
            scan.complete = False
            break
        if not scan.attempt():
            break
        if target.value.endswith(_ELLIPSIS):
            scan.complete = False
        elif pair := _redirect_target(scan, target):
            value, more_transforms = pair
            restored, syntax_transforms = (
                read_escapes(value) if "percent" in more_transforms else (value, ())
            )
            _read_url(
                scan,
                span,
                restored,
                transforms + more_transforms + syntax_transforms,
                True,
                depth + 1,
            )


def _read_url(
    scan: _Scan,
    span: tuple[int, int],
    value: str,
    transforms: tuple[str, ...],
    embedded: bool,
    depth: int = 0,
) -> None:
    if value.endswith(_ELLIPSIS):
        scan.complete = False
        return
    if relative := relative_wrapper(value):
        _read_redirects(scan, span, *relative, None, transforms, depth)
        return
    network_path = value.startswith("//")
    if network_path:
        value = "https:" + value
        transforms += ("scheme-relative",)
    parsed = parse_http(value)
    if parsed is None:
        if (prefix := without_partial_escape(value)) and parse_http(prefix):
            scan.complete = False
    elif not network_path or _network_host(parsed.host):
        scan.add(span, parsed, embedded, transforms, depth)
        _read_redirects(scan, span, parsed.path, parsed.query, parsed, transforms, depth)


def _network_host(host: str) -> bool:
    # Avoid treating `//comment` and local filesystem spellings as URL sightings.
    return "." in host or ":" in host or host == "localhost"


def _read_token(scan: _Scan, text: str, marker_start: int, end: int, base64: bool) -> int:
    token = (base64_token if base64 else url_token)(text, marker_start, end)
    scan.complete &= token.complete
    span = (marker_start, token.end)
    if token.end == end and end < len(text):
        return token.end  # A work cutoff is not evidence of a whole operand.
    if base64:
        if token.value and scan.decoding(token.value) and (decoded := decode_base64(token.value)):
            _read_url(scan, span, decoded, ("base64",), True)
    elif token.value:
        encoded = percent_prefix(token.value)
        if decoded_token := _percent_layers(scan, token.value, token.transforms):
            value, transforms = decoded_token
            _read_url(scan, span, value, transforms, encoded)
    return token.end


def _scan_markers(scan: _Scan, text: str, end: int) -> None:
    pos = 0
    while not scan.stopped and (marker := MARKER.search(text, pos, end)):
        start = marker.start()
        pos = marker.end()
        if marker["opaque"]:
            if marker[0] == "://" or boundary(text, start):
                pos = max(pos, skip_opaque(text, pos, end))
        elif boundary(text, start):
            if not scan.attempt():
                break
            pos = max(pos, _read_token(scan, text, start, end, bool(marker["base64"])))
        elif marker["url"]:
            # Do not promote a nested target from a word/operator-prefixed URL token.
            pos = max(pos, skip_opaque(text, pos, end))


def extract_urls(text: str, budget: UrlBudget | None = None) -> UrlExtraction:
    """Extract ordered, deduplicated sightings with half-open original string offsets.

    Pass the same budget across surfaces in an evaluation. An explicit truncation or
    uncovered limit is incomplete, while unrelated malformed tokens are simply not URLs.
    """
    budget = budget if budget is not None else UrlBudget()
    end = min(len(text), MAX_SURFACE_CHARS, max(0, budget.remaining_chars))
    budget.remaining_chars -= end
    if not has_marker(text, end):
        return UrlExtraction(complete=end == len(text))
    scan = _Scan(budget, complete=end == len(text))
    _scan_markers(scan, text, end)
    return UrlExtraction(tuple(scan.candidates.values()), scan.complete)
