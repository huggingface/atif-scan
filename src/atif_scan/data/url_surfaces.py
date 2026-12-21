"""Cheap marker discovery and bounded extraction of source text slices."""

from __future__ import annotations

import base64
import binascii
import html
import itertools
import re
import unicodedata
from dataclasses import dataclass

from .url_syntax import MAX_URL_CHARS, PERCENT_SCHEME, direct_prefix, percent_prefix


# Only stable whole-byte prefixes of HTTP(S) URLs, not destination-specific signatures.
# Case-sensitive Base64 must also be recognized for mixed-case URI schemes.
def _base64_prefixes() -> tuple[str, ...]:
    prefixes = set()
    for scheme in ("http:/", "https:"):
        variants = itertools.product(*({char, char.upper()} for char in scheme))
        prefixes.update(base64.b64encode("".join(chars).encode()).decode() for chars in variants)
    return tuple(sorted(prefixes))


_ESCAPED_START = (
    r"https?(?=:[\\&])|ht{0,2}p?s?(?=[\\&])|\\u00[46]8"
    r"|&#(?:0{0,3}(?:104|72)|x0{0,3}[46]8);"
    r"|\\(?:/|u002f)|&(?:sol|#(?:0{0,3}47|x0{0,3}2f));"
)
_BASE64_PREFIXES = _base64_prefixes()
_BASE64_MARKERS = "|".join(map(re.escape, _BASE64_PREFIXES))
_DISCOVERY_GATE = (
    ("/", ("//", "/url?", "/l/?")),
    ("\\", (r"\/", r"\u")),
    ("&", ("&#", "&sol;", "&colon;")),
    ("%", ("%2", "%3")),
    *(
        (
            initial,
            tuple(sorted({prefix[:4] for prefix in _BASE64_PREFIXES if prefix[0] == initial})),
        )
        for initial in sorted({prefix[0] for prefix in _BASE64_PREFIXES})
    ),
)
MARKER = re.compile(
    rf"(?P<url>(?ai:https?://|//|{PERCENT_SCHEME.pattern}|{_ESCAPED_START}|/url\?|/l/\?))"
    rf"|(?P<base64>{_BASE64_MARKERS})"
    r"|(?P<opaque>(?ai:data:|blob:|mailto:)|://)"
)
_URL_END = re.compile(
    r"""[ \t\r\n\f\v\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000<>"'`|»›”’】）〉》]"""
    r"""|\\["']|\\u00(?:2[27]|3[ce])"""
    r"|&(?:quot|apos|lt|gt|#(?:0{0,3}(?:34|39|60|62)|x0{0,3}(?:22|27|3c|3e)));",
    re.I,
)
_OPAQUE_END = re.compile(r"""[\s<>"'`|]""")
_BALANCE = re.compile(r"[\[\]()]")
_ESCAPES = re.compile(r"\\(u[0-9a-fA-F]{4}|[/\\bfnrt])")
_CONTINUATION = re.compile(r"\\\r?\n")
_JSON_SHORT = {"b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_ENTITIES = re.compile(r"&(?:#[0-9]{1,8}|#[xX][0-9a-fA-F]{1,8}|[A-Za-z][A-Za-z0-9]{1,31});")
_B64 = re.compile(r"[A-Za-z0-9+/_=-]+")
_PADDING = re.compile(r"(?:[A-Za-z0-9+/_-]+)(={0,2})")
_BASE64_END = re.compile(r"""(?:[.,;!?]+)?(?=[\s<>"'`|»›”’【】）〉》)\]]|$)""")
_TRUNCATED = ("...", "…", "[...]", "[…]")
_MAX_UNICODE = 0x10FFFF
_PROTECTED = frozenset("\"'`<([{【（〈《")
_BEFORE = frozenset("._+-%/:?@#\\")


@dataclass(frozen=True, slots=True, repr=False)
class VisibleToken:
    value: str
    end: int
    transforms: tuple[str, ...] = ()
    complete: bool = True


def has_marker(text: str, end: int) -> bool:
    """Fast negative path using only bounded C substring searches."""
    return any(
        text.find(initial, 0, end) >= 0 and any(text.find(marker, 0, end) >= 0 for marker in group)
        for initial, group in _DISCOVERY_GATE
    )


def boundary(text: str, start: int) -> bool:
    return not start or not (text[start - 1].isalnum() or text[start - 1] in _BEFORE)


def skip_opaque(text: str, start: int, end: int) -> int:
    """Don't find candidate suffixes inside another scheme's syntactic operand."""
    stop = _OPAQUE_END.search(text, start, end)
    return stop.start() if stop else end


def _balanced_end(value: str) -> int:
    expected: list[str] = []
    for match in _BALANCE.finditer(value):
        char = match[0]
        if char in "([":
            expected.append(")" if char == "(" else "]")
        elif not expected or expected.pop() != char:
            return match.start()
    return len(value)


def _json_char(match: re.Match[str]) -> str:
    code = match.group()[1:]
    return chr(int(code[1:], 16)) if code.startswith("u") else _JSON_SHORT.get(code, code)


def _html_char(match: re.Match[str]) -> str:
    raw = match[0]
    if raw.startswith("&#"):
        digits = raw[2:-1]
        code = int(digits[1:], 16) if digits[:1].lower() == "x" else int(digits)
        # Retain controls as invalid URL input instead of HTML's replacement/deletion.
        if code <= _MAX_UNICODE and unicodedata.category(chr(code)) == "Cc":
            return "\x00"
    return html.unescape(raw)


def read_escapes(value: str) -> tuple[str, tuple[str, ...]]:
    transforms: tuple[str, ...] = ()
    if "\\" in value:
        value, continuations = _CONTINUATION.subn("", value)
        if continuations:
            transforms += ("line-continuation",)
        value, count = _ESCAPES.subn(_json_char, value)
        if count:
            transforms += ("json",)
    if "&" in value:
        decoded = _ENTITIES.sub(_html_char, value)
        if decoded != value:
            value = decoded
            transforms += ("html",)
    return value, transforms


def _shaped(value: str) -> bool:
    return (
        direct_prefix(value) or percent_prefix(value) or value.startswith(("//", "/url?", "/l/?"))
    )


def _plain_end(text: str, start: int, limit: int) -> int:
    # The usual path is one bounded regex search for the next text/markup delimiter.
    # Stop after an escaped newline only if it isn't an explicitly continued line.
    pos = start
    while stop := _URL_END.search(text, pos, limit):
        offset = stop.start()
        if text[offset] in "\r\n" and offset > start and text[offset - 1] == "\\":
            pos = stop.end() + (text[offset : offset + 2] == "\r\n")
        else:
            return offset
    return limit


def _finish_url(text: str, start: int, end: int) -> VisibleToken:
    raw = text[start:end]
    raw = raw[: _balanced_end(raw)]
    if raw.endswith(_TRUNCATED):
        value, transforms = read_escapes(raw)
        return VisibleToken("", start + len(raw), transforms, not _shaped(value))
    protected = start > 0 and text[start - 1] in _PROTECTED
    if not protected:
        raw = raw.rstrip(".,")
    value, transforms = read_escapes(raw)
    if value.endswith(_TRUNCATED):
        return VisibleToken("", start + len(raw), transforms, False)
    return VisibleToken(value, start + len(raw), transforms)


def url_token(text: str, start: int, end: int) -> VisibleToken:
    limit = min(end, start + MAX_URL_CHARS + 1)
    stop = _plain_end(text, start, limit)
    if stop - start > MAX_URL_CHARS:
        prefix, transforms = read_escapes(text[start:stop])
        return VisibleToken("", skip_opaque(text, stop, end), transforms, not _shaped(prefix))
    return _finish_url(text, start, stop)


def base64_token(text: str, start: int, end: int) -> VisibleToken:
    limit = min(end, start + MAX_URL_CHARS + 1)
    match = _B64.match(text, start, limit)
    if not match:
        return VisibleToken("", start)
    stop = match.end()
    if text.startswith(_TRUNCATED, stop, end) or stop - start > MAX_URL_CHARS:
        return VisibleToken("", skip_opaque(text, stop, end), complete=False)
    value = match[0] if _BASE64_END.match(text, stop, end) else ""
    return VisibleToken(value, stop)


def decode_base64(value: str) -> str | None:
    """Decode exactly one complete, canonical standard or URL-safe Base64 token."""
    match = _PADDING.fullmatch(value)
    urlsafe = "-" in value or "_" in value
    if not match or (urlsafe and ("+" in value or "/" in value)):
        return None
    padded = value.rstrip("=") + "=" * (-len(value.rstrip("=")) % 4)
    if match[1] and padded != value:
        return None
    altchars = b"-_" if urlsafe else None
    try:
        decoded = base64.b64decode(padded, altchars=altchars, validate=True)
        if base64.b64encode(decoded, altchars=altchars).decode("ascii") == padded:
            return decoded.decode("utf-8")
    except (binascii.Error, UnicodeError):
        pass
    return None
