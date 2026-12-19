"""Bounded HTTP URL parsing and URI-component decoding (never resolve a host)."""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import unquote, unquote_plus

MAX_URL_CHARS = 8192
_MAX_HOST_CHARS = 253
_MAX_PORT = 65535
_DIRECT = re.compile(r"https?://", re.I | re.ASCII)
# A colon/slash in the scheme needs URI-component decoding; path-only escapes don't count.
PERCENT_SCHEME = re.compile(
    r"(?:h|%(?:25)*[46]8)(?:t|%(?:25)*[57]4){2}(?:p|%(?:25)*[57]0)"
    r"(?:s|%(?:25)*[57]3)?(?::|%(?:25)*3a)(?:/|%(?:25)*2f){2}",
    re.I | re.ASCII,
)
_PERCENT_NETWORK = re.compile(r"(?:/|%(?:25)*2f){2}", re.I | re.ASCII)
_HEX_ESCAPE = re.compile(r"%([0-9a-fA-F]{2})")
_PARTIAL_ESCAPE = re.compile(r"(?:%[0-9a-fA-F]?|\\(?:u[0-9a-fA-F]{0,3})?)\Z")
_BAD_ESCAPE = re.compile(r"%(?![0-9a-fA-F]{2})|%(?:[01][0-9a-fA-F]|7[fF])")
_BAD_ASCII = re.compile(r"""[\x00-\x20\x7f<>"\\`{}|^]""")
_DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
_PORT = re.compile(r":[0-9]{1,5}")
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


@dataclass(frozen=True, slots=True, repr=False)
class HttpUrl:
    url: str
    host: str
    path: str
    query: str


def _unreserved(match: re.Match[str]) -> str:
    char = chr(int(match[1], 16))
    return char if char in _UNRESERVED else match[0]


def _dns_host(value: str) -> str:
    host = _HEX_ESCAPE.sub(_unreserved, value)
    if not host.isascii():
        # Builtin IDNA is sufficient for an offline observation; there is no DNS lookup.
        host = host.encode("idna").decode("ascii")
    host = host.lower().removesuffix(".")
    if len(host) > _MAX_HOST_CHARS or not all(
        _DNS_LABEL.fullmatch(label) for label in host.split(".")
    ):
        raise ValueError
    return host


def _host_port(authority: str) -> tuple[str, str]:
    if authority.startswith("["):
        literal, _, port = authority[1:].partition("]")
        if "%" in literal:
            raise ValueError
        host = ipaddress.IPv6Address(literal).compressed
        rendered = f"[{host}]"
        if "]" not in authority:
            raise ValueError
    else:
        name, sep, digits = authority.partition(":")
        host = rendered = _dns_host(name)
        port = sep + digits
    if port and (not _PORT.fullmatch(port) or not 0 < int(port[1:]) <= _MAX_PORT):
        raise ValueError
    return host, rendered + port


def parse_http(value: str) -> HttpUrl | None:
    """Strict whole HTTP(S) URL, with no automatic stripping or escape interpretation.

    Userinfo is deliberately excluded. Only unreserved escapes in the host and path
    are decoded; reserved path escapes and query/fragment spelling stay unchanged.
    """
    prefix = _DIRECT.match(value)
    if not prefix or len(value) > MAX_URL_CHARS or _BAD_ASCII.search(value):
        return None
    if _BAD_ESCAPE.search(value) or (
        not value.isascii()
        and any(c.isspace() or unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in value)
    ):
        return None
    before_fragment, hash_sep, fragment = value[prefix.end() :].partition("#")
    before_query, question, query = before_fragment.partition("?")
    authority, slash, path_text = before_query.partition("/")
    try:
        host, rendered = _host_port(authority)
    except (UnicodeError, ValueError):
        return None
    path = slash + _HEX_ESCAPE.sub(_unreserved, path_text)
    url = prefix[0].lower() + rendered + path + question + query + hash_sep + fragment
    return HttpUrl(url, host, path, query)


def direct_prefix(value: str) -> bool:
    return _DIRECT.match(value) is not None


def percent_prefix(value: str, *, allow_network: bool = False) -> bool:
    if allow_network and not value.startswith("//") and _PERCENT_NETWORK.match(value):
        return True
    return not direct_prefix(value) and PERCENT_SCHEME.match(value) is not None


def without_partial_escape(value: str) -> str | None:
    """Return the prefix of a visibly unfinished URI/JSON escape, if present."""
    match = _PARTIAL_ESCAPE.search(value)
    return value[: match.start()] if match else None


def unquote_url_layer(value: str, *, form: bool) -> str | None:
    """Read one URI-component layer, insisting on a complete UTF-8 value."""
    if _BAD_ESCAPE.search(value):
        return None
    try:
        decode = unquote_plus if form else unquote
        return decode(value, errors="strict")
    except UnicodeError:
        return None
