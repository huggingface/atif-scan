"""Recognize bounded HTTP URL-bearing fields without mistaking queries for requests."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .url_syntax import direct_prefix, percent_prefix

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .url_syntax import HttpUrl

_GOOGLE = re.compile(r"(?:[a-z0-9-]+\.)*google\.(?:com|[a-z]{2}|(?:com|co)\.[a-z]{2})")
_FIELD_NAME = re.compile(r"[a-zA-Z0-9_.-]{1,32}")
_PATH_PROXIES = {"r.jina.ai": "jina", "ghproxy.net": "ghproxy"}
_URL_FIELDS = frozenset(
    {"u", "url", "target", "dest", "destination", "redirect", "redirect_url", "next", "continue"}
)


@dataclass(frozen=True, slots=True, repr=False)
class RedirectField:
    value: str
    kind: str
    form: bool = False
    base64: bool = False


def relative_wrapper(value: str) -> tuple[str, str] | None:
    """Observe familiar path-only redirect snippets, never invent the host."""
    path, question, query = value.partition("?")
    if path in {"/url", "/l/"} and question:
        return path, query.partition("#")[0]
    return None


def _wrapper(url: HttpUrl | None, path: str) -> str:
    if url is None:
        return "relative-redirect"
    if path == "/ck/a" and (url.host == "bing.com" or url.host.endswith(".bing.com")):
        return "bing"
    if path.rstrip("/") == "/l" and (
        url.host == "duckduckgo.com" or url.host.endswith(".duckduckgo.com")
    ):
        return "duckduckgo"
    return "google" if path == "/url" and _GOOGLE.fullmatch(url.host) else "proxy"


def _known_field(key: str, path: str, kind: str) -> bool:
    if kind == "relative-redirect":
        return key in {"q", "url"} if path == "/url" else key == "uddg"
    if kind == "google":
        return key in {"q", "url"}
    return kind == "duckduckgo" and key == "uddg"


def _field(key: str, value: str, path: str, kind: str) -> RedirectField | None:
    if kind == "bing" and key == "u" and value.startswith("a1"):
        return RedirectField(value[2:], kind, form=True, base64=True)
    shaped = (
        direct_prefix(value) or value.startswith("//") or percent_prefix(value, allow_network=True)
    )
    if _known_field(key, path, kind) and shaped:
        return RedirectField(value, kind, form=True)
    # Generic proxy observations require named URL-valued fields. A description or
    # search expression is not a proxy destination even if it starts with a URL.
    if kind != "relative-redirect" and key in _URL_FIELDS and shaped:
        return RedirectField(value, "proxy")
    return None


def _path_proxy(url: HttpUrl | None) -> RedirectField | None:
    if url is None or not (direct_prefix(url.path[1:]) or percent_prefix(url.path[1:])):
        return None
    kind = _PATH_PROXIES.get(url.host)
    if kind is None:
        return None
    # The path-based wrapper owns the following URL, including its query and fragment.
    target = url.url.partition("://")[2].partition("/")[2]
    return RedirectField(target, kind)


def redirect_fields(path: str, query: str, url: HttpUrl | None) -> Iterator[RedirectField]:
    if proxy := _path_proxy(url):
        yield proxy
        return
    if not query:
        return
    kind = _wrapper(url, path)
    # Split before decoding components: %26 in an inner target is not an outer '&'.
    for entry in query.split("&"):
        key, equals, value = entry.partition("=")
        if equals and value and _FIELD_NAME.fullmatch(key):
            found = _field(key.lower(), value, path, kind)
            if found:
                yield found
