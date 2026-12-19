"""Static URL operands: only an explicit, whole-word decode of one HTTP(S) URL.

The caller must first identify a URL operand, not an option value, a snippet or
a search query. Nothing here runs a command or decodes arbitrary program text.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .url_candidates import extract_urls
from .url_syntax import MAX_URL_CHARS

if TYPE_CHECKING:
    from . import shell

# No URL-safe alphabet extensions here: base64 -d reads standard Base64.
_B64_URL = r"""(['"]?)([A-Za-z0-9+/]{10,8192}={0,2})\1"""
_DECODER = r"base64[ \t]+(?:-d|--decode|-D)"
_PIPE = re.compile(
    r"""\$\([ \t]*(?:echo(?:[ \t]+-n)?|printf[ \t]+(?:%s|'%s'|"%s"))[ \t]+"""
    + _B64_URL
    + r"[ \t]*\|[ \t]*"
    + _DECODER
    + r"[ \t]*\)"
)
_HERE = re.compile(r"\$\([ \t]*" + _DECODER + r"[ \t]*<<<[ \t]*" + _B64_URL + r"[ \t]*\)")
_MAX_WORD = MAX_URL_CHARS + 512


def _active(command: shell.Command, span: shell.Span) -> bool:
    """Quoted shell lookalikes lose their quotes in argv; require real substitution."""
    start, end = span
    return any(start < c.span[0] < c.span[1] < end for c in command.substituted)


def decoded_operand(command: shell.Command, word: str, span: shell.Span) -> str | None:
    """Recognize a single literal URL piped or passed by here-string to base64."""
    if not word.startswith("$(") or len(word) > _MAX_WORD or not _active(command, span):
        return None
    match = _PIPE.fullmatch(word) or _HERE.fullmatch(word)
    # Some decoders emit partial output for malformed or unpadded input.
    if not match or len(match[2]) % 4:
        return None
    token = match[2]
    # The first candidate is the outer URL. Never follow an embedded redirect.
    found = extract_urls(token).candidates
    if found and found[0].span == (0, len(token)) and found[0].transforms == ("base64",):
        return found[0].url
    return None
