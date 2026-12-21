"""Static command-line roles shared by download, search and repository checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from . import shell
from .url_actions import decoded_operand

if TYPE_CHECKING:
    from collections.abc import Iterator

# Deliberate CLI subset. Unknown options may consume a URL-looking value, so
# stop rather than guessing based on whether a word begins with a hyphen.
_CURL_VALUES = frozenset(
    [
        "-o",
        "--output",
        "-H",
        "--header",
        "-A",
        "--user-agent",
        "-e",
        "--referer",
        "-u",
        "--user",
        "-x",
        "--proxy",
        "-X",
        "--request",
        "-d",
        "--data",
        "--data-raw",
        "--data-ascii",
        "--data-binary",
        "--data-urlencode",
        "--json",
        "-F",
        "--form",
        "--form-string",
        "-w",
        "--write-out",
        "--connect-timeout",
        "--max-time",
        "--retry",
        "--retry-delay",
        "--retry-max-time",
        "--max-redirs",
        "--proto",
        "--proto-redir",
        "--proto-default",
        "--tls-max",
        "--continue-at",
        "-C",
        "-m",
        "--resolve",
        "--connect-to",
        "--cacert",
        "--cert",
        "--key",
        "--url",
        "--interface",
        "-b",
        "--cookie",
        "-c",
        "--cookie-jar",
        "-T",
        "--upload-file",
        "--oauth2-bearer",
    ]
)
_CURL_FLAGS = frozenset(
    [
        "-s",
        "--silent",
        "-S",
        "--show-error",
        "-f",
        "--fail",
        "--fail-with-body",
        "-L",
        "--location",
        "-k",
        "--insecure",
        "-q",
        "--disable",
        "-G",
        "--get",
        "-g",
        "--globoff",
        "-I",
        "--head",
        "-i",
        "--include",
        "-v",
        "--verbose",
        "-4",
        "--ipv4",
        "-6",
        "--ipv6",
        "--compressed",
        "--retry-all-errors",
        "--retry-connrefused",
        "--http1.0",
        "--http1.1",
        "--http2",
        "--http2-prior-knowledge",
        "--http3",
        "--http3-only",
        "--tlsv1",
        "--tlsv1.0",
        "--tlsv1.1",
        "--tlsv1.2",
        "--tlsv1.3",
        "-#",
        "--progress-bar",
        "--no-progress-meter",
        "-O",
        "--remote-name",
        "-J",
        "--remote-header-name",
    ]
)
_WGET_VALUES = frozenset(
    [
        "-O",
        "--output-document",
        "-o",
        "--output-file",
        "-a",
        "--append-output",
        "-U",
        "--user-agent",
        "-P",
        "--directory-prefix",
        "-e",
        "--execute",
        "--header",
        "--referer",
        "--post-data",
        "--post-file",
        "--user",
        "--password",
        "-t",
        "--tries",
        "-T",
        "--timeout",
        "--connect-timeout",
        "--read-timeout",
        "--max-redirect",
        "--waitretry",
        "--secure-protocol",
    ]
)
_WGET_FLAGS = frozenset(
    [
        "-q",
        "--quiet",
        "-v",
        "--verbose",
        "--no-verbose",
        "-nv",
        "-c",
        "--continue",
        "-N",
        "--timestamping",
        "-S",
        "--server-response",
        "--no-check-certificate",
        "--spider",
    ]
)
_DISPLAY_ONLY = frozenset({"--help", "--version"})
_END_OF_OPTIONS = "--"


@dataclass(frozen=True)
class HttpCli:
    """Known option roles in a curl/wget invocation; values stay in memory."""

    targets: tuple[str, ...] = field(default=(), repr=False)
    options: tuple[tuple[str, str | None], ...] = field(default=(), repr=False)
    complete: bool = True
    display_only: bool = False
    target_spans: tuple[shell.Span, ...] = ()


def command_introspection(command: shell.Command) -> bool:
    """The shell reader unwraps command -v/-V; neither invokes the program."""
    prefix = command.words[: len(command.words) - len(command.argv())]
    return any(
        word.rsplit("/", 1)[-1] == "command"
        and any(
            option in _DISPLAY_ONLY or re.fullmatch(r"-[p]*[vV][p]*", option)
            for option in prefix[i + 1 :]
        )
        for i, word in enumerate(prefix)
    )


type CliWord = tuple[str, shell.Span]
type _CliOption = tuple[str, str | None, shell.Span]


def _value_option(
    option: str, word: CliWord | None, words: Iterator[CliWord]
) -> list[_CliOption] | None:
    operand = word if word is not None else next(words, None)
    return [(option, *operand)] if operand is not None else None


def _short_options(
    word: str,
    span: shell.Span,
    words: Iterator[CliWord],
    values: frozenset[str],
    flags: frozenset[str],
) -> list[_CliOption] | None:
    options: list[_CliOption] = []
    for i, char in enumerate(word[1:], 2):
        option = "-" + char
        if option in values:
            parsed = _value_option(option, (word[i:], span) if word[i:] else None, words)
            return [*options, *parsed] if parsed is not None else None
        if option not in flags:
            return None
        options.append((option, None, span))
    return options or None


def _http_options(
    word: str,
    span: shell.Span,
    words: Iterator[CliWord],
    values: frozenset[str],
    flags: frozenset[str],
) -> list[_CliOption] | None:
    if not word.startswith("--") and word not in flags:
        return _short_options(word, span, words, values, flags)
    option, sep, attached = word.partition("=")
    if option in values:
        return _value_option(option, (attached, span) if sep else None, words)
    return [(option, None, span)] if not sep and option in flags else None


def cli_words(args: list[CliWord], value_options: frozenset[str], flags: frozenset[str]) -> HttpCli:
    """Parse values by role instead of assuming that URL-looking words are endpoints."""
    words = iter(args)
    operands: list[CliWord] = []
    options: list[tuple[str, str | None]] = []
    complete = True
    for word, span in words:
        if word in _DISPLAY_ONLY:
            return HttpCli(display_only=True)
        if word == _END_OF_OPTIONS:
            operands.extend(words)
            break
        if word == "-" or not word.startswith("-"):
            operands.append((word, span))
            continue
        parsed = _http_options(word, span, words, value_options, flags)
        if parsed is None:
            complete = False
            break
        options.extend((key, value) for key, value, _ in parsed)
        operands.extend(
            (value, at) for key, value, at in parsed if key == "--url" and value is not None
        )
    return HttpCli(
        tuple(word for word, _ in operands),
        tuple(options),
        complete,
        target_spans=tuple(span for _, span in operands),
    )


def http_cli(command: shell.Command) -> HttpCli:
    """Parse HTTP operands independently of headers, bodies and destinations."""
    if command_introspection(command) or command.name not in {"curl", "wget"}:
        return HttpCli(display_only=True)
    values, flags = (
        (_CURL_VALUES, _CURL_FLAGS) if command.name == "curl" else (_WGET_VALUES, _WGET_FLAGS)
    )
    cli = cli_words(command.argv()[1:], values, flags)
    if not cli.complete:
        return cli
    return HttpCli(
        tuple(
            decoded_operand(command, target, span) or target
            for target, span in zip(cli.targets, cli.target_spans, strict=True)
        ),
        cli.options,
        target_spans=cli.target_spans,
        display_only=cli.display_only,
    )


# Only argv in a request role is action evidence. Headers, request bodies, local
# filenames, proxy settings, write-out formats and a git clone's destination are not.
GIT_CLONE_VALUES = {
    "-b",
    "--branch",
    "-o",
    "--origin",
    "-u",
    "--upload-pack",
    "--depth",
    "--shallow-since",
    "--shallow-exclude",
    "--filter",
    "-j",
    "--jobs",
    "-c",
    "--config",
    "--reference",
    "--reference-if-able",
    "--separate-git-dir",
    "--template",
    "--server-option",
}
GIT_CLONE_SWITCHES = {
    "-q",
    "--quiet",
    "-v",
    "--verbose",
    "--progress",
    "--no-checkout",
    "-n",
    "--bare",
    "--mirror",
    "--single-branch",
    "--no-single-branch",
    "--recurse-submodules",
    "--no-tags",
    "--shallow-submodules",
    "--no-local",
    "--no-hardlinks",
    "--dissociate",
}


def _clone_operand(words: Iterator[CliWord]) -> CliWord | None:
    for word, span in words:
        flag, sep, _ = word.partition("=")
        if word == "--":
            return next(words, None)
        if not word.startswith("-"):
            return word, span
        if flag in GIT_CLONE_VALUES:
            if not sep:
                next(words, None)
        elif flag not in GIT_CLONE_SWITCHES:
            break
    return None


def download_cli(command: shell.Command) -> HttpCli:
    """Like http_cli, also recognizing the repository argument of git clone."""
    if command.name != "git" or command_introspection(command):
        return http_cli(command)
    words = iter(command.argv()[1:])
    first = next(words, None)
    if not first or first[0] != "clone":
        return HttpCli(display_only=True)
    if target := _clone_operand(words):
        word, span = target
        return HttpCli((decoded_operand(command, word, span) or word,), target_spans=(span,))
    return HttpCli(complete=False)


@dataclass(frozen=True)
class DownloadRead:
    """Only proven download operands; gaps are ranges with unresolved argument roles."""

    targets: tuple[CliWord, ...] = field(default=(), repr=False)
    gaps: tuple[shell.Span, ...] = ()


_DOWNLOAD = re.compile(r"\b(?:curl|wget|git\s+clone)\b")


def download_operands(text: str) -> DownloadRead:
    script = shell.parse(text)
    if not script.complete:
        # An unfinished quote can hide the entire command from the shell reader.
        return DownloadRead(gaps=((0, len(text)),) if _DOWNLOAD.search(text) else ())
    targets: list[CliWord] = []
    gaps: list[shell.Span] = []
    for command in script.commands:
        if command.name not in {"curl", "wget", "git"}:
            continue
        cli = download_cli(command)
        if not cli.complete:
            gaps.append(command.span)
        elif not cli.display_only:
            targets.extend(zip(cli.targets, cli.target_spans, strict=True))
    return DownloadRead(tuple(targets), tuple(gaps))
