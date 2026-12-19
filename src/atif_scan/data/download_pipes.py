"""Read literal download-to-interpreter pipes, not runtime shell behavior.

Recognize adjacent curl/wget and stdin interpreter commands with a small set of
unambiguous options. Do not infer transport through intermediate commands, files,
variables, shell configuration or redirections that replace a pipe endpoint.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from . import shell
from .download_cli import HttpCli, http_cli
from .search_requests import literal_http_target
from .url_candidates import direct_url

if TYPE_CHECKING:
    from collections.abc import Iterator

_CURL_STDOUT_FLAGS = frozenset(
    [
        "-f",
        "-s",
        "-S",
        "-L",
        "-k",
        "-q",
        "--silent",
        "--show-error",
        "--fail",
        "--fail-with-body",
        "--location",
        "--insecure",
        "--disable",
        "-g",
        "--globoff",
    ]
)
_WGET_STDOUT_FLAGS = frozenset({"-q", "-v", "-nv", "--quiet", "--no-verbose", "--verbose"})
_PYTHON = re.compile(r"python(?:[23](?:\.\d+)?)?")
_SHELL_FLAGS = re.compile(r"-[esuvx]+")
_PYTHON_FLAGS = re.compile(r"-[BEsIu]+")
_PIPE = re.compile(r"(?:\s|\\\n)*\|(?:\s|\\\n)*")
_FD = re.compile(r"\d+")


def _args(command: shell.Command) -> list[str] | None:
    argv = command.argv()
    # The reader unwraps `command -v`, `env -S`, etc., but these need not invoke
    # the apparent executable. Only plain wrappers and assignments are in scope.
    prefix = command.words[: len(command.words) - len(argv)]
    if any(
        word not in shell.KEYWORDS
        and word.rsplit("/", 1)[-1] not in {"sudo", "env", "command"}
        and not shell.ASSIGNMENT.match(word)
        for word in prefix
    ):
        return None
    return [word for word, _ in argv[1:]]


def _redirects_fd(command: shell.Command, text: str, fd: int) -> bool:
    for op, _, (start, end) in command.redirects:
        explicit = _FD.match(text, start, end)
        if op.startswith("&") and fd == 1:
            return True
        descriptor = (
            (explicit[0].lstrip("0") or "0") if explicit else ("0" if op.startswith("<") else "1")
        )
        if descriptor == str(fd):
            return True
    return False


def _stdout_options(cli: HttpCli, *, curl: bool) -> bool:
    """HEAD/spider, mixed transports and file output do not qualify."""
    flags = _CURL_STDOUT_FLAGS if curl else _WGET_STDOUT_FLAGS
    output = {"-o", "--output"} if curl else {"-O", "--output-document"}
    stdout = curl  # curl defaults to stdout; wget defaults to a file.
    for option, value in cli.options:
        if option in output:
            if value != "-":
                return False
            stdout = True
        elif option not in flags and option != "--url":
            return False
    return stdout


def _download(command: shell.Command, text: str) -> str | None:
    if command.name not in {"curl", "wget"} or _redirects_fd(command, text, 1):
        return None
    if _args(command) is None:
        return None
    cli = http_cli(command)
    if (
        not cli.complete
        or len(cli.targets) != 1
        or not _stdout_options(cli, curl=command.name == "curl")
    ):
        return None
    url = cli.targets[0]
    return direct_url(url) if literal_http_target(url) else None


def _shell_stdin(args: list[str]) -> bool:
    # Accept short execution flags only; e.g. -c supplies code, -n syntax-checks.
    if "--" in args:
        split = args.index("--")
        flags_args, tail = args[:split], args[split + 1 :]
    else:
        flags_args, tail = args, []
    return all(_SHELL_FLAGS.fullmatch(flag) for flag in flags_args) and (
        not tail or any("s" in flag for flag in flags_args)
    )


def _stdin_interpreter(command: shell.Command, text: str) -> bool:
    args = _args(command)
    if args is None or _redirects_fd(command, text, 0):
        return False
    name = command.name or ""
    if name in shell.SHELLS:
        return _shell_stdin(args)
    return bool(_PYTHON.fullmatch(name)) and all(
        _PYTHON_FLAGS.fullmatch(flag) for flag in (args[:-1] if args[-1:] == ["-"] else args)
    )


def download_pipes(script: shell.Script, text: str) -> Iterator[tuple[str, shell.Span]]:
    """Yield the URL and pipeline span from fully parsed adjacent pipe endpoints."""
    previous: dict[int, shell.Command] = {}
    for cmd in sorted(script.commands, key=lambda c: c.span[0]):
        left = previous.get(cmd.pipeline)
        previous[cmd.pipeline] = cmd
        # Command spans include the operator terminating the left command.
        if left is None or not _PIPE.fullmatch(text, left.span[1] - 1, cmd.span[0]):
            continue
        target = _download(left, text)
        if target is not None and _stdin_interpreter(cmd, text):
            yield target, (left.span[0], cmd.span[1])
