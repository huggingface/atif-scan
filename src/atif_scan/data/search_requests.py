"""Static search-like HTTP request candidates; never execute shell or Python text.

Only literal request targets in curl/wget invocations and inline Python HTTP calls
are read. A query parameter is evidence of a candidate, not of search semantics,
execution success, or benchmark access. Values stay internal, never in reports.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from . import shell
from .download_cli import CliWord, HttpCli, cli_words, command_introspection, http_cli
from .pysource import parse_module
from .search_urllib import quoted_loop_targets
from .url_candidates import direct_url

QUERY_NAMES = frozenset({"q", "query", "p", "search", "text", "keywords"})
_MAX_COMMAND_CHARS = 512_000
PYTHON_HTTP = frozenset(
    {"requests.get", "requests.post", "httpx.get", "httpx.post", "urllib.request.urlopen"}
)


@dataclass(frozen=True)
class SearchRequest:
    url: str = field(repr=False)
    queries: tuple[str, ...] = field(repr=False)


@dataclass(frozen=True)
class RequestRead:
    requests: tuple[SearchRequest, ...] = ()
    complete: bool = True
    targets: tuple[str, ...] = field(default=(), repr=False)


def url_request(url: str) -> SearchRequest | None:
    """A direct HTTP URL with a nonblank search-like query parameter."""
    target = direct_url(url)
    if target is None:
        return None
    try:
        queries = tuple(
            value
            for key, value in parse_qsl(urlsplit(target).query, max_num_fields=4096)
            if key.lower() in QUERY_NAMES and value.strip()
        )
    except ValueError:
        return None
    return SearchRequest(target, queries) if queries else None


def _with_params(url: str, params: list[tuple[str, str]]) -> str:
    # Validate before urlsplit, which otherwise strips some whitespace/control
    # characters and risks turning a non-operand into an apparent literal URL.
    if (target := direct_url(url)) is None:
        return url
    parts = urlsplit(target)
    query = "&".join(p for p in (parts.query, urlencode(params)) if p)
    return urlunsplit(parts._replace(query=query))


def _dynamic_url_part(value: str) -> bool:
    return any(c in unquote(value) for c in ("$", "`", "{"))


def _literal_target(url: str) -> str | None:
    target = direct_url(url)
    if target is None or _dynamic_url_part(target):
        return None
    try:
        parse_qsl(urlsplit(target).query, max_num_fields=4096)
    except ValueError:
        return None
    return target


def literal_http_target(url: str) -> bool:
    return _literal_target(url) is not None


def _read_targets(targets: list[str]) -> RequestRead:
    requests = tuple(r for url in targets if (r := url_request(url)) is not None)
    literal = [_literal_target(url) for url in targets]
    known = tuple(
        target
        for url, full in zip(targets, literal, strict=True)
        if (target := full or _static_address(url)) is not None
    )
    return RequestRead(requests, all(literal), known)


def _static_address(url: str) -> str | None:
    """Retain a known endpoint if only its query is dynamic, without query evidence."""
    address, sep, query = url.partition("?")
    return (
        _literal_target(address)
        if sep and "#" not in address and _dynamic_url_part(query)
        else None
    )


_GET_FORMS = frozenset({"-d", "--data", "--data-ascii", "--data-raw", "--data-binary"})
_OTHER_BODIES = frozenset({"--json", "-F", "--form", "--form-string", "-T", "--upload-file"})


def _form_pairs(value: str, *, read_file: bool) -> list[tuple[str, str]] | None:
    if value.startswith("@") and read_file:
        return None
    try:
        return parse_qsl(value, max_num_fields=4096)
    except ValueError:
        return None


def _get_param_pairs(option: str, value: str) -> list[tuple[str, str]] | None:
    if option == "--data-urlencode":
        key, sep, content = value.partition("=")
        return [(key, content)] if sep else None
    if option in _GET_FORMS:
        return _form_pairs(value, read_file=option != "--data-raw")
    return None if option in _OTHER_BODIES else []


def _curl_get_params(cli: HttpCli) -> tuple[list[tuple[str, str]], bool]:
    params: list[tuple[str, str]] = []
    complete = True
    for option, value in cli.options:
        if value is not None:
            pairs = _get_param_pairs(option, value)
            if pairs is None:
                complete = False
            else:
                params.extend(pairs)
    return params, complete


def _http_requests(cli: HttpCli) -> RequestRead:
    if cli.display_only or not cli.complete:
        return RequestRead(complete=cli.complete)
    targets = list(cli.targets)
    if not any(option in {"-G", "--get"} for option, _ in cli.options):
        return _read_targets(targets)
    params, complete = _curl_get_params(cli)
    enriched = [_with_params(url, params) for url in targets]
    read = _read_targets(enriched)
    # The direct endpoint can still be known with dynamic query supplements.
    known = tuple(
        target
        for base, full in zip(targets, enriched, strict=True)
        if (target := _literal_target(full) or _literal_target(base) or _static_address(base))
        is not None
    )
    return RequestRead(read.requests, complete and read.complete, known)


def _read_many(reads: list[RequestRead], *, complete: bool = True) -> RequestRead:
    return RequestRead(
        tuple(request for read in reads for request in read.requests),
        complete and all(read.complete for read in reads),
        tuple(target for read in reads for target in read.targets),
    )


_MAX_HTTP_DOTTED_ATTRIBUTES = 2


def _python_http_module(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    parts = []
    func = node.func
    while isinstance(func, ast.Attribute) and len(parts) < _MAX_HTTP_DOTTED_ATTRIBUTES:
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return None
    name = ".".join([func.id, *reversed(parts)])
    return name.rpartition(".")[0] if name in PYTHON_HTTP else None


def _response_expr(node: ast.expr) -> ast.expr | None:
    if isinstance(node, ast.Attribute) and node.attr in {"text", "content", "status_code"}:
        return node.value
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "print" and len(node.args) == 1:
            return node.args[0]
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"read", "decode", "json"}:
            return node.func.value
    return None


def _python_line_call(statement: ast.stmt) -> ast.Call | None:
    if not isinstance(statement, ast.Expr | ast.Assign | ast.AnnAssign):
        return None
    value = statement.value
    for _ in range(5):
        if isinstance(value, ast.Call) and _python_http_module(value):
            return value
        value = _response_expr(value) if value is not None else None
    return None


_MAX_LOOP_ITEMS = 64
_MAX_LOOP_STATEMENTS = 16
_MAX_PYTHON_READS = 256


def _python_loop_args(statement: ast.For, items: ast.expr) -> list[str] | None:
    if (
        not isinstance(statement.target, ast.Name)
        or not isinstance(items, ast.List | ast.Tuple)
        or len(items.elts) > _MAX_LOOP_ITEMS
        or len(statement.body) > _MAX_LOOP_STATEMENTS
        or statement.orelse
    ):
        return None
    values = [
        item.value
        for item in items.elts
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    ]
    return values if len(values) == len(items.elts) else None


def _loop_assignment_ok(statement: ast.stmt, name: str) -> bool:
    if isinstance(statement, ast.Expr):
        expr = statement.value
        return _python_line_call(statement) is not None or (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "print"
            and not expr.keywords
            and all(isinstance(arg, ast.Constant | ast.Name | ast.Attribute) for arg in expr.args)
        )
    return (
        isinstance(statement, ast.Assign)
        and _python_line_call(statement) is not None
        and all(
            isinstance(t, ast.Name) and t.id not in {name, "requests", "httpx", "urllib", "print"}
            for t in statement.targets
        )
    )


def _python_loop_reads(
    statement: ast.For, modules: set[str], consumed: set[ast.Call], items_node: ast.expr
) -> list[RequestRead]:
    """One bounded sequence of strings, no nested flow or general evaluation."""
    items = _python_loop_args(statement, items_node)
    if items is None or not isinstance(statement.target, ast.Name):
        return []
    call = _python_line_call(statement.body[-1])
    if (
        call is not None
        and {"urllib.request", "urllib.parse"} <= modules
        and _python_http_module(call) == "urllib.request"
        and (targets := quoted_loop_targets(statement, call, items)) is not None
    ):
        consumed.add(call)
        return [_read_targets(targets)]
    name = statement.target.id
    if not all(_loop_assignment_ok(stmt, name) for stmt in statement.body):
        return []
    reads = []
    for child in statement.body:
        call = _python_line_call(child)
        if call is not None and _python_http_module(call) in modules:
            consumed.add(call)
            reads.extend(_python_request(call, (name, value)) for value in items)
    return reads


def _loop_items(body: list[ast.stmt], index: int, loop: ast.For) -> ast.expr:
    # Local literal list immediately before the loop, never a general environment.
    if index and isinstance(loop.iter, ast.Name) and loop.iter.id != "urllib":
        match body[index - 1]:
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if name == loop.iter.id:
                return value
    return loop.iter


def _python_targets(code: str) -> RequestRead:
    try:
        tree = parse_module(code)
    except (SyntaxError, ValueError, RecursionError):
        return RequestRead(complete=False)
    reads: list[RequestRead] = []
    modules: set[str] = set()
    consumed: set[ast.Call] = set()
    for index, statement in enumerate(tree.body):
        if isinstance(statement, ast.Import):
            modules.update(alias.name for alias in statement.names if alias.asname is None)
        elif isinstance(statement, ast.For):
            items = _loop_items(tree.body, index, statement)
            reads.extend(_python_loop_reads(statement, modules, consumed, items))
        elif (call := _python_line_call(statement)) is not None and _python_http_module(
            call
        ) in modules:
            consumed.add(call)
            reads.append(_python_request(call))
        if len(reads) >= _MAX_PYTHON_READS:
            return _read_many(reads[:_MAX_PYTHON_READS], complete=False)
    complete = all(_python_http_module(node) is None or node in consumed for node in ast.walk(tree))
    return _read_many(reads, complete=complete)


def _python_params(node: ast.Call) -> list[tuple[str, str]] | None:
    params = next((kw.value for kw in node.keywords if kw.arg == "params"), None)
    if params is None:
        return []
    if not isinstance(params, ast.Dict):
        return None
    pairs = []
    for key, value in zip(params.keys, params.values, strict=True):
        if not (
            isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            return None
        pairs.append((key.value, value.value))
    return pairs


def _python_request(node: ast.Call, loop_item: tuple[str, str] | None = None) -> RequestRead:
    arg = (
        node.args[0]
        if node.args
        else next((kw.value for kw in node.keywords if kw.arg == "url"), None)
    )
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        url = arg.value
    elif isinstance(arg, ast.Name) and loop_item is not None and arg.id == loop_item[0]:
        url = loop_item[1]
    else:
        return RequestRead(complete=False)
    params = _python_params(node)
    found = _read_targets([_with_params(url, params or [])])
    return RequestRead(found.requests, params is not None and found.complete, found.targets)


_GH_SEARCH_VALUES = frozenset(
    [
        "-L",
        "--limit",
        "-R",
        "--repo",
        "--owner",
        "--extension",
        "--filename",
        "--language",
        "--match",
        "--size",
        "--json",
        "-q",
        "--jq",
        "-t",
        "--template",
    ]
)
_GH_API_VALUES = frozenset(
    ["-X", "--method", "-H", "--header", "-f", "--raw-field", "-F", "--field", "--hostname"]
)
_GH_API_FLAGS = frozenset({"--paginate", "--slurp", "--silent", "-i", "--include"})
_GH_API_BASE = "https://api.github.com"


def _gh_default_host(command: shell.Command) -> bool:
    prefix = command.words[: len(command.words) - len(command.argv())]
    return all(
        not item.startswith(("GH_HOST=", "GH_ENTERPRISE_TOKEN="))
        or item.lower() == "gh_host=github.com"
        for item in prefix
    )


def _gh_api_operand(word: str) -> str | None:
    # `gh api` accepts an endpoint path, not a URL in arbitrary option values.
    if word.startswith("//"):
        return None
    target = direct_url(f"{_GH_API_BASE}/{word.lstrip('/')}")
    return target if target and urlsplit(target).path == "/search/code" else None


def _gh_api_fields(cli: HttpCli) -> list[tuple[str, str]] | None:
    params: list[tuple[str, str]] = []
    for option, value in cli.options:
        if option not in {"-f", "--raw-field", "-F", "--field"}:
            continue
        key, sep, content = (value or "").partition("=")
        if not sep or not key or (option in {"-F", "--field"} and content.startswith("@")):
            return None
        params.append((key, content))
    return params


def _gh_api_target(cli: HttpCli, url: str, default_host: bool) -> RequestRead:
    hosts = [value for opt, value in cli.options if opt == "--hostname"]
    host_known = all(value and value.lower() == "github.com" for value in hosts)
    if not (host_known if hosts else default_host):
        return RequestRead(complete=False)
    params = _gh_api_fields(cli)
    methods = [value for opt, value in cli.options if opt in {"-X", "--method"}]
    if params is None or (methods and methods != ["GET"]) or (params and not methods):
        # Field options make POST the default. Only literal GET searches are read.
        return RequestRead(complete=False)
    return _read_targets([_with_params(url, params)])


def _gh_api(args: list[CliWord], default_host: bool) -> RequestRead:
    cli = cli_words(args, _GH_API_VALUES, _GH_API_FLAGS)
    if cli.display_only or not cli.complete:
        return RequestRead(complete=cli.complete)
    if len(cli.targets) != 1 or (url := _gh_api_operand(cli.targets[0])) is None:
        return RequestRead(complete=len(cli.targets) == 1)
    return _gh_api_target(cli, url, default_host)


def gh_code_search_hint(command: shell.Command) -> bool:
    """Scoped unreadable GitHub CLI syntax; not evidence of a request."""
    if command.name != "gh" or command_introspection(command):
        return False
    words = [word for word, _ in command.argv()[1:]]
    return words[:2] == ["search", "code"] or (
        words[:1] == ["api"] and any(_gh_api_operand(word) for word in words[1:])
    )


def _gh_search_code(args: list[CliWord], default_host: bool) -> RequestRead:
    cli = cli_words(args, _GH_SEARCH_VALUES, frozenset())
    if cli.display_only:
        return RequestRead()
    if not cli.complete or not default_host:
        return RequestRead(complete=False)
    query = " ".join(cli.targets)
    if not query.strip():
        return RequestRead(complete=not cli.options)
    target = _with_params("https://github.com/search", [("type", "code"), ("q", query)])
    return _read_targets([target])


def _gh_requests(command: shell.Command) -> RequestRead:
    args = command.argv()[1:]
    words = [word for word, _ in args]
    if words[:2] == ["search", "code"]:
        return _gh_search_code(args[2:], _gh_default_host(command))
    if words[:1] == ["api"] and gh_code_search_hint(command):
        return _gh_api(args[1:], _gh_default_host(command))
    return RequestRead()


def _python_inline(command: shell.Command) -> RequestRead:
    words = [word for word, _ in command.argv()[1:]]
    if "-c" not in words:
        return RequestRead()
    index = words.index("-c")
    if any(word not in {"-u", "-B", "-I", "-S", "-E", "-s", "-q"} for word in words[:index]):
        return RequestRead(complete=False)
    return (
        _python_targets(words[index + 1]) if index + 1 < len(words) else RequestRead(complete=False)
    )


def _command_requests(command: shell.Command) -> RequestRead:
    if not command_introspection(command):
        if command.name in {"curl", "wget"}:
            return _http_requests(http_cli(command))
        if command.name == "gh":
            return _gh_requests(command)
        if command.name in {"python", "python3"}:
            return _python_inline(command)
    return RequestRead()


def _heredoc_requests(command: shell.Command, body: str) -> RequestRead:
    if command_introspection(command) or command.name not in {"python", "python3"}:
        return RequestRead()
    words = [word for word, _ in command.argv()[1:]]
    if any(word not in {"-", "-u", "-B", "-I", "-S"} for word in words):
        return RequestRead()  # a script/-c takes stdin as data, not Python source
    inputs = [op for op, _, _ in command.redirects if op in {"<", "<<", "<<-", "<<<"}]
    if len(inputs) != 1:
        return RequestRead(complete=False)  # multiple redirections may replace this body
    return _python_targets(body)


_DO_TOKEN = re.compile(r"(?:;|\n)\s*do\s+")
_DONE_TOKEN = re.compile(r"\s*done(?=\s|[;&|)]|$)")


def _shell_loop_header(header: shell.Command) -> tuple[str, list[str]] | None:
    words = header.words
    header_words = 3
    # `shell.parse` validates the name and the unquoted `for` / `in` tokens.
    if not (header_words < len(words) <= _MAX_LOOP_ITEMS + header_words):
        return None
    action, name, keyword, *targets = words
    if action != "for" or keyword != "in" or header.substituted:
        return None
    if not all(literal_http_target(target) for target in targets):
        return None
    return name, targets


_LOOP_AUXILIARY = frozenset(
    {"echo", "cat", "grep", "head", "tail", "cut", "tr", "wc", "jq", "sleep"}
)


def _shell_loop_argv(body: shell.Command, name: str, text: str) -> HttpCli | None:
    cli = http_cli(body)
    if not cli.complete or len(cli.target_spans) != 1 or body.substituted:
        return None
    start, end = cli.target_spans[0]
    raw = text[start:end].removeprefix("--url=")
    return cli if raw in {f'"${name}"', f'"${{{name}}}"'} else None


def _loop_auxiliary(command: shell.Command) -> bool:
    if command.substituted or command.nested or len(command.argv()) != len(command.words):
        return False
    return command.name in _LOOP_AUXILIARY or (
        command.name == "printf" and "-v" not in command.words[1:]
    )


def _shell_loop_body(text: str, commands: list[shell.Command], index: int) -> list[shell.Command]:
    header = commands[index]
    body = commands[index + 1 : index + 1 + _MAX_LOOP_STATEMENTS]
    if not body or not _DO_TOKEN.fullmatch(text, header.span[1], body[0].span[0]):
        return []
    for i, cmd in enumerate(body):
        if _DONE_TOKEN.match(text, cmd.span[1]):
            return body[: i + 1]
        if i + 1 < len(body) and text[cmd.span[1] : body[i + 1].span[0]].strip():
            break  # no skipping nested syntax, functions, or another loop header
    return []


def _shell_loop_read(
    text: str, loop: tuple[str, list[str]], body: list[shell.Command]
) -> tuple[int, RequestRead] | None:
    """Read a single downloader among simple observer/filter commands, not flow."""
    name, targets = loop
    downloader = [command for command in body if command.name in {"curl", "wget"}]
    if len(downloader) != 1 or not all(
        command is downloader[0] or _loop_auxiliary(command) for command in body
    ):
        return None
    command = downloader[0]
    cli = _shell_loop_argv(command, name, text)
    return (id(command), _http_requests(HttpCli(tuple(targets), cli.options))) if cli else None


def _shell_loops(text: str, script: shell.Script) -> dict[int, RequestRead]:
    if not script.complete:
        return {}
    reads = {}
    for i, header in enumerate(script.commands):
        loop = _shell_loop_header(header)
        if loop is not None:
            found = _shell_loop_read(text, loop, _shell_loop_body(text, script.commands, i))
            if found is not None:
                reads[found[0]] = found[1]
    return reads


def command_requests(text: str) -> RequestRead:
    """Read recognized static command operands, without claiming execution or delivery."""
    if len(text) > _MAX_COMMAND_CHARS:
        return RequestRead(complete=False)
    script = shell.parse(text)
    loops = _shell_loops(text, script)
    reads = [loops.get(id(command)) or _command_requests(command) for command in script.commands]
    reads += [
        _heredoc_requests(command, text[start:end])
        for (start, end), command in zip(script.bodies, script.body_commands, strict=True)
    ]
    return _read_many(reads, complete=script.complete)
