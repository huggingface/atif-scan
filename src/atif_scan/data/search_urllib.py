"""Recognize a fixed urllib endpoint plus one quoted literal loop argument.

Recognize syntax, never evaluate Python. No aliases, flow, arbitrary calls,
reassignments, conversion of other types, or lookups outside this block.
"""

from __future__ import annotations

import ast
from urllib.parse import quote, quote_plus

from .url_syntax import MAX_URL_CHARS, parse_http


def _assignment(node: ast.stmt) -> tuple[str, ast.expr] | None:
    match node:
        case ast.Assign(targets=[ast.Name(id=name)], value=value) if name != "urllib":
            return name, value
    return None


def _quoted_target(node: ast.expr, variable: str) -> tuple[str, str] | None:
    match node:
        case ast.BinOp(
            left=ast.Constant(value=str(prefix)),
            op=ast.Add(),
            right=ast.Call(
                func=ast.Attribute(
                    value=ast.Attribute(value=ast.Name(id="urllib"), attr="parse"),
                    attr=operation,
                ),
                args=[ast.Name(id=name)],
                keywords=[],
            ),
        ) if name == variable and operation in {"quote", "quote_plus"}:
            target = parse_http(prefix)
            if target and target.query.endswith("=") and "#" not in prefix:
                return prefix, operation
    return None


def _literal_headers(node: ast.expr) -> bool:
    return isinstance(node, ast.Dict) and all(
        isinstance(item, ast.Constant) and isinstance(item.value, str)
        for item in (*node.keys, *node.values)
    )


def _request_object(stmt: ast.stmt, address: str) -> str | None:
    match _assignment(stmt):
        case (
            name,
            ast.Call(
                func=ast.Attribute(
                    value=ast.Attribute(value=ast.Name(id="urllib"), attr="request"),
                    attr="Request",
                ),
                args=[ast.Name(id=target)],
                keywords=options,
            ),
        ) if target == address and all(
            kw.arg == "headers" and _literal_headers(kw.value) for kw in options
        ):
            return name
    return None


def _uses_address(loop: ast.For, call: ast.Call, address: str) -> bool:
    match loop.body:
        case [_, wrapper, _]:
            target = _request_object(wrapper, address)
        case [_, _]:
            target = address
        case _:
            return False
    return (
        len(call.args) == 1
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == target
        and not call.keywords
    )


def quoted_loop_targets(loop: ast.For, call: ast.Call, values: list[str]) -> list[str] | None:
    """For an imported urllib.request.urlopen, bind only its proven query values."""
    assignment = _assignment(loop.body[0])
    if not assignment or not isinstance(loop.target, ast.Name) or loop.target.id == "urllib":
        return None
    address, expression = assignment
    template = _quoted_target(expression, loop.target.id)
    if not template or not _uses_address(loop, call, address):
        return None
    prefix, operation = template
    encode = quote if operation == "quote" else quote_plus
    try:
        if all(len(value) <= MAX_URL_CHARS for value in values):
            return [prefix + encode(value) for value in values]
    except UnicodeError:
        pass
    return None
