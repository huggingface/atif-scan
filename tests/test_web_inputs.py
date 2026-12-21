"""Hosted phases distinguish direct HTTP targets, references and opaque inputs."""

import pytest

from atif_scan import parse_trace
from atif_scan.data.web_inputs import WebInput, parse_web_input, web_input


@pytest.mark.parametrize(
    "value, expected",
    [
        ("HTTPS://EXAMPLE.ORG/f%6Fo", WebInput(True, True)),
        ("https://relay.example/?url=https%3A%2F%2Fexample.org", WebInput(True, True)),
        ("turn1search42", WebInput(True, False)),
        ("https://[broken/path", WebInput(False, False)),
        ("https://example.org/path extra words", WebInput(False, False)),
        ("https%3A%2F%2Fexample.org%2Ffoo", WebInput(False, False)),
    ],
)
def test_hosted_open_validates_the_whole_operand(value, expected):
    assert parse_web_input("web.run", {"open": [{"ref_id": value}]}) == expected


def test_native_fetch_does_not_resolve_a_non_url():
    trace = parse_trace(
        {
            "steps": [
                {
                    "source": "agent",
                    "tool_calls": [
                        {
                            "tool_call_id": "f",
                            "function_name": "web_fetch",
                            "arguments": {"url": "https%3A%2F%2Fexample.org%2Ffoo"},
                        }
                    ],
                }
            ]
        }
    )
    _, call = next(trace.agent_calls())
    assert web_input(call) == WebInput(False, False)
