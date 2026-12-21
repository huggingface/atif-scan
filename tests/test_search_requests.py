"""Synthetic parsing contracts for URL operands (never invoked)."""

from __future__ import annotations

from base64 import b64encode

import pytest

from atif_scan.data import shell
from atif_scan.data.download_cli import http_cli
from atif_scan.data.search_requests import command_requests

URL = "https://catalogue.example/Lookup"
ESCAPED = "HTTPS://CATALOGUE.EXAMPLE/%4Cookup"


@pytest.mark.parametrize(
    "command",
    [
        f"curl -O -J '{ESCAPED}'",
        f"curl --url='{ESCAPED}'",
        f"curl --url '{ESCAPED}'",
        f"curl -sS -- '{ESCAPED}'",
        f"wget -qO- '{ESCAPED}'",
    ],
)
def test_cli_uses_canonical_whole_target_and_original_span(command: str):
    cli = http_cli(shell.parse(command).commands[0])
    assert cli.complete
    assert cli.targets == (ESCAPED,)
    ((start, end),) = cli.target_spans
    assert ESCAPED in command[start:end]
    read = command_requests(command)
    assert read.complete and read.targets == (URL,) and not read.requests


@pytest.mark.parametrize(
    "command",
    [
        f"curl -H'{URL}?q=header' https://proxy.example/",
        f"curl --json='{URL}?q=body' https://proxy.example/",
        f"curl -o'{URL}?q=filename' https://proxy.example/",
        f"curl 'https://proxy.example/?next={URL}?q=embedded'",
        f"wget --post-data='{URL}?q=body' https://proxy.example/",
    ],
)
def test_non_target_url_does_not_become_a_request(command: str):
    read = command_requests(command)
    assert read.complete and not read.requests
    assert all(target.startswith("https://proxy.example/") for target in read.targets)


@pytest.mark.parametrize(
    "synthetic",
    [
        "--url=https%3A%2F%2Fcatalogue.example%2FLookup",
        "--unknown 'https://catalogue.example/Lookup?q=ambiguous'",
        "'aHR0cHM6Ly9jYXRhbG9ndWUuZXhhbXBsZS9Mb29rdXA='",
    ],
)
def test_non_direct_operands_are_not_fetched(synthetic: str):
    read = command_requests(f"curl {synthetic}")
    assert not read.complete and not read.targets and not read.requests


def test_get_grouped_short_flags_and_body_value():
    read = command_requests(f"curl -sGd'q=literal+phrase' '{ESCAPED}'")
    assert read.complete and read.targets == (URL + "?q=literal+phrase",)
    assert read.requests[0].queries == ("literal phrase",)


def test_dynamic_query_keeps_the_static_endpoint_but_not_complete_coverage():
    known = command_requests(f'curl "{ESCAPED}?q=${{query}}"')
    unknown = command_requests('curl "https://$host/Lookup?q=synthetic"')
    assert not known.complete and known.targets == (URL,)
    assert not unknown.complete and not unknown.targets


def test_only_explicitly_decoded_operand_counts_as_url():
    token = b64encode(URL.encode()).decode()
    substitution = f"$(printf %s '{token}' | base64 -d)"
    read = command_requests(f'curl --url "{substitution}"')
    assert read.complete and read.targets == (URL,)
    assert command_requests(f'curl --url="{substitution}"').targets == (URL,)
    assert not command_requests(f"curl '{token}'").targets
    header = command_requests(f"""curl -H "{substitution}" 'https://proxy.example/'""")
    assert header.targets == ("https://proxy.example/",)


@pytest.mark.parametrize(
    "body",
    [
        'curl -s "$u"',
        'echo "$u"; curl -s "${u}" | grep demo | head -n 1',
    ],
)
def test_literal_shell_loop_has_local_targets(body: str):
    cmd = f"for u in '{ESCAPED}' 'https://proxy.example/?q=case'; do {body}; done"
    read = command_requests(cmd)
    assert read.complete
    assert read.targets == (URL, "https://proxy.example/?q=case")
    assert read.requests[0].queries == ("case",)


@pytest.mark.parametrize(
    "body",
    [
        "curl -s '$u'",
        'u=https://other.example; curl -s "$u"',
        'curl -s "https://other.example/$u"',
        'curl -H "$u" https://proxy.example/',
    ],
)
def test_shell_loop_does_not_interpolate_non_operands_or_general_shell(body: str):
    read = command_requests(f"for u in '{ESCAPED}'; do {body}; done")
    assert URL not in read.targets


def test_scoped_literal_python_loop_and_inert_function():
    command = (
        "python3 - <<'PY'\n"
        "import requests\n"
        f"for u in ['{ESCAPED}', 'https://proxy.example/?q=case']:\n"
        "    r = requests.get(u)\n"
        "    print('task', u); print(r.status_code)\n"
        "def inert():\n"
        "    requests.get('https://unused.example/?q=never')\n"
        "PY"
    )
    read = command_requests(command)
    assert not read.complete
    assert read.targets == (URL, "https://proxy.example/?q=case")
    assert [request.queries for request in read.requests] == [("case",)]
