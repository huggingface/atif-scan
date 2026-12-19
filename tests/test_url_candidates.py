"""Synthetic URL sightings and the original spans used for review."""

import base64
from urllib.parse import quote

import pytest

from atif_scan.data.url_candidates import (
    MAX_REDIRECT_DEPTH,
    MAX_SURFACE_CHARS,
    MAX_SURFACE_TOKENS,
    UrlBudget,
    direct_url,
    extract_urls,
)
from atif_scan.data.url_syntax import MAX_URL_CHARS, parse_http

TARGET = "https://source.example/Some%2DPath?Keep=UP%26Down#Tag"
CANONICAL = "https://source.example/Some-Path?Keep=UP%26Down#Tag"


def _b64(value: str, *, urlsafe: bool = True, padded: bool = True) -> str:
    encoder = base64.urlsafe_b64encode if urlsafe else base64.b64encode
    text = encoder(value.encode("utf-8")).decode("ascii")
    return text if padded else text.rstrip("=")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (TARGET, CANONICAL),
        (TARGET + "%FF/", CANONICAL + "%FF/"),
        (
            "HTTPS://%53OURCE.Example.:443/a%7eb%2Fc?a=%2D+",
            "https://source.example:443/a~b%2Fc?a=%2D+",
        ),
        ("http://[2001:0DB8::001]:8080/U", "http://[2001:db8::1]:8080/U"),
        ("http://127.0.0.1", "http://127.0.0.1"),
        ("http://Loopback/A?B=?#", "http://loopback/A?B=?#"),
        ("https://bücher.example/archive", "https://xn--bcher-kva.example/archive"),
        (
            "https://source.example/?key=one&amp;key=two",
            "https://source.example/?key=one&amp;key=two",
        ),
    ],
)
def test_direct_whole_operands(source, expected):
    assert direct_url(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        " " + TARGET,
        TARGET + " ",
        TARGET + "\x00",
        TARGET + "\u202e",
        TARGET + "%0A",
        r"https:\/\/source.example\/path",
        r"https://source.example\@other.example",
        "https://user:pass@source.example/file",
        "https://source.example@other.example/file",
        "https://source.example%40other.example/file",
        "https://source.example%2fpath",
        "https://source.example:0/file",
        "https://source.example:65536/file",
        "https://source.example:not-a-port/file",
        "https://[::1]other.example/file",
        "https://[::1%25eth0]/file",
        "https://[::1/file",
        "https:///source.example/file",
        "https://source.example/%",
        "https://source.example/%ZZ",
        "https://source..example/file",
        "https://source.example/${variable}",
        "//source.example/path",
        quote(TARGET, safe=""),
        _b64(TARGET),
    ],
)
def test_direct_does_not_guess_or_unwrap(source):
    assert direct_url(source) is None


@pytest.mark.parametrize(
    ("spelling", "outer_host", "chain"),
    [
        (
            "https://www.bing.com/ck/a?!&&u=a1" + _b64(TARGET, padded=False),
            "www.bing.com",
            ("bing", "base64"),
        ),
        (
            "https://bing.com/ck/a?u=a1" + quote(_b64(TARGET), safe=""),
            "bing.com",
            ("bing", "percent", "base64"),
        ),
        (
            "//duckduckgo.com/l/?uddg=" + quote(TARGET, safe=""),
            "duckduckgo.com",
            ("scheme-relative", "duckduckgo", "percent"),
        ),
        (
            "https://www.google.co.uk/url?sa=t&amp;url=" + quote(TARGET, safe=""),
            "www.google.co.uk",
            ("html", "google", "percent"),
        ),
        ("https://google.com/url?q=" + quote(TARGET, safe=""), "google.com", ("google", "percent")),
        (
            "https://proxy.example/iframe?u=" + quote(TARGET, safe=""),
            "proxy.example",
            ("proxy", "percent"),
        ),
        (
            "https://proxy.example/fetch?target=" + quote(quote(TARGET, safe=""), safe=""),
            "proxy.example",
            ("proxy", "percent", "percent"),
        ),
    ],
)
def test_wrappers_keep_the_outer_url_and_provenance(spelling, outer_host, chain):
    text = 'prefix <a href="' + spelling + '">visit</a>'
    result = extract_urls(text)
    assert result.complete
    outer, inner = result.candidates
    assert not outer.embedded and outer.host == outer_host
    assert inner.embedded and inner.url == CANONICAL
    assert inner.host == "source.example" and inner.path == "/Some-Path"
    assert inner.transforms == chain
    assert outer.span == inner.span == (16, 16 + len(spelling))
    assert text[slice(*inner.span)] == spelling


def test_json_proxy_can_reveal_html_escaped_scheme_relative_redirect():
    duck = "//duckduckgo.com/l/?uddg=" + quote(TARGET, safe="") + "&amp;rut=ignore"
    outer = "https://proxy.example/fetch?url=" + quote(duck, safe="")
    spelling = outer.replace("/", r"\/").replace("=", r"\u003d")
    text = f'π🧪 Synthetic row: "{spelling}".'
    outer, wrapper, inner = extract_urls(text).candidates
    assert not outer.embedded and wrapper.embedded and inner.embedded
    assert wrapper.host == "duckduckgo.com"
    assert inner.url == CANONICAL
    assert inner.transforms == (
        "json",
        "proxy",
        "percent",
        "html",
        "scheme-relative",
        "duckduckgo",
        "percent",
    )
    assert text[slice(*inner.span)] == spelling


@pytest.mark.parametrize(("host", "kind"), [("r.jina.ai", "jina"), ("ghproxy.net", "ghproxy")])
def test_path_proxy_requires_an_exact_host_and_whole_http_url(host, kind):
    spelling = f"https://{host}/{TARGET}"
    text = f"Try [{spelling}]; decoy https://{host}.other.example/{TARGET}"
    outer, inner, decoy = extract_urls(text).candidates
    assert not outer.embedded and not decoy.embedded
    assert inner.embedded and inner.url == CANONICAL and inner.transforms == (kind,)
    assert text[slice(*inner.span)] == spelling


def test_relative_redirect_snippet_has_no_outer_host():
    for prefix in ("/url?q=", "/url?url=", "/l/?uddg="):
        spelling = prefix + quote(TARGET, safe="")
        result = extract_urls("see (" + spelling + ")")
        assert result.complete
        (inner,) = result.candidates
        assert inner.url == CANONICAL and inner.embedded
        assert inner.transforms == ("relative-redirect", "percent")
        assert inner.span == (5, 5 + len(spelling))


def test_json_html_and_percent_transform_order_with_source_offsets():
    spelling = r"https\u003a\/\/google.com\/url?sa=t&#38;q=" + quote(TARGET, safe="")
    text = r'["' + spelling + r'"]'
    outer, inner = extract_urls(text).candidates
    assert outer.transforms == ("json", "html")
    assert inner.transforms == ("json", "html", "google", "percent")
    assert inner.url == CANONICAL
    assert text[slice(*outer.span)] == text[slice(*inner.span)] == spelling


@pytest.mark.parametrize(
    ("spelling", "chain", "embedded"),
    [
        (r"\u0068ttps://source.example/Some%2DPath?Keep=UP%26Down#Tag", ("json",), False),
        ("https&colon;&sol;&sol;source.example/Some%2DPath?Keep=UP%26Down#Tag", ("html",), False),
        (quote(TARGET, safe=""), ("percent",), True),
        (quote(quote(TARGET, safe=""), safe=""), ("percent", "percent"), True),
        (_b64(TARGET, padded=False), ("base64",), True),
        (_b64("HTTPS" + TARGET[5:]), ("base64",), True),
        (TARGET.replace("%2D", "\\\n%2D"), ("line-continuation",), False),
    ],
)
def test_standalone_whole_url_representations(spelling, chain, embedded):
    surface = "see 【" + spelling + "】."
    result = extract_urls(surface)
    assert result.complete
    (candidate,) = result.candidates
    assert candidate.embedded == embedded
    assert candidate.url == CANONICAL
    assert candidate.transforms == chain
    assert surface[slice(*candidate.span)] == spelling
    assert "source.example" not in repr(result)
    assert "source.example" not in repr(parse_http(TARGET))


@pytest.mark.parametrize("urlsafe", [True, False])
@pytest.mark.parametrize("padded", [True, False])
def test_base64_alphabets_and_padding(urlsafe, padded):
    value = "https://source.example/?q=☺?"
    token = _b64(value, urlsafe=urlsafe, padded=padded)
    (candidate,) = extract_urls(token).candidates
    assert candidate.url == value
    assert candidate.transforms == ("base64",)


def test_form_plus_applies_only_to_known_form_fields():
    target = "https://source.example/?Keep=a+b"
    google = "https://google.com/url?q="
    proxy = "https://proxy.example/?url="
    assert extract_urls(google + target).candidates[0].host == "google.com"
    assert len(extract_urls(google + target).candidates) == 1
    assert extract_urls(google + quote(target, safe="")).candidates[1].url == target
    assert extract_urls(proxy + target).candidates[1].url == target


def test_only_extract_whole_well_formed_embedded_values():
    encoded = quote(TARGET, safe="")
    base64_url = _b64(TARGET)
    spellings = [
        "https://other.example/path/" + TARGET,
        "https://other.example/?q=" + TARGET,
        "https://other.example/?description=" + encoded,
        "https://google.com.evil.example/url?q=" + encoded,
        "https://other.example/?uddg=" + encoded,
        "https://other.example/?url=not-a-url," + encoded,
        "https://other.example/?q=" + base64_url,
        "https://other.example/#u=" + encoded,
        "https://other.example/?x=https%3A%2F%2Frelay.example%2F%3Furl%3D" + encoded,
        "https://source.example.evil.invalid/",
        "https://source.example@other.example/",
        "ftp://other.example/x=" + TARGET,
        "data:text/plain," + base64_url,
        "data:text/plain," + TARGET,
        "site:" + TARGET,
        "-site:https://other.example/path?url=" + TARGET,
        "opaque_" + base64_url,
        base64_url + "=x",
        base64_url + ".suffix",
        _b64("https://source.example/embedded text"),
        _b64("https://source.example/\nbad"),
    ]
    result = extract_urls("\n".join(spellings))
    assert result.complete
    assert all(c.host != "source.example" for c in result.candidates)
    assert not any(c.embedded for c in result.candidates)


def test_raw_pipe_delimits_urls_and_base64_in_cli_text():
    literal = "https://github.com/example/demo/issues/7"
    encoded = _b64(TARGET)
    text = f"sed -i 's|old|curl {literal}|e' docs.md; echo {encoded}|base64 -d"
    result = extract_urls(text)
    assert result.complete
    url, embedded = result.candidates
    assert url.url == literal and embedded.url == CANONICAL and embedded.embedded
    assert text[slice(*url.span)] == literal
    assert text[slice(*embedded.span)] == encoded
    assert direct_url(literal + "|e") is None


def test_semicolon_and_escaped_pipe_stay_part_of_url_components():
    literal = "https://source.example/part;v=1%7C2?query=a;b"
    (candidate,) = extract_urls(f"'{literal}'").candidates
    assert candidate.url == literal
    (candidate,) = extract_urls(literal).candidates
    assert candidate.url == literal


def test_link_boundaries_and_repeated_spans():
    markdown = "https://source.example/Named_(file)"
    text = f"[click]({markdown}) and {TARGET}. Then {TARGET}."
    result = extract_urls(text)
    assert result.complete
    assert [c.url for c in result.candidates] == [markdown, CANONICAL, CANONICAL]
    assert [text[slice(*c.span)] for c in result.candidates] == [markdown, TARGET, TARGET]


def test_query_dedup_at_same_span_and_nested_redirects():
    relay = "https://proxy.example/?target=" + quote(TARGET, safe="")
    twice = "https://other.example/?dest=" + quote(relay, safe="")
    twice += "&url=" + quote(relay, safe="")
    outer, inner, target = extract_urls(twice).candidates
    assert [c.host for c in (outer, inner, target)] == [
        "other.example",
        "proxy.example",
        "source.example",
    ]
    assert target.transforms == ("proxy", "percent", "proxy", "percent")
    assert outer.span == inner.span == target.span == (0, len(twice))


def test_depth_keeps_seen_urls_but_records_remaining_evidence():
    value = TARGET
    for i in range(MAX_REDIRECT_DEPTH + 1):
        value = f"https://relay{i}.example/?dest=" + quote(value, safe="")
    result = extract_urls(value)
    assert not result.complete
    assert len(result.candidates) == MAX_REDIRECT_DEPTH + 1
    assert not any(c.host == "source.example" for c in result.candidates)


def test_explicit_truncation_does_not_poison_later_sightings():
    text = "bad https://source.example/path... and " + TARGET
    result = extract_urls(text)
    assert not result.complete
    (candidate,) = result.candidates
    assert candidate.url == CANONICAL
    assert text[slice(*candidate.span)] == TARGET


@pytest.mark.parametrize(
    "text",
    [
        "https://source.example/cut%2",
        r"https://source.example/cut\u003",
        "https%3A%2F%2Fsource.example%2Fcut%2",
    ],
)
def test_visibly_partial_escapes_are_incomplete(text):
    result = extract_urls(text)
    assert not result.complete and not result.candidates
    malformed = extract_urls("https://source.example/not-cut%Z")
    assert malformed.complete and not malformed.candidates


def test_large_decoys_and_overlong_relevant_tokens():
    decoys = "z" * (MAX_SURFACE_CHARS // 2)
    result = extract_urls(f"{decoys} {TARGET}")
    assert result.complete and len(result.candidates) == 1
    overlong = "https://source.example/" + "z" * MAX_URL_CHARS
    result = extract_urls(f"{overlong} {TARGET}")
    assert not result.complete
    assert [c.url for c in result.candidates] == [CANONICAL]


def test_scope_and_shared_budget_cutoffs_are_not_clean_results():
    text = f"{TARGET} " + "x" * MAX_SURFACE_CHARS
    result = extract_urls(text)
    assert not result.complete and len(result.candidates) == 1
    budget = UrlBudget(remaining_chars=len(TARGET) - 1)
    result = extract_urls(TARGET, budget)
    assert not result.complete and not result.candidates
    assert not extract_urls(TARGET, budget).complete


def test_token_budget_retains_observed_prefix():
    result = extract_urls("http://one.example " * (MAX_SURFACE_TOKENS + 1))
    assert not result.complete
    assert len(result.candidates) == MAX_SURFACE_TOKENS
    budget = UrlBudget(remaining_tokens=1)
    assert extract_urls(TARGET, budget).complete
    assert not extract_urls(TARGET, budget).complete


def test_decode_budget_does_not_hide_a_following_literal():
    budget = UrlBudget(remaining_decode_bytes=5)
    text = _b64(TARGET) + " " + TARGET
    result = extract_urls(text, budget)
    assert not result.complete
    (candidate,) = result.candidates
    assert candidate.url == CANONICAL
    assert not candidate.embedded


def test_encoding_layer_exhaustion_and_non_utf8_wrapper():
    overencoded = TARGET
    for _ in range(3):
        overencoded = quote(overencoded, safe="")
    result = extract_urls(f"{overencoded} https%3A%2F%2Fsource.example%2F%FF {TARGET}")
    assert not result.complete
    assert [c.url for c in result.candidates] == [CANONICAL]
