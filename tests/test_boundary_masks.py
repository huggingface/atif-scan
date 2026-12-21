"""Synthetic environment records: masking is broader than exposure detection."""

import pytest

from atif_scan import Channel, parse_trace
from atif_scan.data import credentials
from atif_scan.data.model import Locator
from atif_scan.evidence.cite import cite, mask, trace_secrets

TOKEN = "opaqueSynthetic98765+/=="


@pytest.mark.parametrize("separator", ["\x00", r"\n", r"\\n", r"\r\n", r"\0", r"\x00", r"\u0000"])
def test_env_record_propagates_mask_without_generic_exposure(separator):
    output = separator.join(["PATH=/usr/bin", f"SBX_TOKEN={TOKEN}", "LANG=C"])
    trace = parse_trace(
        {
            "steps": [
                {
                    "source": "agent",
                    "message": "",
                    "observation": {"results": [{"content": output}]},
                },
                {"source": "agent", "message": f"repeated {TOKEN}"},
            ]
        }
    )
    assert not list(credentials.find_exposures(output))
    assert TOKEN in trace_secrets(trace)
    assert TOKEN not in credentials.mask(output)
    assert TOKEN not in mask(output)
    assert mask(f"{TOKEN}\n{output}").startswith("***\n")
    # A locator cutting through the bare copy must fall back to the masked field.
    at = Locator(1, Channel.MESSAGE, span=(9, 15))
    assert cite(trace, at)["match"] == "repeated ***"


def test_env_boundaries_do_not_collect_ordinary_values_or_references():
    text = r"PATH=/usr/bin\nLABEL=ordinaryText456\nSBX_TOKEN=${TOKEN}\nLANG=C"
    assert not trace_secrets(parse_trace({"steps": [{"source": "agent", "message": text}]}))
