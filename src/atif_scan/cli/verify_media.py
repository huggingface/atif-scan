"""Explicitly verify retained v2 media. Local, count-only, no model or remote input."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


def main(argv: list[str]) -> int:
    from ..reader.verify_media import verify_media  # noqa: PLC0415 - lazy v2 SDK

    parser = argparse.ArgumentParser(
        prog="atif-scan verify-media",
        description="Verify inline and sibling blob media in a local ATIF v2 recording. "
        "Print counts only; return 2 for unavailable or unverifiable payloads.",
        allow_abbrev=False,
    )
    parser.add_argument("recording", type=Path)
    args = parser.parse_args(argv)
    try:
        totals = verify_media(args.recording)
    except (OSError, ValueError, RecursionError, OverflowError):
        print("atif-scan verify-media: cannot verify local ATIF media", file=sys.stderr)
        return 2
    print(json.dumps(asdict(totals)))
    return 2 if totals.unavailable else 0
