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
    parser.add_argument(
        "--extract",
        type=Path,
        metavar="DIR",
        help="After full verification, save private payloads by digest in a new directory. "
        "Its parent must already exist. Treat the files as untrusted.",
    )
    args = parser.parse_args(argv)
    try:
        totals = verify_media(args.recording, extract=args.extract)
    except (OSError, ValueError, RecursionError, OverflowError):
        action = "verify or extract" if args.extract is not None else "verify"
        print(f"atif-scan verify-media: cannot {action} local ATIF media", file=sys.stderr)
        return 2
    print(json.dumps(asdict(totals)))
    return 2 if totals.unavailable else 0
