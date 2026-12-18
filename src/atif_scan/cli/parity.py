"""Compare exactly two local recordings. No discovery, siblings, packs or cache."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..access import access_rules
from ..detectors import builtin_detectors
from ..detectors.priming import builtin_allowances
from ..engine import Engine
from ..output.parity import compare
from ..reader import load_trace


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="atif-scan parity",
        description="Compare two local ATIF recordings by authored turn, recorded calls, "
        "usage, evidence gaps and built-in check results. JSON only, no trace text or paths.",
        epilog="Exit 0: no observed differences (not proof of parity; inspect gaps and "
        "unknown checks). 1: differences. 2: incomplete comparison without observed "
        "differences, usage or input error.",
        allow_abbrev=False,
        exit_on_error=False,
    )
    parser.add_argument("LEFT")
    parser.add_argument("RIGHT")
    try:
        args, extra = parser.parse_known_args(argv)
    except argparse.ArgumentError:
        parser.error("expected exactly two local files")
    if extra:
        parser.error("expected exactly two local files")
    paths = [Path(args.LEFT), Path(args.RIGHT)]
    try:
        if any(path.is_symlink() or not path.is_file() for path in paths):
            raise ValueError("not_regular_file")
        engine = Engine([*builtin_detectors(), *access_rules(), *builtin_allowances()])
        doc = compare(load_trace(paths[0]), load_trace(paths[1]), engine)
        report = json.dumps(doc, indent=2, allow_nan=False)
    except (ValueError, OSError, OverflowError, RecursionError, TypeError):
        print("atif-scan parity: cannot compare local ATIF files", file=sys.stderr)
        return 2
    print(report)
    if doc["result"] == "incomplete":
        return 2
    return int(bool(doc["differences"]))
