#!/usr/bin/env python3
"""Evaluate a trained run on the validation or test split.

    python scripts/validate.py --run-id run_20260914_153000 --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained model locally")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--difficult", action="store_true",
                        help="Also list the failure cases worth annotating")
    args = parser.parse_args(argv)

    code = cli_main(["evaluate", args.run_id, "--split", args.split, "--device", args.device])
    if code == 0 and args.difficult:
        code = cli_main(["difficult-examples", args.run_id, "--split", args.split])
    return code


if __name__ == "__main__":
    sys.exit(main())
