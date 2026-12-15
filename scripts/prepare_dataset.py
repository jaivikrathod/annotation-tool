#!/usr/bin/env python3
"""Validate a project's annotations and generate a YOLO dataset.

    python scripts/prepare_dataset.py --project-id 1 --train 0.7 --val 0.2 --test 0.1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and generate a YOLO dataset")
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="Generate even if validation reports errors")
    args = parser.parse_args(argv)

    project = str(args.project_id)
    validation_code = cli_main(["validate-dataset", project, "-v"])
    if validation_code != 0 and not args.force:
        print("\nValidation failed. Fix the issues above, or pass --force.", file=sys.stderr)
        return validation_code

    return cli_main(
        [
            "generate-dataset", project,
            "--train", str(args.train),
            "--val", str(args.val),
            "--test", str(args.test),
            "--seed", str(args.seed),
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
