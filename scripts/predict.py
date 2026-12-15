#!/usr/bin/env python3
"""Run inference on a local image or folder.

    python scripts/predict.py --project-id 1 --source ~/photos/new_test.jpg
    python scripts/predict.py --project-id 1 --source ~/photos/new_batch --conf 0.5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local YOLO inference")
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument("--source", required=True, help="Image file or directory")
    parser.add_argument("--run-id", default=None, help="Training run supplying the weights")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    argv_out = [
        "predict", str(args.project_id), args.source,
        "--conf", str(args.conf), "--iou", str(args.iou), "--device", args.device,
    ]
    if args.run_id:
        argv_out += ["--run-id", args.run_id]
    return cli_main(argv_out)


if __name__ == "__main__":
    sys.exit(main())
