#!/usr/bin/env python3
"""Start a local training run and follow its progress.

    python scripts/train.py --project-id 1 --epochs 50 --model nano
    python scripts/train.py --project-id 1 --continue-from run_20260914_153000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a YOLO detection model locally")
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument("--dataset-id", type=int, default=None)
    parser.add_argument("--model", default="nano", choices=["nano", "small", "medium", "large"])
    parser.add_argument("--continue-from", default=None, metavar="RUN_ID")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args(argv)

    argv_out = [
        "train", str(args.project_id),
        "--model", args.model,
        "--epochs", str(args.epochs),
        "--imgsz", str(args.imgsz),
        "--batch", str(args.batch),
        "--device", args.device,
        "--workers", str(args.workers),
    ]
    if args.dataset_id:
        argv_out += ["--dataset-id", str(args.dataset_id)]
    if args.continue_from:
        argv_out += ["--continue-from", args.continue_from]
    if args.no_wait:
        argv_out.append("--no-wait")

    return cli_main(argv_out)


if __name__ == "__main__":
    sys.exit(main())
