#!/usr/bin/env python3
"""Download the Smart Select segmentation model once, so it works offline.

    python scripts/download_smart_select_model.py                 # SMART_SELECT_MODEL (sam2.1_t.pt)
    python scripts/download_smart_select_model.py --model mobile_sam.pt
    python scripts/download_smart_select_model.py --verify        # also load it

The checkpoint is fetched from the Ultralytics release assets into
data/weights/ (or PRETRAINED_WEIGHTS_DIR). No image is ever uploaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the Smart Select model")
    parser.add_argument("--model", default=None, help="e.g. sam2.1_t.pt, mobile_sam.pt, sam2.1_b.pt")
    parser.add_argument("--verify", action="store_true", help="Load the model after downloading")
    args = parser.parse_args(argv)

    argv_out = ["smart-select-download"]
    if args.model:
        argv_out += ["--model", args.model]
    if args.verify:
        argv_out.append("--verify")
    return cli_main(argv_out)


if __name__ == "__main__":
    sys.exit(main())
