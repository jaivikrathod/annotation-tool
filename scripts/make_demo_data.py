#!/usr/bin/env python3
"""Generate synthetic annotated images for smoke-testing the pipeline.

This exists so the full import -> annotate -> train -> predict workflow can be
verified without using real private photographs. Each image contains one
clearly-shaped "test kit" rectangle at a random position, and the script writes
the matching ground-truth boxes so annotation can be seeded automatically.

    python scripts/make_demo_data.py --output /tmp/demo_images --count 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

IMAGE_SIZE = (640, 480)


def make_image(rng: random.Random, path: Path) -> dict:
    """Draw one synthetic scene and return its ground-truth box."""
    background = (
        rng.randint(90, 190), rng.randint(90, 190), rng.randint(90, 190)
    )
    image = Image.new("RGB", IMAGE_SIZE, background)
    draw = ImageDraw.Draw(image)

    # Some texture so the model has to learn a shape, not just "bright pixels".
    for _ in range(24):
        x, y = rng.randint(0, IMAGE_SIZE[0]), rng.randint(0, IMAGE_SIZE[1])
        radius = rng.randint(8, 40)
        shade = tuple(max(0, min(255, c + rng.randint(-40, 40))) for c in background)
        draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=shade)

    # The "test kit": a white elongated stick with two coloured lines.
    kit_width = rng.randint(70, 130)
    kit_height = rng.randint(150, 230)
    x1 = rng.randint(10, IMAGE_SIZE[0] - kit_width - 10)
    y1 = rng.randint(10, IMAGE_SIZE[1] - kit_height - 10)
    x2, y2 = x1 + kit_width, y1 + kit_height

    draw.rounded_rectangle([x1, y1, x2, y2], radius=10, fill=(245, 245, 242),
                           outline=(60, 60, 60), width=3)
    window_top = y1 + kit_height // 4
    draw.rectangle(
        [x1 + kit_width // 4, window_top, x2 - kit_width // 4, window_top + kit_height // 3],
        fill=(255, 255, 255), outline=(120, 120, 120), width=2,
    )
    for offset in (0.35, 0.55):
        line_y = window_top + int(kit_height / 3 * offset)
        draw.line(
            [x1 + kit_width // 3, line_y, x2 - kit_width // 3, line_y],
            fill=(190, 40, 90), width=4,
        )

    image.save(path, quality=92)
    return {"filename": path.name, "x1": x1, "y1": y1, "x2": x2, "y2": y2}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic demo images")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    truth = [
        make_image(rng, output / f"demo_{index:03d}.jpg") for index in range(args.count)
    ]
    (output / "ground_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")

    print(f"Wrote {len(truth)} demo images to {output}")
    print(f"Ground-truth boxes: {output / 'ground_truth.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
