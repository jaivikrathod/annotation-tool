"""Binary mask helpers: run-length encoding and mask → polygon conversion.

Masks crossing the API are **full image resolution** (the same pixel grid as
the annotation coordinates) and run-length encoded, so a 12 MP selection costs
a few kilobytes instead of 12 MB.

RLE format (shared with ``frontend/src/utils/mask.ts``)::

    {"size": [height, width], "counts": [c0, c1, c2, ...]}

Pixels are visited in **row-major** order (left to right, top to bottom).
``counts`` alternates runs of 0 and 1 and always starts with a run of zeros,
which may be 0 long. Row-major rather than COCO's column-major keeps the
browser decoder a trivial loop over the canvas memory layout.

Polygons are lists of ``[x, y]`` points in image pixels. Pixel ``(col, row)``
covers the square ``[col, col+1] x [row, row+1]``, so contours are traced on
pixel *corners*; this makes the polygon's bounding box equal the mask's.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

#: Hard cap on polygon vertices. Label files and the canvas both stay fast, and
#: at this density the outline is visually indistinguishable from the mask.
MAX_POLYGON_POINTS = 400


@dataclass(frozen=True)
class PolygonResult:
    """A traced outline plus what was discarded to produce it."""

    polygon: list[list[float]]
    #: Number of separate regions in the mask. Only the largest is kept.
    parts: int
    area: int


def encode_rle(mask: np.ndarray) -> dict[str, list[int]]:
    """Run-length encode a 2-D boolean mask in row-major order."""
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    height, width = mask.shape
    flat = np.ascontiguousarray(mask, dtype=bool).ravel()
    if flat.size == 0:
        return {"size": [height, width], "counts": []}

    # Indices where the value flips; runs are the gaps between them.
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], changes, [flat.size]))
    counts = np.diff(boundaries).tolist()
    if flat[0]:
        counts.insert(0, 0)
    return {"size": [int(height), int(width)], "counts": [int(c) for c in counts]}


def decode_rle(rle: dict[str, list[int]]) -> np.ndarray:
    """Decode :func:`encode_rle` output back into a boolean mask."""
    size = rle.get("size")
    counts = rle.get("counts")
    if not isinstance(size, list | tuple) or len(size) != 2:
        raise ValueError("RLE size must be [height, width]")
    if not isinstance(counts, list | tuple):
        raise ValueError("RLE counts must be a list")
    height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0:
        raise ValueError("RLE size must be positive")

    total = height * width
    if any(int(c) < 0 for c in counts):
        raise ValueError("RLE counts cannot be negative")
    if sum(int(c) for c in counts) != total:
        raise ValueError(
            f"RLE counts cover {sum(int(c) for c in counts)} pixels, expected {total}"
        )

    values = np.zeros(len(counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, np.asarray(counts, dtype=np.int64))
    return flat.reshape(height, width)


def mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Pixel-corner bounding box ``(x1, y1, x2, y2)`` of a mask, or None if empty."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return (
        float(cols[0]), float(rows[0]),
        float(cols[-1] + 1), float(rows[-1] + 1),
    )


def mask_to_polygon(
    mask: np.ndarray,
    *,
    tolerance: float | None = None,
    max_points: int = MAX_POLYGON_POINTS,
) -> PolygonResult | None:
    """Trace the outline of the largest region of a mask.

    ``tolerance`` is the maximum deviation in image pixels allowed when
    simplifying; by default it scales with the object so small objects keep
    their detail. It grows automatically until ``max_points`` is respected.
    Returns None for an empty mask.
    """
    binary = np.ascontiguousarray(mask, dtype=np.uint8)
    if not binary.any():
        return None

    # Upscale 2x before tracing so contour points land on pixel corners, not
    # pixel centres; otherwise every polygon is half a pixel too small.
    doubled = cv2.resize(
        binary, (binary.shape[1] * 2, binary.shape[0] * 2), interpolation=cv2.INTER_NEAREST
    )
    contours, _ = cv2.findContours(doubled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(largest, closed=True) / 2.0
    epsilon = tolerance if tolerance is not None else max(0.5, perimeter * 0.002)

    approx = cv2.approxPolyDP(largest, epsilon * 2.0, closed=True)
    while len(approx) > max_points:
        # The floor stops a zero tolerance from looping forever.
        epsilon = max(epsilon * 1.5, 0.5)
        approx = cv2.approxPolyDP(largest, epsilon * 2.0, closed=True)

    points = approx.reshape(-1, 2).astype(np.float64)
    # (x+1)//2 maps doubled-grid contour coordinates back onto pixel corners.
    corners = np.floor((points + 1.0) / 2.0)
    polygon = [[float(x), float(y)] for x, y in corners]
    polygon = _dedupe_consecutive(polygon)
    if len(polygon) < 3:
        # A region a pixel or two wide collapses; fall back to its bounding box.
        bbox = mask_bbox(binary.astype(bool))
        assert bbox is not None
        x1, y1, x2, y2 = bbox
        polygon = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    return PolygonResult(polygon=polygon, parts=len(contours), area=int(binary.sum()))


def _dedupe_consecutive(polygon: list[list[float]]) -> list[list[float]]:
    result: list[list[float]] = []
    for point in polygon:
        if not result or result[-1] != point:
            result.append(point)
    if len(result) > 1 and result[0] == result[-1]:
        result.pop()
    return result
