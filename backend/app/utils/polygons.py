"""Pure polygon helpers, in original-image pixels.

Kept free of OpenCV and numpy so schemas and the annotation service can use
them without pulling in imaging dependencies.
"""

from __future__ import annotations

import math

#: Upper bound on vertices accepted from a client. Traced polygons are capped
#: far lower (``app.utils.masks.MAX_POLYGON_POINTS``); this only stops abuse.
MAX_POLYGON_INPUT_POINTS = 5000


def validate_polygon(polygon: list[list[float]]) -> list[list[float]]:
    """Check shape and finiteness. Raises ``ValueError`` with a readable message."""
    if len(polygon) < 3:
        raise ValueError("A polygon needs at least 3 points")
    if len(polygon) > MAX_POLYGON_INPUT_POINTS:
        raise ValueError(f"A polygon may have at most {MAX_POLYGON_INPUT_POINTS} points")
    cleaned: list[list[float]] = []
    for point in polygon:
        if len(point) != 2:
            raise ValueError("Every polygon point must be [x, y]")
        x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Polygon coordinates must be finite numbers")
        cleaned.append([x, y])
    return cleaned


def polygon_bbox(polygon: list[list[float]]) -> tuple[float, float, float, float]:
    """Bounding box ``(x1, y1, x2, y2)`` of a polygon."""
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def clip_polygon(
    polygon: list[list[float]], image_width: int, image_height: int
) -> list[list[float]]:
    """Clamp every vertex into the image bounds."""
    return [
        [min(max(float(x), 0.0), float(image_width)), min(max(float(y), 0.0), float(image_height))]
        for x, y in polygon
    ]


def remap_polygon(
    polygon: list[list[float]],
    old_box: tuple[float, float, float, float],
    new_box: tuple[float, float, float, float],
) -> list[list[float]]:
    """Move/scale a polygon so its old bounding box lands on a new one.

    This is how a segmentation annotation follows the box's move and resize
    handles: the outline keeps its shape relative to the box.
    """
    ox1, oy1, ox2, oy2 = old_box
    nx1, ny1, nx2, ny2 = new_box
    # A zero-size old box would divide by zero; translating is the sane answer.
    sx = (nx2 - nx1) / (ox2 - ox1) if ox2 - ox1 > 1e-9 else 1.0
    sy = (ny2 - ny1) / (oy2 - oy1) if oy2 - oy1 > 1e-9 else 1.0
    return [[nx1 + (x - ox1) * sx, ny1 + (y - oy1) * sy] for x, y in polygon]


def scale_polygon(polygon: list[list[float]], scale_x: float, scale_y: float) -> list[list[float]]:
    return [[x * scale_x, y * scale_y] for x, y in polygon]
