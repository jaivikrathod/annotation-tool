"""Conversions between pixel boxes and normalised YOLO coordinates.

The single source of truth is the pixel-space box ``(x1, y1, x2, y2)`` in the
original image resolution. Everything else — canvas rendering, YOLO label
files, prediction output — is derived from it, so no precision is lost by a
round trip through the UI.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Digits kept in YOLO label files. 6 decimals resolves <0.01 px on an 8K image.
YOLO_PRECISION = 6


@dataclass(frozen=True)
class PixelBox:
    """An axis-aligned box in original-image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def normalised(self) -> PixelBox:
        """Return the box with corners ordered so x1<=x2 and y1<=y2."""
        return PixelBox(
            min(self.x1, self.x2),
            min(self.y1, self.y2),
            max(self.x1, self.x2),
            max(self.y1, self.y2),
        )

    def clipped(self, image_width: int, image_height: int) -> PixelBox:
        """Clamp the box to the image bounds."""
        box = self.normalised()
        return PixelBox(
            min(max(box.x1, 0.0), float(image_width)),
            min(max(box.y1, 0.0), float(image_height)),
            min(max(box.x2, 0.0), float(image_width)),
            min(max(box.y2, 0.0), float(image_height)),
        )


@dataclass(frozen=True)
class YoloBox:
    """A YOLO label: class id plus normalised centre/size in [0, 1].

    Segmentation labels also carry their normalised ``polygon``; the centre/size
    fields are then its bounds, so box-only consumers keep working.
    """

    class_id: int
    center_x: float
    center_y: float
    width: float
    height: float
    polygon: tuple[tuple[float, float], ...] | None = None

    def to_line(self, precision: int = YOLO_PRECISION) -> str:
        """Render one line of a YOLO ``.txt`` label file (box or polygon form)."""
        if self.polygon is not None:
            coords = " ".join(
                f"{x:.{precision}f} {y:.{precision}f}" for x, y in self.polygon
            )
            return f"{self.class_id} {coords}"
        return (
            f"{self.class_id} "
            f"{self.center_x:.{precision}f} "
            f"{self.center_y:.{precision}f} "
            f"{self.width:.{precision}f} "
            f"{self.height:.{precision}f}"
        )


def pixel_to_yolo(
    box: PixelBox, class_id: int, image_width: int, image_height: int
) -> YoloBox:
    """Convert a pixel box into normalised YOLO centre/size form."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")

    clipped = box.clipped(image_width, image_height)
    return YoloBox(
        class_id=class_id,
        center_x=((clipped.x1 + clipped.x2) / 2.0) / image_width,
        center_y=((clipped.y1 + clipped.y2) / 2.0) / image_height,
        width=clipped.width / image_width,
        height=clipped.height / image_height,
    )


def pixel_polygon_to_yolo(
    polygon: list[list[float]], class_id: int, image_width: int, image_height: int
) -> YoloBox:
    """Convert a pixel polygon into a normalised YOLO segmentation label."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")
    if len(polygon) < 3:
        raise ValueError("A polygon needs at least 3 points")

    normalised = tuple(
        (
            min(max(float(x), 0.0), float(image_width)) / image_width,
            min(max(float(y), 0.0), float(image_height)) / image_height,
        )
        for x, y in polygon
    )
    return _box_from_normalised_polygon(class_id, normalised)


def yolo_polygon_to_pixel(
    box: YoloBox, image_width: int, image_height: int
) -> list[list[float]] | None:
    """Pixel polygon of a segmentation label, or None for a plain box label."""
    if box.polygon is None:
        return None
    return [[x * image_width, y * image_height] for x, y in box.polygon]


def _box_from_normalised_polygon(
    class_id: int, polygon: tuple[tuple[float, float], ...]
) -> YoloBox:
    xs = [x for x, _ in polygon]
    ys = [y for _, y in polygon]
    return YoloBox(
        class_id=class_id,
        center_x=(min(xs) + max(xs)) / 2.0,
        center_y=(min(ys) + max(ys)) / 2.0,
        width=max(xs) - min(xs),
        height=max(ys) - min(ys),
        polygon=polygon,
    )


def yolo_to_pixel(box: YoloBox, image_width: int, image_height: int) -> PixelBox:
    """Convert a normalised YOLO box back into pixel coordinates."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")

    half_w = (box.width * image_width) / 2.0
    half_h = (box.height * image_height) / 2.0
    cx = box.center_x * image_width
    cy = box.center_y * image_height
    return PixelBox(cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def parse_label_line(line: str) -> YoloBox:
    """Parse one line of a YOLO label file.

    Raises ``ValueError`` with a readable message for malformed input; callers
    surface this in the dataset-validation report.
    """
    parts = line.split()
    # 5 fields is a box; 1 + 2N (N >= 3) is a segmentation polygon.
    is_polygon = len(parts) >= 7 and len(parts) % 2 == 1
    if len(parts) != 5 and not is_polygon:
        raise ValueError(
            f"expected 5 fields (a box) or an odd number of at least 7 (a polygon), "
            f"found {len(parts)}"
        )

    try:
        class_id = int(parts[0])
    except ValueError as exc:
        raise ValueError(f"class id is not an integer: {parts[0]!r}") from exc

    try:
        values = [float(value) for value in parts[1:]]
    except ValueError as exc:
        raise ValueError("coordinates are not valid numbers") from exc

    if class_id < 0:
        raise ValueError(f"negative class id: {class_id}")
    if is_polygon:
        polygon = tuple((values[i], values[i + 1]) for i in range(0, len(values), 2))
        return _box_from_normalised_polygon(class_id, polygon)
    cx, cy, w, h = values
    return YoloBox(class_id, cx, cy, w, h)


def parse_label_file(text: str) -> list[tuple[int, YoloBox | None, str | None]]:
    """Parse a whole label file.

    Returns ``(line_number, box, error)`` triples so the validator can report
    exactly which line is malformed instead of failing the whole file.
    """
    results: list[tuple[int, YoloBox | None, str | None]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            results.append((number, parse_label_line(line), None))
        except ValueError as exc:
            results.append((number, None, str(exc)))
    return results
