"""Local image helpers: probing, hashing, thumbnails and box rendering.

Uses Pillow so that no image ever leaves the process. ``ImageDraw`` is used for
annotation previews rather than OpenCV to keep the dependency surface small.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from app.errors import ImageLoadError

logger = logging.getLogger(__name__)

# Guard against decompression-bomb DoS while still allowing large photos.
PILImage.MAX_IMAGE_PIXELS = 300_000_000


#: EXIF orientation values that swap the width and height of the image.
_TRANSPOSING_ORIENTATIONS = frozenset({5, 6, 7, 8})
#: The EXIF tag holding orientation.
_EXIF_ORIENTATION_TAG = 274


def probe_image(path: Path) -> tuple[int, int]:
    """Return the ``(width, height)`` the image is actually *displayed* at.

    Phone photographs are usually stored unrotated with an EXIF orientation
    flag. Browsers and OpenCV both honour that flag, so a "3088x2316" file may
    render as 2316x3088. We must record the rendered size, because that is the
    coordinate system the annotation canvas and YOLO training both work in.
    """
    try:
        with PILImage.open(path) as img:
            img.verify()
        with PILImage.open(path) as img:
            width, height = img.width, img.height
            orientation = img.getexif().get(_EXIF_ORIENTATION_TAG)
            if orientation in _TRANSPOSING_ORIENTATIONS:
                width, height = height, width
            return width, height
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(
            f"Image could not be loaded: {path.name}", detail=str(exc)
        ) from exc


def open_oriented(path: Path) -> PILImage.Image:
    """Open an image with its EXIF rotation applied.

    Every read of pixel data must go through this, so Pillow agrees with the
    browser and with OpenCV about which way up the image is.
    """
    opened = PILImage.open(path)
    return ImageOps.exif_transpose(opened) or opened


def is_readable_image(path: Path) -> bool:
    """True if Pillow can open and verify the file."""
    try:
        probe_image(path)
        return True
    except ImageLoadError:
        return False


def hash_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of the file contents, streamed so large files stay off-heap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def make_thumbnail(source: Path, destination: Path, size: int = 256) -> Path:
    """Write a cached JPEG thumbnail, preserving aspect ratio."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open_oriented(source) as opened:
            thumbnail = opened.convert("RGB")
            thumbnail.thumbnail((size, size), PILImage.Resampling.LANCZOS)
            thumbnail.save(destination, format="JPEG", quality=82, optimize=True)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageLoadError(
            f"Thumbnail could not be generated for {source.name}", detail=str(exc)
        ) from exc
    return destination


def _load_font(size: int) -> ImageFont.ImageFont:
    """Best-effort truetype font with a guaranteed bitmap fallback."""
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_boxes(
    source: Path,
    destination: Path,
    boxes: list[dict],
    *,
    max_size: int | None = 1280,
) -> Path:
    """Render labelled boxes onto a copy of the image.

    Each box dict needs ``x1, y1, x2, y2, label`` and may carry ``color``,
    ``confidence`` and ``polygon`` (an outline drawn instead of the rectangle). Coordinates are in original-image pixels; they are scaled
    along with the image when ``max_size`` downscales the output.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open_oriented(source) as opened:
            canvas = opened.convert("RGB")
            scale = 1.0
            if max_size and max(canvas.size) > max_size:
                scale = max_size / max(canvas.size)
                canvas = canvas.resize(
                    (round(canvas.width * scale), round(canvas.height * scale)),
                    PILImage.Resampling.LANCZOS,
                )

            draw = ImageDraw.Draw(canvas)
            line_width = max(2, round(min(canvas.size) / 300))
            font = _load_font(max(13, round(min(canvas.size) / 40)))

            for box in boxes:
                x1, y1 = box["x1"] * scale, box["y1"] * scale
                x2, y2 = box["x2"] * scale, box["y2"] * scale
                color = box.get("color") or "#ff3b30"
                polygon = box.get("polygon")
                if polygon and len(polygon) >= 3:
                    points = [(px * scale, py * scale) for px, py in polygon]
                    draw.line([*points, points[0]], fill=color, width=line_width)
                else:
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

                label = str(box.get("label", ""))
                if box.get("confidence") is not None:
                    label = f"{label} {float(box['confidence']):.2f}"
                if not label:
                    continue

                text_box = draw.textbbox((0, 0), label, font=font)
                text_w = text_box[2] - text_box[0]
                text_h = text_box[3] - text_box[1]
                pad = 3
                # Keep the caption inside the frame when the box touches the top.
                label_top = y1 - text_h - 2 * pad
                if label_top < 0:
                    label_top = y1
                draw.rectangle(
                    [x1, label_top, x1 + text_w + 2 * pad, label_top + text_h + 2 * pad],
                    fill=color,
                )
                draw.text((x1 + pad, label_top + pad), label, fill="#ffffff", font=font)

            canvas.save(destination, format="JPEG", quality=88)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageLoadError(
            f"Could not render annotations for {source.name}", detail=str(exc)
        ) from exc
    return destination
