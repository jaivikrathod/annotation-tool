"""Smart Select: validate prompts, run the engine, shape the candidates.

This is the only place that knows both about stored images and about the
segmentation engine. The engine never sees a database row; the API never sees
a numpy array.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
from PIL import UnidentifiedImageError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import (
    ImageLoadError,
    InferenceError,
    NoObjectFoundError,
    ValidationError,
)
from app.models import Image
from app.schemas.segmentation import (
    MaskCandidateRead,
    PolygonizeRequest,
    PolygonizeResponse,
    RleMask,
    SegmentationStatus,
    SegmentRequest,
    SegmentResponse,
)
from app.services.image_service import ImageService
from app.services.segmentation import manager
from app.services.segmentation.base import (
    BoxPrompt,
    MaskCandidate,
    PointPrompt,
    SegmentationPrompt,
)
from app.utils.imaging import open_oriented
from app.utils.masks import decode_rle, encode_rle, mask_bbox, mask_to_polygon
from app.utils.polygons import polygon_bbox

logger = logging.getLogger(__name__)

#: Candidates overlapping this much are the same answer; showing both is noise.
DUPLICATE_IOU = 0.97
#: A box narrower than this cannot usefully describe an object.
MIN_BOX_PROMPT_SIZE = 2.0


class SegmentationService:
    """Smart Select operations on images stored in a project."""

    def __init__(self, session: Session) -> None:
        self.images = ImageService(session)

    def status(self) -> SegmentationStatus:
        return SegmentationStatus(**manager.status())

    def segment(self, payload: SegmentRequest) -> SegmentResponse:
        image = self.images.get_image(payload.image_id)
        return run_segmentation(image, self.images.image_path(image), payload)

    def polygonize(self, payload: PolygonizeRequest) -> PolygonizeResponse:
        image = self.images.get_image(payload.image_id)
        mask = decode_mask(payload.mask, image)
        traced = mask_to_polygon(mask, tolerance=payload.tolerance)
        if traced is None:
            raise ValidationError("The mask is empty, so there is nothing to annotate.")
        return PolygonizeResponse(
            polygon=traced.polygon,
            bbox=list(polygon_bbox(traced.polygon)),
            area=traced.area,
            parts=traced.parts,
        )


def run_segmentation(image: Image, image_path: Path, payload: SegmentRequest) -> SegmentResponse:
    """Segment one object. Needs no database session, so other services reuse it."""
    model_name = manager.validate_model_name(
        payload.model or get_settings().smart_select_model
    )
    prompt = build_prompt(image, payload)
    if not image_path.is_file():
        raise ImageLoadError(
            f"The file for {image.filename} is missing. It may have been moved or deleted."
        )
    # The modification time makes an edited-in-place file re-encode.
    key = f"{image.id}:{image_path}:{image_path.stat().st_mtime_ns}"

    started = time.perf_counter()
    with manager.exclusive_engine(model_name) as engine:
        encode_started = time.perf_counter()
        cached = engine.set_image(key, lambda: load_image_bgr(image, image_path))
        encode_seconds = 0.0 if cached else time.perf_counter() - encode_started
        raw = engine.predict(prompt)
        model, family, device = engine.model_name, engine.family, engine.device
    elapsed = time.perf_counter() - started

    ranked = rank_candidates(raw, image.width, image.height)
    if not ranked:
        raise NoObjectFoundError(
            "No object was found there. Click nearer the middle of the object, "
            "or draw a box around it."
        )

    logger.info(
        "Smart Select on %s: %d point(s)%s -> %d candidate(s) in %.2fs (encode %.2fs, %s)",
        image.filename, len(prompt.points), " + box" if prompt.box else "",
        len(ranked), elapsed, encode_seconds, device,
    )
    return SegmentResponse(
        image_id=image.id,
        width=image.width,
        height=image.height,
        model=model,
        model_family=family,
        device=device,
        candidates=[candidate_read(candidate) for candidate in ranked],
        best_index=0,
        embedding_cached=cached,
        encode_seconds=round(encode_seconds, 3),
        elapsed_seconds=round(elapsed, 3),
    )


def build_prompt(image: Image, payload: SegmentRequest) -> SegmentationPrompt:
    """Validate the prompts against the image and convert them for the engine."""
    if not payload.points and payload.box is None:
        raise ValidationError("Click on the object or draw a box around it first.")

    points: list[PointPrompt] = []
    for point in payload.points:
        # A click outside the image cannot describe an object in it.
        if not (0 <= point.x <= image.width and 0 <= point.y <= image.height):
            raise ValidationError(
                f"Point ({point.x:.0f}, {point.y:.0f}) is outside the image "
                f"({image.width}x{image.height})."
            )
        points.append(PointPrompt(float(point.x), float(point.y), point.positive))

    box: BoxPrompt | None = None
    if payload.box is not None:
        x1, x2 = sorted((payload.box.x1, payload.box.x2))
        y1, y2 = sorted((payload.box.y1, payload.box.y2))
        if x1 >= image.width or y1 >= image.height:
            raise ValidationError(
                f"The box starts outside the image ({image.width}x{image.height})."
            )
        x2, y2 = min(x2, float(image.width)), min(y2, float(image.height))
        if x2 - x1 < MIN_BOX_PROMPT_SIZE or y2 - y1 < MIN_BOX_PROMPT_SIZE:
            raise ValidationError("The box is too small. Drag a rectangle around the object.")
        box = BoxPrompt(x1, y1, x2, y2)

    if box is None and not any(point.positive for point in points):
        raise ValidationError(
            "At least one positive point (or a box) is needed to say which object you mean."
        )

    count = len(points) + (1 if box else 0)
    multimask = payload.multimask if payload.multimask is not None else count == 1
    return SegmentationPrompt(points=tuple(points), box=box, multimask=multimask)


def rank_candidates(
    candidates: list[MaskCandidate], width: int, height: int
) -> list[MaskCandidate]:
    """Drop empty and duplicate masks; best score first."""
    ordered = sorted(
        candidates,
        key=lambda c: c.score if c.score is not None else -1.0,
        reverse=True,
    )
    kept: list[MaskCandidate] = []
    for candidate in ordered:
        if candidate.mask.shape != (height, width):
            raise InferenceError(
                "The segmentation model returned a mask of the wrong size "
                f"({candidate.mask.shape[1]}x{candidate.mask.shape[0]}, expected "
                f"{width}x{height})."
            )
        if not candidate.mask.any():
            continue
        if any(_iou(candidate.mask, other.mask) >= DUPLICATE_IOU for other in kept):
            continue
        kept.append(candidate)
    return kept


def candidate_read(candidate: MaskCandidate) -> MaskCandidateRead:
    traced = mask_to_polygon(candidate.mask)
    bbox = mask_bbox(candidate.mask)
    assert traced is not None and bbox is not None  # empty masks were filtered out
    return MaskCandidateRead(
        mask=RleMask(**encode_rle(candidate.mask)),
        polygon=traced.polygon,
        bbox=list(bbox),
        area=traced.area,
        score=round(candidate.score, 4) if candidate.score is not None else None,
        parts=traced.parts,
    )


def decode_mask(rle: RleMask, image: Image) -> np.ndarray:
    """Decode a client mask and check it matches the image's pixel grid."""
    try:
        mask = decode_rle(rle.model_dump())
    except ValueError as exc:
        raise ValidationError(f"The mask is malformed: {exc}") from exc
    if mask.shape != (image.height, image.width):
        raise ValidationError(
            f"The mask is {mask.shape[1]}x{mask.shape[0]} but the image is "
            f"{image.width}x{image.height}."
        )
    return mask


def load_image_bgr(image: Image, image_path: Path) -> np.ndarray:
    """Read the image the way the canvas shows it: EXIF rotation applied."""
    try:
        with open_oriented(image_path) as opened:
            rgb = np.asarray(opened.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(
            f"{image.filename} could not be read for segmentation.", detail=str(exc)
        ) from exc

    height, width = rgb.shape[:2]
    if (width, height) != (image.width, image.height):
        # Masks would be misaligned with every stored coordinate.
        raise ImageLoadError(
            f"{image.filename} is {width}x{height} on disk but was recorded as "
            f"{image.width}x{image.height}. Run `python -m app.cli repair-images "
            f"{image.project_id}` and try again."
        )
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0
