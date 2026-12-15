"""Smart Select (AI-assisted segmentation) request and response contracts.

All coordinates are **original image pixels**. Masks are full-resolution and
run-length encoded; see ``app.utils.masks`` for the exact format.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PromptPoint(BaseModel):
    """A click: ``positive`` marks the object, otherwise background."""

    x: float = Field(ge=0)
    y: float = Field(ge=0)
    positive: bool = True


class PromptBox(BaseModel):
    """A rectangle around the object, in any corner order."""

    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)


class RleMask(BaseModel):
    """Row-major run-length encoded binary mask, starting with a run of zeros."""

    size: list[int] = Field(min_length=2, max_length=2, description="[height, width]")
    counts: list[int] = Field(default_factory=list, max_length=20_000_000)


class SegmentRequest(BaseModel):
    """Segment one object in a stored image from clicks and/or a box."""

    image_id: int = Field(ge=1)
    points: list[PromptPoint] = Field(default_factory=list, max_length=64)
    box: PromptBox | None = None
    #: Return alternative masks. Default: only for a single, ambiguous click.
    multimask: bool | None = None
    #: Override SMART_SELECT_MODEL for this request (must be an allowed checkpoint).
    model: str | None = None


class MaskCandidateRead(BaseModel):
    """One candidate mask with everything the canvas needs to show it."""

    mask: RleMask
    #: Outline of the largest region, ``[[x, y], ...]``.
    polygon: list[list[float]]
    #: ``[x1, y1, x2, y2]`` of the mask.
    bbox: list[float] = Field(min_length=4, max_length=4)
    area: int
    #: Model-predicted mask quality, when the model reports one.
    score: float | None = None
    #: Separate regions in the mask; only the largest becomes the polygon.
    parts: int = 1


class SegmentResponse(BaseModel):
    image_id: int
    width: int
    height: int
    model: str
    model_family: str
    device: str
    candidates: list[MaskCandidateRead]
    #: Index of the recommended candidate (highest score).
    best_index: int = 0
    #: False when this request had to run the image encoder.
    embedding_cached: bool
    encode_seconds: float
    elapsed_seconds: float


class PolygonizeRequest(BaseModel):
    """Convert an (edited) mask into the polygon stored on an annotation."""

    image_id: int = Field(ge=1)
    mask: RleMask
    #: Simplification tolerance in pixels. Default scales with the object.
    tolerance: float | None = Field(default=None, ge=0.0, le=50.0)


class PolygonizeResponse(BaseModel):
    polygon: list[list[float]]
    bbox: list[float] = Field(min_length=4, max_length=4)
    area: int
    parts: int


class SegmentationStatus(BaseModel):
    """Diagnostics: which model, on which device, and whether it is ready."""

    available: bool
    model: str
    model_family: str
    device: str
    loaded: bool
    weights_present: bool
    download_allowed: bool
    busy: bool
    cached_images: int
    allowed_models: list[str]
    last_error: str | None = None
