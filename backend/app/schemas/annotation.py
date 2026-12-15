"""Annotation schemas.

Coordinates crossing the API are always **original-image pixels**; the frontend
converts to and from canvas space, and the backend converts to and from YOLO
normalised space.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.utils.polygons import polygon_bbox, validate_polygon


def _checked_polygon(polygon: list[list[float]]) -> list[list[float]]:
    try:
        return validate_polygon(polygon)
    except ValueError as exc:
        raise ValueError(f"Invalid polygon: {exc}") from exc


class AnnotationBase(BaseModel):
    """Common bounding-box fields."""

    class_label_id: int
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)
    source: str = "manual"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    #: Optional segmentation outline ``[[x, y], ...]`` (e.g. from Smart Select).
    #: When present it is authoritative and the box becomes its bounds.
    polygon: list[list[float]] | None = None

    @model_validator(mode="after")
    def _order_and_check(self) -> AnnotationBase:
        if self.polygon is not None:
            polygon = _checked_polygon(self.polygon)
            object.__setattr__(self, "polygon", polygon)
            x1, y1, x2, y2 = polygon_bbox(polygon)
            object.__setattr__(self, "x1", x1)
            object.__setattr__(self, "y1", y1)
            object.__setattr__(self, "x2", x2)
            object.__setattr__(self, "y2", y2)
        # Accept boxes drawn in any direction, then reject degenerate ones.
        x1, x2 = sorted((self.x1, self.x2))
        y1, y2 = sorted((self.y1, self.y2))
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "x2", x2)
        object.__setattr__(self, "y1", y1)
        object.__setattr__(self, "y2", y2)
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            raise ValueError(
                "Invalid annotation coordinates: the box must be at least 1x1 pixels"
            )
        return self


class AnnotationCreate(AnnotationBase):
    """A new bounding box for an image."""


class AnnotationUpdate(BaseModel):
    """Partial update of an existing bounding box."""

    class_label_id: int | None = None
    x1: float | None = Field(default=None, ge=0)
    y1: float | None = Field(default=None, ge=0)
    x2: float | None = Field(default=None, ge=0)
    y2: float | None = Field(default=None, ge=0)
    #: Replace the outline. Omit it to keep the outline following the box.
    polygon: list[list[float]] | None = None

    @field_validator("polygon")
    @classmethod
    def _check_polygon(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        return None if value is None else _checked_polygon(value)


class AnnotationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    image_id: int
    class_label_id: int
    class_name: str = ""
    class_index: int = 0
    color: str = "#ff3b30"
    x1: float
    y1: float
    x2: float
    y2: float
    source: str = "manual"
    confidence: float | None = None
    polygon: list[list[float]] | None = None
    created_at: datetime


class AnnotationBulkReplace(BaseModel):
    """Replace *all* annotations of an image in one transaction.

    This is what the canvas auto-save uses: it makes saving idempotent and
    avoids partial states if the browser disconnects mid-edit.
    """

    annotations: list[AnnotationCreate] = Field(default_factory=list)
    mark_reviewed: bool = True


class CopyAnnotationsRequest(BaseModel):
    """Copy the boxes from another image onto this one.

    Useful when consecutive photographs frame the object almost identically:
    copy, nudge, save. Requires no trained model, so it works from the second
    image onwards.
    """

    #: Omit to copy from the previous image in filename order.
    from_image_id: int | None = None
    #: Replace existing boxes rather than adding to them.
    replace: bool = True
    #: Rescale boxes when the two images differ in size, instead of skipping.
    scale_to_fit: bool = True


class AutoAnnotateRequest(BaseModel):
    """Pre-label an image with a trained model, for a human to confirm.

    The generated boxes are stored with ``source="model"`` and the image is
    **not** marked reviewed: they are suggestions until you save.
    """

    #: Training run supplying the weights. Omit to use the project's newest.
    run_id: str | None = None
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    device: str = "auto"
    #: Replace existing boxes rather than adding to them.
    replace: bool = True


class BatchAutoAnnotateRequest(AutoAnnotateRequest):
    """Pre-label many images in one pass."""

    #: Only images that have not been reviewed yet. Protects your own work.
    only_unannotated: bool = True
    max_images: int = Field(default=500, ge=1, le=10_000)


class AutoAnnotateResult(BaseModel):
    """Outcome of a pre-labelling pass."""

    image_id: int | None = None
    images_processed: int = 0
    images_with_suggestions: int = 0
    annotations_created: int = 0
    skipped_unmapped_classes: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    annotations: list[AnnotationRead] = Field(default_factory=list)


class SmartBoxPoint(BaseModel):
    """One click, in original-image pixel coordinates."""

    x: float = Field(ge=0)
    y: float = Field(ge=0)
    #: True marks "this is the object"; False marks "this is not" (a shift-click).
    positive: bool = True


class SmartBoxRequest(BaseModel):
    """Ask a segmentation model for the border of the clicked object."""

    points: list[SmartBoxPoint] = Field(min_length=1, max_length=16)
    #: Override the configured checkpoint (e.g. "sam_b.pt" for more accuracy).
    model: str | None = None


class SmartBoxResponse(BaseModel):
    """The candidate box a click produced."""

    x1: float
    y1: float
    x2: float
    y2: float
    #: Model score for the underlying mask, when it reports one.
    confidence: float | None = None
    #: Seconds spent in the model, so the UI can warn about slow hardware.
    elapsed_seconds: float = 0.0
