"""Bounding-box annotation model.

Coordinates are stored as **absolute pixel values in the original image
coordinate system** (``x1, y1, x2, y2``, floats). Normalised YOLO values are
derived only at export time, which avoids accumulating rounding error as the
user zooms, pans and edits. See ``app.utils.yolo``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import JSON, Float, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:  # pragma: no cover
    from app.models.image import Image
    from app.models.project import ClassLabel


class Annotation(Base, TimestampMixin):
    """One bounding box on one image."""

    __tablename__ = "annotations"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), nullable=False, index=True
    )
    class_label_id: Mapped[int] = mapped_column(
        ForeignKey("class_labels.id", ondelete="CASCADE"), nullable=False, index=True
    )

    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)

    #: Optional segmentation outline ``[[x, y], ...]`` in image pixels. When set,
    #: x1..y2 are always its bounds, so every box-only consumer keeps working.
    polygon: Mapped[list[list[float]] | None] = mapped_column(JSON, nullable=True, default=None)

    #: "manual" for human-drawn boxes, "model" for model-assisted suggestions.
    source: Mapped[str] = mapped_column(String(20), default="manual", nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, default=None, nullable=True)

    image: Mapped[Image] = relationship(back_populates="annotations")
    class_label: Mapped[ClassLabel] = relationship(back_populates="annotations")
