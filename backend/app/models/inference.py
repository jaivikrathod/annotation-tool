"""Inference-run metadata model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:  # pragma: no cover
    from app.models.project import Project


class InferenceRun(Base, TimestampMixin):
    """A single or batch prediction job, stored entirely on the local disk."""

    __tablename__ = "inference_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    run_id: Mapped[str] = mapped_column(String(60), unique=True, nullable=False)

    #: "single", "batch" or "active_learning".
    mode: Mapped[str] = mapped_column(String(20), default="single", nullable=False)
    weights_path: Mapped[str] = mapped_column(Text, nullable=False)
    source_path: Mapped[str] = mapped_column(Text, default="", nullable=False)
    output_dir: Mapped[str] = mapped_column(Text, default="", nullable=False)

    confidence_threshold: Mapped[float] = mapped_column(Float, default=0.25, nullable=False)
    iou_threshold: Mapped[float] = mapped_column(Float, default=0.45, nullable=False)
    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    detection_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    #: Per-image detection results, mirrored to results.json on disk.
    results: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    project: Mapped[Project] = relationship(back_populates="inference_runs")
