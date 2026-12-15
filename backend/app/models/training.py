"""Training-run and trained-model metadata models."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, ClassVar

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:  # pragma: no cover
    from app.models.dataset import Dataset
    from app.models.project import Project


class TrainingStatus:
    """Allowed values of :attr:`TrainingRun.status`."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"

    TERMINAL: ClassVar[frozenset[str]] = frozenset({COMPLETED, FAILED, STOPPED})


class TrainingRun(Base, TimestampMixin):
    """One local YOLO training job. Runs are never overwritten or deleted."""

    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    dataset_id: Mapped[int | None] = mapped_column(
        ForeignKey("datasets.id", ondelete="SET NULL"), nullable=True, index=True
    )

    #: Unique human-readable id, e.g. ``run_20260914_153000``.
    run_id: Mapped[str] = mapped_column(String(60), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), default=TrainingStatus.PENDING, nullable=False, index=True
    )

    #: "pretrained" (COCO weights) or "continue" (a previous project model).
    training_mode: Mapped[str] = mapped_column(String(20), default="pretrained", nullable=False)
    base_model: Mapped[str] = mapped_column(String(400), default="", nullable=False)
    base_run_id: Mapped[str | None] = mapped_column(String(60), default=None, nullable=True)

    epochs: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    current_epoch: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    imgsz: Mapped[int] = mapped_column(Integer, default=640, nullable=False)
    batch_size: Mapped[int] = mapped_column(Integer, default=-1, nullable=False)
    learning_rate: Mapped[float] = mapped_column(Float, default=0.01, nullable=False)
    device: Mapped[str] = mapped_column(String(20), default="auto", nullable=False)
    workers: Mapped[int] = mapped_column(Integer, default=4, nullable=False)

    output_dir: Mapped[str] = mapped_column(Text, default="", nullable=False)
    best_weights_path: Mapped[str | None] = mapped_column(Text, default=None, nullable=True)
    last_weights_path: Mapped[str | None] = mapped_column(Text, default=None, nullable=True)

    #: Final metrics: precision, recall, map50, map50_95.
    metrics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    #: Full resolved training configuration, for reproducibility.
    config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, default=None, nullable=True)

    pid: Mapped[int | None] = mapped_column(Integer, default=None, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, default=None, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, default=None, nullable=True)

    project: Mapped[Project] = relationship(back_populates="training_runs")
    dataset: Mapped[Dataset | None] = relationship(back_populates="training_runs")
