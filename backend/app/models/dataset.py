"""Generated-dataset metadata model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import JSON, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:  # pragma: no cover
    from app.models.project import Project
    from app.models.training import TrainingRun


class Dataset(Base, TimestampMixin):
    """An immutable, versioned YOLO dataset snapshot on disk."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    #: Human-facing identifier, e.g. ``v3``.
    version: Mapped[str] = mapped_column(String(40), nullable=False)
    #: Absolute path of the dataset root containing images/, labels/, data.yaml.
    root_path: Mapped[str] = mapped_column(Text, nullable=False)

    train_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    val_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    test_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    annotation_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    class_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, default=42, nullable=False)

    #: Split ratios, class names and the validation report at generation time.
    config: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    project: Mapped[Project] = relationship(back_populates="datasets")
    training_runs: Mapped[list[TrainingRun]] = relationship(back_populates="dataset")
