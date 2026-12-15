"""Project and class-label models."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import JSON, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:  # pragma: no cover
    from app.models.annotation import Annotation
    from app.models.dataset import Dataset
    from app.models.image import Image
    from app.models.inference import InferenceRun
    from app.models.training import TrainingRun


class Project(Base, TimestampMixin):
    """A self-contained labelling project: images, classes, datasets, models."""

    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    #: Filesystem-safe directory name under ``data/projects``.
    slug: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    #: "detect", "segment" or "classify" (see ``app.tasks``).
    task: Mapped[str] = mapped_column(String(20), default="detect", nullable=False)
    #: Per-project defaults (model size, image size, epochs, split ratios);
    #: validated by ``app.schemas.project.ProjectSettings``.
    settings: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    #: Image-level fields the annotator fills in for every image, e.g.
    #: ``{"key": "result", "type": "select", "options": ["positive", ...]}``.
    attribute_schema: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    classes: Mapped[list[ClassLabel]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
        order_by="ClassLabel.class_index",
    )
    images: Mapped[list[Image]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    datasets: Mapped[list[Dataset]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    training_runs: Mapped[list[TrainingRun]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    inference_runs: Mapped[list[InferenceRun]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )


class ClassLabel(Base, TimestampMixin):
    """A named object class with a stable YOLO class index inside a project."""

    __tablename__ = "class_labels"
    __table_args__ = (
        UniqueConstraint("project_id", "name", name="uq_class_project_name"),
        UniqueConstraint("project_id", "class_index", name="uq_class_project_index"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    #: The integer written to YOLO label files. Never reused or renumbered.
    class_index: Mapped[int] = mapped_column(Integer, nullable=False)
    color: Mapped[str] = mapped_column(String(9), default="#ff3b30", nullable=False)

    project: Mapped[Project] = relationship(back_populates="classes")
    annotations: Mapped[list[Annotation]] = relationship(back_populates="class_label")
