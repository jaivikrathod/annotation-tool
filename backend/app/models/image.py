"""Image metadata model. Binaries stay on disk; only paths live in SQLite."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import JSON, Boolean, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

if TYPE_CHECKING:  # pragma: no cover
    from app.models.annotation import Annotation
    from app.models.project import Project


class Image(Base, TimestampMixin):
    """A single source image referenced by absolute path on the local disk."""

    __tablename__ = "images"
    __table_args__ = (
        UniqueConstraint("project_id", "file_path", name="uq_image_project_path"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    #: Absolute path on this machine. Images are never copied to a server.
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    filename: Mapped[str] = mapped_column(String(400), nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    #: SHA-256 of the file contents, used for duplicate detection.
    content_hash: Mapped[str] = mapped_column(String(64), default="", nullable=False, index=True)
    #: True once a human has reviewed the image (including marking it empty).
    is_annotated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    #: Optional fixed split assignment ("train"/"val"/"test"); usually None.
    split: Mapped[str | None] = mapped_column(String(10), default=None, nullable=True)
    #: Values for the project's ``attribute_schema``, keyed by attribute key.
    attributes: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    project: Mapped[Project] = relationship(back_populates="images")
    annotations: Mapped[list[Annotation]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )
