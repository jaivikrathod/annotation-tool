"""Project and class-label business logic."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.config import get_settings
from app.errors import ConflictError, NotFoundError, ValidationError
from app.models import Annotation, ClassLabel, Image, Project
from app.schemas.project import (
    ClassLabelCreate,
    ClassLabelUpdate,
    ProjectCreate,
    ProjectStats,
    ProjectUpdate,
)
from app.utils.paths import slugify

logger = logging.getLogger(__name__)

#: Distinct, colour-blind-friendly defaults assigned to new classes in order.
DEFAULT_COLORS = [
    "#ff3b30", "#0a84ff", "#30d158", "#ff9f0a", "#bf5af2",
    "#64d2ff", "#ff375f", "#ffd60a", "#5e5ce6", "#00c7be",
]


class ProjectService:
    """CRUD and statistics for projects and their classes."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()

    # --- Projects ------------------------------------------------------
    def list_projects(self) -> list[Project]:
        stmt = select(Project).options(selectinload(Project.classes)).order_by(Project.created_at.desc())
        return list(self.session.scalars(stmt))

    def get_project(self, project_id: int) -> Project:
        project = self.session.get(Project, project_id)
        if project is None:
            raise NotFoundError(f"Project {project_id} was not found")
        return project

    def get_project_by_name(self, name: str) -> Project | None:
        return self.session.scalar(select(Project).where(Project.name == name))

    def create_project(self, payload: ProjectCreate) -> Project:
        """Create a project, its data directory and any initial classes."""
        if self.get_project_by_name(payload.name) is not None:
            raise ConflictError(f"A project named {payload.name!r} already exists")

        slug = self._unique_slug(slugify(payload.name))
        project = Project(name=payload.name, description=payload.description, slug=slug)
        self.session.add(project)
        self.session.flush()

        for name in payload.classes:
            self.add_class(project.id, ClassLabelCreate(name=name))

        self.project_dir(project).mkdir(parents=True, exist_ok=True)
        self.session.flush()
        logger.info("Created project %s (slug=%s)", project.name, project.slug)
        return project

    def update_project(self, project_id: int, payload: ProjectUpdate) -> Project:
        project = self.get_project(project_id)
        if payload.name is not None and payload.name != project.name:
            if self.get_project_by_name(payload.name) is not None:
                raise ConflictError(f"A project named {payload.name!r} already exists")
            project.name = payload.name
        if payload.description is not None:
            project.description = payload.description
        self.session.flush()
        return project

    def delete_project(self, project_id: int, *, delete_files: bool = False) -> None:
        """Delete the project row. Source images on disk are never touched.

        ``delete_files`` only removes the app's own generated artefacts
        (thumbnails, datasets, models, predictions) for this project.
        """
        project = self.get_project(project_id)
        slug = project.slug
        self.session.delete(project)
        self.session.flush()

        if delete_files:
            for directory in (
                self.settings.projects_dir / slug,
                self.settings.datasets_dir / slug,
                self.settings.models_dir / slug,
                self.settings.predictions_dir / slug,
            ):
                if directory.exists():
                    shutil.rmtree(directory, ignore_errors=True)
        logger.info("Deleted project %s", slug)

    # --- Classes -------------------------------------------------------
    def add_class(self, project_id: int, payload: ClassLabelCreate) -> ClassLabel:
        """Append a class with the next free YOLO index.

        Indices are append-only: deleting a class never renumbers the others,
        so previously generated datasets and trained models stay meaningful.
        """
        project = self.get_project(project_id)
        existing = self.session.scalar(
            select(ClassLabel).where(
                ClassLabel.project_id == project_id, ClassLabel.name == payload.name
            )
        )
        if existing is not None:
            raise ConflictError(f"Class {payload.name!r} already exists in this project")

        max_index = self.session.scalar(
            select(func.max(ClassLabel.class_index)).where(ClassLabel.project_id == project_id)
        )
        next_index = 0 if max_index is None else max_index + 1
        color = payload.color or DEFAULT_COLORS[next_index % len(DEFAULT_COLORS)]

        label = ClassLabel(
            project_id=project.id, name=payload.name, class_index=next_index, color=color
        )
        self.session.add(label)
        self.session.flush()
        return label

    def get_class(self, class_id: int) -> ClassLabel:
        label = self.session.get(ClassLabel, class_id)
        if label is None:
            raise NotFoundError(f"Class {class_id} was not found")
        return label

    def list_classes(self, project_id: int) -> list[ClassLabel]:
        stmt = (
            select(ClassLabel)
            .where(ClassLabel.project_id == project_id)
            .order_by(ClassLabel.class_index)
        )
        return list(self.session.scalars(stmt))

    def update_class(self, class_id: int, payload: ClassLabelUpdate) -> ClassLabel:
        label = self.get_class(class_id)
        if payload.name is not None:
            cleaned = payload.name.strip().replace(" ", "_")
            if not cleaned:
                raise ValidationError("Class name cannot be empty")
            clash = self.session.scalar(
                select(ClassLabel).where(
                    ClassLabel.project_id == label.project_id,
                    ClassLabel.name == cleaned,
                    ClassLabel.id != label.id,
                )
            )
            if clash is not None:
                raise ConflictError(f"Class {cleaned!r} already exists in this project")
            label.name = cleaned
        if payload.color is not None:
            label.color = payload.color
        self.session.flush()
        return label

    def delete_class(self, class_id: int) -> None:
        """Delete a class and, by cascade, every annotation that used it."""
        label = self.get_class(class_id)
        self.session.delete(label)
        self.session.flush()

    # --- Statistics ----------------------------------------------------
    def stats(self, project_id: int) -> ProjectStats:
        """Annotation-progress counters for a project."""
        total = self.session.scalar(
            select(func.count(Image.id)).where(Image.project_id == project_id)
        ) or 0
        annotated = self.session.scalar(
            select(func.count(Image.id)).where(
                Image.project_id == project_id, Image.is_annotated.is_(True)
            )
        ) or 0
        annotations = self.session.scalar(
            select(func.count(Annotation.id))
            .join(Image, Annotation.image_id == Image.id)
            .where(Image.project_id == project_id)
        ) or 0
        classes = self.session.scalar(
            select(func.count(ClassLabel.id)).where(ClassLabel.project_id == project_id)
        ) or 0

        return ProjectStats(
            total_images=total,
            annotated_images=annotated,
            unannotated_images=total - annotated,
            total_annotations=annotations,
            class_count=classes,
            completion_percent=round(annotated / total * 100, 2) if total else 0.0,
        )

    # --- Paths ---------------------------------------------------------
    def project_dir(self, project: Project) -> Path:
        """Per-project working directory (thumbnails, exports, logs)."""
        return self.settings.projects_dir / project.slug

    def _unique_slug(self, base: str) -> str:
        slug, counter = base, 2
        while self.session.scalar(select(Project).where(Project.slug == slug)) is not None:
            slug = f"{base}-{counter}"
            counter += 1
        return slug
