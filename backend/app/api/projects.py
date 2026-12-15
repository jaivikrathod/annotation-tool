"""Project and class-management endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query, status

from app.api.deps import ProjectDep, ProjectServiceDep
from app.services.templates import ProjectTemplate, list_templates
from app.schemas.common import MessageResponse
from app.schemas.project import (
    ClassLabelCreate,
    ClassLabelRead,
    ClassLabelUpdate,
    ProjectCreate,
    ProjectRead,
    ProjectStats,
    ProjectUpdate,
)

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _to_read(project, projects: ProjectServiceDep) -> ProjectRead:
    """Attach classes and live statistics to a project row."""
    return ProjectRead(
        id=project.id,
        name=project.name,
        slug=project.slug,
        description=project.description,
        task=project.task,
        settings=projects.settings_for(project),
        attribute_schema=project.attribute_schema or [],
        created_at=project.created_at,
        updated_at=project.updated_at,
        classes=[ClassLabelRead.model_validate(c) for c in project.classes],
        stats=projects.stats(project.id),
    )


@router.get("", response_model=list[ProjectRead])
def list_projects(projects: ProjectServiceDep) -> list[ProjectRead]:
    """List every project with its annotation progress."""
    return [_to_read(project, projects) for project in projects.list_projects()]


@router.get("/templates", response_model=list[ProjectTemplate])
def project_templates() -> list[ProjectTemplate]:
    """Built-in presets for the "New project" form."""
    return list_templates()


@router.post("", response_model=ProjectRead, status_code=status.HTTP_201_CREATED)
def create_project(payload: ProjectCreate, projects: ProjectServiceDep) -> ProjectRead:
    """Create a project and optionally its initial classes."""
    return _to_read(projects.create_project(payload), projects)


@router.get("/{project_id}", response_model=ProjectRead)
def get_project(project: ProjectDep, projects: ProjectServiceDep) -> ProjectRead:
    """Fetch a single project."""
    return _to_read(project, projects)


@router.patch("/{project_id}", response_model=ProjectRead)
def update_project(
    project: ProjectDep, payload: ProjectUpdate, projects: ProjectServiceDep
) -> ProjectRead:
    """Rename a project, or change its description, task, settings or attributes."""
    return _to_read(projects.update_project(project.id, payload), projects)


@router.delete("/{project_id}", response_model=MessageResponse)
def delete_project(
    project: ProjectDep,
    projects: ProjectServiceDep,
    delete_files: bool = Query(
        default=False,
        description="Also delete generated datasets, models and predictions. "
        "Source images on disk are never deleted.",
    ),
) -> MessageResponse:
    """Delete a project. The user's original images are always left untouched."""
    projects.delete_project(project.id, delete_files=delete_files)
    return MessageResponse(message=f"Project {project.name!r} deleted")


@router.get("/{project_id}/stats", response_model=ProjectStats)
def project_stats(project: ProjectDep, projects: ProjectServiceDep) -> ProjectStats:
    """Annotation-progress counters."""
    return projects.stats(project.id)


# --- Classes -----------------------------------------------------------
@router.get("/{project_id}/classes", response_model=list[ClassLabelRead])
def list_classes(project: ProjectDep, projects: ProjectServiceDep) -> list[ClassLabelRead]:
    """List the project's classes in YOLO index order."""
    return [ClassLabelRead.model_validate(c) for c in projects.list_classes(project.id)]


@router.post(
    "/{project_id}/classes", response_model=ClassLabelRead, status_code=status.HTTP_201_CREATED
)
def add_class(
    project: ProjectDep, payload: ClassLabelCreate, projects: ProjectServiceDep
) -> ClassLabelRead:
    """Add a class. It receives the next free YOLO index, which never changes."""
    return ClassLabelRead.model_validate(projects.add_class(project.id, payload))


@router.patch("/{project_id}/classes/{class_id}", response_model=ClassLabelRead)
def update_class(
    class_id: int, payload: ClassLabelUpdate, projects: ProjectServiceDep
) -> ClassLabelRead:
    """Rename or recolour a class. Its YOLO index is preserved."""
    return ClassLabelRead.model_validate(projects.update_class(class_id, payload))


@router.delete("/{project_id}/classes/{class_id}", response_model=MessageResponse)
def delete_class(class_id: int, projects: ProjectServiceDep) -> MessageResponse:
    """Delete a class and every annotation that used it."""
    projects.delete_class(class_id)
    return MessageResponse(message="Class deleted")
