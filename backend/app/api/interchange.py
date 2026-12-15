"""COCO and project-package import/export endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Query, status
from fastapi.responses import FileResponse

from app.api.deps import InterchangeServiceDep, ProjectDep
from app.schemas.interchange import (
    CocoImportRequest,
    InterchangeResult,
    PackageImportRequest,
    PackageImportResponse,
)

router = APIRouter(tags=["interchange"])


@router.get("/api/projects/{project_id}/export/coco")
def export_coco(project: ProjectDep, interchange: InterchangeServiceDep) -> FileResponse:
    """Download the project's boxes and polygons as COCO JSON."""
    path = interchange.export_coco(project)
    return FileResponse(path, media_type="application/json", filename=path.name)


@router.post("/api/projects/{project_id}/import/coco", response_model=InterchangeResult)
def import_coco(
    project: ProjectDep, payload: CocoImportRequest, interchange: InterchangeServiceDep
) -> InterchangeResult:
    """Import a COCO JSON file whose images are on this machine."""
    return interchange.import_coco(project, payload)


@router.get("/api/projects/{project_id}/export/package")
def export_package(
    project: ProjectDep,
    interchange: InterchangeServiceDep,
    include_images: bool = Query(default=True, description="Bundle the image files too"),
) -> FileResponse:
    """Download the whole project (definition, labels and images) as a ZIP."""
    path = interchange.export_package(project, include_images=include_images)
    return FileResponse(path, media_type="application/zip", filename=path.name)


@router.post(
    "/api/projects/import/package",
    response_model=PackageImportResponse,
    status_code=status.HTTP_201_CREATED,
)
def import_package(
    payload: PackageImportRequest, interchange: InterchangeServiceDep
) -> PackageImportResponse:
    """Create a new project from a package ZIP exported by this app."""
    project, result = interchange.import_package(payload)
    return PackageImportResponse(project_id=project.id, project_name=project.name, result=result)
