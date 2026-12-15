"""Image import, listing and file-serving endpoints.

Image bytes are streamed from the local filesystem to the local browser only.
No endpoint copies an image anywhere else.
"""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from app.api.deps import ImageDep, ImageServiceDep, ProjectDep
from app.schemas.common import MessageResponse, Page
from app.schemas.image import ImageRead, ImageUpdate, ImportRequest, ImportResult

router = APIRouter(tags=["images"])

#: Browsers cache image bytes aggressively; they are immutable per path anyway.
_CACHE_HEADERS = {"Cache-Control": "private, max-age=3600"}


def _to_read(image, annotation_count: int = 0) -> ImageRead:
    return ImageRead(
        id=image.id,
        project_id=image.project_id,
        filename=image.filename,
        file_path=image.file_path,
        width=image.width,
        height=image.height,
        is_annotated=image.is_annotated,
        annotation_count=annotation_count,
        split=image.split,
        attributes=image.attributes or {},
        created_at=image.created_at,
    )


@router.post("/api/projects/{project_id}/import", response_model=ImportResult)
def import_folder(
    project: ProjectDep, payload: ImportRequest, images: ImageServiceDep
) -> ImportResult:
    """Register every supported image under a local folder with the project."""
    return images.import_directory(project, payload)


@router.get("/api/projects/{project_id}/images", response_model=Page[ImageRead])
def list_images(
    project: ProjectDep,
    images: ImageServiceDep,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=1000),
    annotated: bool | None = Query(default=None, description="Filter by review status"),
    search: str | None = Query(default=None, description="Filename substring"),
) -> Page[ImageRead]:
    """Paginated image list. The browser never receives the whole dataset."""
    rows, total = images.list_images(
        project.id, offset=offset, limit=limit, annotated=annotated, search=search
    )
    counts = images.annotation_counts([row.id for row in rows])
    return Page[ImageRead](
        items=[_to_read(row, counts.get(row.id, 0)) for row in rows],
        total=total,
        offset=offset,
        limit=limit,
    )


@router.get("/api/images/{image_id}", response_model=ImageRead)
def get_image(image: ImageDep, images: ImageServiceDep) -> ImageRead:
    """Metadata for one image."""
    counts = images.annotation_counts([image.id])
    return _to_read(image, counts.get(image.id, 0))


@router.get("/api/images/{image_id}/file")
def get_image_file(image: ImageDep, images: ImageServiceDep) -> FileResponse:
    """Stream the original image file from local disk."""
    return FileResponse(images.image_path(image), headers=_CACHE_HEADERS)


@router.get("/api/images/{image_id}/thumbnail")
def get_thumbnail(image: ImageDep, images: ImageServiceDep) -> FileResponse:
    """Stream a cached thumbnail, generating it on first request."""
    return FileResponse(
        images.thumbnail_path(image), media_type="image/jpeg", headers=_CACHE_HEADERS
    )


@router.get("/api/images/{image_id}/neighbours")
def get_neighbours(image: ImageDep, images: ImageServiceDep) -> dict[str, int | None]:
    """Previous/next image ids, backing the N and P keyboard shortcuts."""
    return images.neighbours(image)


@router.patch("/api/images/{image_id}", response_model=ImageRead)
def update_image(
    image: ImageDep, payload: ImageUpdate, images: ImageServiceDep
) -> ImageRead:
    """Mark an image reviewed, or pin it to a specific dataset split."""
    updated = images.update_image(image.id, payload)
    counts = images.annotation_counts([updated.id])
    return _to_read(updated, counts.get(updated.id, 0))


@router.delete("/api/images/{image_id}", response_model=MessageResponse)
def delete_image(image: ImageDep, images: ImageServiceDep) -> MessageResponse:
    """Remove an image from the project. The file on disk is not deleted."""
    images.delete_image(image.id)
    return MessageResponse(message=f"Removed {image.filename} from the project")
