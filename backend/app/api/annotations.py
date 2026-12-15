"""Bounding-box annotation endpoints."""

from __future__ import annotations

from fastapi import APIRouter, status

from app.api.deps import (
    AnnotationServiceDep,
    ImageDep,
    ImageServiceDep,
    InferenceServiceDep,
    ProjectDep,
    ProjectServiceDep,
    SmartBoxServiceDep,
)
from app.schemas.annotation import (
    AnnotationBulkReplace,
    AnnotationCreate,
    AnnotationRead,
    AnnotationUpdate,
    AutoAnnotateRequest,
    AutoAnnotateResult,
    BatchAutoAnnotateRequest,
    CopyAnnotationsRequest,
    SmartBoxRequest,
    SmartBoxResponse,
)
from app.schemas.common import MessageResponse

router = APIRouter(tags=["annotations"])


@router.get("/api/images/{image_id}/annotations", response_model=list[AnnotationRead])
def list_annotations(image: ImageDep, annotations: AnnotationServiceDep) -> list[AnnotationRead]:
    """Every box on an image, in original-image pixel coordinates."""
    return [annotations.to_read_model(a) for a in annotations.list_for_image(image.id)]


@router.post(
    "/api/images/{image_id}/annotations",
    response_model=AnnotationRead,
    status_code=status.HTTP_201_CREATED,
)
def create_annotation(
    image: ImageDep, payload: AnnotationCreate, annotations: AnnotationServiceDep
) -> AnnotationRead:
    """Add one bounding box."""
    return annotations.to_read_model(annotations.create(image, payload))


@router.put("/api/images/{image_id}/annotations", response_model=list[AnnotationRead])
def replace_annotations(
    image: ImageDep,
    payload: AnnotationBulkReplace,
    annotations: AnnotationServiceDep,
) -> list[AnnotationRead]:
    """Atomically replace every box on an image.

    This backs the canvas save/auto-save: the whole set is validated before
    anything is removed, so a rejected save never loses existing work.
    """
    created = annotations.replace_all(image, payload)
    return [annotations.to_read_model(a) for a in created]


@router.put("/api/annotations/{annotation_id}", response_model=AnnotationRead)
def update_annotation(
    annotation_id: int, payload: AnnotationUpdate, annotations: AnnotationServiceDep
) -> AnnotationRead:
    """Move, resize or reclassify one box."""
    return annotations.to_read_model(annotations.update(annotation_id, payload))


@router.delete("/api/annotations/{annotation_id}", response_model=MessageResponse)
def delete_annotation(
    annotation_id: int, annotations: AnnotationServiceDep
) -> MessageResponse:
    """Delete one box."""
    annotations.delete(annotation_id)
    return MessageResponse(message="Annotation deleted")


@router.get("/api/images/{image_id}/yolo")
def get_yolo_label(
    image: ImageDep, annotations: AnnotationServiceDep, images: ImageServiceDep
) -> dict[str, object]:
    """Preview the YOLO label file this image would export to."""
    lines = annotations.to_yolo_lines(image)
    return {
        "filename": f"{image.filename.rsplit('.', 1)[0]}.txt",
        "lines": lines,
        "content": "\n".join(lines),
    }


# --- Assisted labelling ------------------------------------------------
@router.post("/api/images/{image_id}/copy-annotations", response_model=list[AnnotationRead])
def copy_annotations(
    image: ImageDep,
    payload: CopyAnnotationsRequest,
    annotations: AnnotationServiceDep,
) -> list[AnnotationRead]:
    """Copy another image's boxes onto this one.

    Defaults to the previous image in filename order. Needs no trained model,
    so it works from the second image onwards — ideal for a run of photographs
    framed the same way.
    """
    created = annotations.copy_from(image, payload)
    return [annotations.to_read_model(a) for a in created]


@router.post("/api/images/{image_id}/auto-annotate", response_model=AutoAnnotateResult)
def auto_annotate_image(
    image: ImageDep,
    payload: AutoAnnotateRequest,
    inference: InferenceServiceDep,
    projects: ProjectServiceDep,
) -> AutoAnnotateResult:
    """Pre-label one image with a trained model.

    The boxes are suggestions: the image stays unreviewed until a human saves.
    """
    project = projects.get_project(image.project_id)
    return inference.auto_annotate(project, image, payload)


@router.post(
    "/api/projects/{project_id}/auto-annotate", response_model=AutoAnnotateResult
)
def auto_annotate_project(
    project: ProjectDep,
    payload: BatchAutoAnnotateRequest,
    inference: InferenceServiceDep,
) -> AutoAnnotateResult:
    """Pre-label many images at once.

    By default only images that have never been reviewed are touched, so your
    own annotations are never overwritten.
    """
    return inference.batch_auto_annotate(project, payload)


@router.post("/api/images/{image_id}/smart-box", response_model=SmartBoxResponse)
def smart_box(
    image: ImageDep,
    payload: SmartBoxRequest,
    smart: SmartBoxServiceDep,
    images: ImageServiceDep,
) -> SmartBoxResponse:
    """Detect the border of the object under a click.

    Returns a candidate box only — it is not saved. The canvas shows it as an
    editable suggestion so the user can adjust it and then save.
    """
    return smart.smart_box(image, images.image_path(image), payload)
