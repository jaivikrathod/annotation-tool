"""Inference, batch prediction and active-learning endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import InferenceServiceDep, ProjectServiceDep
from app.config import get_settings
from app.errors import NotFoundError, ValidationError
from app.schemas.inference import (
    ActiveLearningRequest,
    ActiveLearningResponse,
    InferenceRequest,
    InferenceResponse,
    InferenceRunRead,
)
from app.utils.imaging import is_readable_image
from app.utils.paths import IMAGE_EXTENSIONS, safe_filename

router = APIRouter(tags=["inference"])


@router.post("/api/inference", response_model=InferenceResponse)
def run_inference(
    payload: InferenceRequest,
    inference: InferenceServiceDep,
    projects: ProjectServiceDep,
) -> InferenceResponse:
    """Run a trained model over one local image or a whole local folder."""
    project = projects.get_project(payload.project_id)
    return inference.predict(project, payload)


@router.post("/api/projects/{project_id}/inference/upload", response_model=InferenceResponse)
async def run_inference_on_upload(
    project_id: int,
    inference: InferenceServiceDep,
    projects: ProjectServiceDep,
    file: UploadFile = File(...),
    run_id: str | None = Query(default=None),
    confidence_threshold: float = Query(default=0.25, ge=0.0, le=1.0),
    iou_threshold: float = Query(default=0.45, ge=0.0, le=1.0),
    device: str = Query(default="auto"),
) -> InferenceResponse:
    """Predict on a file picked in the browser.

    The upload is written to a local staging directory inside DATA_ROOT and
    never leaves this machine. The filename is sanitised and the extension
    checked before anything touches the disk.
    """
    project = projects.get_project(project_id)
    settings = get_settings()

    filename = safe_filename(file.filename or "upload.jpg")
    suffix = Path(filename).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type {suffix!r}. "
            f"Allowed: {', '.join(sorted(IMAGE_EXTENSIONS))}"
        )

    staging = settings.projects_dir / project.slug / "uploads"
    staging.mkdir(parents=True, exist_ok=True)
    destination = staging / filename
    destination.write_bytes(await file.read())

    # Verify it really is an image, not just a file with an image extension.
    if not is_readable_image(destination):
        destination.unlink(missing_ok=True)
        raise ValidationError("Image could not be loaded. The file may be corrupted.")

    return inference.predict(
        project,
        InferenceRequest(
            project_id=project.id,
            run_id=run_id,
            image_path=str(destination),
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            device=device,
        ),
    )


@router.post("/api/active-learning", response_model=ActiveLearningResponse)
def active_learning(
    payload: ActiveLearningRequest,
    inference: InferenceServiceDep,
    projects: ProjectServiceDep,
) -> ActiveLearningResponse:
    """Score unlabelled images and surface the ones worth annotating next."""
    project = projects.get_project(payload.project_id)
    return inference.active_learning(project, payload)


@router.get("/api/projects/{project_id}/inference", response_model=list[InferenceRunRead])
def list_inference_runs(
    project_id: int, inference: InferenceServiceDep
) -> list[InferenceRunRead]:
    """Prediction history for the project, newest first."""
    return [InferenceRunRead.model_validate(run) for run in inference.list_runs(project_id)]


@router.get("/api/inference/{run_id}", response_model=InferenceResponse)
def get_inference_run(run_id: str, inference: InferenceServiceDep) -> InferenceResponse:
    """Re-read a stored prediction run from the database."""
    run = inference.get_run(run_id)
    return InferenceResponse(
        run_id=run.run_id,
        output_dir=run.output_dir,
        image_count=run.image_count,
        detection_count=run.detection_count,
        results=run.results,
    )


@router.get("/api/inference/{run_id}/image")
def get_prediction_image(
    run_id: str,
    inference: InferenceServiceDep,
    name: str = Query(..., description="Annotated image filename"),
) -> FileResponse:
    """Serve one annotated prediction image from the run's output folder."""
    run = inference.get_run(run_id)
    # Confine the lookup to this run's own annotated directory.
    candidate = Path(name).name
    path = Path(run.output_dir) / "annotated" / candidate
    if not path.is_file():
        raise NotFoundError(f"Prediction image {candidate!r} was not found")
    return FileResponse(path, media_type="image/jpeg")
