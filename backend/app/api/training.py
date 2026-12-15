"""Training, evaluation and model-management endpoints.

Training never blocks this server: :class:`TrainingService` spawns a separate
worker process and these endpoints only read its progress.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from app.api.deps import EvaluationServiceDep, ProjectDep, TrainingServiceDep
from app.errors import NotFoundError
from app.schemas.common import DeviceInfo, ModelOptionSchema
from app.schemas.inference import DifficultExamplesResponse
from app.schemas.training import (
    EvaluationRequest,
    EvaluationResult,
    ModelRead,
    TrainingRunRead,
    TrainingStartRequest,
    TrainingStatusResponse,
)
from app.utils.device import describe_devices
from app.utils.model_registry import list_models as list_model_options

router = APIRouter(tags=["training"])


@router.get("/api/system/devices", response_model=DeviceInfo)
def get_devices() -> DeviceInfo:
    """Report the compute hardware detected on this machine."""
    return DeviceInfo(**describe_devices())


@router.get("/api/system/models", response_model=list[ModelOptionSchema])
def get_model_options(
    task: str = Query(default="detect", pattern="^(detect|segment|classify)$"),
) -> list[ModelOptionSchema]:
    """Pretrained YOLO checkpoints for a fresh training run of the given task."""
    return [ModelOptionSchema(**option.as_dict()) for option in list_model_options(task)]


@router.post("/api/projects/{project_id}/training/start", response_model=TrainingRunRead)
def start_training(
    project: ProjectDep, payload: TrainingStartRequest, training: TrainingServiceDep
) -> TrainingRunRead:
    """Launch a local training run in a background process."""
    return TrainingRunRead.model_validate(training.start(project, payload))


@router.post("/api/training/{run_id}/stop", response_model=TrainingRunRead)
def stop_training(run_id: str, training: TrainingServiceDep) -> TrainingRunRead:
    """Stop a running job. ``last.pt`` is preserved."""
    return TrainingRunRead.model_validate(training.stop(run_id))


@router.get("/api/training/{run_id}/status", response_model=TrainingStatusResponse)
def training_status(
    run_id: str,
    training: TrainingServiceDep,
    history_limit: int = Query(default=500, ge=1, le=5000),
) -> TrainingStatusResponse:
    """Live progress, metrics history and the tail of the run log."""
    return training.status(run_id, history_limit=history_limit)


@router.get("/api/training/{run_id}", response_model=TrainingRunRead)
def get_training_run(run_id: str, training: TrainingServiceDep) -> TrainingRunRead:
    """Full record of one training run."""
    return TrainingRunRead.model_validate(training.get_run(run_id))


@router.get("/api/projects/{project_id}/training", response_model=list[TrainingRunRead])
def list_training_runs(
    project: ProjectDep, training: TrainingServiceDep
) -> list[TrainingRunRead]:
    """Training history for the project, newest first."""
    return [TrainingRunRead.model_validate(run) for run in training.list_runs(project.id)]


@router.get("/api/projects/{project_id}/training/active", response_model=TrainingRunRead | None)
def get_active_run(project: ProjectDep, training: TrainingServiceDep) -> TrainingRunRead | None:
    """The currently running job for this project, if any."""
    run = training.active_run(project.id)
    return TrainingRunRead.model_validate(run) if run else None


@router.get("/api/projects/{project_id}/models", response_model=list[ModelRead])
def list_project_models(project: ProjectDep, training: TrainingServiceDep) -> list[ModelRead]:
    """Every trained weight file, for inference or continued training."""
    return training.list_models(project.id)


@router.post("/api/training/{run_id}/evaluate", response_model=EvaluationResult)
def evaluate_run(
    run_id: str, payload: EvaluationRequest, evaluation: EvaluationServiceDep
) -> EvaluationResult:
    """Run the real Ultralytics validator on the val or test split."""
    return evaluation.evaluate(run_id, payload)


@router.get("/api/training/{run_id}/difficult-examples", response_model=DifficultExamplesResponse)
def difficult_examples(
    run_id: str,
    evaluation: EvaluationServiceDep,
    split: str = Query(default="val", pattern="^(val|test)$"),
    confidence_threshold: float = Query(default=0.25, ge=0.0, le=1.0),
    low_confidence: float = Query(default=0.5, ge=0.0, le=1.0),
    limit: int = Query(default=50, ge=1, le=500),
    device: str = Query(default="auto"),
) -> DifficultExamplesResponse:
    """False positives, false negatives and low-confidence images."""
    return evaluation.difficult_examples(
        run_id,
        split=split,
        confidence_threshold=confidence_threshold,
        low_confidence=low_confidence,
        limit=limit,
        device=device,
    )


@router.get("/api/training/{run_id}/artifacts/{name}")
def get_training_artifact(
    run_id: str, name: str, training: TrainingServiceDep
) -> FileResponse:
    """Serve a generated plot (confusion matrix, PR curve, training curves)."""
    run = training.get_run(run_id)
    # Only a plain filename is accepted, and only from inside the run directory.
    candidate = Path(name).name
    run_dir = Path(run.output_dir)
    for directory in (run_dir, run_dir / "eval_val", run_dir / "eval_test"):
        path = directory / candidate
        if path.is_file():
            return FileResponse(path)
    raise NotFoundError(f"Artifact {candidate!r} was not found for run {run_id}")
