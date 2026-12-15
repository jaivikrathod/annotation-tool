"""Dataset generation, validation, preview, import and export endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from app.api.deps import DatasetServiceDep, ProjectDep
from app.schemas.dataset import (
    DatasetGenerateRequest,
    DatasetRead,
    DatasetStats,
    PreviewSample,
    ValidationReport,
    YoloImportRequest,
    YoloImportResult,
)

router = APIRouter(tags=["datasets"])


@router.get("/api/projects/{project_id}/dataset/stats", response_model=DatasetStats)
def dataset_stats(project: ProjectDep, datasets: DatasetServiceDep) -> DatasetStats:
    """Counters shown on the Dataset page before generating."""
    return datasets.stats(project)


@router.post("/api/projects/{project_id}/dataset/generate", response_model=DatasetRead)
def generate_dataset(
    project: ProjectDep, payload: DatasetGenerateRequest, datasets: DatasetServiceDep
) -> DatasetRead:
    """Create a new immutable YOLO dataset version from current annotations."""
    return DatasetRead.model_validate(datasets.generate(project, payload))


@router.post("/api/projects/{project_id}/dataset/validate", response_model=ValidationReport)
def validate_project_dataset(
    project: ProjectDep,
    datasets: DatasetServiceDep,
    dataset_id: int | None = Query(
        default=None,
        description="Validate a generated dataset on disk. Omit to validate "
        "the project's current annotations instead.",
    ),
) -> ValidationReport:
    """Run the pre-training validation checks."""
    if dataset_id is not None:
        dataset = datasets.get_dataset(dataset_id)
        return datasets.validate_dataset_dir(Path(dataset.root_path))
    return datasets.validate_project(project)


@router.get("/api/projects/{project_id}/datasets", response_model=list[DatasetRead])
def list_datasets(project: ProjectDep, datasets: DatasetServiceDep) -> list[DatasetRead]:
    """Every generated dataset version, newest first."""
    return [DatasetRead.model_validate(d) for d in datasets.list_datasets(project.id)]


@router.get("/api/datasets/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: int, datasets: DatasetServiceDep) -> DatasetRead:
    """One dataset version."""
    return DatasetRead.model_validate(datasets.get_dataset(dataset_id))


@router.get("/api/projects/{project_id}/dataset/preview", response_model=list[PreviewSample])
def preview_dataset(
    project: ProjectDep,
    datasets: DatasetServiceDep,
    count: int = Query(default=12, ge=1, le=100),
    seed: int | None = Query(default=None, description="Omit for a fresh random sample"),
) -> list[PreviewSample]:
    """Random annotated images with their boxes, for visual verification."""
    return datasets.preview_samples(project, count=count, seed=seed)


@router.get("/api/datasets/{dataset_id}/export")
def export_dataset(dataset_id: int, datasets: DatasetServiceDep) -> FileResponse:
    """Download the dataset as a locally-created ZIP archive."""
    dataset = datasets.get_dataset(dataset_id)
    archive = datasets.export_zip(dataset)
    return FileResponse(archive, media_type="application/zip", filename=archive.name)


@router.post("/api/projects/{project_id}/dataset/import", response_model=YoloImportResult)
def import_yolo_dataset(
    project: ProjectDep, payload: YoloImportRequest, datasets: DatasetServiceDep
) -> YoloImportResult:
    """Import an existing YOLO dataset directory (data.yaml + images + labels)."""
    return datasets.import_yolo_dataset(project, payload)
