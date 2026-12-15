"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Path
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Image, Project
from app.services.annotation_service import AnnotationService
from app.services.dataset_service import DatasetService
from app.services.evaluation_service import EvaluationService
from app.services.image_service import ImageService
from app.services.inference_service import InferenceService
from app.services.interchange_service import InterchangeService
from app.services.project_service import ProjectService
from app.services.segmentation_service import SegmentationService
from app.services.smart_box_service import SmartBoxService
from app.services.training_service import TrainingService

DbSession = Annotated[Session, Depends(get_db)]


def get_project_service(session: DbSession) -> ProjectService:
    return ProjectService(session)


def get_image_service(session: DbSession) -> ImageService:
    return ImageService(session)


def get_annotation_service(session: DbSession) -> AnnotationService:
    return AnnotationService(session)


def get_dataset_service(session: DbSession) -> DatasetService:
    return DatasetService(session)


def get_training_service(session: DbSession) -> TrainingService:
    return TrainingService(session)


def get_inference_service(session: DbSession) -> InferenceService:
    return InferenceService(session)


def get_evaluation_service(session: DbSession) -> EvaluationService:
    return EvaluationService(session)


def get_interchange_service(session: DbSession) -> InterchangeService:
    return InterchangeService(session)


def get_smart_box_service() -> SmartBoxService:
    """Click-to-box needs no database session of its own."""
    return SmartBoxService()


def get_segmentation_service(session: DbSession) -> SegmentationService:
    return SegmentationService(session)


def get_project(
    project_id: Annotated[int, Path(ge=1)],
    projects: Annotated[ProjectService, Depends(get_project_service)],
) -> Project:
    """Resolve a ``{project_id}`` path parameter into a Project."""
    return projects.get_project(project_id)


def get_image(
    image_id: Annotated[int, Path(ge=1)],
    images: Annotated[ImageService, Depends(get_image_service)],
) -> Image:
    """Resolve an ``{image_id}`` path parameter into an Image."""
    return images.get_image(image_id)


ProjectDep = Annotated[Project, Depends(get_project)]
ImageDep = Annotated[Image, Depends(get_image)]
ProjectServiceDep = Annotated[ProjectService, Depends(get_project_service)]
ImageServiceDep = Annotated[ImageService, Depends(get_image_service)]
AnnotationServiceDep = Annotated[AnnotationService, Depends(get_annotation_service)]
DatasetServiceDep = Annotated[DatasetService, Depends(get_dataset_service)]
TrainingServiceDep = Annotated[TrainingService, Depends(get_training_service)]
InferenceServiceDep = Annotated[InferenceService, Depends(get_inference_service)]
EvaluationServiceDep = Annotated[EvaluationService, Depends(get_evaluation_service)]
SmartBoxServiceDep = Annotated[SmartBoxService, Depends(get_smart_box_service)]
SegmentationServiceDep = Annotated[SegmentationService, Depends(get_segmentation_service)]
InterchangeServiceDep = Annotated[InterchangeService, Depends(get_interchange_service)]
