"""ORM models. Importing this package registers every table on the metadata."""

from app.models.annotation import Annotation
from app.models.base import Base
from app.models.dataset import Dataset
from app.models.image import Image
from app.models.inference import InferenceRun
from app.models.project import ClassLabel, Project
from app.models.training import TrainingRun, TrainingStatus

__all__ = [
    "Annotation",
    "Base",
    "ClassLabel",
    "Dataset",
    "Image",
    "InferenceRun",
    "Project",
    "TrainingRun",
    "TrainingStatus",
]
