"""Inference, batch-prediction and active-learning schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DetectionBox(BaseModel):
    """One detection in original-image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    """A predicted object."""

    class_id: int
    class_name: str
    confidence: float
    bbox: DetectionBox
    #: Segmentation outline ``[[x, y], ...]`` in image pixels, when the model
    #: is a segmentation model.
    polygon: list[list[float]] | None = None


class ClassScore(BaseModel):
    """One class probability from a classification model."""

    class_id: int
    class_name: str
    confidence: float


class InferenceRequest(BaseModel):
    """Run a model over one image, a folder, or the project's own images."""

    project_id: int
    run_id: str | None = Field(default=None, description="Training run supplying weights")
    weights_kind: str = Field(default="best", pattern="^(best|last)$")
    #: Exactly one source must be provided.
    image_id: int | None = None
    image_path: str | None = None
    directory: str | None = None
    recursive: bool = True

    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    device: str = "auto"
    save_annotated: bool = True
    max_images: int = Field(default=1000, ge=1, le=100_000)


class ImageResult(BaseModel):
    """Detections for a single image, mirrored into results.json."""

    image: str
    image_path: str
    width: int
    height: int
    detections: list[Detection] = Field(default_factory=list)
    #: Top-5 classes, for classification models only.
    top_classes: list[ClassScore] = Field(default_factory=list)
    annotated_path: str | None = None
    error: str | None = None


class InferenceRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    run_id: str
    mode: str
    weights_path: str
    source_path: str
    output_dir: str
    confidence_threshold: float
    iou_threshold: float
    image_count: int
    detection_count: int
    created_at: datetime


class InferenceResponse(BaseModel):
    """Full result of an inference job."""

    run_id: str
    output_dir: str
    image_count: int
    detection_count: int
    results: list[ImageResult] = Field(default_factory=list)


class ActiveLearningRequest(BaseModel):
    """Score candidate images and surface the ones worth annotating next."""

    project_id: int
    run_id: str | None = None
    directory: str | None = None
    #: Predictions below this confidence make an image a review candidate.
    low_confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    #: Detections below this are not considered at all.
    min_confidence: float = Field(default=0.1, ge=0.0, le=1.0)
    max_images: int = Field(default=200, ge=1, le=10_000)
    device: str = "auto"
    #: Import the selected candidates into the project for annotation.
    import_candidates: bool = False


class CandidateImage(BaseModel):
    """An image the model is unsure about."""

    image_path: str
    filename: str
    reason: str
    max_confidence: float | None = None
    min_confidence: float | None = None
    detection_count: int = 0
    imported_image_id: int | None = None


class ActiveLearningResponse(BaseModel):
    run_id: str
    scanned: int = 0
    candidates: list[CandidateImage] = Field(default_factory=list)
    imported: int = 0


class DifficultExample(BaseModel):
    """A validation/test image where the model disagrees with the labels."""

    image_path: str
    filename: str
    category: str  # false_positive | false_negative | low_confidence | multi_detection | misclassified
    detail: str
    ground_truth_count: int = 0
    detection_count: int = 0
    max_confidence: float | None = None


class DifficultExamplesResponse(BaseModel):
    run_id: str
    split: str
    scanned: int = 0
    examples: list[DifficultExample] = Field(default_factory=list)
