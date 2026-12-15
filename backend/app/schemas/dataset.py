"""Dataset generation, validation and preview schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SplitConfig(BaseModel):
    """Train/val/test ratios. Must sum to 1.0 within a small tolerance."""

    train: float = Field(default=0.7, ge=0.0, le=1.0)
    val: float = Field(default=0.2, ge=0.0, le=1.0)
    test: float = Field(default=0.1, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitConfig:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total:.4f})")
        if self.train <= 0:
            raise ValueError("The train split must be greater than 0")
        return self


class DatasetGenerateRequest(BaseModel):
    """Options for generating a new immutable dataset version."""

    #: Omitted means "the project's default split" (Project settings).
    split: SplitConfig | None = None
    seed: int = 42
    #: Include reviewed images that have no boxes as YOLO background examples.
    include_background_images: bool = True
    #: Copy images into the dataset dir (True) or symlink them (False).
    copy_images: bool = True
    version: str | None = None
    #: "detect" writes boxes. "segment" writes polygons (Smart Select outlines;
    #: plain boxes become rectangles). Omitted means "follow the project's
    #: task". Ignored for classification projects, which are written as one
    #: folder per class.
    label_format: Literal["detect", "segment"] | None = None


class SplitCounts(BaseModel):
    train: int = 0
    val: int = 0
    test: int = 0


class ValidationIssue(BaseModel):
    """One problem found by the dataset validator."""

    level: str = "error"  # "error" | "warning" | "info"
    code: str
    message: str
    image: str | None = None


class ValidationReport(BaseModel):
    """Result of validating a project or a generated dataset."""

    ok: bool = True
    image_count: int = 0
    label_file_count: int = 0
    annotation_count: int = 0
    class_count: int = 0
    error_count: int = 0
    warning_count: int = 0
    issues: list[ValidationIssue] = Field(default_factory=list)
    summary: list[str] = Field(default_factory=list)


class DatasetRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    version: str
    root_path: str
    train_count: int
    val_count: int
    test_count: int
    annotation_count: int
    class_count: int
    seed: int
    config: dict = Field(default_factory=dict)
    created_at: datetime


class DatasetStats(BaseModel):
    """Counters shown on the Dataset page before generating."""

    total_images: int = 0
    annotated_images: int = 0
    unannotated_images: int = 0
    total_annotations: int = 0
    class_count: int = 0
    per_class_counts: dict[str, int] = Field(default_factory=dict)


class PreviewBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    color: str = "#ff3b30"


class PreviewSample(BaseModel):
    """One randomly sampled annotated image for visual verification."""

    image_id: int
    filename: str
    width: int
    height: int
    boxes: list[PreviewBox] = Field(default_factory=list)


class YoloImportRequest(BaseModel):
    """Import an existing YOLO dataset directory into a project."""

    directory: str = Field(min_length=1)
    #: Create any classes named in data.yaml that the project lacks.
    create_missing_classes: bool = True


class YoloImportResult(BaseModel):
    imported_images: int = 0
    imported_annotations: int = 0
    created_classes: list[str] = Field(default_factory=list)
    skipped: int = 0
    errors: list[str] = Field(default_factory=list)
