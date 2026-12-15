"""Training, evaluation and model-versioning schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class TrainingStartRequest(BaseModel):
    """Everything needed to launch a local YOLO training run."""

    dataset_id: int | None = None
    #: "pretrained" starts from COCO weights, "continue" from a previous run.
    training_mode: str = Field(default="pretrained", pattern="^(pretrained|continue)$")
    #: Size key ("nano") or explicit weights filename, used when pretrained.
    model_size: str = "nano"
    #: Required when training_mode == "continue".
    base_run_id: str | None = None

    epochs: int = Field(default=100, ge=1, le=10_000)
    #: Omitted means the project's image size (see ProjectSettings).
    imgsz: int | None = Field(default=None, ge=64, le=4096)
    #: -1 asks Ultralytics to auto-select a batch size.
    batch_size: int = Field(default=-1, ge=-1, le=512)
    learning_rate: float = Field(default=0.01, gt=0, le=1.0)
    device: str = "auto"
    workers: int = Field(default=4, ge=0, le=32)
    patience: int = Field(default=50, ge=0)
    #: Generate a fresh dataset from current annotations before training.
    auto_generate_dataset: bool = False


class TrainingMetrics(BaseModel):
    """Latest metric values parsed from the Ultralytics results CSV."""

    epoch: int = 0
    train_box_loss: float | None = None
    train_cls_loss: float | None = None
    train_dfl_loss: float | None = None
    val_box_loss: float | None = None
    val_cls_loss: float | None = None
    val_dfl_loss: float | None = None
    precision: float | None = None
    recall: float | None = None
    map50: float | None = None
    map50_95: float | None = None
    # Segmentation runs also report mask losses and mask mAP.
    train_seg_loss: float | None = None
    val_seg_loss: float | None = None
    mask_map50: float | None = None
    mask_map50_95: float | None = None
    # Classification runs report one loss and top-1/top-5 accuracy.
    train_loss: float | None = None
    val_loss: float | None = None
    top1: float | None = None
    top5: float | None = None


class TrainingRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    dataset_id: int | None
    run_id: str
    status: str
    training_mode: str
    base_model: str
    base_run_id: str | None
    epochs: int
    current_epoch: int
    imgsz: int
    batch_size: int
    learning_rate: float
    device: str
    output_dir: str
    best_weights_path: str | None
    last_weights_path: str | None
    metrics: dict = Field(default_factory=dict)
    config: dict = Field(default_factory=dict)
    error_message: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    created_at: datetime


class TrainingStatusResponse(BaseModel):
    """Live status polled by the training page."""

    run_id: str
    status: str
    current_epoch: int
    total_epochs: int
    progress_percent: float = 0.0
    latest: TrainingMetrics = Field(default_factory=TrainingMetrics)
    history: list[TrainingMetrics] = Field(default_factory=list)
    error_message: str | None = None
    log_tail: list[str] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    """Evaluate a finished run on a dataset split."""

    split: str = Field(default="val", pattern="^(val|test)$")
    imgsz: int | None = None
    device: str = "auto"


class EvaluationResult(BaseModel):
    """Metrics plus the local paths of the generated plots."""

    run_id: str
    split: str
    precision: float | None = None
    recall: float | None = None
    map50: float | None = None
    map50_95: float | None = None
    mask_map50: float | None = None
    mask_map50_95: float | None = None
    top1: float | None = None
    top5: float | None = None
    task: str = "detect"
    per_class: list[dict] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class ModelRead(BaseModel):
    """A trained model version available for inference or continuation."""

    run_id: str
    project_id: int
    status: str
    weights_path: str
    weights_kind: str = "best"
    epochs: int
    metrics: dict = Field(default_factory=dict)
    dataset_version: str | None = None
    created_at: datetime
