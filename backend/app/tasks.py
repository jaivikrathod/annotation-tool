"""Project task types and what each one means for the rest of the app.

Every project picks exactly one task when it is created. The task decides
which annotation tools the UI offers, how a dataset is written to disk, which
pretrained checkpoint training starts from and how predictions are read back.
Keeping those rules in one module means no service has to guess.

- ``detect``   — bounding boxes, YOLO detection labels, ``yolo11n.pt``.
- ``segment``  — polygons (boxes become rectangles), YOLO segmentation labels,
  ``yolo11n-seg.pt``.
- ``classify`` — one class per image, stored as a single annotation covering
  the whole image (see ``docs/DECISIONS.md``), exported as one folder per
  class, ``yolo11n-cls.pt``.
"""

from __future__ import annotations

from typing import Literal

TaskType = Literal["detect", "segment", "classify"]

TASKS: tuple[str, ...] = ("detect", "segment", "classify")
DEFAULT_TASK: TaskType = "detect"

#: Suffix Ultralytics appends to a checkpoint stem for each task.
WEIGHTS_SUFFIX: dict[str, str] = {"detect": "", "segment": "-seg", "classify": "-cls"}

#: Sensible training image size per task. Classification models are
#: pretrained at 224 px; detection and segmentation at 640 px.
DEFAULT_IMGSZ: dict[str, int] = {"detect": 640, "segment": 640, "classify": 224}

TASK_LABELS: dict[str, str] = {
    "detect": "Object detection (boxes)",
    "segment": "Instance segmentation (polygons)",
    "classify": "Image classification (one label per image)",
}


def is_box_task(task: str) -> bool:
    """Tasks whose annotations are regions inside the image."""
    return task in {"detect", "segment"}


def label_format_for(task: str) -> str:
    """The YOLO label-file format a dataset for this task is written in."""
    return "segment" if task == "segment" else "detect"


def can_switch_task(current: str, new: str, *, has_annotations: bool) -> bool:
    """Whether a project may change task without invalidating its labels.

    Detection and segmentation share geometry (a polygon has a bounding box and
    a box is a four-point polygon), so they convert freely. Classification
    labels mean something different, so switching to or from it is only
    allowed while the project has no annotations yet.
    """
    if current == new or not has_annotations:
        return True
    return is_box_task(current) and is_box_task(new)
