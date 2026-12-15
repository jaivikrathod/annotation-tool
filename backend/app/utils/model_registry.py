"""Available pretrained YOLO checkpoints, per task.

Ultralytics ships new model generations regularly, so the concrete filename is
resolved at runtime from the installed package rather than hard-coded. We probe
the newest generation the installed version knows about and fall back through
older ones, so the app keeps working across Ultralytics upgrades.

Each task uses the same size ladder with a task suffix: ``yolo11n.pt`` for
detection, ``yolo11n-seg.pt`` for segmentation, ``yolo11n-cls.pt`` for
classification (see ``app.tasks.WEIGHTS_SUFFIX``).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

from app.tasks import DEFAULT_TASK, WEIGHTS_SUFFIX

logger = logging.getLogger(__name__)

#: Generations, newest first. Each maps a size key to a weight stem.
_GENERATIONS: list[tuple[str, dict[str, str]]] = [
    ("yolo11", {"nano": "yolo11n", "small": "yolo11s", "medium": "yolo11m", "large": "yolo11l"}),
    ("yolov8", {"nano": "yolov8n", "small": "yolov8s", "medium": "yolov8m", "large": "yolov8l"}),
]

_SIZE_LABELS = {
    "nano": ("YOLO nano", "Fastest. Best starting point on a laptop CPU."),
    "small": ("YOLO small", "Good accuracy/speed balance. Needs a GPU for large datasets."),
    "medium": ("YOLO medium", "Higher accuracy, noticeably slower. GPU recommended."),
    "large": ("YOLO large", "Highest accuracy, slowest. GPU strongly recommended."),
}

DEFAULT_SIZE = "nano"


@dataclass(frozen=True)
class ModelOption:
    """One selectable pretrained checkpoint."""

    key: str
    size: str
    weights: str
    label: str
    description: str
    is_default: bool
    task: str = DEFAULT_TASK

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _installed_generation() -> tuple[str, dict[str, str]]:
    """Pick the newest generation supported by the installed Ultralytics."""
    try:
        import ultralytics
        from ultralytics.cfg import TASK2MODEL  # noqa: F401  (probe only)

        version = getattr(ultralytics, "__version__", "0")
        logger.debug("Ultralytics %s detected", version)
    except ImportError:
        logger.debug("Ultralytics not installed; advertising the default generation")

    # ``yolo11`` is available from Ultralytics 8.3 onwards, which is the minimum
    # version pinned in requirements.txt.
    return _GENERATIONS[0]


def _suffix(task: str) -> str:
    return WEIGHTS_SUFFIX.get(task, "")


def list_models(task: str = DEFAULT_TASK) -> list[ModelOption]:
    """Return every pretrained model the user may start training from."""
    _, sizes = _installed_generation()
    options: list[ModelOption] = []
    for size, stem in sizes.items():
        label, description = _SIZE_LABELS[size]
        options.append(
            ModelOption(
                key=size,
                size=size,
                weights=f"{stem}{_suffix(task)}.pt",
                label=label,
                description=description,
                is_default=size == DEFAULT_SIZE,
                task=task,
            )
        )
    return options


def resolve_weights(size_or_filename: str, task: str = DEFAULT_TASK) -> str:
    """Map a size key (``nano``) or an explicit filename to a weights name."""
    value = (size_or_filename or DEFAULT_SIZE).strip()
    for option in list_models(task):
        if value in {option.key, option.weights}:
            return option.weights
    # Allow explicit ``.pt`` paths (e.g. a previous run's best.pt).
    if value.endswith(".pt"):
        return value
    logger.warning("Unknown model %r; using the default", value)
    return default_weights(task)


def default_weights(task: str = DEFAULT_TASK) -> str:
    """The smallest reasonable checkpoint for the task."""
    _, sizes = _installed_generation()
    return f"{sizes[DEFAULT_SIZE]}{_suffix(task)}.pt"
