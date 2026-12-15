"""Engine-agnostic contract for promptable segmentation.

Everything here is in **original image pixels**, the same coordinate system as
the annotations table. An engine receives prompts in that space and must
return masks at full image resolution, so no caller ever rescales.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointPrompt:
    """A click. ``positive`` means "part of the object", else "not part of it"."""

    x: float
    y: float
    positive: bool = True


@dataclass(frozen=True)
class BoxPrompt:
    """A rectangle the object lies inside."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class SegmentationPrompt:
    """All prompts describing **one** object."""

    points: tuple[PointPrompt, ...] = ()
    box: BoxPrompt | None = None
    #: Ask for several alternative masks. Useful when one click is ambiguous
    #: (a part vs. the whole); counter-productive once the prompt is specific.
    multimask: bool = False

    @property
    def element_count(self) -> int:
        return len(self.points) + (1 if self.box is not None else 0)


@dataclass
class MaskCandidate:
    """One possible mask: a boolean ``(height, width)`` array plus its score."""

    mask: np.ndarray
    score: float | None = None


#: Produces the image as a BGR ``uint8`` array. Called only on a cache miss, so
#: repeated clicks never re-decode a large photograph.
ImageLoader = Callable[[], np.ndarray]


class SegmentationEngine(ABC):
    """A loaded, promptable segmentation model.

    Implementations are **not** thread-safe; the manager guarantees that only
    one call runs at a time.
    """

    def __init__(self, model_name: str, device: str) -> None:
        self.model_name = model_name
        self.device = device

    @property
    @abstractmethod
    def family(self) -> str:
        """Human-readable model family, e.g. "SAM 2.1"."""

    @property
    @abstractmethod
    def loaded(self) -> bool:
        """True once the weights are in memory."""

    @abstractmethod
    def load(self) -> None:
        """Load the weights. Raises an ``AppError`` with a readable message."""

    @abstractmethod
    def set_image(self, key: str, loader: ImageLoader) -> bool:
        """Make ``key`` the current image, encoding it if needed.

        Returns True when a cached encoding was reused.
        """

    @abstractmethod
    def predict(self, prompt: SegmentationPrompt) -> list[MaskCandidate]:
        """Segment the current image. May return an empty list."""

    def cached_image_count(self) -> int:
        return 0

    def release(self) -> None:
        """Free memory held by the model (called before loading another)."""
