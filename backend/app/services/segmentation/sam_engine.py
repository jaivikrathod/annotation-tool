"""Segment Anything (SAM, MobileSAM, SAM 2) through Ultralytics, run locally.

The expensive part of SAM is the image encoder (seconds on a CPU); decoding a
mask from prompts takes ~0.1 s. So the encoder output is cached per image and
every refinement click only runs the decoder. That is the difference between a
tool that responds instantly and one that stalls for seconds on every click.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from app.errors import InferenceError, ModelUnavailableError
from app.services.segmentation.base import (
    ImageLoader,
    MaskCandidate,
    SegmentationEngine,
    SegmentationPrompt,
)
from app.utils.device import ultralytics_device

logger = logging.getLogger(__name__)


def model_family(model_name: str) -> str:
    """Human-readable family for a checkpoint filename."""
    stem = Path(model_name).stem
    if stem.startswith("sam2.1"):
        return "SAM 2.1"
    if stem.startswith("sam2"):
        return "SAM 2"
    if stem.startswith("mobile_sam"):
        return "MobileSAM"
    return "SAM"


def is_out_of_memory(exc: BaseException) -> bool:
    """True for CUDA/MPS out-of-memory failures, without importing torch."""
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def free_accelerator_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - best effort only
        pass


class UltralyticsSamEngine(SegmentationEngine):
    """A SAM-family predictor with an LRU cache of image encodings."""

    def __init__(
        self, model_name: str, weights_path: Path, device: str, cache_size: int = 3
    ) -> None:
        super().__init__(model_name, device)
        self.weights_path = weights_path
        self.cache_size = max(1, cache_size)
        self._predictor: Any | None = None
        self._current_key: str | None = None
        # key -> (BGR image, encoder features). The image is kept because the
        # predictor needs the source shape to scale masks back to full size.
        self._cache: OrderedDict[str, tuple[np.ndarray, Any]] = OrderedDict()

    @property
    def family(self) -> str:
        return model_family(self.model_name)

    @property
    def loaded(self) -> bool:
        return self._predictor is not None

    def load(self) -> None:
        if self._predictor is not None:
            return
        try:
            from ultralytics.models.sam import Predictor, SAM2Predictor
        except Exception as exc:
            raise ModelUnavailableError(
                "Ultralytics is not installed, so Smart Select is unavailable. "
                "Run `make install`.",
                detail=str(exc),
            ) from exc

        predictor_class = SAM2Predictor if "sam2" in Path(self.model_name).stem else Predictor
        overrides = {
            "conf": 0.0,  # keep every candidate; ranking happens in the service
            "task": "segment",
            "mode": "predict",
            "imgsz": 1024,
            "model": str(self.weights_path),
            "device": ultralytics_device(self.device),
            "retina_masks": True,  # masks at full image resolution
            "save": False,
            "verbose": False,
        }
        try:
            predictor = predictor_class(overrides=overrides)
            predictor.setup_model(verbose=False)
        except Exception as exc:
            if is_out_of_memory(exc):
                free_accelerator_memory()
            raise ModelUnavailableError(
                f"The Smart Select model {self.model_name} could not be loaded on "
                f"{self.device}. The file may be corrupt: delete it from "
                f"{self.weights_path.parent} and download it again.",
                detail=str(exc),
            ) from exc
        self._predictor = predictor

    def set_image(self, key: str, loader: ImageLoader) -> bool:
        predictor = self._require_predictor()
        if key == self._current_key:
            return True

        cached = self._cache.get(key)
        if cached is not None:
            image, features = cached
            predictor.setup_source(image)
            predictor.features = features
            self._cache.move_to_end(key)
            self._current_key = key
            return True

        image = loader()
        try:
            predictor.set_image(image)
        except Exception as exc:
            self._current_key = None
            predictor.reset_image()
            raise self._inference_error(exc, "encode the image") from exc

        self._cache[key] = (image, predictor.features)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        self._current_key = key
        return False

    def predict(self, prompt: SegmentationPrompt) -> list[MaskCandidate]:
        predictor = self._require_predictor()
        if self._current_key is None:
            raise InferenceError("No image is loaded for segmentation.")

        kwargs: dict[str, Any] = {}
        if prompt.points:
            # Shape (1, N, 2): N clicks on ONE object. A flat (N, 2) list would
            # be read as N separate single-click objects.
            kwargs["points"] = [[[point.x, point.y] for point in prompt.points]]
            kwargs["labels"] = [[1 if point.positive else 0 for point in prompt.points]]
        if prompt.box is not None:
            box = prompt.box
            kwargs["bboxes"] = [[box.x1, box.y1, box.x2, box.y2]]

        try:
            result = predictor(**kwargs, multimask_output=prompt.multimask)[0]
        except Exception as exc:
            raise self._inference_error(exc, "segment the image") from exc

        if result.masks is None:
            return []
        masks = result.masks.data.cpu().numpy().astype(bool)
        scores: list[float | None] = [None] * len(masks)
        if result.boxes is not None and result.boxes.conf is not None:
            scores = [float(value) for value in result.boxes.conf.cpu().tolist()]
        return [MaskCandidate(mask=masks[i], score=scores[i]) for i in range(len(masks))]

    def cached_image_count(self) -> int:
        return len(self._cache)

    def release(self) -> None:
        self._cache.clear()
        self._current_key = None
        self._predictor = None
        free_accelerator_memory()

    def _require_predictor(self) -> Any:
        if self._predictor is None:
            raise ModelUnavailableError("The Smart Select model is not loaded yet.")
        return self._predictor

    def _inference_error(self, exc: Exception, action: str) -> InferenceError:
        if is_out_of_memory(exc):
            free_accelerator_memory()
            # An OOM can leave the cache holding tensors we can no longer afford.
            self._cache.clear()
            self._current_key = None
            return InferenceError(
                f"The {self.device} device ran out of memory trying to {action}. "
                "Close other GPU programs, set SMART_SELECT_DEVICE=cpu, or use a "
                "smaller model such as mobile_sam.pt.",
                detail=str(exc),
            )
        logger.exception("Smart Select failed to %s", action)
        return InferenceError(f"Smart Select could not {action}.", detail=str(exc))
