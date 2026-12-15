"""Owns the one loaded segmentation engine and serialises access to it.

**Why a process-wide lock.** Segmentation saturates every CPU core, so two
inferences at once make *both* dramatically slower rather than overlapping
usefully — measured at 300-560 s per click with seven in flight, versus ~2 s
alone. FastAPI runs sync endpoints in a threadpool, so without this lock a user
clicking repeatedly queues parallel inferences that thrash the machine. The
engine and its embedding cache are also not thread-safe. Do not remove it.

**Why load once.** Building the model takes a fraction of a second, but it is
reused for every request and holds the image-embedding cache that makes
refinement clicks instant.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.errors import AppError, ModelUnavailableError, ValidationError
from app.services.segmentation.base import SegmentationEngine
from app.services.segmentation.sam_engine import UltralyticsSamEngine, model_family
from app.utils.device import resolve_device

logger = logging.getLogger(__name__)

#: Checkpoints we allow, so a request cannot point at an arbitrary file.
ALLOWED_MODELS = frozenset(
    {
        "mobile_sam.pt",
        "sam_b.pt",
        "sam_l.pt",
        "sam2_t.pt",
        "sam2_s.pt",
        "sam2_b.pt",
        "sam2.1_t.pt",
        "sam2.1_s.pt",
        "sam2.1_b.pt",
        "sam2.1_l.pt",
    }
)

#: Approximate download sizes, for readable messages.
MODEL_SIZES_MB = {
    "mobile_sam.pt": 39,
    "sam_b.pt": 358,
    "sam_l.pt": 1160,
    "sam2_t.pt": 75,
    "sam2_s.pt": 88,
    "sam2_b.pt": 154,
    "sam2.1_t.pt": 75,
    "sam2.1_s.pt": 88,
    "sam2.1_b.pt": 154,
    "sam2.1_l.pt": 428,
}

#: How long a request waits for the lock before giving up with a clear message.
LOCK_TIMEOUT_SECONDS = 30.0

_INFERENCE_LOCK = threading.Lock()
_engines: dict[str, SegmentationEngine] = {}
_override: SegmentationEngine | None = None
_last_error: str | None = None


def validate_model_name(model_name: str) -> str:
    if model_name not in ALLOWED_MODELS:
        raise ValidationError(
            f"Unsupported segmentation model {model_name!r}. "
            f"Allowed: {', '.join(sorted(ALLOWED_MODELS))}"
        )
    return model_name


def weights_path(model_name: str) -> Path:
    return get_settings().weights_dir / model_name


def ensure_weights(model_name: str, *, allow_download: bool) -> Path:
    """Return the checkpoint path, downloading it once if permitted.

    The download comes from the Ultralytics release assets — the same one-time
    source as the pretrained YOLO weights. No image is ever sent anywhere.
    """
    validate_model_name(model_name)
    path = weights_path(model_name)
    if path.is_file():
        return path

    size = MODEL_SIZES_MB.get(model_name, 0)
    if not allow_download:
        raise ModelUnavailableError(
            f"The Smart Select model {model_name} is not installed. While online, run "
            f"`python scripts/download_smart_select_model.py --model {model_name}` "
            f"once, or copy the file into {path.parent}."
        )

    try:
        from ultralytics.utils.downloads import attempt_download_asset
    except Exception as exc:
        raise ModelUnavailableError(
            "Ultralytics is not installed, so Smart Select is unavailable. "
            "Run `make install`.",
            detail=str(exc),
        ) from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Smart Select model %s (~%d MB) to %s", model_name, size, path)
    try:
        downloaded = Path(attempt_download_asset(str(path)))
    except Exception as exc:
        raise ModelUnavailableError(
            f"The Smart Select model {model_name} (~{size} MB) could not be downloaded. "
            f"Check your connection, or copy the file into {path.parent}.",
            detail=str(exc),
        ) from exc
    if not downloaded.is_file():
        raise ModelUnavailableError(
            f"The Smart Select model {model_name} could not be downloaded to {path}."
        )
    return downloaded


@contextmanager
def exclusive_engine(model_name: str | None = None) -> Iterator[SegmentationEngine]:
    """Yield the loaded engine while holding the process-wide inference lock."""
    name = validate_model_name(model_name or get_settings().smart_select_model)
    if not _INFERENCE_LOCK.acquire(timeout=LOCK_TIMEOUT_SECONDS):
        raise ModelUnavailableError(
            "Smart Select is still busy with an earlier request. Try again in a moment."
        )
    try:
        yield _load_engine(name)
    finally:
        _INFERENCE_LOCK.release()


def _load_engine(model_name: str) -> SegmentationEngine:
    """Return a loaded engine for ``model_name``. Caller holds the lock."""
    global _last_error
    if _override is not None:
        return _override

    engine = _engines.get(model_name)
    if engine is not None and engine.loaded:
        return engine

    settings = get_settings()
    path = ensure_weights(model_name, allow_download=settings.smart_select_allow_download)
    device = resolve_device(settings.smart_select_device)

    # Keep a single model in memory: switching models frees the previous one.
    for other in _engines.values():
        other.release()
    _engines.clear()

    started = time.perf_counter()
    engine = UltralyticsSamEngine(model_name, path, device, settings.smart_select_cache_size)
    try:
        engine.load()
    except AppError as exc:
        if device == "cpu":
            _last_error = exc.message
            raise
        # A GPU that cannot hold the model should degrade, not disable the tool.
        logger.warning("Smart Select failed on %s (%s); falling back to CPU", device, exc.detail)
        engine = UltralyticsSamEngine(model_name, path, "cpu", settings.smart_select_cache_size)
        try:
            engine.load()
        except AppError as cpu_exc:
            _last_error = cpu_exc.message
            raise

    _engines[model_name] = engine
    _last_error = None
    logger.info(
        "Smart Select model %s (%s) loaded on %s in %.1fs",
        model_name, engine.family, engine.device, time.perf_counter() - started,
    )
    return engine


def preload_in_background() -> threading.Thread | None:
    """Load the configured model off the request path, if it is already on disk.

    Never downloads: a fresh install should not reach the network just because
    the server started.
    """
    settings = get_settings()
    name = settings.smart_select_model
    if not settings.smart_select_preload:
        return None
    if name not in ALLOWED_MODELS:
        logger.warning("SMART_SELECT_MODEL=%s is not a supported checkpoint", name)
        return None
    if not weights_path(name).is_file():
        logger.info(
            "Smart Select preload skipped: %s is not downloaded yet (it downloads on first use)",
            name,
        )
        return None

    def run() -> None:
        try:
            with exclusive_engine(name):
                pass
        except Exception as exc:  # logged, and surfaced later via status()
            logger.warning("Smart Select preload failed: %s", exc)

    thread = threading.Thread(target=run, name="smart-select-preload", daemon=True)
    thread.start()
    return thread


def status() -> dict[str, Any]:
    """What the diagnostics panel shows: model, device, and whether it is ready."""
    settings = get_settings()
    name = settings.smart_select_model
    engine = _override or _engines.get(name)
    return {
        "available": _ultralytics_importable(),
        "model": engine.model_name if engine else name,
        "model_family": engine.family if engine else model_family(name),
        "device": engine.device if engine else resolve_device(settings.smart_select_device),
        "loaded": bool(engine and engine.loaded),
        "weights_present": _override is not None or weights_path(name).is_file(),
        "download_allowed": settings.smart_select_allow_download,
        "busy": _INFERENCE_LOCK.locked(),
        "cached_images": engine.cached_image_count() if engine else 0,
        "allowed_models": sorted(ALLOWED_MODELS),
        "last_error": _last_error,
    }


def set_engine_override(engine: SegmentationEngine | None) -> None:
    """Substitute an engine (tests, or a future non-SAM backend)."""
    global _override
    _override = engine


def reset() -> None:
    """Drop every loaded engine (used by tests)."""
    global _last_error
    for engine in _engines.values():
        engine.release()
    _engines.clear()
    _last_error = None
    set_engine_override(None)


def _ultralytics_importable() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("ultralytics") is not None
    except Exception:  # pragma: no cover
        return False
