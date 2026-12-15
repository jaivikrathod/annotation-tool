"""Compute-device detection.

Torch is imported lazily so that the API, the CLI and the test-suite start
instantly on machines where the ML extras are not installed yet.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _torch() -> Any | None:
    """Import torch, or return None if it is absent or unusable.

    A broken or partially-installed torch raises OSError (missing shared
    library) rather than ImportError, so every failure is treated the same
    way: the app falls back to reporting CPU-only instead of crashing.
    """
    try:
        import torch

        return torch
    except Exception as exc:
        logger.debug("PyTorch is unavailable: %s", exc)
        return None


def describe_devices() -> dict[str, Any]:
    """Report what compute hardware is available on this machine."""
    torch = _torch()
    if torch is None:
        return {
            "torch_available": False,
            "cuda_available": False,
            "mps_available": False,
            "devices": [{"id": "cpu", "name": "CPU"}],
            "recommended": "cpu",
        }

    cuda_available = bool(torch.cuda.is_available())
    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    devices: list[dict[str, str]] = [{"id": "cpu", "name": "CPU"}]
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            devices.append(
                {"id": f"cuda:{index}", "name": torch.cuda.get_device_name(index)}
            )
    if mps_available:
        devices.append({"id": "mps", "name": "Apple Metal (MPS)"})

    recommended = "cuda:0" if cuda_available else ("mps" if mps_available else "cpu")
    return {
        "torch_available": True,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "devices": devices,
        "recommended": recommended,
    }


def resolve_device(requested: str = "auto") -> str:
    """Resolve a requested device into one Ultralytics accepts.

    Falls back to CPU with a warning instead of crashing when CUDA was asked
    for but is unavailable.
    """
    requested = (requested or "auto").strip().lower()
    info = describe_devices()

    if requested == "auto":
        return info["recommended"]
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda"):
        if info["cuda_available"]:
            return requested
        logger.warning("CUDA is not available. Falling back to CPU.")
        return "cpu"
    if requested == "mps":
        if info["mps_available"]:
            return "mps"
        logger.warning("MPS is not available. Falling back to CPU.")
        return "cpu"

    logger.warning("Unknown device %r. Falling back to CPU.", requested)
    return "cpu"


def ultralytics_device(device: str) -> str | int | list[int]:
    """Translate a resolved device string into an Ultralytics ``device`` arg."""
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    if device == "cuda":
        return 0
    return device
