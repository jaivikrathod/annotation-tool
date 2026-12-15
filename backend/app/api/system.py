"""Health, configuration and privacy-status endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings
from app.services.segmentation import manager as segmentation_manager
from app.utils.device import describe_devices

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
def health() -> dict[str, object]:
    """Liveness probe used by start.sh and the frontend."""
    return {"status": "ok", "offline": True}


@router.get("/info")
def info() -> dict[str, object]:
    """Effective configuration and the privacy guarantees of this deployment."""
    settings = get_settings()
    devices = describe_devices()
    return {
        "data_root": str(settings.data_root),
        "models_dir": str(settings.models_dir),
        "database_path": str(settings.db_path),
        "host": settings.host,
        "port": settings.port,
        "default_model": settings.default_model,
        "device_setting": settings.device,
        "detected_device": devices["recommended"],
        "cuda_available": devices["cuda_available"],
        "torch_available": devices["torch_available"],
        "smart_select": segmentation_manager.status(),
        "privacy": {
            "external_services": [],
            "telemetry": False,
            "images_leave_machine": False,
            "note": (
                "All images, annotations, datasets, models and predictions stay "
                "on this machine. The only network access the application ever "
                "needs is the one-time download of pretrained YOLO weights."
            ),
        },
    }
