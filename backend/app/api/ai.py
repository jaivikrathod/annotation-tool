"""AI-assisted annotation endpoints (Smart Select).

Nothing here saves an annotation: segmentation returns candidate masks, and
the canvas saves the accepted result through the normal annotation endpoints.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import SegmentationServiceDep
from app.schemas.segmentation import (
    PolygonizeRequest,
    PolygonizeResponse,
    SegmentationStatus,
    SegmentRequest,
    SegmentResponse,
)

router = APIRouter(prefix="/api/ai", tags=["ai"])


@router.get("/status", response_model=SegmentationStatus)
def ai_status(segmentation: SegmentationServiceDep) -> SegmentationStatus:
    """Which segmentation model and device Smart Select uses, and whether it is ready."""
    return segmentation.status()


@router.post("/segment", response_model=SegmentResponse)
def segment(payload: SegmentRequest, segmentation: SegmentationServiceDep) -> SegmentResponse:
    """Segment one object from positive/negative clicks and/or a box.

    The image is read from local disk by id; it is never uploaded. The first
    request for an image runs the encoder; later clicks reuse it.
    """
    return segmentation.segment(payload)


@router.post("/polygonize", response_model=PolygonizeResponse)
def polygonize(
    payload: PolygonizeRequest, segmentation: SegmentationServiceDep
) -> PolygonizeResponse:
    """Trace a (hand-refined) mask into the polygon stored on an annotation."""
    return segmentation.polygonize(payload)
