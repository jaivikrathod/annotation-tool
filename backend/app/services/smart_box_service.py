"""Click-to-box: the bounding box of the object under a click.

Backs ``POST /api/images/{id}/smart-box``, which predates Smart Select and
returns only a rectangle. It runs on the same segmentation engine as Smart
Select (``app.services.segmentation``), so it shares the loaded model, the
cached image encoding and the inference lock.

**What to expect.** One click often selects a *part* of an object — clicking the
middle of a test kit may return just its result window. Adding a second click at
the other end usually captures the whole object. The result is always a
*suggestion* the user can adjust with the normal resize handles.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.errors import ValidationError
from app.models import Image
from app.schemas.annotation import SmartBoxRequest, SmartBoxResponse
from app.schemas.segmentation import MaskCandidateRead, PromptPoint, SegmentRequest
from app.services.segmentation_service import run_segmentation

logger = logging.getLogger(__name__)


class SmartBoxService:
    """Turns clicks into a candidate bounding box."""

    def smart_box(
        self, image: Image, image_path: Path, payload: SmartBoxRequest
    ) -> SmartBoxResponse:
        """Return the bounding box of the object under the given click(s)."""
        if not any(point.positive for point in payload.points):
            raise ValidationError(
                "At least one positive click is needed to say which object you mean."
            )

        response = run_segmentation(
            image,
            image_path,
            SegmentRequest(
                image_id=image.id,
                points=[
                    PromptPoint(x=point.x, y=point.y, positive=point.positive)
                    for point in payload.points
                ],
                model=payload.model,
            ),
        )
        best = self.pick_largest(response.candidates)
        x1, y1, x2, y2 = best.bbox
        if x2 - x1 < 2 or y2 - y1 < 2:
            raise ValidationError(
                "The detected region is too small to be a useful box. "
                "Try clicking elsewhere on the object."
            )

        return SmartBoxResponse(
            x1=round(x1, 2), y1=round(y1, 2), x2=round(x2, 2), y2=round(y2, 2),
            confidence=best.score,
            elapsed_seconds=round(response.elapsed_seconds, 2),
        )

    @staticmethod
    def pick_largest(candidates: list[MaskCandidateRead]) -> MaskCandidateRead:
        """The largest candidate is the whole object rather than a detail of it."""
        return max(candidates, key=lambda candidate: candidate.area)
