"""Annotation CRUD and YOLO label serialisation."""

from __future__ import annotations

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.errors import NotFoundError, ValidationError
from app.models import Annotation, ClassLabel, Image, Project
from app.schemas.annotation import (
    AnnotationBulkReplace,
    AnnotationCreate,
    AnnotationRead,
    AnnotationUpdate,
    CopyAnnotationsRequest,
)
from app.utils.polygons import (
    clip_polygon,
    polygon_bbox,
    remap_polygon,
    scale_polygon,
)
from app.utils.yolo import PixelBox, pixel_polygon_to_yolo, pixel_to_yolo

logger = logging.getLogger(__name__)


class AnnotationService:
    """Creates, edits and exports bounding boxes for an image."""

    def __init__(self, session: Session) -> None:
        self.session = session

    # --- Queries -------------------------------------------------------
    def list_for_image(self, image_id: int) -> list[Annotation]:
        stmt = (
            select(Annotation)
            .where(Annotation.image_id == image_id)
            .order_by(Annotation.id)
        )
        return list(self.session.scalars(stmt))

    def get_annotation(self, annotation_id: int) -> Annotation:
        annotation = self.session.get(Annotation, annotation_id)
        if annotation is None:
            raise NotFoundError(f"Annotation {annotation_id} was not found")
        return annotation

    # --- Mutations -----------------------------------------------------
    def create(self, image: Image, payload: AnnotationCreate) -> Annotation:
        """Add one box, clipped to the image bounds.

        In a classification project the "box" is the image's label: it always
        covers the whole image and replaces any label the image already had.
        """
        label = self._require_class(image, payload.class_label_id)
        box, polygon = self._geometry(image, payload)
        self._reject_degenerate(box)
        if self._is_classification(image):
            for existing in self.list_for_image(image.id):
                self.session.delete(existing)

        annotation = Annotation(
            image_id=image.id,
            class_label_id=label.id,
            x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2,
            polygon=polygon,
            source=payload.source,
            confidence=payload.confidence,
        )
        self.session.add(annotation)
        image.is_annotated = True
        self.session.flush()
        return annotation

    def update(self, annotation_id: int, payload: AnnotationUpdate) -> Annotation:
        annotation = self.get_annotation(annotation_id)
        image = self.session.get(Image, annotation.image_id)
        assert image is not None

        if payload.class_label_id is not None:
            annotation.class_label_id = self._require_class(image, payload.class_label_id).id

        old_box = (annotation.x1, annotation.y1, annotation.x2, annotation.y2)
        polygon = annotation.polygon
        if payload.polygon is not None:
            polygon = clip_polygon(payload.polygon, image.width, image.height)
            box = PixelBox(*polygon_bbox(polygon))
        else:
            box = PixelBox(
                payload.x1 if payload.x1 is not None else annotation.x1,
                payload.y1 if payload.y1 is not None else annotation.y1,
                payload.x2 if payload.x2 is not None else annotation.x2,
                payload.y2 if payload.y2 is not None else annotation.y2,
            ).clipped(image.width, image.height)
            new_box = (box.x1, box.y1, box.x2, box.y2)
            # Moving or resizing the box carries its outline along with it.
            if polygon and new_box != old_box:
                polygon = clip_polygon(
                    remap_polygon(polygon, old_box, new_box), image.width, image.height
                )
        if self._is_classification(image):
            box, polygon = PixelBox(0.0, 0.0, float(image.width), float(image.height)), None
        self._reject_degenerate(box)

        annotation.x1, annotation.y1 = box.x1, box.y1
        annotation.x2, annotation.y2 = box.x2, box.y2
        annotation.polygon = polygon
        # A human edit promotes a model suggestion to a confirmed annotation.
        annotation.source = "manual"
        self.session.flush()
        return annotation

    def delete(self, annotation_id: int) -> None:
        self.session.delete(self.get_annotation(annotation_id))
        self.session.flush()

    def replace_all(self, image: Image, payload: AnnotationBulkReplace) -> list[Annotation]:
        """Atomically replace every box on an image (used by auto-save).

        The whole set is validated before anything is deleted, so a rejected
        save never destroys the user's existing annotations.
        """
        if self._is_classification(image) and len(payload.annotations) > 1:
            raise ValidationError(
                "A classification project allows one label per image, "
                f"but {len(payload.annotations)} were sent."
            )
        validated: list[
            tuple[ClassLabel, PixelBox, list[list[float]] | None, AnnotationCreate]
        ] = []
        for item in payload.annotations:
            label = self._require_class(image, item.class_label_id)
            box, polygon = self._geometry(image, item)
            self._reject_degenerate(box)
            validated.append((label, box, polygon, item))

        for existing in self.list_for_image(image.id):
            self.session.delete(existing)
        self.session.flush()

        created = [
            Annotation(
                image_id=image.id,
                class_label_id=label.id,
                x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2,
                polygon=polygon,
                source=item.source,
                confidence=item.confidence,
            )
            for label, box, polygon, item in validated
        ]
        self.session.add_all(created)
        if payload.mark_reviewed:
            image.is_annotated = True
        self.session.flush()
        return created

    def copy_from(
        self, target: Image, payload: CopyAnnotationsRequest
    ) -> list[Annotation]:
        """Copy another image's boxes onto this one.

        Intended for sequences of near-identical shots: copy the previous
        image's boxes, nudge them, save. The copies are marked ``source="copy"``
        and the image is left **unreviewed**, because a human still has to
        confirm the boxes actually line up.
        """
        source_image = self._resolve_copy_source(target, payload.from_image_id)
        source_boxes = self.list_for_image(source_image.id)
        if not source_boxes:
            raise ValidationError(
                f"{source_image.filename} has no annotations to copy."
            )

        # Different framing sizes would otherwise place boxes wrongly.
        scale_x = scale_y = 1.0
        if (source_image.width, source_image.height) != (target.width, target.height):
            if not payload.scale_to_fit:
                raise ValidationError(
                    f"{source_image.filename} is {source_image.width}x{source_image.height} "
                    f"but this image is {target.width}x{target.height}. "
                    "Enable scaling to copy anyway."
                )
            scale_x = target.width / source_image.width
            scale_y = target.height / source_image.height

        if payload.replace:
            for existing in self.list_for_image(target.id):
                self.session.delete(existing)
            self.session.flush()

        created: list[Annotation] = []
        for box in source_boxes:
            scaled = PixelBox(
                box.x1 * scale_x, box.y1 * scale_y,
                box.x2 * scale_x, box.y2 * scale_y,
            ).clipped(target.width, target.height)
            if scaled.width < 1.0 or scaled.height < 1.0:
                continue
            polygon = (
                clip_polygon(
                    scale_polygon(box.polygon, scale_x, scale_y), target.width, target.height
                )
                if box.polygon
                else None
            )
            created.append(
                Annotation(
                    image_id=target.id,
                    class_label_id=box.class_label_id,
                    x1=scaled.x1, y1=scaled.y1, x2=scaled.x2, y2=scaled.y2,
                    polygon=polygon,
                    source="copy",
                )
            )

        self.session.add_all(created)
        self.session.flush()
        logger.info(
            "Copied %d boxes from %s to %s",
            len(created), source_image.filename, target.filename,
        )
        return created

    def _resolve_copy_source(self, target: Image, from_image_id: int | None) -> Image:
        """Find the image to copy from, defaulting to the previous one."""
        if from_image_id is not None:
            source_image = self.session.get(Image, from_image_id)
            if source_image is None:
                raise NotFoundError(f"Image {from_image_id} was not found")
            if source_image.project_id != target.project_id:
                raise ValidationError("That image belongs to a different project")
            return source_image

        # Default: the previous image in filename order, matching the P shortcut.
        previous_id = self.session.scalar(
            select(Image.id)
            .where(
                Image.project_id == target.project_id,
                (Image.filename < target.filename)
                | ((Image.filename == target.filename) & (Image.id < target.id)),
            )
            .order_by(Image.filename.desc(), Image.id.desc())
            .limit(1)
        )
        if previous_id is None:
            raise ValidationError(
                "This is the first image, so there is nothing to copy from."
            )
        source_image = self.session.get(Image, previous_id)
        assert source_image is not None
        return source_image

    # --- Serialisation -------------------------------------------------
    def to_read_model(self, annotation: Annotation) -> AnnotationRead:
        """Attach class name/colour so the canvas can render without extra calls."""
        label = self.session.get(ClassLabel, annotation.class_label_id)
        return AnnotationRead(
            id=annotation.id,
            image_id=annotation.image_id,
            class_label_id=annotation.class_label_id,
            class_name=label.name if label else "",
            class_index=label.class_index if label else 0,
            color=label.color if label else "#ff3b30",
            x1=annotation.x1, y1=annotation.y1,
            x2=annotation.x2, y2=annotation.y2,
            source=annotation.source,
            confidence=annotation.confidence,
            polygon=annotation.polygon,
            created_at=annotation.created_at,
        )

    def to_yolo_lines(self, image: Image, label_format: str = "detect") -> list[str]:
        """Render this image's annotations as YOLO label-file lines.

        ``detect`` writes boxes. ``segment`` writes polygons; a plain box becomes
        its four-corner polygon, so one dataset can mix both kinds of annotation.
        """
        lines: list[str] = []
        for annotation in self.list_for_image(image.id):
            label = self.session.get(ClassLabel, annotation.class_label_id)
            if label is None:  # pragma: no cover - cascade makes this unreachable
                continue
            box = PixelBox(annotation.x1, annotation.y1, annotation.x2, annotation.y2)
            if label_format == "segment":
                polygon = annotation.polygon or [
                    [box.x1, box.y1], [box.x2, box.y1], [box.x2, box.y2], [box.x1, box.y2],
                ]
                yolo = pixel_polygon_to_yolo(
                    polygon, label.class_index, image.width, image.height
                )
            else:
                yolo = pixel_to_yolo(box, label.class_index, image.width, image.height)
            lines.append(yolo.to_line())
        return lines

    # --- Helpers -------------------------------------------------------
    def _is_classification(self, image: Image) -> bool:
        project = self.session.get(Project, image.project_id)
        return project is not None and project.task == "classify"

    def _geometry(
        self, image: Image, item: AnnotationCreate
    ) -> tuple[PixelBox, list[list[float]] | None]:
        """Clip to the image. A polygon, when present, defines the box.

        Classification labels ignore whatever geometry was sent and always
        cover the whole image.
        """
        if self._is_classification(image):
            return PixelBox(0.0, 0.0, float(image.width), float(image.height)), None
        if item.polygon:
            polygon = clip_polygon(item.polygon, image.width, image.height)
            return PixelBox(*polygon_bbox(polygon)), polygon
        box = PixelBox(item.x1, item.y1, item.x2, item.y2).clipped(image.width, image.height)
        return box, None

    def _require_class(self, image: Image, class_label_id: int) -> ClassLabel:
        label = self.session.get(ClassLabel, class_label_id)
        if label is None:
            raise NotFoundError(f"Class {class_label_id} was not found")
        if label.project_id != image.project_id:
            raise ValidationError("The selected class belongs to a different project")
        return label

    @staticmethod
    def _reject_degenerate(box: PixelBox) -> None:
        if box.width < 1.0 or box.height < 1.0:
            raise ValidationError(
                "Invalid annotation coordinates: the box has zero width or height"
            )
