"""Local model inference: single image, batch folder and active learning.

Models are loaded lazily and cached per weights file, so repeated predictions
do not re-read a checkpoint from disk. Nothing is uploaded: images are read
from the local filesystem and annotated copies are written back to
``data/predictions/<project>/<run_id>/``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import InferenceError, NotFoundError, ValidationError
from app.models import Annotation, ClassLabel, Image, InferenceRun, Project
from app.schemas.annotation import (
    AutoAnnotateRequest,
    AutoAnnotateResult,
    BatchAutoAnnotateRequest,
)
from app.schemas.inference import (
    ActiveLearningRequest,
    ActiveLearningResponse,
    CandidateImage,
    ClassScore,
    Detection,
    DetectionBox,
    ImageResult,
    InferenceRequest,
    InferenceResponse,
)
from app.services.annotation_service import AnnotationService
from app.services.image_service import ImageService
from app.services.training_service import TrainingService
from app.utils.device import resolve_device, ultralytics_device
from app.utils.imaging import draw_boxes, probe_image
from app.utils.paths import iter_image_files, resolve_user_directory, resolve_user_file
from app.utils.polygons import clip_polygon, polygon_bbox
from app.utils.yolo import PixelBox

logger = logging.getLogger(__name__)

#: Cache of loaded YOLO models keyed by weights path, shared process-wide.
_MODEL_CACHE: dict[str, Any] = {}


def load_model(weights_path: Path) -> Any:
    """Load (and memoise) a YOLO model from a local checkpoint."""
    key = str(weights_path.resolve())
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    # Check the file first: a missing checkpoint is the common case and must
    # not cost a multi-second import to report.
    if not weights_path.is_file():
        raise NotFoundError(f"Model weights not found: {weights_path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise InferenceError(
            "Ultralytics is not installed. Run 'pip install -r backend/requirements.txt'.",
            detail=str(exc),
        ) from exc

    try:
        model = YOLO(str(weights_path))
    except Exception as exc:
        raise InferenceError(
            f"The model could not be loaded: {weights_path.name}", detail=str(exc)
        ) from exc

    _MODEL_CACHE[key] = model
    logger.info("Loaded model %s", weights_path.name)
    return model


def clear_model_cache() -> None:
    """Drop cached models (used by tests and after deleting a run)."""
    _MODEL_CACHE.clear()


def parse_predictions(result: Any, class_names: dict[int, str]) -> list[Detection]:
    """Convert one Ultralytics result into typed detections.

    - Detection models give boxes.
    - Segmentation models give boxes plus one mask outline per box.
    - Classification models give class probabilities; the top class becomes a
      single detection covering the whole image, so every consumer (drawing,
      auto-labelling, active learning) handles all three tasks the same way.
    """
    probs = getattr(result, "probs", None)
    if probs is not None and getattr(result, "boxes", None) is None:
        top = top_classes(result, class_names, limit=1)
        if not top:
            return []
        height, width = (int(v) for v in result.orig_shape[:2])
        best = top[0]
        return [
            Detection(
                class_id=best.class_id, class_name=best.class_name,
                confidence=best.confidence,
                bbox=DetectionBox(x1=0.0, y1=0.0, x2=float(width), y2=float(height)),
            )
        ]

    detections: list[Detection] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return detections

    outlines: list[Any] = []
    masks = getattr(result, "masks", None)
    if masks is not None:
        outlines = list(getattr(masks, "xy", None) or [])

    for index, box in enumerate(boxes):
        class_id = int(box.cls[0])
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        polygon = None
        if index < len(outlines) and len(outlines[index]) >= 3:
            polygon = [[round(float(x), 2), round(float(y), 2)] for x, y in outlines[index]]
        detections.append(
            Detection(
                class_id=class_id,
                class_name=class_names.get(class_id, str(class_id)),
                confidence=round(float(box.conf[0]), 4),
                bbox=DetectionBox(x1=round(x1, 2), y1=round(y1, 2),
                                  x2=round(x2, 2), y2=round(y2, 2)),
                polygon=polygon,
            )
        )
    return detections


def top_classes(result: Any, class_names: dict[int, str], *, limit: int = 5) -> list[ClassScore]:
    """The most likely classes of a classification result, best first."""
    probs = getattr(result, "probs", None)
    if probs is None:
        return []
    data = probs.data
    values = data.tolist() if hasattr(data, "tolist") else list(data)
    ranked = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[:limit]
    return [
        ClassScore(
            class_id=i, class_name=class_names.get(i, str(i)),
            confidence=round(float(values[i]), 4),
        )
        for i in ranked
    ]


class InferenceService:
    """Runs trained models over local images and stores results locally."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()
        self.training = TrainingService(session)
        self.images = ImageService(session)

    # --- Prediction ----------------------------------------------------
    def predict(self, project: Project, payload: InferenceRequest) -> InferenceResponse:
        """Run inference over one image, a folder, or a project image."""
        weights = self._resolve_weights(project, payload.run_id, payload.weights_kind)
        sources, mode, source_label = self._resolve_sources(project, payload)
        if not sources:
            raise ValidationError("No images found for the selected source")

        run_id = f"pred_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # noqa: DTZ005 - local time is what the user sees
        output_dir = self.settings.predictions_dir / project.slug / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        model = load_model(weights)
        class_names = self._class_names(model)
        device = resolve_device(payload.device)

        results: list[ImageResult] = []
        detection_total = 0

        for path in sources[: payload.max_images]:
            try:
                width, height = probe_image(path)
                prediction = model.predict(
                    source=str(path),
                    conf=payload.confidence_threshold,
                    iou=payload.iou_threshold,
                    device=ultralytics_device(device),
                    verbose=False,
                )[0]
                detections = parse_predictions(prediction, class_names)
                ranking = top_classes(prediction, class_names)
                detection_total += len(detections)

                annotated_path: str | None = None
                if payload.save_annotated:
                    destination = output_dir / "annotated" / f"{path.stem}.jpg"
                    draw_boxes(
                        path,
                        destination,
                        [
                            {
                                "x1": d.bbox.x1, "y1": d.bbox.y1,
                                "x2": d.bbox.x2, "y2": d.bbox.y2,
                                "label": d.class_name, "confidence": d.confidence,
                                "polygon": d.polygon,
                            }
                            for d in detections
                        ],
                    )
                    annotated_path = str(destination)

                results.append(
                    ImageResult(
                        image=path.name, image_path=str(path),
                        width=width, height=height,
                        detections=detections, top_classes=ranking,
                        annotated_path=annotated_path,
                    )
                )
            except Exception as exc:
                logger.warning("Inference failed for %s: %s", path.name, exc)
                results.append(
                    ImageResult(
                        image=path.name, image_path=str(path), width=0, height=0,
                        error=f"Inference failed: {exc}",
                    )
                )

        results_json = [result.model_dump() for result in results]
        (output_dir / "results.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "project": project.name,
                    "weights": str(weights),
                    "confidence_threshold": payload.confidence_threshold,
                    "iou_threshold": payload.iou_threshold,
                    "device": device,
                    "results": results_json,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        run = InferenceRun(
            project_id=project.id, run_id=run_id, mode=mode,
            weights_path=str(weights), source_path=source_label,
            output_dir=str(output_dir),
            confidence_threshold=payload.confidence_threshold,
            iou_threshold=payload.iou_threshold,
            image_count=len(results), detection_count=detection_total,
            results=results_json,
        )
        self.session.add(run)
        self.session.flush()

        logger.info(
            "Inference run %s: %d images, %d detections", run_id, len(results), detection_total
        )
        return InferenceResponse(
            run_id=run_id, output_dir=str(output_dir),
            image_count=len(results), detection_count=detection_total, results=results,
        )

    # --- Model-assisted labelling --------------------------------------
    def auto_annotate(
        self, project: Project, image: Image, payload: AutoAnnotateRequest
    ) -> AutoAnnotateResult:
        """Pre-label one image with a trained model, for a human to confirm.

        Boxes are written with ``source="model"`` and the image is deliberately
        left **unreviewed**: these are suggestions, and only a human pressing
        Save promotes them to confirmed annotations.
        """
        weights = self._resolve_weights(project, payload.run_id, "best")
        model = load_model(weights)
        device = resolve_device(payload.device)

        path = self.images.image_path(image)
        try:
            prediction = model.predict(
                source=str(path),
                conf=payload.confidence_threshold,
                iou=payload.iou_threshold,
                device=ultralytics_device(device),
                verbose=False,
            )[0]
        except Exception as exc:
            raise InferenceError(
                f"Auto-labelling failed for {image.filename}", detail=str(exc)
            ) from exc

        detections = parse_predictions(prediction, self._class_names(model))
        class_map = self._project_class_map(project)
        if project.task == "classify":
            # Classification always returns a class; keep only confident ones.
            detections = [
                d for d in detections if d.confidence >= payload.confidence_threshold
            ]

        result = AutoAnnotateResult(image_id=image.id, images_processed=1)

        if payload.replace:
            # Only discard previous *suggestions*; never silently destroy boxes
            # a human drew or confirmed.
            for existing in self.session.scalars(
                select(Annotation).where(
                    Annotation.image_id == image.id, Annotation.source == "model"
                )
            ):
                self.session.delete(existing)
            self.session.flush()

        created: list[Annotation] = []
        unmapped: set[str] = set()

        if project.task == "classify" and self.session.scalar(
            select(Annotation.id).where(Annotation.image_id == image.id).limit(1)
        ):
            # The image already has a (human) label; one per image is the rule.
            detections = []

        for detection in detections:
            label = class_map.get(detection.class_name.lower())
            if label is None:
                # The model knows a class this project has not defined.
                unmapped.add(detection.class_name)
                continue

            box = PixelBox(
                detection.bbox.x1, detection.bbox.y1,
                detection.bbox.x2, detection.bbox.y2,
            ).clipped(image.width, image.height)
            polygon = None
            if project.task == "classify":
                box = PixelBox(0.0, 0.0, float(image.width), float(image.height))
            elif project.task == "segment" and detection.polygon:
                polygon = clip_polygon(detection.polygon, image.width, image.height)
                box = PixelBox(*polygon_bbox(polygon))
            if box.width < 1.0 or box.height < 1.0:
                continue

            created.append(
                Annotation(
                    image_id=image.id,
                    class_label_id=label.id,
                    x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2,
                    polygon=polygon,
                    source="model",
                    confidence=detection.confidence,
                )
            )

        self.session.add_all(created)
        self.session.flush()

        result.annotations_created = len(created)
        result.images_with_suggestions = 1 if created else 0
        result.skipped_unmapped_classes = sorted(unmapped)

        annotations = AnnotationService(self.session)
        result.annotations = [annotations.to_read_model(a) for a in created]

        logger.info(
            "Auto-labelled %s: %d suggestions", image.filename, len(created)
        )
        return result

    def batch_auto_annotate(
        self, project: Project, payload: BatchAutoAnnotateRequest
    ) -> AutoAnnotateResult:
        """Pre-label many images in one pass, reusing a single loaded model."""
        filters = [Image.project_id == project.id]
        if payload.only_unannotated:
            # Never overwrite images a human has already reviewed.
            filters.append(Image.is_annotated.is_(False))

        images = list(
            self.session.scalars(
                select(Image)
                .where(*filters)
                .order_by(Image.filename, Image.id)
                .limit(payload.max_images)
            )
        )
        if not images:
            raise ValidationError(
                "No images to label. Every image has already been reviewed."
            )

        # Fail fast if there is no model, before looping over hundreds of files.
        self._resolve_weights(project, payload.run_id, "best")

        total = AutoAnnotateResult()
        unmapped: set[str] = set()

        for image in images:
            try:
                one = self.auto_annotate(project, image, payload)
            except (InferenceError, NotFoundError) as exc:
                total.errors.append(f"{image.filename}: {exc.message}")
                continue
            total.images_processed += 1
            total.images_with_suggestions += one.images_with_suggestions
            total.annotations_created += one.annotations_created
            unmapped.update(one.skipped_unmapped_classes)

        total.skipped_unmapped_classes = sorted(unmapped)
        logger.info(
            "Batch auto-label for %s: %d images, %d suggestions",
            project.slug, total.images_processed, total.annotations_created,
        )
        return total

    @staticmethod
    def _project_class_map(project: Project) -> dict[str, ClassLabel]:
        """Map lowercased class names to this project's classes.

        Matching is by **name**, not index: a model trained on another project
        may number its classes differently.
        """
        return {label.name.lower(): label for label in project.classes}

    # --- Active learning ----------------------------------------------
    def active_learning(
        self, project: Project, payload: ActiveLearningRequest
    ) -> ActiveLearningResponse:
        """Find images the current model is unsure about.

        Three signals mark an image as worth a human look: no detection at all,
        a best detection below the low-confidence threshold, or an unusually
        high number of detections (often duplicated or spurious boxes).
        """
        weights = self._resolve_weights(project, payload.run_id, "best")
        if payload.directory:
            directory = resolve_user_directory(payload.directory)
            sources = iter_image_files(directory)
        else:
            # Default source: the project's own not-yet-annotated images.
            sources = [
                Path(image.file_path)
                for image in self.session.scalars(
                    select(Image).where(
                        Image.project_id == project.id,
                        Image.is_annotated.is_(False),
                    )
                )
            ]
        sources = [path for path in sources if path.is_file()][: payload.max_images]
        if not sources:
            raise ValidationError("No candidate images found to score")

        model = load_model(weights)
        class_names = self._class_names(model)
        device = resolve_device(payload.device)
        run_id = f"al_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # noqa: DTZ005 - local time is what the user sees

        candidates: list[CandidateImage] = []
        for path in sources:
            try:
                prediction = model.predict(
                    source=str(path), conf=payload.min_confidence,
                    device=ultralytics_device(device), verbose=False,
                )[0]
            except Exception as exc:
                logger.warning("Active-learning scoring failed for %s: %s", path.name, exc)
                continue

            detections = parse_predictions(prediction, class_names)
            confidences = [d.confidence for d in detections]
            reason: str | None = None

            if not detections:
                reason = "No objects detected - the model may be missing this case"
            elif max(confidences) < payload.low_confidence_threshold:
                reason = (
                    f"Highest confidence is only {max(confidences):.2f} "
                    f"(below {payload.low_confidence_threshold:.2f})"
                )
            elif len(detections) > 3:
                reason = f"{len(detections)} detections - possible duplicate or spurious boxes"

            if reason:
                candidates.append(
                    CandidateImage(
                        image_path=str(path), filename=path.name, reason=reason,
                        max_confidence=max(confidences) if confidences else None,
                        min_confidence=min(confidences) if confidences else None,
                        detection_count=len(detections),
                    )
                )

        imported = 0
        if payload.import_candidates:
            for candidate in candidates:
                try:
                    image = self.images.register_file(project, Path(candidate.image_path))
                except Exception as exc:
                    logger.warning("Could not import %s: %s", candidate.filename, exc)
                    continue
                if image is not None:
                    candidate.imported_image_id = image.id
                    imported += 1

        candidates.sort(key=lambda c: (c.max_confidence is None, c.max_confidence or 0.0))
        logger.info(
            "Active learning %s: scanned %d, %d candidates", run_id, len(sources), len(candidates)
        )
        return ActiveLearningResponse(
            run_id=run_id, scanned=len(sources), candidates=candidates, imported=imported
        )

    # --- Runs ----------------------------------------------------------
    def list_runs(self, project_id: int) -> list[InferenceRun]:
        stmt = (
            select(InferenceRun)
            .where(InferenceRun.project_id == project_id)
            .order_by(InferenceRun.created_at.desc())
        )
        return list(self.session.scalars(stmt))

    def get_run(self, run_id: str) -> InferenceRun:
        run = self.session.scalar(select(InferenceRun).where(InferenceRun.run_id == run_id))
        if run is None:
            raise NotFoundError(f"Inference run {run_id} was not found")
        return run

    # --- Helpers -------------------------------------------------------
    def _resolve_weights(self, project: Project, run_id: str | None, kind: str) -> Path:
        """Weights of the named run, or the newest run that produced any."""
        if run_id:
            run = self.training.get_run(run_id)
            if run.project_id != project.id:
                raise ValidationError("The selected model belongs to a different project")
            return self.training.weights_for(run, kind)

        models = self.training.list_models(project.id)
        best = next((m for m in models if m.weights_kind == "best"), None) or next(
            iter(models), None
        )
        if best is None:
            raise NotFoundError(
                "No trained model is available for this project. Train a model first."
            )
        return Path(best.weights_path)

    def _resolve_sources(
        self, project: Project, payload: InferenceRequest
    ) -> tuple[list[Path], str, str]:
        """Resolve the request into a concrete list of local image paths."""
        provided = [payload.image_id, payload.image_path, payload.directory]
        if sum(value is not None for value in provided) != 1:
            raise ValidationError(
                "Provide exactly one source: image_id, image_path or directory"
            )

        if payload.image_id is not None:
            image = self.images.get_image(payload.image_id)
            if image.project_id != project.id:
                raise ValidationError("The selected image belongs to a different project")
            path = self.images.image_path(image)
            return [path], "single", str(path)

        if payload.image_path is not None:
            path = resolve_user_file(payload.image_path)
            return [path], "single", str(path)

        directory = resolve_user_directory(payload.directory or "")
        return iter_image_files(directory, recursive=payload.recursive), "batch", str(directory)

    @staticmethod
    def _class_names(model: Any) -> dict[int, str]:
        """Class-id to name map taken from the checkpoint itself."""
        names = getattr(model, "names", None) or {}
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        return {index: str(name) for index, name in enumerate(names)}
