"""Model evaluation and difficult-example mining.

Evaluation reuses Ultralytics' own validator, so the reported precision,
recall and mAP are the real metrics — never synthesised. Plots (confusion
matrix, PR curve, training curves) are written next to the run's weights.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import InferenceError, NotFoundError, ValidationError
from app.models import TrainingRun, TrainingStatus
from app.schemas.inference import DifficultExample, DifficultExamplesResponse
from app.schemas.training import EvaluationRequest, EvaluationResult
from app.services.inference_service import load_model, parse_predictions
from app.services.training_service import TrainingService
from app.utils.device import resolve_device, ultralytics_device
from app.utils.yolo import parse_label_file

logger = logging.getLogger(__name__)

#: Plot files Ultralytics produces that we surface in the UI.
ARTIFACT_FILES = {
    "confusion_matrix": "confusion_matrix.png",
    "confusion_matrix_normalized": "confusion_matrix_normalized.png",
    "pr_curve": "BoxPR_curve.png",
    "mask_pr_curve": "MaskPR_curve.png",
    "f1_curve": "BoxF1_curve.png",
    "p_curve": "BoxP_curve.png",
    "r_curve": "BoxR_curve.png",
    "results": "results.png",
    "labels": "labels.jpg",
}
#: Older Ultralytics releases drop the "Box" prefix from curve filenames.
ARTIFACT_FALLBACKS = {
    "pr_curve": "PR_curve.png",
    "f1_curve": "F1_curve.png",
    "p_curve": "P_curve.png",
    "r_curve": "R_curve.png",
}


class EvaluationService:
    """Validates trained runs and surfaces the images worth re-checking."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()
        self.training = TrainingService(session)

    # --- Evaluation ----------------------------------------------------
    def evaluate(self, run_id: str, payload: EvaluationRequest) -> EvaluationResult:
        """Run the Ultralytics validator on a split and persist the metrics."""
        run = self.training.get_run(run_id)
        if run.status == TrainingStatus.RUNNING:
            raise ValidationError(
                "This run is still training. Wait for it to finish before evaluating."
            )

        weights = self.training.weights_for(run, "best")
        data_yaml = self._data_yaml(run)
        task = (run.config or {}).get("task", "detect")
        if task == "classify":
            self._require_class_split(data_yaml.parent, payload.split)
            data_source = str(data_yaml.parent)
        else:
            self._require_split(data_yaml, payload.split)
            data_source = str(data_yaml)

        model = load_model(weights)
        device = resolve_device(payload.device)
        output_dir = Path(run.output_dir) / f"eval_{payload.split}"

        try:
            metrics = model.val(
                data=data_source,
                split=payload.split,
                imgsz=payload.imgsz or run.imgsz,
                device=ultralytics_device(device),
                project=str(output_dir.parent),
                name=output_dir.name,
                exist_ok=True,
                plots=True,
                verbose=False,
            )
        except Exception as exc:
            logger.exception("Evaluation failed for run %s", run_id)
            raise InferenceError(
                f"Evaluation failed for run {run_id}. Check the training logs.",
                detail=str(exc),
            ) from exc

        if task == "classify":
            result = EvaluationResult(
                run_id=run_id,
                split=payload.split,
                task=task,
                top1=self._number(getattr(metrics, "top1", None)),
                top5=self._number(getattr(metrics, "top5", None)),
                artifacts=self._collect_artifacts(output_dir, Path(run.output_dir)),
            )
        else:
            result = EvaluationResult(
                run_id=run_id,
                split=payload.split,
                task=task,
                precision=self._scalar(metrics, "mp"),
                recall=self._scalar(metrics, "mr"),
                map50=self._scalar(metrics, "map50"),
                map50_95=self._scalar(metrics, "map"),
                mask_map50=self._scalar(metrics, "map50", group="seg") if task == "segment" else None,
                mask_map50_95=self._scalar(metrics, "map", group="seg") if task == "segment" else None,
                per_class=self._per_class(metrics, model),
                artifacts=self._collect_artifacts(output_dir, Path(run.output_dir)),
            )

        run.metrics = {
            **(run.metrics or {}),
            payload.split: result.model_dump(exclude={"artifacts", "per_class"}),
        }
        self.session.flush()
        (output_dir / "evaluation.json").write_text(
            json.dumps(result.model_dump(), indent=2), encoding="utf-8"
        )
        logger.info(
            "Evaluated run %s on %s: mAP50=%s top1=%s",
            run_id, payload.split, result.map50, result.top1,
        )
        return result

    # --- Difficult examples --------------------------------------------
    def difficult_examples(
        self,
        run_id: str,
        *,
        split: str = "val",
        confidence_threshold: float = 0.25,
        low_confidence: float = 0.5,
        limit: int = 50,
        device: str = "auto",
    ) -> DifficultExamplesResponse:
        """Compare predictions against ground-truth labels on a split.

        Reports false positives (predicted where nothing is labelled), false
        negatives (labelled but not found), low-confidence hits, and images with
        more detections than labels. These are the images worth adding to, or
        re-checking in, the dataset.
        """
        run = self.training.get_run(run_id)
        weights = self.training.weights_for(run, "best")
        data_yaml = self._data_yaml(run)
        root = data_yaml.parent
        if (run.config or {}).get("task") == "classify":
            return self._difficult_classification(
                run_id, weights, root, split=split,
                low_confidence=low_confidence, limit=limit, device=device,
            )

        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.is_dir():
            raise NotFoundError(f"The dataset has no '{split}' split")

        model = load_model(weights)
        class_names = {
            int(k): str(v) for k, v in (getattr(model, "names", {}) or {}).items()
        }
        resolved_device = resolve_device(device)

        examples: list[DifficultExample] = []
        scanned = 0

        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or len(examples) >= limit:
                continue
            scanned += 1

            label_path = label_dir / f"{image_path.stem}.txt"
            truth_count = 0
            if label_path.is_file():
                truth_count = sum(
                    1 for _, box, error in parse_label_file(
                        label_path.read_text(encoding="utf-8")
                    ) if box is not None and error is None
                )

            try:
                prediction = model.predict(
                    source=str(image_path), conf=confidence_threshold,
                    device=ultralytics_device(resolved_device), verbose=False,
                )[0]
            except Exception as exc:
                logger.warning("Prediction failed for %s: %s", image_path.name, exc)
                continue

            detections = parse_predictions(prediction, class_names)
            confidences = [d.confidence for d in detections]
            max_conf = max(confidences) if confidences else None

            category, detail = self._classify(
                truth_count, len(detections), max_conf, low_confidence
            )
            if category is None:
                continue

            examples.append(
                DifficultExample(
                    image_path=str(image_path), filename=image_path.name,
                    category=category, detail=detail,
                    ground_truth_count=truth_count, detection_count=len(detections),
                    max_confidence=max_conf,
                )
            )

        order = {"false_negative": 0, "false_positive": 1, "low_confidence": 2, "multi_detection": 3}
        examples.sort(key=lambda e: (order.get(e.category, 9), e.max_confidence or 0.0))
        return DifficultExamplesResponse(
            run_id=run_id, split=split, scanned=scanned, examples=examples
        )

    def _difficult_classification(
        self, run_id: str, weights: Path, root: Path, *,
        split: str, low_confidence: float, limit: int, device: str,
    ) -> DifficultExamplesResponse:
        """Misclassified and low-confidence images of a classification split.

        The ground truth is the class folder each image sits in.
        """
        split_dir = root / split
        if not split_dir.is_dir():
            raise NotFoundError(f"The dataset has no '{split}' split")

        model = load_model(weights)
        class_names = {
            int(k): str(v) for k, v in (getattr(model, "names", {}) or {}).items()
        }
        resolved_device = resolve_device(device)
        examples: list[DifficultExample] = []
        scanned = 0

        for image_path in sorted(split_dir.rglob("*")):
            if not image_path.is_file() or len(examples) >= limit:
                continue
            truth = image_path.parent.name
            scanned += 1
            try:
                prediction = model.predict(
                    source=str(image_path),
                    device=ultralytics_device(resolved_device), verbose=False,
                )[0]
            except Exception as exc:
                logger.warning("Prediction failed for %s: %s", image_path.name, exc)
                continue

            detections = parse_predictions(prediction, class_names)
            if not detections:
                continue
            best = detections[0]
            if best.class_name != truth:
                category = "misclassified"
                detail = f"Labelled {truth}, predicted {best.class_name} ({best.confidence:.2f})"
            elif best.confidence < low_confidence:
                category = "low_confidence"
                detail = f"Correct ({truth}) but only {best.confidence:.2f} confident"
            else:
                continue

            examples.append(
                DifficultExample(
                    image_path=str(image_path), filename=image_path.name,
                    category=category, detail=detail,
                    ground_truth_count=1, detection_count=1,
                    max_confidence=best.confidence,
                )
            )

        order = {"misclassified": 0, "low_confidence": 1}
        examples.sort(key=lambda e: (order.get(e.category, 9), e.max_confidence or 0.0))
        return DifficultExamplesResponse(
            run_id=run_id, split=split, scanned=scanned, examples=examples
        )

    @staticmethod
    def _classify(
        truth_count: int, detection_count: int, max_conf: float | None, low_confidence: float
    ) -> tuple[str | None, str]:
        """Bucket one image into a difficulty category, or None if it is fine."""
        if truth_count > 0 and detection_count == 0:
            return "false_negative", f"{truth_count} labelled object(s) were not detected"
        if truth_count == 0 and detection_count > 0:
            return "false_positive", f"{detection_count} detection(s) on an unlabelled image"
        if max_conf is not None and max_conf < low_confidence:
            return "low_confidence", f"Best detection is only {max_conf:.2f} confident"
        if detection_count > truth_count > 0:
            return (
                "multi_detection",
                f"{detection_count} detections against {truth_count} labelled object(s)",
            )
        return None, ""

    # --- Helpers -------------------------------------------------------
    def _data_yaml(self, run: TrainingRun) -> Path:
        path_str = (run.config or {}).get("data_yaml")
        if not path_str:
            raise NotFoundError(f"Run {run.run_id} has no associated dataset")
        path = Path(path_str)
        if not path.is_file():
            raise NotFoundError(
                f"The dataset for run {run.run_id} is missing: {path}. Re-generate it."
            )
        return path

    @staticmethod
    def _require_split(data_yaml: Path, split: str) -> None:
        """Fail early with a clear message when the split has no images."""
        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        relative = config.get(split)
        if not relative:
            raise ValidationError(f"The dataset does not define a '{split}' split")
        directory = data_yaml.parent / relative
        if not directory.is_dir() or not any(directory.iterdir()):
            raise ValidationError(
                f"The '{split}' split is empty. Re-generate the dataset with a "
                f"non-zero {split} ratio."
            )

    @staticmethod
    def _require_class_split(root: Path, split: str) -> None:
        """A classification split is ``<root>/<split>/<class>/`` with images."""
        directory = root / split
        if not directory.is_dir() or not any(p.is_file() for p in directory.rglob("*")):
            raise ValidationError(
                f"The '{split}' split is empty. Re-generate the dataset with a "
                f"non-zero {split} ratio."
            )

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            return round(float(value), 4) if value is not None else None
        except (TypeError, ValueError):
            return None

    @classmethod
    def _scalar(cls, metrics: Any, attribute: str, *, group: str = "box") -> float | None:
        """A headline metric from the box (or ``seg``) metrics group."""
        return cls._number(getattr(getattr(metrics, group, None), attribute, None))

    @staticmethod
    def _per_class(metrics: Any, model: Any) -> list[dict]:
        """Per-class precision/recall/mAP, when the validator provides them."""
        box = getattr(metrics, "box", None)
        if box is None:
            return []

        names = getattr(model, "names", {}) or {}
        rows: list[dict] = []
        try:
            # ap_class_index is a numpy array, so compare its length explicitly
            # rather than relying on truthiness.
            class_indices = getattr(box, "ap_class_index", None)
            if class_indices is None:
                return []

            for position, class_index in enumerate(list(class_indices)):
                # box.ap is 2-D (classes x IoU thresholds); the per-class
                # mAP50-95 is the mean across that row.
                ap_row = box.ap[position]
                map50_95 = float(sum(ap_row) / len(ap_row)) if hasattr(ap_row, "__len__") else float(ap_row)
                rows.append(
                    {
                        "class_id": int(class_index),
                        "class_name": str(names.get(int(class_index), class_index)),
                        "precision": round(float(box.p[position]), 4),
                        "recall": round(float(box.r[position]), 4),
                        "map50": round(float(box.ap50[position]), 4),
                        "map50_95": round(map50_95, 4),
                    }
                )
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            logger.debug("Per-class metrics unavailable for this run: %s", exc)
        return rows

    @staticmethod
    def _collect_artifacts(eval_dir: Path, run_dir: Path) -> dict[str, str]:
        """Locate the generated plots, preferring the evaluation directory."""
        artifacts: dict[str, str] = {}
        for key, filename in ARTIFACT_FILES.items():
            candidates = [eval_dir / filename, run_dir / filename]
            fallback = ARTIFACT_FALLBACKS.get(key)
            if fallback:
                candidates.extend([eval_dir / fallback, run_dir / fallback])
            for candidate in candidates:
                if candidate.is_file():
                    artifacts[key] = str(candidate)
                    break
        return artifacts
