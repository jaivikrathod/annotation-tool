"""YOLO dataset generation, validation, preview, import and export.

A generated dataset is an **immutable snapshot**: each generation creates a new
version directory. Older datasets stay on disk so any past training run can be
reproduced or audited.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import NotFoundError, ValidationError
from app.models import Annotation, ClassLabel, Dataset, Image, Project
from app.schemas.dataset import (
    DatasetGenerateRequest,
    SplitConfig,
    DatasetStats,
    PreviewBox,
    PreviewSample,
    ValidationIssue,
    ValidationReport,
    YoloImportRequest,
    YoloImportResult,
)
from app.services.annotation_service import AnnotationService
from app.services.image_service import ImageService
from app.tasks import label_format_for
from app.utils.attributes import missing_required
from app.utils.imaging import is_readable_image
from app.utils.paths import iter_image_files, resolve_user_directory, unique_path
from app.utils.polygons import clip_polygon, polygon_bbox
from app.utils.yolo import parse_label_file, yolo_polygon_to_pixel, yolo_to_pixel

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


class DatasetService:
    """Turns reviewed annotations into a training-ready YOLO dataset."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()
        self.annotations = AnnotationService(session)
        self.images = ImageService(session)

    # --- Stats ---------------------------------------------------------
    def stats(self, project: Project) -> DatasetStats:
        """Counters shown on the Dataset page."""
        total = self.session.scalar(
            select(func.count(Image.id)).where(Image.project_id == project.id)
        ) or 0
        annotated = self.session.scalar(
            select(func.count(Image.id)).where(
                Image.project_id == project.id, Image.is_annotated.is_(True)
            )
        ) or 0
        rows = self.session.execute(
            select(ClassLabel.name, func.count(Annotation.id))
            .join(Annotation, Annotation.class_label_id == ClassLabel.id)
            .join(Image, Annotation.image_id == Image.id)
            .where(Image.project_id == project.id)
            .group_by(ClassLabel.name)
        )
        # `rows` is a SQLAlchemy Result, not a sequence of pairs, so it has
        # to be iterated explicitly rather than passed to dict().
        per_class = {name: count for name, count in rows}  # noqa: C416

        return DatasetStats(
            total_images=total,
            annotated_images=annotated,
            unannotated_images=total - annotated,
            total_annotations=sum(per_class.values()),
            class_count=len(project.classes),
            per_class_counts=per_class,
        )

    # --- Validation ----------------------------------------------------
    def validate_project(self, project: Project) -> ValidationReport:
        """Check the project's annotations *before* a dataset is generated."""
        report = ValidationReport()
        classes = list(project.classes)
        report.class_count = len(classes)

        if not classes:
            report.issues.append(
                ValidationIssue(
                    level="error", code="no_classes",
                    message="The project has no classes. Add at least one class before training.",
                )
            )

        images = list(
            self.session.scalars(select(Image).where(Image.project_id == project.id))
        )
        report.image_count = len(images)
        if not images:
            report.issues.append(
                ValidationIssue(
                    level="error", code="no_images",
                    message="No images have been imported into this project.",
                )
            )

        seen_hashes: dict[str, str] = {}
        annotated_with_boxes = 0
        classify = project.task == "classify"
        schema = project.attribute_schema or []

        for image in images:
            path = Path(image.file_path)
            if not path.is_file():
                report.issues.append(
                    ValidationIssue(
                        level="error", code="missing_image",
                        message=f"Image file is missing from disk: {path}",
                        image=image.filename,
                    )
                )
                continue

            if image.content_hash:
                duplicate_of = seen_hashes.get(image.content_hash)
                if duplicate_of:
                    report.issues.append(
                        ValidationIssue(
                            level="warning", code="duplicate_image",
                            message=f"{image.filename} is byte-identical to {duplicate_of}",
                            image=image.filename,
                        )
                    )
                else:
                    seen_hashes[image.content_hash] = image.filename

            boxes = self.annotations.list_for_image(image.id)
            if image.is_annotated and schema:
                missing = missing_required(schema, image.attributes)
                if missing:
                    report.issues.append(
                        ValidationIssue(
                            level="warning", code="missing_attribute",
                            message=f"{image.filename} is missing {', '.join(missing)}",
                            image=image.filename,
                        )
                    )
            if boxes:
                annotated_with_boxes += 1
            elif image.is_annotated and classify:
                report.issues.append(
                    ValidationIssue(
                        level="warning", code="unlabelled_image",
                        message=f"{image.filename} is reviewed but has no class; "
                                "it will be left out of the dataset",
                        image=image.filename,
                    )
                )
            elif image.is_annotated:
                report.issues.append(
                    ValidationIssue(
                        level="info", code="background_image",
                        message=f"{image.filename} is reviewed but contains no annotations",
                        image=image.filename,
                    )
                )
            else:
                report.issues.append(
                    ValidationIssue(
                        level="warning", code="unannotated_image",
                        message=f"{image.filename} has not been annotated yet",
                        image=image.filename,
                    )
                )

            for box in boxes:
                report.annotation_count += 1
                self._check_box(box, image, report)

        if annotated_with_boxes == 0 and images:
            report.issues.append(
                ValidationIssue(
                    level="error", code="no_annotated_images",
                    message=(
                        "No labelled images found. Give at least one image a class before training."
                        if classify else
                        "No annotated images found. Draw at least one box before training."
                    ),
                )
            )

        return self._finalise(report, label_file_count=annotated_with_boxes)

    def _check_box(self, box: Annotation, image: Image, report: ValidationReport) -> None:
        """Validate one stored box and record any problem."""
        if box.x2 - box.x1 < 1.0:
            report.issues.append(
                ValidationIssue(
                    level="error", code="zero_width_box",
                    message=f"{image.filename}: a bounding box has zero width",
                    image=image.filename,
                )
            )
        if box.y2 - box.y1 < 1.0:
            report.issues.append(
                ValidationIssue(
                    level="error", code="zero_height_box",
                    message=f"{image.filename}: a bounding box has zero height",
                    image=image.filename,
                )
            )
        outside = (
            box.x1 < -0.5 or box.y1 < -0.5
            or box.x2 > image.width + 0.5 or box.y2 > image.height + 0.5
        )
        if outside:
            report.issues.append(
                ValidationIssue(
                    level="error", code="coordinates_out_of_bounds",
                    message=(
                        f"{image.filename}: a bounding box lies outside the image "
                        f"({image.width}x{image.height})"
                    ),
                    image=image.filename,
                )
            )
        label = self.session.get(ClassLabel, box.class_label_id)
        if label is None or label.project_id != image.project_id:
            report.issues.append(
                ValidationIssue(
                    level="error", code="unknown_class",
                    message=f"{image.filename}: dataset contains an unknown class ID",
                    image=image.filename,
                )
            )

    def validate_dataset_dir(self, root: Path) -> ValidationReport:
        """Validate a generated dataset directory on disk."""
        report = ValidationReport()
        data_yaml = root / "data.yaml"
        if not data_yaml.is_file():
            report.issues.append(
                ValidationIssue(level="error", code="missing_data_yaml",
                                message=f"data.yaml is missing from {root}")
            )
            return self._finalise(report)

        config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        names = config.get("names") or {}
        report.class_count = len(names)
        valid_ids = {int(key) for key in names} if isinstance(names, dict) else set(range(len(names)))

        for split in SPLITS:
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            if not image_dir.is_dir():
                continue

            for image_path in sorted(image_dir.iterdir()):
                if not image_path.is_file():
                    continue
                report.image_count += 1

                if not is_readable_image(image_path):
                    report.issues.append(
                        ValidationIssue(level="error", code="corrupted_image",
                                        message=f"Corrupted or unreadable image: {image_path.name}",
                                        image=image_path.name)
                    )
                    continue

                label_path = label_dir / f"{image_path.stem}.txt"
                if not label_path.is_file():
                    report.issues.append(
                        ValidationIssue(level="error", code="missing_label",
                                        message=f"Missing label file for {image_path.name}",
                                        image=image_path.name)
                    )
                    continue

                report.label_file_count += 1
                text = label_path.read_text(encoding="utf-8")
                parsed = parse_label_file(text)
                if not parsed:
                    report.issues.append(
                        ValidationIssue(level="info", code="empty_label",
                                        message=f"{image_path.name} has an empty label file "
                                                "(used as a background example)",
                                        image=image_path.name)
                    )
                    continue

                for line_no, box, error in parsed:
                    if error is not None or box is None:
                        report.issues.append(
                            ValidationIssue(level="error", code="malformed_label",
                                            message=f"{label_path.name} line {line_no}: {error}",
                                            image=image_path.name)
                        )
                        continue

                    report.annotation_count += 1
                    if box.class_id not in valid_ids:
                        report.issues.append(
                            ValidationIssue(level="error", code="unknown_class",
                                            message=f"{label_path.name} line {line_no}: "
                                                    f"unknown class ID {box.class_id}",
                                            image=image_path.name)
                        )
                    if not all(0.0 <= v <= 1.0 for v in
                               (box.center_x, box.center_y, box.width, box.height)):
                        report.issues.append(
                            ValidationIssue(level="error", code="coordinates_out_of_range",
                                            message=f"{label_path.name} line {line_no}: "
                                                    "coordinates outside 0-1",
                                            image=image_path.name)
                        )
                    if box.width <= 0:
                        report.issues.append(
                            ValidationIssue(level="error", code="zero_width_box",
                                            message=f"{label_path.name} line {line_no}: zero width",
                                            image=image_path.name)
                        )
                    if box.height <= 0:
                        report.issues.append(
                            ValidationIssue(level="error", code="zero_height_box",
                                            message=f"{label_path.name} line {line_no}: zero height",
                                            image=image_path.name)
                        )

        return self._finalise(report)

    @staticmethod
    def _finalise(report: ValidationReport, *, label_file_count: int | None = None) -> ValidationReport:
        """Compute counters and the human-readable summary lines."""
        if label_file_count is not None:
            report.label_file_count = label_file_count
        report.error_count = sum(1 for issue in report.issues if issue.level == "error")
        report.warning_count = sum(1 for issue in report.issues if issue.level == "warning")
        report.ok = report.error_count == 0

        tick = "✓"
        warn = "⚠"
        report.summary = [
            f"{tick} {report.image_count} images",
            f"{tick} {report.label_file_count} label sets",
            f"{tick} {report.annotation_count} annotations",
            f"{tick} {report.class_count} classes",
        ]
        if report.error_count:
            report.summary.append(f"✗ {report.error_count} errors must be fixed")
        else:
            report.summary.append(f"{tick} No invalid coordinates or unknown classes")
        if report.warning_count:
            report.summary.append(f"{warn} {report.warning_count} warnings")
        return report

    # --- Generation ----------------------------------------------------
    def generate(self, project: Project, payload: DatasetGenerateRequest) -> Dataset:
        """Materialise a new immutable YOLO dataset version on disk."""
        classes = list(project.classes)
        if not classes:
            raise ValidationError("Add at least one class before generating a dataset")

        payload = self._with_project_defaults(project, payload)
        if project.task == "classify":
            # Every image in a classification dataset needs a class folder.
            payload = payload.model_copy(update={"include_background_images": False})

        candidates = self._selectable_images(project, payload.include_background_images)
        if not candidates:
            raise ValidationError(
                "No annotated images found. Annotate at least one image first."
            )

        assignments = self._split_images(candidates, payload)
        if project.task == "classify":
            return self._generate_classification(project, payload, classes, assignments)
        version = payload.version or self._next_version(project)
        root = unique_path(self.settings.datasets_dir / project.slug / version)

        for split in SPLITS:
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)

        counts = Counter()
        annotation_total = 0
        used_stems: dict[str, int] = {}
        attribute_rows: list[tuple[str, Image]] = []

        for split, images in assignments.items():
            for image in images:
                source = Path(image.file_path)
                if not source.is_file():
                    logger.warning("Skipping missing file during generation: %s", source)
                    continue

                # Filenames can collide across source folders; keep them unique
                # so an image never silently overwrites another.
                stem = source.stem
                if stem in used_stems:
                    used_stems[stem] += 1
                    stem = f"{stem}_{used_stems[stem]}"
                else:
                    used_stems[stem] = 0

                destination = root / "images" / split / f"{stem}{source.suffix.lower()}"
                if payload.copy_images:
                    shutil.copy2(source, destination)
                else:
                    destination.symlink_to(source)

                attribute_rows.append((f"images/{split}/{destination.name}", image))
                lines = self.annotations.to_yolo_lines(image, payload.label_format)
                annotation_total += len(lines)
                (root / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                counts[split] += 1

        self._write_data_yaml(root, classes)
        self._write_attributes(root, project, attribute_rows)

        dataset = Dataset(
            project_id=project.id,
            version=root.name,
            root_path=str(root),
            train_count=counts["train"],
            val_count=counts["val"],
            test_count=counts["test"],
            annotation_count=annotation_total,
            class_count=len(classes),
            seed=payload.seed,
            config={
                "split": payload.split.model_dump(),
                "seed": payload.seed,
                "include_background_images": payload.include_background_images,
                "copy_images": payload.copy_images,
                "label_format": payload.label_format,
                "task": project.task,
                "classes": {c.class_index: c.name for c in classes},
            },
        )
        self.session.add(dataset)
        self.session.flush()

        report = self.validate_dataset_dir(root)
        dataset.config = {**dataset.config, "validation": report.model_dump()}
        (root / "dataset_info.json").write_text(
            json.dumps(
                {
                    "project": project.name,
                    "version": dataset.version,
                    "counts": dict(counts),
                    "annotations": annotation_total,
                    "classes": dataset.config["classes"],
                    "seed": payload.seed,
                    "label_format": payload.label_format,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.session.flush()

        logger.info(
            "Generated dataset %s for project %s: train=%d val=%d test=%d",
            dataset.version, project.slug, counts["train"], counts["val"], counts["test"],
        )
        return dataset

    def _with_project_defaults(
        self, project: Project, payload: DatasetGenerateRequest
    ) -> DatasetGenerateRequest:
        """Fill the split and label format the request left to the project."""
        from app.services.project_service import ProjectService

        updates: dict = {}
        if payload.split is None:
            defaults = ProjectService.settings_for(project).split
            updates["split"] = SplitConfig(**defaults.model_dump())
        if payload.label_format is None:
            updates["label_format"] = label_format_for(project.task)
        return payload.model_copy(update=updates) if updates else payload

    def _generate_classification(
        self,
        project: Project,
        payload: DatasetGenerateRequest,
        classes: list[ClassLabel],
        assignments: dict[str, list[Image]],
    ) -> Dataset:
        """Write the Ultralytics classification layout: ``<split>/<class>/img``.

        Every class gets a folder in every split, even an empty one, so all
        splits list the same classes in the same (alphabetical) order.
        Ultralytics matches folders to the model's classes by name.
        """
        version = payload.version or self._next_version(project)
        root = unique_path(self.settings.datasets_dir / project.slug / version)
        for split in SPLITS:
            for label in classes:
                (root / split / label.name).mkdir(parents=True, exist_ok=True)

        counts: Counter = Counter()
        per_class: Counter = Counter()
        used_names: set[str] = set()
        attribute_rows: list[tuple[str, Image]] = []

        for split, images in assignments.items():
            for image in images:
                source = Path(image.file_path)
                annotations = self.annotations.list_for_image(image.id)
                if not source.is_file() or not annotations:
                    continue
                label = self.session.get(ClassLabel, annotations[0].class_label_id)
                if label is None:  # pragma: no cover - cascade makes this unreachable
                    continue

                # Same split can hold one image twice (train/val share it when
                # only one image exists), so names are made unique per folder.
                name = f"{source.stem}{source.suffix.lower()}"
                key = f"{split}/{label.name}/{name}"
                counter = 1
                while key in used_names:
                    name = f"{source.stem}_{counter}{source.suffix.lower()}"
                    key = f"{split}/{label.name}/{name}"
                    counter += 1
                used_names.add(key)

                destination = root / split / label.name / name
                if payload.copy_images:
                    shutil.copy2(source, destination)
                else:
                    destination.symlink_to(source)
                attribute_rows.append((key, image))
                counts[split] += 1
                per_class[label.name] += 1

        self._write_data_yaml(root, classes, classification=True)
        self._write_attributes(root, project, attribute_rows)

        total = sum(counts.values())
        dataset = Dataset(
            project_id=project.id,
            version=root.name,
            root_path=str(root),
            train_count=counts["train"],
            val_count=counts["val"],
            test_count=counts["test"],
            annotation_count=total,
            class_count=len(classes),
            seed=payload.seed,
            config={
                "split": payload.split.model_dump() if payload.split else {},
                "seed": payload.seed,
                "copy_images": payload.copy_images,
                "task": "classify",
                "classes": {c.class_index: c.name for c in classes},
                "per_class": dict(per_class),
            },
        )
        self.session.add(dataset)
        self.session.flush()

        report = self.validate_classification_dir(root)
        dataset.config = {**dataset.config, "validation": report.model_dump()}
        (root / "dataset_info.json").write_text(
            json.dumps(
                {
                    "project": project.name,
                    "task": "classify",
                    "version": dataset.version,
                    "counts": dict(counts),
                    "per_class": dict(per_class),
                    "classes": dataset.config["classes"],
                    "seed": payload.seed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.session.flush()
        logger.info(
            "Generated classification dataset %s for %s: train=%d val=%d test=%d",
            dataset.version, project.slug, counts["train"], counts["val"], counts["test"],
        )
        return dataset

    def validate_classification_dir(self, root: Path) -> ValidationReport:
        """Validate a generated ``<split>/<class>/`` dataset on disk."""
        report = ValidationReport()
        class_names: set[str] = set()
        for split in SPLITS:
            split_dir = root / split
            if not split_dir.is_dir():
                continue
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                class_names.add(class_dir.name)
                for image_path in sorted(class_dir.iterdir()):
                    if not image_path.is_file():
                        continue
                    report.image_count += 1
                    report.annotation_count += 1
                    if not is_readable_image(image_path):
                        report.issues.append(
                            ValidationIssue(level="error", code="corrupted_image",
                                            message=f"Corrupted or unreadable image: {image_path.name}",
                                            image=image_path.name)
                        )
        report.class_count = len(class_names)
        if not any((root / "train").rglob("*.*")):
            report.issues.append(
                ValidationIssue(level="error", code="empty_train",
                                message="The train split has no images")
            )
        return self._finalise(report, label_file_count=report.image_count)

    def _write_attributes(
        self, root: Path, project: Project, rows: list[tuple[str, Image]]
    ) -> None:
        """Write image attributes next to the dataset as ``attributes.csv``.

        One row per dataset image (path relative to the dataset root), one
        column per attribute in the project's schema. Skipped when the project
        defines no attributes.
        """
        schema = project.attribute_schema or []
        if not schema:
            return
        import csv

        keys = [item["key"] for item in schema]
        with (root / "attributes.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image", *keys])
            for relative, image in rows:
                values = image.attributes or {}
                writer.writerow([relative, *(values.get(key, "") for key in keys)])

    def _selectable_images(self, project: Project, include_background: bool) -> list[Image]:
        """Images eligible for the dataset: reviewed, on disk, and usable."""
        images = list(
            self.session.scalars(
                select(Image)
                .where(Image.project_id == project.id, Image.is_annotated.is_(True))
                .order_by(Image.filename, Image.id)
            )
        )
        selected: list[Image] = []
        for image in images:
            if not Path(image.file_path).is_file():
                continue
            has_boxes = bool(self.annotations.list_for_image(image.id))
            if has_boxes or include_background:
                selected.append(image)
        return selected

    def _split_images(
        self, images: list[Image], payload: DatasetGenerateRequest
    ) -> dict[str, list[Image]]:
        """Deterministically assign each image to exactly one split.

        Images with a pinned ``split`` keep it. Remaining images are shuffled
        with the configured seed so re-generating yields the same partition.
        When there are too few images for every split, val and then test are
        allowed to be empty rather than failing.
        """
        assignments: dict[str, list[Image]] = {split: [] for split in SPLITS}
        pool: list[Image] = []

        for image in images:
            if image.split in SPLITS:
                assignments[image.split].append(image)
            else:
                pool.append(image)

        assert payload.split is not None  # filled by _with_project_defaults
        rng = random.Random(payload.seed)

        # Classification splits each class separately, so a rare class still
        # appears in val; boxes are split over the whole pool.
        groups: list[list[Image]] = [pool]
        if pool and self._is_classification(pool[0].project_id):
            by_class: dict[int, list[Image]] = {}
            for image in pool:
                annotations = self.annotations.list_for_image(image.id)
                key = annotations[0].class_label_id if annotations else -1
                by_class.setdefault(key, []).append(image)
            groups = [by_class[key] for key in sorted(by_class)]

        for group in groups:
            rng.shuffle(group)
            train, val, test = self._partition(group, payload.split)
            assignments["train"].extend(train)
            assignments["val"].extend(val)
            assignments["test"].extend(test)

        # Ultralytics needs a non-empty val set; borrow one image from train.
        if not assignments["val"] and len(assignments["train"]) > 1:
            assignments["val"].append(assignments["train"].pop())
            logger.info("Dataset too small for the requested val ratio; moved 1 image to val")
        elif not assignments["val"]:
            # Only one image exists: validate on the same image rather than fail.
            assignments["val"] = list(assignments["train"])
            logger.warning("Only one image available; train and val will share it")

        return assignments

    @staticmethod
    def _partition(
        pool: list[Image], split: SplitConfig
    ) -> tuple[list[Image], list[Image], list[Image]]:
        """Cut an already-shuffled list into train/val/test by ratio."""
        total = len(pool)
        train_n = int(total * split.train)
        val_n = int(total * split.val)
        # Any rounding remainder goes to test, or to train when there is no test.
        test_n = total - train_n - val_n
        if split.test == 0:
            train_n += test_n
            test_n = 0

        # A single-image group must still produce a usable train split.
        if total > 0 and train_n == 0:
            train_n = 1
            val_n = min(val_n, total - 1)
            test_n = total - train_n - val_n

        return (
            pool[:train_n],
            pool[train_n:train_n + val_n],
            pool[train_n + val_n:train_n + val_n + test_n],
        )

    def _is_classification(self, project_id: int) -> bool:
        project = self.session.get(Project, project_id)
        return project is not None and project.task == "classify"

    def _write_data_yaml(
        self, root: Path, classes: list[ClassLabel], *, classification: bool = False
    ) -> None:
        """Write the Ultralytics ``data.yaml`` with absolute paths.

        Classification training points Ultralytics at the dataset directory
        itself, not this file; it is still written so every dataset version
        documents its classes the same way.
        """
        if classification:
            names = sorted(c.name for c in classes)
            payload = {
                "path": str(root.resolve()),
                "task": "classify",
                "nc": len(names),
                # Ultralytics orders class folders alphabetically.
                "names": dict(enumerate(names)),
            }
            (root / "data.yaml").write_text(
                yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            return
        payload = {
            "path": str(root.resolve()),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": len(classes),
            "names": {c.class_index: c.name for c in classes},
        }
        (root / "data.yaml").write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    def _next_version(self, project: Project) -> str:
        count = self.session.scalar(
            select(func.count(Dataset.id)).where(Dataset.project_id == project.id)
        ) or 0
        return f"v{count + 1}"

    # --- Lookups -------------------------------------------------------
    def list_datasets(self, project_id: int) -> list[Dataset]:
        stmt = (
            select(Dataset)
            .where(Dataset.project_id == project_id)
            .order_by(Dataset.created_at.desc())
        )
        return list(self.session.scalars(stmt))

    def get_dataset(self, dataset_id: int) -> Dataset:
        dataset = self.session.get(Dataset, dataset_id)
        if dataset is None:
            raise NotFoundError(f"Dataset {dataset_id} was not found")
        return dataset

    def latest_dataset(self, project_id: int) -> Dataset | None:
        return self.session.scalar(
            select(Dataset)
            .where(Dataset.project_id == project_id)
            .order_by(Dataset.created_at.desc())
            .limit(1)
        )

    # --- Preview -------------------------------------------------------
    def preview_samples(self, project: Project, count: int = 12, seed: int | None = None) -> list[PreviewSample]:
        """Random annotated images with their boxes, for visual verification."""
        images = list(
            self.session.scalars(
                select(Image)
                .where(Image.project_id == project.id, Image.is_annotated.is_(True))
                .order_by(Image.id)
            )
        )
        images = [img for img in images if self.annotations.list_for_image(img.id)]
        if not images:
            return []

        rng = random.Random(seed)
        sample = rng.sample(images, k=min(count, len(images)))

        samples: list[PreviewSample] = []
        for image in sample:
            boxes = []
            for annotation in self.annotations.list_for_image(image.id):
                label = self.session.get(ClassLabel, annotation.class_label_id)
                boxes.append(
                    PreviewBox(
                        x1=annotation.x1, y1=annotation.y1,
                        x2=annotation.x2, y2=annotation.y2,
                        label=label.name if label else "?",
                        color=label.color if label else "#ff3b30",
                    )
                )
            samples.append(
                PreviewSample(
                    image_id=image.id, filename=image.filename,
                    width=image.width, height=image.height, boxes=boxes,
                )
            )
        return samples

    # --- Export --------------------------------------------------------
    def export_zip(self, dataset: Dataset) -> Path:
        """Bundle a generated dataset into a local ZIP archive."""
        root = Path(dataset.root_path)
        if not root.is_dir():
            raise NotFoundError(f"Dataset directory is missing: {root}")

        project = self.session.get(Project, dataset.project_id)
        assert project is not None
        export_dir = self.settings.projects_dir / project.slug / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        archive = export_dir / f"{project.slug}_{dataset.version}_yolo.zip"

        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    bundle.write(path, arcname=str(Path("dataset") / path.relative_to(root)))
        logger.info("Exported dataset %s to %s", dataset.version, archive)
        return archive

    # --- Import an existing YOLO dataset -------------------------------
    def import_yolo_dataset(self, project: Project, payload: YoloImportRequest) -> YoloImportResult:
        """Import images + labels from an existing YOLO dataset directory."""
        from app.schemas.project import ClassLabelCreate
        from app.services.project_service import ProjectService

        root = resolve_user_directory(payload.directory)
        result = YoloImportResult()
        projects = ProjectService(self.session)
        if project.task == "classify":
            return self._import_class_folders(project, root, payload, projects, result)

        # 1. Resolve the class names from data.yaml when present.
        data_yaml = next(
            (root / name for name in ("data.yaml", "data.yml") if (root / name).is_file()), None
        )
        index_to_name: dict[int, str] = {}
        if data_yaml is not None:
            config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
            names = config.get("names") or {}
            if isinstance(names, dict):
                index_to_name = {int(k): str(v) for k, v in names.items()}
            elif isinstance(names, list):
                index_to_name = {i: str(v) for i, v in enumerate(names)}
        if not index_to_name:
            result.errors.append(
                "No data.yaml with class names found; class indices are mapped to "
                "the project's existing classes by index."
            )

        # 2. Make sure every referenced class exists in the project.
        existing_by_index = {c.class_index: c for c in projects.list_classes(project.id)}
        existing_by_name = {c.name: c for c in projects.list_classes(project.id)}
        index_map: dict[int, int] = {}

        for index, name in sorted(index_to_name.items()):
            if name in existing_by_name:
                index_map[index] = existing_by_name[name].id
            elif payload.create_missing_classes:
                created = projects.add_class(project.id, ClassLabelCreate(name=name))
                index_map[index] = created.id
                result.created_classes.append(created.name)
                existing_by_name[created.name] = created
            elif index in existing_by_index:
                index_map[index] = existing_by_index[index].id
        for index, label in existing_by_index.items():
            index_map.setdefault(index, label.id)

        # 3. Walk the image files and pair each with its label file.
        image_files = [
            path for path in iter_image_files(root, recursive=True)
            if "labels" not in path.parts
        ]
        for image_path in image_files:
            label_path = self._matching_label_path(image_path, root)
            try:
                image = self.images.register_file(project, image_path)
            except Exception as exc:
                result.errors.append(f"{image_path.name}: {exc}")
                result.skipped += 1
                continue
            if image is None:
                result.skipped += 1
                continue
            result.imported_images += 1

            if label_path is None or not label_path.is_file():
                continue

            from app.models import Annotation as AnnotationModel

            for line_no, box, error in parse_label_file(
                label_path.read_text(encoding="utf-8")
            ):
                if error is not None or box is None:
                    result.errors.append(f"{label_path.name} line {line_no}: {error}")
                    continue
                class_label_id = index_map.get(box.class_id)
                if class_label_id is None:
                    result.errors.append(
                        f"{label_path.name} line {line_no}: unknown class ID {box.class_id}"
                    )
                    continue

                pixel = yolo_to_pixel(box, image.width, image.height).clipped(
                    image.width, image.height
                )
                polygon = yolo_polygon_to_pixel(box, image.width, image.height)
                if polygon is not None:
                    polygon = clip_polygon(polygon, image.width, image.height)
                    pixel = type(pixel)(*polygon_bbox(polygon))
                if pixel.width < 1 or pixel.height < 1:
                    result.errors.append(
                        f"{label_path.name} line {line_no}: degenerate box skipped"
                    )
                    continue

                self.session.add(
                    AnnotationModel(
                        image_id=image.id, class_label_id=class_label_id,
                        x1=pixel.x1, y1=pixel.y1, x2=pixel.x2, y2=pixel.y2,
                        polygon=polygon,
                        source="import",
                    )
                )
                result.imported_annotations += 1

            image.is_annotated = True

        self.session.flush()
        logger.info(
            "Imported YOLO dataset from %s: %d images, %d annotations",
            root, result.imported_images, result.imported_annotations,
        )
        return result

    def _import_class_folders(self, project, root, payload, projects, result):
        """Import a classification layout: the folder an image sits in is its class.

        Accepts both ``<class>/img.jpg`` and ``<split>/<class>/img.jpg``.
        Images directly under the root (no class folder) are imported unlabelled.
        """
        from app.models import Annotation as AnnotationModel
        from app.schemas.project import ClassLabelCreate

        existing = {c.name: c for c in projects.list_classes(project.id)}
        split_names = {"train", "val", "valid", "validation", "test", "testing"}

        for image_path in iter_image_files(root, recursive=True):
            parent = image_path.parent
            class_name = None if parent == root or parent.name in split_names else parent.name
            try:
                image = self.images.register_file(project, image_path)
            except Exception as exc:
                result.errors.append(f"{image_path.name}: {exc}")
                result.skipped += 1
                continue
            if image is None:
                result.skipped += 1
                continue
            result.imported_images += 1
            if class_name is None:
                continue

            label = existing.get(class_name.replace(" ", "_"))
            if label is None:
                if not payload.create_missing_classes:
                    result.errors.append(f"{image_path.name}: unknown class {class_name!r}")
                    continue
                label = projects.add_class(project.id, ClassLabelCreate(name=class_name))
                existing[label.name] = label
                result.created_classes.append(label.name)

            self.session.add(
                AnnotationModel(
                    image_id=image.id, class_label_id=label.id,
                    x1=0.0, y1=0.0, x2=float(image.width), y2=float(image.height),
                    source="import",
                )
            )
            image.is_annotated = True
            result.imported_annotations += 1

        self.session.flush()
        logger.info(
            "Imported classification folders from %s: %d images, %d labels",
            root, result.imported_images, result.imported_annotations,
        )
        return result

    @staticmethod
    def _matching_label_path(image_path: Path, root: Path) -> Path | None:
        """Find the ``.txt`` label matching an image in a YOLO layout."""
        # Standard layout: .../images/<split>/x.jpg -> .../labels/<split>/x.txt
        parts = list(image_path.parts)
        if "images" in parts:
            index = len(parts) - 1 - parts[::-1].index("images")
            parts[index] = "labels"
            candidate = Path(*parts).with_suffix(".txt")
            if candidate.is_file():
                return candidate
        # Flat layout: the label sits next to the image.
        sibling = image_path.with_suffix(".txt")
        if sibling.is_file():
            return sibling
        # Fallback: a single top-level labels/ directory.
        flat = root / "labels" / f"{image_path.stem}.txt"
        return flat if flat.is_file() else None
