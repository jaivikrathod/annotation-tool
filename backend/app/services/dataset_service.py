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
            if boxes:
                annotated_with_boxes += 1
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
                    message="No annotated images found. Draw at least one box before training.",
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

        candidates = self._selectable_images(project, payload.include_background_images)
        if not candidates:
            raise ValidationError(
                "No annotated images found. Annotate at least one image first."
            )

        assignments = self._split_images(candidates, payload)
        version = payload.version or self._next_version(project)
        root = unique_path(self.settings.datasets_dir / project.slug / version)

        for split in SPLITS:
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)

        counts = Counter()
        annotation_total = 0
        used_stems: dict[str, int] = {}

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

                lines = self.annotations.to_yolo_lines(image, payload.label_format)
                annotation_total += len(lines)
                (root / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                counts[split] += 1

        self._write_data_yaml(root, classes)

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

        rng = random.Random(payload.seed)
        rng.shuffle(pool)

        total = len(pool)
        train_n = int(total * payload.split.train)
        val_n = int(total * payload.split.val)
        # Any rounding remainder goes to train, the split that benefits most.
        test_n = total - train_n - val_n
        if payload.split.test == 0:
            train_n += test_n
            test_n = 0

        # A single-image project must still produce a usable train split.
        if total > 0 and train_n == 0:
            train_n = 1
            val_n = min(val_n, total - 1)
            test_n = total - train_n - val_n

        assignments["train"].extend(pool[:train_n])
        assignments["val"].extend(pool[train_n:train_n + val_n])
        assignments["test"].extend(pool[train_n + val_n:train_n + val_n + test_n])

        # Ultralytics needs a non-empty val set; borrow one image from train.
        if not assignments["val"] and len(assignments["train"]) > 1:
            assignments["val"].append(assignments["train"].pop())
            logger.info("Dataset too small for the requested val ratio; moved 1 image to val")
        elif not assignments["val"]:
            # Only one image exists: validate on the same image rather than fail.
            assignments["val"] = list(assignments["train"])
            logger.warning("Only one image available; train and val will share it")

        return assignments

    def _write_data_yaml(self, root: Path, classes: list[ClassLabel]) -> None:
        """Write the Ultralytics ``data.yaml`` with absolute paths."""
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
