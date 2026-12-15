"""Moving annotations in and out of the app: COCO and project packages.

- **COCO** (``instances.json``) is the common format other tools read and
  write. Detection and segmentation projects export boxes and polygons; image
  attributes travel in each image's ``attributes`` object.
- A **project package** is a ZIP holding ``project.json`` (task, classes,
  attributes, settings, every image's annotations) and, optionally, the image
  files. It moves a whole project to another machine running this app.

Everything is read from and written to the local disk; nothing is uploaded.
"""

from __future__ import annotations

import json
import logging
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import ConflictError, ValidationError
from app.models import Annotation, ClassLabel, Image, Project
from app.schemas.interchange import CocoImportRequest, InterchangeResult, PackageImportRequest
from app.schemas.project import ClassLabelCreate, ProjectCreate, ProjectSettings
from app.services.annotation_service import AnnotationService
from app.services.image_service import ImageService
from app.services.project_service import ProjectService
from app.utils.attributes import clean_attribute_values
from app.utils.paths import (
    IMAGE_EXTENSIONS,
    resolve_user_directory,
    resolve_user_file,
    unique_path,
)
from app.utils.polygons import clip_polygon, polygon_bbox
from app.utils.yolo import PixelBox

logger = logging.getLogger(__name__)

PACKAGE_FORMAT = "annotation-tool-project"
PACKAGE_VERSION = 1


class InterchangeService:
    """COCO import/export and whole-project packages."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()
        self.projects = ProjectService(session)
        self.images = ImageService(session)
        self.annotations = AnnotationService(session)

    # --- COCO export ---------------------------------------------------
    def export_coco(self, project: Project) -> Path:
        """Write the project's annotations as a COCO ``instances`` JSON file."""
        if project.task == "classify":
            raise ValidationError(
                "COCO describes objects inside images. Export a classification "
                "project as a dataset (one folder per class) or a project package."
            )

        classes = list(project.classes)
        categories = [
            # COCO tools commonly reserve id 0, so ids are class index + 1.
            {"id": c.class_index + 1, "name": c.name, "supercategory": "none"}
            for c in classes
        ]
        coco_images: list[dict] = []
        coco_annotations: list[dict] = []
        next_annotation_id = 1

        for image in self._project_images(project):
            coco_images.append(
                {
                    "id": image.id,
                    "file_name": image.filename,
                    "width": image.width,
                    "height": image.height,
                    "reviewed": image.is_annotated,
                    "attributes": image.attributes or {},
                }
            )
            for annotation in self.annotations.list_for_image(image.id):
                label = self.session.get(ClassLabel, annotation.class_label_id)
                if label is None:  # pragma: no cover - cascade makes this unreachable
                    continue
                width = annotation.x2 - annotation.x1
                height = annotation.y2 - annotation.y1
                entry = {
                    "id": next_annotation_id,
                    "image_id": image.id,
                    "category_id": label.class_index + 1,
                    "bbox": [round(annotation.x1, 2), round(annotation.y1, 2),
                             round(width, 2), round(height, 2)],
                    "area": round(width * height, 2),
                    "iscrowd": 0,
                }
                if annotation.polygon:
                    entry["segmentation"] = [
                        [round(v, 2) for point in annotation.polygon for v in point]
                    ]
                    entry["area"] = round(_polygon_area(annotation.polygon), 2)
                if annotation.confidence is not None:
                    entry["score"] = annotation.confidence
                coco_annotations.append(entry)
                next_annotation_id += 1

        document = {
            "info": {
                "description": project.name,
                "date_created": datetime.now(UTC).isoformat(),
                "task": project.task,
            },
            "attribute_schema": project.attribute_schema or [],
            "categories": categories,
            "images": coco_images,
            "annotations": coco_annotations,
        }
        path = self._export_dir(project) / f"{project.slug}_coco.json"
        path.write_text(json.dumps(document, indent=2), encoding="utf-8")
        logger.info(
            "Exported %d images / %d annotations of %s to COCO",
            len(coco_images), len(coco_annotations), project.slug,
        )
        return path

    # --- COCO import ---------------------------------------------------
    def import_coco(self, project: Project, payload: CocoImportRequest) -> InterchangeResult:
        """Import a COCO JSON file; images are found under ``images_dir``.

        ``images_dir`` defaults to the folder holding the JSON file. Each COCO
        ``file_name`` is tried as a path relative to it, then by bare name.
        """
        if project.task == "classify":
            raise ValidationError(
                "COCO holds boxes and polygons. Import it into a detection or "
                "segmentation project."
            )
        json_path = resolve_user_file(payload.json_path)
        images_dir = (
            resolve_user_directory(payload.images_dir) if payload.images_dir else json_path.parent
        )
        try:
            document = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationError(f"Could not read COCO JSON: {exc}") from exc
        if not isinstance(document, dict) or "images" not in document:
            raise ValidationError("This file is not a COCO annotation file (no 'images').")

        result = InterchangeResult()
        class_by_category = self._classes_for_categories(
            project, document.get("categories") or [], payload.create_missing_classes, result
        )
        by_image: dict[object, list[dict]] = {}
        for entry in document.get("annotations") or []:
            by_image.setdefault(entry.get("image_id"), []).append(entry)

        schema = project.attribute_schema or []
        for coco_image in document["images"]:
            file_name = str(coco_image.get("file_name") or "")
            path = self._find_image(images_dir, file_name)
            if path is None:
                result.errors.append(f"{file_name}: image file not found under {images_dir}")
                result.skipped += 1
                continue
            try:
                image = self.images.register_file(project, path)
            except Exception as exc:
                result.errors.append(f"{file_name}: {exc}")
                result.skipped += 1
                continue
            if image is None:  # pragma: no cover - register_file returns existing rows
                result.skipped += 1
                continue
            result.imported_images += 1

            attributes = coco_image.get("attributes")
            if schema and isinstance(attributes, dict):
                known = {k: v for k, v in attributes.items() if any(s["key"] == k for s in schema)}
                try:
                    image.attributes = clean_attribute_values(schema, known)
                except ValidationError as exc:
                    result.errors.append(f"{file_name}: attributes ignored ({exc.message})")

            entries = by_image.get(coco_image.get("id"), [])
            for entry in entries:
                created = self._coco_annotation(image, entry, class_by_category, result)
                if created is not None:
                    self.session.add(created)
                    result.imported_annotations += 1
            if entries or coco_image.get("reviewed"):
                image.is_annotated = True

        self.session.flush()
        logger.info(
            "Imported COCO %s into %s: %d images, %d annotations",
            json_path.name, project.slug, result.imported_images, result.imported_annotations,
        )
        return result

    def _classes_for_categories(
        self, project: Project, categories: list[dict], create: bool, result: InterchangeResult
    ) -> dict[object, int]:
        """Map COCO category ids to this project's class ids, by name."""
        existing = {c.name: c for c in self.projects.list_classes(project.id)}
        mapping: dict[object, int] = {}
        for category in categories:
            name = str(category.get("name") or "").strip().replace(" ", "_")
            if not name:
                continue
            label = existing.get(name)
            if label is None and create:
                label = self.projects.add_class(project.id, ClassLabelCreate(name=name))
                existing[label.name] = label
                result.created_classes.append(label.name)
            if label is not None:
                mapping[category.get("id")] = label.id
        return mapping

    def _coco_annotation(
        self, image: Image, entry: dict, class_by_category: dict[object, int],
        result: InterchangeResult,
    ) -> Annotation | None:
        class_id = class_by_category.get(entry.get("category_id"))
        if class_id is None:
            result.errors.append(
                f"{image.filename}: unknown category {entry.get('category_id')} skipped"
            )
            return None

        polygon = None
        segmentation = entry.get("segmentation")
        if isinstance(segmentation, list) and segmentation:
            # Several parts are possible; the largest one is kept.
            parts = [
                [[float(flat[i]), float(flat[i + 1])] for i in range(0, len(flat) - 1, 2)]
                for flat in segmentation if isinstance(flat, list) and len(flat) >= 6
            ]
            if parts:
                polygon = clip_polygon(
                    max(parts, key=_polygon_area), image.width, image.height
                )
        elif isinstance(segmentation, dict):
            result.errors.append(
                f"{image.filename}: RLE mask not supported; its bounding box was used"
            )

        if polygon:
            box = PixelBox(*polygon_bbox(polygon))
        else:
            bbox = entry.get("bbox") or []
            if len(bbox) != 4:
                result.errors.append(f"{image.filename}: annotation without bbox skipped")
                return None
            x, y, w, h = (float(v) for v in bbox)
            box = PixelBox(x, y, x + w, y + h).clipped(image.width, image.height)
        if box.width < 1 or box.height < 1:
            result.errors.append(f"{image.filename}: degenerate box skipped")
            return None

        score = entry.get("score")
        return Annotation(
            image_id=image.id, class_label_id=class_id,
            x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2,
            polygon=polygon, source="import",
            confidence=float(score) if isinstance(score, (int, float)) else None,
        )

    @staticmethod
    def _find_image(images_dir: Path, file_name: str) -> Path | None:
        if not file_name:
            return None
        relative = PurePosixPath(file_name.replace("\\", "/"))
        candidate = (images_dir / relative).resolve()
        if images_dir in candidate.parents and candidate.is_file():
            return candidate
        by_name = images_dir / relative.name
        if by_name.is_file():
            return by_name
        matches = [p for p in images_dir.rglob(relative.name) if p.is_file()]
        return matches[0] if matches else None

    # --- Project packages ----------------------------------------------
    def export_package(self, project: Project, *, include_images: bool = True) -> Path:
        """Bundle the project's definition, annotations and (optionally) images."""
        images = self._project_images(project)
        archive_names: dict[int, str] = {}
        used: set[str] = set()
        for image in images:
            name = image.filename
            stem, suffix = Path(name).stem, Path(name).suffix
            counter = 1
            while name in used:
                name = f"{stem}_{counter}{suffix}"
                counter += 1
            used.add(name)
            archive_names[image.id] = name

        manifest = {
            "format": PACKAGE_FORMAT,
            "version": PACKAGE_VERSION,
            "exported_at": datetime.now(UTC).isoformat(),
            "project": {
                "name": project.name,
                "description": project.description,
                "task": project.task,
                "settings": project.settings or {},
                "attribute_schema": project.attribute_schema or [],
                "classes": [
                    {"name": c.name, "class_index": c.class_index, "color": c.color}
                    for c in project.classes
                ],
            },
            "includes_images": include_images,
            "images": [
                {
                    "file": archive_names[image.id],
                    "original_path": image.file_path,
                    "width": image.width,
                    "height": image.height,
                    "reviewed": image.is_annotated,
                    "split": image.split,
                    "attributes": image.attributes or {},
                    "annotations": [
                        {
                            "class": self._class_name(a.class_label_id),
                            "box": [a.x1, a.y1, a.x2, a.y2],
                            "polygon": a.polygon,
                            "source": a.source,
                            "confidence": a.confidence,
                        }
                        for a in self.annotations.list_for_image(image.id)
                    ],
                }
                for image in images
            ],
        }

        path = self._export_dir(project) / f"{project.slug}_project.zip"
        missing = 0
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("project.json", json.dumps(manifest, indent=2))
            if include_images:
                for image in images:
                    source = Path(image.file_path)
                    if source.is_file():
                        # Photos are already compressed; storing is faster.
                        bundle.write(source, arcname=f"images/{archive_names[image.id]}",
                                     compress_type=zipfile.ZIP_STORED)
                    else:
                        missing += 1
        if missing:
            logger.warning("%d image files were missing and left out of the package", missing)
        logger.info("Exported project package %s (%d images)", path.name, len(images))
        return path

    def import_package(self, payload: PackageImportRequest) -> tuple[Project, InterchangeResult]:
        """Recreate a project from a package ZIP.

        Packaged images are extracted to ``data/projects/<slug>/images``.
        Packages without images re-link to the original paths when those files
        exist on this machine (or under ``images_dir`` when given).
        """
        archive_path = resolve_user_file(payload.path)
        try:
            bundle = zipfile.ZipFile(archive_path)
        except zipfile.BadZipFile as exc:
            raise ValidationError("This file is not a ZIP archive.") from exc

        with bundle:
            try:
                manifest = json.loads(bundle.read("project.json"))
            except KeyError as exc:
                raise ValidationError("project.json is missing from the package.") from exc
            if manifest.get("format") != PACKAGE_FORMAT:
                raise ValidationError("This ZIP is not a project package from this app.")
            if int(manifest.get("version", 0)) > PACKAGE_VERSION:
                raise ValidationError("This package was made by a newer version of the app.")

            spec = manifest["project"]
            name = (payload.name or spec["name"]).strip()
            if self.projects.get_project_by_name(name) is not None:
                raise ConflictError(
                    f"A project named {name!r} already exists. Choose another name."
                )

            project = self.projects.create_project(
                ProjectCreate(
                    name=name,
                    description=spec.get("description", ""),
                    task=spec.get("task", "detect"),
                    attribute_schema=spec.get("attribute_schema") or [],
                    settings=ProjectSettings.model_validate(spec.get("settings") or {}),
                )
            )
            # Recreate classes in their original index order so indices match.
            classes: dict[str, int] = {}
            for item in sorted(spec.get("classes", []), key=lambda c: c.get("class_index", 0)):
                label = self.projects.add_class(
                    project.id, ClassLabelCreate(name=item["name"], color=item.get("color"))
                )
                classes[label.name] = label.id

            target_dir = self.settings.projects_dir / project.slug / "images"
            relink_dir = (
                resolve_user_directory(payload.images_dir) if payload.images_dir else None
            )
            members = set(bundle.namelist())
            result = InterchangeResult()

            for entry in manifest.get("images", []):
                file_name = PurePosixPath(str(entry.get("file", ""))).name
                path = self._package_image_path(
                    bundle, members, file_name, entry, target_dir, relink_dir
                )
                if path is None:
                    result.errors.append(f"{file_name}: image not in package and not found locally")
                    result.skipped += 1
                    continue
                image = self.images.register_file(project, path)
                if image is None:  # pragma: no cover
                    result.skipped += 1
                    continue
                result.imported_images += 1
                image.is_annotated = bool(entry.get("reviewed"))
                image.split = entry.get("split")
                try:
                    image.attributes = clean_attribute_values(
                        project.attribute_schema or [], entry.get("attributes") or {}
                    )
                except ValidationError as exc:
                    result.errors.append(f"{file_name}: attributes ignored ({exc.message})")

                for item in entry.get("annotations", []):
                    class_id = classes.get(item.get("class"))
                    box = item.get("box") or []
                    if class_id is None or len(box) != 4:
                        result.errors.append(f"{file_name}: malformed annotation skipped")
                        continue
                    self.session.add(
                        Annotation(
                            image_id=image.id, class_label_id=class_id,
                            x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                            polygon=item.get("polygon"),
                            source=item.get("source") or "import",
                            confidence=item.get("confidence"),
                        )
                    )
                    result.imported_annotations += 1

        self.session.flush()
        logger.info(
            "Imported project package %s as %s: %d images",
            archive_path.name, project.slug, result.imported_images,
        )
        return project, result

    @staticmethod
    def _package_image_path(
        bundle: zipfile.ZipFile, members: set[str], file_name: str, entry: dict,
        target_dir: Path, relink_dir: Path | None,
    ) -> Path | None:
        if not file_name or Path(file_name).suffix.lower() not in IMAGE_EXTENSIONS:
            return None
        member = f"images/{file_name}"
        if member in members:
            target_dir.mkdir(parents=True, exist_ok=True)
            destination = unique_path(target_dir / file_name)
            # Copy by name only: a crafted member path can never escape target_dir.
            with bundle.open(member) as source, destination.open("wb") as sink:
                while chunk := source.read(1 << 20):
                    sink.write(chunk)
            return destination
        if relink_dir is not None and (relink_dir / file_name).is_file():
            return relink_dir / file_name
        original = Path(str(entry.get("original_path") or ""))
        return original if original.is_file() else None

    # --- Helpers -------------------------------------------------------
    def _project_images(self, project: Project) -> list[Image]:
        return list(
            self.session.scalars(
                select(Image).where(Image.project_id == project.id).order_by(Image.filename, Image.id)
            )
        )

    def _class_name(self, class_label_id: int) -> str:
        label = self.session.get(ClassLabel, class_label_id)
        return label.name if label else ""

    def _export_dir(self, project: Project) -> Path:
        directory = self.settings.projects_dir / project.slug / "exports"
        directory.mkdir(parents=True, exist_ok=True)
        return directory


def _polygon_area(polygon: list[list[float]]) -> float:
    """Shoelace area of a simple polygon in pixels."""
    area = 0.0
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0
