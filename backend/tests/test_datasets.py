"""Dataset generation, splitting, validation, export and import tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError as PydanticValidationError

from app.errors import ValidationError
from app.schemas.dataset import DatasetGenerateRequest, SplitConfig, YoloImportRequest
from app.services.dataset_service import DatasetService
from app.services.project_service import ProjectService


def test_split_ratios_must_sum_to_one():
    with pytest.raises(PydanticValidationError, match=r"sum to 1\.0"):
        SplitConfig(train=0.5, val=0.2, test=0.1)


def test_generate_creates_the_standard_yolo_layout(session, annotated_project):
    dataset = DatasetService(session).generate(annotated_project, DatasetGenerateRequest())
    root = Path(dataset.root_path)

    for split in ("train", "val", "test"):
        assert (root / "images" / split).is_dir()
        assert (root / "labels" / split).is_dir()
    assert (root / "data.yaml").is_file()
    assert (root / "dataset_info.json").is_file()


def test_data_yaml_contents(session, annotated_project):
    dataset = DatasetService(session).generate(annotated_project, DatasetGenerateRequest())
    config = yaml.safe_load((Path(dataset.root_path) / "data.yaml").read_text())

    assert config["path"] == str(Path(dataset.root_path).resolve())
    assert config["train"] == "images/train"
    assert config["val"] == "images/val"
    assert config["nc"] == 1
    assert config["names"] == {0: "pregnancy_test_kit"}


def test_split_counts_match_the_requested_ratios(session, annotated_project):
    dataset = DatasetService(session).generate(
        annotated_project,
        DatasetGenerateRequest(split=SplitConfig(train=0.7, val=0.2, test=0.1)),
    )
    total = dataset.train_count + dataset.val_count + dataset.test_count

    assert total == 13
    assert dataset.train_count == 9   # int(13*0.7)
    assert dataset.val_count == 2     # int(13*0.2)
    assert dataset.test_count == 2    # remainder


def test_no_image_appears_in_two_splits(session, annotated_project):
    dataset = DatasetService(session).generate(annotated_project, DatasetGenerateRequest())
    root = Path(dataset.root_path)

    names_per_split = {
        split: {p.name for p in (root / "images" / split).iterdir()}
        for split in ("train", "val", "test")
    }
    assert not (names_per_split["train"] & names_per_split["val"])
    assert not (names_per_split["train"] & names_per_split["test"])
    assert not (names_per_split["val"] & names_per_split["test"])


def test_splitting_is_deterministic_for_a_given_seed(session, annotated_project):
    service = DatasetService(session)
    first = service.generate(annotated_project, DatasetGenerateRequest(seed=1234))
    second = service.generate(annotated_project, DatasetGenerateRequest(seed=1234))

    def train_names(dataset):
        return sorted(p.name for p in (Path(dataset.root_path) / "images" / "train").iterdir())

    assert train_names(first) == train_names(second)


def test_every_image_gets_a_label_file(session, annotated_project):
    dataset = DatasetService(session).generate(annotated_project, DatasetGenerateRequest())
    root = Path(dataset.root_path)

    for split in ("train", "val", "test"):
        for image_path in (root / "images" / split).iterdir():
            label = root / "labels" / split / f"{image_path.stem}.txt"
            assert label.is_file(), f"missing label for {image_path.name}"
            assert label.read_text().strip().startswith("0 ")


def test_labels_are_normalised_between_zero_and_one(session, annotated_project):
    dataset = DatasetService(session).generate(annotated_project, DatasetGenerateRequest())
    root = Path(dataset.root_path)

    for label_path in (root / "labels").rglob("*.txt"):
        for line in label_path.read_text().strip().splitlines():
            values = [float(v) for v in line.split()[1:]]
            assert all(0.0 <= v <= 1.0 for v in values), f"{label_path}: {line}"


def test_generating_without_annotations_fails_clearly(session, project, image_dir):
    from app.schemas.image import ImportRequest
    from app.services.image_service import ImageService

    ImageService(session).import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    with pytest.raises(ValidationError, match="No annotated images"):
        DatasetService(session).generate(project, DatasetGenerateRequest())


def test_generating_without_classes_fails_clearly(session):
    from app.schemas.project import ProjectCreate

    empty = ProjectService(session).create_project(ProjectCreate(name="Empty"))
    session.commit()

    with pytest.raises(ValidationError, match="at least one class"):
        DatasetService(session).generate(empty, DatasetGenerateRequest())


def test_each_generation_is_a_new_immutable_version(session, annotated_project):
    service = DatasetService(session)
    first = service.generate(annotated_project, DatasetGenerateRequest())
    second = service.generate(annotated_project, DatasetGenerateRequest())

    assert first.version != second.version
    assert first.root_path != second.root_path
    # The old snapshot is still on disk and untouched.
    assert Path(first.root_path).is_dir()


def test_tiny_dataset_still_produces_a_val_split(session, project, image_dir):
    """Two images must not leave Ultralytics with an empty validation set."""
    from app.schemas.annotation import AnnotationBulkReplace, AnnotationCreate
    from app.schemas.image import ImportRequest
    from app.services.annotation_service import AnnotationService
    from app.services.image_service import ImageService

    images = ImageService(session)
    images.import_directory(
        project, ImportRequest(directory=str(image_dir), recursive=False)
    )
    session.commit()

    annotations = AnnotationService(session)
    rows, _ = images.list_images(project.id, limit=2)
    for image in rows:
        annotations.replace_all(
            image,
            AnnotationBulkReplace(
                annotations=[
                    AnnotationCreate(
                        class_label_id=project.classes[0].id, x1=10, y1=10, x2=200, y2=200
                    )
                ]
            ),
        )
    session.commit()

    dataset = DatasetService(session).generate(project, DatasetGenerateRequest())
    assert dataset.train_count >= 1
    assert dataset.val_count >= 1


# --- Validation --------------------------------------------------------
def test_validation_passes_on_a_clean_project(session, annotated_project):
    report = DatasetService(session).validate_project(annotated_project)
    assert report.ok is True
    assert report.error_count == 0
    assert report.annotation_count == 13


def test_validation_flags_unannotated_images(session, project, image_dir):
    from app.schemas.image import ImportRequest
    from app.services.image_service import ImageService

    ImageService(session).import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    report = DatasetService(session).validate_project(project)
    assert report.ok is False
    codes = {issue.code for issue in report.issues}
    assert "unannotated_image" in codes
    assert "no_annotated_images" in codes


def test_validation_flags_a_missing_image_file(session, annotated_project):
    from app.services.image_service import ImageService

    images = ImageService(session)
    rows, _ = images.list_images(annotated_project.id, limit=1)
    Path(rows[0].file_path).unlink()

    report = DatasetService(session).validate_project(annotated_project)
    assert report.ok is False
    assert any(issue.code == "missing_image" for issue in report.issues)


def test_validation_flags_a_project_with_no_classes(session):
    from app.schemas.project import ProjectCreate

    empty = ProjectService(session).create_project(ProjectCreate(name="No Classes"))
    session.commit()

    report = DatasetService(session).validate_project(empty)
    assert report.ok is False
    assert any(issue.code == "no_classes" for issue in report.issues)


def test_generated_dataset_directory_validates_clean(session, annotated_project):
    service = DatasetService(session)
    dataset = service.generate(annotated_project, DatasetGenerateRequest())

    report = service.validate_dataset_dir(Path(dataset.root_path))
    assert report.ok is True
    assert report.image_count == 13
    assert report.label_file_count == 13


def test_dataset_validator_catches_malformed_labels(session, annotated_project):
    service = DatasetService(session)
    dataset = service.generate(annotated_project, DatasetGenerateRequest())
    root = Path(dataset.root_path)

    label = next((root / "labels" / "train").iterdir())
    label.write_text("0 0.5 0.5\n5 0.5 0.5 0.2 0.2\n0 1.5 0.5 0.2 0.2\n")

    report = service.validate_dataset_dir(root)
    codes = {issue.code for issue in report.issues}
    assert report.ok is False
    assert "malformed_label" in codes
    assert "unknown_class" in codes
    assert "coordinates_out_of_range" in codes


def test_dataset_validator_catches_a_corrupted_image(session, annotated_project):
    service = DatasetService(session)
    dataset = service.generate(annotated_project, DatasetGenerateRequest())
    root = Path(dataset.root_path)

    image = next((root / "images" / "train").iterdir())
    image.write_bytes(b"corrupted")

    report = service.validate_dataset_dir(root)
    assert any(issue.code == "corrupted_image" for issue in report.issues)


# --- Preview / export / import ------------------------------------------
def test_preview_returns_boxes_for_verification(session, annotated_project):
    samples = DatasetService(session).preview_samples(annotated_project, count=5, seed=1)

    assert len(samples) == 5
    assert all(sample.boxes for sample in samples)
    assert samples[0].boxes[0].label == "pregnancy_test_kit"


def test_export_creates_a_local_zip(session, annotated_project):
    import zipfile

    service = DatasetService(session)
    dataset = service.generate(annotated_project, DatasetGenerateRequest())
    archive = service.export_zip(dataset)

    assert archive.is_file()
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
    assert "dataset/data.yaml" in names
    assert any(name.startswith("dataset/images/train/") for name in names)


def test_round_trip_export_then_import(session, annotated_project):
    """A generated dataset must import back with identical box geometry."""
    from app.schemas.project import ProjectCreate
    from app.services.annotation_service import AnnotationService
    from app.services.image_service import ImageService

    service = DatasetService(session)
    dataset = service.generate(annotated_project, DatasetGenerateRequest())
    session.commit()

    target = ProjectService(session).create_project(ProjectCreate(name="Imported Project"))
    session.commit()

    result = service.import_yolo_dataset(
        target, YoloImportRequest(directory=dataset.root_path)
    )

    assert result.imported_images == 13
    assert result.imported_annotations == 13
    assert result.created_classes == ["pregnancy_test_kit"]

    # Geometry survived the pixel -> YOLO -> pixel round trip.
    images = ImageService(session)
    annotations = AnnotationService(session)
    rows, _ = images.list_images(target.id, limit=1)
    box = annotations.list_for_image(rows[0].id)[0]
    assert box.x1 == pytest.approx(rows[0].width * 0.3, abs=0.5)
    assert box.y2 == pytest.approx(rows[0].height * 0.65, abs=0.5)
