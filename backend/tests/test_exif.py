"""EXIF orientation handling.

Phone photographs are stored unrotated with an orientation flag. Browsers and
OpenCV both honour it, so the application must too — otherwise stored
dimensions disagree with what the user annotates on and what YOLO trains on.
"""

from __future__ import annotations

import pytest
from PIL import Image as PILImage

from app.schemas.image import ImportRequest
from app.services.image_service import ImageService
from app.utils.imaging import open_oriented, probe_image


def write_rotated_jpeg(path, width, height, orientation):
    """Write a JPEG whose EXIF says it should be rotated."""
    image = PILImage.new("RGB", (width, height), color=(120, 60, 200))
    exif = image.getexif()
    exif[274] = orientation
    image.save(path, exif=exif)
    return path


@pytest.mark.parametrize("orientation", [5, 6, 7, 8])
def test_transposing_orientations_swap_dimensions(tmp_path, orientation):
    path = write_rotated_jpeg(tmp_path / f"rot{orientation}.jpg", 400, 200, orientation)
    # Stored 400x200, but rendered 200x400.
    assert probe_image(path) == (200, 400)


@pytest.mark.parametrize("orientation", [1, 2, 3, 4])
def test_non_transposing_orientations_keep_dimensions(tmp_path, orientation):
    path = write_rotated_jpeg(tmp_path / f"rot{orientation}.jpg", 400, 200, orientation)
    assert probe_image(path) == (400, 200)


def test_image_without_exif_is_unchanged(tmp_path):
    path = tmp_path / "plain.jpg"
    PILImage.new("RGB", (640, 480)).save(path)
    assert probe_image(path) == (640, 480)


def test_open_oriented_matches_probe(tmp_path):
    """Pixel reads and dimension reads must agree about orientation."""
    path = write_rotated_jpeg(tmp_path / "rot6.jpg", 400, 200, 6)
    with open_oriented(path) as opened:
        assert opened.size == probe_image(path)


def test_import_records_the_rendered_dimensions(session, project, tmp_path):
    directory = tmp_path / "phone_photos"
    directory.mkdir()
    write_rotated_jpeg(directory / "portrait.jpg", 3088, 2316, 6)

    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(directory)))
    session.commit()

    rows, _ = images.list_images(project.id, limit=10)
    assert (rows[0].width, rows[0].height) == (2316, 3088)


def test_repair_fixes_stale_dimensions_and_rescales_annotations(
    session, project, tmp_path
):
    """The repair must preserve each box's fractional position exactly."""
    from app.schemas.annotation import AnnotationCreate
    from app.services.annotation_service import AnnotationService

    directory = tmp_path / "phone_photos"
    directory.mkdir()
    write_rotated_jpeg(directory / "portrait.jpg", 400, 200, 6)

    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(directory)))
    session.commit()
    rows, _ = images.list_images(project.id, limit=10)
    image = rows[0]

    # Simulate a row imported before EXIF was honoured.
    image.width, image.height = 400, 200
    session.flush()

    annotations = AnnotationService(session)
    box = annotations.create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id,
                         x1=100, y1=50, x2=300, y2=150),
    )
    session.commit()
    fractions_before = (box.x1 / 400, box.y1 / 200, box.x2 / 400, box.y2 / 200)

    stats = images.repair_dimensions(project.id)
    session.commit()

    assert stats["fixed"] == 1
    assert stats["annotations_rescaled"] == 1
    assert (image.width, image.height) == (200, 400)

    fractions_after = (
        box.x1 / image.width, box.y1 / image.height,
        box.x2 / image.width, box.y2 / image.height,
    )
    for before, after in zip(fractions_before, fractions_after, strict=True):
        assert after == pytest.approx(before, abs=1e-9)


def test_repair_is_a_no_op_when_everything_is_correct(session, project, image_dir):
    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    stats = images.repair_dimensions(project.id)
    assert stats["fixed"] == 0


def test_repair_dry_run_changes_nothing(session, project, tmp_path):
    directory = tmp_path / "phone_photos"
    directory.mkdir()
    write_rotated_jpeg(directory / "portrait.jpg", 400, 200, 6)

    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(directory)))
    session.commit()
    rows, _ = images.list_images(project.id, limit=10)
    rows[0].width, rows[0].height = 400, 200
    session.flush()

    stats = images.repair_dimensions(project.id, dry_run=True)
    assert stats["fixed"] == 1
    assert (rows[0].width, rows[0].height) == (400, 200)  # untouched


def test_yolo_labels_use_the_rendered_dimensions(session, project, tmp_path):
    """The end-to-end guarantee: labels must match what OpenCV loads."""
    from app.schemas.annotation import AnnotationCreate
    from app.services.annotation_service import AnnotationService

    directory = tmp_path / "phone_photos"
    directory.mkdir()
    write_rotated_jpeg(directory / "portrait.jpg", 400, 200, 6)

    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(directory)))
    session.commit()
    rows, _ = images.list_images(project.id, limit=10)
    image = rows[0]

    annotations = AnnotationService(session)
    annotations.create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id,
                         x1=50, y1=100, x2=150, y2=300),
    )

    line = annotations.to_yolo_lines(image)[0]
    _, cx, cy, w, h = line.split()
    # Rendered size is 200x400: centre (100,200) -> 0.5, 0.5; size 100x200 -> 0.5, 0.5
    assert float(cx) == pytest.approx(0.5, abs=1e-4)
    assert float(cy) == pytest.approx(0.5, abs=1e-4)
    assert float(w) == pytest.approx(0.5, abs=1e-4)
    assert float(h) == pytest.approx(0.5, abs=1e-4)
