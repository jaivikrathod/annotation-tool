"""Annotation CRUD and YOLO export tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.errors import NotFoundError, ValidationError
from app.schemas.annotation import (
    AnnotationBulkReplace,
    AnnotationCreate,
    AnnotationUpdate,
)
from app.schemas.image import ImportRequest
from app.services.annotation_service import AnnotationService
from app.services.image_service import ImageService


@pytest.fixture
def image(session, project, image_dir):
    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(image_dir), recursive=False))
    session.commit()
    rows, _ = images.list_images(project.id, limit=1)
    return rows[0]


def test_create_annotation(session, project, image):
    annotation = AnnotationService(session).create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=100, y1=50, x2=300, y2=250),
    )

    assert annotation.x1 == 100 and annotation.x2 == 300
    assert image.is_annotated is True


def test_box_drawn_backwards_is_normalised(session, project, image):
    annotation = AnnotationService(session).create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=300, y1=250, x2=100, y2=50),
    )
    assert (annotation.x1, annotation.y1, annotation.x2, annotation.y2) == (100, 50, 300, 250)


def test_box_is_clipped_to_the_image(session, project, image):
    annotation = AnnotationService(session).create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=0, y1=0, x2=9999, y2=9999),
    )
    assert annotation.x2 == image.width
    assert annotation.y2 == image.height


def test_zero_size_box_is_rejected_by_the_schema(project):
    with pytest.raises(PydanticValidationError, match="at least 1x1"):
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=10, y2=40)


def test_class_from_another_project_is_rejected(session, project, image):
    from app.schemas.project import ProjectCreate
    from app.services.project_service import ProjectService

    other = ProjectService(session).create_project(
        ProjectCreate(name="Other Project", classes=["syringe"])
    )
    session.commit()

    with pytest.raises(ValidationError, match="different project"):
        AnnotationService(session).create(
            image,
            AnnotationCreate(class_label_id=other.classes[0].id, x1=10, y1=10, x2=50, y2=50),
        )


def test_update_moves_and_resizes(session, project, image):
    service = AnnotationService(session)
    annotation = service.create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    updated = service.update(annotation.id, AnnotationUpdate(x1=20, y1=30, x2=200, y2=180))

    assert (updated.x1, updated.y1, updated.x2, updated.y2) == (20, 30, 200, 180)


def test_delete_removes_the_box(session, project, image):
    service = AnnotationService(session)
    annotation = service.create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    service.delete(annotation.id)
    assert service.list_for_image(image.id) == []


def test_replace_all_is_atomic(session, project, image):
    """A rejected save must leave the existing annotations intact."""
    service = AnnotationService(session)
    service.create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    session.commit()

    with pytest.raises(NotFoundError):
        service.replace_all(
            image,
            AnnotationBulkReplace(
                annotations=[
                    AnnotationCreate(
                        class_label_id=project.classes[0].id, x1=1, y1=1, x2=50, y2=50
                    ),
                    AnnotationCreate(class_label_id=99999, x1=1, y1=1, x2=50, y2=50),
                ]
            ),
        )
    session.rollback()

    # The original box survived the failed save.
    assert len(service.list_for_image(image.id)) == 1


def test_replace_all_with_empty_list_marks_a_background_image(session, project, image):
    service = AnnotationService(session)
    service.create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    service.replace_all(image, AnnotationBulkReplace(annotations=[], mark_reviewed=True))

    assert service.list_for_image(image.id) == []
    assert image.is_annotated is True


def test_yolo_export_lines(session, project, image):
    """A box at the image centre exports as 0.5/0.5 with the right size."""
    service = AnnotationService(session)
    service.create(
        image,
        AnnotationCreate(
            class_label_id=project.classes[0].id,
            x1=image.width * 0.25, y1=image.height * 0.25,
            x2=image.width * 0.75, y2=image.height * 0.75,
        ),
    )

    lines = service.to_yolo_lines(image)
    assert len(lines) == 1
    class_id, cx, cy, w, h = lines[0].split()
    assert class_id == "0"
    assert float(cx) == pytest.approx(0.5, abs=1e-5)
    assert float(cy) == pytest.approx(0.5, abs=1e-5)
    assert float(w) == pytest.approx(0.5, abs=1e-5)
    assert float(h) == pytest.approx(0.5, abs=1e-5)


def test_read_model_carries_class_name_and_colour(session, project, image):
    service = AnnotationService(session)
    annotation = service.create(
        image,
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    read = service.to_read_model(annotation)

    assert read.class_name == "pregnancy_test_kit"
    assert read.class_index == 0
    assert read.color.startswith("#")
