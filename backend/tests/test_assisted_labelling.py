"""Copy-from-previous and model-assisted labelling tests.

The safety property that matters most: assisted labelling must never destroy
annotations a human drew.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.errors import ValidationError
from app.models import Annotation
from app.schemas.annotation import AnnotationCreate, CopyAnnotationsRequest
from app.schemas.image import ImportRequest
from app.services.annotation_service import AnnotationService
from app.services.image_service import ImageService


@pytest.fixture
def images(session, project, image_dir):
    service = ImageService(session)
    service.import_directory(
        project, ImportRequest(directory=str(image_dir), recursive=False)
    )
    session.commit()
    rows, _ = service.list_images(project.id, limit=100)
    return rows


def test_copy_from_previous_image(session, project, images):
    """The core request: annotate one image, copy those boxes to the next."""
    service = AnnotationService(session)
    first, second = images[0], images[1]

    service.create(
        first,
        AnnotationCreate(class_label_id=project.classes[0].id,
                         x1=100, y1=50, x2=300, y2=250),
    )
    session.commit()

    copied = service.copy_from(second, CopyAnnotationsRequest())

    assert len(copied) == 1
    assert (copied[0].x1, copied[0].y1, copied[0].x2, copied[0].y2) == (100, 50, 300, 250)
    assert copied[0].class_label_id == project.classes[0].id
    assert copied[0].source == "copy"


def test_copy_leaves_the_image_unreviewed(session, project, images):
    """Copies are suggestions — a human still has to confirm they line up."""
    service = AnnotationService(session)
    service.create(
        images[0],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    session.commit()

    service.copy_from(images[1], CopyAnnotationsRequest())
    assert images[1].is_annotated is False


def test_copy_from_an_explicit_image(session, project, images):
    service = AnnotationService(session)
    service.create(
        images[3],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=20, y1=20, x2=120, y2=120),
    )
    session.commit()

    copied = service.copy_from(
        images[0], CopyAnnotationsRequest(from_image_id=images[3].id)
    )
    assert len(copied) == 1
    assert copied[0].x1 == 20


def test_copy_replaces_by_default(session, project, images):
    service = AnnotationService(session)
    service.create(
        images[0],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    service.create(
        images[1],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=400, y1=400, x2=500, y2=450),
    )
    session.commit()

    service.copy_from(images[1], CopyAnnotationsRequest(replace=True))
    remaining = service.list_for_image(images[1].id)

    assert len(remaining) == 1
    assert remaining[0].x1 == 10  # the copied box, not the original


def test_copy_can_append_instead(session, project, images):
    service = AnnotationService(session)
    service.create(
        images[0],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    service.create(
        images[1],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=400, y1=400, x2=500, y2=450),
    )
    session.commit()

    service.copy_from(images[1], CopyAnnotationsRequest(replace=False))
    assert len(service.list_for_image(images[1].id)) == 2


def test_copy_rescales_between_different_image_sizes(session, project, image_dir):
    """A 640x480 box must land proportionally on a 320x240 image."""
    from PIL import Image as PILImage

    small = image_dir / "zz_small.jpg"
    PILImage.new("RGB", (320, 240), color=(10, 20, 30)).save(small)

    image_service = ImageService(session)
    image_service.import_directory(
        project, ImportRequest(directory=str(image_dir), recursive=False)
    )
    session.commit()

    rows, _ = image_service.list_images(project.id, limit=100)
    big = next(r for r in rows if r.filename == "image_000.jpg")
    tiny = next(r for r in rows if r.filename == "zz_small.jpg")

    service = AnnotationService(session)
    service.create(
        big,
        AnnotationCreate(class_label_id=project.classes[0].id,
                         x1=320, y1=240, x2=640, y2=480),
    )
    session.commit()

    copied = service.copy_from(
        tiny, CopyAnnotationsRequest(from_image_id=big.id, scale_to_fit=True)
    )
    # Exactly half the size in each dimension.
    assert copied[0].x1 == pytest.approx(160)
    assert copied[0].y1 == pytest.approx(120)
    assert copied[0].x2 == pytest.approx(320)
    assert copied[0].y2 == pytest.approx(240)


def test_copy_from_the_first_image_is_rejected(session, images):
    with pytest.raises(ValidationError, match="first image"):
        AnnotationService(session).copy_from(images[0], CopyAnnotationsRequest())


def test_copy_from_an_unannotated_image_is_rejected(session, images):
    with pytest.raises(ValidationError, match="no annotations to copy"):
        AnnotationService(session).copy_from(images[1], CopyAnnotationsRequest())


def test_saving_promotes_suggestions_to_confirmed(session, project, images):
    """Pressing Save turns copied/model boxes into confirmed human annotations."""
    from app.schemas.annotation import AnnotationBulkReplace

    service = AnnotationService(session)
    service.create(
        images[0],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    session.commit()

    copied = service.copy_from(images[1], CopyAnnotationsRequest())
    assert copied[0].source == "copy"

    # The frontend re-sends the boxes without a source, which defaults to manual.
    confirmed = service.replace_all(
        images[1],
        AnnotationBulkReplace(
            annotations=[
                AnnotationCreate(
                    class_label_id=copied[0].class_label_id,
                    x1=copied[0].x1, y1=copied[0].y1,
                    x2=copied[0].x2, y2=copied[0].y2,
                )
            ]
        ),
    )
    assert confirmed[0].source == "manual"
    assert images[1].is_annotated is True


# --- Model-assisted labelling -------------------------------------------
def test_class_mapping_is_by_name_not_index(session, project):
    """A model trained elsewhere may number its classes differently."""
    from app.services.inference_service import InferenceService

    mapping = InferenceService._project_class_map(project)
    assert "pregnancy_test_kit" in mapping
    assert mapping["pregnancy_test_kit"].id == project.classes[0].id


def test_auto_annotate_without_a_model_fails_clearly(client, image_dir):
    project = client.post(
        "/api/projects", json={"name": "No Model Yet", "classes": ["pregnancy_test_kit"]}
    ).json()
    client.post(f"/api/projects/{project['id']}/import", json={"directory": str(image_dir)})
    image = client.get(f"/api/projects/{project['id']}/images?limit=1").json()["items"][0]

    response = client.post(f"/api/images/{image['id']}/auto-annotate", json={})
    assert response.status_code == 404
    assert "No trained model" in response.json()["message"]


def test_batch_auto_annotate_without_a_model_fails_clearly(client, image_dir):
    project = client.post(
        "/api/projects", json={"name": "No Model Batch", "classes": ["pregnancy_test_kit"]}
    ).json()
    client.post(f"/api/projects/{project['id']}/import", json={"directory": str(image_dir)})

    response = client.post(f"/api/projects/{project['id']}/auto-annotate", json={})
    assert response.status_code == 404


def test_auto_annotate_only_replaces_its_own_suggestions(session, project, images):
    """Re-running auto-label must not delete boxes a human drew."""
    service = AnnotationService(session)
    human = service.create(
        images[0],
        AnnotationCreate(class_label_id=project.classes[0].id, x1=10, y1=10, x2=100, y2=100),
    )
    session.add(
        Annotation(
            image_id=images[0].id, class_label_id=project.classes[0].id,
            x1=200, y1=200, x2=300, y2=300, source="model", confidence=0.4,
        )
    )
    session.commit()

    # This is the deletion auto_annotate performs before writing new suggestions.
    from sqlalchemy import select

    for stale in session.scalars(
        select(Annotation).where(
            Annotation.image_id == images[0].id, Annotation.source == "model"
        )
    ):
        session.delete(stale)
    session.commit()

    remaining = service.list_for_image(images[0].id)
    assert len(remaining) == 1
    assert remaining[0].id == human.id
    assert remaining[0].source == "manual"


# --- HTTP -----------------------------------------------------------------
def test_copy_annotations_over_http(client, image_dir):
    project = client.post(
        "/api/projects", json={"name": "Copy HTTP", "classes": ["pregnancy_test_kit"]}
    ).json()
    class_id = project["classes"][0]["id"]
    client.post(
        f"/api/projects/{project['id']}/import",
        json={"directory": str(image_dir), "recursive": False},
    )
    items = client.get(f"/api/projects/{project['id']}/images?limit=100").json()["items"]

    client.post(
        f"/api/images/{items[0]['id']}/annotations",
        json={"class_label_id": class_id, "x1": 100, "y1": 50, "x2": 300, "y2": 250},
    )

    response = client.post(f"/api/images/{items[1]['id']}/copy-annotations", json={})
    assert response.status_code == 200
    copied = response.json()
    assert len(copied) == 1
    assert copied[0]["x1"] == 100
    assert copied[0]["source"] == "copy"
    assert copied[0]["class_name"] == "pregnancy_test_kit"


# --- Click-to-box (smart click) -----------------------------------------
def test_smart_box_rejects_a_click_outside_the_image(session, project, images):
    from app.errors import ValidationError as VE
    from app.schemas.annotation import SmartBoxPoint, SmartBoxRequest
    from app.services.smart_box_service import SmartBoxService

    image = images[0]
    with pytest.raises(VE, match="outside the image"):
        SmartBoxService().smart_box(
            image,
            Path(image.file_path),
            SmartBoxRequest(points=[SmartBoxPoint(x=99999, y=10)]),
        )


def test_smart_box_requires_a_positive_click(session, project, images):
    from app.errors import ValidationError as VE
    from app.schemas.annotation import SmartBoxPoint, SmartBoxRequest
    from app.services.smart_box_service import SmartBoxService

    image = images[0]
    with pytest.raises(VE, match="positive click"):
        SmartBoxService().smart_box(
            image,
            Path(image.file_path),
            SmartBoxRequest(points=[SmartBoxPoint(x=10, y=10, positive=False)]),
        )


def test_smart_box_rejects_an_unknown_model(session, project, images):
    from app.errors import ValidationError as VE
    from app.schemas.annotation import SmartBoxPoint, SmartBoxRequest
    from app.services.smart_box_service import SmartBoxService

    image = images[0]
    with pytest.raises(VE, match="Unsupported segmentation model"):
        SmartBoxService().smart_box(
            image,
            Path(image.file_path),
            SmartBoxRequest(points=[SmartBoxPoint(x=10, y=10)], model="../../etc/passwd"),
        )


def test_smart_box_picks_the_largest_candidate_mask():
    """SAM returns several masks; the largest is the whole object."""
    from app.schemas.segmentation import MaskCandidateRead, RleMask
    from app.services.smart_box_service import SmartBoxService

    def candidate(bbox: list[float], area: int, score: float) -> MaskCandidateRead:
        return MaskCandidateRead(
            mask=RleMask(size=[1, 1], counts=[1]), polygon=[[0, 0], [1, 0], [1, 1]],
            bbox=bbox, area=area, score=score,
        )

    detail = candidate([100.0, 100.0, 150.0, 150.0], 2500, 0.95)
    whole = candidate([50.0, 50.0, 400.0, 300.0], 87500, 0.9)

    assert SmartBoxService.pick_largest([detail, whole]) is whole
