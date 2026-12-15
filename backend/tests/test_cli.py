"""CLI tests.

The CLI must drive the same service layer as the API — these tests assert the
commands work, not that they re-implement anything.
"""

from __future__ import annotations

import json

from app.cli import main


def run(capsys, *argv) -> tuple[int, str]:
    code = main(list(argv))
    return code, capsys.readouterr().out


def test_info_command(capsys):
    code, out = run(capsys, "info")
    assert code == 0
    assert "data_root" in out


def test_devices_command(capsys):
    code, out = run(capsys, "devices")
    assert code == 0
    assert "cpu" in out


def test_create_project_and_list(capsys):
    code, out = run(
        capsys, "create-project", "Pregnancy Test Detection", "-c", "pregnancy_test_kit"
    )
    assert code == 0
    assert "pregnancy_test_kit" in out

    code, out = run(capsys, "list-projects")
    assert code == 0
    assert "Pregnancy Test Detection" in out


def test_import_and_validate_flow(capsys, image_dir):
    run(capsys, "create-project", "CLI Project", "-c", "pregnancy_test_kit")
    code, out = run(capsys, "import-images", "1", str(image_dir))
    assert code == 0
    assert '"imported": 13' in out

    # Validation fails while nothing is annotated — and says why.
    code, out = run(capsys, "validate-dataset", "1")
    assert code == 1


def test_generate_dataset_via_cli(capsys, image_dir):
    from app.database import session_scope
    from app.schemas.annotation import AnnotationBulkReplace, AnnotationCreate
    from app.services.annotation_service import AnnotationService
    from app.services.image_service import ImageService

    run(capsys, "create-project", "CLI Dataset", "-c", "pregnancy_test_kit")
    run(capsys, "import-images", "1", str(image_dir))

    with session_scope() as session:
        images = ImageService(session)
        annotations = AnnotationService(session)
        rows, _ = images.list_images(1, limit=100)
        for image in rows:
            annotations.replace_all(
                image,
                AnnotationBulkReplace(
                    annotations=[
                        AnnotationCreate(class_label_id=1, x1=50, y1=50, x2=250, y2=200)
                    ]
                ),
            )

    code, out = run(capsys, "validate-dataset", "1")
    assert code == 0

    code, out = run(capsys, "generate-dataset", "1", "--seed", "7")
    assert code == 0
    payload = json.loads(out.split("=== Dataset generated ===")[1])
    assert payload["train"] + payload["val"] + payload["test"] == 13
    assert payload["annotations"] == 13


def test_add_class_command(capsys):
    run(capsys, "create-project", "Classes Project")
    code, out = run(capsys, "add-class", "1", "syringe")
    assert code == 0
    assert '"class_index": 0' in out


def test_unknown_project_prints_a_clean_error(capsys):
    code = main(["add-class", "999", "x"])
    captured = capsys.readouterr()
    assert code == 1
    assert "Error:" in captured.err
    assert "Traceback" not in captured.err
