"""Image import and metadata tests."""

from __future__ import annotations

import shutil

import pytest
from PIL import Image as PILImage

from app.errors import PathAccessError, ValidationError
from app.schemas.image import ImportRequest
from app.services.image_service import ImageService
from app.services.project_service import ProjectService


def test_import_finds_images_recursively(session, project, image_dir):
    result = ImageService(session).import_directory(
        project, ImportRequest(directory=str(image_dir))
    )

    assert result.imported == 13  # 12 top level + 1 nested
    assert result.failed == 0
    assert result.total_found == 13


def test_import_is_not_recursive_when_disabled(session, project, image_dir):
    result = ImageService(session).import_directory(
        project, ImportRequest(directory=str(image_dir), recursive=False)
    )
    assert result.imported == 12


def test_images_are_not_copied_into_the_app(session, project, image_dir):
    """The privacy guarantee: only the path is recorded, never the bytes."""
    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    rows, _ = images.list_images(project.id)
    for image in rows:
        assert image.file_path.startswith(str(image_dir))
        # The file still lives exactly where the user put it.
        assert (image_dir in __import__("pathlib").Path(image.file_path).parents)


def test_reimport_skips_already_registered_files(session, project, image_dir):
    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    second = images.import_directory(project, ImportRequest(directory=str(image_dir)))
    assert second.imported == 0
    assert second.skipped_existing == 13


def test_duplicate_content_is_detected(session, project, image_dir, tmp_path):
    """A byte-identical copy under a new name is skipped by default."""
    other = tmp_path / "copies"
    other.mkdir()
    shutil.copy2(image_dir / "image_000.jpg", other / "renamed.jpg")

    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    result = images.import_directory(project, ImportRequest(directory=str(other)))
    assert result.imported == 0
    assert result.skipped_duplicates == 1


def test_corrupted_file_is_reported_not_fatal(session, project, tmp_path):
    directory = tmp_path / "mixed"
    directory.mkdir()
    PILImage.new("RGB", (100, 100)).save(directory / "good.jpg")
    (directory / "broken.jpg").write_bytes(b"this is not an image")

    result = ImageService(session).import_directory(
        project, ImportRequest(directory=str(directory))
    )
    assert result.imported == 1
    assert result.failed == 1
    assert "broken.jpg" in result.errors[0]


def test_unsupported_extensions_are_ignored(session, project, tmp_path):
    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "notes.txt").write_text("not an image")
    (directory / "video.mp4").write_bytes(b"\x00\x00")
    PILImage.new("RGB", (50, 50)).save(directory / "photo.png")

    result = ImageService(session).import_directory(
        project, ImportRequest(directory=str(directory))
    )
    assert result.total_found == 1
    assert result.imported == 1


def test_missing_directory_is_rejected(session, project):
    with pytest.raises(ValidationError):
        ImageService(session).import_directory(
            project, ImportRequest(directory="/nonexistent/path/xyz")
        )


def test_import_outside_allowlist_is_blocked(session, project, image_dir, monkeypatch, tmp_path):
    """ALLOWED_IMPORT_ROOTS narrows which folders the app may read."""
    from app.config import get_settings

    monkeypatch.setenv("ALLOWED_IMPORT_ROOTS", str(tmp_path / "only-here"))
    get_settings.cache_clear()
    try:
        with pytest.raises(PathAccessError):
            ImageService(session).import_directory(
                project, ImportRequest(directory=str(image_dir))
            )
    finally:
        get_settings.cache_clear()


def test_dimensions_are_recorded(session, project, image_dir):
    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    rows, _ = images.list_images(project.id, search="image_000")
    assert (rows[0].width, rows[0].height) == (640, 480)


def test_neighbours_drive_next_previous_navigation(session, project, image_dir):
    images = ImageService(session)
    images.import_directory(
        project, ImportRequest(directory=str(image_dir), recursive=False)
    )
    session.commit()

    rows, _ = images.list_images(project.id, limit=100)
    first, second, last = rows[0], rows[1], rows[-1]

    assert images.neighbours(first)["previous_id"] is None
    assert images.neighbours(first)["next_id"] == second.id
    assert images.neighbours(last)["next_id"] is None


def test_stats_track_annotation_progress(session, annotated_project):
    stats = ProjectService(session).stats(annotated_project.id)
    assert stats.total_images == 13
    assert stats.annotated_images == 13
    assert stats.unannotated_images == 0
    assert stats.total_annotations == 13
    assert stats.completion_percent == 100.0
