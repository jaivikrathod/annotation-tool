"""Shared pytest fixtures.

Every test runs against a throwaway ``DATA_ROOT`` in a tmp directory, so the
suite never touches the user's real projects, images or models.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image as PILImage


@pytest.fixture(autouse=True)
def isolated_data_root(tmp_path_factory, monkeypatch):
    """Point the whole application at a temporary data root."""
    root = tmp_path_factory.mktemp("data_root")
    monkeypatch.setenv("DATA_ROOT", str(root))
    monkeypatch.setenv("DATABASE_PATH", str(root / "test.db"))
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    # An empty .env in the repo root must not leak into tests.
    monkeypatch.setenv("ALLOWED_IMPORT_ROOTS", "")
    # Tests must never load or download a real segmentation model implicitly.
    monkeypatch.setenv("SMART_SELECT_PRELOAD", "false")
    monkeypatch.setenv("SMART_SELECT_ALLOW_DOWNLOAD", "false")

    from app.config import get_settings

    get_settings.cache_clear()
    settings = get_settings()
    settings.ensure_directories()

    from app import database

    database._engine = None
    database._SessionFactory = None
    database.init_db(settings.db_path)

    yield root

    from app.services.segmentation import manager

    manager.reset()
    get_settings.cache_clear()
    database._engine = None
    database._SessionFactory = None


@pytest.fixture
def session():
    """A database session bound to the isolated test database."""
    from app.database import get_session_factory

    db = get_session_factory()()
    try:
        yield db
        db.commit()
    finally:
        db.close()


@pytest.fixture
def client(isolated_data_root):
    """A FastAPI test client sharing the isolated database."""
    from fastapi.testclient import TestClient

    from app.main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def image_dir(tmp_path) -> Path:
    """A folder of small synthetic JPEGs standing in for the user's photos."""
    directory = tmp_path / "photos"
    directory.mkdir()
    for index in range(12):
        image = PILImage.new("RGB", (640, 480), color=(index * 20 % 255, 100, 150))
        # A distinct rectangle gives the detector something real to find.
        for x in range(200, 400):
            for y in range(150, 300):
                image.putpixel((x, y), (255, 255, 255))
        image.save(directory / f"image_{index:03d}.jpg", quality=90)

    nested = directory / "nested"
    nested.mkdir()
    PILImage.new("RGB", (320, 240), color=(10, 20, 30)).save(nested / "nested_001.png")
    return directory


@pytest.fixture
def project(session):
    """A project with one class, matching the README's worked example."""
    from app.schemas.project import ProjectCreate
    from app.services.project_service import ProjectService

    service = ProjectService(session)
    created = service.create_project(
        ProjectCreate(
            name="Pregnancy Test Detection",
            description="Detect pregnancy test kits",
            classes=["pregnancy_test_kit"],
        )
    )
    session.commit()
    return created


@pytest.fixture
def annotated_project(session, project, image_dir):
    """A project with images imported and every image annotated."""
    from app.schemas.annotation import AnnotationBulkReplace, AnnotationCreate
    from app.schemas.image import ImportRequest
    from app.services.annotation_service import AnnotationService
    from app.services.image_service import ImageService

    images = ImageService(session)
    images.import_directory(project, ImportRequest(directory=str(image_dir)))
    session.commit()

    annotations = AnnotationService(session)
    class_id = project.classes[0].id
    rows, _ = images.list_images(project.id, limit=100)
    for image in rows:
        annotations.replace_all(
            image,
            AnnotationBulkReplace(
                annotations=[
                    AnnotationCreate(
                        class_label_id=class_id,
                        x1=image.width * 0.3, y1=image.height * 0.3,
                        x2=image.width * 0.6, y2=image.height * 0.65,
                    )
                ]
            ),
        )
    session.commit()
    return project
