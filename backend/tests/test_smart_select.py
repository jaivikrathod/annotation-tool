"""Smart Select: masks, polygons, the segmentation API and persistence.

A deterministic fake engine stands in for SAM in most tests, so the suite is
fast and needs no weights. The tests at the bottom run the real models when
their weights are already on disk, and skip otherwise.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.errors import InferenceError
from app.schemas.image import ImportRequest
from app.schemas.segmentation import SegmentRequest
from app.services.image_service import ImageService
from app.services.segmentation import manager
from app.services.segmentation.base import (
    BoxPrompt,
    MaskCandidate,
    SegmentationEngine,
    SegmentationPrompt,
)
from app.utils.masks import decode_rle, encode_rle, mask_bbox, mask_to_polygon
from app.utils.polygons import polygon_bbox, remap_polygon, validate_polygon
from app.utils.yolo import parse_label_line, pixel_polygon_to_yolo, yolo_polygon_to_pixel

REPO_WEIGHTS = Path(__file__).resolve().parents[2] / "data" / "weights"


# --- Pure helpers ---------------------------------------------------------
def test_rle_round_trips_arbitrary_masks():
    rng = np.random.default_rng(0)
    for shape in [(1, 1), (3, 7), (48, 64)]:
        mask = rng.random(shape) > 0.5
        rle = encode_rle(mask)
        assert rle["size"] == list(shape)
        assert np.array_equal(decode_rle(rle), mask)


def test_rle_is_row_major_and_starts_with_a_zero_run():
    mask = np.array([[1, 1, 0], [0, 0, 1]], dtype=bool)
    assert encode_rle(mask)["counts"] == [0, 2, 3, 1]


@pytest.mark.parametrize(
    "rle, message",
    [
        ({"size": [2, 2], "counts": [1, 1]}, "expected 4"),
        ({"size": [2, 2], "counts": [5, -1]}, "negative"),
        ({"size": [0, 2], "counts": []}, "positive"),
        ({"size": [2], "counts": [4]}, "height, width"),
    ],
)
def test_malformed_rle_is_rejected(rle, message):
    with pytest.raises(ValueError, match=message):
        decode_rle(rle)


def test_polygon_of_a_rectangle_matches_the_mask_exactly():
    mask = np.zeros((100, 120), dtype=bool)
    mask[20:60, 30:90] = True

    traced = mask_to_polygon(mask)

    assert traced is not None
    assert traced.parts == 1
    assert traced.area == 40 * 60
    # Traced on pixel corners, so the outline's bounds equal the mask's.
    assert polygon_bbox(traced.polygon) == (30.0, 20.0, 90.0, 60.0) == mask_bbox(mask)
    assert len(traced.polygon) == 4


def test_a_single_pixel_still_becomes_a_valid_polygon():
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, 5] = True
    traced = mask_to_polygon(mask)
    assert traced is not None
    assert polygon_bbox(traced.polygon) == (5.0, 5.0, 6.0, 6.0)


def test_polygon_keeps_the_largest_region_and_reports_the_parts():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:20, 10:20] = True
    mask[40:90, 40:90] = True

    traced = mask_to_polygon(mask)

    assert traced is not None
    assert traced.parts == 2
    assert polygon_bbox(traced.polygon) == (40.0, 40.0, 90.0, 90.0)


def test_an_empty_mask_has_no_polygon():
    assert mask_to_polygon(np.zeros((5, 5), dtype=bool)) is None


def test_polygon_vertex_count_is_capped_even_with_zero_tolerance():
    yy, xx = np.mgrid[:400, :400]
    radius = 150 + 30 * np.sin(np.arctan2(yy - 200, xx - 200) * 40)
    mask = np.hypot(yy - 200, xx - 200) < radius

    traced = mask_to_polygon(mask, tolerance=0.0, max_points=50)

    assert traced is not None
    assert 3 <= len(traced.polygon) <= 50


def test_remap_polygon_follows_a_move_and_a_resize():
    polygon = [[10.0, 10.0], [30.0, 10.0], [20.0, 30.0]]
    moved = remap_polygon(polygon, (10, 10, 30, 30), (110, 210, 150, 250))
    assert moved == [[110.0, 210.0], [150.0, 210.0], [130.0, 250.0]]


@pytest.mark.parametrize(
    "polygon",
    [
        [[0, 0], [1, 1]],
        [[0, 0], [1], [2, 2]],
        [[0, 0], [1, float("nan")], [2, 2]],
    ],
)
def test_invalid_polygons_are_rejected(polygon):
    with pytest.raises(ValueError):
        validate_polygon(polygon)


def test_yolo_polygon_labels_round_trip():
    polygon = [[100.0, 50.0], [300.0, 80.0], [250.0, 400.0]]

    line = pixel_polygon_to_yolo(polygon, 2, 640, 480).to_line()
    parsed = parse_label_line(line)

    assert line.startswith("2 ") and len(line.split()) == 7
    assert parsed.class_id == 2
    assert np.allclose(yolo_polygon_to_pixel(parsed, 640, 480), polygon, atol=1e-3)
    # The box fields are the polygon's bounds, so box-only code keeps working.
    assert parsed.center_x == pytest.approx(200 / 640)
    assert parsed.width == pytest.approx(200 / 640)


def test_box_labels_still_parse_as_boxes():
    parsed = parse_label_line("0 0.5 0.5 0.2 0.1")
    assert parsed.polygon is None
    assert yolo_polygon_to_pixel(parsed, 10, 10) is None


# --- A deterministic engine ----------------------------------------------
class FakeEngine(SegmentationEngine):
    """Stands in for SAM: returns a rectangle around the prompt."""

    def __init__(self) -> None:
        super().__init__("sam2.1_t.pt", "cpu")
        self.encodes = 0
        self.prompts: list[SegmentationPrompt] = []
        self.result = None  # optional callable (height, width) -> candidates
        self._shapes: dict[str, tuple[int, int]] = {}
        self._current: str | None = None

    @property
    def family(self) -> str:
        return "Fake SAM"

    @property
    def loaded(self) -> bool:
        return True

    def load(self) -> None:
        pass

    def set_image(self, key, loader) -> bool:
        self._current = key
        if key in self._shapes:
            return True
        image = loader()
        self.encodes += 1
        self._shapes[key] = image.shape[:2]
        return False

    def predict(self, prompt: SegmentationPrompt) -> list[MaskCandidate]:
        self.prompts.append(prompt)
        assert self._current is not None
        height, width = self._shapes[self._current]
        if self.result is not None:
            return self.result(height, width)

        mask = np.zeros((height, width), dtype=bool)
        if prompt.box is not None:
            b = prompt.box
            mask[int(b.y1):int(b.y2), int(b.x1):int(b.x2)] = True
        else:
            p = next(point for point in prompt.points if point.positive)
            mask[max(0, int(p.y) - 40):int(p.y) + 40, max(0, int(p.x) - 50):int(p.x) + 50] = True
        for point in prompt.points:
            if not point.positive:
                y, x = int(point.y), int(point.x)
                mask[max(0, y - 10):y + 10, max(0, x - 10):x + 10] = False

        if not prompt.multimask:
            return [MaskCandidate(mask, 0.9)]
        part = np.zeros_like(mask)
        ys, xs = np.nonzero(mask)
        part[ys.min():ys.min() + 10, xs.min():xs.min() + 10] = True
        return [
            MaskCandidate(part, 0.5),                     # a detail
            MaskCandidate(mask, 0.95),                    # the object
            MaskCandidate(mask.copy(), 0.8),              # a duplicate
            MaskCandidate(np.zeros_like(mask), 0.99),     # nothing
        ]


@pytest.fixture
def fake_engine():
    engine = FakeEngine()
    manager.set_engine_override(engine)
    yield engine
    manager.set_engine_override(None)


@pytest.fixture
def images(session, project, image_dir):
    """640x480 photos with a white rectangle at x 200-400, y 150-300."""
    service = ImageService(session)
    service.import_directory(project, ImportRequest(directory=str(image_dir), recursive=False))
    session.commit()
    rows, _ = service.list_images(project.id, limit=100)
    return rows


def segment(client, **body):
    return client.post("/api/ai/segment", json=body)


# --- Segmentation API -----------------------------------------------------
def test_a_click_returns_ranked_full_resolution_candidates(client, images, fake_engine):
    response = segment(client, image_id=images[0].id, points=[{"x": 300, "y": 225}])

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["width"], body["height"]) == (640, 480)
    # The empty and the duplicate masks are dropped; the best score is first.
    assert [c["score"] for c in body["candidates"]] == [0.95, 0.5]
    assert body["best_index"] == 0

    best = body["candidates"][0]
    mask = decode_rle(best["mask"])
    assert mask.shape == (480, 640)
    assert best["bbox"] == [250.0, 185.0, 350.0, 265.0]
    assert polygon_bbox(best["polygon"]) == tuple(best["bbox"])
    assert best["area"] == int(mask.sum()) == 100 * 80
    # One click is ambiguous, so alternatives were requested.
    assert fake_engine.prompts[-1].multimask is True


def test_the_image_is_encoded_once_then_reused(client, images, fake_engine):
    bodies = [
        segment(client, image_id=images[0].id, points=[{"x": 300, "y": 225}]).json()
        for _ in range(3)
    ]
    assert fake_engine.encodes == 1
    assert [b["embedding_cached"] for b in bodies] == [False, True, True]


def test_negative_points_and_extra_clicks_reach_the_model(client, images, fake_engine):
    response = segment(
        client,
        image_id=images[0].id,
        points=[{"x": 300, "y": 225}, {"x": 260, "y": 200, "positive": False}],
    )

    assert response.status_code == 200, response.text
    prompt = fake_engine.prompts[-1]
    assert [point.positive for point in prompt.points] == [True, False]
    # A specific prompt is not ambiguous: one best mask, no alternatives.
    assert prompt.multimask is False
    mask = decode_rle(response.json()["candidates"][0]["mask"])
    assert mask[225, 300] and not mask[200, 260]


def test_a_box_prompt_in_any_corner_order(client, images, fake_engine):
    response = segment(
        client, image_id=images[0].id, box={"x1": 400, "y1": 300, "x2": 200, "y2": 150}
    )

    assert response.status_code == 200, response.text
    assert fake_engine.prompts[-1].box == BoxPrompt(200, 150, 400, 300)
    assert response.json()["candidates"][0]["bbox"] == [200.0, 150.0, 400.0, 300.0]


@pytest.mark.parametrize(
    "body, fragment",
    [
        ({"points": [{"x": 9999, "y": 10}]}, "outside the image"),
        ({"points": []}, "Click on the object"),
        ({"points": [{"x": 10, "y": 10, "positive": False}]}, "positive point"),
        ({"points": [{"x": -5, "y": 10}]}, "greater than or equal"),
        ({"box": {"x1": 10, "y1": 10, "x2": 11, "y2": 11}}, "too small"),
        ({"box": {"x1": 700, "y1": 10, "x2": 800, "y2": 50}}, "outside the image"),
        ({"points": [{"x": 10, "y": 10}], "model": "../../etc/passwd"}, "Unsupported segmentation model"),
    ],
)
def test_invalid_prompts_get_readable_errors(client, images, fake_engine, body, fragment):
    response = segment(client, image_id=images[0].id, **body)

    assert response.status_code == 422
    assert fragment in response.json()["message"]
    assert "Traceback" not in response.text
    assert fake_engine.prompts == []


def test_an_unknown_image_is_404(client, fake_engine):
    response = segment(client, image_id=999_999, points=[{"x": 1, "y": 1}])
    assert response.status_code == 404


def test_no_object_found_is_a_distinct_error(client, images, fake_engine):
    fake_engine.result = lambda h, w: [MaskCandidate(np.zeros((h, w), dtype=bool), 0.9)]
    response = segment(client, image_id=images[0].id, points=[{"x": 300, "y": 225}])

    assert response.status_code == 422
    assert response.json()["code"] == "no_object_found"


def test_model_failures_become_clean_json(client, images, fake_engine):
    def explode(_h, _w):
        raise InferenceError("Smart Select could not segment the image.", detail="CUDA error")

    fake_engine.result = explode
    response = segment(client, image_id=images[0].id, points=[{"x": 300, "y": 225}])

    assert response.status_code == 400
    assert response.json()["code"] == "inference_error"
    assert "Traceback" not in response.text


def test_missing_weights_without_download_is_a_503(client, images):
    response = segment(client, image_id=images[0].id, points=[{"x": 300, "y": 225}])

    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "model_unavailable"
    assert "not installed" in body["message"]


def test_a_missing_image_file_is_reported(client, images, fake_engine):
    Path(images[1].file_path).unlink()
    response = segment(client, image_id=images[1].id, points=[{"x": 300, "y": 225}])

    # Same contract as the image endpoints: a vanished file is "not found".
    assert response.status_code == 404
    assert response.json()["message"]
    assert fake_engine.prompts == []


def test_an_unreadable_image_is_reported(client, images, fake_engine):
    Path(images[2].file_path).write_bytes(b"this is not an image")
    response = segment(client, image_id=images[2].id, points=[{"x": 300, "y": 225}])

    assert response.status_code == 422
    assert response.json()["code"] == "image_load_failed"


def test_a_busy_engine_gives_up_with_a_message(client, images, fake_engine, monkeypatch):
    monkeypatch.setattr(manager, "LOCK_TIMEOUT_SECONDS", 0.05)
    manager._INFERENCE_LOCK.acquire()
    try:
        response = segment(client, image_id=images[0].id, points=[{"x": 300, "y": 225}])
    finally:
        manager._INFERENCE_LOCK.release()

    assert response.status_code == 503
    assert "busy" in response.json()["message"]


def test_concurrent_requests_never_run_the_model_in_parallel(images, fake_engine):
    from app.services.segmentation_service import run_segmentation

    active = peak = 0
    guard = threading.Lock()
    original = fake_engine.predict

    def slow_predict(prompt):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        try:
            return original(prompt)
        finally:
            with guard:
                active -= 1

    fake_engine.predict = slow_predict
    image = images[0]
    results: list[int] = []

    def worker() -> None:
        response = run_segmentation(
            image,
            Path(image.file_path),
            SegmentRequest(image_id=image.id, points=[{"x": 300, "y": 225}]),
        )
        results.append(len(response.candidates))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(results) == 4
    assert peak == 1


def test_the_legacy_smart_box_endpoint_runs_on_the_new_engine(client, images, fake_engine):
    response = client.post(
        f"/api/images/{images[0].id}/smart-box", json={"points": [{"x": 300, "y": 225}]}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["x1"], body["y1"], body["x2"], body["y2"]) == (250.0, 185.0, 350.0, 265.0)


# --- Polygonize -------------------------------------------------------------
def test_polygonize_a_hand_edited_mask(client, images):
    mask = np.zeros((480, 640), dtype=bool)
    mask[100:200, 150:350] = True
    mask[150:160, 340:350] = False  # an eraser nick

    response = client.post(
        "/api/ai/polygonize", json={"image_id": images[0].id, "mask": encode_rle(mask)}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["bbox"] == [150.0, 100.0, 350.0, 200.0]
    assert body["area"] == int(mask.sum())
    assert body["parts"] == 1


@pytest.mark.parametrize(
    "mask, fragment",
    [
        ({"size": [10, 10], "counts": [100]}, "but the image is"),
        ({"size": [480, 640], "counts": [5]}, "malformed"),
        ({"size": [480, 640], "counts": [480 * 640]}, "empty"),
    ],
)
def test_polygonize_rejects_bad_masks(client, images, mask, fragment):
    response = client.post("/api/ai/polygonize", json={"image_id": images[0].id, "mask": mask})

    assert response.status_code == 422
    assert fragment in response.json()["message"]


# --- Status and startup -----------------------------------------------------
def test_status_reports_the_model_and_device(client):
    body = client.get("/api/ai/status").json()

    assert body["model"] == "sam2.1_t.pt"
    assert body["model_family"] == "SAM 2.1"
    assert body["device"] == "cpu" or body["device"].startswith(("cuda", "mps"))
    assert body["loaded"] is False
    assert body["weights_present"] is False

    info = client.get("/api/system/info").json()
    assert info["smart_select"]["model"] == "sam2.1_t.pt"


def test_preload_never_downloads_or_runs_when_disabled(monkeypatch):
    from app.config import get_settings

    # Disabled by the test environment.
    assert manager.preload_in_background() is None

    # Enabled, but the weights are not on disk: skipped rather than downloaded.
    monkeypatch.setenv("SMART_SELECT_PRELOAD", "true")
    get_settings.cache_clear()
    assert manager.preload_in_background() is None


# --- Persistence: the accepted mask becomes a normal annotation -----------
def test_smart_select_to_saved_annotation_round_trip(client, images, project, fake_engine):
    """Open image -> click -> mask -> refine -> class -> accept -> save -> reload."""
    image = images[0]
    class_id = project.classes[0].id

    candidates = segment(client, image_id=image.id, points=[{"x": 300, "y": 225}]).json()
    mask = decode_rle(candidates["candidates"][0]["mask"])
    mask[185:195, 250:260] = False  # the user erases a corner

    traced = client.post(
        "/api/ai/polygonize", json={"image_id": image.id, "mask": encode_rle(mask)}
    ).json()
    x1, y1, x2, y2 = traced["bbox"]

    saved = client.put(
        f"/api/images/{image.id}/annotations",
        json={
            "annotations": [
                {"class_label_id": class_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                 "polygon": traced["polygon"]}
            ],
            "mark_reviewed": True,
        },
    )
    assert saved.status_code == 200, saved.text

    reloaded = client.get(f"/api/images/{image.id}/annotations").json()
    assert len(reloaded) == 1
    annotation = reloaded[0]
    assert annotation["polygon"] == traced["polygon"]
    assert (annotation["x1"], annotation["y1"], annotation["x2"], annotation["y2"]) == (x1, y1, x2, y2)
    assert annotation["class_name"] == "pregnancy_test_kit"
    assert client.get(f"/api/images/{image.id}").json()["is_annotated"] is True
    # Detection export is unchanged: the box is the outline's bounds.
    assert len(client.get(f"/api/images/{image.id}/yolo").json()["lines"][0].split()) == 5


def test_the_polygon_defines_the_box_and_is_clipped(client, images, project):
    image = images[0]
    response = client.post(
        f"/api/images/{image.id}/annotations",
        json={
            "class_label_id": project.classes[0].id,
            "x1": 0, "y1": 0, "x2": 5, "y2": 5,  # stale box, ignored
            "polygon": [[600, 100], [700, 100], [650, 200]],
        },
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert (body["x1"], body["y1"], body["x2"], body["y2"]) == (600.0, 100.0, 640.0, 200.0)
    assert max(point[0] for point in body["polygon"]) == 640.0


def test_moving_a_segmentation_box_carries_its_outline(client, images, project):
    created = client.post(
        f"/api/images/{images[0].id}/annotations",
        json={
            "class_label_id": project.classes[0].id, "x1": 0, "y1": 0, "x2": 0, "y2": 0,
            "polygon": [[100, 100], [200, 100], [150, 200]],
        },
    ).json()

    moved = client.put(
        f"/api/annotations/{created['id']}",
        json={"x1": 110, "y1": 120, "x2": 210, "y2": 220},
    )

    assert moved.status_code == 200, moved.text
    assert moved.json()["polygon"] == [[110.0, 120.0], [210.0, 120.0], [160.0, 220.0]]


def test_an_invalid_polygon_is_rejected(client, images, project):
    response = client.post(
        f"/api/images/{images[0].id}/annotations",
        json={
            "class_label_id": project.classes[0].id, "x1": 0, "y1": 0, "x2": 10, "y2": 10,
            "polygon": [[1, 1], [5, 5]],
        },
    )
    assert response.status_code == 422
    assert "Invalid polygon" in response.json()["message"]


def test_plain_boxes_carry_no_polygon(client, images, project):
    response = client.post(
        f"/api/images/{images[0].id}/annotations",
        json={"class_label_id": project.classes[0].id, "x1": 10, "y1": 10, "x2": 50, "y2": 50},
    )
    assert response.status_code == 201
    assert response.json()["polygon"] is None


def test_segment_datasets_export_polygons_and_reimport_them(session, project, images):
    from app.schemas.annotation import AnnotationCreate
    from app.schemas.dataset import DatasetGenerateRequest, YoloImportRequest
    from app.schemas.project import ProjectCreate
    from app.services.annotation_service import AnnotationService
    from app.services.dataset_service import DatasetService
    from app.services.project_service import ProjectService

    class_id = project.classes[0].id
    annotations = AnnotationService(session)
    triangle = [[100.0, 100.0], [300.0, 120.0], [200.0, 400.0]]
    annotations.create(
        images[0],
        AnnotationCreate(class_label_id=class_id, x1=0, y1=0, x2=1, y2=1, polygon=triangle),
    )
    annotations.create(
        images[1], AnnotationCreate(class_label_id=class_id, x1=10, y1=20, x2=110, y2=220)
    )
    session.commit()

    dataset = DatasetService(session).generate(
        project,
        DatasetGenerateRequest(label_format="segment", include_background_images=False),
    )
    session.commit()

    root = Path(dataset.root_path)
    lines = [
        line
        for label in root.glob("labels/*/*.txt")
        for line in label.read_text().splitlines()
        if line.strip()
    ]
    # A triangle and a rectangle. With only two images the small-dataset
    # fallback may place one in both train and val, so compare as a set.
    assert {len(line.split()) for line in lines} == {7, 9}
    assert dataset.config["label_format"] == "segment"
    assert dataset.config["validation"]["ok"] is True

    other = ProjectService(session).create_project(
        ProjectCreate(name="Reimport", classes=["pregnancy_test_kit"])
    )
    session.commit()
    result = DatasetService(session).import_yolo_dataset(
        other, YoloImportRequest(directory=str(root))
    )
    session.commit()
    assert result.imported_annotations >= 2

    from app.models import Annotation

    polygons = [
        row.polygon for row in session.query(Annotation).all()
        if row.source == "import" and row.polygon and len(row.polygon) == 3
    ]
    assert polygons and np.allclose(polygons[0], triangle, atol=0.01)


def test_existing_databases_gain_the_polygon_column(tmp_path):
    from app import database

    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE annotations (id INTEGER PRIMARY KEY, image_id INTEGER, "
        "class_label_id INTEGER, x1 FLOAT, y1 FLOAT, x2 FLOAT, y2 FLOAT, "
        "source VARCHAR(20), confidence FLOAT, created_at DATETIME, updated_at DATETIME)"
    )
    connection.execute(
        "INSERT INTO annotations (image_id, class_label_id, x1, y1, x2, y2, source) "
        "VALUES (1, 1, 0, 0, 5, 5, 'manual')"
    )
    connection.commit()
    connection.close()

    database.init_db(path)

    connection = sqlite3.connect(path)
    columns = [row[1] for row in connection.execute("PRAGMA table_info(annotations)")]
    count = connection.execute("SELECT COUNT(*) FROM annotations").fetchone()[0]
    connection.close()
    assert "polygon" in columns
    assert count == 1  # the existing annotation survived


# --- The real models (skipped unless their weights are already on disk) ---
def _real_model_available(model: str) -> bool:
    try:
        import ultralytics  # noqa: F401
    except Exception:
        return False
    return (REPO_WEIGHTS / model).is_file()


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@pytest.fixture
def real_model(monkeypatch):
    from app.config import get_settings

    def use(device: str) -> None:
        monkeypatch.setenv("PRETRAINED_WEIGHTS_DIR", str(REPO_WEIGHTS))
        monkeypatch.setenv("SMART_SELECT_DEVICE", device)
        get_settings.cache_clear()

    yield use
    manager.reset()
    get_settings.cache_clear()


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.logical_and(a, b).sum() / np.logical_or(a, b).sum())


def _run_real_model(client, images, model: str, expected_device: str) -> None:
    image = images[0]
    truth = np.zeros((480, 640), dtype=bool)
    truth[150:300, 200:400] = True

    clicked = segment(client, image_id=image.id, points=[{"x": 300, "y": 225}], model=model)
    assert clicked.status_code == 200, clicked.text
    body = clicked.json()
    assert body["device"].startswith(expected_device)
    assert body["embedding_cached"] is False
    assert max(_iou(decode_rle(c["mask"]), truth) for c in body["candidates"]) > 0.8

    boxed = segment(
        client, image_id=image.id, model=model,
        box={"x1": 190, "y1": 140, "x2": 410, "y2": 310},
    )
    assert boxed.status_code == 200, boxed.text
    assert boxed.json()["embedding_cached"] is True
    assert _iou(decode_rle(boxed.json()["candidates"][0]["mask"]), truth) > 0.9

    refined = segment(
        client, image_id=image.id, model=model,
        points=[{"x": 300, "y": 225}, {"x": 50, "y": 50, "positive": False}],
    )
    assert refined.status_code == 200, refined.text
    assert not decode_rle(refined.json()["candidates"][0]["mask"])[50, 50]


@pytest.mark.slow
@pytest.mark.parametrize("model", ["mobile_sam.pt", "sam2.1_t.pt"])
def test_real_model_on_cpu(client, images, real_model, model):
    if not _real_model_available(model):
        pytest.skip(f"{model} is not in data/weights")
    real_model("cpu")
    _run_real_model(client, images, model, "cpu")


@pytest.mark.slow
def test_real_model_on_gpu(client, images, real_model):
    model = "mobile_sam.pt"
    if not _cuda_available():
        pytest.skip("No CUDA GPU on this machine")
    if not _real_model_available(model):
        pytest.skip(f"{model} is not in data/weights")
    real_model("cuda")
    _run_real_model(client, images, model, "cuda")
