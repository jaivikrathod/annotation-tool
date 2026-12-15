"""Project task types, settings, image attributes, templates and interchange."""

from __future__ import annotations

import csv
import json
import sqlite3
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image as PILImage

# --- Helpers -----------------------------------------------------------


def _create(client, **body):
    body.setdefault("name", "Project")
    response = client.post("/api/projects", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def _import(client, project_id, directory):
    response = client.post(
        f"/api/projects/{project_id}/import", json={"directory": str(directory)}
    )
    assert response.status_code == 200, response.text
    return client.get(f"/api/projects/{project_id}/images?limit=100").json()["items"]


def _label(client, image, class_id, **geometry):
    body = {"class_label_id": class_id, "x1": 10, "y1": 10, "x2": 100, "y2": 100, **geometry}
    response = client.put(f"/api/images/{image['id']}/annotations", json={"annotations": [body]})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def photo_dir(tmp_path) -> Path:
    directory = tmp_path / "photos"
    directory.mkdir()
    for index in range(10):
        PILImage.new("RGB", (200, 100), color=(index * 25, 50, 90)).save(
            directory / f"photo_{index:02d}.jpg"
        )
    return directory


# --- Task type and settings -------------------------------------------


def test_new_projects_default_to_detection_with_task_defaults(client):
    project = _create(client)
    assert project["task"] == "detect"
    assert project["settings"]["imgsz"] == 640
    assert project["settings"]["split"] == {"train": 0.7, "val": 0.2, "test": 0.1}
    assert project["attribute_schema"] == []


def test_classification_projects_default_to_224px(client):
    project = _create(client, task="classify", classes=["cat", "dog"])
    assert project["task"] == "classify"
    assert project["settings"]["imgsz"] == 224


def test_settings_can_be_updated(client):
    project = _create(client)
    response = client.patch(
        f"/api/projects/{project['id']}",
        json={"settings": {"model_size": "small", "imgsz": 960, "epochs": 30,
                           "split": {"train": 0.8, "val": 0.2, "test": 0.0}}},
    )
    assert response.status_code == 200, response.text
    settings = response.json()["settings"]
    assert (settings["model_size"], settings["imgsz"], settings["epochs"]) == ("small", 960, 30)


def test_invalid_split_settings_are_rejected(client):
    project = _create(client)
    response = client.patch(
        f"/api/projects/{project['id']}",
        json={"settings": {"split": {"train": 0.5, "val": 0.2, "test": 0.1}}},
    )
    assert response.status_code == 422


def test_task_switch_rules(client, photo_dir):
    project = _create(client, classes=["thing"])
    pid = project["id"]
    # Empty project: any switch is allowed.
    assert client.patch(f"/api/projects/{pid}", json={"task": "classify"}).status_code == 200
    assert client.patch(f"/api/projects/{pid}", json={"task": "detect"}).status_code == 200

    images = _import(client, pid, photo_dir)
    _label(client, images[0], project["classes"][0]["id"])

    # Boxes convert to polygons and back, so detect <-> segment stays allowed.
    assert client.patch(f"/api/projects/{pid}", json={"task": "segment"}).status_code == 200
    assert client.patch(f"/api/projects/{pid}", json={"task": "detect"}).status_code == 200
    # Classification labels mean something else: blocked once labelled.
    blocked = client.patch(f"/api/projects/{pid}", json={"task": "classify"})
    assert blocked.status_code == 409
    assert "cannot switch" in blocked.json()["message"]


def test_model_options_follow_the_task(client):
    detect = client.get("/api/system/models").json()
    segment = client.get("/api/system/models?task=segment").json()
    classify = client.get("/api/system/models?task=classify").json()
    assert detect[0]["weights"].endswith("n.pt")
    assert segment[0]["weights"].endswith("n-seg.pt")
    assert classify[0]["weights"].endswith("n-cls.pt")


def test_resolve_weights_per_task():
    from app.utils.model_registry import resolve_weights

    assert resolve_weights("nano", "detect") == "yolo11n.pt"
    assert resolve_weights("small", "segment") == "yolo11s-seg.pt"
    assert resolve_weights("nano", "classify") == "yolo11n-cls.pt"


# --- Templates ---------------------------------------------------------


def test_templates_are_listed(client):
    templates = {t["key"]: t for t in client.get("/api/projects/templates").json()}
    assert {"pregnancy-test", "defect-inspection", "photo-quality"} <= set(templates)
    assert templates["photo-quality"]["task"] == "classify"


def test_project_from_template_with_overrides(client):
    project = _create(client, name="Kits", template="pregnancy-test")
    assert project["task"] == "detect"
    assert [c["name"] for c in project["classes"]] == ["pregnancy_test", "window", "paper"]
    assert project["attribute_schema"][0]["key"] == "result"

    custom = _create(client, name="Kits 2", template="pregnancy-test", classes=["kit"])
    assert [c["name"] for c in custom["classes"]] == ["kit"]
    assert custom["attribute_schema"][0]["key"] == "result"


def test_unknown_template_is_rejected(client):
    response = client.post("/api/projects", json={"name": "X", "template": "nope"})
    assert response.status_code == 422


# --- Image attributes --------------------------------------------------

RESULT_SCHEMA = [
    {"key": "result", "type": "select", "options": ["positive", "negative"], "required": True},
    {"key": "note", "type": "text"},
    {"key": "count", "type": "number"},
    {"key": "blurry", "type": "boolean"},
]


def test_attribute_values_are_validated_and_normalised(client, photo_dir):
    project = _create(client, classes=["kit"], attribute_schema=RESULT_SCHEMA)
    image = _import(client, project["id"], photo_dir)[0]

    response = client.patch(
        f"/api/images/{image['id']}",
        json={"attributes": {"result": "positive", "note": "  faint  ", "count": "2",
                             "blurry": False}},
    )
    assert response.status_code == 200, response.text
    assert response.json()["attributes"] == {
        "result": "positive", "note": "faint", "count": 2, "blurry": False,
    }

    bad_option = client.patch(f"/api/images/{image['id']}", json={"attributes": {"result": "maybe"}})
    assert bad_option.status_code == 422
    unknown = client.patch(f"/api/images/{image['id']}", json={"attributes": {"colour": "red"}})
    assert unknown.status_code == 422


def test_attribute_schema_validation(client):
    duplicate = client.post(
        "/api/projects",
        json={"name": "X", "attribute_schema": [{"key": "a", "type": "text"},
                                                 {"key": "a", "type": "text"}]},
    )
    assert duplicate.status_code == 422
    one_option = client.post(
        "/api/projects",
        json={"name": "Y", "attribute_schema": [{"key": "a", "type": "select", "options": ["x"]}]},
    )
    assert one_option.status_code == 422


def test_missing_required_attribute_is_a_validation_warning(client, photo_dir):
    project = _create(client, classes=["kit"], attribute_schema=RESULT_SCHEMA)
    image = _import(client, project["id"], photo_dir)[0]
    _label(client, image, project["classes"][0]["id"])

    report = client.post(f"/api/projects/{project['id']}/dataset/validate", json={}).json()
    codes = {issue["code"] for issue in report["issues"]}
    assert "missing_attribute" in codes


def test_dataset_exports_attributes_csv(client, photo_dir):
    project = _create(client, classes=["kit"], attribute_schema=RESULT_SCHEMA)
    images = _import(client, project["id"], photo_dir)
    for image in images[:4]:
        _label(client, image, project["classes"][0]["id"])
        client.patch(f"/api/images/{image['id']}", json={"attributes": {"result": "negative"}})

    dataset = client.post(f"/api/projects/{project['id']}/dataset/generate", json={}).json()
    with (Path(dataset["root_path"]) / "attributes.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert {row["result"] for row in rows} == {"negative"}
    assert all(row["image"].startswith("images/") for row in rows)


# --- Classification ----------------------------------------------------


def test_classification_label_always_covers_the_whole_image(client, photo_dir):
    project = _create(client, task="classify", classes=["day", "night"])
    image = _import(client, project["id"], photo_dir)[0]

    saved = _label(client, image, project["classes"][1]["id"], x1=5, y1=5, x2=20, y2=20)
    assert len(saved) == 1
    assert (saved[0]["x1"], saved[0]["y1"], saved[0]["x2"], saved[0]["y2"]) == (0, 0, 200, 100)

    two = client.put(
        f"/api/images/{image['id']}/annotations",
        json={"annotations": [
            {"class_label_id": c["id"], "x1": 0, "y1": 0, "x2": 10, "y2": 10}
            for c in project["classes"]
        ]},
    )
    assert two.status_code == 422

    # POSTing a label replaces the previous one rather than adding a second.
    client.post(
        f"/api/images/{image['id']}/annotations",
        json={"class_label_id": project["classes"][0]["id"], "x1": 1, "y1": 1, "x2": 5, "y2": 5},
    )
    current = client.get(f"/api/images/{image['id']}/annotations").json()
    assert [a["class_name"] for a in current] == ["day"]


def test_classification_dataset_uses_class_folders_and_stratified_split(client, photo_dir):
    project = _create(client, task="classify", classes=["day", "night", "unused"])
    images = _import(client, project["id"], photo_dir)
    day, night = project["classes"][0]["id"], project["classes"][1]["id"]
    for index, image in enumerate(images):
        _label(client, image, day if index < 5 else night)

    response = client.post(
        f"/api/projects/{project['id']}/dataset/generate",
        json={"split": {"train": 0.6, "val": 0.4, "test": 0.0}},
    )
    assert response.status_code == 200, response.text
    dataset = response.json()
    root = Path(dataset["root_path"])

    assert dataset["config"]["task"] == "classify"
    assert dataset["train_count"] + dataset["val_count"] == 10
    for split in ("train", "val", "test"):
        assert sorted(p.name for p in (root / split).iterdir()) == ["day", "night", "unused"]
    # Both classes appear in val thanks to the per-class split.
    assert any((root / "val" / "day").iterdir())
    assert any((root / "val" / "night").iterdir())
    assert not (root / "images").exists()
    assert dataset["config"]["validation"]["ok"] is True


def test_classification_import_from_class_folders(client, tmp_path):
    source = tmp_path / "sorted"
    for split, name in (("train", "cat"), ("train", "dog"), ("val", "cat")):
        folder = source / split / name
        folder.mkdir(parents=True)
        PILImage.new("RGB", (64, 64)).save(folder / f"{split}_{name}.jpg")
    PILImage.new("RGB", (64, 64)).save(source / "loose.jpg")

    project = _create(client, task="classify")
    result = client.post(
        f"/api/projects/{project['id']}/dataset/import", json={"directory": str(source)}
    ).json()
    assert result["imported_images"] == 4
    assert result["imported_annotations"] == 3
    assert sorted(result["created_classes"]) == ["cat", "dog"]


# --- Segmentation ------------------------------------------------------


def test_segmentation_dataset_writes_polygons_by_default(client, photo_dir):
    project = _create(client, task="segment", classes=["blob"])
    image = _import(client, project["id"], photo_dir)[0]
    polygon = [[20, 20], [120, 25], [110, 80], [30, 70]]
    _label(client, image, project["classes"][0]["id"], polygon=polygon)

    dataset = client.post(f"/api/projects/{project['id']}/dataset/generate", json={}).json()
    assert dataset["config"]["label_format"] == "segment"
    label_files = [p for p in Path(dataset["root_path"]).rglob("*.txt") if p.stat().st_size]
    assert label_files
    tokens = label_files[0].read_text().split()
    assert len(tokens) == 1 + 2 * len(polygon)


# --- Training configuration --------------------------------------------


def test_training_uses_the_task_checkpoint_and_dataset_dir(client, photo_dir, monkeypatch):
    from app.services.training_service import TrainingService

    monkeypatch.setattr(TrainingService, "_spawn_worker", lambda self, run: None)
    project = _create(client, task="classify", classes=["day", "night"])
    for index, image in enumerate(_import(client, project["id"], photo_dir)):
        _label(client, image, project["classes"][index % 2]["id"])

    run = client.post(
        f"/api/projects/{project['id']}/training/start",
        json={"epochs": 1, "auto_generate_dataset": True},
    )
    assert run.status_code == 200, run.text
    body = run.json()
    assert body["base_model"] == "yolo11n-cls.pt"
    assert body["imgsz"] == 224
    assert body["config"]["task"] == "classify"
    assert body["config"]["data"] == str(Path(body["config"]["data_yaml"]).parent)


# --- Prediction parsing ------------------------------------------------


class _Tensor(list):
    def tolist(self):
        return list(self)


def test_parse_classification_prediction():
    from app.services.inference_service import parse_predictions, top_classes

    result = SimpleNamespace(
        boxes=None,
        probs=SimpleNamespace(data=_Tensor([0.1, 0.7, 0.2])),
        orig_shape=(100, 200),
    )
    names = {0: "a", 1: "b", 2: "c"}
    detections = parse_predictions(result, names)
    assert len(detections) == 1
    assert detections[0].class_name == "b"
    assert (detections[0].bbox.x2, detections[0].bbox.y2) == (200, 100)
    assert [c.class_name for c in top_classes(result, names)] == ["b", "c", "a"]


def test_parse_segmentation_prediction_keeps_outlines():
    from app.services.inference_service import parse_predictions

    box = SimpleNamespace(cls=[0], conf=[0.9], xyxy=[_Tensor([1.0, 2.0, 30.0, 40.0])])
    result = SimpleNamespace(
        probs=None,
        boxes=[box],
        masks=SimpleNamespace(xy=[[(1.0, 2.0), (30.0, 2.0), (30.0, 40.0)]]),
    )
    detection = parse_predictions(result, {0: "blob"})[0]
    assert detection.polygon == [[1.0, 2.0], [30.0, 2.0], [30.0, 40.0]]


# --- Migration ---------------------------------------------------------


def test_old_database_is_migrated_and_task_inferred(tmp_path):
    """A database from before task types gains the columns; nothing is lost."""
    from app import database

    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE projects (id INTEGER PRIMARY KEY, name VARCHAR(200), description TEXT,
            slug VARCHAR(200), created_at DATETIME, updated_at DATETIME);
        CREATE TABLE images (id INTEGER PRIMARY KEY, project_id INTEGER, file_path TEXT,
            filename VARCHAR(400), width INTEGER, height INTEGER, file_size INTEGER,
            content_hash VARCHAR(64), is_annotated BOOLEAN, split VARCHAR(10),
            created_at DATETIME, updated_at DATETIME);
        CREATE TABLE annotations (id INTEGER PRIMARY KEY, image_id INTEGER,
            class_label_id INTEGER, x1 FLOAT, y1 FLOAT, x2 FLOAT, y2 FLOAT, polygon JSON,
            source VARCHAR(20), confidence FLOAT, created_at DATETIME, updated_at DATETIME);
        INSERT INTO projects VALUES (1, 'Boxes', '', 'boxes', '2026-01-01', '2026-01-01');
        INSERT INTO projects VALUES (2, 'Outlines', '', 'outlines', '2026-01-01', '2026-01-01');
        INSERT INTO images VALUES (1, 2, '/x.jpg', 'x.jpg', 10, 10, 0, '', 1, NULL,
            '2026-01-01', '2026-01-01');
        INSERT INTO annotations VALUES (1, 1, 1, 0, 0, 5, 5, '[[0,0],[5,0],[5,5]]', 'manual',
            NULL, '2026-01-01', '2026-01-01');
        """
    )
    connection.commit()
    connection.close()

    database._engine = None
    database._SessionFactory = None
    database.init_db(path)

    connection = sqlite3.connect(path)
    tasks = dict(connection.execute("SELECT name, task FROM projects").fetchall())
    attributes = connection.execute("SELECT attributes FROM images").fetchone()[0]
    connection.close()
    assert tasks == {"Boxes": "detect", "Outlines": "segment"}
    assert json.loads(attributes) == {}


# --- COCO and project packages -----------------------------------------


def test_coco_round_trip(client, photo_dir):
    source = _create(client, name="Source", task="segment", classes=["blob", "dot"],
                     attribute_schema=RESULT_SCHEMA)
    images = _import(client, source["id"], photo_dir)
    _label(client, images[0], source["classes"][0]["id"],
           polygon=[[10, 10], [60, 10], [60, 50], [10, 50]])
    _label(client, images[1], source["classes"][1]["id"])
    client.patch(f"/api/images/{images[0]['id']}", json={"attributes": {"result": "positive"}})

    response = client.get(f"/api/projects/{source['id']}/export/coco")
    assert response.status_code == 200
    document = response.json()
    assert len(document["images"]) == 10
    assert len(document["annotations"]) == 2
    assert {c["id"] for c in document["categories"]} == {1, 2}
    assert any("segmentation" in a for a in document["annotations"])

    coco_path = photo_dir / "instances.json"
    coco_path.write_text(json.dumps(document))
    target = _create(client, name="Target", task="segment", attribute_schema=RESULT_SCHEMA)
    result = client.post(
        f"/api/projects/{target['id']}/import/coco", json={"json_path": str(coco_path)}
    ).json()
    assert result["imported_images"] == 10
    assert result["imported_annotations"] == 2
    assert sorted(result["created_classes"]) == ["blob", "dot"]

    imported = client.get(f"/api/projects/{target['id']}/images?limit=100").json()["items"]
    first = next(i for i in imported if i["filename"] == images[0]["filename"])
    assert first["attributes"] == {"result": "positive"}
    outline = client.get(f"/api/images/{first['id']}/annotations").json()[0]["polygon"]
    assert outline == [[10, 10], [60, 10], [60, 50], [10, 50]]


def test_coco_is_refused_for_classification(client):
    project = _create(client, task="classify")
    assert client.get(f"/api/projects/{project['id']}/export/coco").status_code == 422


def test_project_package_round_trip(client, photo_dir, isolated_data_root):
    source = _create(client, name="Kits", template="pregnancy-test")
    images = _import(client, source["id"], photo_dir)
    _label(client, images[0], source["classes"][1]["id"])
    client.patch(f"/api/images/{images[0]['id']}",
                 json={"attributes": {"result": "negative", "date_visible": True}})

    response = client.get(f"/api/projects/{source['id']}/export/package")
    assert response.status_code == 200
    package = photo_dir.parent / "kits.zip"
    package.write_bytes(response.content)
    with zipfile.ZipFile(package) as bundle:
        names = bundle.namelist()
    assert "project.json" in names
    assert sum(n.startswith("images/") for n in names) == 10

    created = client.post(
        "/api/projects/import/package", json={"path": str(package), "name": "Kits copy"}
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["result"]["imported_images"] == 10
    assert body["result"]["imported_annotations"] == 1

    copy = client.get(f"/api/projects/{body['project_id']}").json()
    assert copy["task"] == "detect"
    assert [c["name"] for c in copy["classes"]] == ["pregnancy_test", "window", "paper"]
    assert [c["class_index"] for c in copy["classes"]] == [0, 1, 2]
    rows = client.get(f"/api/projects/{body['project_id']}/images?limit=100").json()["items"]
    labelled = next(r for r in rows if r["filename"] == images[0]["filename"])
    assert labelled["attributes"] == {"result": "negative", "date_visible": True}
    assert labelled["is_annotated"] is True
    # Extracted images live inside DATA_ROOT, not next to the original photos.
    assert str(isolated_data_root) in labelled["file_path"]

    clash = client.post("/api/projects/import/package", json={"path": str(package)})
    assert clash.status_code == 409


def test_package_import_rejects_foreign_zip(client, tmp_path):
    archive = tmp_path / "other.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("project.json", json.dumps({"format": "something-else"}))
    response = client.post("/api/projects/import/package", json={"path": str(archive)})
    assert response.status_code == 422
