"""End-to-end API tests covering the documented workflow."""

from __future__ import annotations

import pytest


@pytest.fixture
def api_project(client):
    response = client.post(
        "/api/projects",
        json={
            "name": "Pregnancy Test Detection",
            "description": "Detect pregnancy test kits",
            "classes": ["pregnancy_test_kit"],
        },
    )
    assert response.status_code == 201
    return response.json()


def test_health_reports_offline(client):
    response = client.get("/api/system/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "offline": True}


def test_info_declares_no_external_services(client):
    privacy = client.get("/api/system/info").json()["privacy"]
    assert privacy["external_services"] == []
    assert privacy["telemetry"] is False
    assert privacy["images_leave_machine"] is False


def test_devices_endpoint_never_crashes_without_cuda(client):
    payload = client.get("/api/system/devices").json()
    assert "cpu" in [device["id"] for device in payload["devices"]]
    assert payload["recommended"]


def test_model_options_are_not_hard_coded_to_obsolete_files(client):
    options = client.get("/api/system/models").json()
    assert {option["size"] for option in options} == {"nano", "small", "medium", "large"}
    assert sum(option["is_default"] for option in options) == 1
    default = next(option for option in options if option["is_default"])
    assert default["size"] == "nano"  # smallest reasonable model


def test_create_and_list_projects(client, api_project):
    assert api_project["slug"] == "pregnancy-test-detection"
    assert api_project["classes"][0]["class_index"] == 0

    listing = client.get("/api/projects").json()
    assert len(listing) == 1
    assert listing[0]["stats"]["total_images"] == 0


def test_duplicate_project_returns_409(client, api_project):
    response = client.post("/api/projects", json={"name": api_project["name"]})
    assert response.status_code == 409
    assert response.json()["code"] == "conflict"


def test_unknown_project_returns_clean_404(client):
    response = client.get("/api/projects/4242")
    assert response.status_code == 404
    body = response.json()
    assert body["code"] == "not_found"
    assert "Traceback" not in str(body)


def test_class_management(client, api_project):
    project_id = api_project["id"]
    created = client.post(
        f"/api/projects/{project_id}/classes", json={"name": "test_strip"}
    ).json()
    assert created["class_index"] == 1

    renamed = client.patch(
        f"/api/projects/{project_id}/classes/{created['id']}", json={"name": "strip"}
    ).json()
    assert renamed["name"] == "strip"
    assert renamed["class_index"] == 1

    assert client.delete(
        f"/api/projects/{project_id}/classes/{created['id']}"
    ).status_code == 200
    assert len(client.get(f"/api/projects/{project_id}/classes").json()) == 1


def test_import_images_and_paginate(client, api_project, image_dir):
    project_id = api_project["id"]
    result = client.post(
        f"/api/projects/{project_id}/import", json={"directory": str(image_dir)}
    ).json()
    assert result["imported"] == 13

    page = client.get(f"/api/projects/{project_id}/images?limit=5").json()
    assert page["total"] == 13
    assert len(page["items"]) == 5  # the browser never receives everything


def test_import_rejects_a_missing_directory(client, api_project):
    response = client.post(
        f"/api/projects/{api_project['id']}/import", json={"directory": "/no/such/dir"}
    )
    assert response.status_code == 422
    assert "does not exist" in response.json()["message"]


def test_image_file_and_thumbnail_are_served(client, api_project, image_dir):
    project_id = api_project["id"]
    client.post(f"/api/projects/{project_id}/import", json={"directory": str(image_dir)})
    image = client.get(f"/api/projects/{project_id}/images?limit=1").json()["items"][0]

    assert client.get(f"/api/images/{image['id']}/file").status_code == 200
    thumbnail = client.get(f"/api/images/{image['id']}/thumbnail")
    assert thumbnail.status_code == 200
    assert thumbnail.headers["content-type"] == "image/jpeg"


def test_annotation_crud_over_http(client, api_project, image_dir):
    project_id = api_project["id"]
    class_id = api_project["classes"][0]["id"]
    client.post(f"/api/projects/{project_id}/import", json={"directory": str(image_dir)})
    image = client.get(f"/api/projects/{project_id}/images?limit=1").json()["items"][0]

    created = client.post(
        f"/api/images/{image['id']}/annotations",
        json={"class_label_id": class_id, "x1": 100, "y1": 50, "x2": 300, "y2": 250},
    )
    assert created.status_code == 201
    annotation = created.json()
    assert annotation["class_name"] == "pregnancy_test_kit"

    updated = client.put(
        f"/api/annotations/{annotation['id']}", json={"x1": 110, "y1": 60}
    ).json()
    assert updated["x1"] == 110

    assert client.delete(f"/api/annotations/{annotation['id']}").status_code == 200
    assert client.get(f"/api/images/{image['id']}/annotations").json() == []


def test_invalid_annotation_returns_a_readable_message(client, api_project, image_dir):
    project_id = api_project["id"]
    client.post(f"/api/projects/{project_id}/import", json={"directory": str(image_dir)})
    image = client.get(f"/api/projects/{project_id}/images?limit=1").json()["items"][0]

    response = client.post(
        f"/api/images/{image['id']}/annotations",
        json={
            "class_label_id": api_project["classes"][0]["id"],
            "x1": 100, "y1": 100, "x2": 100, "y2": 140,
        },
    )
    assert response.status_code == 422
    assert "1x1" in response.json()["message"]


def test_bulk_replace_backs_autosave(client, api_project, image_dir):
    project_id = api_project["id"]
    class_id = api_project["classes"][0]["id"]
    client.post(f"/api/projects/{project_id}/import", json={"directory": str(image_dir)})
    image = client.get(f"/api/projects/{project_id}/images?limit=1").json()["items"][0]

    saved = client.put(
        f"/api/images/{image['id']}/annotations",
        json={
            "annotations": [
                {"class_label_id": class_id, "x1": 10, "y1": 10, "x2": 100, "y2": 100},
                {"class_label_id": class_id, "x1": 200, "y1": 200, "x2": 400, "y2": 400},
            ],
            "mark_reviewed": True,
        },
    ).json()
    assert len(saved) == 2

    # Saving again replaces rather than appends.
    resaved = client.put(
        f"/api/images/{image['id']}/annotations",
        json={
            "annotations": [
                {"class_label_id": class_id, "x1": 10, "y1": 10, "x2": 100, "y2": 100}
            ]
        },
    ).json()
    assert len(resaved) == 1


def test_yolo_preview_endpoint(client, api_project, image_dir):
    project_id = api_project["id"]
    class_id = api_project["classes"][0]["id"]
    client.post(f"/api/projects/{project_id}/import", json={"directory": str(image_dir)})
    image = client.get(f"/api/projects/{project_id}/images?limit=1").json()["items"][0]
    client.post(
        f"/api/images/{image['id']}/annotations",
        json={"class_label_id": class_id, "x1": 160, "y1": 120, "x2": 480, "y2": 360},
    )

    payload = client.get(f"/api/images/{image['id']}/yolo").json()
    assert payload["filename"].endswith(".txt")
    assert payload["lines"][0].startswith("0 0.500000 0.500000")


def test_navigation_neighbours(client, api_project, image_dir):
    project_id = api_project["id"]
    client.post(
        f"/api/projects/{project_id}/import",
        json={"directory": str(image_dir), "recursive": False},
    )
    items = client.get(f"/api/projects/{project_id}/images?limit=100").json()["items"]

    first = client.get(f"/api/images/{items[0]['id']}/neighbours").json()
    assert first["previous_id"] is None
    assert first["next_id"] == items[1]["id"]


def test_full_dataset_workflow_over_http(client, api_project, image_dir):
    """Import -> annotate -> validate -> generate -> preview -> export."""
    project_id = api_project["id"]
    class_id = api_project["classes"][0]["id"]

    client.post(f"/api/projects/{project_id}/import", json={"directory": str(image_dir)})
    for image in client.get(f"/api/projects/{project_id}/images?limit=100").json()["items"]:
        client.put(
            f"/api/images/{image['id']}/annotations",
            json={
                "annotations": [
                    {
                        "class_label_id": class_id,
                        "x1": image["width"] * 0.3, "y1": image["height"] * 0.3,
                        "x2": image["width"] * 0.6, "y2": image["height"] * 0.6,
                    }
                ]
            },
        )

    stats = client.get(f"/api/projects/{project_id}/dataset/stats").json()
    assert stats["annotated_images"] == 13
    assert stats["per_class_counts"] == {"pregnancy_test_kit": 13}

    report = client.post(f"/api/projects/{project_id}/dataset/validate").json()
    assert report["ok"] is True

    dataset = client.post(
        f"/api/projects/{project_id}/dataset/generate",
        json={"split": {"train": 0.7, "val": 0.2, "test": 0.1}, "seed": 42},
    ).json()
    assert dataset["version"] == "v1"
    assert dataset["train_count"] + dataset["val_count"] + dataset["test_count"] == 13

    on_disk = client.post(
        f"/api/projects/{project_id}/dataset/validate?dataset_id={dataset['id']}"
    ).json()
    assert on_disk["ok"] is True

    preview = client.get(f"/api/projects/{project_id}/dataset/preview?count=3").json()
    assert len(preview) == 3

    export = client.get(f"/api/datasets/{dataset['id']}/export")
    assert export.status_code == 200
    assert export.headers["content-type"] == "application/zip"


def test_training_without_a_dataset_fails_cleanly(client, api_project):
    response = client.post(
        f"/api/projects/{api_project['id']}/training/start", json={"epochs": 1}
    )
    assert response.status_code == 400
    assert "No dataset" in response.json()["message"]


def test_inference_without_a_model_fails_cleanly(client, api_project, image_dir):
    response = client.post(
        "/api/inference",
        json={
            "project_id": api_project["id"],
            "image_path": str(image_dir / "image_000.jpg"),
        },
    )
    assert response.status_code == 404
    assert "No trained model" in response.json()["message"]


def test_models_list_is_empty_before_training(client, api_project):
    assert client.get(f"/api/projects/{api_project['id']}/models").json() == []


def test_delete_project_leaves_source_images_on_disk(client, api_project, image_dir):
    """The privacy/safety guarantee: we never delete the user's photos."""
    project_id = api_project["id"]
    client.post(f"/api/projects/{project_id}/import", json={"directory": str(image_dir)})

    assert client.delete(f"/api/projects/{project_id}?delete_files=true").status_code == 200
    assert client.get(f"/api/projects/{project_id}").status_code == 404
    assert (image_dir / "image_000.jpg").is_file()
