# REST API reference

Base URL: `http://127.0.0.1:8000`. Interactive docs (generated from the Pydantic
schemas) are at `/docs` while the server is running.

All request and response bodies are JSON validated by Pydantic. Errors return:

```json
{ "code": "not_found", "message": "Project 42 was not found", "detail": null }
```

| Status | `code` | Meaning |
|---|---|---|
| 403 | `path_forbidden` | Path outside `ALLOWED_IMPORT_ROOTS` |
| 404 | `not_found` | Resource does not exist |
| 409 | `conflict` | Duplicate name |
| 422 | `validation_error` | Invalid input |
| 422 | `image_load_failed` | Image unreadable or corrupt |
| 400 | `training_error` / `inference_error` | ML operation could not start |
| 500 | `internal_error` | Unexpected — details are in `data/logs/app.log` |

> **Coordinates.** Every box in every payload is in **original image pixels**
> (`x1, y1, x2, y2`). Normalised YOLO values appear only in `.txt` files on disk.

---

## System

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/system/health` | Liveness probe |
| `GET` | `/api/system/info` | Effective config + privacy status |
| `GET` | `/api/system/devices` | Detected CPU/CUDA/MPS devices |
| `GET` | `/api/system/models` | Pretrained checkpoints available for training |

---

## Projects

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/projects` | List projects with stats |
| `POST` | `/api/projects` | Create a project |
| `GET` | `/api/projects/{project_id}` | Get one project |
| `GET` | `/api/projects/templates` | Built-in project templates |
| `PATCH` | `/api/projects/{project_id}` | Edit name, description, task, settings or image fields |
| `DELETE` | `/api/projects/{project_id}?delete_files=false` | Delete (source images are never removed) |
| `GET` | `/api/projects/{project_id}/stats` | Annotation progress |

```jsonc
// POST /api/projects  (task: "detect" | "segment" | "classify"; all but name optional)
{
  "name": "Fruit Detection", "description": "", "task": "detect", "classes": ["apple"],
  "template": null,
  "attribute_schema": [
    { "key": "ripe", "label": "Ripe", "type": "select", "options": ["yes", "no"], "required": false }
  ],
  "settings": { "model_size": "nano", "imgsz": null, "epochs": 100, "batch_size": -1,
                "split": { "train": 0.7, "val": 0.2, "test": 0.1 } }
}
```

Image field values are set with `PATCH /api/images/{image_id}` and
`{ "attributes": { "ripe": "yes" } }`; they are validated against the project's
`attribute_schema`. `GET /api/system/models?task=segment` lists the pretrained
checkpoints for a task.

## Import / export

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/projects/{project_id}/export/coco` | Download COCO JSON (detect / segment) |
| `POST` | `/api/projects/{project_id}/import/coco` | `{ "json_path", "images_dir"? }` — import COCO from local files |
| `GET` | `/api/projects/{project_id}/export/package?include_images=true` | Download the whole project as a ZIP |
| `POST` | `/api/projects/import/package` | `{ "path", "name"?, "images_dir"? }` — recreate a project from a package |

## Classes

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/projects/{project_id}/classes` | List, in YOLO index order |
| `POST` | `/api/projects/{project_id}/classes` | Add (gets the next free index) |
| `PATCH` | `/api/projects/{project_id}/classes/{class_id}` | Rename / recolour (index preserved) |
| `DELETE` | `/api/projects/{project_id}/classes/{class_id}` | Delete with its annotations |

---

## Images

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/projects/{project_id}/import` | Register a local folder |
| `GET` | `/api/projects/{project_id}/images` | Paginated list |
| `GET` | `/api/images/{image_id}` | Metadata |
| `GET` | `/api/images/{image_id}/file` | Stream the original file |
| `GET` | `/api/images/{image_id}/thumbnail` | Cached thumbnail |
| `GET` | `/api/images/{image_id}/neighbours` | Previous/next ids |
| `PATCH` | `/api/images/{image_id}` | Set reviewed flag or pinned split |
| `DELETE` | `/api/images/{image_id}` | Unregister (the file stays on disk) |

```jsonc
// POST /api/projects/1/import
{ "directory": "/home/you/photos", "recursive": true, "skip_duplicates": true }

// -> { "imported": 40, "skipped_duplicates": 0, "skipped_existing": 0,
//      "failed": 0, "errors": [], "total_found": 40 }
```

Query parameters for the image list: `offset`, `limit` (max 1000),
`annotated` (bool), `search` (filename substring).

---

## Annotations

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/images/{image_id}/annotations` | All boxes on the image |
| `POST` | `/api/images/{image_id}/annotations` | Add one box |
| `PUT` | `/api/images/{image_id}/annotations` | **Replace all boxes atomically** |
| `PUT` | `/api/annotations/{annotation_id}` | Move / resize / reclassify |
| `DELETE` | `/api/annotations/{annotation_id}` | Delete one box |
| `GET` | `/api/images/{image_id}/yolo` | Preview the YOLO label file |
| `POST` | `/api/images/{image_id}/copy-annotations` | Copy another image's boxes (no model needed) |
| `POST` | `/api/images/{image_id}/auto-annotate` | Pre-label one image with a trained model |
| `POST` | `/api/projects/{project_id}/auto-annotate` | Pre-label many images at once |

Boxes created by the two assisted-labelling endpoints are **suggestions**:
they carry `source="model"`/`"copy"` and leave the image unreviewed until a
human saves. See [`ASSISTED_LABELLING.md`](ASSISTED_LABELLING.md).

The `PUT .../annotations` bulk replace is what the canvas auto-save uses. The
whole set is validated **before** anything is deleted, so a rejected save never
destroys existing annotations.

```jsonc
// PUT /api/images/12/annotations
{
  "annotations": [
    { "class_label_id": 1, "x1": 120, "y1": 250, "x2": 450, "y2": 520 }
  ],
  "mark_reviewed": true
}
```

Any annotation may also carry a `polygon` (`[[x, y], ...]` in image pixels),
produced by Smart Select. When present it is authoritative: the server clips it
to the image and sets `x1..y2` to its bounds. Moving or resizing the box through
`PUT /api/annotations/{id}` carries the outline along.

---

## Smart Select (AI segmentation)

Runs a local promptable segmentation model on a stored image. **Nothing here
saves an annotation**, and no image is uploaded — the backend reads it from
disk by id. Guide: [`SMART_SELECT.md`](SMART_SELECT.md).

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/ai/status` | Model, family, device, loaded / busy state |
| `POST` | `/api/ai/segment` | Candidate masks for one object from points and/or a box |
| `POST` | `/api/ai/polygonize` | Trace a (hand-edited) mask into an annotation polygon |
| `POST` | `/api/images/{image_id}/smart-box` | Legacy: only the bounding box of the clicked object |

```jsonc
// POST /api/ai/segment
{
  "image_id": 12,
  "points": [{ "x": 1642, "y": 2874, "positive": true },
             { "x": 1500, "y": 2600, "positive": false }],
  "box": null,        // or { "x1": ..., "y1": ..., "x2": ..., "y2": ... }
  "multimask": null,  // null: alternatives only for a single, ambiguous click
  "model": null       // override SMART_SELECT_MODEL (allowed checkpoints only)
}
// ->
{
  "image_id": 12, "width": 3024, "height": 4032,
  "model": "sam2.1_t.pt", "model_family": "SAM 2.1", "device": "cpu",
  "best_index": 0, "embedding_cached": true, "encode_seconds": 0.0, "elapsed_seconds": 0.14,
  "candidates": [{
    "mask": { "size": [4032, 3024], "counts": [512034, 88, 2936, ...] },
    "polygon": [[1580, 2710], [1702, 2708], ...],
    "bbox": [1571, 2702, 1720, 3105],
    "area": 48211, "score": 0.97, "parts": 1
  }]
}
```

Masks are full image resolution and run-length encoded **row-major**; `counts`
alternates runs of 0 and 1, starting with a (possibly empty) run of zeros.

```jsonc
// POST /api/ai/polygonize
{ "image_id": 12, "mask": { "size": [4032, 3024], "counts": [...] }, "tolerance": null }
// -> { "polygon": [[x, y], ...], "bbox": [x1, y1, x2, y2], "area": 47990, "parts": 1 }
```

`POST /api/projects/{project_id}/dataset/generate` accepts
`"label_format": "segment"` to write polygon labels instead of boxes.

| Code | Status | When |
|---|---|---|
| `validation_error` | 422 | Point outside the image, no positive prompt, box too small, malformed mask |
| `no_object_found` | 422 | The model returned only empty masks |
| `image_load_failed` | 422 | Unreadable image, or its stored size differs from the file |
| `not_found` | 404 | Unknown image, or its file has been removed |
| `inference_error` | 400 | The model failed, including GPU out-of-memory |
| `model_unavailable` | 503 | Checkpoint missing, not downloadable or corrupt; or the model stayed busy for 30 s |

---

## Datasets

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/projects/{project_id}/dataset/stats` | Counters |
| `POST` | `/api/projects/{project_id}/dataset/validate` | Validate annotations, or a generated dataset with `?dataset_id=` |
| `POST` | `/api/projects/{project_id}/dataset/generate` | Create a new immutable version |
| `GET` | `/api/projects/{project_id}/datasets` | List versions |
| `GET` | `/api/datasets/{dataset_id}` | One version |
| `GET` | `/api/projects/{project_id}/dataset/preview` | Random annotated samples |
| `GET` | `/api/datasets/{dataset_id}/export` | Download a ZIP |
| `POST` | `/api/projects/{project_id}/dataset/import` | Import an existing YOLO dataset |

```jsonc
// POST /api/projects/1/dataset/generate
{ "split": { "train": 0.7, "val": 0.2, "test": 0.1 }, "seed": 42, "copy_images": true }
```

---

## Training

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/projects/{project_id}/training/start` | Launch a background run |
| `POST` | `/api/training/{run_id}/stop` | Stop (keeps `last.pt`) |
| `GET` | `/api/training/{run_id}/status` | Live progress, metric history, log tail |
| `GET` | `/api/training/{run_id}` | Full run record |
| `GET` | `/api/projects/{project_id}/training` | Run history |
| `GET` | `/api/projects/{project_id}/training/active` | Currently running job, or null |
| `GET` | `/api/projects/{project_id}/models` | Trained weights available |
| `POST` | `/api/training/{run_id}/evaluate` | Real Ultralytics validation |
| `GET` | `/api/training/{run_id}/difficult-examples` | Failure cases worth annotating |
| `GET` | `/api/training/{run_id}/artifacts/{name}` | Serve a generated plot |

```jsonc
// POST /api/projects/1/training/start
{
  "dataset_id": 1,
  "training_mode": "pretrained",   // or "continue"
  "model_size": "nano",            // nano | small | medium | large
  "base_run_id": null,             // required when training_mode = "continue"
  "epochs": 100, "imgsz": 640, "batch_size": -1,
  "device": "auto", "workers": 4
}
```

`GET /api/training/{run_id}/status` returns:

```jsonc
{
  "run_id": "run_20260914_153000",
  "status": "running",            // pending|running|completed|failed|stopped
  "current_epoch": 34, "total_epochs": 100, "progress_percent": 34.0,
  "latest":  { "epoch": 34, "map50": 0.87, "precision": 0.91, "...": null },
  "history": [ /* one entry per epoch */ ],
  "error_message": null,
  "log_tail": ["..."]
}
```

Poll this endpoint (every ~3 s) while the status is `running` or `pending`.

---

## Inference

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/inference` | Predict on an image or folder |
| `POST` | `/api/projects/{project_id}/inference/upload` | Predict on a browser-picked file |
| `POST` | `/api/active-learning` | Score images and surface uncertain ones |
| `GET` | `/api/projects/{project_id}/inference` | Prediction history |
| `GET` | `/api/inference/{run_id}` | Stored results |
| `GET` | `/api/inference/{run_id}/image?name=…` | Serve an annotated prediction image |

```jsonc
// POST /api/inference  — exactly one of image_id / image_path / directory
{
  "project_id": 1,
  "run_id": "run_20260914_153000",   // null = newest model
  "image_path": "/home/you/photos/new_test.jpg",
  "confidence_threshold": 0.25,
  "iou_threshold": 0.45,
  "device": "auto"
}
```

Response:

```jsonc
{
  "run_id": "pred_20260914_161200",
  "output_dir": "/…/data/predictions/fruit-detection/pred_20260914_161200",
  "image_count": 1, "detection_count": 1,
  "results": [{
    "image": "new_test.jpg",
    "width": 1920, "height": 1080,
    "detections": [{
      "class_id": 0, "class_name": "apple", "confidence": 0.94,
      "bbox": { "x1": 120, "y1": 250, "x2": 450, "y2": 520 }
    }],
    "annotated_path": "/…/annotated/new_test.jpg",
    "error": null
  }]
}
```

The same structure is written to `results.json` in the output directory.
