# Architecture

## 1. Overview

The system is a three-tier local application. Nothing in it talks to a network
service other than the user's own browser talking to the user's own backend.

```
┌──────────────────────────────────────────────────────────────────────┐
│  Browser (localhost:5173 dev, or served from :8000 in production)    │
│  React + TypeScript + Vite                                           │
│    AnnotationCanvas   Pages: Projects Annotation Dataset Train Infer │
└──────────────────────────────┬───────────────────────────────────────┘
                               │ HTTP, same machine only
┌──────────────────────────────▼───────────────────────────────────────┐
│  FastAPI (127.0.0.1:8000)                                            │
│    api/      thin routers, Pydantic validation                       │
│    services/ ALL business + ML logic  ◄──── also used by cli.py      │
│    models/   SQLAlchemy ORM                                          │
│    utils/    yolo (coords) · paths (safety) · imaging · device       │
└───────┬──────────────────────────────────┬───────────────────────────┘
        │                                  │ spawns
        ▼                                  ▼
┌───────────────────────┐   ┌──────────────────────────────────────────┐
│ SQLite (metadata)     │   │ Training worker process                  │
│ data/app.db           │   │ app/training_worker.py → Ultralytics YOLO│
└───────────────────────┘   └──────────────────────────────────────────┘
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
        ┌──────────────────────────────────────────┐
        │ Local filesystem                         │
        │  user's image folders (read in place)    │
        │  data/datasets/  data/models/            │
        │  data/predictions/  data/logs/           │
        └──────────────────────────────────────────┘
```

## 2. Layers and their responsibilities

### API layer — `backend/app/api/`
Routers only. Each endpoint validates input with a Pydantic schema, calls one
service method, and returns a Pydantic response. No business logic, no ML, no
direct SQL. Dependencies (`deps.py`) resolve path parameters into ORM objects
and inject services.

### Service layer — `backend/app/services/`
Everything the application actually *does*. This is the only layer that knows
about YOLO, dataset layout, or training. Both the REST API and the CLI call
into it, so there is exactly one implementation of each behaviour.

| Service | Responsibility |
|---|---|
| `ProjectService` | Projects, classes, annotation statistics |
| `ImageService` | Registering local images, thumbnails, pagination, navigation |
| `AnnotationService` | Box CRUD, atomic bulk replace, YOLO line generation |
| `DatasetService` | Generation, splitting, validation, preview, ZIP export, YOLO import |
| `TrainingService` | Launching/monitoring/stopping runs, model listing |
| `EvaluationService` | Real Ultralytics validation, difficult-example mining |
| `InferenceService` | Prediction, batch prediction, active learning |

### Persistence — `backend/app/models/`
SQLAlchemy 2.0 ORM over SQLite. **Metadata only.** WAL mode is enabled so the
training worker and the API can touch the database concurrently without
blocking each other.

### Utilities — `backend/app/utils/`
Small, pure, heavily-tested modules:

- `yolo.py` — pixel ↔ normalised conversions. The precision-critical code.
- `paths.py` — path traversal prevention, extension allow-list, slugs.
- `imaging.py` — Pillow probing, hashing, thumbnails, box rendering.
- `device.py` — CPU/CUDA/MPS detection with a safe CPU fallback.
- `model_registry.py` — resolves model names at runtime, not hard-coded.

## 3. Data flow: annotating one image

1. Browser requests `GET /api/images/{id}` and `GET /api/images/{id}/annotations`.
2. Boxes arrive in **original image pixels**.
3. `AnnotationCanvas` applies the view transform (scale + offset) at draw time.
4. The user drags. Pointer coordinates are converted **screen → image** with the
   inverse transform, so the stored value is resolution-independent.
5. `useAnnotationEditor` keeps the box list plus an undo/redo history.
6. Auto-save (or `S`) sends `PUT /api/images/{id}/annotations` with the whole
   set. The backend validates everything *before* deleting anything, so a
   rejected save never destroys existing work.
7. `AnnotationService` clips each box to the image bounds and persists pixels.

## 4. Data flow: generating a dataset

1. `DatasetService.validate_project` checks files, boxes and classes.
2. `generate` selects reviewed images, then assigns splits deterministically
   using the configured seed. Images pinned to a split keep it; the rest are
   shuffled. An image is never in two splits.
3. Each image is copied (or symlinked) into `images/<split>/`, and its boxes are
   converted to YOLO lines in `labels/<split>/<stem>.txt`.
4. `data.yaml` is written with an absolute `path` and the class-index → name map.
5. The generated directory is immediately re-validated, and the report is stored
   in the dataset row.

Every generation creates a **new version directory**. Old datasets are never
overwritten, so any past training run remains reproducible.

## 5. Data flow: training

```
POST /api/projects/{id}/training/start
        │
        ├─ create TrainingRun row (status=pending), write config.json
        │
        └─ subprocess: python -m app.training_worker --run-id <id>
                 │
                 ├─ loads config from SQLite
                 ├─ YOLO(base_model).train(...)
                 ├─ on each epoch: write status.json + update current_epoch
                 ├─ Ultralytics writes results.csv, weights/best.pt, weights/last.pt
                 └─ on exit: write terminal status + metrics
```

The API polls by reading `results.csv` and `status.json` from disk — it never
blocks on the training process. `POST /api/training/{run_id}/stop` writes a
`STOP` sentinel file *and* sends SIGTERM to the process group; the worker
finishes the current epoch and saves `last.pt`.

**Why a subprocess rather than a thread or a task queue:** the GIL would let
training starve the event loop; a signal to a PID is a reliable stop where a
cooperative flag inside a C extension is not; and a PyTorch segfault kills only
the worker, not the API. A task queue (Celery/RQ) would add a broker — another
service — for no benefit in a single-user local app.

## 6. Database schema

```
projects ──┬── class_labels ──── annotations ──── images
           │        (project_id, name, class_index UNIQUE per project)
           ├── datasets            (immutable snapshots, versioned)
           ├── training_runs ──── datasets (which data produced this model)
           └── inference_runs
```

Key constraints and their reasons:

- `class_labels(project_id, class_index)` is unique and **append-only**.
  Deleting a class never renumbers the rest, because renumbering would
  invalidate every dataset and model produced before it.
- `images(project_id, file_path)` is unique — the same file cannot be
  registered twice in one project.
- `images.content_hash` (SHA-256) powers duplicate detection across folders.
- Cascade deletes remove annotations with their image or class. **Deleting a
  project never deletes the user's source image files.**
- `annotations.polygon` (JSON, nullable) holds a Smart Select outline. When it
  is set, `x1..y2` are always its bounds, so every box-only consumer is
  unaffected. Existing databases gain the column automatically at startup
  (`database._add_missing_columns`, additive only).

## 7. Frontend structure

- `utils/geometry.ts` — pure functions, no React. Fully unit-tested, and the
  reason boxes stay aligned under zoom/pan.
- `hooks/useAnnotationEditor.ts` — box state, undo/redo, dirty tracking, the
  save payload. A drag is one undo step (`commit: false` during the gesture).
- `hooks/useKeyboardShortcuts.ts` — one place for every binding; suppressed
  while typing in a form field.
- `components/AnnotationCanvas.tsx` — rendering and pointer gestures only.
- `services/api.ts` — the only module that builds a URL.
- `utils/mask.ts` — pure mask maths for Smart Select: RLE shared with the
  backend, brush stamping, overlay rasterising.
- `hooks/useSmartSelect.ts` — one Smart Select session: prompts, candidates,
  brush strokes, its own snapshot undo history, and accept.
- `services/aiSegmentation.ts` — the Smart Select client over `api.ts`:
  timeouts, cancellation, decoding and readable errors.
- `components/SmartSelectPanel.tsx` — the Smart Select control strip.

## 8. Extension points

The architecture was shaped so these can be added without restructuring:

| Future feature | Where it plugs in |
|---|---|
| Keypoints | A geometry column like `annotations.polygon` + a new service; the split/validate pipeline is task-agnostic |
| Text prompt → find objects | A detector emitting `BoxPrompt`s into the Smart Select engine; results become annotations as today |
| Another segmentation model | A new `SegmentationEngine` in `services/segmentation/`; API and UI unchanged |
| Model-assisted labelling | `InferenceService` already writes `source="model"` annotations |
| Extra export formats (COCO, VOC) | A new exporter next to `DatasetService.export_zip` |
| Experiment tracking | `TrainingRun.metrics`/`config` are JSON columns already |
| Duplicate / similarity search | `Image.content_hash` exists; add an embedding column |

## 9. Smart Select (AI-assisted annotation)

```
                    LOCAL ANNOTATION PLATFORM
                              │
                 ┌────────────┴─────────────┐
           Manual annotation           AI annotation (Smart Select)
           box · move · resize          point · box · (future: text)
                 │                            │
                 │                  services/segmentation/manager.py
                 │                  one engine, loaded once, lock, cache
                 │                            │
                 │                  sam_engine.py  (SAM / MobileSAM / SAM 2)
                 │                            │ candidate masks
                 │                  useSmartSelect: candidates + brush refinement
                 │                            │ Accept → /api/ai/polygonize
                 └──────────► useAnnotationEditor ◄──┘
                              (one undo history, one save path)
                                        │
                              annotations row: x1..y2 (+ polygon)
```

- **Layers.** `api/ai.py` (thin) → `services/segmentation_service.py`
  (validates prompts against the image, reads it from disk with EXIF applied,
  ranks candidates, traces polygons) → `services/segmentation/manager.py`
  (loads one engine, owns the inference lock) → `sam_engine.py`.
- **The engine contract** (`segmentation/base.py`) takes point/box prompts in
  image pixels and returns full-resolution boolean masks. Nothing above it
  knows the model is SAM.
- **Performance.** The image encoder output is cached per image
  (`SMART_SELECT_CACHE_SIZE`); only the prompt decoder runs per click. The
  model preloads in a background thread at startup when its weights are
  already on disk.
- **Persistence.** An accepted selection is an ordinary annotation with a
  polygon. There is no second annotation store.
- **The legacy `/smart-box` endpoint** runs on the same engine and returns the
  bounding box of the largest candidate.

