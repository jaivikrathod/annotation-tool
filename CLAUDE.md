# CLAUDE.md — Project context for AI assistants

**Read this file first.** It is the entry point for any AI assistant or new
developer working on this repository. It explains what this project is, the
rules it must obey, and where everything lives.

---

## 1. What this project is

A **completely local, privacy-preserving alternative to Roboflow**: a web
application for annotating images with bounding boxes, generating YOLO
datasets, training object-detection models, and running inference — entirely on
the user's own Linux machine.

It is a general-purpose tool: each **project** chooses its own task type
(object detection, instance segmentation or image classification), its own
classes, its own per-image attributes and its own training defaults. Images
are often private (they may contain people) and must never leave the machine.

---

## 2. THE NON-NEGOTIABLE RULE: privacy

**No image, annotation, model or piece of metadata may ever be sent to any
external service.**

Forbidden, without exception:

- Roboflow (API or cloud), AWS, Azure, Google Cloud, Cloudinary, Firebase
- Hugging Face hosted inference, any external AI/vision API
- Any external image storage or annotation service
- Analytics, telemetry, tracking, crash reporting, external logging

The **only** permitted network access is:

1. Installing Python/npm packages at setup time.
2. The one-time download of pretrained YOLO weights (from Ultralytics) on the
   first training run, and of the Smart Select segmentation checkpoint (same
   source) on its first use. After that the app works fully offline.

There is an automated guard for this: `backend/tests/test_security.py::`
`test_no_external_hosts_appear_in_the_source_tree` fails the build if a banned
hostname appears anywhere in `backend/app/`. **Do not weaken or skip it.**

If you are ever asked to add a feature that requires an external service, stop
and say it conflicts with the project's core requirement.

---

## 3. Architecture in one page

```
React + TypeScript (Vite)          FastAPI + Pydantic            Ultralytics YOLO
   browser, localhost:5173  ──────► localhost:8000 ──────► training worker subprocess
          │                              │                            │
          │                              ├── SQLite (metadata only)   │
          └── canvas, pixel coords       └── local filesystem ◄────────┘
                                              (images, datasets, models)
```

- **`backend/app/services/`** holds *all* business and ML logic.
- **`backend/app/api/`** (REST) and **`backend/app/cli.py`** (CLI) are both thin
  layers over those services. **Never duplicate logic between them.**
- **SQLite stores metadata only.** Image binaries always stay as files on disk,
  referenced by absolute path. Never put image bytes in the database.
- **Training runs in a separate OS process** (`app/training_worker.py`), so the
  API never blocks and a PyTorch crash cannot take the server down.

See `docs/ARCHITECTURE.md` for the full picture and `docs/DECISIONS.md` for why
each significant choice was made.

---

## 4. The coordinate rule (the most important invariant)

There are three coordinate systems. Confusing them silently corrupts every
label file and every trained model.

| Space | Units | Where it lives |
|---|---|---|
| **Screen/canvas** | CSS pixels | Only inside `AnnotationCanvas.tsx` rendering and pointer handlers |
| **Image pixels** | pixels of the original image | **The single source of truth.** Database, all API payloads, all frontend state |
| **YOLO normalised** | 0.0–1.0 centre/size | Only inside `.txt` label files on disk |

Rules:

- The database (`annotations` table) stores **absolute image pixels** as
  `x1, y1, x2, y2` floats. Not normalised values — that would lose precision
  across repeated edits.
- Conversion to/from YOLO happens **only** in `backend/app/utils/yolo.py`, at
  export and import time.
- Conversion to/from screen space happens **only** in
  `frontend/src/utils/geometry.ts`, at render and pointer time.
- Both conversion modules are pure and heavily unit-tested. If you change
  either, the round-trip tests must still pass.
- **Smart Select masks and polygons are image pixels too.** Masks cross the API
  at full resolution, run-length encoded row-major; that format is shared by
  `backend/app/utils/masks.py` and `frontend/src/utils/mask.ts` — change both
  together. When an annotation has a `polygon`, it is authoritative and
  `x1..y2` must always equal its bounds.

---

## 5. Where things are

```
backend/app/
├── main.py              FastAPI app factory, exception handlers, static mount
├── config.py            Settings from env/.env. No hard-coded user paths.
├── database.py          SQLite engine, session management
├── cli.py               CLI — calls the same services as the API
├── training_worker.py   Standalone training subprocess
├── tasks.py             What each project task (detect/segment/classify) implies
├── errors.py            Domain errors → clean HTTP responses (never a traceback)
├── api/                 Thin REST routers + FastAPI dependencies (deps.py)
├── models/              SQLAlchemy ORM (projects, images, annotations, …)
├── schemas/             Pydantic request/response contracts
├── services/            ALL business + ML logic lives here
│   ├── templates.py     Built-in project presets
│   ├── interchange_service.py  COCO + project-package import/export
│   └── segmentation/    Smart Select engine (SAM / SAM 2), model manager, lock
└── utils/               yolo.py (coords), paths.py (safety), imaging.py,
                         device.py (GPU detect), model_registry.py,
                         masks.py (RLE, mask→polygon), polygons.py

frontend/src/
├── utils/geometry.ts    Pure canvas maths — unit tested
├── utils/mask.ts        Pure mask / brush maths + RLE (Smart Select)
├── hooks/               useAnnotationEditor (undo/redo), useSmartSelect, useKeyboardShortcuts
├── components/          AnnotationCanvas is the centrepiece; SmartSelectPanel
├── pages/               Projects, Annotation, Dataset, Training, Inference, ProjectSettings
├── services/api.ts      The only place a URL is constructed
└── services/aiSegmentation.ts  Smart Select client over api.ts

data/                    Runtime output (gitignored). Never commit its contents.
├── projects/  datasets/  models/  predictions/  logs/  weights/  app.db
```

---

## 6. Conventions to follow

- **Type hints and docstrings** on anything non-trivial in Python; TypeScript is
  `strict` with no `any`.
- **Comments explain *why*, not *what***. Do not narrate the code.
- **Errors**: raise the domain errors in `app/errors.py`. They map to clean JSON
  with a readable `message`. Never leak a stack trace to the client — log it.
- **Class indices are append-only.** Deleting a class must never renumber the
  others, or previously generated datasets and trained models become wrong.
- **Datasets and training runs are immutable.** Generating or training again
  creates a *new* version. Never overwrite an old model.
- **Assisted-labelling output is a suggestion, never a fact.** Boxes written by
  auto-label or copy carry `source="model"`/`"copy"` and must leave the image
  `is_annotated=False`. Only a human save promotes them to `"manual"`. Code that
  clears suggestions must filter on `source == "model"` so it can never delete a
  box a person drew.
- **Segmentation inference is serialised** behind a lock in
  `services/segmentation/manager.py`. It saturates all cores, so parallel calls
  are catastrophically slower, not faster, and the engine's embedding cache is
  not thread-safe. Do not remove the lock. Get the model only through
  `manager.exclusive_engine()` — never load it per request.
- **Smart Select accepts are human decisions.** An accepted selection is added
  through `useAnnotationEditor` like a drawn box (`source="manual"`), so it
  shares the editor's undo history and save path. Do not build a second
  annotation store for segmentation.
- **Honour EXIF orientation everywhere.** Phone photos carry a rotation flag
  that browsers and OpenCV apply. `probe_image` returns the *rendered* size and
  `open_oriented` must be used for every PIL pixel read. Storing unrotated
  dimensions silently desynchronises the canvas, the label files and training.
- **Paths from the network are always validated** through `app/utils/paths.py`
  (traversal, extension allow-list, optional import-root allow-list).
- Keep files focused. If a module is growing past ~500 lines, split it.

---

## 7. How to run things

```bash
make install     # venv + deps + npm install
make dev         # backend (8000) + frontend (5173)
make test        # backend pytest + frontend vitest
make build       # production frontend bundle
```

CLI (run from `backend/`, or use the `scripts/` wrappers from the root):

```bash
cd backend && PYTHONPATH=. python -m app.cli --help
```

**Note:** if port 8000 is already used on your machine, set `PORT=8010` (and
`VITE_API_TARGET=http://127.0.0.1:8010` for the frontend).

---

## 8. Before you commit

1. `make test` — the whole suite must be green.
2. `cd frontend && npx tsc --noEmit` — no type errors.
3. The privacy guard test must still pass.
4. If you changed coordinate handling, re-read section 4 and check the
   round-trip tests in `backend/tests/test_yolo_utils.py` and
   `frontend/src/test/geometry.test.ts`.

---

## 9. Further reading

| Document | Contents |
|---|---|
| `README.md` | Installation, usage, the full workflow |
| `docs/PROJECT_TYPES.md` | Task types, image fields, templates, COCO / package import-export |
| `docs/ARCHITECTURE.md` | Layers, data flow, database schema |
| `docs/DECISIONS.md` | Every significant technical decision and its rationale |
| `docs/MODEL_VERSIONING.md` | **Important:** how retraining and model continuation actually work |
| `docs/ASSISTED_LABELLING.md` | Copy-previous and model-assisted pre-labelling |
| `docs/SMART_SELECT.md` | Smart Select: local AI segmentation — models, GPU, usage, troubleshooting |
| `docs/PRIVACY.md` | The privacy architecture and how to verify it |
| `docs/API.md` | Full REST endpoint reference |
| `docs/WORKFLOW.md` | The step-by-step user workflow |
| `docs/TROUBLESHOOTING.md` | Common problems and fixes |
