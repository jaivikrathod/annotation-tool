# Local Annotation Tool

A complete, **fully local** alternative to cloud annotation services such as
Roboflow. Each project chooses what it labels — **bounding boxes** (object
detection), **outlines** (instance segmentation) or **one class per image**
(classification) — plus its own per-image fields. Generate YOLO datasets, train
models and run inference, all on your own machine.

> ## 🔒 Your images never leave this computer
>
> No cloud, no API keys, no uploads, no telemetry. See [Privacy](#privacy).

---

## Contents

1. [What it does](#what-it-does)
2. [Architecture](#architecture)
3. [Installation (Ubuntu)](#installation-ubuntu)
4. [Running locally](#running-locally)
5. [The workflow](#the-workflow)
6. [Model versioning and retraining](#model-versioning-and-retraining)
7. [CLI usage](#cli-usage)
8. [Privacy](#privacy)
9. [GPU setup](#gpu-setup)
10. [Configuration](#configuration)
11. [Testing](#testing)
12. [Docker](#docker)
13. [Troubleshooting](#troubleshooting)
14. [Project structure](#project-structure)

---

## What it does

- **Multiple projects**, each with its own images, classes, datasets, models and
  training history.
- **Import local image folders** recursively. Images are read **in place** —
  never copied or uploaded. Duplicates are detected by content hash.
- **A browser annotation interface** with zoom, pan, drawing, selection,
  movement, resizing, deletion, undo/redo, keyboard shortcuts and auto-save.
- **YOLO dataset generation** with deterministic train/val/test splitting, and
  a validator that catches malformed labels, unknown classes, out-of-range
  coordinates, zero-size boxes, duplicates and corrupt images before you train.
- **Dataset preview** to verify annotations visually before committing GPU time.
- **Local YOLO training** in a background process, with live, real metrics.
- **Evaluation** using the real Ultralytics validator — confusion matrix, PR
  curve, training curves.
- **Inference** on single images or whole folders, with annotated output and
  JSON results saved locally.
- **Assisted labelling**: click an object and a segmentation model finds its
  border, copy the previous image's boxes, or auto-label with your trained
  model and just confirm the suggestions.
- **Active learning**: the model tells you which new images are worth
  annotating next.
- **Model versioning**: every run is kept; nothing is ever overwritten.
- **A CLI** sharing the exact same service layer as the web API.

### Example

A photo of a fruit bowl. You draw one box around each **apple** and label it
`apple`. After training, the model finds apples in new photographs:

```
apple   confidence: 0.94
bbox: (120, 250) → (450, 520)
```

Classes, task type (detect / segment / classify) and per-image attributes are
all defined per project — nothing about any one use case is hard-coded.

---

## Architecture

```
React + TypeScript (Vite)          FastAPI + Pydantic            Ultralytics YOLO
   browser, localhost:5173  ──────► localhost:8000 ──────► training worker subprocess
          │                              │                            │
          │                              ├── SQLite (metadata only)   │
          └── canvas, pixel coords       └── local filesystem ◄────────┘
                                              (images, datasets, models)
```

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | React 18, TypeScript, Vite | Annotation canvas and workflow pages |
| API | FastAPI, Pydantic | Validation, routing — no business logic |
| Services | Python | **All** business and ML logic; shared by API and CLI |
| Persistence | SQLite (SQLAlchemy 2.0) | Metadata only — never image bytes |
| ML | Ultralytics YOLO, PyTorch | Training, evaluation, inference |

Key design choices:

- **Training runs in a separate OS process**, so the API never blocks, stopping
  is reliable, and a PyTorch crash cannot take the server down.
- **Annotations are stored as absolute image pixels**, converted to normalised
  YOLO values only when writing label files — so repeated editing loses no
  precision.
- **Datasets and models are immutable versioned snapshots.**

Full detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) ·
rationale for every decision: [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## Installation (Ubuntu)

### Prerequisites

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git curl

# Node.js 20+ (for the frontend)
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt install -y nodejs

python3 --version   # 3.11 or newer
node --version      # 18 or newer
```

### One-command install

```bash
git clone <your-repo-url> local-object-detection
cd local-object-detection
make install
```

That creates the virtualenv, installs the CPU build of PyTorch plus all Python
and Node dependencies, and verifies the environment.

<details>
<summary>Manual installation, step by step</summary>

```bash
# 1. Virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. PyTorch — CPU build (smaller and sufficient for annotation + light training)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Backend dependencies (FastAPI, SQLAlchemy, Ultralytics, …)
pip install -r backend/requirements.txt

# 4. Frontend dependencies
cd frontend && npm install && cd ..

# 5. Configuration (optional — defaults work)
cp .env.example .env

# 6. Verify
python scripts/setup.py
```

</details>

### For an NVIDIA GPU

```bash
make install-gpu     # installs the CUDA 12.4 build instead of the CPU one
```

See [GPU setup](#gpu-setup).

---

## Running locally

```bash
./start.sh
```

- **Application:** <http://127.0.0.1:5173>
- **API docs:** <http://127.0.0.1:8000/docs>

Both services bind to `127.0.0.1` and are not reachable from your network.

**If port 8000 is already in use** on your machine:

```bash
PORT=8010 ./start.sh
```

Other options:

```bash
make dev              # same as ./start.sh
make dev-backend      # backend only, with autoreload
./start.sh --backend  # backend only

# Single-process production mode: build the frontend, then the backend serves it
make build
cd backend && PYTHONPATH=. ../.venv/bin/python -m uvicorn app.main:app --port 8000
# → open http://127.0.0.1:8000
```

### Try it without your own photos

```bash
make demo    # generates synthetic annotated images in /tmp/od_demo_images
```

---

## The workflow

```
Create Project → Add Classes → Import Images → Annotate → Generate Dataset
     → Validate → Preview → Train → Evaluate → Test New Images → Retrain
```

Detailed guide: [`docs/WORKFLOW.md`](docs/WORKFLOW.md).

### 1. Create a project and classes

On the **Projects** page, optionally start from a template, pick the **task
type** (detection, segmentation or classification), then enter a name and
optional comma-separated classes. Per-project training defaults, image fields
(e.g. a test result recorded for every image) and COCO / project-package
import/export are on each project's **Settings** tab — see
[`docs/PROJECT_TYPES.md`](docs/PROJECT_TYPES.md).

```
Name:    Fruit Detection
Classes: apple
```

Class indices are permanent — class 0 stays class 0 forever, so old datasets and
models keep their meaning.

### 2. Import images

*Import folder* → enter an **absolute path**:

```
/home/you/photos/fruit
```

Subfolders are searched recursively. Supported: `.jpg .jpeg .png .webp .bmp`.
The panel shows total, annotated, unannotated and percentage complete.

### 3. Annotate

Open the **Annotate** tab.

1. Click a class on the right (or press `1`–`9`).
2. Click and drag on the image to draw a box around the object.
3. Press `N` for the next image.

Draw the box tightly around the **object itself** — for the worked example, the
test kit, not the person holding it.

| Key | Action |
|---|---|
| `1`–`9` | Select class |
| `A` | Toggle draw / pan mode |
| `N` / `P` | Next / previous image (saves first) |
| `S` / `Ctrl+S` | Save |
| `Delete` | Delete the selected box |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| `X` | **Smart Select** — click an object to get its exact outline (local AI) |
| `Enter` / `Esc` | Accept / reject the Smart Select selection |
| `C` | Copy the previous image's boxes |
| `L` | Auto-label with your trained model |
| `F` | Fit to screen |
| `Escape` | Deselect |

Mouse wheel zooms about the cursor; drag with the middle button or `Alt` to pan.
Boxes stay correctly aligned at any zoom because coordinates are stored in
original-image pixels.

**Auto-save** fires about a second after you stop editing. The toolbar shows
**Saved ✓** / **Unsaved changes** / **Saving…** / **Save failed**. Annotations
are never silently lost — a rejected save leaves existing boxes intact.

An image with no instance of your classes should be saved with **no boxes**: it
becomes a background example, which reduces false positives.

#### Labelling faster (assisted labelling)

You do not have to draw every box by hand. See
[`docs/ASSISTED_LABELLING.md`](docs/ASSISTED_LABELLING.md).

- **Smart Select** (`X`) — click an object and a local segmentation model
  (SAM 2.1) outlines it pixel-accurately. Refine with more clicks, a box or a
  brush, pick the class, press `Enter`. See
  [Smart Select](#smart-select-ai-segmentation) below.
- **Copy previous** (`C`) — copies the previous image's boxes onto this one.
  Needs no model, so it works from the second image. Ideal for a run of
  photographs framed the same way: copy, nudge, save.
- **Auto-label** (`L`) — runs your trained model and turns its detections into
  suggestions. The **Dataset** tab can do this for every unreviewed image at
  once.

Suggestions are drawn **dashed** and are **never saved as final until you
review them** — pressing Save is what confirms them. Auto-label only ever
replaces its own previous suggestions, never boxes you drew.

There is an unavoidable chicken-and-egg here (Roboflow has it too): annotate
roughly 20–50 images by hand, train a first model, then let it pre-label the
rest.

#### Smart Select (AI segmentation)

**Setup** — once, while online; afterwards it works with no network:

```bash
make smart-select-model   # downloads SAM 2.1 tiny (~75 MB) into data/weights/ and verifies it
```

**Use:**

1. On the **Annotate** tab press `X` (or **✦ Smart Select**).
2. **Click the object.** A coloured mask follows its real shape. The first click
   on an image takes a few seconds on a CPU (the image is encoded once); each
   further click takes ~0.15 s.
3. **Refine** if needed: click more of the object; `Shift`-click or right-click
   background to exclude it; drag a **Box** (`R`); or paint with **Add area**
   (`B`) / **Remove area** (`E`). When several **candidates** are offered, pick
   the best one.
4. Choose the **class** in the strip and press **Accept** (`Enter`). `Esc`
   rejects. `Ctrl+Z` undoes a refinement step, or the accepted annotation.

The outline is stored on the annotation as a polygon, and its box is kept equal
to the outline's bounds — so detection datasets and training work exactly as
before. Choose **Labels → Polygons** on the Dataset tab to export the outlines
themselves. The model and device in use (CPU / CUDA) are shown in the Smart
Select strip and on the Projects page.

Models, GPU setup, hardware requirements and troubleshooting:
[`docs/SMART_SELECT.md`](docs/SMART_SELECT.md).

### 4. Generate and validate the dataset

On the **Dataset** tab:

1. **Validate** — fix any errors before training.
2. **Generate** with your split (default 70 / 20 / 10) and a seed.
3. **Preview** random annotated images to check your labels visually.

```
data/datasets/<project>/v1/
├── images/{train,val,test}/
├── labels/{train,val,test}/     # class_id cx cy w h, all normalised 0–1
└── data.yaml
```

Each generation creates a **new version**; old ones are kept.

### 5. Train

On the **Train** tab, choose the dataset, model size and epochs.

| Hardware | Suggested settings |
|---|---|
| Laptop CPU | nano, imgsz 320–640, batch 8–16, 50–100 epochs |
| NVIDIA GPU | small/medium, imgsz 640, batch `-1`, 100–300 epochs |

Training runs in the background; the page shows live loss and accuracy curves,
the current epoch and the log tail. **Stop training** saves `last.pt`.

Output (never overwritten):

```
data/models/<project>/run_20260914_153000/
├── weights/best.pt      weights/last.pt
├── config.json          metrics.json      results.csv
├── train.log            confusion_matrix.png, PR curve, training curves
```

### 6. Evaluate

**Evaluate on val** or **test** runs the real Ultralytics validator: precision,
recall, mAP50, mAP50-95, plus plots. **Show difficult examples** lists false
positives, false negatives and low-confidence cases — the images worth your next
annotation session.

### 7. Run inference

On the **Inference** tab, pick a model and a confidence threshold, then choose a
file, a path, or a folder for batch inference.

```
apple   confidence: 0.94
bbox: (120, 250) → (450, 520)
```

Results are saved to `data/predictions/<project>/<run_id>/` as annotated images
plus `results.json`.

> **Getting no detections?** Lower the confidence threshold. An under-trained
> model produces correct boxes with low scores — high recall and mAP50 with very
> low precision is the signature. Train for more epochs.

### 8. Add new images and retrain

Import and annotate new images, **regenerate the dataset** (the new version
automatically includes *all* annotated images, old and new), then train again.

---

## Model versioning and retraining

> **This is the most commonly misunderstood part. Please read
> [`docs/MODEL_VERSIONING.md`](docs/MODEL_VERSIONING.md).**

The key point:

> **A model does not remember the images it was trained on.** The weights encode
> learned visual patterns; the images are not inside `best.pt`.

So if you train Model V1 on 500 images and later add 300 more:

```
❌  Training only on the 300 new images makes the model WORSE on the
    original 500 (catastrophic forgetting).

✅  500 old + 300 new = Dataset V2 (800 images) → train Model V2.
```

This application does that for you: **regenerating a dataset always includes
every annotated image in the project.** Just import, annotate, regenerate.

The Training page offers two modes:

- **Start from pretrained model** — COCO weights. Always safe; the default.
- **Continue from previous project model** — warm-starts from your own `best.pt`
  so training converges faster. It is a *speed* optimisation, **not** a
  substitute for including the old images.

Start fresh from pretrained whenever you **add or remove a class**, because the
detection head changes shape.

Every run keeps a unique id (`run_20260914_153000`) and its own directory. No
model is ever overwritten. Compare versions on the **same test split** using
mAP50-95.

---

## CLI usage

The CLI calls the same services as the web API — there is no duplicated ML
logic. Run it from `backend/`:

```bash
cd backend
export PYTHONPATH=.
PY=../.venv/bin/python

$PY -m app.cli info                                    # configuration
$PY -m app.cli devices                                 # detected hardware
$PY -m app.cli create-project "Fruit Detection" -c apple
$PY -m app.cli list-projects
$PY -m app.cli add-class 1 test_strip
$PY -m app.cli import-images 1 ~/photos/tests
$PY -m app.cli import-yolo 1 ~/existing_yolo_dataset   # migrate from another tool
$PY -m app.cli validate-dataset 1 -v
$PY -m app.cli generate-dataset 1 --train 0.7 --val 0.2 --test 0.1 --seed 42
$PY -m app.cli export-dataset 1                        # ZIP
$PY -m app.cli train 1 --epochs 100 --model nano
$PY -m app.cli train 1 --epochs 60 --continue-from run_20260914_153000
$PY -m app.cli training-status run_20260914_153000 --follow
$PY -m app.cli stop-training run_20260914_153000
$PY -m app.cli list-models 1
$PY -m app.cli evaluate run_20260914_153000 --split test
$PY -m app.cli difficult-examples run_20260914_153000
$PY -m app.cli predict 1 ~/photos/new_test.jpg --conf 0.25
$PY -m app.cli predict 1 ~/photos/new_batch            # batch
```

Or use the wrappers in `scripts/`, which handle `PYTHONPATH` for you:

```bash
python scripts/setup.py
python scripts/make_demo_data.py --output /tmp/demo --count 40
python scripts/prepare_dataset.py --project-id 1
python scripts/train.py --project-id 1 --epochs 100 --model nano
python scripts/validate.py --run-id run_20260914_153000 --split test --difficult
python scripts/predict.py --project-id 1 --source ~/photos/new_test.jpg
```

---

## Privacy

Full detail, including how to verify each claim yourself:
[`docs/PRIVACY.md`](docs/PRIVACY.md).

- **Images remain on the local filesystem.**
- **The application does not send images to external APIs.**
- **The application does not upload images to Roboflow** or any other service.
- **Training runs locally.**
- **Inference runs locally.**
- **Annotations are stored locally.**
- **Models are stored locally.**
- **No analytics, telemetry, tracking or crash reporting.**

### Photo orientation

Phone photographs are usually stored unrotated with an EXIF orientation flag,
which browsers and OpenCV both honour. The application records the **rendered**
dimensions so the canvas, the label files and training all agree.

If you imported images before this was handled, fix them once:

```bash
cd backend && PYTHONPATH=. ../.venv/bin/python -m app.cli repair-images 1 --dry-run
cd backend && PYTHONPATH=. ../.venv/bin/python -m app.cli repair-images 1
```

Existing annotations are rescaled so their position on the image is unchanged.

### The one network access

The **only** time internet is needed after installation is the **first training
run**, when Ultralytics downloads the pretrained checkpoint (`yolo11n.pt`,
~5 MB). Smart Select downloads its segmentation checkpoint (~75 MB) the first
time you use it, unless you pre-download it with `make smart-select-model`. That download contains **nothing from you** — it is a public file,
identical for every user. Afterwards the application is fully offline.

For an air-gapped machine, pre-download it:

```bash
# On a connected machine:
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
# Copy the resulting yolo11n.pt into data/weights/ on the offline machine.
```

Ultralytics' own sync/analytics is explicitly disabled by the training worker.

### Verify it yourself

```bash
# 1. The automated guard — fails if any banned service appears in the source
cd backend && ../.venv/bin/python -m pytest tests/test_security.py -v

# 2. Grep the source
grep -rniE 'roboflow|amazonaws|cloudinary|firebase|googleapis|openai' backend/app frontend/src

# 3. Ask the application
curl -s http://127.0.0.1:8000/api/system/info | python -m json.tool

# 4. Watch the network while you work
sudo tcpdump -i any -n 'not host 127.0.0.1 and not port 22'
```

**Deleting a project never deletes your source image files** — not even with
`?delete_files=true`, which only removes generated datasets, models and
predictions.

### Optional hardening

Restrict which folders the app may read, in `.env`:

```
ALLOWED_IMPORT_ROOTS=/home/you/private_photos
```

---

## GPU setup

The application detects hardware automatically and **falls back to CPU without
crashing** if CUDA is unavailable.

```bash
nvidia-smi                                    # check your driver
make install-gpu                              # CUDA 12.4 build of PyTorch
curl -s http://127.0.0.1:8000/api/system/devices
```

```bash
# Match the CUDA version to your driver if 12.4 is not right:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

The Training page shows the detected device and lets you pick **Auto**, **CPU**
or a specific GPU. With a GPU, `batch_size: -1` lets Ultralytics choose the
batch size automatically.

---

## Configuration

Copy `.env.example` to `.env`. Every value has a working default.

| Variable | Default | Purpose |
|---|---|---|
| `DATA_ROOT` | `./data` | Root for database, datasets, models, predictions, logs |
| `MODEL_ROOT` | `$DATA_ROOT/models` | Put models on another disk |
| `DATABASE_PATH` | `$DATA_ROOT/app.db` | SQLite file |
| `HOST` | `127.0.0.1` | **Keep on loopback** unless you understand the exposure |
| `PORT` | `8000` | Backend port |
| `CORS_ORIGINS` | localhost:5173 | Allowed browser origins |
| `DEFAULT_MODEL` | `yolo11n.pt` | Resolved at runtime against installed Ultralytics |
| `DEVICE` | `auto` | `auto` / `cpu` / `cuda` / `cuda:0` / `mps` |
| `SMART_SELECT_MODEL` | `sam2.1_t.pt` | Smart Select checkpoint (`SMART_BOX_MODEL` still honoured) |
| `SMART_SELECT_DEVICE` | `auto` | Smart Select device, independent of `DEVICE` |
| `SMART_SELECT_PRELOAD` | `true` | Load the model at startup if already downloaded |
| `SMART_SELECT_ALLOW_DOWNLOAD` | `true` | Download a missing checkpoint on first use |
| `SMART_SELECT_CACHE_SIZE` | `3` | Image encodings kept in memory |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `THUMBNAIL_SIZE` | `256` | Sidebar thumbnail size |
| `ALLOWED_IMPORT_ROOTS` | *(empty)* | Restrict which folders may be imported |

No user-specific absolute path is hard-coded anywhere; defaults derive from the
repository location.

---

## Testing

```bash
make test            # backend + frontend
make test-backend    # pytest
make test-frontend   # vitest
make typecheck       # TypeScript
```

Coverage:

**Backend** — YOLO coordinate conversion and round-trip precision, project and
class management (including append-only indices), image import (recursion,
duplicates, corrupt files, allow-list), annotation CRUD and atomic bulk replace,
dataset generation, deterministic splitting, split disjointness, validation of
every documented error class, ZIP export, YOLO import round trip, all REST
endpoints, the CLI, path-traversal and upload safety, device detection and CPU
fallback, prediction parsing, metric parsing. Smart Select: mask RLE and
polygon tracing, YOLO polygon labels, prompt validation, embedding caching,
serialised inference, error mapping, the segment → refine → save → reload round
trip, the database migration, and real SAM / SAM 2 inference on the CPU (and
the GPU when present).

**Frontend** — screen↔image coordinate round trips, zoom-about-cursor, fit,
clamping, hit-testing at arbitrary zoom, move/resize, the annotation editor's
undo/redo (including one-undo-per-drag), the save payload, and keyboard
shortcuts. Smart Select: click/box/brush coordinates under zoom and pan, mask
and brush maths, candidates, refinement undo/redo, accept/reject, and the
page-level click → refine → accept → save → undo → reload flow.

Tests using PyTorch/Ultralytics skip automatically when those are not installed,
so the core suite runs on a bare checkout.

---

## Docker

**Optional** — the normal installation does not need it.

```bash
IMAGES_DIR=/home/you/photos docker compose up --build
# → http://127.0.0.1:8000, import from /images
```

Your photo folder is mounted **read-only**. GPU instructions:
[`docker/README.md`](docker/README.md).

---

## Troubleshooting

Full guide: [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).

| Problem | Fix |
|---|---|
| `Address already in use` on 8000 | `PORT=8010 ./start.sh` |
| `ModuleNotFoundError: No module named 'app'` | Run from `backend/` with `PYTHONPATH=.`, or use `scripts/` |
| `ImportError: libGL.so.1` | `pip install opencv-python-headless` or `sudo apt install libgl1` |
| "No annotated images found" | Annotate and save at least one image |
| "CUDA is not available" | Informational — it falls back to CPU. Install a CUDA PyTorch build for GPU |
| Training very slow | nano model, imgsz 320, small fixed batch |
| No detections at inference | Lower the confidence threshold; train more epochs |
| Training failed | `tail -50 data/models/<project>/<run_id>/train.log` |

Logs: `data/logs/app.log`, `training.log`, `cli.log`.

---

## Project structure

```
.
├── backend/
│   ├── app/
│   │   ├── main.py              FastAPI app, exception handlers, static mount
│   │   ├── config.py            Settings from env — no hard-coded paths
│   │   ├── database.py          SQLite engine and sessions
│   │   ├── cli.py               CLI — same services as the API
│   │   ├── training_worker.py   Background training subprocess
│   │   ├── errors.py            Domain errors → clean JSON
│   │   ├── api/                 Thin REST routers + dependencies
│   │   ├── models/              SQLAlchemy ORM
│   │   ├── schemas/             Pydantic contracts
│   │   ├── services/            ALL business and ML logic
│   │   │   └── segmentation/    Smart Select engine (SAM / SAM 2) + model manager
│   │   └── utils/               yolo, paths, imaging, device, masks, polygons
│   ├── tests/                   pytest suite
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── components/          AnnotationCanvas, SmartSelectPanel, sidebars, charts
│   │   ├── pages/               Projects, Annotation, Dataset, Training, Inference
│   │   ├── hooks/               useAnnotationEditor, useSmartSelect, useKeyboardShortcuts
│   │   ├── utils/geometry.ts    Pure canvas maths — unit tested
│   │   ├── utils/mask.ts        Pure mask / brush maths for Smart Select
│   │   ├── services/api.ts      Typed API client
│   │   └── test/                vitest suite
│   ├── package.json
│   └── vite.config.ts
│
├── data/                        Runtime output (gitignored)
│   ├── projects/ datasets/ models/ predictions/ logs/ weights/ app.db
│
├── scripts/                     setup, demo data, prepare, train, validate, predict
├── docker/                      Dockerfile + GPU guide
├── docs/                        ARCHITECTURE · DECISIONS · MODEL_VERSIONING
│                                ASSISTED_LABELLING · PRIVACY · WORKFLOW
│                                API · TROUBLESHOOTING · SMART_SELECT
├── CLAUDE.md                    Context for AI assistants — read this first
├── Makefile                     make install / dev / test / build
├── start.sh                     Start backend + frontend
└── .env.example
```

---

## For AI assistants and new contributors

Read [`CLAUDE.md`](CLAUDE.md) first. It states the project's rules — above all
the privacy requirement and the coordinate-system invariant — and explains where
everything lives.

---

## License

Provided as-is for local, private use.
