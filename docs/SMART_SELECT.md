# Smart Select — local AI segmentation

Smart Select turns a click (or a box) into a **pixel-accurate outline** of the
object, which you can refine by hand and then save as a normal annotation.
It is the local equivalent of the "smart polygon" tools in hosted annotation
platforms, and it runs **entirely on this machine**.

> **Privacy.** The image is read from local disk by the backend. It is never
> uploaded, and no prompt, mask or annotation leaves the computer. The only
> network access is the one-time download of the model checkpoint, from the
> same Ultralytics release assets the YOLO weights come from. After that,
> Smart Select works with the network unplugged.

---

## Contents

1. [Installation](#1-installation)
2. [Model download](#2-model-download)
3. [CPU setup](#3-cpu-setup)
4. [GPU setup](#4-gpu-setup)
5. [Running and using it](#5-running-and-using-it)
6. [How it works](#6-how-it-works)
7. [Supported models](#7-supported-models)
8. [Hardware requirements](#8-hardware-requirements)
9. [Configuration](#9-configuration)
10. [Troubleshooting](#10-troubleshooting)
11. [Limitations](#11-limitations)

---

## 1. Installation

Nothing extra is needed. Smart Select uses packages already in
`backend/requirements.txt`: **Ultralytics** (which ships SAM, MobileSAM and
SAM 2), **PyTorch** and **OpenCV**.

```bash
make install        # CPU PyTorch
# or
make install-gpu    # CUDA PyTorch
```

## 2. Model download

The checkpoint is not in Git (it is 40–430 MB). Fetch it once while online:

```bash
make smart-select-model
# equivalent to:
python scripts/download_smart_select_model.py --verify
```

Other models:

```bash
python scripts/download_smart_select_model.py --model mobile_sam.pt
python scripts/download_smart_select_model.py --model sam2.1_b.pt
```

Files land in `data/weights/` (or `PRETRAINED_WEIGHTS_DIR`). To install on an
air-gapped machine, copy the `.pt` file into that directory and set
`SMART_SELECT_ALLOW_DOWNLOAD=false`.

If you skip this step, the checkpoint downloads automatically the first time
you use Smart Select (unless downloads are disabled). The server never
downloads at startup.

Check the result:

```bash
cd backend && PYTHONPATH=. python -m app.cli smart-select-status
```

## 3. CPU setup

The default. No configuration is required: with no CUDA GPU present, the
device resolves to `cpu`. To force the CPU even when a GPU exists (for example
while the GPU is busy training):

```bash
SMART_SELECT_DEVICE=cpu
```

Segmentation is deliberately run **one request at a time**: it already uses
every core, so parallel requests would only slow each other down.

## 4. GPU setup

1. Install the CUDA build of PyTorch: `make install-gpu`.
2. Confirm: `python -c "import torch; print(torch.cuda.is_available())"`.
3. Leave `SMART_SELECT_DEVICE=auto` (or set `cuda` / `cuda:1`).

With `auto`, a CUDA GPU is used when available, then Apple MPS, then the CPU.
If the model cannot be loaded on the GPU (for example, out of memory), the
backend logs a warning and **falls back to the CPU** instead of disabling the
tool. The device actually in use is shown in the Smart Select panel, on the
Projects page, and at `GET /api/ai/status`.

## 5. Running and using it

Start the app as usual (`make dev` or `./start.sh`), open a project's
**Annotate** tab and pick an image.

| Step | What to do |
|---|---|
| 1 | Press **`X`** or click **✦ Smart Select**. A control strip appears above the canvas. |
| 2 | **Click the object.** After the first click on an image (a few seconds on a CPU) a coloured mask appears. |
| 3 | If several **candidates** are offered (one click is ambiguous: a part or the whole?), click `1`, `2`, `3` in the strip. The best-scoring one is chosen by default. |
| 4 | **Refine with clicks**: click another part of the object to grow the mask; **Shift-click or right-click** marks background to exclude. Or switch **Include/Exclude** in the strip. |
| 5 | **Or use a box**: tool **Box** (`R`), drag around the object. Best when similar objects are close together. |
| 6 | **Fix details by hand**: **Add area** (`B`) paints pixels in, **Remove area** (`E`) paints them out. `[` / `]` change the brush size. |
| 7 | Choose the **class** in the strip (the same classes as the right-hand panel; `1`–`9` also work). |
| 8 | **Accept** (`Enter`). The outline becomes an annotation. **Reject** (`Esc`) discards it. |
| 9 | Save as normal (`S`, or auto-save). |

Undo/redo:

- While a selection is in progress, **`Ctrl+Z` / `Ctrl+Y`** undo and redo its
  steps: clicks, box, brush strokes and candidate choice.
- After **Accept**, the same keys undo and redo the annotation itself, like any
  box you drew.

Zoom (mouse wheel) and pan (middle-drag or `Alt`-drag) work as usual while
Smart Select is on; the mask stays aligned at any zoom level.

An accepted Smart Select annotation behaves like any other box: select it to
change its class, move or resize it (the outline follows), or delete it.

## 6. How it works

```
 Browser (canvas, image pixels)            Backend (localhost)                  Model (in-process)
 ──────────────────────────────            ───────────────────                  ──────────────────
 click / box ──► POST /api/ai/segment ──►  validate prompt vs. image size ──►  image encoder (once per image,
                 {image_id, points, box}   read image from local disk            cached for the last N images)
                                           (EXIF rotation applied)             prompt decoder (~0.1 s per click)
 mask overlay ◄── candidates: RLE mask, ◄── rank by score, drop empties
                  polygon, bbox, score      and duplicates
 brush strokes replayed on top of mask
 Accept ───────► POST /api/ai/polygonize ► trace largest region → polygon
 editor.addBox({bbox, polygon}) ─────────► PUT /api/images/{id}/annotations  (the normal save)
```

- **Coordinates.** Every prompt, mask and polygon is in original image pixels,
  the same space as boxes. Screen conversion happens only in the canvas
  (`utils/geometry.ts`).
- **Speed.** SAM's image encoder is the slow part; the prompt decoder is fast.
  The encoding is cached per image, so only the first click on an image is
  slow, and returning to one of the last few images is instant.
- **One model in memory.** The model is loaded once — in the background at
  startup if its weights are present, otherwise on first use — and reused for
  every request. A process-wide lock serialises inference.
- **Masks on the wire** are full-resolution, run-length encoded (a few KB).
- **Refinement** keeps your brush strokes separate from the model output, so
  adding another click regenerates the mask *and* keeps your manual fixes.

### How the mask becomes an annotation

On **Accept** the mask (model output plus your strokes) is traced into a
polygon (largest connected region, simplified to at most 400 vertices) and
stored on the ordinary `annotations` row:

| Field | Value |
|---|---|
| `class_label_id` | the class chosen in the strip |
| `polygon` | `[[x, y], ...]` in image pixels |
| `x1, y1, x2, y2` | the polygon's bounds, always kept in sync |
| `source` | `manual` — a human accepted it |

Because the box columns always hold the outline's bounds, **everything that
works on boxes keeps working**: detection datasets, training, validation,
evaluation and the YOLO preview. No second annotation system exists.

### Exporting outlines

On the **Dataset** tab, choose **Labels → Polygons (segmentation)** (CLI:
`generate-dataset --segment`). Each label line is then
`class x1 y1 x2 y2 x3 y3 ...` (normalised); plain boxes are written as
rectangles. Ultralytics detection training accepts this format too, so the
same dataset trains the same detector. Importing a YOLO dataset with polygon
labels restores the outlines.

## 7. Supported models

| Checkpoint | Family | Size | Notes |
|---|---|---|---|
| **`sam2.1_t.pt`** (default) | SAM 2.1 tiny | 75 MB | Best quality/speed balance on a CPU |
| `mobile_sam.pt` | MobileSAM | 39 MB | Encodes ~2x faster; coarser edges |
| `sam2.1_s.pt` | SAM 2.1 small | 88 MB | |
| `sam2.1_b.pt` | SAM 2.1 base+ | 154 MB | Better edges; a GPU is recommended |
| `sam2.1_l.pt` | SAM 2.1 large | 428 MB | GPU only in practice |
| `sam2_t.pt`, `sam2_s.pt`, `sam2_b.pt` | SAM 2 | 75–154 MB | Previous SAM 2 release |
| `sam_b.pt`, `sam_l.pt` | SAM (original) | 358 MB–1.2 GB | Heavy; kept for compatibility |

**Why SAM 2.1 tiny by default:** it is the current Segment Anything release,
it runs through Ultralytics (already a dependency, so no new package), it is
licensed for local use, and its tiny variant is fast enough to feel
interactive on a laptop CPU once the image is encoded.

Select with `SMART_SELECT_MODEL` (the older `SMART_BOX_MODEL` name is still
honoured). Only the listed filenames are accepted, so a request cannot load an
arbitrary file.

### Replacing the model

The engine is behind an interface (`backend/app/services/segmentation/base.py`).
A different promptable model only needs a `SegmentationEngine` implementation
that accepts point/box prompts in image pixels and returns full-resolution
masks. The API, frontend, editor and storage do not change. A future
text-prompted detector ("find every pregnancy test") would produce box prompts
for the same engine.

## 8. Hardware requirements

Measured on a 12-thread laptop CPU (no GPU), SAM 2.1 tiny:

| Operation | Time |
|---|---|
| Model load (once) | ~0.3 s |
| First click on an image (encoder) | ~4 s |
| Each further click, box or candidate | ~0.15 s |
| Returning to a recently used image | ~0.15 s (cached) |

MobileSAM encodes in ~2 s on the same machine. A CUDA GPU makes encoding
roughly an order of magnitude faster.

| | Minimum | Recommended |
|---|---|---|
| RAM | 4 GB free | 8 GB+ |
| CPU | any x86-64 / ARM64 | 8+ threads |
| GPU | not required | NVIDIA with 4 GB+ VRAM for `sam2.1_b`/`_l` |
| Disk | 40–430 MB per checkpoint | |

Each cached image encoding uses roughly 15–40 MB of RAM (plus the decoded
image); `SMART_SELECT_CACHE_SIZE` controls how many are kept.

## 9. Configuration

All optional, in `.env` or the environment:

| Variable | Default | Meaning |
|---|---|---|
| `SMART_SELECT_MODEL` | `sam2.1_t.pt` | Checkpoint (see the table above) |
| `SMART_SELECT_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:N`, `mps` |
| `SMART_SELECT_PRELOAD` | `true` | Load in the background at startup if the weights are present |
| `SMART_SELECT_ALLOW_DOWNLOAD` | `true` | Download a missing checkpoint on first use |
| `SMART_SELECT_CACHE_SIZE` | `3` | Image encodings kept in memory |
| `PRETRAINED_WEIGHTS_DIR` | `data/weights` | Where checkpoints are stored |

## 10. Troubleshooting

| Message / symptom | Cause and fix |
|---|---|
| *"The Smart Select model … is not installed"* | Downloads are disabled and the file is missing. Run `python scripts/download_smart_select_model.py` while online, or copy the file into `data/weights/`. |
| *"… could not be downloaded"* | No network on first use. Download once while online (above). |
| *"… could not be loaded"* | Corrupt or partial checkpoint. Delete it from `data/weights/` and download again. |
| *"No object was found there"* | The click landed on background, or the object is tiny. Click nearer its middle, zoom in, or draw a box. |
| *"Point … is outside the image"* | Clicks off the photo are ignored by the canvas; this only appears for API callers. |
| *"… ran out of memory"* | GPU too small for the model. Use `SMART_SELECT_DEVICE=cpu` or a smaller model (`sam2.1_t.pt`, `mobile_sam.pt`). |
| *"Smart Select is still busy…"* | Another segmentation held the model for 30 s (e.g. a very large first encode on a slow CPU). Try again. |
| *"… took too long to respond"* | The backend did not answer within 2 minutes. Check `data/logs/app.log`. |
| *"… is WxH on disk but was recorded as …"* | The image was imported before EXIF rotation was honoured. Run `python -m app.cli repair-images <project_id>`. |
| First click slow, later clicks fast | Expected: the first click encodes the image. |
| Every click slow | Check the panel: are you on `CPU` with a large model? Also make sure nothing else is saturating the CPU (e.g. training). |
| The mask covers the hand as well as the kit | Add an **Exclude** point on the hand, or use **Remove area**. |
| Only part of the object is selected | Pick another candidate, click the missing part, or draw a box. |
| *"The selection had N separate regions…"* | Only the largest region is stored. Join the parts with **Add area** before accepting. |

Diagnostics: `GET /api/ai/status`, `python -m app.cli smart-select-status`, and
the Smart Select lines in `data/logs/app.log`.

## 11. Limitations

- **One polygon per annotation.** If a mask has several disconnected regions
  (an object split by an occluding finger), only the largest becomes the
  outline. Join the parts with **Add area** first.
- **Previous masks are not fed back to the model.** Refinement uses points, a
  box and your brush strokes. Ultralytics' mask-prompt path is not reliable
  across SAM versions, so it is not used.
- **Training is still detection.** Outlines are stored and exported, but the
  Training tab trains a detector. A segmentation dataset is ready for a
  `yolo11n-seg` model trained outside the app.
- **CPU first click.** Encoding a large photo takes seconds on a CPU; there is
  no way around the encoder cost, only caching it.
- **Brush strokes are pixel edits** at full image resolution, so extremely
  large images (50 MP+) make painting less smooth in the browser.
