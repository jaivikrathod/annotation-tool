# Technical decisions and rationale

Every significant choice made while building this project, and why. The brief
said to make reasonable technical decisions autonomously and document them —
this is that record.

---

## D1. Annotations are stored as absolute image pixels, not normalised values

**Decision.** The `annotations` table stores `x1, y1, x2, y2` as float pixels in
the original image's coordinate system. YOLO normalised values are computed
only when writing label files.

**Why.** The user edits boxes repeatedly — draw, nudge, resize, re-classify. If
the canonical form were normalised, every edit would divide and re-multiply by
the image dimensions, accumulating floating-point drift over a session. Pixels
are the form the user actually sees, so what is stored is what was drawn.

**Consequence.** Conversion happens in exactly one place (`utils/yolo.py`) and
is covered by round-trip tests asserting sub-pixel accuracy on a 4K image.

---

## D2. Training runs in a separate OS process, not a thread or a task queue

**Decision.** `TrainingService` spawns `python -m app.training_worker` via
`subprocess.Popen` with `start_new_session=True`.

**Why.** Three concrete problems with the alternatives:

- *A thread* would hold the GIL through PyTorch's Python-level training loop and
  make the API sluggish, and a cooperative stop flag can be ignored by code
  blocked inside a C extension.
- *A task queue* (Celery, RQ, Dramatiq) needs a broker — Redis or RabbitMQ —
  which means another service to install and run. For a single-user local tool
  that is a real cost with no benefit.
- *A subprocess* gives a real PID to signal, full CPU parallelism, and crash
  isolation: a PyTorch segfault kills the worker, not the API server.

**Consequence.** Progress must cross a process boundary. It does so through the
database plus a small `status.json` the worker writes atomically, and through
Ultralytics' own `results.csv`. No IPC, no sockets.

---

## D3. SQLite for metadata, filesystem for pixels

**Decision.** SQLite holds projects, classes, images, annotations, datasets,
runs. Image binaries are never stored in the database — only absolute paths.

**Why.** Storing multi-megabyte blobs in SQLite bloats the file, slows every
query, and would mean *copying the user's private photographs into a second
place*. Referencing paths keeps exactly one copy of each image, where the user
put it. It also makes the privacy guarantee easy to verify: the database can be
inspected and contains no pixel data.

**Consequence.** Moving or deleting a source file breaks the reference. This is
detected and reported by dataset validation (`missing_image`) rather than
failing silently.

**Also.** WAL mode is enabled so the training worker and API can write
concurrently without lock contention.

---

## D4. Class indices are append-only

**Decision.** Deleting a class does *not* renumber the remaining classes. New
classes always take `max(class_index) + 1`.

**Why.** The class index is baked into every generated label file and into the
head of every trained model. Renumbering after a deletion would silently make
old datasets mean something different from what they meant when generated, and
would misinterpret every prediction from an existing model. Gaps in the index
sequence are harmless; renumbering is not.

---

## D5. Datasets and models are immutable, versioned snapshots

**Decision.** Each generation writes a new `v1`, `v2`, … directory. Each
training run writes to its own `run_<timestamp>/`. Nothing is ever overwritten.

**Why.** The user explicitly wants to keep improving a model over time and
compare versions. If generating a dataset mutated the previous one, the model
trained on it would become unreproducible. Disk is cheap; a lost experiment is
not.

---

## D6. Bulk replace is the primary save operation

**Decision.** The canvas saves with `PUT /api/images/{id}/annotations`, which
replaces the entire box set for that image in one transaction, rather than
issuing per-box POST/PUT/DELETE calls.

**Why.** It is idempotent (a retried save is harmless), it avoids partial state
if the browser disconnects mid-edit, and it matches how the user thinks — "this
is what is on this image now". Per-box endpoints still exist for scripted use.

**Safety property.** The whole incoming set is validated *before* any existing
row is deleted, so a rejected save can never destroy existing annotations.
There is a test for exactly this.

---

## D7. Model filenames are resolved at runtime

**Decision.** `utils/model_registry.py` maps size keys (`nano`, `small`, …) to
weight filenames for the newest generation the installed Ultralytics supports,
with fallbacks. No `yolov8n.pt` is hard-coded in the application logic.

**Why.** The brief explicitly asked not to hard-code obsolete model filenames.
Ultralytics ships new model generations regularly; pinning a filename would
quietly leave users on an old architecture after an upgrade.

**Default.** The nano model, because the user said they may train on a laptop.

---

## D8. A custom canvas instead of an annotation library

**Decision.** `AnnotationCanvas.tsx` is written directly against the 2D canvas
API, plus a pure geometry module.

**Why.** Candidate libraries (Konva, Fabric, react-image-annotate) each bring a
large dependency, their own event model, and their own coordinate conventions —
and the coordinate handling is precisely the part that must be exactly right and
fully testable here. The required feature set (draw, select, move, resize,
delete, zoom, pan) is about 400 lines of well-understood code. Keeping it in-
house also means no CDN or webfont fetch, which matters for offline operation.

**Consequence.** The maths lives in `utils/geometry.ts` as pure functions with
18 unit tests, independent of React and of the DOM.

---

## D9. Undo history stores whole snapshots, and a drag is one step

**Decision.** The undo stack holds complete box-list snapshots (capped at 100).
During a drag, updates pass `commit: false` and do not push history; one entry
is pushed when the gesture ends.

**Why.** Snapshots are trivially correct compared with an inverse-operation
command pattern, and a box list is small. Without the drag exception, moving a
box 40 pixels would create 40 undo entries and make Ctrl+Z useless.

---

## D10. Empty label files are kept as background examples

**Decision.** An image the user reviewed but drew no boxes on is exported with
an empty `.txt` file and counted as a valid training sample.

**Why.** This is standard YOLO practice: negative examples reduce false
positives. Discarding them would throw away the user's explicit judgement that
"there is nothing here", which is real information. Validation reports these as
`info`, not as an error.

---

## D11. Tiny datasets degrade gracefully instead of failing

**Decision.** If the requested ratios would leave the validation split empty,
one image is moved from train to val. With a single image, train and val share
it (with a warning).

**Why.** Ultralytics errors out on an empty validation set. A user testing the
tool with five images should get a working run and a warning, not a crash.

---

## D12. Errors are domain exceptions mapped to clean JSON

**Decision.** Services raise `NotFoundError`, `ValidationError`, `TrainingError`
etc. from `app/errors.py`. FastAPI handlers convert them to
`{code, message, detail}`. The catch-all handler logs the traceback locally and
returns a generic message.

**Why.** The brief required useful messages and no raw stack traces reaching the
user. Tying the HTTP status to the exception type keeps routers free of
error-mapping boilerplate.

---

## D13. Path validation, even though the server is local

**Decision.** Every path from the network goes through `utils/paths.py`:
filename sanitisation, an image-extension allow-list, and an optional
`ALLOWED_IMPORT_ROOTS` restriction. The server binds to `127.0.0.1`.

**Why.** Defence in depth. The app is local by design, but a malicious page in
the user's browser can still issue requests to localhost. The allow-list is
*optional* and empty by default because a single-user tool that could not read
the user's own photo folders would be useless — but it is there for anyone who
wants it tightened.

---

## D14. Ultralytics telemetry is explicitly disabled

**Decision.** The training worker sets `YOLO_OFFLINE`/`ULTRALYTICS_OFFLINE` and
calls `settings.update({"sync": False})` before training.

**Why.** Ultralytics ships optional analytics. The project's central requirement
is that nothing leaves the machine, so it is switched off explicitly rather than
assumed off.

---

## D15. A dependency-free SVG chart for training metrics

**Decision.** `TrainingChart.tsx` draws polylines in SVG by hand.

**Why.** The app must work fully offline, and a charting library (Recharts,
Chart.js, D3) would add hundreds of kilobytes for one chart type. Ultralytics
also writes its own PNG plots, which the evaluation view displays directly.

---

## D16. Pixel coordinates cross the API, not normalised ones

**Decision.** API payloads use image pixels, matching the database.

**Why.** It keeps one canonical representation across the whole stack. The
frontend already knows the image dimensions (it renders the image), so nothing
is gained by normalising on the wire, while a mismatch between two conventions
is a classic source of subtle bugs.

---

## D17. The CLI and API share the service layer literally

**Decision.** `cli.py` imports and calls the same service classes the routers
use, inside a `session_scope()` transaction.

**Why.** The brief required it, and it is the right structure regardless:
duplicated ML logic would inevitably drift, and the CLI is the natural place to
script long training jobs over SSH.

## D18. Smart Select outlines live on the existing annotation row

**Decision.** A nullable `polygon` column on `annotations`, with `x1..y2` always
kept equal to the polygon's bounds, rather than a separate segmentation table.

**Why.** Every existing consumer — dataset generation, validation, training,
auto-save, copy-previous, the YOLO preview — keeps working unchanged, because a
segmentation annotation *is* a box annotation with extra detail. A second store
would have needed its own save path, undo history and export, and the two
would drift. The polygon is authoritative on write, so the box can never
disagree with it.

## D19. Cache the image encoding; serialise inference

**Decision.** One process-wide engine, loaded once, with an LRU cache of image
encodings and a lock around every call. SAM 2.1 tiny is the default.

**Why.** SAM's encoder costs seconds per image on a CPU; its decoder costs
~0.1 s per prompt. Re-encoding on each click (what the first click-to-box did)
made refinement unusable. Measured on a 12-thread laptop: SAM 2.1 tiny encodes
in ~4 s and then answers each click in ~0.15 s; MobileSAM encodes in ~2 s but
its edges are coarser. The lock exists because parallel segmentations thrash
the CPU (316–560 s per click with seven in flight) and the cache is not
thread-safe. SAM 2.1 runs through Ultralytics, which was already a dependency.

Multi-click prompts are passed as **one** object of shape `(1, N, 2)`. A flat
`(N, 2)` list, which the original click-to-box used, is read by Ultralytics as N
separate one-click objects.

## D20. Full-resolution RLE masks; brush strokes replayed on top

**Decision.** Masks cross the API at full image resolution, run-length encoded
row-major. The browser keeps the model's candidate and the user's brush strokes
separately, and derives the visible mask by replaying the strokes.

**Why.** Full resolution keeps the "image pixels everywhere" invariant (D1,
D16): there is no second mask grid to convert between. RLE makes a 12 MP mask a
few kilobytes. Keeping strokes separate means a further click can regenerate
the model output without discarding manual fixes, and undo is a stack of small
immutable snapshots. Tracing the final mask into a polygon happens in the
backend with OpenCV, so contour logic exists exactly once.

## D21. Additive, automatic column migrations

**Decision.** `init_db` adds missing columns listed in
`database._ADDED_COLUMNS` (nullable, or with a constant default); there is no
migration framework. When `projects.task` is first added, projects that already
contain polygon outlines are marked `segment`, and all others `detect`.

**Why.** `create_all` never adds columns to existing tables, so an existing
`app.db` would break on the new `polygon` column. A single additive `ALTER
TABLE ... ADD COLUMN` is safe, idempotent and needs no user action. A framework
such as Alembic becomes worthwhile only if a destructive change is ever needed.

## D22. One task per project, rules in one module

**Decision.** A project has a `task` (`detect`, `segment`, `classify`).
`app/tasks.py` holds what each task implies (checkpoint suffix, default image
size, label format, which task switches are safe). Services ask it instead of
branching on strings of their own.

**Why.** The task changes four layers at once (UI tools, dataset layout,
training checkpoint, prediction parsing). Keeping the rules in one place means
a new task is added in one module plus the code that genuinely differs.

## D23. A classification label is a full-image annotation

**Decision.** In a classification project an image's class is stored as a
single `Annotation` row covering the whole image (`0, 0, width, height`). The
annotation service enforces "one per image, always full-frame".

**Why.** Everything that already works on annotations keeps working unchanged:
class deletion cascades, per-class counts, copy-previous, undo/redo in the
editor, auto-save and model-assisted labelling. A separate `images.class_id`
column would have needed a parallel path through each of those. The cost, a
box that carries no geometric meaning, is hidden behind the task check.

## D24. Image fields are a JSON schema on the project, values on the image

**Decision.** `projects.attribute_schema` lists the fields;
`images.attributes` holds the values as JSON. Values are validated on write
(`utils/attributes.py`), and required fields are checked at dataset validation
rather than on save.

**Why.** Fields differ per project and change often. JSON columns avoid a
migration for every change. Checking "required" late lets annotators work in
passes without the editor refusing to save.
