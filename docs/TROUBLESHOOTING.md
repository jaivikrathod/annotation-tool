# Troubleshooting

---

## Installation

### `python3 -m venv .venv` fails
```bash
sudo apt install python3-venv python3-dev
```

### `pip install torch` is enormous or fails
Install the CPU build explicitly — it is far smaller than the CUDA one:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### `ImportError: libGL.so.1` from OpenCV
The headless build avoids this. If something pulled in the full build:
```bash
pip uninstall -y opencv-python
pip install opencv-python-headless
```
Or install the system library: `sudo apt install libgl1`.

### Node/npm too old
This project needs Node 18+. Check with `node --version`, and install a current
version from NodeSource or `nvm` if needed.

---

## Starting the application

### `Address already in use` on port 8000
Something else on your machine owns that port. Find it:
```bash
ss -tlnp | grep 8000
```
Then either stop it, or run this project on another port:
```bash
# Terminal 1
PORT=8010 ./start.sh
# or manually:
cd backend && PYTHONPATH=. python -m uvicorn app.main:app --port 8010
```
If you change the backend port you must also point the frontend at it:
```bash
cd frontend && VITE_API_TARGET=http://127.0.0.1:8010 npm run dev
```

### `ModuleNotFoundError: No module named 'app'`
The CLI and server must run from the `backend/` directory with it on the path:
```bash
cd backend && PYTHONPATH=. python -m app.cli --help
```
Or use the wrappers in `scripts/`, which handle this for you.

### The frontend loads but every request fails
Check the backend is up: `curl http://127.0.0.1:8000/api/system/health`.
The API client uses a relative `/api` path, proxied by Vite in development — so
a "Could not reach the local backend" message means the backend is down or on a
different port.

---

## Images

### "Image could not be loaded"
The file was moved, deleted, or is not really an image. Run the dataset
validator — it reports every missing or corrupt file by name. Re-import the
folder after fixing.

### Import found 0 images
- Check the path is **absolute** and spelled correctly.
- Only `.jpg .jpeg .png .webp .bmp` are supported.
- If `ALLOWED_IMPORT_ROOTS` is set in `.env`, the folder must be inside it.

### Thumbnails are blank
They are generated on first request and cached under
`data/projects/<slug>/thumbnails/`. Delete that folder to force regeneration.

---

## Annotation

### Boxes appear in the wrong place
This should not happen — coordinates are stored in original-image pixels and
the geometry is unit-tested. If you see it, check the image was not edited or
replaced on disk after import (the stored width/height would be stale).
Re-import it. Please note the image dimensions when reporting.

### Cannot draw a box
Select a class first — the cursor shows `not-allowed` when no class is active.
Also check you are in **Draw mode**, not Pan mode (`A` toggles).

### My annotations were not saved
The indicator in the toolbar shows the state. If it reads **Save failed**, the
error banner explains why. Auto-save fires about a second after you stop
editing; `S` saves immediately. Annotations are never deleted by a failed save.

---

## Smart Select

The full table is in [`SMART_SELECT.md`](SMART_SELECT.md#10-troubleshooting).
The most common cases:

### "The Smart Select model … is not installed" / "could not be downloaded"

Download it once while online: `make smart-select-model`. On an offline
machine, copy the `.pt` file into `data/weights/`.

### The first click on each image is slow

Expected on a CPU: the image is encoded once (~4 s with SAM 2.1 tiny), after
which each click takes ~0.15 s. For faster encoding use
`SMART_SELECT_MODEL=mobile_sam.pt`, or a GPU.

### "… ran out of memory"

Set `SMART_SELECT_DEVICE=cpu`, or use a smaller checkpoint.

### The mask is offset or rotated relative to the photo

The image was imported before EXIF rotation was honoured. Run
`python -m app.cli repair-images <project_id>`.

## Dataset

### "No annotated images found"
Annotate at least one image, and make sure it was actually saved (the status
should read **Saved ✓**).

### "Add at least one class before generating a dataset"
Add a class on the Projects page or in the right-hand annotation panel.

### Validation reports unannotated images
That is a warning, not an error. Unannotated images are simply excluded. If an
image genuinely contains no object, open it and save with no boxes — it then
becomes a useful background example.

### The test split is empty
With very few images the ratios round down to zero. The generator moves an image
into `val` automatically so training can run, but `test` may stay empty. Add more
images, or set the test ratio to 0 and evaluate on `val`.

---

## Training

### "No dataset has been generated yet"
Generate one on the Dataset page first — training needs a `data.yaml`.

### "A training run is already in progress"
Only one run per project at a time. Stop it, or wait for it to finish.

### Training fails immediately
Check the log:
```bash
tail -50 data/models/<project>/<run_id>/train.log
tail -50 data/logs/training.log
```
Common causes: the dataset directory was deleted, the machine ran out of memory
(lower the batch size or image size), or PyTorch is not installed.

### Training is very slow
On a CPU this is expected. To speed it up:
- Use the **nano** model.
- Lower the image size to 320.
- Set a small fixed batch size (8 or 16) rather than `-1`.
- Reduce the number of epochs.

A GPU is roughly 10–50× faster.

### `CUDA is not available. Falling back to CPU.`
Informational, not an error — the app never crashes over a missing GPU. To use a
GPU, install a CUDA build of PyTorch matching your driver:
```bash
nvidia-smi   # check the driver/CUDA version
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
Then confirm with `GET /api/system/devices`.

### Out of memory (CUDA or RAM)
Lower the batch size, then the image size. `batch_size: -1` lets Ultralytics
pick on GPU, but a fixed small value is safer on a constrained machine.

---

## Inference

### No detections at all
Usually one of:

1. **The confidence threshold is too high.** Lower it to 0.10 or 0.05 and retry.
2. **The model is under-trained.** A telltale sign is high recall and mAP50 but
   very low precision, meaning the model localizes correctly but scores every
   box low. Train for more epochs — confidence rises substantially with
   training. A 12-epoch run on a small dataset can produce correct boxes with
   confidences around 0.01.
3. **Too little training data.** Detection generally needs dozens of examples
   per class, ideally a few hundred.

### "No trained model is available for this project"
Train one first, or check the run actually produced weights
(`data/models/<project>/<run_id>/weights/best.pt`).

### "Unsupported file type"
Only image extensions are accepted on upload. This is deliberate — the server
never accepts arbitrary files.

---

## Data and recovery

### Where is everything?
```bash
curl -s http://127.0.0.1:8000/api/system/info | python -m json.tool
```

### Reset everything
```bash
rm -rf data/            # deletes the database, datasets, models, predictions
python scripts/setup.py # recreate
```
**Your original image files are not in `data/` and are not affected.**

### Back up the important parts
```bash
tar czf backup.tar.gz data/app.db data/models data/datasets
```
`data/app.db` holds every annotation you have drawn — back that up above all.

---

## Getting more detail

```bash
tail -f data/logs/app.log        # API
tail -f data/logs/training.log   # training worker
tail -f data/logs/cli.log        # CLI
```

Set `LOG_LEVEL=DEBUG` in `.env` for more verbosity. The API deliberately returns
short messages rather than stack traces; the full traceback is always in
`data/logs/app.log`.
