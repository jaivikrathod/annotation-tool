# The workflow, step by step

The complete path from a folder of photographs to a working detector.

```
Create Project → Add Classes → Import Images → Annotate → Generate Dataset
     → Validate → Preview → Train → Evaluate → Test New Images → Retrain
```

---

## 1. Create a project

**Projects page** → *New project*.

Give it a name and, optionally, comma-separated class names:

```
Name:    Pregnancy Test Detection
Classes: pregnancy_test_kit
```

Each project keeps its own images, classes, datasets, models, predictions and
training history, so unrelated work never mixes.

CLI: `python -m app.cli create-project "Pregnancy Test Detection" -c pregnancy_test_kit`

---

## 2. Add classes

Classes can be added at any time, from the Projects page or the right-hand panel
while annotating.

**Naming:** spaces become underscores, so `pregnancy test kit` →
`pregnancy_test_kit`. The name is what appears in `data.yaml` and in
predictions.

**Important:** class indices are permanent. Class 0 stays class 0 forever, even
if you delete a class added after it. This is what keeps old datasets and
trained models meaningful.

---

## 3. Import images

**Projects page** → *Import folder* → type the absolute path:

```
/home/you/photos/pregnancy_tests
```

- Subfolders are searched recursively.
- Supported: `.jpg .jpeg .png .webp .bmp`
- Duplicate detection is by SHA-256, so the same photo under two names is
  imported once.
- Unreadable files are reported and skipped rather than aborting the import.
- **Images are read in place.** Nothing is copied or uploaded.

CLI: `python -m app.cli import-images 1 ~/photos/pregnancy_tests`

---

## 4. Annotate

**Annotate tab.** The layout is: image list on the left, canvas in the middle,
classes on the right.

### Drawing a box
1. Click a class in the right panel (or press `1`–`9`).
2. Click and drag on the image around the object.
3. The box is created and selected.

For the worked example: draw the box tightly around the **pregnancy test kit**
itself — not around the person holding it. The model learns *where the kit is*,
so the box should contain the kit and as little else as possible.

### Smart Select: outline an object with a click
Instead of dragging a box, press `X` (or **✦ Smart Select**) and click the
object. A local AI model (SAM 2.1) outlines its real shape.

1. **Click the object.** The first click on an image takes a few seconds on a
   CPU; further clicks are near-instant.
2. **Refine** if needed: click more of it, `Shift`-/right-click background to
   exclude, drag a **Box** (`R`), paint with **Add area** (`B`) / **Remove area**
   (`E`), or pick another **candidate**.
3. Choose the **class** in the Smart Select strip and press **Accept** (`Enter`).

The result is a normal annotation — its box is the outline's bounds — so it is
saved, undone and exported like any other. One-time setup and details:
[`SMART_SELECT.md`](SMART_SELECT.md).

### Editing
- **Select** — click a box.
- **Move** — drag from inside it.
- **Resize** — drag one of the eight handles.
- **Change class** — use the dropdown in the Selection panel.
- **Delete** — press `Delete`, or the button in the Selection panel.

### Navigating and zooming
- Mouse wheel zooms **about the cursor**; the pixel under the pointer stays put.
- Drag with the middle button, or hold `Alt`, or press `A` for pan mode.
- `F` fits the image to the window.

Boxes stay correctly aligned at every zoom level because coordinates are stored
in original-image pixels, not screen pixels.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `1`–`9` | Select class 1–9 |
| `A` | Toggle draw / pan mode |
| `N` | Next image (saves first) |
| `P` | Previous image (saves first) |
| `S` / `Ctrl+S` | Save now |
| `Delete` / `Backspace` | Delete the selected box |
| `Ctrl+Z` | Undo |
| `Ctrl+Y` / `Ctrl+Shift+Z` | Redo |
| `F` | Fit to screen |
| `Escape` | Deselect |
| `X` | Toggle Smart Select |
| `Enter` / `Esc` | Accept / reject the Smart Select selection |
| `V` `R` `B` `E` | Smart Select tools: point, box, add area, remove area |
| `[` / `]` | Smaller / larger Smart Select brush |

### Saving
Auto-save runs about a second after you stop editing. The indicator reads
**Saved ✓**, **Unsaved changes**, **Saving…** or **Save failed**. Navigating
away with `N`/`P` saves first, and the browser warns before closing a tab with
unsaved work.

### Images with no object
If an image genuinely contains no instance of your classes, save it with no
boxes. It becomes a **background example**, which reduces false positives — this
is standard and useful, not a gap in your data.

---

## 5. Generate the dataset

**Dataset tab.**

1. **Validate** first. The report checks for missing files, malformed labels,
   unknown class IDs, out-of-range coordinates, zero-size boxes, duplicates and
   corrupted images. Fix any **errors** before training; warnings are usually
   fine.

2. **Choose the split.** Default 70 / 20 / 10:
   - **train** — what the model learns from
   - **val** — checked each epoch; selects `best.pt`
   - **test** — held back for a final honest score

   The seed makes the split deterministic. No image is ever in two splits.

3. **Generate.** This writes:

   ```
   data/datasets/<project>/v1/
   ├── images/{train,val,test}/
   ├── labels/{train,val,test}/
   └── data.yaml
   ```

   Each generation creates a **new version**. Old ones are kept.

4. **Preview.** Look at several random annotated images. This is the cheapest
   possible place to catch a systematically mislabelled box.

CLI: `python scripts/prepare_dataset.py --project-id 1`

---

## 6. Train

**Train tab.**

| Setting | Guidance |
|---|---|
| **Dataset** | Usually the newest version |
| **Training mode** | *Pretrained* is the safe default — see `MODEL_VERSIONING.md` |
| **Model size** | **nano** on a laptop/CPU; small or medium with a GPU |
| **Epochs** | 100 is a reasonable start; more for small datasets |
| **Image size** | 640 is standard; 320 is much faster on CPU |
| **Batch size** | `-1` auto-selects on GPU; a small fixed value on CPU |
| **Device** | Auto detects CUDA and falls back to CPU safely |

Training runs in a **background process**, so the UI stays responsive and you
can navigate away. Progress, live loss/accuracy curves and the log tail update
as it runs. **Stop training** saves `last.pt` before exiting.

CLI: `python scripts/train.py --project-id 1 --epochs 100 --model nano`

### Reading the metrics
- **mAP50** — overall accuracy at a loose overlap threshold. Rises quickly.
- **mAP50-95** — the strict, honest number. Compare models on this.
- **Precision** — of what it found, how much was right (low = false positives).
- **Recall** — of what was there, how much it found (low = missed objects).
- **Losses** should fall. Training loss falling while validation loss rises
  means overfitting: add more images or fewer epochs.

If precision is very low while recall is high and mAP50 is high, the model is
localizing well but is not yet *confident* — it is under-trained. Train longer.

---

## 7. Evaluate

After a run finishes, **Evaluate on val** or **Evaluate on test**. This runs the
real Ultralytics validator and shows precision, recall, mAP50, mAP50-95, plus
the confusion matrix, PR curve and training curves.

Then **Show difficult examples** to list:
- **false negatives** — labelled objects the model missed
- **false positives** — detections where nothing is labelled
- **low confidence** — found, but unsure
- **multi detection** — more boxes than labels

These tell you what to annotate next.

CLI: `python scripts/validate.py --run-id run_20260914_153000 --split test --difficult`

---

## 8. Run inference on new images

**Inference tab.** Choose a model, set the confidence threshold, then either
pick a file, type an image path, or point at a folder for batch inference.

Results show the class, the confidence and the box, e.g.

```
pregnancy_test_kit   confidence: 0.94
bbox: (120, 250) → (450, 520)
```

Everything is saved under `data/predictions/<project>/<run_id>/`: annotated
images plus a `results.json`.

**Confidence threshold:** 0.25 is a good default. Lower it to catch more
objects at the cost of false positives; raise it when you only want confident
detections. If you get no detections at all, try lowering it — an under-trained
model produces correct boxes with low scores.

CLI: `python scripts/predict.py --project-id 1 --source ~/photos/new_test.jpg`

---

## 9. Improve the model (active learning)

On the **Inference tab**, *Active learning* scores a folder of new images and
surfaces the ones the model is unsure about — no detection, a low best score, or
suspiciously many boxes. Those candidates are imported into the project, ready
to annotate.

The loop:

```
Run the model on new photos
        ↓
Find the low-confidence ones
        ↓
Annotate them
        ↓
Regenerate the dataset  (old + new images, automatically)
        ↓
Retrain
```

Annotating the images the model finds hard is far more efficient than
annotating random ones.

---

## 10. Retrain

Import and annotate the new images, then **regenerate the dataset**. The new
version automatically contains **all** annotated images — old and new.

Then train again, either from pretrained weights or continuing from your
previous model.

> **Read `MODEL_VERSIONING.md` before retraining.** The key point: a model does
> not remember its old training images, so always train on the combined
> dataset — which is exactly what regenerating gives you.

Finally, evaluate old and new models on the **same test split** and keep the
better one. No model is ever overwritten.
