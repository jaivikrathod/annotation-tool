# Assisted labelling

Two features reduce how much you draw by hand. They solve different problems,
and one of them works before you have any model at all.

| Feature | Needs a trained model? | Best for |
|---|---|---|
| **Smart Select** (`X`) | No — uses a local segmentation model | A pixel-accurate outline of one object from a click |
| **Copy previous** (`C`) | No — works from image #2 | Consecutive shots framed almost identically |
| **Auto-label** (`L`) | Yes | Pre-labelling the bulk of a dataset once a first model exists |

---

## The golden rule

> **Nothing suggested is ever saved as final until you review it.**

Suggested boxes are:

- drawn **dashed** on the canvas, with a `?` in the label chip
- stored with `source = "model"` or `"copy"`, never `"manual"`
- **not** counted as reviewed — the image stays in the "To do" filter
- counted in the caption, e.g. *"3 boxes · 3 unconfirmed (dashed)"*

They become confirmed annotations the moment you press **Save** (or as soon as
auto-save fires). Editing a single suggested box also confirms that one box
immediately, since you have clearly looked at it.

This is why auto-labelling cannot quietly corrupt your dataset: every box in a
generated dataset was either drawn or explicitly accepted by you.

---

## 1. Smart Select (`X`)

Click an object and a promptable segmentation model (SAM 2.1, running locally)
returns its exact outline as a mask. Refine it with more clicks, a box or a
brush, pick the class, and **Accept**. Everything is covered in
[`SMART_SELECT.md`](SMART_SELECT.md).

Unlike the two features below, Smart Select output is **not** a pending
suggestion: you confirm it explicitly with Accept, so it is stored with
`source="manual"`, like a box you drew.

Quick reference: click = include, `Shift`/right-click = exclude, `R` box,
`B` / `E` add / remove area, `Enter` accept, `Esc` reject, `Ctrl+Z` undo a step.

The first click on an image encodes it (~4 s on a laptop CPU); every further
click on that image reuses the encoding and takes ~0.15 s. Inference is
serialised behind a lock because concurrent segmentations thrash the CPU —
measured at 316–560 s per click with seven in flight, versus seconds alone.

---

## 2. Copy previous (`C`)

Copies the previous image's boxes onto the current one.

**Use it when** you shot a run of photographs with the subject in roughly the
same place. Copy, nudge the box, `S`, `N`. That is typically three keystrokes
per image instead of a fresh drag.

Details:

- Defaults to the **previous image in filename order** — the same image `P`
  would take you to.
- If the two images differ in size, boxes are **rescaled proportionally**.
- Replaces the current boxes by default.
- Refuses, with a clear message, on the first image or when the source image
  has no annotations.

---

## 3. Auto-label (`L`)

Runs your trained model on the image and turns its detections into suggestions.

This is the chicken-and-egg part, and it is unavoidable in any tool — including
Roboflow:

```
Annotate ~20-50 images by hand
        ↓
Train a first model
        ↓
Auto-label the rest  ←── now you only confirm and correct
        ↓
Retrain on the bigger dataset  →  better suggestions next round
```

The button is disabled until a model exists, with a tooltip explaining why.

### Batch: label everything at once

On the **Dataset** tab, *Auto-label with your model* pre-labels every
**unreviewed** image in one pass, then you walk through them confirming.

Two safeguards:

- **Only unreviewed images are touched by default** — images you have already
  annotated are skipped entirely.
- Re-running auto-label only replaces its **own** previous suggestions. Boxes
  you drew or confirmed are never deleted by it.

### Class matching is by name

A model's class names are matched to your project's classes **by name**, not by
index, because a model trained in another project may number classes
differently. Detections whose class this project does not define are skipped and
reported (*"Ignored classes not in this project: …"*) rather than being
misfiled under the wrong label.

### Confidence threshold

Lower (0.10–0.20) suggests more boxes — more to delete, fewer to draw.
Higher (0.40+) suggests only confident boxes — less noise, more missed objects.
0.25 is a sensible default.

If auto-label finds nothing, the model is probably under-trained rather than
broken: correct boxes with very low confidence is the usual early-training
signature. Train more epochs, or lower the threshold.

---

## Keyboard shortcuts

| Key | Action |
|---|---|
| `X` | Toggle Smart Select (click an object to outline it) |
| `C` | Copy previous image's boxes |
| `L` | Auto-label this image with the trained model |
| `S` | **Save — this is what confirms suggestions** |
| `Delete` | Remove the selected (e.g. wrong) suggestion |
| `Ctrl+Z` | Undo the whole batch of suggestions |

---

## API

```jsonc
// POST /api/ai/segment  -> candidate masks and polygons, saves nothing (see API.md)
{ "image_id": 12, "points": [{ "x": 1642, "y": 2874, "positive": true }], "box": null }

// POST /api/images/{image_id}/smart-box  -> legacy: only the object's bounding box
{ "points": [{ "x": 1642, "y": 2874, "positive": true }], "model": null }

// POST /api/images/{image_id}/copy-annotations
{ "from_image_id": null, "replace": true, "scale_to_fit": true }

// POST /api/images/{image_id}/auto-annotate
{ "run_id": null, "confidence_threshold": 0.25, "replace": true }

// POST /api/projects/{project_id}/auto-annotate
{ "confidence_threshold": 0.25, "only_unannotated": true, "max_images": 500 }
```

The batch response reports what happened:

```jsonc
{
  "images_processed": 120,
  "images_with_suggestions": 113,
  "annotations_created": 128,
  "skipped_unmapped_classes": [],
  "errors": []
}
```
