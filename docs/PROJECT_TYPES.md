# Project types, settings and image fields

Every project picks a **task type** when it is created. The task decides how
you label, how datasets are written and which model is trained. On top of that
each project can define its own **image fields** and **training defaults**.
All rules for a task live in `backend/app/tasks.py`.

| | Object detection | Instance segmentation | Image classification |
|---|---|---|---|
| You label | Boxes around objects | Outlines (polygons / Smart Select); plain boxes are allowed | One class per whole image |
| Annotate page | Box tool, Smart Select | Box tool, Smart Select | Class picker, keys 1–9, optional "next image after choosing" |
| Dataset on disk | `images/`, `labels/` (YOLO boxes) | `images/`, `labels/` (YOLO polygons) | `train/<class>/`, `val/<class>/`, `test/<class>/` |
| Pretrained start | `yolo11n.pt` (n/s/m/l) | `yolo11n-seg.pt` | `yolo11n-cls.pt` |
| Default image size | 640 | 640 | 224 |
| Headline metric | mAP50 | Mask mAP50 (box mAP also shown) | Top-1 accuracy (top-5 also shown) |
| Predictions | Boxes | Boxes + outlines | Ranked classes |
| COCO import/export | ✓ | ✓ | — (use the dataset or a project package) |

## Changing the task later

**Settings → Task type.** Detection and segmentation convert freely: an outline
has a bounding box, and a box is a four-point outline. Switching to or from
classification is only allowed while the project has no labels, because a
classification label means something different. In that case, create a new
project instead.

## Image fields

Image fields are questions answered once per image, next to the labels. They
are configured under **Settings → Image fields**. Examples are a pregnancy test
*result*, a *date visible* flag, or a free-text note.

| Type | Editor | Stored as |
|---|---|---|
| Choice | Drop-down of the given options | the chosen string |
| Yes / no | Checkbox | `true` / `false` |
| Text | Text box (saved on blur / Enter) | string, max 500 chars |
| Number | Number box | number |

- Values are saved as soon as they change. Empty values are simply absent.
- **Required** fields are not enforced on save, so you can label in several
  passes. Dataset validation warns about reviewed images that still lack them.
- Every generated dataset contains `attributes.csv`, with one row per dataset
  image (its path inside the dataset) and one column per field.
- Removing a field hides it. Values already entered are kept, and they come
  back if a field with the same key is added again.

## Training defaults

**Settings → Training defaults** stores the model size, image size, epochs,
batch size and train/val/test split. The Dataset and Train pages start from
these values, and you can still change them for a single run.

## Templates

The **New project** form offers presets that fill in task, classes, image fields
and defaults. After that the project is independent of the template:

| Template | Task | Classes | Image fields |
|---|---|---|---|
| Pregnancy test kits | detect | pregnancy_test, window, paper | result (positive / negative / invalid / unclear), date visible |
| Defect inspection | segment | scratch, dent, crack | severity |
| Photo quality check | classify | good, blurry, too_dark, cropped | — |
| Empty detection project | detect | — | — |

Templates live in `backend/app/services/templates.py`; add your own there.

## Moving labels in and out

All of these are under **Settings → Export / Import**. Everything stays on this
machine.

- **Project package (.zip).** Contains `project.json` (task, classes in index
  order, fields, settings, every image's labels and field values) plus,
  optionally, the image files. Import it from the **Projects** page to recreate
  the project, for example on another computer. Packaged images are extracted
  to `data/projects/<slug>/images/`. A labels-only package re-links images that
  still exist at their original paths.
- **COCO JSON** (detection and segmentation). Exported category ids are the
  class index + 1. On import, classes are matched by name, the largest polygon
  part is kept, and RLE masks fall back to their bounding box. Image fields
  travel in each COCO image's `attributes` object.
- **Classification folders.** On the Dataset page, a folder of class folders
  (optionally inside `train/` and `val/`) imports with each folder name as the
  class.

CLI: `python -m app.cli create-project "Shots" --task classify -c good blurry`
or `--template pregnancy-test`.
