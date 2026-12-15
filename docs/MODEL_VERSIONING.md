# Model versioning and retraining

**Read this before you retrain.** It explains the single most commonly
misunderstood point about improving a model over time.

---

## 1. The critical thing to understand

> **A model does not "remember" the images it was trained on.**

When you train Model V1 on 500 images, the result is a set of weights — numbers
encoding visual patterns. The images themselves are *not* stored inside
`best.pt`. Nothing in the checkpoint can reproduce your training set.

So when you add 300 new images later:

### ❌ What does NOT work

```
Model V1  (trained on 500 images)
    +
Train on ONLY the 300 new images
    =
A model that gets WORSE on the original 500
```

This is called **catastrophic forgetting**. Fine-tuning only on new data pulls
the weights toward that data, and the model progressively loses what it learned
before. The 500 old images are not "still in there" protecting it.

### ✅ What DOES work

```
500 old images  +  300 new images  =  Dataset V2 (800 images)
                                            │
                                            ▼
                                      Train Model V2
```

Train on the **combined dataset**, every time. This is why this application
keeps every image registered in the project permanently: when you generate a
new dataset version, it automatically includes *all* annotated images, old and
new. You do not have to do anything special — just import the new images,
annotate them, and regenerate.

---

## 2. So what is "Continue from previous model" for?

The Training page offers two modes:

| Mode | Starting weights | When to use |
|---|---|---|
| **Start from pretrained model** | COCO weights (`yolo11n.pt` etc.) | The default. Always correct. |
| **Continue from previous project model** | Your own `best.pt` from an earlier run | An optimisation, not a shortcut |

Continuing from your own model is **warm-starting**: the weights already encode
what your objects look like, so training converges in fewer epochs. It is a way
to save *time*, not a way to avoid including the old data.

**The rule:**

> Continuing from Model V1 is safe **only when you train on a dataset that
> still contains the old images.** It is never a substitute for including them.

Both modes in this application train on a full dataset version, which always
contains every annotated image in the project. So both are safe here — the
difference is only how fast they converge and, sometimes, final accuracy.

### When continuing helps
- You added a modest number of images to an already-working model.
- You want to squeeze out more accuracy with a few extra epochs.
- Training from scratch is slow on your hardware (e.g. CPU-only).

### When to start fresh from pretrained instead
- You **added or removed a class** — the model's detection head changes shape,
  and old weights for the head no longer mean the same thing.
- You significantly changed what you are labelling, or fixed a systematic
  annotation mistake.
- The previous model trained badly and you do not want to inherit its state.

---

## 3. The recommended workflow

```
  Import images  ──►  Annotate  ──►  Generate Dataset v1  ──►  Train Model V1
                                                                     │
                          ┌──────────────────────────────────────────┘
                          ▼
              Run inference on new photos
                          │
                          ▼
              Active learning: find the images the model is unsure about
                          │
                          ▼
              Import + annotate those images
                          │
                          ▼
  Generate Dataset v2  (automatically = old images + new images)
                          │
                          ▼
              Train Model V2   ← from pretrained, or continuing from V1
                          │
                          ▼
              Evaluate both on the SAME test split and keep the better one
```

This loop is the fastest way to improve a detector: the model itself tells you
which images are worth your annotation time.

---

## 4. What the application guarantees

- **Every training run gets a unique id**: `run_YYYYMMDD_HHMMSS`.
- **No model is ever overwritten.** Every run keeps its own directory:

  ```
  data/models/<project>/run_20260914_153000/
  ├── weights/best.pt      ← best validation score during the run
  ├── weights/last.pt      ← final epoch (also saved if you stop early)
  ├── config.json          ← exact configuration used
  ├── metrics.json         ← final metrics
  ├── results.csv          ← per-epoch metrics
  ├── train.log            ← full training log
  └── *.png                ← confusion matrix, PR curve, training curves
  ```

- **Every dataset version is immutable.** `data/datasets/<project>/v1`, `v2`, …
  are never modified after generation.
- **Each run records which dataset it used**, so you can always answer "what
  data produced this model?"

---

## 5. Comparing model versions fairly

To decide whether V2 is genuinely better than V1:

1. Evaluate both on the **same split of the same dataset version**.
2. Compare **mAP50-95** first (it is the strictest and most honest single
   number), then mAP50, then precision/recall depending on which error costs
   you more.

```bash
cd backend
PYTHONPATH=. python -m app.cli evaluate run_20260914_153000 --split test
PYTHONPATH=. python -m app.cli evaluate run_20260915_101500 --split test
```

Evaluating a new model on a test split it was partly trained on will flatter it.
Because splits are seeded and deterministic, regenerating a dataset with the
same seed and the same images reproduces the same partition.

---

## 6. Worked example

```bash
cd backend
export PYTHONPATH=.

# --- Version 1: 500 images ---------------------------------------------
python -m app.cli create-project "Pregnancy Test Detection" -c pregnancy_test_kit
python -m app.cli import-images 1 ~/photos/batch1        # 500 images
#   ... annotate in the web UI ...
python -m app.cli generate-dataset 1                     # -> dataset v1
python -m app.cli train 1 --epochs 100 --model nano      # -> Model V1

# --- Version 2: add 300 more images ------------------------------------
python -m app.cli import-images 1 ~/photos/batch2        # +300 images
#   ... annotate the new ones in the web UI ...
python -m app.cli generate-dataset 1                     # -> dataset v2 = 800 images
                                                         #    (old AND new, automatically)

# Option A — fresh start from pretrained weights (always safe)
python -m app.cli train 1 --epochs 100 --model nano

# Option B — warm-start from Model V1 (faster convergence)
python -m app.cli train 1 --epochs 60 --continue-from run_20260914_153000

# --- Compare on the same test split ------------------------------------
python -m app.cli evaluate run_20260914_153000 --split test   # V1
python -m app.cli evaluate run_20260920_090000 --split test   # V2
```

Note what did **not** happen: at no point was a dataset containing only the 300
new images created. Dataset v2 contains all 800.
