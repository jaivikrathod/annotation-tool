# Scripts

Thin wrappers around the same service layer the API and CLI use. None of them
contain ML logic of their own.

| Script | Purpose |
|---|---|
| `setup.py` | Verify the environment, create directories, report the compute device |
| `make_demo_data.py` | Generate synthetic annotated images to smoke-test the pipeline |
| `prepare_dataset.py` | Validate and generate a YOLO dataset for a project |
| `train.py` | Start a training run and follow its progress |
| `validate.py` | Evaluate a finished run on the val or test split |
| `predict.py` | Run inference on an image or folder |

Run them from the repository root with the virtualenv active:

```bash
python scripts/setup.py
```
