"""Standalone training worker.

Launched by :class:`app.services.training_service.TrainingService` as

    python -m app.training_worker --run-id run_20260914_153000

It owns the heavy Ultralytics/PyTorch work so the API process stays responsive.
Communication back to the API is via the database plus ``status.json`` in the
run's output directory — no sockets, no network, nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.database import init_db, session_scope
from app.logging_config import configure_logging
from app.models import TrainingRun, TrainingStatus
from app.utils.device import resolve_device, ultralytics_device

logger = logging.getLogger("training_worker")

#: Set when SIGTERM arrives so the epoch callback can stop cleanly.
_stop_requested = False


def _handle_sigterm(_signum: int, _frame: Any) -> None:
    global _stop_requested
    _stop_requested = True
    logger.info("Stop signal received; finishing the current epoch and saving weights")


def write_status(output_dir: Path, **fields: Any) -> None:
    """Atomically publish worker status for the API to poll."""
    path = output_dir / "status.json"
    temp = path.with_suffix(".json.tmp")
    payload = {"updated_at": datetime.now(UTC).isoformat(), **fields}
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp.replace(path)


def load_run(run_id: str) -> dict[str, Any]:
    """Read the run configuration out of the database."""
    from sqlalchemy import select

    with session_scope() as session:
        run = session.scalar(select(TrainingRun).where(TrainingRun.run_id == run_id))
        if run is None:
            raise SystemExit(f"Training run {run_id} was not found")
        return {
            "run_id": run.run_id,
            "output_dir": run.output_dir,
            "config": dict(run.config),
            "epochs": run.epochs,
            "imgsz": run.imgsz,
            "batch": run.batch_size,
            "lr0": run.learning_rate,
            "device": run.device,
            "workers": run.workers,
            "base_model": run.base_model,
        }


def mark_finished(run_id: str, status: str, *, metrics: dict | None = None, error: str | None = None) -> None:
    """Write the terminal state back to the database."""
    from sqlalchemy import select

    with session_scope() as session:
        run = session.scalar(select(TrainingRun).where(TrainingRun.run_id == run_id))
        if run is None:  # pragma: no cover - the row is created before spawning
            return
        run.status = status
        run.finished_at = datetime.now(UTC)
        if metrics:
            run.metrics = metrics
        if error:
            run.error_message = error

        weights_dir = Path(run.output_dir) / "weights"
        if (weights_dir / "best.pt").is_file():
            run.best_weights_path = str(weights_dir / "best.pt")
        if (weights_dir / "last.pt").is_file():
            run.last_weights_path = str(weights_dir / "last.pt")


def record_epoch(run_id: str, epoch: int) -> None:
    """Persist epoch progress so the UI survives an API restart."""
    from sqlalchemy import select

    with session_scope() as session:
        run = session.scalar(select(TrainingRun).where(TrainingRun.run_id == run_id))
        if run is not None:
            # Never report more epochs than were requested (see TrainingService).
            run.current_epoch = min(epoch, run.epochs)


def extract_metrics(results: Any) -> dict[str, float]:
    """Pull the headline metrics out of an Ultralytics results object."""
    metrics: dict[str, float] = {}
    box = getattr(getattr(results, "box", None), "__dict__", None)
    results_dict = getattr(results, "results_dict", None)

    if isinstance(results_dict, dict):
        mapping = {
            "metrics/precision(B)": "precision",
            "metrics/recall(B)": "recall",
            "metrics/mAP50(B)": "map50",
            "metrics/mAP50-95(B)": "map50_95",
            "metrics/mAP50(M)": "mask_map50",
            "metrics/mAP50-95(M)": "mask_map50_95",
            "metrics/accuracy_top1": "top1",
            "metrics/accuracy_top5": "top5",
        }
        for source, target in mapping.items():
            value = results_dict.get(source)
            if value is not None:
                metrics[target] = float(value)

    if not metrics and box is not None:
        for attr, target in (("mp", "precision"), ("mr", "recall"),
                             ("map50", "map50"), ("map", "map50_95")):
            value = getattr(results.box, attr, None)
            if value is not None:
                metrics[target] = float(value)
    return metrics


def run_training(run_id: str) -> int:
    """Execute one training run end to end. Returns a process exit code."""
    record = load_run(run_id)
    output_dir = Path(record["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    stop_file = output_dir / "STOP"
    stop_file.unlink(missing_ok=True)

    settings = get_settings()
    config = record["config"]
    # "data" is the dataset dir for classification and data.yaml otherwise;
    # runs created before task types existed only stored data_yaml.
    data_yaml = config.get("data") or config["data_yaml"]

    write_status(output_dir, status=TrainingStatus.RUNNING, current_epoch=0)

    try:
        # Imported here so the API process never pays the torch import cost.
        from ultralytics import YOLO
        from ultralytics import settings as ultra_settings

        # Keep every Ultralytics artefact and download inside DATA_ROOT and
        # switch off its own sync/analytics.
        try:
            ultra_settings.update({"sync": False, "datasets_dir": str(settings.datasets_dir)})
        except Exception:
            logger.debug("Could not update Ultralytics settings; continuing")

        os.chdir(settings.weights_dir)
        model = YOLO(record["base_model"])
        logger.info("Loaded base model %s", record["base_model"])

        def on_epoch_end(trainer: Any) -> None:
            """Publish progress and honour a stop request between epochs."""
            epoch = int(getattr(trainer, "epoch", 0)) + 1
            write_status(output_dir, status=TrainingStatus.RUNNING, current_epoch=epoch)
            record_epoch(run_id, epoch)
            if _stop_requested or stop_file.exists():
                logger.info("Stopping after epoch %d as requested", epoch)
                trainer.stop_training = True

        model.add_callback("on_fit_epoch_end", on_epoch_end)

        device = resolve_device(record["device"])
        train_kwargs: dict[str, Any] = {
            "data": data_yaml,
            "epochs": record["epochs"],
            "imgsz": record["imgsz"],
            "lr0": record["lr0"],
            "device": ultralytics_device(device),
            "workers": record["workers"],
            "patience": config.get("patience", 50),
            # Write results straight into data/models/<project>/<run_id>.
            "project": str(output_dir.parent),
            "name": output_dir.name,
            "exist_ok": True,
            "plots": True,
            "verbose": True,
            "seed": 0,
        }
        if record["batch"] and record["batch"] > 0:
            train_kwargs["batch"] = record["batch"]
        else:
            # -1 asks Ultralytics to auto-size the batch (CUDA only); on CPU a
            # fixed small batch is both safer and faster.
            train_kwargs["batch"] = 16 if device == "cpu" else -1

        logger.info("Training with %s", json.dumps({**train_kwargs, "data": data_yaml}))
        results = model.train(**train_kwargs)

        metrics = extract_metrics(results)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        stopped = _stop_requested or stop_file.exists()
        status = TrainingStatus.STOPPED if stopped else TrainingStatus.COMPLETED
        write_status(output_dir, status=status, metrics=metrics)
        mark_finished(run_id, status, metrics=metrics)
        logger.info("Training run %s finished with status %s", run_id, status)
        return 0

    except KeyboardInterrupt:
        write_status(output_dir, status=TrainingStatus.STOPPED)
        mark_finished(run_id, TrainingStatus.STOPPED)
        return 0
    except Exception as exc:
        logger.exception("Training run %s failed", run_id)
        message = f"{type(exc).__name__}: {exc}"
        write_status(output_dir, status=TrainingStatus.FAILED, error=message)
        mark_finished(run_id, TrainingStatus.FAILED, error=message)
        return 1
    finally:
        stop_file.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local YOLO training worker")
    parser.add_argument("--run-id", required=True, help="Training run identifier")
    args = parser.parse_args(argv)

    settings = get_settings()
    settings.ensure_directories()
    configure_logging(settings.logs_dir, settings.log_level, filename="training.log")
    init_db()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)

    return run_training(args.run_id)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
