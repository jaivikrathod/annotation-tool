"""Local YOLO training orchestration.

Training runs in a **separate OS process** (``app.training_worker``) rather than
a thread, for three reasons:

1. The FastAPI event loop is never blocked by the GIL-heavy training loop.
2. Stopping a run is a reliable signal to a PID, not a cooperative flag that a
   busy C extension might ignore.
3. A crash inside PyTorch/Ultralytics cannot take the API server down with it.

Progress is read back from the Ultralytics ``results.csv`` plus a small status
file the worker writes, so the API stays responsive even mid-epoch.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import signal
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.errors import NotFoundError, TrainingError
from app.models import Dataset, Project, TrainingRun, TrainingStatus
from app.schemas.training import (
    ModelRead,
    TrainingMetrics,
    TrainingStartRequest,
    TrainingStatusResponse,
)
from app.services.dataset_service import DatasetService
from app.utils.device import resolve_device
from app.utils.model_registry import resolve_weights

logger = logging.getLogger(__name__)

#: Maps Ultralytics results.csv column names onto our metric fields.
_CSV_COLUMNS = {
    "train/box_loss": "train_box_loss",
    "train/cls_loss": "train_cls_loss",
    "train/dfl_loss": "train_dfl_loss",
    "val/box_loss": "val_box_loss",
    "val/cls_loss": "val_cls_loss",
    "val/dfl_loss": "val_dfl_loss",
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "map50",
    "metrics/mAP50-95(B)": "map50_95",
    "train/seg_loss": "train_seg_loss",
    "val/seg_loss": "val_seg_loss",
    "metrics/mAP50(M)": "mask_map50",
    "metrics/mAP50-95(M)": "mask_map50_95",
    "train/loss": "train_loss",
    "val/loss": "val_loss",
    "metrics/accuracy_top1": "top1",
    "metrics/accuracy_top5": "top5",
}


class TrainingService:
    """Starts, monitors and stops local training runs."""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.settings = get_settings()
        self.datasets = DatasetService(session)

    # --- Lifecycle -----------------------------------------------------
    def start(self, project: Project, payload: TrainingStartRequest) -> TrainingRun:
        """Create a run record and launch the training worker process."""
        if self.active_run(project.id) is not None:
            raise TrainingError(
                "A training run is already in progress for this project. "
                "Stop it before starting another."
            )

        from app.services.project_service import ProjectService

        dataset = self._resolve_dataset(project, payload)
        base_model, base_run_id = self._resolve_base_model(project, payload)
        device = resolve_device(payload.device)
        imgsz = payload.imgsz or ProjectService.settings_for(project).imgsz or 640
        # Detection/segmentation train from data.yaml; classification from the
        # dataset directory itself (one sub-folder per split and class).
        data_source = (
            dataset.root_path if project.task == "classify"
            else str(Path(dataset.root_path) / "data.yaml")
        )

        run_id = self._new_run_id()
        output_dir = self.settings.models_dir / project.slug / run_id
        output_dir.mkdir(parents=True, exist_ok=True)

        run = TrainingRun(
            project_id=project.id,
            dataset_id=dataset.id,
            run_id=run_id,
            status=TrainingStatus.PENDING,
            training_mode=payload.training_mode,
            base_model=base_model,
            base_run_id=base_run_id,
            epochs=payload.epochs,
            imgsz=imgsz,
            batch_size=payload.batch_size,
            learning_rate=payload.learning_rate,
            device=device,
            workers=payload.workers,
            output_dir=str(output_dir),
            config={
                "task": project.task,
                "data_yaml": str(Path(dataset.root_path) / "data.yaml"),
                "data": data_source,
                "dataset_version": dataset.version,
                "dataset_counts": {
                    "train": dataset.train_count,
                    "val": dataset.val_count,
                    "test": dataset.test_count,
                },
                "epochs": payload.epochs,
                "imgsz": imgsz,
                "batch": payload.batch_size,
                "lr0": payload.learning_rate,
                "device": device,
                "workers": payload.workers,
                "patience": payload.patience,
                "base_model": base_model,
                "training_mode": payload.training_mode,
            },
        )
        self.session.add(run)
        self.session.flush()

        (output_dir / "config.json").write_text(
            json.dumps(run.config, indent=2), encoding="utf-8"
        )
        self.session.commit()

        self._spawn_worker(run)
        return run

    def _spawn_worker(self, run: TrainingRun) -> None:
        """Launch ``python -m app.training_worker`` detached from the request."""
        backend_dir = Path(__file__).resolve().parents[2]
        log_path = Path(run.output_dir) / "train.log"
        env = {
            **os.environ,
            "PYTHONPATH": str(backend_dir),
            "PYTHONUNBUFFERED": "1",
            # Ultralytics' own analytics/update checks are disabled: this app
            # must not contact any external service during training.
            "YOLO_OFFLINE": "true",
            "ULTRALYTICS_OFFLINE": "true",
        }

        try:
            log_handle = log_path.open("a", encoding="utf-8")
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                [sys.executable, "-m", "app.training_worker", "--run-id", run.run_id],
                cwd=str(backend_dir),
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            run.status = TrainingStatus.FAILED
            run.error_message = f"Could not start the training process: {exc}"
            self.session.commit()
            raise TrainingError(
                "Training failed to start. Check the training logs.", detail=str(exc)
            ) from exc

        run.pid = process.pid
        run.status = TrainingStatus.RUNNING
        run.started_at = datetime.now(UTC)
        self.session.commit()
        logger.info("Started training run %s (pid=%s)", run.run_id, process.pid)

    def stop(self, run_id: str) -> TrainingRun:
        """Signal the worker to stop; it saves ``last.pt`` before exiting."""
        run = self.get_run(run_id)
        if run.status not in {TrainingStatus.RUNNING, TrainingStatus.PENDING}:
            raise TrainingError(f"Run {run_id} is not running (status: {run.status})")

        # The worker writes this file's presence-check into its epoch callback.
        (Path(run.output_dir) / "STOP").write_text("stop", encoding="utf-8")

        if run.pid:
            try:
                # Signal the whole process group: Ultralytics may fork workers.
                os.killpg(os.getpgid(run.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError) as exc:
                logger.warning("Could not signal training pid %s: %s", run.pid, exc)

        run.status = TrainingStatus.STOPPED
        run.finished_at = datetime.now(UTC)
        self._attach_weights(run)
        self.session.commit()
        logger.info("Stopped training run %s", run_id)
        return run

    # --- Status --------------------------------------------------------
    def status(self, run_id: str, *, history_limit: int = 500) -> TrainingStatusResponse:
        """Current progress, reconciled with what the worker wrote to disk."""
        run = self.get_run(run_id)
        self._reconcile(run)

        history = self._read_history(Path(run.output_dir), limit=history_limit)
        latest = history[-1] if history else TrainingMetrics()
        # Ultralytics fires its epoch callback once more after the final
        # validation pass, so cap the reported epoch at the configured total.
        observed = min(max(latest.epoch, run.current_epoch), run.epochs)
        if observed != run.current_epoch:
            run.current_epoch = observed
            self.session.commit()

        progress = (run.current_epoch / run.epochs * 100) if run.epochs else 0.0
        return TrainingStatusResponse(
            run_id=run.run_id,
            status=run.status,
            current_epoch=run.current_epoch,
            total_epochs=run.epochs,
            progress_percent=round(min(progress, 100.0), 2),
            latest=latest,
            history=history,
            error_message=run.error_message,
            log_tail=self._read_log_tail(Path(run.output_dir)),
        )

    def _reconcile(self, run: TrainingRun) -> None:
        """Sync the DB row with the worker's status file and liveness."""
        if run.status in TrainingStatus.TERMINAL:
            return

        status_file = Path(run.output_dir) / "status.json"
        if status_file.is_file():
            try:
                payload = json.loads(status_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}

            worker_status = payload.get("status")
            if worker_status in {
                TrainingStatus.COMPLETED, TrainingStatus.FAILED, TrainingStatus.STOPPED
            }:
                run.status = worker_status
                run.error_message = payload.get("error") or run.error_message
                run.metrics = payload.get("metrics") or run.metrics
                run.finished_at = datetime.now(UTC)
                self._attach_weights(run)
                self.session.commit()
                return
            if payload.get("current_epoch"):
                run.current_epoch = int(payload["current_epoch"])

        # No status file and no live process means the worker died hard.
        if run.pid and not self._process_alive(run.pid):
            run.status = TrainingStatus.FAILED
            run.error_message = run.error_message or (
                "The training process exited unexpectedly. Check the training logs."
            )
            run.finished_at = datetime.now(UTC)
            self._attach_weights(run)
        self.session.commit()

    @staticmethod
    def _process_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _attach_weights(self, run: TrainingRun) -> None:
        """Record best.pt/last.pt paths once Ultralytics has written them."""
        weights_dir = Path(run.output_dir) / "weights"
        best, last = weights_dir / "best.pt", weights_dir / "last.pt"
        if best.is_file():
            run.best_weights_path = str(best)
        if last.is_file():
            run.last_weights_path = str(last)

    # --- Metrics -------------------------------------------------------
    @staticmethod
    def _read_history(output_dir: Path, *, limit: int = 500) -> list[TrainingMetrics]:
        """Parse the Ultralytics results CSV into typed metric rows."""
        csv_path = output_dir / "results.csv"
        if not csv_path.is_file():
            return []

        history: list[TrainingMetrics] = []
        try:
            with csv_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    clean = {k.strip(): v for k, v in row.items() if k}
                    values: dict[str, float | int] = {}
                    try:
                        values["epoch"] = int(float(clean.get("epoch", 0)))
                    except (TypeError, ValueError):
                        continue
                    for column, field in _CSV_COLUMNS.items():
                        raw = clean.get(column)
                        if raw not in (None, ""):
                            try:
                                values[field] = float(raw)
                            except ValueError:
                                continue
                    history.append(TrainingMetrics(**values))
        except OSError:
            return []

        return history[-limit:]

    @staticmethod
    def _read_log_tail(output_dir: Path, lines: int = 40) -> list[str]:
        """Last lines of the run log, shown in the training panel."""
        log_path = output_dir / "train.log"
        if not log_path.is_file():
            return []
        try:
            with log_path.open(encoding="utf-8", errors="replace") as handle:
                return [line.rstrip() for line in handle.readlines()[-lines:]]
        except OSError:
            return []

    # --- Queries -------------------------------------------------------
    def get_run(self, run_id: str) -> TrainingRun:
        run = self.session.scalar(select(TrainingRun).where(TrainingRun.run_id == run_id))
        if run is None:
            raise NotFoundError(f"Training run {run_id} was not found")
        return run

    def list_runs(self, project_id: int) -> list[TrainingRun]:
        stmt = (
            select(TrainingRun)
            .where(TrainingRun.project_id == project_id)
            .order_by(TrainingRun.created_at.desc())
        )
        runs = list(self.session.scalars(stmt))
        for run in runs:
            self._reconcile(run)
        return runs

    def active_run(self, project_id: int) -> TrainingRun | None:
        run = self.session.scalar(
            select(TrainingRun).where(
                TrainingRun.project_id == project_id,
                TrainingRun.status.in_([TrainingStatus.PENDING, TrainingStatus.RUNNING]),
            )
        )
        if run is not None:
            self._reconcile(run)
            if run.status in TrainingStatus.TERMINAL:
                return None
        return run

    def list_models(self, project_id: int) -> list[ModelRead]:
        """Every trained weight file available for inference or continuation."""
        models: list[ModelRead] = []
        for run in self.list_runs(project_id):
            dataset_version = run.dataset.version if run.dataset else None
            for kind, path in (
                ("best", run.best_weights_path), ("last", run.last_weights_path)
            ):
                if path and Path(path).is_file():
                    models.append(
                        ModelRead(
                            run_id=run.run_id,
                            project_id=run.project_id,
                            status=run.status,
                            weights_path=path,
                            weights_kind=kind,
                            epochs=run.current_epoch or run.epochs,
                            metrics=run.metrics,
                            dataset_version=dataset_version,
                            created_at=run.created_at,
                        )
                    )
        return models

    def weights_for(self, run: TrainingRun, kind: str = "best") -> Path:
        """Resolve a run's weights file, falling back from best.pt to last.pt."""
        self._attach_weights(run)
        candidates = (
            [run.best_weights_path, run.last_weights_path]
            if kind == "best"
            else [run.last_weights_path, run.best_weights_path]
        )
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return Path(candidate)
        raise NotFoundError(
            f"No trained weights found for run {run.run_id}. "
            "The run may not have completed its first epoch."
        )

    # --- Helpers -------------------------------------------------------
    def _resolve_dataset(self, project: Project, payload: TrainingStartRequest) -> Dataset:
        """Pick, or generate, the dataset this run will train on."""
        if payload.auto_generate_dataset:
            from app.schemas.dataset import DatasetGenerateRequest

            return self.datasets.generate(project, DatasetGenerateRequest())

        if payload.dataset_id is not None:
            dataset = self.datasets.get_dataset(payload.dataset_id)
            if dataset.project_id != project.id:
                raise TrainingError("The selected dataset belongs to a different project")
        else:
            dataset = self.datasets.latest_dataset(project.id)
            if dataset is None:
                raise TrainingError(
                    "No dataset has been generated yet. Generate a dataset first."
                )

        data_yaml = Path(dataset.root_path) / "data.yaml"
        if not data_yaml.is_file():
            raise TrainingError(
                f"Dataset {dataset.version} is missing data.yaml. Re-generate it."
            )
        dataset_task = (dataset.config or {}).get("task", "detect")
        if (dataset_task == "classify") != (project.task == "classify"):
            raise TrainingError(
                f"Dataset {dataset.version} was generated for a different task. "
                "Generate a new dataset for this project's current task."
            )
        return dataset

    def _resolve_base_model(
        self, project: Project, payload: TrainingStartRequest
    ) -> tuple[str, str | None]:
        """Return the starting weights and, if continuing, the source run id."""
        if payload.training_mode == "continue":
            if not payload.base_run_id:
                raise TrainingError(
                    "Select a previous model to continue training from."
                )
            base_run = self.get_run(payload.base_run_id)
            if base_run.project_id != project.id:
                raise TrainingError("The selected model belongs to a different project")
            base_task = (base_run.config or {}).get("task", "detect")
            if base_task != project.task:
                raise TrainingError(
                    f"The selected model was trained for {base_task!r}, but this "
                    f"project is now {project.task!r}. Start from a pretrained model."
                )
            return str(self.weights_for(base_run, "best")), base_run.run_id

        return resolve_weights(payload.model_size, project.task), None

    @staticmethod
    def _new_run_id() -> str:
        return f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # noqa: DTZ005 - local time is what the user sees
