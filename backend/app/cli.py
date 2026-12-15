"""Command-line interface.

Every command calls the same service layer the REST API uses, so there is
exactly one implementation of each behaviour::

    python -m app.cli create-project "Fruit Detection" -c apple
    python -m app.cli import-images 1 ~/photos
    python -m app.cli validate-dataset 1
    python -m app.cli generate-dataset 1
    python -m app.cli train 1 --epochs 50
    python -m app.cli evaluate run_20260914_153000
    python -m app.cli predict 1 ~/new_photos
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.config import get_settings
from app.database import init_db, session_scope
from app.errors import AppError
from app.logging_config import configure_logging
from app.models import TrainingStatus
from app.schemas.annotation import AnnotationBulkReplace
from app.schemas.dataset import DatasetGenerateRequest, SplitConfig, YoloImportRequest
from app.schemas.image import ImportRequest
from app.schemas.inference import InferenceRequest
from app.schemas.project import ClassLabelCreate, ProjectCreate
from app.schemas.training import EvaluationRequest, TrainingStartRequest
from app.services.annotation_service import AnnotationService
from app.services.dataset_service import DatasetService
from app.services.evaluation_service import EvaluationService
from app.services.image_service import ImageService
from app.services.inference_service import InferenceService
from app.services.project_service import ProjectService
from app.services.segmentation import manager as segmentation_manager
from app.services.training_service import TrainingService
from app.utils.device import describe_devices


# --- Output helpers ----------------------------------------------------
def _print(title: str, payload: object) -> None:
    """Print a titled JSON block so output is both readable and pipeable."""
    print(f"\n=== {title} ===")
    print(json.dumps(payload, indent=2, default=str))


# --- Commands ----------------------------------------------------------
def cmd_list_projects(_args: argparse.Namespace) -> int:
    with session_scope() as session:
        service = ProjectService(session)
        rows = [
            {
                "id": p.id,
                "name": p.name,
                "slug": p.slug,
                "classes": [c.name for c in p.classes],
                **service.stats(p.id).model_dump(),
            }
            for p in service.list_projects()
        ]
    _print("Projects", rows)
    return 0


def cmd_create_project(args: argparse.Namespace) -> int:
    with session_scope() as session:
        project = ProjectService(session).create_project(
            ProjectCreate(
                name=args.name, description=args.description, classes=args.classes,
                task=args.task, template=args.template,
            )
        )
        payload = {
            "id": project.id,
            "name": project.name,
            "slug": project.slug,
            "task": project.task,
            "classes": [{"index": c.class_index, "name": c.name} for c in project.classes],
        }
    _print("Project created", payload)
    return 0


def cmd_add_class(args: argparse.Namespace) -> int:
    with session_scope() as session:
        label = ProjectService(session).add_class(
            args.project_id, ClassLabelCreate(name=args.name, color=args.color)
        )
        payload = {"id": label.id, "name": label.name, "class_index": label.class_index}
    _print("Class added", payload)
    return 0


def cmd_import_images(args: argparse.Namespace) -> int:
    with session_scope() as session:
        projects = ProjectService(session)
        project = projects.get_project(args.project_id)
        result = ImageService(session).import_directory(
            project,
            ImportRequest(
                directory=args.directory,
                recursive=not args.no_recursive,
                skip_duplicates=not args.keep_duplicates,
            ),
        )
        payload = result.model_dump()
    _print("Import complete", payload)
    return 0


def cmd_import_yolo(args: argparse.Namespace) -> int:
    with session_scope() as session:
        project = ProjectService(session).get_project(args.project_id)
        result = DatasetService(session).import_yolo_dataset(
            project, YoloImportRequest(directory=args.directory)
        )
        payload = result.model_dump()
    _print("YOLO dataset imported", payload)
    return 0


def cmd_validate_dataset(args: argparse.Namespace) -> int:
    with session_scope() as session:
        datasets = DatasetService(session)
        project = ProjectService(session).get_project(args.project_id)
        report = (
            datasets.validate_dataset_dir(Path(datasets.get_dataset(args.dataset_id).root_path))
            if args.dataset_id
            else datasets.validate_project(project)
        )

    print("\n=== Dataset Validation ===")
    for line in report.summary:
        print(f"  {line}")
    if args.verbose and report.issues:
        print("\n  Issues:")
        for issue in report.issues[:200]:
            print(f"    [{issue.level}] {issue.message}")
    return 0 if report.ok else 1


def cmd_generate_dataset(args: argparse.Namespace) -> int:
    with session_scope() as session:
        project = ProjectService(session).get_project(args.project_id)
        dataset = DatasetService(session).generate(
            project,
            DatasetGenerateRequest(
                split=SplitConfig(train=args.train, val=args.val, test=args.test),
                seed=args.seed,
                copy_images=not args.symlink,
                label_format="segment" if args.segment else None,
            ),
        )
        payload = {
            "id": dataset.id,
            "version": dataset.version,
            "root": dataset.root_path,
            "train": dataset.train_count,
            "val": dataset.val_count,
            "test": dataset.test_count,
            "annotations": dataset.annotation_count,
        }
    _print("Dataset generated", payload)
    return 0


def cmd_export_dataset(args: argparse.Namespace) -> int:
    with session_scope() as session:
        datasets = DatasetService(session)
        archive = datasets.export_zip(datasets.get_dataset(args.dataset_id))
    _print("Dataset exported", {"archive": str(archive)})
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    with session_scope() as session:
        project = ProjectService(session).get_project(args.project_id)
        run = TrainingService(session).start(
            project,
            TrainingStartRequest(
                dataset_id=args.dataset_id,
                training_mode="continue" if args.continue_from else "pretrained",
                model_size=args.model,
                base_run_id=args.continue_from,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch_size=args.batch,
                device=args.device,
                workers=args.workers,
                auto_generate_dataset=args.auto_dataset,
            ),
        )
        run_id = run.run_id
    _print("Training started", {"run_id": run_id, "output_dir": run.output_dir})

    if args.no_wait:
        print(f"\nFollow progress with: python -m app.cli training-status {run_id}")
        return 0
    return _follow_training(run_id)


def _follow_training(run_id: str, poll_seconds: int = 5) -> int:
    """Poll a run until it reaches a terminal state, printing progress."""
    print("\nTraining… (press Ctrl+C to stop following; the run continues)\n")
    try:
        while True:
            with session_scope() as session:
                status = TrainingService(session).status(run_id, history_limit=1)

            metrics = status.latest
            print(
                f"\r  epoch {status.current_epoch}/{status.total_epochs} "
                f"({status.progress_percent:5.1f}%)  "
                f"mAP50={metrics.map50 if metrics.map50 is not None else '-'}  "
                f"status={status.status}   ",
                end="",
                flush=True,
            )
            if status.status in TrainingStatus.TERMINAL:
                print()
                if status.error_message:
                    print(f"\n  Error: {status.error_message}")
                    for line in status.log_tail[-15:]:
                        print(f"    {line}")
                return 0 if status.status == TrainingStatus.COMPLETED else 1
            time.sleep(poll_seconds)
    except KeyboardInterrupt:
        print(f"\n\nStopped following. The run continues in the background: {run_id}")
        return 0


def cmd_training_status(args: argparse.Namespace) -> int:
    if args.follow:
        return _follow_training(args.run_id)
    with session_scope() as session:
        status = TrainingService(session).status(args.run_id, history_limit=1)
        payload = status.model_dump(exclude={"history"})
    _print("Training status", payload)
    return 0


def cmd_stop_training(args: argparse.Namespace) -> int:
    with session_scope() as session:
        run = TrainingService(session).stop(args.run_id)
        payload = {"run_id": run.run_id, "status": run.status}
    _print("Training stopped", payload)
    return 0


def cmd_list_models(args: argparse.Namespace) -> int:
    with session_scope() as session:
        models = [m.model_dump() for m in TrainingService(session).list_models(args.project_id)]
    _print("Trained models", models)
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    with session_scope() as session:
        result = EvaluationService(session).evaluate(
            args.run_id, EvaluationRequest(split=args.split, device=args.device)
        )
        payload = result.model_dump()
    _print(f"Evaluation ({args.split})", payload)
    return 0


def cmd_difficult(args: argparse.Namespace) -> int:
    with session_scope() as session:
        response = EvaluationService(session).difficult_examples(
            args.run_id, split=args.split, limit=args.limit, device=args.device
        )
        payload = response.model_dump()
    _print("Difficult examples", payload)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser()
    with session_scope() as session:
        project = ProjectService(session).get_project(args.project_id)
        response = InferenceService(session).predict(
            project,
            InferenceRequest(
                project_id=project.id,
                run_id=args.run_id,
                image_path=str(source) if source.is_file() else None,
                directory=str(source) if source.is_dir() else None,
                confidence_threshold=args.conf,
                iou_threshold=args.iou,
                device=args.device,
            ),
        )
        payload = {
            "run_id": response.run_id,
            "output_dir": response.output_dir,
            "images": response.image_count,
            "detections": response.detection_count,
        }

    _print("Inference complete", payload)
    for result in response.results[: args.show]:
        print(f"\n  {result.image}")
        if result.error:
            print(f"    error: {result.error}")
        for detection in result.detections:
            box = detection.bbox
            print(
                f"    {detection.class_name}  confidence={detection.confidence:.2f}  "
                f"bbox=({box.x1:.0f}, {box.y1:.0f}, {box.x2:.0f}, {box.y2:.0f})"
            )
        if not result.detections and not result.error:
            print("    no detections")
    return 0


def cmd_mark_reviewed(args: argparse.Namespace) -> int:
    """Mark images as reviewed with no objects (YOLO background examples)."""
    with session_scope() as session:
        images = ImageService(session)
        annotations_service = AnnotationService(session)
        count = 0
        for image_id in args.image_ids:
            image = images.get_image(image_id)
            annotations_service.replace_all(
                image, AnnotationBulkReplace(annotations=[], mark_reviewed=True)
            )
            count += 1
    _print("Marked reviewed", {"images": count})
    return 0


def cmd_repair_images(args: argparse.Namespace) -> int:
    """Fix stored dimensions for images imported before EXIF was honoured."""
    with session_scope() as session:
        images = ImageService(session)
        ProjectService(session).get_project(args.project_id)
        stats = images.repair_dimensions(args.project_id, dry_run=args.dry_run)
    _print("Dry run (nothing changed)" if args.dry_run else "Image repair", stats)
    if args.dry_run and stats["fixed"]:
        print(f"\nRe-run without --dry-run to fix {stats['fixed']} image(s).")
    return 0


def cmd_smart_select_status(_args: argparse.Namespace) -> int:
    _print("Smart Select", segmentation_manager.status())
    return 0


def cmd_smart_select_download(args: argparse.Namespace) -> int:
    """Fetch the segmentation checkpoint once, so Smart Select works offline."""
    name = args.model or get_settings().smart_select_model
    path = segmentation_manager.ensure_weights(name, allow_download=True)
    payload: dict[str, object] = {
        "model": name,
        "path": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 1),
    }
    if args.verify:
        with segmentation_manager.exclusive_engine(name) as engine:
            payload["family"] = engine.family
            payload["device"] = engine.device
    _print("Smart Select model ready", payload)
    return 0


def cmd_devices(_args: argparse.Namespace) -> int:
    _print("Compute devices", describe_devices())
    return 0


def cmd_info(_args: argparse.Namespace) -> int:
    settings = get_settings()
    _print(
        "Configuration",
        {
            "data_root": str(settings.data_root),
            "database": str(settings.db_path),
            "models": str(settings.models_dir),
            "datasets": str(settings.datasets_dir),
            "predictions": str(settings.predictions_dir),
            "logs": str(settings.logs_dir),
            "device": settings.device,
        },
    )
    return 0


# --- Parser ------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Assemble the full CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Local object-detection platform CLI (everything runs offline)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Show the effective configuration").set_defaults(func=cmd_info)
    sub.add_parser("devices", help="Show detected compute devices").set_defaults(func=cmd_devices)
    sub.add_parser("list-projects", help="List all projects").set_defaults(func=cmd_list_projects)
    sub.add_parser(
        "smart-select-status", help="Show the Smart Select model, device and readiness"
    ).set_defaults(func=cmd_smart_select_status)

    p = sub.add_parser(
        "smart-select-download",
        help="Download the Smart Select segmentation model once (then works offline)",
    )
    p.add_argument("--model", default=None, help="Checkpoint, e.g. sam2.1_t.pt or mobile_sam.pt")
    p.add_argument("--verify", action="store_true", help="Also load it to check it works")
    p.set_defaults(func=cmd_smart_select_download)

    p = sub.add_parser("create-project", help="Create a project")
    p.add_argument("name")
    p.add_argument("-d", "--description", default="")
    p.add_argument("-c", "--classes", nargs="*", default=[], help="Initial class names")
    p.add_argument("-t", "--task", choices=["detect", "segment", "classify"], default=None,
                   help="Project task (default: detect, or the template's task)")
    p.add_argument("--template", default=None,
                   help="Start from a built-in template, e.g. pregnancy-test")
    p.set_defaults(func=cmd_create_project)

    p = sub.add_parser("add-class", help="Add a class to a project")
    p.add_argument("project_id", type=int)
    p.add_argument("name")
    p.add_argument("--color", default=None)
    p.set_defaults(func=cmd_add_class)

    p = sub.add_parser("import-images", help="Import a local image folder")
    p.add_argument("project_id", type=int)
    p.add_argument("directory")
    p.add_argument("--no-recursive", action="store_true")
    p.add_argument("--keep-duplicates", action="store_true")
    p.set_defaults(func=cmd_import_images)

    p = sub.add_parser("import-yolo", help="Import an existing YOLO dataset")
    p.add_argument("project_id", type=int)
    p.add_argument("directory")
    p.set_defaults(func=cmd_import_yolo)

    p = sub.add_parser(
        "repair-images",
        help="Re-probe image dimensions (fixes EXIF-rotated photos imported earlier)",
    )
    p.add_argument("project_id", type=int)
    p.add_argument("--dry-run", action="store_true", help="Report without changing anything")
    p.set_defaults(func=cmd_repair_images)

    p = sub.add_parser("mark-reviewed", help="Mark images reviewed with no objects")
    p.add_argument("image_ids", type=int, nargs="+")
    p.set_defaults(func=cmd_mark_reviewed)

    p = sub.add_parser("validate-dataset", help="Validate annotations or a dataset")
    p.add_argument("project_id", type=int)
    p.add_argument("--dataset-id", type=int, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_validate_dataset)

    p = sub.add_parser("generate-dataset", help="Generate a YOLO dataset version")
    p.add_argument("project_id", type=int)
    p.add_argument("--train", type=float, default=0.7)
    p.add_argument("--val", type=float, default=0.2)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--symlink", action="store_true", help="Symlink instead of copying images")
    p.add_argument("--segment", action="store_true",
                   help="Write polygon (segmentation) labels instead of boxes")
    p.set_defaults(func=cmd_generate_dataset)

    p = sub.add_parser("export-dataset", help="Export a dataset as a ZIP")
    p.add_argument("dataset_id", type=int)
    p.set_defaults(func=cmd_export_dataset)

    p = sub.add_parser("train", help="Train a model locally")
    p.add_argument("project_id", type=int)
    p.add_argument("--dataset-id", type=int, default=None)
    p.add_argument("--model", default="nano", help="nano | small | medium | large")
    p.add_argument("--continue-from", default=None, metavar="RUN_ID",
                   help="Continue from a previous run's best.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=None,
                   help="Training image size (default: the project's setting)")
    p.add_argument("--batch", type=int, default=-1)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--auto-dataset", action="store_true",
                   help="Generate a fresh dataset before training")
    p.add_argument("--no-wait", action="store_true", help="Return immediately")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("training-status", help="Show a run's progress")
    p.add_argument("run_id")
    p.add_argument("-f", "--follow", action="store_true")
    p.set_defaults(func=cmd_training_status)

    p = sub.add_parser("stop-training", help="Stop a running job")
    p.add_argument("run_id")
    p.set_defaults(func=cmd_stop_training)

    p = sub.add_parser("list-models", help="List trained models")
    p.add_argument("project_id", type=int)
    p.set_defaults(func=cmd_list_models)

    p = sub.add_parser("evaluate", help="Evaluate a trained run")
    p.add_argument("run_id")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("difficult-examples", help="Find failure cases worth annotating")
    p.add_argument("run_id")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.set_defaults(func=cmd_difficult)

    p = sub.add_parser("predict", help="Run inference on an image or folder")
    p.add_argument("project_id", type=int)
    p.add_argument("source", help="Image file or directory")
    p.add_argument("--run-id", default=None, help="Training run supplying the weights")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--device", default="auto")
    p.add_argument("--show", type=int, default=20, help="How many results to print")
    p.set_defaults(func=cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. Domain errors print a clean message, not a traceback."""
    settings = get_settings()
    settings.ensure_directories()
    configure_logging(settings.logs_dir, settings.log_level, filename="cli.log")
    init_db()

    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except AppError as exc:
        print(f"\nError: {exc.message}", file=sys.stderr)
        if exc.detail:
            print(f"Detail: {exc.detail}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
