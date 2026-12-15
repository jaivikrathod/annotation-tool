"""Machine-learning tests.

The tests that need PyTorch/Ultralytics skip automatically when the ML extras
are not installed, so the core suite still runs on a bare checkout.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.utils.device import describe_devices, resolve_device, ultralytics_device
from app.utils.model_registry import default_weights, list_models, resolve_weights

torch_available = describe_devices()["torch_available"]
requires_torch = pytest.mark.skipif(not torch_available, reason="PyTorch is not installed")


def _ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401

        return True
    except Exception:
        return False


requires_ml = pytest.mark.skipif(
    not _ultralytics_available(), reason="Ultralytics is not installed"
)


# --- Device detection (no torch needed) --------------------------------
def test_cpu_is_always_offered():
    info = describe_devices()
    assert "cpu" in [device["id"] for device in info["devices"]]


def test_requesting_cuda_without_cuda_falls_back_to_cpu():
    """The app must never crash because CUDA is unavailable."""
    if describe_devices()["cuda_available"]:
        pytest.skip("This machine has CUDA")
    assert resolve_device("cuda") == "cpu"
    assert resolve_device("cuda:0") == "cpu"


def test_auto_resolves_to_something_usable():
    assert resolve_device("auto") in {"cpu", "mps"} or resolve_device("auto").startswith("cuda")


def test_unknown_device_falls_back_to_cpu():
    assert resolve_device("tpu") == "cpu"


def test_ultralytics_device_translation():
    assert ultralytics_device("cpu") == "cpu"
    assert ultralytics_device("cuda:1") == 1
    assert ultralytics_device("cuda") == 0


# --- Model registry ----------------------------------------------------
def test_model_options_cover_all_four_sizes():
    options = list_models()
    assert [option.size for option in options] == ["nano", "small", "medium", "large"]
    assert all(option.weights.endswith(".pt") for option in options)


def test_default_is_the_smallest_model():
    default = next(option for option in list_models() if option.is_default)
    assert default.size == "nano"
    assert default_weights() == default.weights


def test_resolve_weights_accepts_sizes_and_paths():
    assert resolve_weights("nano") == default_weights()
    assert resolve_weights("/path/to/best.pt") == "/path/to/best.pt"
    assert resolve_weights("garbage") == default_weights()  # safe fallback


# --- Prediction parsing (no torch needed) ------------------------------
def test_parse_predictions_maps_classes_and_rounds():
    from app.services.inference_service import parse_predictions

    class FakeBox:
        def __init__(self, cls, conf, xyxy):
            self.cls = [cls]
            self.conf = [conf]
            self.xyxy = [SimpleNamespace(tolist=lambda v=xyxy: v)]

    result = SimpleNamespace(
        boxes=[FakeBox(0, 0.9412, [120.4, 250.6, 450.1, 520.9])]
    )
    detections = parse_predictions(result, {0: "pregnancy_test_kit"})

    assert len(detections) == 1
    detection = detections[0]
    assert detection.class_name == "pregnancy_test_kit"
    assert detection.confidence == 0.9412
    assert detection.bbox.x1 == 120.4
    assert detection.bbox.y2 == 520.9


def test_parse_predictions_handles_no_detections():
    from app.services.inference_service import parse_predictions

    assert parse_predictions(SimpleNamespace(boxes=[]), {}) == []
    assert parse_predictions(SimpleNamespace(boxes=None), {}) == []


def test_metric_extraction_from_results_dict():
    from app.training_worker import extract_metrics

    metrics = extract_metrics(
        SimpleNamespace(
            results_dict={
                "metrics/precision(B)": 0.91,
                "metrics/recall(B)": 0.85,
                "metrics/mAP50(B)": 0.88,
                "metrics/mAP50-95(B)": 0.62,
            }
        )
    )
    assert metrics == {
        "precision": 0.91, "recall": 0.85, "map50": 0.88, "map50_95": 0.62
    }


def test_training_history_parsing(tmp_path):
    """Ultralytics' results.csv must map onto our metric fields."""
    from app.services.training_service import TrainingService

    (tmp_path / "results.csv").write_text(
        "epoch,train/box_loss,train/cls_loss,metrics/precision(B),"
        "metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,1.5,2.1,0.10,0.20,0.15,0.08\n"
        "2,1.2,1.7,0.40,0.55,0.48,0.25\n"
    )
    history = TrainingService._read_history(tmp_path)

    assert len(history) == 2
    assert history[-1].epoch == 2
    assert history[-1].map50 == 0.48
    assert history[-1].train_box_loss == 1.2


def test_missing_results_csv_yields_empty_history(tmp_path):
    from app.services.training_service import TrainingService

    assert TrainingService._read_history(tmp_path) == []


def test_difficult_example_classification():
    from app.services.evaluation_service import EvaluationService

    classify = EvaluationService._classify
    assert classify(2, 0, None, 0.5)[0] == "false_negative"
    assert classify(0, 3, 0.9, 0.5)[0] == "false_positive"
    assert classify(1, 1, 0.3, 0.5)[0] == "low_confidence"
    assert classify(1, 4, 0.9, 0.5)[0] == "multi_detection"
    assert classify(1, 1, 0.95, 0.5)[0] is None  # a healthy prediction


# --- Real model loading (needs the ML extras) --------------------------
@requires_ml
def test_model_loading_rejects_a_missing_checkpoint():
    from app.errors import NotFoundError
    from app.services.inference_service import load_model

    with pytest.raises(NotFoundError):
        load_model(Path("/nonexistent/weights.pt"))


@requires_torch
def test_torch_reports_a_version():
    info = describe_devices()
    assert info["torch_version"]
