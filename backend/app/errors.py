"""Domain errors mapped to clean HTTP responses.

Raw stack traces are never returned to the client; they are logged locally
instead (see :mod:`app.logging_config`).
"""

from __future__ import annotations


class AppError(Exception):
    """Base class for user-facing application errors."""

    status_code: int = 400
    code: str = "app_error"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {"code": self.code, "message": self.message}
        if self.detail:
            payload["detail"] = self.detail
        return payload


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ValidationError(AppError):
    status_code = 422
    code = "validation_error"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class PathAccessError(AppError):
    """Raised when a requested filesystem path is outside the allowed roots."""

    status_code = 403
    code = "path_forbidden"


class ImageLoadError(AppError):
    status_code = 422
    code = "image_load_failed"


class TrainingError(AppError):
    status_code = 400
    code = "training_error"


class InferenceError(AppError):
    status_code = 400
    code = "inference_error"


class ModelUnavailableError(AppError):
    """The AI model is not installed, could not load, or is busy."""

    status_code = 503
    code = "model_unavailable"


class NoObjectFoundError(AppError):
    """The segmentation model ran, but found nothing at the prompt."""

    status_code = 422
    code = "no_object_found"
