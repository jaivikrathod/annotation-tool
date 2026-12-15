"""Shared response primitives."""

from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorResponse(BaseModel):
    """Uniform error body returned for every handled failure."""

    code: str
    message: str
    detail: str | None = None


class Page(BaseModel, Generic[T]):
    """A paginated slice of a collection."""

    items: list[T]
    total: int
    offset: int = 0
    limit: int = 100


class MessageResponse(BaseModel):
    """Simple acknowledgement body."""

    message: str
    ok: bool = True


class DeviceInfo(BaseModel):
    """Compute hardware available on this machine."""

    torch_available: bool
    torch_version: str | None = None
    cuda_available: bool
    mps_available: bool
    devices: list[dict[str, str]]
    recommended: str


class ModelOptionSchema(BaseModel):
    """A selectable pretrained YOLO checkpoint."""

    key: str
    size: str
    weights: str
    label: str
    description: str
    is_default: bool = Field(default=False)
    task: str = "detect"
