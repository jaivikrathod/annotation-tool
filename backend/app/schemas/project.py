"""Project and class-label schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

_HEX_COLOR_LENGTHS = {4, 7, 9}


class ClassLabelCreate(BaseModel):
    """Payload for adding a class to a project."""

    name: str = Field(min_length=1, max_length=120)
    color: str | None = Field(default=None, max_length=9)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = value.strip().replace(" ", "_")
        if not cleaned:
            raise ValueError("Class name cannot be empty")
        return cleaned

    @field_validator("color")
    @classmethod
    def _validate_color(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.startswith("#") or len(value) not in _HEX_COLOR_LENGTHS:
            raise ValueError("Color must be a hex value such as #ff3b30")
        return value


class ClassLabelUpdate(BaseModel):
    """Partial update of a class. The YOLO class index is never changed."""

    name: str | None = Field(default=None, min_length=1, max_length=120)
    color: str | None = Field(default=None, max_length=9)


class ClassLabelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    name: str
    class_index: int
    color: str


class ProjectCreate(BaseModel):
    """Payload for creating a project, optionally with its initial classes."""

    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    classes: list[str] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Project name cannot be empty")
        return cleaned


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None


class ProjectStats(BaseModel):
    """Annotation progress counters shown throughout the UI."""

    total_images: int = 0
    annotated_images: int = 0
    unannotated_images: int = 0
    total_annotations: int = 0
    class_count: int = 0
    completion_percent: float = 0.0


class ProjectRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    slug: str
    description: str
    created_at: datetime
    updated_at: datetime
    classes: list[ClassLabelRead] = Field(default_factory=list)
    stats: ProjectStats = Field(default_factory=ProjectStats)
