"""Project and class-label schemas."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.tasks import TaskType

_HEX_COLOR_LENGTHS = {4, 7, 9}
_ATTRIBUTE_KEY = re.compile(r"^[a-z][a-z0-9_]{0,39}$")


class SplitDefaults(BaseModel):
    """Default train/val/test ratios offered when generating a dataset."""

    train: float = Field(default=0.7, gt=0.0, le=1.0)
    val: float = Field(default=0.2, ge=0.0, le=1.0)
    test: float = Field(default=0.1, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> SplitDefaults:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0 (got {total:.4f})")
        return self


class ProjectSettings(BaseModel):
    """Per-project defaults. Every field is optional on the wire.

    ``imgsz`` left unset means "the task's usual size" (640 for detection and
    segmentation, 224 for classification), resolved by the services.
    """

    model_config = ConfigDict(extra="ignore")

    model_size: str = Field(default="nano", pattern="^(nano|small|medium|large)$")
    imgsz: int | None = Field(default=None, ge=64, le=4096)
    epochs: int = Field(default=100, ge=1, le=10_000)
    batch_size: int = Field(default=-1, ge=-1, le=512)
    split: SplitDefaults = Field(default_factory=SplitDefaults)


class AttributeDefinition(BaseModel):
    """One image-level field the annotator fills in, e.g. a test result.

    ``select`` offers ``options``; ``boolean`` is a checkbox; ``text`` and
    ``number`` are free inputs. Keys are stable identifiers used in exports.
    """

    key: str = Field(min_length=1, max_length=40)
    label: str = Field(default="", max_length=120)
    type: Literal["select", "boolean", "text", "number"] = "select"
    options: list[str] = Field(default_factory=list)
    required: bool = False

    @field_validator("key")
    @classmethod
    def _clean_key(cls, value: str) -> str:
        cleaned = value.strip().lower().replace(" ", "_").replace("-", "_")
        if not _ATTRIBUTE_KEY.match(cleaned):
            raise ValueError(
                "Attribute keys must start with a letter and contain only "
                "letters, digits and underscores"
            )
        return cleaned

    @field_validator("options")
    @classmethod
    def _clean_options(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for option in value:
            option = option.strip()
            if option and option not in cleaned:
                cleaned.append(option)
        return cleaned

    @model_validator(mode="after")
    def _check(self) -> AttributeDefinition:
        if not self.label:
            self.label = self.key.replace("_", " ").capitalize()
        if self.type == "select" and len(self.options) < 2:
            raise ValueError(f"Attribute {self.key!r}: a select needs at least two options")
        if self.type != "select":
            self.options = []
        return self


def _unique_attribute_keys(value: list[AttributeDefinition]) -> list[AttributeDefinition]:
    keys = [item.key for item in value]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"Duplicate attribute keys: {', '.join(duplicates)}")
    return value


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
    """Payload for creating a project, optionally with its initial classes.

    ``template`` fills in task, classes, attributes and settings from a
    built-in preset (see ``app.services.templates``); any field given
    explicitly alongside it wins.
    """

    name: str = Field(min_length=1, max_length=200)
    description: str = ""
    task: TaskType | None = None
    classes: list[str] = Field(default_factory=list)
    attribute_schema: list[AttributeDefinition] = Field(default_factory=list)
    settings: ProjectSettings | None = None
    template: str | None = None

    @field_validator("attribute_schema")
    @classmethod
    def _unique_keys(cls, value: list[AttributeDefinition]) -> list[AttributeDefinition]:
        return _unique_attribute_keys(value)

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
    task: TaskType | None = None
    settings: ProjectSettings | None = None
    attribute_schema: list[AttributeDefinition] | None = None

    @field_validator("attribute_schema")
    @classmethod
    def _unique_keys(
        cls, value: list[AttributeDefinition] | None
    ) -> list[AttributeDefinition] | None:
        return None if value is None else _unique_attribute_keys(value)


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
    task: TaskType = "detect"
    settings: ProjectSettings = Field(default_factory=ProjectSettings)
    attribute_schema: list[AttributeDefinition] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    classes: list[ClassLabelRead] = Field(default_factory=list)
    stats: ProjectStats = Field(default_factory=ProjectStats)
