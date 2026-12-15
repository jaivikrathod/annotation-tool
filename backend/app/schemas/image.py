"""Image and import schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ImportRequest(BaseModel):
    """Request to register a local image folder with a project."""

    directory: str = Field(min_length=1, description="Absolute path on this machine")
    recursive: bool = True
    skip_duplicates: bool = True


class ImportResult(BaseModel):
    """Outcome of a folder import."""

    imported: int = 0
    skipped_duplicates: int = 0
    skipped_existing: int = 0
    failed: int = 0
    errors: list[str] = Field(default_factory=list)
    total_found: int = 0


class ImageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: int
    filename: str
    file_path: str
    width: int
    height: int
    is_annotated: bool
    annotation_count: int = 0
    split: str | None = None
    attributes: dict = Field(default_factory=dict)
    created_at: datetime


class ImageUpdate(BaseModel):
    """Mark an image reviewed/unreviewed, pin it to a split or set attributes.

    ``attributes`` replaces the image's attribute values as a whole; values
    are checked against the project's ``attribute_schema``.
    """

    is_annotated: bool | None = None
    split: str | None = None
    attributes: dict[str, str | bool | float | int | None] | None = None
