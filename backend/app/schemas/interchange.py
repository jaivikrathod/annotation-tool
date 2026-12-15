"""COCO and project-package import/export schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CocoImportRequest(BaseModel):
    """Import a COCO ``instances`` JSON file into a project."""

    json_path: str = Field(min_length=1, description="Absolute path to the COCO JSON file")
    #: Folder the COCO ``file_name`` entries are relative to. Defaults to the
    #: folder holding the JSON file.
    images_dir: str | None = None
    create_missing_classes: bool = True


class PackageImportRequest(BaseModel):
    """Recreate a project from a package ZIP exported by this app."""

    path: str = Field(min_length=1, description="Absolute path to the package ZIP")
    #: New project name; defaults to the name stored in the package.
    name: str | None = Field(default=None, max_length=200)
    #: Where to look for images when the package was exported without them.
    images_dir: str | None = None


class InterchangeResult(BaseModel):
    imported_images: int = 0
    imported_annotations: int = 0
    created_classes: list[str] = Field(default_factory=list)
    skipped: int = 0
    errors: list[str] = Field(default_factory=list)


class PackageImportResponse(BaseModel):
    project_id: int
    project_name: str
    result: InterchangeResult
