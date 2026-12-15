"""Built-in project templates.

A template is only a starting point: it pre-fills the task, classes, image
attributes and training defaults of a new project. Nothing links the project
back to its template afterwards, so every field stays editable.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.project import AttributeDefinition, ProjectSettings
from app.tasks import TaskType


class ProjectTemplate(BaseModel):
    key: str
    name: str
    description: str
    task: TaskType
    classes: list[str] = Field(default_factory=list)
    attribute_schema: list[AttributeDefinition] = Field(default_factory=list)
    settings: ProjectSettings = Field(default_factory=ProjectSettings)


TEMPLATES: dict[str, ProjectTemplate] = {
    template.key: template
    for template in (
        ProjectTemplate(
            key="pregnancy-test",
            name="Pregnancy test kits",
            description=(
                "Box the kit and its result window, and record what the test "
                "shows as an image attribute."
            ),
            task="detect",
            classes=["pregnancy_test", "window", "paper"],
            attribute_schema=[
                AttributeDefinition(
                    key="result", label="Test result", type="select",
                    options=["positive", "negative", "invalid", "unclear"],
                ),
                AttributeDefinition(key="date_visible", label="Date visible", type="boolean"),
            ],
        ),
        ProjectTemplate(
            key="defect-inspection",
            name="Defect inspection",
            description="Outline surface defects precisely with polygons or Smart Select.",
            task="segment",
            classes=["scratch", "dent", "crack"],
            attribute_schema=[
                AttributeDefinition(
                    key="severity", type="select", options=["minor", "major", "critical"],
                ),
            ],
        ),
        ProjectTemplate(
            key="photo-quality",
            name="Photo quality check",
            description="Sort whole images into quality buckets before they enter a pipeline.",
            task="classify",
            classes=["good", "blurry", "too_dark", "cropped"],
        ),
        ProjectTemplate(
            key="general-detection",
            name="Empty detection project",
            description="Bounding boxes with no preset classes.",
            task="detect",
        ),
    )
}


def list_templates() -> list[ProjectTemplate]:
    return list(TEMPLATES.values())


def get_template(key: str) -> ProjectTemplate | None:
    return TEMPLATES.get(key)
