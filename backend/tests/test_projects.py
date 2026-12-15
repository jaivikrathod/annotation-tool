"""Project and class-management tests."""

from __future__ import annotations

import pytest

from app.errors import ConflictError, NotFoundError
from app.schemas.project import ClassLabelCreate, ClassLabelUpdate, ProjectCreate
from app.services.project_service import ProjectService


def test_create_project_with_classes(session):
    service = ProjectService(session)
    project = service.create_project(
        ProjectCreate(name="Medical Object Detection",
                      classes=["syringe", "test_tube", "pregnancy_test_kit"])
    )

    assert project.slug == "medical-object-detection"
    assert [c.class_index for c in project.classes] == [0, 1, 2]
    assert [c.name for c in project.classes] == ["syringe", "test_tube", "pregnancy_test_kit"]
    # Each class gets a distinct default colour.
    assert len({c.color for c in project.classes}) == 3


def test_duplicate_project_name_is_rejected(session, project):
    with pytest.raises(ConflictError):
        ProjectService(session).create_project(ProjectCreate(name=project.name))


def test_class_indices_are_append_only(session, project):
    """Deleting a class must never renumber the others.

    Renumbering would silently invalidate every previously generated dataset
    and every trained model.
    """
    service = ProjectService(session)
    service.add_class(project.id, ClassLabelCreate(name="test_strip"))
    service.add_class(project.id, ClassLabelCreate(name="control_line"))

    classes = service.list_classes(project.id)
    assert [c.class_index for c in classes] == [0, 1, 2]

    service.delete_class(classes[1].id)
    remaining = service.list_classes(project.id)
    assert [c.name for c in remaining] == ["pregnancy_test_kit", "control_line"]
    assert [c.class_index for c in remaining] == [0, 2]

    # A newly added class continues past the highest index ever used.
    new_class = service.add_class(project.id, ClassLabelCreate(name="test_line"))
    assert new_class.class_index == 3


def test_class_names_are_normalised(session, project):
    created = ProjectService(session).add_class(
        project.id, ClassLabelCreate(name="  pregnancy test strip  ")
    )
    assert created.name == "pregnancy_test_strip"


def test_duplicate_class_is_rejected(session, project):
    with pytest.raises(ConflictError):
        ProjectService(session).add_class(
            project.id, ClassLabelCreate(name="pregnancy_test_kit")
        )


def test_rename_class_keeps_its_index(session, project):
    service = ProjectService(session)
    original = project.classes[0]
    updated = service.update_class(original.id, ClassLabelUpdate(name="preg_kit"))

    assert updated.name == "preg_kit"
    assert updated.class_index == original.class_index


def test_missing_project_raises_not_found(session):
    with pytest.raises(NotFoundError):
        ProjectService(session).get_project(9999)


def test_stats_start_empty(session, project):
    stats = ProjectService(session).stats(project.id)
    assert stats.total_images == 0
    assert stats.class_count == 1
    assert stats.completion_percent == 0.0
