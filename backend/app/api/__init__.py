"""REST API routers.

Route naming follows ``/api/<resource>``; every request and response body is a
Pydantic model defined in :mod:`app.schemas`.
"""

from fastapi import APIRouter

from app.api import (
    ai,
    annotations,
    datasets,
    images,
    inference,
    interchange,
    projects,
    system,
    training,
)

api_router = APIRouter()
api_router.include_router(ai.router)
api_router.include_router(system.router)
# Registered before projects so /api/projects/import/package is not read as
# /api/projects/{project_id}.
api_router.include_router(interchange.router)
api_router.include_router(projects.router)
api_router.include_router(images.router)
api_router.include_router(annotations.router)
api_router.include_router(datasets.router)
api_router.include_router(training.router)
api_router.include_router(inference.router)

__all__ = ["api_router"]
