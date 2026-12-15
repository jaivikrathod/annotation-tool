"""FastAPI application entrypoint.

Start with::

    uvicorn app.main:app --host 127.0.0.1 --port 8000

The server binds to localhost by default and adds **no** telemetry, analytics
or outbound calls of any kind.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import api_router
from app.config import get_settings
from app.database import init_db
from app.errors import AppError
from app.logging_config import configure_logging
from app.services.segmentation.manager import (
    preload_in_background as preload_segmentation_model,
)

logger = logging.getLogger(__name__)

DESCRIPTION = """
A completely local, privacy-preserving alternative to cloud annotation and
object-detection platforms.

**No image, annotation or model ever leaves this machine.** There are no calls
to any external API, storage bucket or annotation service.
"""


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Prepare directories, logging and the database before serving."""
    settings = get_settings()
    settings.ensure_directories()
    configure_logging(settings.logs_dir, settings.log_level)
    init_db()
    # Warm Smart Select off the request path, so the first click is not slow.
    preload_segmentation_model()
    logger.info("Local object-detection API ready (data root: %s)", settings.data_root)
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    """Build the FastAPI application (used by uvicorn and the test suite)."""
    settings = get_settings()

    app = FastAPI(
        title="Local Object Detection Platform",
        description=DESCRIPTION,
        version="1.0.0",
        lifespan=lifespan,
    )

    # The frontend dev server runs on a different port, so it needs CORS.
    # Only localhost origins are allowed.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    _register_exception_handlers(app)
    _mount_frontend(app)
    return app


def _register_exception_handlers(app: FastAPI) -> None:
    """Return clean JSON errors; log the stack trace locally instead."""

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        logger.warning("%s: %s", exc.code, exc.message)
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Surface the first readable message rather than the raw error tree.
        first = exc.errors()[0] if exc.errors() else {}
        field = ".".join(str(part) for part in first.get("loc", ())[1:]) or "request"
        return JSONResponse(
            status_code=422,
            content={
                "code": "validation_error",
                "message": f"{field}: {first.get('msg', 'is invalid')}",
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "code": "internal_error",
                "message": "Something went wrong. Check data/logs/app.log for details.",
            },
        )


def _mount_frontend(app: FastAPI) -> None:
    """Serve the built React app when ``frontend/dist`` exists.

    In development the frontend runs on Vite's own port instead; this mount is
    what makes a single-process production start possible.
    """
    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")
        logger.info("Serving the built frontend from %s", dist)


app = create_app()


def run() -> None:  # pragma: no cover - convenience entrypoint
    """Run the development server (``python -m app.main``)."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app", host=settings.host, port=settings.port, reload=False
    )


if __name__ == "__main__":  # pragma: no cover
    run()
