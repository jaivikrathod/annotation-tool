"""SQLite persistence layer.

Only *metadata* lives in SQLite. Image binaries always stay on the local
filesystem and are referenced by path (see ``docs/ARCHITECTURE.md``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.models.base import Base

logger = logging.getLogger(__name__)

_engine: Engine | None = None
_SessionFactory: sessionmaker[Session] | None = None


def _enable_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    """Enable foreign keys and WAL so concurrent readers are not blocked."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def build_engine(db_path: Path) -> Engine:
    """Create a SQLAlchemy engine for the given SQLite file."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path}",
        future=True,
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    event.listen(engine, "connect", _enable_sqlite_pragmas)
    return engine


def init_db(db_path: Path | None = None) -> Engine:
    """Initialise the engine/session factory and create tables if needed."""
    global _engine, _SessionFactory

    # Importing the model modules registers them on the shared metadata.
    from app import models  # noqa: F401  (side-effect import)

    path = db_path or get_settings().db_path
    _engine = build_engine(path)
    _SessionFactory = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(_engine)
    _add_missing_columns(_engine)
    logger.info("Database ready at %s", path)
    return _engine


#: Columns added after the first release. ``create_all`` creates missing
#: tables but never missing columns, so existing databases need these.
#: Additive only: nothing here may drop, rename or rewrite existing data.
#: Each entry is (table, column, column DDL including any default).
_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("annotations", "polygon", "JSON"),
    ("projects", "task", "VARCHAR(20) NOT NULL DEFAULT 'detect'"),
    ("projects", "settings", "JSON NOT NULL DEFAULT '{}'"),
    ("projects", "attribute_schema", "JSON NOT NULL DEFAULT '[]'"),
    ("images", "attributes", "JSON NOT NULL DEFAULT '{}'"),
)


def _add_missing_columns(engine: Engine) -> None:
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    with engine.begin() as connection:
        for table, column, ddl_type in _ADDED_COLUMNS:
            if table not in tables:
                continue
            existing = {info["name"] for info in inspector.get_columns(table)}
            if column not in existing:
                connection.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")
                logger.info("Migrated database: added %s.%s", table, column)
                if (table, column) == ("projects", "task"):
                    _infer_task_for_existing_projects(connection)


def _infer_task_for_existing_projects(connection) -> None:
    """Projects created before task types existed were all detection projects.

    A project that already holds polygon outlines was being used for
    segmentation, so it is marked as such instead; nothing else changes.
    """
    connection.exec_driver_sql(
        "UPDATE projects SET task = 'segment' WHERE id IN ("
        " SELECT DISTINCT images.project_id FROM annotations"
        " JOIN images ON images.id = annotations.image_id"
        " WHERE annotations.polygon IS NOT NULL AND annotations.polygon != 'null')"
    )


def get_engine() -> Engine:
    if _engine is None:
        init_db()
    assert _engine is not None
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionFactory is None:
        init_db()
    assert _SessionFactory is not None
    return _SessionFactory


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session context manager (used by the CLI and workers)."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a request-scoped session."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
