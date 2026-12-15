"""Local-only logging setup.

Logs are written to ``<DATA_ROOT>/logs``. No log handler sends data off the
machine; image contents are never logged.
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

_CONFIGURED = False

_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(log_dir: Path, level: str = "INFO", filename: str = "app.log") -> None:
    """Configure root logging with a console and a rotating file handler."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)

    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / filename, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(file_handler)

    # Ultralytics is chatty at DEBUG; keep it at INFO.
    logging.getLogger("ultralytics").setLevel(logging.INFO)
    _CONFIGURED = True


def get_run_logger(name: str, log_file: Path) -> logging.Logger:
    """Return a logger that additionally writes to a dedicated run log file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    return logger
