#!/usr/bin/env python3
"""Environment check and first-time setup.

Verifies the Python version, creates the data directories, initialises the
database and reports which compute device will be used. Makes no network calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

MIN_PYTHON = (3, 11)


def main() -> int:
    print("Local Object Detection — setup check\n")

    if sys.version_info < MIN_PYTHON:
        print(
            f"✗ Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required "
            f"(found {sys.version_info.major}.{sys.version_info.minor})"
        )
        return 1
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}")

    missing: list[str] = []
    for module, label in (
        ("fastapi", "FastAPI"),
        ("sqlalchemy", "SQLAlchemy"),
        ("PIL", "Pillow"),
        ("yaml", "PyYAML"),
    ):
        try:
            __import__(module)
            print(f"✓ {label}")
        except ImportError:
            print(f"✗ {label} is missing")
            missing.append(label)

    # The ML extras are optional for annotation-only use.
    for module, label in (("torch", "PyTorch"), ("ultralytics", "Ultralytics")):
        try:
            __import__(module)
            print(f"✓ {label}")
        except Exception:
            print(f"⚠ {label} is not installed — annotation works, training will not")

    if missing:
        print("\nInstall the missing packages:")
        print("  pip install -r backend/requirements.txt")
        return 1

    from app.config import get_settings
    from app.database import init_db
    from app.utils.device import describe_devices

    settings = get_settings()
    settings.ensure_directories()
    print(f"\n✓ Data directories ready under {settings.data_root}")

    init_db()
    print(f"✓ Database ready at {settings.db_path}")

    devices = describe_devices()
    recommended = next(
        (d for d in devices["devices"] if d["id"] == devices["recommended"]), None
    )
    print(f"✓ Compute device: {recommended['name'] if recommended else 'CPU'}")
    if not devices["cuda_available"]:
        print("  (No CUDA GPU detected — training will run on the CPU.)")

    print("\nSetup complete. Start the application with:  ./start.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
