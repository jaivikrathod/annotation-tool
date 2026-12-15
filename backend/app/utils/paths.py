"""Filesystem safety helpers.

Even though the server is local-only, every path that arrives from the network
is validated: no traversal outside configured roots, no symlink escapes, and
only recognised image extensions are served.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.config import get_settings
from app.errors import PathAccessError, ValidationError

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")


def slugify(value: str, *, fallback: str = "project") -> str:
    """Convert an arbitrary name into a safe lowercase directory name."""
    slug = _SLUG_STRIP.sub("-", value.strip().lower()).strip("-")
    return slug or fallback


def is_image_file(path: Path) -> bool:
    """True if the path has a supported image extension."""
    return path.suffix.lower() in IMAGE_EXTENSIONS


def safe_filename(name: str) -> str:
    """Reject filenames containing path separators or traversal sequences."""
    candidate = Path(name).name
    if not candidate or candidate in {".", ".."} or candidate != name:
        raise ValidationError(f"Invalid filename: {name!r}")
    return candidate


def resolve_within(path: Path | str, root: Path) -> Path:
    """Resolve ``path`` and assert it stays inside ``root``."""
    resolved = Path(path).expanduser().resolve()
    root_resolved = root.expanduser().resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise PathAccessError(f"Path {resolved} is outside the allowed directory {root_resolved}")
    return resolved


def resolve_user_directory(path: Path | str) -> Path:
    """Resolve a user-supplied import directory against the allow-list.

    When ``ALLOWED_IMPORT_ROOTS`` is empty the application may read any
    directory the OS user can read — this is a single-user local tool. Setting
    the variable narrows access to the listed roots.
    """
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise ValidationError(f"Directory does not exist: {resolved}")
    if not resolved.is_dir():
        raise ValidationError(f"Not a directory: {resolved}")

    allowed_roots = get_settings().import_root_list
    if allowed_roots and not any(
        resolved == root or root in resolved.parents for root in allowed_roots
    ):
        raise PathAccessError(
            f"Directory {resolved} is not inside ALLOWED_IMPORT_ROOTS"
        )
    return resolved


def resolve_user_file(path: Path | str) -> Path:
    """Resolve a user-supplied file path against the allow-list."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValidationError(f"File does not exist: {resolved}")

    allowed_roots = get_settings().import_root_list
    if allowed_roots and not any(root in resolved.parents for root in allowed_roots):
        raise PathAccessError(f"File {resolved} is not inside ALLOWED_IMPORT_ROOTS")
    return resolved


def iter_image_files(directory: Path, *, recursive: bool = True) -> list[Path]:
    """Return every supported image file under ``directory``, sorted."""
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in directory.glob(pattern) if p.is_file() and is_image_file(p)
    )


def unique_path(path: Path) -> Path:
    """Return ``path`` or the first available ``name-2.ext`` style variant."""
    if not path.exists():
        return path
    stem, suffix, parent = path.stem, path.suffix, path.parent
    counter = 2
    while True:
        candidate = parent / f"{stem}-{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1
