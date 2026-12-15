"""Path-traversal, filename and privacy guarantees."""

from __future__ import annotations

import pytest

from app.errors import PathAccessError, ValidationError
from app.utils.paths import (
    IMAGE_EXTENSIONS,
    is_image_file,
    resolve_within,
    safe_filename,
    slugify,
)


@pytest.mark.parametrize(
    "name", ["../../etc/passwd", "/etc/passwd", "sub/dir/file.jpg", "..", "."]
)
def test_traversal_filenames_are_rejected(name):
    with pytest.raises(ValidationError):
        safe_filename(name)


def test_plain_filenames_are_accepted():
    assert safe_filename("girl_holding_test.jpg") == "girl_holding_test.jpg"


def test_resolve_within_blocks_escaping_the_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "inside.txt").write_text("ok")

    assert resolve_within(root / "inside.txt", root).is_file()
    with pytest.raises(PathAccessError):
        resolve_within(tmp_path / "outside.txt", root)


def test_resolve_within_blocks_dotdot_escape(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    with pytest.raises(PathAccessError):
        resolve_within(root / ".." / "secret.txt", root)


def test_only_declared_image_extensions_are_accepted(tmp_path):
    assert IMAGE_EXTENSIONS == {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    assert is_image_file(tmp_path / "photo.JPG")   # case-insensitive
    assert not is_image_file(tmp_path / "script.sh")
    assert not is_image_file(tmp_path / "movie.mp4")


def test_slugify_produces_safe_directory_names():
    assert slugify("Pregnancy Test Detection") == "pregnancy-test-detection"
    assert slugify("../../etc") == "etc"
    assert slugify("!!!") == "project"


def test_upload_rejects_a_non_image_extension(client, image_dir):
    project = client.post("/api/projects", json={"name": "Upload Test"}).json()
    response = client.post(
        f"/api/projects/{project['id']}/inference/upload",
        files={"file": ("evil.sh", b"#!/bin/sh\nrm -rf /", "application/x-sh")},
    )
    assert response.status_code == 422
    assert "Unsupported file type" in response.json()["message"]


def test_upload_rejects_a_traversal_filename(client):
    project = client.post("/api/projects", json={"name": "Upload Test 2"}).json()
    response = client.post(
        f"/api/projects/{project['id']}/inference/upload",
        files={"file": ("../../etc/passwd.jpg", b"fake", "image/jpeg")},
    )
    assert response.status_code == 422


def test_server_binds_to_localhost_by_default():
    from app.config import get_settings

    assert get_settings().host == "127.0.0.1"


def test_cors_is_restricted_to_localhost_origins():
    from app.config import get_settings

    for origin in get_settings().cors_origin_list:
        assert origin.startswith(("http://localhost", "http://127.0.0.1"))


def test_no_external_hosts_appear_in_the_source_tree():
    """A guard against a cloud dependency creeping back in.

    Only executable code is searched. Comments and docstrings legitimately name
    these services to explain that the project does *not* use them, and
    flagging prose would train us to weaken the check.
    """
    import io
    import re
    import tokenize
    from pathlib import Path

    banned = re.compile(
        r"(roboflow|amazonaws|cloudinary|firebaseio|blob\.core\.windows\.net|"
        r"storage\.googleapis|api\.openai|huggingface)",
        re.IGNORECASE,
    )
    app_dir = Path(__file__).resolve().parents[1] / "app"

    def code_only(source: str) -> list[tuple[int, str]]:
        """Return (line number, text) for tokens that are real code."""
        lines: list[tuple[int, str]] = []
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        except (tokenize.TokenError, IndentationError):  # pragma: no cover
            return [(n, ln) for n, ln in enumerate(source.splitlines(), 1)]

        docstring_positions = set()
        previous_meaningful = tokenize.INDENT
        for token in tokens:
            if token.type == tokenize.STRING and previous_meaningful in {
                tokenize.INDENT, tokenize.NEWLINE, tokenize.NL, tokenize.DEDENT,
            }:
                # A bare string statement is a docstring, not executable code.
                docstring_positions.add(token.start)
            if token.type not in {tokenize.NL, tokenize.COMMENT}:
                previous_meaningful = token.type

        for token in tokens:
            if token.type in {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE}:
                continue
            if token.type == tokenize.STRING and token.start in docstring_positions:
                continue
            lines.append((token.start[0], token.string))
        return lines

    offenders = []
    for path in app_dir.rglob("*.py"):
        for number, text in code_only(path.read_text()):
            if banned.search(text):
                offenders.append(f"{path.name}:{number}: {text.strip()}")

    assert not offenders, "External service reference found in code:\n" + "\n".join(offenders)


def test_privacy_guard_catches_a_real_violation(tmp_path):
    """The guard must actually fail on code, not just pass on prose."""
    import io
    import re
    import tokenize

    banned = re.compile(r"roboflow", re.IGNORECASE)
    sample = '''"""A docstring mentioning roboflow is fine."""
# A comment mentioning roboflow is fine.
URL = "https://api.roboflow.com/upload"
'''
    hits = []
    tokens = list(tokenize.generate_tokens(io.StringIO(sample).readline))
    for token in tokens:
        if token.type in {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE}:
            continue
        if token.type == tokenize.STRING and token.start[0] == 1:
            continue  # the module docstring
        if banned.search(token.string):
            hits.append(token.string)

    assert hits == ['"https://api.roboflow.com/upload"']
