"""Validation of image-level attribute values against a project's schema."""

from __future__ import annotations

from typing import Any

from app.errors import ValidationError

#: Longest free-text attribute value accepted.
MAX_TEXT_LENGTH = 500


def clean_attribute_values(schema: list[dict], values: dict[str, Any]) -> dict[str, Any]:
    """Return ``values`` checked and normalised against ``schema``.

    Empty values (``None`` or ``""``) are dropped, so "not filled in yet" is
    always represented by a missing key. Required attributes are *not*
    enforced here: an annotator may save partial progress. Missing required
    values are reported by dataset validation instead.
    """
    by_key = {item["key"]: item for item in schema}
    unknown = sorted(set(values) - set(by_key))
    if unknown:
        raise ValidationError(f"Unknown image attribute(s): {', '.join(unknown)}")

    cleaned: dict[str, Any] = {}
    for key, value in values.items():
        if value is None or value == "":
            continue
        definition = by_key[key]
        kind = definition.get("type", "select")
        label = definition.get("label") or key

        if kind == "select":
            if not isinstance(value, str) or value not in definition.get("options", []):
                options = ", ".join(definition.get("options", []))
                raise ValidationError(f"{label}: choose one of {options}")
            cleaned[key] = value
        elif kind == "boolean":
            if not isinstance(value, bool):
                raise ValidationError(f"{label}: must be true or false")
            cleaned[key] = value
        elif kind == "number":
            if isinstance(value, bool):
                raise ValidationError(f"{label}: must be a number")
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValidationError(f"{label}: must be a number") from exc
            cleaned[key] = int(number) if number.is_integer() else number
        else:  # text
            text = str(value).strip()
            if len(text) > MAX_TEXT_LENGTH:
                raise ValidationError(f"{label}: at most {MAX_TEXT_LENGTH} characters")
            if text:
                cleaned[key] = text
    return cleaned


def missing_required(schema: list[dict], values: dict[str, Any] | None) -> list[str]:
    """Labels of required attributes that have no value."""
    values = values or {}
    return [
        item.get("label") or item["key"]
        for item in schema
        if item.get("required") and values.get(item["key"]) in (None, "")
    ]
