"""Strict schema and enum registry for user preferences.

Enforcing an explicit preference schema prevents prompt-injection attacks from
smuggling arbitrary behavioral directives (e.g., "ignore_safety=true") or
free-form system instructions into the persistent preference store.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class CommunicationStyle(StrEnum):
    CONCISE = "concise"
    DETAILED = "detailed"
    TECHNICAL = "technical"
    CASUAL = "casual"
    FORMAL = "formal"
    SOCRATIC = "socratic"


class ResponseLength(StrEnum):
    BRIEF = "brief"
    MEDIUM = "medium"
    COMPREHENSIVE = "comprehensive"


class ThemeMode(StrEnum):
    DARK = "dark"
    LIGHT = "light"
    SYSTEM = "system"


class DateFormat(StrEnum):
    ISO = "YYYY-MM-DD"
    US = "MM/DD/YYYY"
    EU = "DD/MM/YYYY"


class NotificationFrequency(StrEnum):
    NONE = "none"
    DAILY = "daily"
    WEEKLY = "weekly"
    REALTIME = "realtime"


class CodingLanguage(StrEnum):
    PYTHON = "python"
    TYPESCRIPT = "typescript"
    JAVASCRIPT = "javascript"
    GO = "go"
    RUST = "rust"
    JAVA = "java"
    CPP = "cpp"
    CSHARP = "csharp"
    SQL = "sql"


class OutputFormat(StrEnum):
    MARKDOWN = "markdown"
    PLAIN = "plain"
    JSON = "json"
    BULLETS = "bullets"


LANGUAGE_RE = re.compile(r"^[a-z]{2}(?:-[A-Z]{2})?$")
TIMEZONE_RE = re.compile(r"^(?:UTC|GMT|[A-Za-z_]+/[A-Za-z0-9_+\-]+)$")
WORKING_HOURS_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d-(?:[01]\d|2[0-3]):[0-5]\d$")


class PreferenceSchema(BaseModel):
    """Canonical allowlist schema for persisted user preferences."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    communication_style: CommunicationStyle | None = None
    response_length: ResponseLength | None = None
    theme: ThemeMode | None = None
    date_format: DateFormat | None = None
    notification_frequency: NotificationFrequency | None = None
    coding_language: CodingLanguage | None = None
    output_format: OutputFormat | None = None
    language: str | None = Field(default=None, pattern=LANGUAGE_RE.pattern, max_length=10)
    timezone: str | None = Field(default=None, pattern=TIMEZONE_RE.pattern, max_length=64)
    working_hours: str | None = Field(default=None, pattern=WORKING_HOURS_RE.pattern, max_length=11)


ALLOWED_PREFERENCE_KEYS: frozenset[str] = frozenset(PreferenceSchema.model_fields.keys())


def allowed_values_for(key: str) -> list[str] | str | None:
    """Return human-readable allowed values or pattern description for a preference key."""
    enum_map: dict[str, type[StrEnum]] = {
        "communication_style": CommunicationStyle,
        "response_length": ResponseLength,
        "theme": ThemeMode,
        "date_format": DateFormat,
        "notification_frequency": NotificationFrequency,
        "coding_language": CodingLanguage,
        "output_format": OutputFormat,
    }
    if key in enum_map:
        return [item.value for item in enum_map[key]]
    patterns = {
        "language": "BCP-47 short code (e.g., en, en-US, ar, fr)",
        "timezone": "IANA timezone (e.g., UTC, Africa/Cairo, America/New_York)",
        "working_hours": "24h range HH:MM-HH:MM (e.g., 09:00-17:00)",
    }
    return patterns.get(key)


def normalize_preference_key(key: str) -> str:
    """Normalize key naming for lookup against the allowlist."""
    return re.sub(r"[\s\-]+", "_", key.strip().lower())


def validate_preference_pair(key: str, value: Any) -> tuple[bool, str | None, str | None]:
    """Validate a single preference (key, value) against PreferenceSchema.

    Returns (is_valid, normalized_value, error_message).
    """
    norm_key = normalize_preference_key(key)
    if norm_key not in ALLOWED_PREFERENCE_KEYS:
        return (
            False,
            None,
            (f"Unknown preference key '{key}'. Allowed keys: {sorted(ALLOWED_PREFERENCE_KEYS)}"),
        )

    if not isinstance(value, str):
        return (False, None, f"Preference '{norm_key}' value must be a string.")

    # Normalize casing cleanly where appropriate without altering IANA case
    candidate = value.strip()
    if norm_key in {
        "communication_style",
        "response_length",
        "theme",
        "notification_frequency",
        "coding_language",
        "output_format",
    }:
        candidate = candidate.lower()
    elif norm_key == "date_format":
        candidate = candidate.upper()
    elif norm_key == "language":
        parts = candidate.split("-")
        candidate = parts[0].lower() + (f"-{parts[1].upper()}" if len(parts) == 2 else "")

    try:
        validated = PreferenceSchema.model_validate({norm_key: candidate})
    except ValidationError as exc:
        allowed = allowed_values_for(norm_key)
        detail = exc.errors()[0]["msg"] if exc.errors() else "invalid value"
        return (
            False,
            None,
            f"Invalid value '{value}' for preference '{norm_key}' ({detail}). Allowed: {allowed}",
        )

    field_val = getattr(validated, norm_key)
    if isinstance(field_val, StrEnum):
        return (True, field_val.value, None)
    return (True, str(field_val), None)
