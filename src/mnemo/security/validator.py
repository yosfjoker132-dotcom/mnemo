"""Strict preference schema and security validator executed before persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mnemo.domain.preferences import normalize_preference_key, validate_preference_pair
from mnemo.security.guard import SecurityGuard


@dataclass(slots=True)
class PreferenceValidationResult:
    """Validation result for a user preference key/value pair."""

    is_valid: bool
    normalized_key: str | None = None
    normalized_value: str | None = None
    error: str | None = None


class PreferenceValidator:
    """Enforces allowlisted preference keys, enums/patterns, and injection checks."""

    def __init__(self, guard: SecurityGuard | None = None) -> None:
        self.guard = guard or SecurityGuard()

    def validate(self, key: str, value: Any) -> PreferenceValidationResult:
        if isinstance(value, str):
            sec = self.guard.inspect(value)
            if sec.is_blocked:
                return PreferenceValidationResult(
                    is_valid=False,
                    normalized_key=normalize_preference_key(key),
                    error=f"Preference value blocked by SecurityGuard: {'; '.join(sec.reasons)}",
                )

        ok, normalized_value, err = validate_preference_pair(key, value)
        if not ok:
            return PreferenceValidationResult(
                is_valid=False,
                normalized_key=normalize_preference_key(key),
                error=err,
            )

        return PreferenceValidationResult(
            is_valid=True,
            normalized_key=normalize_preference_key(key),
            normalized_value=normalized_value,
        )
