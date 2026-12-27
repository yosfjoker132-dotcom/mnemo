"""Core enumerations used across Mnemo."""

from __future__ import annotations

from enum import StrEnum


class MemoryType(StrEnum):
    """Lifecycle tier of a memory item."""

    PERMANENT = "permanent"
    PREFERENCE = "preference"
    TEMPORARY = "temporary"


class MemoryStatus(StrEnum):
    """Current lifecycle state of a memory item."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"
    DELETED = "deleted"


class ConflictAction(StrEnum):
    """Conflict resolution decision prior to persistence."""

    ADD = "ADD"
    UPDATE = "UPDATE"
    DUPLICATE = "DUPLICATE"


class SecurityVerdict(StrEnum):
    """Result from the pre-persistence security guard."""

    ALLOW = "allow"
    FLAG = "flag"
    BLOCK = "block"
