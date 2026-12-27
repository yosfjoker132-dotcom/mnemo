"""Abstract repository interface separating memory logic from storage engines."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from mnemo.domain.enums import MemoryStatus, MemoryType
from mnemo.domain.models import (
    AuditEvent,
    ConversationMessage,
    MemoryRecord,
    MemoryVersionNode,
)

# Common stopwords stripped when building OR-style lexical queries so
# meaningful nouns, names, IDs, and technical codes dominate ranking.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*[A-Za-z0-9]|[A-Za-z0-9]{2,}")


def extract_search_tokens(query_text: str, max_tokens: int = 16) -> list[str]:
    """Extract clean, deduplicated search tokens preserving technical IDs and codes."""
    seen: set[str] = set()
    tokens: list[str] = []
    for match in _TOKEN_RE.findall(query_text or ""):
        low = match.lower()
        if low in _STOPWORDS:
            continue
        if len(low) < 2:
            continue
        if low not in seen:
            seen.add(low)
            tokens.append(match)
        if len(tokens) >= max_tokens:
            break
    return tokens


def cosine_similarity(a: list[float] | None, b: list[float] | None) -> float:
    """Compute cosine similarity between two vectors, returning 0.0 on invalid inputs."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (math.sqrt(norm_a) * math.sqrt(norm_b))))


def parse_iso_dt(value: str | datetime | None) -> datetime | None:
    """Parse an ISO timestamp string or normalize a datetime to UTC-aware."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def format_iso_dt(value: datetime | None) -> str | None:
    """Serialize a datetime to ISO-8601 UTC string."""
    if value is None:
        return None
    dt = value if value.tzinfo else value.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


_UNSET: Any = object()


class MemoryRepository(ABC):
    """Contract implemented by PostgreSQL+pgvector and SQLite+FTS5 backends."""

    @abstractmethod
    def initialize(self) -> None:
        """Create required tables, extensions, and indexes if not present."""

    @abstractmethod
    def close(self) -> None:
        """Close open database connections or pools."""

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return backend health metadata (engine name, status, memory count)."""

    @abstractmethod
    def ensure_conversation(
        self, conversation_id: str, user_id: str, title: str | None = None
    ) -> None:
        """Create a conversation record if it does not already exist."""

    @abstractmethod
    def add_message(self, message: ConversationMessage) -> ConversationMessage:
        """Persist a chat message."""

    @abstractmethod
    def get_recent_messages(
        self, conversation_id: str, limit: int = 10
    ) -> list[ConversationMessage]:
        """Return the most recent messages in chronological order."""

    @abstractmethod
    def create_memory(self, memory: MemoryRecord) -> MemoryRecord:
        """Persist a new memory record."""

    @abstractmethod
    def get_memory(self, memory_id: str, user_id: str | None = None) -> MemoryRecord | None:
        """Fetch a single memory by ID (optionally scoped to user_id)."""

    @abstractmethod
    def list_memories(
        self,
        user_id: str,
        statuses: list[MemoryStatus] | None = None,
        memory_type: MemoryType | None = None,
        category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        """List memories with optional status, type, and category filters."""

    @abstractmethod
    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        memory_type: MemoryType | None = None,
        importance_score: float | None = None,
        expires_at: datetime | None = _UNSET,
        embedding: list[float] | None = None,
        status: MemoryStatus | None = None,
        metadata: dict[str, Any] | None = None,
        archived_at: datetime | None = _UNSET,
    ) -> MemoryRecord | None:
        """Update selected fields on an existing memory record."""

    @abstractmethod
    def supersede_memory(
        self,
        old_memory_id: str,
        new_memory: MemoryRecord,
        archived_at: datetime | None = None,
    ) -> MemoryRecord:
        """Atomically archive an old memory and link it via superseded_by to a new version."""

    @abstractmethod
    def delete_memory(self, memory_id: str, hard: bool = False) -> bool:
        """Soft-delete (status='deleted') or permanently remove a memory."""

    @abstractmethod
    def touch_memories(self, memory_ids: list[str], accessed_at: datetime | None = None) -> None:
        """Increment access_count and update last_accessed_at for cited memories."""

    @abstractmethod
    def confirm_memory(
        self,
        memory_id: str,
        confirmed_at: datetime | None = None,
        confidence_boost: float = 0.03,
    ) -> MemoryRecord | None:
        """Mark a duplicate/confirmed memory as recently reinforced."""

    @abstractmethod
    def expire_due_memories(
        self, user_id: str | None = None, ref_time: datetime | None = None
    ) -> list[MemoryRecord]:
        """Transition active memories past expires_at into status='expired'."""

    @abstractmethod
    def find_by_slot_key(
        self,
        user_id: str,
        slot_key: str,
        statuses: list[MemoryStatus] | None = None,
    ) -> list[MemoryRecord]:
        """Find memories sharing a semantic slot key (e.g., 'employer', 'city')."""

    @abstractmethod
    def find_by_preference_key(
        self,
        user_id: str,
        preference_key: str,
        statuses: list[MemoryStatus] | None = None,
    ) -> list[MemoryRecord]:
        """Find memories matching a structured preference key."""

    @abstractmethod
    def vector_search(
        self,
        user_id: str,
        query_embedding: list[float],
        statuses: list[MemoryStatus] | None = None,
        limit: int = 20,
    ) -> list[tuple[MemoryRecord, float]]:
        """Return top memories ranked by cosine similarity descending."""

    @abstractmethod
    def fts_search(
        self,
        user_id: str,
        query_text: str,
        statuses: list[MemoryStatus] | None = None,
        limit: int = 20,
    ) -> list[tuple[MemoryRecord, float]]:
        """Return top memories ranked by full-text lexical relevance descending."""

    @abstractmethod
    def get_version_timeline(
        self, memory_id: str, user_id: str | None = None
    ) -> list[MemoryVersionNode]:
        """Traverse supersedes_id / superseded_by links to return full version history."""

    @abstractmethod
    def log_audit(self, event: AuditEvent) -> AuditEvent:
        """Persist an immutable audit log event."""

    @abstractmethod
    def list_audit_events(self, user_id: str, limit: int = 100) -> list[AuditEvent]:
        """List recent audit events for a user."""

    def _build_timeline_from_node(
        self, target: MemoryRecord, user_id: str | None = None
    ) -> list[MemoryVersionNode]:
        """Walk backward to root and forward to head along version links."""
        seen: set[str] = set()
        root = target
        while root.supersedes_id and root.supersedes_id not in seen:
            seen.add(root.id)
            parent = self.get_memory(root.supersedes_id, user_id=user_id)
            if not parent:
                break
            root = parent

        chain: list[MemoryVersionNode] = []
        visited: set[str] = set()
        curr: MemoryRecord | None = root
        while curr and curr.id not in visited:
            visited.add(curr.id)
            chain.append(
                MemoryVersionNode(
                    id=curr.id,
                    content=curr.content,
                    status=curr.status,
                    memory_type=curr.memory_type,
                    slot_key=curr.slot_key,
                    created_at=curr.created_at,
                    archived_at=curr.archived_at,
                    supersedes_id=curr.supersedes_id,
                    superseded_by=curr.superseded_by,
                )
            )
            if not curr.superseded_by:
                break
            curr = self.get_memory(curr.superseded_by, user_id=user_id)
        return chain
