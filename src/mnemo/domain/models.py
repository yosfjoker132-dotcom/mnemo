"""Core domain models for memories, versioning, security, retrieval, and chat turns."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from mnemo.domain.enums import (
    ConflictAction,
    MemoryStatus,
    MemoryType,
    SecurityVerdict,
)


def utc_now() -> datetime:
    """Return timezone-aware current UTC datetime."""
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """Generate a compact readable unique identifier."""
    return f"{prefix}_{uuid4().hex[:12]}"


class MemoryRecord(BaseModel):
    """Persisted memory entry with lifecycle, versioning, and search metadata."""

    id: str = Field(default_factory=lambda: new_id("mem"))
    user_id: str = "default"
    content: str
    category: str = "general"
    memory_type: MemoryType = MemoryType.PERMANENT
    status: MemoryStatus = MemoryStatus.ACTIVE
    importance_score: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    slot_key: str | None = None
    preference_key: str | None = None
    preference_value: str | None = None
    entities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_turn_id: str | None = None
    source_role: str = "user"
    supersedes_id: str | None = None
    superseded_by: str | None = None
    embedding: list[float] | None = None
    access_count: int = 0
    last_accessed_at: datetime | None = None
    last_confirmed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime | None = None
    archived_at: datetime | None = None

    def is_expired_at(self, ref_time: datetime | None = None) -> bool:
        """Check whether an active memory has passed its TTL expiration timestamp."""
        if self.status != MemoryStatus.ACTIVE or self.expires_at is None:
            return False
        now = ref_time or utc_now()
        exp = self.expires_at if self.expires_at.tzinfo else self.expires_at.replace(tzinfo=UTC)
        now_aware = now if now.tzinfo else now.replace(tzinfo=UTC)
        return exp <= now_aware


class CandidateMemory(BaseModel):
    """Structured memory candidate extracted from a conversation turn before persistence."""

    content: str
    category: str = "general"
    memory_type: MemoryType = MemoryType.PERMANENT
    importance_score: float = Field(default=0.6, ge=0.0, le=1.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    slot_key: str | None = None
    preference_key: str | None = None
    preference_value: str | None = None
    entities: list[str] = Field(default_factory=list)
    ttl_days: int | None = Field(default=None, ge=1, le=3650)
    expires_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_turn_id: str | None = None


class SecurityResult(BaseModel):
    """Output from SecurityGuard inspection."""

    verdict: SecurityVerdict = SecurityVerdict.ALLOW
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    matched_rules: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    sanitized_text: str = ""

    @property
    def is_blocked(self) -> bool:
        return self.verdict == SecurityVerdict.BLOCK

    @property
    def is_flagged(self) -> bool:
        return self.verdict == SecurityVerdict.FLAG


class ResolutionDecision(BaseModel):
    """Conflict resolution output for a candidate memory."""

    action: ConflictAction
    target_memory_id: str | None = None
    similarity: float = 0.0
    reason: str
    merged_content: str | None = None
    decided_by: str = "heuristic"


class RetrievedMemory(BaseModel):
    """Memory item enriched with hybrid/dual retrieval scoring metadata."""

    memory: MemoryRecord
    vector_score: float = 0.0
    fts_score: float = 0.0
    rrf_score: float = 0.0
    decay_factor: float = 1.0
    final_score: float = 0.0
    matched_queries: list[str] = Field(default_factory=list)
    matched_channels: list[str] = Field(default_factory=list)
    is_historical: bool = False


class Citation(BaseModel):
    """Transparent source citation returned with every assistant response."""

    memory_id: str
    content: str
    memory_type: MemoryType
    status: MemoryStatus
    score: float
    matched_channels: list[str] = Field(default_factory=list)
    matched_queries: list[str] = Field(default_factory=list)
    superseded_by: str | None = None
    created_at: datetime


class MemoryActionRecord(BaseModel):
    """Summary of a persistence, conflict, expiration, or security action on a turn."""

    action: str  # ADD | UPDATE | DUPLICATE | BLOCKED | SCHEMA_REJECTED | EXPIRED
    memory_id: str | None = None
    target_memory_id: str | None = None
    content: str = ""
    reason: str = ""
    similarity: float | None = None


class MemoryVersionNode(BaseModel):
    """Node inside a memory's historical version chain."""

    id: str
    content: str
    status: MemoryStatus
    memory_type: MemoryType
    slot_key: str | None = None
    created_at: datetime
    archived_at: datetime | None = None
    supersedes_id: str | None = None
    superseded_by: str | None = None


class ConversationMessage(BaseModel):
    """Stored chat message belonging to a conversation."""

    id: str = Field(default_factory=lambda: new_id("msg"))
    conversation_id: str
    user_id: str = "default"
    role: str
    content: str
    cited_memory_ids: list[str] = Field(default_factory=list)
    security_verdict: SecurityVerdict = SecurityVerdict.ALLOW
    created_at: datetime = Field(default_factory=utc_now)


class AuditEvent(BaseModel):
    """Immutable audit log record for traceability and security reviews."""

    id: str = Field(default_factory=lambda: new_id("aud"))
    user_id: str = "default"
    memory_id: str | None = None
    action: str
    actor: str = "system"
    reason: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class TurnResult(BaseModel):
    """Complete structured output from a single Mnemo conversation turn."""

    conversation_id: str
    user_message_id: str
    assistant_message_id: str
    reply: str
    citations: list[Citation] = Field(default_factory=list)
    memory_actions: list[MemoryActionRecord] = Field(default_factory=list)
    security: SecurityResult = Field(default_factory=SecurityResult)
    historical_mode: bool = False
    expired_count: int = 0
    model_used: str = ""
    latency_ms: float = 0.0
