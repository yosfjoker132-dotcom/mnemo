"""FastAPI request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from mnemo.domain.enums import MemoryStatus, MemoryType
from mnemo.domain.models import MemoryRecord, MemoryVersionNode


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    conversation_id: str | None = None
    user_id: str | None = None
    persist_memories: bool = True


class MemoryCreateRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=4000)
    category: str = "general"
    memory_type: MemoryType = MemoryType.PERMANENT
    importance_score: float = Field(default=0.7, ge=0.0, le=1.0)
    slot_key: str | None = None
    preference_key: str | None = None
    preference_value: str | None = None
    ttl_days: int | None = Field(default=None, ge=1, le=3650)
    user_id: str | None = None


class MemoryUpdateRequest(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=4000)
    category: str | None = None
    memory_type: MemoryType | None = None
    importance_score: float | None = Field(default=None, ge=0.0, le=1.0)
    expires_at: datetime | None = None
    user_id: str | None = None


class MemoryResponse(BaseModel):
    id: str
    user_id: str
    content: str
    category: str
    memory_type: MemoryType
    status: MemoryStatus
    importance_score: float
    confidence: float
    slot_key: str | None = None
    preference_key: str | None = None
    preference_value: str | None = None
    entities: list[str] = Field(default_factory=list)
    supersedes_id: str | None = None
    superseded_by: str | None = None
    access_count: int = 0
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None = None
    archived_at: datetime | None = None

    @classmethod
    def from_record(cls, rec: MemoryRecord) -> MemoryResponse:
        return cls(
            id=rec.id,
            user_id=rec.user_id,
            content=rec.content,
            category=rec.category,
            memory_type=rec.memory_type,
            status=rec.status,
            importance_score=rec.importance_score,
            confidence=rec.confidence,
            slot_key=rec.slot_key,
            preference_key=rec.preference_key,
            preference_value=rec.preference_value,
            entities=rec.entities,
            supersedes_id=rec.supersedes_id,
            superseded_by=rec.superseded_by,
            access_count=rec.access_count,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
            expires_at=rec.expires_at,
            archived_at=rec.archived_at,
        )


class TimelineResponse(BaseModel):
    memory_id: str
    versions: list[MemoryVersionNode]


class SearchHitResponse(BaseModel):
    memory: MemoryResponse
    vector_score: float
    fts_score: float
    rrf_score: float
    decay_factor: float
    final_score: float
    matched_queries: list[str]
    matched_channels: list[str]
    is_historical: bool


class SearchResponse(BaseModel):
    query: str
    previous_context: str | None = None
    historical_mode: bool
    results: list[SearchHitResponse]


class SecurityScanRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=16000)


class ExpireResponse(BaseModel):
    expired_count: int
    expired_ids: list[str]
    details: list[dict[str, Any]] = Field(default_factory=list)
