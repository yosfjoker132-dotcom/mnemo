"""Memory decay scoring and TTL expiration lifecycle manager."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from mnemo.db.base import MemoryRepository
from mnemo.domain.enums import MemoryStatus, MemoryType
from mnemo.domain.models import AuditEvent, MemoryRecord, utc_now


class LifecycleManager:
    """Manages TTL expiration sweeps and type-aware retention decay factors."""

    def __init__(self, repo: MemoryRepository) -> None:
        self.repo = repo

    def compute_decay_factor(self, memory: MemoryRecord, ref_time: datetime | None = None) -> float:
        """Compute a [0.0, 1.05] retention multiplier tuned by memory type and TTL.

        - PERMANENT: minimal decay (floor 0.90) with slight reinforcement from access_count.
        - PREFERENCE: slow exponential decay (180-day half-life, floor 0.85).
        - TEMPORARY: steeper decay approaching expires_at; returns 0.0 when expired.
        """
        now = ref_time or utc_now()
        now_aware = now if now.tzinfo else now.replace(tzinfo=UTC)

        if memory.status == MemoryStatus.EXPIRED:
            return 0.65  # Still callable in explicit historical/archive mode
        if memory.status == MemoryStatus.SUPERSEDED:
            return 0.88  # Slight discount unless historical query prioritizes archives

        if memory.is_expired_at(now_aware):
            return 0.0

        anchor = memory.last_confirmed_at or memory.last_accessed_at or memory.updated_at
        anchor_aware = anchor if anchor.tzinfo else anchor.replace(tzinfo=UTC)
        age_days = max(0.0, (now_aware - anchor_aware).total_seconds() / 86400.0)

        access_bonus = min(0.05, math.log1p(memory.access_count) * 0.015)

        if memory.memory_type == MemoryType.PERMANENT:
            decay = 0.90 + 0.10 * math.exp(-age_days / 365.0)
            return round(min(1.05, decay + access_bonus), 4)

        if memory.memory_type == MemoryType.PREFERENCE:
            decay = 0.85 + 0.15 * math.exp(-age_days / 180.0)
            return round(min(1.05, decay + access_bonus), 4)

        # TEMPORARY / ephemeral tier
        if memory.expires_at is not None:
            exp_aware = (
                memory.expires_at
                if memory.expires_at.tzinfo
                else memory.expires_at.replace(tzinfo=UTC)
            )
            created_aware = (
                memory.created_at
                if memory.created_at.tzinfo
                else memory.created_at.replace(tzinfo=UTC)
            )
            total_ttl = max(1.0, (exp_aware - created_aware).total_seconds())
            remaining = max(0.0, (exp_aware - now_aware).total_seconds())
            life_ratio = min(1.0, remaining / total_ttl)
            # Smooth curve from 1.0 when fresh down to 0.45 right before expiration
            decay = 0.45 + 0.55 * math.sqrt(life_ratio)
            return round(decay + (access_bonus * 0.5), 4)

        # Temporary without explicit expires_at decays with 7-day half-life
        decay = 0.35 + 0.65 * math.exp(-age_days / 7.0)
        return round(decay, 4)

    def importance_multiplier(self, memory: MemoryRecord) -> float:
        """Convert [0.0, 1.0] importance_score into a gentle ranking boost [0.85, 1.25]."""
        return 0.85 + (0.40 * max(0.0, min(1.0, memory.importance_score)))

    def sweep_expired(
        self,
        user_id: str | None = None,
        ref_time: datetime | None = None,
    ) -> list[MemoryRecord]:
        """Expire all active memories whose TTL has elapsed and record audit events."""
        expired = self.repo.expire_due_memories(user_id=user_id, ref_time=ref_time)
        for mem in expired:
            self.repo.log_audit(
                AuditEvent(
                    user_id=mem.user_id,
                    memory_id=mem.id,
                    action="EXPIRED",
                    actor="lifecycle_sweeper",
                    reason="Temporary memory reached expires_at TTL and was archived.",
                    details={
                        "memory_type": mem.memory_type.value,
                        "expires_at": mem.expires_at.isoformat() if mem.expires_at else None,
                    },
                )
            )
        return expired
