"""Smart conflict resolution & non-destructive memory versioning engine.

Before storing any candidate fact, compares it against existing active memories
and classifies the operation as:
- ADD: genuinely new memory
- UPDATE: replaces an older memory (archived with archived_at + superseded_by)
- DUPLICATE: already stored (NO-OP; reinforces existing record's confirmation time)
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta

from mnemo.db.base import MemoryRepository, cosine_similarity
from mnemo.domain.enums import ConflictAction, MemoryStatus, MemoryType
from mnemo.domain.models import (
    AuditEvent,
    CandidateMemory,
    MemoryActionRecord,
    MemoryRecord,
    ResolutionDecision,
    utc_now,
)
from mnemo.llm.base import ChatClient, EmbeddingClient

logger = logging.getLogger(__name__)

_CONFLICT_SYSTEM_PROMPT = """You are a memory conflict classifier for a personal AI assistant.
Compare a NEW candidate fact against EXISTING active memories and classify strictly as JSON:
{
  "action": "ADD" | "UPDATE" | "DUPLICATE",
  "target_memory_id": "id of existing memory if UPDATE or DUPLICATE, else null",
  "reason": "short explanation"
}
Rules:
- DUPLICATE: same factual meaning already saved.
- UPDATE: contradicts or replaces an existing fact (new job, moved city, changed preference, updated deadline/status).
- ADD: new independent fact that does not conflict with existing memories.
"""

_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def _norm_text(text: str) -> str:
    return _NORMALIZE_RE.sub(" ", text.lower()).strip()


class ConflictResolver:
    """Classifies candidate memories (ADD / UPDATE / DUPLICATE) and persists with versioning."""

    def __init__(
        self,
        repo: MemoryRepository,
        embedder: EmbeddingClient,
        llm_client: ChatClient | None = None,
        *,
        duplicate_threshold: float = 0.90,
        update_threshold: float = 0.52,
        default_ephemeral_ttl_days: int = 7,
    ) -> None:
        self.repo = repo
        self.embedder = embedder
        self.llm_client = llm_client
        self.duplicate_threshold = duplicate_threshold
        self.update_threshold = update_threshold
        self.default_ephemeral_ttl_days = default_ephemeral_ttl_days

    def resolve(
        self,
        user_id: str,
        candidate: CandidateMemory,
        candidate_embedding: list[float],
    ) -> ResolutionDecision:
        """Compare candidate against existing active memories and return ADD/UPDATE/DUPLICATE."""
        cand_norm = _norm_text(candidate.content)

        # 1. Exact preference_key collision (strictest signal)
        if candidate.preference_key:
            existing_prefs = self.repo.find_by_preference_key(
                user_id, candidate.preference_key, statuses=[MemoryStatus.ACTIVE]
            )
            if existing_prefs:
                target = existing_prefs[0]
                if (
                    candidate.preference_value
                    and target.preference_value
                    and candidate.preference_value.lower() == target.preference_value.lower()
                ):
                    return ResolutionDecision(
                        action=ConflictAction.DUPLICATE,
                        target_memory_id=target.id,
                        similarity=1.0,
                        reason=f"Preference '{candidate.preference_key}' already set to '{target.preference_value}'.",
                        decided_by="preference_key",
                    )
                return ResolutionDecision(
                    action=ConflictAction.UPDATE,
                    target_memory_id=target.id,
                    similarity=1.0,
                    reason=(
                        f"Preference '{candidate.preference_key}' changed from "
                        f"'{target.preference_value}' to '{candidate.preference_value}'."
                    ),
                    decided_by="preference_key",
                )

        # 2. Canonical semantic slot_key collision (e.g., employer, city, role, user_name)
        if candidate.slot_key:
            existing_slots = self.repo.find_by_slot_key(
                user_id, candidate.slot_key, statuses=[MemoryStatus.ACTIVE]
            )
            if existing_slots:
                target = existing_slots[0]
                sim = cosine_similarity(candidate_embedding, target.embedding)
                if _norm_text(target.content) == cand_norm or sim >= self.duplicate_threshold:
                    return ResolutionDecision(
                        action=ConflictAction.DUPLICATE,
                        target_memory_id=target.id,
                        similarity=round(
                            max(sim, 0.99 if _norm_text(target.content) == cand_norm else sim), 4
                        ),
                        reason=f"Slot '{candidate.slot_key}' already holds equivalent fact.",
                        decided_by="slot_key",
                    )
                return ResolutionDecision(
                    action=ConflictAction.UPDATE,
                    target_memory_id=target.id,
                    similarity=round(sim, 4),
                    reason=f"Slot '{candidate.slot_key}' updated with newer fact.",
                    decided_by="slot_key",
                )

        # 3. Hybrid similarity lookup across active memories
        vec_hits = self.repo.vector_search(
            user_id, candidate_embedding, statuses=[MemoryStatus.ACTIVE], limit=5
        )
        fts_hits = self.repo.fts_search(
            user_id, candidate.content, statuses=[MemoryStatus.ACTIVE], limit=5
        )
        merged: dict[str, tuple[MemoryRecord, float]] = {}
        for mem, sim in vec_hits:
            merged[mem.id] = (mem, sim)
        for mem, _fts in fts_hits:
            if mem.id not in merged:
                sim = cosine_similarity(candidate_embedding, mem.embedding)
                merged[mem.id] = (mem, sim)

        if not merged:
            return ResolutionDecision(
                action=ConflictAction.ADD,
                reason="No existing similar memories found.",
                decided_by="empty_store",
            )

        ranked = sorted(merged.values(), key=lambda item: item[1], reverse=True)
        top_mem, top_sim = ranked[0]

        # Exact normalized text match is always DUPLICATE
        if _norm_text(top_mem.content) == cand_norm:
            return ResolutionDecision(
                action=ConflictAction.DUPLICATE,
                target_memory_id=top_mem.id,
                similarity=1.0,
                reason="Normalized memory text matches existing active memory.",
                decided_by="exact_text",
            )

        if top_sim >= self.duplicate_threshold:
            return ResolutionDecision(
                action=ConflictAction.DUPLICATE,
                target_memory_id=top_mem.id,
                similarity=round(top_sim, 4),
                reason=f"High cosine similarity ({top_sim:.2f} >= {self.duplicate_threshold:.2f}).",
                decided_by="vector_threshold",
            )

        # Optional cloud LLM adjudication in the ambiguous zone
        if (
            self.llm_client is not None
            and self.llm_client.provider_name != "mock"
            and top_sim >= self.update_threshold
        ):
            llm_decision = self._resolve_via_llm(candidate, ranked[:4])
            if llm_decision is not None:
                llm_decision.similarity = round(top_sim, 4)
                return llm_decision

        # Heuristic update check for closely aligned same-category/type statements
        if (
            top_sim >= self.update_threshold
            and top_mem.category == candidate.category
            and top_mem.memory_type == candidate.memory_type
            and top_mem.category in {"career", "location", "identity", "preference", "deadline"}
        ):
            return ResolutionDecision(
                action=ConflictAction.UPDATE,
                target_memory_id=top_mem.id,
                similarity=round(top_sim, 4),
                reason=f"Same category '{candidate.category}' with similarity {top_sim:.2f}.",
                decided_by="heuristic",
            )

        return ResolutionDecision(
            action=ConflictAction.ADD,
            similarity=round(top_sim, 4),
            reason=f"Distinct from closest active memory (similarity {top_sim:.2f}).",
            decided_by="heuristic",
        )

    def _resolve_via_llm(
        self, candidate: CandidateMemory, neighbors: list[tuple[MemoryRecord, float]]
    ) -> ResolutionDecision | None:
        assert self.llm_client is not None
        lines = "\n".join(
            f"- id={m.id} | type={m.memory_type.value} | sim={s:.2f} | text={m.content}"
            for m, s in neighbors
        )
        user_prompt = (
            f"NEW candidate:\n- type={candidate.memory_type.value} | text={candidate.content}\n\n"
            f"EXISTING active memories:\n{lines}"
        )
        try:
            resp = self.llm_client.chat(
                [
                    {"role": "system", "content": _CONFLICT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                json_mode=True,
                max_tokens=200,
            )
            data = json.loads(resp.content)
            action = ConflictAction(str(data["action"]).upper())
            target_id = data.get("target_memory_id")
            valid_ids = {m.id for m, _ in neighbors}
            if (
                action in {ConflictAction.UPDATE, ConflictAction.DUPLICATE}
                and target_id not in valid_ids
            ):
                return None
            return ResolutionDecision(
                action=action,
                target_memory_id=target_id,
                reason=str(data.get("reason", "LLM conflict adjudication.")),
                decided_by=f"llm:{resp.model}",
            )
        except Exception as exc:
            logger.warning("LLM conflict resolution failed (%s); falling back.", exc)
            return None

    def resolve_and_persist(
        self,
        user_id: str,
        candidate: CandidateMemory,
        *,
        ref_time: datetime | None = None,
    ) -> tuple[ResolutionDecision, MemoryActionRecord, MemoryRecord | None]:
        """Embed, classify conflict, and persist (or archive/reinforce) with audit logging."""
        now = ref_time or utc_now()
        embedding = self.embedder.embed_one(candidate.content)
        decision = self.resolve(user_id, candidate, embedding)

        expires_at = candidate.expires_at
        if candidate.memory_type == MemoryType.TEMPORARY and expires_at is None:
            days = candidate.ttl_days or self.default_ephemeral_ttl_days
            expires_at = now + timedelta(days=days)

        if decision.action == ConflictAction.DUPLICATE and decision.target_memory_id:
            confirmed = self.repo.confirm_memory(decision.target_memory_id, confirmed_at=now)
            self.repo.log_audit(
                AuditEvent(
                    user_id=user_id,
                    memory_id=decision.target_memory_id,
                    action="DUPLICATE",
                    actor="conflict_resolver",
                    reason=decision.reason,
                    details={"similarity": decision.similarity, "decided_by": decision.decided_by},
                )
            )
            return (
                decision,
                MemoryActionRecord(
                    action="DUPLICATE",
                    memory_id=decision.target_memory_id,
                    target_memory_id=decision.target_memory_id,
                    content=candidate.content,
                    reason=decision.reason,
                    similarity=decision.similarity,
                ),
                confirmed,
            )

        new_record = MemoryRecord(
            user_id=user_id,
            content=candidate.content,
            category=candidate.category,
            memory_type=candidate.memory_type,
            status=MemoryStatus.ACTIVE,
            importance_score=candidate.importance_score,
            confidence=candidate.confidence,
            slot_key=candidate.slot_key,
            preference_key=candidate.preference_key,
            preference_value=candidate.preference_value,
            entities=candidate.entities,
            metadata=candidate.metadata,
            source_turn_id=candidate.source_turn_id,
            embedding=embedding,
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
        )

        if decision.action == ConflictAction.UPDATE and decision.target_memory_id:
            persisted = self.repo.supersede_memory(
                decision.target_memory_id, new_record, archived_at=now
            )
            self.repo.log_audit(
                AuditEvent(
                    user_id=user_id,
                    memory_id=persisted.id,
                    action="UPDATE",
                    actor="conflict_resolver",
                    reason=decision.reason,
                    details={
                        "superseded_memory_id": decision.target_memory_id,
                        "similarity": decision.similarity,
                        "decided_by": decision.decided_by,
                    },
                )
            )
            return (
                decision,
                MemoryActionRecord(
                    action="UPDATE",
                    memory_id=persisted.id,
                    target_memory_id=decision.target_memory_id,
                    content=persisted.content,
                    reason=decision.reason,
                    similarity=decision.similarity,
                ),
                persisted,
            )

        persisted = self.repo.create_memory(new_record)
        self.repo.log_audit(
            AuditEvent(
                user_id=user_id,
                memory_id=persisted.id,
                action="ADD",
                actor="conflict_resolver",
                reason=decision.reason,
                details={"similarity": decision.similarity, "decided_by": decision.decided_by},
            )
        )
        return (
            decision,
            MemoryActionRecord(
                action="ADD",
                memory_id=persisted.id,
                content=persisted.content,
                reason=decision.reason,
                similarity=decision.similarity,
            ),
            persisted,
        )
