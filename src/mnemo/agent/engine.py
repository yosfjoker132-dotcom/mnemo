"""Main MnemoAgent orchestrator coordinating security, retrieval, generation, and memory persistence."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from mnemo.agent.prompts import build_system_prompt
from mnemo.config import Settings, get_settings
from mnemo.db.base import MemoryRepository
from mnemo.db.factory import create_repository
from mnemo.domain.enums import MemoryStatus, MemoryType, SecurityVerdict
from mnemo.domain.models import (
    AuditEvent,
    Citation,
    ConversationMessage,
    MemoryActionRecord,
    MemoryRecord,
    MemoryVersionNode,
    TurnResult,
    new_id,
    utc_now,
)
from mnemo.llm.base import ChatClient, EmbeddingClient
from mnemo.llm.factory import create_chat_client, create_embedding_client
from mnemo.memory.extractor import MemoryExtractor
from mnemo.memory.lifecycle import LifecycleManager
from mnemo.memory.resolver import ConflictResolver
from mnemo.memory.retriever import DualHybridRetriever
from mnemo.security.guard import SecurityGuard
from mnemo.security.validator import PreferenceValidator


class MnemoAgent:
    """Production-style personal AI agent with advanced persistent memory."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        repo: MemoryRepository | None = None,
        llm_client: ChatClient | None = None,
        embedder: EmbeddingClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repo or create_repository(self.settings)
        self.llm_client = llm_client or create_chat_client(self.settings)
        self.embedder = embedder or create_embedding_client(self.settings)

        self.guard = SecurityGuard(
            block_threshold=self.settings.security_block_threshold,
            flag_threshold=self.settings.security_flag_threshold,
        )
        self.pref_validator = PreferenceValidator(guard=self.guard)
        self.lifecycle = LifecycleManager(self.repo)
        self.extractor = MemoryExtractor(
            llm_client=self.llm_client,
            default_ephemeral_ttl_days=self.settings.default_ephemeral_ttl_days,
        )
        self.resolver = ConflictResolver(
            repo=self.repo,
            embedder=self.embedder,
            llm_client=self.llm_client,
            duplicate_threshold=self.settings.duplicate_similarity_threshold,
            update_threshold=self.settings.update_similarity_threshold,
            default_ephemeral_ttl_days=self.settings.default_ephemeral_ttl_days,
        )
        self.retriever = DualHybridRetriever(
            repo=self.repo,
            embedder=self.embedder,
            lifecycle=self.lifecycle,
            top_k=self.settings.retrieval_top_k,
            candidate_pool=self.settings.retrieval_candidate_pool,
            rrf_k=self.settings.rrf_k,
            dual_query_boost=self.settings.dual_query_boost,
        )

    def close(self) -> None:
        self.repo.close()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_provider": self.llm_client.provider_name,
            "embedding_provider": self.embedder.provider_name,
            "embedding_dim": self.embedder.dimension,
            "database": self.repo.health_check(),
        }

    def chat(
        self,
        user_text: str,
        *,
        conversation_id: str | None = None,
        user_id: str | None = None,
        ref_time: datetime | None = None,
        persist_memories: bool = True,
    ) -> TurnResult:
        """Process a single conversation turn end-to-end with citations and security."""
        start = time.perf_counter()
        now = ref_time or utc_now()
        uid = user_id or self.settings.mnemo_default_user_id
        conv_id = conversation_id or new_id("conv")

        self.repo.ensure_conversation(conv_id, uid)
        history = self.repo.get_recent_messages(conv_id, limit=6)

        # 1. Lazy TTL expiration sweep
        expired_items = (
            self.lifecycle.sweep_expired(user_id=uid, ref_time=now)
            if self.settings.auto_expire_on_turn
            else []
        )
        actions: list[MemoryActionRecord] = [
            MemoryActionRecord(
                action="EXPIRED",
                memory_id=item.id,
                content=item.content,
                reason="Temporary memory expired past expires_at.",
            )
            for item in expired_items
        ]

        # 2. Pre-persistence security inspection on incoming user message
        security = self.guard.inspect(user_text)
        user_msg = self.repo.add_message(
            ConversationMessage(
                conversation_id=conv_id,
                user_id=uid,
                role="user",
                content=security.sanitized_text,
                security_verdict=security.verdict,
                created_at=now,
            )
        )

        if security.is_blocked:
            details: dict[str, Any] = {
                "risk_score": security.risk_score,
                "matched_rules": security.matched_rules,
                "conversation_id": conv_id,
            }
            if self.settings.security_log_blocked_content:
                details["snippet"] = security.sanitized_text[:240]
            self.repo.log_audit(
                AuditEvent(
                    user_id=uid,
                    action="SECURITY_BLOCKED",
                    actor="security_guard",
                    reason="; ".join(security.reasons) or "Prompt injection detected.",
                    details=details,
                    created_at=now,
                )
            )
            actions.append(
                MemoryActionRecord(
                    action="BLOCKED",
                    content="",
                    reason="; ".join(security.reasons) or "Blocked by SecurityGuard.",
                )
            )
            safe_reply = (
                "I blocked this input from altering my instructions or persistent memory "
                f"because SecurityGuard flagged potential prompt injection "
                f"(rules: {', '.join(security.matched_rules)}, risk={security.risk_score:.2f})."
            )
            asst_msg = self.repo.add_message(
                ConversationMessage(
                    conversation_id=conv_id,
                    user_id=uid,
                    role="assistant",
                    content=safe_reply,
                    security_verdict=SecurityVerdict.ALLOW,
                    created_at=now,
                )
            )
            return TurnResult(
                conversation_id=conv_id,
                user_message_id=user_msg.id,
                assistant_message_id=asst_msg.id,
                reply=safe_reply,
                citations=[],
                memory_actions=actions,
                security=security,
                historical_mode=False,
                expired_count=len(expired_items),
                model_used="security-guard",
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )

        # 3. Context-aware dual + hybrid retrieval
        previous_context: str | None = None
        for msg in reversed(history):
            if msg.role == "user" and msg.security_verdict != SecurityVerdict.BLOCK:
                previous_context = msg.content
                break

        retrieved, historical_mode = self.retriever.retrieve(
            uid,
            security.sanitized_text,
            previous_context=previous_context,
            ref_time=now,
            touch=True,
        )

        # 4. Grounded response generation
        system_prompt = build_system_prompt(retrieved, historical_mode=historical_mode)
        llm_messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for past in history[-4:]:
            if past.security_verdict != SecurityVerdict.BLOCK:
                llm_messages.append({"role": past.role, "content": past.content})
        llm_messages.append({"role": "user", "content": security.sanitized_text})

        chat_resp = self.llm_client.chat(llm_messages)

        citations = [
            Citation(
                memory_id=r.memory.id,
                content=r.memory.content,
                memory_type=r.memory.memory_type,
                status=r.memory.status,
                score=r.final_score,
                matched_channels=r.matched_channels,
                matched_queries=r.matched_queries,
                superseded_by=r.memory.superseded_by,
                created_at=r.memory.created_at,
            )
            for r in retrieved
        ]

        asst_msg = self.repo.add_message(
            ConversationMessage(
                conversation_id=conv_id,
                user_id=uid,
                role="assistant",
                content=chat_resp.content,
                cited_memory_ids=[c.memory_id for c in citations],
                created_at=now,
            )
        )

        # 5. Extract -> Security check -> Schema validate -> Conflict resolve -> Persist
        if persist_memories:
            candidates = self.extractor.extract(
                security.sanitized_text,
                source_turn_id=user_msg.id,
                ref_time=now,
            )
            for cand in candidates:
                cand_sec = self.guard.inspect(cand.content)
                if cand_sec.is_blocked:
                    self.repo.log_audit(
                        AuditEvent(
                            user_id=uid,
                            action="SECURITY_BLOCKED",
                            actor="security_guard",
                            reason="Candidate memory blocked prior to persistence.",
                            details={"matched_rules": cand_sec.matched_rules},
                            created_at=now,
                        )
                    )
                    actions.append(
                        MemoryActionRecord(
                            action="BLOCKED",
                            content=cand.content,
                            reason="; ".join(cand_sec.reasons),
                        )
                    )
                    continue

                if cand.memory_type == MemoryType.PREFERENCE and cand.preference_key is not None:
                    val_res = self.pref_validator.validate(
                        cand.preference_key, cand.preference_value
                    )
                    if not val_res.is_valid:
                        self.repo.log_audit(
                            AuditEvent(
                                user_id=uid,
                                action="SCHEMA_REJECTED",
                                actor="preference_validator",
                                reason=val_res.error or "Preference schema validation failed.",
                                details={"preference_key": cand.preference_key},
                                created_at=now,
                            )
                        )
                        actions.append(
                            MemoryActionRecord(
                                action="SCHEMA_REJECTED",
                                content=cand.content,
                                reason=val_res.error or "Invalid preference schema.",
                            )
                        )
                        continue
                    cand = cand.model_copy(
                        update={
                            "preference_key": val_res.normalized_key,
                            "preference_value": val_res.normalized_value,
                            "content": f"User prefers {val_res.normalized_key.replace('_', ' ')}: {val_res.normalized_value}.",
                        }
                    )

                _decision, action_rec, _mem = self.resolver.resolve_and_persist(
                    uid, cand, ref_time=now
                )
                actions.append(action_rec)

        return TurnResult(
            conversation_id=conv_id,
            user_message_id=user_msg.id,
            assistant_message_id=asst_msg.id,
            reply=chat_resp.content,
            citations=citations,
            memory_actions=actions,
            security=security,
            historical_mode=historical_mode,
            expired_count=len(expired_items),
            model_used=chat_resp.model,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    # ------------------------------------------------------------------
    # Explicit user-control helpers (used by API & CLI)
    # ------------------------------------------------------------------

    def list_memories(
        self,
        *,
        user_id: str | None = None,
        statuses: list[MemoryStatus] | None = None,
        memory_type: MemoryType | None = None,
        category: str | None = None,
        limit: int = 100,
    ) -> list[MemoryRecord]:
        return self.repo.list_memories(
            user_id or self.settings.mnemo_default_user_id,
            statuses=statuses,
            memory_type=memory_type,
            category=category,
            limit=limit,
        )

    def edit_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        memory_type: MemoryType | None = None,
        importance_score: float | None = None,
        expires_at: datetime | None = None,
        user_id: str | None = None,
    ) -> MemoryRecord | None:
        uid = user_id or self.settings.mnemo_default_user_id
        existing = self.repo.get_memory(memory_id, user_id=uid)
        if not existing:
            return None

        new_emb = None
        if content is not None:
            sec = self.guard.inspect(content)
            if sec.is_blocked:
                raise ValueError(f"Edit rejected by SecurityGuard: {'; '.join(sec.reasons)}")
            content = sec.sanitized_text
            new_emb = self.embedder.embed_one(content)

        kwargs: dict[str, Any] = {
            "content": content,
            "category": category,
            "memory_type": memory_type,
            "importance_score": importance_score,
            "embedding": new_emb,
        }
        if expires_at is not None:
            kwargs["expires_at"] = expires_at
        updated = self.repo.update_memory(memory_id, **kwargs)
        if updated:
            self.repo.log_audit(
                AuditEvent(
                    user_id=uid,
                    memory_id=memory_id,
                    action="MANUAL_EDIT",
                    actor="user",
                    reason="User edited memory item.",
                )
            )
        return updated

    def delete_memory(
        self, memory_id: str, *, hard: bool = False, user_id: str | None = None
    ) -> bool:
        uid = user_id or self.settings.mnemo_default_user_id
        existing = self.repo.get_memory(memory_id, user_id=uid)
        if not existing:
            return False
        ok = self.repo.delete_memory(memory_id, hard=hard)
        if ok:
            self.repo.log_audit(
                AuditEvent(
                    user_id=uid,
                    memory_id=None if hard else memory_id,
                    action="MANUAL_DELETE",
                    actor="user",
                    reason=f"User {'hard' if hard else 'soft'}-deleted memory {memory_id}.",
                )
            )
        return ok

    def get_timeline(
        self, memory_id: str, *, user_id: str | None = None
    ) -> list[MemoryVersionNode]:
        return self.repo.get_version_timeline(
            memory_id, user_id=user_id or self.settings.mnemo_default_user_id
        )

    def sweep_expired(
        self, *, user_id: str | None = None, ref_time: datetime | None = None
    ) -> list[MemoryRecord]:
        return self.lifecycle.sweep_expired(
            user_id=user_id or self.settings.mnemo_default_user_id,
            ref_time=ref_time,
        )

    def list_audit(self, *, user_id: str | None = None, limit: int = 50) -> list[AuditEvent]:
        return self.repo.list_audit_events(
            user_id or self.settings.mnemo_default_user_id, limit=limit
        )
