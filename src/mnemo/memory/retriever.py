"""Dual + Hybrid memory retrieval engine with RRF fusion and historical mode.

Combines:
1. Hybrid search: dense vector cosine similarity + lexical full-text search (FTS)
   fused with Reciprocal Rank Fusion (RRF) so exact IDs/names and paraphrases both rank.
2. Context-aware dual query:
   - Query A: current message alone
   - Query B: preceding turn context + current message (resolves coreferences)
   Merges, boosts dual hits, and re-ranks with type-aware decay & importance scores.
3. Historical intent detection: automatically surfaces SUPERSEDED (and optionally EXPIRED)
   timeline memories when users ask "before", "previously", "used to", etc.
"""

from __future__ import annotations

import re
from datetime import datetime

from mnemo.db.base import MemoryRepository
from mnemo.domain.enums import MemoryStatus
from mnemo.domain.models import MemoryRecord, RetrievedMemory, utc_now
from mnemo.llm.base import EmbeddingClient
from mnemo.memory.lifecycle import LifecycleManager

_HISTORICAL_RE = re.compile(
    r"\b(?:before|previously|previous|used\s+to|former(?:ly)?|old(?:er)?\s+|"
    r"earlier|history|timeline|prior|changed\s+from|where\s+did\s+i\s+work|"
    r"what\s+was\s+my|last\s+(?:company|employer|job|city|preference|deadline))\b",
    re.IGNORECASE,
)
_EXPIRED_INTENT_RE = re.compile(r"\b(?:expired|missed|past\s+deadline|archived)\b", re.IGNORECASE)


def detect_historical_intent(query: str) -> tuple[bool, bool]:
    """Return (include_superseded, include_expired) inferred from the query text."""
    include_expired = bool(_EXPIRED_INTENT_RE.search(query or ""))
    include_superseded = include_expired or bool(_HISTORICAL_RE.search(query or ""))
    return include_superseded, include_expired


class DualHybridRetriever:
    """Retrieves and re-ranks memories via dual-query + hybrid vector/FTS RRF."""

    def __init__(
        self,
        repo: MemoryRepository,
        embedder: EmbeddingClient,
        lifecycle: LifecycleManager,
        *,
        top_k: int = 6,
        candidate_pool: int = 20,
        rrf_k: int = 60,
        dual_query_boost: float = 1.15,
        vector_weight: float = 1.0,
        fts_weight: float = 1.15,
    ) -> None:
        self.repo = repo
        self.embedder = embedder
        self.lifecycle = lifecycle
        self.top_k = top_k
        self.candidate_pool = candidate_pool
        self.rrf_k = rrf_k
        self.dual_query_boost = dual_query_boost
        self.vector_weight = vector_weight
        self.fts_weight = fts_weight

    def _run_hybrid_single_query(
        self,
        user_id: str,
        query_text: str,
        statuses: list[MemoryStatus],
    ) -> dict[str, dict]:
        query_emb = self.embedder.embed_one(query_text)
        vec_hits = self.repo.vector_search(
            user_id, query_emb, statuses=statuses, limit=self.candidate_pool
        )
        fts_hits = self.repo.fts_search(
            user_id, query_text, statuses=statuses, limit=self.candidate_pool
        )

        # Keep vector hits only when positive similarity exists so orthogonal noise
        # does not clutter RRF ranks on tiny corpora.
        filtered_vec = [(m, s) for m, s in vec_hits if s > 0.05]

        fused: dict[str, dict] = {}
        for rank, (mem, sim) in enumerate(filtered_vec, start=1):
            entry = fused.setdefault(
                mem.id,
                {
                    "memory": mem,
                    "vector_score": 0.0,
                    "fts_score": 0.0,
                    "rrf": 0.0,
                    "channels": set(),
                },
            )
            entry["vector_score"] = max(entry["vector_score"], sim)
            entry["rrf"] += self.vector_weight / (self.rrf_k + rank)
            entry["channels"].add("vector")

        for rank, (mem, score) in enumerate(fts_hits, start=1):
            entry = fused.setdefault(
                mem.id,
                {
                    "memory": mem,
                    "vector_score": 0.0,
                    "fts_score": 0.0,
                    "rrf": 0.0,
                    "channels": set(),
                },
            )
            entry["fts_score"] = max(entry["fts_score"], score)
            entry["rrf"] += self.fts_weight / (self.rrf_k + rank)
            entry["channels"].add("fts")

        return fused

    def retrieve(
        self,
        user_id: str,
        current_query: str,
        *,
        previous_context: str | None = None,
        top_k: int | None = None,
        include_superseded: bool | None = None,
        include_expired: bool | None = None,
        ref_time: datetime | None = None,
        touch: bool = True,
    ) -> tuple[list[RetrievedMemory], bool]:
        """Run dual-query hybrid retrieval and return (ranked_results, historical_mode)."""
        now = ref_time or utc_now()
        limit = top_k or self.top_k

        auto_superseded, auto_expired = detect_historical_intent(current_query)
        use_superseded = auto_superseded if include_superseded is None else include_superseded
        use_expired = auto_expired if include_expired is None else include_expired
        historical_mode = use_superseded or use_expired

        statuses = [MemoryStatus.ACTIVE]
        if use_superseded:
            statuses.append(MemoryStatus.SUPERSEDED)
        if use_expired:
            statuses.append(MemoryStatus.EXPIRED)

        queries: list[tuple[str, str]] = [("current", current_query.strip())]
        if previous_context and previous_context.strip():
            combined = f"{previous_context.strip()} {current_query.strip()}"
            queries.append(("contextual", combined))

        merged: dict[str, dict] = {}
        for label, q_text in queries:
            if not q_text:
                continue
            hits = self._run_hybrid_single_query(user_id, q_text, statuses)
            for mem_id, data in hits.items():
                agg = merged.setdefault(
                    mem_id,
                    {
                        "memory": data["memory"],
                        "vector_score": 0.0,
                        "fts_score": 0.0,
                        "rrf_score": 0.0,
                        "matched_queries": set(),
                        "matched_channels": set(),
                    },
                )
                agg["vector_score"] = max(agg["vector_score"], data["vector_score"])
                agg["fts_score"] = max(agg["fts_score"], data["fts_score"])
                agg["rrf_score"] += data["rrf"]
                agg["matched_queries"].add(label)
                agg["matched_channels"].update(data["channels"])

        ranked: list[RetrievedMemory] = []
        for agg in merged.values():
            mem: MemoryRecord = agg["memory"]
            decay = self.lifecycle.compute_decay_factor(mem, ref_time=now)
            if decay <= 0.0 and mem.status == MemoryStatus.ACTIVE:
                continue
            imp_mult = self.lifecycle.importance_multiplier(mem)
            dual_mult = self.dual_query_boost if len(agg["matched_queries"]) > 1 else 1.0
            # Mild boost for exact hybrid agreement (both vector + FTS hit)
            hybrid_mult = 1.12 if len(agg["matched_channels"]) > 1 else 1.0
            # Direct current-query match gets slight tie-breaker preference
            current_bonus = 1.06 if "current" in agg["matched_queries"] else 1.0

            final_score = (
                agg["rrf_score"] * decay * imp_mult * dual_mult * hybrid_mult * current_bonus
            )
            ranked.append(
                RetrievedMemory(
                    memory=mem,
                    vector_score=round(agg["vector_score"], 4),
                    fts_score=round(agg["fts_score"], 4),
                    rrf_score=round(agg["rrf_score"], 5),
                    decay_factor=decay,
                    final_score=round(final_score, 5),
                    matched_queries=sorted(agg["matched_queries"]),
                    matched_channels=sorted(agg["matched_channels"]),
                    is_historical=mem.status != MemoryStatus.ACTIVE,
                )
            )

        ranked.sort(key=lambda item: item.final_score, reverse=True)

        # In historical mode, guarantee top superseded item isn't crowded out by active facts.
        if historical_mode and ranked:
            top = ranked[:limit]
            if not any(item.is_historical for item in top):
                archived = [item for item in ranked[limit:] if item.is_historical]
                if archived and top:
                    top = [*top[: max(1, limit - 1)], archived[0]]
            ranked = top
        else:
            ranked = ranked[:limit]

        if touch and ranked:
            active_ids = [r.memory.id for r in ranked if r.memory.status == MemoryStatus.ACTIVE]
            self.repo.touch_memories(active_ids, accessed_at=now)

        return ranked, historical_mode
