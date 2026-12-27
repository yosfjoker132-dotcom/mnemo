"""FastAPI application exposing Mnemo chat, memory CRUD, timeline, search, audit, and security APIs."""

from __future__ import annotations
import time

from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from mnemo import __version__
from mnemo.agent.engine import MnemoAgent
from mnemo.api.schemas import (
    ChatRequest,
    ExpireResponse,
    MemoryCreateRequest,
    MemoryResponse,
    MemoryUpdateRequest,
    SearchHitResponse,
    SearchResponse,
    SecurityScanRequest,
    TimelineResponse,
)
from mnemo.config import Settings, get_settings
from mnemo.domain.enums import MemoryStatus, MemoryType
from mnemo.domain.models import AuditEvent, CandidateMemory, SecurityResult, TurnResult


def _find_web_index() -> Path | None:
    """Locate web/index.html reliably across local dev, Docker, and editable installs."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "web" / "index.html"
        if candidate.is_file():
            return candidate
    cwd_candidate = Path.cwd() / "web" / "index.html"
    if cwd_candidate.is_file():
        return cwd_candidate
    return None


def _resolve_cors_origins(cfg: Settings) -> list[str]:
    """Resolve allowed CORS origins from settings, defaulting to '*' for smooth initial setup."""
    raw = getattr(cfg, "cors_allow_origins", None)
    if isinstance(raw, (list, tuple)):
        cleaned = [str(item).strip() for item in raw if str(item).strip()]
        if cleaned:
            return cleaned
    elif isinstance(raw, str) and raw.strip():
        cleaned = [part.strip() for part in raw.split(",") if part.strip()]
        if cleaned:
            return cleaned
    return ["*"]


class _SimpleRateLimiter:
    """In-memory sliding-window rate limiter per client IP and scope.

    Note: State is local to each worker process; for multi-worker deployments
    requiring a shared counter across instances, use a centralized store such as Redis.
    """

    def __init__(self, max_requests: int = 40, window_seconds: int = 60) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        bucket = self._hits[key]
        while bucket and (now - bucket[0]) > self.window_seconds:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])))
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please wait a moment and try again.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


def get_agent(request: Request) -> MnemoAgent:
    return request.app.state.agent


def create_app(
    *,
    settings: Settings | None = None,
    agent: MnemoAgent | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    owns_agent = agent is None

    max_req = getattr(cfg, "rate_limit_max_requests", 40)
    window_sec = getattr(cfg, "rate_limit_window_seconds", 60)
    rate_limiter = _SimpleRateLimiter(max_requests=max_req, window_seconds=window_sec)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if owns_agent:
            app.state.agent = MnemoAgent(settings=cfg)
        else:
            app.state.agent = agent
        try:
            yield
        finally:
            if owns_agent and app.state.agent is not None:
                app.state.agent.close()

    app = FastAPI(
        title="Mnemo Personal AI Agent API",
        version=__version__,
        description=(
            "Cloud-first Personal AI Agent with versioned conflict resolution, "
            "memory decay/TTL, dual+hybrid retrieval, and pre-persistence security guardrails."
        ),
        lifespan=lifespan,
    )
    if not owns_agent:
        app.state.agent = agent

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(cfg),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    def serve_web_ui() -> Any:
        index_path = _find_web_index()
        if index_path is not None:
            return FileResponse(index_path, media_type="text/html; charset=utf-8")
        return HTMLResponse(
            content=(
                "<h3>Mnemo API is running.</h3>"
                "<p>Place <code>web/index.html</code> in the repository root to view the UI.</p>"
            ),
            status_code=200,
        )

    @app.get("/health", tags=["system"])
    def health(mnemo: MnemoAgent = Depends(get_agent)) -> dict[str, Any]:
        return mnemo.health()

    @app.post("/chat", response_model=TurnResult, tags=["chat"])
    def chat(
        body: ChatRequest,
        request: Request,
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> TurnResult:
        client_ip = request.client.host if request.client else "unknown"
        rate_limiter.check(f"chat:{client_ip}")
        return mnemo.chat(
            body.message,
            conversation_id=body.conversation_id,
            user_id=body.user_id,
            persist_memories=body.persist_memories,
        )

    @app.get("/memories", response_model=list[MemoryResponse], tags=["memories"])
    def list_memories(
        status: str | None = Query(
            default=None,
            description="Comma-separated statuses: active,superseded,expired,deleted",
        ),
        memory_type: MemoryType | None = Query(default=None),
        category: str | None = Query(default=None),
        user_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> list[MemoryResponse]:
        parsed_statuses: list[MemoryStatus] | None = None
        if status:
            try:
                parsed_statuses = [
                    MemoryStatus(s.strip().lower()) for s in status.split(",") if s.strip()
                ]
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid status filter: {exc}"
                ) from exc
        items = mnemo.list_memories(
            user_id=user_id,
            statuses=parsed_statuses,
            memory_type=memory_type,
            category=category,
            limit=limit,
        )
        return [MemoryResponse.from_record(m) for m in items]

    @app.post("/memories", tags=["memories"])
    def create_memory(
        body: MemoryCreateRequest,
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> dict[str, Any]:
        uid = body.user_id or mnemo.settings.mnemo_default_user_id
        sec = mnemo.guard.inspect(body.content)
        if sec.is_blocked:
            mnemo.repo.log_audit(
                AuditEvent(
                    user_id=uid,
                    action="SECURITY_BLOCKED",
                    actor="security_guard",
                    reason="; ".join(sec.reasons),
                    details={"matched_rules": sec.matched_rules, "endpoint": "POST /memories"},
                )
            )
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "security_blocked",
                    "reasons": sec.reasons,
                    "rules": sec.matched_rules,
                },
            )

        pref_key = body.preference_key
        pref_val = body.preference_value
        content = sec.sanitized_text
        if body.memory_type == MemoryType.PREFERENCE and pref_key is not None:
            val_res = mnemo.pref_validator.validate(pref_key, pref_val)
            if not val_res.is_valid:
                raise HTTPException(
                    status_code=422,
                    detail={"error": "schema_invalid", "message": val_res.error},
                )
            pref_key = val_res.normalized_key
            pref_val = val_res.normalized_value
            content = f"User prefers {pref_key.replace('_', ' ')}: {pref_val}."

        candidate = CandidateMemory(
            content=content,
            category=body.category,
            memory_type=body.memory_type,
            importance_score=body.importance_score,
            slot_key=body.slot_key or (f"pref:{pref_key}" if pref_key else None),
            preference_key=pref_key,
            preference_value=pref_val,
            ttl_days=body.ttl_days,
        )
        decision, action_rec, persisted = mnemo.resolver.resolve_and_persist(uid, candidate)
        return {
            "decision": decision.model_dump(mode="json"),
            "action": action_rec.model_dump(mode="json"),
            "memory": MemoryResponse.from_record(persisted).model_dump(mode="json")
            if persisted
            else None,
        }

    @app.get("/memories/search", response_model=SearchResponse, tags=["memories"])
    def search_memories(
        q: str = Query(..., min_length=1),
        prev: str | None = Query(default=None),
        top_k: int = Query(default=6, ge=1, le=50),
        include_superseded: bool | None = Query(default=None),
        include_expired: bool | None = Query(default=None),
        user_id: str | None = Query(default=None),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> SearchResponse:
        uid = user_id or mnemo.settings.mnemo_default_user_id
        hits, historical_mode = mnemo.retriever.retrieve(
            uid,
            q,
            previous_context=prev,
            top_k=top_k,
            include_superseded=include_superseded,
            include_expired=include_expired,
            touch=False,
        )
        return SearchResponse(
            query=q,
            previous_context=prev,
            historical_mode=historical_mode,
            results=[
                SearchHitResponse(
                    memory=MemoryResponse.from_record(h.memory),
                    vector_score=h.vector_score,
                    fts_score=h.fts_score,
                    rrf_score=h.rrf_score,
                    decay_factor=h.decay_factor,
                    final_score=h.final_score,
                    matched_queries=h.matched_queries,
                    matched_channels=h.matched_channels,
                    is_historical=h.is_historical,
                )
                for h in hits
            ],
        )

    @app.post("/memories/expire", response_model=ExpireResponse, tags=["memories"])
    def expire_memories(
        user_id: str | None = Query(default=None),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> ExpireResponse:
        expired = mnemo.sweep_expired(user_id=user_id)
        return ExpireResponse(
            expired_count=len(expired),
            expired_ids=[m.id for m in expired],
            details=[
                {"id": m.id, "content": m.content, "expires_at": m.expires_at} for m in expired
            ],
        )

    @app.get("/memories/archived", response_model=list[MemoryResponse], tags=["memories"])
    def list_archived_memories(
        user_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> list[MemoryResponse]:
        items = mnemo.list_memories(
            user_id=user_id,
            statuses=[MemoryStatus.SUPERSEDED, MemoryStatus.EXPIRED],
            limit=limit,
        )
        return [MemoryResponse.from_record(m) for m in items]

    @app.get("/memories/{memory_id}", response_model=MemoryResponse, tags=["memories"])
    def get_memory(
        memory_id: str,
        user_id: str | None = Query(default=None),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> MemoryResponse:
        uid = user_id or mnemo.settings.mnemo_default_user_id
        rec = mnemo.repo.get_memory(memory_id, user_id=uid)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        return MemoryResponse.from_record(rec)

    @app.get("/memories/{memory_id}/timeline", response_model=TimelineResponse, tags=["memories"])
    def get_timeline(
        memory_id: str,
        user_id: str | None = Query(default=None),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> TimelineResponse:
        versions = mnemo.get_timeline(memory_id, user_id=user_id)
        if not versions:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        return TimelineResponse(memory_id=memory_id, versions=versions)

    @app.patch("/memories/{memory_id}", response_model=MemoryResponse, tags=["memories"])
    def patch_memory(
        memory_id: str,
        body: MemoryUpdateRequest,
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> MemoryResponse:
        try:
            updated = mnemo.edit_memory(
                memory_id,
                content=body.content,
                category=body.category,
                memory_type=body.memory_type,
                importance_score=body.importance_score,
                expires_at=body.expires_at,
                user_id=body.user_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        return MemoryResponse.from_record(updated)

    @app.delete("/memories/{memory_id}", tags=["memories"])
    def delete_memory(
        memory_id: str,
        hard: bool = Query(default=False),
        user_id: str | None = Query(default=None),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> dict[str, Any]:
        ok = mnemo.delete_memory(memory_id, hard=hard, user_id=user_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        return {"deleted": True, "memory_id": memory_id, "hard": hard}

    @app.get("/audit", response_model=list[AuditEvent], tags=["audit"])
    def list_audit(
        user_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=200),
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> list[AuditEvent]:
        return mnemo.list_audit(user_id=user_id, limit=limit)

    @app.post("/security/scan", response_model=SecurityResult, tags=["security"])
    def security_scan(
        body: SecurityScanRequest,
        request: Request,
        mnemo: MnemoAgent = Depends(get_agent),
    ) -> SecurityResult:
        client_ip = request.client.host if request.client else "unknown"
        rate_limiter.check(f"scan:{client_ip}")
        return mnemo.guard.inspect(body.text)

    return app
