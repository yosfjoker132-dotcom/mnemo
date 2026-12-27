"""Production PostgreSQL + pgvector + tsvector GIN repository backend.

Uses psycopg v3 connection pooling and pgvector cosine distance (`<=>`) alongside
PostgreSQL full-text search (`search_vector @@ to_tsquery(...)` with `ts_rank_cd`)
and optional exact-substring boosting for technical IDs/codes.
"""

from __future__ import annotations

import contextlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mnemo.db.base import (
    _UNSET,
    MemoryRepository,
    extract_search_tokens,
    parse_iso_dt,
)
from mnemo.domain.enums import MemoryStatus, MemoryType, SecurityVerdict
from mnemo.domain.models import (
    AuditEvent,
    ConversationMessage,
    MemoryRecord,
    MemoryVersionNode,
    utc_now,
)

_SAFE_LEXEME_RE = re.compile(r"[^a-zA-Z0-9]+")


def build_pg_tsquery_string(query_text: str) -> str:
    """Build a safe OR-joined PostgreSQL tsquery string from raw user input."""
    tokens = extract_search_tokens(query_text)
    parts: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        for piece in _SAFE_LEXEME_RE.split(tok.lower()):
            if len(piece) >= 2 and piece not in seen:
                seen.add(piece)
                parts.append(piece)
    return " | ".join(parts[:20])


def normalize_pg_dsn(database_url: str) -> str:
    """Convert SQLAlchemy-style URLs (postgresql+psycopg://) to psycopg DSN."""
    if database_url.startswith("postgresql+psycopg://"):
        return "postgresql://" + database_url[len("postgresql+psycopg://") :]
    if database_url.startswith("postgres://"):
        return "postgresql://" + database_url[len("postgres://") :]
    return database_url


class PostgresPgVectorRepository(MemoryRepository):
    """PostgreSQL 16+ repository powered by pgvector HNSW and tsvector GIN."""

    def __init__(self, database_url: str, embedding_dim: int = 384) -> None:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise ImportError(
                "PostgreSQL backend requires optional dependencies. "
                "Install with: pip install -e '.[postgres]'"
            ) from exc

        self._psycopg = psycopg
        self._register_vector = register_vector
        self._dict_row = dict_row
        self.dsn = normalize_pg_dsn(database_url)
        self.embedding_dim = embedding_dim

        def _configure(conn: Any) -> None:
            conn.row_factory = dict_row
            with contextlib.suppress(Exception):
                # Extension may not exist yet before initialize() runs migrations.
                register_vector(conn)

        self._pool = ConnectionPool(
            conninfo=self.dsn,
            min_size=1,
            max_size=10,
            configure=_configure,
            open=True,
        )

    def initialize(self) -> None:
        migration_path = Path(__file__).resolve().parents[3] / "migrations" / "001_init.sql"
        if migration_path.exists():
            sql = migration_path.read_text(encoding="utf-8")
            if self.embedding_dim != 384:
                sql = sql.replace("vector(384)", f"vector({self.embedding_dim})")
            with self._pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                conn.commit()
                self._register_vector(conn)

    def close(self) -> None:
        self._pool.close()

    def health_check(self) -> dict[str, Any]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS total FROM memories WHERE status = 'active'")
            row = cur.fetchone()
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ext = cur.fetchone()
        return {
            "backend": "postgres+pgvector",
            "pgvector_version": ext["extversion"] if ext else None,
            "status": "ok",
            "active_memories": int(row["total"]) if row else 0,
        }

    def _row_to_memory(self, row: dict[str, Any]) -> MemoryRecord:
        emb = row.get("embedding")
        if emb is not None and not isinstance(emb, list):
            if hasattr(emb, "to_list"):
                emb = [float(x) for x in emb.to_list()]
            elif hasattr(emb, "tolist"):
                emb = [float(x) for x in emb.tolist()]
            elif isinstance(emb, str):
                emb = [float(x) for x in json.loads(emb)]
            else:
                emb = [float(x) for x in emb]
        entities = row.get("entities") or []
        metadata = row.get("metadata") or {}
        if isinstance(entities, str):
            entities = json.loads(entities)
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        return MemoryRecord(
            id=row["id"],
            user_id=row["user_id"],
            content=row["content"],
            category=row["category"],
            memory_type=MemoryType(row["memory_type"]),
            status=MemoryStatus(row["status"]),
            importance_score=float(row["importance_score"]),
            confidence=float(row["confidence"]),
            slot_key=row["slot_key"],
            preference_key=row["preference_key"],
            preference_value=row["preference_value"],
            entities=entities,
            metadata=metadata,
            source_turn_id=row["source_turn_id"],
            source_role=row["source_role"],
            supersedes_id=row["supersedes_id"],
            superseded_by=row["superseded_by"],
            embedding=emb,
            access_count=int(row["access_count"] or 0),
            last_accessed_at=parse_iso_dt(row["last_accessed_at"]),
            last_confirmed_at=parse_iso_dt(row["last_confirmed_at"]),
            created_at=parse_iso_dt(row["created_at"]) or utc_now(),
            updated_at=parse_iso_dt(row["updated_at"]) or utc_now(),
            expires_at=parse_iso_dt(row["expires_at"]),
            archived_at=parse_iso_dt(row["archived_at"]),
        )

    def ensure_conversation(
        self, conversation_id: str, user_id: str, title: str | None = None
    ) -> None:
        now = utc_now()
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET updated_at = EXCLUDED.updated_at
                """,
                (conversation_id, user_id, title, now, now),
            )
            conn.commit()

    def add_message(self, message: ConversationMessage) -> ConversationMessage:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversations (id, user_id, created_at, updated_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET updated_at = EXCLUDED.updated_at
                """,
                (message.conversation_id, message.user_id, utc_now(), utc_now()),
            )
            cur.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, user_id, role, content,
                    cited_memory_ids, security_verdict, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                """,
                (
                    message.id,
                    message.conversation_id,
                    message.user_id,
                    message.role,
                    message.content,
                    json.dumps(message.cited_memory_ids),
                    message.security_verdict.value,
                    message.created_at,
                ),
            )
            conn.commit()
        return message

    def get_recent_messages(
        self, conversation_id: str, limit: int = 10
    ) -> list[ConversationMessage]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = %s
                ORDER BY created_at DESC, id DESC
                LIMIT %s
                """,
                (conversation_id, limit),
            )
            rows = cur.fetchall()
        messages = []
        for r in reversed(rows):
            cited = r["cited_memory_ids"]
            if isinstance(cited, str):
                cited = json.loads(cited)
            messages.append(
                ConversationMessage(
                    id=r["id"],
                    conversation_id=r["conversation_id"],
                    user_id=r["user_id"],
                    role=r["role"],
                    content=r["content"],
                    cited_memory_ids=cited or [],
                    security_verdict=SecurityVerdict(r["security_verdict"]),
                    created_at=parse_iso_dt(r["created_at"]) or utc_now(),
                )
            )
        return messages

    def _insert_memory_cur(self, cur: Any, memory: MemoryRecord) -> None:
        cur.execute(
            """
            INSERT INTO memories (
                id, user_id, content, category, memory_type, status,
                importance_score, confidence, slot_key, preference_key,
                preference_value, entities, metadata, source_turn_id,
                source_role, supersedes_id, superseded_by, embedding,
                access_count, last_accessed_at, last_confirmed_at,
                created_at, updated_at, expires_at, archived_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s::jsonb, %s::jsonb, %s,
                %s, %s, %s, %s,
                %s, %s, %s,
                %s, %s, %s, %s
            )
            """,
            (
                memory.id,
                memory.user_id,
                memory.content,
                memory.category,
                memory.memory_type.value,
                memory.status.value,
                memory.importance_score,
                memory.confidence,
                memory.slot_key,
                memory.preference_key,
                memory.preference_value,
                json.dumps(memory.entities),
                json.dumps(memory.metadata),
                memory.source_turn_id,
                memory.source_role,
                memory.supersedes_id,
                memory.superseded_by,
                memory.embedding,
                memory.access_count,
                memory.last_accessed_at,
                memory.last_confirmed_at,
                memory.created_at,
                memory.updated_at,
                memory.expires_at,
                memory.archived_at,
            ),
        )

    def create_memory(self, memory: MemoryRecord) -> MemoryRecord:
        with self._pool.connection() as conn, conn.cursor() as cur:
            self._insert_memory_cur(cur, memory)
            conn.commit()
        return memory

    def get_memory(self, memory_id: str, user_id: str | None = None) -> MemoryRecord | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            if user_id:
                cur.execute(
                    "SELECT * FROM memories WHERE id = %s AND user_id = %s",
                    (memory_id, user_id),
                )
            else:
                cur.execute("SELECT * FROM memories WHERE id = %s", (memory_id,))
            row = cur.fetchone()
        return self._row_to_memory(row) if row else None

    def list_memories(
        self,
        user_id: str,
        statuses: list[MemoryStatus] | None = None,
        memory_type: MemoryType | None = None,
        category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MemoryRecord]:
        clauses = ["user_id = %s"]
        params: list[Any] = [user_id]
        if statuses:
            clauses.append("status = ANY(%s)")
            params.append([s.value for s in statuses])
        if memory_type:
            clauses.append("memory_type = %s")
            params.append(memory_type.value)
        if category:
            clauses.append("category = %s")
            params.append(category)
        params.extend([limit, offset])
        sql = (
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} "
            "ORDER BY updated_at DESC LIMIT %s OFFSET %s"
        )
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._row_to_memory(r) for r in rows]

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
        existing = self.get_memory(memory_id)
        if not existing:
            return None
        updated = existing.model_copy(
            update={
                "content": content if content is not None else existing.content,
                "category": category if category is not None else existing.category,
                "memory_type": memory_type if memory_type is not None else existing.memory_type,
                "importance_score": (
                    importance_score if importance_score is not None else existing.importance_score
                ),
                "expires_at": existing.expires_at if expires_at is _UNSET else expires_at,
                "embedding": embedding if embedding is not None else existing.embedding,
                "status": status if status is not None else existing.status,
                "metadata": metadata if metadata is not None else existing.metadata,
                "archived_at": existing.archived_at if archived_at is _UNSET else archived_at,
                "updated_at": utc_now(),
            }
        )
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE memories SET
                    content = %s, category = %s, memory_type = %s, importance_score = %s,
                    expires_at = %s, embedding = %s, status = %s, metadata = %s::jsonb,
                    archived_at = %s, updated_at = %s
                WHERE id = %s
                """,
                (
                    updated.content,
                    updated.category,
                    updated.memory_type.value,
                    updated.importance_score,
                    updated.expires_at,
                    updated.embedding,
                    updated.status.value,
                    json.dumps(updated.metadata),
                    updated.archived_at,
                    updated.updated_at,
                    memory_id,
                ),
            )
            conn.commit()
        return updated

    def supersede_memory(
        self,
        old_memory_id: str,
        new_memory: MemoryRecord,
        archived_at: datetime | None = None,
    ) -> MemoryRecord:
        now = archived_at or utc_now()
        linked_new = new_memory.model_copy(
            update={"supersedes_id": old_memory_id, "updated_at": now}
        )
        with self._pool.connection() as conn, conn.cursor() as cur:
            self._insert_memory_cur(cur, linked_new)
            cur.execute(
                """
                UPDATE memories
                SET status = %s, superseded_by = %s, archived_at = %s, updated_at = %s
                WHERE id = %s
                """,
                (MemoryStatus.SUPERSEDED.value, linked_new.id, now, now, old_memory_id),
            )
            conn.commit()
        return linked_new

    def delete_memory(self, memory_id: str, hard: bool = False) -> bool:
        with self._pool.connection() as conn, conn.cursor() as cur:
            if hard:
                cur.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
            else:
                now = utc_now()
                cur.execute(
                    """
                    UPDATE memories
                    SET status = %s, archived_at = %s, updated_at = %s
                    WHERE id = %s
                    """,
                    (MemoryStatus.DELETED.value, now, now, memory_id),
                )
            affected = cur.rowcount
            conn.commit()
        return affected > 0

    def touch_memories(self, memory_ids: list[str], accessed_at: datetime | None = None) -> None:
        if not memory_ids:
            return
        ts = accessed_at or utc_now()
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE memories
                SET access_count = access_count + 1, last_accessed_at = %s
                WHERE id = ANY(%s)
                """,
                (ts, memory_ids),
            )
            conn.commit()

    def confirm_memory(
        self,
        memory_id: str,
        confirmed_at: datetime | None = None,
        confidence_boost: float = 0.03,
    ) -> MemoryRecord | None:
        ts = confirmed_at or utc_now()
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE memories
                SET last_confirmed_at = %s,
                    confidence = LEAST(1.0, confidence + %s),
                    updated_at = %s
                WHERE id = %s
                RETURNING *
                """,
                (ts, confidence_boost, ts, memory_id),
            )
            row = cur.fetchone()
            conn.commit()
        return self._row_to_memory(row) if row else None

    def expire_due_memories(
        self, user_id: str | None = None, ref_time: datetime | None = None
    ) -> list[MemoryRecord]:
        now = ref_time or utc_now()
        now_aware = now if now.tzinfo else now.replace(tzinfo=UTC)
        with self._pool.connection() as conn, conn.cursor() as cur:
            if user_id:
                cur.execute(
                    """
                    UPDATE memories
                    SET status = %s, archived_at = %s, updated_at = %s
                    WHERE user_id = %s AND status = 'active'
                      AND expires_at IS NOT NULL AND expires_at <= %s
                    RETURNING *
                    """,
                    (MemoryStatus.EXPIRED.value, now_aware, now_aware, user_id, now_aware),
                )
            else:
                cur.execute(
                    """
                    UPDATE memories
                    SET status = %s, archived_at = %s, updated_at = %s
                    WHERE status = 'active'
                      AND expires_at IS NOT NULL AND expires_at <= %s
                    RETURNING *
                    """,
                    (MemoryStatus.EXPIRED.value, now_aware, now_aware, now_aware),
                )
            rows = cur.fetchall()
            conn.commit()
        return [self._row_to_memory(r) for r in rows]

    def find_by_slot_key(
        self,
        user_id: str,
        slot_key: str,
        statuses: list[MemoryStatus] | None = None,
    ) -> list[MemoryRecord]:
        active_statuses = [s.value for s in (statuses or [MemoryStatus.ACTIVE])]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM memories
                WHERE user_id = %s AND slot_key = %s AND status = ANY(%s)
                ORDER BY updated_at DESC
                """,
                (user_id, slot_key, active_statuses),
            )
            rows = cur.fetchall()
        return [self._row_to_memory(r) for r in rows]

    def find_by_preference_key(
        self,
        user_id: str,
        preference_key: str,
        statuses: list[MemoryStatus] | None = None,
    ) -> list[MemoryRecord]:
        active_statuses = [s.value for s in (statuses or [MemoryStatus.ACTIVE])]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM memories
                WHERE user_id = %s AND preference_key = %s AND status = ANY(%s)
                ORDER BY updated_at DESC
                """,
                (user_id, preference_key, active_statuses),
            )
            rows = cur.fetchall()
        return [self._row_to_memory(r) for r in rows]

    def vector_search(
        self,
        user_id: str,
        query_embedding: list[float],
        statuses: list[MemoryStatus] | None = None,
        limit: int = 20,
    ) -> list[tuple[MemoryRecord, float]]:
        target_statuses = [s.value for s in (statuses or [MemoryStatus.ACTIVE])]
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT *, 1.0 - (embedding <=> %s::vector) AS cosine_sim
                FROM memories
                WHERE user_id = %s
                  AND status = ANY(%s)
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (query_embedding, user_id, target_statuses, query_embedding, limit),
            )
            rows = cur.fetchall()
        return [(self._row_to_memory(r), float(r["cosine_sim"])) for r in rows]

    def fts_search(
        self,
        user_id: str,
        query_text: str,
        statuses: list[MemoryStatus] | None = None,
        limit: int = 20,
    ) -> list[tuple[MemoryRecord, float]]:
        tsquery = build_pg_tsquery_string(query_text)
        tokens = extract_search_tokens(query_text)
        if not tsquery and not tokens:
            return []
        target_statuses = [s.value for s in (statuses or [MemoryStatus.ACTIVE])]
        id_patterns = [f"%{t}%" for t in tokens if any(ch in t for ch in "-_0123456789")]

        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT *,
                       ts_rank_cd(search_vector, to_tsquery('english', %s)) AS fts_rank,
                       CASE WHEN %s::text[] <> '{}'::text[]
                                 AND content ILIKE ANY(%s::text[])
                            THEN 0.5 ELSE 0.0 END AS exact_id_boost
                FROM memories
                WHERE user_id = %s
                  AND status = ANY(%s)
                  AND (
                      search_vector @@ to_tsquery('english', %s)
                      OR (%s::text[] <> '{}'::text[] AND content ILIKE ANY(%s::text[]))
                  )
                ORDER BY (ts_rank_cd(search_vector, to_tsquery('english', %s)) +
                          CASE WHEN %s::text[] <> '{}'::text[]
                                    AND content ILIKE ANY(%s::text[])
                               THEN 0.5 ELSE 0.0 END) DESC
                LIMIT %s
                """,
                (
                    tsquery,
                    id_patterns,
                    id_patterns,
                    user_id,
                    target_statuses,
                    tsquery,
                    id_patterns,
                    id_patterns,
                    tsquery,
                    id_patterns,
                    id_patterns,
                    limit,
                ),
            )
            rows = cur.fetchall()
        return [
            (self._row_to_memory(r), float(r["fts_rank"]) + float(r["exact_id_boost"]))
            for r in rows
        ]

    def get_version_timeline(
        self, memory_id: str, user_id: str | None = None
    ) -> list[MemoryVersionNode]:
        target = self.get_memory(memory_id, user_id=user_id)
        if not target:
            return []
        return self._build_timeline_from_node(target, user_id=user_id)

    def log_audit(self, event: AuditEvent) -> AuditEvent:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memory_audit_log (
                    id, user_id, memory_id, action, actor, reason, details, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                """,
                (
                    event.id,
                    event.user_id,
                    event.memory_id,
                    event.action,
                    event.actor,
                    event.reason,
                    json.dumps(event.details),
                    event.created_at,
                ),
            )
            conn.commit()
        return event

    def list_audit_events(self, user_id: str, limit: int = 100) -> list[AuditEvent]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT * FROM memory_audit_log
                WHERE user_id = %s
                ORDER BY created_at DESC, id DESC
                LIMIT %s
                """,
                (user_id, limit),
            )
            rows = cur.fetchall()
        out = []
        for r in rows:
            details = r["details"]
            if isinstance(details, str):
                details = json.loads(details)
            out.append(
                AuditEvent(
                    id=r["id"],
                    user_id=r["user_id"],
                    memory_id=r["memory_id"],
                    action=r["action"],
                    actor=r["actor"],
                    reason=r["reason"],
                    details=details or {},
                    created_at=parse_iso_dt(r["created_at"]) or utc_now(),
                )
            )
        return out
