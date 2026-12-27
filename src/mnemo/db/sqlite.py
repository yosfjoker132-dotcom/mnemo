"""Zero-infrastructure SQLite + FTS5 + cosine vector repository backend.

Implements the exact same MemoryRepository contract as PostgresPgVectorRepository
so Mnemo runs smoothly on modest hardware, in CI, and in local evaluation suites
without requiring a running PostgreSQL server.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mnemo.db.base import (
    _UNSET,
    MemoryRepository,
    cosine_similarity,
    extract_search_tokens,
    format_iso_dt,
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


def _sqlite_path_from_url(database_url: str) -> str:
    if database_url in {"sqlite:///:memory:", "sqlite://"}:
        return ":memory:"
    if database_url.startswith("sqlite:///"):
        raw = database_url[len("sqlite:///") :]
        path = Path(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)
    if database_url.startswith("sqlite://"):
        raw = database_url[len("sqlite://") :]
        path = Path(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)
    return database_url


class SQLiteMemoryRepository(MemoryRepository):
    """SQLite repository backed by FTS5 BM25 search and cosine vector scoring."""

    def __init__(self, database_url: str = "sqlite:///./data/mnemo.db") -> None:
        self.database_url = database_url
        self.db_path = _sqlite_path_from_url(database_url)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._fts_enabled = False

    def initialize(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_conversations_user
                    ON conversations (user_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    cited_memory_ids TEXT NOT NULL DEFAULT '[]',
                    security_verdict TEXT NOT NULL DEFAULT 'allow',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_time
                    ON messages (conversation_id, created_at ASC);

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    memory_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    importance_score REAL NOT NULL DEFAULT 0.5,
                    confidence REAL NOT NULL DEFAULT 0.85,
                    slot_key TEXT,
                    preference_key TEXT,
                    preference_value TEXT,
                    entities TEXT NOT NULL DEFAULT '[]',
                    metadata TEXT NOT NULL DEFAULT '{}',
                    source_turn_id TEXT,
                    source_role TEXT NOT NULL DEFAULT 'user',
                    supersedes_id TEXT,
                    superseded_by TEXT,
                    embedding TEXT,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed_at TEXT,
                    last_confirmed_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT,
                    archived_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_memories_user_status
                    ON memories (user_id, status, memory_type);

                CREATE INDEX IF NOT EXISTS idx_memories_user_slot
                    ON memories (user_id, slot_key);

                CREATE INDEX IF NOT EXISTS idx_memories_user_pref_key
                    ON memories (user_id, preference_key);

                CREATE INDEX IF NOT EXISTS idx_memories_expiry
                    ON memories (expires_at);

                CREATE TABLE IF NOT EXISTS memory_audit_log (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    memory_id TEXT,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL DEFAULT 'system',
                    reason TEXT NOT NULL,
                    details TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_user_time
                    ON memory_audit_log (user_id, created_at DESC);
                """
            )
            try:
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        memory_id UNINDEXED,
                        user_id UNINDEXED,
                        content,
                        category,
                        slot_key,
                        preference_key,
                        tokenize='unicode61 tokenchars "-_."'
                    );
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def health_check(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS total FROM memories WHERE status = 'active'"
            ).fetchone()
            return {
                "backend": "sqlite",
                "fts5_enabled": self._fts_enabled,
                "status": "ok",
                "active_memories": int(row["total"]) if row else 0,
                "database": self.db_path,
            }

    def _sync_fts(self, memory: MemoryRecord) -> None:
        if not self._fts_enabled:
            return
        self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory.id,))
        self._conn.execute(
            """
            INSERT INTO memories_fts (memory_id, user_id, content, category, slot_key, preference_key)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                memory.id,
                memory.user_id,
                memory.content,
                memory.category or "",
                memory.slot_key or "",
                memory.preference_key or "",
            ),
        )

    def _row_to_memory(self, row: sqlite3.Row) -> MemoryRecord:
        embedding_raw = row["embedding"]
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
            entities=json.loads(row["entities"] or "[]"),
            metadata=json.loads(row["metadata"] or "{}"),
            source_turn_id=row["source_turn_id"],
            source_role=row["source_role"],
            supersedes_id=row["supersedes_id"],
            superseded_by=row["superseded_by"],
            embedding=json.loads(embedding_raw) if embedding_raw else None,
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
        now = format_iso_dt(utc_now())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET updated_at = excluded.updated_at
                """,
                (conversation_id, user_id, title, now, now),
            )
            self._conn.commit()

    def add_message(self, message: ConversationMessage) -> ConversationMessage:
        with self._lock:
            self.ensure_conversation(message.conversation_id, message.user_id)
            self._conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, user_id, role, content,
                    cited_memory_ids, security_verdict, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message.id,
                    message.conversation_id,
                    message.user_id,
                    message.role,
                    message.content,
                    json.dumps(message.cited_memory_ids),
                    message.security_verdict.value,
                    format_iso_dt(message.created_at),
                ),
            )
            self._conn.commit()
        return message

    def get_recent_messages(
        self, conversation_id: str, limit: int = 10
    ) -> list[ConversationMessage]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        messages = [
            ConversationMessage(
                id=r["id"],
                conversation_id=r["conversation_id"],
                user_id=r["user_id"],
                role=r["role"],
                content=r["content"],
                cited_memory_ids=json.loads(r["cited_memory_ids"] or "[]"),
                security_verdict=SecurityVerdict(r["security_verdict"]),
                created_at=parse_iso_dt(r["created_at"]) or utc_now(),
            )
            for r in reversed(rows)
        ]
        return messages

    def _insert_memory_locked(self, memory: MemoryRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO memories (
                id, user_id, content, category, memory_type, status,
                importance_score, confidence, slot_key, preference_key,
                preference_value, entities, metadata, source_turn_id,
                source_role, supersedes_id, superseded_by, embedding,
                access_count, last_accessed_at, last_confirmed_at,
                created_at, updated_at, expires_at, archived_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                json.dumps(memory.embedding) if memory.embedding is not None else None,
                memory.access_count,
                format_iso_dt(memory.last_accessed_at),
                format_iso_dt(memory.last_confirmed_at),
                format_iso_dt(memory.created_at),
                format_iso_dt(memory.updated_at),
                format_iso_dt(memory.expires_at),
                format_iso_dt(memory.archived_at),
            ),
        )
        self._sync_fts(memory)

    def create_memory(self, memory: MemoryRecord) -> MemoryRecord:
        with self._lock:
            self._insert_memory_locked(memory)
            self._conn.commit()
        return memory

    def get_memory(self, memory_id: str, user_id: str | None = None) -> MemoryRecord | None:
        with self._lock:
            if user_id:
                row = self._conn.execute(
                    "SELECT * FROM memories WHERE id = ? AND user_id = ?",
                    (memory_id, user_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM memories WHERE id = ?",
                    (memory_id,),
                ).fetchone()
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
        clauses = ["user_id = ?"]
        params: list[Any] = [user_id]
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(s.value for s in statuses)
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type.value)
        if category:
            clauses.append("category = ?")
            params.append(category)
        params.extend([limit, offset])
        sql = (
            f"SELECT * FROM memories WHERE {' AND '.join(clauses)} "
            "ORDER BY updated_at DESC LIMIT ? OFFSET ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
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
        with self._lock:
            existing = self.get_memory(memory_id)
            if not existing:
                return None
            updated = existing.model_copy(
                update={
                    "content": content if content is not None else existing.content,
                    "category": category if category is not None else existing.category,
                    "memory_type": memory_type if memory_type is not None else existing.memory_type,
                    "importance_score": (
                        importance_score
                        if importance_score is not None
                        else existing.importance_score
                    ),
                    "expires_at": existing.expires_at if expires_at is _UNSET else expires_at,
                    "embedding": embedding if embedding is not None else existing.embedding,
                    "status": status if status is not None else existing.status,
                    "metadata": metadata if metadata is not None else existing.metadata,
                    "archived_at": existing.archived_at if archived_at is _UNSET else archived_at,
                    "updated_at": utc_now(),
                }
            )
            self._conn.execute(
                """
                UPDATE memories SET
                    content = ?, category = ?, memory_type = ?, importance_score = ?,
                    expires_at = ?, embedding = ?, status = ?, metadata = ?,
                    archived_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    updated.content,
                    updated.category,
                    updated.memory_type.value,
                    updated.importance_score,
                    format_iso_dt(updated.expires_at),
                    json.dumps(updated.embedding) if updated.embedding is not None else None,
                    updated.status.value,
                    json.dumps(updated.metadata),
                    format_iso_dt(updated.archived_at),
                    format_iso_dt(updated.updated_at),
                    memory_id,
                ),
            )
            self._sync_fts(updated)
            self._conn.commit()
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
        with self._lock:
            self._insert_memory_locked(linked_new)
            self._conn.execute(
                """
                UPDATE memories
                SET status = ?, superseded_by = ?, archived_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    MemoryStatus.SUPERSEDED.value,
                    linked_new.id,
                    format_iso_dt(now),
                    format_iso_dt(now),
                    old_memory_id,
                ),
            )
            self._conn.commit()
        return linked_new

    def delete_memory(self, memory_id: str, hard: bool = False) -> bool:
        with self._lock:
            existing = self.get_memory(memory_id)
            if not existing:
                return False
            if hard:
                self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                if self._fts_enabled:
                    self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
            else:
                now = format_iso_dt(utc_now())
                self._conn.execute(
                    """
                    UPDATE memories
                    SET status = ?, archived_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (MemoryStatus.DELETED.value, now, now, memory_id),
                )
            self._conn.commit()
        return True

    def touch_memories(self, memory_ids: list[str], accessed_at: datetime | None = None) -> None:
        if not memory_ids:
            return
        ts = format_iso_dt(accessed_at or utc_now())
        placeholders = ",".join("?" for _ in memory_ids)
        with self._lock:
            self._conn.execute(
                f"""
                UPDATE memories
                SET access_count = access_count + 1, last_accessed_at = ?
                WHERE id IN ({placeholders})
                """,
                [ts, *memory_ids],
            )
            self._conn.commit()

    def confirm_memory(
        self,
        memory_id: str,
        confirmed_at: datetime | None = None,
        confidence_boost: float = 0.03,
    ) -> MemoryRecord | None:
        ts = confirmed_at or utc_now()
        with self._lock:
            existing = self.get_memory(memory_id)
            if not existing:
                return None
            new_conf = min(1.0, existing.confidence + confidence_boost)
            self._conn.execute(
                """
                UPDATE memories
                SET last_confirmed_at = ?, confidence = ?, updated_at = ?
                WHERE id = ?
                """,
                (format_iso_dt(ts), new_conf, format_iso_dt(ts), memory_id),
            )
            self._conn.commit()
            return existing.model_copy(
                update={"last_confirmed_at": ts, "confidence": new_conf, "updated_at": ts}
            )

    def expire_due_memories(
        self, user_id: str | None = None, ref_time: datetime | None = None
    ) -> list[MemoryRecord]:
        now = ref_time or utc_now()
        now_aware = now if now.tzinfo else now.replace(tzinfo=UTC)
        with self._lock:
            if user_id:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE user_id = ? AND status = 'active' AND expires_at IS NOT NULL
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE status = 'active' AND expires_at IS NOT NULL
                    """
                ).fetchall()

            expired: list[MemoryRecord] = []
            for row in rows:
                mem = self._row_to_memory(row)
                if mem.is_expired_at(now_aware):
                    self._conn.execute(
                        """
                        UPDATE memories
                        SET status = ?, archived_at = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            MemoryStatus.EXPIRED.value,
                            format_iso_dt(now_aware),
                            format_iso_dt(now_aware),
                            mem.id,
                        ),
                    )
                    expired.append(
                        mem.model_copy(
                            update={
                                "status": MemoryStatus.EXPIRED,
                                "archived_at": now_aware,
                                "updated_at": now_aware,
                            }
                        )
                    )
            if expired:
                self._conn.commit()
            return expired

    def find_by_slot_key(
        self,
        user_id: str,
        slot_key: str,
        statuses: list[MemoryStatus] | None = None,
    ) -> list[MemoryRecord]:
        active_statuses = statuses or [MemoryStatus.ACTIVE]
        placeholders = ",".join("?" for _ in active_statuses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM memories
                WHERE user_id = ? AND slot_key = ? AND status IN ({placeholders})
                ORDER BY updated_at DESC
                """,
                [user_id, slot_key, *(s.value for s in active_statuses)],
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def find_by_preference_key(
        self,
        user_id: str,
        preference_key: str,
        statuses: list[MemoryStatus] | None = None,
    ) -> list[MemoryRecord]:
        active_statuses = statuses or [MemoryStatus.ACTIVE]
        placeholders = ",".join("?" for _ in active_statuses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM memories
                WHERE user_id = ? AND preference_key = ? AND status IN ({placeholders})
                ORDER BY updated_at DESC
                """,
                [user_id, preference_key, *(s.value for s in active_statuses)],
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def vector_search(
        self,
        user_id: str,
        query_embedding: list[float],
        statuses: list[MemoryStatus] | None = None,
        limit: int = 20,
    ) -> list[tuple[MemoryRecord, float]]:
        target_statuses = statuses or [MemoryStatus.ACTIVE]
        placeholders = ",".join("?" for _ in target_statuses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM memories
                WHERE user_id = ? AND status IN ({placeholders}) AND embedding IS NOT NULL
                """,
                [user_id, *(s.value for s in target_statuses)],
            ).fetchall()
        scored: list[tuple[MemoryRecord, float]] = []
        for row in rows:
            mem = self._row_to_memory(row)
            sim = cosine_similarity(query_embedding, mem.embedding)
            scored.append((mem, sim))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def fts_search(
        self,
        user_id: str,
        query_text: str,
        statuses: list[MemoryStatus] | None = None,
        limit: int = 20,
    ) -> list[tuple[MemoryRecord, float]]:
        tokens = extract_search_tokens(query_text)
        if not tokens:
            return []
        target_statuses = statuses or [MemoryStatus.ACTIVE]
        status_placeholders = ",".join("?" for _ in target_statuses)

        if self._fts_enabled:
            match_expr = " OR ".join('"' + tok.replace('"', '""') + '"' for tok in tokens)
            with self._lock:
                try:
                    rows = self._conn.execute(
                        f"""
                        SELECT m.*, bm25(memories_fts, 0.0, 0.0, 5.0, 1.5, 2.0, 2.0) AS rank
                        FROM memories_fts
                        JOIN memories m ON m.id = memories_fts.memory_id
                        WHERE memories_fts MATCH ?
                          AND m.user_id = ?
                          AND m.status IN ({status_placeholders})
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        [match_expr, user_id, *(s.value for s in target_statuses), limit],
                    ).fetchall()
                    results: list[tuple[MemoryRecord, float]] = []
                    for r in rows:
                        # SQLite bm25() returns negative scores where lower is better.
                        raw_bm25 = float(r["rank"]) if r["rank"] is not None else 0.0
                        score = max(0.0, -raw_bm25)
                        results.append((self._row_to_memory(r), score))
                    return results
                except sqlite3.OperationalError:
                    pass

        # Fallback simple token overlap scoring when FTS5 is unavailable.
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE user_id = ? AND status IN ({status_placeholders})",
                [user_id, *(s.value for s in target_statuses)],
            ).fetchall()
        low_tokens = [t.lower() for t in tokens]
        fallback_results: list[tuple[MemoryRecord, float]] = []
        for r in rows:
            mem = self._row_to_memory(r)
            hay = f"{mem.content} {mem.category} {mem.slot_key or ''} {mem.preference_key or ''}".lower()
            hits = sum(1 for tok in low_tokens if tok in hay)
            if hits > 0:
                fallback_results.append((mem, hits / len(low_tokens)))
        fallback_results.sort(key=lambda item: item[1], reverse=True)
        return fallback_results[:limit]

    def get_version_timeline(
        self, memory_id: str, user_id: str | None = None
    ) -> list[MemoryVersionNode]:
        target = self.get_memory(memory_id, user_id=user_id)
        if not target:
            return []
        return self._build_timeline_from_node(target, user_id=user_id)

    def log_audit(self, event: AuditEvent) -> AuditEvent:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memory_audit_log (
                    id, user_id, memory_id, action, actor, reason, details, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.user_id,
                    event.memory_id,
                    event.action,
                    event.actor,
                    event.reason,
                    json.dumps(event.details),
                    format_iso_dt(event.created_at),
                ),
            )
            self._conn.commit()
        return event

    def list_audit_events(self, user_id: str, limit: int = 100) -> list[AuditEvent]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM memory_audit_log
                WHERE user_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            AuditEvent(
                id=r["id"],
                user_id=r["user_id"],
                memory_id=r["memory_id"],
                action=r["action"],
                actor=r["actor"],
                reason=r["reason"],
                details=json.loads(r["details"] or "{}"),
                created_at=parse_iso_dt(r["created_at"]) or utc_now(),
            )
            for r in rows
        ]
