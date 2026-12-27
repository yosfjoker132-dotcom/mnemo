-- Mnemo PostgreSQL + pgvector + Full-Text Search Schema
-- Migration: 001_init.sql
-- Note: Default embedding vector size is 384 (matches local_hash / small embeddings).
-- For OpenAI text-embedding-3-small (1536 dims) or bge-base (768 dims), alter vector(N)
-- before running or re-index via a migration.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS conversations (
    id              TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    title           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conversations_user
    ON conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id                  TEXT PRIMARY KEY,
    conversation_id     TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    user_id             TEXT NOT NULL,
    role                TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content             TEXT NOT NULL,
    cited_memory_ids    JSONB NOT NULL DEFAULT '[]'::jsonb,
    security_verdict    TEXT NOT NULL DEFAULT 'allow' CHECK (security_verdict IN ('allow', 'flag', 'block')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_time
    ON messages (conversation_id, created_at ASC);

CREATE TABLE IF NOT EXISTS memories (
    id                  TEXT PRIMARY KEY,
    user_id             TEXT NOT NULL,
    content             TEXT NOT NULL,
    category            TEXT NOT NULL DEFAULT 'general',
    memory_type         TEXT NOT NULL CHECK (memory_type IN ('permanent', 'preference', 'temporary')),
    status              TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'expired', 'deleted')),
    importance_score    DOUBLE PRECISION NOT NULL DEFAULT 0.5 CHECK (importance_score >= 0.0 AND importance_score <= 1.0),
    confidence          DOUBLE PRECISION NOT NULL DEFAULT 0.85 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    slot_key            TEXT,
    preference_key      TEXT,
    preference_value    TEXT,
    entities            JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_turn_id      TEXT,
    source_role         TEXT NOT NULL DEFAULT 'user',
    supersedes_id       TEXT REFERENCES memories(id) ON DELETE SET NULL,
    superseded_by       TEXT REFERENCES memories(id) ON DELETE SET NULL,
    embedding           vector(384),
    search_vector       tsvector GENERATED ALWAYS AS (
                            setweight(to_tsvector('english', coalesce(category, '')), 'B') ||
                            setweight(to_tsvector('english', coalesce(slot_key, '')), 'B') ||
                            setweight(to_tsvector('english', coalesce(preference_key, '')), 'B') ||
                            setweight(to_tsvector('english', coalesce(content, '')), 'A')
                        ) STORED,
    access_count        INTEGER NOT NULL DEFAULT 0,
    last_accessed_at    TIMESTAMPTZ,
    last_confirmed_at   TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at          TIMESTAMPTZ,
    archived_at         TIMESTAMPTZ
);

-- Fast user + status filtering
CREATE INDEX IF NOT EXISTS idx_memories_user_status
    ON memories (user_id, status, memory_type);

-- Fast slot / preference lookups for conflict resolution
CREATE INDEX IF NOT EXISTS idx_memories_user_slot
    ON memories (user_id, slot_key)
    WHERE status = 'active' AND slot_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_memories_user_pref_key
    ON memories (user_id, preference_key)
    WHERE status = 'active' AND preference_key IS NOT NULL;

-- Fast TTL expiration sweep
CREATE INDEX IF NOT EXISTS idx_memories_expiry
    ON memories (expires_at)
    WHERE status = 'active' AND expires_at IS NOT NULL;

-- Timeline traversal
CREATE INDEX IF NOT EXISTS idx_memories_superseded_by
    ON memories (superseded_by)
    WHERE superseded_by IS NOT NULL;

-- Hybrid retrieval: HNSW cosine index for semantic vector similarity
CREATE INDEX IF NOT EXISTS idx_memories_embedding_hnsw
    ON memories USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Hybrid retrieval: GIN index for full-text search (exact names, IDs, technical terms)
CREATE INDEX IF NOT EXISTS idx_memories_search_gin
    ON memories USING GIN (search_vector);

-- Immutable audit trail for security blocks, conflict resolutions, TTL expirations, and edits
CREATE TABLE IF NOT EXISTS memory_audit_log (
    id                  TEXT PRIMARY KEY,
    user_id             TEXT NOT NULL,
    memory_id           TEXT REFERENCES memories(id) ON DELETE SET NULL,
    action              TEXT NOT NULL,
    actor               TEXT NOT NULL DEFAULT 'system',
    reason              TEXT NOT NULL,
    details             JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_user_time
    ON memory_audit_log (user_id, created_at DESC);
