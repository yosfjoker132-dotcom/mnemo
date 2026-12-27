"""Contract tests for the PostgreSQL + pgvector migration and SQL helper functions."""

from __future__ import annotations

from pathlib import Path

from mnemo.db.postgres import build_pg_tsquery_string, normalize_pg_dsn


def test_postgres_migration_contains_required_pgvector_and_fts_objects() -> None:
    sql_path = Path(__file__).resolve().parents[1] / "migrations" / "001_init.sql"
    sql = sql_path.read_text(encoding="utf-8")

    assert "CREATE EXTENSION IF NOT EXISTS vector;" in sql
    assert "embedding           vector(384)" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "search_vector       tsvector GENERATED ALWAYS AS" in sql
    assert "USING GIN (search_vector)" in sql
    assert "superseded_by       TEXT REFERENCES memories(id)" in sql
    assert "CREATE TABLE IF NOT EXISTS memory_audit_log" in sql


def test_build_pg_tsquery_string_sanitizes_punctuation_and_ids() -> None:
    qs = build_pg_tsquery_string("What about PRJ-4092 & ERR_504; or drop table?")
    assert " | " in qs
    assert "prj" in qs
    assert "4092" in qs
    assert "err" in qs
    assert ";" not in qs
    assert "&" not in qs


def test_normalize_pg_dsn() -> None:
    assert (
        normalize_pg_dsn("postgresql+psycopg://u:p@localhost:5432/mnemo")
        == "postgresql://u:p@localhost:5432/mnemo"
    )
    assert normalize_pg_dsn("postgres://u:p@host/db") == "postgresql://u:p@host/db"
