"""Factory for selecting the configured memory repository backend."""

from __future__ import annotations

from mnemo.config import Settings
from mnemo.db.base import MemoryRepository
from mnemo.db.sqlite import SQLiteMemoryRepository


def create_repository(settings: Settings) -> MemoryRepository:
    """Instantiate PostgreSQL+pgvector or SQLite+FTS5 repository from settings."""
    if settings.is_postgres:
        from mnemo.db.postgres import PostgresPgVectorRepository

        repo: MemoryRepository = PostgresPgVectorRepository(
            database_url=settings.database_url,
            embedding_dim=settings.embedding_dim,
        )
    else:
        repo = SQLiteMemoryRepository(database_url=settings.database_url)
    repo.initialize()
    return repo
