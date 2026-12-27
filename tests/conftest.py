"""Shared pytest fixtures for Mnemo tests."""

from __future__ import annotations

import pytest

from mnemo.agent.engine import MnemoAgent
from mnemo.config import Settings


@pytest.fixture
def agent() -> MnemoAgent:
    """Provide an isolated in-memory MnemoAgent using offline deterministic providers."""
    settings = Settings(
        database_url="sqlite:///:memory:",
        llm_provider="mock",
        embedding_provider="local_hash",
        embedding_dim=384,
        mnemo_default_user_id="test_user",
    )
    instance = MnemoAgent(settings=settings)
    yield instance
    instance.close()
