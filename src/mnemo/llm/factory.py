"""Provider factories driven by application Settings."""

from __future__ import annotations

from mnemo.config import Settings
from mnemo.llm.base import ChatClient, EmbeddingClient
from mnemo.llm.local_embedder import LocalHashEmbeddingClient
from mnemo.llm.mock_client import MockChatClient
from mnemo.llm.openrouter import OpenAICompatEmbeddingClient, OpenRouterChatClient


def create_chat_client(settings: Settings) -> ChatClient:
    """Instantiate the configured chat client."""
    if settings.llm_provider == "mock":
        return MockChatClient()
    return OpenRouterChatClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        fallback_models=settings.fallback_models_list,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
        site_url=settings.openrouter_site_url,
        app_name=settings.openrouter_app_name,
        provider_name=settings.llm_provider,
    )


def create_embedding_client(settings: Settings) -> EmbeddingClient:
    """Instantiate the configured embedding client."""
    if settings.embedding_provider == "local_hash":
        return LocalHashEmbeddingClient(dimension=settings.embedding_dim)
    return OpenAICompatEmbeddingClient(
        api_key=settings.resolved_embedding_api_key,
        base_url=settings.embedding_base_url,
        model=settings.embedding_model,
        dimension=settings.embedding_dim,
        timeout_seconds=settings.llm_timeout_seconds,
        provider_name=settings.embedding_provider,
    )
