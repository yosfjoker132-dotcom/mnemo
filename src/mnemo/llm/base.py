"""Abstract interfaces for chat generation and text embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(slots=True)
class ChatResponse:
    """Normalized response from any chat model provider."""

    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatClient(ABC):
    """Minimal chat completion interface."""

    provider_name: str = "unknown"

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        json_mode: bool = False,
        max_tokens: int = 768,
    ) -> ChatResponse:
        """Generate a completion for an OpenAI-style message list."""


class EmbeddingClient(ABC):
    """Minimal dense embedding interface."""

    provider_name: str = "unknown"
    dimension: int = 384

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate dense embedding vectors for a batch of texts."""

    def embed_one(self, text: str) -> list[float]:
        """Generate a dense embedding vector for a single string."""
        return self.embed([text])[0]
