"""Cloud-first OpenRouter / OpenAI-compatible HTTP clients via httpx.

Avoids heavy local ML dependencies and SDK bloat while supporting fallback model
rotation (critical when using free OpenRouter tiers that occasionally rate-limit).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from mnemo.llm.base import ChatClient, ChatResponse, EmbeddingClient

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class OpenRouterChatClient(ChatClient):
    """OpenRouter / OpenAI-compatible chat completion client with model fallback."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "meta-llama/llama-3.3-70b-instruct:free",
        fallback_models: list[str] | None = None,
        temperature: float = 0.2,
        timeout_seconds: float = 30.0,
        site_url: str = "",
        app_name: str = "Mnemo",
        provider_name: str = "openrouter",
    ) -> None:
        if not api_key:
            raise ValueError(
                "LLM_API_KEY is required when LLM_PROVIDER is 'openrouter' or 'openai_compat'. "
                "Set LLM_PROVIDER=mock for offline testing."
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.models = [model, *(m for m in (fallback_models or []) if m != model)]
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.site_url = site_url
        self.app_name = app_name
        self.provider_name = provider_name

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.provider_name == "openrouter":
            if self.site_url:
                headers["HTTP-Referer"] = self.site_url
            if self.app_name:
                headers["X-Title"] = self.app_name
        return headers

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        json_mode: bool = False,
        max_tokens: int = 768,
    ) -> ChatResponse:
        temp = self.temperature if temperature is None else temperature
        last_error: Exception | None = None
        url = f"{self.base_url}/chat/completions"

        with httpx.Client(timeout=self.timeout_seconds) as client:
            for candidate_model in self.models:
                payload: dict[str, Any] = {
                    "model": candidate_model,
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": max_tokens,
                }
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}

                for attempt in range(2):
                    try:
                        resp = client.post(url, headers=self._headers(), json=payload)
                        if resp.status_code in _RETRYABLE_STATUS_CODES:
                            wait = 0.6 * (attempt + 1)
                            logger.warning(
                                "Model %s returned HTTP %s (attempt %s), retrying/falling back.",
                                candidate_model,
                                resp.status_code,
                                attempt + 1,
                            )
                            time.sleep(wait)
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                        choices = data.get("choices") or []
                        if not choices:
                            raise RuntimeError(f"Empty choices returned by {candidate_model}")
                        content = choices[0].get("message", {}).get("content", "") or ""
                        usage = data.get("usage") or {}
                        return ChatResponse(
                            content=content.strip(),
                            model=data.get("model", candidate_model),
                            provider=self.provider_name,
                            prompt_tokens=int(usage.get("prompt_tokens", 0)),
                            completion_tokens=int(usage.get("completion_tokens", 0)),
                        )
                    except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                        last_error = exc
                        logger.warning("LLM call failed on %s: %s", candidate_model, exc)
                        break

        raise RuntimeError(
            f"All configured models failed ({self.models}). Last error: {last_error}"
        )


class OpenAICompatEmbeddingClient(EmbeddingClient):
    """Cloud embedding client supporting OpenRouter, OpenAI, Jina, Voyage, or compatible APIs."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "openai/text-embedding-3-small",
        dimension: int = 1536,
        timeout_seconds: float = 30.0,
        provider_name: str = "openai_compat",
    ) -> None:
        if not api_key:
            raise ValueError(
                "EMBEDDING_API_KEY (or LLM_API_KEY) is required when "
                "EMBEDDING_PROVIDER is cloud-based. Use EMBEDDING_PROVIDER=local_hash offline."
            )
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dimension
        self.timeout_seconds = timeout_seconds
        self.provider_name = provider_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "input": texts,
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        items = sorted(data.get("data", []), key=lambda item: int(item.get("index", 0)))
        vectors = [[float(v) for v in item["embedding"]] for item in items]
        if vectors and len(vectors[0]) != self.dimension:
            self.dimension = len(vectors[0])
        return vectors
