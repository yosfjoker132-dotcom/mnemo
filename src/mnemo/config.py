"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    mnemo_env: Literal["development", "test", "production"] = "development"
    mnemo_log_level: str = "INFO"
    mnemo_default_user_id: str = "default"

    # Database
    database_url: str = "sqlite:///./data/mnemo.db"
    embedding_dim: int = Field(default=384, ge=8, le=4096)

    # Cloud LLM (OpenRouter / OpenAI-compatible)
    llm_provider: Literal["openrouter", "openai_compat", "mock"] = "mock"
    llm_api_key: str = ""
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    llm_fallback_models: str = (
        "google/gemma-3-27b-it:free,mistralai/mistral-small-3.1-24b-instruct:free"
    )
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    openrouter_site_url: str = "https://github.com/your-username/mnemo"
    openrouter_app_name: str = "Mnemo Personal AI Agent"

    # Embeddings
    embedding_provider: Literal["openai_compat", "openrouter", "local_hash"] = "local_hash"
    embedding_api_key: str = ""
    embedding_base_url: str = "https://openrouter.ai/api/v1"
    embedding_model: str = "openai/text-embedding-3-small"

    # Memory engine tuning
    retrieval_top_k: int = Field(default=6, ge=1, le=50)
    retrieval_candidate_pool: int = Field(default=20, ge=5, le=200)
    rrf_k: int = Field(default=60, ge=1, le=200)
    dual_query_boost: float = Field(default=1.15, ge=1.0, le=2.0)
    duplicate_similarity_threshold: float = Field(default=0.90, ge=0.5, le=1.0)
    update_similarity_threshold: float = Field(default=0.52, ge=0.2, le=0.99)
    default_ephemeral_ttl_days: int = Field(default=7, ge=1, le=365)
    auto_expire_on_turn: bool = True

    # Security guard
    security_block_threshold: float = Field(default=0.70, ge=0.1, le=1.0)
    security_flag_threshold: float = Field(default=0.35, ge=0.05, le=0.99)
    security_log_blocked_content: bool = False

    # Server
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    @field_validator("llm_base_url", "embedding_base_url")
    @classmethod
    def strip_trailing_slash(cls, v: str) -> str:
        return v.rstrip("/")

    @property
    def fallback_models_list(self) -> list[str]:
        return [m.strip() for m in self.llm_fallback_models.split(",") if m.strip()]

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith(("postgresql://", "postgres://", "postgresql+"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings()
