"""Central configuration loaded from environment variables or a .env file."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["anthropic", "openai", "gemini", "ollama"]


class LLMSettings(BaseSettings):
    """LLM provider selection and tuning knobs."""

    provider: LLMProvider = "openai"
    model: str = "gpt-4o-mini"
    max_retries: int = 5
    timeout_seconds: int = 120
    base_url: str | None = None

    model_config = SettingsConfigDict(env_prefix="LLM_")


class DatabaseSettings(BaseSettings):
    """PostgreSQL connection settings."""

    url: PostgresDsn = Field(
        default="postgresql+psycopg2://docpipe:docpipe@localhost:5432/docpipe"
    )
    pool_size: int = 5
    max_overflow: int = 10

    @field_validator("url", mode="before")
    @classmethod
    def pin_psycopg2_driver(cls, v: object) -> object:
        """Pin the psycopg2 driver for bare ``postgresql://`` URLs.

        SQLAlchemy 2.1 changed the default PostgreSQL driver from psycopg2 to
        psycopg (v3), which is not installed. Making the driver explicit keeps
        existing ``.env`` files working across SQLAlchemy versions.
        """
        if isinstance(v, str):
            for bare in ("postgresql://", "postgres://"):
                if v.startswith(bare):
                    return "postgresql+psycopg2://" + v[len(bare):]
        return v

    model_config = SettingsConfigDict(env_prefix="DB_")


class RedisSettings(BaseSettings):
    """Redis connection settings (Celery broker + SSE pub/sub)."""

    url: RedisDsn = Field(default="redis://localhost:6379/0")

    model_config = SettingsConfigDict(env_prefix="REDIS_")


class PipelineSettings(BaseSettings):
    """Pipeline behaviour knobs."""

    confidence_threshold: float = 0.75
    max_document_pages: int = 400
    text_density_threshold: float = 0.1  # chars-per-page below this → vision fallback
    upload_dir: str = "uploads"  # where POST /api/runs/upload stores files (shared with worker)
    max_upload_mb: int = 20

    model_config = SettingsConfigDict(env_prefix="PIPELINE_")


class Settings(BaseSettings):
    """Top-level settings composed from sub-settings."""

    llm: LLMSettings = Field(default_factory=LLMSettings)
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    pipeline: PipelineSettings = Field(default_factory=PipelineSettings)

    # LLM provider API keys — loaded from env, never logged
    anthropic_api_key: str | None = Field(default=None, repr=False)
    openai_api_key: str | None = Field(default=None, repr=False)
    gemini_api_key: str | None = Field(default=None, repr=False)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
    )


def get_settings() -> Settings:
    """Return the application settings, reading from environment and .env file."""
    return Settings()
