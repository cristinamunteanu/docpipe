"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import pytest

from docpipe.config import DatabaseSettings, LLMSettings, PipelineSettings, RedisSettings, Settings


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    """Settings instance wired to test infrastructure (overrides via env vars in CI)."""
    return Settings(
        llm=LLMSettings(provider="anthropic", model="claude-haiku-4-5"),
        db=DatabaseSettings(url="postgresql://docpipe:docpipe@localhost:5432/docpipe_test"),  # type: ignore[arg-type]
        redis=RedisSettings(url="redis://localhost:6379/1"),  # type: ignore[arg-type]
        pipeline=PipelineSettings(confidence_threshold=0.5),
    )
