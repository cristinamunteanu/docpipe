"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from docpipe.config import DatabaseSettings, LLMSettings, PipelineSettings, RedisSettings, Settings
from docpipe.llm.base import LLMAdapter
from docpipe.pipeline import build_adapter

# ---------------------------------------------------------------------------
# Unit-test settings (provider irrelevant — everything is mocked)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def test_settings() -> Settings:
    """Settings instance wired to test infrastructure (overrides via env vars in CI)."""
    return Settings(
        llm=LLMSettings(provider="openai", model="gpt-4o-mini"),
        db=DatabaseSettings(url="postgresql+psycopg2://docpipe:docpipe@localhost:5432/docpipe_test"),  # type: ignore[arg-type]
        redis=RedisSettings(url="redis://localhost:6379/1"),  # type: ignore[arg-type]
        pipeline=PipelineSettings(confidence_threshold=0.5),
    )


# ---------------------------------------------------------------------------
# Integration fixtures — only created when -m integration is passed
# ---------------------------------------------------------------------------

_TEST_DB_URL = os.getenv(
    "INTEGRATION_DB_URL",
    "postgresql+psycopg2://docpipe:docpipe@localhost:5432/docpipe_test",
)


@pytest.fixture(scope="session")
def integration_settings() -> Settings:
    """OpenAI gpt-4o-mini settings for integration tests."""
    return Settings(
        llm=LLMSettings(provider="openai", model="gpt-4o-mini"),
        db=DatabaseSettings(url=_TEST_DB_URL),  # type: ignore[arg-type]
        pipeline=PipelineSettings(confidence_threshold=0.0),
    )


@pytest.fixture(scope="session")
def pg_engine(integration_settings: Settings) -> Engine:
    """Session-scoped engine connected to the integration test DB with migrations applied."""
    import logging

    from alembic import command
    from alembic.config import Config

    engine = create_engine(str(integration_settings.db.url), pool_size=2, max_overflow=0)

    # alembic/env.py calls get_settings() which reads DB__URL from the environment,
    # overriding any URL set on the Config object. Set the env var temporarily so
    # migrations run against the test DB, not the main one.
    test_db_url = str(integration_settings.db.url)
    prev = os.environ.get("DB__URL")
    os.environ["DB__URL"] = test_db_url
    try:
        alembic_cfg = Config("alembic.ini")
        logging.getLogger("alembic").setLevel(logging.WARNING)
        command.upgrade(alembic_cfg, "head")
    finally:
        if prev is None:
            os.environ.pop("DB__URL", None)
        else:
            os.environ["DB__URL"] = prev

    yield engine
    engine.dispose()


@pytest.fixture()
def clean_tables(pg_engine: Engine) -> None:
    """Truncate all pipeline tables before each integration test."""
    with pg_engine.begin() as conn:
        conn.execute(text(
            "TRUNCATE financial_records, quarantine, pipeline_runs RESTART IDENTITY CASCADE"
        ))
    yield


@pytest.fixture(scope="session")
def openai_adapter(integration_settings: Settings) -> LLMAdapter:
    """Real OpenAI adapter using gpt-4o-mini — requires OPENAI_API_KEY in env."""
    return build_adapter(integration_settings)


@pytest.fixture(scope="session")
def income_pdf() -> Path:
    """Path to the income statement PDF fixture used in integration tests."""
    path = Path(__file__).parent / "fixtures" / "income_statement.pdf"
    assert path.exists(), f"Missing fixture: {path}"
    return path
