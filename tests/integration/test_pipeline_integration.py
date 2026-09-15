"""Integration tests — full pipeline with real PostgreSQL and real OpenAI API.

Run with:
    pytest -m integration

Requires:
    - OPENAI_API_KEY set in the environment or .env
    - A running PostgreSQL at INTEGRATION_DB_URL (default: docpipe_test on localhost)
    - The docpipe_test database must exist: CREATE DATABASE docpipe_test OWNER docpipe;

These tests make real LLM API calls and cost a small amount (~$0.01 per run).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine

from docpipe.llm.base import LLMAdapter
from docpipe.models import PipelineStatus
from docpipe.pipeline import run_pipeline
from docpipe.storage.tables import financial_records, quarantine

# ---------------------------------------------------------------------------
# Happy path — successful extraction and storage
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_income_statement_stored(
    income_pdf: Path,
    pg_engine: Engine,
    openai_adapter: LLMAdapter,
    clean_tables: None,
) -> None:
    """Full pipeline run on a valid income statement stores a row in financial_records."""
    outcome = run_pipeline(
        income_pdf,
        schema_name="income_statement",
        schema_version="1.0",
        engine=pg_engine,
        adapter=openai_adapter,
        confidence_threshold=0.0,  # accept everything so test is deterministic
    )

    assert outcome.status == PipelineStatus.STORED, (
        f"Expected STORED, got {outcome.status}: {outcome.error_message}"
    )
    assert outcome.content_hash is not None

    with pg_engine.connect() as conn:
        row = conn.execute(
            select(financial_records).where(
                financial_records.c.content_hash == outcome.content_hash
            )
        ).mappings().first()

    assert row is not None, "No row found in financial_records after STORED outcome"
    assert row["schema_name"] == "income_statement"
    assert row["schema_version"] == "1.0"

    data: dict = row["extracted_data"]
    # LLM is non-deterministic — assert at least one key financial figure was extracted
    financial_fields = {"revenue", "net_income", "gross_profit", "operating_income"}
    extracted = {k for k in financial_fields if data.get(k) is not None}
    assert extracted, f"No financial figures extracted from income statement. Got: {data}"

    # Confidence score must be a valid float
    assert isinstance(row["confidence_score"], float)
    assert 0.0 <= row["confidence_score"] <= 1.0


# ---------------------------------------------------------------------------
# Duplicate detection — same file submitted twice
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_duplicate_detection(
    income_pdf: Path,
    pg_engine: Engine,
    openai_adapter: LLMAdapter,
    clean_tables: None,
) -> None:
    """Submitting the same document twice returns STORED then DUPLICATE."""
    outcome1 = run_pipeline(
        income_pdf,
        schema_name="income_statement",
        schema_version="1.0",
        engine=pg_engine,
        adapter=openai_adapter,
        confidence_threshold=0.0,
    )
    assert outcome1.status == PipelineStatus.STORED

    outcome2 = run_pipeline(
        income_pdf,
        schema_name="income_statement",
        schema_version="1.0",
        engine=pg_engine,
        adapter=openai_adapter,
        confidence_threshold=0.0,
    )
    assert outcome2.status == PipelineStatus.DUPLICATE
    assert outcome2.content_hash == outcome1.content_hash

    # Only one row should exist in financial_records
    with pg_engine.connect() as conn:
        rows = conn.execute(
            select(financial_records).where(
                financial_records.c.content_hash == outcome1.content_hash
            )
        ).fetchall()
    assert len(rows) == 1, f"Expected 1 row, found {len(rows)}"


# ---------------------------------------------------------------------------
# Corrupt file — goes to quarantine, not financial_records
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_corrupt_file_quarantined(
    tmp_path: Path,
    pg_engine: Engine,
    openai_adapter: LLMAdapter,
    clean_tables: None,
) -> None:
    """A corrupt (non-PDF) file results in FAILED status and a quarantine row."""
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"this is not a pdf")

    outcome = run_pipeline(
        corrupt,
        schema_name="income_statement",
        schema_version="1.0",
        engine=pg_engine,
        adapter=openai_adapter,
    )

    assert outcome.status == PipelineStatus.FAILED
    assert outcome.error_type is not None

    with pg_engine.connect() as conn:
        row = conn.execute(
            select(quarantine).where(
                quarantine.c.document_id == outcome.document_id
            )
        ).mappings().first()

    assert row is not None, "Failed pipeline run must produce a quarantine row"
    assert row["error_type"] is not None
    assert row["schema_name"] == "income_statement"


# ---------------------------------------------------------------------------
# Low-confidence result — goes to quarantine with extracted data present
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_stored_record_has_valid_confidence_score(
    income_pdf: Path,
    pg_engine: Engine,
    openai_adapter: LLMAdapter,
    clean_tables: None,
) -> None:
    """Stored record carries a confidence_score in [0, 1] computed by the validation layer.

    The quarantine-on-low-confidence code path is exercised by unit tests (no
    LLM call needed there). Integration-testing it would require engineering a
    document that always scores below a threshold, which is brittle with a
    non-deterministic LLM.
    """
    outcome = run_pipeline(
        income_pdf,
        schema_name="income_statement",
        schema_version="1.0",
        engine=pg_engine,
        adapter=openai_adapter,
        confidence_threshold=0.0,
    )
    assert outcome.status == PipelineStatus.STORED

    with pg_engine.connect() as conn:
        row = conn.execute(
            select(financial_records).where(
                financial_records.c.content_hash == outcome.content_hash
            )
        ).mappings().first()

    assert row is not None
    score = row["confidence_score"]
    assert isinstance(score, float), f"confidence_score must be float, got {type(score)}"
    assert 0.0 <= score <= 1.0, f"confidence_score out of range: {score}"
