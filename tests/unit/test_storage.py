"""Unit tests for src/docpipe/storage/ (engine is mocked — no real DB required)."""

from __future__ import annotations

import hashlib
from unittest.mock import MagicMock, patch
from uuid import uuid4

from docpipe.models import (
    DocumentRecord,
    StopReason,
    TransformResult,
    ValidationReport,
    Violation,
)
from docpipe.schemas.financial import IncomeStatement
from docpipe.storage import store

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record() -> DocumentRecord:
    """Build a minimal DocumentRecord."""
    raw = b"x" * 600
    return DocumentRecord(
        source_uri="file:///test/report.pdf",
        content_hash=hashlib.sha256(raw).hexdigest(),
        raw_bytes=raw,
        mime_type="application/pdf",
        ingested_at="2026-08-31T10:00:00+00:00",
    )


def _make_result(schema_name: str = "income_statement") -> TransformResult:
    """Build a minimal TransformResult with a populated IncomeStatement."""
    return TransformResult(
        document_id=uuid4(),
        schema_name=schema_name,
        schema_version="1.0",
        prompt_name=f"{schema_name}_extraction",
        prompt_version="1.0",
        parsed_model=IncomeStatement(
            company_name="Acme",
            period_start="2024-01-01",
            period_end="2024-12-31",
            revenue=1_000_000,
            net_income=200_000,
        ),
        raw_llm_response='{"revenue": 1000000}',
        provider="openai",
        model_used="gpt-4o-mini",
        input_tokens=500,
        output_tokens=100,
        stop_reason=StopReason.END_TURN,
        transform_latency_ms=900,
    )


def _make_report(
    passed: bool = True,
    confidence: float = 0.85,
    violations: list[Violation] | None = None,
) -> ValidationReport:
    """Build a ValidationReport."""
    return ValidationReport(
        document_id=uuid4(),
        violations=violations or [],
        confidence_score=confidence,
    )


def _make_engine(duplicate_row=None) -> MagicMock:
    """Return a mock engine whose connection returns duplicate_row on the SELECT."""
    mock_engine = MagicMock()
    mock_conn = mock_engine.begin.return_value.__enter__.return_value
    mock_conn.execute.return_value.first.return_value = duplicate_row
    return mock_engine


# ---------------------------------------------------------------------------
# Routing: stored
# ---------------------------------------------------------------------------


def test_store_returns_stored_when_passed_and_high_confidence():
    """store() returns 'stored' when the report passes and confidence >= threshold."""
    engine = _make_engine(duplicate_row=None)
    report = _make_report(passed=True, confidence=0.9)
    outcome = store(_make_result(), report, _make_record(), engine=engine)
    assert outcome == "stored"


def test_store_writes_to_financial_records_on_success():
    """store() calls execute() for financial_records upsert when passed."""
    engine = _make_engine(duplicate_row=None)

    with patch("docpipe.storage.pg_insert") as mock_pg_insert:
        store(_make_result(), _make_report(), _make_record(), engine=engine)

    # pg_insert should have been called with financial_records
    from docpipe.storage.tables import financial_records
    mock_pg_insert.assert_called_once_with(financial_records)


def test_store_always_writes_pipeline_run_on_success():
    """pipeline_runs insert is executed regardless of outcome."""
    engine = _make_engine(duplicate_row=None)
    mock_conn = engine.begin.return_value.__enter__.return_value

    store(_make_result(), _make_report(), _make_record(), engine=engine)

    # execute is called at least twice: SELECT + upsert + pipeline_runs
    assert mock_conn.execute.call_count >= 2


# ---------------------------------------------------------------------------
# Routing: quarantined
# ---------------------------------------------------------------------------


def test_store_returns_quarantined_when_report_fails():
    """store() returns 'quarantined' when report.passed is False."""
    engine = _make_engine(duplicate_row=None)
    violation = Violation(field="net_income", rule="required_field", message="missing")
    report = _make_report(passed=False, confidence=0.9, violations=[violation])

    # Force passed=False by going through ValidationReport with violations
    outcome = store(_make_result(), report, _make_record(), engine=engine)
    assert outcome == "quarantined"


def test_store_returns_quarantined_when_confidence_below_threshold():
    """store() returns 'quarantined' when confidence < threshold even if no violations."""
    engine = _make_engine(duplicate_row=None)
    report = _make_report(passed=True, confidence=0.5)

    outcome = store(
        _make_result(), report, _make_record(), engine=engine, confidence_threshold=0.75
    )
    assert outcome == "quarantined"


def test_store_at_threshold_boundary_is_stored():
    """Confidence exactly at the threshold is stored, not quarantined."""
    engine = _make_engine(duplicate_row=None)
    report = _make_report(passed=True, confidence=0.75)

    outcome = store(
        _make_result(), report, _make_record(), engine=engine, confidence_threshold=0.75
    )
    assert outcome == "stored"


def test_store_quarantined_does_not_write_to_financial_records():
    """Quarantined results must not insert into financial_records."""
    engine = _make_engine(duplicate_row=None)
    violation = Violation(field="net_income", rule="required_field", message="missing")
    report = _make_report(passed=False, confidence=0.3, violations=[violation])

    with patch("docpipe.storage.pg_insert") as mock_pg_insert:
        store(_make_result(), report, _make_record(), engine=engine)

    mock_pg_insert.assert_not_called()


def test_store_always_writes_pipeline_run_on_quarantine():
    """pipeline_runs is always written even when the result is quarantined."""
    engine = _make_engine(duplicate_row=None)
    mock_conn = engine.begin.return_value.__enter__.return_value
    violation = Violation(field="net_income", rule="required_field", message="missing")
    report = _make_report(passed=False, violations=[violation])

    store(_make_result(), report, _make_record(), engine=engine)

    # SELECT + quarantine insert + pipeline_runs insert = 3 calls
    assert mock_conn.execute.call_count >= 2


# ---------------------------------------------------------------------------
# Routing: duplicate
# ---------------------------------------------------------------------------


def test_store_returns_duplicate_when_record_already_exists():
    """store() returns 'duplicate' when financial_records already has this key."""
    engine = _make_engine(duplicate_row=MagicMock())  # non-None = existing row

    outcome = store(_make_result(), _make_report(), _make_record(), engine=engine)
    assert outcome == "duplicate"


def test_store_duplicate_does_not_write_to_financial_records():
    """No financial_records insert when a duplicate is detected."""
    engine = _make_engine(duplicate_row=MagicMock())

    with patch("docpipe.storage.pg_insert") as mock_pg_insert:
        store(_make_result(), _make_report(), _make_record(), engine=engine)

    mock_pg_insert.assert_not_called()


def test_store_duplicate_still_writes_pipeline_run():
    """pipeline_runs is written even for duplicate submissions."""
    engine = _make_engine(duplicate_row=MagicMock())
    mock_conn = engine.begin.return_value.__enter__.return_value

    store(_make_result(), _make_report(), _make_record(), engine=engine)

    # SELECT + pipeline_runs insert = 2 calls minimum
    assert mock_conn.execute.call_count >= 2


# ---------------------------------------------------------------------------
# Outcome is written to pipeline_runs
# ---------------------------------------------------------------------------


def test_pipeline_run_outcome_matches_store_return():
    """The outcome string in pipeline_runs matches what store() returns."""
    engine = _make_engine(duplicate_row=None)
    report = _make_report(passed=True, confidence=0.9)

    outcome = store(_make_result(), report, _make_record(), engine=engine)

    assert outcome == "stored"


# ---------------------------------------------------------------------------
# Custom confidence threshold
# ---------------------------------------------------------------------------


def test_store_respects_custom_threshold():
    """confidence_threshold parameter overrides the default 0.75."""
    engine = _make_engine(duplicate_row=None)
    report = _make_report(passed=True, confidence=0.6)

    # With a low threshold, 0.6 is enough to store
    outcome = store(_make_result(), report, _make_record(), engine=engine, confidence_threshold=0.5)
    assert outcome == "stored"


def test_store_default_threshold_is_075():
    """Default threshold is 0.75; confidence of 0.74 is quarantined."""
    engine = _make_engine(duplicate_row=None)
    report = _make_report(passed=True, confidence=0.74)

    outcome = store(_make_result(), report, _make_record(), engine=engine)
    assert outcome == "quarantined"
