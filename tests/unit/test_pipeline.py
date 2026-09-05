"""Unit tests for the pipeline orchestrator (engine is mocked — no real DB)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from docpipe.config import LLMSettings, Settings
from docpipe.models import (
    ErrorType,
    ExtractionError,
    PipelineStatus,
    StopReason,
    TransformResult,
)
from docpipe.pipeline import build_adapter, run_pipeline
from docpipe.schemas.financial import IncomeStatement

# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

_HTML_BYTES = (
    b"<!DOCTYPE html><html><body><h1>Acme Corp Income Statement</h1>"
    b"<p>Revenue 1,000,000</p></body></html>" + b" " * 600
)
_UNKNOWN_BYTES = b"\x00\x01\x02\x03" * 300
_BROKEN_PDF_BYTES = b"%PDF-1.4\n" + b"\x00" * 600

_FULL_INCOME_STATEMENT = IncomeStatement(
    company_name="Acme Corp",
    period_start="2024-01-01",
    period_end="2024-12-31",
    revenue=1_000_000,
    cost_of_goods_sold=400_000,
    gross_profit=600_000,
    operating_expenses=150_000,
    operating_income=450_000,
    income_before_tax=430_000,
    income_tax_expense=90_000,
    net_income=340_000,
)


@pytest.fixture()
def html_file(tmp_path: Path) -> Path:
    """A valid HTML document above the ingestion minimum size."""
    p = tmp_path / "statement.html"
    p.write_bytes(_HTML_BYTES)
    return p


def _make_engine(*, dup_row=None, store_dup_row=None) -> MagicMock:
    """Mock engine: ``connect()`` drives the orchestrator dup-check, ``begin()`` drives store()."""
    engine = MagicMock()
    engine.connect.return_value.__enter__.return_value.execute.return_value.first.return_value = (
        dup_row
    )
    engine.begin.return_value.__enter__.return_value.execute.return_value.first.return_value = (
        store_dup_row
    )
    return engine


class _FakeAdapter:
    """LLMAdapter stub that returns a canned TransformResult or raises."""

    provider_name = "fake"
    model_name = "fake-1"

    def __init__(self, *, parsed_model=None, raw: str = "{}", exc: Exception | None = None) -> None:
        """Configure the fake to return parsed_model or raise exc."""
        self._parsed_model = parsed_model
        self._raw = raw
        self._exc = exc

    def extract(
        self,
        text: str,
        schema_cls,
        prompt: str,
        *,
        document_id: UUID,
        schema_name: str,
        schema_version: str,
        prompt_name: str,
        prompt_version: str,
    ) -> TransformResult:
        """Return the canned result (bound to document_id) or raise the configured error."""
        if self._exc is not None:
            raise self._exc
        return TransformResult(
            document_id=document_id,
            schema_name=schema_name,
            schema_version=schema_version,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            parsed_model=self._parsed_model,
            raw_llm_response=self._raw,
            provider=self.provider_name,
            model_used=self.model_name,
            input_tokens=10,
            output_tokens=5,
            stop_reason=StopReason.END_TURN,
            transform_latency_ms=10,
        )


def _run(source, engine, adapter, **kwargs):
    """Call run_pipeline with the standard income_statement schema args."""
    return run_pipeline(
        source,
        schema_name="income_statement",
        schema_version="1.0",
        engine=engine,
        adapter=adapter,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_run_pipeline_stored(html_file: Path):
    """A well-populated extraction with no violations is stored."""
    engine = _make_engine()
    adapter = _FakeAdapter(parsed_model=_FULL_INCOME_STATEMENT)

    outcome = _run(html_file, engine, adapter)

    assert outcome.status == PipelineStatus.STORED
    assert outcome.error_type is None
    assert outcome.content_hash is not None


def test_run_pipeline_quarantined_low_confidence(html_file: Path):
    """A sparse extraction falls below the confidence threshold and is quarantined."""
    engine = _make_engine()
    adapter = _FakeAdapter(parsed_model=IncomeStatement(revenue=1_000))

    outcome = _run(html_file, engine, adapter)

    assert outcome.status == PipelineStatus.QUARANTINED


# ---------------------------------------------------------------------------
# Duplicate short-circuit
# ---------------------------------------------------------------------------


def test_run_pipeline_duplicate_skips_extraction(html_file: Path):
    """An existing financial record for the content hash short-circuits to DUPLICATE."""
    engine = _make_engine(dup_row=MagicMock())
    adapter = _FakeAdapter(parsed_model=_FULL_INCOME_STATEMENT)

    with patch("docpipe.pipeline.transform") as mock_transform:
        outcome = _run(html_file, engine, adapter)

    assert outcome.status == PipelineStatus.DUPLICATE
    assert outcome.content_hash is not None
    mock_transform.assert_not_called()


# ---------------------------------------------------------------------------
# Failure paths
# ---------------------------------------------------------------------------


def test_run_pipeline_ingest_failure(tmp_path: Path):
    """A missing source file is recorded and returned as FAILED."""
    engine = _make_engine()
    adapter = _FakeAdapter(parsed_model=_FULL_INCOME_STATEMENT)

    with patch("docpipe.pipeline.quarantine_failure") as mock_qf:
        outcome = _run(tmp_path / "ghost.pdf", engine, adapter)

    assert outcome.status == PipelineStatus.FAILED
    assert outcome.error_type == ErrorType.CORRUPT_FILE
    mock_qf.assert_called_once()


def test_run_pipeline_routing_failure(tmp_path: Path):
    """An unsupported MIME type is recorded and returned as FAILED."""
    p = tmp_path / "mystery.bin"
    p.write_bytes(_UNKNOWN_BYTES)
    engine = _make_engine()
    adapter = _FakeAdapter(parsed_model=_FULL_INCOME_STATEMENT)

    with patch("docpipe.pipeline.quarantine_failure") as mock_qf:
        outcome = _run(p, engine, adapter)

    assert outcome.status == PipelineStatus.FAILED
    assert outcome.error_type == ErrorType.UNSUPPORTED_FORMAT
    assert outcome.content_hash is not None
    mock_qf.assert_called_once()


def test_run_pipeline_extraction_failure(tmp_path: Path):
    """A corrupt PDF that no backend can read is recorded and returned as FAILED."""
    p = tmp_path / "broken.pdf"
    p.write_bytes(_BROKEN_PDF_BYTES)
    engine = _make_engine()
    adapter = _FakeAdapter(parsed_model=_FULL_INCOME_STATEMENT)

    with patch("docpipe.pipeline.quarantine_failure") as mock_qf:
        outcome = _run(p, engine, adapter)

    assert outcome.status == PipelineStatus.FAILED
    assert outcome.error_type == ErrorType.CORRUPT_FILE
    mock_qf.assert_called_once()


def test_run_pipeline_transform_failure(html_file: Path):
    """An LLM refusal from the adapter is recorded and returned as FAILED."""
    engine = _make_engine()
    adapter = _FakeAdapter(
        exc=ExtractionError(
            "refused",
            error_type=ErrorType.LLM_REFUSAL,
            document_id=UUID(int=0),
        )
    )

    with patch("docpipe.pipeline.quarantine_failure") as mock_qf:
        outcome = _run(html_file, engine, adapter)

    assert outcome.status == PipelineStatus.FAILED
    assert outcome.error_type == ErrorType.LLM_REFUSAL
    mock_qf.assert_called_once()


def test_run_pipeline_does_not_raise_on_known_failures(tmp_path: Path):
    """Layer exceptions never escape run_pipeline."""
    engine = _make_engine()
    adapter = _FakeAdapter(parsed_model=_FULL_INCOME_STATEMENT)

    with patch("docpipe.pipeline.quarantine_failure"):
        outcome = _run(tmp_path / "nope.pdf", engine, adapter)

    assert outcome.status == PipelineStatus.FAILED


# ---------------------------------------------------------------------------
# build_adapter
# ---------------------------------------------------------------------------


def test_build_adapter_openai():
    """build_adapter returns an OpenAIAdapter for the 'openai' provider."""
    settings = Settings(llm=LLMSettings(provider="openai", model="gpt-4o-mini"))
    with patch("docpipe.llm.openai_adapter.OpenAI"):
        adapter = build_adapter(settings)
    assert adapter.provider_name == "openai"
    assert adapter.model_name == "gpt-4o-mini"


def test_build_adapter_unsupported_provider_raises():
    """build_adapter raises NotImplementedError for non-openai providers."""
    settings = Settings(llm=LLMSettings(provider="anthropic"))
    with pytest.raises(NotImplementedError):
        build_adapter(settings)
