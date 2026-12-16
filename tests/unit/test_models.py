"""Unit tests for src/docpipe/models.py."""

from __future__ import annotations

import hashlib
from uuid import uuid4

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from docpipe.models import (
    DocumentRecord,
    ErrorType,
    ExtractedDocument,
    ExtractionMethod,
    PageContent,
    RoutingDecision,
    StopReason,
    TransformResult,
    ValidationReport,
    Violation,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_document_record(**overrides) -> DocumentRecord:
    raw = b"PDF content"
    defaults = dict(
        source_uri="file:///data/report.pdf",
        content_hash=_sha256(raw),
        raw_bytes=raw,
        mime_type="application/pdf",
        ingested_at="2026-08-21T10:00:00Z",
    )
    return DocumentRecord(**{**defaults, **overrides})


def _make_extracted_document(**overrides) -> ExtractedDocument:
    defaults = dict(
        document_id=uuid4(),
        pages=[PageContent(page_number=1, text="Revenue: $1,000")],
        extraction_method=ExtractionMethod.PDFPLUMBER,
    )
    return ExtractedDocument(**{**defaults, **overrides})


def _make_transform_result(**overrides) -> TransformResult:
    defaults = dict(
        document_id=uuid4(),
        schema_name="income_statement",
        schema_version="1.0",
        prompt_name="extract_financials",
        prompt_version="1.0",
        parsed_model={"revenue": 1000},
        raw_llm_response='{"revenue": 1000}',
        provider="anthropic",
        model_used="claude-opus-4-8",
        input_tokens=512,
        output_tokens=64,
        stop_reason=StopReason.END_TURN,
        transform_latency_ms=1200,
    )
    return TransformResult(**{**defaults, **overrides})


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------


def test_extraction_method_values():
    """All expected extraction method variants are present."""
    values = {m.value for m in ExtractionMethod}
    assert values == {"pdfplumber", "pypdf", "vision", "docx", "html"}


def test_stop_reason_values():
    """All expected stop reason variants are present."""
    values = {s.value for s in StopReason}
    assert values == {"end_turn", "max_tokens", "refusal", "tool_use"}


def test_error_type_values():
    """All expected error type variants are present."""
    assert ErrorType.LLM_SCHEMA_VIOLATION.value == "llm_schema_violation"
    assert ErrorType.TRANSIENT_FAILURE.value == "transient_failure"


# ---------------------------------------------------------------------------
# PageContent
# ---------------------------------------------------------------------------


def test_page_content_valid():
    """PageContent accepts page number and text."""
    p = PageContent(page_number=1, text="hello")
    assert p.page_number == 1
    assert p.text == "hello"
    assert p.bounding_boxes == []


def test_page_content_frozen():
    """PageContent is immutable after construction."""
    p = PageContent(page_number=1, text="hello")
    with pytest.raises(ValidationError):
        p.page_number = 2  # type: ignore[misc]


def test_page_content_strict_rejects_coercion():
    """Strict mode: string page_number must not be silently coerced to int."""
    with pytest.raises(ValidationError):
        PageContent(page_number="1", text="hello")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Violation
# ---------------------------------------------------------------------------


def test_violation_frozen():
    """Violation is immutable after construction."""
    v = Violation(field="revenue", rule="non_negative", message="must be >= 0")
    with pytest.raises(ValidationError):
        v.field = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# DocumentRecord
# ---------------------------------------------------------------------------


def test_document_record_valid():
    """DocumentRecord is constructed with a valid SHA-256 content_hash."""
    doc = _make_document_record()
    assert len(doc.content_hash) == 64
    assert doc.id is not None


def test_document_record_auto_id():
    """Each DocumentRecord gets a unique UUID by default."""
    a = _make_document_record()
    b = _make_document_record()
    assert a.id != b.id


def test_document_record_invalid_hash_too_short():
    """content_hash shorter than 64 chars is rejected."""
    with pytest.raises(ValidationError, match="SHA-256"):
        _make_document_record(content_hash="abc123")


def test_document_record_invalid_hash_non_hex():
    """content_hash with non-hex characters is rejected."""
    with pytest.raises(ValidationError, match="SHA-256"):
        _make_document_record(content_hash="g" * 64)


def test_document_record_strict_rejects_int_source_uri():
    """Strict mode: source_uri must be a str, not coercible from int."""
    with pytest.raises(ValidationError):
        _make_document_record(source_uri=42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# RoutingDecision
# ---------------------------------------------------------------------------


def test_routing_decision_valid():
    """RoutingDecision stores document_id, backend, and schema target."""
    rd = RoutingDecision(
        document_id=uuid4(),
        extraction_backend=ExtractionMethod.PDFPLUMBER,
        schema_name="balance_sheet",
        schema_version="1.0",
    )
    assert rd.extraction_backend == ExtractionMethod.PDFPLUMBER


def test_routing_decision_frozen():
    """RoutingDecision is immutable after construction."""
    rd = RoutingDecision(
        document_id=uuid4(),
        extraction_backend=ExtractionMethod.PYPDF,
        schema_name="income_statement",
        schema_version="1.0",
    )
    with pytest.raises(ValidationError):
        rd.schema_name = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ExtractedDocument
# ---------------------------------------------------------------------------


def test_extracted_document_computes_full_text():
    """full_text is the newline-joined concatenation of all page texts."""
    pages = [
        PageContent(page_number=1, text="Page one"),
        PageContent(page_number=2, text="Page two"),
    ]
    doc = ExtractedDocument(
        document_id=uuid4(),
        pages=pages,
        extraction_method=ExtractionMethod.PDFPLUMBER,
    )
    assert doc.full_text == "Page one\n\nPage two"


def test_extracted_document_computes_extraction_hash():
    """extraction_hash is SHA-256 of full_text."""
    doc = _make_extracted_document()
    expected = hashlib.sha256(doc.full_text.encode()).hexdigest()
    assert doc.extraction_hash == expected


def test_extracted_document_hash_changes_with_content():
    """Different page text produces a different extraction_hash."""
    doc_a = _make_extracted_document(
        pages=[PageContent(page_number=1, text="Revenue: $1,000")]
    )
    doc_b = _make_extracted_document(
        pages=[PageContent(page_number=1, text="Revenue: $2,000")]
    )
    assert doc_a.extraction_hash != doc_b.extraction_hash


def test_extracted_document_empty_pages():
    """A document with no pages yields an empty full_text."""
    doc = ExtractedDocument(
        document_id=uuid4(),
        pages=[],
        extraction_method=ExtractionMethod.PYPDF,
    )
    assert doc.full_text == ""


# ---------------------------------------------------------------------------
# TransformResult
# ---------------------------------------------------------------------------


def test_transform_result_computes_hash():
    """transform_hash is SHA-256 of raw_llm_response."""
    result = _make_transform_result()
    expected = hashlib.sha256(result.raw_llm_response.encode()).hexdigest()
    assert result.transform_hash == expected


def test_transform_result_different_responses_different_hashes():
    """Different raw LLM responses produce different transform hashes."""
    r1 = _make_transform_result(raw_llm_response='{"revenue": 1000}')
    r2 = _make_transform_result(raw_llm_response='{"revenue": 2000}')
    assert r1.transform_hash != r2.transform_hash


def test_transform_result_raw_response_excluded_from_repr():
    """raw_llm_response does not appear in the model repr (repr=False)."""
    result = _make_transform_result()
    assert "raw_llm_response" not in repr(result)


# ---------------------------------------------------------------------------
# ValidationReport
# ---------------------------------------------------------------------------


def test_validation_report_passes_with_no_violations():
    """passed is True when violations list is empty."""
    report = ValidationReport(document_id=uuid4(), confidence_score=0.95)
    assert report.passed is True


def test_validation_report_fails_with_violations():
    """passed is False when at least one violation exists."""
    v = Violation(field="revenue", rule="non_negative", message="must be >= 0")
    report = ValidationReport(
        document_id=uuid4(),
        violations=[v],
        confidence_score=0.4,
    )
    assert report.passed is False


def test_validation_report_confidence_score_bounds():
    """confidence_score outside [0, 1] is rejected."""
    with pytest.raises(ValidationError):
        ValidationReport(document_id=uuid4(), confidence_score=1.5)
    with pytest.raises(ValidationError):
        ValidationReport(document_id=uuid4(), confidence_score=-0.1)


# ---------------------------------------------------------------------------
# Property-based: JSON round-trip
# ---------------------------------------------------------------------------


@given(
    text=st.text(min_size=0, max_size=500),
    page_number=st.integers(min_value=1, max_value=9999),
)
@settings(max_examples=100)
def test_page_content_json_roundtrip(text: str, page_number: int):
    """PageContent survives JSON serialization and deserialization without data loss."""
    original = PageContent(page_number=page_number, text=text)
    restored = PageContent.model_validate_json(original.model_dump_json())
    assert restored == original


_identifier_chars = st.characters(
    whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="_"
)


@given(
    field=st.text(min_size=1, max_size=50, alphabet=_identifier_chars),
    rule=st.text(min_size=1, max_size=50, alphabet=_identifier_chars),
    message=st.text(min_size=1, max_size=200),
)
@settings(max_examples=100)
def test_violation_json_roundtrip(field: str, rule: str, message: str):
    """Violation survives JSON serialization without data loss."""
    original = Violation(field=field, rule=rule, message=message)
    restored = Violation.model_validate_json(original.model_dump_json())
    assert restored == original


# ---------------------------------------------------------------------------
# DatabaseSettings driver pinning (SQLAlchemy 2.1 defaults to psycopg v3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        "postgresql://u:p@db:5432/x",
        "postgres://u:p@db:5432/x",
        "postgresql+psycopg2://u:p@db:5432/x",
    ],
)
def test_database_url_pins_psycopg2_driver(raw: str) -> None:
    """Bare postgres URLs are rewritten to use the installed psycopg2 driver."""
    from docpipe.config import DatabaseSettings

    assert str(DatabaseSettings(url=raw).url) == "postgresql+psycopg2://u:p@db:5432/x"
