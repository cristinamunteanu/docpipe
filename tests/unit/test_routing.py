"""Unit tests for src/docpipe/routing/__init__.py."""

from __future__ import annotations

import hashlib

import pytest

from docpipe.models import DocumentRecord, ErrorType, ExtractionMethod
from docpipe.routing import RoutingError, route

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(mime_type: str) -> DocumentRecord:
    """Build a minimal DocumentRecord with the given MIME type."""
    raw = b"x" * 600
    return DocumentRecord(
        source_uri="file:///test/doc",
        content_hash=hashlib.sha256(raw).hexdigest(),
        raw_bytes=raw,
        mime_type=mime_type,
        ingested_at="2026-08-26T10:00:00+00:00",
    )


def _route(mime_type: str) -> object:
    """Call route() with fixed schema args for a given MIME type."""
    return route(
        _make_record(mime_type),
        schema_name="income_statement",
        schema_version="1.0",
    )


# ---------------------------------------------------------------------------
# Supported MIME types
# ---------------------------------------------------------------------------


def test_pdf_routes_to_pdfplumber():
    """application/pdf maps to the PDFPLUMBER backend."""
    decision = _route("application/pdf")
    assert decision.extraction_backend == ExtractionMethod.PDFPLUMBER


def test_html_routes_to_html_backend():
    """text/html maps to the HTML backend."""
    decision = _route("text/html")
    assert decision.extraction_backend == ExtractionMethod.HTML


def test_xhtml_routes_to_html_backend():
    """application/xhtml+xml maps to the HTML backend."""
    decision = _route("application/xhtml+xml")
    assert decision.extraction_backend == ExtractionMethod.HTML


# ---------------------------------------------------------------------------
# RoutingDecision fields
# ---------------------------------------------------------------------------


def test_document_id_matches_record():
    """RoutingDecision.document_id matches the ingested record's id."""
    record = _make_record("application/pdf")
    decision = route(record, schema_name="balance_sheet", schema_version="2.0")
    assert decision.document_id == record.id


def test_schema_name_passed_through():
    """schema_name is stored unchanged on the RoutingDecision."""
    decision = _route("application/pdf")
    assert decision.schema_name == "income_statement"


def test_schema_version_passed_through():
    """schema_version is stored unchanged on the RoutingDecision."""
    decision = _route("application/pdf")
    assert decision.schema_version == "1.0"


# ---------------------------------------------------------------------------
# Unsupported MIME types
# ---------------------------------------------------------------------------


def test_unknown_mime_raises_routing_error():
    """An unrecognised MIME type raises RoutingError(UNSUPPORTED_FORMAT)."""
    with pytest.raises(RoutingError) as exc_info:
        _route("application/octet-stream")
    assert exc_info.value.error_type == ErrorType.UNSUPPORTED_FORMAT


def test_docx_mime_raises_routing_error():
    """DOCX MIME type is recognised but raises RoutingError in V1."""
    with pytest.raises(RoutingError) as exc_info:
        _route(
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document"
        )
    assert exc_info.value.error_type == ErrorType.UNSUPPORTED_FORMAT


def test_excel_mime_raises_routing_error():
    """Excel MIME type raises RoutingError in V1."""
    with pytest.raises(RoutingError) as exc_info:
        _route(
            "application/vnd.openxmlformats-officedocument"
            ".spreadsheetml.sheet"
        )
    assert exc_info.value.error_type == ErrorType.UNSUPPORTED_FORMAT


def test_routing_error_carries_document_id():
    """RoutingError.document_id matches the record that triggered the error."""
    record = _make_record("application/octet-stream")
    with pytest.raises(RoutingError) as exc_info:
        route(record, schema_name="income_statement", schema_version="1.0")
    assert exc_info.value.document_id == record.id
