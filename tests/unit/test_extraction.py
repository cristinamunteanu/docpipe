"""Unit tests for src/docpipe/extraction/."""

from __future__ import annotations

import hashlib
from io import BytesIO
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from pypdf import PdfWriter

from docpipe.extraction import ExtractionError, extract
from docpipe.extraction.backends import html as html_backend
from docpipe.extraction.backends import pypdf as pypdf_backend
from docpipe.models import (
    DocumentRecord,
    ErrorType,
    ExtractionMethod,
    RoutingDecision,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_record(raw_bytes: bytes, mime_type: str = "application/pdf") -> DocumentRecord:
    """Build a DocumentRecord from raw bytes for testing."""
    return DocumentRecord(
        source_uri="file:///test/doc",
        content_hash=hashlib.sha256(raw_bytes).hexdigest(),
        raw_bytes=raw_bytes,
        mime_type=mime_type,
        ingested_at="2026-08-25T10:00:00+00:00",
    )


def _make_routing(backend: ExtractionMethod) -> RoutingDecision:
    """Build a RoutingDecision selecting the given backend."""
    return RoutingDecision(
        document_id=uuid4(),
        extraction_backend=backend,
        schema_name="income_statement",
        schema_version="1.0",
    )


def _blank_pdf_bytes() -> bytes:
    """Create a minimal valid PDF with one blank page using pypdf."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# HTML backend
# ---------------------------------------------------------------------------


def test_html_backend_strips_script_and_style():
    """Script and style tags are removed; body text is returned."""
    raw = b"<html><head><style>body{}</style></head><body><p>Revenue: $1,000</p></body></html>"
    pages, warnings = html_backend.extract(raw, uuid4())
    assert len(pages) == 1
    assert "Revenue" in pages[0].text
    assert "body{}" not in pages[0].text
    assert warnings == []


def test_html_backend_strips_nav_and_footer():
    """Nav and footer tags are stripped."""
    raw = b"<html><body><nav>menu</nav><p>Content</p><footer>footer</footer></body></html>"
    pages, warnings = html_backend.extract(raw, uuid4())
    assert "menu" not in pages[0].text
    assert "footer" not in pages[0].text
    assert "Content" in pages[0].text


def test_html_backend_empty_content_warns():
    """Empty HTML body produces a warning."""
    raw = b"<html><body></body></html>"
    pages, warnings = html_backend.extract(raw, uuid4())
    assert len(pages) == 1
    assert any("empty_html_content" in w for w in warnings)


def test_html_backend_always_returns_one_page():
    """HTML documents are always treated as a single page."""
    raw = b"<html><body><p>Page A</p><p>Page B</p></body></html>"
    pages, _ = html_backend.extract(raw, uuid4())
    assert len(pages) == 1
    assert pages[0].page_number == 1


# ---------------------------------------------------------------------------
# pypdf backend
# ---------------------------------------------------------------------------


def test_pypdf_backend_blank_pdf_returns_one_page():
    """pypdf extracts a blank-page PDF without crashing."""
    pages, warnings = pypdf_backend.extract(_blank_pdf_bytes(), uuid4())
    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert warnings == []


def test_pypdf_backend_encrypted_raises():
    """pypdf raises ExtractionError(PASSWORD_PROTECTED) for encrypted PDFs."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("secret")
    buf = BytesIO()
    writer.write(buf)

    with pytest.raises(ExtractionError) as exc_info:
        pypdf_backend.extract(buf.getvalue(), uuid4())
    assert exc_info.value.error_type == ErrorType.PASSWORD_PROTECTED


def test_pypdf_backend_corrupt_bytes_raises():
    """pypdf raises ExtractionError(CORRUPT_FILE) for unreadable bytes."""
    with pytest.raises(ExtractionError) as exc_info:
        pypdf_backend.extract(b"not a pdf at all", uuid4())
    assert exc_info.value.error_type == ErrorType.CORRUPT_FILE


# ---------------------------------------------------------------------------
# pdfplumber backend (mocked)
# ---------------------------------------------------------------------------


def test_pdfplumber_backend_extracts_text():
    """pdfplumber backend returns PageContent objects with extracted text."""
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Revenue: $1,000"
    mock_pdf = MagicMock()
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)
    mock_pdf.pages = [mock_page]

    with patch("docpipe.extraction.backends.pdfplumber.pdfplumber.open", return_value=mock_pdf):
        from docpipe.extraction.backends import pdfplumber as pdfplumber_backend
        pages, warnings = pdfplumber_backend.extract(b"%PDF fake", uuid4())

    assert len(pages) == 1
    assert pages[0].text == "Revenue: $1,000"
    assert pages[0].page_number == 1


def test_pdfplumber_backend_none_text_becomes_empty_string():
    """When extract_text() returns None, the page text is set to empty string."""
    mock_page = MagicMock()
    mock_page.extract_text.return_value = None
    mock_pdf = MagicMock()
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)
    mock_pdf.pages = [mock_page]

    with patch("docpipe.extraction.backends.pdfplumber.pdfplumber.open", return_value=mock_pdf):
        from docpipe.extraction.backends import pdfplumber as pdfplumber_backend
        pages, warnings = pdfplumber_backend.extract(b"%PDF fake", uuid4())

    assert pages[0].text == ""
    assert any("low_text_density" in w for w in warnings)


def test_pdfplumber_backend_low_density_warns():
    """Pages with few characters trigger a low_text_density warning."""
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "hi"
    mock_pdf = MagicMock()
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)
    mock_pdf.pages = [mock_page]

    with patch("docpipe.extraction.backends.pdfplumber.pdfplumber.open", return_value=mock_pdf):
        from docpipe.extraction.backends import pdfplumber as pdfplumber_backend
        _, warnings = pdfplumber_backend.extract(b"%PDF fake", uuid4())

    assert any("low_text_density" in w for w in warnings)


def test_pdfplumber_backend_password_error_raises():
    """pdfplumber raises ExtractionError(PASSWORD_PROTECTED) on encrypted PDFs."""
    with patch(
        "docpipe.extraction.backends.pdfplumber.pdfplumber.open",
        side_effect=Exception("incorrect password"),
    ):
        from docpipe.extraction.backends import pdfplumber as pdfplumber_backend
        with pytest.raises(ExtractionError) as exc_info:
            pdfplumber_backend.extract(b"%PDF fake", uuid4())
        assert exc_info.value.error_type == ErrorType.PASSWORD_PROTECTED


def test_pdfplumber_backend_generic_error_raises_corrupt():
    """pdfplumber raises ExtractionError(CORRUPT_FILE) for non-password failures."""
    with patch(
        "docpipe.extraction.backends.pdfplumber.pdfplumber.open",
        side_effect=Exception("unexpected EOF"),
    ):
        from docpipe.extraction.backends import pdfplumber as pdfplumber_backend
        with pytest.raises(ExtractionError) as exc_info:
            pdfplumber_backend.extract(b"%PDF fake", uuid4())
        assert exc_info.value.error_type == ErrorType.CORRUPT_FILE


# ---------------------------------------------------------------------------
# extract() dispatcher
# ---------------------------------------------------------------------------


def test_extract_html_routing():
    """extract() routes HTML to the HTML backend and returns an ExtractedDocument."""
    raw = b"<html><body><p>Annual Report 2025</p>" + b" " * 100 + b"</body></html>"
    record = _make_record(raw, "text/html")
    routing = _make_routing(ExtractionMethod.HTML)

    result = extract(record, routing)

    assert result.document_id == record.id
    assert result.extraction_method == ExtractionMethod.HTML
    assert "Annual Report" in result.full_text
    assert len(result.extraction_hash) == 64


def test_extract_pypdf_routing():
    """extract() routes to pypdf backend and returns an ExtractedDocument."""
    record = _make_record(_blank_pdf_bytes())
    routing = _make_routing(ExtractionMethod.PYPDF)

    result = extract(record, routing)

    assert result.extraction_method == ExtractionMethod.PYPDF
    assert len(result.pages) == 1


def test_extract_pdfplumber_falls_back_to_pypdf_on_failure():
    """extract() falls back to pypdf when pdfplumber raises a non-password error."""
    record = _make_record(_blank_pdf_bytes())
    routing = _make_routing(ExtractionMethod.PDFPLUMBER)

    with patch(
        "docpipe.extraction.backends.pdfplumber.pdfplumber.open",
        side_effect=Exception("unexpected EOF"),
    ):
        result = extract(record, routing)

    assert any("pdfplumber_failed_fell_back_to_pypdf" in w for w in result.extraction_warnings)
    assert len(result.pages) >= 1


def test_extract_pdfplumber_password_does_not_fall_back():
    """extract() does NOT fall back to pypdf when the error is PASSWORD_PROTECTED."""
    record = _make_record(b"%PDF fake")
    routing = _make_routing(ExtractionMethod.PDFPLUMBER)

    with patch(
        "docpipe.extraction.backends.pdfplumber.pdfplumber.open",
        side_effect=Exception("incorrect password"),
    ):
        with pytest.raises(ExtractionError) as exc_info:
            extract(record, routing)
        assert exc_info.value.error_type == ErrorType.PASSWORD_PROTECTED


def test_extract_unsupported_backend_raises():
    """extract() raises ExtractionError(UNSUPPORTED_FORMAT) for unimplemented backends."""
    record = _make_record(b"fake", "application/vnd.ms-word")
    routing = _make_routing(ExtractionMethod.DOCX)

    with pytest.raises(ExtractionError) as exc_info:
        extract(record, routing)
    assert exc_info.value.error_type == ErrorType.UNSUPPORTED_FORMAT


def test_extract_result_has_computed_hash():
    """ExtractedDocument returned by extract() has a consistent extraction_hash."""
    raw = b"<html><body><p>Net income: $500</p></body></html>"
    record = _make_record(raw, "text/html")
    routing = _make_routing(ExtractionMethod.HTML)

    result = extract(record, routing)

    assert result.extraction_hash == hashlib.sha256(result.full_text.encode()).hexdigest()
