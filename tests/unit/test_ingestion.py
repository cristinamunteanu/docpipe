"""Unit tests for src/docpipe/ingestion/__init__.py."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from docpipe.ingestion import IngestError, detect_mime, ingest, read_source
from docpipe.models import ErrorType

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_PDF_CONTENT = b"%PDF-1.4\n" + b"x" * 600  # 609 bytes — above _MIN_FILE_SIZE
_HTML_CONTENT = b"<!DOCTYPE html><html><body>hello</body></html>" + b" " * 600


@pytest.fixture()
def pdf_file(tmp_path: Path) -> Path:
    """A minimal valid-looking PDF file."""
    p = tmp_path / "report.pdf"
    p.write_bytes(_PDF_CONTENT)
    return p


@pytest.fixture()
def html_file(tmp_path: Path) -> Path:
    """A minimal HTML file."""
    p = tmp_path / "page.html"
    p.write_bytes(_HTML_CONTENT)
    return p


@pytest.fixture()
def tiny_file(tmp_path: Path) -> Path:
    """A file too small to be a real document (below _MIN_FILE_SIZE)."""
    p = tmp_path / "tiny.pdf"
    p.write_bytes(b"%PDF" + b"x" * 10)
    return p


# ---------------------------------------------------------------------------
# detect_mime
# ---------------------------------------------------------------------------


def test_detect_mime_pdf_magic_bytes():
    """PDF magic bytes produce application/pdf regardless of filename."""
    assert detect_mime(b"%PDF-1.4\n" + b"x" * 100, "report.pdf") == "application/pdf"


def test_detect_mime_pdf_magic_no_filename():
    """PDF magic bytes are detected even without a filename hint."""
    assert detect_mime(b"%PDF" + b"x" * 100) == "application/pdf"


def test_detect_mime_html_doctype():
    """<!DOCTYPE html> in first 512 bytes returns text/html."""
    assert detect_mime(b"<!DOCTYPE html><html>" + b" " * 100) == "text/html"


def test_detect_mime_html_tag():
    """Bare <html tag in content returns text/html."""
    assert detect_mime(b"<html><head></head>" + b" " * 100) == "text/html"


def test_detect_mime_docx_extension():
    """ZIP magic + .docx extension returns the OOXML MIME type."""
    mime = detect_mime(b"PK\x03\x04" + b"x" * 100, "document.docx")
    assert "wordprocessingml" in mime


def test_detect_mime_xlsx_extension():
    """ZIP magic + .xlsx extension returns the spreadsheet MIME type."""
    mime = detect_mime(b"PK\x03\x04" + b"x" * 100, "data.xlsx")
    assert "spreadsheetml" in mime


def test_detect_mime_unknown_falls_back_to_octet_stream():
    """Unknown content with no matching extension returns application/octet-stream."""
    assert detect_mime(b"\x00\x01\x02\x03" * 50) == "application/octet-stream"


def test_detect_mime_extension_fallback():
    """Filename extension is used when magic bytes do not match any signature."""
    mime = detect_mime(b"random content " + b"x" * 100, "archive.pdf")
    assert mime == "application/pdf"


# ---------------------------------------------------------------------------
# read_source
# ---------------------------------------------------------------------------


def test_read_source_returns_bytes_and_uri(pdf_file: Path):
    """read_source returns the file bytes and its string path as URI."""
    raw, uri = read_source(pdf_file)
    assert raw == _PDF_CONTENT
    assert uri == str(pdf_file)


def test_read_source_file_not_found(tmp_path: Path):
    """read_source raises IngestError(CORRUPT_FILE) when file does not exist."""
    with pytest.raises(IngestError) as exc_info:
        read_source(tmp_path / "ghost.pdf")
    assert exc_info.value.error_type == ErrorType.CORRUPT_FILE


def test_read_source_directory_raises(tmp_path: Path):
    """read_source raises IngestError(CORRUPT_FILE) when path is a directory."""
    with pytest.raises(IngestError) as exc_info:
        read_source(tmp_path)
    assert exc_info.value.error_type == ErrorType.CORRUPT_FILE


def test_read_source_s3_uri_unsupported():
    """read_source raises IngestError(UNSUPPORTED_FORMAT) for s3:// URIs."""
    with pytest.raises(IngestError) as exc_info:
        read_source("s3://my-bucket/report.pdf")
    assert exc_info.value.error_type == ErrorType.UNSUPPORTED_FORMAT


def test_read_source_http_uri_unsupported():
    """read_source raises IngestError(UNSUPPORTED_FORMAT) for http:// URIs."""
    with pytest.raises(IngestError) as exc_info:
        read_source("http://example.com/report.pdf")
    assert exc_info.value.error_type == ErrorType.UNSUPPORTED_FORMAT


def test_read_source_https_uri_unsupported():
    """read_source raises IngestError(UNSUPPORTED_FORMAT) for https:// URIs."""
    with pytest.raises(IngestError) as exc_info:
        read_source("https://example.com/report.pdf")
    assert exc_info.value.error_type == ErrorType.UNSUPPORTED_FORMAT


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


def test_ingest_valid_pdf_returns_document_record(pdf_file: Path):
    """ingest returns a DocumentRecord for a valid PDF file."""
    record = ingest(pdf_file)
    assert record is not None
    assert record.mime_type == "application/pdf"
    assert record.source_uri == str(pdf_file)
    assert record.raw_bytes == _PDF_CONTENT


def test_ingest_content_hash_matches_sha256(pdf_file: Path):
    """content_hash on the returned record matches an independent SHA-256."""
    record = ingest(pdf_file)
    assert record is not None
    assert record.content_hash == hashlib.sha256(_PDF_CONTENT).hexdigest()


def test_ingest_duplicate_returns_none(pdf_file: Path):
    """ingest returns None when duplicate_checker reports the hash is known."""
    result = ingest(pdf_file, duplicate_checker=lambda _: True)
    assert result is None


def test_ingest_previously_failed_proceeds(pdf_file: Path):
    """ingest proceeds when duplicate_checker returns False (retry case)."""
    record = ingest(pdf_file, duplicate_checker=lambda _: False)
    assert record is not None


def test_ingest_no_duplicate_checker_always_proceeds(pdf_file: Path):
    """ingest always returns a record when no duplicate_checker is provided."""
    assert ingest(pdf_file) is not None
    assert ingest(pdf_file) is not None  # second call also returns a record


def test_ingest_duplicate_checker_receives_correct_hash(pdf_file: Path):
    """The hash passed to duplicate_checker matches the file's SHA-256."""
    received: list[str] = []
    ingest(pdf_file, duplicate_checker=lambda h: received.append(h) or False)  # type: ignore[func-returns-value]
    assert received == [hashlib.sha256(_PDF_CONTENT).hexdigest()]


def test_ingest_tiny_file_raises(tiny_file: Path):
    """ingest raises IngestError(CORRUPT_FILE) for files below minimum size."""
    with pytest.raises(IngestError) as exc_info:
        ingest(tiny_file)
    assert exc_info.value.error_type == ErrorType.CORRUPT_FILE


def test_ingest_file_not_found_raises(tmp_path: Path):
    """ingest raises IngestError when the source file does not exist."""
    with pytest.raises(IngestError):
        ingest(tmp_path / "ghost.pdf")


def test_ingest_html_file_detects_mime(html_file: Path):
    """ingest correctly sets mime_type to text/html for an HTML file."""
    record = ingest(html_file)
    assert record is not None
    assert record.mime_type == "text/html"


def test_ingest_record_has_iso8601_timestamp(pdf_file: Path):
    """Returned DocumentRecord has a non-empty ISO-8601 ingested_at timestamp."""
    record = ingest(pdf_file)
    assert record is not None
    assert "T" in record.ingested_at
    assert record.ingested_at.endswith("+00:00")


def test_ingest_record_has_unique_id(pdf_file: Path):
    """Each call to ingest returns a DocumentRecord with a unique UUID."""
    r1 = ingest(pdf_file)
    r2 = ingest(pdf_file)
    assert r1 is not None and r2 is not None
    assert r1.id != r2.id
